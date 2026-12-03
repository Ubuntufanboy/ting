"""Where does each target's energy go, and when and why do slots switch? A labelled diagnosis of the mid-window part
switching heard on real songs. Inference only.

Spans of 8 s from validation windows, no augmentation, a fixed seed, so every checkpoint sees the same audio. Crop a is
the first 6 s; crop b is the 6 s starting `sh` frames later (43-86 frames, whole hops), so the frames they share hold the
same audio. Targets are the span's stems; in a crop, a target is audible above -20 dB of the crop's stem energy.

Everything per target is read on its own bins, where it is the main sound (>= half the stems' power in the bin): under a
louder stem no mask can say where a target went, and the smoke run counted those bins as switches (v3 scored highest).
Energy taxonomy, per audible target with >5% of its energy in own bins, from the masks' linear shares (they sum to 1
over slots), on frames EDGE..T-EDGE, relative to its dominant slot (the one holding most of it):
  kept   in the dominant slot (kept_matched: in the Hungarian-matched slot instead, as training matches)
  soft   in other slots, inside cells (0.5 s block x octave band) the dominant slot still dominates
  time   in cells another slot dominates, where that slot also dominates the whole block (the target moved)
  band   in cells another slot dominates only in this band (the target is split by frequency)
how the energy that left divides between other targets' dominant slots and the rest (spare), and merged: another
audible target has the same dominant slot.
Switches: per-frame share of each slot (energy-weighted, 11-frame box), a state = one slot holding >= th of the target
for >= L consecutive active frames (own-bin energy within 10 dB of its mean), a switch = a change of state.
Every setting in SETTINGS is scored, so the primary one can be calibrated on v3 afterwards. Per switch: window frame,
partner (the target whose dominant slot is on the other side of the move, or spare), clean swap (the partner switches the other way within 21
frames), partner level crossing, another target entering or leaving, and the last two at random times (base rates).
Pairs: a switch in one crop is content-locked if the other crop has the same target switching at the same audio frame,
position-locked if at the same window frame. Slot convention: rows of (matched slot, family, loudness rank, centroid rank,
entry rank) for crop a, scored as normalised mutual information against a shuffled baseline. Splice: crop a's first half
joined to the next span's second half (RMS matched); slot disagreement with crop a on frames 4-86 (far) and 90-125 (near)
by cons_terms' measure; also the a/b disagreement on the shared frames.

  python -m pal.switch_diag --val DIR... --cache DIR --ckpt NAME PATH [--ckpt ...] --spans 500 --out sw.json
"""
import argparse
import json
import os
import time

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from .sep_eval import load_model
from .sepmask import EDGE, FS, HOP, NB, NFFT, Sampler, is_tonal, load_windows, masks, metric_terms, pair_cost, stft

N6 = int(6.0 * FS)
NBLK = 12
QHZ = (0, 250, 500, 1000, 2000, 4000, 8000, FS)
SETTINGS = [(0.5, 11), (0.5, 21), (0.6, 11), (0.6, 21), (0.7, 21)]
WIN = 21  # frames before/after a switch for the trigger tests, and the swap tolerance
FAM = (("chromatic", "keys"), ("drum", "drums"), ("percussion", "drums"), ("bass", "bass"), ("guitar", "guitar"), ("piano", "keys"),
       ("keys", "keys"), ("organ", "keys"), ("string", "strings"), ("orchestra", "strings"), ("ensemble", "strings"), ("brass", "winds"),
       ("reed", "winds"), ("pipe", "winds"), ("wind", "winds"), ("synth", "synth"), ("lead", "synth"), ("pad", "synth"), ("vocal", "vocal"),
       ("voice", "vocal"))
LVL = ((-20, -12), (-12, -6), (-6, 10))


def family(c):
    s = c.lower()
    for k, v in FAM:
        if k in s:
            return v
    return "other"


def draw_spans(va, n, seed, moises_p):
    smp = Sampler(va, 16, 8.0, moises_p, seed=seed, augment=False)
    rng = np.random.default_rng(seed + 1)
    out = []
    for _ in range(n):
        mix, y, src, ng = smp.one()  # float16 copies: 500 spans of 8 s stems are several GB in float32
        out.append((mix.astype(np.float16), y[:ng].astype(np.float16), src, list(smp.last_cls), int(rng.integers(43, 87))))
    return out


def box(x, w=11):  # [..., T] moving average, same length
    k = np.ones(w) / w
    return np.apply_along_axis(lambda v: np.convolve(v, k, mode="same"), -1, x)


def switch_events(share, active, th, L):
    """share [K, Tv], active [Tv] -> [(t, from_slot, to_slot)] with t the first frame of the new state."""
    top, topv = share.argmax(0), share.max(0)
    cand = np.where(active & (topv >= th), top, -1)
    states, t = [], 0
    while t < len(cand):
        if cand[t] < 0:
            t += 1
            continue
        u = t
        while u < len(cand) and cand[u] == cand[t]:
            u += 1
        if u - t >= L:
            states.append((t, int(cand[t])))
        t = u
    return [(s1, k0, k1) for (s0, k0), (s1, k1) in zip(states, states[1:]) if k1 != k0]


def disagree(Ma, Mb, m):
    """cons_terms' measure on aligned masks [K, F, t] over magnitude m [F, t]."""
    Ea, Eb = Ma * m, Mb * m
    norm = (m.mean() + 1e-8, m.clamp_min(1e-8).pow(0.3).mean() + 1e-8)
    _, p = linear_sum_assignment(pair_cost(Ea, Eb, norm).cpu().numpy())
    P = m.pow(2)
    return float(1 - (torch.minimum(Ma, Mb[torch.from_numpy(p).to(Ma.device)]) * P).sum() / (P.sum() + 1e-8))


class Pools:
    def __init__(self, T, dev):
        hz = torch.arange(NB, device=dev) * FS / NFFT
        q = torch.bucketize(hz, torch.tensor(QHZ[1:-1], device=dev, dtype=hz.dtype), right=True)
        self.Qf = torch.nn.functional.one_hot(q, len(QHZ) - 1).float()  # [F, Q]
        fr = np.arange(EDGE, T - EDGE)
        self.valid, self.sl = fr, slice(EDGE, T - EDGE)
        Bt = torch.zeros(T, NBLK, device=dev)
        for b, idx in enumerate(np.array_split(fr, NBLK)):
            Bt[int(idx[0]):int(idx[-1]) + 1, b] = 1
        self.Bt = Bt
        self.hz = hz


def analyse(M, mag, T, pools, rng):
    """M [K,F,Tt] masks, mag [F,Tt], T [G,F,Tt] target magnitudes (torch, one crop) -> per-crop record."""
    K, F, Tt = M.shape
    G = T.shape[0]
    P = T.pow(2)
    E = P.sum((1, 2))
    db = (10 * torch.log10(E / (E.sum() + 1e-12) + 1e-12)).cpu().numpy()
    rec, pur = metric_terms(M, T)
    r, cc = linear_sum_assignment(-(rec + pur).cpu().numpy())
    slot_of = {int(g): int(k) for k, g in zip(r, cc)}
    tgt_of = {k: g for g, k in slot_of.items()}
    rec, pur = rec.cpu().numpy(), pur.cpu().numpy()
    Pm = mag.pow(2)
    sdb = (10 * torch.log10((M.pow(2) * Pm).sum((1, 2)) / (Pm.sum() + 1e-8) + 1e-10)).cpu().numpy()
    v = pools.valid
    # own bins: where the target is the main sound (at least half the stems' power in the bin). Elsewhere a louder
    # stem covers it and no mask can say where it went, so slot shares and switches are read on own bins only.
    own = P >= 0.5 * P.sum(0, keepdim=True).clamp_min(1e-12)
    Po = P * own
    own_e = (Po.sum((1, 2)) / (E + 1e-12)).cpu().numpy()
    fe = P[:, :, pools.sl].sum(1).cpu().numpy()  # [G, Tv] frame energy per target (levels, entries)
    fes = box(fe)
    act = fes >= 0.1 * fes.mean(1, keepdims=True)
    feo = box(Po[:, :, pools.sl].sum(1).cpu().numpy())  # own-bin frame energy
    acto = feo >= 0.1 * feo.mean(1, keepdims=True)
    cen = ((P.sum(2) * pools.hz).sum(1) / (P.sum((1, 2)) + 1e-12)).cpu().numpy()
    first = np.array([int(np.argmax(a)) if a.any() else len(v) for a in act])
    aud = [g for g in range(G) if db[g] > -20 and own_e[g] > 0.05]
    As, Fs = {}, {}
    for g in aud:
        MP = M * Po[g]  # [K, F, Tt]
        As[g] = (torch.einsum("kft,fq->kqt", MP, pools.Qf) @ pools.Bt).cpu().numpy()  # [K, Q, B]
        Fs[g] = MP[:, :, pools.sl].sum(1).cpu().numpy()  # [K, Tv]
    dom = {g: int(As[g].sum((1, 2)).argmax()) for g in aud}  # the slot holding most of the target
    by_dom = {}
    for g in sorted(aud, key=lambda g: -db[g]):
        by_dom.setdefault(dom[g], g)  # a slot's target: the loudest one it dominates
    targets, events = [], [[] for _ in SETTINGS]
    for g in aud:
        A, kg = As[g], dom[g]
        ec = A.sum(0)
        Eg = ec.sum() + 1e-12
        dc, Db = A.argmax(0), A.sum(1).argmax(0)
        wrong = ec - A[kg]
        moved = (dc != kg) & (dc == Db[None, :])
        others = sorted({dom[h] for h in aud if h != g} - {kg})
        kept = A[kg].sum() / Eg
        to_other = A[others].sum() / Eg if others else 0.0
        rg = slot_of[g]
        targets.append({"g": g, "cls": "", "tonal": None, "db": float(db[g]), "own_e": float(own_e[g]), "slot": rg, "dom": kg,
                        "merged": bool(any(dom[h] == kg for h in aud if h != g)), "rec": float(rec[rg, g]), "pur": float(pur[rg, g]),
                        "kept_matched": float(A[rg].sum() / Eg),
                        "kept": float(kept), "soft": float(wrong[dc == kg].sum() / Eg), "time": float(wrong[moved].sum() / Eg),
                        "band": float(wrong[(dc != kg) & ~moved].sum() / Eg), "to_other": float(to_other), "to_spare": float(1 - kept - to_other),
                        "cen": float(cen[g]), "first": int(first[g]), "sw": []})
        share = box(Fs[g]) / (feo[g][None] + 1e-12)
        for si, (th, L) in enumerate(SETTINGS):
            ev = switch_events(share, acto[g], th, L)
            targets[-1]["sw"].append(len(ev))
            for t, k0, k1 in ev:
                h = by_dom.get(k0 if k1 == kg else k1)  # the target on the other side of the move
                events[si].append({"g": g, "t": int(t + v[0]), "from": k0, "to": k1, "partner": None if h == g else h})
    # per-event tests, per setting
    lv = 10 * np.log10(fe + 1e-12)

    def around(x, t):  # mean over [t-WIN, t) and [t, t+WIN) in valid-frame index
        i = t - v[0]
        return x[..., max(0, i - WIN):i].mean(-1), x[..., i:i + WIN].mean(-1)

    def entry_exit(t, g):
        b, a = around(act.astype(float), t)
        return any((b[h] <= 0.3 and a[h] >= 0.7) or (b[h] >= 0.7 and a[h] <= 0.3) for h in range(G) if h != g and db[h] > -30)

    def crossing(t, g, h):
        b, a = around(lv, t)
        return bool(np.sign(b[g] - b[h]) != np.sign(a[g] - a[h]))

    for evs in events:
        for e in evs:
            t, g, h = e["t"], e["g"], e["partner"]
            e["swap"] = bool(h is not None and any(f["g"] == h and f["from"] == e["to"] and f["to"] == e["from"] and abs(f["t"] - t) <= WIN for f in evs))
            e["cross"] = None if h is None else crossing(t, g, h)
            e["entry"] = entry_exit(t, g)
    base = []
    for g in aud:
        for _ in range(4):
            t = int(rng.integers(v[0] + WIN, v[-1] - WIN))
            hs = [h for h in aud if h != g]
            base.append({"cross": crossing(t, g, hs[rng.integers(len(hs))]) if hs else None, "entry": entry_exit(t, g)})
    return {"n": G, "n_aud": len(aud), "kept20": int((sdb > -20).sum()), "kept30": int((sdb > -30).sum()), "db": db.tolist(),
            "targets": targets, "events": events, "base": base}


@torch.no_grad()
def run(model, spans, dev, bsz=4):
    pools, rng = None, np.random.default_rng(5)
    out = []
    for i0 in range(0, len(spans), bsz):
        chunk = spans[i0:i0 + bsz]
        xs, ys = [], []
        for j, (mix, y, src, cls, sh) in enumerate(chunk):
            s0 = sh * HOP
            nxt = spans[(i0 + j + 1) % len(spans)][0]
            mix, nxt = mix.astype(np.float32), nxt[:N6].astype(np.float32)
            a, b = mix[:N6], mix[s0:s0 + N6]
            h = N6 // 2
            g = np.sqrt(np.mean(a[h:] ** 2) / (np.mean(nxt[h:] ** 2) + 1e-12))
            xs += [a, b, np.concatenate([a[:h], nxt[h:] * g])]
            ys += [y[:, :N6].astype(np.float32), y[:, s0:s0 + N6].astype(np.float32)]
        X = stft(torch.from_numpy(np.stack(xs)).to(dev))
        mag = X.abs()
        with torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"):
            Ms = masks(model, mag).float()
        if pools is None:
            pools = Pools(mag.shape[-1], dev)
        for j, (mix, y, src, cls, sh) in enumerate(chunk):
            rec = {"src": src, "cls": cls, "sh": sh}
            for c, name in enumerate(("a", "b")):
                T = stft(torch.from_numpy(ys[2 * j + c]).to(dev)).abs()
                d = analyse(Ms[3 * j + c], mag[3 * j + c], T, pools, rng)
                for t in d["targets"]:
                    t["cls"], t["tonal"] = cls[t["g"]], bool(is_tonal(cls[t["g"]]))
                rec[name] = d
            Ma, Mb, Mx, m = Ms[3 * j], Ms[3 * j + 1], Ms[3 * j + 2], mag[3 * j]
            Tt = Ma.shape[-1]
            rec["splice_far"] = disagree(Ma[:, :, 4:87], Mx[:, :, 4:87], m[:, 4:87])
            rec["splice_near"] = disagree(Ma[:, :, 90:126], Mx[:, :, 90:126], m[:, 90:126])
            rec["shift_d"] = disagree(Ma[:, :, sh + EDGE:Tt - EDGE], Mb[:, :, EDGE:Tt - sh - EDGE], m[:, sh + EDGE:Tt - EDGE])
            out.append(rec)
    return out


def nmi(x, y):
    x, y = np.asarray(x), np.asarray(y)
    _, xi = np.unique(x, return_inverse=True)
    _, yi = np.unique(y, return_inverse=True)
    J = np.zeros((xi.max() + 1, yi.max() + 1))
    np.add.at(J, (xi, yi), 1)
    J /= J.sum()
    px, py = J.sum(1), J.sum(0)
    nz = J > 0
    I = (J[nz] * np.log(J[nz] / (px[:, None] * py[None])[nz])).sum()
    H = lambda p: -(p[p > 0] * np.log(p[p > 0])).sum()
    return float(I / (np.sqrt(H(px) * H(py)) + 1e-12))


def summarize(recs, seed=0):
    rng = np.random.default_rng(seed)
    crops = [(r, r[c]) for r in recs for c in ("a", "b")]
    tg = [t for _, d in crops for t in d["targets"]]
    out = {"spans": len(recs), "targets": len(tg)}
    keys = ("kept", "soft", "time", "band", "to_other", "to_spare", "kept_matched", "own_e", "merged")
    tax = lambda ts: {k: float(np.mean([t[k] for t in ts])) for k in keys} | {"n": len(ts), "use": float(np.mean([(t["rec"] > 0.2) and (t["pur"] > 0.5) for t in ts]))}
    out["taxonomy"] = tax(tg)
    for tonal in (True, False):
        for lo, hi in LVL:
            ts = [t for t in tg if t["tonal"] == tonal and lo <= t["db"] < hi]
            if ts:
                out["taxonomy"][f"{'t' if tonal else 'r'}{lo}"] = tax(ts)
    out["settings"] = {}
    for si, s in enumerate(SETTINGS):
        S = {"rate": float(np.mean([t["sw"][si] for t in tg])), "any": float(np.mean([t["sw"][si] > 0 for t in tg]))}
        for tonal in (True, False):
            ts = [t for t in tg if t["tonal"] == tonal]
            if ts:
                S["tonal" if tonal else "rhythm"] = float(np.mean([t["sw"][si] for t in ts]))
        for key, bins in (("n_aud", ((1, 2), (3, 4), (5, 6), (7, 99))), ("kept20", ((1, 2), (3, 4), (5, 6), (7, 99)))):
            S["by_" + key] = {}
            for lo, hi in bins:
                ts = [t for _, d in crops if lo <= d[key] <= hi for t in d["targets"]]
                if ts:
                    S["by_" + key][f"{lo}-{hi}"] = (round(float(np.mean([t["sw"][si] for t in ts])), 4), len(ts))
        ev = [e for _, d in crops for e in d["events"][si]]
        base = [b for _, d in crops for b in d["base"]]
        pe = [e for e in ev if e["partner"] is not None]
        S["events"] = len(ev)
        S["partnered"] = len(pe)
        S["swap"] = float(np.mean([e["swap"] for e in pe])) if pe else None
        S["cross"] = float(np.mean([e["cross"] for e in pe])) if pe else None
        bc = [b["cross"] for b in base if b["cross"] is not None]
        S["cross_base"] = float(np.mean(bc)) if bc else None
        S["entry"] = float(np.mean([e["entry"] for e in ev])) if ev else None
        S["entry_base"] = float(np.mean([b["entry"] for b in base])) if base else None
        edges = np.array_split(np.arange(EDGE, 259 - EDGE), NBLK)
        hist = [0] * NBLK
        for e in ev:
            for b, idx in enumerate(edges):
                if idx[0] <= e["t"] <= idx[-1]:
                    hist[b] += 1
        S["pos_hist"] = hist
        inner = np.array(hist[2:-2], float)
        if inner.sum() >= 20:
            from scipy.stats import chisquare
            S["pos_chi2_p"] = float(chisquare(inner).pvalue)
        # pairs: same target, same audio frame (content) or same window frame (position), +-10 frames
        cnt = {"content": 0, "position": 0, "both": 0, "neither": 0}
        for r in recs:
            sh = r["sh"]
            for src_c, dst_c, off in (("a", "b", -sh), ("b", "a", sh)):
                evs, dst = r[src_c]["events"][si], r[dst_c]["events"][si]
                for e in evs:
                    tc = e["t"] + off
                    if not (EDGE + 25 <= tc <= 259 - EDGE - 25):
                        continue
                    same = [f["t"] for f in dst if f["g"] == e["g"]]
                    c = any(abs(t - tc) <= 10 for t in same)
                    p = any(abs(t - e["t"]) <= 10 for t in same)
                    cnt["both" if c and p else "content" if c else "position" if p else "neither"] += 1
        S["pairs"] = cnt
        out["settings"][f"{s[0]}/{s[1]}"] = S
    conv = [(t["slot"], family(t["cls"]), t) for r in recs for t in r["a"]["targets"]]
    if conv:
        attrs = {}
        for r in recs:
            ts = r["a"]["targets"]
            for key, val in (("loud", lambda t: -t["db"]), ("register", lambda t: t["cen"]), ("entry", lambda t: t["first"])):
                order = np.argsort(np.argsort([val(t) for t in ts], kind="stable"), kind="stable")
                for t, o in zip(ts, order):
                    attrs.setdefault(key, {})[id(t)] = int(min(o, 5))
        slots = [c[0] for c in conv]
        out["convention"] = {}
        for name, vals in (("family", [c[1] for c in conv]), ("class", [c[2]["cls"] for c in conv]),
                           ("loud_rank", [attrs["loud"][id(c[2])] for c in conv]), ("register_rank", [attrs["register"][id(c[2])] for c in conv]),
                           ("entry_rank", [attrs["entry"][id(c[2])] for c in conv])):
            sh = float(np.mean([nmi(slots, rng.permutation(vals)) for _ in range(20)]))
            out["convention"][name] = {"nmi": round(nmi(slots, vals), 4), "shuffled": round(sh, 4)}
        out["convention"]["slots_used"] = int(len(set(slots)))
    out["splice_far"] = float(np.mean([r["splice_far"] for r in recs]))
    out["splice_near"] = float(np.mean([r["splice_near"] for r in recs]))
    out["shift_d"] = float(np.mean([r["shift_d"] for r in recs]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val", nargs="+", required=True)
    ap.add_argument("--cache", default=None)
    ap.add_argument("--ckpt", nargs=2, action="append", metavar=("NAME", "PATH"), default=[])
    ap.add_argument("--spans", type=int, default=500)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--moises_p", type=float, default=0.5)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    va = load_windows(a.val, a.limit, a.cache)
    spans = draw_spans(va, a.spans, 4242, a.moises_p)
    print(f"{len(va)} tracks, {len(spans)} spans, sources {sorted({s[2] for s in spans})}", flush=True)
    res = json.load(open(a.out)) if os.path.exists(a.out) else {}
    raw = a.out[:-5] + "_raw.json" if a.out.endswith(".json") else a.out + "_raw.json"
    rawd = json.load(open(raw)) if os.path.exists(raw) else {}
    for name, path in a.ckpt:
        t = time.time()
        recs = run(load_model(path, dev), spans, dev)
        rawd[name] = recs
        res[name] = summarize(recs)
        s = res[name]
        print(name, f"{time.time() - t:.0f}s", json.dumps({"taxonomy": s["taxonomy"] and {k: round(v, 3) for k, v in s["taxonomy"].items() if isinstance(v, float)},
                                                         "rates": {k: round(v["rate"], 4) for k, v in s["settings"].items()},
                                                         "splice_far": round(s["splice_far"], 4), "shift_d": round(s["shift_d"], 4)}), flush=True)
        json.dump(res, open(a.out + ".tmp", "w"))
        os.replace(a.out + ".tmp", a.out)
        json.dump(rawd, open(raw + ".tmp", "w"))
        os.replace(raw + ".tmp", raw)


if __name__ == "__main__":
    main()
