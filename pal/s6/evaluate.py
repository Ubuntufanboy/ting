"""Crop-level validation (experiment decisions) and full-track evaluation (primary metric).

Crop metric: for each deterministic (val song, class, crop) item with an active target, multichannel
SNR of the estimate. Aggregates: per-class median, `macro` = mean of the per-class medians over
classes with >= 3 items (long-tail weighted), `median_all`, head/tail split. A silent output scores
exactly 0 dB. `swap_gap` re-runs items with a query of a different class: a model that ignores the
query has gap ~0.

    python -m pal.s6.evaluate --ckpt run/best.pt --pack ... --queries ... --fold 5 --full --out r.json
    python -m pal.s6.evaluate --compare a.json b.json      # paired, song-bootstrap CI
"""
from __future__ import annotations

import argparse
import json
import os
import time
from collections import defaultdict

import numpy as np
import torch

from .data import FS, ItemAudio, class_index, load_queries, load_songs, val_items
from .loss import sisdr_db, snr_db
from .model import build, count_params
from .ontology import HEAD_CLASSES


def aggregate(rows, key="snr", min_items=3):
    by = defaultdict(list)
    for r in rows:
        by[r["cls"]].append(r[key])
    per = {c: {"n": len(v), "median": float(np.median(v))} for c, v in sorted(by.items())}
    use = {c: v for c, v in per.items() if v["n"] >= min_items}
    head = [v["median"] for c, v in use.items() if c in HEAD_CLASSES]
    tail = [v["median"] for c, v in use.items() if c not in HEAD_CLASSES]
    return {"macro": float(np.mean([v["median"] for v in use.values()])) if use else float("nan"),
            "head": float(np.mean(head)) if head else float("nan"),
            "tail": float(np.mean(tail)) if tail else float("nan"),
            "median_all": float(np.median([r[key] for r in rows])) if rows else float("nan"),
            "classes": len(use), "items": len(rows), "per_class": per}


@torch.no_grad()
def run_items(model, audio: ItemAudio, device, batch=8, swap=True, seed=0):
    was = model.training
    model.eval()
    rows = []
    rng = np.random.default_rng(seed)
    cls_of = [it["cls"] for it in audio.items]
    swap_q = []
    for i, c in enumerate(cls_of):
        other = [j for j, d in enumerate(cls_of) if d != c]
        swap_q.append(audio.q[int(rng.choice(other))] if other else audio.q[i])
    k = 0
    for mix, tgt, q, metas in audio.batches(batch):
        mix, tgt, q = mix.to(device), tgt.to(device), q.to(device)
        out = model(mix, q)
        est = out["audio"]
        s = snr_db(est, tgt).tolist()
        sd = sisdr_db(est, tgt).tolist()
        s_in = snr_db(mix, tgt).tolist()
        lvl = (10 * torch.log10(est.pow(2).mean((1, 2)) + 1e-12)
               - 10 * torch.log10(tgt.pow(2).mean((1, 2)) + 1e-12)).tolist()
        sw = [None] * len(metas)
        if swap:
            qs = torch.stack(swap_q[k:k + len(metas)]).to(device)
            sw = snr_db(model(mix, qs)["audio"], tgt).tolist()
        for j, m in enumerate(metas):
            rows.append({"song": m["song"], "cls": m["cls"], "start": m["start"], "snr": s[j],
                         "sisdr": sd[j], "snr_mix": s_in[j], "level_db": lvl[j], "snr_swapq": sw[j]})
        k += len(metas)
    model.train(was)
    res = aggregate(rows)
    res["sisdr_macro"] = aggregate(rows, "sisdr")["macro"]
    res["level_db_median"] = float(np.median([r["level_db"] for r in rows]))
    if swap:
        res["swap_gap"] = float(np.median([r["snr"] - r["snr_swapq"] for r in rows]))
        for r in rows:
            r["gap"] = r["snr"] - r["snr_swapq"]
        res["swap_gap_macro"] = aggregate(rows, "gap")["macro"]
    res["rows"] = rows
    return res


def summary(res):
    keys = ("macro", "median_all", "head", "tail", "sisdr_macro", "swap_gap", "swap_gap_macro",
            "level_db_median", "classes", "items")
    return {k: (round(res[k], 3) if isinstance(res[k], float) else res[k]) for k in keys if k in res}


# ------------------------------------------------------------------------- full track
@torch.no_grad()
def separate_long(model, mix, q, device, seconds=4.0, overlap=0.5, batch=4):
    """mix float32 [2, n] -> estimate [2, n]; Hann overlap-add of `seconds` chunks."""
    L = int(seconds * FS)
    H = int(round(L * (1 - overlap)))
    n = mix.shape[-1]
    pad = L - H
    nch = max(1, int(np.ceil((n + pad - L) / H)) + 1)
    total = (nch - 1) * H + L
    x = torch.zeros(2, total)
    x[:, pad:pad + n] = mix
    w = torch.hann_window(L, periodic=True).clamp_min(1e-4)
    acc, wsum = torch.zeros(2, total), torch.zeros(total)
    starts = [i * H for i in range(nch)]
    for i in range(0, len(starts), batch):
        ss = starts[i:i + batch]
        xb = torch.stack([x[:, s:s + L] for s in ss]).to(device)
        y = model(xb, q[None].expand(len(ss), -1).to(device))["audio"].cpu()
        for j, s in enumerate(ss):
            acc[:, s:s + L] += y[j] * w
            wsum[s:s + L] += w
    return (acc / wsum.clamp_min(1e-8))[:, pad:pad + n]


@torch.no_grad()
def full_tracks(model, eval_songs, train_songs, queries, device, seconds=4.0, overlap=0.5,
                batch=4, same_song=False, seed=0, max_songs=None, out_path=None, deadline=None):
    model.eval()
    donors = class_index(train_songs)
    rows = []
    songs = sorted(eval_songs, key=lambda s: s.sid)[:max_songs]
    t0 = time.time()
    for si, s in enumerate(songs):
        x = s.read(0, s.n)
        mix = torch.from_numpy(x.sum(0).T.copy())
        for g, c in enumerate(s.classes):
            if c not in donors:
                continue
            tgt = torch.from_numpy(x[g].T.copy())
            if float(tgt.pow(2).mean()) < 1e-8:
                continue
            import zlib
            rng = np.random.default_rng([seed, zlib.crc32(f"{s.sid}|{c}".encode())])
            d = train_songs[donors[c][rng.integers(len(donors[c]))][0]]
            src = s.sid if same_song else d.sid
            q = torch.from_numpy(np.array(queries[f"{src}|{c}"][0]))
            est = separate_long(model, mix, q, device, seconds, overlap, batch)
            rows.append({"song": s.sid, "cls": c, "snr": float(snr_db(est[None], tgt[None])),
                         "sisdr": float(sisdr_db(est[None], tgt[None])),
                         "snr_mix": float(snr_db(mix[None], tgt[None])), "donor": src})
        res = aggregate(rows, min_items=1)
        print(f"full {si + 1}/{len(songs)} {time.time() - t0:.0f}s macro {res['macro']:.3f} "
              f"median_all {res['median_all']:.3f}", flush=True)
        if out_path:
            json.dump({**res, "rows": rows, "songs_done": si + 1, "same_song": same_song},
                      open(out_path, "w"))
        if deadline and time.time() > deadline:
            break
    res = aggregate(rows, min_items=1)
    res["rows"] = rows
    return res


# ------------------------------------------------------------------------- absence (Gate 2.5)
def auprc(y, p):
    order = np.argsort(-p, kind="stable")
    y = y[order]
    tp = np.cumsum(y)
    prec = tp / np.arange(1, len(y) + 1)
    return float((prec * y).sum() / max(y.sum(), 1))


def fpr_at_recall(y, p, recall=0.95):
    """Lowest false-positive rate (and its threshold) that keeps >= `recall` of present items."""
    pos = np.sort(p[y == 1])
    tau = float(pos[int(np.floor((1 - recall) * len(pos)))])
    return float((p[y == 0] >= tau).mean()), tau


def ece(y, p, bins=10):
    idx = np.minimum((p * bins).astype(int), bins - 1)
    return float(sum((idx == b).mean() * abs(p[idx == b].mean() - y[idx == b].mean())
                     for b in range(bins) if (idx == b).any()))


@torch.no_grad()
def presence_eval(model, present: ItemAudio, absent: ItemAudio, device, batch=8):
    """Pre-gate and post-gate leakage on absent items (E_leak = est energy / mix energy, dB), and,
    when the model has a presence head, AUPRC, Brier, ECE and FPR at >= 95 % present recall."""
    model.eval()
    y, p, leak, leak_gated = [], [], [], []
    for label, audio in ((1, present), (0, absent)):
        for mix, tgt, q, metas in audio.batches(batch):
            out = model(mix.to(device), q.to(device))
            prob = torch.sigmoid(out["pres_logit"]).cpu().numpy() if "pres_logit" in out else None
            if prob is not None:
                y += [label] * len(metas)
                p += prob.tolist()
            if label == 0:
                e = out["audio"].pow(2).sum((1, 2)).cpu().numpy()
                m = mix.pow(2).sum((1, 2)).numpy()
                leak += (10 * np.log10((e + 1e-12) / (m + 1e-12))).tolist()
                if prob is not None:
                    leak_gated += (10 * np.log10((e * prob ** 2 + 1e-12) / (m + 1e-12))).tolist()
    res = {"absent_items": len(leak), "leak_db_median": float(np.median(leak)),
           "leak_db_p90": float(np.percentile(leak, 90))}
    if p:
        y, p = np.array(y), np.array(p)
        fpr, tau = fpr_at_recall(y, p)
        res.update(auprc=auprc(y, p), brier=float(np.mean((p - y) ** 2)), ece=ece(y, p),
                   fpr_at_95_recall=fpr, tau_95=tau, present_items=int(y.sum()),
                   leak_gated_db_median=float(np.median(leak_gated)),
                   leak_gated_db_p90=float(np.percentile(leak_gated, 90)))
    return res


# ------------------------------------------------------------------------- comparison
def compare(a_rows, b_rows, key="snr", boot=2000, seed=0):
    """Paired difference b - a of the macro and median_all aggregates, bootstrap over songs."""
    ka = {(r["song"], r["cls"], r.get("start", 0)): r for r in a_rows}
    kb = {(r["song"], r["cls"], r.get("start", 0)): r for r in b_rows}
    keys = sorted(set(ka) & set(kb))
    songs = sorted({k[0] for k in keys})
    by_song = {s: [k for k in keys if k[0] == s] for s in songs}

    def stats(sel):
        ra = [ka[k] for k in sel]
        rb = [kb[k] for k in sel]
        A, B = aggregate(ra, key), aggregate(rb, key)
        d = [kb[k][key] - ka[k][key] for k in sel]
        return B["macro"] - A["macro"], float(np.median(d)), float(np.mean(np.clip(d, -10, 10)))

    point = stats(keys)
    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(boot):
        pick = rng.integers(len(songs), size=len(songs))
        sel = [k for i in pick for k in by_song[songs[i]]]
        samples.append(stats(sel))
    S = np.array(samples)
    names = ("d_macro", "d_median_paired", "d_mean_clipped")
    return {"n": len(keys), **{n: {"point": round(point[i], 3),
                                   "ci95": [round(float(np.percentile(S[:, i], 2.5)), 3),
                                            round(float(np.percentile(S[:, i], 97.5)), 3)]}
                               for i, n in enumerate(names)}}


def load_ckpt(path, device, use_ema=True):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = build(ck["cfg"])
    sd = ck["ema"] if (use_ema and ck.get("ema")) else ck["model"]
    m.load_state_dict(sd, strict=True)
    return m.to(device).eval(), ck


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt")
    ap.add_argument("--pack")
    ap.add_argument("--manifest", default=os.path.join(os.path.dirname(__file__), "split_artist5.json"))
    ap.add_argument("--queries")
    ap.add_argument("--fold", type=int, default=4)
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--same-song", action="store_true")
    ap.add_argument("--seconds", type=float, default=4.0)
    ap.add_argument("--overlap", type=float, default=0.5)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--max-songs", type=int)
    ap.add_argument("--raw", action="store_true", help="use raw weights, not EMA")
    ap.add_argument("--out")
    ap.add_argument("--compare", nargs=2)
    ap.add_argument("--presence", action="store_true", help="absent-item leakage and presence metrics")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    if a.compare:
        A, B = (json.load(open(p)) for p in a.compare)
        print(json.dumps(compare(A["rows"], B["rows"])))
        return
    model, ck = load_ckpt(a.ckpt, a.device, use_ema=not a.raw)
    print(f"params {count_params(model) / 1e6:.3f} M step {ck.get('step')}", flush=True)
    train = load_songs(a.pack, a.manifest, (1, 2, 3))
    ev = load_songs(a.pack, a.manifest, (a.fold,))
    q = load_queries(a.queries)
    if a.presence:
        pres = ItemAudio(val_items(ev, train, a.seconds), ev, q, a.seconds)
        from .data import absent_items
        ab = ItemAudio(absent_items(ev, train, a.seconds), ev, q, a.seconds)
        res = presence_eval(model, pres, ab, a.device, a.batch)
        print("PRESENCE", json.dumps(res), flush=True)
        if a.out:
            json.dump(res, open(a.out, "w"))
        return
    if a.full:
        res = full_tracks(model, ev, train, q, a.device, a.seconds, a.overlap, a.batch,
                          a.same_song, max_songs=a.max_songs, out_path=a.out)
    else:
        items = val_items(ev, train, a.seconds)
        res = run_items(model, ItemAudio(items, ev, q, a.seconds, a.same_song), a.device, a.batch)
    print("RESULT", json.dumps(summary(res)), flush=True)
    for c, v in res["per_class"].items():
        print(f"  {c:26s} n={v['n']:3d} median {v['median']:7.2f}")
    if a.out:
        json.dump(res, open(a.out, "w"))


if __name__ == "__main__":
    main()
