"""Mask separator (sepmask.py) on whole songs, scored like obj_eval / K0-1 against Banquet and the oracle.

Inference: one STFT of the mono mix -> 6 s windows at 75 % hop -> K masks per window -> slots linked across windows
(chain: Hungarian on masked magnitude in each overlap; oracle: by the true stems, for measurement) -> masks
crossfaded through the overlap (still summing to 1) -> slots
quieter than --min_db merged into the residual. The masks then go straight to k01.evaluate, applied to both stereo
channels.

Rows: sep_stem / sep_group (model), oracle_irm_group (true class-group power ratios: the ceiling of this route,
about 0.92), banquet_stem / banquet_group (the saved k01rb beta-0.05 objects, re-scored on rebuilt ratio masks).
--ckpt may be omitted to run only the oracle and Banquet rows (a harness check).
"""
import argparse
import glob
import json
import os

import numpy as np
import soundfile as sf
import torch
from scipy.optimize import linear_sum_assignment

from .k01 import evaluate, load_musdb
from .obj_eval import grouped, ratio_masks, summary
from .objects import istft, stft
from .sepmask import HOP, SepMask, masks as model_masks
from .slakh import load_song

FS = 44100
AMP = torch.float16 if os.environ.get("PAL_AMP") == "fp16" else torch.bfloat16  # T4 has no fast bf16


def load_model(path, dev):
    st = torch.load(path, map_location=dev)
    a = st["args"]
    m = SepMask(k=a["k"], d=a["d"], heads=a.get("heads", 6), layers=a["layers"], frames=int(a["seconds"] * FS) // HOP + 1, ckpt=False, cap=a.get("cap", 0.0))
    m.load_state_dict(st["model"])
    return m.to(dev).eval()


@torch.no_grad()
def window_masks(model, mono, dev, hop_frac=0.75, bsz=4):
    """mono [n] -> (M [N, K, F, W] per-window masks, segs [N, F, W] window magnitudes, starts, mag [F, T])."""
    X = torch.from_numpy(stft(mono))  # [F, T]
    mag = X.abs().float()
    T, W = mag.shape[1], model.pos.shape[0]
    if T <= W:
        starts = [0]
    else:
        hop = int(W * hop_frac)
        starts = list(range(0, T - W, hop)) + [T - W]
    segs = torch.stack([torch.nn.functional.pad(mag[:, s : s + W], (0, max(0, W - (T - s)))) for s in starts])
    out = []
    for i in range(0, len(segs), bsz):
        with torch.autocast("cuda", dtype=AMP, enabled=dev == "cuda"):
            out.append(model_masks(model, segs[i : i + bsz].to(dev)).float().cpu())
    return torch.cat(out).numpy(), segs.numpy(), starts, mag.numpy()


def _crossfade(perms, M, starts, T):
    """Per-window slot orders -> masks [K, F, T], crossfaded through each overlap."""
    N, K, F, W = M.shape
    acc = np.zeros((K, F, T), np.float32)
    wsum = np.zeros(T, np.float32)
    for n, s in enumerate(starts):
        L = min(W, T - s)
        w = np.ones(L, np.float32)
        if n > 0 and starts[n - 1] + W > s:
            ov = starts[n - 1] + W - s
            w[:ov] = np.linspace(0, 1, ov + 2)[1:-1]
        if n < N - 1 and s + L > starts[n + 1]:
            ov = s + L - starts[n + 1]
            w[-ov:] = np.minimum(w[-ov:], np.linspace(1, 0, ov + 2)[1:-1])
        acc[:, :, s : s + L] += M[n][perms[n], :, :L] * w
        wsum[s : s + L] += w
    return acc / np.maximum(wsum, 1e-6)


def _pair_costs(M, segs, starts):
    """C[n] [K, K]: mean |difference| of masked magnitude between window n-1 slot i and window n slot k on the
    frames they share, normalised to mean 1 (C[0] unused)."""
    N, K, F, W = M.shape
    C = [None]
    for n in range(1, N):
        ov = starts[n - 1] + W - starts[n]
        if ov <= 0:
            C.append(np.ones((K, K))); continue
        a = M[n - 1][:, :, W - ov :] * segs[n - 1][:, W - ov :]
        b = M[n][:, :, :ov] * segs[n][:, :ov]
        c = np.abs(a[:, None] - b[None]).mean((2, 3))
        C.append(c / (c.mean() + 1e-12))
    return C


def _chain(C, K):
    """Original linking: each window takes the slot order that best continues the previous window over their
    overlap. One wrong link carries forward, which can hop an instrument between objects mid-song.
    perms[n][j] = the slot of window n that feeds song object j."""
    perms = [np.arange(K)]
    for c in C[1:]:
        perms.append(linear_sum_assignment(c[perms[-1]])[1])
    return perms


def _oracle_link(M, segs, true_mags):
    """Measurement only: each window's slots ordered by the true group they capture most of (one-to-one, true
    groups first, spare slots after). The best any linker could do with these window masks."""
    N, K = M.shape[:2]
    G = len(true_mags)
    perms = []
    for n in range(N):
        Pg = np.stack([t[n] ** 2 for t in true_mags])  # [G, F, W]
        cap = np.einsum("kfw,gfw->kg", M[n] ** 2, Pg)
        cost = np.zeros((K, K))
        cost[:, : min(G, K)] = -cap[:, : min(G, K)]
        obj_of_slot = linear_sum_assignment(cost)[1]
        perms.append(np.argsort(obj_of_slot))
    return perms


def stitch(M, segs, starts, mag, link="chain", true_mono=None):
    """Per-window masks -> song masks [K, F, T] (sum to 1 over K). link: chain | oracle (needs true_mono, a list of
    true group mono signals). On 20 held-out MoisesDB songs the oracle links gain under 0.01 recall over the chain
    (0.488 vs 0.479), so linking is not where v2 loses; whole-song shape clustering did no better."""
    T = mag.shape[1]
    if link == "chain":
        perms = _chain(_pair_costs(M, segs, starts), M.shape[1])
    elif link == "oracle":
        W = M.shape[3]
        tm = []
        for x in true_mono:
            A = np.abs(stft(x)).astype(np.float32)
            tm.append(np.stack([np.pad(A[:, s : s + W], ((0, 0), (0, max(0, W - (T - s))))) for s in starts]))
        perms = _oracle_link(M, segs, tm)
    else:
        raise ValueError(link)
    return _crossfade(perms, M, starts, T)


def song_masks(model, mono, dev, hop_frac=0.75, bsz=4):
    """mono [n] -> masks [K, F, T] (sum to 1 over K) on the partition STFT grid."""
    M, segs, starts, mag = window_masks(model, mono, dev, hop_frac, bsz)
    return stitch(M, segs, starts, mag)


def to_partition(M, mono, min_db=-30.0):
    """[K,F,T] masks -> [kept+1, 1, F, T] with the quiet slots summed into the last (residual) row."""
    P = np.abs(stft(mono)) ** 2
    e = np.array([(m ** 2 * P).sum() for m in M]) / (P.sum() + 1e-12)
    keep = [k for k in np.argsort(-e) if 10 * np.log10(e[k] + 1e-12) > min_db]
    res = M[[k for k in range(len(M)) if k not in keep]].sum(0)
    return np.concatenate([M[keep], res[None]])[:, None]


def grain(M, mag):
    """[K, F, T] masks, [F, T] mix magnitude -> (flicker [K], softness [K]), each weighted by the object's own power
    M_k^2 |X|^2. flicker: mean |change| of the mask to the previous frame and to the bin below (hard masks that switch
    bins on and off read high; that switching is what is heard as musical noise). softness: mean 4 M (1 - M), 0 for
    a binary mask, 1 for an even 0.5 split."""
    P = mag.astype(np.float64) ** 2
    fl, so = [], []
    for m in M.astype(np.float64):
        w = m ** 2 * P
        tot = w.sum() + 1e-12
        dt = (np.abs(np.diff(m, axis=1)) * w[:, 1:]).sum()
        df = (np.abs(np.diff(m, axis=0)) * w[1:]).sum()
        fl.append((dt + df) / tot)
        so.append((4 * m * (1 - m) * w).sum() / tot)
    return np.array(fl), np.array(so)


def apply(masks, mix):
    X = stft(mix)
    return np.stack([istft(m * X, mix.shape[-1]) for m in masks])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--slakh", nargs="*", default=[])
    ap.add_argument("--musdb", nargs="*", default=[])
    ap.add_argument("--lists", nargs=3, metavar=("SLAKH_ROOT", "MUSDB_ROOT", "PREFIX"), default=None,
                    help="read song dirs from PREFIX/slakh_list.txt and PREFIX/musdb_list.txt (paths may contain spaces)")
    ap.add_argument("--banquet", required=True, help="k01rb root holding slakh/beta0.05 and musdb/beta0.05")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max_seconds", type=float, default=120)
    ap.add_argument("--min_db", type=float, default=-30.0)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count())))
    model = load_model(a.ckpt, dev) if a.ckpt else None
    if a.lists:
        sr, mr, pre = a.lists
        a.slakh += [os.path.join(sr, l.strip()) for l in open(os.path.join(pre, "slakh_list.txt")) if l.strip()]
        a.musdb += [os.path.join(mr, l.strip()) for l in open(os.path.join(pre, "musdb_list.txt")) if l.strip()]
    os.makedirs(a.out, exist_ok=True)
    rows = []
    for kind, p in [("slakh", p) for p in a.slakh] + [("musdb", p) for p in a.musdb]:
        name = os.path.basename(p) if kind == "slakh" else "musdb_" + os.path.basename(p).replace(" ", "_")[:40]
        mix, true = load_song(p, a.max_seconds) if kind == "slakh" else load_musdb(p, a.max_seconds)
        gtrue = grouped(true, kind == "musdb")
        row = {"song": name, "kind": kind}
        # oracle: ideal power-ratio masks of the true class groups (no residual)
        P = np.stack([np.abs(stft(x)) ** 2 for _, x in gtrue.values()])
        om = np.concatenate([P / (P.sum(0, keepdims=True) + 1e-10), np.zeros_like(P[:1])])
        row["oracle_irm_group"] = summary(evaluate(om, apply(om, mix), gtrue))
        del P, om
        if model is not None:
            pm = to_partition(song_masks(model, mix.mean(0), dev), mix.mean(0), a.min_db)
            audio = apply(pm, mix)
            row["sep_stem"], row["sep_group"] = summary(evaluate(pm, audio, true)), summary(evaluate(pm, audio, gtrue))
            del pm, audio
        bd = os.path.join(a.banquet, kind, "beta0.05", name + "_audio")
        if os.path.isdir(bd):
            files = sorted(glob.glob(os.path.join(bd, "obj*.flac"))) + [os.path.join(bd, "residual.flac")]
            parts = [sf.read(f, dtype="float32", always_2d=True)[0].T[:, : mix.shape[1]] for f in files]
            parts = np.stack([np.pad(x, ((0, 0), (0, mix.shape[1] - x.shape[1]))) for x in parts])
            bm = ratio_masks(mix, parts)
            row["banquet_stem"], row["banquet_group"] = summary(evaluate(bm, parts, true)), summary(evaluate(bm, parts, gtrue))
            del bm
        rows.append(row)
        print(json.dumps({k: (v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items() if kk != "recall_by_class"})
                          for k, v in row.items()}), flush=True)
        json.dump(rows, open(os.path.join(a.out, "results.json"), "w"), indent=1)
    for kind in ("slakh", "musdb"):
        rs = [r for r in rows if r["kind"] == kind]
        if not rs:
            continue
        print(f"== {kind} ({len(rs)} songs): mean over songs")
        keys = ("sep_stem", "banquet_stem", "sep_group", "banquet_group", "oracle_irm_group")
        for key in keys:
            v = [r[key] for r in rs if key in r]
            if v:
                print(f"   {key:16} purity {np.mean([x['mean_purity'] for x in v]):.3f}  recall {np.mean([x['mean_recall'] for x in v]):.3f}  "
                      f"objects {np.mean([x['n_objects'] for x in v]):.1f}  residual {np.mean([x['residual_frac'] for x in v]):.3f}")
        cls = {}
        for r in rs:
            for key in ("sep_group", "banquet_group", "oracle_irm_group"):
                for c, v in r.get(key, {}).get("recall_by_class", {}).items():
                    cls.setdefault(c, {}).setdefault(key, []).append(v)
        print("   group recall by class (sep / banquet / oracle):")
        for c, d in sorted(cls.items(), key=lambda x: -len(x[1].get("oracle_irm_group", []))):
            f = lambda k: f"{np.mean(d[k]):.2f}" if k in d else "  - "
            print(f"     {c:22} {f('sep_group')} / {f('banquet_group')} / {f('oracle_irm_group')}  n {len(d.get('oracle_irm_group', []))}")


if __name__ == "__main__":
    main()
