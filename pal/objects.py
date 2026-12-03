"""Self-queried object creation (RESEARCH.md §2.1-2.2).

seed pass -> prune/merge -> self-query refinement x2 -> discovery on the residual -> exact partition.
"""
import time

import numpy as np

from .banquet import FS, QUERY_LEN
from .dsp import moving_sum

FRAME = FS  # 1 s activity frames
SILENT_DB = -30.0  # relative to the mix, per frame
MAX_SILENT_FRAC = 0.98
MERGE_COS = 0.6
MAX_OBJECTS = 16
DISCOVERY_ROUNDS = 4
DISCOVERY_MIN_GAIN_DB = 3.0


def frame_energy(x, frame=FRAME):
    n = x.shape[-1] // frame
    return (x[..., : n * frame].reshape(*x.shape[:-1], n, frame) ** 2).sum(axis=(0, -1)) + 1e-12


def mag_spec(x, n_fft=2048, hop=1024):
    win = np.hanning(n_fft).astype(np.float32)
    mono = x.mean(0)
    n = 1 + (len(mono) - n_fft) // hop
    idx = np.arange(n_fft)[None] + hop * np.arange(n)[:, None]
    return np.abs(np.fft.rfft(mono[idx] * win, axis=1))  # [frames, bins]


def is_silent(est, mix_e):
    rel = 10 * np.log10(frame_energy(est) / mix_e)
    return np.mean(rel < SILENT_DB) > MAX_SILENT_FRAC


def spec_cos(a, b, sa, sb):
    """Cosine similarity of magnitude spectrograms on frames where both are active."""
    ea, eb = (sa ** 2).sum(1), (sb ** 2).sum(1)
    act = (ea > ea.max() * 1e-4) & (eb > eb.max() * 1e-4)
    if act.sum() < 4:
        return 0.0
    x, y = sa[act].ravel(), sb[act].ravel()
    return float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-12))


def dedupe(cands, mix_e):
    """Drop silent candidates; merge near-duplicates, keeping the louder one."""
    cands = [c for c in cands if not is_silent(c["est"], mix_e)]
    for c in cands:
        c["spec"] = mag_spec(c["est"])
        c["energy"] = float((c["est"] ** 2).sum())
    cands.sort(key=lambda c: -c["energy"])
    kept = []
    for c in cands:
        if all(spec_cos(c["est"], k["est"], c["spec"], k["spec"]) <= MERGE_COS for k in kept):
            kept.append(c)
    return kept[:MAX_OBJECTS]


def most_isolated_window(est, mix, length=QUERY_LEN):
    """Start sample of the 10 s window maximising est energy / mix energy (est must be audible there)."""
    fe, me = frame_energy(est), frame_energy(mix)
    w = length // FRAME
    if len(fe) <= w:
        return 0
    cs_e, cs_m = np.convolve(fe, np.ones(w), "valid"), np.convolve(me, np.ones(w), "valid")
    ratio = cs_e / cs_m
    ratio[cs_e < cs_e.max() * 1e-2] = 0
    return int(np.argmax(ratio)) * FRAME


def excerpt(x, start, length=QUERY_LEN):
    return x[:, start : start + length]


def create_objects(bq, mix, seed_queries=None, refine_rounds=2, log=print, seed_ests=None):
    """Return (objects, stats). Each object: dict(est, query_src, history). seed_ests: precomputed {i: est}."""
    t0 = time.time()
    mix_e = frame_energy(mix)
    n_runs = 0

    cands = []
    if seed_ests is not None:
        cands = [{"est": est, "query_src": f"seed{i}"} for i, est in sorted(seed_ests.items())]
    else:
        for i, q in enumerate(seed_queries):
            cands.append({"est": bq.separate(mix, q), "query_src": f"seed{i}"})
            n_runs += 1
    cands = dedupe(cands, mix_e)
    log(f"seed pass: {len(cands)} kept, {time.time() - t0:.0f}s")

    for r in range(refine_rounds):
        new = []
        for c in cands:
            s = most_isolated_window(c["est"], mix)
            new.append({"est": bq.separate(mix, excerpt(c["est"], s)), "query_src": f"self{r}:{c['query_src']}@{s / FS:.0f}s"})
            n_runs += 1
        cands = dedupe(new, mix_e)
        log(f"refine {r}: {len(cands)} kept, {time.time() - t0:.0f}s")

    for d in range(DISCOVERY_ROUNDS):
        if len(cands) >= MAX_OBJECTS:
            break
        resid = partition(mix, [c["est"] for c in cands])[1][-1]
        before = float((resid ** 2).sum())
        s = int(np.argmax(np.convolve(frame_energy(resid), np.ones(QUERY_LEN // FRAME), "valid"))) * FRAME
        est = bq.separate(mix, excerpt(resid, s))
        n_runs += 1
        trial = cands + [{"est": est, "query_src": f"disc{d}@{s / FS:.0f}s"}]
        trial_kept = dedupe(trial, mix_e)
        if len(trial_kept) <= len(cands):
            break
        after = float((partition(mix, [c["est"] for c in trial_kept])[1][-1] ** 2).sum())
        gain = 10 * np.log10(before / max(after, 1e-12))
        log(f"discovery {d}: residual gain {gain:.1f} dB")
        if gain < DISCOVERY_MIN_GAIN_DB:
            break
        cands = trial_kept

    stats = {"n_runs": n_runs, "seconds": time.time() - t0, "n_objects": len(cands)}
    return cands, stats


def stft(x, n_fft=4096, hop=1024):
    import torch

    t = torch.from_numpy(np.ascontiguousarray(x)).float()
    return torch.stft(t, n_fft, hop, window=torch.hann_window(n_fft), return_complex=True).numpy()


def istft(X, length, n_fft=4096, hop=1024):
    import torch

    return torch.istft(torch.from_numpy(X), n_fft, hop, window=torch.hann_window(n_fft), length=length).numpy()


def partition(mix, ests, n_fft=4096, hop=1024, beta=1.0):
    """Wiener-style soft masks that sum to 1 with a residual mask. Returns (masks [K+1,...], audio [K+1, 2, n]).

    Object audio uses the mix's own phase; sum over all K+1 parts equals the mix up to STFT round-off.
    beta weights the residual's claim (energy no estimate explains): 1 keeps it all in the residual,
    0 hands every bin to the objects in proportion to their estimates.
    """
    X = stft(mix, n_fft, hop)
    P = np.stack([np.abs(stft(e, n_fft, hop)) ** 2 for e in ests]) if ests else np.zeros((0,) + X.shape)
    R = beta * np.maximum(np.abs(X) ** 2 - P.sum(0), 0)
    denom = P.sum(0) + R + 1e-10
    masks = np.concatenate([P / denom, (R / denom)[None]], 0)
    audio = np.stack([istft(m * X, mix.shape[-1], n_fft, hop) for m in masks])
    return masks, audio


# ---------------------------------------------------------------- v2: compete through the partition first

PRUNE_DB = -25.0  # an object whose partitioned energy is below this (relative to the mix) is dropped
MERGE_COS_V2 = 0.85  # merge two objects whose *partitioned* spectrograms are this similar


def powers(x, n_fft=4096, hop=1024):
    return (np.abs(stft(x, n_fft, hop)) ** 2).astype(np.float32)


def masks_from_powers(X2, P):
    """X2 = |X|^2 [2, F, T]; P list of [2, F, T]. Returns masks [K+1, 2, F, T] summing to 1 (last = residual)."""
    S = np.sum(P, 0) if P else np.zeros_like(X2)
    R = np.maximum(X2 - S, 0)
    denom = S + R + 1e-10
    return np.stack([p / denom for p in P] + [R / denom])


def pooled(m, X2, ft=8, tt=4):
    """Partitioned energy, mono, pooled to a coarse grid for similarity tests."""
    e = (m * X2).sum(0)
    F_, T_ = e.shape[0] // ft * ft, e.shape[1] // tt * tt
    return e[:F_, :T_].reshape(F_ // ft, ft, T_ // tt, tt).sum((1, 3))


def compete(X2, cands, log, tag):
    """Prune objects that end up nearly empty after the partition, then merge near-identical ones."""
    mix_e = float(X2.sum())
    while True:
        M = masks_from_powers(X2, [c["P"] for c in cands])
        E = np.array([(m * X2).sum() for m in M[:-1]]) / mix_e
        if len(cands) and 10 * np.log10(E.min() + 1e-12) < PRUNE_DB:
            cands.pop(int(np.argmin(E)))
            continue
        G = [np.sqrt(pooled(m, X2)) for m in M[:-1]]
        best, pair = MERGE_COS_V2, None
        for i in range(len(cands)):
            for j in range(i + 1, len(cands)):
                a, b = G[i], G[j]
                act = (a.sum(0) > a.sum(0).max() * 1e-3) & (b.sum(0) > b.sum(0).max() * 1e-3)
                if act.sum() < 4:
                    continue
                x, y = a[:, act].ravel(), b[:, act].ravel()
                cos = float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-12))
                if cos > best:
                    best, pair = cos, (i, j)
        if pair is None:
            break
        i, j = pair
        cands[i]["P"] = cands[i]["P"] + cands[j]["P"]
        cands[i]["query_src"] += "+" + cands[j]["query_src"]
        cands.pop(j)
    while len(cands) > MAX_OBJECTS:  # keep the loudest
        M = masks_from_powers(X2, [c["P"] for c in cands])
        cands.pop(int(np.argmin([(m * X2).sum() for m in M[:-1]])))
    M = masks_from_powers(X2, [c["P"] for c in cands])
    log(f"{tag}: {len(cands)} objects, residual {float((M[-1] * X2).sum() / mix_e):.3f} of energy")
    return cands, M


def create_objects_v2(bq, mix, seed_queries=None, refine_rounds=2, log=print, seed_ests=None):
    """Returns (objects, masks, audio, stats). Objects carry the query provenance; masks/audio are the partition.

    seed_ests: optional precomputed seed-pass estimates {seed_index: est [2, n]} (e.g. from parallel jobs).
    """
    t0 = time.time()
    X = stft(mix)
    X2 = (np.abs(X) ** 2).astype(np.float32)
    n_runs = 0
    cands = []
    if seed_ests is not None:
        for i, est in sorted(seed_ests.items()):
            cands.append({"P": powers(est), "query_src": f"seed{i}"})
    else:
        for i, q in enumerate(seed_queries):
            cands.append({"P": powers(bq.separate(mix, q)), "query_src": f"seed{i}"})
            n_runs += 1
    cands, M = compete(X2, cands, log, f"seed pass ({time.time() - t0:.0f}s)")
    for r in range(refine_rounds):
        for k, c in enumerate(cands):
            a_k = istft(M[k] * X, mix.shape[-1])
            s = most_isolated_window(a_k, mix)
            c["P"] = powers(bq.separate(mix, excerpt(a_k, s)))
            c["query_src"] = f"self{r}@{s / FS:.0f}s<" + c["query_src"]
            n_runs += 1
        cands, M = compete(X2, cands, log, f"refine {r} ({time.time() - t0:.0f}s)")
    for d in range(DISCOVERY_ROUNDS):
        if len(cands) >= MAX_OBJECTS:
            break
        before = float((M[-1] * X2).sum())
        resid = istft(M[-1] * X, mix.shape[-1])
        s = int(np.argmax(moving_sum(frame_energy(resid), QUERY_LEN // FRAME))) * FRAME
        trial = cands + [{"P": powers(bq.separate(mix, excerpt(resid, s))), "query_src": f"disc{d}@{s / FS:.0f}s"}]
        n_runs += 1
        trial, Mt = compete(X2, trial, log, f"discovery {d} trial")
        after = float((Mt[-1] * X2).sum())
        gain = 10 * np.log10(before / max(after, 1e-12))
        log(f"discovery {d}: residual gain {gain:.1f} dB")
        if gain < 1.5 or len(trial) <= len(cands):
            break
        cands, M = trial, Mt
    audio = np.stack([istft(m * X, mix.shape[-1]) for m in M])
    stats = {"n_runs": n_runs, "seconds": time.time() - t0, "n_objects": len(cands), "method": "v2"}
    return cands, M, audio, stats
