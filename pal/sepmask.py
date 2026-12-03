"""Mask separator (objectifier v2): mono mix STFT -> K soft masks at the partition's own resolution (n_fft 4096, hop 1024).

Why: v1 predicted Lin-CAE latents and decoded them, and the decode route caps recall near 0.65, even for the true
parts. Here the model emits what objects.partition consumes: per-bin masks that sum to 1 over K slots.

Model: band-split (narrow bands at low frequency) -> axial transformer over (time, band) tokens -> per-band linear
head giving K mask logits per bin, softmax over K. The slots are unlabeled; training matches them to the targets.

Targets (v3): every Slakh stem and every MoisesDB stem:trackType group (all drum tracks as one) is its own target;
MUSDB is no longer used. v2 matched MUSDB drums and bass to one slot each and scored the spare slots only by their
union against "other", so any spread of lead, pad and keys across those slots cost the same, and v2 smeared them.
Two same-class stems in one crop are separate targets too (v2 split 0 of 24 such pairs on the diagnostic).

Loss: Hungarian-matched per target. "metric" (default): (1 - recall) + (1 - purity) in the power domain, as the
evaluation scores a partition, plus a smaller L1 between masked mix magnitude and target magnitude (plain and
magnitude^0.3). "l1" is v2's loss. Unmatched slots are pushed toward zero magnitude. Data: sep_data.py windows,
remixed on the fly (see Sampler).

Resumable: writes last.pt every --ckpt_min minutes and resumes from it; stops after --hours and writes DONE.
best.pt is chosen on validation (recall + purity) / 2.
"""
import argparse
import glob
import json
import math
import multiprocessing
import os
import queue
import threading
import time

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from torch.utils.checkpoint import checkpoint

FS, NFFT, HOP = 44100, 4096, 1024
NB = NFFT // 2 + 1
QUIET_DB = (-22.0, -10.0)  # range of a lowered tonal stem, around the quiet stems of the held-out songs


def band_edges(rules=((500, 2), (1000, 4), (2000, 8), (4000, 16), (8000, 32), (16000, 64), (FS, 64))):
    hz = np.arange(NB) * FS / NFFT
    e, b = [0], 0
    for lim, w in rules:
        while b < NB and hz[b] < lim:
            b = min(b + w, NB)
            e.append(b)
    return e


def stft(x):  # x [B, n] -> complex [B, NB, T]
    return torch.stft(x, NFFT, HOP, window=torch.hann_window(NFFT, device=x.device), return_complex=True)


class Attn(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.h = h
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.o = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x):  # [S, L, d]
        S, L, d = x.shape
        q, k, v = self.qkv(self.n1(x)).view(S, L, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        x = x + self.o(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(S, L, d))
        return x + self.ff(self.n2(x))


class SepMask(nn.Module):
    def __init__(self, k=10, d=192, heads=6, layers=6, frames=260, ckpt=True, cap=0.0):
        super().__init__()
        self.k, self.ckpt, self.cap = k, ckpt, cap
        e = band_edges()
        self.nb, self.wmax = len(e) - 1, max(b - a for a, b in zip(e[:-1], e[1:]))
        idx = torch.zeros(self.nb, self.wmax, dtype=torch.long)
        valid = torch.zeros(self.nb, self.wmax, dtype=torch.bool)
        for i, (a, b) in enumerate(zip(e[:-1], e[1:])):
            idx[i, : b - a] = torch.arange(a, b)
            valid[i, : b - a] = True
        self.register_buffer("idx", idx, persistent=False)
        self.register_buffer("valid", valid, persistent=False)
        self.w_in = nn.Parameter(torch.randn(self.nb, self.wmax, d) / math.sqrt(self.wmax))
        self.b_in = nn.Parameter(torch.zeros(self.nb, d))
        self.band = nn.Parameter(torch.randn(self.nb, d) * 0.02)
        self.pos = nn.Parameter(torch.randn(frames, d) * 0.02)
        self.t_blocks = nn.ModuleList(Attn(d, heads) for _ in range(layers))
        self.b_blocks = nn.ModuleList(Attn(d, heads) for _ in range(layers))
        self.n_out = nn.LayerNorm(d)
        self.w_out = nn.Parameter(torch.randn(self.nb, d, self.wmax * k) / math.sqrt(d))
        self.b_out = nn.Parameter(torch.zeros(self.nb, self.wmax * k))

    def _blk(self, blk, x):
        return checkpoint(blk, x, use_reentrant=False) if self.ckpt and self.training else blk(x)

    def forward(self, mag):  # mag [B, NB, T] (normalised) -> mask logits [B, K, NB, T]
        B, _, T = mag.shape
        f = mag.pow(0.5).transpose(1, 2)[:, :, self.idx] * self.valid  # [B, T, nb, wmax]
        x = torch.einsum("btnw,nwd->btnd", f, self.w_in) + self.b_in + self.band + self.pos[:T, None]
        d = x.shape[-1]
        for tb, bb in zip(self.t_blocks, self.b_blocks):
            x = self._blk(tb, x.transpose(1, 2).reshape(B * self.nb, T, d)).view(B, self.nb, T, d).transpose(1, 2)
            x = self._blk(bb, x.reshape(B * T, self.nb, d)).view(B, T, self.nb, d)
        y = torch.einsum("btnd,ndo->btno", self.n_out(x), self.w_out) + self.b_out  # [B, T, nb, wmax*K]
        if self.cap:  # soft cap: softmax cannot saturate past exp(-2 cap), so an empty slot keeps a gradient
            y = self.cap * torch.tanh(y / self.cap)
        y = y.view(B, T, self.nb, self.wmax, self.k)
        out = y.new_zeros(B, T, NB, self.k)
        out[:, :, self.idx[self.valid]] = y[:, :, self.valid]
        return out.permute(0, 3, 2, 1)


def mask_logits(model, mag):
    s = mag.pow(2).mean((1, 2), keepdim=True).sqrt() + 1e-5
    return model(mag / s).float()


def masks(model, mag):
    return torch.softmax(mask_logits(model, mag), 1)


# ---------------- data ----------------

def _decode(job):
    d, npy = job
    m = json.load(open(os.path.join(d, "meta.json")))
    if npy and not os.path.exists(npy):
        g = np.stack([sf.read(os.path.join(d, f"{i}.flac"), dtype="int16")[0] for i in range(len(m["classes"]))])
        np.save(npy[:-4] + ".tmp.npy", g.reshape(len(g), m["windows"], m["length"]))
        os.replace(npy[:-4] + ".tmp.npy", npy)
    return m


def load_windows(dirs, limit=None, cache=None, workers=4):
    """-> list of (source, classes, groups int16 [G, W, L]). With cache, the FLACs are decoded once to .npy files
    there and memory-mapped (stem-level Slakh does not fit in RAM)."""
    paths = [p for r in sorted(dirs) for p in sorted(glob.glob(os.path.join(r, "*")))[:limit] if os.path.exists(os.path.join(p, "meta.json"))]
    if cache is None:
        out = []
        for d in paths:
            m = _decode((d, None))
            g = np.stack([sf.read(os.path.join(d, f"{i}.flac"), dtype="int16")[0] for i in range(len(m["classes"]))])
            out.append((m["source"], m["classes"], g.reshape(len(g), m["windows"], m["length"])))
        return out
    os.makedirs(cache, exist_ok=True)
    jobs = [(d, os.path.join(cache, os.path.basename(os.path.dirname(d)) + "__" + os.path.basename(d) + ".npy")) for d in paths]
    with multiprocessing.Pool(workers) as p:
        metas = p.map(_decode, jobs, chunksize=4)
    return [(m["source"], m["classes"], np.load(npy, mmap_mode="r")) for m, (_, npy) in zip(metas, jobs)]


def is_tonal(c):
    """Not drums, bass or untuned percussion. Slakh's Chromatic Percussion is tuned, so it counts as tonal."""
    return not c.lower().startswith(("drum", "bass", "percussion"))


def is_drums(c):
    return c.lower().startswith("drum")


class Sampler:
    """Random crops with remix augmentation. Batch: mix [B, n], targets [B, K, n], kinds [B] (source), n_targets [B].
    Every stem (Slakh) or stem:trackType group (MoisesDB) is its own target. Augmentations: random gains and drops;
    a stem swapped for a same-class stem of another track; a stem taken from another window of the same song (keeps
    the production, breaks the shared rhythm); a second instance of a class already in the mix added as its own
    target (v2 never split two same-class stems). Crops with more than K targets drop the quietest from the mix.
    quiet_p: chance a crop has one tonal stem set to QUIET_DB of the mix, also without augment, since tonal stems collapse
    at low level ("sepv3.5 proposal.md", quiet-stem diagnosis). gain_lo and swap_p default to v3's values.
    pair=(lo, hi) seconds: batches are pairs of crops of the same audio, the second starting lo..hi s later in whole STFT
    hops (capped by the window length), for cons_terms. Every random choice (stems, swaps, gains, drops, the -30 dB and
    K rules, the mix scale) is made once on the joint span, so the frames the two crops share hold the same audio; each
    crop's targets are the stems audible in that crop, and a stem under -30 dB of one crop stays in its mix untargeted.
    batch() then also returns the shifts in frames."""

    def __init__(self, data, k, seconds, moises_p=0.4, seed=0, augment=True, add_p=0.3, remix_p=0.2, gain_lo=-9.0, swap_p=0.15, quiet_p=0.0,
                 weights=None, pair=None):
        self.data, self.k, self.n, self.aug, self.add_p, self.remix_p = data, k, int(seconds * FS), augment, add_p, remix_p
        self.pair = (round(pair[0] * FS / HOP), round(pair[1] * FS / HOP)) if pair else None
        self.gain_lo, self.swap_p, self.quiet_p = gain_lo, swap_p, quiet_p
        self.rng = np.random.default_rng(seed)
        self.by_src = {}
        for i, d in enumerate(data):
            self.by_src.setdefault(d[0], []).append(i)
        self.moises_p = moises_p if len(self.by_src) > 1 else float("moises" in self.by_src)
        if weights is None and not set(self.by_src) <= {"slakh", "moises"}:  # a source other than the two: equal shares
            weights = {s: 1.0 for s in self.by_src}
        if weights is not None:  # {source: share}; without it the draw is v3's, so old crops stay reproducible
            self.srcs = [s for s in sorted(weights) if s in self.by_src and weights[s] > 0]
            w = np.array([weights[s] for s in self.srcs], float)
            self.cw = np.cumsum(w / w.sum())
        self.weights = weights
        self.by_cls = {}
        for i, (s, cls, _) in enumerate(data):
            for g, c in enumerate(cls):
                self.by_cls.setdefault((s, c), []).append((i, g))

    def crop(self, t, g, w=None, off=None, n=None):
        n = n or self.n
        x = self.data[t][2][g]
        w = self.rng.integers(x.shape[0]) if w is None else w
        off = self.rng.integers(x.shape[1] - n + 1) if off is None else off
        return x[w, off : off + n].astype(np.float32) / 32768

    def one(self, pair=False):
        """-> (mix, y, src, n_targets); with pair, ([that for each crop], shift in frames)."""
        if self.weights is None:
            src = "moises" if self.rng.random() < self.moises_p else "slakh"
        else:
            src = self.srcs[min(int(np.searchsorted(self.cw, self.rng.random())), len(self.srcs) - 1)]
        t = self.by_src[src][self.rng.integers(len(self.by_src[src]))]
        _, cls, x = self.data[t]
        cls = list(cls)
        sh = 0
        if pair:  # same-source windows share one length, so every swapped stem fits the joint span too
            hi = min(self.pair[1], (x.shape[2] - self.n) // HOP)
            sh = int(self.rng.integers(min(self.pair[0], hi), hi + 1)) if hi >= 1 else 0
        n = self.n + sh * HOP
        w, off = self.rng.integers(x.shape[1]), self.rng.integers(x.shape[2] - n + 1)
        parts = [self.crop(t, g, w, off, n) for g in range(len(cls))]
        if self.aug:
            for g, c in enumerate(cls):
                pool, r = self.by_cls[(src, c)], self.rng.random()
                if r < self.swap_p and len(pool) > 1:
                    t2, g2 = pool[self.rng.integers(len(pool))]
                    parts[g] = self.crop(t2, g2, n=n)
                elif r < self.swap_p + self.remix_p and x.shape[1] > 1:
                    parts[g] = self.crop(t, g, w=self.rng.integers(x.shape[1]), n=n)
            if self.rng.random() < self.add_p:
                cand = [c for c in set(cls) if not is_drums(c) and len(self.by_cls[(src, c)]) > 1]
                if cand:
                    c = cand[self.rng.integers(len(cand))]
                    pool = [p for p in self.by_cls[(src, c)] if p[0] != t]
                    if pool:
                        t2, g2 = pool[self.rng.integers(len(pool))]
                        parts.append(self.crop(t2, g2, n=n))
                        cls.append(c)
            parts = [p * 10 ** (self.rng.uniform(self.gain_lo, 3) / 20) for p in parts]
            if len(parts) > 2:
                keep = self.rng.random(len(parts)) > 0.15
                if keep.sum() >= 2:
                    parts, cls = [p for p, kk in zip(parts, keep) if kk], [c for c, kk in zip(cls, keep) if kk]
        if self.quiet_p and self.rng.random() < self.quiet_p:
            parts = self.lower_tonal(parts, cls)
        e = np.array([np.mean(p ** 2) for p in parts])
        act = 10 * np.log10(e / (e.sum() + 1e-12) + 1e-12) > -30  # inaudible groups are dropped from the mix
        parts, cls, e = [p for p, a in zip(parts, act) if a], [c for c, a in zip(cls, act) if a], e[act]
        if not parts or e.sum() < 1e-8:  # silent crop: draw another
            return self.one(pair)
        if len(parts) > self.k:
            top = np.argsort(-e)[: self.k]
            parts, cls = [parts[i] for i in top], [cls[i] for i in top]
        self.last_cls = cls  # class of each target row, for proxy_eval
        mix = sum(parts)
        sc = min(1.0, 0.99 / (np.abs(mix).max() + 1e-9))
        if not pair:
            y = np.zeros((self.k, self.n), np.float32)
            y[: len(parts)] = np.stack(parts) * sc
            return mix * sc, y, src, len(parts)
        rows = []
        for s0 in (0, sh * HOP):
            ps = [p[s0 : s0 + self.n] for p in parts]
            ec = np.array([np.mean(p ** 2) for p in ps])
            keep = 10 * np.log10(ec / (ec.sum() + 1e-12) + 1e-12) > -30
            if ec.sum() < 1e-8 or not keep.any():
                return self.one(pair)
            y = np.zeros((self.k, self.n), np.float32)
            y[: int(keep.sum())] = np.stack([p for p, kk in zip(ps, keep) if kk]) * sc
            rows.append((mix[s0 : s0 + self.n] * sc, y, src, int(keep.sum())))
        return rows, sh

    def lower_tonal(self, parts, cls):
        """One tonal stem with real signal in this crop -> QUIET_DB of the crop's summed stem energy."""
        e = np.array([np.mean(p ** 2) for p in parts])
        c = [i for i, name in enumerate(cls) if is_tonal(name) and e[i] > 1e-3 * e.max()]
        if not c or len(parts) < 2:
            return parts
        i = c[self.rng.integers(len(c))]
        s = 10 ** (self.rng.uniform(*QUIET_DB) / 10)
        return [p * np.sqrt(s / (1 - s) * (e.sum() - e[i]) / e[i]) if j == i else p for j, p in enumerate(parts)]

    def batch(self, b):
        if not self.pair:
            rows = [self.one() for _ in range(b)]
            return (np.stack([r[0] for r in rows]), np.stack([r[1] for r in rows]), [r[2] for r in rows], [r[3] for r in rows])
        assert b % 2 == 0, "paired batches need an even batch size"
        rows, shifts = [], []
        for _ in range(b // 2):
            rr, sh = self.one(True)
            rows += rr
            shifts.append(sh)
        return (np.stack([r[0] for r in rows]), np.stack([r[1] for r in rows]), [r[2] for r in rows], [r[3] for r in rows], shifts)


def prefetch(sampler, b, depth=6, threads=3):
    q = queue.Queue(depth)

    def work():
        while True:
            try:
                q.put(sampler.batch(b))
            except Exception as e:  # a bad crop must not kill the loader
                print("sampler error", repr(e), flush=True)

    for _ in range(threads):
        threading.Thread(target=work, daemon=True).start()
    return q


# ---------------- loss ----------------

def pair_cost(est, tgt, norm):  # est [K,F,T], tgt [G,F,T] magnitudes -> [K,G]
    c = torch.zeros(est.shape[0], tgt.shape[0], device=est.device)
    ec, tc = est.clamp_min(1e-8).pow(0.3), tgt.clamp_min(1e-8).pow(0.3)
    for g in range(tgt.shape[0]):
        c[:, g] = (est - tgt[g]).abs().mean((1, 2)) / norm[0] + (ec - tc[g]).abs().mean((1, 2)) / norm[1]
    return c


def metric_terms(M, tgt):
    """M [K,F,T] masks, tgt [G,F,T] magnitudes -> recall, purity [K,G] as k01.evaluate scores a partition: the
    energy of target g that slot k's mask passes (sum M_k^2 |T_g|^2), over the target's energy (recall) or over all
    target energy the slot passes (purity)."""
    num = torch.einsum("kft,gft->kg", M.pow(2), tgt.pow(2))
    return num / (tgt.pow(2).sum((1, 2)) + 1e-8), num / (num.sum(1, keepdim=True) + 1e-8)


def own_cost(logM, T):
    """Ownership cross-entropy for the slots logM [G,F,T] matched to targets T [G,F,T]: -sum W q_g log M_g, with q_g the
    target's share of each bin and W = sum_g P_g / E_g, so every target weighs the same however quiet. The optimum is the
    soft ideal mask, and the gradient on the logits (M - q) stays alive when a slot is empty, unlike any M^2 term."""
    P = T.pow(2)
    PE = P / (P.sum((1, 2), keepdim=True) + 1e-8)
    q = P / (P.sum(0, keepdim=True) + 1e-8)
    return -(PE.sum(0) * (q * logM).sum(0)).sum()


def count_cost(M, mag, T, r, cc, margin=3.0):
    """Wrong number of objects, in dB against the -30 dB rule to_partition uses to keep an object. A target whose matched
    slot is quieter than the target (a merge left that slot empty) and an unmatched slot loud enough to be kept (a noise
    object) both cost 1 per 10 dB. Log energy, because linear energy has no gradient on an empty slot."""
    P = mag.pow(2)
    db = lambda e: 10 * torch.log10(e / (P.sum() + 1e-8) + 1e-10)
    slot = db((M.pow(2) * P).sum((1, 2)))
    target = db(T.pow(2).sum((1, 2)))
    rest = [k for k in range(M.shape[0]) if k not in set(r)]
    missing = F.relu(target[cc] - margin - slot[r]).sum()
    extra = F.relu(slot[rest] + 30 + margin).sum() if rest else slot.sum() * 0
    return (missing + extra) / 10, slot.detach()


EDGE = 4  # frames at each end of a crop that see torch.stft's reflect padding (half a window = 2 hops), left out of cons_terms


def cons_terms(M, mag, shifts, edge=EDGE):
    """Window-position consistency. Crops 2i and 2i+1 are the same audio, the second starting shifts[i] frames later
    (Sampler pair). On the frames they share, the slots of one are matched to the slots of the other by pair_cost on the
    magnitudes they pass (Hungarian, no gradient), so slot order is free. Returns per pair: the matched pair_cost summed
    over slots (the penalty, with gradient through both crops), and the share of the shared frames' energy the matched
    slots put in different parts, 1 - sum_k sum min(M_a,k, M_b,pi(k)) |X|^2 / sum |X|^2 (no gradient; 0 = the same parts)."""
    T, ls, ds = M.shape[-1], [], []
    for i, o in enumerate(shifts):
        Ma, Mb = M[2 * i, :, :, o + edge : T - edge], M[2 * i + 1, :, :, edge : T - o - edge]
        m = mag[2 * i, :, o + edge : T - edge]
        Ea, Eb = Ma * m, Mb * m
        norm = (m.mean() + 1e-8, m.clamp_min(1e-8).pow(0.3).mean() + 1e-8)
        with torch.no_grad():
            _, p = linear_sum_assignment(pair_cost(Ea, Eb, norm).cpu().numpy())
        p = torch.from_numpy(p).to(M.device)
        Eb = Eb[p]
        ls.append(((Ea - Eb).abs().mean((1, 2)) / norm[0]
                   + (Ea.clamp_min(1e-8).pow(0.3) - Eb.clamp_min(1e-8).pow(0.3)).abs().mean((1, 2)) / norm[1]).sum())
        with torch.no_grad():
            P = m.pow(2)
            ds.append(float(1 - (torch.minimum(Ma, Mb[p]) * P).sum() / (P.sum() + 1e-8)))
    return torch.stack(ls), ds


def losses(model, mix, y, kinds, ng, loss="metric", l1_w=0.5, count_w=0.0, quiet_w=0.25, own_w=0.0, spare_w=1.0, shifts=None, cons_w=0.0):
    """loss "l1": v2's magnitude L1 (plain + compressed). "metric": l1_w * that + (1 - recall) + (1 - purity) per
    target. Targets quieter than -20 dB of the crop weigh quiet_w in the metric term, as the evaluation ignores them.
    "own": own_cost. count_w adds count_cost, in place of the L1 that pushes unmatched slots to zero. All match slots to
    targets by -(recall + purity), whatever the loss. Returns (loss, stats): per-source loss; matched recall and purity of
    the audible targets; own = audible targets whose matched slot is also their best one, with recall above 0.1;
    extra = kept unmatched slots per crop; n_err = |kept slots - targets| per crop; own_q = own among audible targets
    under -12 dB of the crop, absent when a batch has none. own_w adds own_cost to "metric": a slot the metric has left empty gets almost no
    gradient from it (2.8% of an owned slot's on held-out crops), and own_cost keeps one alive.
    shifts (a paired batch): cons_terms is logged as cons (mean penalty per pair), cons_d (disagreement share) and shift
    (frames), and cons_w times the mean penalty per pair is added to the loss."""
    X = stft(mix)
    mag = X.abs()
    lg = mask_logits(model, mag)  # [B,K,F,T]
    with torch.autocast("cuda", enabled=False):  # power sums over a window overflow fp16
        tot, stats = _losses(model, lg, mag, y, kinds, ng, loss, l1_w, count_w, quiet_w, own_w, spare_w)
        if shifts:
            cl, cd = cons_terms(torch.softmax(lg, 1), mag, shifts)
            stats["cons"], stats["cons_d"], stats["shift"] = cl.mean().item(), float(np.mean(cd)), float(np.mean(shifts))
            if cons_w:
                tot = tot + cons_w * cl.mean()
        return tot, stats


def _losses(model, lg, mag, y, kinds, ng, loss, l1_w, count_w, quiet_w=0.25, own_w=0.0, spare_w=1.0):
    M, logM = torch.softmax(lg, 1), F.log_softmax(lg, 1)
    est = M * mag[:, None]
    tgt = stft(y.flatten(0, 1)).abs().view(y.shape[0], y.shape[1], NB, -1)
    tot, stats, recs, purs, owns, owns_q, extras, errs = 0.0, {}, [], [], [], [], [], []
    for b in range(M.shape[0]):
        norm = (mag[b].mean() + 1e-8, mag[b].clamp_min(1e-8).pow(0.3).mean() + 1e-8)
        T = tgt[b, : ng[b]]
        rec, pur = metric_terms(M[b], T)
        e = T.pow(2).sum((1, 2))
        db = 10 * torch.log10(e / (e.sum() + 1e-8) + 1e-12)
        audible = db > -20
        r, cc = linear_sum_assignment(-(rec + pur).detach().cpu().numpy())
        rest = [k for k in range(model.k) if k not in set(r)]
        zero = torch.zeros_like(mag[b])[None]
        if loss == "own":
            l = own_cost(logM[b, r], T[cc])
        elif loss == "l1snr":  # Banquet's log-ratio loss on magnitudes, 1 per 10 dB; spare slots still pushed to zero
            eps = 1e-4 * mag[b].sum()
            l = ((10 * torch.log10((est[b, r] - T[cc]).abs().sum((1, 2)) + eps) - 10 * torch.log10(T[cc].abs().sum((1, 2)) + eps)) / 10).sum()
            if own_w:
                l = l + own_w * own_cost(logM[b, r], T[cc])
            if not count_w and rest:
                l = l + spare_w * l1_w * pair_cost(est[b, rest], zero, norm).sum()
        else:
            c = pair_cost(est[b], T, norm)
            w0 = 1.0
            if loss == "metric":
                c = l1_w * c + (2 - rec - pur) * torch.where(audible, 1.0, quiet_w)
                w0 = l1_w
            l = c[r, cc].sum()
            if own_w:
                l = l + own_w * own_cost(logM[b, r], T[cc])
            if not count_w and rest:
                l = l + spare_w * w0 * pair_cost(est[b, rest], zero, norm).sum()
        cnt, slot = count_cost(M[b], mag[b], T, r, cc)
        if count_w:
            l = l + count_w * cnt
        a = audible[cc].cpu().numpy()
        recs += rec[r, cc].detach().cpu().numpy()[a].tolist()
        purs += pur[r, cc].detach().cpu().numpy()[a].tolist()
        best = rec.argmax(0)[cc].cpu().numpy()
        held = (best == r) & (rec[r, cc].detach().cpu().numpy() > 0.1)
        owns += held[a].tolist()
        owns_q += held[a & (db[cc].cpu().numpy() < -12)].tolist()
        extras.append(float((slot[rest] > -30).sum()) if rest else 0.0)
        errs.append(abs(float((slot > -30).sum()) - float(ng[b])))
        stats.setdefault(kinds[b], []).append(l.item())
        tot = tot + l
    stats = {k: float(np.mean(v)) for k, v in stats.items()}
    stats["rec"], stats["pur"] = float(np.mean(recs)) if recs else 0.0, float(np.mean(purs)) if purs else 0.0
    stats["own"], stats["extra"], stats["n_err"] = float(np.mean(owns)) if owns else 0.0, float(np.mean(extras)), float(np.mean(errs))
    if owns_q:
        stats["own_q"] = float(np.mean(owns_q))
    return tot / M.shape[0], stats


# ---------------- train ----------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", nargs="+", required=True)
    ap.add_argument("--val", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache", default=None, help="decode the window FLACs here once and memory-map them")
    ap.add_argument("--hours", type=float, default=8.0)
    ap.add_argument("--bsz", type=int, default=8)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--d", type=int, default=192)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--seconds", type=float, default=6.0)
    ap.add_argument("--moises_p", type=float, default=0.4)
    ap.add_argument("--add_p", type=float, default=0.3)
    ap.add_argument("--remix_p", type=float, default=0.2)
    ap.add_argument("--loss", choices=["metric", "l1", "own", "l1snr"], default="metric")
    ap.add_argument("--cap", type=float, default=0.0, help="soft cap on mask logits (cap * tanh(logit / cap)); 0 = none")
    ap.add_argument("--heads", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0, help="weight init and training-sampler seed")
    ap.add_argument("--save_at", type=int, nargs="*", default=[], help="also save step_N.pt at these steps")
    ap.add_argument("--l1_w", type=float, default=0.5)
    ap.add_argument("--count_w", type=float, default=0.0, help="weight of the wrong-number-of-objects term")
    ap.add_argument("--gain_lo", type=float, default=-9.0, help="lowest per-stem training gain, dB")
    ap.add_argument("--swap_p", type=float, default=0.15, help="chance a stem is swapped for a same-class stem of another track")
    ap.add_argument("--quiet_p", type=float, default=0.0, help="chance a training crop has one tonal stem at QUIET_DB")
    ap.add_argument("--quiet_w", type=float, default=0.25, help="metric weight of targets under -20 dB")
    ap.add_argument("--own_w", type=float, default=0.0, help="weight of own_cost added to the metric loss")
    ap.add_argument("--spare_w", type=float, default=1.0, help="multiplies the L1 that pushes unmatched slots to zero (the fragmentation guard)")
    ap.add_argument("--shrink", type=float, default=1.0, help="with --init: weights = shrink * init + (1 - shrink) * fresh ones")
    ap.add_argument("--fixed_steps", action="store_true", help="LR schedule follows step / max_steps rather than time, so arms compare at one step count")
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--fixed_crops", type=int, default=0, help="overfit test: train and validate on this many fixed crops, no augmentation")
    ap.add_argument("--amp", choices=["fp16", "bf16"], default="fp16")
    ap.add_argument("--threads", type=int, default=3, help="sampler threads")
    ap.add_argument("--val_every", type=int, default=1000)
    ap.add_argument("--ckpt_min", type=float, default=10.0)
    ap.add_argument("--stall_min", type=float, default=20.0, help="exit if no training step for this long")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--max_steps", type=int, default=None)
    ap.add_argument("--src_w", nargs="*", default=[], help="training share per source, e.g. synth=0.3 moises=0.4 slakh=0.3; default: --moises_p")
    ap.add_argument("--session_h", type=float, default=0.0, help="end this session after this many hours with last.pt saved and no DONE, so a later run resumes")
    ap.add_argument("--init", default=None, help="checkpoint to start from; extra slots copy existing slots' heads")
    ap.add_argument("--pair", type=float, nargs=2, default=None, metavar=("LO", "HI"),
                    help="train on pairs of crops of the same audio, the second LO..HI s later (Sampler pair); cons_terms is logged")
    ap.add_argument("--cons_w", type=float, default=0.0, help="with --pair: weight of the window-position consistency penalty")
    a = ap.parse_args()
    assert not a.cons_w or a.pair, "--cons_w needs --pair"
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    amp = torch.float16 if a.amp == "fp16" else torch.bfloat16
    os.makedirs(a.out, exist_ok=True)
    if os.path.exists(os.path.join(a.out, "DONE")):
        print("already done")
        return
    t0 = time.time()
    tr = load_windows(a.train, a.limit, a.cache and os.path.join(a.cache, "train"))
    va = load_windows(a.val, a.limit, a.cache and os.path.join(a.cache, "val"))
    print(f"loaded {len(tr)} train / {len(va)} val tracks in {time.time() - t0:.0f}s; "
          f"{sum(d[2].nbytes for d in tr) / 1e9:.1f} GB", flush=True)
    frames = int(a.seconds * FS) // HOP + 1
    torch.manual_seed(a.seed)
    model = SepMask(k=a.k, d=a.d, heads=a.heads, layers=a.layers, frames=frames, cap=a.cap).to(dev)
    print("params", sum(p.numel() for p in model.parameters()) / 1e6, "M", flush=True)
    if a.init and not os.path.exists(os.path.join(a.out, "last.pt")):
        src = torch.load(a.init, map_location="cpu")["model"]
        own = model.state_dict()
        for name in ("w_out", "b_out"):  # [..., wmax*K]: copy slot heads, cycling old slots into the new ones
            old = src[name].view(*src[name].shape[:-1], model.wmax, -1)
            ko = old.shape[-1]
            new = old[..., [i % ko for i in range(a.k)]].clone()
            new[..., ko:] += 0.01 * torch.randn_like(new[..., ko:]) * old.std()
            src[name] = new.reshape(own[name].shape)
        model.load_state_dict(src)
        if a.shrink < 1.0:
            fresh = SepMask(k=a.k, d=a.d, heads=a.heads, layers=a.layers, frames=frames, cap=a.cap).state_dict()
            model.load_state_dict({k: a.shrink * v.to(dev) + (1 - a.shrink) * fresh[k].to(dev) for k, v in model.state_dict().items()})
        print("initialised from", a.init, flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    scaler = torch.amp.GradScaler(enabled=dev == "cuda" and amp == torch.float16)
    step, used, best = 0, 0.0, -9.0
    ck = os.path.join(a.out, "last.pt")
    if os.path.exists(ck):
        st = torch.load(ck, map_location=dev)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"])
        if "scaler" in st:
            scaler.load_state_dict(st["scaler"])
        step, used, best = st["step"], st["used_s"], st.get("best", best)
        print("resumed at step", step, flush=True)
    low_batches = []
    if a.fixed_crops:
        fixed = Sampler(tr, a.k, a.seconds, a.moises_p, seed=54321, augment=False)
        val_batches = [fixed.batch(a.bsz) for _ in range(a.fixed_crops // a.bsz)]
    else:
        q = prefetch(Sampler(tr, a.k, a.seconds, a.moises_p, seed=step + 1000003 * a.seed, add_p=a.add_p, remix_p=a.remix_p, gain_lo=a.gain_lo, swap_p=a.swap_p,
                             quiet_p=a.quiet_p, weights={s.split("=")[0]: float(s.split("=")[1]) for s in a.src_w} or None, pair=a.pair),
                     a.bsz, threads=a.threads)
        vas = Sampler(va, a.k, a.seconds, a.moises_p, seed=12345, augment=False)
        val_batches = [vas.batch(a.bsz) for _ in range(12 if not a.limit else 2)]
        vlow = Sampler(va, a.k, a.seconds, a.moises_p, seed=54321, augment=False, quiet_p=1.0)
        low_batches = [vlow.batch(a.bsz) for _ in range(12 if not a.limit else 2)]
    pair_batches = []
    if a.pair and not a.fixed_crops:  # natural validation pairs, the same for every arm: cons and cons_d logged as pair_*
        vpair = Sampler(va, a.k, a.seconds, a.moises_p, seed=24680, augment=False, pair=a.pair)
        pair_batches = [vpair.batch(a.bsz) for _ in range(12 if not a.limit else 2)]
    budget, t_start, t_ck = a.hours * 3600, time.time() - used, time.time()
    t_session = time.time()
    log = open(os.path.join(a.out, "log.jsonl"), "a")
    last = [time.time()]

    def watchdog():  # a stalled loader or GPU must end the run, not idle out the session
        while True:
            time.sleep(60)
            if time.time() - last[0] > a.stall_min * 60:
                print(f"STALL: no step for {a.stall_min} min, exiting", flush=True)
                os._exit(3)

    threading.Thread(target=watchdog, daemon=True).start()

    def save(path, extra=None):
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(), "step": step,
                    "used_s": time.time() - t_start, "best": best, "args": vars(a), **(extra or {})}, path + ".tmp")
        os.replace(path + ".tmp", path)

    def validate():
        nonlocal best
        model.eval()
        vl = {}
        with torch.no_grad(), torch.autocast("cuda", dtype=amp, enabled=dev == "cuda"):
            for m_, y_, k_, n_ in val_batches:
                _, p = losses(model, torch.from_numpy(m_).to(dev), torch.from_numpy(y_).to(dev), k_, n_, a.loss, a.l1_w, a.count_w, a.quiet_w, a.own_w, a.spare_w)
                for kk, v in p.items():
                    vl.setdefault(kk, []).append(v)
            for m_, y_, k_, n_ in low_batches:
                _, p = losses(model, torch.from_numpy(m_).to(dev), torch.from_numpy(y_).to(dev), k_, n_, a.loss, a.l1_w, a.count_w, a.quiet_w, a.own_w, a.spare_w)
                for kk, v in p.items():
                    vl.setdefault("low_" + kk, []).append(v)
            for m_, y_, k_, n_, s_ in pair_batches:
                _, p = losses(model, torch.from_numpy(m_).to(dev), torch.from_numpy(y_).to(dev), k_, n_, a.loss, a.l1_w, a.count_w, a.quiet_w, a.own_w, a.spare_w, s_)
                for kk in ("cons", "cons_d"):
                    vl.setdefault("pair_" + kk, []).append(p[kk])
        model.train()
        vl = {k: float(np.mean(v)) for k, v in vl.items()}
        # chosen on how many stems have their own object, less noise objects, with floors under recall and purity;
        # (recall + purity) / 2 picked a checkpoint that merges
        own = (vl["own"] + vl["low_own_q"]) / 2 if "low_own_q" in vl else vl["own"]  # natural crops and a tonal stem lowered, equally
        v = own - 0.05 * vl["extra"] - (vl["rec"] < 0.40) - (vl["pur"] < 0.65)
        print(f"VAL step {step} {vl} score {v:.4f}", flush=True)
        log.write(json.dumps({"step": step, "hours": used / 3600, "val": vl, "score": v}) + "\n"); log.flush()
        if v > best:
            best = v
            torch.save({"model": model.state_dict(), "step": step, "args": vars(a), "val": vl}, os.path.join(a.out, "best.pt"))
        last[0] = time.time()

    if a.fixed_crops and step == 0:
        validate()
    bad = 0
    while True:
        used = time.time() - t_start
        if a.session_h and time.time() - t_session > a.session_h * 3600 and not (a.max_steps and step >= a.max_steps):
            save(ck)
            print("session end", step, flush=True)
            return
        if used > budget or (a.max_steps and step >= a.max_steps):
            break
        lr = a.lr * min(1.0, (step + 1) / a.warmup) * (0.5 * (1 + math.cos(math.pi * (step / a.max_steps if a.fixed_steps else used / budget))) * 0.95 + 0.05)
        for g in opt.param_groups:
            g["lr"] = lr
        bt = val_batches[step % len(val_batches)] if a.fixed_crops else q.get()
        mix, y, kinds, ng = bt[:4]
        mix, y = torch.from_numpy(mix).to(dev), torch.from_numpy(y).to(dev)
        with torch.autocast("cuda", dtype=amp, enabled=dev == "cuda"):
            loss, parts = losses(model, mix, y, kinds, ng, a.loss, a.l1_w, a.count_w, a.quiet_w, a.own_w, a.spare_w, bt[4] if len(bt) > 4 else None, a.cons_w)
        if not torch.isfinite(loss):
            bad += 1
            if bad >= 50:
                print("NAN: 50 non-finite losses in a row, exiting", flush=True)
                save(ck); os._exit(4)
            continue
        bad = 0
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        step += 1
        last[0] = time.time()
        if step % 50 == 0:
            mem = f" peak {torch.cuda.max_memory_allocated() / 2 ** 30:.2f}GiB" if dev == "cuda" else ""
            print(f"step {step} loss {loss.item():.4f} {parts} lr {lr:.2e} {used / 3600:.2f}h{mem}", flush=True)
        if step % a.val_every == 0 or (a.max_steps and step == a.max_steps):
            validate()
        if step in a.save_at:
            torch.save({"model": model.state_dict(), "step": step, "args": vars(a)}, os.path.join(a.out, f"step_{step}.pt"))
        if time.time() - t_ck > a.ckpt_min * 60:
            save(ck)
            t_ck = time.time()
    save(ck)
    torch.save({"model": model.state_dict(), "step": step, "args": vars(a)}, os.path.join(a.out, "final.pt"))
    open(os.path.join(a.out, "DONE"), "w").write(f"{step}\n")
    print("done", step, flush=True)


if __name__ == "__main__":
    main()
