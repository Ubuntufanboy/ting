"""Prompted separator, proxy test ("prompted separator.md"). The prompt is an input: a clip of the wanted instrument,
from elsewhere in the same song or from a bank of stems from other songs. Out come one mask per prompt plus one for
"everything else", a softmax per bin, so outputs compete for every bin and sum to the mixture.

PromptSep: SepMask's band split, embedding and axial blocks. A prompt clip (RMS-normalised) goes through the shared
embedding and the first `join` blocks, is averaged over time per band, and gets one shared prompt marker. Prompt
vectors and a learned residual vector are prepended as extra time positions in every band; the remaining blocks run on
the joint sequence (unused prompt slots masked as keys). Head: per-bin keys from the mixture features dotted with a
per-band projection of each final prompt token. Prompt slots carry no index embedding, so the model is equivariant to
prompt order.

PromptSampler: Sampler's mixing and augmentation with each part's identity tracked (track, group, window) and the
same song excluded from swap / second-instance pools (MoisesDB L and R are one song); families in drop_fams are left
out of every mix. With prompts: 1..nmax per crop, each same-song (that stem, another window where it plays; target the
stem) or bank (a same-label stem of another song; target every part of that label), absent_p of them for something
not in the crop (target silence). Without prompts it yields Sampler's batch, so the slot arm hears the same mixes.

  python -m pal.promptsep train --arch slot|prompt --train DIR... --val DIR... --cache DIR --out DIR [...]
  python -m pal.promptsep eval --val DIR... --bank DIR... --cache DIR --ckpt NAME PATH ... --out res.json
  python -m pal.promptsep act --dirs DIR... --cache DIR --out act.npz      (window levels, once per split)
"""
import argparse
import glob
import json
import math
import multiprocessing
import os
import threading
import time
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .sepmask import (EDGE, FS, HOP, NB, NFFT, SepMask, Sampler, _decode, band_edges, is_drums, losses as slot_losses, mask_logits,
                      metric_terms, own_cost, prefetch, stft)
from .switch_diag import family

SEEN = ("guitar", "keys", "strings", "synth")
WIN_DB, CROP_DB = -40.0, -45.0  # a prompt window must play above this (dBFS RMS), and the cut clip too


# ---------------- data ----------------

def cache_paths(dirs, limit, cache):
    paths = [p for r in sorted(dirs) for p in sorted(glob.glob(os.path.join(r, "*")))[:limit] if os.path.exists(os.path.join(p, "meta.json"))]
    return [(d, os.path.join(cache, os.path.basename(os.path.dirname(d)) + "__" + os.path.basename(d) + ".npy")) for d in paths]


def load_named(dirs, limit=None, cache=None, workers=4):
    """sepmask.load_windows with the same cache files, plus track names. -> (data, names)."""
    os.makedirs(cache, exist_ok=True)
    jobs = cache_paths(dirs, limit, cache)
    with multiprocessing.Pool(workers) as p:
        metas = p.map(_decode, jobs, chunksize=4)
    return [(m["source"], m["classes"], np.load(npy, mmap_mode="r")) for m, (_, npy) in zip(metas, jobs)], [os.path.basename(d) for d, _ in jobs]


def song_of(name):
    return name.rsplit("_", 1)[0] if name.startswith("moises_") else name


def _act_one(npy):
    x = np.load(npy, mmap_mode="r")
    out = np.empty(x.shape[:2], np.float32)
    for g in range(x.shape[0]):
        for w in range(x.shape[1]):
            s = x[g, w].astype(np.float32) / 32768
            out[g, w] = 10 * np.log10(np.mean(s * s) + 1e-12)
    return out


def activity(dirs, limit, cache, workers=4):
    """-> {track name: [G, W] window RMS in dBFS}."""
    jobs = cache_paths(dirs, limit, cache)
    with multiprocessing.Pool(workers) as p:
        a = p.map(_act_one, [n for _, n in jobs], chunksize=4)
    return {os.path.basename(d): x for (d, _), x in zip(jobs, a)}


class Library:
    """Stems to cut prompt clips from: (data, names) plus window levels; drop_fams never offered."""

    def __init__(self, data, names, act, drop_fams=()):
        self.data, self.names = data, names
        self.song = [song_of(n) for n in names]
        self.act = [act[n] for n in names]
        self.keep = [[g for g, c in enumerate(cls) if family(c) not in drop_fams] for _, cls, _ in data]
        self.by_cls = {}
        for i, (s, cls, _) in enumerate(data):
            for g in self.keep[i]:
                self.by_cls.setdefault((s, cls[g]), []).append((i, g))
        self.labels = sorted(self.by_cls)

    def pick(self, rng, src, c, exclude_songs, tries=12):
        pool = self.by_cls.get((src, c), [])
        for _ in range(tries if pool else 0):
            t, g = pool[rng.integers(len(pool))]
            if self.song[t] not in exclude_songs:
                return t, g
        return None

    def clip(self, rng, t, g, n, avoid_w=None):
        """A clip of n samples of stem (t, g) from a window other than avoid_w where it plays; None if there is none."""
        a = self.act[t][g]
        ws = [w for w in range(len(a)) if w != avoid_w and a[w] > WIN_DB]
        if not ws:
            return None
        x = self.data[t][2][g]
        w = ws[rng.integers(len(ws))]
        for _ in range(4):
            off = rng.integers(x.shape[1] - n + 1)
            s = x[w, off:off + n].astype(np.float32) / 32768
            if 10 * np.log10(np.mean(s * s) + 1e-12) > CROP_DB:
                return s
        return None


class PromptSampler(Sampler):
    def __init__(self, lib, k, seconds, moises_p=0.4, seed=0, augment=True, prompts=True, bank=None, nmax=4, pseconds=4.0, absent_p=0.15,
                 bank_p=0.5, drop_fams=(), add_p=0.3, remix_p=0.2, gain_lo=-9.0, swap_p=0.15):
        super().__init__(lib.data, k, seconds, moises_p, seed, augment, add_p, remix_p, gain_lo, swap_p)
        self.lib, self.bank = lib, bank or lib
        self.prompts, self.nmax, self.np_, self.absent_p, self.bank_p = prompts, nmax, int(pseconds * FS), absent_p, bank_p
        self.drop_fams = tuple(drop_fams)
        self.by_src = {}
        for i, d in enumerate(lib.data):
            if lib.keep[i]:
                self.by_src.setdefault(d[0], []).append(i)
        self.stats = Counter()

    def cut(self, t, g, n, w=None, off=None):
        x = self.data[t][2][g]
        w = int(self.rng.integers(x.shape[0])) if w is None else w
        off = self.rng.integers(x.shape[1] - n + 1) if off is None else off
        return x[w, off:off + n].astype(np.float32) / 32768, w

    def crop_parts(self):
        """-> (src, t, w, parts [list of n-sample arrays], labels, ids [(track, group, window)]), after augmentation and
        the -30 dB and K rules; None for a silent crop."""
        rng, lib = self.rng, self.lib
        if self.weights is None:
            src = "moises" if rng.random() < self.moises_p else "slakh"
        else:
            src = self.srcs[min(int(np.searchsorted(self.cw, rng.random())), len(self.srcs) - 1)]
        t = self.by_src[src][rng.integers(len(self.by_src[src]))]
        _, cls, x = self.data[t]
        n, gs = self.n, lib.keep[t]
        w, off = int(rng.integers(x.shape[1])), rng.integers(x.shape[2] - n + 1)
        parts = [self.cut(t, g, n, w, off)[0] for g in gs]
        ids, labs = [(t, g, w) for g in gs], [cls[g] for g in gs]
        here = {lib.song[t]}
        if self.aug:
            for j, c in enumerate(list(labs)):
                r = rng.random()
                if r < self.swap_p:
                    p2 = lib.pick(rng, src, c, here)
                    if p2:
                        parts[j], w2 = self.cut(*p2, n)
                        ids[j] = (*p2, w2)
                        here.add(lib.song[p2[0]])  # no later swap or added instance from that song either
                elif r < self.swap_p + self.remix_p and x.shape[1] > 1:
                    w2 = int(rng.integers(x.shape[1]))
                    parts[j] = self.cut(t, gs[j], n, w2)[0]
                    ids[j] = (t, gs[j], w2)
            if rng.random() < self.add_p:
                cand = sorted(c for c in set(labs) if not is_drums(c))
                if cand:
                    c = cand[rng.integers(len(cand))]
                    p2 = lib.pick(rng, src, c, here)
                    if p2:
                        a, w2 = self.cut(*p2, n)
                        parts.append(a); ids.append((*p2, w2)); labs.append(c)
            parts = [p * 10 ** (rng.uniform(self.gain_lo, 3) / 20) for p in parts]
            if len(parts) > 2:
                keep = rng.random(len(parts)) > 0.15
                if keep.sum() >= 2:
                    parts, labs, ids = [p for p, kk in zip(parts, keep) if kk], [c for c, kk in zip(labs, keep) if kk], [d for d, kk in zip(ids, keep) if kk]
        e = np.array([np.mean(p ** 2) for p in parts]) if parts else np.zeros(0)
        act = 10 * np.log10(e / (e.sum() + 1e-12) + 1e-12) > -30
        parts, labs, ids, e = [p for p, a in zip(parts, act) if a], [c for c, a in zip(labs, act) if a], [d for d, a in zip(ids, act) if a], e[act]
        if not parts or e.sum() < 1e-8:
            return None
        if len(parts) > self.k:
            top = np.argsort(-e)[: self.k]
            parts, labs, ids = [parts[i] for i in top], [labs[i] for i in top], [ids[i] for i in top]
        return src, t, w, parts, labs, ids

    def absent(self, src, t, labs, ids, kind):
        rng = self.rng
        if kind == "absent_same":
            here = {(a, b) for a, b, _ in ids}
            cand = [g for g in self.lib.keep[t] if (t, g) not in here]
            for _ in range(4 if cand else 0):
                a = self.lib.clip(rng, t, cand[rng.integers(len(cand))], self.np_)
                if a is not None:
                    return a
            return None
        fams = {family(c) for c in labs} | set(self.drop_fams) | {"winds"}
        cand = [c for s, c in self.bank.labels if s == src and family(c) not in fams]
        for _ in range(4 if cand else 0):
            p2 = self.bank.pick(rng, src, cand[rng.integers(len(cand))], {self.lib.song[t]})
            a = self.bank.clip(rng, *p2, self.np_) if p2 else None
            if a is not None:
                return a
        return None

    def plan_prompts(self, src, t, parts, labs, ids):
        """-> [(clip, members, kind)] in random order."""
        rng = self.rng
        e = np.array([np.mean(p ** 2) for p in parts])
        db = 10 * np.log10(e / e.sum() + 1e-12)
        claimed = [False] * len(parts)
        out = []
        for _ in range(int(rng.integers(1, self.nmax + 1))):
            if rng.random() < self.absent_p:
                kind = "absent_same" if rng.random() < 0.5 else "absent_bank"
                a = self.absent(src, t, labs, ids, kind)
                self.stats[kind + ("" if a is not None else "_none")] += 1
                if a is not None:
                    out.append((a, [], kind))
                continue
            cand = [j for j in range(len(parts)) if not claimed[j] and db[j] > -25]
            if not cand:
                break
            j = cand[rng.integers(len(cand))]
            want = "bank" if rng.random() < self.bank_p else "same"
            for kind in (want, "same" if want == "bank" else "bank"):
                if kind == "same":
                    tj, gj, wj = ids[j]
                    a = self.lib.clip(rng, tj, gj, self.np_, avoid_w=wj)
                    mem = [j]
                else:
                    mem = [i for i in range(len(parts)) if labs[i] == labs[j]]
                    if any(claimed[i] for i in mem):
                        continue
                    p2 = self.bank.pick(rng, src, labs[j], {self.lib.song[ids[i][0]] for i in mem} | {self.lib.song[t]})
                    a = self.bank.clip(rng, *p2, self.np_) if p2 else None
                if a is not None:
                    for i in mem:
                        claimed[i] = True
                    out.append((a, mem, kind))
                    self.stats[kind + ("" if kind == want else "_fallback")] += 1
                    break
            else:
                self.stats["none"] += 1
        return [out[i] for i in rng.permutation(len(out))]

    def one_p(self):
        while True:
            c = self.crop_parts()
            if c is None:
                continue
            src, t, w, parts, labs, ids = c
            pl = self.plan_prompts(src, t, parts, labs, ids) if self.prompts else []
            if self.prompts and not pl:
                continue
            mix = sum(parts)
            sc = min(1.0, 0.99 / (np.abs(mix).max() + 1e-9))
            return mix * sc, [p * sc for p in parts], labs, ids, src, pl

    def batch(self, b):
        if not self.prompts:
            rows = []
            for _ in range(b):
                mix, parts, labs, _, src, _ = self.one_p()
                y = np.zeros((self.k, self.n), np.float32)
                y[: len(parts)] = np.stack(parts)
                rows.append((mix, y, src, len(parts)))
            return (np.stack([r[0] for r in rows]), np.stack([r[1] for r in rows]), [r[2] for r in rows], [r[3] for r in rows])
        P = self.nmax + 1
        mix = np.zeros((b, self.n), np.float32)
        tg = np.zeros((b, P, self.n), np.float32)
        pr = np.zeros((b, self.nmax, self.np_), np.float32)
        pv = np.zeros((b, self.nmax), bool)
        pres = np.zeros((b, P), bool)
        kinds, pk = [], []
        for i in range(b):
            m, parts, labs, ids, src, pl = self.one_p()
            mix[i] = m
            used = set()
            for j, (a, mem, kind) in enumerate(pl):
                pr[i, j], pv[i, j] = a, True
                if mem:
                    tg[i, j] = sum(parts[q] for q in mem)
                    pres[i, j] = True
                    used |= set(mem)
            rest = [parts[q] for q in range(len(parts)) if q not in used]
            if rest:
                tg[i, -1] = sum(rest)
                pres[i, -1] = np.mean(tg[i, -1] ** 2) > 1e-10
            kinds.append(src)
            pk.append([kind for _, _, kind in pl])
        return mix, tg, pr, pv, pres, kinds, pk


# ---------------- model ----------------

class PAttn(nn.Module):
    """sepmask.Attn with an optional key mask [S, L] (True = attended)."""

    def __init__(self, d, h):
        super().__init__()
        self.h = h
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.o = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x, mask=None):
        S, L, d = x.shape
        q, k, v = self.qkv(self.n1(x)).view(S, L, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        am = None if mask is None else mask[:, None, None, :]
        x = x + self.o(F.scaled_dot_product_attention(q, k, v, attn_mask=am).transpose(1, 2).reshape(S, L, d))
        return x + self.ff(self.n2(x))


class PromptSep(nn.Module):
    def __init__(self, d=96, heads=6, layers=3, frames=260, nmax=4, dk=16, join=1, ckpt=True):
        super().__init__()
        assert 1 <= join < layers
        self.nmax, self.dk, self.join, self.ckpt = nmax, dk, join, ckpt
        self.k = nmax + 1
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
        self.t_blocks = nn.ModuleList(PAttn(d, heads) for _ in range(layers))
        self.b_blocks = nn.ModuleList(PAttn(d, heads) for _ in range(layers))
        self.pmark = nn.Parameter(torch.randn(d) * 0.02)
        self.res = nn.Parameter(torch.randn(self.nb, d) * 0.02)
        self.n_out, self.n_p = nn.LayerNorm(d), nn.LayerNorm(d)
        self.w_key = nn.Parameter(torch.randn(self.nb, d, self.wmax * dk) / math.sqrt(d))
        self.b_key = nn.Parameter(torch.zeros(self.nb, self.wmax * dk))
        self.w_q = nn.Parameter(torch.randn(self.nb, d, dk) / math.sqrt(d))
        self.b_q = nn.Parameter(torch.zeros(self.nb, dk))

    def _blk(self, blk, x, mask=None):
        if self.ckpt and self.training:
            return checkpoint(blk, x, mask, use_reentrant=False)
        return blk(x, mask)

    def embed(self, mag):  # [B, NB, T] normalised -> [B, T, nb, d]
        T = mag.shape[-1]
        f = mag.pow(0.5).transpose(1, 2)[:, :, self.idx] * self.valid
        return torch.einsum("btnw,nwd->btnd", f, self.w_in) + self.b_in + self.band + self.pos[:T, None]

    def layer(self, i, x, mask=None):  # x [B, L, nb, d]; mask [B, L] over time positions
        B, L, nb, d = x.shape
        m = None if mask is None else mask[:, None, :].expand(B, nb, L).reshape(B * nb, L)
        x = self._blk(self.t_blocks[i], x.transpose(1, 2).reshape(B * nb, L, d), m).view(B, nb, L, d).transpose(1, 2)
        return self._blk(self.b_blocks[i], x.reshape(B * L, nb, d)).view(B, L, nb, d)

    def forward(self, mag, pmag, pidx, pvalid):
        """mag [B, NB, T] mixture, pmag [Np, NB, Tp] prompt clips (both normalised), pidx [Np] flat slot b * nmax + j of
        each clip, pvalid [B, nmax] -> logits [B, nmax + 1, NB, T] (last = everything else; unused slots not masked here)."""
        B, _, T = mag.shape
        x = self.embed(mag)
        p = self.embed(pmag)
        for i in range(self.join):
            x, p = self.layer(i, x), self.layer(i, p)
        pv = p[:, EDGE:-EDGE].mean(1)  # [Np, nb, d]
        d = pv.shape[-1]
        slots = torch.zeros(B * self.nmax, self.nb, d, dtype=pv.dtype, device=pv.device).index_put((pidx,), pv)
        slots = slots.view(B, self.nmax, self.nb, d) + self.pmark
        z = torch.cat([slots, self.res.to(slots.dtype).expand(B, 1, self.nb, d), x.to(slots.dtype)], 1)
        mask = torch.cat([pvalid, pvalid.new_ones(B, 1 + T)], 1)
        for i in range(self.join, len(self.t_blocks)):
            z = self.layer(i, z, mask)
        P = self.nmax + 1
        u = torch.einsum("bpnd,ndc->bpnc", self.n_p(z[:, :P]), self.w_q) + self.b_q
        kf = (torch.einsum("btnd,ndo->btno", self.n_out(z[:, P:]), self.w_key) + self.b_key).view(B, T, self.nb, self.wmax, self.dk)
        y = torch.einsum("btnwc,bpnc->bptnw", kf, u) / math.sqrt(self.dk)
        out = y.new_zeros(B, P, T, NB)
        out[:, :, :, self.idx[self.valid]] = y[:, :, :, self.valid]
        return out.permute(0, 1, 3, 2)


def rms_norm(mag):
    return mag / (mag.pow(2).mean((1, 2), keepdim=True).sqrt() + 1e-5)


def p_logits(model, mag, pmag, pidx, pvalid):
    lg = model(rms_norm(mag), rms_norm(pmag), pidx, pvalid).float()
    keep = torch.cat([pvalid, pvalid.new_ones(pvalid.shape[0], 1)], 1)
    return lg.masked_fill(~keep[:, :, None, None], -1e4)


def eq_curve(n, dev, db=6.0, bells=3):
    """n random smooth gains over the STFT bins: `bells` Gaussian bells in log2 frequency, +-db each."""
    lf = torch.log2((torch.arange(NB, device=dev) * FS / NFFT).clamp_min(20.0))
    g = torch.zeros(n, NB, device=dev)
    for _ in range(bells):
        a = (torch.rand(n, 1, device=dev) * 2 - 1) * db
        c = math.log2(60) + torch.rand(n, 1, device=dev) * (math.log2(12000) - math.log2(60))
        s = 0.5 + torch.rand(n, 1, device=dev)
        g = g + a * torch.exp(-((lf[None] - c) ** 2) / (2 * s ** 2))
    return 10 ** (g / 20)


def diag_cost(est, tgt, norm):  # est, tgt [N, F, T] magnitudes -> [N], sepmask.pair_cost on matched pairs only
    return (est - tgt).abs().mean((1, 2)) / norm[0] + (est.clamp_min(1e-8).pow(0.3) - tgt.clamp_min(1e-8).pow(0.3)).abs().mean((1, 2)) / norm[1]


def p_losses(model, mix, tg, pr, pv, pres, kinds, pk, l1_w=0.5, own_w=0.1, quiet_w=0.25, spare_w=1.0, eq=True):
    """The slot arm's recipe ("o": metric + own) on fixed outputs: present prompts and the residual get
    l1_w * L1 + (2 - recall - purity) (+ own_w * own_cost over them); prompts for absent things and an empty residual are
    pushed to zero as spare slots are."""
    B, P = tg.shape[:2]
    X = stft(mix)
    mag = X.abs()
    flat = pv.flatten().nonzero().squeeze(1)
    pmag = stft(pr.flatten(0, 1)[flat]).abs()
    if eq:
        pmag = pmag * eq_curve(pmag.shape[0], pmag.device)[:, :, None]
    lg = p_logits(model, mag, pmag, flat, pv)
    with torch.autocast("cuda", enabled=False):
        M, logM = torch.softmax(lg, 1), F.log_softmax(lg, 1)
        est = M * mag[:, None]
        tgt = stft(tg.flatten(0, 1)).abs().view(B, P, NB, -1)
        valid = torch.cat([pv, pv.new_ones(B, 1)], 1)
        tot, st = 0.0, {}
        for b in range(B):
            norm = (mag[b].mean() + 1e-8, mag[b].clamp_min(1e-8).pow(0.3).mean() + 1e-8)
            on = (valid[b] & pres[b]).nonzero().squeeze(1)
            off = (valid[b] & ~pres[b]).nonzero().squeeze(1)
            l = mag.new_zeros(())
            if len(on):
                T = tgt[b, on]
                rec, pur = metric_terms(M[b, on], T)
                rd, pd = rec.diagonal(), pur.diagonal()
                e = T.pow(2).sum((1, 2))
                w = torch.where(10 * torch.log10(e / (e.sum() + 1e-8) + 1e-12) > -20, 1.0, quiet_w)
                l = l + (l1_w * diag_cost(est[b, on], T, norm) + (2 - rd - pd) * w).sum()
                if own_w:
                    l = l + own_w * own_cost(logM[b, on], T)
                for q, o in enumerate(on.tolist()):
                    name = "res" if o == P - 1 else pk[b][o]
                    st.setdefault(name + "_rec", []).append(rd[q].item())
                    st.setdefault(name + "_pur", []).append(pd[q].item())
            if len(off):
                l = l + spare_w * l1_w * diag_cost(est[b, off], torch.zeros_like(est[b, off]), norm).sum()
                lk = 10 * torch.log10(est[b, off].pow(2).sum((1, 2)) / (mag[b].pow(2).sum() + 1e-8) + 1e-12)
                for q, o in enumerate(off.tolist()):
                    if o < P - 1:
                        st.setdefault(pk[b][o] + "_leak_db", []).append(lk[q].item())
            st.setdefault(kinds[b], []).append(l.item())
            tot = tot + l
    return tot / B, {k: round(float(np.mean(v)), 4) for k, v in st.items()}


# ---------------- train ----------------

def batch_to(bt, dev):
    if len(bt) == 4:
        mix, y, kinds, ng = bt
        return torch.from_numpy(mix).to(dev), torch.from_numpy(y).to(dev), kinds, ng
    mix, tg, pr, pv, pres, kinds, pk = bt
    return (*(torch.from_numpy(z).to(dev) for z in (mix, tg, pr, pv, pres)), kinds, pk)


def run_loss(a, model, bt, train=True):
    if a.arch == "slot":
        mix, y, kinds, ng = bt
        return slot_losses(model, mix, y, kinds, ng, "metric", a.l1_w, 0.0, a.quiet_w, a.own_w, a.spare_w)
    return p_losses(model, *bt, l1_w=a.l1_w, own_w=a.own_w, quiet_w=a.quiet_w, spare_w=a.spare_w, eq=train)


def build(args, frames, dev, ckpt=True):
    if args["arch"] == "slot":
        return SepMask(k=args["k"], d=args["d"], heads=args["heads"], layers=args["layers"], frames=frames, ckpt=ckpt).to(dev)
    return PromptSep(d=args["d"], heads=args["heads"], layers=args["layers"], frames=frames, nmax=args["nmax"], dk=args["dk"], join=args["join"], ckpt=ckpt).to(dev)


def load_act(path, dirs, limit, cache):
    if path and os.path.exists(path):
        z = np.load(path)
        return {k: z[k] for k in z.files}
    act = activity(dirs, limit, cache)
    if path:
        np.savez(path, **act)
    return act


def train(a):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(a.out, exist_ok=True)
    if os.path.exists(os.path.join(a.out, "DONE")):
        print("already done")
        return
    t0 = time.time()
    tr, trn = load_named(a.train, a.limit, os.path.join(a.cache, "train"))
    va, van = load_named(a.val, a.limit, os.path.join(a.cache, "val"))
    lib_tr = Library(tr, trn, load_act(a.act_train, a.train, a.limit, os.path.join(a.cache, "train")), a.drop_fams)
    lib_va = Library(va, van, load_act(a.act_val, a.val, a.limit, os.path.join(a.cache, "val")), a.drop_fams)
    print(f"loaded {len(tr)} train / {len(va)} val tracks in {time.time() - t0:.0f}s; dropped families {a.drop_fams}", flush=True)
    frames = int(a.seconds * FS) // HOP + 1
    torch.manual_seed(a.seed)
    model = build(vars(a), frames, dev)
    print("params", round(sum(p.numel() for p in model.parameters()) / 1e6, 3), "M", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    scaler = torch.amp.GradScaler(enabled=dev == "cuda")
    kw = dict(prompts=a.arch == "prompt", nmax=a.nmax, pseconds=a.pseconds, absent_p=a.absent_p, bank_p=a.bank_p, drop_fams=a.drop_fams)
    smp = PromptSampler(lib_tr, a.k, a.seconds, a.moises_p, seed=1000003 * a.seed + 7, **kw)
    q = prefetch(smp, a.bsz, threads=a.threads)
    vs = PromptSampler(lib_va, a.k, a.seconds, a.moises_p, seed=12345, augment=False, bank=lib_tr, **kw)
    val_batches = [vs.batch(a.bsz) for _ in range(12 if not a.limit else 2)]
    log = open(os.path.join(a.out, "log.jsonl"), "a")
    last = [time.time()]

    def watchdog():
        while True:
            time.sleep(60)
            if time.time() - last[0] > a.stall_min * 60:
                print(f"STALL: no step for {a.stall_min} min, exiting", flush=True)
                os._exit(3)

    threading.Thread(target=watchdog, daemon=True).start()

    def validate(step):
        model.eval()
        vl = {}
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"):
            for bt in val_batches:
                _, p = run_loss(a, model, batch_to(bt, dev), train=False)
                for k, v in p.items():
                    vl.setdefault(k, []).append(v)
        model.train()
        vl = {k: round(float(np.mean(v)), 4) for k, v in vl.items()}
        print(f"VAL step {step} {vl}", flush=True)
        log.write(json.dumps({"step": step, "val": vl}) + "\n"); log.flush()
        last[0] = time.time()

    step, bad, t_start = 0, 0, time.time()
    while step < a.max_steps:
        lr = a.lr * min(1.0, (step + 1) / a.warmup) * (0.5 * (1 + math.cos(math.pi * step / a.max_steps)) * 0.95 + 0.05)
        for g in opt.param_groups:
            g["lr"] = lr
        bt = batch_to(q.get(), dev)
        with torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"):
            loss, parts = run_loss(a, model, bt)
        if not torch.isfinite(loss):
            bad += 1
            if bad >= 50:
                print("NAN: 50 non-finite losses in a row, exiting", flush=True)
                os._exit(4)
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
            print(f"step {step} loss {loss.item():.4f} {parts} lr {lr:.2e} {(time.time() - t_start) / 3600:.3f}h{mem}", flush=True)
        if step % 1000 == 0 and a.arch == "prompt":
            print("sampler", dict(smp.stats), flush=True)
        if step % a.val_every == 0 or step == a.max_steps:
            validate(step)
        if step in a.save_at:
            torch.save({"model": model.state_dict(), "step": step, "args": vars(a)}, os.path.join(a.out, f"step_{step}.pt"))
    torch.save({"model": model.state_dict(), "step": step, "args": vars(a)}, os.path.join(a.out, "final.pt"))
    if a.arch == "prompt":
        print("sampler", dict(smp.stats), flush=True)
    open(os.path.join(a.out, "DONE"), "w").write(f"{step}\n")
    print("done", step, flush=True)


# ---------------- evaluation ----------------

def load_ckpt(path, dev):
    st = torch.load(path, map_location=dev)
    m = build(st["args"], int(st["args"]["seconds"] * FS) // HOP + 1, dev, ckpt=False)
    m.load_state_dict(st["model"])
    return m.eval(), st["args"]


def group(c):
    f = family(c)
    return "pool_seen" if f in SEEN else f


def draw_eval(lib_va, lib_bank, n, seed, moises_p, np_):
    """Fixed crops and prompts, the same for every checkpoint. -> list of dicts."""
    smp = PromptSampler(lib_va, 16, 6.0, moises_p, seed=seed, augment=False, prompts=False)
    out = []
    for i in range(n):
        mix, parts, labs, ids, src, _ = smp.one_p()
        t, w = ids[0][0], ids[0][2]
        y = np.stack(parts)
        X = stft(torch.from_numpy(y))
        P = X.abs().pow(2)
        E = P.sum((1, 2))
        own = P >= 0.5 * P.sum(0, keepdim=True).clamp_min(1e-12)
        db = (10 * torch.log10(E / (E.sum() + 1e-12) + 1e-12)).numpy()
        own_e = ((P * own).sum((1, 2)) / (E + 1e-12)).numpy()
        rng = np.random.default_rng(1000 + i)
        elig = [j for j in range(len(parts)) if db[j] > -20 and own_e[j] > 0.05]
        pr = {}
        for j in elig:
            tj, gj, wj = ids[j]
            a = lib_va.clip(rng, tj, gj, np_, avoid_w=wj)
            if a is not None:
                pr[f"same:{j}"] = (a.astype(np.float16), [j])
            p2 = lib_bank.pick(rng, src, labs[j], set())
            b = lib_bank.clip(rng, *p2, np_) if p2 else None
            if b is not None:
                pr[f"bank:{j}"] = (b.astype(np.float16), [q for q in range(len(parts)) if labs[q] == labs[j]])
        here = {(a_, b_) for a_, b_, _ in ids}
        cand = [g for g in lib_va.keep[t] if (t, g) not in here]
        for g in (list(rng.permutation(cand)) if cand else [])[:4]:
            a = lib_va.clip(rng, t, int(g), np_)
            if a is not None:
                pr["absent_same"] = (a.astype(np.float16), [])
                break
        fams = {family(c) for c in labs} | {"winds"}
        cb = [c for s, c in lib_bank.labels if s == src and family(c) not in fams]
        for c in (list(rng.permutation(len(cb))) if cb else [])[:4]:
            p2 = lib_bank.pick(rng, src, cb[c], set())
            b = lib_bank.clip(rng, *p2, np_) if p2 else None
            if b is not None:
                pr["absent_bank"] = (b.astype(np.float16), [])
                break
        js = [j for j in elig if f"same:{j}" in pr]
        joint = sorted(int(x) for x in rng.permutation(js)[:4]) if len(js) >= 2 else []
        out.append({"i": i, "src": src, "y": y.astype(np.float16), "labs": labs, "elig": elig, "db": db, "prompts": pr, "joint": joint})
    return out


@torch.no_grad()
def measures(Mo, X, Xm, Po, Pw, y, mem, sib, n):
    """Mo [F, T] one output's mask; X [G, F, T] parts; Xm mixture; Po own-bin power (EDGE-trimmed); Pw part power.
    -> dict for target = sum of parts in mem."""
    num = (Mo.pow(2)[None] * Pw).sum((1, 2))
    rec = float(num[mem].sum() / (Pw[mem].sum() + 1e-12))
    pur = float(num[mem].sum() / (num.sum() + 1e-12))
    S = (Mo[None, :, EDGE:-EDGE] * Po).sum((1, 2)) / (Po.sum((1, 2)) + 1e-12)
    kept = float((S[mem] * Po[mem].sum((1, 2))).sum() / (Po[mem].sum() + 1e-12))
    est = torch.istft(Mo * Xm, NFFT, HOP, window=torch.hann_window(NFFT, device=Mo.device), length=n)
    ref = y[mem].sum(0)
    al = (est * ref).sum() / (ref.pow(2).sum() + 1e-12)
    sisdr = float(10 * torch.log10((al * ref).pow(2).sum() / ((al * ref - est).pow(2).sum() + 1e-12) + 1e-12))
    return {"sisdr": round(sisdr, 3), "rec": round(rec, 4), "pur": round(pur, 4), "kept": round(kept, 4), "sib": [round(float(S[h]), 4) for h in sib]}


def crop_tensors(c, dev):
    y = torch.from_numpy(c["y"].astype(np.float32)).to(dev)
    X = stft(y)
    Pw = X.abs().pow(2)
    Po = (Pw * (Pw >= 0.5 * Pw.sum(0, keepdim=True).clamp_min(1e-12)))[:, :, EDGE:-EDGE]
    return y, X, X.sum(0), Po, Pw


def siblings(c, j, mem):
    f = family(c["labs"][j])
    return [h for h in c["elig"] if h not in mem and family(c["labs"][h]) == f]


@torch.no_grad()
def eval_prompt(model, crops, dev, nmax):
    rows = []
    for c in crops:
        y, X, Xm, Po, Pw = crop_tensors(c, dev)
        n = y.shape[1]
        inputs = [(k, [k]) for k in c["prompts"]]
        if c["joint"]:
            inputs.append(("joint", [f"same:{j}" for j in c["joint"]]))
        for r0 in range(0, len(inputs), 16):
            chunk = inputs[r0:r0 + 16]
            R = len(chunk)
            pv = torch.zeros(R, nmax, dtype=torch.bool, device=dev)
            clips, pidx = [], []
            for r, (_, keys) in enumerate(chunk):
                for j, k in enumerate(keys):
                    clips.append(torch.from_numpy(c["prompts"][k][0].astype(np.float32)))
                    pidx.append(r * nmax + j)
                    pv[r, j] = True
            pmag = stft(torch.stack(clips).to(dev)).abs()
            mag = Xm.abs()[None].expand(R, -1, -1).contiguous()
            with torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"):
                lg = p_logits(model, mag, pmag, torch.tensor(pidx, device=dev), pv)
            M = torch.softmax(lg.float(), 1)
            for r, (name, keys) in enumerate(chunk):
                for j, k in enumerate(keys):
                    mem = c["prompts"][k][1]
                    kind = k.split(":")[0]
                    if not mem:
                        lk = float(10 * torch.log10((M[r, j] * Xm.abs()).pow(2).sum() / (Xm.abs().pow(2).sum() + 1e-12) + 1e-12))
                        rows.append({"crop": c["i"], "src": c["src"], "kind": kind, "leak_db": round(lk, 2)})
                        continue
                    g = int(k.split(":")[1])
                    row = measures(M[r, j], X, Xm, Po, Pw, y, mem, siblings(c, g, mem), n)
                    rows.append({"crop": c["i"], "src": c["src"], "j": g, "lab": c["labs"][g], "grp": group(c["labs"][g]),
                                 "kind": "joint" if name == "joint" else kind, "n_mem": len(mem), **row})
    return rows


@torch.no_grad()
def eval_slot(model, crops, dev):
    """Oracle pick: per scored stem, the part with the largest recall + purity against it."""
    rows = []
    for c in crops:
        y, X, Xm, Po, Pw = crop_tensors(c, dev)
        with torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"):
            M = torch.softmax(mask_logits(model, Xm.abs()[None]).float(), 1)[0]
        num = torch.einsum("kft,gft->kg", M.pow(2), Pw)
        rec = num / (Pw.sum((1, 2))[None] + 1e-12)
        pur = num / (num.sum(1, keepdim=True) + 1e-12)
        for j in c["elig"]:
            k = int((rec[:, j] + pur[:, j]).argmax())
            row = measures(M[k], X, Xm, Po, Pw, y, [j], siblings(c, j, [j]), y.shape[1])
            rows.append({"crop": c["i"], "src": c["src"], "j": j, "lab": c["labs"][j], "grp": group(c["labs"][j]), "kind": "oracle", "n_mem": 1,
                         "both": f"same:{j}" in c["prompts"] and f"bank:{j}" in c["prompts"], **row})
    return rows


def evaluate(a):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    va, van = load_named(a.val, a.limit, os.path.join(a.cache, "val"))
    bk, bkn = load_named(a.bank, a.limit, os.path.join(a.cache, "train"))
    lib_va = Library(va, van, load_act(a.act_val, a.val, a.limit, os.path.join(a.cache, "val")))
    lib_bk = Library(bk, bkn, load_act(a.act_train, a.bank, a.limit, os.path.join(a.cache, "train")))
    t = time.time()
    crops = draw_eval(lib_va, lib_bk, a.crops, 4343, a.moises_p, int(a.pseconds * FS))
    av = Counter()
    for c in crops:
        for j in c["elig"]:
            g = (c["src"], group(c["labs"][j]))
            av[g + ("elig",)] += 1
            av[g + ("same",)] += f"same:{j}" in c["prompts"]
            av[g + ("bank",)] += f"bank:{j}" in c["prompts"]
            av[g + ("both",)] += f"same:{j}" in c["prompts"] and f"bank:{j}" in c["prompts"]
        av[(c["src"], "absent_same")] += "absent_same" in c["prompts"]
        av[(c["src"], "absent_bank")] += "absent_bank" in c["prompts"]
        av[(c["src"], "crops")] += 1
    avail = {"/".join(k): v for k, v in sorted(av.items())}
    print(f"{len(crops)} crops in {time.time() - t:.0f}s | availability {json.dumps(avail)}", flush=True)
    res = {"avail": avail, "rows": {}}
    for name, path in a.ckpt:
        t = time.time()
        model, args = load_ckpt(path, dev)
        rows = eval_prompt(model, crops, dev, args["nmax"]) if args["arch"] == "prompt" else eval_slot(model, crops, dev)
        if args["arch"] == "prompt":
            both = {(c["i"], j) for c in crops for j in c["elig"] if f"same:{j}" in c["prompts"] and f"bank:{j}" in c["prompts"]}
            for r in rows:
                if "j" in r:
                    r["both"] = (r["crop"], r["j"]) in both
        res["rows"][name] = rows
        print(name, f"{time.time() - t:.0f}s", json.dumps(summary(rows)), flush=True)
        json.dump(res, open(a.out + ".tmp", "w"))
        os.replace(a.out + ".tmp", a.out)


def mean(x):
    return round(float(np.mean(x)), 4) if len(x) else None


def summary(rows):
    out = {}
    for r in rows:
        if "leak_db" in r:
            out.setdefault(f"{r['kind']}/{r['src']}", []).append(r["leak_db"])
            continue
        for key in (f"{r['kind']}/{r['grp']}", f"{r['kind']}/{r['grp']}/{r['src']}"):
            out.setdefault(key, []).append(r)
    s = {}
    for k, v in sorted(out.items()):
        if k.startswith("absent"):
            s[k] = {"n": len(v), "median_leak_db": round(float(np.median(v)), 2)}
        else:
            s[k] = {"n": len(v), **{m: mean([r[m] for r in v]) for m in ("sisdr", "rec", "pur", "kept")},
                    "median_sisdr": round(float(np.median([r["sisdr"] for r in v])), 3), "sib": mean([x for r in v for x in r["sib"]])}
    return s


def boot(per_crop, n=2000, seed=0):
    pc = [np.array(v, float) for v in per_crop.values() if v]
    if len(pc) < 5:
        return None
    rng = np.random.default_rng(seed)
    d = [np.concatenate([pc[i] for i in rng.integers(len(pc), size=len(pc))]).mean() for _ in range(n)]
    return [round(float(np.quantile(d, q)), 3) for q in (0.025, 0.975)]


def paired(ra, rb, ka, kb, grp, src=None, unique=False, metric="sisdr"):
    """mean(a - b) over stems with both prompt types, keyed (crop, j). -> {n, mean_a, mean_b, diff, ci95}."""
    def index(rows, kind):
        return {(r["crop"], r["j"]): r for r in rows if r.get("kind") == kind and r.get("grp") == grp and r.get("both")
                and (src is None or r["src"] == src) and (not unique or r["n_mem"] == 1)}
    A, B = index(ra, ka), index(rb, kb)
    keys = sorted(set(A) & set(B))
    if unique:  # bank target is the same stem only when its label is unique in the crop
        keys = [k for k in keys if A[k]["n_mem"] == 1 and B[k]["n_mem"] == 1]
    pc = {}
    for k in keys:
        pc.setdefault(k[0], []).append(A[k][metric] - B[k][metric])
    return {"n": len(keys), "mean_a": mean([A[k][metric] for k in keys]), "mean_b": mean([B[k][metric] for k in keys]),
            "diff": mean([A[k][metric] - B[k][metric] for k in keys]), "ci95": boot(pc)}


def readings(R, steps):
    """R {"P0@6000": rows, ...} -> the readings of "prompted separator.md" per seed pair (P_i against S_i)."""
    out = {}
    for i in (0, 1):
        P, S, P4 = R.get(f"P{i}@{steps}"), R.get(f"S{i}@{steps}"), R.get(f"P{i}@{2 * steps // 3}")
        if not P:
            continue
        o = {}
        if S:
            o["R1_sisdr"] = paired(P, S, "same", "oracle", "pool_seen")
            o["R1_pur"] = paired(P, S, "same", "oracle", "pool_seen", metric="pur")
            o["R1_kept"] = paired(P, S, "same", "oracle", "pool_seen", metric="kept")
            o["R5_winds"] = paired(P, S, "same", "oracle", "winds")
            o["bank_vs_S_unique"] = paired(P, S, "bank", "oracle", "pool_seen", unique=True)
            sib = [x for r in S if r.get("grp") == "pool_seen" for x in r["sib"]]
            o["S_sib"] = {"n": len(sib), "mean": mean(sib)}
        if P4:
            o["R1_scale_6k_vs_4k"] = paired(P, P4, "same", "same", "pool_seen")
        o["R2_moises"] = paired(P, P, "bank", "same", "pool_seen", src="moises", unique=True)
        o["R2_slakh_optimistic"] = paired(P, P, "bank", "same", "pool_seen", src="slakh", unique=True)
        sib = [x for r in P if r.get("kind") == "same" and r.get("grp") == "pool_seen" for x in r["sib"]]
        o["R3_sib"] = {"n": len(sib), "mean": mean(sib)}
        for k in ("absent_same", "absent_bank"):
            v = [r["leak_db"] for r in P if r.get("kind") == k]
            o["R4_" + k] = {"n": len(v), "median_db": round(float(np.median(v)), 2) if v else None}
        o["joint_vs_single"] = paired(P, P, "joint", "same", "pool_seen")
        out[f"seed{i}"] = o
    return out


def crop_check(rows, ref_rows):
    """Re-scored rows vs the main run's rows for the same checkpoint, on (crop, stem, kind); absent prompts on (crop, kind)."""
    def idx(rr):
        return {(r["crop"], r.get("j", -1), r["kind"]): r["sisdr"] if "sisdr" in r else r["leak_db"] for r in rr}
    a, b = idx(rows), idx(ref_rows)
    both = sorted(set(a) & set(b))
    d = np.abs([a[k] - b[k] for k in both]) if both else np.array([np.inf])
    return {"n_ref": len(b), "n_mine": len(a), "n_both": len(both), "median_abs_db": round(float(np.median(d)), 4),
            "max_abs_db": round(float(np.max(d)), 4), "pass": len(both) == len(a) == len(b) and float(np.median(d)) <= 0.01 and float(np.max(d)) <= 0.5}


def long_readings(R, steps, saves, short_step=6000, ref=None):
    """'prompted separator.md', Long schedule: P{i}@{steps} (long run) against P{i}s@{short_step} (short run), both scored here,
    paired per stem as in R1. ref = the main run's rows (S context and the same-crop check); None skips both."""
    out = {}
    M = ("pur", "sisdr", "rec", "kept")
    for i in (0, 1):
        L, B = R.get(f"P{i}@{steps}"), R.get(f"P{i}s@{short_step}")
        if not L or not B:
            continue
        o = {f"L1_{m}": paired(L, B, "same", "same", "pool_seen", metric=m) for m in M}
        o["L3_winds_sisdr"] = paired(L, B, "same", "same", "winds")
        o["L3_winds_pur"] = paired(L, B, "same", "same", "winds", metric="pur")
        o["curve"] = {str(s): {m: paired(R[f"P{i}@{s}"], B, "same", "same", "pool_seen", metric=m)["mean_a"] for m in M}
                      for s in [*saves, steps] if R.get(f"P{i}@{s}")}
        o["curve"][f"short@{short_step}"] = {m: o[f"L1_{m}"]["mean_b"] for m in M}
        for tag, X in (("long", L), ("short", B)):
            r = {"R2_moises": paired(X, X, "bank", "same", "pool_seen", src="moises", unique=True)}
            sib = [x for q in X if q.get("kind") == "same" and q.get("grp") == "pool_seen" for x in q["sib"]]
            r["R3_sib"] = {"n": len(sib), "mean": mean(sib)}
            for k in ("absent_same", "absent_bank"):
                v = [q["leak_db"] for q in X if q.get("kind") == k]
                r["R4_" + k] = {"n": len(v), "median_db": round(float(np.median(v)), 2) if v else None}
            o["reread_" + tag] = r
        if ref:
            S = ref.get(f"S{i}@{short_step}")
            if S:  # context only: S had the short schedule
                o["context_long_P_vs_short_S"] = {m: paired(L, S, "same", "oracle", "pool_seen", metric=m) for m in ("sisdr", "pur")}
            if ref.get(f"P{i}@{short_step}"):
                try:
                    o["check"] = crop_check(B, ref[f"P{i}@{short_step}"])
                except Exception as e:  # never lose the readings to the check
                    o["check"] = {"error": repr(e)}
        out[f"seed{i}"] = o
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "eval", "act"])
    ap.add_argument("--arch", choices=["slot", "prompt"], default="prompt")
    ap.add_argument("--train", nargs="+", default=[])
    ap.add_argument("--val", nargs="+", default=[])
    ap.add_argument("--bank", nargs="+", default=[])
    ap.add_argument("--dirs", nargs="+", default=[])
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--act_train", default=None)
    ap.add_argument("--act_val", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--k", type=int, default=16)
    ap.add_argument("--d", type=int, default=96)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--heads", type=int, default=6)
    ap.add_argument("--nmax", type=int, default=4)
    ap.add_argument("--dk", type=int, default=16)
    ap.add_argument("--join", type=int, default=1)
    ap.add_argument("--seconds", type=float, default=6.0)
    ap.add_argument("--pseconds", type=float, default=4.0)
    ap.add_argument("--moises_p", type=float, default=0.4)
    ap.add_argument("--absent_p", type=float, default=0.15)
    ap.add_argument("--bank_p", type=float, default=0.5)
    ap.add_argument("--drop_fams", nargs="*", default=["winds"])
    ap.add_argument("--l1_w", type=float, default=0.5)
    ap.add_argument("--own_w", type=float, default=0.1)
    ap.add_argument("--quiet_w", type=float, default=0.25)
    ap.add_argument("--spare_w", type=float, default=1.0)
    ap.add_argument("--bsz", type=int, default=8)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--max_steps", type=int, default=6000)
    ap.add_argument("--save_at", type=int, nargs="*", default=[2000, 4000])
    ap.add_argument("--val_every", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--stall_min", type=float, default=20.0)
    ap.add_argument("--ckpt", nargs=2, action="append", metavar=("NAME", "PATH"), default=[])
    ap.add_argument("--crops", type=int, default=600)
    a = ap.parse_args()
    if a.cmd == "train":
        train(a)
    elif a.cmd == "eval":
        a.moises_p = 0.5
        evaluate(a)
    else:
        np.savez(a.out, **activity(a.dirs, a.limit, a.cache))


if __name__ == "__main__":
    main()
