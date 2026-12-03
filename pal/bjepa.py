"""Banquet-JEPA ("Banquet-JEPA.md"): a one-shot prompted separator trained in latent space.

Query: a clip of the wanted instrument class taken from another song (a bank clip), 3-8 s, heavily augmented
(pal.ajepa.prep). Frozen Audio-JEPA (pal.ajepa) encodes it to 13 layers x 128 tokens; it takes PaSST's place in Banquet.
Classes are fine labels:
- Slakh: GM program names ("Distortion Guitar", "Electric Guitar (clean)"), recovered from metadata.yaml (slakh_fine);
- MoisesDB: stem:trackType.
So a distorted-guitar query is paired with distorted guitars from any song, whatever the patch.

Encoder E (trainable, shared by mixture and stems):
- input: STFT 2048 / hop 882 at 44.1 kHz, which gives 50 Hz frames;
- 24 bands, an axial transformer over (time, band) with rotary positions in time;
- a head that flattens the bands of each frame into one latent of dz (frame-level latents at 50 Hz).

Predictor: reads E's token grid of the mixture. In every layer it cross-attends to all 128 query tokens (a learned
softmax mix of the 13 layers). It predicts E's latent of the target. The target is the sum of the crop's parts that
share the query's fine label, or silence for a class that is not in the crop.

Loss (VICReg; no EMA, gradients through both branches unless --sg):
  lam * prediction MSE (silent target frames weighted sil_w)
  + mu * variance hinge + nu * covariance
The variance and covariance terms are taken over the active frames of E's latents of the targets and of the mixture.
Active means above -30 dB of the mixture's mean frame power, and edge frames are left out. Silence would otherwise meet
the variance term by itself. Time attention has rotary positions only, so E cannot meet the variance term by encoding
the clock.

No mask or spectrogram is predicted here. A decoder is trained afterwards on the frozen JEPA (pal.bjdec), so
reconstruction gradients never reach these weights.

Readout (readout(), at every validation):
- ridge probes from latents to the target's 64-band mel ratio mask, fit on even and scored on odd validation batches:
  predicted (probe_pred), the target's own latent (probe_oracle), and the mixture's latent with no query (probe_mix);
- the margin probe_pred - probe_mix;
- wrong-query accuracy: whether a query's prediction is nearer its own target than the other query's, on frames where
  both play;
- for absent queries, distance to E(silence);
- effective rank and per-dimension spread of the active target latents.

  python -m pal.bjepa train --train DIR... --val DIR... --cache DIR --out DIR --slakh_root DIR --ajepa PATH [...]
  python -m pal.bjepa labels --dirs DIR... --cache DIR --slakh_root DIR --out labels.json
"""
import argparse
import json
import math
import sys
import os
import threading
import time
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from . import ajepa, qenc
from .promptsep import Library, PromptSampler, load_act, load_named
from .sepmask import FS, prefetch
from .switch_diag import family

FFT_J, HOP_J = 2048, 882  # 50 Hz frames
NB_J = FFT_J // 2 + 1
EDGE_J = 3  # frames at each end that see the STFT's reflect padding, left out of every loss and readout
ACT_DB = 1e-3  # a frame is active above -30 dB of its mixture's mean frame power


# ---------------- fine labels ----------------

def _align(cls, cand):
    out, j = [], 0
    for c in cls:
        while j < len(cand) and cand[j][0] != c:
            j += 1
        if j == len(cand):
            return None
        out.append(cand[j][1])
        j += 1
    return out


def slakh_fine(name, classes, root):
    """GM program names for a sepwin Slakh track's groups -> (labels with None where unknown, how).
    sep_data kept the stems that slakh.stems() yields (metadata order, files on disk) with peak > 1e-4, and stored only
    their inst_class. The kept list is aligned to the candidates by class, greedily from the left and from the right;
    a label is used only where both alignments give the same program."""
    tid = name[len("slakh_"):]
    for split in ("train", "validation", "test", "omitted"):
        p = os.path.join(root, split, tid)
        if os.path.exists(os.path.join(p, "metadata.yaml")):
            break
    else:
        return [None] * len(classes), "no_meta"
    import yaml
    loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
    m = yaml.load(open(os.path.join(p, "metadata.yaml")), Loader=loader)
    cand = [(i.get("inst_class") or "Unknown", "Drums" if i.get("is_drum") or i.get("inst_class") == "Drums" else i.get("midi_program_name"))
            for sid, i in m["stems"].items() if os.path.exists(os.path.join(p, "stems", sid + ".flac"))]
    cls = list(classes)
    a, b = _align(cls, cand), _align(cls[::-1], cand[::-1])
    if a is None or b is None:
        return [None] * len(cls), "no_align"
    out = [x if x == y else None for x, y in zip(a, b[::-1])]
    return out, "exact" if len(cand) == len(cls) else "aligned" if all(o is not None for o in out) else "partial"


class Fine:
    """Fine label per (track, group) of a Library, and its offered groups indexed by (source, fine label)."""

    def __init__(self, lib, slakh_root):
        self.lib, self.lab, self.how = lib, [], Counter()
        for i, (src, cls, _) in enumerate(lib.data):
            f, how = slakh_fine(lib.names[i], cls, slakh_root) if src == "slakh" else (list(cls), "native")
            self.lab.append(f)
            self.how[how] += 1
        self.by, self.coarse = {}, {}
        for i, (src, cls, _) in enumerate(lib.data):
            for g in lib.keep[i]:
                f = self.lab[i][g]
                if f is not None:
                    self.by.setdefault((src, f), []).append((i, g))
                    self.coarse.setdefault((src, f), cls[g])

    def pick(self, rng, src, f, exclude, tries=12):
        pool = self.by.get((src, f), [])
        for _ in range(tries if pool else 0):
            t, g = pool[rng.integers(len(pool))]
            if self.lib.song[t] not in exclude:
                return t, g
        return None

    def report(self, top=60):
        songs = {k: len({self.lib.song[t] for t, _ in v}) for k, v in self.by.items()}
        n_none = sum(f is None for i, labs in enumerate(self.lab) for g, f in enumerate(labs) if g in self.lib.keep[i])
        n_all = sum(len(k) for k in self.lib.keep)
        return {"how": dict(self.how), "labels": len(self.by), "groups": n_all, "groups_unlabelled": n_none,
                "labels_ge3_songs": sum(v >= 3 for v in songs.values()),
                "top": [[s, f, self.coarse[(s, f)], n] for (s, f), n in sorted(songs.items(), key=lambda kv: -kv[1])[:top]]}


def clip_n(lib, rng, t, g, n, avoid_w=None):
    return lib.clip(rng, t, g, min(n, lib.data[t][2].shape[2]), avoid_w)


class JSampler(PromptSampler):
    """PromptSampler's mixes (same augmentation, winds dropped), with up to nq queries per crop. Each query is a bank
    clip (another song, same fine label; target = every part of that label in the crop), or with same_p a same-song
    clip of the stem from another window (target = that stem; evaluation only by default). With absent_p it is instead a
    bank clip of a family not in the crop (target = silence). Query lengths are drawn from qmin..qmax seconds.
    batch -> mix [B, n], tg [B, nq, n], qc [B, nq, qmax], ql [B, nq], qk [B, nq] (0 unused, 1 present, 2 absent), srcs."""

    def __init__(self, lib, fine, k, seconds, bank=None, bank_fine=None, nq=2, qmin=3.0, qmax=8.0, absent_p=0.15, same_p=0.0,
                 moises_p=0.4, seed=0, augment=True, drop_fams=("winds",)):
        super().__init__(lib, k, seconds, moises_p, seed, augment, prompts=True, bank=bank, nmax=nq, pseconds=qmax, absent_p=absent_p,
                         bank_p=1.0, drop_fams=drop_fams)
        self.fine, self.bank_fine = fine, bank_fine or fine
        self.nq, self.qlo, self.qhi, self.same_p = nq, int(qmin * FS), int(qmax * FS), same_p

    def qlen(self):  # whole tenths of a second, so the query resampler's FFT sizes stay smooth
        return int(self.rng.integers(self.qlo // 4410, self.qhi // 4410 + 1)) * 4410

    def absent_clip(self, src, labs):
        rng = self.rng
        fams = {family(c) for c in labs} | set(self.drop_fams) | {"winds"}
        cand = [f for (s, f), c in self.bank_fine.coarse.items() if s == src and family(c) not in fams]
        for _ in range(4 if cand else 0):
            p2 = self.bank_fine.pick(rng, src, cand[rng.integers(len(cand))], set())
            a = clip_n(self.bank, rng, *p2, self.qlen()) if p2 else None
            if a is not None:
                return a
        return None

    def plan(self, src, t, parts, labs, ids):
        rng = self.rng
        e = np.array([np.mean(p ** 2) for p in parts])
        db = 10 * np.log10(e / (e.sum() + 1e-12) + 1e-12)
        fl = [self.fine.lab[a][b] for a, b, _ in ids]
        claimed, out = [False] * len(parts), []
        for _ in range(self.nq):
            if rng.random() < self.absent_p:
                a = self.absent_clip(src, labs)
                self.stats["absent" if a is not None else "absent_none"] += 1
                if a is not None:
                    out.append((a, [], "absent"))
                continue
            cand = [j for j in range(len(parts)) if not claimed[j] and db[j] > -25 and fl[j] is not None]
            if not cand:
                break
            j = cand[rng.integers(len(cand))]
            mem = [i for i in range(len(parts)) if fl[i] == fl[j]]
            for i in mem:
                claimed[i] = True
            if rng.random() < self.same_p:
                tj, gj, wj = ids[j]
                a, mem, kind = clip_n(self.lib, rng, tj, gj, self.qlen(), avoid_w=wj), [j], "same"
            else:
                p2 = self.bank_fine.pick(rng, src, fl[j], {self.lib.song[ids[i][0]] for i in mem} | {self.lib.song[t]})
                a, kind = (clip_n(self.bank, rng, *p2, self.qlen()) if p2 else None), "bank"
            if a is None:
                self.stats[kind + "_none"] += 1
                continue
            out.append((a, mem, kind))
            self.stats[kind] += 1
        return out

    def batch(self, b):
        nq, n = self.nq, self.n
        mix = np.zeros((b, n), np.float32)
        tg = np.zeros((b, nq, n), np.float32)
        qc = np.zeros((b, nq, self.qhi), np.float32)
        ql = np.zeros((b, nq), np.int64)
        qk = np.zeros((b, nq), np.int8)
        srcs = []
        for i in range(b):
            while True:
                c = self.crop_parts()
                if c is None:
                    continue
                src, t, w, parts, labs, ids = c
                pl = self.plan(src, t, parts, labs, ids)
                if pl:
                    break
            m = sum(parts)
            sc = min(1.0, 0.99 / (np.abs(m).max() + 1e-9))
            mix[i] = m * sc
            for j, (a, mem, kind) in enumerate(pl):
                qc[i, j, :len(a)], ql[i, j], qk[i, j] = a, len(a), 1 if mem else 2
                if mem:
                    tg[i, j] = sum(parts[q] for q in mem) * sc
            srcs.append(src)
        return mix, tg, qc, ql, qk, srcs


def batch_to(bt, dev):
    mix, tg, qc, ql, qk, srcs = bt
    return (*(torch.from_numpy(z).to(dev) for z in (mix, tg, qc)), ql, torch.from_numpy(qk).to(dev), srcs)


# ---------------- model ----------------

def stft_j(x):  # [B, n] -> complex [B, NB_J, T], T = n // HOP_J + 1
    return torch.stft(x.float(), FFT_J, HOP_J, window=torch.hann_window(FFT_J, device=x.device), return_complex=True)


def band_edges_j(rules=((500, 4), (1000, 8), (2000, 16), (4000, 32), (8000, 64), (FS, 128))):
    hz = np.arange(NB_J) * FS / FFT_J
    e, b = [0], 0
    for lim, w in rules:
        while b < NB_J and hz[b] < lim:
            b = min(b + w, NB_J)
            e.append(b)
    return e


def rope_tables(T, dh, dev, base=10000.0):
    inv = 1.0 / base ** (torch.arange(0, dh, 2, device=dev, dtype=torch.float32) / dh)
    ang = torch.arange(T, device=dev, dtype=torch.float32)[:, None] * inv[None]
    return ang.cos(), ang.sin()


def rope(x, c, s):  # x [..., L, dh]; c, s [L, dh / 2]
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack([x1 * c - x2 * s, x1 * s + x2 * c], -1).flatten(-2)


class Blk(nn.Module):
    """Pre-norm self-attention + FFN on [S, L, d], with rotary positions along L when tables are given."""

    def __init__(self, d, h):
        super().__init__()
        self.h = h
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.o = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x, cs=None):
        S, L, d = x.shape
        q, k, v = self.qkv(self.n1(x)).view(S, L, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        if cs is not None:
            c, s = cs[0][:L].to(q.dtype), cs[1][:L].to(q.dtype)
            q, k = rope(q, c, s), rope(k, c, s)
        x = x + self.o(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(S, L, d))
        return x + self.ff(self.n2(x))


class XBlk(nn.Module):
    """Pre-norm cross-attention from tokens [S, L, d] to a memory [S, M, d]."""

    def __init__(self, d, h):
        super().__init__()
        self.h = h
        self.n1, self.nm = nn.LayerNorm(d), nn.LayerNorm(d)
        self.q, self.kv, self.o = nn.Linear(d, d), nn.Linear(d, 2 * d), nn.Linear(d, d)

    def forward(self, x, mem):
        S, L, d = x.shape
        q = self.q(self.n1(x)).view(S, L, self.h, d // self.h).transpose(1, 2)
        k, v = self.kv(self.nm(mem)).view(S, mem.shape[1], 2, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        return x + self.o(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(S, L, d))


class Axial(nn.Module):
    def __init__(self, d, h, layers, ckpt):
        super().__init__()
        self.t_blocks = nn.ModuleList(Blk(d, h) for _ in range(layers))
        self.b_blocks = nn.ModuleList(Blk(d, h) for _ in range(layers))
        self.h, self.ckpt = h, ckpt

    def run(self, blk, *args):
        return checkpoint(blk, *args, use_reentrant=False) if self.ckpt and self.training else blk(*args)

    def layer(self, i, x, cs):  # x [B, T, nb, d]
        B, T, nb, d = x.shape
        y = self.run(self.t_blocks[i], x.transpose(1, 2).reshape(B * nb, T, d), cs).view(B, nb, T, d).transpose(1, 2)
        return self.run(self.b_blocks[i], y.reshape(B * T, nb, d)).view(B, T, nb, d)


class Head(nn.Module):
    """[B, T, nb, d] -> frame latents [B, T, dz]: per-band projection to dp, the frame's bands flattened, then a 2-layer MLP."""

    def __init__(self, nb, d, dp, dz):
        super().__init__()
        self.n, self.proj = nn.LayerNorm(d), nn.Linear(d, dp)
        self.mlp = nn.Sequential(nn.Linear(nb * dp, 2 * dz), nn.GELU(), nn.Linear(2 * dz, dz))

    def forward(self, x):
        B, T = x.shape[:2]
        return self.mlp(self.proj(self.n(x)).reshape(B, T, -1))


class Enc(nn.Module):
    def __init__(self, d=192, heads=6, layers=6, dz=256, dp=32, ckpt=True):
        super().__init__()
        e = band_edges_j()
        self.nb, self.wmax = len(e) - 1, max(b - a for a, b in zip(e[:-1], e[1:]))
        idx = torch.zeros(self.nb, self.wmax, dtype=torch.long)
        valid = torch.zeros(self.nb, self.wmax, dtype=torch.bool)
        for i, (a, b) in enumerate(zip(e[:-1], e[1:])):
            idx[i, :b - a] = torch.arange(a, b)
            valid[i, :b - a] = True
        self.register_buffer("idx", idx, persistent=False)
        self.register_buffer("valid", valid, persistent=False)
        self.w_in = nn.Parameter(torch.randn(self.nb, self.wmax, d) / math.sqrt(self.wmax))
        self.b_in = nn.Parameter(torch.zeros(self.nb, d))
        self.band = nn.Parameter(torch.randn(self.nb, d) * 0.02)
        self.ax = Axial(d, heads, layers, ckpt)
        self.head = Head(self.nb, d, dp, dz)
        self.d, self.h = d, heads

    def trunk(self, mag):  # [B, NB_J, T] (scaled by the mixture's RMS) -> tokens [B, T, nb, d]
        f = mag.pow(0.5).transpose(1, 2)[:, :, self.idx] * self.valid
        x = torch.einsum("btnw,nwd->btnd", f, self.w_in) + self.b_in + self.band
        cs = rope_tables(x.shape[1], self.d // self.h, x.device)
        for i in range(len(self.ax.t_blocks)):
            x = self.ax.layer(i, x, cs)
        return x

    def forward(self, mag):
        return self.head(self.trunk(mag))


class Pred(nn.Module):
    def __init__(self, nb, d=192, heads=6, layers=6, dz=256, dp=32, ckpt=True, q_shape=(ajepa.NLAYERS, ajepa.NTOK, ajepa.D)):
        super().__init__()
        nl, m, dq = q_shape  # the query encoder's memory (pal.qenc.SHAPES); Audio-JEPA's by default
        self.qw = nn.Parameter(torch.zeros(nl))
        self.q_in = nn.Linear(dq, d)
        self.q_pos = nn.Parameter(torch.randn(m, d) * 0.02)
        self.q_pool = nn.Linear(d, d)
        self.n_in = nn.LayerNorm(d)
        self.ax = Axial(d, heads, layers, ckpt)
        self.x_blocks = nn.ModuleList(XBlk(d, heads) for _ in range(layers))
        self.head = Head(nb, d, dp, dz)
        self.d, self.h = d, heads

    def memory(self, qh):  # [Q, NL, M, D] (Audio-JEPA: 13, 128, 768) -> [Q, M, d]
        h = F.layer_norm(qh.float(), (qh.shape[-1],))
        return self.q_in((h * torch.softmax(self.qw, 0)[None, :, None, None]).sum(1)) + self.q_pos

    def forward(self, xm, qh):  # xm [Q, T, nb, d] the mixture's tokens per query -> [Q, T, dz]
        mem = self.memory(qh)
        x = self.n_in(xm) + self.q_pool(mem.mean(1))[:, None, None]
        Q, T, nb, d = x.shape
        cs = rope_tables(T, d // self.h, x.device)
        for i in range(len(self.x_blocks)):
            x = self.ax.layer(i, x, cs)
            x = self.ax.run(self.x_blocks[i], x.reshape(Q, T * nb, d), mem.to(x.dtype)).view(Q, T, nb, d)
        return self.head(x)


class BJEPA(nn.Module):
    def __init__(self, d=192, heads=6, enc_layers=6, pred_layers=6, dz=256, dp=32, ckpt=True, q_shape=(ajepa.NLAYERS, ajepa.NTOK, ajepa.D),
                 recon=False):
        super().__init__()
        self.enc = Enc(d, heads, enc_layers, dz, dp, ckpt)
        self.pred = Pred(self.enc.nb, d, heads, pred_layers, dz, dp, ckpt, q_shape)
        # --recon_w > 0 ("Banquet-JEPA.md", 8c): a head from each latent frame to the log magnitude of the signal E encoded
        self.rec = nn.Sequential(nn.Linear(dz, 512), nn.GELU(), nn.Linear(512, NB_J)) if recon else None


def build(args, ckpt=True):
    return BJEPA(args["d"], args["heads"], args["enc_layers"], args["pred_layers"], args["dz"], args["dp"], ckpt,
                 qenc.SHAPES[args.get("qenc") or "ajepa"], recon=(args.get("recon_w") or 0) > 0)


def qencode(q, wav):
    """A query encoder from pal.qenc, or a bare Audio-JEPA module (older callers) -> memory [Q, NL, M, D]."""
    return ajepa.encode(q, wav) if isinstance(q, nn.Module) else q.encode(wav)


def param_counts(model):
    c = lambda m: round(sum(p.numel() for p in m.parameters()) / 1e6, 3)
    q = sum(p.numel() for n, p in model.pred.named_parameters() if n.startswith(("qw", "q_in", "q_pos", "q_pool")))
    return {"enc": c(model.enc), "pred": c(model.pred), "pred_query_adapter": round(q / 1e6, 3), "total": c(model)}


def load_ckpt(path, dev):
    st = torch.load(path, map_location=dev)
    m = build(st["args"], ckpt=False).to(dev)
    m.load_state_dict(st["model"])
    return m.eval(), st["args"]


# ---------------- forward and loss ----------------

def j_forward(model, aj, bt, rng=None, oracle=True, pred=True):
    """-> dict of edge-trimmed float latents zp (predicted; None without pred), zt (E of the target; silence for absent
    queries; None without oracle), zm (E of the mixture), activity masks, and the inputs the readout needs."""
    mix, tg, qc, ql, qk = bt[:5]
    B, nq, n = tg.shape
    flat = qk.flatten()
    sel = (flat > 0).nonzero().squeeze(1)
    qmix = torch.div(sel, nq, rounding_mode="floor")
    present = flat[sel] == 1
    X = stft_j(mix).abs()
    s = X.pow(2).mean((1, 2), keepdim=True).sqrt() + 1e-5
    mag = X / s
    T = mag.shape[-1]
    Tm = mag.new_zeros(len(sel), NB_J, T)
    if present.any():
        Tm[present] = stft_j(tg.flatten(0, 1)[sel[present]]).abs() / s[qmix[present]]
    lens = [int(v) for v in np.asarray(ql).reshape(-1)[sel.cpu().numpy()]]
    qh = qencode(aj, ajepa.prep(qc.flatten(0, 1)[sel], lens, FS, rng)) if pred else None
    with torch.autocast("cuda", dtype=torch.float16, enabled=mix.is_cuda and ajepa.AMP):
        xm = model.enc.trunk(mag)
        zm = model.enc.head(xm)
        zt = model.enc(Tm) if oracle else None
        zp = model.pred(xm[qmix], qh) if pred else None
    pm, pt = mag.pow(2).sum(1), Tm.pow(2).sum(1)
    ref = pm.mean(1)
    sl = slice(EDGE_J, T - EDGE_J)
    out = {"zp": None if zp is None else zp.float()[:, sl], "zt": None if zt is None else zt.float()[:, sl], "zm": zm.float()[:, sl],
           "act_t": (pt > ACT_DB * ref[qmix, None])[:, sl], "act_m": (pm > ACT_DB * ref[:, None])[:, sl],
           "mag": mag[..., sl], "Tm": Tm[..., sl], "qmix": qmix, "present": present, "sel": sel, "T": T}
    rec = getattr(model, "rec", None)
    if rec is not None and zt is not None:  # each latent frame's reconstruction of its own input (--recon_w)
        out["rec_t"], out["rec_m"] = rec(out["zt"]), rec(out["zm"])
        out["lmag_t"], out["lmag_m"] = torch.log(out["Tm"] + 1e-3).transpose(1, 2), torch.log(out["mag"] + 1e-3).transpose(1, 2)
    return out


def vc_terms(z, gamma=1.0, eps=1e-4):
    """VICReg variance hinge and covariance (off-diagonal squares / dim) over rows z [N, D] -> (var, cov, mean std)."""
    if z.shape[0] < 16:
        zero = z.sum() * 0
        return zero, zero, zero
    z = z - z.mean(0)
    std = torch.sqrt(z.var(0) + eps)
    c = (z.T @ z) / (z.shape[0] - 1)
    off = c - torch.diag(torch.diag(c))
    return F.relu(gamma - std).mean(), off.pow(2).sum() / z.shape[1], std.mean()


_GEN = {}
REG_LAM = {"visreg": 0.6, "sigreg": 0.05}  # each paper's starting value: VISReg's for small datasets, LeJEPA's default
REG_SLICES = {"visreg": 4096, "sigreg": 1024}


def reg_gen(seed, dev):
    """Random directions come from their own generator, seeded by --seed, so they leave the global RNG alone."""
    k = str(dev)
    if k not in _GEN:
        _GEN[k] = torch.Generator(device=dev).manual_seed(10007 + seed)
    return _GEN[k]


def unit_dirs(D, K, g, dev):
    w = torch.randn(D, K, generator=g, device=dev)
    return w / w.norm(dim=0, keepdim=True)


def visreg_terms(z, K, g):
    """VISReg (arXiv 2606.02572, Algorithm 1) over rows z [N, D], fp32, unweighted sum of:
    center mean(mu^2); scale mean((1 - sigma)^2) with the population std; shape: z centred and divided by sg(sigma),
    projected on K random unit directions (new each call), sorted, squared distance to the standard normal quantiles
    Phi^-1(i / (N + 1)), mean over N and K."""
    N, D = z.shape
    if N < 16:
        return z.sum() * 0
    mu = z.mean(0)
    zc = z - mu
    std = (zc.pow(2).mean(0) + 1e-8).sqrt()
    zn = zc / (std.detach() + 1e-4)
    p = torch.sort(zn @ unit_dirs(D, K, g, z.device), dim=0).values
    q = torch.special.ndtri(torch.arange(1, N + 1, device=z.device, dtype=z.dtype) / (N + 1))
    return mu.pow(2).mean() + (1 - std).pow(2).mean() + (p - q[:, None]).pow(2).mean()


def sigreg_terms(z, M, rows, g, knots=17, tmax=5.0):
    """SIGReg (LeJEPA, arXiv 2511.08544, its listing) over rows z [N, D], fp32: no centring; at most `rows` rows drawn at
    random; M random unit directions (new each call); the Epps-Pulley statistic against N(0, 1) by the trapezoid rule on
    17 knots over [-5, 5], weight exp(-t^2 / 2) as in the listing, times N; mean over directions. cos / sin stand in for
    the complex exponential."""
    N, D = z.shape
    if N < 16:
        return z.sum() * 0
    if N > rows:
        z = z[torch.randperm(N, generator=g, device=z.device)[:rows]]
        N = rows
    t = torch.linspace(-tmax, tmax, knots, device=z.device)
    phi = torch.exp(-0.5 * t ** 2)
    xt = (z @ unit_dirs(D, M, g, z.device)).unsqueeze(-1) * t
    err = ((torch.cos(xt).mean(0) - phi).pow(2) + torch.sin(xt).mean(0).pow(2)) * phi
    return (torch.trapz(err, t, dim=1) * N).mean()


def reg_test():
    """CPU self-test of the two new regularizers at the real shapes ([3500, 256] rows): small on N(0, I) rows, much larger
    on rank-1 and on 0.1-scaled rows, finite gradients. Exits 1 on failure."""
    torch.manual_seed(0)
    g = reg_gen(0, "cpu")
    N, D = 3500, 256
    cases = {"gauss": torch.randn(N, D), "rank1": torch.randn(N, 1) * torch.randn(1, D) / D ** 0.5 * 4, "scaled": 0.1 * torch.randn(N, D),
             "shifted": torch.randn(N, D) + 1.0}
    out, ok = {}, True
    for name, z in cases.items():
        z = z.clone().requires_grad_(True)
        vs, sg = visreg_terms(z, REG_SLICES["visreg"], g), sigreg_terms(z, REG_SLICES["sigreg"], 1024, g)
        (vs + sg).backward()
        out[name] = {"visreg": round(float(vs), 4), "sigreg": round(float(sg), 4), "vicreg_var_cov": [round(float(x), 4) for x in vc_terms(z.detach())[:2]],
                     "grad_finite": bool(torch.isfinite(z.grad).all())}
        ok &= out[name]["grad_finite"] and math.isfinite(float(vs)) and math.isfinite(float(sg))
    for k in ("visreg", "sigreg"):
        base = out["gauss"][k]
        ok &= all(out[c][k] > 5 * base + 0.05 for c in ("rank1", "scaled", "shifted"))
    print("REGTEST", "pass" if ok else "FAIL", json.dumps(out), flush=True)
    sys.exit(0 if ok else 1)


def j_loss(o, a):
    zp, zt, zm, act_t, act_m = o["zp"], o["zt"], o["zm"], o["act_t"], o["act_m"]
    tz = zt.detach() if a.sg else zt
    se = (zp - tz).pow(2).mean(-1)
    w = torch.where(act_t, 1.0, a.sil_w)
    inv = (se * w).sum() / w.sum()
    reg = getattr(a, "reg", "vicreg")
    extra = {}
    if reg == "vicreg":
        vt, ct, st = vc_terms(zt[act_t])
        vm, cm, sm = vc_terms(zm[act_m])
        loss = a.lam * inv + a.mu * (vt + vm) / 2 + a.nu * (ct + cm) / 2
    else:  # (1 - lam) * prediction + lam * regularizer, on the rows VICReg uses; VICReg's terms are logged, not trained
        with torch.no_grad():
            vt, ct, st = vc_terms(zt[act_t])
            vm, cm, sm = vc_terms(zm[act_m])
        g = reg_gen(a.seed, zt.device)
        K = a.slices or REG_SLICES[reg]
        if reg == "visreg":
            rt, rm = visreg_terms(zt[act_t], K, g), visreg_terms(zm[act_m], K, g)
        else:
            rt, rm = sigreg_terms(zt[act_t], K, a.reg_rows, g), sigreg_terms(zm[act_m], K, a.reg_rows, g)
        lam = REG_LAM[reg] if a.reg_lam is None else a.reg_lam
        loss = (1 - lam) * inv + lam * (rt + rm) / 2
        extra = {"reg_t": rt, "reg_m": rm}
    parts = {"inv": inv, "inv_act": se[act_t].mean() if act_t.any() else inv * 0, "var_t": vt, "cov_t": ct, "std_t": st,
             "var_m": vm, "cov_m": cm, "std_m": sm, "act": act_t.float().mean(), **extra}
    if (~act_t).any():
        parts["inv_sil"] = se[~act_t].mean()
    if (~o["present"]).any():
        parts["inv_absent"] = se[~o["present"]].mean()
    if (getattr(a, "recon_w", 0) or 0) > 0 and "rec_t" in o:  # normalised MSE (1 - pooled R^2), on the rows VICReg uses
        nmse = lambda p, t: (p - t).pow(2).sum() / ((t - t.mean(0)).pow(2).sum() + 1e-6)
        rt = nmse(o["rec_t"][act_t], o["lmag_t"][act_t])
        rm = nmse(o["rec_m"][act_m], o["lmag_m"][act_m])
        loss = loss + a.recon_w * (rt + rm) / 2
        parts["rec_t"], parts["rec_m"] = rt, rm
    return loss, parts


# ---------------- readout ----------------

def mel_fb(dev, n_mels=64, lo=30.0, hi=16000.0):
    f = np.arange(NB_J) * FS / FFT_J
    mel = lambda x: 2595 * np.log10(1 + x / 700)
    pts = 700 * (10 ** (np.linspace(mel(lo), mel(hi), n_mels + 2) / 2595) - 1)
    fb = np.stack([np.clip(np.minimum((f - pts[m]) / (pts[m + 1] - pts[m]), (pts[m + 2] - f) / (pts[m + 2] - pts[m + 1])), 0, None)
                   for m in range(n_mels)])
    return torch.from_numpy(fb).float().to(dev)


def ridge_r2(Xa, Ya, Xb, Yb, alpha=1e-2):
    """Ridge fit on (Xa, Ya), pooled R^2 on (Xb, Yb). alpha is relative to the mean diagonal of the centred Gram."""
    Xa, Ya, Xb, Yb = (z.double() for z in (Xa, Ya, Xb, Yb))
    mx, my = Xa.mean(0), Ya.mean(0)
    A = (Xa - mx).T @ (Xa - mx)
    A = A + alpha * A.diagonal().mean() * torch.eye(A.shape[0], dtype=A.dtype)
    W = torch.linalg.solve(A, (Xa - mx).T @ (Ya - my))
    P = (Xb - mx) @ W + my
    return float(1 - (P - Yb).pow(2).sum() / ((Yb - Yb.mean(0)).pow(2).sum() + 1e-12))


@torch.no_grad()
def readout(model, aj, batches, dev, stride=2):
    was = model.training
    model.eval()
    fb = mel_fb(dev)
    keys = ("p", "t", "m", "y")
    S = {part: {k: [] for k in keys} for part in ("fit", "test")}
    hits = tot = 0
    abs_d, act_d, zact = [], [], []
    se_sum = ss_sum = 0.0
    zsil = None
    for bi, bt in enumerate(batches):
        o = j_forward(model, aj, batch_to(bt, dev))
        zp, zt, zm, qm, pres, at = o["zp"], o["zt"], o["zm"], o["qmix"], o["present"], o["act_t"]
        if zsil is None:
            with torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda" and ajepa.AMP):
                zsil = model.enc(torch.zeros(1, NB_J, o["T"], device=dev)).float()[0, o["T"] // 2]
        y = ((fb @ o["Tm"].pow(2)) / (fb @ o["mag"][qm].pow(2) + 1e-8)).clamp(0, 1).transpose(1, 2)
        keep = o["act_m"][qm] & pres[:, None]
        keep[:, torch.arange(keep.shape[1], device=dev) % stride != 0] = False
        part = S["fit" if bi % 2 == 0 else "test"]
        for k, v in zip(keys, (zp, zt, zm[qm], y)):
            part[k].append(v[keep].cpu())
        if (~pres).any():
            abs_d.append((zp[~pres] - zsil).pow(2).sum(-1).flatten().cpu())
        pa = at & pres[:, None]
        if pa.any():
            act_d.append((zt[pa] - zsil).pow(2).sum(-1).cpu())
            zact.append(zt[pa].cpu())
            se_sum += float((zp[pa] - zt[pa]).pow(2).sum())
            ss_sum += float((zt[pa] - zt[pa].mean(0)).pow(2).sum())
        for b in qm.unique().tolist():
            ix = ((qm == b) & pres).nonzero().squeeze(1).tolist()
            if len(ix) != 2:
                continue
            for A, Bq in (ix, ix[::-1]):
                both = at[A] & at[Bq]
                dA = (zp[A] - zt[A]).pow(2).sum(-1)
                dB = (zp[A] - zt[Bq]).pow(2).sum(-1)
                hits += int((dA < dB)[both].sum())
                tot += int(both.sum())
    cat = {part: {k: torch.cat(v) if v else torch.zeros(0) for k, v in S[part].items()} for part in S}
    f, t = cat["fit"], cat["test"]
    out = {"n_fit": int(f["y"].shape[0]), "n_test": int(t["y"].shape[0])}
    if out["n_fit"] > 300 and out["n_test"] > 300:
        out["probe_pred"] = round(ridge_r2(f["p"], f["y"], t["p"], t["y"]), 4)
        out["probe_oracle"] = round(ridge_r2(f["t"], f["y"], t["t"], t["y"]), 4)
        out["probe_mix"] = round(ridge_r2(f["m"], f["y"], t["m"], t["y"]), 4)
        out["margin"] = round(out["probe_pred"] - out["probe_mix"], 4)
    out["wq_acc"] = round(hits / tot, 4) if tot else None
    out["wq_frames"] = tot
    out["lat_r2"] = round(1 - se_sum / ss_sum, 4) if ss_sum else None
    if abs_d and act_d:
        out["absent_rel"] = round(float(torch.cat(abs_d).mean() / (torch.cat(act_d).mean() + 1e-8)), 4)
    if zact:
        Z = torch.cat(zact)
        Z = Z[torch.randperm(Z.shape[0])[:20000]]
        sd = Z.std(0)
        sv = torch.linalg.svdvals(Z - Z.mean(0))
        p = sv / sv.sum()
        out.update(erank=round(float(torch.exp(-(p * torch.log(p + 1e-12)).sum())), 2), std_mean=round(float(sd.mean()), 4),
                   std_min=round(float(sd.min()), 4), std_lt01=round(float((sd < 0.1).float().mean()), 4))
    model.train(was)
    return out


# ---------------- train ----------------

def libraries(a):
    t0 = time.time()
    tr, trn = load_named(a.train, a.limit, os.path.join(a.cache, "train"))
    va, van = load_named(a.val, a.limit, os.path.join(a.cache, "val"))
    lib_tr = Library(tr, trn, load_act(a.act_train, a.train, a.limit, os.path.join(a.cache, "train")), a.drop_fams)
    lib_va = Library(va, van, load_act(a.act_val, a.val, a.limit, os.path.join(a.cache, "val")), a.drop_fams)
    f_tr, f_va = Fine(lib_tr, a.slakh_root), Fine(lib_va, a.slakh_root)
    print(f"loaded {len(tr)} train / {len(va)} val tracks in {time.time() - t0:.0f}s | fine train {json.dumps(f_tr.report(12))}"
          f" | fine val {json.dumps(f_va.report(0))}", flush=True)
    return lib_tr, lib_va, f_tr, f_va


def samplers(a, lib_tr, lib_va, f_tr, f_va):
    kw = dict(nq=a.nq, qmin=a.qmin, qmax=a.qmax, absent_p=a.absent_p, moises_p=a.moises_p, drop_fams=a.drop_fams)
    smp = JSampler(lib_tr, f_tr, a.k, a.seconds, same_p=a.same_p, seed=1000003 * a.seed + 7, **kw)
    vs = JSampler(lib_va, f_va, a.k, a.seconds, bank=lib_tr, bank_fine=f_tr, seed=12345, augment=False, **kw)
    return smp, vs


def train(a):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(a.out, exist_ok=True)
    if os.path.exists(os.path.join(a.out, "DONE")):
        print("already done")
        return
    lib_tr, lib_va, f_tr, f_va = libraries(a)
    torch.manual_seed(a.seed)
    model = build(vars(a)).to(dev)
    aj = qenc.load(a.qenc, dev, a.ajepa, a.passt_home)
    fz = aj.m.parameters() if hasattr(aj, "m") else []
    print("params", json.dumps(param_counts(model)), f"| frozen query encoder {a.qenc}", round(sum(p.numel() for p in fz) / 1e6, 2), "M",
          "| memory", qenc.SHAPES[a.qenc], "| precision", "float16 autocast" if dev == "cuda" and ajepa.AMP else "float32", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    scaler = torch.amp.GradScaler(enabled=dev == "cuda" and ajepa.AMP)
    mt = ajepa.MemTrack(dev)
    ajepa.fail_hook(dev)
    smp, vs = samplers(a, lib_tr, lib_va, f_tr, f_va)
    q = prefetch(smp, a.bsz, threads=a.threads)
    val_batches = [vs.batch(a.bsz) for _ in range(a.val_batches)]
    print("val sampler", dict(vs.stats), flush=True)
    if a.qenc == "passt":  # the float16 path against float32, and the final-norm global token against PaSST's embedding
        b0 = batch_to(val_batches[0], dev)
        sel = (b0[4].flatten() > 0).nonzero().squeeze(1)
        lens = [int(v) for v in np.asarray(b0[3]).reshape(-1)[sel.cpu().numpy()]]
        print("PASST CHECK", json.dumps(aj.check(ajepa.prep(b0[2].flatten(0, 1)[sel], lens, FS))), flush=True)
    arng = np.random.default_rng(a.seed + 99)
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
        with torch.no_grad():
            for bt in val_batches:
                _, p = j_loss(j_forward(model, aj, batch_to(bt, dev)), a)
                for k, v in p.items():
                    vl.setdefault(k, []).append(float(v))
        vl = {k: round(float(np.mean(v)), 4) for k, v in vl.items()}
        ro = readout(model, aj, val_batches, dev)
        model.train()
        print(f"VAL step {step} {json.dumps(vl)}", flush=True)
        print(f"READOUT step {step} {json.dumps(ro)}", flush=True)
        log.write(json.dumps({"step": step, "val": vl, "readout": ro}) + "\n")
        log.flush()
        last[0] = time.time()
        return ro

    step, bad, t_start = 0, 0, time.time()
    model.train()
    while step < a.max_steps:
        lr = a.lr * min(1.0, (step + 1) / a.warmup) * (0.5 * (1 + math.cos(math.pi * step / a.max_steps)) * 0.95 + 0.05)
        for g in opt.param_groups:
            g["lr"] = lr
        bt = batch_to(q.get(), dev)
        loss, parts = j_loss(j_forward(model, aj, bt, arng), a)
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
        mt.tick()
        if step % 50 == 0 or step <= 3:
            pp = {k: round(float(v), 4) for k, v in parts.items()}
            print(f"step {step} loss {loss.item():.4f} {json.dumps(pp)} lr {lr:.2e} {(time.time() - t_start) / 3600:.3f}h{mt}", flush=True)
        if step % 1000 == 0:
            print("sampler", dict(smp.stats), flush=True)
        if step % a.val_every == 0 or step == a.max_steps:
            ro = validate(step)
        if step in a.save_at:
            torch.save({"model": model.state_dict(), "step": step, "args": vars(a)}, os.path.join(a.out, f"step_{step}.pt"))
    torch.save({"model": model.state_dict(), "step": step, "args": vars(a)}, os.path.join(a.out, "final.pt"))
    json.dump({"step": step, "readout": ro, "args": vars(a)}, open(os.path.join(a.out, "final_readout.json"), "w"))
    print("sampler", dict(smp.stats), flush=True)
    open(os.path.join(a.out, "DONE"), "w").write(f"{step}\n")
    print("done", step, flush=True)


# ---------------- query encoder check ----------------

@torch.no_grad()
def knn(a):
    """Audio-JEPA as a timbre index before any training ("Banquet-JEPA.md", Query encoder check). For fine labels that
    play in >= 3 training songs, 4 s clips from up to per_label songs, encoded as queries are. Leave-one-song-out
    1-nearest-neighbour accuracy (cosine on standardised features, within each source), on fine labels and on families:
    - final: mean over tokens of the final layer;
    - mid: of block 6;
    - mel: mean log-mel, the baseline;
    - aug: augmented queries looked up among clean clips of other songs.
    Chance is the majority share."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    data, names = load_named(a.dirs, a.limit, os.path.join(a.cache, "train"))
    lib = Library(data, names, load_act(a.act_train, a.dirs, a.limit, os.path.join(a.cache, "train")), a.drop_fams)
    fine = Fine(lib, a.slakh_root)
    aj = ajepa.load(a.ajepa, dev)
    rng = np.random.default_rng(7)
    items = []
    for (src, f), pool in sorted(fine.by.items()):
        songs = {}
        for t, g in pool:
            songs.setdefault(lib.song[t], (t, g))
        if len(songs) < 3:
            continue
        for s in rng.permutation(sorted(songs))[:a.per_label]:
            x = clip_n(lib, rng, *songs[s], int(4.0 * FS))
            if x is not None:
                items.append((src, f, family(fine.coarse[(src, f)]), s, x))
    items = [items[i] for i in sorted(rng.permutation(len(items))[:a.n_clips])]
    feats = {k: [] for k in ("final", "mid", "mel", "aug")}
    for i in range(0, len(items), 16):
        ch = items[i:i + 16]
        clips = torch.from_numpy(np.stack([x for *_, x in ch])).to(dev)
        lens = [clips.shape[1]] * len(ch)
        w = ajepa.prep(clips, lens, FS)
        h = ajepa.encode(aj, w)
        feats["final"].append(h[:, -1].float().mean(1).cpu())
        feats["mid"].append(h[:, 6].float().mean(1).cpu())
        feats["mel"].append(ajepa.fbank(w)[:, :254].mean(1).cpu())
        feats["aug"].append(ajepa.encode(aj, ajepa.prep(clips, lens, FS, rng))[:, -1].float().mean(1).cpu())
    feats = {k: torch.cat(v) for k, v in feats.items()}
    src = np.array([it[0] for it in items])
    song = np.array([it[3] for it in items])
    out = {"n": len(items)}
    for lab_name, lab in (("fine", np.array([it[1] for it in items])), ("family", np.array([it[2] for it in items]))):
        for s in sorted(set(src)):
            ix = np.where(src == s)[0]
            if len(ix) < 10:
                continue
            res = {"n": len(ix), "labels": len(set(lab[ix])), "chance": round(max(Counter(lab[ix]).values()) / len(ix), 4)}
            stat = None
            for k in ("final", "mid", "mel", "aug"):
                db = feats["final" if k == "aug" else k][ix]
                mu, sd = db.mean(0), db.std(0) + 1e-6
                Fd = (db - mu) / sd
                Fd = Fd / Fd.norm(dim=1, keepdim=True)
                Fq = (feats[k][ix] - mu) / sd
                Fq = Fq / Fq.norm(dim=1, keepdim=True)
                S = Fq @ Fd.T
                S[torch.from_numpy(song[ix][:, None] == song[ix][None, :])] = -2.0
                nn_ = S.argmax(1).numpy()
                res[k] = round(float(np.mean(lab[ix][nn_] == lab[ix])), 4)
            out[f"{lab_name}/{s}"] = res
    print("KNN", json.dumps(out), flush=True)
    json.dump(out, open(a.out, "w"), indent=1)


# ---------------- calibration ----------------

def cal_select(arms, default=(25.0, 1.0), min_margin=0.05, min_wq=0.60):
    """'Banquet-JEPA.md', Calibration: arms {name: {"mu", "nu", "readout"}} -> the selection, by the rule set there.
    Amended 2026-11-24 before the calibration ran: an arm is valid only if it also clears the kill rule's bars (margin >=
    min_margin and wq_acc >= min_wq), so an arm that ignores the query (wq_acc 0.5) cannot win on margin alone.
    chosen None is then the kill rule."""
    rows, out = [], {}
    for name, r in sorted(arms.items()):
        ro = r.get("readout") or {}
        ok = ro.get("margin") is not None and all(np.isfinite(float(v)) for v in ro.values() if isinstance(v, (int, float)))
        why = []
        if not ok:
            why.append("no readout")
        else:
            if (ro.get("erank") or 0) < 16:
                why.append("erank < 16")
            if (ro.get("std_mean") or 0) < 0.3:
                why.append("std_mean < 0.3")
            if ro["margin"] < min_margin:
                why.append(f"margin < {min_margin}")
            if (ro.get("wq_acc") or 0) < min_wq:
                why.append(f"wq_acc < {min_wq}")
        rows.append({"arm": name, "mu": r["mu"], "nu": r["nu"], "valid": not why, "why": why,
                     **{k: ro.get(k) for k in ("margin", "probe_pred", "probe_mix", "probe_oracle", "wq_acc", "erank", "std_mean", "absent_rel", "lat_r2")}})
    valid = sorted((r for r in rows if r["valid"]), key=lambda r: -r["margin"])
    out["rows"] = rows
    if not valid:
        out["chosen"] = None
        return out
    dist = lambda r: abs(math.log(r["mu"] / default[0])) + abs(math.log(r["nu"] / default[1]))
    top = [r for r in valid if valid[0]["margin"] - r["margin"] <= 0.01]
    top.sort(key=lambda r: (-(r["wq_acc"] or 0), dist(r)))
    if len(top) > 1 and (top[0]["wq_acc"] or 0) - (top[1]["wq_acc"] or 0) <= 0.005:
        top = [r for r in top if (top[0]["wq_acc"] or 0) - (r["wq_acc"] or 0) <= 0.005]
        top.sort(key=dist)
    out["chosen"] = top[0]["arm"]
    out["tied"] = [r["arm"] for r in top]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "labels", "knn", "regtest"])
    ap.add_argument("--per_label", type=int, default=8)
    ap.add_argument("--n_clips", type=int, default=600)
    ap.add_argument("--train", nargs="+", default=[])
    ap.add_argument("--val", nargs="+", default=[])
    ap.add_argument("--dirs", nargs="+", default=[])
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--slakh_root", required=True)
    ap.add_argument("--ajepa", default=None)
    ap.add_argument("--qenc", choices=sorted(qenc.SHAPES), default="ajepa")
    ap.add_argument("--passt_home", default=None)
    ap.add_argument("--act_train", default=None)
    ap.add_argument("--act_val", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--k", type=int, default=16)
    ap.add_argument("--d", type=int, default=192)
    ap.add_argument("--heads", type=int, default=6)
    ap.add_argument("--enc_layers", type=int, default=6)
    ap.add_argument("--pred_layers", type=int, default=6)
    ap.add_argument("--dz", type=int, default=256)
    ap.add_argument("--dp", type=int, default=32)
    ap.add_argument("--seconds", type=float, default=6.0)
    ap.add_argument("--nq", type=int, default=2)
    ap.add_argument("--qmin", type=float, default=3.0)
    ap.add_argument("--qmax", type=float, default=8.0)
    ap.add_argument("--absent_p", type=float, default=0.15)
    ap.add_argument("--same_p", type=float, default=0.0)
    ap.add_argument("--moises_p", type=float, default=0.4)
    ap.add_argument("--drop_fams", nargs="*", default=["winds"])
    ap.add_argument("--lam", type=float, default=25.0)
    ap.add_argument("--mu", type=float, default=25.0)
    ap.add_argument("--nu", type=float, default=1.0)
    ap.add_argument("--sil_w", type=float, default=0.25)
    ap.add_argument("--sg", action="store_true")
    ap.add_argument("--recon_w", type=float, default=0.0, help="weight of the reconstruction term ('Banquet-JEPA.md', 8c); 0 = off")
    ap.add_argument("--reg", choices=["vicreg", "visreg", "sigreg"], default="vicreg")
    ap.add_argument("--reg_lam", type=float, default=None, help="visreg / sigreg: (1 - lam) * prediction + lam * regularizer; default REG_LAM")
    ap.add_argument("--slices", type=int, default=None, help="visreg / sigreg random directions; default REG_SLICES")
    ap.add_argument("--reg_rows", type=int, default=1024, help="sigreg: rows drawn per latent set per step")
    ap.add_argument("--bsz", type=int, default=8)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--max_steps", type=int, default=2000)
    ap.add_argument("--save_at", type=int, nargs="*", default=[])
    ap.add_argument("--val_every", type=int, default=500)
    ap.add_argument("--val_batches", type=int, default=24)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--stall_min", type=float, default=20.0)
    a = ap.parse_args()
    if a.cmd == "train":
        train(a)
    elif a.cmd == "knn":
        knn(a)
    elif a.cmd == "regtest":
        reg_test()
    else:  # metadata only: no audio is decoded
        from .promptsep import cache_paths, song_of
        rep = {}
        for d in a.dirs:
            jobs = cache_paths([d], a.limit, a.cache)
            lib = argparse.Namespace(names=[os.path.basename(p) for p, _ in jobs], data=[], keep=[])
            for p, _ in jobs:
                m = json.load(open(os.path.join(p, "meta.json")))
                lib.data.append((m["source"], m["classes"], None))
                lib.keep.append([g for g, c in enumerate(m["classes"]) if family(c) not in a.drop_fams])
            lib.song = [song_of(n) for n in lib.names]
            rep[d] = Fine(lib, a.slakh_root).report()
        json.dump(rep, open(a.out, "w"), indent=1)
        for d, r in rep.items():
            print("LABELS", d, json.dumps({k: v for k, v in r.items() if k != "top"}), "| top", json.dumps(r["top"][:25]), flush=True)


if __name__ == "__main__":
    main()
