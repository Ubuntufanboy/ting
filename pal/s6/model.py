"""sepv6 separator: band-split front end, dual-path backbone, query FiLM, per-band complex mask.

`SepNet.forward(mix_audio, q)` returns the *separated* audio and spectrogram (never the mask), so a
mask can not be mistaken for a spectrogram. Every residual is added exactly once, inside the block
that owns it (`Residual` convention: each *Block.forward returns x + f(norm(x)); stacks never add x
again).

Backbones:
  bsrnn : Banquet's 8 (time BiGRU, band BiGRU) residual pairs
  dual  : L x [band-axis RoPE MHSA, SwiGLU, time-axis operator]
          time operator: mamba2 (pure-PyTorch chunked SSD) | mamba1 (sm_61 CUDA) | gru | rope
All normalisation is token-wise RMSNorm (spec invariant 3). Everything is FP32-safe.
"""
from __future__ import annotations

import math
import os
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

FS = 44100
N_FFT = 2048
HOP = 441
NF = N_FFT // 2 + 1


# --------------------------------------------------------------------------- STFT
def _window(device):
    return torch.hann_window(N_FFT, periodic=True, device=device, dtype=torch.float32)


def stft(x):
    """[..., n] -> complex [..., F, T]; window-L2 normalised (torchaudio normalized=True, as Banquet)."""
    shp = x.shape
    w = _window(x.device)
    y = torch.stft(x.reshape(-1, shp[-1]).float(), N_FFT, HOP, window=w, center=True,
                   pad_mode="reflect", normalized=False, return_complex=True)
    y = y / w.pow(2).sum().sqrt()
    return y.reshape(*shp[:-1], y.shape[-2], y.shape[-1])


def istft(s, length):
    shp = s.shape
    w = _window(s.device)
    y = torch.istft(s.reshape(-1, shp[-2], shp[-1]) * w.pow(2).sum().sqrt(), N_FFT, HOP, window=w,
                    center=True, normalized=False, length=length)
    return y.reshape(*shp[:-2], length)


# --------------------------------------------------------------------------- band specs
def _mel_slaney_fb(n_mels):
    """librosa.filters.mel(sr=44100, n_fft=2048, n_mels) (Slaney scale), [n_mels, F]."""
    f_sp, min_log_hz = 200.0 / 3.0, 1000.0
    min_log_mel, logstep = min_log_hz / f_sp, math.log(6.4) / 27.0

    def hz2mel(f):
        return f / f_sp if f < min_log_hz else min_log_mel + math.log(f / min_log_hz) / logstep

    def mel2hz(m):
        return np.where(m < min_log_mel, m * f_sp, min_log_hz * np.exp(logstep * (m - min_log_mel)))

    pts = mel2hz(np.linspace(hz2mel(0.0), hz2mel(FS / 2), n_mels + 2))
    freqs = np.linspace(0.0, FS / 2, NF)
    lo, ce, hi = pts[:-2, None], pts[1:-1, None], pts[2:, None]
    return np.maximum(0.0, np.minimum((freqs - lo) / (ce - lo), (hi - freqs) / (hi - ce)))


def _musical_fb(n_bands=64):
    """query-bandit `musical_filterbank` (rectangular, log-spaced, overlapping)."""
    df = FS / N_FFT
    f_max, f_min = FS / 2, FS / N_FFT
    mult = 2.0 ** (math.log2(f_max / f_min) / n_bands)

    def hz2midi(f):
        return 12.0 * math.log2(f / 440.0) + 69.0

    midi = np.linspace(max(0.0, hz2midi(f_min)), hz2midi(f_max), n_bands)
    hz = 440.0 * 2.0 ** ((midi - 69.0) / 12.0)
    lo = np.floor(hz / mult / df).astype(int)
    hi = np.ceil(hz * mult / df).astype(int)
    fb = np.zeros((n_bands, NF))
    for i in range(n_bands):
        fb[i, lo[i]:hi[i] + 1] = 1.0
    fb[0, :lo[0]] = 1.0
    fb[-1, hi[-1] + 1:] = 1.0
    return fb


def band_spec(kind, merge="uniform"):
    """-> (list of (start, end), list of per-bin merge weights that sum to 1 over bands)."""
    if kind == "mel60":
        tri = _mel_slaney_fb(60)
        mask = tri > 0
        mask[0, 0] = True
        mask[-1, -1] = True
    elif kind == "musical64":
        tri = _musical_fb(64)
        mask = tri > 0
        merge = "uniform"
    else:
        raise ValueError(kind)
    specs = []
    for k in range(mask.shape[0]):
        nz = np.flatnonzero(mask[k])
        specs.append((int(nz[0]), int(nz[-1]) + 1))
    w = np.zeros((len(specs), NF))
    for k, (s, e) in enumerate(specs):
        if merge == "triangular":
            w[k, s:e] = np.maximum(tri[k, s:e] / tri[:, s:e].max(), 1e-8)
        else:
            w[k, s:e] = 1.0
    total = w.sum(0)
    assert (total > 0).all(), "band split leaves a gap"
    w = w / total
    return specs, [w[k, s:e].astype(np.float32) for k, (s, e) in enumerate(specs)]


def _buckets(widths, ratio=1.3, slack=6):
    """Group bands of similar width so the padded batched GEMMs waste little."""
    order = sorted(range(len(widths)), key=lambda k: widths[k])
    out, cur = [], []
    for k in order:
        if cur and widths[k] > max(widths[cur[0]] * ratio, widths[cur[0]] + slack):
            out.append(cur)
            cur = []
        cur.append(k)
    out.append(cur)
    return out


class _Bucket(nn.Module):
    """Index maps between the flat [4*F] stereo real/imag vector and padded [nb, 4*W] band slots.

    Flat layout: ((channel * F) + f) * 2 + reim. Slot layout: ((channel * W) + f) * 2 + reim.
    """
    def __init__(self, ks, specs, weights):
        super().__init__()
        W = max(specs[k][1] - specs[k][0] for k in ks)
        nb = len(ks)
        idx = np.zeros((nb, 4 * W), np.int64)
        valid = np.zeros((nb, 4 * W), np.float32)
        mw = np.zeros((nb, 4 * W), np.float32)
        for i, k in enumerate(ks):
            s, e = specs[k]
            for c in range(2):
                for r in range(2):
                    slot = (c * W + np.arange(e - s)) * 2 + r
                    idx[i, slot] = (c * NF + np.arange(s, e)) * 2 + r
                    valid[i, slot] = 1.0
                    mw[i, slot] = weights[k]
        self.W, self.nb = W, nb
        self.register_buffer("ks", torch.tensor(ks), persistent=False)
        self.register_buffer("idx", torch.from_numpy(idx.reshape(-1)), persistent=False)
        self.register_buffer("valid", torch.from_numpy(valid), persistent=False)
        self.register_buffer("mergew", torch.from_numpy(mw), persistent=False)
        self.register_buffer("count", torch.from_numpy(valid.sum(1)), persistent=False)


def _linear_init(w, b, fan_in):
    bound = 1.0 / math.sqrt(fan_in)
    nn.init.uniform_(w, -bound, bound)
    if b is not None:
        nn.init.uniform_(b, -bound, bound)


class BandEncoder(nn.Module):
    """Per band: RMSNorm over its 4*f_k values, then a band-specific Linear to D."""
    def __init__(self, buckets, n_bands, D):
        super().__init__()
        self.buckets, self.n_bands, self.D = buckets, n_bands, D
        self.gain, self.weight, self.bias = nn.ParameterList(), nn.ParameterList(), nn.ParameterList()
        for bk in buckets:
            W4 = 4 * bk.W
            g, w, b = torch.ones(bk.nb, W4), torch.zeros(bk.nb, W4, D), torch.zeros(bk.nb, D)
            for i in range(bk.nb):
                m = bk.valid[i].bool()
                tmp, tb = torch.empty(int(m.sum()), D), torch.empty(D)
                _linear_init(tmp, tb, int(m.sum()))
                w[i][m], b[i] = tmp, tb
            self.gain.append(nn.Parameter(g))
            self.weight.append(nn.Parameter(w))
            self.bias.append(nn.Parameter(b))

    def forward(self, xflat):  # [N, 4F] -> [N, K, D]
        N = xflat.shape[0]
        outs, order = [], []
        for bk, g, w, b in zip(self.buckets, self.gain, self.weight, self.bias):
            x = xflat.index_select(1, bk.idx).view(N, bk.nb, 4 * bk.W) * bk.valid
            rms = torch.rsqrt(x.pow(2).sum(-1, keepdim=True) / bk.count[None, :, None] + 1e-8)
            x = x * rms * g
            y = torch.bmm(x.transpose(0, 1), w).transpose(0, 1) + b
            outs.append(y)
            order.append(bk.ks)
        z = torch.cat(outs, 1)
        inv = torch.argsort(torch.cat(order))
        return z.index_select(1, inv)


class MaskDecoder(nn.Module):
    """Banquet NormMLP per band: RMSNorm -> Linear(D, H) -> Tanh -> Linear(H, 2*4*f_k) -> GLU.
    Band masks are merged on the 1025-bin grid with the per-bin merge weights (sum to 1).

    GLU output is a * (floor + (1 - floor) * sigmoid(g)). floor=0 is the reference GLU; floor=1 is a
    linear mask that cannot saturate (the g half is then unused)."""
    def __init__(self, buckets, D, H, floor=0.0):
        super().__init__()
        self.buckets, self.H, self.floor = buckets, H, float(floor)
        self.gain = nn.ParameterList()
        self.w1, self.b1, self.w2, self.b2 = (nn.ParameterList() for _ in range(4))
        for bk in buckets:
            W4 = 4 * bk.W
            w1, b1 = torch.empty(bk.nb, D, H), torch.empty(bk.nb, H)
            w2, b2 = torch.zeros(bk.nb, H, 2 * W4), torch.zeros(bk.nb, 2 * W4)
            _linear_init(w1, b1, D)
            for i in range(bk.nb):
                m = bk.valid[i].bool().repeat(2)
                tmp, tb = torch.empty(H, int(m.sum())), torch.empty(int(m.sum()))
                _linear_init(tmp, tb, H)
                w2[i][:, m], b2[i][m] = tmp, tb
            self.gain.append(nn.Parameter(torch.ones(bk.nb, D)))
            self.w1.append(nn.Parameter(w1))
            self.b1.append(nn.Parameter(b1))
            self.w2.append(nn.Parameter(w2))
            self.b2.append(nn.Parameter(b2))

    def forward(self, z):  # [N, K, D] -> [N, 4F] merged mask
        N = z.shape[0]
        out = z.new_zeros(N, 4 * NF)
        for j, bk in enumerate(self.buckets):
            x = z.index_select(1, bk.ks).transpose(0, 1)  # [nb, N, D]
            x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-8) * self.gain[j][:, None, :]
            h = torch.tanh(torch.bmm(x, self.w1[j]) + self.b1[j][:, None, :])
            y = torch.bmm(h, self.w2[j]) + self.b2[j][:, None, :]
            a, g = y.split(4 * bk.W, dim=-1)
            gate = torch.sigmoid(g)
            if self.floor > 0:
                gate = self.floor + (1.0 - self.floor) * gate
            m = (a * gate).transpose(0, 1) * bk.mergew  # [N, nb, 4W]
            out = out.index_add(1, bk.idx, m.reshape(N, -1))
        return out


# --------------------------------------------------------------------------- blocks
class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-8):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


def _rope_tables(L, dh, device, base=10000.0):
    inv = 1.0 / (base ** (torch.arange(0, dh, 2, device=device, dtype=torch.float32) / dh))
    ang = torch.outer(torch.arange(L, device=device, dtype=torch.float32), inv)
    return ang.cos(), ang.sin()


def _rope(x, cos, sin):  # x [N, h, L, dh]
    a, b = x[..., 0::2], x[..., 1::2]
    return torch.stack([a * cos - b * sin, a * sin + b * cos], -1).flatten(-2)


class AttnBlock(nn.Module):
    """x + MHSA(RMSNorm(x)); then x + SwiGLU(RMSNorm(x)). RoPE along the sequence axis."""
    def __init__(self, d, heads=4, ffn_mult=8 / 3, backend="math"):
        super().__init__()
        self.h, self.dh, self.backend = heads, d // heads, backend
        self.n1, self.n2 = RMSNorm(d), RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        hid = int(round(d * ffn_mult / 8) * 8)
        self.w1 = nn.Linear(d, 2 * hid, bias=False)
        self.w2 = nn.Linear(hid, d, bias=False)

    def forward(self, x):  # [N, L, D]
        N, L, D = x.shape
        q, k, v = self.qkv(self.n1(x)).view(N, L, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        cos, sin = _rope_tables(L, self.dh, x.device)
        q, k = _rope(q, cos, sin), _rope(k, cos, sin)
        from torch.nn.attention import SDPBackend, sdpa_kernel
        be = SDPBackend.MATH if self.backend == "math" else SDPBackend.EFFICIENT_ATTENTION
        with sdpa_kernel(be):
            y = F.scaled_dot_product_attention(q, k, v)
        x = x + self.out(y.transpose(1, 2).reshape(N, L, D))
        a, b = self.w1(self.n2(x)).chunk(2, -1)
        return x + self.w2(F.silu(a) * b)


class GRUBlock(nn.Module):
    """Banquet ResidualRNN: x + Linear(BiGRU(RMSNorm(x)))."""
    def __init__(self, d, hidden=256):
        super().__init__()
        self.norm = RMSNorm(d)
        self.rnn = nn.GRU(d, hidden, batch_first=True, bidirectional=True)
        self.fc = nn.Linear(2 * hidden, d)

    def forward(self, x):
        return x + self.fc(self.rnn(self.norm(x))[0])


# --------------------------------------------------------------------------- Mamba-2 SSD
def ssd_scan(x, dt, B, C, A, Q=64):
    """Chunked state-space-duality scan (Dao & Gu 2024), one scalar step size per head.

    h_t = exp(dt_t * A) h_{t-1} + dt_t * B_t (x) x_t ;  y_t = C_t . h_t
    x [N, L, H, P], dt [N, L, H] (> 0), B, C [N, L, S], A [H] (< 0). Returns y [N, L, H, P].
    Only batched matmuls plus a [nch x nch] mix of chunk states, so it is fast on Pascal.
    """
    N, L, H, P = x.shape
    S = B.shape[-1]
    pad = (-L) % Q
    if pad:
        x = F.pad(x, (0, 0, 0, 0, 0, pad))
        dt = F.pad(dt, (0, 0, 0, pad))
        B = F.pad(B, (0, 0, 0, pad))
        C = F.pad(C, (0, 0, 0, pad))
    nch = (L + pad) // Q
    x = x.view(N, nch, Q, H, P).permute(0, 1, 3, 2, 4)          # [N, c, H, Q, P]
    dt = dt.view(N, nch, Q, H).permute(0, 1, 3, 2)              # [N, c, H, Q]
    B = B.view(N, nch, Q, S)
    C = C.view(N, nch, Q, S)
    la = torch.cumsum(dt * A.view(1, 1, H, 1), dim=-1)          # log decay since chunk start
    # intra-chunk: y_i = sum_{j<=i} (C_i.B_j) dt_j exp(la_i - la_j) x_j
    CB = torch.matmul(C, B.transpose(-1, -2)).unsqueeze(2)      # [N, c, 1, Q, Q]
    diff = la.unsqueeze(-1) - la.unsqueeze(-2)                  # [N, c, H, Q, Q]
    upper = torch.ones(Q, Q, dtype=torch.bool, device=x.device).triu(1)
    decay = torch.exp(diff.masked_fill(upper, float("-inf")))
    xd = x * dt.unsqueeze(-1)                                   # dt_j x_j (kept off the Q x Q tensor)
    y = torch.matmul(CB * decay, xd)                            # [N, c, H, Q, P]
    # state contributed by each chunk, at its end: sum_j exp(la_end - la_j) dt_j x_j (x) B_j
    wend = torch.exp(la[..., -1:] - la)                         # [N, c, H, Q]
    s = torch.matmul((xd * wend.unsqueeze(-1)).transpose(-1, -2), B.unsqueeze(2))  # [N, c, H, P, S]
    if nch > 1:
        tot = torch.cumsum(la[..., -1], dim=1)                  # [N, c, H] decay through chunk c
        # state before chunk c = sum_{k<c} exp(tot[c-1] - tot[k]) s_k
        gap = tot[:, :-1].unsqueeze(2) - tot[:, :-1].unsqueeze(1)       # [N, c-1, c-1, H]
        low = torch.ones(nch - 1, nch - 1, dtype=torch.bool, device=x.device).tril(0)
        G = torch.exp(gap.masked_fill(~low[None, :, :, None], float("-inf")))
        G = G.permute(0, 3, 1, 2)                               # [N, H, c-1, c-1]
        sk = s[:, :-1].permute(0, 2, 1, 3, 4).reshape(N, H, nch - 1, P * S)
        prev = torch.matmul(G, sk).reshape(N, H, nch - 1, P, S).permute(0, 2, 1, 3, 4)
        # inter-chunk: y_i += exp(la_i) * (prev_state . C_i)
        inter = torch.matmul(C[:, 1:].unsqueeze(2), prev.transpose(-1, -2))  # [N, c-1, H, Q, P]
        inter = inter * torch.exp(la[:, 1:]).unsqueeze(-1)
        y = torch.cat([y[:, :1], y[:, 1:] + inter], dim=1)
    y = y.permute(0, 1, 3, 2, 4).reshape(N, nch * Q, H, P)
    return y[:, :L]


class SSDBranch(nn.Module):
    """One causal Mamba-2 branch (E=1: inner width = d)."""
    def __init__(self, d, state=64, head=32, conv=4, dt_min=1e-3, dt_max=1e-1, chunk=64):
        super().__init__()
        assert d % head == 0
        self.d, self.S, self.H, self.P, self.k = d, state, d // head, head, conv
        self.chunk = chunk  # SSD chunk size: compute only, the output is the same for any value
        self.in_proj = nn.Linear(d, 2 * d + 2 * state + self.H, bias=False)
        c = d + 2 * state
        self.conv = nn.Conv1d(c, c, conv, groups=c, padding=conv - 1)
        dt = torch.exp(torch.rand(self.H) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min))
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))
        self.A_log = nn.Parameter(torch.log(torch.linspace(1.0, 16.0, self.H)))
        self.D = nn.Parameter(torch.ones(d))
        self.norm = RMSNorm(d)
        self.out_proj = nn.Linear(d, d, bias=False)
        self.dt_bias._no_wd = self.A_log._no_wd = self.D._no_wd = True

    def forward(self, u):  # [N, L, d]
        N, L, d = u.shape
        z, xbc, dt = self.in_proj(u).split([d, d + 2 * self.S, self.H], dim=-1)
        xbc = F.silu(self.conv(xbc.transpose(1, 2))[..., :L].transpose(1, 2))
        x, B, C = xbc.split([d, self.S, self.S], dim=-1)
        dt = F.softplus(dt + self.dt_bias)
        y = ssd_scan(x.view(N, L, self.H, self.P), dt, B, C, -torch.exp(self.A_log), self.chunk)
        y = y.reshape(N, L, d) + x * self.D
        return self.out_proj(self.norm(y) * F.silu(z))


class BiSSMBlock(nn.Module):
    """x + fwd(RMSNorm(x)) + flip(bwd(flip(RMSNorm(x))))."""
    def __init__(self, d, kind="mamba2", state=64, chunk=64):
        super().__init__()
        self.norm = RMSNorm(d)
        if kind == "mamba2":
            self.fwd, self.bwd = SSDBranch(d, state, chunk=chunk), SSDBranch(d, state, chunk=chunk)
        else:
            from .mamba1 import Mamba1Branch
            self.fwd, self.bwd = Mamba1Branch(d, 16), Mamba1Branch(d, 16)

    def forward(self, x):
        h = self.norm(x)
        return x + self.fwd(h) + self.bwd(h.flip(1)).flip(1)


def time_block(kind, d, rnn, chunk=64):
    if kind in ("mamba2", "mamba1"):
        return BiSSMBlock(d, kind, chunk=chunk)
    if kind == "gru":
        return GRUBlock(d, rnn)
    if kind == "rope":
        return AttnBlock(d, backend="efficient")
    raise ValueError(kind)


# --------------------------------------------------------------------------- conditioning
class BottleneckFiLM(nn.Module):
    """Banquet's single FiLM after the backbone: gamma(q) * norm(z) + beta(q), 2-layer ELU MLPs.
    Banquet uses GroupNorm; the spec requires token-wise RMSNorm. gamma starts at 1."""
    def __init__(self, d, q_dim):
        super().__init__()
        self.norm = RMSNorm(d)
        self.gamma = nn.Sequential(nn.Linear(q_dim, d), nn.ELU(), nn.Linear(d, d))
        self.beta = nn.Sequential(nn.Linear(q_dim, d), nn.ELU(), nn.Linear(d, d))
        nn.init.ones_(self.gamma[2].bias)
        nn.init.zeros_(self.beta[2].bias)

    def forward(self, z, q):  # z [B, K, T, D]
        return self.norm(z) * self.gamma(q)[:, None, None, :] + self.beta(q)[:, None, None, :]


class LayerFiLM(nn.Module):
    """Multi-layer FiLM before each block's frequency attention (spec 6.1). Zero-initialised output,
    so adding it to a trained bottleneck-FiLM model leaves the model unchanged at step 0.
    `band=True` conditions on a per-band embedding built from log centre frequency and log width."""
    def __init__(self, d, q_dim, layers, specs, band=True, r=32, hidden=64):
        super().__init__()
        self.band = band
        self.wq = nn.ModuleList(nn.Linear(q_dim, r) for _ in range(layers))
        self.h = nn.ModuleList(nn.Linear(3 * r if band else r, hidden) for _ in range(layers))
        self.out = nn.ModuleList(nn.Linear(hidden, 2 * d) for _ in range(layers))
        for o in self.out:
            nn.init.zeros_(o.weight)
            nn.init.zeros_(o.bias)
        if band:
            ctr = np.array([max((s + e - 1) / 2, 0.5) * FS / N_FFT for s, e in specs])
            wid = np.array([(e - s) * FS / N_FFT for s, e in specs])
            feat = np.stack([np.log(ctr), np.log(wid)], 1)
            feat = (feat - feat.mean(0)) / feat.std(0)
            self.register_buffer("feat", torch.tensor(feat, dtype=torch.float32), persistent=False)
            self.feat_proj = nn.Linear(2, r)
            self.residual = nn.Parameter(torch.zeros(len(specs), r))

    def forward(self, i, z, q):  # z [B, K, T, D]
        qq = self.wq[i](q)  # [B, r]
        if self.band:
            E = self.feat_proj(self.feat) + self.residual  # [K, r]
            Qk = qq[:, None, :].expand(-1, E.shape[0], -1)
            Ek = E[None].expand(qq.shape[0], -1, -1)
            h = torch.cat([Qk, Ek, Qk * Ek], -1)
        else:
            h = qq[:, None, :]
        dg, b = self.out[i](F.silu(self.h[i](h))).chunk(2, -1)
        return z * (1.0 + dg[:, :, None, :]) + b[:, :, None, :]


# --------------------------------------------------------------------------- model
@dataclass
class Config:
    backbone: str = "dual"        # dual | bsrnn
    bands: str = "mel60"          # mel60 | musical64
    merge: str = "uniform"        # uniform | triangular
    D: int = 128
    L: int = 6                    # dual blocks, or BSRNN (time, band) pairs
    time_op: str = "mamba2"       # mamba2 | mamba1 | gru | rope
    rnn: int = 256
    dec_hidden: int = 512
    heads: int = 4
    film: str = "bottleneck"      # bottleneck | global_ml | band_ml (ml = multi-layer, added)
    q_dim: int = 768
    presence: bool = False
    ssm_q: int = 64
    gate_floor: float = 0.0       # 0 = reference GLU mask head; 1 = linear (cannot saturate)
    ckpt: bool = True


class SepNet(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        specs, weights = band_spec(cfg.bands, cfg.merge)
        self.specs, self.K = specs, len(specs)
        widths = [e - s for s, e in specs]
        self.buckets = nn.ModuleList(_Bucket(ks, specs, weights) for ks in _buckets(widths))
        D = cfg.D
        self.encoder = BandEncoder(self.buckets, self.K, D)
        if cfg.backbone == "bsrnn":
            self.time = nn.ModuleList(GRUBlock(D, cfg.rnn) for _ in range(cfg.L))
            self.freq = nn.ModuleList(GRUBlock(D, cfg.rnn) for _ in range(cfg.L))
        else:
            self.freq = nn.ModuleList(AttnBlock(D, cfg.heads, backend="math") for _ in range(cfg.L))
            self.time = nn.ModuleList(time_block(cfg.time_op, D, cfg.rnn, cfg.ssm_q) for _ in range(cfg.L))
        self.register_buffer("q_mean", torch.zeros(cfg.q_dim))
        self.register_buffer("q_std", torch.ones(cfg.q_dim))
        self.film = BottleneckFiLM(D, cfg.q_dim)
        self.layer_film = None
        if cfg.film in ("global_ml", "band_ml"):
            self.layer_film = LayerFiLM(D, cfg.q_dim, cfg.L, specs, band=cfg.film == "band_ml")
        self.decoder = MaskDecoder(self.buckets, D, cfg.dec_hidden, cfg.gate_floor)
        self.presence = None
        if cfg.presence:
            self.presence = nn.Sequential(nn.Linear(2 * D + cfg.q_dim, 128), nn.SiLU(), nn.Linear(128, 1))

    # each helper adds nothing itself: residuals live inside the blocks
    def _along_time(self, blk, z):  # z [B, K, T, D]
        B, K, T, D = z.shape
        return blk(z.reshape(B * K, T, D)).reshape(B, K, T, D)

    def _along_freq(self, blk, z):
        B, K, T, D = z.shape
        y = blk(z.permute(0, 2, 1, 3).reshape(B * T, K, D))
        return y.reshape(B, T, K, D).permute(0, 2, 1, 3)

    def _block(self, i, z, q):
        if self.cfg.backbone == "bsrnn":      # reference order: time first, then band
            return self._along_freq(self.freq[i], self._along_time(self.time[i], z))
        if self.layer_film is not None:
            z = self.layer_film(i, z, q)
        return self._along_time(self.time[i], self._along_freq(self.freq[i], z))

    def backbone(self, X, q):  # X complex [B, 2, F, T] -> z [B, K, T, D]
        B, C, Fq, T = X.shape
        xflat = torch.view_as_real(X).permute(0, 3, 1, 2, 4).reshape(B * T, 4 * NF)
        z = self.encoder(xflat).view(B, T, self.K, self.cfg.D).permute(0, 2, 1, 3)
        for i in range(self.cfg.L):
            if self.training and self.cfg.ckpt:
                z = checkpoint(self._block, i, z, q, use_reentrant=False)
            else:
                z = self._block(i, z, q)
        return z

    def mask(self, z):  # z [B, K, T, D] -> complex mask [B, 2, F, T]
        B, K, T, D = z.shape
        m = self.decoder(z.permute(0, 2, 1, 3).reshape(B * T, K, D))
        m = m.view(B, T, 2, NF, 2).permute(0, 2, 3, 1, 4).contiguous()
        return torch.view_as_complex(m)

    def forward(self, mix, q):
        """mix [B, 2, n] float, q [B, q_dim] raw query embedding -> dict(audio, spec, mix_spec[, pres])."""
        X = stft(mix)
        qn = (q - self.q_mean) / self.q_std
        z = self.backbone(X, qn)
        out = {}
        if self.presence is not None:
            zd = z.detach()
            pooled = torch.cat([zd.mean((1, 2)), zd.amax((1, 2)), qn], -1)
            out["pres_logit"] = self.presence(pooled).squeeze(-1)
        if self.cfg.ckpt and self.training:
            M = checkpoint(lambda a, c: self.mask(self.film(a, c)), z, qn, use_reentrant=False)
        else:
            M = self.mask(self.film(z, qn))
        S = M * X
        out["spec"] = S
        out["mix_spec"] = X
        out["audio"] = istft(S, mix.shape[-1])
        return out


def count_params(m, trainable=True):
    return sum(p.numel() for p in m.parameters() if p.requires_grad or not trainable)


def build(cfg_dict):
    return SepNet(Config(**{k: v for k, v in cfg_dict.items() if k in Config.__dataclass_fields__}))


def config_dict(m):
    return asdict(m.cfg)
