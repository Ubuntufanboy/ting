"""Frozen Audio-JEPA query encoder for Banquet-JEPA ("Banquet-JEPA.md"). The weights are ltuncay/Audio-JEPA on the
Hugging Face Hub (MIT licence; Tuncay, Labbe, Benetos, Pellegrini, ICME 2025, arXiv 2507.02915).

Vendored here so no upstream code or flash-attn is needed:
- AudioJEPA: a ViT-B/16 whose parameter names match the checkpoint's encoder.* keys. The attention keys are qkv and
  proj, as in the flash-attn shim of the model card's inference_example.py.
- fbank: a batched port of torchaudio.compliance.kaldi.fbank for the settings of inference_example.py:
  - 32 kHz, 128 mel bins from 20 Hz to 16 kHz;
  - a hop of 10 s / 256 = 39.0625 ms and a window of 2.5 hops (Hanning), FFT padded to a power of two;
  - per frame: DC removal and 0.97 pre-emphasis; log power, floored at float32 eps;
  - the waveform's mean removed first;
  - zero-padded or cut to 256 frames. A full 10 s clip gives 254 frames plus 2 zero frames, as upstream.
  pal-ajepa (scripts/kaggle/ajepa) checks both against the upstream code and torchaudio.

Patch grid: the input is [B, 1, 256 time, 128 mel] in 16x16 patches, so 16 time x 8 frequency = 128 tokens of 768.
Token i sits at time i // 8 and band i % 8, and each token spans 625 ms. The model card's config.json has the two grid
sizes swapped.

Queries (prep):
- A 44.1 kHz clip is resampled to 32 kHz by FFT. An optional speed factor shifts pitch and tempo together.
- It is optionally augmented, RMS-normalised to -20 dBFS (random gain within 6 dB when augmenting), and looped with
  20 ms cross-fades to exactly 10 s.
- The model only takes 10 s, and its zero padding is loud, not silent, in the log domain.

Augmentation (training queries only):
- speed/pitch: +-2.5 semitones;
- EQ: smooth random bells, tilt, and optional high- and low-cut;
- synthetic reverb and pink noise at 25-45 dB SNR;
- a random loop offset.
Distortion and saturation are deliberately left out, because they would cross class lines (clean vs distorted guitar).
"""
import math
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SR, CLIP_S, N_MELS, T_BINS = 32000, 10, 128, 256
N_CLIP = SR * CLIP_S
D, DEPTH, HEADS = 768, 12, 12
GRID_T, GRID_F = 16, 8
NTOK = GRID_T * GRID_F
NLAYERS = DEPTH + 1  # encode() returns every block's output plus the final norm
_HOP_MS = (CLIP_S * 1000) / T_BINS
_WIN_MS = 2.5 * _HOP_MS
SHIFT = int(SR * _HOP_MS * 0.001)  # the same expressions torchaudio uses for its window properties
SIZE = int(SR * _WIN_MS * 0.001)
NPAD = 1 << (SIZE - 1).bit_length()
XFADE = int(0.02 * SR)
# PAL_FP32=1: float32 compute on CUDA, no float16 autocast or GradScaler (here, pal.qenc and pal.bjepa train / readout).
# For Pascal GPUs, where float16 attention runs about 7x slower than float32. Unset, float16 autocast as before.
AMP = os.environ.get("PAL_FP32", "0") != "1"


# ---------------- encoder ----------------

class _Attn(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv, self.proj = nn.Linear(D, 3 * D), nn.Linear(D, D)

    def forward(self, x):
        b, n, d = x.shape
        q, k, v = self.qkv(x).reshape(b, n, 3, HEADS, d // HEADS).permute(2, 0, 3, 1, 4).unbind(0)
        return self.proj(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, n, d))


class _Mlp(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1, self.act, self.fc2 = nn.Linear(D, 4 * D), nn.GELU(), nn.Linear(4 * D, D)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


class _Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1, self.attn, self.norm2, self.mlp = nn.LayerNorm(D), _Attn(), nn.LayerNorm(D), _Mlp()

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class _Patch(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Conv2d(1, D, kernel_size=16, stride=16)


class AudioJEPA(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch_embed = _Patch()
        self.pos_embed = nn.Parameter(torch.zeros(1, NTOK, D), requires_grad=False)
        self.blocks = nn.ModuleList(_Block() for _ in range(DEPTH))
        self.norm = nn.LayerNorm(D)

    def forward(self, spec, layers=False):
        """spec [B, 256, 128] log mel -> [B, 128, D]; with layers, [B, 13, 128, D] (each block's output, then the norm)."""
        x = self.patch_embed.proj(spec[:, None]).flatten(2).transpose(1, 2) + self.pos_embed
        hs = []
        for blk in self.blocks:
            x = blk(x)
            hs.append(x)
        x = self.norm(x)
        return torch.stack(hs + [x], 1) if layers else x


def load(path, dev):
    """encoder.pt written by pal-ajepa (the checkpoint's encoder.* keys with the prefix stripped) -> frozen model."""
    m = AudioJEPA()
    m.load_state_dict(torch.load(path, map_location="cpu"), strict=True)
    return m.to(dev).eval().requires_grad_(False)


# ---------------- features ----------------

_BANKS = {}


def mel_banks(dev):
    """torchaudio.compliance.kaldi.get_mel_banks for these settings, padded with one zero column -> [128, NPAD/2 + 1]."""
    nfb = NPAD / 2
    width = SR / NPAD
    lo, hi = 1127.0 * math.log(1.0 + 20.0 / 700.0), 1127.0 * math.log(1.0 + (SR // 2) / 700.0)
    delta = (hi - lo) / (N_MELS + 1)
    b = torch.arange(N_MELS).unsqueeze(1)
    left, center, right = lo + b * delta, lo + (b + 1.0) * delta, lo + (b + 2.0) * delta
    mel = (1127.0 * (1.0 + (width * torch.arange(nfb)) / 700.0).log()).unsqueeze(0)
    up, down = (mel - left) / (center - left), (right - mel) / (right - center)
    bins = torch.max(torch.zeros(1), torch.min(up, down))
    return F.pad(bins, (0, 1)).to(dev)


def fbank(x):
    """x [B, n] float at 32 kHz -> log mel [B, 256, 128], as inference_example.compute_mel_spec on each row."""
    x = x.float()
    x = x - x.mean(1, keepdim=True)
    fr = x.unfold(1, SIZE, SHIFT)
    fr = fr - fr.mean(-1, keepdim=True)
    fr = fr - 0.97 * torch.cat([fr[..., :1], fr[..., :-1]], -1)
    fr = fr * torch.hann_window(SIZE, periodic=False, device=x.device)
    p = torch.fft.rfft(fr, n=NPAD).abs().pow(2)
    key = str(x.device)
    if key not in _BANKS:
        _BANKS[key] = mel_banks(x.device)
    m = torch.matmul(p, _BANKS[key].T).clamp_min(torch.finfo(torch.float32).eps).log()
    if m.shape[1] < T_BINS:
        m = F.pad(m, (0, 0, 0, T_BINS - m.shape[1]))
    return m[:, :T_BINS]


# ---------------- queries ----------------

def is7(n):
    for p in (2, 3, 5, 7):
        while n % p == 0:
            n //= p
    return n == 1


def smooth7(lo):
    """Smallest 7-smooth integer >= lo. cuFFT has fast kernels for radices 2, 3, 5 and 7; any other length takes the
    Bluestein path, which needs several times the workspace and crashed two arms sharing a T4 (pal-bj-smoke v2)."""
    n = max(1, int(math.ceil(lo)))
    while not is7(n):
        n += 1
    return n


def near7(x):
    """Nearest 7-smooth integer to x > 0."""
    up, dn = smooth7(x), max(1, int(math.floor(x)))
    while not is7(dn):
        dn -= 1
    return up if up - x <= x - dn else dn


def resample(x, sr_in, speed=1.0, gain_fn=None):
    """x [n] at sr_in -> [m] at SR by FFT, played `speed` times faster (pitch and tempo x speed); gain_fn(Hz) -> linear
    gain per output bin, applied in the same transform. Both transform lengths are 7-smooth: with SR / sr_in = b / a in
    lowest terms, the input is zero-padded to a * t (t 7-smooth) and the output is b * t' (t' = t at speed 1, else the
    7-smooth number nearest t / speed, so the speed is nearly as asked), then cut back to the input's span."""
    n = x.shape[0]
    g = math.gcd(SR, int(sr_in))
    a, b = int(sr_in) // g, SR // g
    t = smooth7(n / a)
    t2 = t if speed == 1.0 else near7(t / speed)
    n1, n2 = a * t, b * t2
    X = torch.fft.rfft(x, n1)
    K = n2 // 2 + 1
    Y = X.new_zeros(K)
    k = min(K, X.shape[0])
    Y[:k] = X[:k]
    if gain_fn is not None:
        Y = Y * gain_fn(torch.arange(K, device=x.device, dtype=torch.float32) * SR / n2)
    return (torch.fft.irfft(Y, n2) * (n2 / n1))[:max(1, round(n * n2 / n1))]


def eq_gain(f, rng):
    """Random smooth EQ over frequencies f [K] (Hz): 2-4 Gaussian bells in log frequency (+-9 dB, 0.3-1.2 octaves),
    a tilt of +-1.5 dB per octave about 1 kHz, and a 12 dB/octave high-cut or low-cut with probability 0.25 each."""
    lf = torch.log2(f.clamp_min(20.0))
    g = torch.zeros_like(f)
    for _ in range(int(rng.integers(2, 5))):
        c, s, a = rng.uniform(math.log2(60), math.log2(12000)), rng.uniform(0.3, 1.2), rng.uniform(-9, 9)
        g = g + a * torch.exp(-((lf - c) ** 2) / (2 * s * s))
    g = g + rng.uniform(-1.5, 1.5) * (lf - math.log2(1000))
    if rng.random() < 0.25:
        g = g - 12 * F.relu(math.log2(math.exp(rng.uniform(math.log(40), math.log(250)))) - lf)
    if rng.random() < 0.25:
        g = g - 12 * F.relu(lf - math.log2(math.exp(rng.uniform(math.log(3000), math.log(12000)))))
    return 10 ** (g.clamp(-30, 12) / 20)


def _rms(y):
    return y.pow(2).mean().sqrt() + 1e-8


def reverb(y, rng):
    """Synthetic room: exponentially decaying noise, RT60 0.15-1.2 s, 0-20 ms pre-delay, wet share 0.1-0.5."""
    rt = rng.uniform(0.15, 1.2)
    L = int(min(1.2 * rt, 1.5) * SR)
    t = torch.arange(L, device=y.device, dtype=torch.float32) / SR
    tail = F.pad(torch.randn(L, device=y.device) * torch.exp(-6.908 * t / rt), (int(rng.uniform(0, 0.02) * SR), 0))
    n = y.shape[0] + tail.shape[0] - 1
    nf = 1 << (n - 1).bit_length()
    wet = torch.fft.irfft(torch.fft.rfft(y, nf) * torch.fft.rfft(tail, nf), nf)[: y.shape[0]]
    w = rng.uniform(0.1, 0.5)
    return (1 - w) * y + w * wet * (_rms(y) / _rms(wet))


def pink(y, rng):
    n = y.shape[0]
    nf = 1 << (n - 1).bit_length()  # a power of 2, cut back to n
    X = torch.fft.rfft(torch.randn(nf, device=y.device))
    f = torch.arange(X.shape[0], device=y.device, dtype=torch.float32).clamp_min(1.0)
    p = torch.fft.irfft(X / f.sqrt(), nf)[:n]
    return y + p * (_rms(y) / _rms(p)) * 10 ** (-rng.uniform(25, 45) / 20)


def loop_to(y, n_out, off=0):
    """y [L] -> [n_out]: y repeated with linear cross-fades of 20 ms (summing to 1), read from `off` past the first fade."""
    L = y.shape[0]
    xf = max(1, min(XFADE, L // 4))
    if L >= n_out + off:
        return y[off:off + n_out]
    step = L - xf
    reps = (n_out + off) // step + 2
    ramp = torch.linspace(0, 1, xf + 2, device=y.device)[1:-1]
    w = torch.ones(L, device=y.device)
    w[:xf], w[-xf:] = ramp, ramp.flip(0)
    out = y.new_zeros(reps * step + xf)
    for r in range(reps):
        out[r * step:r * step + L] += y * w
    return out[xf + off:xf + off + n_out]


def mem_report(dev):
    """Device memory now, for failure lines: free / total on the whole device (other processes included), and this
    process's reserved and allocated."""
    if not str(dev).startswith("cuda"):
        return "cpu"
    free, tot = torch.cuda.mem_get_info(dev)
    g = 2 ** 30
    return (f"device free {free / g:.2f}/{tot / g:.2f}GiB | reserved {torch.cuda.memory_reserved(dev) / g:.2f}GiB | "
            f"allocated {torch.cuda.memory_allocated(dev) / g:.2f}GiB | peak reserved {torch.cuda.max_memory_reserved(dev) / g:.2f}GiB")


class MemTrack:
    """Memory for step lines: this process's peak allocated and peak reserved, and the least free memory on the whole
    device seen after any step (so other processes on the GPU count). The smoke gate reads reserved and minfree."""

    def __init__(self, dev):
        self.on = str(dev).startswith("cuda")
        self.minfree = float("inf")

    def tick(self):
        if self.on:
            self.minfree = min(self.minfree, torch.cuda.mem_get_info()[0])

    def __str__(self):
        if not self.on:
            return ""
        g = 2 ** 30
        return (f" peak {torch.cuda.max_memory_allocated() / g:.2f}GiB res {torch.cuda.max_memory_reserved() / g:.2f}GiB"
                f" minfree {self.minfree / g:.2f}GiB")


def fail_hook(dev):
    """On an uncaught RuntimeError, print the device's memory before the traceback."""
    old = sys.excepthook

    def hook(t, v, tb):
        if issubclass(t, RuntimeError):
            print(f"FAIL {v!r} | {mem_report(dev)}", flush=True)
        old(t, v, tb)

    sys.excepthook = hook


def prep(clips, lens, sr_in, rng=None):
    """clips [Q, n] float on the device, lens [Q] valid samples -> [Q, N_CLIP] at 32 kHz. rng (numpy Generator) turns
    on the training augmentation; None gives the plain, deterministic query used for evaluation. A failure prints the
    lengths and the device's memory, then re-raises."""
    try:
        return _prep(clips, lens, sr_in, rng)
    except RuntimeError as e:
        print(f"PREP FAIL {e!r} | lens {[int(v) for v in lens]} | {mem_report(clips.device)}", flush=True)
        raise


def _prep(clips, lens, sr_in, rng):
    out = []
    for q in range(clips.shape[0]):
        x = clips[q, :int(lens[q])].float()
        if rng is None:
            y, off, gdb = resample(x, sr_in), 0, 0.0
        else:
            sp = 2 ** (rng.uniform(-2.5, 2.5) / 12) if rng.random() < 0.8 else 1.0
            y = resample(x, sr_in, sp, (lambda f: eq_gain(f, rng)) if rng.random() < 0.85 else None)
            if rng.random() < 0.4:
                y = reverb(y, rng)
            if rng.random() < 0.3:
                y = pink(y, rng)
            off, gdb = int(rng.integers(0, max(1, y.shape[0] - XFADE))), rng.uniform(-6, 6)
        y = y / _rms(y) * 10 ** ((-20 + gdb) / 20)
        out.append(loop_to(y, N_CLIP, off))
    return torch.stack(out)


@torch.no_grad()
def encode(model, wav):
    """wav [Q, N_CLIP] at 32 kHz -> every layer's tokens [Q, 13, 128, 768] (float16 on CUDA)."""
    spec = fbank(wav)
    with torch.autocast("cuda", dtype=torch.float16, enabled=wav.is_cuda and AMP):
        return model(spec, layers=True)
