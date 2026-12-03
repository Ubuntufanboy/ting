"""Separate one query's stem from a song: the query is any audio clip of the wanted instrument.

    python -m pal.s6.separate --ckpt run/best.pt --passt-home <passt dir> \
        --mix song.wav --query clip.wav --out est.wav [--residual rest.wav]

The query is embedded like the training pool: mono, the 10 s window with the highest onset strength
(tiled if shorter), PaSST-OpenMIC at 32 kHz. The mixture is processed in 4 s chunks with 50 % overlap.
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import soundfile as sf
import torch
import torchaudio.functional as taF

from .evaluate import load_ckpt, separate_long
from .pack import QLEN, onset_start
from .queries import Passt

FS = 44100


def load_audio(path):
    x, fs = sf.read(path, dtype="float32", always_2d=True)
    x = torch.from_numpy(x.T[:2].copy())
    if x.shape[0] == 1:
        x = x.repeat(2, 1)
    if fs != FS:
        x = taF.resample(x, fs, FS)
    return x


def query_embedding(path, passt_home, device):
    mono = load_audio(path).mean(0).numpy()
    s = onset_start(mono)
    clip = mono[s:s + QLEN]
    if len(clip) < QLEN:
        clip = np.tile(clip, QLEN // max(len(clip), 1) + 1)[:QLEN]
    enc = Passt(passt_home, device)
    return enc(taF.resample(torch.from_numpy(np.ascontiguousarray(clip))[None].to(device), FS, enc.sr))[0].cpu()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--passt-home", required=True)
    ap.add_argument("--mix", required=True)
    ap.add_argument("--query", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--residual")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--raw", action="store_true", help="raw weights instead of EMA")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    q = query_embedding(a.query, a.passt_home, a.device)
    model, ck = load_ckpt(a.ckpt, a.device, use_ema=not a.raw)
    mix = load_audio(a.mix)
    t = time.time()
    est = separate_long(model, mix, q, a.device, batch=a.batch)
    dt = time.time() - t
    peak = float(est.abs().max())
    sf.write(a.out, est.T.numpy(), FS, subtype="FLOAT" if peak > 1 else "PCM_24")
    if a.residual:
        sf.write(a.residual, (mix - est).T.numpy(), FS, subtype="FLOAT")
    lvl = 10 * np.log10(float(est.pow(2).mean()) / (float(mix.pow(2).mean()) + 1e-12) + 1e-12)
    print(f"SEPARATED step {ck.get('step')} {mix.shape[-1] / FS:.1f}s in {dt:.1f}s "
          f"({mix.shape[-1] / FS / dt:.1f}x real time), estimate {lvl:.1f} dB re mix, peak {peak:.2f}")


if __name__ == "__main__":
    main()
