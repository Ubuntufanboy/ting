"""Precompute Lin-CAE latents for objectifier training (CPU job array).

Per track, one npz holding:
  z_mix   [C, 64, F]    E(real mix), the objectifier's input at train time (latents are only approximately additive)
  z_stems [S, C, 64, F] E(each stem), the slot targets
  z_sub   [K, C, 64, F] E(random real submixes), augmentation with real-mix encodings; sub_gains [K, S] is each
                      submix's linear stem gains (0 = stem absent)
Stems are mono 44.1 kHz. MUSDB tracks are instrumental (drums + bass + other); each channel is cached as its own
track. Latents are float16 and keep Lin-CAE's chunking: [..., chunks, 64, 108], one chunk per 10 s window at 25%
overlap (decode(z, full_length=n_samples) overlap-adds them); every row of a track has the same chunk grid. Existing outputs are skipped, so a requeued shard resumes.
"""
import argparse
import glob
import json
import os
import time
import zlib

import numpy as np
import soundfile as sf
import torch

from . import slakh

FS = 44100
MUSDB_STEMS = ("drums", "bass", "other")


def slakh_items(root, split):
    for t in slakh.tracks(root, split):
        yield "slakh_" + os.path.basename(t), t


def musdb_items(root, split):
    for t in sorted(glob.glob(os.path.join(root, split, "*"))):
        for ch in "LR":
            yield "musdb_" + os.path.basename(t).replace(" ", "_") + "_" + ch, (t, ch)


def load_slakh(t):
    parts = list(slakh.stems(t))
    n = max(len(a) for _, _, a in parts)
    audio = np.stack([np.pad(a, (0, n - len(a))) for _, _, a in parts])
    info = [{"id": sid, "inst_class": i.get("inst_class"), "program": i.get("program_num"), "is_drum": bool(i.get("is_drum")),
             "name": i.get("midi_program_name"), "plugin": i.get("plugin_name")} for sid, i, _ in parts]
    return audio, info


def load_musdb(item):
    t, ch = item
    c = "LR".index(ch)
    audio = np.stack([sf.read(os.path.join(t, s + ".wav"), dtype="float32", always_2d=True)[0][:, c] for s in MUSDB_STEMS])
    return audio, [{"id": s, "inst_class": s} for s in MUSDB_STEMS]


def submixes(audio, rng, k):
    """Random subsets of >= 2 audible stems with gains in [-6, +3] dB."""
    audible = [i for i, a in enumerate(audio) if np.sqrt(np.mean(a ** 2)) > 1e-4]
    gains = np.zeros((k, len(audio)), np.float32)
    for j in range(k):
        if len(audible) < 2:
            break
        m = rng.integers(2, len(audible) + 1)
        for i in rng.choice(audible, m, replace=False):
            gains[j, i] = 10 ** (rng.uniform(-6, 3) / 20)
    return gains[gains.any(1)]


def encode(model, rows, batch):
    zs = []
    with torch.no_grad():
        for i in range(0, len(rows), batch):
            zs.append(model.encode(torch.from_numpy(np.ascontiguousarray(rows[i : i + batch]))).numpy())
    return np.concatenate(zs).astype(np.float16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["slakh", "musdb"], required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--submixes", type=int, default=2)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None, help="tracks per shard (timing runs)")
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count())))
    from linear_cae import Autoencoder

    model = Autoencoder.from_pretrained("lin-cae", max_chunk_size=FS * 10, overlap_percentage=0.25, max_batch_size=8).eval()
    items = list(slakh_items(a.root, a.split) if a.source == "slakh" else musdb_items(a.root, a.split))
    items = items[a.shard :: a.nshards][: a.limit]
    out = os.path.join(a.out, a.split)
    os.makedirs(out, exist_ok=True)
    for name, item in items:
        path = os.path.join(out, name + ".npz")
        if os.path.exists(path):
            continue
        t0 = time.time()
        try:
            audio, info = load_slakh(item) if a.source == "slakh" else load_musdb(item)
        except Exception as e:
            print(name, "load failed:", repr(e), flush=True)
            continue
        mix = audio.sum(0)
        scale = min(1.0, 0.99 / (np.abs(mix).max() + 1e-9))  # same scale on stems and mix keeps targets consistent
        audio, mix = audio * scale, mix * scale
        rng = np.random.default_rng(zlib.crc32(name.encode()))
        gains = submixes(audio, rng, a.submixes)
        subs = gains @ audio
        subs *= np.minimum(1.0, 0.99 / (np.abs(subs).max(1, keepdims=True) + 1e-9))
        z = encode(model, np.concatenate([mix[None], audio, subs]).astype(np.float32), a.batch)
        S = len(audio)
        rms_db = 20 * np.log10(np.sqrt(np.mean(audio ** 2, 1)) + 1e-9)
        tmp = path + ".tmp.npz"
        np.savez(tmp, z_mix=z[0], z_stems=z[1 : 1 + S], z_sub=z[1 + S :], sub_gains=gains, stem_rms_db=rms_db.astype(np.float32),
                 scale=np.float32(scale), n_samples=np.int64(mix.shape[0]), info=json.dumps(info))
        os.replace(tmp, path)
        print(f"{name} stems {S} subs {len(gains)} {mix.shape[0] / FS:.0f}s latent {tuple(z.shape)} {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
