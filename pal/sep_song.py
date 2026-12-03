"""Mask-separator (v2) objects for a user-song clip, written in the usersong layout so analyze.py / execute.py run unchanged."""
import argparse
import json
import os

import numpy as np
import soundfile as sf
import torch

from .objects import frame_energy
from .sep_eval import apply, load_model, song_masks, to_partition
from .usersong import audioset_tags

FS = 44100


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio", required=True)
    ap.add_argument("--clip", default=None, help="start:end seconds (default: whole song)")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min_db", type=float, default=-30.0)
    ap.add_argument("--labels", default="ckpt/audioset_labels.csv")
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count())))
    mix = sf.read(a.audio, dtype="float32", always_2d=True)[0].T
    c0 = 0.0
    if a.clip:
        c0, c1 = (float(v) for v in a.clip.split(":"))
        mix = mix[:, int(c0 * FS) : int(c1 * FS)]
    mix = np.ascontiguousarray(mix)
    model = load_model(a.ckpt, "cpu")
    pm = to_partition(song_masks(model, mix.mean(0), "cpu"), mix.mean(0), a.min_db)
    audio = apply(pm, mix)
    print(len(audio) - 1, "objects", flush=True)
    od = os.path.join(a.out, "objects")
    os.makedirs(od, exist_ok=True)
    mix_e = float((mix ** 2).sum())
    tags = audioset_tags(audio, a.labels, "cpu")
    desc = []
    for k, x in enumerate(audio):
        name = "residual" if k == len(audio) - 1 else f"obj{k:02d}"
        np.save(os.path.join(od, name + ".npy"), x.astype(np.float32))
        sf.write(os.path.join(od, name + ".wav"), x.T, FS, subtype="FLOAT")
        fe = frame_energy(x)
        d = {"id": name, "loudness_db": float(10 * np.log10((x ** 2).sum() / mix_e + 1e-12)),
             "active_frac": float((10 * np.log10(fe / fe.max() + 1e-12) > -30).mean()), "audioset": tags[k]}
        desc.append(d)
        print(json.dumps(d), flush=True)
    json.dump({"audio": os.path.basename(a.audio), "seconds": mix.shape[1] / FS, "clip_start_s": c0, "method": "sepmask_v2",
               "objects": desc}, open(os.path.join(a.out, "objects.json"), "w"), indent=1)
    print("partition max abs err", float(np.abs(audio.sum(0) - mix).max()))


if __name__ == "__main__":
    main()
