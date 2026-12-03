"""Training windows for the mask separator (sepmask.py), cut on CPU.

Per track: W windows of L seconds of the class-grouped stems (Slakh: stems summed by inst_class, or with --level stem
one target per stem; MUSDB: drums / bass / other; MoisesDB: one group per stem:trackType with all drum tracks as one
group and vocals left out). For MUSDB and MoisesDB each stereo channel is its own track. Output is one directory per
track holding meta.json and one mono FLAC per group with the W windows concatenated. Every group is scaled by the same
factor so that each window's mix peaks <= 0.99. The mix itself is not stored; the trainer sums the groups after
augmentation. Existing outputs are skipped, so a requeued shard resumes; --max_gb stops a shard once its output
reaches that size (Kaggle caps /kaggle/working at 20 GB).

MoisesDB split (by crc32 of the song id): % 5 == 0 is the held-out test set used by the Kaggle diagnostic and must
never be trained on; % 25 == 1 is validation; the rest is train.
"""
import argparse
import glob
import json
import os
import time
import zlib

import numpy as np
import soundfile as sf

from . import slakh
from .latent_cache import load_musdb, musdb_items, slakh_items

FS = 44100


def moises_split(song_id):
    h = zlib.crc32(song_id.encode())
    return "test" if h % 5 == 0 else "validation" if h % 25 == 1 else "train"


def moises_tracks(song, vocals=False):
    """-> [(stem, trackType, path)], vocals left out unless asked for."""
    d = json.load(open(os.path.join(song, "data.json")))
    out = []
    for st in d.get("stems", []):
        stem = st.get("stemName", "")
        for tr in st.get("tracks", []):
            f = os.path.join(song, stem, f"{tr.get('id')}.{tr.get('extension', 'wav')}")
            if os.path.exists(f):
                out.append((stem, tr.get("trackType") or stem, f))
    if not out:
        out = [(os.path.basename(os.path.dirname(f)),) * 2 + (f,) for f in sorted(glob.glob(os.path.join(song, "*", "*.wav")))]
    return out if vocals else [t for t in out if "vocal" not in t[0].lower()]


def moises_items(root, split):
    for s in sorted(glob.glob(os.path.join(root, "*"))):
        if os.path.isdir(s) and moises_split(os.path.basename(s)) == split:
            for ch in "LR":
                yield "moises_" + os.path.basename(s)[:18] + "_" + ch, (s, ch)


def load_moises(item):
    """-> audio [G, n] (one channel), group names (drums, else stem:trackType)."""
    song, ch = item
    g = {}
    for stem, fine, f in moises_tracks(song):
        key = "drums" if stem == "drums" else f"{stem}:{fine}"
        x, fs = sf.read(f, dtype="float32", always_2d=True)
        assert fs == FS
        x = x[:, "LR".index(ch) if x.shape[1] == 2 else 0]
        if key in g:
            n = max(len(g[key]), len(x))
            g[key] = np.pad(g[key], (0, n - len(g[key]))) + np.pad(x, (0, n - len(x)))
        else:
            g[key] = x
    n = max(len(x) for x in g.values())
    names = sorted(g)
    return np.stack([np.pad(g[k], (0, n - len(g[k]))) for k in names]), names


def windows(mix, rng, w, length, hop):
    """W non-overlapping window starts, drawn from the loudest 70 % of candidate positions."""
    starts = np.arange(0, max(1, len(mix) - length), hop)
    rms = np.array([np.sqrt(np.mean(mix[s : s + length] ** 2)) for s in starts])
    ok = starts[rms >= np.quantile(rms, 0.3)] if len(starts) > 3 else starts
    picked = []
    for s in rng.permutation(ok):
        if all(abs(s - p) >= length for p in picked):
            picked.append(int(s))
        if len(picked) == w:
            break
    return sorted(picked)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["slakh", "musdb", "moises"], required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--windows", type=int, default=4)
    ap.add_argument("--seconds", type=float, default=8.0)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--level", choices=["class", "stem"], default="class")
    ap.add_argument("--max_gb", type=float, default=None)
    a = ap.parse_args()
    items = list({"slakh": slakh_items, "musdb": musdb_items, "moises": moises_items}[a.source](a.root, a.split))
    items = items[a.shard :: a.nshards][: a.limit]
    L = int(a.seconds * FS)
    total = 0
    for name, item in items:
        if a.max_gb and total / 1e3 > a.max_gb:
            print(f"max_gb reached after {total:.0f} MB", flush=True)
            break
        d = os.path.join(a.out, a.split, name)
        if os.path.exists(os.path.join(d, "meta.json")):
            continue
        t0 = time.time()
        try:
            if a.source == "slakh":
                parts = list(slakh.stems(item))
                n = max(len(x) for _, _, x in parts)
                audio = np.stack([np.pad(x, (0, n - len(x))) for _, _, x in parts])
                cls = [i.get("inst_class") or "Unknown" for _, i, _ in parts]
            elif a.source == "moises":
                audio, cls = load_moises(item)
            else:
                audio, info = load_musdb(item)
                cls = [i["inst_class"] for i in info]
        except Exception as e:
            print(name, "load failed:", repr(e), flush=True)
            continue
        if a.level == "stem" or a.source == "moises":  # one target per stem; "classes" keeps each stem's class (for same-class swaps)
            keep = [j for j in range(len(audio)) if np.abs(audio[j]).max() > 1e-4]
            names, groups = [cls[j] for j in keep], audio[keep]
        else:
            names = sorted(set(cls))
            groups = np.stack([audio[[j for j, c in enumerate(cls) if c == g]].sum(0) for g in names])
        mix = groups.sum(0)
        rng = np.random.default_rng(zlib.crc32(name.encode()))
        starts = windows(mix, rng, a.windows, L, FS)
        if not starts or len(mix) < L:
            print(name, "too short", flush=True)
            continue
        out = np.zeros((len(names), len(starts) * L), np.float32)
        for i, s in enumerate(starts):
            seg = groups[:, s : s + L]
            out[:, i * L : (i + 1) * L] = seg * min(1.0, 0.99 / (np.abs(seg.sum(0)).max() + 1e-9))
        os.makedirs(d + ".tmp", exist_ok=True)
        for g, x in enumerate(out):
            sf.write(os.path.join(d + ".tmp", f"{g}.flac"), np.clip(x, -1, 1), FS, subtype="PCM_16")
        json.dump({"source": a.source, "classes": names, "windows": len(starts), "length": L, "starts": starts},
                  open(os.path.join(d + ".tmp", "meta.json"), "w"))
        os.replace(d + ".tmp", d)
        mb = sum(os.path.getsize(os.path.join(d, f)) for f in os.listdir(d)) / 1e6
        total += mb
        print(f"{name} groups {len(names)} windows {len(starts)} {mb:.1f} MB {time.time() - t0:.0f}s", flush=True)
    print(f"shard total {total:.0f} MB", flush=True)


if __name__ == "__main__":
    main()
