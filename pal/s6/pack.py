"""Pack MoisesDB into one random-access cache per song, and cut the fixed query pool (Gate 0).

Per song `<out>/<song>/`:
  stems.npy    int16 [n, G, 2]  per-fine-class stem sums, interleaved so one contiguous read gets
                                every stem of a crop (the HDD cost is one seek, not G seeks)
  act.npy      float32 [G, H]   mean power (true level) per 0.5 s hop, for active-crop sampling
  query.npy    int16 [G, 2, 441000] mono 10 s clips: [0] highest onset strength, [1] fixed random
  meta.json    classes, scale (x_true = int16 / 32767 / scale), per-query scales and starts
The mixture is always recomputed as the sum of stems. meta.json is written last (atomic marker).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import soundfile as sf

from .manifest import load as load_manifest
from .ontology import moises_class

FS = 44100
HOP_ACT = FS // 2
QLEN = 10 * FS


def read_track(path):
    a, fs = sf.read(path, dtype="float32", always_2d=True)
    if fs != FS:
        raise ValueError(f"{path}: fs {fs}")
    if a.shape[1] == 1:
        a = np.repeat(a, 2, axis=1)
    return a[:, :2]


def song_stems(song_dir):
    """-> classes (sorted), float32 [G, n, 2] per-class sums."""
    d = json.load(open(os.path.join(song_dir, "data.json")))
    groups = {}
    for st in d["stems"]:
        for t in st["tracks"]:
            c = moises_class(st["stemName"], t["trackType"])
            f = os.path.join(song_dir, st["stemName"], f"{t['id']}.{t.get('extension', 'wav')}")
            groups.setdefault(c, []).append(f)
    classes = sorted(groups)
    parts = []
    for c in classes:
        xs = [read_track(f) for f in sorted(groups[c])]
        n = max(len(x) for x in xs)
        acc = np.zeros((n, 2), np.float32)
        for x in xs:
            acc[:len(x)] += x
        parts.append(acc)
    n = max(len(p) for p in parts)
    out = np.zeros((len(classes), n, 2), np.float32)
    for g, p in enumerate(parts):
        out[g, :len(p)] = p
    return classes, out


def power_hops(x, hop=HOP_ACT):
    """x [n, 2] -> mean power per hop (the last partial hop is zero padded)."""
    h = int(np.ceil(len(x) / hop))
    y = np.zeros((h * hop, 2), np.float32)
    y[:len(x)] = x
    return np.square(y, dtype=np.float32).reshape(h, hop * 2).mean(1)


def onset_start(mono, qlen=QLEN, hop=512):
    """Start sample of the qlen window with the highest mean librosa onset strength (as Banquet)."""
    import librosa
    if len(mono) <= qlen:
        return 0
    env = librosa.onset.onset_strength(y=mono, sr=FS, hop_length=hop)
    win = qlen // hop
    if len(env) <= win:
        return 0
    cs = np.concatenate([[0.0], np.cumsum(env, dtype=np.float64)])
    start = int(np.argmax(cs[win:] - cs[:-win])) * hop
    return min(start, len(mono) - qlen)


def random_start(mono, rng, qlen=QLEN):
    """A fixed random window among those within 20 dB of the stem's loudest window (control pool)."""
    if len(mono) <= qlen:
        return 0
    starts = np.arange(0, len(mono) - qlen + 1, FS)
    cs = np.concatenate([[0.0], np.cumsum(np.square(mono, dtype=np.float64))])
    p = (cs[starts + qlen] - cs[starts]) / qlen
    ok = starts[p >= p.max() * 0.01]
    return int(rng.choice(ok))


def to_i16(x):
    peak = float(np.abs(x).max()) if x.size else 0.0
    scale = 1.0 if peak <= 0.999 else 0.999 / peak
    return np.round(x * (scale * 32767.0)).astype(np.int16), scale


def pack_song(root, out_root, song, queries=True):
    out = os.path.join(out_root, song)
    meta_path = os.path.join(out, "meta.json")
    if os.path.exists(meta_path):
        return song, 0.0
    t0 = time.time()
    os.makedirs(out, exist_ok=True)
    classes, x = song_stems(os.path.join(root, song))
    G, n, _ = x.shape
    act = np.stack([power_hops(x[g]) for g in range(G)]).astype(np.float32)
    i16, scale = to_i16(x)
    np.save(os.path.join(out, "stems.npy"), np.ascontiguousarray(i16.transpose(1, 0, 2)))
    np.save(os.path.join(out, "act.npy"), act)
    qmeta = []
    if queries:
        rng = np.random.default_rng(zlib.crc32(song.encode()))
        q = np.zeros((G, 2, QLEN), np.int16)
        for g in range(G):
            mono = x[g].mean(1)
            starts = [onset_start(mono), random_start(mono, rng)]
            scales = []
            for k, s in enumerate(starts):
                clip = mono[s:s + QLEN]
                if len(clip) < QLEN:  # tile short stems, as Banquet's fit_query does
                    clip = np.tile(clip, QLEN // max(len(clip), 1) + 1)[:QLEN]
                q[g, k], sc = to_i16(clip)
                scales.append(sc)
            qmeta.append({"starts": starts, "scales": scales})
        np.save(os.path.join(out, "query.npy"), q)
    meta = {"song": song, "classes": classes, "n": int(n), "scale": float(scale), "query": qmeta,
            "mix_peak": float(np.abs(x.sum(0)).max())}
    with open(meta_path + ".tmp", "w") as f:
        json.dump(meta, f)
    os.replace(meta_path + ".tmp", meta_path)
    return song, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--folds", type=int, nargs="*", default=[1, 2, 3, 4, 5])
    ap.add_argument("--no-queries", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    man = load_manifest(a.manifest)
    # validation and training songs first, so experiments can start before the pack finishes
    order = {4: 0, 1: 1, 2: 1, 3: 1, 5: 2}
    songs = sorted((s for s, r in man["songs"].items() if r["fold"] in a.folds),
                   key=lambda s: (order[man["songs"][s]["fold"]], s))
    if a.limit:
        songs = songs[:a.limit]
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    fails = []
    with ProcessPoolExecutor(a.workers) as ex:
        futs = {ex.submit(pack_song, a.root, a.out, s, not a.no_queries): s for s in songs}
        for i, f in enumerate(as_completed(futs)):
            try:
                f.result()
            except Exception as e:
                fails.append(futs[f])
                print(f"FAIL {futs[f]}: {e!r}", flush=True)
            if (i + 1) % 10 == 0 or i + 1 == len(songs):
                el = time.time() - t0
                print(f"packed {i + 1}/{len(songs)} in {el:.0f}s", flush=True)
    print(f"PACK_DONE fails={len(fails)} {time.time() - t0:.0f}s", flush=True)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
