"""Gate 0: the reproducible artist-grouped MoisesDB 5-fold split (spec section 1.6 / 4).

Stricter than Banquet's genre-stratified split: no artist appears in two folds. Folds 1-3 train,
fold 4 validation, fold 5 test. The assignment is a seeded search over greedy artist placements that
keeps fold sizes close and spreads fine classes; the largest artist (60 of 240 songs) is forced into
a training fold.

    python -m pal.s6.manifest --root <moisesdb> --out pal/s6/split_artist5.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter, defaultdict

import numpy as np

from .ontology import CLASSES, moises_class

TRAIN_FOLDS, VAL_FOLD, TEST_FOLD = (1, 2, 3), 4, 5


def scan(root):
    songs = {}
    for s in sorted(os.listdir(root)):
        p = os.path.join(root, s, "data.json")
        if not os.path.exists(p):
            continue
        d = json.load(open(p))
        classes = sorted({moises_class(st["stemName"], t["trackType"]) for st in d["stems"] for t in st["tracks"]})
        bleed = any(t.get("has_bleed") for st in d["stems"] for t in st["tracks"])
        songs[s] = {"artist": d["artist"], "genre": d.get("genre"), "classes": classes, "bleed": bool(bleed)}
    return songs


def assign(songs, seed=0, trials=4000):
    by_artist = defaultdict(list)
    for s, m in songs.items():
        by_artist[m["artist"]].append(s)
    artists = sorted(by_artist, key=lambda a: (-len(by_artist[a]), a))
    cls_total = Counter(c for m in songs.values() for c in m["classes"])
    vec = {a: np.array([sum(c in songs[s]["classes"] for s in by_artist[a]) for c in CLASSES], float)
           for a in artists}
    weight = np.array([1.0 / max(cls_total[c], 5) for c in CLASSES])
    target_cls = np.array([cls_total[c] for c in CLASSES], float) / 5
    n = len(songs)
    big = artists[0]
    best, best_cost = None, float("inf")
    rng = np.random.default_rng(seed)
    for trial in range(trials):
        order = [big] + list(rng.permutation(artists[1:]))
        # larger artists first with random jitter, so sizes stay balanced
        jitter = {a: len(by_artist[a]) * rng.uniform(0.7, 1.3) for a in order[1:]}
        order = [big] + sorted(order[1:], key=lambda a: -jitter[a])
        size = np.zeros(5)
        cc = np.zeros((5, len(CLASSES)))
        fold_of = {}
        for i, a in enumerate(order):
            if i == 0:
                f = 0
            else:
                # fill the emptiest folds; random tie-break among near-empty ones
                cand = np.flatnonzero(size <= size.min() + rng.integers(0, 8))
                f = int(rng.choice(cand))
            fold_of[a] = f
            size[f] += len(by_artist[a])
            cc[f] += vec[a]
        other = size[1:]
        cost = float(((cc - target_cls) ** 2 * weight).sum()) + 0.5 * float(((other - (n - size[0]) / 4) ** 2).sum())
        # val and test folds must each cover as many classes as possible
        cost += 3.0 * float((cc[3] == 0).sum() + (cc[4] == 0).sum())
        if cost < best_cost:
            best, best_cost = dict(fold_of), cost
    out = {}
    for a, f in best.items():
        for s in by_artist[a]:
            out[s] = f + 1
    return out


def build(root, seed=0):
    songs = scan(root)
    folds = assign(songs, seed)
    rows = {s: {"fold": folds[s], "artist": songs[s]["artist"], "classes": songs[s]["classes"],
                "bleed": songs[s]["bleed"]} for s in sorted(songs)}
    payload = json.dumps(rows, sort_keys=True).encode()
    support = {c: [sum(1 for r in rows.values() if r["fold"] == f and c in r["classes"]) for f in range(1, 6)]
               for c in CLASSES}
    return {"seed": seed, "train_folds": list(TRAIN_FOLDS), "val_fold": VAL_FOLD, "test_fold": TEST_FOLD,
            "songs_per_fold": [sum(1 for r in rows.values() if r["fold"] == f) for f in range(1, 6)],
            "artists_per_fold": [len({r["artist"] for r in rows.values() if r["fold"] == f}) for f in range(1, 6)],
            "class_song_support": support,
            "sha256": hashlib.sha256(payload).hexdigest(),
            "note": "artist-grouped; stricter than Banquet's genre-stratified split, not comparable fold-for-fold",
            "songs": rows}


def load(path):
    m = json.load(open(path))
    payload = json.dumps(m["songs"], sort_keys=True).encode()
    assert hashlib.sha256(payload).hexdigest() == m["sha256"], "split manifest checksum mismatch"
    arts = defaultdict(set)
    for r in m["songs"].values():
        arts[r["artist"]].add(r["fold"])
    assert all(len(v) == 1 for v in arts.values()), "an artist appears in two folds"
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    m = build(a.root, a.seed)
    json.dump(m, open(a.out, "w"), indent=1)
    print("songs/fold", m["songs_per_fold"], "artists/fold", m["artists_per_fold"])
    print("sha256", m["sha256"])
    for c in CLASSES:
        print(f"{c:26s} {m['class_song_support'][c]}")


if __name__ == "__main__":
    main()
