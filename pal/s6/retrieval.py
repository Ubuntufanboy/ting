"""Gate 2.1 frozen retrieval screen. Query = an evaluation-fold (song, class) embedding; gallery =
train-fold (song, class) embeddings; relevant = same fine class (so always a different song, and
with the artist-grouped split a different artist). Scores are cosine similarity after subtracting
the gallery mean (every encoder gets the same treatment).

Reports macro mAP over classes (>= 3 eval queries), and hard-negative R@1: among gallery items of
the query's class and of its sibling classes only, is the nearest one the right class?"""
from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict

import numpy as np

from .manifest import load as load_manifest
from .ontology import PARENT


def screen(npz, manifest, eval_folds=(4,), row=0):
    man = load_manifest(manifest)["songs"]
    z = np.load(npz)
    gal, ev = [], []
    for k in z.files:
        song, cls = k.split("|")
        f = man[song]["fold"]
        if f in (1, 2, 3):
            gal.append((cls, z[k][row]))
        elif f in eval_folds:
            ev.append((cls, z[k][row]))
    G = np.stack([v for _, v in gal]).astype(np.float64)
    mu = G.mean(0)

    def unit(x):
        x = x - mu
        return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-9)

    G = unit(G)
    gcls = np.array([c for c, _ in gal])
    ap, hard = defaultdict(list), defaultdict(list)
    for cls, v in ev:
        rel = gcls == cls
        if not rel.any():
            continue
        s = G @ unit(v.astype(np.float64))
        order = np.argsort(-s)
        r = rel[order]
        prec = np.cumsum(r) / np.arange(1, len(r) + 1)
        ap[cls].append(float((prec * r).sum() / r.sum()))
        sib = np.array([PARENT[c] == PARENT[cls] for c in gcls])
        if (sib & ~rel).any():
            idx = np.flatnonzero(sib)
            hard[cls].append(float(gcls[idx[np.argmax(s[idx])]] == cls))
    use = [c for c in ap if len(ap[c]) >= 3]
    return {"macro_map": float(np.mean([np.mean(ap[c]) for c in use])),
            "micro_map": float(np.mean([x for c in ap for x in ap[c]])),
            "hardneg_r1_macro": float(np.mean([np.mean(hard[c]) for c in use if c in hard])),
            "classes": len(use), "queries": int(sum(len(v) for v in ap.values())),
            "dim": int(G.shape[1]),
            "per_class_ap": {c: round(float(np.mean(ap[c])), 3) for c in sorted(ap)},
            "per_class_hardneg_r1": {c: round(float(np.mean(hard[c])), 3) for c in sorted(hard)}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=os.path.join(os.path.dirname(__file__), "split_artist5.json"))
    ap.add_argument("--out")
    ap.add_argument("npz", nargs="+")
    a = ap.parse_args()
    res = {}
    for p in a.npz:
        name = os.path.basename(p)[:-4]
        res[name] = {w: screen(p, a.manifest, (4,), r) for r, w in enumerate(("onset", "random"))}
        for w, v in res[name].items():
            print(f"GATE21 {name:14s} {w:6s} macro_mAP {v['macro_map']:.4f} hardneg_R@1 "
                  f"{v['hardneg_r1_macro']:.4f} micro_mAP {v['micro_map']:.4f} dim {v['dim']}", flush=True)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
