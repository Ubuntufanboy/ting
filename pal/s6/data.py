"""Training sampler and fixed validation crops over the packed MoisesDB cache.

Training example (Banquet's balanced recipe, query-bandit dataset.py):
  class ~ balanced over queryable classes -> a train song that has it -> a crop where the target is
  active (> -36 dBFS, fallback -48) -> per-stem shift (+-0.5 s), gain (+-6 dB), channel swap,
  polarity -> mixture = sum of stems, target = that class's stem -> query = the cached embedding of
  the same class from a *different* train song.
Absent-target examples are drawn only when `neg_ratio > 0` (Phase 2) and never enter the
reconstruction loss (`present` is False).
"""
from __future__ import annotations

import json
import os
import zlib
from dataclasses import dataclass

import numpy as np
import torch

from .manifest import load as load_manifest
from .ontology import CLASS_ID, CLASSES, PARENT

FS = 44100
HOP_ACT = FS // 2


class Song:
    def __init__(self, pack, sid, row):
        self.sid, self.fold, self.artist = sid, row["fold"], row["artist"]
        self.bleed = bool(row.get("bleed"))
        d = os.path.join(pack, sid)
        m = json.load(open(os.path.join(d, "meta.json")))
        self.dir, self.classes, self.n, self.scale = d, m["classes"], m["n"], m["scale"]
        self.act = np.load(os.path.join(d, "act.npy"))
        self._cum = None
        self._mm = None

    @property
    def mm(self):
        if self._mm is None:
            self._mm = np.load(os.path.join(self.dir, "stems.npy"), mmap_mode="r")
        return self._mm

    def __getstate__(self):
        s = dict(self.__dict__)
        s["_mm"] = None
        return s

    def read(self, a, b):
        """-> float32 [G, b-a, 2] at true level, one contiguous disk read."""
        x = np.array(self.mm[a:b], dtype=np.float32)
        x *= 1.0 / (32767.0 * self.scale)
        return x.transpose(1, 0, 2)

    def crop_db(self, g, L):
        """dBFS of every hop-aligned crop of length L for stem g -> (starts, db)."""
        h = int(round(L / HOP_ACT))
        cum = np.concatenate([[0.0], np.cumsum(self.act[g], dtype=np.float64)])
        nstart = len(self.act[g]) - h + 1
        if nstart <= 0:
            return np.array([0]), np.array([10 * np.log10(self.act[g].mean() + 1e-12)])
        starts = np.arange(nstart) * HOP_ACT
        ok = starts + L <= self.n
        if not ok.any():
            return np.array([0]), np.array([10 * np.log10(self.act[g].mean() + 1e-12)])
        p = (cum[h:] - cum[:-h]) / h
        return starts[ok], 10 * np.log10(p[ok] + 1e-12)

    def active_starts(self, g, L, tau=-36.0, fallback=-48.0):
        s, db = self.crop_db(g, L)
        for t in (tau, fallback):
            c = s[db > t]
            if len(c):
                return c
        return s[db >= np.quantile(db, 0.9)]


def load_songs(pack, manifest_path, folds):
    man = load_manifest(manifest_path)
    out, missing = [], []
    for sid, row in man["songs"].items():
        if row["fold"] not in folds:
            continue
        if not os.path.exists(os.path.join(pack, sid, "meta.json")):
            missing.append(sid)
            continue
        s = Song(pack, sid, row)
        assert s.classes == row["classes"], f"{sid}: pack classes differ from the manifest"
        out.append(s)
    if missing:
        raise FileNotFoundError(f"{len(missing)} songs of folds {folds} are not packed, e.g. {missing[:3]}")
    return out


def load_queries(path):
    z = np.load(path)
    return {k: z[k] for k in z.files}


def class_index(songs):
    idx = {}
    for i, s in enumerate(songs):
        for g, c in enumerate(s.classes):
            idx.setdefault(c, []).append((i, g))
    return idx


def vdbo_group(c):
    """Fine class -> vocals / drums / bass / other (the Banquet pretraining stems)."""
    p = PARENT.get(c)
    return p if p in ("vocals", "drums", "bass") else "other"


@dataclass
class SampleCfg:
    seconds: float = 4.0
    shift: float = 0.5
    gain_db: float = 6.0
    tau_db: float = -36.0
    rare_songs: int = 5          # classes with fewer train songs are down-weighted
    rare_weight: float = 0.25
    random_query_p: float = 0.25  # use the random-window query instead of the onset window
    neg_ratio: float = 0.0
    hard_neg_p: float = 0.5
    remix_p: float = 0.0         # Phase 3.3: add stems from other songs
    drop_p: float = 0.0          # Phase 3.3: per non-target stem dropout probability
    sampler: str = "balanced"    # balanced (Banquet balanced recipe) | cooccur (Banquet non-balanced)
    coarse_p: float = 0.0        # probability the target is the whole VDBO group of the query
    group_alpha: float = 0.0     # soft target: queried stem + alpha * (rest of its VDBO group)


class TrainSet(torch.utils.data.IterableDataset):
    def __init__(self, songs, queries, cfg: SampleCfg, seed=0, start_index=0, alpha=None, alpha_cross=None):
        self.songs, self.q, self.cfg, self.seed, self.start_index = songs, queries, cfg, seed, start_index
        self.alpha = alpha  # optional multiprocessing.Value overriding cfg.group_alpha during training
        # optional separate level for same-VDBO-group stems of a *different* parent (None = same as alpha)
        self.alpha_cross = alpha_cross
        self.index = class_index(songs)
        self.classes = [c for c, v in sorted(self.index.items()) if len(v) >= 2]
        w = np.array([1.0 if len(self.index[c]) >= cfg.rare_songs else cfg.rare_weight for c in self.classes])
        self.p = w / w.sum()
        L = int(cfg.seconds * FS)
        self.starts = {(i, g): s.active_starts(g, L, cfg.tau_db) for i, s in enumerate(songs)
                       for g in range(len(s.classes))}
        for i, s in enumerate(songs):
            for g, c in enumerate(s.classes):
                assert f"{s.sid}|{c}" in queries, f"no query embedding for {s.sid}|{c}"

    def restrict(self, keep):
        """Query only the classes in `keep` (diagnostics)."""
        sel = [k for k, c in enumerate(self.classes) if c in keep]
        assert sel, f"none of {keep} is queryable"
        self.classes = [self.classes[k] for k in sel]
        p = self.p[sel]
        self.p = p / p.sum()

    # ------------------------------------------------------------------ pieces
    def _query(self, rng, cls, exclude_song):
        cand = [(i, g) for i, g in self.index[cls] if i != exclude_song]
        i, _ = cand[rng.integers(len(cand))]
        row = int(rng.random() < self.cfg.random_query_p)
        return self.q[f"{self.songs[i].sid}|{cls}"][row], i

    def _augment(self, rng, parts):
        """parts [G, L, 2] in place: per-stem gain, channel swap, polarity."""
        G = parts.shape[0]
        gains = 10.0 ** (rng.uniform(-self.cfg.gain_db, self.cfg.gain_db, G) / 20.0)
        parts *= gains[:, None, None].astype(np.float32)
        swap = rng.random(G) < 0.5
        parts[swap] = parts[swap][:, :, ::-1]
        parts[rng.random(G) < 0.5] *= -1.0
        return parts

    def _crop(self, rng, s, start, L):
        """All stems around `start`, each with its own shift of up to +-shift seconds."""
        M = int(self.cfg.shift * FS)
        a, b = max(0, start - M), min(s.n, start + L + M)
        if b - a < L:
            a = max(0, b - L)
        block = s.read(a, b)
        G, n, _ = block.shape
        if n < L:
            block = np.pad(block, ((0, 0), (0, L - n), (0, 0)))
            n = L
        base = start - a
        out = np.empty((G, L, 2), np.float32)
        for g in range(G):
            lo, hi = max(-M, -base), min(M, n - L - base)
            off = base + (int(rng.integers(lo, hi + 1)) if (M and hi > lo) else 0)
            off = min(max(off, 0), n - L)
            out[g] = block[g, off:off + L]
        return out

    def _jitter(self, rng, s, start, L):
        return int(min(max(start + rng.integers(-HOP_ACT // 2, HOP_ACT // 2), 0), max(s.n - L, 0)))

    def _extra(self, rng, exclude_song, L):
        """One active stem from another song, for cross-song remixing."""
        while True:
            i = int(rng.integers(len(self.songs)))
            if i != exclude_song:
                break
        s = self.songs[i]
        g = int(rng.integers(len(s.classes)))
        st = self.starts[(i, g)]
        start = self._jitter(rng, s, int(st[rng.integers(len(st))]), L)
        a = min(start, max(s.n - L, 0))
        x = np.array(s.mm[a:a + L, g], dtype=np.float32) / (32767.0 * s.scale)
        if len(x) < L:
            x = np.pad(x, ((0, L - len(x)), (0, 0)))
        return s.classes[g], x[None]

    def _pick(self, rng):
        """-> (class, mixture song index, stem index, query donor index or None)."""
        if self.cfg.sampler == "cooccur":
            # query-bandit MoisesDBRandomChunkRandomQueryDataset: a mixture song and a random query
            # song, class uniform among those they share (redrawn if none: present targets only).
            ok = set(self.classes)
            while True:
                i, j = rng.choice(len(self.songs), 2, replace=False)
                both = sorted(ok & set(self.songs[i].classes) & set(self.songs[j].classes))
                if both:
                    cls = both[rng.integers(len(both))]
                    return cls, int(i), self.songs[i].classes.index(cls), int(j)
        cls = self.classes[rng.choice(len(self.classes), p=self.p)]
        cand = self.index[cls]
        i, g = cand[rng.integers(len(cand))]
        return cls, i, g, None

    def positive(self, rng):
        cfg, L = self.cfg, int(self.cfg.seconds * FS)
        cls, i, g, donor = self._pick(rng)
        s = self.songs[i]
        for _ in range(4):
            st = self.starts[(i, g)]
            start = self._jitter(rng, s, int(st[rng.integers(len(st))]), L)
            parts = self._crop(rng, s, start, L)
            if 10 * np.log10(np.mean(parts[g] ** 2) + 1e-12) > -48.0:
                break
        names = list(s.classes)
        if cfg.drop_p > 0:
            keep = [k for k in range(len(names)) if k == g or rng.random() >= cfg.drop_p]
            parts, names = parts[keep], [names[k] for k in keep]
        if cfg.remix_p > 0 and rng.random() < cfg.remix_p:
            for _ in range(int(rng.integers(1, 3))):
                c2, x2 = self._extra(rng, i, L)
                parts = np.concatenate([parts, x2], 0)
                names.append(c2)
        parts = self._augment(rng, parts)
        mix = parts.sum(0)
        # duplicate-class aggregation: every stem of the queried class is part of the target
        g_cls = vdbo_group(cls)
        if cfg.coarse_p > 0 and rng.random() < cfg.coarse_p:
            target = parts[[k for k, c in enumerate(names) if vdbo_group(c) == g_cls]].sum(0)
        else:
            target = parts[[k for k, c in enumerate(names) if c == cls]].sum(0)
            alpha = cfg.group_alpha if self.alpha is None else float(self.alpha.value)
            cross = alpha if self.alpha_cross is None else float(self.alpha_cross.value)
            if alpha > 0 or cross > 0:  # deterministic soft target: no mixed-target median to flip
                rest = [k for k, c in enumerate(names) if c != cls and vdbo_group(c) == g_cls]
                for level, ks in ((alpha, [k for k in rest if PARENT.get(names[k]) == PARENT[cls]]),
                                  (cross, [k for k in rest if PARENT.get(names[k]) != PARENT[cls]])):
                    if ks and level > 0:
                        target = target + np.float32(level) * parts[ks].sum(0)
        if donor is None:
            q, _ = self._query(rng, cls, i)
        else:
            row = int(rng.random() < cfg.random_query_p)
            q = self.q[f"{self.songs[donor].sid}|{cls}"][row]
        return mix, target, q, cls, True

    def negative(self, rng):
        cfg, L = self.cfg, int(self.cfg.seconds * FS)
        while True:
            i = int(rng.integers(len(self.songs)))
            s = self.songs[i]
            if s.bleed:
                continue
            absent = [c for c in self.classes if c not in s.classes]
            hard = [c for c in absent if any(PARENT[c] == PARENT[d] for d in s.classes)]
            if absent:
                break
        pool = hard if (hard and rng.random() < cfg.hard_neg_p) else absent
        cls = pool[rng.integers(len(pool))]
        g = int(rng.integers(len(s.classes)))
        st = self.starts[(i, g)]
        parts = self._crop(rng, s, self._jitter(rng, s, int(st[rng.integers(len(st))]), L), L)
        parts = self._augment(rng, parts)
        q, _ = self._query(rng, cls, i)
        return parts.sum(0), np.zeros((L, 2), np.float32), q, cls, False

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        wid = info.id if info else 0
        rng = np.random.default_rng([self.seed, wid, self.start_index])
        while True:
            neg = self.cfg.neg_ratio > 0 and rng.random() < self.cfg.neg_ratio
            mix, tgt, q, cls, present = self.negative(rng) if neg else self.positive(rng)
            yield {"mix": torch.from_numpy(np.ascontiguousarray(mix.T)),
                   "target": torch.from_numpy(np.ascontiguousarray(tgt.T)),
                   "q": torch.from_numpy(np.ascontiguousarray(q)),
                   "cls": CLASS_ID[cls], "present": present}


def query_stats(songs, queries):
    """Per-dimension mean and std of the training-fold queries (used to standardise q)."""
    X = np.concatenate([queries[f"{s.sid}|{c}"] for s in songs for c in s.classes], 0)
    return X.mean(0), X.std(0) + 1e-4


# --------------------------------------------------------------------------- absence validation
def absent_items(eval_songs, train_songs, seconds=4.0, per_song=6, tau=-36.0, seed=1):
    """Deterministic ontology-valid negatives from bleed-free eval songs: classes the song does not
    contain, half of them siblings of a present class when possible, each with a train-song query.
    The crop is one where some stem of the song is active."""
    donors = {c: v for c, v in class_index(train_songs).items() if len(v) >= 2}
    L = int(seconds * FS)
    items = []
    for s in eval_songs:
        if s.bleed:
            continue
        rng = np.random.default_rng([seed, zlib.crc32(s.sid.encode())])
        absent = sorted(c for c in donors if c not in s.classes)
        hard = [c for c in absent if any(PARENT[c] == PARENT[d] for d in s.classes)]
        easy = [c for c in absent if c not in hard]
        pick = list(rng.permutation(hard)[: per_song // 2])
        pick += list(rng.permutation(easy)[: per_song - len(pick)])
        for c in pick:
            g = int(rng.integers(len(s.classes)))
            starts, db = s.crop_db(g, L)
            cand = starts[db > tau]
            cand = cand if len(cand) else starts
            di = donors[c][rng.integers(len(donors[c]))][0]
            items.append({"song": s.sid, "cls": str(c), "g": None, "start": int(cand[rng.integers(len(cand))]),
                          "donor": train_songs[di].sid, "hard": str(c) in hard})
    return items


# --------------------------------------------------------------------------- validation items
def val_items(eval_songs, train_songs, seconds=4.0, per=2, tau=-36.0, seed=0):
    """Deterministic crops where the target is active, each with a fixed different-song bank query
    from the training folds. Only classes that are trained (>= 2 train songs) are scored."""
    donors = {c: v for c, v in class_index(train_songs).items() if len(v) >= 2}
    L = int(seconds * FS)
    items = []
    for s in eval_songs:
        for g, c in enumerate(s.classes):
            if c not in donors:
                continue
            rng = np.random.default_rng([seed, zlib.crc32(f"{s.sid}|{c}".encode())])
            starts, db = s.crop_db(g, L)
            cand = starts[db > tau]
            if not len(cand):
                cand = starts[db > -48.0]
            picked = []
            for st in rng.permutation(cand):
                if all(abs(int(st) - p) >= L for p in picked):
                    picked.append(int(st))
                if len(picked) == per:
                    break
            dl = donors[c]
            for st in sorted(picked):
                di = dl[rng.integers(len(dl))][0]
                items.append({"song": s.sid, "cls": c, "g": g, "start": st, "donor": train_songs[di].sid})
    return items


class ItemAudio:
    """Materialise val items once (int16 in RAM); `batches` yields (mix, target, q, meta)."""
    def __init__(self, items, songs, queries, seconds=4.0, same_song=False):
        by = {s.sid: s for s in songs}
        L = int(seconds * FS)
        self.items, self.mix, self.tgt, self.q = items, [], [], []
        for it in items:
            s = by[it["song"]]
            x = s.read(it["start"], it["start"] + L)
            if x.shape[1] < L:
                x = np.pad(x, ((0, 0), (0, L - x.shape[1]), (0, 0)))
            self.mix.append(torch.from_numpy(x.sum(0).T.copy()))
            tgt = x[it["g"]] if it["g"] is not None else np.zeros_like(x[0])  # absent item
            self.tgt.append(torch.from_numpy(tgt.T.copy()))
            src = it["song"] if same_song else it["donor"]
            self.q.append(torch.from_numpy(np.array(queries[f"{src}|{it['cls']}"][0])))

    def batches(self, bs):
        for i in range(0, len(self.items), bs):
            j = slice(i, i + bs)
            yield torch.stack(self.mix[j]), torch.stack(self.tgt[j]), torch.stack(self.q[j]), self.items[j]
