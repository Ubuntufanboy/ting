"""Slakh2100 (flac redux) loading helpers. Stems are mono 44.1 kHz."""
import glob
import os

import numpy as np
import soundfile as sf
import yaml


def tracks(root, split):
    """Track dirs of a split, or the lines of a track-list file if `split` is a path to one."""
    if os.path.isfile(split):
        return [l.strip() for l in open(split) if l.strip()]
    return sorted(glob.glob(os.path.join(root, split, "Track*")))


def meta(track):
    with open(os.path.join(track, "metadata.yaml")) as f:
        return yaml.safe_load(f)


def stems(track, max_seconds=None):
    """Yield (stem_id, info, audio[n]) for rendered stems that exist on disk."""
    m = meta(track)
    for sid, info in m["stems"].items():
        path = os.path.join(track, "stems", sid + ".flac")
        if not os.path.exists(path):  # audio_rendered in metadata is unreliable; trust the files
            continue
        try:
            sf.info(path)
        except Exception:
            continue
        frames = -1 if max_seconds is None else int(max_seconds * 44100)
        x, fs = sf.read(path, frames=frames, dtype="float32", always_2d=True)
        assert fs == 44100
        yield sid, info, x.mean(1)


def load_song(track, max_seconds=180):
    """Return mix [2, n] (sum of stems, duplicated to stereo) and dict sid -> (info, audio[2, n])."""
    parts = list(stems(track, max_seconds))
    n = max(len(a) for _, _, a in parts)
    out = {}
    for sid, info, a in parts:
        a = np.pad(a, (0, n - len(a)))
        out[sid] = (info, np.stack([a, a]))
    mix = sum(a for _, a in out.values())
    peak = np.abs(mix).max() + 1e-9
    if peak > 0.99:
        mix = mix / peak * 0.99
        out = {k: (i, a / peak * 0.99) for k, (i, a) in out.items()}
    return mix.astype(np.float32), out


def complete(track):
    """True if metadata and every rendered stem flac exist and decode (partial-archive safety)."""
    try:
        m = meta(track)
        present = 0
        for sid in m["stems"]:
            p = os.path.join(track, "stems", sid + ".flac")
            if not os.path.exists(p):
                continue
            present += 1
            i = sf.info(p)
            sf.read(p, start=max(0, i.frames - 4410), dtype="float32")
        return present > 0
    except Exception:
        return False


def list_complete(root, split, out):
    ok = [t for t in tracks(root, split) if complete(t)]
    with open(out, "w") as f:
        f.write("\n".join(ok) + "\n")
    return ok
