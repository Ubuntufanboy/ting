"""Query embeddings for the fixed 10 s query pool (pack.py wrote the raw clips, so every encoder
sees identical audio). Output npz: key "<song>|<class>" -> float32 [2, E]; row 0 = highest-onset
window (primary), row 1 = fixed random window (control).

    python -m pal.s6.queries --pack <dir> --out q_passt.npz --encoder passt --home <passt dir>
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import torch

FS = 44100


def pool_items(pack):
    for mp in sorted(glob.glob(os.path.join(pack, "*", "meta.json"))):
        d = os.path.dirname(mp)
        m = json.load(open(mp))
        yield m["song"], m["classes"], os.path.join(d, "query.npy"), m["query"]


def load_clips(path, qmeta):
    """-> float32 [G, 2, 441000] mono clips at true level."""
    q = np.load(path).astype(np.float32) / 32767.0
    sc = np.array([r["scales"] for r in qmeta], np.float32)
    return q / sc[:, :, None]


class Passt:
    """Banquet's query encoder: PaSST-OpenMIC embed_only, 32 kHz mono, mel cut to 998 frames."""
    dim, sr = 768, 32000

    def __init__(self, home, device):
        os.environ["TORCH_HOME"] = home
        pkg = os.path.join(home, "pkg")
        if os.path.isdir(pkg):
            sys.path.insert(0, pkg)
        import contextlib
        import io
        from hear21passt.base import get_basic_model
        with contextlib.redirect_stdout(io.StringIO()):
            self.m = get_basic_model(mode="embed_only", arch="openmic").to(device).eval()
        self.m.requires_grad_(False)
        self.device = device

    @torch.no_grad()
    def __call__(self, wav):  # [B, n] at 32 kHz
        import contextlib
        import io
        with contextlib.redirect_stdout(io.StringIO()):  # hear21passt prints debug shapes
            spec = self.m.mel(wav.to(self.device))[..., :998]
            _, z = self.m.net(spec[:, None])
        return z.float()


@torch.no_grad()
def embed_pool(pack, encoder, batch=16, log=print):
    import torchaudio.functional as taF
    keys, clips, out = [], [], {}
    t0 = time.time()

    def flush():
        if not clips:
            return
        x = torch.from_numpy(np.concatenate(clips, 0))  # [n*2, 441000]
        zs = []
        for i in range(0, len(x), batch):
            w = taF.resample(x[i:i + batch].to(encoder.device), FS, encoder.sr)
            zs.append(encoder(w).cpu().numpy())
        z = np.concatenate(zs, 0).reshape(len(keys), 2, -1)
        for k, v in zip(keys, z):
            out[k] = v.astype(np.float32)
        keys.clear()
        clips.clear()

    for i, (song, classes, qpath, qmeta) in enumerate(pool_items(pack)):
        c = load_clips(qpath, qmeta)
        for g, cls in enumerate(classes):
            keys.append(f"{song}|{cls}")
            clips.append(c[g])
        if len(keys) >= 64:
            flush()
        if (i + 1) % 40 == 0:
            log(f"{i + 1} songs {time.time() - t0:.0f}s")
    flush()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--encoder", default="passt")
    ap.add_argument("--home", default=os.environ.get("PAL_PASST_HOME", ""))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--batch", type=int, default=16)
    a = ap.parse_args()
    if a.encoder == "passt":
        enc = Passt(a.home, a.device)
    else:
        from .encoders import make
        enc = make(a.encoder, a.home, a.device)
    out = embed_pool(a.pack, enc, a.batch)
    np.savez(a.out, **out)
    X = np.stack(list(out.values()))
    print(f"QUERIES_DONE {len(out)} keys dim {X.shape[-1]} finite {bool(np.isfinite(X).all())} "
          f"mean {X.mean():.4f} std {X.std():.4f}", flush=True)


if __name__ == "__main__":
    main()
