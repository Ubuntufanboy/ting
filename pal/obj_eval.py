"""Objectifier v1 on decoded audio, scored like K0-1 against Banquet.

Pipeline per song: Lin-CAE chunks of the mono mix -> objectifier slots per chunk -> link slots across chunks through
the 25 % chunk overlap (Hungarian on latent cosine) -> decode each linked track -> drop near-silent tracks -> exact
mask partition of the stereo mix (beta 0.05). Scored with k01.evaluate against the true stems, and also against
the stems grouped by instrument class (the objectifier's training target). The Banquet comparison re-scores the
saved beta-0.05 Banquet objects (k01rb) with the same grouped metric. Ratio masks are rebuilt from the object
audio. The oracle row decodes the TRUE class-group latents through the same partition: the ceiling of this route.
"""
import argparse
import glob
import json
import os

import numpy as np
import soundfile as sf
import torch
from scipy.optimize import linear_sum_assignment

from .k01 import evaluate, load_musdb
from .objectifier import MUSDB_CLASS, Objectifier
from .objects import partition, stft
from .slakh import load_song

FS = 44100
OV = 27  # frames of overlap between consecutive 108-frame chunks (25 %)


def run_slots(model, z, dev):
    """z [N,64,108] chunk latents -> slots [N,K,64,108] (unscaled), existence probs [N,K]."""
    x = torch.from_numpy(z).float().to(dev)
    s = x.pow(2).mean((1, 2), keepdim=True).sqrt() + 1e-4
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
        out, ex = [], []
        for i in range(0, len(x), 32):
            o, e = model(x[i : i + 32] / s[i : i + 32])
            out.append(o.float() * s[i : i + 32, None]); ex.append(torch.sigmoid(e.float()))
    return torch.cat(out).cpu().numpy(), torch.cat(ex).cpu().numpy()


def link(slots, ex):
    """Permute each chunk's slots so slot k continues the same source as in the previous chunk."""
    N, K = ex.shape
    slots, ex = slots.copy(), ex.copy()
    for n in range(1, N):
        a = slots[n - 1][:, :, -OV:].reshape(K, -1) * ex[n - 1][:, None]
        b = slots[n][:, :, :OV].reshape(K, -1) * ex[n][:, None]
        na, nb = np.linalg.norm(a, axis=1) + 1e-6, np.linalg.norm(b, axis=1) + 1e-6
        cos = (a @ b.T) / na[:, None] / nb[None]
        # inactive-to-inactive pairs cost nothing, so silent slots do not steal active continuations
        cost = -cos * np.minimum(ex[n - 1][:, None], ex[n][None]) + np.abs(ex[n - 1][:, None] - ex[n][None])
        _, perm = linear_sum_assignment(cost)
        slots[n], ex[n] = slots[n][perm], ex[n][perm]
    return slots, ex


def oracle_link(slots, ex, ref):
    """Diagnostic: per chunk, give each true group (ref [G,N,64,108]) its closest slot; other slots go to one extra track."""
    N, K = ex.shape
    G = ref.shape[0]
    out = np.zeros((G + 1, N) + slots.shape[2:], np.float32)
    for n in range(N):
        s = slots[n] * ex[n][:, None, None]
        cost = ((s[:, None] - ref[None, :, n]) ** 2).mean((2, 3))
        r, c = linear_sum_assignment(cost)
        out[c, n] = s[r]
        out[G, n] = s[[k for k in range(K) if k not in set(r)]].sum(0)
    return out


def objectify(model, codec, mix, dev, min_db=-35.0, ref=None):
    """mix [2,n] -> list of mono object estimates [n] (soft-gated by existence). ref: true group latents for oracle linking."""
    m = torch.from_numpy(np.ascontiguousarray(mix.mean(0)[None])).float().to(dev)
    with torch.no_grad():
        z = codec.encode(m)[0].float().cpu().numpy()  # [N,64,108]
    slots, ex = run_slots(model, z, dev)
    if ref is not None:
        tracks = oracle_link(slots, ex, ref)
    else:
        slots, ex = link(slots, ex)
        tracks = np.ascontiguousarray(np.transpose(slots * ex[:, :, None, None], (1, 0, 2, 3)))  # [K,N,64,108]
    with torch.no_grad():
        audio = codec.decode(torch.from_numpy(tracks).float().to(dev), full_length=mix.shape[1]).float().cpu().numpy()
    e_mix = (mix.mean(0) ** 2).sum()
    keep = [a for a in audio if 10 * np.log10((a ** 2).sum() / e_mix + 1e-12) > min_db]
    return keep, z


def grouped(true, musdb):
    g = {}
    for sid, (info, x) in true.items():
        c = MUSDB_CLASS.get(info["inst_class"], info["inst_class"]) if musdb else info["inst_class"]
        g[c] = (g[c][0], g[c][1] + x) if c in g else ({"inst_class": c, "midi_program_name": c}, x.copy())
    return g


def ratio_masks(mix, parts):
    X = np.abs(stft(mix)) + 1e-9
    M = np.stack([np.abs(stft(p)) for p in parts]) / X
    return M / np.maximum(M.sum(0, keepdims=True), 1e-9)


def summary(res):
    objs = [o for o in res["objects"] if o["loudness_db"] > -30]
    trk = [t for t in res["tracks"] if t["loudness_db"] > -20]
    return {"n_objects": res["n_objects"], "mean_purity": float(np.mean([o["purity"] for o in objs])) if objs else 0.0,
            "mean_recall": float(np.mean([t["best_object_recall"] for t in trk])) if trk else 0.0,
            "residual_frac": res["residual_energy_frac"],
            "recall_by_class": {t["inst_class"]: round(t["best_object_recall"], 3) for t in trk}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--slakh", nargs="*", default=[], help="Slakh track dirs")
    ap.add_argument("--musdb", nargs="*", default=[], help="MUSDB song dirs")
    ap.add_argument("--banquet", required=True, help="k01rb/<set>/beta0.05 root holding slakh/ and musdb/ audio dirs")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max_seconds", type=float, default=120)
    ap.add_argument("--beta", type=float, default=0.05)
    ap.add_argument("--save_audio", action="store_true")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    from linear_cae import Autoencoder

    codec = Autoencoder.from_pretrained("lin-cae", max_chunk_size=FS * 10, overlap_percentage=0.25, max_batch_size=8).eval().to(dev)
    st = torch.load(a.ckpt, map_location=dev)
    ar = st["args"]
    model = Objectifier(k=ar["k"], d=ar["d"], enc_layers=ar["layers"], dec_layers=ar["layers"]).to(dev).eval()
    model.load_state_dict(st["model"])
    os.makedirs(a.out, exist_ok=True)
    rows = []
    songs = [("slakh", p) for p in a.slakh] + [("musdb", p) for p in a.musdb]
    for kind, p in songs:
        name = os.path.basename(p) if kind == "slakh" else "musdb_" + os.path.basename(p).replace(" ", "_")[:40]
        mix, true = load_song(p, a.max_seconds) if kind == "slakh" else load_musdb(p, a.max_seconds)
        gtrue = grouped(true, kind == "musdb")
        row = {"song": name, "kind": kind}
        # objectifier
        objs, z = objectify(model, codec, mix, dev)
        masks, audio = partition(mix, [np.stack([o, o]) for o in objs], beta=a.beta)
        row["obj_stem"], row["obj_group"] = summary(evaluate(masks, audio, true)), summary(evaluate(masks, audio, gtrue))
        if a.save_audio:
            d = os.path.join(a.out, name + "_audio"); os.makedirs(d, exist_ok=True)
            for k, x in enumerate(audio):
                sf.write(os.path.join(d, ("residual" if k == len(audio) - 1 else f"obj{k:02d}") + ".flac"), x.T, FS)
        del masks, audio
        # oracle: true class groups through codec + partition
        with torch.no_grad():
            g_lat = codec.encode(torch.from_numpy(np.stack([x.mean(0) for _, x in gtrue.values()])).float().to(dev))
            g_aud = codec.decode(g_lat, full_length=mix.shape[1]).float().cpu().numpy()
        masks, audio = partition(mix, [np.stack([o, o]) for o in g_aud], beta=a.beta)
        row["oracle_group"] = summary(evaluate(masks, audio, gtrue))
        del masks, audio
        # objectifier slots with oracle linking across chunks: separates "slots are wrong" from "linking is wrong"
        objs_ol, _ = objectify(model, codec, mix, dev, ref=g_lat.float().cpu().numpy())
        masks, audio = partition(mix, [np.stack([o, o]) for o in objs_ol], beta=a.beta)
        row["obj_oraclelink_group"] = summary(evaluate(masks, audio, gtrue))
        del masks, audio
        # Banquet (k01rb beta 0.05), same grouped metric on rebuilt ratio masks
        bd = os.path.join(a.banquet, kind, name + "_audio")
        if os.path.isdir(bd):
            files = sorted(glob.glob(os.path.join(bd, "obj*.flac"))) + [os.path.join(bd, "residual.flac")]
            parts = [sf.read(f, dtype="float32", always_2d=True)[0].T[:, : mix.shape[1]] for f in files]
            parts = [np.pad(x, ((0, 0), (0, mix.shape[1] - x.shape[1]))) for x in parts]
            masks = ratio_masks(mix, parts)
            row["banquet_stem"] = summary(evaluate(masks, np.stack(parts), true))
            row["banquet_group"] = summary(evaluate(masks, np.stack(parts), gtrue))
            del masks
        rows.append(row)
        print(json.dumps({k: (v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items() if kk != "recall_by_class"})
                          for k, v in row.items()}), flush=True)
        json.dump(rows, open(os.path.join(a.out, "results.json"), "w"), indent=1)
    for kind in ("slakh", "musdb"):
        rs = [r for r in rows if r["kind"] == kind]
        if not rs:
            continue
        print(f"== {kind} ({len(rs)} songs): mean over songs")
        for key in ("obj_stem", "banquet_stem", "obj_group", "obj_oraclelink_group", "banquet_group", "oracle_group"):
            v = [r[key] for r in rs if key in r]
            if v:
                print(f"   {key:14} purity {np.mean([x['mean_purity'] for x in v]):.3f}  recall {np.mean([x['mean_recall'] for x in v]):.3f}  "
                      f"objects {np.mean([x['n_objects'] for x in v]):.1f}  residual {np.mean([x['residual_frac'] for x in v]):.3f}")
        cls = {}
        for r in rs:
            for key in ("obj_group", "obj_oraclelink_group", "banquet_group", "oracle_group"):
                for c, v in r.get(key, {}).get("recall_by_class", {}).items():
                    cls.setdefault(c, {}).setdefault(key, []).append(v)
        print("   group recall by class (objectifier / objectifier+oracle linking / banquet / oracle):")
        for c, d in sorted(cls.items(), key=lambda x: -len(x[1].get("obj_group", []))):
            f = lambda k: f"{np.mean(d[k]):.2f}" if k in d else "  - "
            print(f"     {c:22} {f('obj_group')} / {f('obj_oraclelink_group')} / {f('banquet_group')} / {f('oracle_group')}  n {len(d.get('obj_group', []))}")


if __name__ == "__main__":
    main()
