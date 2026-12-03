"""Objects for a user's own song (no ground truth): parallel seed pass, v2 object creation, object descriptors.

  stage seeds   : run Banquet with seed queries [a, b) on the full song, save each estimate (float16 .npy)
  stage objects : load every seed estimate, run v2 competition + self-query refinement + discovery, partition,
                  save object audio, and describe each object (AudioSet tags from PaSST, nearest bank exemplars)
"""
import argparse
import csv
import glob
import json
import os

import numpy as np
import soundfile as sf
import torch

from .banquet import FS, QUERY_LEN, Banquet
from .objects import create_objects, create_objects_v2, frame_energy, most_isolated_window, partition


def load_mix(path, max_seconds=None):
    x, fs = sf.read(path, dtype="float32", always_2d=True)
    assert fs == FS, fs
    if max_seconds:
        x = x[: int(max_seconds * FS)]
    return np.ascontiguousarray(x.T)


def audioset_tags(objs_audio, labels_csv, device, top=5):
    """Mean sigmoid AudioSet scores over the object's active 10 s chunks (PaSST, AudioSet mAP .476)."""
    import torchaudio.functional as AF
    from hear21passt.base import get_basic_model

    names = [r["display_name"] for r in csv.DictReader(open(labels_csv))]
    m = get_basic_model(mode="logits").eval().to(device)
    out = []
    for a in objs_audio:
        x = AF.resample(torch.from_numpy(a.mean(0)), FS, 32000)
        L = 320000
        chunks = [x[i : i + L] for i in range(0, max(1, len(x) - L + 1), L)]
        e = torch.tensor([float((c ** 2).mean()) for c in chunks])
        keep = [c for c, ee in zip(chunks, e) if ee > e.max() * 0.05] or chunks[:1]
        with torch.no_grad():
            spec = m.mel(torch.stack(keep).to(device))[..., :998]
            logits = m.net(spec[:, None])[0]
        p = torch.sigmoid(logits).mean(0).cpu().numpy()
        idx = np.argsort(-p)[:top]
        out.append([(names[i], round(float(p[i]), 3)) for i in idx])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["seeds", "objects"])
    ap.add_argument("--audio", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bank", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--labels", default="ckpt/audioset_labels.csv")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--hop", type=float, default=3.0)
    ap.add_argument("--seeds", default="0:32")
    ap.add_argument("--max_seconds", type=float, default=None)
    ap.add_argument("--method", default="v2", choices=["v1", "v2"])
    ap.add_argument("--seeds_dir", default=None, help="reuse seed estimates from another run")
    ap.add_argument("--clip", default=None, help="start:end seconds; crops the song and any seed estimates")
    ap.add_argument("--beta", type=float, default=0.05, help="residual weight in the partition (v1)")
    a = ap.parse_args()
    mix = load_mix(a.audio, a.max_seconds)
    c0, c1 = (int(float(v) * FS) for v in a.clip.split(":")) if a.clip else (0, mix.shape[1])
    full_len = mix.shape[1]
    mix = np.ascontiguousarray(mix[:, c0:c1])
    bank = np.load(a.bank)
    bq = Banquet(a.ckpt, a.device, hop_seconds=a.hop)
    sd = a.seeds_dir or os.path.join(a.out, "seeds")
    os.makedirs(sd, exist_ok=True)

    if a.stage == "seeds":
        lo, hi = map(int, a.seeds.split(":"))
        for i, m in enumerate(bank["medoids"]):
            f = os.path.join(sd, f"est_{i:02d}.npy")
            if not lo <= i < hi or os.path.exists(f):
                continue
            q = np.stack([bank["clips"][m].astype(np.float32)] * 2)
            np.save(f + ".tmp.npy", bq.separate(mix, q).astype(np.float16))
            os.replace(f + ".tmp.npy", f)
            print("seed", i, "done", flush=True)
        return

    ests = {}
    for f in sorted(glob.glob(os.path.join(sd, "est_*.npy"))):
        e = np.load(f, mmap_mode="r")
        if e.shape[1] == full_len:  # full-song estimates: crop to the clip
            e = e[:, c0:c1]
        assert e.shape[1] == mix.shape[1], "seed estimates must cover the whole song or exactly this clip"
        ests[int(os.path.basename(f)[4:6])] = np.ascontiguousarray(e).astype(np.float32)
    print(len(ests), "seed estimates", flush=True)
    if a.method == "v2":
        objs, masks, audio, stats = create_objects_v2(bq, mix, seed_ests=ests)
    else:
        objs, stats = create_objects(bq, mix, seed_ests=ests)
        masks, audio = partition(mix, [o["est"] for o in objs], beta=a.beta)
    del masks
    od = os.path.join(a.out, "objects")
    os.makedirs(od, exist_ok=True)
    mix_e = float((mix ** 2).sum())
    emb_bank = bank["emb"] / np.linalg.norm(bank["emb"], axis=1, keepdims=True)
    bank_labels = json.load(open(a.bank.replace(".npz", ".json")))["labels"]
    tags = audioset_tags(audio, a.labels, a.device)
    desc = []
    for k, x in enumerate(audio):
        name = "residual" if k == len(audio) - 1 else f"obj{k:02d}"
        np.save(os.path.join(od, name + ".npy"), x.astype(np.float32))
        sf.write(os.path.join(od, name + ".wav"), x.T, FS, subtype="FLOAT")
        fe = frame_energy(x)
        d = {"id": name, "loudness_db": float(10 * np.log10((x ** 2).sum() / mix_e + 1e-12)),
             "active_frac": float((10 * np.log10(fe / fe.max()) > -30).mean()), "audioset": tags[k]}
        if name != "residual":
            d["query_src"] = objs[k]["query_src"]
            s = most_isolated_window(x, mix)
            e = bq.embed([x[:, s : s + QUERY_LEN]])[0]
            sims = emb_bank @ (e / np.linalg.norm(e))
            d["nearest_exemplars"] = [(bank_labels[i]["inst_class"], bank_labels[i]["program"], round(float(sims[i]), 3))
                                      for i in np.argsort(-sims)[:3]]
        desc.append(d)
        print(json.dumps(d), flush=True)
    json.dump({"audio": os.path.basename(a.audio), "seconds": mix.shape[1] / FS, "clip_start_s": c0 / FS,
               "stats": stats, "objects": desc},
              open(os.path.join(a.out, "objects.json"), "w"), indent=1)
    print("partition max abs err", float(np.abs(audio.sum(0) - mix).max()))


if __name__ == "__main__":
    main()
