"""Kill test K0-1: self-queried objects vs true Slakh tracks (count, purity/bleed, coverage, SI-SDR, time)."""
import argparse
import glob
import json
import os

import numpy as np
import soundfile as sf

from .banquet import Banquet
from .dsp import moving_sum
from .objects import create_objects, create_objects_v2, masks_from_powers, partition, powers, stft, istft
from .slakh import load_song, tracks


def load_musdb(song, max_seconds):
    """Instrumental remix (no vocals): drums + bass + other."""
    n = int(max_seconds * 44100)
    true = {}
    for s in ("drums", "bass", "other"):
        x = sf.read(os.path.join(song, s + ".wav"), frames=n, dtype="float32")[0].T
        true[s] = ({"inst_class": s, "midi_program_name": s}, x)
    return sum(x for _, x in true.values()).astype(np.float32), true


def si_sdr(est, ref):
    est, ref = est.ravel(), ref.ravel()
    a = est @ ref / (ref @ ref + 1e-12)
    t = a * ref
    return float(10 * np.log10((t @ t) / ((est - t) @ (est - t) + 1e-12) + 1e-12))


def evaluate(masks, audio, true):
    """masks [K+1, 2, F, T] (last = residual), true: sid -> (info, audio)."""
    sids = list(true)
    S = np.stack([stft(true[s][1]) for s in sids])  # [J, 2, F, T]
    tot = np.array([(np.abs(s) ** 2).sum() for s in S])
    mix_e = tot.sum()
    # E[k, j]: energy of track j routed into part k (mask applied to the true track)
    E = np.array([[(np.abs(m * s) ** 2).sum() for s in S] for m in masks])
    K = len(masks) - 1
    res = {"n_objects": K, "residual_energy_frac": float(E[-1].sum() / E.sum())}
    objs = []
    for k in range(K):
        j = int(np.argmax(E[k]))
        pur = E[k, j] / (E[k].sum() + 1e-12)
        objs.append({"dominant": sids[j], "inst_class": true[sids[j]][0]["inst_class"],
                     "program": true[sids[j]][0]["midi_program_name"],
                     "purity": float(pur), "bleed_db": float(10 * np.log10((1 - pur + 1e-9) / pur)),
                     "loudness_db": float(10 * np.log10(E[k].sum() / mix_e)),
                     "si_sdr_vs_dominant": si_sdr(audio[k], true[sids[j]][1])})
    trk = []
    for j, s in enumerate(sids):
        frac = E[:K, j] / (tot[j] + 1e-12)
        trk.append({"sid": s, "inst_class": true[s][0]["inst_class"], "program": true[s][0]["midi_program_name"],
                    "loudness_db": float(10 * np.log10(tot[j] / mix_e)),
                    "best_object_recall": float(frac.max()) if K else 0.0,
                    "n_objects_over_10pct": int((frac > 0.1).sum()),
                    "residual_frac": float(E[-1, j] / (tot[j] + 1e-12))})
    res["objects"], res["tracks"] = objs, trk
    res["n_tracks_audible"] = int(sum(t["loudness_db"] > -20 for t in trk))
    return res


def k02_demo(mix, audio, res, true, d, span_s=10.0, shift=3):
    """K0-2: exactly remove object k over a span, insert its TRUE stem shifted +3 st; ghost = what is left of the old part."""
    import librosa

    out = []
    pitched = [k for k, o in enumerate(res["objects"]) if o["inst_class"] not in ("Drums", "drums")]
    for k in sorted(pitched, key=lambda k: -res["objects"][k]["purity"])[:2]:
        sid = res["objects"][k]["dominant"]
        stem = true[sid][1]
        e = moving_sum((stem ** 2).sum(0), 44100)[::22050]
        L = int(span_s * 44100)
        st = int(np.argmax(e[: max(1, (stem.shape[1] - L) // 22050)])) * 22050
        sl = slice(st, st + L)
        shifted = np.stack([librosa.effects.pitch_shift(c, sr=44100, n_steps=shift) for c in stem[:, sl]])
        removed = mix[:, sl] - audio[k][:, sl]
        oracle_removed = mix[:, sl] - stem[:, sl]
        ghost = removed - oracle_removed  # = (true stem - object k) inside the span: leftover of the old part
        ghost_db = float(10 * np.log10((ghost ** 2).sum() / ((stem[:, sl] ** 2).sum() + 1e-12)))
        tag = f"obj{k:02d}_{res['objects'][k]['inst_class'].replace(' ', '_')}"
        sf.write(os.path.join(d, f"k02_{tag}_orig.flac"), mix[:, sl].T, 44100)
        sf.write(os.path.join(d, f"k02_{tag}_removed.flac"), removed.T, 44100)
        sf.write(os.path.join(d, f"k02_{tag}_shift{shift}_pal.flac"), (removed + shifted).T, 44100)
        sf.write(os.path.join(d, f"k02_{tag}_shift{shift}_oracle.flac"), (oracle_removed + shifted).T, 44100)
        out.append({"object": k, "dominant": sid, "ghost_db_rel_stem": ghost_db, "span_start_s": st / 44100})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slakh", default=None)
    ap.add_argument("--musdb", default=None, help="evaluate on instrumental MUSDB18-HQ remixes instead")
    ap.add_argument("--split", default="test")
    ap.add_argument("--index", type=int, default=0)
    ap.add_argument("--bank", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--max_seconds", type=float, default=120)
    ap.add_argument("--save_audio", action="store_true")
    ap.add_argument("--method", default="v1", choices=["v1", "v2"])
    ap.add_argument("--hop", type=float, default=1.5, help="Banquet chunk hop in seconds (chunks are 6 s)")
    a = ap.parse_args()

    if a.musdb:
        t = sorted(glob.glob(os.path.join(a.musdb, a.split, "*")))[a.index]
        name = "musdb_" + os.path.basename(t).replace(" ", "_")[:40]
    else:
        t = tracks(a.slakh, a.split)[a.index]
        name = os.path.basename(t)
    out_json = os.path.join(a.out, name + ".json")
    if os.path.exists(out_json):
        print("done already", out_json)
        return
    mix, true = load_musdb(t, a.max_seconds) if a.musdb else load_song(t, a.max_seconds)
    bank = np.load(a.bank)
    seeds = [np.stack([bank["clips"][m].astype(np.float32)] * 2) for m in bank["medoids"]]

    bq = Banquet(a.ckpt, a.device, hop_seconds=a.hop)
    if a.method == "v2":
        objs, masks, audio, stats = create_objects_v2(bq, mix, seeds)
    else:
        objs, stats = create_objects(bq, mix, seeds)
        masks, audio = partition(mix, [o["est"] for o in objs])
    recon_err = float(np.abs(audio.sum(0) - mix).max())
    res = evaluate(masks, audio, true)
    # Ceiling of mask-based partition: Wiener masks from the TRUE stems' powers.
    X = stft(mix)
    om = masks_from_powers((np.abs(X) ** 2).astype(np.float32), [powers(v[1]) for v in true.values()])
    oa = np.stack([istft(m * X, mix.shape[-1]) for m in om])
    o = evaluate(om, oa, true)
    aud = [x for x in o["objects"] if x["loudness_db"] > -30]
    res["oracle_wiener"] = {"mean_purity": float(np.mean([x["purity"] for x in aud])),
                            "mean_bleed_db": float(np.mean([x["bleed_db"] for x in aud])),
                            "mean_si_sdr": float(np.mean([x["si_sdr_vs_dominant"] for x in aud]))}
    del X, om, oa
    res.update(stats, track=name, device=a.device, seconds_audio=mix.shape[1] / 44100,
               partition_max_abs_err=recon_err, query_src=[o["query_src"] for o in objs])
    os.makedirs(a.out, exist_ok=True)
    if a.save_audio:
        d = os.path.join(a.out, name + "_audio")
        os.makedirs(d, exist_ok=True)
        sf.write(os.path.join(d, "mix.flac"), mix.T, 44100)
        for k, x in enumerate(audio):
            tag = "residual" if k == len(audio) - 1 else f"obj{k:02d}_{res['objects'][k]['inst_class']}"
            sf.write(os.path.join(d, tag.replace(" ", "_") + ".flac"), x.T, 44100)
        res["k02"] = k02_demo(mix, audio, res, true, d)
    with open(out_json, "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps({k: v for k, v in res.items() if k not in ("objects", "tracks")}, indent=1))
    for o in res["objects"]:
        print(f"  obj {o['inst_class']:>18} {o['program'][:24]:>24} pur {o['purity']:.2f} "
              f"bleed {o['bleed_db']:6.1f}dB loud {o['loudness_db']:6.1f}dB sisdr {o['si_sdr_vs_dominant']:5.1f}")
    for tr in res["tracks"]:
        print(f"  trk {tr['inst_class']:>18} loud {tr['loudness_db']:6.1f}dB recall {tr['best_object_recall']:.2f} "
              f"spread {tr['n_objects_over_10pct']} resid {tr['residual_frac']:.2f}")


if __name__ == "__main__":
    main()
