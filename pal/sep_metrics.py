"""Scoring for a set of separator masks against true stems, under one matching rule. See "sepv3.5 proposal.md".

score() matches objects to stems by Hungarian on -(recall + purity), squared mask, power domain, whatever loss the model
trained on. An audible stem left without an object scores recall 0, and every SI-SDR row is floored at UNMATCHED_DB.
Perceptual rows, none of them optimised by any training loss: SI-SAR and SI-SIR (Le Roux et al. 2019), log-mel distance,
MERT embedding MSE and ViSQOL audio MOS (both optional). arXiv 2507.06917 found artifact errors track listeners
better than interference errors, and arXiv 2507.11427 found MERT-L12 embedding MSE the most balanced on singing voice.

python -m pal.sep_metrics runs the synthetic self-check.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.signal import resample_poly

from .objects import stft
from .sep_eval import apply, grain

FS = 44100
UNMATCHED_DB = -30.0
AUDIBLE_DB = -20.0  # stems below this share of the mix are not scored, as in obj_eval.summary
OBJECT_DB = -30.0
JUNK_PURITY = 0.5


def energy_table(masks, stems):
    """masks [R, 1, F, T] (last row residual), stems [J, 2, n] -> (E [R, J]: energy of stem j under squared mask r,
    tot [J]: energy of stem j, which exceeds E.sum(0) by the hedge when masks are soft)."""
    E, tot = np.zeros((len(masks), len(stems))), np.zeros(len(stems))
    for j, s in enumerate(stems):
        P = (np.abs(stft(s)).astype(np.float64) ** 2).sum(0)
        tot[j] = P.sum()
        for r, m in enumerate(masks):
            E[r, j] = (m[0].astype(np.float64) ** 2 * P).sum()
    return E, tot


def match(E, tot, audible):
    """Fixed rule. E [R, J], audible: stem indices -> {stem: object}. The last row (residual) is never matched."""
    K = len(E) - 1
    R = E / (tot + 1e-12)
    Pur = E / (E.sum(1, keepdims=True) + 1e-12)
    rows, cols = linear_sum_assignment(-(R[:K][:, audible] + Pur[:K][:, audible]))
    return {audible[c]: int(r) for r, c in zip(rows, cols)}




def si_parts(est, stems, g):
    """est [2, n], stems [J, 2, n] -> (SI-SDR, SI-SIR, SI-SAR) against stem g. est = target + interference + artifacts:
    target is the projection on stem g, interference the rest of what lies in the span of all stems, artifacts the
    remainder. 10^(-SDR/10) = 10^(-SIR/10) + 10^(-SAR/10) holds exactly."""
    e = est.ravel().astype(np.float64)
    S = stems.reshape(len(stems), -1).astype(np.float64)
    s = S[g]
    t = (e @ s) / (s @ s + 1e-12) * s
    res = e - t
    G = S @ S.T
    c = np.linalg.lstsq(G, S @ res, rcond=None)[0]
    i = c @ S
    a = res - i
    db = lambda n, d: float(10 * np.log10((n + 1e-12) / (d + 1e-12)))
    return db(t @ t, res @ res), db(t @ t, i @ i), db(t @ t, a @ a)


def sdr(est, ref):
    e, r = est.ravel().astype(np.float64), ref.ravel().astype(np.float64)
    return float(10 * np.log10((r @ r + 1e-12) / ((r - e) @ (r - e) + 1e-12)))


def mel_fb(n_bins=1025, n_mels=128, fs=FS):
    mel = lambda f: 2595 * np.log10(1 + f / 700)
    pts = 700 * (10 ** (np.linspace(0, mel(fs / 2), n_mels + 2) / 2595) - 1)
    f = np.linspace(0, fs / 2, n_bins)
    lo, c, hi = pts[:-2, None], pts[1:-1, None], pts[2:, None]
    return np.maximum(0, np.minimum((f - lo) / (c - lo), (hi - f) / (hi - c)))


FB = mel_fb()


def log_mel(x):
    return 10 * np.log10(FB @ (np.abs(stft(x.mean(0), 2048, 512)) ** 2) + 1e-12)


def log_mel_distance(est, ref):
    """Mean |dB difference| over mel bands and frames, with both floored 80 dB under the reference's peak. Log scale, so
    holes punched in quiet parts of a stem count, where they barely move any energy measure. 0 is identical; lower is better."""
    r = log_mel(ref)
    floor = r.max() - 80
    return float(np.abs(np.maximum(log_mel(est), floor) - np.maximum(r, floor)).mean())


class Mert:
    """MERT-v1-95M last layer (L12) on 5 s windows, the longest it was trained on."""

    FS = 24000

    def __init__(self, dev="cpu", bsz=8):
        import torch
        from transformers import AutoModel

        self.torch, self.dev, self.bsz = torch, dev, bsz
        self.model = AutoModel.from_pretrained("m-a-p/MERT-v1-95M", trust_remote_code=True).to(dev).eval()

    def embed(self, x):
        """x [2, n] at 44.1 kHz -> [W, T, D], each window normalised as the MERT feature extractor does."""
        y = resample_poly(x.mean(0), 80, 147).astype(np.float32)
        w = 5 * self.FS
        segs = [y[i : i + w] for i in range(0, max(1, len(y) - w + 1), w)]
        segs = [np.pad(s, (0, w - len(s))) for s in segs]
        out = []
        with self.torch.no_grad():
            for i in range(0, len(segs), self.bsz):
                b = self.torch.from_numpy(np.stack(segs[i : i + self.bsz])).to(self.dev)
                b = (b - b.mean(1, keepdim=True)) / (b.var(1, keepdim=True, unbiased=False) + 1e-7).sqrt()
                out.append(self.model(b, output_hidden_states=True).hidden_states[-1].float().cpu().numpy())
        return np.concatenate(out)


def cosine(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


class Visqol:
    """ViSQOL v3 audio mode (visqol-python), MOS-LQO 1 to 5, on the mid channel at its 48 kHz."""

    def __init__(self):
        from visqol import VisqolApi

        self.api = VisqolApi()
        self.api.create(mode="audio")

    def mos(self, est, ref):
        f = lambda x: resample_poly(x.mean(0).astype(np.float64), 160, 147)
        return float(self.api.measure_from_arrays(f(ref), f(est), sample_rate=48000).moslqo)




def score(masks, mix, names, stems, mert=None, visqol=None, stem_emb=None):
    """masks [R, 1, F, T], last row residual; mix [2, n]; stems [J, 2, n] named by names. -> per-stem rows plus object
    counts. stem_emb: {stem: embedding of the true stem} reused between calls."""
    E, tot = energy_table(masks, stems)
    db = 10 * np.log10(tot / (tot.sum() + 1e-12) + 1e-12)
    audible = [j for j in range(len(stems)) if db[j] > AUDIBLE_DB]
    sigma = match(E, tot, audible)
    used = set(sigma.values())
    K = len(masks) - 1
    Pur = E / (E.sum(1, keepdims=True) + 1e-12)
    R = E / (tot + 1e-12)
    audio = apply(masks, mix)
    mag = np.abs(stft(mix.mean(0)))
    fl, so = grain(masks[:, 0], mag)
    rows = {}
    for g in audible:
        k = sigma.get(g)
        f = R[:, g]
        recall = float(f[k]) if k is not None else 0.0
        confused = float(sum(f[r] for r in used if r != k))
        spare = float(sum(f[r] for r in range(len(f)) if r not in used))
        row = {"loud_db": float(db[g]), "object": k, "recall": recall, "spare": spare, "confused": confused,
               "hedge": 1.0 - recall - spare - confused, "best_recall": float(f[:K].max()) if K else 0.0}
        if k is None:
            row.update(purity=0.0, si_sdr=UNMATCHED_DB, si_sir=UNMATCHED_DB, si_sar=UNMATCHED_DB, sdr=UNMATCHED_DB)
        else:
            s, i, a = (max(v, UNMATCHED_DB) for v in si_parts(audio[k], stems, g))
            row.update(purity=float(Pur[k, g]), si_sdr=s, si_sir=i, si_sar=a, sdr=max(sdr(audio[k], stems[g]), UNMATCHED_DB),
                       log_mel=log_mel_distance(audio[k], stems[g]), flicker=float(fl[k]), softness=float(so[k]))
            if visqol is not None:
                row["visqol"] = visqol.mos(audio[k], stems[g])
        rows[names[g]] = row
    # stems whose best object is also the best object of another audible stem
    best = [int(np.argmax(R[:K, g])) for g in audible] if K else []
    share = E[:K].sum(1) / (E.sum() + 1e-12)
    kept = [k for k in range(K) if 10 * np.log10(share[k] + 1e-12) > OBJECT_DB]
    res = {"stems": rows, "n_objects": K, "residual_share": float(E[-1].sum() / (E.sum() + 1e-12)),
           "merged_stems": sum(best.count(b) > 1 for b in best), "n_audible": len(audible),
           "junk_objects": sum(Pur[k].max() < JUNK_PURITY for k in kept),
           "unmatched_share": float(sum(share[k] for k in range(K) if k not in used))}
    if mert is not None:
        emb = [mert.embed(audio[k]) for k in range(K)]
        for g in audible:
            k = sigma.get(g)
            if k is not None:
                t = stem_emb[names[g]] if stem_emb and names[g] in stem_emb else mert.embed(stems[g])
                rows[names[g]]["mert_mse"] = float(((emb[k] - t) ** 2).mean())
        res["_pooled"] = [e.mean((0, 1)) for e in emb]
    res["_audio"] = audio
    res["_sigma"] = {names[g]: k for g, k in sigma.items()}
    return res


def query(res, names, stems, refs):
    """One-shot retrieval. refs: {stem: pooled MERT of its 10 s reference from outside the scored region}. Picks the object
    closest to the reference, then scores it against the stem. The matched object's SI-SDR in res is the ceiling."""
    rows = {}
    for n, ref in refs.items():
        if n not in res["stems"] or not res["_pooled"]:
            continue
        k = int(np.argmax([cosine(ref, p) for p in res["_pooled"]]))
        s = si_parts(res["_audio"][k], stems, names.index(n))[0]
        rows[n] = {"retrieved": k, "hit": k == res["_sigma"].get(n), "si_sdr": s}
    return rows


def selfcheck():
    rng = np.random.default_rng(0)
    n = 10 * FS
    t = np.arange(n) / FS
    lo = 0.3 * np.sin(2 * np.pi * 220 * t)
    hi = 0.2 * np.sin(2 * np.pi * 3520 * t)
    nz = 0.02 * rng.standard_normal(n)
    stems = np.stack([np.stack([lo, lo]), np.stack([hi, hi])]).astype(np.float32)
    mix = stems.sum(0)
    names = ["low", "high"]
    F, T = stft(mix).shape[1:]
    edge = 80  # bin 80 is about 860 Hz, between the tones
    a = np.zeros((F, T), np.float32); a[:edge] = 1
    perfect = np.stack([1 - a, a, np.zeros_like(a)])[:, None]  # object order swapped on purpose
    r = score(perfect, mix, names, stems)
    assert r["_sigma"] == {"low": 1, "high": 0}, r["_sigma"]
    for row in r["stems"].values():
        assert row["recall"] > 0.99 and row["purity"] > 0.99 and row["si_sdr"] > 25 and row["log_mel"] < 12, row
    assert r["merged_stems"] == 0 and r["junk_objects"] == 0

    merged = np.stack([np.ones_like(a), np.zeros_like(a), np.zeros_like(a)])[:, None]
    r = score(merged, mix, names, stems)
    assert r["merged_stems"] == 2 and r["junk_objects"] == 0, r
    got = sorted(row["object"] is None for row in r["stems"].values())
    assert got == [False, False], got  # two rows, an empty one matched to the second stem
    low_recall = sorted(row["recall"] for row in r["stems"].values())
    assert low_recall[0] < 0.01 and low_recall[1] > 0.99 and all(row["best_recall"] > 0.99 for row in r["stems"].values()), r["stems"]

    half = np.stack([np.full_like(a, 0.5), np.full_like(a, 0.5), np.zeros_like(a)])[:, None]
    r = score(half, mix, names, stems)
    for row in r["stems"].values():
        assert abs(row["recall"] - 0.25) < 0.01 and abs(row["hedge"] - 0.5) < 0.01 and abs(row["confused"] - 0.25) < 0.01, row
        assert abs(sum(row[k] for k in ("recall", "spare", "confused", "hedge")) - 1) < 1e-6

    # identity of the SI decomposition, on an estimate with interference and artifacts
    est = stems[0] + 0.2 * stems[1] + np.stack([nz, nz]).astype(np.float32)
    s, i, ar = si_parts(est, stems, 0)
    assert abs(10 ** (-s / 10) - 10 ** (-i / 10) - 10 ** (-ar / 10)) < 1e-6, (s, i, ar)
    # more artifacts lower SI-SAR and leave SI-SIR alone; more bleed does the reverse
    s2, i2, ar2 = si_parts(stems[0] + 0.2 * stems[1] + 3 * np.stack([nz, nz]).astype(np.float32), stems, 0)
    assert ar2 < ar - 5 and abs(i2 - i) < 1, (i, i2, ar, ar2)
    s3, i3, ar3 = si_parts(stems[0] + 0.6 * stems[1] + np.stack([nz, nz]).astype(np.float32), stems, 0)
    assert i3 < i - 5 and abs(ar3 - ar) < 1, (i, i3, ar, ar3)
    # log-mel sees a gated stem where energy recall barely does
    gate = (np.sin(2 * np.pi * 8 * t) > -0.95).astype(np.float32)
    assert log_mel_distance(stems[0] * gate, stems[0]) > log_mel_distance(stems[0], stems[0]) + 1
    print("self-check passed")


if __name__ == "__main__":
    selfcheck()
