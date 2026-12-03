<div align="center">

# ting

**One-shot instrument separation.**<br>
Give it a song and a few seconds of any instrument. It gives you that instrument back.

![Python](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![JEPA + VICReg](https://img.shields.io/badge/JEPA-VICReg-ffb347)
![Data](https://img.shields.io/badge/data-MoisesDB%20%C2%B7%20Slakh2100%20%C2%B7%20MUSDB18--HQ-4fd6c7)

<img src="docs/media/hero_spectrogram.webp" width="760" alt="Spectrogram of a mix (white) split into drums (orange) and keys (teal)">

<sub>A mix of drums and keys from two different songs (white), pulled apart into drums (orange) and keys (teal).</sub>

</div>

---

## Why

Most separators split a song into a fixed set of stems: vocals, drums, bass, "other". Everything interesting ends up in "other". ting takes the instrument you want as an *example clip* instead of a label, so it can pull out a cello, a distorted guitar or a synth lead it was never given a name for.

```mermaid
flowchart LR
    S[Song] --> M[ting]
    Q[Example clip<br/>a few seconds of the<br/>instrument you want] --> M
    M --> O[That instrument,<br/>isolated]
    M --> R[Everything else]
```

---

## How it learns

The JEPA version never compares raw audio during training. It compares embeddings.

<p align="center"><img src="docs/media/jepa.webp" width="760" alt="Diagram: mix, query clip and isolated stem each go through a shared encoder; a predictor maps mix plus query to a predicted stem embedding, trained to match the real stem's embedding with VICReg"></p>

- **Query encoder.** A frozen, pretrained Audio-JEPA (ViT-B/16) turns the example clip into 13 layers × 128 tokens of timbre evidence. The predictor cross-attends to all of them, with no time-averaging.
- **Encoder.** One trainable encoder is shared by the mixture and the stems: a band-split STFT (24 bands) through an axial transformer over time and band, giving frame-level latents at 50 Hz. Rotary positions in time only, so it can't encode the clock.
- **Predictor.** It starts from the mixture's token grid, adds the pooled query, and runs axial layers with cross-attention to the query tokens. Its output should match the encoder's embedding of the isolated stem.
- **Loss.** MSE between predicted and real stem embeddings, plus VICReg's variance and covariance terms on the active frames, so the embeddings can't collapse to a constant.
- **Decoder.** Trained afterwards on the frozen JEPA: it reads the latent and puts a mask on the mixture's spectrogram.
- **Training queries.** Clips of the same fine-grained class from *other* songs: "Distortion Guitar" and "Electric Guitar (clean)" are different classes. They are heavily augmented (pitch, EQ, reverb, noise, gain), and 15% are queries for an instrument that is absent, with silence as the target.

About 13 M trainable parameters for the encoder and predictor, plus a 3.5 M parameter decoder.

---

## Results so far

The first generation split a mix into parts with no prompt, and a reference clip picked the right part. It set the bar the prompted models have to beat.

| Test | Result |
|---|---|
| Two-instrument mixes split apart | **79%** |
| ...when both stems come from the same song | 54% |
| ...when they are two of the same instrument from different songs | 0% |
| Picking the right part from a 10 s reference clip | 82% at best |

<table>
<tr>
<td width="50%" align="center"><img src="docs/media/drums_keys.webp" alt="Drums and keys from different songs, separated cleanly"><br><sub><b>Works:</b> drums and keys from different songs, purity 0.98 and 0.99.</sub></td>
<td width="50%" align="center"><img src="docs/media/two_basses.webp" alt="Two basses from different songs collapse into one part"><br><sub><b>Breaks:</b> two basses from different songs land in one part. Telling rarer and similar instruments apart is still the hard case.</sub></td>
</tr>
<tr>
<td colspan="2" align="center"><img src="docs/media/full_song.webp" width="700" alt="A held-out MoisesDB song split into five parts"><br><sub>A held-out MoisesDB song: 8 stems in, 5 parts out.</sub></td>
</tr>
</table>

<details>
<summary><b>The current supervised model (<code>pal/s6</code>): a training snapshot</b></summary>

`pal/s6` is a Banquet-style query separator rebuilt from scratch: a band-split front end, a dual-path backbone (band-axis attention plus a time operator: Mamba-2, Mamba-1, GRU or RoPE attention), query FiLM from a PaSST embedding of any clip, and a per-band complex mask. It trains on an artist-grouped 5-fold split of MoisesDB.

Validation (fold 4, 21 classes) at step 24,000 of the long run: macro SNR **1.97 dB**, still rising. The best classes:

| Class | SNR |
|---|---|
| Lead vocals (female) | 6.4 dB |
| Bass | 5.8 dB |
| Lead vocals (male) | 5.7 dB |
| Drums | 5.5 dB |
| Contrabass | 4.9 dB |

Fold 5 is held out and untouched.

</details>

---

## Generations

| | Model | The query | Where |
|---|---|---|---|
| 1 | **Mask separator.** Splits a mix into K parts, each with its own soft mask | none; a reference picks a part afterwards | [`pal/sepmask.py`](pal/sepmask.py) |
| 2 | **Prompted separator.** One mask per prompt plus "everything else", competing for every bin | a clip from the same song or a bank | [`pal/promptsep.py`](pal/promptsep.py) |
| 3 | **Banquet-JEPA.** Predicts the stem's latent, then decodes it to a mask | frozen Audio-JEPA embedding of a clip from another song | [`pal/bjepa.py`](pal/bjepa.py), [`pal/ajepa.py`](pal/ajepa.py), [`pal/bjdec.py`](pal/bjdec.py) |
| 4 | **s6.** Supervised band-split separator with a modern backbone | PaSST embedding of any clip | [`pal/s6/`](pal/s6) |

Along the way: the losses target **purity** (how much of the output is the wanted instrument) and **recall** (how much of the wanted instrument made it out) directly, and every change was tested in small ablations, one at a time.

---

## Quick start

```bash
pip install -r requirements.txt

# Unit tests for the s6 separator
python -m pal.s6.tests

# Data: pack MoisesDB into a random-access cache and cut the query pool,
# then embed the queries with PaSST
python -m pal.s6.pack --root /path/to/moisesdb --manifest pal/s6/split_artist5.json --out pack/
python -m pal.s6.queries --pack pack/ --out queries.npz --home /path/to/passt

# Train
python -m pal.s6.train --pack pack/ --queries queries.npz --out run/

# Separate: any clip of the instrument you want is the query
python -m pal.s6.separate --ckpt run/best.pt --passt-home /path/to/passt \
    --mix song.wav --query clip.wav --out instrument.wav --residual rest.wav
```

No weights or audio are included. MoisesDB, Slakh2100 and MUSDB18-HQ come from their own sources under their own licences. Third-party code and models ting builds on are credited in [`THIRD_PARTY.md`](THIRD_PARTY.md).

---

## Repository map

| Path | What it does |
|---|---|
| [`pal/s6/model.py`](pal/s6/model.py) | Band-split front end, dual-path backbone, query FiLM, complex mask |
| [`pal/s6/train.py`](pal/s6/train.py), [`loss.py`](pal/s6/loss.py), [`data.py`](pal/s6/data.py) | Training loop, losses and metrics, sampler and validation crops |
| [`pal/s6/pack.py`](pal/s6/pack.py), [`manifest.py`](pal/s6/manifest.py), [`ontology.py`](pal/s6/ontology.py) | Data cache, artist-grouped 5-fold split, instrument classes |
| [`pal/s6/queries.py`](pal/s6/queries.py), [`encoders.py`](pal/s6/encoders.py), [`retrieval.py`](pal/s6/retrieval.py) | Query embeddings and the query-encoder screen |
| [`pal/s6/separate.py`](pal/s6/separate.py), [`evaluate.py`](pal/s6/evaluate.py) | Separate a song; crop-level and full-track evaluation |
| [`pal/bjepa.py`](pal/bjepa.py), [`ajepa.py`](pal/ajepa.py), [`bjdec.py`](pal/bjdec.py) | Banquet-JEPA: encoder, predictor, VICReg, frozen Audio-JEPA, decoder |
| [`pal/promptsep.py`](pal/promptsep.py) | Prompted mask separator |
| [`pal/sepmask.py`](pal/sepmask.py), [`sep_data.py`](pal/sep_data.py), [`sep_eval.py`](pal/sep_eval.py), [`sep_metrics.py`](pal/sep_metrics.py) | Mask separator, its training windows, whole-song evaluation, metrics |
| [`pal/banquet.py`](pal/banquet.py) | Wrapper around the original Banquet model, used as a baseline |
