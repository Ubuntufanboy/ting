# Third-party work

ting builds on the following. No third-party weights, audio or datasets are included in this repository.

| Work | Used in | How | Licence |
|---|---|---|---|
| [Audio-JEPA](https://huggingface.co/ltuncay/Audio-JEPA) (Tuncay, Labbé, Benetos, Pellegrini, ICME 2025, [arXiv 2507.02915](https://arxiv.org/abs/2507.02915)) | [`pal/ajepa.py`](pal/ajepa.py) | The ViT-B/16 encoder is reimplemented so the published checkpoint loads with matching parameter names. The weights are downloaded separately. | MIT |
| [torchaudio](https://github.com/pytorch/audio) | [`pal/ajepa.py`](pal/ajepa.py) | `fbank` is a batched port of `torchaudio.compliance.kaldi.fbank` for one fixed configuration. | BSD-2-Clause |
| Banquet / query-bandit (Watcharasupat & Lerch, ISMIR 2024) | [`pal/banquet.py`](pal/banquet.py), [`pal/s6/loss.py`](pal/s6/loss.py) | `banquet.py` wraps an external checkout of the original code (set `QB_ROOT`) as a baseline; `banquet_l1snr` re-implements its L1-SNR loss. | See the original repository |
| [PaSST](https://github.com/kkoutini/passt_hear21) (`hear21passt`) | [`pal/s6/queries.py`](pal/s6/queries.py), [`pal/qenc.py`](pal/qenc.py) | Installed as a dependency and used as a frozen query encoder. | See the original repository |
| MoisesDB, Slakh2100, MUSDB18-HQ | data loaders | Training and evaluation data, obtained from their own sources. | Their own dataset licences |
