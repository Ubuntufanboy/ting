"""Frozen query encoders for Banquet-JEPA's predictor ("Banquet-JEPA.md", Query encoder A/B). Each takes the 10 s,
32 kHz queries pal.ajepa.prep makes and returns a memory [Q, NL, M, D] (float16 on CUDA, float32 with PAL_FP32=1). The predictor layer-norms
every token, mixes the NL layers with learned softmax weights and projects D -> d (pal.bjepa.Pred.memory).
- ajepa: Audio-JEPA, 13 layers x 128 tokens x 768 (pal.ajepa.encode, unchanged).
- passt: PaSST fine-tuned on OpenMIC, as Banquet's query encoder (hear21passt get_basic_model(mode="embed_only",
  arch="openmic")), mel cut to 998 frames. 13 layers (the 12 block outputs and the final norm) x 13 tokens: the mean
  of the cls and distillation tokens (at the final norm this is PaSST's embedding, the probe's best feature) and the
  12 frequency rows of patch tokens, each averaged over time. The mel runs in float32, the transformer under autocast.
  It stays outside the trained model, so model.train() never reaches it; patchout and SpecAugment are off in eval
  mode, and every call asserts it.
- mel: no encoder. The 128-bin log-mel Audio-JEPA uses, cut into 16 x 16 patches on Audio-JEPA's grid (16 time x 8
  frequency = 128 tokens of 256 values), 1 layer; the predictor's projection is the only thing that learns.
SHAPES gives (NL, M, D) per kind, so the predictor is built before any encoder is loaded."""
import os
import sys

import torch

from . import ajepa

SHAPES = {"ajepa": (ajepa.NLAYERS, ajepa.NTOK, ajepa.D), "passt": (13, 13, 768), "mel": (1, 128, 256)}


class MelQ:
    kind = "mel"

    @torch.no_grad()
    def encode(self, wav):
        m = ajepa.fbank(wav)  # [Q, 256 frames, 128 mels]
        Q = m.shape[0]
        p = m.view(Q, 16, 16, 8, 16).permute(0, 1, 3, 2, 4).reshape(Q, 128, 256)  # token i: time i // 8, band i % 8
        p = p[:, None]
        return p.half() if wav.is_cuda else p


class PasstQ:
    kind = "passt"

    def __init__(self, dev, home):
        """home: a dir laid out as TORCH_HOME (hub/checkpoints/openmic-...pt) with pkg/hear21passt beside it (pal-passt)."""
        os.environ["TORCH_HOME"] = home
        pkg = os.path.join(home, "pkg")
        if os.path.isdir(pkg) and pkg not in sys.path:
            sys.path.insert(0, pkg)
        from hear21passt.base import get_basic_model
        self.m = get_basic_model(mode="embed_only", arch="openmic").to(dev).eval().requires_grad_(False)
        self.grabs = []
        for blk in self.m.net.blocks:
            blk.register_forward_hook(lambda mod, inp, out: self.grabs.append(out))

    def _run(self, wav, half):
        assert not self.m.training and not self.m.mel.training and not self.m.net.training, "PaSST must stay in eval mode"
        self.grabs.clear()
        with torch.autocast("cuda", enabled=False):
            spec = self.m.mel(wav.float())[..., :998]
        with torch.autocast("cuda", dtype=torch.float16, enabled=half and wav.is_cuda and ajepa.AMP):
            _, z = self.m.net(spec[:, None])
            hs = list(self.grabs) + [self.m.net.norm(self.grabs[-1])]
        out = []
        for h in hs:
            h = h.float()
            g = h[:, :2].mean(1, keepdim=True)
            t = h[:, 2:]
            Q, L, D = t.shape
            assert L % 12 == 0, f"PaSST tokens {L} are not 12 frequency rows"
            out.append(torch.cat([g, t.view(Q, 12, L // 12, D).mean(2)], 1))  # tokens are frequency-major
        return torch.stack(out, 1), z.float()

    @torch.no_grad()
    def encode(self, wav):
        mem, _ = self._run(wav, True)
        return mem.half() if wav.is_cuda and ajepa.AMP else mem

    @torch.no_grad()
    def check(self, wav):
        """-> {cos_fp16_fp32 (min over queries, final-norm global token), embed_matches (that token vs net's embedding)}."""
        a, z = self._run(wav, True)
        b, _ = self._run(wav, False)
        cos = torch.nn.functional.cosine_similarity(a[:, -1, 0], b[:, -1, 0], dim=-1)
        em = torch.nn.functional.cosine_similarity(b[:, -1, 0], z, dim=-1)
        return {"cos_fp16_fp32_min": round(float(cos.min()), 5), "embed_match_min": round(float(em.min()), 5), "shape": list(a.shape)}


class AjepaQ:
    kind = "ajepa"

    def __init__(self, dev, path):
        self.m = ajepa.load(path, dev)

    def encode(self, wav):
        return ajepa.encode(self.m, wav)


def load(kind, dev, ajepa_path=None, passt_home=None):
    if kind == "ajepa":
        return AjepaQ(dev, ajepa_path)
    if kind == "passt":
        return PasstQ(dev, passt_home)
    if kind == "mel":
        return MelQ()
    raise ValueError(kind)
