"""Gate 2.1 candidate query encoders (audio towers only, frozen). Each returns one embedding per
10 s mono clip at its own native sample rate. Runs on a Kaggle kernel with internet."""
from __future__ import annotations

import torch


class ClapHTSAT:
    """LAION-CLAP music HTSAT through transformers (48 kHz input, fmax 14 kHz mel)."""
    sr = 48000

    def __init__(self, home, device, repo="laion/larger_clap_music"):
        from transformers import ClapFeatureExtractor, ClapModel
        self.fe = ClapFeatureExtractor.from_pretrained(repo)
        m = ClapModel.from_pretrained(repo)
        self.m = m.audio_model.to(device).eval()
        self.proj = m.audio_projection.to(device).eval()
        self.device = device

    @torch.no_grad()
    def __call__(self, wav):
        x = self.fe([w for w in wav.cpu().numpy()], sampling_rate=self.sr, return_tensors="pt")
        h = self.m(input_features=x["input_features"].to(self.device),
                   is_longer=x.get("is_longer", torch.zeros(len(wav), 1, dtype=torch.bool)).to(self.device))
        return self.proj(h.pooler_output).float()


class Clap2:
    """LAION CLAP2 audio tower via open_clip >= 4.2.1 (32 kHz)."""
    sr = 32000

    def __init__(self, home, device, size="xxs"):
        import open_clip
        hub = f"hf-hub:laion/clap2-{size}-audioxl-s1B"
        model, preprocess = open_clip.create_model_from_pretrained(hub)
        self.m = model.to(device).eval()
        self.pre = preprocess()
        self.device = device

    @torch.no_grad()
    def __call__(self, wav):
        items = [self.pre((w.cpu(), self.sr)) for w in wav]
        keys = items[0].keys()
        batch = {k: torch.stack([it[k] for it in items]).to(self.device) for k in keys}
        return self.m.encode_audio(batch, normalize=False).float()


class Mert:
    """MERT-v1-95M, 24 kHz, explicit 10 s input; time-mean of a middle hidden layer and the last."""
    sr = 24000

    def __init__(self, home, device, layers=(7, 12)):
        from transformers import AutoModel, Wav2Vec2FeatureExtractor
        repo = "m-a-p/MERT-v1-95M"
        self.fe = Wav2Vec2FeatureExtractor.from_pretrained(repo, trust_remote_code=True)
        self.m = AutoModel.from_pretrained(repo, trust_remote_code=True).to(device).eval()
        self.layers, self.device = layers, device

    @torch.no_grad()
    def __call__(self, wav):
        x = self.fe([w for w in wav.cpu().numpy()], sampling_rate=self.sr, return_tensors="pt")
        h = self.m(**{k: v.to(self.device) for k, v in x.items()}, output_hidden_states=True).hidden_states
        return torch.cat([h[i].mean(1) for i in self.layers], -1).float()


def make(name, home, device):
    if name == "htsat":
        return ClapHTSAT(home, device)
    if name == "clap2_xxs":
        return Clap2(home, device, "xxs")
    if name == "clap2_xs":
        return Clap2(home, device, "xs")
    if name == "mert":
        return Mert(home, device)
    raise ValueError(name)
