"""Thin wrapper around Banquet (query-bandit): load once, separate(mix, query), embed(query)."""
import os
import sys

import numpy as np
import torch

QB_ROOT = os.environ.get("QB_ROOT", "query-bandit")
QUERY_LEN = 441000  # Banquet only supports 10 s queries at 44.1 kHz
FS = 44100


class Banquet:
    def __init__(self, ckpt, device="cpu", hop_seconds=1.5, batch_size=8):
        cwd = os.getcwd()
        os.chdir(QB_ROOT)
        sys.path.insert(0, QB_ROOT)
        os.environ.setdefault("CONFIG_ROOT", "./config")
        os.environ.setdefault("DATA_ROOT", "/tmp")
        try:
            import train as T
            from core.models.ebase import EndToEndLightningSystem

            config = T._load_config("./expt/bandit-everything-test.yml")
            config.data.inference_kwargs.hop_size_seconds = hop_seconds
            config.data.inference_kwargs.batch_size = batch_size
            self.system = EndToEndLightningSystem.load_from_checkpoint(
                ckpt,
                strict=True,
                map_location="cpu",
                model=T._build_model(config),
                loss_handler=T._build_loss(config),
                metrics=T._dummy_metrics(config),
                augmentation_handler=T._dummy_augmentation(),
                inference_handler=config.data.inference_kwargs,
                optimization_bundle=T._build_optimization_bundle(config),
                fast_run=config.fast_run,
                batch_size=config.data.batch_size,
                effective_batch_size=config.data.get("effective_batch_size", None),
                commitment_weight=config.get("commitment_weight", 1.0),
            )
        finally:
            os.chdir(cwd)
        self.system.to(device).eval()
        self.device = device

    @staticmethod
    def fit_query(q):
        """Tile or truncate a [2, n] clip to exactly 10 s."""
        if q.shape[1] < QUERY_LEN:
            q = np.tile(q, (1, QUERY_LEN // q.shape[1] + 1))
        return q[:, :QUERY_LEN]

    @torch.no_grad()
    def separate(self, mix, query):
        """mix: [2, n] float32 @44.1k, query: [2, m]. Returns estimate [2, n]."""
        n = mix.shape[1]
        min_len = 40 * FS  # Banquet's chunked inference reflect-pads up to ~18 s; short clips are zero-padded
        if n < min_len:
            left = (min_len - n) // 2
            padded = np.pad(mix, ((0, 0), (left, min_len - n - left)))
            return self.separate(padded, query)[:, left : left + n]
        batch = {
            "mixture": {"audio": torch.from_numpy(mix).float()[None].to(self.device)},
            "query": {"audio": torch.from_numpy(self.fit_query(query)).float()[None].to(self.device)},
            "metadata": {"stem": ["target"]},
            "estimates": {},
        }
        out = self.system.chunked_inference(batch)
        return out["estimates"]["target"]["audio"][0].float().cpu().numpy()

    @torch.no_grad()
    def embed(self, clips):
        """clips: [b, 2, 441000] -> [b, 768] PaSST query embeddings."""
        x = torch.from_numpy(np.stack([self.fit_query(c) for c in clips])).float().to(self.device)
        return self.system.model.query_encoder(x).cpu().numpy()
