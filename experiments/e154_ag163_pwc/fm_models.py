"""E154 model adapters: every arm maps a (t, 80) 0/1 history (rows strictly before
the target draw) to 80 per-number scores, where a higher score means more likely drawn.

Scores are probabilities, never medians: a Bernoulli(0.25) series has median 0
(the E151/E152 trap). Quantile models use the mean of the sorted quantiles
clipped to [0, 1]; sampling models use the mean of the samples clipped to [0, 1].
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

CONTEXT = 1536  # draws of history given to the zero-shot models (fixed for all targets)
PATHFM_SAMPLES = 256
KGO_SRC = Path("/home/luolu/ext_src/KGO/ProbTS")
TIMESTRAL_ID = "mistralai/Timestral-209M"
PATHFM_ID = "autogluon/pathfm-125m"


def quantile_mean(q: torch.Tensor) -> np.ndarray:
    """(..., Q) quantiles -> mean of sorted, [0,1]-clipped quantiles."""
    q = q.float().clamp(0.0, 1.0).sort(dim=-1).values
    return q.mean(dim=-1).reshape(-1).cpu().numpy()


class Timestral:
    def __init__(self, device: str) -> None:
        from timestral import TimestralForecaster

        self.model = TimestralForecaster.from_pretrained(TIMESTRAL_ID, device=device)
        self.model.model.eval()

    @torch.no_grad()
    def uni(self, hist: np.ndarray) -> np.ndarray:
        ctx = torch.from_numpy(
            np.ascontiguousarray(hist[-CONTEXT:].T[:, None, :], dtype=np.float32)
        )
        return quantile_mean(
            self.model.forecast(ctx, prediction_length=1).quantiles[:, :, 0, :]
        )

    @torch.no_grad()
    def mv(self, hist: np.ndarray) -> np.ndarray:
        ctx = torch.from_numpy(
            np.ascontiguousarray(hist[-CONTEXT:].T[None], dtype=np.float32)
        )
        return quantile_mean(
            self.model.forecast(ctx, prediction_length=1).quantiles[0, :, 0, :]
        )


class PathFM:
    def __init__(self, device: str) -> None:
        from pathfm import PathFMPipeline

        self.device = device
        self.pipe = PathFMPipeline.from_pretrained(
            PATHFM_ID, device=device, num_samples=PATHFM_SAMPLES
        )

    def _samples(self, ctx: np.ndarray, seed: int) -> list[torch.Tensor]:
        torch.manual_seed(seed)
        x = torch.from_numpy(
            np.ascontiguousarray(ctx, dtype=np.float32)
        )  # CPU: chronos DataLoader pins memory
        with torch.no_grad():
            return self.pipe.predict_samples(x, prediction_length=1)

    def uni(self, hist: np.ndarray, seed: int) -> np.ndarray:
        out = self._samples(
            hist[-CONTEXT:].T[:, None, :], seed
        )  # 80 items of [1, S, 1]
        return np.array([float(o.float().clamp(0, 1).mean()) for o in out])

    def mv(self, hist: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
        """Returns (marginal mean, joint top-20 frequency) from 80-channel joint paths."""
        s = (
            self._samples(hist[-CONTEXT:].T[None], seed)[0][:, :, 0].float().clamp(0, 1)
        )  # [80, S]
        mean = s.mean(dim=1).cpu().numpy()
        rng = np.random.default_rng(seed)
        vals = s.cpu().numpy() + rng.uniform(0, 1e-6, size=s.shape)  # random tie-break
        top = np.argsort(-vals, axis=0)[:20]  # [20, S]
        freq = np.bincount(top.ravel(), minlength=80) / s.shape[1]
        return mean, freq


KGO_CFG = dict(
    context_length=128,
    prediction_length=8,
    patch_size=8,
    variates=80,
    dropout=0.0,
    num_blocks=2,
    embedding_dim=128,
    kofm_dim=64,
    num_heads=4,
    num_train_samples=4,
    num_sampling=100,
    num_samples_chunk=50,
    conv1d_kernel_size=4,
    ffn_proj_factor=2.6667,
    decoder_num_layers=2,
    hidden_mul=2,
)
KGO_STEPS, KGO_BATCH, KGO_LR = 1500, 32, 1e-3


class KGO:
    """KGO (NeurIPS 2026) trained from scratch on the 80-variate 0/1 history,
    with the authors' optimizer recipe (AdamW, generator lr x0.1, cosine warmup)."""

    def __init__(self, device: str) -> None:
        if str(KGO_SRC) not in sys.path:
            sys.path.insert(0, str(KGO_SRC))
        from probts.model.nn.prob.KGO.KGO import Model

        self.Model, self.device, self.model = Model, device, None

    def fit(self, hist: np.ndarray, seed: int) -> None:
        from transformers import get_cosine_schedule_with_warmup

        torch.manual_seed(seed)
        cfg = SimpleNamespace(**KGO_CFG)
        model = self.Model(cfg).to(self.device)
        gen = list(model.KoFM.transport.parameters())
        gid = {id(p) for p in gen}
        opt = torch.optim.AdamW(
            [
                {
                    "params": [p for p in model.parameters() if id(p) not in gid],
                    "lr": KGO_LR,
                },
                {"params": gen, "lr": KGO_LR * 0.1},
            ],
            betas=(0.9, 0.95),
            eps=1e-10,
            weight_decay=0.1,
        )
        sch = get_cosine_schedule_with_warmup(opt, int(0.1 * KGO_STEPS), KGO_STEPS)
        L, H = cfg.context_length, cfg.prediction_length
        data = torch.from_numpy(hist.astype(np.float32)).to(self.device)
        rng = np.random.default_rng(seed)
        model.train()
        for _ in range(KGO_STEPS):
            starts = rng.integers(0, len(hist) - L - H + 1, size=KGO_BATCH)
            win = torch.stack([data[s : s + L + H] for s in starts])
            loss = model(win[:, :L], win[:, L:])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            opt.step()
            sch.step()
        self.model = model.eval()

    @torch.no_grad()
    def predict(self, hist: np.ndarray, seed: int) -> np.ndarray:
        torch.manual_seed(seed)
        x = torch.from_numpy(hist[-KGO_CFG["context_length"] :].astype(np.float32))[
            None
        ].to(self.device)
        s = self.model(x)  # (1, J, H, 80)
        return s[0, :, 0, :].float().clamp(0, 1).mean(dim=0).cpu().numpy()
