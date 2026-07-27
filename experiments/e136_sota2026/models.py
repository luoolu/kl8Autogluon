#!/usr/bin/env python3
"""E136 — 2026 SOTA time-series architectures adapted to the KL8 occupancy task.

User (2026-07-27): "https://paperswithcode.co/tasks/time-series-forecasting
?order_by=date_published, 研究应用最新的方法".

paperswithcode.co 403s for automated clients, so the candidate set was pulled
from the arXiv API (``all:"time series forecasting"``, sorted by submission
date, 2026-06-30 .. 2026-07-24) and filtered to *mechanisms that E112/E115 never
tested*.  E112/E115 covered pretrained foundation models (TiRex, TimesFM-2.5,
Moirai-MoE, Moirai-2.0, Sundial) — all negative — so re-running another
pretrained transformer would add nothing.  What is genuinely untested here is
the *sequence-mixing mechanism* itself:

===================  ==========  ==========================================
Model                arXiv       Mechanism this contributes
===================  ==========  ==========================================
GatedLinear          2607.09537  adaptive routing over complementary linear
                                 bases (mutually-exclusive inductive biases)
HyBDM                2607.16882  multi-scale patch experts + bidirectional
                                 (temporal AND channel) dependency modeling
RhyMix               2607.08234  parallel multi-rhythm paths, adaptive mix
SelectiveSSM         2607.02632  selective state space (Mamba/QuantFlow) —
                                 no attention, no gated recurrence
StateFlow            2607.00197  dual-state recurrence with a residual memory
                                 driven by one-step prediction error
===================  ==========  ==========================================

These are re-implementations of the *published mechanism* adapted to this task
(80 numbers x 0/1 occupancy, one-step horizon), not the authors' code: the
papers target continuous multivariate LTSF with long horizons, while KL8 is a
one-step 80-dim Bernoulli problem.  Each keeps the paper's defining structural
idea and drops the horizon-specific machinery.

Every model exposes the same contract as ``lstm_predictor._continuous_prediction``:
``(T, n_in) history -> (80,) probability vector``, trained with BCE on per-number
occupancy, so the E112 leak-free scorer can grade them unchanged.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

N_NUMBERS = 80


# --------------------------------------------------------------------------
# 1. GatedLinear (arXiv 2607.09537) — adaptive routing of complementary bases
# --------------------------------------------------------------------------
class GatedLinearNet(nn.Module):
    """Several linear bases with deliberately *different* inductive biases, mixed
    by an input-dependent softmax gate.

    The paper's thesis is that one backbone cannot serve smooth trend
    continuation, nonstationary drift and phase-aligned recurrence at once, so it
    routes between bases instead of forcing one. Bases used here:

    ``recency``  last observation (persistence)
    ``mean``     window average (stationary marginal)
    ``trend``    time-weighted linear slope (drift)
    ``spectral`` low-frequency rFFT reconstruction (phase-aligned recurrence)
    """

    def __init__(
        self, n_in: int, window: int, n_out: int = N_NUMBERS, d_model: int = 128
    ):
        super().__init__()
        self.window = window
        self.n_bases = 4
        self.basis_heads = nn.ModuleList(
            [nn.Linear(n_in, n_out) for _ in range(self.n_bases)]
        )
        # Gate sees a pooled summary of the whole window and emits per-basis,
        # per-number routing weights.
        self.gate = nn.Sequential(
            nn.Linear(n_in * 2, d_model),
            nn.GELU(),
            nn.Linear(d_model, self.n_bases * n_out),
        )
        self.n_out = n_out
        # Fixed, non-learned time weights for the trend basis (centred ramp).
        ramp = torch.linspace(-1.0, 1.0, window).view(1, window, 1)
        self.register_buffer("ramp", ramp)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (B, W, n_in)
        recency = x[:, -1, :]
        mean = x.mean(dim=1)
        # Slope of a least-squares line == correlation with the centred ramp.
        trend = (x * self.ramp).mean(dim=1)
        # Low-frequency reconstruction: keep the lowest few rFFT bins.
        spec = torch.fft.rfft(x, dim=1)
        keep = max(1, spec.shape[1] // 3)
        spec_lo = torch.zeros_like(spec)
        spec_lo[:, :keep, :] = spec[:, :keep, :]
        spectral = torch.fft.irfft(spec_lo, n=x.shape[1], dim=1)[:, -1, :]

        bases = [recency, mean, trend, spectral]
        outs = torch.stack(
            [head(b) for head, b in zip(self.basis_heads, bases)], dim=1
        )  # (B, n_bases, n_out)
        w = self.gate(torch.cat([recency, mean], dim=-1))
        w = w.view(-1, self.n_bases, self.n_out).softmax(dim=1)
        return (outs * w).sum(dim=1)


# --------------------------------------------------------------------------
# 2. HyBDM (arXiv 2607.16882) — multi-scale hybrid experts, bidirectional deps
# --------------------------------------------------------------------------
class _PatchExpert(nn.Module):
    """One scale of the hybrid: average-pool the window into patches of a given
    size, then mix *along time* (temporal dependency)."""

    def __init__(self, n_in: int, window: int, patch: int, d_model: int):
        super().__init__()
        self.patch = patch
        n_patch = max(1, window // patch)
        self.n_patch = n_patch
        self.proj = nn.Linear(n_in, d_model)
        self.temporal = nn.Sequential(
            nn.Linear(n_patch, n_patch * 2), nn.GELU(), nn.Linear(n_patch * 2, 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B, W, n_in) -> (B, d_model)
        B, W, _ = x.shape
        usable = self.n_patch * self.patch
        xp = x[:, W - usable :, :].reshape(B, self.n_patch, self.patch, -1).mean(dim=2)
        h = self.proj(xp)  # (B, n_patch, d_model)
        return self.temporal(h.transpose(1, 2)).squeeze(-1)  # (B, d_model)


class HyBDMNet(nn.Module):
    """Multi-scale experts (short/medium/long patches) plus an explicit
    *feature-wise* branch, gated together — the paper's "bidirectional"
    (temporal AND cross-feature) dependency modeling.
    """

    def __init__(
        self, n_in: int, window: int, n_out: int = N_NUMBERS, d_model: int = 128
    ):
        super().__init__()
        patches = [p for p in (1, 2, 4) if window // p >= 2] or [1]
        self.experts = nn.ModuleList(
            [_PatchExpert(n_in, window, p, d_model) for p in patches]
        )
        # Feature-wise (channel) mixing: dependencies *between the 80 numbers*.
        self.feature_branch = nn.Sequential(
            nn.Linear(n_in, d_model), nn.GELU(), nn.Linear(d_model, d_model)
        )
        self.gate = nn.Sequential(
            nn.Linear(n_in, 64), nn.GELU(), nn.Linear(64, len(self.experts) + 1)
        )
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 64),
            nn.GELU(),
            nn.Linear(64, n_out),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = [e(x) for e in self.experts]
        feats.append(self.feature_branch(x.mean(dim=1)))
        stack = torch.stack(feats, dim=1)  # (B, n_experts+1, d_model)
        w = self.gate(x[:, -1, :]).softmax(dim=-1).unsqueeze(-1)
        return self.head((stack * w).sum(dim=1))


# --------------------------------------------------------------------------
# 3. RhyMix (arXiv 2607.08234) — lightweight adaptive multi-rhythm network
# --------------------------------------------------------------------------
class RhyMixNet(nn.Module):
    """Four parallel rhythm paths — local fluctuation, seasonal/periodic, trend,
    abrupt change — adaptively mixed. The paper's point is that a single-path
    backbone smooths away whichever rhythm it is not built for.
    """

    def __init__(
        self, n_in: int, window: int, n_out: int = N_NUMBERS, d_model: int = 128
    ):
        super().__init__()
        self.window = window
        k = min(3, window)
        self.local = nn.Conv1d(n_in, d_model, kernel_size=k, padding=k // 2)
        self.season = nn.Linear(n_in, d_model)
        self.trend = nn.Linear(n_in, d_model)
        self.abrupt = nn.Linear(n_in, d_model)
        self.mix = nn.Sequential(nn.Linear(n_in, 64), nn.GELU(), nn.Linear(64, 4))
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 64),
            nn.GELU(),
            nn.Linear(64, n_out),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        local = self.local(x.transpose(1, 2)).transpose(1, 2)[:, -1, :]
        # Periodic path: dominant non-DC frequency reconstructed at the last step.
        spec = torch.fft.rfft(x, dim=1)
        if spec.shape[1] > 1:
            mag = spec[:, 1:, :].abs().mean(dim=-1)  # (B, F-1)
            top = mag.argmax(dim=1) + 1
            keep = torch.zeros_like(spec)
            idx = torch.arange(spec.shape[0], device=x.device)
            keep[idx, top, :] = spec[idx, top, :]
            periodic = torch.fft.irfft(keep, n=x.shape[1], dim=1)[:, -1, :]
        else:
            periodic = x[:, -1, :]
        season = self.season(periodic)
        trend = self.trend(x.mean(dim=1))
        diffs = x[:, 1:, :] - x[:, :-1, :] if x.shape[1] > 1 else x
        abrupt = self.abrupt(diffs[:, -1, :])
        stack = torch.stack([local, season, trend, abrupt], dim=1)
        w = self.mix(x[:, -1, :]).softmax(dim=-1).unsqueeze(-1)
        return self.head((stack * w).sum(dim=1))


# --------------------------------------------------------------------------
# 4. SelectiveSSM (Mamba mechanism, cf. QuantFlow arXiv 2607.02632)
# --------------------------------------------------------------------------
class SelectiveSSMNet(nn.Module):
    """Selective state-space sequence mixing (S6 / Mamba core).

    ``mamba-ssm`` is not installed and its fused CUDA scan is unnecessary here —
    windows are <=60 steps, so an explicit recurrence is fast. The defining
    property is preserved: the state-transition rate ``delta`` and the projections
    ``B``/``C`` are *functions of the input* (selectivity), unlike a fixed LTI
    state-space model. This is a sequence-mixing mechanism neither the
    LSTM/xLSTM families nor any E112/E115 foundation model used.
    """

    def __init__(
        self,
        n_in: int,
        window: int,
        n_out: int = N_NUMBERS,
        d_model: int = 128,
        d_state: int = 16,
    ):
        super().__init__()
        self.d_model, self.d_state = d_model, d_state
        self.in_proj = nn.Linear(n_in, d_model)
        self.x_proj = nn.Linear(d_model, d_state * 2 + 1)  # -> B, C, delta
        # A is diagonal, negative, learned in log space (HiPPO-style init).
        self.A_log = nn.Parameter(
            torch.log(torch.arange(1, d_state + 1).float()).repeat(d_model, 1)
        )
        self.D = nn.Parameter(torch.ones(d_model))
        self.gate_proj = nn.Linear(n_in, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(
            nn.Linear(d_model, 64), nn.GELU(), nn.Linear(64, n_out)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B_, W, _ = x.shape
        u = self.in_proj(x)  # (B, W, d_model)
        A = -torch.exp(self.A_log)  # (d_model, d_state), stable: Re(A) < 0
        h = torch.zeros(B_, self.d_model, self.d_state, device=x.device, dtype=u.dtype)
        for t in range(W):
            ut = u[:, t, :]  # (B, d_model)
            proj = self.x_proj(ut)
            Bt = proj[:, : self.d_state].unsqueeze(1)  # (B, 1, d_state)
            Ct = proj[:, self.d_state : 2 * self.d_state].unsqueeze(1)
            dt = F.softplus(proj[:, -1:]).unsqueeze(
                -1
            )  # (B, 1, 1) input-dependent rate
            # Zero-order hold discretisation of the selective SSM.
            dA = torch.exp(dt * A.unsqueeze(0))  # (B, d_model, d_state)
            h = dA * h + dt * Bt * ut.unsqueeze(-1)
            y = (h * Ct).sum(dim=-1) + self.D * ut  # (B, d_model)
        y = y * torch.sigmoid(self.gate_proj(x[:, -1, :]))  # Mamba's gated branch
        return self.head(self.norm(y))


# --------------------------------------------------------------------------
# 5. StateFlow (arXiv 2607.00197) — dual-state recurrence w/ error feedback
# --------------------------------------------------------------------------
class StateFlowNet(nn.Module):
    """Two interacting states: a standard GRU hidden state, and a *residual
    memory* updated by the model's own one-step prediction error.

    The error-feedback state is what the LSTM/xLSTM families structurally lack —
    they never see how wrong their previous step was.
    """

    def __init__(
        self, n_in: int, window: int, n_out: int = N_NUMBERS, d_model: int = 128
    ):
        super().__init__()
        self.d_model = d_model
        self.cell = nn.GRUCell(n_in, d_model)
        self.pred = nn.Linear(d_model, n_in)  # one-step lookahead in input space
        self.res_gate = nn.GRUCell(n_in, d_model)  # residual-memory state
        self.fuse = nn.Sequential(
            nn.Linear(d_model * 2, d_model), nn.GELU(), nn.LayerNorm(d_model)
        )
        self.head = nn.Sequential(
            nn.Linear(d_model, 64), nn.GELU(), nn.Linear(64, n_out)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B_, W, _ = x.shape
        h = torch.zeros(B_, self.d_model, device=x.device, dtype=x.dtype)
        m = torch.zeros(B_, self.d_model, device=x.device, dtype=x.dtype)
        prev_pred = None
        for t in range(W):
            xt = x[:, t, :]
            if prev_pred is not None:
                m = self.res_gate(xt - prev_pred, m)  # feed the realized error
            h = self.cell(xt, h)
            prev_pred = self.pred(h)
        return self.head(self.fuse(torch.cat([h, m], dim=-1)))


MODEL_REGISTRY = {
    "GatedLinear": GatedLinearNet,
    "HyBDM": HyBDMNet,
    "RhyMix": RhyMixNet,
    "SelectiveSSM": SelectiveSSMNet,
    "StateFlow": StateFlowNet,
}

ARXIV_IDS = {
    "GatedLinear": "2607.09537",
    "HyBDM": "2607.16882",
    "RhyMix": "2607.08234",
    "SelectiveSSM": "2607.02632",
    "StateFlow": "2607.00197",
}


def build(name: str, n_in: int, window: int, d_model: int = 128) -> nn.Module:
    """Instantiate a registered architecture (uniform signature across models)."""
    if name not in MODEL_REGISTRY:
        raise KeyError(f"unknown model {name!r}; have {sorted(MODEL_REGISTRY)}")
    return MODEL_REGISTRY[name](n_in=n_in, window=window, d_model=d_model)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def smoke(window: int = 20, n_in: int = N_NUMBERS) -> dict:
    """Shape/finiteness check for every registered model (used by tests)."""
    out = {}
    x = torch.randn(4, window, n_in)
    for name in MODEL_REGISTRY:
        model = build(name, n_in=n_in, window=window)
        y = model(x)
        assert y.shape == (4, N_NUMBERS), (name, y.shape)
        assert torch.isfinite(y).all(), name
        out[name] = count_params(model)
    return out


if __name__ == "__main__":
    for k, v in smoke().items():
        print(f"{k:14s} arXiv {ARXIV_IDS[k]}  params={v:,}")
    print("\nnp version:", np.__version__)
