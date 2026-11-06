#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
KL8 TimesFM 3.0 Predictor (E142)
=================================

Runs Google Research's **TimesFM 3.0** time-series foundation model on the 80
per-number binary 0/1 occurrence series, in four configurations, and emits the
``foundation_predictions.csv`` / ``foundation_scores.csv`` stream that the daily
pipeline already knows how to ingest.

Why TimesFM 3.0 specifically
----------------------------
E112 already tested TimesFM **2.5** (plus TiRex and Moirai-MoE) and found all of
them at or below the 0.25 i.i.d. floor.  TimesFM 3.0 (released 2026-08-28) is not
a size bump — it adds two things this project has never been able to test:

  * **Native multivariate forecasting** — all 80 number-series can be decoded
    *jointly* in one pass, so the model can in principle see the "exactly 20 of
    80" sampling constraint that every univariate framing is blind to.
  * **Fine-tuning** — LoRA adaptation of the pretrained weights on KL8's own
    history, rather than pure zero-shot transfer.

Four rows are produced per day so the fine-tuning and the multivariate axis can
each be read against their own control:

  ============================  =================================================
  ``TimesFM3_zeroshot``         univariate, pretrained weights
  ``TimesFM3_ft``               univariate, LoRA fine-tuned on KL8
  ``TimesFM3_mv_zeroshot``      multivariate (80 variates jointly), pretrained
  ``TimesFM3_mv_ft``            multivariate decode with the LoRA adapter, which is
                                trained on single series only (v=1); it never sees
                                the joint 80-variate input (E152)
  ============================  =================================================

Honest framing
--------------
E112 / E115 / E135-E136 / E141 have now confirmed **29 times** that KL8 per-number
draws are indistinguishable from i.i.d. Bernoulli(0.25).  The prior expectation
here is therefore "lands at 0.25", and the pre-registered walk-forward verdict
lives in ``experiments/e142_timesfm3/``.  Until that verdict clears the bar
(bootstrap 95% CI *lower bound* > 0.25) this is a **tracked signal stream only** —
exactly the status E91's NeuralForecast preview has — and it is not wired into
SOTA pool selection.  The per-model **score-variance** printed in the markdown is
the E112 degeneracy diagnostic: variance ≈ 0 means the model assigns essentially
the same probability to all 80 numbers and its top-20 is pure noise.

Framing note (E103): the target is the **per-number occupancy** (80 binary
series), never the 20 sorted order statistics — regressing on the latter collapses
to an equally-spaced ladder under a signal-free process.

Outputs (per target date, written to ``Forecasted/kl8/<date>/``):
    - ``foundation_predictions.csv``  — top-20 per model (``model`` + num_1..num_20)
    - ``foundation_scores.csv``       — per-number score (``model`` + num_001..num_080)
    - ``FOUNDATION_PREDICTIONS.md``   — diagnostic incl. score-variance

Usage::

    python Tools/timesfm3_predictor.py --date 2026-09-02 --cutoff 2026-09-02
    python Tools/timesfm3_predictor.py --date 2026-09-02 --refresh-adapter

Model weights: ``google/timesfm-3.0-pytorch`` are distributed under
``timesfm-non-commercial-license-v1.0`` (non-commercial, non-production use only).
The TimesFM source code itself is Apache-2.0.
"""

from __future__ import annotations

import argparse
import sys
import time
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from Tools.neural_forecast_predictor import (  # reuse vetted degeneracy guard
    filter_persistence_echo_models,
    last_draw_numbers,
)
from Tools.sparse_stat_predictor import (  # reuse vetted loaders / tie-break
    load_kl8_binary_matrix_with_issues,
    top_k_from_scores,
)

PRED_BASE = PROJECT_ROOT / "Forecasted" / "kl8"
# LoRA adapters are large-ish (~8 MB each) and fully regenerable — gitignored.
ADAPTER_ROOT = PROJECT_ROOT / "timesfm3_models"

NUMBER_UNIVERSE = 80
TOP_K_OUT = 20
MIN_DRAWS = 200

HF_REPO = "google/timesfm-3.0-pytorch"
DEFAULT_CONTEXT_LEN = 1024
DEFAULT_ADAPTER_MAX_AGE = 30  # draws; beyond this the adapter is retrained
INFER_CHUNK = 40  # univariate series per decode call (VRAM guard)

SEED = 20260902  # deterministic run (E58 convention)

MODEL_LABELS: tuple[str, ...] = (
    "TimesFM3_zeroshot",
    "TimesFM3_ft",
    "TimesFM3_mv_zeroshot",
    "TimesFM3_mv_ft",
)

# LoRA hyper-parameters. r=4 on ``all-linear`` is ~0.62% trainable params
# (2.08M / 332.8M measured), which follows the upstream fine-tuning example.
LORA_R = 4
LORA_ALPHA = 8
LORA_DROPOUT = 0.05
DEFAULT_N_SAMPLES = 2048
DEFAULT_EPOCHS = 2
DEFAULT_BATCH_SIZE = 16
DEFAULT_LR = 1e-4


# ---------------------------------------------------------------------------
# Pure helpers (no torch / no model — unit-tested without a GPU)
# ---------------------------------------------------------------------------
def build_context_matrix(binary: np.ndarray, context_len: int) -> np.ndarray:
    """``(80, L)`` float32 context: row ``n-1`` is number ``n``'s 0/1 history.

    ``binary`` is the cutoff-filtered ``(T, 80)`` matrix from
    :func:`load_kl8_binary_matrix_with_issues`, so the draw being predicted is
    already absent — the no-leakage contract is enforced at load time, not here.
    Takes the most recent ``context_len`` draws (all of them if history is shorter).
    """
    recent = np.asarray(binary[-context_len:], dtype=np.float32)
    return np.ascontiguousarray(recent.T)


def sample_training_windows(
    binary: np.ndarray,
    *,
    n_samples: int,
    context_len: int,
    horizon: int = 1,
    seed: int = SEED,
) -> list[tuple[int, int]]:
    """Random ``(series_idx, start)`` fine-tuning windows, all inside ``binary``.

    Following Chronos-2 / the upstream TimesFM fine-tuning example, each training
    example is a random ``(context, horizon)`` slice rather than one fixed window
    per series — far more data-efficient given only ~2k draws.

    Every returned window satisfies ``start + context_len + horizon <= T``, so the
    supervision target always lies inside the (already cutoff-filtered) history.
    Deterministic for a given ``seed``.
    """
    T = int(binary.shape[0])
    n_series = int(binary.shape[1])
    max_start = T - context_len - horizon
    if max_start < 0 or n_samples <= 0:
        return []
    rng = np.random.default_rng(seed)
    series = rng.integers(0, n_series, size=n_samples)
    starts = rng.integers(0, max_start + 1, size=n_samples)
    return [(int(s), int(st)) for s, st in zip(series, starts)]


def materialize_window(
    binary: np.ndarray,
    series_idx: int,
    start: int,
    context_len: int,
    horizon: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Turn one sampled window into ``(context, target)`` float32 arrays.

    The target is the draw(s) *immediately after* the context — never inside it.
    No external normalisation: TimesFM applies its own RevIN internally and the
    upstream docs explicitly require raw values.
    """
    end = start + context_len
    ctx = binary[start:end, series_idx].astype(np.float32)
    target = binary[end : end + horizon, series_idx].astype(np.float32)
    return ctx, target


def pinball_loss(
    logits: "torch.Tensor", target: "torch.Tensor", quantiles
) -> "torch.Tensor":
    """Mean pinball (quantile) loss — TimesFM's own training objective.

    ``logits`` is ``(..., Q)`` (one value per predicted quantile) and ``target``
    is ``(...)``; the target is broadcast across the quantile axis.
    """
    q = torch.as_tensor(quantiles, dtype=logits.dtype, device=logits.device)
    diff = target.unsqueeze(-1) - logits
    return torch.maximum(q * diff, (q - 1.0) * diff).mean()


def grad_decode_fn(model_cls):
    """Return a **gradient-enabled** ``decode`` for a TimesFM3 model class.

    ``TimesFM3Torch`` ships as inference-only: ``decode`` carries an
    ``@torch.no_grad()`` decorator, which would silently zero every gradient and
    make "fine-tuning" a no-op that still reports success. ``torch.no_grad()``
    uses ``functools.wraps``, so the undecorated function is reachable via
    ``__wrapped__``.

    If upstream ever changes that, we **raise** rather than degrade — E141's
    lesson: AutoGluon downgraded a training failure to a warning and two models
    silently vanished from production for weeks.
    """
    decode = getattr(model_cls, "decode", None)
    if decode is None:
        raise RuntimeError(
            f"{getattr(model_cls, '__name__', model_cls)} has no .decode — "
            "the TimesFM3 API changed; fine-tuning cannot proceed."
        )
    unwrapped = getattr(decode, "__wrapped__", None)
    if unwrapped is None:
        raise RuntimeError(
            f"{getattr(model_cls, '__name__', model_cls)}.decode has no "
            "__wrapped__ attribute — cannot obtain a gradient-enabled decode "
            "path. Refusing to run a fine-tune that would silently be a no-op."
        )
    return unwrapped


# E152: a Bernoulli(0.25) forecast has median 0, so the q0.5 head carries no
# ranking signal (production scores averaged 0.002-0.009 instead of ~0.25).
# Score by the mean of the sorted quantile heads, clipped to [0, 1]; a model
# whose 80 scores sum below MIN_SCORE_SUM (expected ~20) is not a probability
# forecast and is dropped loudly.
MIN_SCORE_SUM = 5.0


def quantile_mean_scores(logits: "torch.Tensor") -> list[float]:
    """Mean of the sorted, [0,1]-clipped quantile heads of a horizon-1 forecast.

    ``logits`` is ``(..., 1, Q)``; returns one score per leading element.
    """
    q = logits[..., 0, :].float().clamp(0.0, 1.0)
    q, _ = q.sort(dim=-1)
    return q.mean(dim=-1).reshape(-1).cpu().tolist()


def score_mass_ok(scores: dict[int, float], minimum: float = MIN_SCORE_SUM) -> bool:
    return float(sum(scores.values())) >= minimum


def score_variance(scores: dict[int, float]) -> float:
    """Variance of a model's 80 number-scores — E112's degeneracy diagnostic.

    Near-zero variance means the model gives every number essentially the same
    probability, so its top-20 is decided by tie-break noise, not by signal.
    """
    vals = np.asarray(
        [float(scores.get(n, 0.0)) for n in range(1, NUMBER_UNIVERSE + 1)],
        dtype=np.float64,
    )
    return float(vals.var())


def find_reusable_adapter(
    adapter_root: Path, *, current_issue: int, max_age: int
) -> Path | None:
    """Newest cached LoRA adapter that is both fresh enough and leakage-free.

    Adapters are stored as ``lora_<training cutoff issue>``. A cached adapter is
    reusable only when it was trained on data **at or before** the current
    cutoff — reusing an older adapter is structurally leakage-free because it has
    only ever seen earlier draws — and when it is no more than ``max_age`` behind.

    Age is measured in raw issue-number difference. Issue numbers jump at year
    boundaries (E140), so the first run of a new year sees an inflated age and
    retrains once; that errs toward retraining, which is the safe direction.
    """
    if not adapter_root.is_dir():
        return None
    best: tuple[int, Path] | None = None
    for child in adapter_root.iterdir():
        if not child.is_dir() or not child.name.startswith("lora_"):
            continue
        try:
            issue = int(child.name.split("_", 1)[1])
        except (IndexError, ValueError):
            continue
        if issue > current_issue:
            continue  # trained on the future — never reuse
        if current_issue - issue > max_age:
            continue  # stale
        if best is None or issue > best[0]:
            best = (issue, child)
    return best[1] if best else None


# ---------------------------------------------------------------------------
# Output writers (mirror sparse_stat_predictor / neural_forecast_predictor)
# ---------------------------------------------------------------------------
def write_foundation_predictions_csv(
    out_dir: Path, scores_by_model: dict[str, dict[int, float]]
) -> Path:
    """``model`` + exactly ``num_1..num_20``.

    ``generate_all_methods_summary._numbers_from_row`` treats **every** ``num_*``
    column as pool membership, so an extra one would corrupt the recorded size.
    """
    rows = []
    for label, scores in scores_by_model.items():
        top = sorted(top_k_from_scores(scores, k=TOP_K_OUT))
        row: dict = {"model": label}
        for i, n in enumerate(top, start=1):
            row[f"num_{i}"] = n
        rows.append(row)
    cols = ["model"] + [f"num_{i}" for i in range(1, TOP_K_OUT + 1)]
    df = pd.DataFrame(rows, columns=cols)
    csv_path = out_dir / "foundation_predictions.csv"
    df.to_csv(csv_path, index=False)
    return csv_path


def write_foundation_scores_csv(
    out_dir: Path, scores_by_model: dict[str, dict[int, float]]
) -> Path:
    """Wide CSV: rows = model, cols = ``num_001..num_080`` with the raw score."""
    cols = [f"num_{n:03d}" for n in range(1, NUMBER_UNIVERSE + 1)]
    rows = []
    for label, scores in scores_by_model.items():
        row: dict = {"model": label}
        for n in range(1, NUMBER_UNIVERSE + 1):
            row[f"num_{n:03d}"] = float(scores.get(n, 0.0))
        rows.append(row)
    df = pd.DataFrame(rows, columns=["model"] + cols)
    csv_path = out_dir / "foundation_scores.csv"
    df.to_csv(csv_path, index=False, float_format="%.6f")
    return csv_path


def write_foundation_markdown(
    out_dir: Path,
    target_date: str,
    scores_by_model: dict[str, dict[int, float]],
    n_draws_used: int,
    adapter_info: str = "",
    skipped_echo_models=None,
) -> Path:
    lines: list[str] = [
        f"# KL8 TimesFM 3.0 Predictions — {target_date}\n",
        f"Model: `{HF_REPO}` (330.7M params) — zero-shot + LoRA fine-tuned, "
        "univariate + native multivariate\n",
        f"Training rows used: {n_draws_used} draws\n",
        "Framing: 80 per-number 0/1 occupancy series (E103), issue axis (E95)\n",
    ]
    if adapter_info:
        lines.append(f"LoRA adapter: {adapter_info}\n")
    lines.append("\n")
    if skipped_echo_models:
        lines.extend(
            [
                "> **Persistence echo guard**: skipped model(s) whose top-20 exactly "
                "copied the latest known draw: "
                + ", ".join(f"`{m}`" for m in skipped_echo_models)
                + ".\n",
                "",
            ]
        )

    lines.append("## Top-20 by model\n")
    header_cells = ["Model"] + [f"#{i}" for i in range(1, TOP_K_OUT + 1)]
    lines.append("| " + " | ".join(header_cells) + " |")
    lines.append("|" + "-----|" * len(header_cells))
    for label, scores in scores_by_model.items():
        top = sorted(top_k_from_scores(scores, k=TOP_K_OUT))
        cells = [f"**{label}**"] + [f"{n:02d}" for n in top]
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")

    # E112 degeneracy diagnostic — always reported, never buried.
    lines.append("\n## Score dispersion (degeneracy check)\n")
    lines.append(
        "Near-zero **score-variance** means the model assigns essentially the same "
        "probability to all 80 numbers, so its top-20 is decided by tie-break "
        "order rather than signal (E112). Read every row below before trusting a pool.\n"
    )
    lines.append("| Model | score-variance | verdict |")
    lines.append("|-------|----------------|---------|")
    for label, scores in scores_by_model.items():
        var = score_variance(scores)
        if not score_mass_ok(scores):
            verdict = "⚠️ not a probability (score sum < 5)"
        elif var < 1e-12:
            verdict = "⚠️ degenerate (flat scores)"
        else:
            verdict = "non-degenerate"
        lines.append(f"| `{label}` | {var:.2e} | {verdict} |")
    lines.append("")

    counts: Counter = Counter()
    for scores in scores_by_model.values():
        counts.update(top_k_from_scores(scores, k=TOP_K_OUT))
    n_models = len(scores_by_model) or 1
    lines.append("\n## Cross-model consensus\n")
    thresholds: list[int] = []
    for thresh in (n_models, max(1, n_models - 1), max(1, n_models // 2)):
        if thresh not in thresholds:
            thresholds.append(thresh)
    for thresh in thresholds:
        consensus = sorted(n for n, c in counts.items() if c >= thresh)
        if consensus:
            lines.append(
                f"- **≥{thresh}/{n_models} models**: ({len(consensus)} numbers) "
                f"{', '.join(f'{n:02d}' for n in consensus)}"
            )
    lines.append("")
    lines.append(
        "\n> **Tracked signal stream — not wired into SOTA pool selection.** "
        "E112/E115/E135-E136/E141 have confirmed 29 times that KL8 per-number draws "
        "are indistinguishable from i.i.d. Bernoulli(0.25); a bigger or newer "
        "foundation model cannot extract signal that is not in a fair draw. "
        "Promotion requires the pre-registered E142 verdict "
        "(`experiments/e142_timesfm3/`) to clear a bootstrap 95% CI lower bound "
        "above 0.25 — nothing less.\n"
    )
    md_path = out_dir / "FOUNDATION_PREDICTIONS.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return md_path


# ---------------------------------------------------------------------------
# Model loading / inference / fine-tuning (lazy heavy imports)
# ---------------------------------------------------------------------------
def _resolve_device(device: str | None) -> str:
    if device:
        return device
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_forecaster(device: str | None = None, per_core_batch_size: int = 32):
    """Load pretrained TimesFM 3.0. Heavy import kept lazy for unit tests."""
    from timesfm3 import ModelConfig, TimesFM3Forecaster

    cfg = ModelConfig(
        checkpoint_path=HF_REPO,
        per_core_batch_size=per_core_batch_size,
        device=_resolve_device(device),
    )
    return TimesFM3Forecaster(cfg)


def forecast_scores(
    module,
    decode,
    context: np.ndarray,
    *,
    multivariate: bool,
    device: str,
    chunk: int = INFER_CHUNK,
) -> dict[int, float]:
    """Score all 80 numbers for the next draw.

    ``multivariate=False`` decodes the 80 series independently (batch axis);
    ``multivariate=True`` decodes them **jointly** as 80 variates of one series,
    which is TimesFM 3.0's native multivariate path.  Both score by the mean
    of the sorted horizon-1 quantile heads (E152; the median is ~0 here), so
    the two rows differ only in framing.
    """
    ctx = torch.from_numpy(np.ascontiguousarray(context)).to(device)
    module.eval()
    values: list[float] = []
    with torch.no_grad():
        if multivariate:
            logits = decode(module, target=ctx.unsqueeze(0), horizon=1)  # (1,80,1,Q)
            values = quantile_mean_scores(logits)
        else:
            for lo in range(0, ctx.shape[0], chunk):
                part = ctx[lo : lo + chunk].unsqueeze(1)  # (B,1,L)
                logits = decode(module, target=part, horizon=1)  # (B,1,1,Q)
                values.extend(quantile_mean_scores(logits))
    if len(values) != NUMBER_UNIVERSE:
        raise RuntimeError(
            f"expected {NUMBER_UNIVERSE} scores, got {len(values)} "
            f"(multivariate={multivariate})"
        )
    return {
        n: (float(v) if np.isfinite(v) else 0.0)
        for n, v in zip(range(1, NUMBER_UNIVERSE + 1), values)
    }


def finetune_lora(
    module,
    decode,
    binary: np.ndarray,
    *,
    context_len: int,
    n_samples: int = DEFAULT_N_SAMPLES,
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    lr: float = DEFAULT_LR,
    device: str = "cuda",
    seed: int = SEED,
):
    """LoRA fine-tune TimesFM 3.0 on KL8's own 0/1 history. Returns the peft model.

    ``module`` is mutated in place by ``get_peft_model`` (adapters are injected),
    so all zero-shot scoring must happen **before** this call.
    """
    from peft import LoraConfig, get_peft_model

    torch.manual_seed(seed)
    lora_model = get_peft_model(
        module,
        LoraConfig(
            r=LORA_R,
            lora_alpha=LORA_ALPHA,
            lora_dropout=LORA_DROPOUT,
            target_modules="all-linear",
            bias="none",
        ),
    )
    base = lora_model.base_model.model
    trainable = [p for p in lora_model.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in trainable)
    n_total = sum(p.numel() for p in lora_model.parameters())
    print(
        f"  LoRA trainable: {n_train / 1e6:.2f}M / {n_total / 1e6:.1f}M "
        f"({100 * n_train / max(n_total, 1):.2f}%)"
    )

    windows = sample_training_windows(
        binary, n_samples=n_samples, context_len=context_len, seed=seed
    )
    if not windows:
        raise RuntimeError(
            f"no training windows: history {binary.shape[0]} draws is shorter "
            f"than context_len={context_len} + horizon"
        )

    optimizer = torch.optim.AdamW(trainable, lr=lr)
    rng = np.random.default_rng(seed)
    quantiles = list(base.quantiles)
    lora_model.train()
    t0 = time.time()
    for epoch in range(epochs):
        order = rng.permutation(len(windows))
        total, n_batches = 0.0, 0
        for lo in range(0, len(order), batch_size):
            idx = order[lo : lo + batch_size]
            ctxs, targets = [], []
            for j in idx:
                series_idx, start = windows[j]
                ctx, tgt = materialize_window(
                    binary, series_idx, start, context_len, horizon=1
                )
                ctxs.append(ctx)
                targets.append(tgt)
            target_t = torch.from_numpy(np.stack(ctxs)).unsqueeze(1).to(device)
            y = torch.from_numpy(np.stack(targets)).unsqueeze(1).to(device)
            logits = decode(base, target=target_t, horizon=1)  # (B,1,1,Q)
            loss = pinball_loss(logits, y, quantiles)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)  # E58 gradient clipping
            optimizer.step()
            total += float(loss.detach())
            n_batches += 1
        print(
            f"  epoch {epoch + 1}/{epochs}  pinball={total / max(n_batches, 1):.6f}  "
            f"({time.time() - t0:.0f}s)",
            flush=True,
        )
    lora_model.eval()
    return lora_model


def load_adapter(module, adapter_dir: Path):
    """Attach a cached LoRA adapter to ``module`` (mutates it in place)."""
    from peft import PeftModel

    lora_model = PeftModel.from_pretrained(module, str(adapter_dir))
    lora_model.eval()
    return lora_model


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def run_predictions(
    target_date: str | None = None,
    cutoff_date: str | None = None,
    *,
    context_len: int = DEFAULT_CONTEXT_LEN,
    n_samples: int = DEFAULT_N_SAMPLES,
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    lr: float = DEFAULT_LR,
    refresh_adapter: bool = False,
    adapter_max_age: int = DEFAULT_ADAPTER_MAX_AGE,
    device: str | None = None,
) -> dict[str, dict[int, float]] | None:
    print("=" * 60)
    print("  KL8 TimesFM 3.0 Predictor (E142)")
    print("=" * 60)
    if cutoff_date is None and target_date is not None:
        cutoff_date = target_date
    binary, dates, issues = load_kl8_binary_matrix_with_issues(cutoff_date=cutoff_date)
    if binary.shape[0] < MIN_DRAWS:
        print(f"  [ERROR] Only {binary.shape[0]} draws — need ≥{MIN_DRAWS}.")
        return None
    print(f"  Draws used: {len(dates)} ({dates[0]} ~ {dates[-1]})")
    print(f"  Issues used: {issues[0]} ~ {issues[-1]} | next={issues[-1] + 1}")
    if cutoff_date:
        print(f"  Cutoff: < {cutoff_date} (no leakage)")

    if target_date is None:
        pred_dirs = sorted(
            d.name
            for d in PRED_BASE.iterdir()
            if d.is_dir()
            and d.name.startswith("2")
            and (d / "predictions.csv").exists()
        )
        target_date = pred_dirs[-1] if pred_dirs else dates[-1]

    dev = _resolve_device(device)
    ctx_used = min(context_len, binary.shape[0])
    print(f"  Target: {target_date} | device={dev} | context={ctx_used}")

    try:
        print(f"\n  Loading {HF_REPO} ...", flush=True)
        t0 = time.time()
        forecaster = load_forecaster(device=dev)
        module = forecaster.model
        decode = grad_decode_fn(type(module))
        print(f"  Loaded in {time.time() - t0:.0f}s", flush=True)
    except Exception as exc:
        print(f"  [ERROR] Could not load TimesFM 3.0: {exc}")
        return None

    context = build_context_matrix(binary, ctx_used)
    scores_by_model: dict[str, dict[int, float]] = {}

    # Zero-shot MUST run first: get_peft_model mutates `module` in place.
    print("\n  Zero-shot inference (univariate + multivariate) ...", flush=True)
    scores_by_model["TimesFM3_zeroshot"] = forecast_scores(
        module, decode, context, multivariate=False, device=dev
    )
    scores_by_model["TimesFM3_mv_zeroshot"] = forecast_scores(
        module, decode, context, multivariate=True, device=dev
    )

    # LoRA: reuse a cached adapter when one is fresh enough and leakage-free.
    current_issue = int(issues[-1])
    adapter_dir = (
        None
        if refresh_adapter
        else find_reusable_adapter(
            ADAPTER_ROOT, current_issue=current_issue, max_age=adapter_max_age
        )
    )
    try:
        if adapter_dir is not None:
            print(f"\n  Reusing cached LoRA adapter: {adapter_dir.name}", flush=True)
            lora_model = load_adapter(module, adapter_dir)
            adapter_info = f"reused `{adapter_dir.name}` (trained ≤ current cutoff)"
        else:
            print(
                f"\n  Fine-tuning LoRA on {binary.shape[0]} draws "
                f"({n_samples} windows × {epochs} epochs) ...",
                flush=True,
            )
            lora_model = finetune_lora(
                module,
                decode,
                binary,
                context_len=ctx_used,
                n_samples=n_samples,
                epochs=epochs,
                batch_size=batch_size,
                lr=lr,
                device=dev,
                seed=SEED,
            )
            adapter_dir = ADAPTER_ROOT / f"lora_{current_issue}"
            adapter_dir.mkdir(parents=True, exist_ok=True)
            lora_model.save_pretrained(str(adapter_dir))
            print(f"  Saved adapter: {adapter_dir}")
            adapter_info = f"trained `{adapter_dir.name}` on {binary.shape[0]} draws"
        base = lora_model.base_model.model
        print("\n  Fine-tuned inference (univariate + multivariate) ...", flush=True)
        scores_by_model["TimesFM3_ft"] = forecast_scores(
            base, decode, context, multivariate=False, device=dev
        )
        scores_by_model["TimesFM3_mv_ft"] = forecast_scores(
            base, decode, context, multivariate=True, device=dev
        )
    except Exception as exc:
        # Never silently pass a zero-shot pool off as fine-tuned (E141): the
        # fine-tuned rows are simply absent, and that is stated loudly.
        print(f"  [ERROR] LoRA stage failed — fine-tuned rows OMITTED: {exc}")
        adapter_info = f"FAILED ({exc})"

    for label in [k for k, v in scores_by_model.items() if not score_mass_ok(v)]:
        total = sum(scores_by_model.pop(label).values())
        print(
            f"  [ERROR] {label} dropped: 80 scores sum to {total:.3f} "
            f"(< {MIN_SCORE_SUM}, expected ~20) — not a probability forecast"
        )

    scores_by_model, echo_models = filter_persistence_echo_models(
        scores_by_model, last_draw_numbers(binary)
    )
    if echo_models:
        print(f"  [WARN] Persistence echo skipped: {', '.join(echo_models)}")
    if not scores_by_model:
        print("  [ERROR] No usable model outputs.")
        return None

    # Keep a stable row order regardless of which stages succeeded.
    ordered = {k: scores_by_model[k] for k in MODEL_LABELS if k in scores_by_model}

    out_dir = PRED_BASE / target_date
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_csv = write_foundation_predictions_csv(out_dir, ordered)
    score_csv = write_foundation_scores_csv(out_dir, ordered)
    md = write_foundation_markdown(
        out_dir,
        target_date,
        ordered,
        len(dates),
        adapter_info=adapter_info,
        skipped_echo_models=echo_models,
    )
    print(f"\n  Saved: {pred_csv}")
    print(f"  Saved: {score_csv}")
    print(f"  Saved: {md}")
    print("\n  Per-model top-10 + score-variance:")
    for label, scores in ordered.items():
        top10 = sorted(top_k_from_scores(scores, k=10))
        print(f"    {label:22s} var={score_variance(scores):.2e}  {top10}")
    return ordered


def main() -> int:
    parser = argparse.ArgumentParser(description="KL8 TimesFM 3.0 predictor (E142)")
    parser.add_argument("--date", type=str, default=None)
    parser.add_argument("--cutoff", type=str, default=None)
    parser.add_argument("--context-len", type=int, default=DEFAULT_CONTEXT_LEN)
    parser.add_argument("--n-samples", type=int, default=DEFAULT_N_SAMPLES)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=DEFAULT_LR)
    parser.add_argument(
        "--refresh-adapter",
        action="store_true",
        help="Retrain the LoRA adapter even if a fresh cached one exists.",
    )
    parser.add_argument(
        "--adapter-age",
        type=int,
        default=DEFAULT_ADAPTER_MAX_AGE,
        help="Max age (in draws) of a reusable cached adapter (default 30).",
    )
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()
    out = run_predictions(
        target_date=args.date,
        cutoff_date=args.cutoff,
        context_len=args.context_len,
        n_samples=args.n_samples,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        refresh_adapter=args.refresh_adapter,
        adapter_max_age=args.adapter_age,
        device=args.device,
    )
    return 0 if out else 1


if __name__ == "__main__":
    sys.exit(main())
