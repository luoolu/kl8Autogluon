#!/usr/bin/env python3
"""KL8 Timestral-209M predictor (E154 tracking stream).

Timestral (Mistral AI, 2026-10-15) is a zero-shot time-series foundation model
that ranked first on GIFT-Eval / TIME / fev-bench at release. E154 replayed it
on the last 150 KL8 draws (context strictly before each draw):

    Timestral_uni  top-10 2.507 (null 2.5)  top-20 4.83 (null 5.0)  BH q .88
    Timestral_mv   top-10 2.467             top-20 5.00             BH q .88

Both fail the pre-registered test; Brier skill is negative (worse than 0.25 for
every number). They are produced daily as a **tracking stream only**, because
they pass the quality checks the other E154 arms failed: scores sum to ~20 and
the univariate top 20 does not echo the previous draw (5.09 vs 5.0). The
multivariate variant mildly avoids it (4.32, z -4.9), the same model prior seen
in TimesFM3-mv (E153); real consecutive draws overlap 4.99, so treat it as a
bias, not a signal.

Score = mean of the 21 sorted quantiles clipped to [0, 1]. Never the median: the
median of a Bernoulli(0.25) forecast is ~0 (E151/E152 trap).

Outputs (``Forecasted/kl8/<date>/``): ``timestral_predictions.csv`` (model +
num_1..num_20, read by generate_all_methods_summary) and ``timestral_scores.csv``.

Weights ``mistralai/Timestral-209M``: Modified MIT licence; code Apache-2.0.
Install: ``pip install --no-deps git+https://github.com/mistralai/timestral``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from Tools.neural_forecast_predictor import (  # noqa: E402
    filter_persistence_echo_models,
    last_draw_numbers,
)
from Tools.sparse_stat_predictor import (  # noqa: E402
    load_kl8_binary_matrix_with_issues,
    top_k_from_scores,
)

PRED_BASE = PROJECT_ROOT / "Forecasted" / "kl8"
HF_REPO = "mistralai/Timestral-209M"
CONTEXT_LEN = 1536  # same as the E154 replay
NUMBER_UNIVERSE = 80
TOP_K_OUT = 20
MIN_DRAWS = 200
SCORE_SUM_RANGE = (10.0, 30.0)  # a calibrated forecast sums to ~20
MODEL_LABELS = ("Timestral_uni", "Timestral_mv")


def quantile_mean_scores(quantiles: torch.Tensor) -> np.ndarray:
    """``(..., Q)`` quantiles -> mean of the sorted, [0,1]-clipped quantiles."""
    q = quantiles.float().clamp(0.0, 1.0).sort(dim=-1).values
    return q.mean(dim=-1).reshape(-1).cpu().numpy()


def build_context(hist: np.ndarray, *, multivariate: bool) -> np.ndarray:
    """Last ``CONTEXT_LEN`` rows of the cutoff-filtered ``(T, 80)`` history.

    Univariate: ``(80, 1, L)`` — 80 independent series. Multivariate: ``(1, 80, L)``
    — one series whose 80 variates are forecast jointly.
    """
    recent = np.asarray(hist[-CONTEXT_LEN:], dtype=np.float32).T  # (80, L)
    shaped = recent[None] if multivariate else recent[:, None, :]
    return np.ascontiguousarray(shaped)


def drop_uncalibrated(
    scores_by_model: dict[str, dict[int, float]],
) -> dict[str, dict[int, float]]:
    lo, hi = SCORE_SUM_RANGE
    kept = {}
    for label, scores in scores_by_model.items():
        total = float(sum(scores.values()))
        if lo <= total <= hi:
            kept[label] = scores
        else:
            print(
                f"  [ERROR] {label}: scores sum to {total:.2f} (expected ~20) — dropped"
            )
    return kept


def forecast_scores(binary: np.ndarray, device: str) -> dict[str, dict[int, float]]:
    from timestral import TimestralForecaster

    forecaster = TimestralForecaster.from_pretrained(HF_REPO, device=device)
    forecaster.model.eval()
    out = {}
    with torch.no_grad():
        for label, mv in (("Timestral_uni", False), ("Timestral_mv", True)):
            ctx = torch.from_numpy(build_context(binary, multivariate=mv))
            q = forecaster.forecast(ctx, prediction_length=1).quantiles  # (B, V, 1, Q)
            q = q[0, :, 0, :] if mv else q[:, 0, 0, :]
            s = quantile_mean_scores(q)
            out[label] = {n: float(s[n - 1]) for n in range(1, NUMBER_UNIVERSE + 1)}
    return out


def write_predictions_csv(
    out_dir: Path, scores_by_model: dict[str, dict[int, float]]
) -> Path:
    rows = []
    for label, scores in scores_by_model.items():
        top = sorted(top_k_from_scores(scores, k=TOP_K_OUT))
        rows.append(
            {"model": label, **{f"num_{i}": n for i, n in enumerate(top, start=1)}}
        )
    cols = ["model"] + [f"num_{i}" for i in range(1, TOP_K_OUT + 1)]
    path = out_dir / "timestral_predictions.csv"
    pd.DataFrame(rows, columns=cols).to_csv(path, index=False)
    return path


def write_scores_csv(
    out_dir: Path, scores_by_model: dict[str, dict[int, float]]
) -> Path:
    cols = [f"num_{n:03d}" for n in range(1, NUMBER_UNIVERSE + 1)]
    rows = [
        {"model": label, **{f"num_{n:03d}": float(s.get(n, 0.0)) for n in range(1, 81)}}
        for label, s in scores_by_model.items()
    ]
    path = out_dir / "timestral_scores.csv"
    pd.DataFrame(rows, columns=["model"] + cols).to_csv(
        path, index=False, float_format="%.6f"
    )
    return path


def run_predictions(
    target_date: str, cutoff_date: str | None = None, device: str | None = None
):
    print("=" * 60)
    print("  KL8 Timestral-209M Predictor (E154, tracking stream — NEGATIVE)")
    print("=" * 60)
    binary, dates, issues = load_kl8_binary_matrix_with_issues(
        cutoff_date=cutoff_date or target_date
    )
    if binary.shape[0] < MIN_DRAWS:
        print(f"  [ERROR] Only {binary.shape[0]} draws — need ≥{MIN_DRAWS}.")
        return None
    print(
        f"  Issues used: {issues[0]} ~ {issues[-1]} | next={issues[-1] + 1} | cutoff < {cutoff_date or target_date}"
    )
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    try:
        scores = forecast_scores(binary, dev)
    except Exception as exc:  # noqa: BLE001 — a missing package/weights must not stop the daily run
        print(f"  [ERROR] Timestral failed: {type(exc).__name__}: {exc}")
        return None
    scores = drop_uncalibrated(scores)
    scores, echoes = filter_persistence_echo_models(scores, last_draw_numbers(binary))
    if echoes:
        print(f"  [WARN] Persistence echo skipped: {', '.join(echoes)}")
    if not scores:
        print("  [ERROR] No usable Timestral output.")
        return None
    out_dir = PRED_BASE / target_date
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"  Saved: {write_predictions_csv(out_dir, scores)}")
    print(f"  Saved: {write_scores_csv(out_dir, scores)}")
    for label, s in scores.items():
        print(
            f"    {label:14s} sum={sum(s.values()):.2f} top10={sorted(top_k_from_scores(s, k=10))}"
        )
    return scores


def main() -> int:
    parser = argparse.ArgumentParser(description="KL8 Timestral-209M predictor (E154)")
    parser.add_argument("--date", required=True)
    parser.add_argument("--cutoff", default=None)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    return 0 if run_predictions(args.date, args.cutoff, args.device) else 1


if __name__ == "__main__":
    raise SystemExit(main())
