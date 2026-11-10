#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
KL8 NeuralForecast Predictor (E91 — preview track)
====================================================

Trains a small ensemble of NeuralForecast deep models on the 80 per-number
binary 0/1 occurrence series, emitting one top-20 ranking per model.

Why this exists (and how it differs from E90 sparse stats):

    E89 / E90 established that classical Croston-family models degenerate
    on KL8's near-i.i.d. Bernoulli(0.25), and that **expanding the signal
    space** is the only path past the size=20 ceiling.  NeuralForecast
    offers genuinely new model families that current LSTM/xLSTM grids do
    not approximate:

      * **DeepAR** — autoregressive probabilistic with a Bernoulli
        likelihood, well-suited to binary 0/1 horizons.
      * **PatchTST** — transformer with patch-token attention.

    Both operate on the 80-binary framing (one series per number),
    NOT on the 20-target framing the existing BiLSTM uses, so they may
    surface a complementary or anti-correlated signal.  Whether they add
    *predictive* value beyond E88 — given KL8 binary is close to i.i.d.
    Bernoulli — is an open empirical question.  This preview ships the
    daily signal stream so that 30+ days of history can be evaluated.

Outputs (per target date, written to ``Forecasted/kl8/<date>/``):
    - ``nf_predictions.csv``  — top-20 per model in LSTM csv schema.
    - ``nf_scores.csv``       — per-number predicted probability.
    - ``NF_PREDICTIONS.md``   — diagnostic.

Usage::

    python Tools/neural_forecast_predictor.py --date 2026-05-02 \
        --cutoff 2026-05-02 --max-steps 100

This is a **preview** — not yet wired into the density optimizer or SOTA
recommender.  Strategies on top of these signals will be added in a
follow-up after enough history has accumulated.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import warnings
from collections import Counter
from pathlib import Path
from typing import Sequence

warnings.filterwarnings("ignore")
os.environ.setdefault("PYTORCH_LIGHTNING_DISABLE_PRINT_LOGS", "1")
logging.getLogger("pytorch_lightning").setLevel(logging.ERROR)
logging.getLogger("lightning_fabric").setLevel(logging.ERROR)
logging.getLogger("neuralforecast").setLevel(logging.ERROR)

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from Tools.sparse_stat_predictor import (  # reuse vetted loaders / writers
    DATA_FILE,
    load_kl8_binary_matrix,
    top_k_from_scores,
)

PRED_BASE = PROJECT_ROOT / "Forecasted" / "kl8"

NUMBER_UNIVERSE = 80
TOP_K_OUT = 20


# E153: PatchTST at max_steps=100 had barely left its sigmoid init (mean
# probability 0.41 against 0.25). At 1000 steps it reaches 0.245 (about 13 s).
PATCHTST_MIN_STEPS = 1000
# A calibrated Bernoulli forecast over 80 numbers sums to about 20.
SCORE_SUM_RANGE = (10.0, 30.0)
# NF names the Bernoulli parameter column "-logits", but bernoulli_scale_decouple
# has already applied the sigmoid: the column holds the probability itself.
PROB_PARAM_SUFFIX = "-logits"


def _bernoulli_loss():
    """Bernoulli likelihood that also returns the exact predicted probability.

    E153: the alias column is the mean of ``num_samples`` (1000) Bernoulli
    draws. PatchTST's 80 probabilities differ by less than that Monte Carlo
    noise in the bulk, so ranking by the sampled mean (Spearman 0.39-0.89
    against the exact probability) chose the top 20 largely at random.
    """
    from neuralforecast.losses.pytorch import DistributionLoss

    return DistributionLoss(distribution="Bernoulli", level=[80], return_params=True)


def _build_neural_forecast_models(
    *, max_steps: int, hist_exog_list: list[str] | None = None
):
    """Construct an NF model list. Imported lazily so unit tests don't pay GPU/import cost.

    When ``hist_exog_list`` is provided, all three models receive the per-series
    historical exogenous covariate columns (E99 Track A — per-number features).
    """
    from neuralforecast.losses.pytorch import DistributionLoss
    from neuralforecast.models import DeepAR, PatchTST

    common = {
        "h": 1,
        "input_size": 20,
        "max_steps": max_steps,
        "scaler_type": "standard",
        "random_seed": 20260502,
        # NF defaults to devices=-1 (every GPU). With two GPUs that is 2-process
        # DDP, which failed each run from 2026-09-16 with ncclSystemError.
        "devices": 1,
    }
    # DeepAR does NOT support historical exogenous variables (NeuralForecast 3.1.x
    # raises in __init__). Only NHITS and PatchTST receive ``hist_exog_list``.
    exog_common: dict = {}
    if hist_exog_list:
        exog_common["hist_exog_list"] = list(hist_exog_list)
    return [
        DeepAR(
            **common,
            lstm_n_layers=2,
            lstm_hidden_size=64,
            trajectory_samples=200,
            loss=_bernoulli_loss(),
            valid_loss=DistributionLoss(distribution="Bernoulli", level=[80]),
            alias="DeepAR_Bernoulli",
        ),
        # E152: NHITS removed. Its forward pass starts from the last observed value
        # (`forecast = insample_y[:, -1:, None]  # Level with Naive1`), which on a
        # 0/1 series is added straight to the logit, so its top 20 is the last
        # draw under any loss, scaler or training length (measured 20/20). The
        # echo guard dropped it on 291 of 308 runs.
        # NeuralForecast 3.1.x: PatchTST/DeepAR raise on hist_exog_list even
        # though docstring suggests support. Only NHITS gets per-number covs.
        PatchTST(
            **{**common, "max_steps": max(max_steps, PATCHTST_MIN_STEPS)},
            patch_len=4,
            stride=2,
            hidden_size=32,
            n_heads=2,
            encoder_layers=2,
            # E152: was MAE (median ~0; scores averaged 0.115 and overlapped the
            # previous draw 11.3/20 vs 5.0 by chance).
            loss=_bernoulli_loss(),
            valid_loss=DistributionLoss(distribution="Bernoulli", level=[80]),
            alias="PatchTST_Bernoulli",
        ),
    ]


def _build_long_dataframe_with_exog(
    binary: np.ndarray,
    *,
    time_index: Sequence[int] | None = None,
    cum_freq_windows: tuple[int, ...] = (7, 30),
) -> tuple[pd.DataFrame, list[str]]:
    """Long-format Y_df + per-(unique_id, ds) historical exogenous features.

    Per-number causal features added as columns:
      * ``last_gap``        — draws since this number was last drawn (clipped to 30)
      * ``cum_freq_<w>``    — count of appearances in last ``w`` draws (excluding t)
      * ``lag1``            — was the number drawn at t-1? (0/1)

    Returns (df, exog_column_names). ``y`` is preserved in the standard NF
    Y_df schema; downstream code passes ``exog_column_names`` to
    ``hist_exog_list`` for NHITS / PatchTST / DeepAR.
    """
    T, N = binary.shape
    if time_index is None:
        ds = np.arange(1, T + 1, dtype=np.int64)
    else:
        if len(time_index) != T:
            raise ValueError(f"time_index length {len(time_index)} != binary rows {T}")
        ds = np.asarray(time_index, dtype=np.int64)

    parts: list[pd.DataFrame] = []
    exog_cols = ["last_gap", "lag1"] + [f"cum_freq_{w}" for w in cum_freq_windows]
    for n_idx in range(N):
        col = binary[:, n_idx].astype(int)
        # last_gap[t]: draws since this number last appeared *before* t
        last_gap = np.zeros(T, dtype=np.int64)
        last_seen = -1
        for t in range(T):
            last_gap[t] = (t - last_seen) if last_seen >= 0 else 30
            if col[t] == 1:
                last_seen = t
        last_gap = np.clip(last_gap, 0, 30)
        # lag1[t]: was n drawn at t-1?
        lag1 = np.zeros(T, dtype=np.int64)
        lag1[1:] = col[:-1]
        # cum_freq_w[t]: sum of col over [t-w, t-1]
        freq_cols: dict[str, np.ndarray] = {}
        for w in cum_freq_windows:
            cf = np.zeros(T, dtype=np.int64)
            for t in range(T):
                lo = max(0, t - w)
                cf[t] = int(col[lo:t].sum())
            freq_cols[f"cum_freq_{w}"] = cf
        cols = {
            "unique_id": f"num_{n_idx + 1:03d}",
            "ds": ds,
            "y": col.astype(float),
            "last_gap": last_gap.astype(float),
            "lag1": lag1.astype(float),
        }
        for k, v in freq_cols.items():
            cols[k] = v.astype(float)
        parts.append(pd.DataFrame(cols))
    return pd.concat(parts, ignore_index=True), exog_cols


def _build_long_dataframe(
    binary: np.ndarray,
    *,
    time_index: Sequence[int] | None = None,
) -> pd.DataFrame:
    """NeuralForecast Y_df schema: unique_id / ds / y."""
    T, N = binary.shape
    if time_index is None:
        ds = np.arange(1, T + 1, dtype=np.int64)
    else:
        if len(time_index) != T:
            raise ValueError(f"time_index length {len(time_index)} != binary rows {T}")
        ds = np.asarray(time_index, dtype=np.int64)
    parts: list[pd.DataFrame] = []
    for n_idx in range(N):
        parts.append(
            pd.DataFrame(
                {
                    "unique_id": f"num_{n_idx + 1:03d}",
                    "ds": ds,
                    "y": binary[:, n_idx].astype(float),
                }
            )
        )
    return pd.concat(parts, ignore_index=True)


def load_kl8_binary_matrix_with_issues(
    *,
    data_path: Path = DATA_FILE,
    cutoff_date: str | None = None,
) -> tuple[np.ndarray, list[str], list[int]]:
    """Load binary matrix plus the original KL8 issue numbers.

    NeuralForecast accepts integer ``ds`` values and ``freq=1``.  For KL8 the
    issue number is the real period clock, so NF should forecast issue+1 rather
    than a synthetic calendar date.
    """
    binary, dates = load_kl8_binary_matrix(data_path=data_path, cutoff_date=cutoff_date)
    df = pd.read_csv(data_path)
    df["date"] = pd.to_datetime(df["date"])
    # Time-axis = issue (canonical KL8 sequential identifier; gap-free across 春节/国庆 holidays).
    df = df.sort_values("issue").drop_duplicates(subset="issue", keep="last")
    if cutoff_date is not None:
        cutoff = pd.to_datetime(cutoff_date)
        df = df[df["date"] < cutoff]
    issues = df["issue"].astype(np.int64).tolist()
    if len(issues) != len(dates):
        raise ValueError(f"issue count {len(issues)} != date count {len(dates)}")
    return binary, dates, issues


def _extract_scores(preds_df: pd.DataFrame, model_alias: str) -> dict[int, float]:
    """Pull per-number expected next-step value from NF prediction frame.

    E153: prefers ``<alias>-logits``, the exact Bernoulli probability returned
    with ``return_params=True``, over the alias column (a sampled mean).
    DeepAR with DistributionLoss exposes a column equal to the alias (mean) —
    this is the per-number P(drawn) estimate. Point-forecast models like
    NHITS / PatchTST expose the same alias column with a continuous score.
    """
    if model_alias + PROB_PARAM_SUFFIX in preds_df.columns:
        col = model_alias + PROB_PARAM_SUFFIX
    elif model_alias not in preds_df.columns:
        # Some NF distributions append "" suffix; fall back to first column starting with alias
        candidates = [c for c in preds_df.columns if c.startswith(model_alias)]
        if not candidates:
            return {}
        col = candidates[0]
    else:
        col = model_alias
    scores: dict[int, float] = {}
    for unique_id, value in zip(
        preds_df["unique_id"].to_numpy(), preds_df[col].to_numpy()
    ):
        if not str(unique_id).startswith("num_"):
            continue
        try:
            n = int(str(unique_id).split("_")[1])
        except (ValueError, IndexError):
            continue
        v = float(value)
        if not np.isfinite(v):
            v = 0.0
        scores[n] = v
    return scores


def fit_predict_neural_forecast(
    binary: np.ndarray,
    *,
    time_index: Sequence[int] | None = None,
    max_steps: int = 100,
    with_covariates: bool = False,
) -> dict[str, dict[int, float]]:
    """Train NF ensemble + return per-model per-number probability dictionaries.

    When ``with_covariates`` is True (E99 Track A), the long-format Y_df
    additionally carries per-(unique_id, ds) historical covariates
    (``last_gap``, ``lag1``, ``cum_freq_7``, ``cum_freq_30``), and all
    three models are constructed with the corresponding ``hist_exog_list``.
    """
    from neuralforecast import NeuralForecast

    if with_covariates:
        Y_df, exog_cols = _build_long_dataframe_with_exog(binary, time_index=time_index)
        models = _build_neural_forecast_models(
            max_steps=max_steps, hist_exog_list=exog_cols
        )
    else:
        Y_df = _build_long_dataframe(binary, time_index=time_index)
        models = _build_neural_forecast_models(max_steps=max_steps)
    nf = NeuralForecast(models=models, freq=1)
    nf.fit(df=Y_df, verbose=False)
    preds = nf.predict()
    if "unique_id" not in preds.columns:
        preds = preds.reset_index()
    out: dict[str, dict[int, float]] = {}
    for m in models:
        alias = m.alias
        scores = _extract_scores(preds, alias)
        if scores:
            out[alias] = scores
    return out


def last_draw_numbers(binary: np.ndarray) -> set[int]:
    if binary.shape[0] == 0:
        return set()
    return {i + 1 for i, flag in enumerate(binary[-1]) if int(flag) == 1}


def filter_uncalibrated_models(
    scores_by_model: dict[str, dict[int, float]],
    score_range: tuple[float, float] = SCORE_SUM_RANGE,
) -> tuple[dict[str, dict[int, float]], list[str]]:
    """Drop models whose 80 probabilities do not sum to roughly 20 (E153)."""
    lo, hi = score_range
    kept, dropped = {}, []
    for label, scores in scores_by_model.items():
        total = float(sum(scores.values()))
        if lo <= total <= hi:
            kept[label] = scores
        else:
            dropped.append(label)
            print(
                f"  [ERROR] {label}: 80 probabilities sum to {total:.2f} "
                f"(expected ~20) — not calibrated, dropped"
            )
    return kept, dropped


def filter_persistence_echo_models(
    scores_by_model: dict[str, dict[int, float]],
    last_draw: set[int],
) -> tuple[dict[str, dict[int, float]], list[str]]:
    """Drop NF rows whose top-20 exactly copy the latest known draw."""
    if not last_draw:
        return dict(scores_by_model), []
    filtered: dict[str, dict[int, float]] = {}
    echoes: list[str] = []
    for label, scores in scores_by_model.items():
        top = set(top_k_from_scores(scores, k=TOP_K_OUT))
        if top == last_draw:
            echoes.append(label)
            continue
        filtered[label] = scores
    return filtered, echoes


# ---------------------------------------------------------------------------
# Output writers (mirror sparse_stat_predictor formatting conventions)
# ---------------------------------------------------------------------------
def write_nf_predictions_csv(
    out_dir: Path, scores_by_model: dict[str, dict[int, float]]
) -> Path:
    rows = []
    for label, scores in scores_by_model.items():
        top = sorted(top_k_from_scores(scores, k=TOP_K_OUT))
        row = {"window": label}
        for i, n in enumerate(top, start=1):
            row[f"num_{i}"] = n
        rows.append(row)
    df = pd.DataFrame(rows)
    csv_path = out_dir / "nf_predictions.csv"
    df.to_csv(csv_path, index=False)
    return csv_path


def write_nf_scores_csv(
    out_dir: Path, scores_by_model: dict[str, dict[int, float]]
) -> Path:
    cols = [f"num_{n:03d}" for n in range(1, NUMBER_UNIVERSE + 1)]
    rows = []
    for label, scores in scores_by_model.items():
        row = {"model": label}
        for n in range(1, NUMBER_UNIVERSE + 1):
            row[f"num_{n:03d}"] = float(scores.get(n, 0.0))
        rows.append(row)
    df = pd.DataFrame(rows, columns=["model"] + cols)
    csv_path = out_dir / "nf_scores.csv"
    df.to_csv(csv_path, index=False, float_format="%.6f")
    return csv_path


def write_nf_markdown(
    out_dir: Path,
    target_date: str,
    scores_by_model: dict[str, dict[int, float]],
    n_draws_used: int,
    skipped_echo_models: Sequence[str] | None = None,
) -> Path:
    lines: list[str] = [
        f"# KL8 NeuralForecast Predictions — {target_date}\n",
        "Models: NeuralForecast — DeepAR / PatchTST, Bernoulli likelihood\n",
        f"Training rows used: {n_draws_used} draws\n\n",
        "Time index: KL8 issue ordinal (期号序位 — the rank of `issue`, not the raw "
        "issue number) with integer `freq=1`\n\n",
        "## Top-20 by model\n",
    ]
    if skipped_echo_models:
        lines.extend(
            [
                "> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: "
                + ", ".join(f"`{m}`" for m in skipped_echo_models)
                + ".\n",
                "",
            ]
        )
    header_cells = ["Model"] + [f"#{i}" for i in range(1, TOP_K_OUT + 1)]
    lines.append("| " + " | ".join(header_cells) + " |")
    lines.append("|" + "-----|" * len(header_cells))
    for label, scores in scores_by_model.items():
        top = sorted(top_k_from_scores(scores, k=TOP_K_OUT))
        cells = [f"**{label}**"] + [f"{n:02d}" for n in top]
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")
    counts: Counter = Counter()
    for scores in scores_by_model.values():
        counts.update(top_k_from_scores(scores, k=TOP_K_OUT))
    n_models = len(scores_by_model) or 1
    lines.append("\n## Cross-model consensus\n")
    thresholds = []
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
        "\n> **Tracked for the record — no evidence of signal.** "
        "The scored daily record of these NeuralForecast streams and the E153 "
        "PatchTST replay (after the E152 usage audit) found no information beyond "
        "chance; their pools still enter the downstream cross-method tracking and "
        "rankings, and appearing there is not evidence of signal.\n"
    )
    md_path = out_dir / "NF_PREDICTIONS.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return md_path


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def run_predictions(
    target_date: str | None = None,
    cutoff_date: str | None = None,
    *,
    max_steps: int = 100,
    with_covariates: bool = False,
    label_suffix: str = "",
) -> dict[str, dict[int, float]] | None:
    print("=" * 60)
    print("  KL8 NeuralForecast Predictor (E91 preview)")
    if with_covariates:
        print(
            "  [E99 Track A] Per-number covariates ENABLED (last_gap, lag1, cum_freq_7/30)"
        )
    print("=" * 60)
    if cutoff_date is None and target_date is not None:
        cutoff_date = target_date
    binary, dates, issues = load_kl8_binary_matrix_with_issues(cutoff_date=cutoff_date)
    if binary.shape[0] < 100:
        print(f"  [ERROR] Only {binary.shape[0]} draws — need ≥100.")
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
    print(f"  Target: {target_date} | max_steps={max_steps}")

    print("\n  Training NeuralForecast ensemble (this can take 5-10 min on CPU)...")
    scores_by_model = fit_predict_neural_forecast(
        binary,
        # E152: ordinal axis, never raw issue numbers (they jump at year ends; E140).
        time_index=list(range(len(issues))),
        max_steps=max_steps,
        with_covariates=with_covariates,
    )
    if not scores_by_model:
        print("  [ERROR] All models failed.")
        return None
    scores_by_model, _uncalibrated = filter_uncalibrated_models(scores_by_model)
    if not scores_by_model:
        print("  [ERROR] No NF model produced calibrated probabilities.")
        return None
    scores_by_model, echo_models = filter_persistence_echo_models(
        scores_by_model,
        last_draw_numbers(binary),
    )
    if echo_models:
        print(f"  [WARN] Persistence echo skipped: {', '.join(echo_models)}")
    if not scores_by_model:
        print("  [ERROR] All models were persistence echoes.")
        return None

    out_dir = PRED_BASE / target_date
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_csv = write_nf_predictions_csv(out_dir, scores_by_model)
    score_csv = write_nf_scores_csv(out_dir, scores_by_model)
    # Rename with covariate suffix if requested.
    if label_suffix:
        new_pred = out_dir / f"nf_predictions_{label_suffix}.csv"
        new_score = out_dir / f"nf_scores_{label_suffix}.csv"
        pred_csv.rename(new_pred)
        score_csv.rename(new_score)
        pred_csv, score_csv = new_pred, new_score
    md = write_nf_markdown(
        out_dir,
        target_date,
        scores_by_model,
        len(dates),
        skipped_echo_models=echo_models,
    )
    print(f"\n  Saved: {pred_csv}")
    print(f"  Saved: {score_csv}")
    print(f"  Saved: {md}")
    print("\n  Per-model top-10:")
    for label, scores in scores_by_model.items():
        top10 = top_k_from_scores(scores, k=10)
        print(f"    {label:20s} → {sorted(top10)}")
    return scores_by_model


def main() -> int:
    parser = argparse.ArgumentParser(description="KL8 NeuralForecast preview predictor")
    parser.add_argument("--date", type=str, default=None)
    parser.add_argument("--cutoff", type=str, default=None)
    parser.add_argument(
        "--max-steps",
        type=int,
        default=100,
        help="Per-model training step count (default 100, ~5 min CPU).",
    )
    parser.add_argument(
        "--with-covariates",
        action="store_true",
        help="E99 Track A: add per-number historical covariates (last_gap, "
        "lag1, cum_freq_7/30) as hist_exog_list to NHITS/PatchTST/DeepAR.",
    )
    parser.add_argument(
        "--label-suffix",
        type=str,
        default="",
        help="Suffix appended to output filenames (e.g. 'cov') so covariate "
        "runs don't overwrite baseline outputs.",
    )
    args = parser.parse_args()
    out = run_predictions(
        target_date=args.date,
        cutoff_date=args.cutoff,
        max_steps=args.max_steps,
        with_covariates=args.with_covariates,
        label_suffix=args.label_suffix,
    )
    return 0 if out else 1


if __name__ == "__main__":
    sys.exit(main())
