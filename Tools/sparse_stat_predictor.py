#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
KL8 Sparse Statistical Predictor (E90 v2)
==========================================

Uses AutoGluon TimeSeries statistical models on EWM-smoothed occurrence
probability series for KL8 numbers 1..80.

Each KL8 number gets a binary series ``y_n(t) = 1 if n was drawn at draw t
else 0``. Raw 0/1 targets cause Croston/ADIDA/IMAPA/Theta to degenerate into
"repeat last observation" — predicting exactly the previous draw's numbers.

**Fix (v2)**: We smooth the binary series with Exponential Weighted Moving
Average (EWM) at multiple spans (10, 20, 40) to produce continuous probability
targets. Theta/NPTS then forecast the smoothed series.

E153 (measured): on an already smoothed series Theta forecasts about its last
value, so Theta_sN ranks numbers by EWM(span N) itself (Spearman >= .996).
Theta_s10 shares ~12/20 with the previous draw because a span-10 EWM weights
the last draw at 18%. ETS_s20 equalled Theta_s20 every day and was removed.

Models trained:
    - Theta (spans 10/20/40) — in effect the EWM(span) ranking, see above
    - NPTS (spans 20/40) — non-parametric sampling, 5000 samples (E153)

Outputs (per target date):
    - ``sparse_predictions.csv``  — top-20 numbers per model row
    - ``sparse_scores.csv``       — per-number predicted intensity for all models
    - ``SPARSE_PREDICTIONS.md``   — human-readable diagnostic

Design notes:
    * We use the KL8 ``issue`` *ordinal* (rank of the issue) as the model clock with
      ``freq="ns"`` — the raw issue number jumps at year boundaries and would make
      AutoGluon resample the gap into hundreds of NaN rows (E140).
    * ``--cutoff YYYY-MM-DD`` keeps only draws strictly *before* the cutoff.
    * Single-CPU training stays under 90s per model.
"""

from __future__ import annotations

import argparse
import logging
import shutil
import sys
import warnings
from collections import Counter
from pathlib import Path

warnings.filterwarnings("ignore")
logging.getLogger("autogluon").setLevel(logging.WARNING)

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

DATA_FILE = PROJECT_ROOT / "Data" / "kl8_data.csv"
PRED_BASE = PROJECT_ROOT / "Forecasted" / "kl8"

NUMBER_UNIVERSE = 80
DRAWN_PER_DRAW = 20
TOP_K_OUT = 20  # top-K numbers exported per model (matches LSTM csv schema)

# EWM spans for smoothing binary 0/1 into continuous probability targets.
# Different spans capture different time horizons of "hotness".
EWM_SPANS: tuple[int, ...] = (10, 20, 40)

# Models trained per EWM span. Croston/ADIDA/IMAPA are removed because they
# degenerate to "repeat last observation" on 0/1 binary series (the root cause
# of the "always copies last draw" bug). On the EWM target Theta reduces to the EWM ranking (E153);
# NPTS provides a non-parametric signal.
#
# E152: every model disables AutoGluon's SeasonalNaive fallback. With verbosity=0
# a failed Theta/ETS (statsforecast could not import under NumPy 2.4) silently
# became SeasonalNaive — ETS_s20 and Theta_s20 emitted identical pools. Without
# the fallback a failure raises, the model is skipped with a [WARN], and the
# Sparse entry count drops, which pipeline_health.py flags.
_NO_FALLBACK = {"use_fallback_model": False}
# E153: AutoGluon's NPTS reseeds np.random with 123 before every series and
# averages 100 samples. With 100 samples the seed chose the pool (other seeds
# kept 6-12 of the top 20, Spearman .31-.65), which is also why NPTS_s40 was the
# most day-to-day stable pool in the library. 5000 samples: 15-18/20, rho >= .97.
NPTS_SAMPLES = 5000
SPARSE_MODELS: tuple[tuple[str, str, dict], ...] = (
    ("Theta_s10", "Theta", {"seasonal_period": 1, **_NO_FALLBACK}),
    ("Theta_s20", "Theta", {"seasonal_period": 1, **_NO_FALLBACK}),
    ("Theta_s40", "Theta", {"seasonal_period": 1, **_NO_FALLBACK}),
    # E153: ETS_s20 removed — its pool equalled Theta_s20 on every day checked.
    # Theta/ETS on an already EWM-smoothed series forecast ~its last value, so
    # Theta_sN ranks numbers by EWM(span N) (Spearman >= .996 with the EWM itself).
    ("NPTS_s20", "NPTS", {"num_samples": NPTS_SAMPLES, **_NO_FALLBACK}),
    ("NPTS_s40", "NPTS", {"num_samples": NPTS_SAMPLES, **_NO_FALLBACK}),
)

# Map model label → EWM span index (into EWM_SPANS)
_MODEL_SPAN: dict[str, int] = {
    "Theta_s10": 10,
    "Theta_s20": 20,
    "Theta_s40": 40,
    "NPTS_s20": 20,
    "NPTS_s40": 40,
}


# ---------------------------------------------------------------------------
# Data preparation
# ---------------------------------------------------------------------------
def load_kl8_binary_matrix(
    *,
    data_path: Path = DATA_FILE,
    cutoff_date: str | None = None,
) -> tuple[np.ndarray, list[str]]:
    """Return (binary_matrix [T, 80], dates [T]).

    ``binary_matrix[t, n-1] == 1`` iff number ``n`` (1..80) was drawn at draw t.
    Strictly only draws before ``cutoff_date`` are kept when given.
    """
    df = pd.read_csv(data_path)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("issue").drop_duplicates(subset="issue", keep="last")
    if cutoff_date is not None:
        cutoff = pd.to_datetime(cutoff_date)
        df = df[df["date"] < cutoff]
    df = df.reset_index(drop=True)

    target_cols = [f"num_{i}" for i in range(1, 21)]
    nums = df[target_cols].to_numpy(dtype=int)

    T = nums.shape[0]
    binary = np.zeros((T, NUMBER_UNIVERSE), dtype=np.int32)
    for t in range(T):
        for n in nums[t]:
            if 1 <= n <= NUMBER_UNIVERSE:
                binary[t, n - 1] = 1

    dates = df["date"].dt.strftime("%Y-%m-%d").tolist()
    return binary, dates


def load_kl8_binary_matrix_with_issues(
    *,
    data_path: Path = DATA_FILE,
    cutoff_date: str | None = None,
) -> tuple[np.ndarray, list[str], list[int]]:
    binary, dates = load_kl8_binary_matrix(data_path=data_path, cutoff_date=cutoff_date)
    df = pd.read_csv(data_path)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("issue").drop_duplicates(subset="issue", keep="last")
    if cutoff_date is not None:
        cutoff = pd.to_datetime(cutoff_date)
        df = df[df["date"] < cutoff]
    issues = df["issue"].astype(np.int64).tolist()
    if len(issues) != len(dates):
        raise ValueError(f"issue count {len(issues)} != date count {len(dates)}")
    return binary, dates, issues


def compute_ewm_targets(binary: np.ndarray, span: int) -> np.ndarray:
    """Compute exponentially weighted moving average of binary occurrence matrix.

    Converts 0/1 binary series into a smooth continuous probability estimate,
    preventing Theta/ETS from degenerating into "repeat last observation".
    """
    T, N = binary.shape
    alpha = 2.0 / (span + 1)
    ewm = np.zeros((T, N), dtype=np.float64)
    ewm[0] = binary[0]
    for t in range(1, T):
        ewm[t] = alpha * binary[t] + (1 - alpha) * ewm[t - 1]
    return ewm


def build_timeseries_dataframe(
    binary: np.ndarray, *, time_index: list[int] | None = None
):
    """Long-format frame compatible with AutoGluon.timeseries.TimeSeriesDataFrame.

    Returns a tuple ``(TimeSeriesDataFrame, item_ids_list)``.
    """
    from autogluon.timeseries import TimeSeriesDataFrame

    T, N = binary.shape
    if N != NUMBER_UNIVERSE:
        raise ValueError(f"Expected {NUMBER_UNIVERSE} number columns, got {N}")

    if time_index is None:
        timestamps = np.arange(1, T + 1, dtype=np.int64)
    else:
        if len(time_index) != T:
            raise ValueError(f"time_index length {len(time_index)} != binary rows {T}")
        timestamps = np.asarray(time_index, dtype=np.int64)

    # Build long format — one row per (item_id, timestamp) pair.
    item_ids = [f"num_{n:03d}" for n in range(1, N + 1)]
    frames: list[pd.DataFrame] = []
    for n_idx, item_id in enumerate(item_ids):
        frames.append(
            pd.DataFrame(
                {
                    "item_id": item_id,
                    "timestamp": timestamps,
                    "target": binary[:, n_idx].astype(float),
                }
            )
        )
    long_df = pd.concat(frames, ignore_index=True)

    ts_df = TimeSeriesDataFrame.from_data_frame(
        long_df,
        id_column="item_id",
        timestamp_column="timestamp",
    )
    return ts_df, item_ids


# ---------------------------------------------------------------------------
# Training & prediction
# ---------------------------------------------------------------------------
def fit_predict_sparse(
    binary: np.ndarray,
    issues: list[int],
    *,
    work_dir: Path,
    time_limit_per_model: int = 90,
) -> dict[str, dict[int, float]]:
    """Train each sparse model on EWM-smoothed targets and return per-model scores.

    Each model uses its designated EWM span (via _MODEL_SPAN) to convert the
    raw 0/1 binary matrix into a continuous probability target before fitting.
    This prevents the "repeat last draw" degeneration that Croston-family models
    exhibit on pure 0/1 series.
    """
    from autogluon.timeseries import TimeSeriesPredictor

    # E140: 时间轴用"期号序位"而非期号原值。期号跨年会跳变 (2025xxx -> 2026001,
    # 实测最大跳幅 936)，配 freq="ns" 会让 AutoGluon 把缺口重采样成几百行 NaN
    # (kl8 主管线实测 2031 期 -> 6210 步, 67.3% 空行)。序位是期号的严格单调重标号，
    # 顺序不变但无缺口。期号原值仍用于输出里的 next-issue 标签。
    time_index = list(range(len(issues)))

    # Pre-compute EWM targets for all needed spans
    ewm_cache: dict[int, np.ndarray] = {}
    for span in set(_MODEL_SPAN.values()):
        ewm_cache[span] = compute_ewm_targets(binary, span)

    results: dict[str, dict[int, float]] = {}
    for display_label, model_key, hp_kwargs in SPARSE_MODELS:
        span = _MODEL_SPAN[display_label]
        ewm_data = ewm_cache[span]

        # Build TS dataframe with EWM target
        ts_df, _ = build_timeseries_dataframe(ewm_data, time_index=time_index)

        model_dir = work_dir / display_label
        if model_dir.exists():
            shutil.rmtree(model_dir, ignore_errors=True)
        try:
            predictor = TimeSeriesPredictor(
                prediction_length=1,
                path=str(model_dir),
                target="target",
                # E140: 与主管线统一用 SQL（按各序列自身尺度归一）。这里只取
                # quantile_levels=[0.5]，所以 SQL≡MASE、WQL≡WAPE；且 80 条 EWM 序列
                # 尺度高度一致（a_i 极差仅 1.17x，对比顺序统计量管线的 2.81x），
                # 所以换指标的实际影响很小，主要是与 kl8_forecasting.py 保持一致。
                eval_metric="SQL",
                eval_metric_seasonal_period=1,
                quantile_levels=[0.5],
                freq="ns",
                verbosity=0,
            )
            hyperparameters = {model_key: [hp_kwargs] if hp_kwargs else [{}]}
            predictor.fit(
                train_data=ts_df,
                hyperparameters=hyperparameters,
                time_limit=time_limit_per_model,
                enable_ensemble=False,
                num_val_windows=1,
                verbosity=0,
            )
            preds = predictor.predict(ts_df)
            score_col = "mean" if "mean" in preds.columns else preds.columns[0]
            scores: dict[int, float] = {}
            for item_id, _ts in preds.index:
                if not item_id.startswith("num_"):
                    continue
                try:
                    n = int(item_id.split("_")[1])
                except (ValueError, IndexError):
                    continue
                v = float(preds.loc[(item_id, _ts), score_col])
                if not np.isfinite(v):
                    v = 0.0
                scores[n] = v
            results[display_label] = scores
        except Exception as exc:  # pragma: no cover — defensive
            print(f"  [WARN] {display_label} skipped: {exc}")
            continue
        finally:
            shutil.rmtree(model_dir, ignore_errors=True)

    return results


def top_k_from_scores(
    scores: dict[int, float],
    *,
    k: int = TOP_K_OUT,
    seed_for_tiebreak: int = 0,
) -> list[int]:
    """Pick the K numbers with the largest predicted intensity.

    Sparse models — particularly NPTS / Croston — frequently emit near-identical
    scores for many numbers. To keep output reproducible while also keeping
    coverage even, we tie-break with a frequency-of-occurrence stable order
    (lower number first), then numeric order. ``seed_for_tiebreak`` is unused
    and kept for API forward-compatibility.
    """
    if not scores:
        return []
    ordered = sorted(
        scores.items(),
        key=lambda item: (-item[1], item[0]),
    )
    return [n for n, _ in ordered[:k]]


# ---------------------------------------------------------------------------
# Output writers
# ---------------------------------------------------------------------------
def write_sparse_predictions_csv(
    out_dir: Path,
    scores_by_model: dict[str, dict[int, float]],
) -> Path:
    """Mirror lstm_predictions.csv: column ``window`` holds the model label."""
    rows = []
    for display_label, scores in scores_by_model.items():
        top = top_k_from_scores(scores, k=TOP_K_OUT)
        # Numbers in CSV are stored sorted ascending (matching LSTM convention).
        sorted_top = sorted(top)
        row = {"window": display_label}
        for i, n in enumerate(sorted_top, start=1):
            row[f"num_{i}"] = n
        rows.append(row)
    df = pd.DataFrame(rows)
    csv_path = out_dir / "sparse_predictions.csv"
    df.to_csv(csv_path, index=False)
    return csv_path


def write_sparse_scores_csv(
    out_dir: Path,
    scores_by_model: dict[str, dict[int, float]],
) -> Path:
    """Wide CSV: rows = model, cols = num_001..num_080 with raw probability."""
    cols = [f"num_{n:03d}" for n in range(1, NUMBER_UNIVERSE + 1)]
    rows = []
    for display_label, scores in scores_by_model.items():
        row = {"model": display_label}
        for n in range(1, NUMBER_UNIVERSE + 1):
            row[f"num_{n:03d}"] = float(scores.get(n, 0.0))
        rows.append(row)
    df = pd.DataFrame(rows, columns=["model"] + cols)
    csv_path = out_dir / "sparse_scores.csv"
    df.to_csv(csv_path, index=False, float_format="%.6f")
    return csv_path


def write_sparse_markdown(
    out_dir: Path,
    target_date: str,
    scores_by_model: dict[str, dict[int, float]],
    n_draws_used: int,
) -> Path:
    """Human-readable diagnostic of today's sparse signals + cross-model consensus."""
    lines: list[str] = []
    lines.append(f"# KL8 Sparse Statistical Predictions — {target_date}\n")
    lines.append(
        "Models: AutoGluon TimeSeries — Theta + NPTS on EWM-smoothed targets\n"
    )
    lines.append(f"Training rows used: {n_draws_used} draws\n\n")
    lines.append(
        "Time index: KL8 issue ordinal (期号序位 — the rank of `issue`, not the raw "
        "issue number) with AutoGluon `freq=ns`\n"
    )
    lines.append(
        f"EWM spans: {EWM_SPANS} (exponential smoothing of 0/1 binary occurrence)\n\n"
    )

    # Top-20 table.
    lines.append("## Top-20 by model\n")
    header_cells = ["Model"] + [f"#{i}" for i in range(1, TOP_K_OUT + 1)]
    lines.append("| " + " | ".join(header_cells) + " |")
    lines.append("|" + "-----|" * len(header_cells))
    for label, scores in scores_by_model.items():
        top = sorted(top_k_from_scores(scores, k=TOP_K_OUT))
        cells = [f"**{label}**"] + [f"{n:02d}" for n in top]
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")

    # Cross-model consensus (vote across the SPARSE_MODELS).
    counts: Counter = Counter()
    for scores in scores_by_model.values():
        counts.update(top_k_from_scores(scores, k=TOP_K_OUT))
    n_models = len(scores_by_model) or 1

    lines.append("\n## Cross-model consensus\n")
    for thresh in (
        n_models,
        max(1, n_models - 1),
        max(1, n_models - 2),
        max(1, n_models // 2),
    ):
        if thresh < 1:
            continue
        consensus = sorted(n for n, c in counts.items() if c >= thresh)
        if consensus:
            lines.append(
                f"- **≥{thresh}/{n_models} models**: ({len(consensus)} numbers) "
                f"{', '.join(f'{n:02d}' for n in consensus)}"
            )
    lines.append("")

    # Frequency table.
    lines.append("\n## Frequency (in any model's top-20)\n")
    lines.append("| Number | Models hitting it |")
    lines.append("|--------|-------------------|")
    for n, c in counts.most_common(30):
        bar = "█" * c
        lines.append(f"| {n:02d} | {c}/{n_models} {bar} |")
    lines.append("")
    lines.append(
        "\n> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid\n"
        "> the Croston-family degeneration of repeating the last draw.\n> "
        "Theta_sN is in effect the EWM(span N) ranking (Spearman >= .996, E153); "
        "NPTS averages 5000 samples of the smoothed history.\n> "
        "The Theta_sN rows are recency-weighted frequency rankings, and the NPTS "
        "pools overlap the LSTM pools well above chance (independent 20-number pools "
        "share 5 numbers on average), so none of these rows is an independent vote.\n"
    )

    md_path = out_dir / "SPARSE_PREDICTIONS.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return md_path


# ---------------------------------------------------------------------------
# Top-level entry
# ---------------------------------------------------------------------------
def run_predictions(
    target_date: str | None = None,
    cutoff_date: str | None = None,
    *,
    time_limit_per_model: int = 90,
) -> dict[str, dict[int, float]] | None:
    """Run all sparse models and persist outputs into ``Forecasted/kl8/<date>/``."""
    print("=" * 60)
    print("  KL8 Sparse Statistical Predictor (E90)")
    print("=" * 60)

    if cutoff_date is None and target_date is not None:
        cutoff_date = target_date

    binary, dates, issues = load_kl8_binary_matrix_with_issues(cutoff_date=cutoff_date)
    if binary.shape[0] < 60:
        print(f"  [ERROR] Only {binary.shape[0]} draws available — need ≥60 to fit.")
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

    print(f"  Target: {target_date}")
    print(f"  Models: {[label for label, *_ in SPARSE_MODELS]}")

    # Train with EWM-smoothed targets (no longer builds a single ts_df upfront).
    work_dir = PRED_BASE / target_date / "_sparse_models_tmp"
    work_dir.mkdir(parents=True, exist_ok=True)

    print("\n  Training sparse models (EWM-smoothed targets)...")
    scores_by_model = fit_predict_sparse(
        binary, issues, work_dir=work_dir, time_limit_per_model=time_limit_per_model
    )

    # Cleanup temp dir.
    shutil.rmtree(work_dir, ignore_errors=True)

    if not scores_by_model:
        print("  [ERROR] All sparse models failed.")
        return None

    out_dir = PRED_BASE / target_date
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_csv = write_sparse_predictions_csv(out_dir, scores_by_model)
    score_csv = write_sparse_scores_csv(out_dir, scores_by_model)
    md = write_sparse_markdown(out_dir, target_date, scores_by_model, len(dates))

    print(f"\n  Saved: {pred_csv}")
    print(f"  Saved: {score_csv}")
    print(f"  Saved: {md}")

    # Console diagnostic.
    print("\n  Per-model top-10:")
    for label, scores in scores_by_model.items():
        top10 = top_k_from_scores(scores, k=10)
        print(f"    {label:18s} → {sorted(top10)}")

    return scores_by_model


def main() -> int:
    parser = argparse.ArgumentParser(description="KL8 sparse statistical predictor")
    parser.add_argument(
        "--date",
        type=str,
        default=None,
        help="Target date YYYY-MM-DD (defaults to latest pred dir).",
    )
    parser.add_argument(
        "--cutoff",
        type=str,
        default=None,
        help="Use only draws strictly before this date (defaults to --date).",
    )
    parser.add_argument(
        "--time-limit",
        type=int,
        default=90,
        help="Per-model AG fit time budget (seconds). Default 90.",
    )
    args = parser.parse_args()

    out = run_predictions(
        target_date=args.date,
        cutoff_date=args.cutoff,
        time_limit_per_model=args.time_limit,
    )
    return 0 if out else 1


if __name__ == "__main__":
    sys.exit(main())
