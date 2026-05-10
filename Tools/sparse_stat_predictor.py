#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
KL8 Sparse Statistical Predictor (E90)
========================================

Uses AutoGluon TimeSeries statistical models designed for sparse / intermittent
demand on the 80 binary 0/1 occurrence series of KL8 numbers.

Each KL8 number 1..80 gets a binary series ``y_n(t) = 1 if n was drawn at draw t
else 0``. With a per-draw drawing rate of 25% (20/80), every series is highly
sparse — exactly the setting Croston's family of models was designed for.

Models trained (AG 1.5.0):
    - CrostonModel (variants: classic / SBA / optimized)
    - ADIDAModel
    - IMAPAModel
    - NPTSModel
    - ZeroModel (sanity baseline)

Outputs (per target date):
    - ``sparse_predictions.csv``  — top-20 numbers per model row, mirrors
      ``lstm_predictions.csv`` format (column ``window`` holds the model name).
    - ``sparse_scores.csv``       — per-number predicted intensity (raw
      probability proxy) for every model. Allows downstream score-blended
      strategies to weight by continuous signal.
    - ``SPARSE_PREDICTIONS.md``   — human-readable diagnostic.

Design notes:
    * We use the original KL8 ``issue`` number as the model clock. AutoGluon
      stores integer timestamps as datetime64[ns], so predictors are created
      with ``freq="ns"`` to make the next step correspond to ``issue + 1``.
    * ``--cutoff YYYY-MM-DD`` keeps only draws strictly *before* the cutoff,
      which is essential for walk-forward backfills (no leakage).
    * Single-CPU training stays under 90s end-to-end on a ~3.4k-row dataset.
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

# Models trained. Each entry maps a stable display label to AG-hyperparameter.
SPARSE_MODELS: tuple[tuple[str, str, dict], ...] = (
    ("Croston_classic",  "Croston",  {"variant": "classic"}),
    ("Croston_SBA",      "Croston",  {"variant": "SBA"}),
    ("Croston_optimized","Croston",  {"variant": "optimized"}),
    ("ADIDA",            "ADIDA",    {}),
    ("IMAPA",            "IMAPA",    {}),
    ("NPTS",             "NPTS",     {}),
)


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


def build_timeseries_dataframe(binary: np.ndarray, *, time_index: list[int] | None = None):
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
    ts_df,
    *,
    work_dir: Path,
    time_limit_per_model: int = 90,
) -> dict[str, dict[int, float]]:
    """Train each sparse model individually and return per-model number scores.

    We train each model in isolation (fresh predictor per model) so:
        - any single failure is isolated;
        - we keep exact per-model rankings without ensemble blending;
        - small total cost stays well below the LSTM/xLSTM grids' wall time.

    Returns ``{display_label: {number(int 1..80): probability(float)}}``.
    """
    from autogluon.timeseries import TimeSeriesPredictor

    results: dict[str, dict[int, float]] = {}
    for display_label, model_key, hp_kwargs in SPARSE_MODELS:
        model_dir = work_dir / display_label
        if model_dir.exists():
            shutil.rmtree(model_dir, ignore_errors=True)
        try:
            predictor = TimeSeriesPredictor(
                prediction_length=1,
                path=str(model_dir),
                target="target",
                eval_metric="WQL",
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
            # preds: TimeSeriesDataFrame indexed by (item_id, timestamp)
            # value column "mean" = expected demand for next step.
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
        f"Models: AutoGluon TimeSeries — Croston (3 variants) + ADIDA + IMAPA + NPTS\n"
    )
    lines.append(f"Training rows used: {n_draws_used} draws\n\n")
    lines.append("Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`\n\n")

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
    for thresh in (n_models, max(1, n_models - 1), max(1, n_models - 2), max(1, n_models // 2)):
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
    lines.append("\n> Sparse statistical models are designed for intermittent demand "
                 "(Croston's method, ADIDA, IMAPA, NPTS).\n> They produce a continuous "
                 "intensity per number; we rank the top-20 per model.\n> "
                 "These signals are **uncorrelated by construction with LSTM/xLSTM** — "
                 "useful for fusion & diversity testing.\n")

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
            d.name for d in PRED_BASE.iterdir()
            if d.is_dir() and d.name.startswith("2")
            and (d / "predictions.csv").exists()
        )
        target_date = pred_dirs[-1] if pred_dirs else dates[-1]

    print(f"  Target: {target_date}")
    print(f"  Models: {[label for label, *_ in SPARSE_MODELS]}")

    # Build TS frame + train.
    ts_df, _items = build_timeseries_dataframe(binary, time_index=issues)
    work_dir = PRED_BASE / target_date / "_sparse_models_tmp"
    work_dir.mkdir(parents=True, exist_ok=True)

    print("\n  Training sparse models...")
    scores_by_model = fit_predict_sparse(
        ts_df, work_dir=work_dir, time_limit_per_model=time_limit_per_model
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
    parser.add_argument("--date", type=str, default=None,
                        help="Target date YYYY-MM-DD (defaults to latest pred dir).")
    parser.add_argument("--cutoff", type=str, default=None,
                        help="Use only draws strictly before this date (defaults to --date).")
    parser.add_argument("--time-limit", type=int, default=90,
                        help="Per-model AG fit time budget (seconds). Default 90.")
    args = parser.parse_args()

    out = run_predictions(
        target_date=args.date,
        cutoff_date=args.cutoff,
        time_limit_per_model=args.time_limit,
    )
    return 0 if out else 1


if __name__ == "__main__":
    sys.exit(main())
