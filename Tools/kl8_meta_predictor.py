#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
KL8 Meta Predictor — Confidence-Gated Cross-Day Aggregator
============================================================

A meta-learner that scores every number 1–80 across all historical predictions.csv
files and outputs a **variable-length** slate (0–20 numbers) above a calibrated
confidence threshold. Produced as a sibling to Tools/accuracy_first_engine.py v6.13.0;
the production engine is NOT modified.

Design rules (per project memory):
- **Tail metrics dominate** — ranked by ge8/ge9/ge10+ frequency, never by mean.
- **Single-threshold, single-signal philosophy** — logistic regression is a linear
  blend; calibration curve + precision floor picks the threshold τ.
- **57.5% payout ceiling** — this strategy cannot beat EV. It targets *confidence
  calibration* and tail-hit frequency, nothing more.
- **WeightedEnsemble excluded** from features (it double-counts TFT in this file).

See docs in-line and in `experiments/e53_meta_predictor_backtest.py`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


# ─────────────────────────── constants ───────────────────────────

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = PROJECT_ROOT / "Data" / "kl8_data.csv"
PRED_DIR = PROJECT_ROOT / "Forecasted" / "kl8"

META_VERSION = "v0.1.0"
EXCLUDE_MODELS: frozenset[str] = frozenset({"WeightedEnsemble"})
VALID_NUMBERS: range = range(1, 81)  # KL8 = 1..80
BASE_HIT_RATE = 20.0 / 80.0  # = 0.25

CEILING_DISCLAIMER = (
    "KL8 payout ceiling ≈57.5%; no strategy wins on EV. "
    "This tool optimizes calibration and tail-hit frequency only."
)


# ─────────────────────────── loaders ───────────────────────────


def load_predictions(
    date_str: str,
    *,
    pred_dir: Path | str = PRED_DIR,
) -> pd.DataFrame:
    """Load predictions.csv for `date_str` into long format.

    Returns
    -------
    DataFrame with columns [model, quantile, number]. One row per
    (model, quantile, number) appearance. WeightedEnsemble rows are
    excluded. All `number` values clamped to [1, 80]; out-of-range or
    NaN slots are dropped.

    Raises
    ------
    FileNotFoundError
        If `pred_dir/<date_str>/predictions.csv` does not exist.
    """
    pred_dir = Path(pred_dir)
    path = pred_dir / date_str / "predictions.csv"
    if not path.exists():
        raise FileNotFoundError(f"No predictions.csv at {path}")

    raw = pd.read_csv(path)
    # Filter out excluded models BEFORE any other processing.
    raw = raw[~raw["model"].isin(EXCLUDE_MODELS)].reset_index(drop=True)

    slot_cols = [f"number_{i}" for i in range(1, 21)]
    long = raw.melt(
        id_vars=["model", "quantile"],
        value_vars=slot_cols,
        var_name="_slot",
        value_name="number",
    ).drop(columns=["_slot"])

    long = long.dropna(subset=["number"]).copy()
    # Coerce to int (AutoGluon stores as float); round first.
    long["number"] = long["number"].astype(float).round().astype(int)
    # Drop out-of-range (SeasonalNaive q0.1 negatives, DirectTabular q0.9 >80, etc.)
    long = long[(long["number"] >= 1) & (long["number"] <= 80)].reset_index(drop=True)
    long["quantile"] = long["quantile"].astype(str)
    return long[["model", "quantile", "number"]]


def load_ground_truth(
    date_str: str,
    *,
    data_file: Path | str = DATA_FILE,
) -> frozenset[int] | None:
    """Load the 20 drawn numbers for `date_str`.

    Returns `None` when the date is not in the truth CSV (e.g. today
    before the draw has been recorded).
    """
    data_file = Path(data_file)
    df = pd.read_csv(data_file)
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    row = df[df["date"] == date_str]
    if len(row) == 0:
        return None
    target_cols = [f"num_{i}" for i in range(1, 21)]
    nums = {int(row.iloc[0][c]) for c in target_cols}
    return frozenset(nums)


# ─────────────────────────── features ───────────────────────────


FEATURE_COLUMNS: tuple[str, ...] = (
    "cm_q0_5",
    "cm_q0_6",
    "cm_q0_8",
    "cm_mean",
    "q_span",
    "recency",
    "hot_60",
    "dow_rate",
    "pos_tmpl",
)


def _empty_int_series() -> pd.Series:
    return pd.Series(0, index=list(VALID_NUMBERS), dtype=np.int64)


def _empty_float_series(fill: float = 0.0) -> pd.Series:
    return pd.Series(fill, index=list(VALID_NUMBERS), dtype=np.float64)


def cm_count_at_quantile(pred_long: pd.DataFrame, quantile: str) -> pd.Series:
    """Count distinct models that listed each number at the given quantile.

    Range 0..8 (after WeightedEnsemble exclusion). Returned as int64 Series
    indexed by number 1..80; numbers not in pred_long get 0.
    """
    out = _empty_int_series()
    if pred_long.empty:
        return out
    sub = pred_long[pred_long["quantile"] == str(quantile)]
    if sub.empty:
        return out
    # Count distinct models per number.
    counts = sub.groupby("number")["model"].nunique()
    out.loc[counts.index] = counts.values.astype(np.int64)
    return out


def quantile_span(pred_long: pd.DataFrame, min_models: int = 4) -> pd.Series:
    """For each number, the **lowest quantile index** (1..9 for 0.1..0.9) at
    which ≥ `min_models` base models listed it. Numbers that never reach
    `min_models` agreement at any quantile get sentinel value 10.

    Lower is more confident (tight consensus at tight quantiles).
    """
    out = pd.Series(10, index=list(VALID_NUMBERS), dtype=np.int64)
    if pred_long.empty:
        return out
    # Index q mapping: "0.1" → 1, "0.2" → 2, ..., "0.9" → 9. "mean" ignored.
    q_index = {f"0.{i}": i for i in range(1, 10)}
    sub = pred_long[pred_long["quantile"].isin(q_index.keys())]
    if sub.empty:
        return out
    # Count models per (number, quantile)
    counts = sub.groupby(["number", "quantile"])["model"].nunique().reset_index(name="n_models")
    counts = counts[counts["n_models"] >= min_models]
    if counts.empty:
        return out
    counts["q_idx"] = counts["quantile"].map(q_index)
    lowest = counts.groupby("number")["q_idx"].min()
    out.loc[lowest.index] = lowest.values.astype(np.int64)
    return out


def _filter_history_before(history_df: pd.DataFrame, target_date: str) -> pd.DataFrame:
    """Strict cutoff — draws on/after `target_date` are removed to prevent lookahead."""
    target_ts = pd.Timestamp(target_date)
    if "date" not in history_df.columns:
        raise KeyError("history_df must have a 'date' column")
    dates = pd.to_datetime(history_df["date"])
    mask = dates < target_ts
    return history_df.loc[mask].copy()


def _draw_matrix(history_df: pd.DataFrame) -> tuple[pd.Series, np.ndarray]:
    """Return (dates_sorted, draws_matrix) for downstream features.

    Time-axis = ``issue`` (gap-free across 春节/国庆 holidays). When ``issue``
    is absent (legacy callers), fall back to ``date``.
    draws_matrix is boolean (len(history), 80); [i, n-1] = True iff number n was
    drawn on history row i.
    """
    sort_keys = ["issue"] if "issue" in history_df.columns else ["date"]
    history_df = history_df.sort_values(sort_keys).reset_index(drop=True)
    if "issue" in history_df.columns:
        history_df = history_df.drop_duplicates(subset="issue", keep="last").reset_index(drop=True)
    target_cols = [f"num_{i}" for i in range(1, 21)]
    n_rows = len(history_df)
    mat = np.zeros((n_rows, 80), dtype=bool)
    for i, row in history_df.iterrows():
        for c in target_cols:
            n = int(row[c])
            if 1 <= n <= 80:
                mat[i, n - 1] = True
    return history_df["date"], mat


def recency_gap(
    history_df: pd.DataFrame,
    target_date: str,
    max_gap: int = 30,
) -> pd.Series:
    """Days since each number was last drawn (strictly before `target_date`),
    clipped to `max_gap`. Numbers never drawn in history → `max_gap`.
    """
    valid = _filter_history_before(history_df, target_date)
    out = pd.Series(max_gap, index=list(VALID_NUMBERS), dtype=np.int64)
    if valid.empty:
        return out
    dates, mat = _draw_matrix(valid)
    target_ts = pd.Timestamp(target_date)
    for n in VALID_NUMBERS:
        hits = np.where(mat[:, n - 1])[0]
        if len(hits) == 0:
            continue
        last_hit_date = dates.iloc[hits[-1]]
        gap = (target_ts - last_hit_date).days
        out.loc[n] = int(min(gap, max_gap))
    return out


def hot_window_rate(
    history_df: pd.DataFrame,
    target_date: str,
    window: int = 60,
) -> pd.Series:
    """Fraction of the last `window` draws (strictly before `target_date`) in
    which each number was drawn. Range [0, 1].
    """
    valid = _filter_history_before(history_df, target_date)
    out = _empty_float_series(0.0)
    if valid.empty:
        return out
    tail = valid.tail(window)
    _, mat = _draw_matrix(tail)
    if mat.shape[0] == 0:
        return out
    rates = mat.sum(axis=0) / mat.shape[0]
    for n in VALID_NUMBERS:
        out.loc[n] = float(rates[n - 1])
    return out


def dow_factor(
    history_df: pd.DataFrame,
    target_date: str,
    prior_a: float = 5.0,
    prior_b: float = 5.0,
) -> pd.Series:
    """Per-number empirical hit rate on the target's day-of-week in history,
    regularised with a Beta(prior_a, prior_b) prior.

    Formula: (hits + prior_a) / (n_same_dow + prior_a + prior_b)
    """
    valid = _filter_history_before(history_df, target_date)
    out = _empty_float_series(0.5)
    if valid.empty:
        return out
    target_dow = pd.Timestamp(target_date).dayofweek
    same_dow = valid[pd.to_datetime(valid["date"]).dt.dayofweek == target_dow]
    n_days = len(same_dow)
    if n_days == 0:
        # Pure prior mean
        pm = prior_a / (prior_a + prior_b)
        out[:] = pm
        return out
    _, mat = _draw_matrix(same_dow)
    hits = mat.sum(axis=0)
    for n in VALID_NUMBERS:
        out.loc[n] = float((hits[n - 1] + prior_a) / (n_days + prior_a + prior_b))
    return out


def position_template_count(templates: Iterable[dict] | None) -> pd.Series:
    """Count how many supplied templates contain each number.

    `templates` is the return value of `we_grid_picker.pick_position_templates`
    — a list of `{'source_date': str, 'numbers': list[int]}`. When None or empty,
    all counts are zero.
    """
    out = _empty_int_series()
    if not templates:
        return out
    for t in templates:
        for n in t.get("numbers", []):
            if 1 <= int(n) <= 80:
                out.loc[int(n)] += 1
    return out


def build_feature_matrix(
    *,
    target_date: str,
    pred_long: pd.DataFrame,
    history_df: pd.DataFrame,
    position_templates: Iterable[dict] | None = None,
) -> pd.DataFrame:
    """Assemble the 80×9 feature matrix for `target_date`.

    All history-based features enforce strict lookahead guard (`date < target`).
    `position_templates` is optional; when None, feature `pos_tmpl` is zero.
    """
    fm = pd.DataFrame(index=list(VALID_NUMBERS), dtype=np.float64)
    fm.index.name = "number"

    fm["cm_q0_5"] = cm_count_at_quantile(pred_long, "0.5").astype(float)
    fm["cm_q0_6"] = cm_count_at_quantile(pred_long, "0.6").astype(float)
    fm["cm_q0_8"] = cm_count_at_quantile(pred_long, "0.8").astype(float)
    fm["cm_mean"] = cm_count_at_quantile(pred_long, "mean").astype(float)
    fm["q_span"] = quantile_span(pred_long).astype(float)
    fm["recency"] = recency_gap(history_df, target_date).astype(float)
    fm["hot_60"] = hot_window_rate(history_df, target_date, window=60).astype(float)
    fm["dow_rate"] = dow_factor(history_df, target_date).astype(float)
    fm["pos_tmpl"] = position_template_count(position_templates).astype(float)

    # Ensure deterministic column order matches FEATURE_COLUMNS.
    return fm[list(FEATURE_COLUMNS)]


# ─────────────────────────── scorer ───────────────────────────


def fit_scorer(X: np.ndarray, y: np.ndarray, *, C: float = 1.0, random_state: int = 0):
    """Fit L2 logistic regression. Balanced class weight (20/80 imbalance)."""
    from sklearn.linear_model import LogisticRegression  # local import keeps top light

    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=int)
    # No class_weight='balanced': KL8 base rate is 25% (not severely imbalanced),
    # and balancing inflates probabilities and wrecks calibration. We want the
    # logistic to predict the true posterior so the threshold selector can rely on it.
    model = LogisticRegression(
        C=C,
        penalty="l2",
        solver="lbfgs",
        max_iter=2000,
        random_state=random_state,
    )
    model.fit(X, y)
    return model


def score_numbers(model, feature_matrix: pd.DataFrame) -> pd.Series:
    """Predict per-number hit probability for today's 80 candidates."""
    if list(feature_matrix.columns) != list(FEATURE_COLUMNS):
        feature_matrix = feature_matrix[list(FEATURE_COLUMNS)]
    X = feature_matrix.to_numpy(dtype=float)
    probs = model.predict_proba(X)[:, 1]
    return pd.Series(probs, index=feature_matrix.index, dtype=float)


def calibration_curve(
    scores: np.ndarray | pd.Series,
    truths: np.ndarray | pd.Series,
    n_bins: int = 20,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bin `scores` into `n_bins` equal-width bins on [0, 1]; for each bin
    compute bin midpoint, empirical hit rate, and count.

    Empty bins get rate = bin_mid (identity — do not bias selection),
    but their count = 0 so downstream filters can exclude them.
    """
    scores = np.asarray(scores, dtype=float)
    truths = np.asarray(truths, dtype=int)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    mids = 0.5 * (edges[:-1] + edges[1:])
    rates = np.zeros(n_bins, dtype=float)
    counts = np.zeros(n_bins, dtype=int)
    # np.digitize returns bin index 1..n_bins for values in (edges[0], edges[-1]]; clamp ends
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        if b == n_bins - 1:
            mask = (scores >= lo) & (scores <= hi)
        else:
            mask = (scores >= lo) & (scores < hi)
        counts[b] = int(mask.sum())
        if counts[b] > 0:
            rates[b] = float(truths[mask].mean())
        else:
            rates[b] = mids[b]  # neutral placeholder
    return mids, rates, counts


def choose_threshold(
    mids: np.ndarray,
    rates: np.ndarray,
    counts: np.ndarray,
    *,
    precision_floor: float = 0.35,
    tol_pp: float = 3.0,
    min_bin_count: int = 30,
) -> float | None:
    """Pick τ = smallest bin midpoint whose empirical rate ≥ `precision_floor`
    and the model is not overconfident in that bin.

    Asymmetric tolerance: only reject bins where `rate < mid - tol` (model
    overestimates). Bins where the model *under*-estimates (rate > mid + tol)
    are kept — users get a bonus, not a trap. Bins below `min_bin_count`
    observations are ignored (noise).

    Returns None when no qualifying bin exists → caller emits empty slate.
    """
    tol = tol_pp / 100.0
    candidates = []
    for mid, rate, cnt in zip(mids, rates, counts):
        if cnt < min_bin_count:
            continue
        if rate < precision_floor:
            continue
        # Reject only if model is overconfident: rate materially below mid.
        if rate < mid - tol:
            continue
        candidates.append(float(mid))
    if not candidates:
        return None
    return min(candidates)


def apply_threshold(
    scores: pd.Series,
    tau: float | None,
    *,
    max_size: int = 20,
) -> list[int]:
    """Return sorted list of numbers with score ≥ τ, hard-capped at `max_size`.

    When τ is None, returns []. When >max_size numbers qualify, keeps highest
    by score and breaks ties by number ascending (deterministic).
    """
    if tau is None:
        return []
    mask = scores >= tau
    passing = scores[mask]
    if passing.empty:
        return []
    if len(passing) <= max_size:
        return sorted(int(n) for n in passing.index)
    # Rank by score desc, number asc for ties
    ordered = passing.sort_values(ascending=False, kind="mergesort")
    # Take top max_size
    top = ordered.head(max_size)
    return sorted(int(n) for n in top.index)


# ─────────────────────────── training data assembly ───────────────────────────


def assemble_training_data(
    *,
    train_dates: list[str],
    pred_loader,
    history_df: pd.DataFrame,
    template_loader=None,
) -> tuple[np.ndarray, np.ndarray, list[tuple[str, int]]]:
    """Build (X, y, meta) across `train_dates`.

    `pred_loader(date_str) -> pd.DataFrame` returns the long-format predictions
    for that date (output of `load_predictions`). `template_loader(date_str)` is
    optional and returns a list of template dicts for feature 9.

    Dates without loadable predictions or truth are silently skipped (logged to
    meta). Returns:
      X : (n_rows, 9) feature matrix, stacked 80-per-valid-date
      y : (n_rows,) binary truth (1 iff number drawn that day)
      meta : list[(date, number)] row-aligned with X/y for auditing
    """
    X_parts: list[np.ndarray] = []
    y_parts: list[np.ndarray] = []
    meta: list[tuple[str, int]] = []
    target_cols = [f"num_{i}" for i in range(1, 21)]

    for d in train_dates:
        # Truth lookup
        truth_row = history_df[pd.to_datetime(history_df["date"]) == pd.Timestamp(d)]
        if truth_row.empty:
            continue
        truth_set = {int(truth_row.iloc[0][c]) for c in target_cols}

        # Predictions lookup
        try:
            pred_long = pred_loader(d)
        except FileNotFoundError:
            continue
        if pred_long is None or pred_long.empty:
            continue

        templates = template_loader(d) if template_loader is not None else None
        fm = build_feature_matrix(
            target_date=d,
            pred_long=pred_long,
            history_df=history_df,
            position_templates=templates,
        )
        X_parts.append(fm.to_numpy(dtype=float))
        y_row = np.array([1 if n in truth_set else 0 for n in VALID_NUMBERS], dtype=int)
        y_parts.append(y_row)
        meta.extend((d, int(n)) for n in VALID_NUMBERS)

    if not X_parts:
        return np.zeros((0, len(FEATURE_COLUMNS))), np.zeros(0, dtype=int), []
    X = np.vstack(X_parts)
    y = np.concatenate(y_parts)
    return X, y, meta


# ─────────────────────────── orchestrator ───────────────────────────


def predict_slate(
    *,
    target_date: str,
    train_dates: list[str],
    pred_loader,
    history_df: pd.DataFrame,
    template_loader=None,
    precision_floor: float = 0.35,
    tol_pp: float = 3.0,
    n_bins: int = 20,
    min_bin_count: int = 30,
    max_size: int = 20,
) -> dict:
    """End-to-end: assemble training data, fit scorer, score today, pick τ, emit slate.

    Lookahead guard: `train_dates` MUST all be strictly before `target_date`.
    """
    target_ts = pd.Timestamp(target_date)
    for d in train_dates:
        if pd.Timestamp(d) >= target_ts:
            raise ValueError(
                f"Lookahead: training date {d} is on/after target {target_date}."
            )

    X, y, _meta = assemble_training_data(
        train_dates=train_dates,
        pred_loader=pred_loader,
        history_df=history_df,
        template_loader=template_loader,
    )
    if len(X) == 0 or y.sum() == 0:
        return _empty_result(
            target_date,
            reason="no_training_data",
            window_days=len(train_dates),
        )

    model = fit_scorer(X, y)

    # Today's features
    today_pred = pred_loader(target_date)
    today_templates = template_loader(target_date) if template_loader is not None else None
    today_fm = build_feature_matrix(
        target_date=target_date,
        pred_long=today_pred,
        history_df=history_df,
        position_templates=today_templates,
    )
    today_scores = score_numbers(model, today_fm)

    # Calibration on training set in-sample (used to pick τ only).
    train_scores = model.predict_proba(X)[:, 1]
    mids, rates, counts = calibration_curve(train_scores, y, n_bins=n_bins)
    tau = choose_threshold(
        mids, rates, counts,
        precision_floor=precision_floor,
        tol_pp=tol_pp,
        min_bin_count=min_bin_count,
    )
    slate = apply_threshold(today_scores, tau, max_size=max_size)

    reason = "calibrated_gated" if tau is not None else "no_high_confidence"

    # Advisory: always expose the top-ranked numbers with their scores, regardless
    # of τ. Users can inspect how close today's scores got to the floor.
    ranked = today_scores.sort_values(ascending=False)
    advisory_top20 = [
        {"number": int(n), "score": float(s), "edge_pp": float((s - BASE_HIT_RATE) * 100)}
        for n, s in ranked.head(20).items()
    ]
    # For bins that pass the floor (even miscalibrated), compute fallback τ.
    fallback_tau = None
    for mid, rate, cnt in zip(mids, rates, counts):
        if cnt >= 30 and rate >= BASE_HIT_RATE + 0.02:  # rate ≥ 27%
            fallback_tau = float(mid)
            break

    return {
        "target_date": target_date,
        "slate": slate,
        "slate_size": len(slate),
        "scores": {int(n): float(s) for n, s in today_scores.items()},
        "tau": float(tau) if tau is not None else None,
        "fallback_tau": fallback_tau,
        "advisory_top20": advisory_top20,
        "window_days": len(train_dates),
        "reason": reason,
        "disclaimer": CEILING_DISCLAIMER,
        "calibration": {
            "mids": [float(x) for x in mids.tolist()],
            "rates": [float(x) for x in rates.tolist()],
            "counts": [int(x) for x in counts.tolist()],
        },
        "feature_coef": _coef_snapshot(model),
        "train_rows": int(len(X)),
        "train_hit_rate": float(y.mean()),
    }


def _empty_result(target_date: str, *, reason: str, window_days: int) -> dict:
    return {
        "target_date": target_date,
        "slate": [],
        "slate_size": 0,
        "scores": {int(n): float(BASE_HIT_RATE) for n in VALID_NUMBERS},
        "tau": None,
        "window_days": window_days,
        "reason": reason,
        "disclaimer": CEILING_DISCLAIMER,
        "calibration": {"mids": [], "rates": [], "counts": []},
        "feature_coef": {},
        "train_rows": 0,
        "train_hit_rate": 0.0,
    }


def _coef_snapshot(model) -> dict[str, float]:
    """Inspectable coefficients for the fitted logistic model."""
    try:
        coefs = model.coef_[0]
        intercept = float(model.intercept_[0])
    except Exception:
        return {}
    out = {"_intercept": intercept}
    for name, v in zip(FEATURE_COLUMNS, coefs):
        out[name] = float(v)
    return out


def write_artifact(result: dict, out_path: Path | str, *, target_date: str, version: str) -> None:
    """Persist a predict_slate result to JSON."""
    import json
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "target_date": target_date,
        "version": version,
        **result,
    }
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))


# ─────────────────────────── available dates ───────────────────────────


def available_prediction_dates(
    *,
    pred_dir: Path | str = PRED_DIR,
) -> list[str]:
    """List YYYY-MM-DD directory names that contain a predictions.csv."""
    pred_dir = Path(pred_dir)
    if not pred_dir.exists():
        return []
    out = []
    for child in sorted(pred_dir.iterdir()):
        if not child.is_dir():
            continue
        name = child.name
        # rough YYYY-MM-DD shape check
        if len(name) == 10 and name[4] == "-" and name[7] == "-":
            if (child / "predictions.csv").exists():
                out.append(name)
    return out


# ─────────────────────────── CLI ───────────────────────────


def _default_template_loader(date_str: str) -> list[dict] | None:
    """Real-world position template loader using we_grid_picker."""
    try:
        import sys
        if str(PROJECT_ROOT) not in sys.path:
            sys.path.insert(0, str(PROJECT_ROOT))
        from Tools.we_grid_picker import pick_position_templates
        return pick_position_templates(date_str, budget=25, N=10)
    except Exception:
        return None


def run_daily(
    target_date: str,
    *,
    train_window: int = 120,
    precision_floor: float = 0.35,
    output_path: Path | str | None = None,
    use_position_templates: bool = True,
) -> dict:
    """Production entry point: produce today's meta prediction and write JSON.

    `train_window`: number of *prediction-available* dates to use strictly before
    `target_date`. If fewer exist, uses whatever's available.
    """
    all_dates = available_prediction_dates(pred_dir=PRED_DIR)
    past = [d for d in all_dates if d < target_date]
    train_dates = past[-train_window:] if len(past) > train_window else past

    # Load full history once
    df = pd.read_csv(DATA_FILE)
    df["date"] = pd.to_datetime(df["date"])

    template_loader = _default_template_loader if use_position_templates else (lambda d: None)

    def pred_loader(date_str: str) -> pd.DataFrame:
        return load_predictions(date_str)

    result = predict_slate(
        target_date=target_date,
        train_dates=train_dates,
        pred_loader=pred_loader,
        history_df=df[["date"] + [f"num_{i}" for i in range(1, 21)]],
        template_loader=template_loader,
        precision_floor=precision_floor,
    )

    if output_path is None:
        output_path = PRED_DIR / target_date / "meta_predictor.json"
    write_artifact(result, output_path, target_date=target_date, version=META_VERSION)
    return result


def _print_summary(result: dict) -> None:
    slate = result["slate"]
    tau = result["tau"]
    reason = result["reason"]
    scores = result["scores"]
    coef = result.get("feature_coef", {})
    print(f"\n════════ KL8 Meta Predictor {META_VERSION} — {result['target_date']} ════════")
    print(f"Training window: {result['window_days']} days | train rows: {result.get('train_rows', 0)}")
    print(f"Reason: {reason} | τ = {tau if tau is not None else 'N/A'}")
    print(f"Slate size: {len(slate)}")
    if slate:
        slate_sorted = sorted(slate, key=lambda n: -scores[n])
        lines = []
        for n in slate_sorted:
            lines.append(f"  {n:>2}  p={scores[n]:.3f}")
        print("High-confidence numbers (sorted by score):")
        print("\n".join(lines))
    else:
        print("  (No number meets the 0.35 calibration floor today.)")

    # Advisory — always show the ranked top list so the user sees the full signal strength.
    advisory = result.get("advisory_top20") or []
    if advisory:
        print("\nAdvisory ranking (top 20 by score, vs 25% base rate):")
        for item in advisory:
            edge = item["edge_pp"]
            marker = "  ↑" if edge > 0 else "  "
            print(f"  {item['number']:>2}  p={item['score']:.3f}  edge={edge:+.1f}pp{marker}")
    if result.get("fallback_tau") is not None:
        print(f"\nFallback τ (rate ≥ 27%, any calibrated bin): {result['fallback_tau']:.3f}")
    print(f"\nDisclaimer: {result['disclaimer']}")
    if coef:
        print("\nFeature coefficients:")
        for k, v in coef.items():
            print(f"  {k:>12}: {v:+.4f}")


def main(argv: list[str] | None = None) -> int:
    import argparse
    p = argparse.ArgumentParser(
        description="KL8 confidence-gated meta-predictor. " + CEILING_DISCLAIMER
    )
    p.add_argument("--date", required=True, help="Target date YYYY-MM-DD")
    p.add_argument("--train-window", type=int, default=120,
                   help="Training window length in prediction-available days (default 120)")
    p.add_argument("--precision-floor", type=float, default=0.35,
                   help="Minimum bin hit rate to accept as threshold (default 0.35)")
    p.add_argument("--output", default=None,
                   help="Output JSON path (default Forecasted/kl8/<date>/meta_predictor.json)")
    p.add_argument("--no-templates", action="store_true",
                   help="Disable position-template feature (faster, for testing)")
    args = p.parse_args(argv)

    result = run_daily(
        args.date,
        train_window=args.train_window,
        precision_floor=args.precision_floor,
        output_path=args.output,
        use_position_templates=not args.no_templates,
    )
    _print_summary(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
