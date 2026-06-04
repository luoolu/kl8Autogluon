#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E104 Precision-Core Harness — leakage-free backtest machinery for the
"high-certainty number core" audit.

Goal (per user 2026-06-01): from the WeightedEnsemble 9-quantile predictions in
``Forecasted/kl8/<date>/predictions.csv``, combined with historical-draw
features, pick the *smallest* set of numbers whose per-number hit-rate beats the
0.25 random baseline.  Ideal aspiration "选N中N" is mathematically unreachable
for i.i.d. Bernoulli(0.25) KL8 (size-10 all-hit ≈ 1/226k); the realistic,
honest objective is **per-number precision with CI_lo > 0.25**.

Design principles (lessons from E100-E103):
  * STRUCTURAL leakage guard: ``DayContext`` exposes only data available *before*
    the draw.  The actual draw is fetched by the harness AFTER the selector runs.
  * EXACT null: each day's pool of size k has hits ~ Hypergeometric(80, 20, k),
    so expected precision is exactly 0.25 for ANY fixed selection (every number
    has marginal 0.25).  We reuse the engine's exact convolution p-value.
  * Day-level (block) bootstrap CI on the pooled selection precision.
  * Benjamini-Hochberg FDR helper for the multi-family / multi-config sweep.

A *selector* is ``Callable[[DayContext], Iterable[int]]`` returning a subset of
1..80 (the day's high-confidence core; may be empty to skip the day).
"""

from __future__ import annotations

import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from Tools.accuracy_first_engine import (  # noqa: E402
    BACKTEST_BASELINE_HIT_RATE,
    PRED_DIR,
    compute_exact_hit_p_value,
    get_actual,
    get_model_weight,
    load_data,
    load_predictions_raw,
)

BASELINE = BACKTEST_BASELINE_HIT_RATE  # 0.25
NUMERIC_QUANTILES = ("0.1", "0.2", "0.3", "0.4", "0.5", "0.6", "0.7", "0.8", "0.9")
ALL_NUMBERS = tuple(range(1, 81))


# ============================================================
# Date discovery
# ============================================================
def available_pred_dates() -> list[str]:
    """All dates with a predictions.csv, chronologically sorted (YYYY-MM-DD)."""
    dates = [
        d.name
        for d in PRED_DIR.iterdir()
        if d.is_dir() and (d / "predictions.csv").exists()
    ]
    return sorted(dates)


# ============================================================
# WE-quantile certainty extractor
# ============================================================
def quantile_table(pred_raw: dict, model: str = "WeightedEnsemble") -> dict[int, dict]:
    """Per-number certainty features from ONE model's 9-quantile block.

    The quantiles are quantiles of the *order statistics* (number_1 = smallest
    drawn, number_20 = largest).  A number's appearance pattern across the 9
    bands is the "model certainty" signal the user asked to mine.

    Returns, for each n in 1..80::

        q_count      : # of {0.1..0.9} quantile rows whose 20-set contains n
        in_mean      : n in the 'mean' row
        in_median    : n in the '0.5' row
        q_lo, q_hi   : lowest / highest numeric quantile (float) containing n
                       (None if it never appears)
        q_span       : q_hi - q_lo  (0 -> appears in a single tight band)
    """
    block = pred_raw.get(model, {})
    counts: Counter = Counter()
    q_present: dict[int, list[float]] = {n: [] for n in ALL_NUMBERS}
    for q in NUMERIC_QUANTILES:
        if q not in block:
            continue
        for n in block[q]["set"]:
            counts[n] += 1
            q_present[n].append(float(q))
    mean_set = block.get("mean", {}).get("set", set())
    median_set = block.get("0.5", {}).get("set", set())

    table: dict[int, dict] = {}
    for n in ALL_NUMBERS:
        qs = q_present[n]
        table[n] = {
            "q_count": counts[n],
            "in_mean": n in mean_set,
            "in_median": n in median_set,
            "q_lo": min(qs) if qs else None,
            "q_hi": max(qs) if qs else None,
            "q_span": (max(qs) - min(qs)) if qs else None,
        }
    return table


def cross_model_count(
    pred_raw: dict, quantile: str = "mean", weighted: bool = False
) -> Counter:
    """How many models (optionally quality-weighted) place each number in a given
    quantile row.  ``quantile='mean'`` -> central consensus."""
    counter: Counter = Counter()
    for model, block in pred_raw.items():
        if model == "WeightedEnsemble" or quantile not in block:
            continue
        w = get_model_weight(model) if weighted else 1.0
        for n in block[quantile]["set"]:
            counter[n] += w
    return counter


# ============================================================
# Leakage-free day context
# ============================================================
@dataclass(frozen=True)
class DayContext:
    """Everything a selector may legitimately see for ``date`` — strictly
    pre-draw.  The actual draw is NOT here; the harness fetches it afterwards."""

    date: str
    pred_raw: dict
    we: dict[int, dict]  # WeightedEnsemble quantile_table
    hist_sets: tuple[frozenset, ...]  # past draws, oldest -> newest (issue < date)
    hist_df: pd.DataFrame  # history rows with issue strictly before date

    def model_table(self, model: str) -> dict[int, dict]:
        return quantile_table(self.pred_raw, model)

    def recent_sets(self, k: int) -> tuple[frozenset, ...]:
        return self.hist_sets[-k:] if k else self.hist_sets


def _history_before(df: pd.DataFrame, target_cols: Sequence[str], date_str: str):
    """Rows strictly before ``date_str`` on the issue axis (gap-safe)."""
    idx = df.index[df["date"] == pd.Timestamp(date_str)]
    if len(idx) == 0:
        # Date not in draw history yet (future prediction) -> use all history.
        hist = df
    else:
        hist = df.iloc[: idx[0]]
    sets = tuple(frozenset(int(r[c]) for c in target_cols) for _, r in hist.iterrows())
    return hist.reset_index(drop=True), sets


def build_context(
    date: str, df: pd.DataFrame, target_cols: Sequence[str]
) -> DayContext | None:
    pred_raw = load_predictions_raw(date)
    if not pred_raw:
        return None
    hist_df, hist_sets = _history_before(df, target_cols, date)
    return DayContext(
        date=date,
        pred_raw=pred_raw,
        we=quantile_table(pred_raw, "WeightedEnsemble"),
        hist_sets=hist_sets,
        hist_df=hist_df,
    )


# ============================================================
# Statistics
# ============================================================
def bootstrap_precision_ci(
    records: list[dict], n_boot: int = 1000, seed: int = 104, alpha: float = 0.05
) -> tuple[float, float]:
    """Day-level (block) bootstrap CI on pooled selection precision.

    Resamples whole days with replacement; precision = sum(hits)/sum(pool).
    Returns (lo, hi) for the central (1-alpha) interval.  Days with empty pools
    contribute 0/0 and are naturally down-weighted (they add nothing to either
    sum)."""
    active = [r for r in records if r.get("pool", 0) > 0]
    if not active:
        return (0.0, 0.0)
    pools = np.array([r["pool"] for r in active], dtype=float)
    hits = np.array([r["hits"] for r in active], dtype=float)
    rng = np.random.default_rng(seed)
    m = len(active)
    idx = rng.integers(0, m, size=(n_boot, m))
    boot_pool = pools[idx].sum(axis=1)
    boot_hits = hits[idx].sum(axis=1)
    boot_prec = np.divide(
        boot_hits, boot_pool, out=np.full(n_boot, np.nan), where=boot_pool > 0
    )
    boot_prec = boot_prec[~np.isnan(boot_prec)]
    if boot_prec.size == 0:
        return (0.0, 0.0)
    lo = float(np.percentile(boot_prec, 100 * alpha / 2))
    hi = float(np.percentile(boot_prec, 100 * (1 - alpha / 2)))
    return (lo, hi)


def bh_fdr(pvals: Sequence[float], q: float = 0.05) -> list[bool]:
    """Benjamini-Hochberg: returns a boolean mask of which p-values are
    significant at FDR level ``q`` (in the original input order)."""
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    if n == 0:
        return []
    order = np.argsort(p)
    ranked = p[order]
    thresh = (np.arange(1, n + 1) / n) * q
    passed = ranked <= thresh
    if not passed.any():
        return [False] * n
    kmax = np.max(np.where(passed)[0])
    cutoff = ranked[kmax]
    return [bool(pv <= cutoff) for pv in p]


# ============================================================
# Core evaluation loop
# ============================================================
def evaluate(
    selector: Callable[[DayContext], Iterable[int]],
    *,
    name: str = "",
    dates: Sequence[str] | None = None,
    df: pd.DataFrame | None = None,
    target_cols: Sequence[str] | None = None,
    min_history: int = 200,
    date_slice: tuple[int, int] | None = None,
    keep_records: bool = False,
) -> dict:
    """Walk-forward precision backtest of ``selector``.

    For each eligible date: build a leakage-free context, let the selector pick a
    core, then score it against the actual draw.  Returns a summary dict with the
    pooled selection precision, average pool size, exact hypergeometric null
    p-value, and a day-level bootstrap 95% CI.

    ``min_history`` requires at least that many past draws (stable features).
    ``date_slice`` = (start_idx, end_idx) into the eligible-date list, for
    split-half stability checks during adversarial verification.
    """
    if df is None or target_cols is None:
        df, target_cols = load_data()
    if dates is None:
        dates = available_pred_dates()

    records: list[dict] = []
    eligible = 0
    for date in dates:
        ctx = build_context(date, df, target_cols)
        if ctx is None or len(ctx.hist_sets) < min_history:
            continue
        actual = get_actual(df, target_cols, date)
        if actual is None:
            continue  # draw not yet known -> cannot score
        eligible += 1
        try:
            picks = set(int(x) for x in selector(ctx) if 1 <= int(x) <= 80)
        except Exception as exc:  # a broken selector must not crash the sweep
            picks = set()
            if keep_records:
                records.append(
                    {"date": date, "pool": 0, "hits": 0, "prec": 0.0, "error": str(exc)}
                )
            continue
        pool = len(picks)
        hits = len(picks & actual)
        rec = {
            "date": date,
            "pool": pool,
            "hits": hits,
            "prec": hits / pool if pool else 0.0,
        }
        if keep_records:
            rec["picks"] = sorted(picks)
        records.append(rec)

    if date_slice is not None:
        s, e = date_slice
        records = records[s:e]

    active = [r for r in records if r["pool"] > 0]
    total_pool = int(sum(r["pool"] for r in active))
    total_hits = int(sum(r["hits"] for r in active))
    prec = total_hits / total_pool if total_pool else 0.0
    ci_lo, ci_hi = bootstrap_precision_ci(active)
    summary = {
        "name": name,
        "active_days": len(active),
        "eligible_days": eligible,
        "avg_pool": float(np.mean([r["pool"] for r in active])) if active else 0.0,
        "total_pool": total_pool,
        "total_hits": total_hits,
        "precision": prec,
        "lift_pct": (prec - BASELINE) / BASELINE * 100 if total_pool else 0.0,
        "ci_lo": ci_lo,
        "ci_hi": ci_hi,
        "p_exact": compute_exact_hit_p_value(active),
        "beats_baseline_ci": ci_lo > BASELINE,
    }
    if keep_records:
        summary["records"] = records
    return summary


def verdict_line(s: dict) -> str:
    """One-line human summary."""
    flag = "✅" if s["beats_baseline_ci"] else ("•" if s["p_exact"] < 0.05 else "✗")
    return (
        f"{flag} {s['name']:<34} prec={s['precision']:.4f} "
        f"[{s['ci_lo']:.4f},{s['ci_hi']:.4f}] pool={s['avg_pool']:.1f} "
        f"days={s['active_days']} p_exact={s['p_exact']:.4f} "
        f"lift={s['lift_pct']:+.1f}%"
    )
