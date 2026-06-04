#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Tests for the E104 precision-core harness: leakage guards, exact-null sanity,
precision math, and the FDR helper.  Run: ``.venv/bin/pytest tests/test_e104_harness.py -q``."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from experiments.e104_precision_core import features as F  # noqa: E402
from experiments.e104_precision_core.harness import (  # noqa: E402
    ALL_NUMBERS,
    BASELINE,
    available_pred_dates,
    bh_fdr,
    build_context,
    evaluate,
    get_actual,
    load_data,
)


@pytest.fixture(scope="module")
def data():
    df, tc = load_data()
    return df, tc


@pytest.fixture(scope="module")
def eligible_dates(data):
    df, tc = data
    return [d for d in available_pred_dates() if get_actual(df, tc, d) is not None]


# ---------------- WE-quantile extractor ----------------
def test_quantile_table_shapes(data, eligible_dates):
    df, tc = data
    ctx = build_context(eligible_dates[-1], df, tc)
    assert ctx is not None
    assert set(ctx.we.keys()) == set(ALL_NUMBERS)
    for info in ctx.we.values():
        assert 0 <= info["q_count"] <= 9  # 9 numeric quantiles
    # The 'mean' row is exactly 20 numbers.
    assert sum(1 for i in ctx.we.values() if i["in_mean"]) == 20


# ---------------- leakage guards ----------------
def test_context_has_no_actual(data, eligible_dates):
    df, tc = data
    ctx = build_context(eligible_dates[-1], df, tc)
    assert not hasattr(ctx, "actual")
    assert "actual" not in getattr(ctx, "__dict__", {})


def test_history_strictly_before_draw(data, eligible_dates):
    df, tc = data
    date = eligible_dates[-1]
    ctx = build_context(date, df, tc)
    # Every history row must pre-date the draw being predicted.
    assert ctx.hist_df["date"].max() < pd.Timestamp(date)
    assert len(ctx.hist_sets) == len(ctx.hist_df)


def test_selector_cannot_see_today(data, eligible_dates):
    """A selector returning today's actual would score 1.0 IF it could see it;
    since the context excludes the draw, an honest selector cannot."""
    df, tc = data
    date = eligible_dates[-1]
    ctx = build_context(date, df, tc)
    actual = get_actual(df, tc, date)
    # The actual draw is not reconstructable from any context field.
    assert actual not in ctx.hist_sets


# ---------------- exact-null + precision math ----------------
def test_full_board_is_exactly_baseline(data, eligible_dates):
    """Selecting all 80 numbers -> every day hits exactly 20/80 = 0.25, and the
    exact hypergeometric p-value is degenerate at 1.0."""
    df, tc = data
    res = evaluate(
        lambda ctx: list(ALL_NUMBERS),
        name="full_board",
        dates=eligible_dates,
        df=df,
        target_cols=tc,
        min_history=0,
    )
    assert res["precision"] == pytest.approx(BASELINE, abs=1e-9)
    assert res["ci_lo"] == pytest.approx(BASELINE, abs=1e-9)
    assert res["p_exact"] == pytest.approx(1.0, abs=1e-9)


def test_precision_counts_hits_correctly(data, eligible_dates):
    """A selector returning 5 actual + 3 non-actual numbers on a single day must
    score precisely 5/8 (validated against get_actual directly)."""
    df, tc = data
    date = eligible_dates[-1]
    actual = sorted(get_actual(df, tc, date))
    non_actual = [n for n in ALL_NUMBERS if n not in set(actual)][:3]
    picks = actual[:5] + non_actual
    res = evaluate(
        lambda ctx: picks, name="t", dates=[date], df=df, target_cols=tc, min_history=0
    )
    assert res["total_pool"] == 8
    assert res["total_hits"] == 5
    assert res["precision"] == pytest.approx(5 / 8)


def test_empty_selector_skips_day(data, eligible_dates):
    df, tc = data
    res = evaluate(
        lambda ctx: [],
        name="empty",
        dates=eligible_dates[-5:],
        df=df,
        target_cols=tc,
        min_history=0,
    )
    assert res["active_days"] == 0
    assert res["p_exact"] == 1.0


# ---------------- FDR helper ----------------
def test_bh_fdr_all_significant():
    assert bh_fdr([0.001, 0.002, 0.003], q=0.05) == [True, True, True]


def test_bh_fdr_none_significant():
    assert bh_fdr([0.9, 0.8, 0.95], q=0.05) == [False, False, False]


def test_bh_fdr_monotone_cutoff():
    # Classic BH example: only the smallest few pass.
    mask = bh_fdr([0.01, 0.04, 0.03, 0.20, 0.50], q=0.05)
    assert mask[0] is True
    assert mask[3] is False and mask[4] is False


# ---------------- feature helpers ----------------
def test_residue_class_freq_normalized(data, eligible_dates):
    df, tc = data
    ctx = build_context(eligible_dates[-1], df, tc)
    scores = F.residue_class_freq(ctx.hist_sets, k=7, window=30)
    assert set(scores.keys()) == set(ALL_NUMBERS)
    # Normalized obs/expected averages near 1.0 across the board.
    assert 0.5 < (sum(scores.values()) / 80) < 1.5


def test_ac_value_size_robust():
    assert F.ac_value([1, 2, 3]) == len({1, 1, 2}) - 2  # diffs {1,2} -> 2-2=0
    assert F.ac_value([2, 5, 11, 17]) >= 0


def test_gap_since_last_nonnegative(data, eligible_dates):
    df, tc = data
    ctx = build_context(eligible_dates[-1], df, tc)
    gaps = F.gap_since_last(ctx.hist_sets)
    assert all(v >= 0 for v in gaps.values())
    assert set(gaps.keys()) == set(ALL_NUMBERS)


# ---------------- density/tail harness (E105) ----------------
def test_hypergeom_tail_monotone_and_bounded():
    from experiments.e104_precision_core.density import hypergeom_tail

    assert hypergeom_tail(20, 0) == pytest.approx(1.0)
    assert 0.0 < hypergeom_tail(20, 5) < 1.0
    # Larger pool -> fatter tail at the same threshold.
    assert hypergeom_tail(30, 10) > hypergeom_tail(20, 10)
    # Tail is non-increasing in k.
    assert hypergeom_tail(25, 7) >= hypergeom_tail(25, 8)


def test_density_null_mean_is_quarter_size(data, eligible_dates):
    from experiments.e104_precision_core.density import density_evaluate

    df, tc = data
    for S in (20, 25, 30):
        r = density_evaluate(
            lambda ctx: list(range(1, 81)),
            S,
            name="full",
            dates=eligible_dates,
            df=df,
            target_cols=tc,
            min_history=0,
        )
        assert r["null_mean"] == pytest.approx(0.25 * S)


def test_density_full_board_hits_exactly_20(data, eligible_dates):
    """A size-80 pool contains every drawn number -> exactly 20 hits each day."""
    from experiments.e104_precision_core.density import density_evaluate

    df, tc = data
    r = density_evaluate(
        lambda ctx: list(range(1, 81)),
        80,
        name="board",
        dates=eligible_dates,
        df=df,
        target_cols=tc,
        min_history=0,
    )
    assert r["mean_hits"] == pytest.approx(20.0)
    assert r["max_hits"] == 20
