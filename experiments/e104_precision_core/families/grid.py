#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E104 family ``grid`` — 9x20 WE quantile(row) x position(col) grid, row/col change.

The WeightedEnsemble emits 9 quantile rows (0.1..0.9); each row is a sorted
20-number vector, so a number occupies a (row, position) cell.  ``ctx.we`` /
``features.grid_row_col`` summarise each number's footprint:

    q_count : # of quantile rows it occupies (how many "columns" reach it)
    q_span  : q_hi - q_lo  (band height; 0 = appears in a single tight band)

A "stable-column" number is one that sits in one position consistently across
quantiles: high q_count AND tight q_span.  The user also asked for a day-over-day
view — build the prior available date's WE grid and keep numbers whose grid
footprint *held* (same q_count / overlapping band) vs *shifted*.

Honest expectation (E103: the quantiles are order statistics of i.i.d.
Bernoulli(0.25)): a high q_count is mostly a geometric ladder artifact, so
precision should land ≈ 0.25.  This module proves it cleanly with CI_lo vs 0.25.

All cores are intersected with the WE band UNION (the genuine candidate pool) and
kept SMALL (target 8-12 numbers).  Day-over-day configs SKIP days with no prior
context (empty core) so the bootstrap naturally down-weights them.
"""

from __future__ import annotations

from experiments.e104_precision_core import features as F
from experiments.e104_precision_core.families.all_baseline import (
    _top_k_in_union,
    _we_union,
)
from experiments.e104_precision_core.harness import (
    DayContext,
    available_pred_dates,
    build_context,
    load_data,
)

# Cache draw history + the chronological date list once (the prior-date lookup
# needs them and rebuilding per-call would be wasteful).
_DF, _TARGET_COLS = load_data()
_DATES = available_pred_dates()
_DATE_INDEX = {d: i for i, d in enumerate(_DATES)}


def _prior_context(ctx: DayContext) -> DayContext | None:
    """Leakage-free prior-date context: the most recent available prediction
    date strictly before ctx.date (its draw is also strictly before ctx.date,
    so nothing from the future leaks)."""
    i = _DATE_INDEX.get(ctx.date)
    if i is None or i == 0:
        return None
    return build_context(_DATES[i - 1], _DF, _TARGET_COLS)


# ----- within-day grid: stable columns (tight band, high coverage) -----
def _stable_column(k: int, min_count: int, max_span: float):
    """Top-k numbers by (q_count, -q_span) among numbers that occupy >= min_count
    rows within a band no taller than max_span — i.e. the most 'column-stable'."""

    def sel(ctx: DayContext):
        grid = F.grid_row_col(ctx.we)
        cand = {
            n
            for n, g in grid.items()
            if g["rows"] >= min_count and g["band"] <= max_span
        }
        if not cand:
            return []
        # score: more rows is better, tighter band breaks ties (negate band).
        scores = {n: grid[n]["rows"] - grid[n]["band"] for n in cand}
        return _top_k_in_union(scores, _we_union(ctx) & cand, k)

    return sel


def _tightest_band(k: int):
    """k numbers with the smallest q_span (tightest column), restricted to those
    appearing in >=2 rows (a band must exist) and inside the WE union."""

    def sel(ctx: DayContext):
        grid = F.grid_row_col(ctx.we)
        cand = {n for n, g in grid.items() if g["rows"] >= 2}
        if not cand:
            return []
        scores = {n: grid[n]["band"] for n in cand}  # smaller span = more stable
        return _top_k_in_union(scores, _we_union(ctx) & cand, k, reverse=False)

    return sel


# ----- day-over-day: footprint held vs shifted -----
def _held_count(k: int, tol: int = 0):
    """Numbers whose WE q_count held (|today - yesterday| <= tol) AND that sit in
    >=4 rows both days — the 'column position held' signal.  Ranked by today's
    q_count.  Skips days with no prior context."""

    def sel(ctx: DayContext):
        prior = _prior_context(ctx)
        if prior is None:
            return []
        held = {
            n
            for n in range(1, 81)
            if ctx.we[n]["q_count"] >= 4
            and prior.we[n]["q_count"] >= 4
            and abs(ctx.we[n]["q_count"] - prior.we[n]["q_count"]) <= tol
        }
        if not held:
            return []
        scores = {n: ctx.we[n]["q_count"] for n in held}
        return _top_k_in_union(scores, _we_union(ctx) & held, k)

    return sel


def _band_overlap(k: int):
    """Numbers whose [q_lo, q_hi] band today OVERLAPS its band yesterday (column
    held its place on the ladder).  Ranked by combined coverage (sum of q_count).
    Skips days with no prior context."""

    def sel(ctx: DayContext):
        prior = _prior_context(ctx)
        if prior is None:
            return []
        overlap = set()
        for n in range(1, 81):
            a, b = ctx.we[n]["q_lo"], ctx.we[n]["q_hi"]
            c, d = prior.we[n]["q_lo"], prior.we[n]["q_hi"]
            if None in (a, b, c, d):
                continue
            if a <= d and c <= b:  # interval overlap
                overlap.add(n)
        if not overlap:
            return []
        scores = {n: ctx.we[n]["q_count"] + prior.we[n]["q_count"] for n in overlap}
        return _top_k_in_union(scores, _we_union(ctx) & overlap, k)

    return sel


def _shifted_up(k: int):
    """Day-over-day MOMENTUM: numbers whose center of mass moved UP the ladder
    (q_lo today < q_lo yesterday) — column shifted toward the low order stats.
    Tests whether grid drift (rather than stability) carries any signal."""

    def sel(ctx: DayContext):
        prior = _prior_context(ctx)
        if prior is None:
            return []
        moved = set()
        for n in range(1, 81):
            a = ctx.we[n]["q_lo"]
            c = prior.we[n]["q_lo"]
            if a is None or c is None:
                continue
            if a < c:  # appears in a lower quantile today than before
                moved.add(n)
        if not moved:
            return []
        scores = {n: ctx.we[n]["q_count"] for n in moved}
        return _top_k_in_union(scores, _we_union(ctx) & moved, k)

    return sel


def get_configs():
    return [
        # within-day stable columns
        ("grid_stable_c6_span0.3_k10", _stable_column(10, 6, 0.3)),
        ("grid_stable_c7_span0.2_k10", _stable_column(10, 7, 0.2)),
        ("grid_tightest_band_k10", _tightest_band(10)),
        ("grid_tightest_band_k8", _tightest_band(8)),
        # day-over-day held / overlap / drift
        ("grid_held_count_tol0_k10", _held_count(10, 0)),
        ("grid_held_count_tol1_k12", _held_count(12, 1)),
        ("grid_band_overlap_k10", _band_overlap(10)),
        ("grid_shifted_up_k10", _shifted_up(10)),
    ]
