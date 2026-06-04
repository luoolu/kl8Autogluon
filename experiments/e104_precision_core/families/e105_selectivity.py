#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E105 — Selectivity pool family (E72 / E75 / E77 reframe under the density harness).

Historical mechanism (memory E72/E75/E77):
  sel(n) = (rolling per-number hit-rate of n) * (1 - overall_rate)
  rank numbers by this leakage-free per-number tilt; top-S form the pool.
  Native sizes were 25 / 30 / 35.  E75/E77 added an "overdue supplement" — the
  bottom of the pool gets a few of the most-overdue numbers swapped in.

This is the historical "mean SOTA" family.  Under the theorem, the per-number
rolling hit-rate is just a noisy estimate of the (pinned) 0.25 marginal, so the
selectivity ranking is information-free and the pool mean is 0.25*S + noise.  Any
full-window beat should be the Q4 zone drift, not stationary edge.

A ranked selector here is (DayContext) -> list[int] in priority order; the
harness materializes the top-S as the pool.  All signals are computed from
``ctx.hist_sets`` (past actuals strictly before the draw) -> leakage-free.

NOTE on faithfulness: the original tools ran on a 90+40 predictor consensus and
backtested over ~30-37 day windows.  Here we approximate the CORE mechanism
(rolling per-number hit-rate tilt + optional overdue supplement) directly from
history via features.hot_counts / gap_since_last.  We do NOT use predictions.csv
because the selectivity signal is a pure per-number-frequency tilt, not a
model-consensus quantity — this is the cleanest faithful reproduction.
"""

from __future__ import annotations

from experiments.e104_precision_core import features as F
from experiments.e104_precision_core.harness import ALL_NUMBERS, DayContext


def _selectivity_scores(ctx: DayContext, window: int) -> dict[int, float]:
    """sel(n) = rolling_hit_rate(n) * (1 - overall_rate).

    rolling_hit_rate(n) = appearances of n in the last ``window`` draws / window.
    overall_rate = mean rolling_hit_rate across all 80 numbers (== 0.25 by the
    20/80 identity, but computed empirically so it tracks the window).
    """
    w = window if window else len(ctx.hist_sets)
    counts = F.hot_counts(ctx.hist_sets, w)
    n_draws = min(w, len(ctx.hist_sets))
    if n_draws == 0:
        return {n: 0.0 for n in ALL_NUMBERS}
    hit_rate = {n: counts.get(n, 0) / n_draws for n in ALL_NUMBERS}
    overall = sum(hit_rate.values()) / len(ALL_NUMBERS)
    return {n: hit_rate[n] * (1.0 - overall) for n in ALL_NUMBERS}


def _ranked_selectivity(window: int):
    def sel(ctx: DayContext) -> list[int]:
        scores = _selectivity_scores(ctx, window)
        return sorted(ALL_NUMBERS, key=lambda n: (-scores[n], n))

    return sel


def _ranked_selectivity_overdue(window: int, n_overdue: int):
    """E75/E77 variant: top selectivity numbers, then append the most-overdue
    numbers as a low-priority supplement (they fill the tail of the pool)."""

    def sel(ctx: DayContext) -> list[int]:
        scores = _selectivity_scores(ctx, window)
        gaps = F.gap_since_last(ctx.hist_sets)
        ranked = sorted(ALL_NUMBERS, key=lambda n: (-scores[n], n))
        # most-overdue numbers, highest gap first
        overdue = sorted(ALL_NUMBERS, key=lambda n: (-gaps[n], n))[:n_overdue]
        # selectivity head first (overdue removed), then overdue appended so the
        # supplement occupies the tail slots of a size-S pool (E75/E77 swap).
        head = [n for n in ranked if n not in overdue]
        return head + overdue

    return sel


def get_configs():
    """Native selectivity sizes 25/30/35, long rolling windows, +/- overdue."""
    cfgs = []
    # pure selectivity, several rolling windows (long => stable hit-rate estimate)
    for window in (60, 100, 150):
        cfgs.append((f"sel_w{window}", _ranked_selectivity(window), (25, 30, 35)))
    # E75/E77 overdue-supplement variants (overdue swaps in pool tail)
    for window in (100, 150):
        for n_ov in (3, 5):
            cfgs.append(
                (
                    f"sel_w{window}_overdue{n_ov}",
                    _ranked_selectivity_overdue(window, n_ov),
                    (25, 30, 35),
                )
            )
    return cfgs
