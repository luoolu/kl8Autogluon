#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E104 family ``hotcold`` — stress-test the cold-number edge.

Baseline 29-config sweep nominal lead was ``cold_w20_k10`` = 0.2763
(ci_lo .253, p .009) but it FAILED BH-FDR(q=0.05), and ``cold_w30`` was only
0.258.  This module asks: is the cold edge REAL or window-cherry-picked?

We pick the COLDEST numbers (fewest appearances in the last ``window`` draws)
that also sit inside the WE candidate union (so the core is genuinely "picked
from the WE quantiles", per the E104 objective).  Tie-breaking inside a window
is unstable, so we test multiple windows and small K to map the surface, plus
two interactions:
  * cold ∩ overdue   (cold + long gap should reinforce if the signal is real)
  * cold ∩ WE-certainty (cold restricted to high q_count WE numbers)

Honest expectation (KL8 i.i.d. Bernoulli(0.25)): precision ≈ 0.25 with the
nominal w20 lead failing to replicate across neighbouring windows.

Exactly 8 configs (per the multiple-comparison budget).
"""

from __future__ import annotations


from experiments.e104_precision_core import features as F
from experiments.e104_precision_core.families.all_baseline import (
    _top_k_in_union,
    _we_union,
)
from experiments.e104_precision_core.harness import DayContext


def _cold(window: int, k: int):
    """Coldest k numbers (fewest hits in last ``window`` draws) inside WE union."""

    def sel(ctx: DayContext):
        c = F.hot_counts(ctx.hist_sets, window)
        scores = {n: c.get(n, 0) for n in range(1, 81)}
        # reverse=False -> ascending -> coldest first
        return _top_k_in_union(scores, _we_union(ctx), k, reverse=False)

    return sel


def _cold_and_overdue(window: int, k: int):
    """Numbers that are BOTH cold (low recent count) AND overdue (large gap).

    Rank by combined z-like sum: low hot-count + high gap.  Restricted to the WE
    union, top-k.  If the cold edge is real, reinforcing with overdue should not
    destroy it."""

    def sel(ctx: DayContext):
        hot = F.hot_counts(ctx.hist_sets, window)
        gap = F.gap_since_last(ctx.hist_sets)
        # coldness rank (ascending hot) + overdue rank (descending gap), combined.
        scores = {}
        for n in range(1, 81):
            # higher score = colder & more overdue
            scores[n] = (-hot.get(n, 0)) + 0.5 * gap.get(n, 0)
        return _top_k_in_union(scores, _we_union(ctx), k, reverse=True)

    return sel


def _cold_and_we_certain(window: int, k: int, min_qcount: int):
    """Coldest numbers among the WE high-certainty subset (q_count >= min_qcount).

    Tests whether the cold edge concentrates in numbers the WE model is also
    confident about."""

    def sel(ctx: DayContext):
        c = F.hot_counts(ctx.hist_sets, window)
        certain = {n for n, info in ctx.we.items() if info["q_count"] >= min_qcount}
        union = _we_union(ctx) & certain
        scores = {n: c.get(n, 0) for n in range(1, 81)}
        return _top_k_in_union(scores, union, k, reverse=False)

    return sel


def get_configs():
    cfgs = []
    # --- Window sweep at fixed K=10 (does the w20 lead survive neighbours?) ---
    for w in (12, 15, 20, 25, 40):
        cfgs.append((f"hotcold_cold_w{w}_k10", _cold(w, 10)))
    # --- K sweep at the nominal-best window w20 (smaller cores) ---
    cfgs.append(("hotcold_cold_w20_k6", _cold(20, 6)))
    # --- Interactions at w20 ---
    cfgs.append(("hotcold_cold_overdue_w20_k10", _cold_and_overdue(20, 10)))
    cfgs.append(("hotcold_cold_we_c6_w20_k8", _cold_and_we_certain(20, 8, 6)))
    return cfgs
