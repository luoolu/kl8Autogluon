#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E104 family: 周期号 + 趋势号 (cyclic + trend signals on the WE candidate union).

Two leakage-free per-number signals from ``features.py``:
  * cycle_score(hist_sets, period): appearances at lag multiples of ``period``
    (a number that recurs every ~period draws scores high).  Periods {5,7,10,14}.
  * trend_slope(hist_sets, short, long): short-window minus long-window appearance
    rate (positive = recent momentum up).  (short,long) in {(5,30),(10,40),(10,60)};
    both momentum directions (top = rising, bottom = falling).

Each selector intersects the signal's top/bottom-K with the WE band union so we
are genuinely picking high-certainty WE numbers, then filtered by the family
signal.  K in {8,10}.

Honest expectation (E89/E100/E101/E103: KL8 ~ i.i.d. Bernoulli(0.25)): every
config should land near 0.25 precision.  This module confirms cyclic/trend signals
add nothing.
"""

from __future__ import annotations

from experiments.e104_precision_core import features as F
from experiments.e104_precision_core.families.all_baseline import (
    _top_k_in_union,
    _we_union,
)
from experiments.e104_precision_core.harness import DayContext


# ----- 周期号 cyclic -----
def _cycle(period: int, k: int):
    def sel(ctx: DayContext):
        scores = F.cycle_score(ctx.hist_sets, period)
        return _top_k_in_union(scores, _we_union(ctx), k)

    return sel


# ----- 趋势号 trend (momentum) -----
def _trend(short: int, long: int, k: int, rising: bool = True):
    def sel(ctx: DayContext):
        scores = F.trend_slope(ctx.hist_sets, short, long)
        # rising=True -> top-K highest slope (hot momentum);
        # rising=False -> bottom-K (cooling momentum / reversion candidates)
        return _top_k_in_union(scores, _we_union(ctx), k, reverse=rising)

    return sel


def get_configs():
    return [
        # cyclic — 4 periods at K=10, plus one tight K=8
        ("cycletrend_cycle5_k10", _cycle(5, 10)),
        ("cycletrend_cycle7_k10", _cycle(7, 10)),
        ("cycletrend_cycle10_k8", _cycle(10, 8)),
        ("cycletrend_cycle14_k10", _cycle(14, 10)),
        # trend — rising momentum and reversion, across windows
        ("cycletrend_trend5v30_up_k10", _trend(5, 30, 10, rising=True)),
        ("cycletrend_trend10v40_up_k10", _trend(10, 40, 10, rising=True)),
        ("cycletrend_trend10v40_down_k10", _trend(10, 40, 10, rising=False)),
        ("cycletrend_trend10v60_up_k8", _trend(10, 60, 8, rising=True)),
    ]
