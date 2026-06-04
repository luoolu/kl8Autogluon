#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E105 multipool — faithful, leakage-free reconstruction of E94 cross-strategy
multi-pool aggregation (majority vote across several diverse family pools).

E94's claim (memory): `multi_majority_K3_of_M7` size~31 mean=8.72 / P(>=10)=31.2%
Pareto-dominating E76 size-30 — measured on a ~32-day window that falls INSIDE
the Q3-Q4 board fluctuation.

THE THEOREM says this cannot be a real edge: every member pool is chosen from
pre-draw info, so |P ∩ draw| ~ Hypergeometric(80,20,30) and E[hits]=7.5 exactly.
A "mean 8.72" is just 0.25*30 + recency noise. We reconstruct the CORE MECHANISM
(majority vote across M diverse ranked pools -> size-S pool) and measure it
decomposed FULL / H1 / H2, comparing to the fixed-low control at the same size.

CORE MECHANISM (approximation from history + features.py, noted):
  Build M diverse ranked candidate pools, each scoring all 80 numbers:
    1. cold   : fewest appearances in last 30 draws (ascending hot_counts)
    2. overdue: largest gap_since_last (descending)
    3. we     : WeightedEnsemble cross-quantile certainty (q_count, then central)
    4. zone   : numbers in under-hit 8-zones over last 15 draws (deficit)
    5. hot    : most appearances in last 30 draws (descending)
    6. trend  : positive short-vs-long momentum (trend_slope)
    7. cycle  : period-7 cyclic appearances (cycle_score)
  Each pool nominates its top-`pool_size` numbers (a "vote"). A number's vote
  count = how many of the M pools nominate it. The aggregated ranked selector
  orders numbers by (vote_count desc, a stable tie-break score desc). The
  top-`target_size` form the final pool. "Majority K-of-M" is captured by the
  ranking: numbers with >=K votes float to the top of the size-S pool.

We do NOT reproduce the exact historical tool (E94 used era-SOTA family pools,
some of which are recency-meta selectors). This is an honest approximation of the
"diverse pools -> vote -> size-30" mechanism; noted as such.
"""

from __future__ import annotations

from typing import Iterable

from experiments.e104_precision_core import features as F
from experiments.e104_precision_core.harness import (
    DayContext,
    NUMERIC_QUANTILES,
)

ALL = tuple(range(1, 81))


def _we_union(ctx: DayContext) -> set[int]:
    u: set[int] = set()
    block = ctx.pred_raw.get("WeightedEnsemble", {})
    for q in NUMERIC_QUANTILES:
        u |= block.get(q, {}).get("set", set())
    return u


def _ranked(scores: dict[int, float], reverse: bool = True) -> list[int]:
    """All 80 numbers ranked by score; ties broken by number for determinism."""
    return sorted(
        ALL, key=lambda n: (scores.get(n, 0.0), -n if reverse else n), reverse=reverse
    )


# ---- the M diverse candidate-pool scorers ----
def _pool_cold(ctx: DayContext) -> list[int]:
    c = F.hot_counts(ctx.hist_sets, 30)
    return _ranked({n: -c.get(n, 0) for n in ALL})  # fewest = top


def _pool_overdue(ctx: DayContext) -> list[int]:
    g = F.gap_since_last(ctx.hist_sets)
    return _ranked({n: g.get(n, 0) for n in ALL})  # largest gap = top


def _pool_we(ctx: DayContext) -> list[int]:
    we = ctx.we
    # certainty: q_count primary, in_mean as a small bonus, q_span tightness tiny
    scores = {}
    for n in ALL:
        t = we[n]
        scores[n] = t["q_count"] + (0.5 if t["in_mean"] else 0.0)
    return _ranked(scores)


def _pool_zone(ctx: DayContext) -> list[int]:
    from collections import Counter

    zc: Counter = Counter()
    for s in ctx.hist_sets[-15:]:
        for n in s:
            zc[min(7, (n - 1) // 10)] += 1
    # numbers in under-hit zones float up (deficit = high score)
    return _ranked({n: -zc.get(min(7, (n - 1) // 10), 0) for n in ALL})


def _pool_hot(ctx: DayContext) -> list[int]:
    c = F.hot_counts(ctx.hist_sets, 30)
    return _ranked({n: c.get(n, 0) for n in ALL})


def _pool_trend(ctx: DayContext) -> list[int]:
    return _ranked(F.trend_slope(ctx.hist_sets, 10, 40))


def _pool_cycle(ctx: DayContext) -> list[int]:
    return _ranked(F.cycle_score(ctx.hist_sets, 7))


_POOLS = {
    "cold": _pool_cold,
    "overdue": _pool_overdue,
    "we": _pool_we,
    "zone": _pool_zone,
    "hot": _pool_hot,
    "trend": _pool_trend,
    "cycle": _pool_cycle,
}


def multipool_selector(member_names: tuple[str, ...], pool_size: int):
    """Majority-vote aggregator over the named member pools.

    Each member nominates its top-`pool_size`; final ranked order = vote count
    desc, then summed normalized rank as a stable tie-break.
    """

    def sel(ctx: DayContext) -> Iterable[int]:
        votes = {n: 0 for n in ALL}
        tiebreak = {n: 0.0 for n in ALL}
        for name in member_names:
            ranked = _POOLS[name](ctx)
            top = ranked[:pool_size]
            for rank, n in enumerate(ranked):
                # lower rank index = stronger; accumulate (M-rank) so consistently
                # high-ranked numbers win ties
                tiebreak[n] += 80 - rank
            for n in top:
                votes[n] += 1
        order = sorted(ALL, key=lambda n: (votes[n], tiebreak[n], -n), reverse=True)
        return order

    return sel


# fixed-low control: numbers 1..80 in order (top-S = 1..S)
def fixed_low_selector():
    def sel(ctx: DayContext) -> Iterable[int]:
        return list(ALL)

    return sel


def get_configs():
    """(name, selector, native_size) tuples. Primary size = 30 (E94 size~31)."""
    M7 = ("cold", "overdue", "we", "zone", "hot", "trend", "cycle")
    M5 = ("cold", "overdue", "we", "zone", "hot")
    cfgs = []
    # primary: M5 + M7 majority vote at pool_size matching target, size 30
    for size in (30, 25, 35):
        cfgs.append((f"multi_M5_psz{size}_{size}", multipool_selector(M5, size), size))
        cfgs.append((f"multi_M7_psz{size}_{size}", multipool_selector(M7, size), size))
        # K-of-M flavor: smaller nomination pool -> stricter majority among top
        cfgs.append((f"multi_M7_psz20_{size}", multipool_selector(M7, 20), size))
        cfgs.append((f"fixed_low_{size}", fixed_low_selector(), size))
    return cfgs
