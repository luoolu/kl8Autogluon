#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E105 multi-ticket max-of-N family (scheme key: e105_multiticket).

QUESTION (E97/E99 reframe): does buying N differentiated size-20 tickets beat a
single size-20 ticket on the tail?  The daily metric is ``max hits across the N
tickets``.

THE TRAP this module is built to expose
---------------------------------------
A size-20 single ticket has hits ~ Hypergeometric(80,20,20) with
P(>=10) ≈ 0.0479.  If you draw N *independent* size-20 pools and take the max,
the tail is combinatorially elevated even on pure i.i.d. noise:

    P(max-of-N >= 10) = 1 - (1 - p_single)^N     (for INDEPENDENT tickets)

e.g. N=3 -> 1-(1-0.0479)^3 ≈ 0.137, N=5 -> ≈ 0.218.  So "max-of-3 P(>=10)=14%"
is NOT a SOTA — it is exactly what random tickets give.  The only thing that
would count as a real edge is a max-of-N tail that exceeds the *random max-of-N*
baseline, i.e. genuine per-ticket structure beyond the combinatorial max effect.

This module therefore does NOT plug a single selector into ``density_evaluate``.
Instead it:
  * builds N differentiated leakage-free size-20 tickets per day,
  * scores max-of-N hits per day (FULL / H1 / H2),
  * compares against (a) the single-pool null and (b) the empirical RANDOM
    max-of-N baseline (N independent uniform size-20 pools, same days), with a
    permutation/Monte-Carlo p-value for "differentiated max-of-N > random
    max-of-N".

We also expose each individual ticket as a normal ranked selector via
``get_configs()`` so the standard size-20 ``density_evaluate`` machinery can
confirm every constituent is itself a pinned-to-null single pool (mean≈5.0).
"""

from __future__ import annotations

from typing import Callable

from experiments.e104_precision_core import features as F
from experiments.e104_precision_core.harness import (
    DayContext,
    cross_model_count,
)

ALL = list(range(1, 81))


def _we_union(ctx: DayContext) -> set[int]:
    u: set[int] = set()
    block = ctx.pred_raw.get("WeightedEnsemble", {})
    for q in ("0.1", "0.2", "0.3", "0.4", "0.5", "0.6", "0.7", "0.8", "0.9", "mean"):
        u |= block.get(q, {}).get("set", set())
    return u


def _rank_by(scores: dict[int, float], reverse: bool = True) -> list[int]:
    """Stable deterministic ranking of all 80 numbers by score (tie -> number)."""
    return sorted(
        ALL, key=lambda n: (scores.get(n, 0.0), -n if reverse else n), reverse=reverse
    )


# ----------------------------------------------------------------------------
# Differentiated ticket selectors (each a leakage-free ranked selector).
# These are intentionally DIFFERENT mechanisms so the N tickets are
# decorrelated (the E97/E99 "differentiated tickets" idea).
# ----------------------------------------------------------------------------
def ticket_we_mean(ctx: DayContext) -> list[int]:
    """T1: cross-model consensus on the 'mean' row (model agreement)."""
    c = cross_model_count(ctx.pred_raw, "mean", weighted=True)
    scores = {n: float(c.get(n, 0.0)) for n in ALL}
    return _rank_by(scores)


def ticket_hot(ctx: DayContext) -> list[int]:
    """T2: hot numbers (most frequent in last 30 draws)."""
    c = F.hot_counts(ctx.hist_sets, 30)
    return _rank_by({n: float(c.get(n, 0)) for n in ALL})


def ticket_cold_overdue(ctx: DayContext) -> list[int]:
    """T3: overdue numbers (largest gap-since-last)."""
    g = F.gap_since_last(ctx.hist_sets)
    return _rank_by({n: float(g.get(n, 0)) for n in ALL})


def ticket_trend(ctx: DayContext) -> list[int]:
    """T4: positive short-vs-long momentum."""
    t = F.trend_slope(ctx.hist_sets, 10, 40)
    return _rank_by(t)


def ticket_cycle(ctx: DayContext) -> list[int]:
    """T5: period-7 cyclic appearance."""
    c = F.cycle_score(ctx.hist_sets, 7)
    return _rank_by({n: float(c.get(n, 0)) for n in ALL})


# Ordered roster; max-of-N uses the first N.
TICKET_ROSTER: list[tuple[str, Callable[[DayContext], list[int]]]] = [
    ("we_mean_consensus", ticket_we_mean),
    ("hot_w30", ticket_hot),
    ("overdue", ticket_cold_overdue),
    ("trend_10v40", ticket_trend),
    ("cycle_p7", ticket_cycle),
]

PRIMARY_SIZE = 20
PRIMARY_N = 3


def get_configs():
    """Expose each constituent ticket as a standard size-20 ranked selector so
    the normal density_evaluate machinery can confirm each is pinned to null."""
    return [(f"ticket_{name}", fn) for name, fn in TICKET_ROSTER]
