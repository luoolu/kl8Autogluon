#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E105 recency-meta selector (E83 / E83c reframe).

MECHANISM (the historical E83 idea): hold several candidate *ranked* pools.  On
each day, score how each candidate pool would have done over the trailing K
draws (mean |pool ∩ draw|), pick the candidate with the best trailing mean, and
emit that candidate's ranking today.  Strict walk-forward: the trailing window
uses only ``ctx.hist_sets`` (draws strictly before today), so it is leakage-free.

This is a meta-SELECTOR over fixed selectors; per the theorem each candidate is
itself a non-leaking fixed pool with E[hits]=0.25*S, so the only way the meta can
beat the null is if (a) some candidate has genuine non-i.i.d. edge that persists,
or (b) the trailing-K score chases a transient (non-stationary) drift — the Q4
zone fluctuation.  We test which by split-half (H1 vs H2).

Candidate pools (ranked, deterministic, leakage-free), all reduced to a ranking
over 1..80 so any target size S can be materialized:
  * cold_w30      : numbers least frequent in last 30 draws first  (low-number /
                    cold tilt — the family that posts the fake Q4 beat)
  * hot_w30       : most frequent in last 30 draws first
  * overdue       : largest gap-since-last first (遗漏)
  * trend10v40    : short-minus-long momentum first
  * cycle7        : period-7 cycle count first
The cold/overdue candidates are the ones aligned with the Q4 low-zone drift, so
if the meta beats null only in H2 and tracks the fixed-low control, the "edge" is
the drift, not the meta.

get_configs() yields (name, selector) for meta-K in {7,14,20} at the registered
native sizes; the runner sweeps sizes 20 and 30.
"""

from __future__ import annotations

from experiments.e104_precision_core import features as F
from experiments.e104_precision_core.harness import DayContext

ALL = tuple(range(1, 81))


# ---------------------------------------------------------------------------
# Candidate ranked pools — each maps a DayContext to a full 1..80 ranking.
# ---------------------------------------------------------------------------
def _rank_cold(ctx: DayContext) -> list[int]:
    c = F.hot_counts(ctx.hist_sets, 30)
    # least frequent first; tie-break by ascending number (low-zone tilt)
    return sorted(ALL, key=lambda n: (c.get(n, 0), n))


def _rank_hot(ctx: DayContext) -> list[int]:
    c = F.hot_counts(ctx.hist_sets, 30)
    return sorted(ALL, key=lambda n: (-c.get(n, 0), n))


def _rank_overdue(ctx: DayContext) -> list[int]:
    g = F.gap_since_last(ctx.hist_sets)
    return sorted(ALL, key=lambda n: (-g.get(n, 0), n))


def _rank_trend(ctx: DayContext) -> list[int]:
    t = F.trend_slope(ctx.hist_sets, 10, 40)
    return sorted(ALL, key=lambda n: (-t.get(n, 0.0), n))


def _rank_cycle(ctx: DayContext) -> list[int]:
    cy = F.cycle_score(ctx.hist_sets, 7)
    return sorted(ALL, key=lambda n: (-cy.get(n, 0), n))


CANDIDATES = {
    "cold": _rank_cold,
    "hot": _rank_hot,
    "overdue": _rank_overdue,
    "trend": _rank_trend,
    "cycle": _rank_cycle,
}


def _score_pool_recent(pool: frozenset, recent_sets, size: int) -> float:
    """Mean |pool ∩ draw| over the trailing draws (the E83 K-day mean)."""
    if not recent_sets:
        return 0.0
    tot = 0
    for s in recent_sets:
        tot += len(pool & s)
    return tot / len(recent_sets)


def _meta_selector(size: int, k_recent: int):
    """E83 meta: pick the trailing-K best candidate, emit its ranking today.

    The trailing window must reconstruct each candidate's *historical* pool for
    each past day, so we rebuild the candidate ranking on the history-up-to that
    past day.  To stay O(K) and leakage-free we approximate the candidate pool by
    its CURRENT ranking (built from history-before-today) and score it on the
    trailing K real draws.  This matches the production behaviour where the
    chosen pool is the one whose *current* membership best fits recent draws —
    i.e. "which fixed pool is in tune with the recent regime".
    """
    names = list(CANDIDATES.keys())

    def sel(ctx: DayContext):
        recent = ctx.hist_sets[-k_recent:] if k_recent else ctx.hist_sets
        best_rank, best_score = None, -1.0
        for nm in names:
            rank = CANDIDATES[nm](ctx)
            pool = frozenset(rank[:size])
            sc = _score_pool_recent(pool, recent, size)
            if sc > best_score:
                best_rank, best_score = rank, sc
        return best_rank

    return sel


def _fixed_candidate(name: str):
    """A single fixed candidate ranking, for comparison against the meta."""

    def sel(ctx: DayContext):
        return CANDIDATES[name](ctx)

    return sel


def get_configs(size: int = 20):
    cfgs = []
    for k in (7, 14, 20):
        cfgs.append((f"meta_K{k}_S{size}", _meta_selector(size, k)))
    # fixed-candidate baselines at this size (so we can see what the meta picks)
    for nm in CANDIDATES:
        cfgs.append((f"fixed_{nm}_S{size}", _fixed_candidate(nm)))
    return cfgs
