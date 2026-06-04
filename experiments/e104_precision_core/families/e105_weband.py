#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E105 — WE/AG 分位带密度 (user core scheme).  Family key: e105_weband.

The user's "核心方案": build a density pool from the WeightedEnsemble (and a
per-model) 9-quantile bands.  A number that shows up in MANY of the 9 quantile
order-statistic bands is treated as "high certainty"; ties broken by cross-model
consensus (how many of the base models also place the number in their central
'mean' row).  Take the top-S as the pool.

Ranked selectors (DayContext -> Iterable[int] in priority order):
  * weband_qcount          : rank by WE q_count, tie -> cross-model mean count
  * weband_qcount_median   : rank by WE q_count, tie -> in_median then consensus
  * weband_consensus_first : rank by cross-model mean consensus, tie -> q_count
  * weband_c2smft          : same q_count ranking but on Chronos2SmallFineTuned
                              band density (the model the user called out)
  * weband_c2smft_blend    : sum of WE q_count + C2SMFT q_count (band density blend)

THEOREM REMINDER: every number is marginally 0.25, so any pre-draw ranking gives
hits ~ Hypergeometric(80,20,S).  These selectors only re-order numbers; under
i.i.d. the mean is pinned to 0.25*S and the tail to the null.  We measure with
density_evaluate split FULL / H1 / H2 to separate a genuine stationary edge from
the known Q4 zone-1-20 recency drift.  The size-matched control is fixed-low
[1..80] (range(1,81)), which exhibits the same H2 drift.
"""

from __future__ import annotations

from typing import Iterable

from experiments.e104_precision_core.harness import (
    ALL_NUMBERS,
    DayContext,
    NUMERIC_QUANTILES,
    cross_model_count,
    quantile_table,
)


def _we_band_rank(ctx: DayContext) -> list[int]:
    """Numbers ranked by WE q_count desc, tie-broken by cross-model mean
    consensus desc, then by number asc (deterministic)."""
    cons = cross_model_count(ctx.pred_raw, "mean", weighted=False)
    we = ctx.we

    def key(n: int):
        return (-we[n]["q_count"], -float(cons.get(n, 0.0)), n)

    return sorted(ALL_NUMBERS, key=key)


def _we_band_rank_median(ctx: DayContext) -> list[int]:
    """WE q_count desc, tie -> in_median (central band membership) -> consensus."""
    cons = cross_model_count(ctx.pred_raw, "mean", weighted=False)
    we = ctx.we

    def key(n: int):
        return (
            -we[n]["q_count"],
            0 if we[n]["in_median"] else 1,
            -float(cons.get(n, 0.0)),
            n,
        )

    return sorted(ALL_NUMBERS, key=key)


def _consensus_first_rank(ctx: DayContext) -> list[int]:
    """Cross-model 'mean' consensus desc first, tie -> WE q_count desc."""
    cons = cross_model_count(ctx.pred_raw, "mean", weighted=False)
    we = ctx.we

    def key(n: int):
        return (-float(cons.get(n, 0.0)), -we[n]["q_count"], n)

    return sorted(ALL_NUMBERS, key=key)


def _model_band_rank(ctx: DayContext, model: str) -> list[int]:
    """Band density of ONE model's 9 quantiles, tie -> WE consensus -> number."""
    table = quantile_table(ctx.pred_raw, model)
    cons = cross_model_count(ctx.pred_raw, "mean", weighted=False)

    def key(n: int):
        return (-table[n]["q_count"], -float(cons.get(n, 0.0)), n)

    return sorted(ALL_NUMBERS, key=key)


def _blend_band_rank(ctx: DayContext, model: str) -> list[int]:
    """Sum of WE q_count + model q_count (combined band density)."""
    table = quantile_table(ctx.pred_raw, model)
    we = ctx.we
    cons = cross_model_count(ctx.pred_raw, "mean", weighted=False)

    def key(n: int):
        blended = we[n]["q_count"] + table[n]["q_count"]
        return (-blended, -float(cons.get(n, 0.0)), n)

    return sorted(ALL_NUMBERS, key=key)


# ---- ranked-selector factories ----
def weband_qcount():
    return _we_band_rank


def weband_qcount_median():
    return _we_band_rank_median


def weband_consensus_first():
    return _consensus_first_rank


def weband_c2smft():
    def sel(ctx: DayContext) -> Iterable[int]:
        return _model_band_rank(ctx, "Chronos2SmallFineTuned")

    return sel


def weband_c2smft_blend():
    def sel(ctx: DayContext) -> Iterable[int]:
        return _blend_band_rank(ctx, "Chronos2SmallFineTuned")

    return sel


def fixed_low():
    """Size-matched control: numbers 1..80 in order (top-S = 1..S)."""

    def sel(ctx: DayContext) -> Iterable[int]:
        return list(range(1, 81))

    return sel


# expose the numeric-quantiles tuple so callers know the band depth (9)
N_BANDS = len(NUMERIC_QUANTILES)


def get_configs():
    """Return (name, ranked_selector) pairs for the density harness."""
    return [
        ("weband_qcount", weband_qcount()),
        ("weband_qcount_median", weband_qcount_median()),
        ("weband_consensus_first", weband_consensus_first()),
        ("weband_c2smft", weband_c2smft()),
        ("weband_c2smft_blend", weband_c2smft_blend()),
        ("fixed_low_control", fixed_low()),
    ]
