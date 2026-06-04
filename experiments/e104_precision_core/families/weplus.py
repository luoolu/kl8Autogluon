#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E104 family ``weplus`` — WE 分位确定性 (candidate generator).

Extends the WeightedEnsemble per-number certainty signal beyond the plain
``q_count >= t`` thresholds in ``we.py``.  Per the E104 brief, every core is
drawn from the WE central-band union (``_we_union``) and then ranked by a WE
certainty signal, kept SMALL (K in {5, 8, 12}).

Signals tried (all strictly pre-draw):
  * q_count-weighted top-K inside the *central* union (0.4/0.5/0.6/mean) — the
    "consensus middle band" the user asked about;
  * in_mean & in_median stable core (numbers the WE places on BOTH the mean
    ladder row and the median row — a tighter certainty intersection);
  * tight + central band: high q_count AND small q_span AND a central q_lo/q_hi
    (numbers that sit consistently in one tight central band);
  * q_count combined with cold recency: among the high-q_count WE candidates,
    prefer the ones that are cold (least seen in the last 20 draws) — pairs the
    nominal baseline lead (cold_w20) with WE certainty.

HONEST PRIOR (E89/E100-E103): KL8 ~ i.i.d. Bernoulli(0.25); the WE 'mean' row is
the order-statistic ladder (precision 0.247).  We expect ~0.25 everywhere.  The
audit's job is to confirm or refute that cleanly with CI_lo vs 0.25.
"""

from __future__ import annotations

from experiments.e104_precision_core import features as F
from experiments.e104_precision_core.families.all_baseline import (
    _top_k_in_union,
    _we_union,
)
from experiments.e104_precision_core.harness import DayContext

CENTRAL_Q = ("0.4", "0.5", "0.6", "mean")


# ---- 1. q_count-weighted top-K within the central union ----
def _qcount_central(k: int):
    """Top-K by WE q_count, restricted to the central-band union."""

    def sel(ctx: DayContext):
        scores = {n: info["q_count"] for n, info in ctx.we.items()}
        return _top_k_in_union(scores, _we_union(ctx, CENTRAL_Q), k)

    return sel


# ---- 2. in_mean & in_median stable core ----
def _mean_median_core(ctx: DayContext):
    """Numbers the WE places on BOTH the mean ladder row and the median row.

    No K cap — this is a natural intersection (its size is data-driven, typically
    ~13-15), so the pool may exceed the small-core target; reported for honesty.
    """
    return [n for n, info in ctx.we.items() if info["in_mean"] and info["in_median"]]


# ---- 3. tight + central band numbers ----
def _tight_central(min_count: int, max_span: float, k: int):
    """High q_count, tight q_span, AND centred (q_lo/q_hi straddle the middle).

    A 'stable central column' number: appears in many quantile rows, within a
    narrow band, and that band is anchored around the central quantiles.
    """

    def sel(ctx: DayContext):
        cand: list[tuple[int, float]] = []
        for n, info in ctx.we.items():
            qc = info["q_count"]
            span = info["q_span"]
            lo, hi = info["q_lo"], info["q_hi"]
            if qc < min_count or span is None or lo is None or hi is None:
                continue
            if span > max_span:
                continue
            mid = (lo + hi) / 2.0
            if not (0.3 <= mid <= 0.7):  # band centred around the middle quantiles
                continue
            # rank: more rows, tighter band -> higher certainty
            cand.append((n, qc - span))
        cand.sort(key=lambda x: x[1], reverse=True)
        picks = [n for n, _ in cand]
        return picks[:k] if k else picks

    return sel


# ---- 4. q_count high WE candidates, then coldest recency ----
def _qcount_then_cold(min_count: int, k: int, window: int = 20):
    """Among WE high-q_count candidates (central union), keep the coldest K.

    Pairs WE certainty with the strongest nominal baseline lead (cold_w20).
    """

    def sel(ctx: DayContext):
        union = _we_union(ctx, CENTRAL_Q)
        cand = [n for n in union if ctx.we[n]["q_count"] >= min_count]
        if not cand:
            return []
        hot = F.hot_counts(ctx.hist_sets, window)
        cand.sort(key=lambda n: hot.get(n, 0))  # coldest first
        return cand[:k] if k else cand

    return sel


def get_configs():
    cfgs = []
    # 1. q_count-weighted top-K in central union
    for k in (5, 8, 12):
        cfgs.append((f"weplus_qcount_central_k{k}", _qcount_central(k)))
    # 2. in_mean & in_median stable core (size data-driven)
    cfgs.append(("weplus_mean_median_core", _mean_median_core))
    # 3. tight + central band (two strictness levels)
    cfgs.append(("weplus_tight_central_c6_sp0.4_k8", _tight_central(6, 0.4, 8)))
    cfgs.append(("weplus_tight_central_c7_sp0.3_k12", _tight_central(7, 0.3, 12)))
    # 4. q_count high then coldest recency
    cfgs.append(("weplus_qcount6_cold20_k8", _qcount_then_cold(6, 8)))
    cfgs.append(("weplus_qcount5_cold20_k12", _qcount_then_cold(5, 12)))
    return cfgs
