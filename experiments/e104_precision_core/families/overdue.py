#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E104 family ``overdue`` — 遗漏号 (gap-since-last) precision audit.

Baseline (all_baseline.py) already showed nominal overdue_k10 = 0.2748
(ci_lo .252, p .013) — a nominal lead that did NOT survive BH-FDR.  This family
probes the overdue signal more carefully:

  * K sweep (smaller cores, K = 6 / 8 / 12) on the WE candidate union.
  * Gap threshold cores (absolute "遗漏 >= T" cut, then intersect WE union).
  * Overdue within zones (pick the most-overdue number per 8-zone, ∩ union).
  * Overdue ∩ cold (intersect the most-overdue with the coldest — tests whether
    the two are the SAME signal).

CRITICAL diagnostic (per brief): the overdue core and the cold core are almost
certainly the SAME numbers.  We quantify it: ``gap_since_last`` is the lag to the
last appearance; ``hot_counts`` (low) is the count in a recent window.  A number
unseen in the last W draws has gap >= W AND hot_count 0 — so the top-K overlap is
expected to be very high.  The overlap is logged to stderr during the run so we
can report it honestly.

Honest expectation: KL8 is i.i.d. Bernoulli(0.25); overdue carries no real edge,
so every config should land ~0.25 with ci_lo straddling the baseline.
"""

from __future__ import annotations

import sys

from experiments.e104_precision_core import features as F
from experiments.e104_precision_core.families.all_baseline import (
    _top_k_in_union,
    _we_union,
)
from experiments.e104_precision_core.harness import DayContext

_OVERLAP_ACCUM = {"jac": [], "inter": [], "logged_example": False}


def _overdue_topk(ctx: DayContext, k: int) -> list[int]:
    """Top-k most-overdue numbers restricted to the WE candidate union."""
    scores = F.gap_since_last(ctx.hist_sets)
    return _top_k_in_union(scores, _we_union(ctx), k, reverse=True)


def _overdue_k(k: int):
    def sel(ctx: DayContext):
        return _overdue_topk(ctx, k)

    return sel


def _overdue_gap_threshold(min_gap: int):
    """Absolute cut: numbers whose gap >= ``min_gap``, then ∩ WE union.

    Pool size is data-driven (varies per day); a higher threshold -> tighter,
    rarer core.  Empty days are skipped by the harness."""

    def sel(ctx: DayContext):
        scores = F.gap_since_last(ctx.hist_sets)
        union = _we_union(ctx)
        return [n for n in union if scores.get(n, 0) >= min_gap]

    return sel


def _overdue_per_zone(per_zone: int):
    """Most-overdue ``per_zone`` numbers in EACH of the 8 zones, ∩ WE union.

    Spreads the core across zones instead of letting one cold zone dominate —
    tests whether zone-balanced overdue differs from a flat top-K."""

    def sel(ctx: DayContext):
        scores = F.gap_since_last(ctx.hist_sets)
        union = _we_union(ctx)
        picks: list[int] = []
        for z in range(8):
            zone_members = [n for n in union if min(7, (n - 1) // 10) == z]
            zone_members.sort(key=lambda n: scores.get(n, 0), reverse=True)
            picks.extend(zone_members[:per_zone])
        return picks

    return sel


def _overdue_and_cold(window: int, k: int):
    """Intersection of the top-K most-overdue and the K coldest (by recent
    count) within the WE union.  Also logs the overlap of the two top-K cores
    (once) so the report can state how correlated overdue and cold are."""

    def sel(ctx: DayContext):
        gap = F.gap_since_last(ctx.hist_sets)
        cold = F.hot_counts(ctx.hist_sets, window)
        union = _we_union(ctx)
        # cold score: fewer appearances -> colder; use negative count for top-k
        cold_scores = {n: -cold.get(n, 0) for n in range(1, 81)}
        overdue_core = set(_top_k_in_union(gap, union, k, reverse=True))
        cold_core = set(_top_k_in_union(cold_scores, union, k, reverse=True))
        inter = len(overdue_core & cold_core)
        union_sz = len(overdue_core | cold_core)
        jac = inter / union_sz if union_sz else 0.0
        _OVERLAP_ACCUM["jac"].append(jac)
        _OVERLAP_ACCUM["inter"].append(inter)
        if not _OVERLAP_ACCUM["logged_example"]:
            print(
                f"[overdue∩cold diag] date={ctx.date} k={k} w={window} "
                f"overdue={sorted(overdue_core)} cold={sorted(cold_core)} "
                f"|∩|={inter} jaccard={jac:.3f}",
                file=sys.stderr,
            )
            _OVERLAP_ACCUM["logged_example"] = True
        return sorted(overdue_core & cold_core)

    return sel


def overlap_summary() -> str:
    import numpy as np

    if not _OVERLAP_ACCUM["jac"]:
        return "no overlap samples collected"
    return (
        f"overdue-vs-cold top-K overlap over {len(_OVERLAP_ACCUM['jac'])} days: "
        f"mean jaccard={np.mean(_OVERLAP_ACCUM['jac']):.3f} "
        f"mean |∩|={np.mean(_OVERLAP_ACCUM['inter']):.2f}"
    )


def get_configs():
    return [
        # K sweep on the WE candidate union (smaller, tighter cores)
        ("overdue_union_k6", _overdue_k(6)),
        ("overdue_union_k8", _overdue_k(8)),
        ("overdue_union_k12", _overdue_k(12)),
        # absolute gap-threshold cores (data-driven pool size)
        ("overdue_gap_ge20", _overdue_gap_threshold(20)),
        ("overdue_gap_ge30", _overdue_gap_threshold(30)),
        # zone-balanced overdue
        ("overdue_per_zone1", _overdue_per_zone(1)),
        # overdue ∩ cold (same-signal test)
        ("overdue_and_cold_w20_k10", _overdue_and_cold(20, 10)),
        ("overdue_and_cold_w30_k12", _overdue_and_cold(30, 12)),
    ]
