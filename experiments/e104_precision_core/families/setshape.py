#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E104 family ``setshape`` — 和值 / AC值 / 跨距 / 相邻跨度 as SET-level filters.

Hypothesis: a high-confidence core should not only contain WE-favored numbers,
it should also form a set whose *shape* statistics (sum, AC value, span, max
adjacent gap) look like a typical recent draw.  If the model + a "plausible
shape" prior together carved out a sub-pool that hits > 0.25, that would be a
real edge.

All scoring is leakage-free: shape targets come from ``features.historical_band``
over the last 100 historical draws (issue < date), candidates come from the WE
band union, and the actual draw is never visible to the selector.

Honest prior (E89/E100-E103): KL8 ≈ i.i.d. Bernoulli(0.25); set-shape constraints
are draw-level descriptors with no per-number predictive content, so we expect
precision ≈ 0.25.  This family proves it cleanly per construction.

Cores target 8-12 numbers (per family brief).
"""

from __future__ import annotations

from experiments.e104_precision_core import features as F
from experiments.e104_precision_core.families.all_baseline import _we_union
from experiments.e104_precision_core.harness import DayContext

CENTRAL_Q = ("0.4", "0.5", "0.6", "mean")


# ------------------------------------------------------------------
# Shape-stat helpers
# ------------------------------------------------------------------
def _band_center(ctx: DayContext, fn, window: int = 100) -> float:
    """Center (median) of a set statistic over the last ``window`` draws.

    Note the historical draws have 20 numbers; our cores have ~8-12, so the
    absolute level of sum/span differs.  We therefore use the band only as a
    *direction* prior (what a 'central' draw looks like) and, for scale-sensitive
    stats, scale by the core/draw size ratio.  Returns the empirical median."""
    lo, hi = F.historical_band(ctx.hist_sets, fn, window=window, lo_q=0.5, hi_q=0.5)
    return (lo + hi) / 2.0


def _scaled_target(ctx: DayContext, fn, k: int, window: int = 100) -> float:
    """Median of ``fn`` over recent 20-number draws, scaled to a k-number core
    by the k/20 ratio (appropriate for additive stats like sum / span)."""
    return _band_center(ctx, fn, window) * (k / 20.0)


# ------------------------------------------------------------------
# Selector 1: keep-in-band greedy on SUM
#   Start from WE union (central), greedily add the union number that keeps the
#   running set sum closest to the scaled historical-median sum, until k.
# ------------------------------------------------------------------
def _greedy_sum(k: int, central: bool = True):
    quants = CENTRAL_Q if central else None

    def sel(ctx: DayContext):
        union = sorted(_we_union(ctx, quants) if quants else _we_union(ctx))
        if len(union) <= k:
            return union
        target = _scaled_target(ctx, F.set_sum, k)
        core: list[int] = []
        remaining = set(union)
        # seed with the union median number (most "central" magnitude)
        cur_sum = 0
        while len(core) < k and remaining:
            best_n, best_gap = None, float("inf")
            need = k - len(core)
            # ideal per-remaining contribution to land on target
            for n in remaining:
                proj = cur_sum + n
                # how far the projected sum is from a proportional path to target
                ideal = target * (len(core) + 1) / k
                gap = abs(proj - ideal)
                if gap < best_gap:
                    best_gap, best_n = gap, n
            core.append(best_n)
            cur_sum += best_n
            remaining.discard(best_n)
            need  # noqa: B018 (kept for readability)
        return core

    return sel


# ------------------------------------------------------------------
# Selector 2: keep-in-band greedy on multi-stat (sum + span)
#   Greedily build the core minimizing combined normalized deviation of the
#   running (sum, span) from their scaled historical medians.
# ------------------------------------------------------------------
def _greedy_sum_span(k: int):
    def sel(ctx: DayContext):
        union = sorted(_we_union(ctx, CENTRAL_Q))
        if len(union) <= k:
            return union
        t_sum = _scaled_target(ctx, F.set_sum, k)
        # span target uses raw median (span scales with span of selected set,
        # roughly proportional to coverage; use k/20 scale as a soft prior)
        t_span = _scaled_target(ctx, F.set_span, k)
        core: list[int] = []
        remaining = set(union)
        while len(core) < k and remaining:
            best_n, best_cost = None, float("inf")
            for n in remaining:
                cand = core + [n]
                s = F.set_sum(cand)
                sp = F.set_span(cand)
                # proportional targets along the build path
                frac = len(cand) / k
                cost = abs(s - t_sum * frac) / max(1.0, t_sum) + abs(
                    sp - t_span * frac
                ) / max(1.0, t_span)
                if cost < best_cost:
                    best_cost, best_n = cost, n
            core.append(best_n)
            remaining.discard(best_n)
        return core

    return sel


# ------------------------------------------------------------------
# Selector 3: rank-by-centrality
#   For each union number, score = how much including it KEEPS the full-union
#   set stats central (low marginal deviation).  Pick top-k lowest deviation.
#   This is the "rank union numbers by how central they keep running stats" arm.
# ------------------------------------------------------------------
def _rank_centrality(k: int, use_ac: bool = False):
    def sel(ctx: DayContext):
        union = sorted(_we_union(ctx, CENTRAL_Q))
        if len(union) <= k:
            return union
        t_sum = _scaled_target(ctx, F.set_sum, len(union))
        t_adj = _band_center(ctx, F.adjacent_span)  # raw max-gap median
        full_sum = F.set_sum(union)
        scores: dict[int, float] = {}
        for n in union:
            rest = [x for x in union if x != n]
            # leave-one-out deviation: prefer numbers whose removal pushes the
            # set AWAY from central (i.e. they were holding it central).
            dev_with = abs(full_sum - t_sum)
            dev_without = abs(F.set_sum(rest) - t_sum)
            sum_centrality = dev_without - dev_with  # >0 => n keeps it central
            adj_pen = 0.0
            if use_ac:
                adj_pen = -abs(F.adjacent_span(rest) - t_adj)
            scores[n] = sum_centrality + adj_pen
        ranked = sorted(union, key=lambda n: scores[n], reverse=True)
        return ranked[:k]

    return sel


# ------------------------------------------------------------------
# Selector 4: AC-value targeting greedy
#   Build a core whose AC value (spread/diversity of pairwise diffs) matches the
#   scaled historical AC median — tests whether "well-spread" cores hit more.
# ------------------------------------------------------------------
def _greedy_ac(k: int):
    def sel(ctx: DayContext):
        union = sorted(_we_union(ctx, CENTRAL_Q))
        if len(union) <= k:
            return union
        # AC value historical median (size-robust ac_value), scaled mildly
        t_ac = _band_center(ctx, F.ac_value)
        core: list[int] = [union[len(union) // 2]]  # seed center
        remaining = set(union) - set(core)
        while len(core) < k and remaining:
            best_n, best_gap = None, float("inf")
            for n in remaining:
                cand = core + [n]
                # target AC scales with set size; approximate by k-proportion
                frac = len(cand) / k
                gap = abs(F.ac_value(cand) - t_ac * frac)
                if gap < best_gap:
                    best_gap, best_n = gap, n
            core.append(best_n)
            remaining.discard(best_n)
        return sorted(core)

    return sel


def get_configs():
    return [
        # keep-in-band greedy on sum
        ("setshape_greedy_sum_k8", _greedy_sum(8)),
        ("setshape_greedy_sum_k10", _greedy_sum(10)),
        ("setshape_greedy_sum_k12", _greedy_sum(12)),
        # multi-stat greedy (sum + span)
        ("setshape_greedy_sumspan_k10", _greedy_sum_span(10)),
        # rank-by-centrality
        ("setshape_rank_central_k10", _rank_centrality(10)),
        ("setshape_rank_central_adj_k10", _rank_centrality(10, use_ac=True)),
        # AC-value targeting
        ("setshape_greedy_ac_k10", _greedy_ac(10)),
        ("setshape_greedy_ac_k12", _greedy_ac(12)),
    ]
