#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E104 baseline audit family — one place that exercises EVERY per-number feature
family the user listed, as a small high-confidence core on top of the WE
candidate union.  Guarantees a complete, correct, leakage-free audit even before
the workflow agents add their own (more creative) selectors.

Each selector returns a SMALL core (target 6-12 numbers): take the family's
per-number signal, keep only numbers inside the WE candidate union (so we are
genuinely "picking from the WE quantiles"), and take the top-K by signal.

Honest expectation (KL8 is i.i.d. Bernoulli(0.25)): nearly everything lands at
~0.25.  The audit's job is to prove it cleanly, per family, with CI_lo vs 0.25.
"""

from __future__ import annotations

from experiments.e104_precision_core import features as F
from experiments.e104_precision_core.harness import (
    DayContext,
    NUMERIC_QUANTILES,
    cross_model_count,
)

CENTRAL_Q = ("0.4", "0.5", "0.6", "mean")


def _we_union(ctx: DayContext, quantiles=NUMERIC_QUANTILES) -> set[int]:
    u: set[int] = set()
    block = ctx.pred_raw.get("WeightedEnsemble", {})
    for q in quantiles:
        u |= block.get(q, {}).get("set", set())
    return u


def _top_k_in_union(scores: dict[int, float], union: set[int], k: int, reverse=True):
    cand = [(n, scores[n]) for n in union if n in scores]
    cand.sort(key=lambda x: x[1], reverse=reverse)
    return [n for n, _ in cand[:k]]


# ----- 冷热号 hot / cold -----
def _hot(window: int, k: int, cold: bool = False):
    def sel(ctx: DayContext):
        c = F.hot_counts(ctx.hist_sets, window)
        scores = {n: c.get(n, 0) for n in range(1, 81)}
        return _top_k_in_union(scores, _we_union(ctx), k, reverse=not cold)

    return sel


# ----- 遗漏号 overdue -----
def _overdue(k: int, anti: bool = False):
    def sel(ctx: DayContext):
        scores = F.gap_since_last(ctx.hist_sets)
        return _top_k_in_union(scores, _we_union(ctx), k, reverse=not anti)

    return sel


# ----- 周期号 / 趋势号 -----
def _cycle(period: int, k: int):
    def sel(ctx: DayContext):
        return _top_k_in_union(F.cycle_score(ctx.hist_sets, period), _we_union(ctx), k)

    return sel


def _trend(short: int, long: int, k: int):
    def sel(ctx: DayContext):
        return _top_k_in_union(
            F.trend_slope(ctx.hist_sets, short, long), _we_union(ctx), k
        )

    return sel


# ----- 除k residue classes -----
def _residue(k_mod: int, k: int, cold: bool = False):
    def sel(ctx: DayContext):
        return _top_k_in_union(
            F.residue_class_freq(ctx.hist_sets, k_mod, 30),
            _we_union(ctx),
            k,
            reverse=not cold,
        )

    return sel


# ----- 尾号 / 奇偶 -----
def _tail_deficit(k: int):
    def sel(ctx: DayContext):
        from collections import Counter

        recent = Counter()
        for s in ctx.hist_sets[-20:]:
            for n in s:
                recent[n % 10] += 1
        # favor numbers whose tail digit is under-represented recently
        scores = {n: -recent.get(n % 10, 0) for n in range(1, 81)}
        return _top_k_in_union(scores, _we_union(ctx), k)

    return sel


def _parity_revert(k: int):
    def sel(ctx: DayContext):
        recent_odd = sum(1 for s in ctx.hist_sets[-5:] for n in s if n % 2 == 1)
        recent_even = sum(1 for s in ctx.hist_sets[-5:] for n in s if n % 2 == 0)
        favor_even = recent_odd > recent_even
        scores = {n: (1 if (n % 2 == 0) == favor_even else 0) for n in range(1, 81)}
        return _top_k_in_union(scores, _we_union(ctx), k)

    return sel


# ----- 8 分区 zone deficit -----
def _zone_deficit(k: int):
    def sel(ctx: DayContext):
        from collections import Counter

        zc = Counter()
        for s in ctx.hist_sets[-15:]:
            for n in s:
                zc[min(7, (n - 1) // 10)] += 1
        scores = {n: -zc.get(min(7, (n - 1) // 10), 0) for n in range(1, 81)}
        return _top_k_in_union(scores, _we_union(ctx), k)

    return sel


# ----- cross-model consensus -----
def _consensus(quantile: str, ge: int):
    def sel(ctx: DayContext):
        c = cross_model_count(ctx.pred_raw, quantile, weighted=False)
        return [n for n, v in c.items() if v >= ge]

    return sel


# ----- Chronos agreement -----
def _chronos_agree(model: str):
    def sel(ctx: DayContext):
        cset = ctx.pred_raw.get(model, {}).get("mean", {}).get("set", set())
        weset = (
            ctx.pred_raw.get("WeightedEnsemble", {}).get("mean", {}).get("set", set())
        )
        return list(cset & weset)

    return sel


# ----- 相邻跨度 / setshape: tightest-span core from central union -----
def _adjacency_core(k: int):
    def sel(ctx: DayContext):
        union = sorted(_we_union(ctx, CENTRAL_Q))
        # pick the densest run of k numbers (smallest span window) — a "clustered" core
        if len(union) < k:
            return union
        best, best_span = union[:k], 1e9
        for i in range(len(union) - k + 1):
            window = union[i : i + k]
            span = window[-1] - window[0]
            if span < best_span:
                best, best_span = window, span
        return best

    return sel


def get_configs():
    cfgs = []
    # 冷热号
    for w in (20, 30):
        cfgs.append((f"hot_w{w}_k10", _hot(w, 10)))
        cfgs.append((f"cold_w{w}_k10", _hot(w, 10, cold=True)))
    # 遗漏号
    cfgs += [
        ("overdue_k10", _overdue(10)),
        ("antioverdue_k10", _overdue(10, anti=True)),
    ]
    # 周期 / 趋势
    cfgs += [("cycle7_k10", _cycle(7, 10)), ("trend10v40_k10", _trend(10, 40, 10))]
    # 除k
    for kmod in F.RESIDUE_MODULI:
        cfgs.append((f"residue_mod{kmod}_hot_k10", _residue(kmod, 10)))
    cfgs.append(("residue_mod7_cold_k10", _residue(7, 10, cold=True)))
    # 尾号 / 奇偶
    cfgs += [
        ("tail_deficit_k10", _tail_deficit(10)),
        ("parity_revert_k10", _parity_revert(10)),
    ]
    # 分区
    cfgs.append(("zone_deficit_k10", _zone_deficit(10)))
    # 共识
    cfgs += [
        ("consensus_mean_ge5", _consensus("mean", 5)),
        ("consensus_mean_ge6", _consensus("mean", 6)),
        ("consensus_0.5_ge6", _consensus("0.5", 6)),
    ]
    # Chronos 一致
    cfgs += [
        ("chronos2_we_agree", _chronos_agree("Chronos2")),
        ("chronos2smft_we_agree", _chronos_agree("Chronos2SmallFineTuned")),
    ]
    # 相邻跨度 / 聚类核
    cfgs.append(("adjacency_cluster_k10", _adjacency_core(10)))
    return cfgs
