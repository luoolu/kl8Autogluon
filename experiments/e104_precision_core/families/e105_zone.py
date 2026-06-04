#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E105 — zone-rebalance ranked selector (re-measure E88 "分区再平衡").

MECHANISM (faithful approximation of E88 zone_rebalance_pool_set):
  * Build a candidate pool from the WeightedEnsemble quantile union, scored by a
    vote signal = how many WE quantile bands ({0.1..0.9} + mean) contain each
    number (the "vote_sum" E88 used to decide swap direction).
  * The board has 8 zones (1-10, ..., 71-80).  A perfectly balanced size-20 pool
    holds 2.5 per zone.  E88 nudges the greedy vote-ranked pool toward zones that
    are *under-represented* relative to that ideal, doing vote-aware swaps: drop
    the lowest-vote member of an over-filled zone, add the highest-vote candidate
    from an under-filled zone.
  * Implemented as a single ranked selector: numbers are ordered by a combined key
    (zone-quota priority first, then vote_sum), so the top-S form a zone-balanced,
    vote-aware pool.  This reproduces E88's "even spread + vote-aware swap" without
    needing the exact historical swap loop.

LEAKAGE: only WE predictions (pre-draw) + zone arithmetic are used.  No draw info.

Compared against the fixed-low control [1..80] at the same size to see whether any
H2 beat is the board-level zone drift rather than the scheme.
"""

from __future__ import annotations

from collections import Counter

from experiments.e104_precision_core.harness import (
    DayContext,
    NUMERIC_QUANTILES,
)

ALL_Q = tuple(NUMERIC_QUANTILES) + ("mean",)
N_ZONES = 8


def _zone(n: int) -> int:
    return min(7, (n - 1) // 10)


def _we_vote(ctx: DayContext) -> dict[int, int]:
    """vote_sum: # of WE quantile bands (+mean) whose 20-set contains each number."""
    block = ctx.pred_raw.get("WeightedEnsemble", {})
    votes: Counter = Counter()
    for q in ALL_Q:
        for n in block.get(q, {}).get("set", set()):
            votes[n] += 1
    return {n: votes.get(n, 0) for n in range(1, 81)}


def _zone_balanced_ranked(ctx: DayContext, size: int) -> list[int]:
    """Round-robin over zones by descending vote, capping each zone near the ideal
    quota (size/8), then relax the cap to fill remaining slots.  Emits numbers in
    the priority order that yields a zone-balanced, vote-aware top-``size`` pool."""
    votes = _we_vote(ctx)
    # candidates that the WE union actually voted for (vote>=1), best-vote first
    union = [n for n in range(1, 81) if votes[n] > 0]
    if len(union) < size:
        # fall back: include all numbers, still vote-aware
        union = list(range(1, 81))
    # per-zone candidate queues, sorted by descending vote then ascending number
    by_zone: dict[int, list[int]] = {z: [] for z in range(N_ZONES)}
    for n in sorted(union, key=lambda x: (-votes[x], x)):
        by_zone[_zone(n)].append(n)

    quota = size / N_ZONES  # ideal per-zone count (e.g. 2.5 for size 20)
    ranked: list[int] = []
    picked_per_zone = [0] * N_ZONES
    cursor = {z: 0 for z in range(N_ZONES)}

    # Pass 1: fill toward the integer quota floor/ceil, prioritising the zone that
    # is furthest below its ideal share (most under-represented) at each step.
    while len(ranked) < size:
        # eligible zones still under the soft cap with remaining candidates
        cap = (len(ranked) // N_ZONES) + 1  # grows so we never deadlock
        best_z = -1
        best_key = None
        for z in range(N_ZONES):
            if cursor[z] >= len(by_zone[z]):
                continue
            if picked_per_zone[z] >= cap and picked_per_zone[z] >= 1:
                continue
            n = by_zone[z][cursor[z]]
            # deficit = how far this zone is below its ideal share (larger -> pick)
            deficit = quota - picked_per_zone[z]
            key = (deficit, votes[n], -n)
            if best_key is None or key > best_key:
                best_key, best_z = key, z
        if best_z == -1:
            # all soft-capped; relax by taking the globally best remaining
            rem = [
                (z, by_zone[z][cursor[z]])
                for z in range(N_ZONES)
                if cursor[z] < len(by_zone[z])
            ]
            if not rem:
                break
            z, n = max(rem, key=lambda t: (votes[t[1]], -t[1]))
            best_z = z
        n = by_zone[best_z][cursor[best_z]]
        cursor[best_z] += 1
        picked_per_zone[best_z] += 1
        ranked.append(n)
    return ranked


def make_zone_selector(size: int):
    def sel(ctx: DayContext):
        return _zone_balanced_ranked(ctx, size)

    return sel


def make_fixed_low():
    """Control: numbers 1..80 in order -> top-S is the fixed-low pool 1..S."""

    def sel(ctx: DayContext):
        return list(range(1, 81))

    return sel


def get_configs():
    cfgs = []
    for s in (20, 25, 30):
        cfgs.append((f"zone_rebalance_{s}", make_zone_selector(s), s))
    cfgs.append(("fixed_low_control", make_fixed_low(), 20))
    return cfgs
