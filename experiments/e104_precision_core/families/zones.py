#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E104 family ``zones`` — 8 分区 (zone) signals on the WE candidate union.

KL8 numbers 1..80 split into 8 zones of 10 (1-10, 11-20, ... 71-80).  The
hypotheses tested here:

  * zone-deficit (mean-revert): favor numbers in zones that were
    UNDER-represented in the last 15 draws (the classic 走势/回补 idea).
  * zone-momentum: the opposite — favor OVER-represented (hot) zones.
  * balanced core: enforce a per-zone cap so the core is evenly spread across
    zones (avoids clumping into one or two hot/cold zones), drawn from the WE
    union.
  * zone-signal ∩ WE certainty: among numbers whose zone is in deficit, keep
    only those the WE quantile stack is most certain about (high q_count).

All candidates are drawn from the WE band union (per the harness contract —
"pick high-certainty numbers from the WE quantiles"), then filtered/ranked by
the zone signal.  Per E88, the 8-zone走势曲线 itself has no lag-1 predictive
power (ρ<0.05); this audit checks whether zone-deficit combined with the WE
union yields per-number precision CI_lo > 0.25.  Honest prior: ~0.25.
"""

from __future__ import annotations

from collections import Counter

from experiments.e104_precision_core.families.all_baseline import (
    _top_k_in_union,
    _we_union,
)
from experiments.e104_precision_core.harness import DayContext

ZONE = lambda n: min(7, (n - 1) // 10)  # noqa: E731


def _zone_counts(ctx: DayContext, window: int) -> Counter:
    """Per-zone appearance count over the last ``window`` draws."""
    zc: Counter = Counter()
    for s in ctx.hist_sets[-window:]:
        for n in s:
            zc[ZONE(n)] += 1
    return zc


def _zone_signal(ctx: DayContext, window: int, deficit: bool) -> dict[int, float]:
    """Per-number score = its zone's (deficit | momentum) signal.

    deficit=True -> higher score for under-represented zones (mean-revert).
    deficit=False -> higher score for over-represented zones (momentum).
    """
    zc = _zone_counts(ctx, window)
    sign = -1.0 if deficit else 1.0
    return {n: sign * zc.get(ZONE(n), 0) for n in range(1, 81)}


# ----- zone-deficit / zone-momentum top-K from WE union -----
def _zone_topk(window: int, k: int, deficit: bool):
    def sel(ctx: DayContext):
        scores = _zone_signal(ctx, window, deficit)
        return _top_k_in_union(scores, _we_union(ctx), k)

    return sel


# ----- balanced core: cap per zone, drawn from WE union ranked by WE certainty -----
def _balanced(k: int, per_zone_cap: int):
    def sel(ctx: DayContext):
        union = _we_union(ctx)
        # rank candidates by WE certainty (q_count desc, tie-break tight band)
        ranked = sorted(
            union,
            key=lambda n: (
                ctx.we[n]["q_count"],
                -(ctx.we[n]["q_span"] if ctx.we[n]["q_span"] is not None else 9.9),
            ),
            reverse=True,
        )
        picks: list[int] = []
        zone_used: Counter = Counter()
        for n in ranked:
            if len(picks) >= k:
                break
            z = ZONE(n)
            if zone_used[z] < per_zone_cap:
                picks.append(n)
                zone_used[z] += 1
        return picks

    return sel


# ----- zone-deficit ∩ WE certainty: deficit zones, then top WE q_count -----
def _deficit_x_certainty(window: int, k: int, min_qcount: int):
    def sel(ctx: DayContext):
        zc = _zone_counts(ctx, window)
        if not zc:
            return []
        # zones below the per-zone mean count are "deficit" zones
        mean_z = sum(zc.values()) / 8.0
        deficit_zones = {z for z in range(8) if zc.get(z, 0) <= mean_z}
        union = _we_union(ctx)
        cand = [
            n
            for n in union
            if ZONE(n) in deficit_zones and ctx.we[n]["q_count"] >= min_qcount
        ]
        # rank by WE certainty, keep top-K
        cand.sort(key=lambda n: ctx.we[n]["q_count"], reverse=True)
        return cand[:k]

    return sel


def get_configs():
    return [
        # zone-deficit (mean-revert), K in {8,10,12}
        ("zones_deficit_w15_k8", _zone_topk(15, 8, deficit=True)),
        ("zones_deficit_w15_k10", _zone_topk(15, 10, deficit=True)),
        ("zones_deficit_w15_k12", _zone_topk(15, 12, deficit=True)),
        # zone-momentum (hot zones)
        ("zones_momentum_w15_k10", _zone_topk(15, 10, deficit=False)),
        # balanced core (cap 2 per zone) ranked by WE certainty
        ("zones_balanced_cap2_k10", _balanced(10, 2)),
        ("zones_balanced_cap2_k12", _balanced(12, 2)),
        # zone-deficit ∩ WE certainty (q_count >= 4)
        ("zones_deficit_x_cert_w15_k10", _deficit_x_certainty(15, 10, 4)),
        # tighter deficit window
        ("zones_deficit_w10_k10", _zone_topk(10, 10, deficit=True)),
    ]
