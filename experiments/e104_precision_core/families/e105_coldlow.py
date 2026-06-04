#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E105 — 冷/低号 + 前瞻检验 (key: e105_coldlow).

The lead from the Q4 audit: a cold / overdue / low-number ranked pool of size
30-35 posts a full-window mean+tail beat (e.g. cold_overdue S=35 full z=+2.51),
but that beat is ENTIRELY in the second half — H1 is null (z=+0.03), Q4 is hot
(z=+3.84).  A trivial fixed pool of numbers 1..S shows the SAME H2 drift,
proving the "edge" is board-level recent noise (zone 1-20 over-hitting in Q4 by
~1.7pp, ~1.5σ), not strategy cleverness.

This family does the STRICT forward test.  There is no in-sample tuning to do —
the H2/Q4 beat cannot be known in advance from H1.  We build faithful,
leakage-free ranked selectors for the CORE MECHANISM and let density_evaluate
decompose FULL / H1 / H2 (and per-quarter via the runner).

Selectors (each a DayContext -> ranked Iterable[int], top-S forms the pool):
  * cold_low      : numbers ranked by coldness over a long window, ties broken by
                    low number value (the "cold + low" lead, mechanism-faithful).
  * overdue_low   : numbers ranked by gap-since-last (overdue), ties to low value.
  * cold_overdue  : blend of cold-rank + overdue-rank (the headline lead pool).
  * fixed_low     : numbers 1..80 in ascending order — the CONTROL.  If a real
                    selector's H2 beat ~ matches fixed_low's at the same size,
                    the "edge" IS the zone drift, not the scheme.
  * zone_under    : ADAPTIVE — bet the currently under-hit 8-zones (condition on
                    recent zone imbalance, out-of-sample).  Tests whether chasing
                    the recent zone deficit helps forward, or chases noise.

All ranking uses only pre-draw info (hist_sets), so it cannot leak.  Sizes are
the scheme's native 30 and 35.
"""

from __future__ import annotations

from experiments.e104_precision_core import features as F
from experiments.e104_precision_core.harness import DayContext


def _rank_low_tiebreak(scores: dict[int, float], reverse: bool):
    """Rank 1..80 by `scores` (reverse=True => high score first), breaking ties
    toward LOW number value (the cold/low lead favors small numbers)."""
    return [
        n
        for n, _ in sorted(
            ((n, scores.get(n, 0.0)) for n in range(1, 81)),
            key=lambda x: (-x[1] if reverse else x[1], x[0]),
        )
    ]


# ----- cold + low (the lead) -----
def _cold_low(window: int):
    def sel(ctx: DayContext):
        c = F.hot_counts(ctx.hist_sets, window)
        # coldness = negative recent appearance count; ties -> low number first
        scores = {n: -float(c.get(n, 0)) for n in range(1, 81)}
        return _rank_low_tiebreak(scores, reverse=True)

    return sel


# ----- overdue + low -----
def _overdue_low():
    def sel(ctx: DayContext):
        gap = F.gap_since_last(ctx.hist_sets)
        scores = {n: float(gap.get(n, 0)) for n in range(1, 81)}
        return _rank_low_tiebreak(scores, reverse=True)

    return sel


# ----- cold + overdue blend (headline pool) -----
def _cold_overdue(window: int):
    def sel(ctx: DayContext):
        c = F.hot_counts(ctx.hist_sets, window)
        gap = F.gap_since_last(ctx.hist_sets)
        # rank-sum of coldness and overdue-ness, normalized to [0,1] each
        cold = {n: -float(c.get(n, 0)) for n in range(1, 81)}
        gp = {n: float(gap.get(n, 0)) for n in range(1, 81)}

        def norm(d):
            lo, hi = min(d.values()), max(d.values())
            rng = hi - lo or 1.0
            return {n: (v - lo) / rng for n, v in d.items()}

        cn, gn = norm(cold), norm(gp)
        scores = {n: cn[n] + gn[n] for n in range(1, 81)}
        return _rank_low_tiebreak(scores, reverse=True)

    return sel


# ----- fixed-low CONTROL -----
def _fixed_low():
    def sel(ctx: DayContext):
        return list(range(1, 81))

    return sel


# ----- adaptive: bet currently under-hit zones (condition on recent imbalance) -----
def _zone_under(window: int):
    """Rank numbers by how UNDER-hit their 8-zone has been over the last
    `window` draws (deficit vs expected), ties to low number value.  Pure
    out-of-sample chasing of the recent zone imbalance."""

    def sel(ctx: DayContext):
        from collections import Counter

        w = ctx.hist_sets[-window:]
        zc = Counter()
        for s in w:
            for n in s:
                zc[min(7, (n - 1) // 10)] += 1
        # expected per zone = window * 20 * 10/80 = window * 2.5
        exp = len(w) * 2.5
        # deficit (positive => under-hit => we want it)
        zdef = {z: exp - zc.get(z, 0) for z in range(8)}
        scores = {n: zdef[min(7, (n - 1) // 10)] for n in range(1, 81)}
        return _rank_low_tiebreak(scores, reverse=True)

    return sel


def get_configs():
    cfgs = []
    for size in (30, 35):
        cfgs.append((f"cold_low_w30_{size}", size, _cold_low(30)))
        cfgs.append((f"overdue_low_{size}", size, _overdue_low()))
        cfgs.append((f"cold_overdue_w30_{size}", size, _cold_overdue(30)))
        cfgs.append((f"zone_under_w15_{size}", size, _zone_under(15)))
        cfgs.append((f"fixed_low_CONTROL_{size}", size, _fixed_low()))
    return cfgs
