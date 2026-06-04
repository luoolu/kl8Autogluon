#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E104 family: 尾号 (tail-digit) + 奇偶 (parity).

Baseline lead from the 29-config sweep: ``parity_revert`` = 0.271 (p .029,
ci_lo .248) — a *nominal* lead that did NOT survive BH-FDR.  This family probes
whether that lead is real by:

  * varying the parity-reversion lookback {3, 5, 10},
  * scoring tail-digit deficit / surplus over recent windows {10, 20},
  * combining parity-reversion WITH tail-digit deficit (parity ∩ tail).

Every selector picks a SMALL core (k≈8-10) from the WeightedEnsemble candidate
UNION, then ranks the union members by the family signal.  Honest expectation:
KL8 is i.i.d. Bernoulli(0.25); parity/tail are deterministic partitions of the
80 numbers with no memory, so reversion signals should land ~0.25.
"""

from __future__ import annotations

from collections import Counter

from experiments.e104_precision_core.families.all_baseline import (
    _top_k_in_union,
    _we_union,
)
from experiments.e104_precision_core.harness import DayContext


# ---------- parity reversion (favor the under-drawn parity over a lookback) ----------
def _parity_revert(lookback: int, k: int):
    def sel(ctx: DayContext):
        odd = sum(1 for s in ctx.hist_sets[-lookback:] for n in s if n % 2 == 1)
        even = sum(1 for s in ctx.hist_sets[-lookback:] for n in s if n % 2 == 0)
        # favor the parity that has been UNDER-represented (mean-reversion bet)
        favor_even = odd > even
        scores = {n: (1 if (n % 2 == 0) == favor_even else 0) for n in range(1, 81)}
        return _top_k_in_union(scores, _we_union(ctx), k)

    return sel


# ---------- tail-digit deficit (favor numbers whose last digit is rare lately) ----------
def _tail_deficit(window: int, k: int, surplus: bool = False):
    def sel(ctx: DayContext):
        recent: Counter = Counter()
        for s in ctx.hist_sets[-window:]:
            for n in s:
                recent[n % 10] += 1
        # deficit: prefer rare tail digits (mean-reversion); surplus: prefer hot tails
        sign = 1 if surplus else -1
        scores = {n: sign * recent.get(n % 10, 0) for n in range(1, 81)}
        return _top_k_in_union(scores, _we_union(ctx), k)

    return sel


# ---------- parity ∩ tail-deficit combo ----------
def _parity_and_tail(parity_lookback: int, tail_window: int, k: int):
    """Restrict the union to the under-drawn parity, then rank by tail-digit
    deficit within that parity."""

    def sel(ctx: DayContext):
        odd = sum(1 for s in ctx.hist_sets[-parity_lookback:] for n in s if n % 2 == 1)
        even = sum(1 for s in ctx.hist_sets[-parity_lookback:] for n in s if n % 2 == 0)
        favor_even = odd > even

        recent: Counter = Counter()
        for s in ctx.hist_sets[-tail_window:]:
            for n in s:
                recent[n % 10] += 1

        union = _we_union(ctx)
        # keep only the favored-parity members of the union
        keep = {n for n in union if (n % 2 == 0) == favor_even}
        scores = {n: -recent.get(n % 10, 0) for n in range(1, 81)}
        return _top_k_in_union(scores, keep, k)

    return sel


def get_configs():
    return [
        # parity reversion, lookback sweep
        ("tailparity_parity_revert_lb3_k10", _parity_revert(3, 10)),
        ("tailparity_parity_revert_lb5_k10", _parity_revert(5, 10)),
        ("tailparity_parity_revert_lb10_k10", _parity_revert(10, 10)),
        # tail-digit deficit / surplus, window sweep
        ("tailparity_tail_deficit_w10_k10", _tail_deficit(10, 10)),
        ("tailparity_tail_deficit_w20_k10", _tail_deficit(20, 10)),
        ("tailparity_tail_surplus_w20_k10", _tail_deficit(20, 10, surplus=True)),
        # parity ∩ tail combos
        ("tailparity_parity5_tail20_k8", _parity_and_tail(5, 20, 8)),
        ("tailparity_parity5_tail20_k10", _parity_and_tail(5, 20, 10)),
    ]
