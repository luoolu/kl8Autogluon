#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E104 family ``dailychange`` — 每日变化 / 升平降 / 重号.

The "daily change" folk signals around the single most recent draw:

  * 重号 (repeats): numbers that appeared in ``ctx.hist_sets[-1]`` (yesterday's
    draw) are believed by some players to "carry over" — test repeat-favor.
  * anti-repeat: the opposite belief — yesterday's numbers are "used up" and
    avoided — test anti-repeat polarity.
  * 升平降 (rise/flat/fall reversion): per-number, compare appearances in the
    most-recent short window vs the prior window; favor numbers that are
    "reverting" (recently quiet -> due, or recently surging -> fade).  Tested
    both polarities.
  * day-over-day momentum: numbers whose appearance is "rising" (in the last
    draw AND in the one before) — a 2-day streak.

Every core is intersected with the WE candidate union (``_we_union``) so we are
genuinely picking from the WeightedEnsemble quantiles, then truncated to a small
top-K (8-12) by the family signal.

Honest expectation (KL8 i.i.d. Bernoulli(0.25)): the last draw is independent of
the next, so repeats / momentum should land at ~0.25.  The audit proves it.
"""

from __future__ import annotations

from collections import Counter

from experiments.e104_precision_core.families.all_baseline import (
    _top_k_in_union,
    _we_union,
)
from experiments.e104_precision_core.harness import DayContext


def _last_draw(ctx: DayContext) -> frozenset:
    return ctx.hist_sets[-1] if ctx.hist_sets else frozenset()


# ----- 重号 / anti-重号: yesterday's numbers -----
def _repeat(k: int, anti: bool = False):
    """Favor (or avoid) numbers in the single most recent draw, restricted to the
    WE union.  Score 1 if in last draw else 0; anti flips polarity."""

    def sel(ctx: DayContext):
        last = _last_draw(ctx)
        scores = {n: (1 if n in last else 0) for n in range(1, 81)}
        # anti -> rank lowest-scoring first (numbers NOT in last draw)
        return _top_k_in_union(scores, _we_union(ctx), k, reverse=not anti)

    return sel


def _repeat_strict(anti: bool = False):
    """Pure repeat core: exactly the WE-union numbers that ARE (or are NOT) in the
    last draw — no top-K truncation, so pool size is data-driven (small)."""

    def sel(ctx: DayContext):
        last = _last_draw(ctx)
        union = _we_union(ctx)
        if anti:
            # numbers in union but NOT in last draw is large; instead take the
            # union numbers that appeared 2+ draws ago but NOT yesterday (a
            # "cooled off" core) — keep it small via central quantiles.
            recent2 = ctx.hist_sets[-2] if len(ctx.hist_sets) >= 2 else frozenset()
            return [n for n in union if n in recent2 and n not in last]
        return [n for n in union if n in last]

    return sel


# ----- 升平降 reversion: short vs prior window per number -----
def _reversion(short: int, prior: int, k: int, fade: bool = False):
    """升平降: delta = recent-short freq - prior-window freq.

    fade=False (revert/due): favor numbers that have FALLEN (negative delta) ->
        recently quiet, "due" to rise.
    fade=True  (anti): favor numbers that have RISEN (positive delta) ->
        momentum continuation.
    """

    def sel(ctx: DayContext):
        hist = ctx.hist_sets
        short_c: Counter = Counter()
        for s in hist[-short:]:
            short_c.update(s)
        prior_window = hist[-(short + prior) : -short] if short < len(hist) else ()
        prior_c: Counter = Counter()
        for s in prior_window:
            prior_c.update(s)
        delta = {
            n: short_c.get(n, 0) / max(1, short) - prior_c.get(n, 0) / max(1, prior)
            for n in range(1, 81)
        }
        # revert -> rank most-negative first (reverse=False); fade -> most-positive
        return _top_k_in_union(delta, _we_union(ctx), k, reverse=fade)

    return sel


# ----- day-over-day momentum: 2-day streak -----
def _streak2(k: int):
    """Favor numbers present in BOTH of the last two draws (a rising streak),
    restricted to the WE union; pad with last-draw repeats if fewer than k."""

    def sel(ctx: DayContext):
        hist = ctx.hist_sets
        last = hist[-1] if hist else frozenset()
        prev = hist[-2] if len(hist) >= 2 else frozenset()
        union = _we_union(ctx)
        streak = [n for n in union if n in last and n in prev]
        # rank: 2 if streak, 1 if just last draw, 0 otherwise -> stable small core
        scores = {
            n: (2 if (n in last and n in prev) else (1 if n in last else 0))
            for n in range(1, 81)
        }
        ranked = _top_k_in_union(scores, union, k, reverse=True)
        return ranked if streak else ranked

    return sel


def get_configs():
    return [
        # 重号 polarity (top-K within WE union)
        ("dailychange_repeat_k10", _repeat(10, anti=False)),
        ("dailychange_antirepeat_k10", _repeat(10, anti=True)),
        # pure repeat core (data-driven small pool)
        ("dailychange_repeat_strict", _repeat_strict(anti=False)),
        ("dailychange_cooled_core", _repeat_strict(anti=True)),
        # 升平降 reversion (due) vs fade (momentum)
        ("dailychange_revert_s5p15_k10", _reversion(5, 15, 10, fade=False)),
        ("dailychange_fade_s5p15_k10", _reversion(5, 15, 10, fade=True)),
        ("dailychange_revert_s3p20_k10", _reversion(3, 20, 10, fade=False)),
        # day-over-day 2-day streak momentum
        ("dailychange_streak2_k10", _streak2(10)),
    ]
