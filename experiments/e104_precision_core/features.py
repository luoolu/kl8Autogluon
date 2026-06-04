#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E104 feature helpers — leakage-free per-number signals + set-level constraints.

All per-number functions take ``hist_sets`` (a tuple of frozensets, oldest ->
newest, strictly before the draw being predicted) so they cannot leak.  Set
helpers reuse the audited ``stats_analyzer`` implementations where possible.
"""

from __future__ import annotations

import sys
from collections import Counter
from itertools import combinations
from pathlib import Path
from typing import Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))


from Tools.stats_analyzer import PRIMES, calc_span  # noqa: E402

ALL_NUMBERS = tuple(range(1, 81))
RESIDUE_MODULI = (3, 5, 7, 9, 11, 13, 15, 17)  # user's "除3...除17"


# ---------- per-number frequency / recency ----------
def hot_counts(hist_sets: Sequence[frozenset], window: int = 30) -> Counter:
    """Appearance count of each number in the last ``window`` draws."""
    c: Counter = Counter()
    for s in hist_sets[-window:]:
        c.update(s)
    return c


def gap_since_last(hist_sets: Sequence[frozenset]) -> dict[int, int]:
    """Draws since each number last appeared (overdue / 遗漏).  Large -> overdue.
    Numbers never seen get len(hist_sets)."""
    last_seen = {n: None for n in ALL_NUMBERS}
    for i, s in enumerate(hist_sets):
        for n in s:
            last_seen[n] = i
    total = len(hist_sets)
    return {
        n: (total - 1 - i) if i is not None else total for n, i in last_seen.items()
    }


def cycle_score(hist_sets: Sequence[frozenset], period: int = 7) -> dict[int, int]:
    """周期号: appearances at lag multiples of ``period`` (n出现在 t-period, t-2*period...)."""
    c: Counter = Counter()
    total = len(hist_sets)
    for lag in range(period, total + 1, period):
        for n in hist_sets[total - lag]:
            c[n] += 1
    return {n: c.get(n, 0) for n in ALL_NUMBERS}


def trend_slope(
    hist_sets: Sequence[frozenset], short: int = 10, long: int = 40
) -> dict[int, float]:
    """趋势号: short-window freq minus long-window freq (momentum, normalized)."""
    short_c = hot_counts(hist_sets, short)
    long_c = hot_counts(hist_sets, long)
    return {
        n: short_c.get(n, 0) / max(1, short) - long_c.get(n, 0) / max(1, long)
        for n in ALL_NUMBERS
    }


# ---------- residue classes (除k) ----------
def residue(n: int, k: int) -> int:
    return n % k


def residue_class_freq(
    hist_sets: Sequence[frozenset], k: int, window: int = 30
) -> dict[int, float]:
    """Per-number score = recent appearance rate of its residue-class mod k.

    Each residue class r has |{1..80 : x%k==r}| members; expected draws per draw
    = 20 * size/80.  We return observed/expected so >1 = the class is 'hot'."""
    members = Counter(n % k for n in ALL_NUMBERS)
    obs: Counter = Counter()
    w = hist_sets[-window:]
    for s in w:
        for n in s:
            obs[n % k] += 1
    out = {}
    for n in ALL_NUMBERS:
        r = n % k
        expected = len(w) * 20 * members[r] / 80
        out[n] = (obs[r] / expected) if expected > 0 else 1.0
    return out


# ---------- 9x20 grid (quantile x position) footprint ----------
def grid_row_col(we_table: dict[int, dict]) -> dict[int, dict]:
    """Footprint of each number in the WE quantile(row) x position(col) grid.

    Reuses the certainty table: q_count = # rows occupied, q_span = band height.
    A 'stable column' number (tight q_span, high q_count) sits in one position
    consistently across quantiles."""
    return {
        n: {
            "rows": we_table[n]["q_count"],
            "band": we_table[n]["q_span"] if we_table[n]["q_span"] is not None else 0.0,
        }
        for n in ALL_NUMBERS
    }


# ---------- set-level constraints (filters) ----------
def set_sum(nums) -> int:
    return sum(nums)


def set_span(nums) -> int:
    return calc_span(sorted(nums))


def ac_value(nums) -> int:
    """AC值 = (distinct pairwise |differences|) - (len-1).  Size-robust (the
    stats_analyzer version hardcodes -19 for 20-number sets)."""
    s = sorted(nums)
    if len(s) < 2:
        return 0
    diffs = {abs(a - b) for a, b in combinations(s, 2)}
    return len(diffs) - (len(s) - 1)


def adjacent_span(nums) -> int:
    """Max gap between consecutive sorted numbers (相邻号码的跨度)."""
    s = sorted(nums)
    return max((b - a for a, b in zip(s, s[1:])), default=0)


def odd_count(nums) -> int:
    return sum(1 for n in nums if n % 2 == 1)


def prime_count(nums) -> int:
    return sum(1 for n in nums if n in PRIMES)


def zone8_vec(nums) -> list[int]:
    """Counts in each of 8 zones (1-10, 11-20, ... 71-80)."""
    vec = [0] * 8
    for n in nums:
        vec[min(7, (n - 1) // 10)] += 1
    return vec


def historical_band(
    hist_sets: Sequence[frozenset],
    fn,
    window: int = 100,
    lo_q: float = 0.1,
    hi_q: float = 0.9,
) -> tuple[float, float]:
    """Empirical (lo_q, hi_q) band of a set-statistic ``fn`` over recent draws —
    use to filter cores whose statistic is implausible."""
    import numpy as np

    vals = [fn(s) for s in hist_sets[-window:]]
    if not vals:
        return (float("-inf"), float("inf"))
    return (float(np.quantile(vals, lo_q)), float(np.quantile(vals, hi_q)))
