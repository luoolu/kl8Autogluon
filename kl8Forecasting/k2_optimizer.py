#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Utilities for k=2/k=K pool filtering and penalty scoring.

These helpers are intentionally lightweight; they provide deterministic,
threshold-based filtering and simple penalty functions that are used by
kl8_dynamic_backtest_report.py when optional searches are enabled.
"""

from __future__ import annotations

from typing import Iterable


def _unique(seq: Iterable[int]) -> list[int]:
    """Preserve order while removing duplicates."""
    seen = set()
    result: list[int] = []
    for item in seq:
        try:
            num = int(item)
        except (TypeError, ValueError):
            continue
        if num in seen:
            continue
        seen.add(num)
        result.append(num)
    return result


def filter_union_pool(
    q02_list: Iterable[int],
    q08_list: Iterable[int],
    support_count: dict[int, int],
    momentum_raw: dict[int, float],
    cooccur_raw: dict[int, float],
    support_min: int = 0,
    momentum_min: float = -1.0,
    cooccur_min: float = -1.0,
    strict: bool = True,
) -> list[int]:
    """Filter the union of q0.2/q0.8 pools by threshold rules.

    When strict is False, the filtered list is backfilled with remaining
    union members (order preserved) so downstream scoring has a fallback pool.
    """
    union = _unique(list(q02_list) + list(q08_list))
    if not union:
        return []

    def _passes(num: int) -> bool:
        if support_min > 0 and support_count.get(num, 0) < support_min:
            return False
        if momentum_min > -1 and momentum_raw.get(num, 0.0) < momentum_min:
            return False
        if cooccur_min > -1 and cooccur_raw.get(num, 0.0) < cooccur_min:
            return False
        return True

    filtered = [num for num in union if _passes(num)]
    if strict:
        return filtered
    if not filtered:
        return union
    if len(filtered) == len(union):
        return filtered
    filtered_set = set(filtered)
    for num in union:
        if num not in filtered_set:
            filtered.append(num)
    return filtered


def cold_gap_penalty(cold_gaps: dict[int, int], threshold: int) -> dict[int, float]:
    """Penalize numbers that have been "cold" (long gap) beyond threshold."""
    if threshold <= 0:
        return {num: 0.0 for num in cold_gaps}
    penalty: dict[int, float] = {}
    for num, gap in cold_gaps.items():
        excess = max(0.0, float(gap - threshold))
        penalty[num] = excess / float(threshold)
    return penalty


def over_hot_penalty(
    short_rates: dict[int, float],
    long_rates: dict[int, float],
    threshold: float,
) -> dict[int, float]:
    """Penalize numbers whose short-term rate exceeds long-term rate."""
    keys = set(short_rates) | set(long_rates)
    penalty: dict[int, float] = {}
    for num in keys:
        diff = short_rates.get(num, 0.0) - long_rates.get(num, 0.0)
        penalty[num] = max(0.0, diff - threshold)
    return penalty


def streak_penalty(streaks: dict[int, int], threshold: int) -> dict[int, float]:
    """Penalize numbers with streak length beyond threshold."""
    if threshold <= 0:
        return {num: 0.0 for num in streaks}
    penalty: dict[int, float] = {}
    for num, streak in streaks.items():
        excess = max(0.0, float(streak - threshold + 1))
        penalty[num] = excess / float(threshold)
    return penalty
