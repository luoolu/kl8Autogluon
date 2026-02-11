#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Pareto front utilities for multi-objective selection."""

from __future__ import annotations

from typing import Iterable


def pareto_front(
    items: Iterable[dict],
    maximize: Iterable[str] | None = None,
    minimize: Iterable[str] | None = None,
) -> list[dict]:
    """Return the Pareto-optimal subset of items.

    An item A dominates B if A is >= B on all maximize metrics and
    <= B on all minimize metrics, with at least one strict improvement.
    """
    maximize = list(maximize or [])
    minimize = list(minimize or [])
    items_list = list(items)
    if not items_list:
        return []

    def _val(item: dict, key: str, default: float) -> float:
        val = item.get(key, default)
        try:
            return float(val)
        except (TypeError, ValueError):
            return default

    def dominates(a: dict, b: dict) -> bool:
        strictly_better = False
        for key in maximize:
            av = _val(a, key, float("-inf"))
            bv = _val(b, key, float("-inf"))
            if av < bv:
                return False
            if av > bv:
                strictly_better = True
        for key in minimize:
            av = _val(a, key, float("inf"))
            bv = _val(b, key, float("inf"))
            if av > bv:
                return False
            if av < bv:
                strictly_better = True
        return strictly_better

    front: list[dict] = []
    for item in items_list:
        dominated = False
        for other in items_list:
            if other is item:
                continue
            if dominates(other, item):
                dominated = True
                break
        if not dominated:
            front.append(item)
    return front
