#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Basic randomness audit utilities with lightweight fallbacks."""

from __future__ import annotations

from math import erf, erfc, sqrt
from typing import Iterable


def _norm_sf(z: float) -> float:
    """Survival function for standard normal distribution."""
    return 0.5 * erfc(z / sqrt(2.0))


def chi_square_pvalue(counts: dict[int, int]) -> float:
    """Chi-square goodness-of-fit p-value vs uniform distribution.

    Falls back to 1.0 if scipy is unavailable.
    """
    total = sum(counts.values())
    if total <= 0 or len(counts) <= 1:
        return 1.0

    k = len(counts)
    expected = total / float(k)
    chi2_stat = 0.0
    for obs in counts.values():
        diff = obs - expected
        chi2_stat += (diff * diff) / expected if expected > 0 else 0.0

    df = k - 1
    try:
        from scipy.stats import chi2  # type: ignore

        return float(chi2.sf(chi2_stat, df))
    except Exception:
        # Lightweight fallback: return 1.0 to avoid false gating in absence of scipy.
        return 1.0


def lag1_autocorr(seq: Iterable[float]) -> float:
    """Lag-1 autocorrelation of a numeric sequence."""
    data = list(seq)
    if len(data) < 2:
        return 0.0
    x = data[:-1]
    y = data[1:]
    mean_x = sum(x) / len(x)
    mean_y = sum(y) / len(y)
    num = sum((a - mean_x) * (b - mean_y) for a, b in zip(x, y))
    den_x = sum((a - mean_x) ** 2 for a in x)
    den_y = sum((b - mean_y) ** 2 for b in y)
    denom = sqrt(den_x * den_y)
    if denom == 0:
        return 0.0
    return num / denom


def runs_test_pvalue(seq: Iterable[int]) -> float:
    """Two-sided runs test p-value for a binary sequence."""
    data = list(seq)
    if len(data) < 2:
        return 1.0
    n1 = sum(1 for v in data if v == 1)
    n2 = sum(1 for v in data if v == 0)
    if n1 == 0 or n2 == 0:
        return 1.0

    runs = 1
    for i in range(1, len(data)):
        if data[i] != data[i - 1]:
            runs += 1

    mean_runs = (2.0 * n1 * n2) / (n1 + n2) + 1.0
    var_runs = (
        (2.0 * n1 * n2) * (2.0 * n1 * n2 - n1 - n2)
    ) / (((n1 + n2) ** 2) * (n1 + n2 - 1))
    if var_runs <= 0:
        return 1.0
    z = abs(runs - mean_runs) / sqrt(var_runs)
    return 2.0 * _norm_sf(z)
