"""Phase-2 covariate feature synthesis for LSTM/xLSTM KL8 predictors.

Five scalar features per draw, concatenated to the existing (window, 20)
input tensor along the last axis → (window, 25). The five features are:

1. ``dow_sin``         — cyclic encoding of weekday
2. ``dow_cos``         — cyclic encoding of weekday
3. ``tail_imbalance``  — χ² of last draw's tail-digit distribution
4. ``zone_imbalance``  — χ² of last draw's 8-zone distribution
5. ``repeat_from_prev`` — count of numbers in this draw also in the previous

All features are computed per-draw and are causal (no leakage from future
draws). Day-of-week falls back to zero when calendar dates are unavailable,
which lets backfills work without forcing date columns.

The hot/cold/overdue signals already used by ``e97_hyper_consensus`` are
*aggregate* features (a score per number from history). Those are best
applied at pool-selection time, not as input covariates. The features here
are *summary statistics of the draw itself* — they tell the model "this
draw was tail-balanced / zone-skewed / repeat-heavy", which is information
the network cannot extract from raw number values alone within a small
window.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

N_NUMS = 80
N_PER_DRAW = 20
N_TAILS = 10
N_ZONES = 8
N_COVARIATES = 5


def dow_features(dates: Sequence[str | None] | None) -> np.ndarray:
    """Cyclic (sin, cos) encoding of weekday — shape (n_draws, 2).

    Falls back to zeros when a date is missing or unparseable.
    """
    if dates is None:
        return np.zeros((0, 2), dtype=float)
    out = np.zeros((len(dates), 2), dtype=float)
    for i, d in enumerate(dates):
        if d is None:
            continue
        try:
            ts = pd.Timestamp(d)
        except (ValueError, TypeError):
            continue
        if pd.isna(ts):
            continue
        dow = ts.dayofweek  # Monday=0 ... Sunday=6
        angle = 2.0 * np.pi * dow / 7.0
        out[i, 0] = np.sin(angle)
        out[i, 1] = np.cos(angle)
    return out


def tail_imbalance(nums: np.ndarray) -> np.ndarray:
    """χ² statistic of the 10 tail-digit counts vs uniform — shape (n_draws,)."""
    nums = nums.astype(int)
    n_draws = nums.shape[0]
    out = np.zeros(n_draws, dtype=float)
    expected = N_PER_DRAW / N_TAILS  # = 2.0
    for i in range(n_draws):
        counts = np.bincount(nums[i] % N_TAILS, minlength=N_TAILS).astype(float)
        # χ² = Σ ((O − E)² / E)
        out[i] = float(np.sum((counts - expected) ** 2 / expected))
    return out


def zone_imbalance(nums: np.ndarray) -> np.ndarray:
    """χ² statistic of the 8-zone counts vs uniform — shape (n_draws,)."""
    nums = nums.astype(int)
    n_draws = nums.shape[0]
    out = np.zeros(n_draws, dtype=float)
    expected = N_PER_DRAW / N_ZONES  # = 2.5
    for i in range(n_draws):
        zones = (nums[i] - 1) // 10
        counts = np.bincount(zones, minlength=N_ZONES).astype(float)
        out[i] = float(np.sum((counts - expected) ** 2 / expected))
    return out


def gap_cycle_phase(nums: np.ndarray) -> np.ndarray:
    """For draw j, mean over the 20 drawn numbers of (j − last_seen_index_of_n).

    Captures "this draw favours overdue / freshly seen numbers". Causal.
    """
    nums = nums.astype(int)
    n_draws = nums.shape[0]
    out = np.zeros(n_draws, dtype=float)
    last_seen: dict[int, int] = {}
    for i in range(n_draws):
        if not last_seen:
            # no prior history at all; record and move on
            for n in nums[i]:
                last_seen[int(n)] = i
            out[i] = 0.0
            continue
        gaps = []
        for n in nums[i]:
            n_int = int(n)
            if n_int in last_seen:
                gaps.append(i - last_seen[n_int])
            # Else: never seen before → contributes 0 (don't penalise new numbers)
        out[i] = float(np.mean(gaps)) if gaps else 0.0
        for n in nums[i]:
            last_seen[int(n)] = i
    return out


def repeat_from_prev(nums: np.ndarray) -> np.ndarray:
    """Number of values shared with the immediately preceding draw — shape (n_draws,).

    First draw returns 0.
    """
    nums = nums.astype(int)
    n_draws = nums.shape[0]
    out = np.zeros(n_draws, dtype=float)
    for i in range(1, n_draws):
        prev = set(int(x) for x in nums[i - 1])
        cur = set(int(x) for x in nums[i])
        out[i] = float(len(prev & cur))
    return out


def build_covariates(
    nums: np.ndarray,
    dates: Sequence[str | None] | None = None,
) -> np.ndarray:
    """Stack the five covariate features into a single (n_draws, 5) matrix.

    Order: ``[dow_sin, dow_cos, tail_imbalance, zone_imbalance, repeat_from_prev]``.
    """
    n_draws = nums.shape[0]
    if dates is None:
        dow = np.zeros((n_draws, 2), dtype=float)
    else:
        dow = dow_features(dates)
        if dow.shape[0] != n_draws:
            # Pad or truncate defensively — shapes must match.
            new_dow = np.zeros((n_draws, 2), dtype=float)
            cap = min(n_draws, dow.shape[0])
            new_dow[:cap] = dow[:cap]
            dow = new_dow
    tail = tail_imbalance(nums).reshape(-1, 1)
    zone = zone_imbalance(nums).reshape(-1, 1)
    repeat = repeat_from_prev(nums).reshape(-1, 1)
    return np.concatenate([dow, tail, zone, repeat], axis=1)


__all__ = [
    "N_COVARIATES",
    "build_covariates",
    "dow_features",
    "gap_cycle_phase",
    "repeat_from_prev",
    "tail_imbalance",
    "zone_imbalance",
]
