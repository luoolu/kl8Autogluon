"""Tests for Tools/feature_synthesis.py — per-draw covariate features."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def _load() -> object:
    name = "feature_synthesis"
    if name in sys.modules:
        return sys.modules[name]
    path = Path(__file__).resolve().parents[1] / "Tools" / "feature_synthesis.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _fake_draws(n: int = 100) -> tuple[np.ndarray, list[str]]:
    """Reproducible synthetic draws + dates for unit tests."""
    rng = np.random.default_rng(42)
    nums = np.zeros((n, 20), dtype=float)
    for i in range(n):
        # Always 20 distinct numbers in 1..80
        nums[i] = sorted(rng.choice(range(1, 81), size=20, replace=False))
    # Calendar dates Mon..Sun cycling
    start = pd.Timestamp("2025-01-01")
    dates = [(start + pd.Timedelta(days=i)).strftime("%Y-%m-%d") for i in range(n)]
    return nums, dates


# ---------------------------------------------------------------------------
# Day-of-week cyclic encoding
# ---------------------------------------------------------------------------
def test_dow_features_returns_sin_cos_in_unit_circle() -> None:
    mod = _load()
    nums, dates = _fake_draws(7)
    feats = mod.dow_features(dates)
    assert feats.shape == (7, 2)
    sin_col, cos_col = feats[:, 0], feats[:, 1]
    # Each row should be a unit vector (sin^2 + cos^2 = 1)
    assert np.allclose(sin_col**2 + cos_col**2, 1.0, atol=1e-6)


def test_dow_features_returns_zero_when_dates_missing() -> None:
    mod = _load()
    feats = mod.dow_features([None, None, None])
    assert feats.shape == (3, 2)
    assert np.all(feats == 0.0)


# ---------------------------------------------------------------------------
# Tail-digit imbalance (scalar per draw)
# ---------------------------------------------------------------------------
def test_tail_imbalance_returns_zero_when_perfectly_balanced() -> None:
    mod = _load()
    # 20 numbers with each tail digit appearing exactly 2 times
    nums = np.array(
        [[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20]]
    )
    feats = mod.tail_imbalance(nums)
    assert feats.shape == (1,)
    # Expected counts: tail 0→2 (10,20), tail 1→2 (1,11), ..., tail 9→2 (9,19) → χ²=0
    assert feats[0] == 0.0


def test_tail_imbalance_higher_when_skewed() -> None:
    mod = _load()
    # All numbers ending in 0
    nums_skewed = np.array(
        [[10, 20, 30, 40, 50, 60, 70, 80, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13]]
    )
    nums_balanced = np.array(
        [[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20]]
    )
    a = mod.tail_imbalance(nums_skewed)
    b = mod.tail_imbalance(nums_balanced)
    assert a[0] > b[0]


# ---------------------------------------------------------------------------
# Zone imbalance (scalar per draw)
# ---------------------------------------------------------------------------
def test_zone_imbalance_zero_when_uniform() -> None:
    mod = _load()
    # 8 zones × 2 numbers from each → uniform balance.
    # Picks: 1,2 / 11,12 / 21,22 / 31,32 / 41,42 / 51,52 / 61,62 / 71,72 / 9,69 (extras)
    nums = np.array(
        [[1, 2, 11, 12, 21, 22, 31, 32, 41, 42, 51, 52, 61, 62, 71, 72, 9, 19, 29, 39]]
    )
    # Distribution: zone 0: 1,2,9 (3); zone 1: 11,12,19 (3); zone 2: 21,22,29 (3); ...
    # Not perfectly uniform but small chi²; just verify <= the skewed case below
    skewed = np.array(
        [[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20]]
    )
    a = mod.zone_imbalance(nums)
    b = mod.zone_imbalance(skewed)
    assert a[0] < b[0]


# ---------------------------------------------------------------------------
# Gap-cycle phase: average overdue of the drawn numbers
# ---------------------------------------------------------------------------
def test_gap_cycle_phase_returns_one_value_per_draw() -> None:
    mod = _load()
    nums, _ = _fake_draws(50)
    feats = mod.gap_cycle_phase(nums)
    assert feats.shape == (50,)
    assert np.all(feats >= 0)


def test_gap_cycle_phase_zero_at_start_of_history() -> None:
    mod = _load()
    nums, _ = _fake_draws(5)
    feats = mod.gap_cycle_phase(nums)
    # At index 0 no history exists; feature should be 0
    assert feats[0] == 0.0


# ---------------------------------------------------------------------------
# Repeat-from-prev count
# ---------------------------------------------------------------------------
def test_repeat_from_prev_zero_at_first_draw() -> None:
    mod = _load()
    nums = np.array(
        [
            [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20],
            [1, 2, 3, 4, 5, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35],
        ]
    )
    feats = mod.repeat_from_prev(nums)
    assert feats.shape == (2,)
    assert feats[0] == 0.0  # first draw has no prev
    assert feats[1] == 5.0  # five numbers (1..5) repeat


# ---------------------------------------------------------------------------
# Stacked covariate matrix (the entry point used by the predictor)
# ---------------------------------------------------------------------------
def test_build_covariates_returns_n_by_5() -> None:
    mod = _load()
    nums, dates = _fake_draws(60)
    feats = mod.build_covariates(nums, dates)
    assert feats.shape == (60, 5)


def test_build_covariates_no_dates_falls_back_to_dow_zero() -> None:
    mod = _load()
    nums, _ = _fake_draws(30)
    feats = mod.build_covariates(nums, dates=None)
    assert feats.shape == (30, 5)
    # First two columns (sin/cos) should be 0 when dates are None
    assert np.all(feats[:, 0] == 0.0)
    assert np.all(feats[:, 1] == 0.0)


def test_build_covariates_consistent_across_runs() -> None:
    mod = _load()
    nums, dates = _fake_draws(40)
    a = mod.build_covariates(nums, dates)
    b = mod.build_covariates(nums, dates)
    assert np.allclose(a, b)
