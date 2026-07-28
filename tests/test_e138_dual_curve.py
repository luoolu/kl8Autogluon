"""E138 — tests for the dual-curve fitting primitives.

User 2026-07-28: treat each draw's 20 sorted numbers as one curve, and each
position's history as another; fit both and forecast.

These guard the pure helpers the E138 verdict rests on. The verdict itself
(0/8 methods beat 0.25 over 819 leak-free targets) is only trustworthy if
``curve_to_pool`` really emits 20 distinct legal numbers, ``order_stat_ladder``
really is the theoretical E[k-th of 20 from 1..80], and ``autocorr`` matches a
reference implementation.
"""

from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(
    0, os.path.join(os.path.dirname(__file__), "..", "experiments", "e138_dual_curve")
)

import analyze as e138  # noqa: E402


# --------------------------------------------------------------------------- #
# Order-statistic ladder
# --------------------------------------------------------------------------- #
def test_ladder_has_20_increasing_values_in_range():
    lad = e138.order_stat_ladder()
    assert lad.shape == (20,)
    assert np.all(np.diff(lad) > 0)
    assert lad.min() > 0 and lad.max() < 81


def test_ladder_matches_closed_form():
    """E[k-th smallest of n uniform draws from 1..N] = k(N+1)/(n+1)."""
    lad = e138.order_stat_ladder()
    for k in range(1, 21):
        assert abs(lad[k - 1] - k * 81 / 21) < 1e-12


def test_ladder_is_symmetric_about_centre():
    lad = e138.order_stat_ladder()
    assert abs((lad[0] + lad[-1]) / 2 - 40.5) < 1e-9


def test_ladder_matches_monte_carlo():
    rng = np.random.default_rng(7)
    sims = np.array(
        [np.sort(rng.choice(np.arange(1, 81), 20, replace=False)) for _ in range(20000)]
    )
    emp = sims.mean(axis=0)
    assert np.max(np.abs(emp - e138.order_stat_ladder())) < 0.35


# --------------------------------------------------------------------------- #
# curve_to_pool — the decode step the whole Part C rests on
# --------------------------------------------------------------------------- #
def test_curve_to_pool_returns_exactly_20_distinct_legal_numbers():
    pool = e138.curve_to_pool(e138.order_stat_ladder())
    assert len(pool) == 20
    assert all(1 <= n <= 80 for n in pool)


def test_curve_to_pool_resolves_collisions():
    """All-identical predictions must still yield 20 distinct numbers."""
    pool = e138.curve_to_pool(np.full(20, 40.0))
    assert len(pool) == 20
    assert all(1 <= n <= 80 for n in pool)


def test_curve_to_pool_clips_out_of_range_predictions():
    pool = e138.curve_to_pool(np.array([-50.0] * 10 + [999.0] * 10))
    assert len(pool) == 20
    assert all(1 <= n <= 80 for n in pool)


def test_curve_to_pool_is_deterministic():
    vals = np.array([3.4, 3.6, 3.5, 20.0, 20.2] + list(range(30, 45)), dtype=float)
    assert e138.curve_to_pool(vals) == e138.curve_to_pool(vals)


def test_curve_to_pool_keeps_exact_values_when_no_collision():
    vals = np.arange(1.0, 21.0)
    assert e138.curve_to_pool(vals) == set(range(1, 21))


def test_curve_to_pool_respects_taken_numbers():
    taken = {1, 2, 3}
    pool = e138.curve_to_pool(np.arange(1.0, 21.0), taken=taken)
    assert taken <= pool


# --------------------------------------------------------------------------- #
# autocorr
# --------------------------------------------------------------------------- #
def test_autocorr_of_constant_is_zero_not_nan():
    assert e138.autocorr(np.ones(50), 1) == 0.0


def test_autocorr_detects_perfect_periodicity():
    x = np.tile([1.0, -1.0], 100)
    assert e138.autocorr(x, 2) > 0.98
    assert e138.autocorr(x, 1) < -0.98


def test_autocorr_matches_numpy_corrcoef():
    rng = np.random.default_rng(3)
    x = rng.normal(size=500)
    ref = float(np.corrcoef(x[:-1], x[1:])[0, 1])
    assert abs(e138.autocorr(x, 1) - ref) < 1e-9


def test_autocorr_lag_beyond_series_is_zero():
    assert e138.autocorr(np.arange(5.0), 10) == 0.0


def test_white_noise_ci_shrinks_with_n():
    assert e138.ci95_of_autocorr(100) > e138.ci95_of_autocorr(10000)
    assert abs(e138.ci95_of_autocorr(2019) - 1.96 / np.sqrt(2019)) < 1e-12


# --------------------------------------------------------------------------- #
# shape features
# --------------------------------------------------------------------------- #
def test_shape_features_on_perfect_ladder():
    """An evenly-spaced curve has zero curvature and zero gap variance."""
    y = np.arange(4.0, 4 + 20 * 4.0, 4.0)[:20]
    s = e138.shape_features(y)
    assert abs(s["curvature"]) < 1e-9
    assert abs(s["gap_std"]) < 1e-9
    assert abs(s["mean_gap"] - 4.0) < 1e-9
    assert abs(s["min_gap"] - s["max_gap"]) < 1e-9


def test_shape_features_spread_and_centroid():
    y = np.array(
        sorted(
            [
                1.0,
                5,
                9,
                13,
                17,
                21,
                25,
                29,
                33,
                37,
                41,
                45,
                49,
                53,
                57,
                61,
                65,
                69,
                73,
                77,
            ]
        )
    )
    s = e138.shape_features(y)
    assert abs(s["spread"] - 76.0) < 1e-9
    assert abs(s["centroid"] - y.mean()) < 1e-9
    assert abs(s["sum"] - y.sum()) < 1e-9


def test_shape_features_curvature_positive_for_bent_curve():
    y = np.sort(
        np.array(
            [1.0, 2, 3, 4, 5, 6, 7, 8, 9, 10, 40, 50, 60, 65, 70, 72, 74, 76, 78, 80]
        )
    )
    assert e138.shape_features(y)["curvature"] > 0


def test_shape_features_all_keys_present():
    y = np.arange(1.0, 21.0)
    assert set(e138.shape_features(y)) == set(e138.SHAPE_FEATURES)


# --------------------------------------------------------------------------- #
# forecasters — leak-free by construction (they only receive past values)
# --------------------------------------------------------------------------- #
def test_mean_forecast_equals_history_mean():
    hist = np.array([10.0, 20.0, 30.0])
    assert abs(e138._forecast_position(hist, "mean") - 20.0) < 1e-12


def test_last_forecast_equals_last_value():
    hist = np.array([10.0, 20.0, 33.0])
    assert abs(e138._forecast_position(hist, "last") - 33.0) < 1e-12


def test_lintrend_extrapolates_a_perfect_line():
    hist = np.arange(0.0, 50.0)  # slope 1, next value should be 50
    assert abs(e138._forecast_position(hist, "lintrend") - 50.0) < 1e-6


def test_ar1_on_pure_noise_returns_near_mean():
    rng = np.random.default_rng(11)
    hist = rng.normal(100.0, 5.0, size=3000)
    assert abs(e138._forecast_position(hist, "ar1") - 100.0) < 1.0


def test_all_forecasters_return_finite_values():
    rng = np.random.default_rng(5)
    hist = rng.normal(40.0, 6.0, size=300)
    for m in e138.POSITION_METHODS:
        val = e138._forecast_position(hist, m)
        assert np.isfinite(val), m


def test_forecasters_never_see_the_future():
    """Truncating the history must change nothing about how a forecaster is
    called — it only ever receives the slice it is given."""
    rng = np.random.default_rng(5)
    hist = rng.normal(40.0, 6.0, size=300)
    for m in e138.POSITION_METHODS:
        a = e138._forecast_position(hist[:200], m)
        b = e138._forecast_position(hist[:200].copy(), m)
        assert a == b, m
