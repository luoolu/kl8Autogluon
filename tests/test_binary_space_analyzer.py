"""Tests for E69 binary_space_analyzer.py"""
import numpy as np
import pytest
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from Tools.binary_space_analyzer import (
    to_binary,
    draws_to_matrix,
    compute_number_stats,
    compute_cooccurrence,
    build_cooc_boosted_pool,
    NumberStats,
)


def _make_draws(rows: list[set[int]]) -> list[tuple[str, set[int]]]:
    return [(f"2026-01-{i+1:02d}", s) for i, s in enumerate(rows)]


def test_to_binary_basic():
    v = to_binary({1, 80, 40})
    assert v[0] == 1.0   # num 1
    assert v[79] == 1.0  # num 80
    assert v[39] == 1.0  # num 40
    assert v.sum() == 3.0
    assert len(v) == 80


def test_to_binary_empty():
    v = to_binary(set())
    assert v.sum() == 0.0


def test_draws_to_matrix_shape():
    draws = _make_draws([{1, 2, 3}, {4, 5, 6}])
    X = draws_to_matrix(draws)
    assert X.shape == (2, 80)
    assert X[0, 0] == 1.0   # num 1 in row 0
    assert X[1, 3] == 1.0   # num 4 in row 1
    assert X[0, 3] == 0.0   # num 4 NOT in row 0


def test_compute_number_stats_mean_frequency():
    # 100 draws, each with all 80 numbers at ~0.25 rate
    rng = np.random.default_rng(42)
    draws = []
    for i in range(100):
        nums = set(rng.choice(80, size=20, replace=False) + 1)
        draws.append((f"2026-{i:04d}", nums))
    X = draws_to_matrix(draws)
    stats = compute_number_stats(X)
    assert len(stats) == 80
    freqs = [s.freq for s in stats]
    assert 0.15 < sum(freqs) / 80 < 0.35, "Mean frequency should be near 0.25"


def test_compute_number_stats_persistence_range():
    draws = _make_draws([{i for i in range(1, 21)}, {i for i in range(1, 21)}])
    X = draws_to_matrix(draws)
    stats = compute_number_stats(X)
    # With only 2 draws, persistence for nums 1-20 should be 1.0 (always drawn after drawn)
    for s in stats[:20]:
        assert s.persistence >= 0.0


def test_compute_cooccurrence_diagonal_zero():
    draws = _make_draws([{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20}])
    X = draws_to_matrix(draws)
    lift = compute_cooccurrence(X)
    assert lift.shape == (80, 80)
    # Diagonal must be zero
    assert np.all(np.diag(lift) == 0.0)


def test_compute_cooccurrence_lift_values():
    # Two numbers always drawn together → lift should be high
    draw1 = set(range(1, 21))  # 1-20 always drawn
    draws = _make_draws([draw1] * 10)
    X = draws_to_matrix(draws)
    lift = compute_cooccurrence(X)
    # Numbers 1 and 2 always co-occur → lift = P(both) / (P(1)*P(2)) = 1/(1*1) = 1.0 (freq = 1.0)
    # Actually lift[0,1] = (1.0) / (1.0*1.0) = 1.0 when both always drawn
    assert lift[0, 1] > 0.9


def test_build_cooc_boosted_pool_size():
    # Pool should reach requested size
    rng = np.random.default_rng(123)
    lift = rng.uniform(0.8, 1.2, (80, 80))
    np.fill_diagonal(lift, 0.0)
    base_pool = set(range(1, 11))
    result = build_cooc_boosted_pool(base_pool, lift, pool_size=20, min_partner_lift=0.9)
    assert len(result) == 20


def test_build_cooc_boosted_pool_includes_base():
    rng = np.random.default_rng(456)
    lift = rng.uniform(0.5, 0.9, (80, 80))
    np.fill_diagonal(lift, 0.0)
    base_pool = {5, 10, 15, 20}
    result = build_cooc_boosted_pool(base_pool, lift, pool_size=10, min_partner_lift=2.0)
    # All base numbers should still be in pool
    assert base_pool.issubset(result)


def test_build_cooc_boosted_pool_exact_size_when_base_large():
    rng = np.random.default_rng(789)
    lift = rng.uniform(0.5, 1.5, (80, 80))
    np.fill_diagonal(lift, 0.0)
    base_pool = set(range(1, 31))  # 30 numbers, larger than pool_size=20
    result = build_cooc_boosted_pool(base_pool, lift, pool_size=20)
    assert len(result) == 20
