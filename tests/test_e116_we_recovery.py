"""E116 — contract for the WE-recovery + regularity research harness (Part 4/2).

Part 4 (user 2026-07-07): is it impossible to recover the day's 10 drawn
numbers from the WeightedEnsemble in predictions.csv? These tests pin the exact
combinatorics that make it impossible (the 'lock all 10' null ~1.1e-7) and the
size-matched null that any WE pick collapses to (0.25*size).

Part 2: the lottery-regularity filters are honest — the closed-form primitives
they rely on are exact, and picks are deterministic. (Data-dependent walk-forward
numbers live in the FINDINGS write-up, not asserted here to stay hermetic.)
"""

from __future__ import annotations

from math import comb

from experiments.e116_we_recovery import harness as H


# --------------------------------------------------------------------------- #
# Exact combinatorics — why locking the 10 winners is impossible
# --------------------------------------------------------------------------- #
def test_hypergeom_pmf_normalizes():
    for size in (10, 12, 20):
        total = sum(H.hypergeom_pmf(k, size) for k in range(0, size + 1))
        assert abs(total - 1.0) < 1e-9


def test_hypergeom_pmf_matches_definition():
    for size in (8, 10, 20):
        for k in range(0, min(size, 20) + 1):
            expected = comb(20, k) * comb(60, size - k) / comb(80, size)
            assert abs(H.hypergeom_pmf(k, size) - expected) < 1e-12


def test_expected_overlap_is_size_law():
    for size in (5, 10, 20):
        assert abs(H.expected_overlap(size) - 0.25 * size) < 1e-12


def test_lock_all_10_is_astronomically_unlikely():
    p = H.p_all_target_drawn(10)
    assert abs(p - comb(20, 10) / comb(80, 10)) < 1e-18
    assert p < 2e-7  # ~1 in 8.9 million
    # even over the full ~2000-draw history the expected count is ~0
    assert 2000 * p < 0.001


def test_lock_all_monotonic_in_target():
    # locking MORE numbers is strictly harder
    ps = [H.p_all_target_drawn(t) for t in (5, 10, 15, 20)]
    assert ps == sorted(ps, reverse=True)


def test_p_ge10_of_size20_is_tiny_constant():
    # a size-20 pool clears 50% (>=10/20) only ~0.47% of the time (i.i.d.)
    p = H.hypergeom_sf_ge(10, 20)
    assert 0.004 < p < 0.005


# --------------------------------------------------------------------------- #
# WE pick construction (deterministic, clamped, no leakage)
# --------------------------------------------------------------------------- #
def _pools(numbers_by_q: dict[str, list[int]]) -> dict[str, frozenset[int]]:
    return {q: frozenset(v) for q, v in numbers_by_q.items()}


def test_pool_from_row_clamps_to_universe():
    row = {f"number_{i}": str(i) for i in range(1, 21)}
    row["number_1"] = "0"  # underflow
    row["number_20"] = "84"  # overflow
    pool = H._pool_from_row(row)
    assert min(pool) >= 1 and max(pool) <= 80


def test_we_union_and_vote_counts():
    day = _pools({"0.1": [1, 2, 3], "0.9": [3, 4, 5]})
    assert H.we_union(day) == frozenset({1, 2, 3, 4, 5})
    votes = H.we_vote_counts(day)
    assert votes[3] == 2  # appears in both quantiles
    assert votes[1] == 1


def test_we_top_consensus_is_deterministic_and_sized():
    day = _pools({"0.4": [10, 20, 30, 40], "0.6": [20, 30, 50, 60]})
    # votes: 20,30 → 2 each; 10,40,50,60 → 1; rest 0. top-4 ties break by number.
    pick = H.we_top_consensus(day, 4)
    assert pick == frozenset({20, 30, 10, 40})
    assert len(H.we_top_consensus(day, 10)) == 10


def test_overlap_counts_intersection():
    assert H.overlap(frozenset({1, 2, 3}), frozenset({2, 3, 4})) == 2
