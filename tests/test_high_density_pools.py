"""E115 — tests for the high-density decorrelated multi-pool combiner.

User 2026-07-06: raise the observed frequency of 50%+ (and even 60%+) hit-rate
recommendations, with SMALLER pools whose hit density beats the size-20 track.

Honest math (E105/E112/E115: numbers are i.i.d., composition has no edge):
- a smaller pool has a strictly higher P(rate ≥ 50%) tail (relative variance),
- N pairwise-disjoint pools multiply the miss probabilities, so
  P(at least one pool ≥ 50%) = 1 - Π(1 - p_i) grows with N.
Both levers are pure combinatorics — no model claims involved.
"""

from __future__ import annotations

import os
import sys
from math import comb

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "Tools"))

import high_density_pools as hdp  # noqa: E402


# --------------------------------------------------------------------------- #
# Exact probability primitives
# --------------------------------------------------------------------------- #
def brute_p_rate_ge(n: int, rate: float) -> float:
    """Exact P(hit-rate ≥ rate) for a fixed size-n pool (hypergeometric)."""
    from math import ceil

    need = ceil(rate * n)
    denom = comb(80, n)
    return (
        sum(comb(20, h) * comb(60, n - h) for h in range(need, min(n, 20) + 1)) / denom
    )


def test_p_rate_ge_matches_bruteforce():
    for n in (8, 10, 12, 15, 20):
        for rate in (0.5, 0.6):
            assert abs(hdp.p_rate_ge(n, rate) - brute_p_rate_ge(n, rate)) < 1e-12


def test_smaller_pool_has_higher_50_tail():
    tails = [hdp.p_rate_ge(n, 0.5) for n in (20, 15, 12, 10, 8)]
    assert tails == sorted(tails)  # strictly improving as pool shrinks
    assert tails[0] < 0.005  # size-20 baseline ≈ 0.47%
    assert tails[-1] > 0.05  # size-8 ≥50% tail is > 5%


def test_p_any_independent_combiner():
    # 1 - (1-p)^N for equal pools; exact product otherwise
    assert abs(hdp.p_any([0.1, 0.1, 0.1]) - (1 - 0.9**3)) < 1e-12
    assert hdp.p_any([]) == 0.0
    assert abs(hdp.p_any([0.5, 0.2]) - (1 - 0.5 * 0.8)) < 1e-12


# --------------------------------------------------------------------------- #
# Disjoint pool construction from today's method votes
# --------------------------------------------------------------------------- #
def make_votes():
    """Vote counter where number k has 81-k votes (1 is hottest)."""
    return {n: 81 - n for n in range(1, 81)}


def test_build_disjoint_pools_shapes_and_disjointness():
    pools = hdp.build_disjoint_pools(make_votes(), n_pools=5, pool_size=12)
    assert len(pools) == 5
    seen: set[int] = set()
    for p in pools:
        assert len(p) == 12
        assert not (p & seen)  # pairwise disjoint
        seen |= p
    assert seen <= set(range(1, 81))


def test_build_disjoint_pools_round_robin_spreads_top_votes():
    pools = hdp.build_disjoint_pools(make_votes(), n_pools=4, pool_size=10)
    # the 4 hottest numbers (1..4) must land in 4 DIFFERENT pools
    for i, num in enumerate([1, 2, 3, 4]):
        assert num in pools[i]


def test_build_disjoint_pools_caps_at_universe():
    pools = hdp.build_disjoint_pools(make_votes(), n_pools=9, pool_size=10)
    # 9×10 = 90 > 80 → must cap pools rather than duplicate numbers
    total = sum(len(p) for p in pools)
    assert total <= 80
    seen: set[int] = set()
    for p in pools:
        assert not (p & seen)
        seen |= p


# --------------------------------------------------------------------------- #
# Report block
# --------------------------------------------------------------------------- #
def test_build_block_math_is_honest():
    votes = make_votes()
    block = hdp.build_block(votes, n_pools=5, pool_size=12)
    assert block["n_pools"] == 5
    assert block["pool_size"] == 12
    p1 = hdp.p_rate_ge(12, 0.5)
    assert abs(block["p_single_50"] - p1) < 1e-12
    assert abs(block["p_any_50"] - (1 - (1 - p1) ** 5)) < 1e-9
    assert block["p_any_50"] > block["p_single_50"]
    # 60% tail is also reported
    assert 0 < block["p_any_60"] < block["p_any_50"]
    assert len(block["pools"]) == 5


def test_render_md_mentions_key_numbers():
    votes = make_votes()
    block = hdp.build_block(votes, n_pools=5, pool_size=12)
    md = hdp.render_md(block, "2026-07-06")
    assert "50%" in md and "60%" in md
    assert "2026-07-06" in md
    for p in block["pools"]:
        assert p["name"] in md


# --------------------------------------------------------------------------- #
# Size tradeoff (user-facing selection guide) — Part 1/3
# --------------------------------------------------------------------------- #
def test_size_tradeoff_smaller_pool_higher_tail_lower_expected():
    rows = hdp.size_tradeoff(sizes=(20, 12, 8), n_pools=5)
    by_size = {r["pool_size"]: r for r in rows}
    # smaller pool → higher single-pool P(>=50%), lower expected hits
    assert by_size[8]["p_single_50"] > by_size[12]["p_single_50"]
    assert by_size[12]["p_single_50"] > by_size[20]["p_single_50"]
    assert by_size[8]["expected_hits"] < by_size[20]["expected_hits"]
    # expected hits = 0.25 * size
    for s, r in by_size.items():
        assert abs(r["expected_hits"] - 0.25 * s) < 1e-9


def test_size_tradeoff_caps_pools_at_universe():
    # size-20 can host at most 80 // 20 = 4 disjoint pools, not 5
    rows = hdp.size_tradeoff(sizes=(20,), n_pools=5)
    row = rows[0]
    assert row["max_pools"] == 4
    assert row["n_pools"] == 4
    assert row["total_numbers"] == 80  # 4 * 20


def test_size_tradeoff_p_any_matches_closed_form():
    rows = hdp.size_tradeoff(sizes=(12,), n_pools=5)
    row = rows[0]
    p1 = hdp.p_rate_ge(12, 0.5)
    assert abs(row["p_any_50"] - (1 - (1 - p1) ** 5)) < 1e-9


def test_render_md_includes_selection_guide():
    votes = make_votes()
    block = hdp.build_block(votes, n_pools=5, pool_size=12)
    md = hdp.render_md(block, "2026-07-06")
    assert "选择指南" in md
    assert "需买号数" in md
