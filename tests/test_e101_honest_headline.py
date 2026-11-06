"""Tests for Tools/e101_honest_headline pure recommendation logic."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "Tools"))

from e101_honest_headline import (  # noqa: E402
    BacktestStat,
    backtest_pool,
    build_headline_md,
    decorrelated_max_of_3,
    format_pool,
    jaccard,
    prepend_block,
    score_pool,
)


def test_score_pool_counts_intersection():
    assert score_pool([1, 2, 3, 4], {2, 4, 6}) == 2
    assert score_pool([1, 2, 3], set()) == 0
    assert score_pool([], {1, 2}) == 0


def test_jaccard_bounds():
    assert jaccard([1, 2, 3], [1, 2, 3]) == 1.0
    assert jaccard([1, 2, 3], [4, 5, 6]) == 0.0
    assert jaccard([1, 2, 3, 4], [3, 4, 5, 6]) == pytest.approx(2 / 6)
    assert jaccard([], []) == 1.0


def test_backtest_pool_mean_rate_and_hits():
    pools = [[1, 2, 3, 4], [1, 2, 3, 4]]
    actuals = [{1, 2}, {1, 2, 3, 4}]
    st = backtest_pool("p", pools, actuals)
    assert st.n == 2
    assert st.size == 4
    assert st.hits == (2, 4)
    assert st.mean_hits == 3.0
    assert st.hit_rate == pytest.approx(0.75)
    assert st.ci_lo <= st.hit_rate <= st.ci_hi


def test_backtest_pool_length_mismatch_raises():
    with pytest.raises(ValueError):
        backtest_pool("p", [[1, 2]], [{1}, {2}])


def test_backtest_verdicts():
    # at/below random: size 20, all 4 hits -> rate 0.20
    below = backtest_pool("b", [list(range(1, 21))] * 5, [set(range(1, 5))] * 5)
    assert below.hit_rate < 0.25
    assert below.verdict == "at/below random"
    assert below.beats_random is False

    # clearly above random and tight (identical high days) -> CI clear
    above = backtest_pool("a", [list(range(1, 21))] * 6, [set(range(1, 11))] * 6)
    assert above.hit_rate == pytest.approx(0.5)
    assert above.beats_random is True
    assert above.verdict == "above-random (CI-clear)"


def test_decorrelated_max_of_3_picks_disjoint_and_dedups_union():
    sources = {
        "A": [1, 2, 3, 4, 5],
        "A2": [1, 2, 3, 4, 6],  # near-duplicate of A
        "B": [10, 11, 12, 13, 14],
        "C": [20, 21, 22, 23, 24],
    }
    mt = decorrelated_max_of_3(sources, k=3)
    assert len(mt.chosen) == 3
    # should avoid having both A and A2 (highly similar) when disjoint options exist
    assert not ({"A", "A2"} <= set(mt.chosen))
    # union is sorted + de-duplicated
    assert mt.union == sorted(set(mt.union))
    assert mt.mean_pairwise_jaccard < 0.5


def test_decorrelated_handles_fewer_than_k():
    mt = decorrelated_max_of_3({"only": [1, 2, 3]}, k=3)
    assert mt.chosen == ["only"]
    assert mt.union == [1, 2, 3]


def test_format_pool_zero_pads_and_sorts():
    assert format_pool([5, 1, 12]) == "01, 05, 12"


def test_prepend_block_is_idempotent():
    base = "# Report\n\nbody text"
    block = "<!-- E101-HONEST-HEADLINE-BEGIN -->\nHEAD v1\n<!-- E101-HONEST-HEADLINE-END -->"
    once = prepend_block(base, block)
    assert once.count("E101-HONEST-HEADLINE-BEGIN") == 1
    assert "body text" in once
    # prepending a new version replaces the old block, not stacks it
    block2 = "<!-- E101-HONEST-HEADLINE-BEGIN -->\nHEAD v2\n<!-- E101-HONEST-HEADLINE-END -->"
    twice = prepend_block(once, block2)
    assert twice.count("E101-HONEST-HEADLINE-BEGIN") == 1
    assert "HEAD v2" in twice
    assert "HEAD v1" not in twice
    assert "body text" in twice


def test_build_headline_md_contains_key_sections():
    primary = BacktestStat(
        "lstm_core15_cold5",
        10,
        20,
        6.0,
        0.30,
        0.245,
        0.35,
        (5, 5, 8, 7, 6, 7, 7, 2, 5, 8),
    )
    other = BacktestStat(
        "top5_vote20", 10, 20, 4.7, 0.235, 0.19, 0.285, (3, 5, 4, 6, 5, 5, 2, 5, 8, 4)
    )
    mt = decorrelated_max_of_3(
        {"AG": [1, 2, 3], "NF": [10, 11, 12], "xLSTM": [20, 21, 22]}, k=3
    )
    md = build_headline_md("2026-05-30", primary, [1, 2, 3, 4, 5], [other], mt)
    assert "E101-HONEST-HEADLINE-BEGIN" in md
    assert "E101-HONEST-HEADLINE-END" in md
    assert "2026-05-30" in md
    assert "lstm_core15_cold5" in md
    assert "max-of-3" in md
    assert "57.5%" in md and "71%" not in md  # EV cap honesty note (E139 measured)
