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

    # 10/20 on six draws in a row: far beyond the hypergeometric null
    above = backtest_pool("a", [list(range(1, 21))] * 6, [set(range(1, 11))] * 6)
    assert above.hit_rate == pytest.approx(0.5)
    assert above.p_value < 1e-9
    assert above.beats_random is True
    assert above.verdict == "above-random (forward, corrected p<0.05)"


def _days(hit_counts: list[int]) -> tuple[list[list[int]], list[set[int]]]:
    pool = list(range(1, 21))
    return [pool] * len(hit_counts), [set(range(1, h + 1)) for h in hit_counts]


def test_p_value_is_the_exact_null_z_test():
    # exactly the null mean (5/20 every day) -> z = 0 -> one-sided p = 0.5
    st = backtest_pool("flat", *_days([5] * 40))
    assert st.p_value == pytest.approx(0.5)
    # 156 days averaging 5.301: z = 0.301 / sqrt(2.848/156) = 2.23
    st = backtest_pool("lift", *_days([5] * 109 + [6] * 47))
    var_day = 20 * 0.25 * 0.75 * 60 / 79
    z = (827 / 156 - 5) / (var_day / 156) ** 0.5
    assert z == pytest.approx(2.23, abs=0.01)
    assert st.p_value == pytest.approx(0.0129, abs=0.0005)


def test_verdict_is_corrected_for_the_strategies_shown_together():
    pools, actuals = _days([5] * 109 + [6] * 47)  # uncorrected p = 0.013
    alone = backtest_pool("x", pools, actuals, n_compared=1)
    assert alone.beats_random is True
    among_four = backtest_pool("x", pools, actuals, n_compared=4)
    assert among_four.p_value * 4 > 0.05
    assert among_four.beats_random is False
    assert among_four.verdict == "best-available (point>0.25, 未通过多重校正)"


def test_empty_history_is_not_called_below_random():
    st = backtest_pool("none", [], [])
    assert st.n == 0 and st.beats_random is False
    assert st.verdict == "no forward sample"


def test_collect_daily_only_scores_draws_after_the_selection_date(tmp_path):
    import json

    from e101_honest_headline import SELECTION_CUTOFF, collect_daily

    assert SELECTION_CUTOFF == "2026-05-30"
    actuals = {}
    for date in ("2026-05-28", "2026-05-29", "2026-05-30", "2026-06-01"):
        d = tmp_path / date
        d.mkdir()
        (d / "lstm_density_optimizer.json").write_text(
            json.dumps({"today_candidates": {"s": {"pool": [1, 2, 3]}}})
        )
        actuals[date] = {1, 2}
    pools, acts = collect_daily(str(tmp_path), "s", actuals)
    assert len(pools) == len(acts) == 2  # 05-30 and 06-01 only
    everything, _ = collect_daily(str(tmp_path), "s", actuals, since=None)
    assert len(everything) == 4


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


def _headline(primary: BacktestStat, others: list[BacktestStat]) -> str:
    mt = decorrelated_max_of_3({"AG": [1, 2, 3], "NF": [10, 11, 12]}, k=3)
    return build_headline_md("2026-11-10", primary, [1, 2, 3], others, mt)


def test_headline_summary_matches_its_own_table():
    # 156 forward draws averaging 5.25/20: z = 1.85, p = 0.032, x2 = 0.064
    pools, actuals = _days([5] * 117 + [6] * 39)
    weak = backtest_pool("weak", pools, actuals, n_compared=2)
    assert weak.p_value == pytest.approx(0.032, abs=0.002)
    flat = backtest_pool("flat", *_days([5] * 156), n_compared=2)
    md = _headline(weak, [flat])
    assert "2 个构造中 **0 个**" in md
    assert "CI-clear" not in md and "above-random" not in md
    assert "2026-05-30" in md  # selection date is stated
    assert "全部历史" not in md

    strong = backtest_pool("strong", *_days([10] * 30), n_compared=2)
    md = _headline(strong, [flat])
    assert "2 个构造中 **1 个**" in md
    assert "above-random (forward, corrected p<0.05)" in md


def test_empty_forward_sample_renders_dashes_not_nan():
    md = _headline(backtest_pool("none", [], [], n_compared=2), [])
    assert "nan" not in md and "0.00/0" not in md
    assert "尚无前向样本" in md


def test_pool_size_ignores_duplicates_and_follows_each_day():
    # day 1: 20 distinct numbers written with a duplicate; day 2: a 22-number pool
    pools = [list(range(1, 21)) + [20], list(range(1, 23))]
    actuals = [set(range(1, 6)), set(range(1, 7))]
    st = backtest_pool("mixed", pools, actuals)
    assert st.hits == (5, 6)
    assert st.hit_rate == pytest.approx(11 / 42)  # total hits / total distinct numbers
    assert st.size == 20  # most common daily size, for display


def test_headline_says_the_verdict_is_recomputed_every_day():
    md = _headline(backtest_pool("a", *_days([5] * 40)), [])
    assert "每天" in md and "序贯" in md
    assert "约 200 个" not in md  # no unverifiable counts


def test_headline_has_no_stale_literal_rates():
    md = _headline(backtest_pool("a", *_days([5] * 40)), [])
    assert "23.5%" not in md
