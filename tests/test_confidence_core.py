"""E116 — tests for the confidence-core report (Part 2, honest descriptive board).

User 2026-07-07: extract the day's "highest-confidence numbers" from
ALL_METHODS_PREDICTIONS using lottery regularities. Honest by construction —
per-number probability stays 25% (i.i.d. Bernoulli(0.25)); E116's no-leakage
backtest showed no regularity filter clears a 95% CI lower bound above 25%.
These tests pin the deterministic selection (drop-yesterday over votes), the
combinatorial 'lock-all' null, and the honesty of the rendered board.
"""

from __future__ import annotations

import os
import sys
from collections import Counter
from math import comb

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "Tools"))

import confidence_core as cc  # noqa: E402


def make_votes() -> Counter:
    """Number k has 81-k votes (1 is hottest)."""
    return Counter({n: 81 - n for n in range(1, 81)})


# --------------------------------------------------------------------------- #
# Core selection: top votes minus yesterday (deterministic, reproducible)
# --------------------------------------------------------------------------- #
def test_vote_rank_orders_by_votes_then_number():
    votes = Counter({5: 10, 3: 10, 9: 4})
    ranked = cc.vote_rank(votes)
    # ties (5 and 3 both 10) break by ascending number → 3 before 5
    assert ranked[0] == 3 and ranked[1] == 5 and ranked[2] == 9


def test_drop_yesterday_excludes_yesterday_numbers():
    votes = make_votes()  # hottest are 1,2,3,...
    yesterday = frozenset({1, 2, 3})
    block = cc.build_core(votes, yesterday, Counter(), {}, k=5)
    assert not (set(block["core"]) & yesterday)
    # with 1,2,3 dropped, the hottest survivors are 4,5,6,7,8
    assert block["core"] == [4, 5, 6, 7, 8]
    assert block["dropped_yesterday"] == [1, 2, 3]


def test_build_core_is_deterministic():
    votes = make_votes()
    y = frozenset({10, 20})
    a = cc.build_core(votes, y, Counter(), {}, k=8)
    b = cc.build_core(votes, y, Counter(), {}, k=8)
    assert a["core"] == b["core"]
    assert len(a["core"]) == 8


def test_build_core_falls_back_when_too_few_survivors():
    votes = Counter({1: 5, 2: 4, 3: 3})  # only 3 numbers voted
    # yesterday drops everything with votes; fallback keeps plain ranking
    y = frozenset({1, 2, 3})
    block = cc.build_core(votes, y, Counter(), {}, k=3)
    assert len(block["core"]) == 3


# --------------------------------------------------------------------------- #
# Honesty: constant per-number probability + combinatorial lock-all null
# --------------------------------------------------------------------------- #
def test_per_number_prob_is_baseline():
    block = cc.build_core(make_votes(), frozenset(), Counter(), {}, k=10)
    assert block["per_number_prob"] == cc.BASELINE == 0.25


def test_p_all_k_null_matches_combinatorics():
    for k in (5, 10, 15):
        assert abs(cc.p_all_k_null(k) - comb(20, k) / comb(80, k)) < 1e-15
    # locking all 10 is ~1 in 8.9 million
    assert cc.p_all_k_null(10) < 2e-7


def test_no_frozen_backtest_rate_is_reported():
    # "历史实测命中率 26.3% (95% CI [24.3%, 28.5%], 覆盖 25%)" was built from constants
    # frozen on 2026-07-07, the words "覆盖 25%" included -- not from a replay.
    assert not hasattr(cc, "EMPIRICAL_RATE")
    assert not hasattr(cc, "EMPIRICAL_CI")
    for k in (5, 8, 10):
        block = cc.build_core(make_votes(), frozenset({1, 2}), Counter(), {}, k=k)
        # JSON keys stay for older readers, without a value
        assert block["empirical_rate"] is None and block["empirical_ci"] is None
        md = cc.render_md(block, "2026-11-10")
        assert "每号命中概率恒为 25% (均匀开奖)" in md
        for stale in ("覆盖 25%", "历史实测", "26.3%", "24.3%", "28.5%", "95% CI ["):
            assert stale not in md


# --------------------------------------------------------------------------- #
# Render
# --------------------------------------------------------------------------- #
def test_render_md_is_honest_and_complete():
    votes = make_votes()
    gaps = {n: n % 7 for n in range(1, 81)}
    block = cc.build_core(votes, frozenset({1, 2}), Counter({4: 8, 5: 2}), gaps, k=10)
    md = cc.render_md(block, "2026-07-06")
    assert "2026-07-06" in md
    assert "25%" in md  # per-number probability disclosed
    assert "诚实" in md  # honesty disclaimer present
    for n in block["core"]:
        assert f"{n:02d}" in md


# --------------------------------------------------------------------------- #
# Regularity checkup (descriptive; user-listed lottery regularities) — E120
# --------------------------------------------------------------------------- #
def make_draws() -> dict:
    """3 history days + a target day; draws are 20-number frozensets."""
    return {
        "2026-01-01": frozenset(range(1, 21)),
        "2026-01-02": frozenset(range(11, 31)),
        "2026-01-03": frozenset(range(21, 41)),
    }


def test_checkup_yesterday_overlap_is_zero_by_construction():
    draws = make_draws()
    votes = make_votes()
    yesterday = draws["2026-01-03"]
    block = cc.build_core(votes, yesterday, Counter(), {}, k=10)
    chk = cc.regularity_checkup(block, draws, "2026-01-04")
    assert chk["yesterday_overlap"] == 0  # drop_yesterday guarantees this


def test_checkup_max_hist_overlap_bounded_by_k():
    draws = make_draws()
    block = cc.build_core(make_votes(), frozenset(), Counter(), {}, k=10)
    chk = cc.regularity_checkup(block, draws, "2026-01-04")
    assert 0 <= chk["max_hist_overlap"] <= 10
    assert chk["n_hist_draws"] == 3


def test_checkup_temp_mix_sums_to_k():
    draws = make_draws()
    hotcold = Counter({n: (3 if n <= 20 else 0) for n in range(1, 81)})
    yesterday = frozenset()
    block = cc.build_core(make_votes(), yesterday, hotcold, {}, k=10)
    chk = cc.regularity_checkup(block, draws, "2026-01-04")
    mix = chk["temp_mix"]
    assert mix["hot"] + mix["warm"] + mix["cold"] == 10


def test_top_pairs_counts_cooccurrence():
    draws = {
        "2026-01-01": frozenset({1, 2} | set(range(30, 48))),
        "2026-01-02": frozenset({1, 2} | set(range(50, 68))),
    }
    pairs = cc.top_pairs_in_core(draws, "2026-01-03", [1, 2, 3])
    assert pairs and pairs[0]["pair"] == [1, 2]
    assert pairs[0]["count"] == 2  # 1+2 co-occurred on both days


def test_render_md_includes_checkup_section():
    draws = make_draws()
    votes = make_votes()
    block = cc.build_core(votes, draws["2026-01-03"], Counter(), {}, k=10)
    block["regularity_checkup"] = cc.regularity_checkup(block, draws, "2026-01-04")
    md = cc.render_md(block, "2026-01-04")
    assert "彩票规律体检" in md
    assert "今天≠昨天" in md
    assert "非全热非全冷" in md


def test_render_md_no_checkup_section_when_absent():
    block = cc.build_core(make_votes(), frozenset(), Counter(), {}, k=10)
    md = cc.render_md(block, "2026-01-04")
    assert "彩票规律体检" not in md
