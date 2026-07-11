"""E122 — tests for the same-day co-high method-intersection study.

User 2026-07-09 (follow-up): MULTI_50_TRACKER — accurately catch the day's
high-hit methods and their intersection (e.g. two methods both hit 11 numbers
today → their intersection is those 11 numbers) to chase excess returns.

Honest framing: the co-high intersection is only knowable AFTER the draw
(retrospective/descriptive); the experiment must test whether any EX-ANTE
pair-selection rule (yesterday's top, cycle-due radar, historical co-high
pairs) yields intersection numbers with per-number hit rate above 25%.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "Tools"))

from experiments.e122_cohigh_intersection import core  # noqa: E402


# --------------------------------------------------------------------------- #
# Retrospective co-high pair mining (descriptive, after the draw)
# --------------------------------------------------------------------------- #
def test_cohigh_pairs_only_above_threshold():
    drawn = frozenset(range(1, 21))
    pool_hi1 = set(range(1, 21))  # 20/20
    pool_hi2 = set(range(1, 11)) | set(range(61, 71))  # 10/20
    pool_lo = set(range(61, 81))  # 0/20
    scores = {
        "A": (pool_hi1, 20, 20),
        "B": (pool_hi2, 10, 20),
        "C": (pool_lo, 0, 20),
    }
    pairs = core.cohigh_pairs_scored(scores, drawn, min_rate=0.5)
    names = {tuple(sorted((p["m1"], p["m2"]))) for p in pairs}
    assert names == {("A", "B")}
    p = pairs[0]
    # intersection = 1..10 → all drawn → density 1.0
    assert p["inter_size"] == 10
    assert p["inter_hits"] == 10
    assert abs(p["inter_rate"] - 1.0) < 1e-9


def test_cohigh_pairs_skips_identical_pools():
    drawn_pool = set(range(1, 21))
    scores = {
        "A": (drawn_pool, 20, 20),
        "B": (set(drawn_pool), 20, 20),  # identical pool → same-pool pair skipped
    }
    pairs = core.cohigh_pairs(scores, min_rate=0.5)
    assert pairs == []


def test_retrospective_summary_counts_days():
    hi = set(range(1, 21))
    hi2 = set(range(1, 11)) | set(range(61, 71))
    per_day = {
        "d1": {"A": (hi, 20, 20), "B": (hi2, 10, 20)},
        "d2": {"A": (set(range(61, 81)), 0, 20), "B": (hi2, 10, 20)},
    }
    rep = core.retrospective_cohigh(per_day, ["d1", "d2"], min_rate=0.5)
    assert rep["n_days"] == 2
    assert rep["n_days_with_pair"] == 1  # only d1 has a co-high pair
    assert rep["mean_inter_rate"] == 1.0


# --------------------------------------------------------------------------- #
# Ex-ante pair selectors (leak-free: only data strictly before day d)
# --------------------------------------------------------------------------- #
def make_panel():
    """3 days; method A is always perfect, B mediocre, C bad."""
    drawn = frozenset(range(1, 21))
    a = set(range(1, 21))
    b = set(range(1, 11)) | set(range(61, 71))
    c = set(range(61, 81))
    per_day = {
        d: {"A": (a, 20, 20), "B": (b, 10, 20), "C": (c, 0, 20)}
        for d in ("d1", "d2", "d3")
    }
    return per_day, ["d1", "d2", "d3"], drawn


def test_select_pair_yesterday_top2():
    per_day, dates, _ = make_panel()
    pair = core.select_pair_yesterday_top2(per_day, dates, "d3")
    assert pair == ("A", "B")  # top-2 by yesterday's (d2) rate


def test_select_pair_cohist():
    per_day, dates, _ = make_panel()
    # A+B are co-high (≥0.5) on every prior day → most frequent co-high pair
    pair = core.select_pair_cohist(per_day, dates, "d3", min_rate=0.5)
    assert pair == ("A", "B")


def test_exante_replay_leak_free_and_aggregates():
    per_day, dates, drawn = make_panel()
    draws = {d: drawn for d in dates}
    res = core.exante_replay(per_day, dates, draws, selector="yesterday_top2")
    # d1 has no prior day → skipped; d2, d3 evaluated
    assert res["n_days"] == 2
    # intersection of A(1..20) and B(1..10,61..70) = 1..10, all drawn
    assert res["n_numbers"] == 20
    assert res["n_hits"] == 20
    assert abs(res["rate"] - 1.0) < 1e-9
    lo, hi = res["ci95"]
    assert 0.0 <= lo <= res["rate"] <= hi <= 1.0


def test_exante_replay_unknown_selector():
    per_day, dates, drawn = make_panel()
    draws = {d: drawn for d in dates}
    try:
        core.exante_replay(per_day, dates, draws, selector="nope")
        raise AssertionError("expected ValueError")
    except ValueError:
        pass
