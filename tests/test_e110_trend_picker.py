"""Contract tests for the E110 trend-focused recommender (Tools/method_trend_picker.py).

These lock the honest math (hypergeometric tails, size law), the no-leakage
panel/trend construction, the de-correlated union builder, and the render, so
the daily TREND_RECOMMENDATION stays reproducible and never overclaims.

Run: .venv/bin/pytest tests/test_e110_trend_picker.py -q
"""

from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "Tools"))

import method_trend_picker as T  # noqa: E402


# --------------------------------------------------------------------------
# Probability primitives — exact, size-matched (the honesty backbone)
# --------------------------------------------------------------------------
def test_hyper_tail_known_values():
    # values verified against the E110 exploration (math.comb, exact)
    assert T.hyper_tail(8, 20) == pytest.approx(0.0709, abs=5e-4)
    assert T.hyper_tail(10, 25) == pytest.approx(0.0372, abs=5e-4)
    assert T.hyper_tail(10, 30) == pytest.approx(0.1433, abs=5e-4)
    assert T.hyper_tail(10, 40) == pytest.approx(0.6016, abs=5e-4)


def test_hyper_tail_edges():
    assert T.hyper_tail(0, 20) == pytest.approx(1.0)  # always at least 0 hits
    assert T.hyper_tail(21, 20) == 0.0  # can't hit more than pool size
    assert T.hyper_tail(10, 0) == 0.0  # empty pool
    # monotone non-increasing in threshold
    prev = 1.0
    for x in range(0, 21):
        cur = T.hyper_tail(x, 20)
        assert cur <= prev + 1e-12
        prev = cur


def test_hyper_tail_is_a_probability():
    for n in (10, 20, 25, 35, 40):
        for x in range(0, n + 1):
            v = T.hyper_tail(x, n)
            assert 0.0 <= v <= 1.0


def test_expected_hits_size_law():
    # E105 size law: expected hits = 0.25 * size, regardless of composition
    assert T.expected_hits(20) == pytest.approx(5.0)
    assert T.expected_hits(40) == pytest.approx(10.0)
    assert T.expected_hits(25) == pytest.approx(6.25)


# --------------------------------------------------------------------------
# Panel / no leakage
# --------------------------------------------------------------------------
@pytest.fixture(scope="module")
def panel():
    return T.load_panel()


def test_panel_loads_sorted_and_scorable(panel):
    dates, per_day, draws = panel
    assert len(dates) >= 60, "should have a meaningful scorable history"
    assert dates == sorted(dates)
    for d in dates:
        assert d in draws  # every scorable day has an actual draw
        assert per_day[d], f"no methods for {d}"


def test_panel_hits_consistent_with_draw(panel):
    dates, per_day, draws = panel
    d = dates[-1]
    draw = draws[d]
    for _m, (pool, hits, size) in list(per_day[d].items())[:50]:
        assert hits == len(pool & set(draw))
        assert size == len(pool)
        assert 0 <= hits <= size


def test_load_today_pools_are_size20(panel):
    dates, _per_day, _draws = panel
    pools = T.load_today_pools(dates[-1])
    if pools:
        for _m, p in list(pools.items())[:20]:
            assert len(p) == T.POOL_SIZE
            assert min(p) >= 1 and max(p) <= 80


def test_compute_trends_no_leakage(panel):
    """Trends for a target date must use only history strictly before it."""
    dates, per_day, _draws = panel
    target = dates[-1]
    history = [d for d in dates if d < target]
    assert target not in history
    trends = T.compute_trends(per_day, history)
    assert trends
    # n_days for any method cannot exceed the window cap
    for t in list(trends.values())[:30]:
        assert t.n_days <= max(T.TREND_WINDOWS)
        assert set(t.window_rates) == set(T.TREND_WINDOWS)
        for r in t.window_rates.values():
            assert 0.0 <= r <= 1.0


# --------------------------------------------------------------------------
# Trend ranking + de-correlated union
# --------------------------------------------------------------------------
def test_rank_hot_orders_by_trailing_rate(panel):
    dates, per_day, _draws = panel
    history = [d for d in dates if d < dates[-1]]
    trends = T.compute_trends(per_day, history)
    ranked = T.rank_hot(trends, k=10)
    rates = [t.window_rates.get(10, 0.0) for t in ranked]
    assert rates == sorted(rates, reverse=True)


def test_decorrelated_union_hits_target_size():
    # 4 disjoint pools of 10 -> union easily reaches any target <= 40
    pools = {
        "a": set(range(1, 11)),
        "b": set(range(11, 21)),
        "c": set(range(21, 31)),
        "d": set(range(31, 41)),
    }
    pool, used = T.decorrelated_union(["a", "b", "c", "d"], pools, target_size=25)
    assert len(pool) == 25
    assert all(1 <= n <= 80 for n in pool)
    assert len(used) >= 3


def test_decorrelated_union_skips_near_duplicates():
    base = set(range(1, 21))
    pools = {
        "a": base,
        "dup": set(range(1, 20)) | {99 - 99 + 21},  # ~95% overlap with a
        "b": set(range(21, 41)),
    }
    _pool, used = T.decorrelated_union(
        ["a", "dup", "b"], pools, target_size=40, max_jaccard=0.6
    )
    assert "dup" not in used  # near-duplicate of "a" must be skipped
    assert "a" in used and "b" in used


def test_decorrelated_union_empty():
    assert T.decorrelated_union([], {}, 20) == ([], [])


# --------------------------------------------------------------------------
# Achievable ceiling — in-advance strategies vs post-hoc headline
# --------------------------------------------------------------------------
def test_achievable_ceiling_rows_are_valid_summaries(panel):
    dates, per_day, draws = panel
    rows = T.achievable_ceiling(per_day, dates, draws)
    assert rows, "should score at least one strategy"
    for r in rows:
        assert r["n_days"] > 0
        assert 0.0 <= r["mean_rate"] <= 1.0
        assert 0.0 <= r["days_ge40"] <= 1.0
        assert 0.0 <= r["days_ge50"] <= 1.0
    names = {r["strategy"] for r in rows}
    assert {"headline_max", "random20"} <= names


def test_achievable_ceiling_headline_is_unreachable_selection(panel):
    """The headline 'max over all methods' must dwarf every in-advance strategy
    (the selection gap), and no in-advance strategy may beat ~25% (i.i.d.)."""
    dates, per_day, draws = panel
    by = {r["strategy"]: r for r in T.achievable_ceiling(per_day, dates, draws)}
    headline = by["headline_max"]["mean_rate"]
    for name in ("hot_top1", "hot_consensus20", "global_vote20", "random20"):
        # in-advance picks trail the post-hoc headline by a wide margin
        assert by[name]["mean_rate"] < headline - 0.10
        # and cluster at the i.i.d. baseline — no demonstrable edge
        assert abs(by[name]["mean_rate"] - 0.25) < 0.06
    # headline reaches >=50% on many days; consensus almost never does
    assert by["headline_max"]["days_ge50"] > 0.15
    assert by["global_vote20"]["days_ge50"] < 0.10


def test_achievable_ceiling_is_deterministic(panel):
    dates, per_day, draws = panel
    a = T.achievable_ceiling(per_day, dates, draws)
    b = T.achievable_ceiling(per_day, dates, draws)
    assert a == b  # seeded random baseline -> byte-stable report


# --------------------------------------------------------------------------
# Hot/cold/overdue (no leakage, valid permutations)
# --------------------------------------------------------------------------
def test_hot_cold_overdue_permutations(panel):
    dates, _per_day, _draws = panel
    hco = T.hot_cold_overdue(dates[-1])
    for key in ("hot", "cold", "overdue"):
        assert sorted(hco[key]) == list(range(1, 81)), f"{key} must permute 1..80"


# --------------------------------------------------------------------------
# End-to-end recommendation + render
# --------------------------------------------------------------------------
@pytest.fixture(scope="module")
def rec(panel):
    dates, _per_day, _draws = panel
    # use the latest scorable date as a stand-in target (its pools exist)
    return T.build_recommendation(dates[-1])


def test_recommendation_shape(rec):
    assert rec["iid_baseline"] == 0.25
    assert rec["plays"], "should produce at least one play"
    assert rec["trend_dashboard"], "should produce a dashboard"
    assert "honesty" in rec


def test_recommendation_includes_ceiling(rec):
    rows = rec["achievable_ceiling"]
    assert rows
    by = {r["strategy"]: r for r in rows}
    assert "headline_max" in by and "global_vote20" in by
    # the report itself carries the selection-gap proof
    assert by["headline_max"]["mean_rate"] > by["global_vote20"]["mean_rate"] + 0.10


def test_plays_expected_hits_follow_size_law(rec):
    for p in rec["plays"]:
        assert p["expected_hits"] == pytest.approx(0.25 * p["size"], abs=1e-6)
        assert 0.0 <= p["p_ge10"] <= 1.0
        assert 0.0 <= p["p_40pct"] <= 1.0
        assert all(1 <= n <= 80 for n in p["pool"])
        assert len(p["pool"]) == p["size"] or len(p["pool"]) == len(set(p["pool"]))


def test_count_chaser_beats_tight_on_count_not_rate(rec):
    """The big union must have higher expected hits AND higher P(>=10), but its
    density stays ~25% (size law) — never a 40%+ rate guarantee."""
    plays = {p["name"]: p for p in rec["plays"]}
    if "count_chaser_40" in plays and "tight_20" in plays:
        big, small = plays["count_chaser_40"], plays["tight_20"]
        assert big["expected_hits"] > small["expected_hits"]
        assert big["p_ge10"] >= small["p_ge10"]
        # density identical to baseline: E[hits]/size == 0.25
        assert big["expected_hits"] / big["size"] == pytest.approx(0.25, abs=1e-9)


def test_render_md_smoke(rec):
    md = T.render_md(rec)
    assert "命中趋势推荐" in md
    assert "i.i.d" in md or "0.25" in md  # honesty disclaimer present
    assert "命中趋势看板" in md
    assert "冷热" in md
    assert "可达上限" in md  # the in-advance-vs-headline ceiling panel
