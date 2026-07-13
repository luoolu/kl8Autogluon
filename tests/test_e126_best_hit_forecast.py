"""E126 — tests for the ex-ante "最佳命中号码" (best-hit column) forecast.

User 2026-07-13: 把 YESTERDAY_HITS 里面的最佳命中号码提前预测放到
TODAY_TOP_INTERSECTION 里面 — predict, before the draw, which numbers will
land in tomorrow's champion-method best-hit column.

Honesty: the lift over a random number is a COVERAGE effect (high-vote numbers
sit in more pools, so whichever pool ends up champion likely carries them) —
per-number draw probability stays 25% (E104-E112).
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "Tools"))

import daily_top_intersection as dti  # noqa: E402


def pool_with_hits(h: int) -> set[int]:
    h = max(0, min(20, h))
    return set(range(1, h + 1)) | set(range(21, 21 + (20 - h)))


def make_panel(method_hits: dict[str, list[int]]):
    n = max((len(v) for v in method_hits.values()), default=0)
    dates = [f"2026-01-{i + 1:03d}" for i in range(n)]
    per_day: dict = {d: {} for d in dates}
    for mth, hits in method_hits.items():
        for i, h in enumerate(hits):
            per_day[dates[i]][mth] = (pool_with_hits(h), h, 20)
    draws = {d: frozenset(range(1, 21)) for d in dates}
    return per_day, dates, draws


# --------------------------------------------------------------------------- #
# day champion (the ex-post 最佳命中号码 target)
# --------------------------------------------------------------------------- #
def test_day_champion_picks_highest_hit_method():
    per_day, dates, draws = make_panel({"A": [4, 11], "B": [4, 7]})
    champ = dti.day_champion(per_day, dates[-1], draws)
    assert champ["method"] == "A"
    assert champ["hits"] == 11
    # best_numbers is exactly pool ∩ draw — the YESTERDAY_HITS column
    assert champ["best_numbers"] == sorted(pool_with_hits(11) & set(range(1, 21)))


def test_day_champion_ignores_non_size20_pools():
    # a size-40 method with more raw hits must NOT be crowned: the target is
    # this report's canonical size-20 champion (apples-to-apples with votes)
    per_day, dates, draws = make_panel({"A": [4, 9]})
    d = dates[-1]
    big_pool = set(range(1, 41))  # 40 numbers, 20 hits vs draw 1..20
    per_day[d]["BIG"] = (big_pool, 20, 40)
    champ = dti.day_champion(per_day, d, draws)
    assert champ["method"] == "A"
    assert champ["size"] == 20
    # and the ex-ante vote builder skips the size-40 pool as well
    counts = dti._exante_votes_for_day(per_day, dates[0], d, top_k=8)
    assert set(counts) <= pool_with_hits(9)


def test_day_champion_none_without_draw():
    per_day, dates, _draws = make_panel({"A": [4, 11]})
    assert dti.day_champion(per_day, dates[-1], {}) is None
    assert dti.day_champion(per_day, "2099-01-01", {"2099-01-01": frozenset()}) is None


# --------------------------------------------------------------------------- #
# ex-ante prediction = top-N vote numbers
# --------------------------------------------------------------------------- #
def test_predict_best_hit_numbers_takes_top_n_votes():
    votes = [{"number": n, "votes": 10 - n} for n in range(1, 8)]
    assert dti.predict_best_hit_numbers(votes, top_n=3) == [1, 2, 3]
    assert dti.predict_best_hit_numbers([], top_n=3) == []


def test_exante_votes_dedupe_identical_pools_and_cap_top_k():
    per_day, dates, _draws = make_panel({"A": [11, 5], "B": [10, 5], "C": [9, 5]})
    same = pool_with_hits(5)
    d0, d1 = dates
    per_day[d1] = {"A": (same, 5, 20), "B": (same, 5, 20), "C": (same, 5, 20)}
    counts = dti._exante_votes_for_day(per_day, d0, d1, top_k=8)
    # three identical pools collapse to ONE vote per number
    assert all(c == 1 for c in counts.values())
    counts2 = dti._exante_votes_for_day(
        {
            **per_day,
            d1: {"A": (pool_with_hits(5), 5, 20), "B": (pool_with_hits(6), 6, 20)},
        },
        d0,
        d1,
        top_k=1,
    )
    assert max(counts2.values()) == 1  # top_k=1 keeps only the best pool


# --------------------------------------------------------------------------- #
# walk-forward backtest (no leakage)
# --------------------------------------------------------------------------- #
def test_backtest_reports_rates_in_range():
    per_day, dates, draws = make_panel(
        {"A": [11, 10, 9, 11, 10, 9], "B": [5, 6, 5, 6, 5, 6]}
    )
    bt = dti.backtest_best_hit_forecast(per_day, dates, draws, top_n=5)
    assert bt is not None
    assert bt["n_days"] == len(dates) - 1
    for key in (
        "mean_best_hit_rate",
        "mean_drawn_rate",
        "mean_champion_pool_rate",
        "mean_random_baseline",
    ):
        assert 0.0 <= bt[key] <= 1.0
    # coverage channel: predicted numbers sit inside the champion pool at
    # least as often as they land in the best-hit column (best ⊆ pool)
    assert bt["mean_champion_pool_rate"] >= bt["mean_best_hit_rate"]


def test_backtest_none_when_no_history():
    assert dti.backtest_best_hit_forecast({}, [], {}) is None


# --------------------------------------------------------------------------- #
# block integration + render
# --------------------------------------------------------------------------- #
def test_block_carries_best_hit_forecast_with_draws():
    per_day, dates, draws = make_panel(
        {"A": [11, 10, 9, 11, 10, 9], "B": [5, 6, 5, 6, 5, 6]}
    )
    today = {"A": pool_with_hits(5), "B": pool_with_hits(6)}
    block = dti.build_top_intersection(per_day, dates, today, top_k=2, draws=draws)
    bhf = block["best_hit_forecast"]
    assert bhf is not None
    assert bhf["yesterday"] == dates[-1]
    assert bhf["yesterday_champion"]["method"] == "A"
    assert bhf["predicted"] == [v["number"] for v in bhf["predicted_with_votes"]]
    assert bhf["backtest"]["n_days"] >= dti.BEST_HIT_MIN_DAYS - 1


def test_block_forecast_none_without_draws():
    per_day, dates, _draws = make_panel({"A": [4, 11], "B": [4, 7]})
    today = {"A": pool_with_hits(5), "B": pool_with_hits(6)}
    block = dti.build_top_intersection(per_day, dates, today, top_k=2)
    assert block["best_hit_forecast"] is None


def test_render_md_shows_forecast_section_and_honesty():
    per_day, dates, draws = make_panel(
        {"A": [11, 10, 9, 11, 10, 9], "B": [5, 6, 5, 6, 5, 6]}
    )
    today = {"A": pool_with_hits(5), "B": pool_with_hits(6)}
    block = dti.build_top_intersection(per_day, dates, today, top_k=2, draws=draws)
    md = dti.render_md(block)
    assert "最佳命中号码提前预测" in md
    assert "E126" in md
    assert "昨日实录" in md
    assert "无泄漏回放" in md
    assert "25%" in md  # honesty note stays


def test_render_md_forecast_empty_safe():
    block = dti.build_top_intersection({}, [], {}, top_k=2, draws={})
    md = dti.render_md(block)
    assert "最佳命中号码提前预测" in md and isinstance(md, str)
