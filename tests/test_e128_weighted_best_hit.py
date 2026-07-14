"""E128 — tests for the rate-weighted best-hit forecast upgrade.

User 2026-07-14: YESTERDAY_HITS 总有几个方法有很好的命中数量 — 研究策略把
"最佳命中号码" 在当天预测出来. Experiment e128 replayed 9 strategies × 181
days: rate-weighted ALL-pool voting (each deduped size-20 pool votes with its
method's prev-day hit-rate) beats the E126 unweighted vote 16.7% vs 14.4% at
top-8 (15.9% vs 13.9% at top-10; baseline 11.6%, split-half stable). This
suite pins that upgrade.

Honesty: the lift is a COVERAGE effect — per-number draw probability stays
25% (E104-E112).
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
# weighted_pool_scores — the E128 core
# --------------------------------------------------------------------------- #
def test_weighted_scores_rank_by_summed_rate_weight():
    pools = {"A": {1, 2}, "B": {2, 3}}
    rates = {"A": 0.5, "B": 0.3}
    scores = dti.weighted_pool_scores(rates, pools)
    by_num = {s["number"]: s["weight"] for s in scores}
    assert by_num == {1: 0.5, 2: 0.8, 3: 0.3}
    # order: weight desc, then number asc
    assert [s["number"] for s in scores] == [2, 1, 3]


def test_weighted_scores_dedupe_identical_pools_take_max_weight():
    pools = {"A": {1, 2}, "B": {1, 2}, "C": {2, 3}}
    rates = {"A": 0.5, "B": 0.35, "C": 0.4}
    scores = dti.weighted_pool_scores(rates, pools)
    by_num = {s["number"]: s["weight"] for s in scores}
    # A and B share one pool → ONE vote with the max weight 0.5, not 0.85
    assert by_num[1] == 0.5
    assert by_num[2] == 0.9  # 0.5 (dedup A/B) + 0.4 (C)


def test_weighted_scores_baseline_for_unscored_methods():
    pools = {"NEW": {7, 8}}
    scores = dti.weighted_pool_scores({}, pools)
    assert all(s["weight"] == dti.BEST_HIT_BASE_W for s in scores)


def test_weighted_scores_empty_safe():
    assert dti.weighted_pool_scores({}, {}) == []


# --------------------------------------------------------------------------- #
# ex-ante day replay helper
# --------------------------------------------------------------------------- #
def test_exante_weighted_uses_prev_rates_and_size20_only():
    per_day, dates, _draws = make_panel({"A": [10, 5], "B": [4, 5]})
    d0, d1 = dates
    # add a non-size-20 pool on day d1 — must be ignored
    per_day[d1]["BIG"] = (set(range(1, 41)), 10, 40)
    per_day[d1]["B"] = (pool_with_hits(6), 6, 20)  # different pool from A
    scores = dti._exante_weighted_for_day(per_day, d0, d1)
    nums = {s["number"] for s in scores}
    assert nums <= (pool_with_hits(5) | pool_with_hits(6))
    # A's numbers weigh 0.5 (10/20), B's only 0.2 → A-only numbers rank higher
    top = scores[0]
    a_only = pool_with_hits(5) - pool_with_hits(6)
    b_only = pool_with_hits(6) - pool_with_hits(5)
    by_num = {s["number"]: s["weight"] for s in scores}
    assert all(by_num[a] > by_num[b] for a in a_only for b in b_only)
    assert top["weight"] >= max(by_num.values()) - 1e-9


# --------------------------------------------------------------------------- #
# backtest carries both weighted (primary) and unweighted (E126) rates
# --------------------------------------------------------------------------- #
def test_backtest_reports_weighted_and_vote_rates():
    per_day, dates, draws = make_panel(
        {"A": [11, 10, 9, 11, 10, 9], "B": [5, 6, 5, 6, 5, 6]}
    )
    bt = dti.backtest_best_hit_forecast(per_day, dates, draws, top_n=5)
    assert bt is not None
    for key in ("mean_best_hit_rate", "mean_vote_best_hit_rate"):
        assert 0.0 <= bt[key] <= 1.0
    # invariant: best ⊆ pool
    assert bt["mean_champion_pool_rate"] >= bt["mean_best_hit_rate"]


# --------------------------------------------------------------------------- #
# block integration + render
# --------------------------------------------------------------------------- #
def test_block_prediction_prefers_weighted_scores():
    per_day, dates, draws = make_panel(
        {"A": [11, 10, 9, 11, 10, 9], "B": [5, 6, 5, 6, 5, 6]}
    )
    today = {"A": pool_with_hits(5), "B": pool_with_hits(6)}
    block = dti.build_top_intersection(per_day, dates, today, top_k=2, draws=draws)
    bhf = block["best_hit_forecast"]
    assert bhf["predicted_weighted"], "weighted prediction must be present"
    assert bhf["predicted"] == [w["number"] for w in bhf["predicted_weighted"]]
    # A hit 9/20 yesterday vs B 6/20 → A-only numbers outrank B-only numbers
    weights = {w["number"]: w["weight"] for w in bhf["predicted_weighted"]}
    a_only = today["A"] - today["B"]
    b_only = today["B"] - today["A"]
    ranked_a = [n for n in weights if n in a_only]
    ranked_b = [n for n in weights if n in b_only]
    if ranked_a and ranked_b:
        assert max(weights[n] for n in ranked_a) > max(weights[n] for n in ranked_b)


def test_block_falls_back_to_votes_without_today_pools():
    per_day, dates, draws = make_panel(
        {"A": [11, 10, 9, 11, 10, 9], "B": [5, 6, 5, 6, 5, 6]}
    )
    bhf = dti.build_best_hit_forecast(per_day, dates, draws, votes=[], today_pools={})
    assert bhf["predicted_weighted"] == []
    assert bhf["predicted"] == []  # no votes either → empty, no crash


def test_render_md_shows_weighted_forecast_and_honesty():
    per_day, dates, draws = make_panel(
        {"A": [11, 10, 9, 11, 10, 9], "B": [5, 6, 5, 6, 5, 6]}
    )
    today = {"A": pool_with_hits(5), "B": pool_with_hits(6)}
    block = dti.build_top_intersection(per_day, dates, today, top_k=2, draws=draws)
    md = dti.render_md(block)
    assert "E128" in md
    assert "权重" in md
    assert "昨日命中率" in md
    assert "25%" in md  # honesty note stays
