"""E130 — tests for the intersection/union/frequency filter tracking block.

User 2026-07-15: 从 YESTERDAY_HITS 看, 研究每日所有 35+ 方法的关系 — 两两交集
号码的命中率、多方法交并集/票数频率筛出的号码的命中情况 — 把高命中的号码放到
TODAY_TOP_INTERSECTION 进行跟踪. Experiment e130 replayed a 34-filter grid
(候选方法集 × 票数阈值 × 权重) over 182 walk-forward days: leaders topm_all5
(昨日rate Top-5 池全交集) pooled 34.4%, topm_all4 30.4%, top8_ge6 29.4%,
w_top5 27.7% — but the grid max fails the max-of-34 Monte-Carlo selection
audit (p=0.067), so the block is tracked as DESCRIPTIVE only.

Honesty: per-number forward probability stays 25% (E104-E112).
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
# e130_pool_rates — dedup + best prev rate per distinct pool
# --------------------------------------------------------------------------- #
def test_pool_rates_dedupe_and_take_best_rate():
    prev = {"A": (10, 20, 0.5), "B": (4, 20, 0.2)}
    pools = {"A": pool_with_hits(5), "B": pool_with_hits(5), "C": pool_with_hits(8)}
    rates = dict(dti.e130_pool_rates(prev, pools))
    # A and B share one pool → one entry with the max rate 0.5
    assert rates[frozenset(pool_with_hits(5))] == 0.5
    # C has no prev record → None (baseline is applied later, by w_top only)
    assert rates[frozenset(pool_with_hits(8))] is None
    assert len(rates) == 2


def test_pool_rates_ignore_non_size20():
    prev = {"BIG": (10, 40, 0.25)}
    pools = {"BIG": set(range(1, 41))}
    assert dti.e130_pool_rates(prev, pools) == []


# --------------------------------------------------------------------------- #
# e130_select — the three filter kinds
# --------------------------------------------------------------------------- #
def test_select_topm_all_is_full_intersection_of_top_pools():
    pr = [
        (frozenset(pool_with_hits(10)), 0.50),
        (frozenset(pool_with_hits(8)), 0.40),
        (frozenset(pool_with_hits(2)), 0.10),
    ]
    sel = dti.e130_select("topm_all", 2, pr)
    assert set(sel) == pool_with_hits(10) & pool_with_hits(8)
    # not enough rated pools → empty (no silent shrink)
    assert dti.e130_select("topm_all", 4, pr) == []


def test_select_top8_ge_applies_vote_threshold():
    pr = [
        (frozenset({1, 2, 3} | set(range(60, 77))), 0.5),
        (frozenset({1, 2, 4} | set(range(40, 57))), 0.4),
        (frozenset({1, 5, 6} | set(range(23, 40))), 0.3),
    ]
    assert dti.e130_select("top8_ge", 3, pr) == [1]
    assert dti.e130_select("top8_ge", 2, pr) == [1, 2]


def test_select_w_top_weights_and_baseline_fallback():
    pr = [
        (frozenset({1, 2} | set(range(63, 81))), 0.5),
        (frozenset({2, 3} | set(range(45, 63))), None),  # falls back to 0.25
    ]
    sel = dti.e130_select("w_top", 3, pr)
    # 2 carries 0.75, 1 carries 0.5, 3 carries 0.25 → order 2, 1, then 63.. ties
    assert sel[0] == 2
    assert sel[1] == 1
    assert len(sel) == 3


def test_select_empty_safe():
    assert dti.e130_select("topm_all", 5, []) == []
    assert dti.e130_select("top8_ge", 6, []) == []
    assert dti.e130_select("w_top", 5, []) == []


# --------------------------------------------------------------------------- #
# walk-forward backtest
# --------------------------------------------------------------------------- #
def test_backtest_e130_reports_per_filter_stats():
    per_day, dates, draws = make_panel(
        {"A": [11, 10, 9, 11, 10, 9], "B": [5, 6, 5, 6, 5, 6], "C": [3, 2, 3, 2, 3, 2]}
    )
    stats = dti.backtest_e130(per_day, dates, draws)
    assert set(stats) == {name for name, _k, _p, _lbl in dti.E130_FILTERS}
    for st in stats.values():
        if st is None:
            continue
        assert st["days"] >= 1
        # 命中数量: raw hit / selected counts, consistent with pooled_rate
        assert 0 <= st["n_hits"] <= st["n_sel"]
        assert st["pooled_rate"] == round(st["n_hits"] / st["n_sel"], 4)
        # 命中频率: share of replay days with ≥1 hit
        assert 0 <= st["hit_days"] <= st["days"]
        assert st["hit_day_rate"] == round(st["hit_days"] / st["days"], 4)
        assert 0.0 <= st["pooled_rate"] <= 1.0
        assert st["ci_lo"] <= st["pooled_rate"] <= st["ci_hi"]


def test_backtest_e130_empty_panel_safe():
    stats = dti.backtest_e130({}, [], {})
    assert all(v is None for v in stats.values())


# --------------------------------------------------------------------------- #
# block integration + render
# --------------------------------------------------------------------------- #
def test_block_contains_e130_tracking_with_today_numbers():
    per_day, dates, draws = make_panel(
        {"A": [11, 10, 9, 11, 10, 9], "B": [5, 6, 5, 6, 5, 6], "C": [3, 2, 3, 2, 3, 2]}
    )
    today = {
        "A": pool_with_hits(5),
        "B": pool_with_hits(6),
        "C": pool_with_hits(9),
    }
    block = dti.build_top_intersection(per_day, dates, today, top_k=2, draws=draws)
    e130 = block["e130_tracking"]
    assert e130["n_grid"] == 34
    rows = {r["name"]: r for r in e130["filters"]}
    assert set(rows) == {name for name, _k, _p, _lbl in dti.E130_FILTERS}
    # w_top5 always yields exactly 5 numbers when pools exist
    assert len(rows["w_top5"]["today_numbers"]) == 5
    # topm_all with 3 distinct rated pools: today intersection of all three
    expect = pool_with_hits(5) & pool_with_hits(6) & pool_with_hits(9)
    assert set(rows["topm_all4"]["today_numbers"]) in (set(), expect)


def test_render_md_includes_e130_section():
    per_day, dates, draws = make_panel(
        {"A": [11, 10, 9, 11, 10, 9], "B": [5, 6, 5, 6, 5, 6], "C": [3, 2, 3, 2, 3, 2]}
    )
    today = {"A": pool_with_hits(5), "B": pool_with_hits(6), "C": pool_with_hits(9)}
    block = dti.build_top_intersection(per_day, dates, today, top_k=2, draws=draws)
    md = dti.render_md(block)
    assert "高命中号码跟踪" in md
    assert "E130" in md
    assert "25%" in md  # honesty line present
    # 命中数量 + 命中频率 columns replace the old 日均命中率 column
    assert "命中数量" in md
    assert "命中频率" in md
    assert "日均命中率" not in md
    # the usage line points at the computed table instead of quoting old rates
    usage = next(
        line for line in md.splitlines() if line.startswith("- 用法: 想要一张极小票")
    )
    assert "以上表实算为准" in usage
    for stale in ("30-34%", "27%±", "稳定"):
        assert stale not in usage


def test_render_md_e130_absent_block_safe():
    md = dti.render_md({"yesterday": None})
    assert "高命中号码跟踪" in md  # section header always present
    assert "无可跟踪" in md
