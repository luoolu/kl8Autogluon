"""E125 — tests for YESTERDAY_HITS trend digest & the descriptive 1-5 ⭐ label.

User 2026-07-11 (follow-up): 总结归纳 YESTERDAY_HITS 各个方法的趋势, 使
TODAY_TOP_INTERSECTION 具有更强的推荐力度 — 每个候选方法给出趋势画像
(近7/30期命中率, 📈/📉/→, 历史45+/50+ 频率) 并汇成 1-5⭐ 推荐强度。

Honesty: strength is a DESCRIPTIVE signal count, not a probability edge —
per-number forward probability stays 25% (E106/E108/E122).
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
    return per_day, dates


# --------------------------------------------------------------------------- #
# trend profile
# --------------------------------------------------------------------------- #
def test_method_trend_profile_summarizes_history():
    seq = [(f"d{i}", h) for i, h in enumerate([5, 9, 10, 5, 9])]
    prof = dti.method_trend_profile(seq)
    assert prof["n_days"] == 5
    assert prof["n45"] == 3  # 9, 10, 9
    assert prof["n50"] == 1  # 10
    assert prof["base_rate"] == round(3 / 5, 4)
    assert prof["draws_since_last"] == 0  # last draw was a 45+
    assert prof["trend"]["arrow"] in ("📈", "📉", "→")


def test_method_trend_profile_empty_safe():
    prof = dti.method_trend_profile([])
    assert prof["n_days"] == 0 and prof["n45"] == 0 and prof["n50"] == 0
    assert prof["trend"]["arrow"] == "→"


def test_method_trend_profile_uses_draw_axis_for_missing_predictions():
    axis = [f"d{i:02d}" for i in range(12)]
    seq = [(axis[0], 10), (axis[-1], 4)]
    prof = dti.method_trend_profile(seq, draw_dates=axis)
    assert prof["trend"]["rate_short"] == 0.2
    assert prof["trend"]["n_short"] == 1
    assert prof["draws_since_last"] == 11


# --------------------------------------------------------------------------- #
# 1-5 ⭐ strength
# --------------------------------------------------------------------------- #
def test_method_strength_stacks_signals():
    # yesterday 45+, rising form, high 45+ base rate, multi-50 radar → 5⭐
    entry = {
        "yesterday_rate": 0.45,
        "n50": 3,
        "profile": {
            "trend": {"arrow": "📈"},
            "base_rate": 0.2,
            "n45": 4,
            "n_days": 20,
        },
    }
    stars, reasons = dti.method_strength(entry)
    assert stars == 5
    assert len(reasons) == 4


def test_method_strength_floor_is_one_star():
    entry = {
        "yesterday_rate": 0.25,
        "n50": None,
        "profile": {"trend": {"arrow": "📉"}, "base_rate": 0.0, "n45": 0},
    }
    stars, reasons = dti.method_strength(entry)
    assert stars == 1
    assert reasons == []


def test_high_hit_excess_p_is_the_exact_one_sided_binomial_tail():
    from math import comb

    # exact null for a fixed 20-number pool: P(>= 9 of 20 hit)
    p0 = sum(comb(20, h) * comb(60, 20 - h) for h in range(9, 21)) / comb(80, 20)
    assert abs(p0 - 0.021024) < 1e-6

    def tail(k: int, n: int) -> float:
        return sum(comb(n, j) * p0**j * (1 - p0) ** (n - j) for j in range(k, n + 1))

    for n45, n_days in ((5, 166), (8, 285), (12, 166), (2, 60)):
        assert abs(dti.high_hit_excess_p(n45, n_days) - tail(n45, n_days)) < 1e-12
    assert dti.high_hit_excess_p(0, 100) == 1.0
    assert dti.high_hit_excess_p(3, 0) == 1.0  # no history -> no evidence


def test_method_strength_needs_a_significant_45_plus_excess():
    # A rate merely above the exact 2.10% tail is not evidence: the audited
    # 5/166 (3.0%) and 8/285 (2.8%) have one-sided binomial p of 0.27 and 0.25.
    for n45, n_days in ((5, 166), (8, 285), (3, 100)):
        entry = {"profile": {"base_rate": n45 / n_days, "n45": n45, "n_days": n_days}}
        assert dti.high_hit_excess_p(n45, n_days) > 0.2
        assert dti.method_strength(entry) == (1, [])
    # 12/166 (7.2%) has p = 0.0002: the star is awarded and shows its p-value
    entry = {"profile": {"base_rate": 12 / 166, "n45": 12, "n_days": 166}}
    stars, reasons = dti.method_strength(entry)
    assert stars == 2
    assert "45+" in reasons[0] and "p=0.000" in reasons[0] and "未校正" in reasons[0]


def test_method_strength_does_not_reward_rate_below_exact_45_percent_tail():
    entry = {"profile": {"base_rate": 0.02, "n45": 2, "n_days": 100}}
    assert dti.method_strength(entry) == (1, [])


def test_method_strength_needs_history_length_for_the_45_plus_star():
    # without n_days the binomial test cannot be run, so no star is given
    entry = {"profile": {"base_rate": 0.5, "n45": 10}}
    assert dti.method_strength(entry) == (1, [])


def test_method_strength_capped_at_max():
    entry = {
        "yesterday_rate": 0.60,
        "n50": 9,
        "profile": {
            "trend": {"arrow": "📈"},
            "base_rate": 0.5,
            "n45": 10,
            "n_days": 20,
        },
    }
    stars, _ = dti.method_strength(entry)
    assert stars == dti.STRENGTH_MAX


# --------------------------------------------------------------------------- #
# integration into block + render
# --------------------------------------------------------------------------- #
def test_block_entries_carry_profile_and_strength():
    per_day, dates = make_panel({"A": [10, 9, 10], "B": [5, 5, 9]})
    today = {"A": set(range(1, 21)), "B": set(range(11, 31))}
    block = dti.build_top_intersection(per_day, dates, today, top_k=2)
    for e in block["methods"]:
        assert 1 <= e["strength"] <= dti.STRENGTH_MAX
        assert "profile" in e and "trend" in e["profile"]
    by_m = {e["method"]: e for e in block["methods"]}
    assert by_m["A"]["strength"] > by_m["B"]["strength"]


def test_render_md_shows_trend_summary_section():
    per_day, dates = make_panel({"A": [10, 9, 10], "B": [5, 5, 9]})
    today = {"A": set(range(1, 21)), "B": set(range(11, 31))}
    block = dti.build_top_intersection(per_day, dates, today, top_k=2)
    md = dti.render_md(block)
    assert "趋势总结" in md
    assert "E125" in md
    assert "⭐" in md
    assert "25%" in md  # honesty note stays
    assert "描述标签" in md and "推荐强度" not in md
    assert "优先参考高⭐池" not in md  # stars are a description, not advice


def test_render_md_shows_missing_recent_observations_without_zero_rate():
    per_day, dates = make_panel({"A": [9]})
    today = {"A": set(range(1, 21))}
    block = dti.build_top_intersection(per_day, dates, today)
    block["methods"][0]["profile"]["trend"]["rate_short"] = None
    assert "缺报" in dti.render_md(block)


def test_missing_latest_draw_snapshot_is_not_replaced_by_old_champion():
    per_day = {"d01": {"A": (pool_with_hits(10), 10, 20)}}
    block = dti.build_top_intersection(
        per_day,
        ["d01"],
        {"A": set(range(1, 21))},
        draw_dates=[f"d{i:02d}" for i in range(1, 11)],
    )
    assert block["yesterday"] == "d10"
    assert block["best_method"] is None
    assert block["methods"] == []


def test_render_md_trend_summary_empty_safe():
    block = dti.build_top_intersection({}, [], {}, top_k=2)
    md = dti.render_md(block)
    assert "趋势总结" in md and isinstance(md, str)
