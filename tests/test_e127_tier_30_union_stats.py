"""E127 — tests for the 30+ co-high tier + per-tier 交集/并集 lists + hit-trend stats.

User 2026-07-13: TODAY_TOP_INTERSECTION 增加30+档; 每档给出交集号码和并集号码的
list[,], 跟在每档内容后面; 并增加每档交集号码的最近命中数量和趋势统计。

Honesty: per-number forward probability stays 25% (i.i.d.); the tier lists and
recent-hit trend are DESCRIPTIVE coverage summaries, not a probability edge.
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


def make_draws(dates: list[str], drawn: set[int]) -> dict:
    return {d: frozenset(drawn) for d in dates}


# --------------------------------------------------------------------------- #
# 30+ tier exists (≥6/20) and is ordered after 35+
# --------------------------------------------------------------------------- #
def test_cohigh_tiers_include_30_plus():
    assert (6, 30) in dti.COHIGH_TIERS
    per_day, dates = make_panel({"A": [10, 10], "B": [9, 9]})
    today = {"A": set(range(1, 21)), "B": set(range(11, 31))}
    tiers = dti.build_cohigh_tiers(per_day, dates, today)
    assert [t["min_hits"] for t in tiers] == [10, 9, 8, 7, 6]
    assert [t["min_rate_pct"] for t in tiers] == [50, 45, 40, 35, 30]


def test_tier_30_counts_6_hit_methods():
    per_day, dates = make_panel({"F": [6, 6, 6], "G": [7, 7, 7]})
    today = {"F": set(range(1, 21)), "G": set(range(11, 31))}
    g30 = dti.build_cohigh_multi_groups(per_day, dates, today, hi=6)
    g35 = dti.build_cohigh_multi_groups(per_day, dates, today, hi=7)
    assert g30 and set(g30[0]["methods"]) == {"F", "G"}
    assert g35 == []  # F only reaches 6/20


# --------------------------------------------------------------------------- #
# per-tier 交集/并集 lists
# --------------------------------------------------------------------------- #
def test_tier_carries_inter_and_union_lists():
    per_day, dates = make_panel({"A": [10, 10], "B": [9, 9]})
    today = {"A": set(range(1, 21)), "B": set(range(11, 31))}
    tiers = dti.build_cohigh_tiers(per_day, dates, today)
    by_hi = {t["min_hits"]: t for t in tiers}
    t9 = by_hi[9]
    assert t9["tier_inter"] == sorted(set(range(11, 21)))
    assert t9["tier_union"] == sorted(set(range(11, 21)))
    t10 = by_hi[10]  # empty tier → empty lists
    assert t10["tier_inter"] == [] and t10["tier_union"] == []


def test_tier_inter_is_common_union_is_any():
    # two disjoint-intersection groups in the same tier:
    # group1 = {A,B} inter {11..20}; group2 = {C,D} inter {41..50}
    per_day, dates = make_panel(
        {
            "A": [10, 10, 2, 2],
            "B": [9, 9, 2, 2],
            "C": [2, 2, 10, 10],
            "D": [2, 2, 9, 9],
        }
    )
    today = {
        "A": set(range(1, 21)),
        "B": set(range(11, 31)),
        "C": set(range(31, 51)),
        "D": set(range(41, 61)),
    }
    tiers = dti.build_cohigh_tiers(per_day, dates, today)
    t9 = {t["min_hits"]: t for t in tiers}[9]
    assert len(t9["groups"]) == 2
    assert t9["tier_inter"] == []  # no number shared by BOTH groups
    assert t9["tier_union"] == sorted(set(range(11, 21)) | set(range(41, 51)))


# --------------------------------------------------------------------------- #
# per-tier recent hit count & trend stats of the 交集号码 (tier_union based)
# --------------------------------------------------------------------------- #
def test_tier_hit_stats_present_and_honest():
    per_day, dates = make_panel({"A": [10] * 10, "B": [9] * 10})
    today = {"A": set(range(1, 21)), "B": set(range(11, 31))}
    draws = make_draws(dates, set(range(11, 31)))  # 11..20 always drawn
    tiers = dti.build_cohigh_tiers(per_day, dates, today, draws=draws)
    t9 = {t["min_hits"]: t for t in tiers}[9]
    st = t9["hit_stats"]
    assert st["n_numbers"] == 10
    assert st["last_hits"] == 10  # all 10 union numbers drawn yesterday
    assert st["last_rate"] == 1.0
    assert st["rate7"] == 1.0
    assert st["rate30"] == 1.0
    assert st["arrow"] in ("📈", "📉", "→")


def test_tier_hit_stats_empty_tier_is_none():
    per_day, dates = make_panel({"A": [10, 10], "B": [9, 9]})
    today = {"A": set(range(1, 21)), "B": set(range(11, 31))}
    draws = make_draws(dates, set(range(1, 21)))
    tiers = dti.build_cohigh_tiers(per_day, dates, today, draws=draws)
    t10 = {t["min_hits"]: t for t in tiers}[10]
    assert t10["hit_stats"] is None


def test_tier_hit_stats_without_draws_is_none():
    per_day, dates = make_panel({"A": [10, 10], "B": [9, 9]})
    today = {"A": set(range(1, 21)), "B": set(range(11, 31))}
    tiers = dti.build_cohigh_tiers(per_day, dates, today)
    t9 = {t["min_hits"]: t for t in tiers}[9]
    assert t9["hit_stats"] is None


# --------------------------------------------------------------------------- #
# block + render integration
# --------------------------------------------------------------------------- #
def test_block_and_render_show_30_tier_and_lists():
    per_day, dates = make_panel({"A": [10, 10, 2], "B": [9, 9, 2]})
    today = {"A": set(range(1, 21)), "B": set(range(11, 31))}
    draws = make_draws(dates, set(range(1, 21)))
    block = dti.build_top_intersection(per_day, dates, today, top_k=2, draws=draws)
    tiers = block["cohigh_tiers"]
    assert [t["min_hits"] for t in tiers] == [10, 9, 8, 7, 6]
    md = dti.render_md(block)
    assert "30%+ 档" in md and "≥6/20" in md
    assert "交集号码 [" in md and "并集号码 [" in md
    # list[,] format: comma-joined inside brackets
    t9 = {t["min_hits"]: t for t in tiers}[9]
    if t9["tier_union"]:
        joined = ",".join(f"{n:02d}" for n in t9["tier_union"])
        assert f"[{joined}]" in md
    assert "最近命中" in md
    assert "25%" in md  # honesty note stays


def test_render_md_empty_tiers_safe_with_stats():
    per_day, dates = make_panel({"A": [4, 4, 4]})
    block = dti.build_top_intersection(per_day, dates, {}, top_k=2)
    md = dti.render_md(block)
    assert isinstance(md, str) and "总是一起高命中" in md
