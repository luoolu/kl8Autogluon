"""E124 — tests for tiered multi-method co-high groups (35+/40+/45+/50+).

User 2026-07-11 (follow-up to E123): TODAY_TOP_INTERSECTION 增加同一天
40+ 命中率方法的交集; 之前 45+ 的统计增加**多个方法**的交集 (不一定双双);
再追加 35+ — 即 35+/40+/45+/50+ 四档分块。

Honesty: per-number forward probability stays 25% (i.i.d.); the group
intersection is coverage overlap, not a probability edge (E122 null).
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
# multi-method group growth (not necessarily pairwise)
# --------------------------------------------------------------------------- #
def test_multi_group_grows_beyond_pair():
    # A, B, C all ≥9/20 together on 3 days (distinct pools via distinct hits)
    per_day, dates = make_panel(
        {
            "A": [10, 10, 2, 10],
            "B": [9, 9, 2, 9],
            "C": [11, 11, 2, 11],
            "Z": [2, 2, 2, 2],
        }
    )
    today = {
        "A": set(range(1, 21)),
        "B": set(range(5, 25)),
        "C": set(range(10, 30)),
        "Z": set(range(61, 81)),
    }
    groups = dti.build_cohigh_multi_groups(per_day, dates, today, hi=9)
    assert len(groups) == 1
    g = groups[0]
    assert set(g["methods"]) == {"A", "B", "C"}
    assert g["size"] == 3
    assert g["n_cohigh"] == 3
    assert g["inter"] == sorted(set(range(10, 21)))
    assert g["inter_size"] == len(g["inter"])
    assert 0 < g["cohigh_ratio"] <= 1


def test_multi_group_stays_pair_when_third_would_empty_intersection():
    # C co-highs with A & B but its today pool is disjoint from A∩B
    per_day, dates = make_panel({"A": [10, 10, 10], "B": [9, 9, 9], "C": [11, 11, 11]})
    today = {
        "A": set(range(1, 21)),
        "B": set(range(11, 31)),
        "C": set(range(41, 61)),
    }
    groups = dti.build_cohigh_multi_groups(per_day, dates, today, hi=9)
    assert groups
    assert set(groups[0]["methods"]) == {"A", "B"}
    assert groups[0]["inter"] == sorted(set(range(11, 21)))


def test_multi_group_requires_two_distinct_pools_per_day():
    # identical hits → identical pools → one signal, never a co-high day
    per_day, dates = make_panel({"A": [10, 10], "B": [10, 10]})
    today = {"A": set(range(1, 21)), "B": set(range(1, 21))}
    assert dti.build_cohigh_multi_groups(per_day, dates, today, hi=9) == []


def test_multi_group_growth_keeps_min_cohigh():
    # D is high on only 1 of the 3 A/B co-high days → adding D would drop
    # the group below min_cohigh=2, so it must stay out
    per_day, dates = make_panel({"A": [10, 10, 10], "B": [9, 9, 9], "D": [11, 2, 2]})
    today = {
        "A": set(range(1, 21)),
        "B": set(range(5, 25)),
        "D": set(range(10, 30)),
    }
    groups = dti.build_cohigh_multi_groups(per_day, dates, today, hi=9, min_cohigh=2)
    assert groups
    assert set(groups[0]["methods"]) == {"A", "B"}


# --------------------------------------------------------------------------- #
# tier thresholds: 35+ (≥7), 40+ (≥8), 45+ (≥9), 50+ (≥10)
# --------------------------------------------------------------------------- #
def test_tier_40_counts_8_hit_methods_but_45_does_not():
    per_day, dates = make_panel({"D": [8, 8, 8], "E": [7, 7, 7]})
    today = {"D": set(range(1, 21)), "E": set(range(11, 31))}
    g40 = dti.build_cohigh_multi_groups(per_day, dates, today, hi=8)
    g45 = dti.build_cohigh_multi_groups(per_day, dates, today, hi=9)
    assert g40 == []  # E only reaches 7/20 → no 40+ co-high pair
    assert g45 == []
    g35 = dti.build_cohigh_multi_groups(per_day, dates, today, hi=7)
    assert g35 and set(g35[0]["methods"]) == {"D", "E"}


def test_build_cohigh_tiers_orders_50_to_30():
    per_day, dates = make_panel({"A": [10, 10], "B": [9, 9]})
    today = {"A": set(range(1, 21)), "B": set(range(11, 31))}
    tiers = dti.build_cohigh_tiers(per_day, dates, today)
    assert [t["min_hits"] for t in tiers] == [10, 9, 8, 7, 6]
    assert [t["min_rate_pct"] for t in tiers] == [50, 45, 40, 35, 30]
    by_hi = {t["min_hits"]: t["groups"] for t in tiers}
    assert by_hi[10] == []  # B never reaches 10/20
    for hi in (9, 8, 7, 6):  # A(10) & B(9) clear 45/40/35/30 together
        assert by_hi[hi] and set(by_hi[hi][0]["methods"]) == {"A", "B"}


# --------------------------------------------------------------------------- #
# integration into the TODAY_TOP_INTERSECTION block + render
# --------------------------------------------------------------------------- #
def test_block_carries_cohigh_tiers():
    per_day, dates = make_panel({"A": [10, 10, 2], "B": [9, 9, 2]})
    today = {"A": set(range(1, 21)), "B": set(range(11, 31))}
    block = dti.build_top_intersection(per_day, dates, today, top_k=2)
    tiers = block["cohigh_tiers"]
    assert [t["min_hits"] for t in tiers] == [10, 9, 8, 7, 6]
    assert any(t["groups"] for t in tiers)


def test_render_md_shows_all_four_tier_blocks():
    per_day, dates = make_panel({"A": [10, 10, 2], "B": [9, 9, 2]})
    today = {"A": set(range(1, 21)), "B": set(range(11, 31))}
    block = dti.build_top_intersection(per_day, dates, today, top_k=2)
    md = dti.render_md(block)
    assert "总是一起高命中" in md
    for pct, hi in ((50, 10), (45, 9), (40, 8), (35, 7)):
        assert f"{pct}%+ 档" in md
        assert f"≥{hi}/20" in md
    assert "25%" in md  # honesty note stays


def test_render_md_tiers_empty_safe():
    per_day, dates = make_panel({"A": [4, 4, 4]})
    block = dti.build_top_intersection(per_day, dates, {}, top_k=2)
    assert all(t["groups"] == [] for t in block["cohigh_tiers"])
    md = dti.render_md(block)
    assert isinstance(md, str) and "总是一起高命中" in md
