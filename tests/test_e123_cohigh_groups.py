"""E123 — tests for persistent co-high method groups & their intersection.

User 2026-07-11: YESTERDAY_HITS 里前几位高命中方法往往一起出现 — 把"总是一起
高命中"的方法组 (历史共高次数最多的组合) 的**今日池交集**整合推荐到
TODAY_TOP_INTERSECTION 和 MULTI_50_TRACKER, 便于用户每天选择。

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
# co-high pair mining over history
# --------------------------------------------------------------------------- #
def test_cohigh_pair_counts_require_both_high_same_day():
    # A & B co-high on 2 days; A & C never co-high (C is always cold)
    per_day, dates = make_panel(
        {"A": [10, 9, 2, 10], "B": [9, 10, 2, 9], "C": [2, 2, 2, 2]}
    )
    counts = dti.cohigh_pair_counts(per_day, dates)
    assert counts[("A", "B")]["n_cohigh"] == 3
    assert ("A", "C") not in counts
    assert ("B", "C") not in counts


def test_cohigh_pair_counts_skip_identical_pools():
    # same hits → identical pools (pool_with_hits) → not two confirmations
    per_day, dates = make_panel({"A": [10, 10], "B": [10, 10]})
    counts = dti.cohigh_pair_counts(per_day, dates)
    assert counts == {}


def test_build_cohigh_groups_ranked_by_count_and_need_today():
    # (A,B) co-high 3×; (A,D) co-high 1× (below min_cohigh=2)
    per_day, dates = make_panel(
        {
            "A": [10, 9, 10, 2, 9],
            "B": [9, 10, 12, 2, 2],
            "D": [2, 2, 2, 2, 10],
        }
    )
    today = {
        "A": set(range(1, 21)),
        "B": set(range(11, 31)),
        "D": set(range(1, 21)),
    }
    groups = dti.build_cohigh_groups(per_day, dates, today, min_cohigh=2)
    assert len(groups) == 1
    g = groups[0]
    assert {g["m1"], g["m2"]} == {"A", "B"}
    assert g["n_cohigh"] == 3
    assert g["inter"] == sorted(set(range(11, 21)))
    assert 0 < g["cohigh_ratio"] <= 1


def test_build_cohigh_groups_skips_pairs_without_today_pool():
    per_day, dates = make_panel({"A": [10, 10, 9], "B": [9, 9, 10]})
    # B has no today pool → no usable group
    today = {"A": set(range(1, 21))}
    assert dti.build_cohigh_groups(per_day, dates, today, min_cohigh=2) == []


def test_build_cohigh_groups_skips_empty_today_intersection():
    per_day, dates = make_panel({"A": [10, 10, 9], "B": [9, 9, 10]})
    today = {"A": set(range(1, 21)), "B": set(range(41, 61))}
    assert dti.build_cohigh_groups(per_day, dates, today, min_cohigh=2) == []


# --------------------------------------------------------------------------- #
# integration into the TODAY_TOP_INTERSECTION block + render
# --------------------------------------------------------------------------- #
def test_block_carries_cohigh_groups():
    per_day, dates = make_panel(
        {"A": [10, 9, 10, 2], "B": [9, 10, 12, 2], "C": [2, 2, 2, 11]}
    )
    today = {
        "A": set(range(1, 21)),
        "B": set(range(11, 31)),
        "C": set(range(1, 21)),
    }
    block = dti.build_top_intersection(per_day, dates, today, top_k=2)
    groups = block["cohigh_groups"]
    assert groups and {groups[0]["m1"], groups[0]["m2"]} == {"A", "B"}


def test_render_md_shows_cohigh_group_section():
    per_day, dates = make_panel(
        {"A": [10, 9, 10, 2], "B": [9, 10, 12, 2], "C": [2, 2, 2, 11]}
    )
    today = {
        "A": set(range(1, 21)),
        "B": set(range(11, 31)),
        "C": set(range(1, 21)),
    }
    block = dti.build_top_intersection(per_day, dates, today, top_k=2)
    md = dti.render_md(block)
    assert "总是一起高命中" in md
    assert "E123" in md
    assert "25%" in md  # honesty note stays


def test_render_md_cohigh_groups_empty_safe():
    per_day, dates = make_panel({"A": [4, 4, 4]})
    block = dti.build_top_intersection(per_day, dates, {}, top_k=2)
    assert block["cohigh_groups"] == []
    md = dti.render_md(block)
    assert isinstance(md, str) and len(md) > 0
