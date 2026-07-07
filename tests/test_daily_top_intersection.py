"""E119 — tests for the daily top-method intersection recommender.

User 2026-07-07 (task 3): when making the day's recommendation, surface the
methods with the best recent high-hit record (yesterday's top hitters + the
short-cycle multi-50+ methods) and recommend the INTERSECTION numbers of their
*today* pools — the "ideal high-density numbers" the user asked for.

Honesty: per-number forward probability stays 25% (i.i.d.); the intersection is
coverage overlap between independently-built pools, not a probability edge.
"""

from __future__ import annotations

import json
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
def test_yesterday_top_methods_selected_by_rate():
    per_day, dates = make_panel(
        {"HOT": [4, 4, 11], "MID": [4, 4, 7], "COLD": [4, 4, 2]}
    )
    today = {
        "HOT": pool_with_hits(5),
        "MID": pool_with_hits(6),
        "COLD": pool_with_hits(7),
    }
    block = dti.build_top_intersection(per_day, dates, today, top_k=2)
    sources = {e["method"]: e for e in block["methods"]}
    assert "HOT" in sources and "MID" in sources
    assert "COLD" not in sources
    # ranked by yesterday's rate descending
    assert block["methods"][0]["method"] == "HOT"


def test_methods_without_today_pool_are_skipped():
    per_day, dates = make_panel({"HOT": [11, 11, 11], "NOPOOL": [10, 10, 10]})
    today = {"HOT": pool_with_hits(5)}
    block = dti.build_top_intersection(per_day, dates, today, top_k=5)
    methods = [e["method"] for e in block["methods"]]
    assert "HOT" in methods
    assert "NOPOOL" not in methods


def test_identical_today_pools_deduped():
    per_day, dates = make_panel({"A": [4, 4, 11], "B": [4, 4, 11]})
    same = pool_with_hits(6)
    today = {"A": same, "B": same}
    block = dti.build_top_intersection(per_day, dates, today, top_k=5)
    assert [e["method"] for e in block["methods"]] == ["A"]
    assert block["methods"][0]["equivalent_methods"] == ["B"]
    # a deduped pool contributes exactly ONE vote per number
    votes = {v["number"]: v["votes"] for v in block["votes"]}
    assert all(c == 1 for c in votes.values())


def test_multi50_radar_methods_join_candidates():
    # RADAR is mediocre yesterday but has 2×50+ in the recent window
    per_day, dates = make_panel(
        {
            "TOP1": [4] * 10 + [11],
            "TOP2": [4] * 10 + [9],
            "RADAR": [10, 10] + [4] * 8 + [3],
        }
    )
    today = {
        "TOP1": pool_with_hits(5),
        "TOP2": pool_with_hits(6),
        "RADAR": pool_with_hits(7),
    }
    block = dti.build_top_intersection(per_day, dates, today, top_k=2)
    entries = {e["method"]: e for e in block["methods"]}
    assert "RADAR" in entries
    assert "多次50+" in entries["RADAR"]["source"]


def test_intersection_votes_and_core_numbers():
    # pools engineered to overlap on numbers 1..5
    p1 = set(range(1, 21))  # 1..20
    p2 = set(range(1, 6)) | set(range(30, 45))  # 1..5, 30..44
    p3 = set(range(1, 6)) | set(range(50, 65))  # 1..5, 50..64
    per_day, dates = make_panel({"M1": [4, 11], "M2": [4, 10], "M3": [4, 9]})
    today = {"M1": p1, "M2": p2, "M3": p3}
    block = dti.build_top_intersection(per_day, dates, today, top_k=3)
    votes = {v["number"]: v["votes"] for v in block["votes"]}
    for n in range(1, 6):
        assert votes[n] == 3
    core = [c["number"] for c in block["core_numbers"]]
    assert core[:5] == [1, 2, 3, 4, 5]
    assert all(c["votes"] >= 2 for c in block["core_numbers"])


def test_best_method_headline_present():
    per_day, dates = make_panel({"HOT": [4, 4, 11], "MID": [4, 4, 7]})
    today = {"HOT": pool_with_hits(5), "MID": pool_with_hits(6)}
    block = dti.build_top_intersection(per_day, dates, today, top_k=2)
    assert block["best_method"]["method"] == "HOT"
    assert block["best_method"]["yesterday_hits"] == 11
    assert block["yesterday"] == dates[-1]


def test_render_md_contains_headline_core_and_honesty():
    per_day, dates = make_panel({"HOT": [4, 4, 11], "MID": [4, 4, 9]})
    today = {"HOT": pool_with_hits(5), "MID": pool_with_hits(6)}
    block = dti.build_top_intersection(per_day, dates, today, top_k=2)
    md = dti.render_md(block)
    assert "当日最高命中方法" in md
    assert "交集号码" in md
    assert "25%" in md  # honesty: per-number forward probability unchanged
    assert md == dti.render_md(block)  # deterministic


def test_render_md_empty_safe():
    per_day, dates = make_panel({"A": [4, 4, 4]})
    block = dti.build_top_intersection(per_day, dates, {}, top_k=3)
    md = dti.render_md(block)
    assert isinstance(md, str) and len(md) > 0


def test_write_outputs(tmp_path):
    per_day, dates = make_panel({"HOT": [4, 4, 11], "MID": [4, 4, 9]})
    today = {"HOT": pool_with_hits(5), "MID": pool_with_hits(6)}
    block = dti.build_top_intersection(per_day, dates, today, top_k=2)
    date = "2026-07-07"
    out = dti.write_outputs(block, date, tmp_path)
    assert (tmp_path / date / "TODAY_TOP_INTERSECTION.md").exists()
    assert (tmp_path / date / "today_top_intersection.json").exists()
    loaded = json.loads((tmp_path / date / "today_top_intersection.json").read_text())
    assert loaded["date"] == date
    assert "votes" in loaded and "core_numbers" in loaded
    assert out.endswith("TODAY_TOP_INTERSECTION.md")
