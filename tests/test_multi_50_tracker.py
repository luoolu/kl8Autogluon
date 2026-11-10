"""E114 — tests for the standalone multiple-50+ method tracker.

User 2026-06-15: in a SEPARATE file, across ALL methods, track & recommend the
methods that hit **50%+ (≥10/20) multiple times**, showing recent hit counts over
1-week / 2-week / 3-week / 1-month windows and the next-period 50%+ probability,
ranked highest-first.

Honesty: the i.i.d. next-draw P(≥10/20) is a constant 0.47% for every size-20
pool, so "highest probability first" is implemented as highest *empirical* 50+
frequency first, with the constant forward base rate shown alongside.
"""

from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "Tools"))

import multi_50_tracker as m50  # noqa: E402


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
def test_windows_cover_week_2week_3week_month():
    labels = [w[0] for w in m50.WINDOWS_50]
    spans = [w[1] for w in m50.WINDOWS_50]
    assert labels == ["一周内", "两周内", "三周内", "一个月内"]
    assert spans == [7, 14, 21, 30]


def test_only_multiple_50_methods_tracked():
    # A: two 50+, B: one 50+ (excluded), C: zero
    per_day, dates = make_panel(
        {"A": [10, 2, 10, 2], "B": [10, 2, 2, 2], "C": [3, 3, 3, 3]}
    )
    block = m50.build_multi_50_tracking(per_day, dates, min_50=2)
    methods = [e["method"] for e in block["methods"]]
    assert "A" in methods
    assert "B" not in methods  # only one 50+
    assert "C" not in methods


def test_ranked_by_empirical_50_frequency_desc():
    # HIGH: 3×50+ in 6 days (50%); LOW: 2×50+ in 20 days (10%)
    high = [10, 10, 10, 2, 2, 2]
    low = [2] * 18 + [10, 10]
    per_day, dates = make_panel({"HIGH": high, "LOW": low})
    block = m50.build_multi_50_tracking(per_day, dates, min_50=2)
    methods = [e["method"] for e in block["methods"]]
    assert methods[0] == "HIGH"  # higher empirical 50+ frequency ranks first
    assert block["methods"][0]["base_rate_50"] >= block["methods"][1]["base_rate_50"]


def test_windowed_50_counts_present_and_trailing():
    hits = [2] * 30
    hits[-1] = 10  # week
    hits[-10] = 10  # 2-week
    hits[-18] = 10  # 3-week
    hits[-26] = 10  # month
    per_day, dates = make_panel({"A": hits})
    block = m50.build_multi_50_tracking(per_day, dates, min_50=2)
    e = block["methods"][0]
    assert e["windows"]["一周内"]["n50"] == 1
    assert e["windows"]["两周内"]["n50"] == 2
    assert e["windows"]["三周内"]["n50"] == 3
    assert e["windows"]["一个月内"]["n50"] == 4


def test_next_period_prob_is_constant_iid():
    per_day, dates = make_panel({"A": [10, 10, 2, 2], "B": [10, 10, 10, 10]})
    block = m50.build_multi_50_tracking(per_day, dates, min_50=2)
    assert abs(block["next_period_50_prob"] - 0.004743) < 1e-4
    # every tracked method carries the SAME forward probability
    probs = {e["next_period_50_prob"] for e in block["methods"]}
    assert probs == {block["next_period_50_prob"]}


def test_today_pool_attached_when_available():
    per_day, dates = make_panel({"A": [10, 10, 2]})
    today = {"A": pool_with_hits(7)}
    block = m50.build_multi_50_tracking(per_day, dates, today_pools=today, min_50=2)
    e = block["methods"][0]
    assert e["has_today"] is True
    assert len(e["pool"]) == 20


def test_render_md_headers_and_honesty():
    per_day, dates = make_panel({"A": [10, 10, 2, 2], "B": [10, 2, 10, 2]})
    block = m50.build_multi_50_tracking(per_day, dates, min_50=2)
    md = m50.render_md(block)
    assert "50+" in md
    assert "三周内" in md
    assert "0.47%" in md or "0.5%" in md  # constant i.i.d. forward prob shown
    # deterministic
    assert m50.render_md(block) == md


def test_recommended_shows_draws_since_last_50():
    # A clears 50+ at idx 0 and 1, then 2 non-hits -> draws_since_last == 2
    per_day, dates = make_panel({"A": [10, 10, 2, 2]})
    today = {"A": pool_with_hits(7)}
    block = m50.build_multi_50_tracking(per_day, dates, today_pools=today, min_50=2)
    assert block["recommended"][0]["draws_since_last"] == 2
    md = m50.render_md(block)
    # the recommendation title line must surface the gap-since-last-50+
    assert "距上次50+" in md
    assert "2期前" in md


def test_watch_list_is_not_gated_by_cycle_status():
    """Waiting times are memoryless: "周期到位" is a label, not a filter. Methods
    that just hit 50+ or are "too early" stay on the watch list (same ordering
    key as before), each with the same 0.47% next-draw probability."""
    per_day, dates = make_panel(
        {
            "JUST_HIT": [10, 10],  # highest frequency, last draw just cleared 50+
            "DUE": [10, 10, 2, 2],  # lower frequency, past its average 50+ gap
            "TOO_EARLY": [10, 2, 2, 2, 2, 10, 2],
        }
    )
    today = {
        "JUST_HIT": pool_with_hits(5),
        "DUE": pool_with_hits(6),
        "TOO_EARLY": pool_with_hits(7),
    }

    block = m50.build_multi_50_tracking(per_day, dates, today_pools=today, min_50=2)

    watch = [e["method"] for e in block["recommended"]]
    assert watch == ["DUE", "TOO_EARLY", "JUST_HIT"]
    assert [e["cycle_status"] for e in block["recommended"]] == [
        "周期到位",
        "未到周期",
        "刚50+冷却",
    ]
    assert {e["next_period_50_prob"] for e in block["recommended"]} == {
        block["next_period_50_prob"]
    }
    # the descriptive cycle-due subset keeps its own definition
    assert [e["method"] for e in block["cycle_due_current_pools"]] == ["DUE"]

    md = m50.render_md(block)
    assert "观察名单 (描述性, 每期概率恒为 0.47%" in md
    assert "**列表第一**: DUE" in md
    for removed in ("今日推荐", "首推", "最可能再次出现", "每期都值得盯", "及时捕捉"):
        assert removed not in md, removed
    watch_section = md.split("## 👀 观察名单", 1)[1].split("## 📡", 1)[0]
    assert "JUST_HIT" in watch_section and "TOO_EARLY" in watch_section


def test_render_md_appends_cycle_due_current_pools_only():
    per_day, dates = make_panel(
        {
            "JUST_HIT": [10, 10],
            "DUE": [10, 10, 2, 2],
            "DUE2": [10, 2, 10, 2, 2],
            "TOO_EARLY": [10, 2, 2, 2, 2, 10, 2],
        }
    )
    today = {
        "JUST_HIT": pool_with_hits(7),
        "DUE": pool_with_hits(7),
        "DUE2": pool_with_hits(8),
        "TOO_EARLY": pool_with_hits(7),
    }
    block = m50.build_multi_50_tracking(per_day, dates, today_pools=today, min_50=2)

    md = m50.render_md(block)

    assert "## 🔎 周期到位方法当期号码池" in md
    assert md.rfind("## 🔎 周期到位方法当期号码池") > md.rfind("不能事前兑现")
    appendix = md.split("## 🔎 周期到位方法当期号码池", 1)[1]
    assert "| 1 | DUE |" in appendix
    assert "| 2 | DUE2 |" in appendix
    assert "`1, 2, 3, 4, 5, 6, 7," in appendix
    assert "JUST_HIT" not in appendix
    assert "TOO_EARLY" not in appendix


def test_recommendations_dedupe_identical_current_pools():
    per_day, dates = make_panel(
        {
            "SAME_A": [10, 10, 2, 2],
            "SAME_B": [10, 10, 2, 2],
        }
    )
    same_pool = pool_with_hits(7)
    today = {"SAME_A": same_pool, "SAME_B": same_pool}

    block = m50.build_multi_50_tracking(per_day, dates, today_pools=today, min_50=2)

    assert [e["method"] for e in block["recommended"]] == ["SAME_A"]
    assert block["recommended"][0]["equivalent_methods"] == ["SAME_B"]
    assert [e["method"] for e in block["cycle_due_current_pools"]] == ["SAME_A"]


def test_all_methods_table_shows_hit_tracking_and_current_pool():
    per_day, dates = make_panel({"FAST": [10, 10, 3, 7, 4, 6, 2]})
    today = {"FAST": pool_with_hits(7)}

    block = m50.build_multi_50_tracking(per_day, dates, today_pools=today, min_50=2)
    entry = block["methods"][0]
    md = m50.render_md(block)

    assert [s["hits"] for s in entry["hit_series"]] == [10, 10, 3, 7, 4, 6, 2]
    assert "| 每期命中跟踪 | 当期号码池 |" in md
    assert "10🔥 → 10🔥 → 3 → 7 → 4 → 6 → 2" in md
    assert "`1, 2, 3, 4, 5, 6, 7," in md


def test_short_history_recommendations_rank_after_reliable_ones():
    # RELIABLE: 62 days, cycle due (score ~0.97). SHORT: 22 days, higher cycle
    # score (~1.82) but a noisier frequency estimate — reliability must win.
    reliable = [10] + [2] * 29 + [10] + [2] * 30
    short = [10, 10] + [2] * 20
    per_day, dates = make_panel({"RELIABLE": reliable, "SHORT": short})
    today = {"RELIABLE": pool_with_hits(7), "SHORT": pool_with_hits(8)}

    block = m50.build_multi_50_tracking(per_day, dates, today_pools=today, min_50=2)

    entries = {e["method"]: e for e in block["methods"]}
    assert entries["RELIABLE"]["is_reliable"] is True
    assert entries["SHORT"]["is_reliable"] is False
    # both are cycle-due, but the reliable-history method is recommended first
    assert [e["method"] for e in block["recommended"]] == ["RELIABLE", "SHORT"]

    md = m50.render_md(block)
    assert "样本不足" in md  # short-history caveat surfaces in the report


def test_cycle_due_consensus_numbers_listed():
    per_day, dates = make_panel(
        {
            "DUE": [10, 10, 2, 2],
            "DUE2": [10, 2, 10, 2, 2],
        }
    )
    today = {"DUE": set(range(1, 21)), "DUE2": set(range(11, 31))}

    block = m50.build_multi_50_tracking(per_day, dates, today_pools=today, min_50=2)

    consensus = block["cycle_due_consensus"]
    assert consensus, "overlapping cycle-due pools must yield consensus numbers"
    assert all(c["count"] >= 2 for c in consensus)
    assert [c["number"] for c in consensus] == list(range(11, 21))

    md = m50.render_md(block)
    assert "共识号码" in md
    assert "25%" in md  # honesty note: consensus is coverage, not an edge


def test_cycle_due_consensus_empty_when_no_overlap():
    per_day, dates = make_panel({"DUE": [10, 10, 2, 2]})
    today = {"DUE": set(range(1, 21))}

    block = m50.build_multi_50_tracking(per_day, dates, today_pools=today, min_50=2)

    assert block["cycle_due_consensus"] == []


def test_since_series_line_marks_45_and_50_distinctly():
    e = {
        "since_series": [
            {"hits": 9, "is45": True, "is50": False},
            {"hits": 10, "is45": True, "is50": True},
            {"hits": 4, "is45": False, "is50": False},
        ]
    }

    line = m50._since_series_line(e)

    assert "9▲" in line
    assert "10🔥" in line
    assert "🔥=该期≥10/20" in line
    assert "▲=≥9/20" in line


def test_all_tracked_methods_are_returned_by_default():
    method_hits = {f"M{i:02d}": [10, 10, 2, 2] for i in range(45)}
    per_day, dates = make_panel(method_hits)

    block = m50.build_multi_50_tracking(per_day, dates, min_50=2)

    assert block["n_tracked"] == 45
    assert len(block["methods"]) == 45


def test_since_last_daily_series_tracks_n_periods():
    # 50+ at idx 0 and 1, then hits [3, 7, 4, 6, 2] -> draws_since_last == 5
    per_day, dates = make_panel({"A": [10, 10, 3, 7, 4, 6, 2]})
    today = {"A": pool_with_hits(7)}
    block = m50.build_multi_50_tracking(per_day, dates, today_pools=today, min_50=2)
    e = block["recommended"][0]
    assert e["draws_since_last"] == 5
    # the per-period hit series since the last 50+ (most recent last)
    series = [s["hits"] for s in e["since_series"]]
    assert series == [3, 7, 4, 6, 2]


def test_since_last_daily_series_empty_when_just_hit():
    # last draw is itself a 50+ -> nothing since
    per_day, dates = make_panel({"A": [10, 2, 10]})
    today = {"A": pool_with_hits(7)}
    block = m50.build_multi_50_tracking(per_day, dates, today_pools=today, min_50=2)
    e = block["methods"][0]
    assert e["draws_since_last"] == 0
    assert e["since_series"] == []


def test_render_md_shows_since_series_and_trend():
    per_day, dates = make_panel({"A": [10, 10, 3, 7, 4, 6, 9]})
    today = {"A": pool_with_hits(7)}
    block = m50.build_multi_50_tracking(per_day, dates, today_pools=today, min_50=2)
    md = m50.render_md(block)
    assert "距上次50+ 5期" in md  # series header references the N periods
    # each period's hit count appears in a sparkline/sequence line
    assert "9/20" in md or "命中" in md


def test_since_series_line_truncates_long_history_for_readability():
    e = {
        "since_series": [
            {"date": f"2026-01-{i + 1:02d}", "hits": i % 10, "is45": False}
            for i in range(35)
        ]
    }

    line = m50._since_series_line(e)

    assert "距上次50+ 35期" in line
    assert "最近30期" in line
    assert "前5期略" in line


def test_recommended_since_str_handles_just_hit_and_never():
    assert m50._since_str({"draws_since_last": 0}) == "距上次50+ 0期前(昨日刚中)"
    assert m50._since_str({"draws_since_last": 5}) == "距上次50+ 5期前"
    assert m50._since_str({"draws_since_last": None}) == "距上次50+ —"


# --------------------------------------------------------------------------- #
# E119 — short-cycle radar: catch the 10+ day of frequent-50+ methods early    #
# --------------------------------------------------------------------------- #
def test_short_cycle_radar_selects_frequent_50_methods_only():
    # FAST: avg gap 8 days (radar); SLOW: avg gap 60 days (not radar)
    fast = ([10] + [2] * 7) * 2
    slow = [10] + [2] * 59 + [10] + [2] * 60
    per_day, dates = make_panel({"FAST": fast, "SLOW": slow})
    block = m50.build_multi_50_tracking(per_day, dates, min_50=2)
    radar = [e["method"] for e in block["short_cycle_radar"]]
    assert "FAST" in radar
    assert "SLOW" not in radar


def test_short_cycle_radar_ranked_by_cycle_progress():
    # both radar-eligible (gap 8); DUE is 7 draws past, FRESH just hit
    due = [10] + [2] * 6 + [10] + [2] * 7
    fresh = [10] + [2] * 6 + [2, 10]
    per_day, dates = make_panel({"DUE": due, "FRESH": fresh})
    block = m50.build_multi_50_tracking(per_day, dates, min_50=2)
    radar = block["short_cycle_radar"]
    assert [e["method"] for e in radar] == ["DUE", "FRESH"]
    assert radar[0]["radar_alert"] in ("🎯", "⚡")
    assert radar[1]["radar_alert"] == "❄️"


def test_short_cycle_radar_imminent_alert_near_threshold():
    # avg gap 10, threshold ceil(10*0.5)=5; since=4 -> ⚡ imminent (within 2)
    seq = [10] + [2] * 9 + [10] + [2] * 4
    per_day, dates = make_panel({"SOON": seq})
    block = m50.build_multi_50_tracking(per_day, dates, min_50=2)
    e = block["short_cycle_radar"][0]
    assert e["draws_since_last"] == 4
    assert e["radar_alert"] == "⚡"


def test_render_md_radar_section_present_with_pools():
    fast = ([10] + [2] * 7) * 2
    per_day, dates = make_panel({"FAST": fast})
    today = {"FAST": pool_with_hits(7)}
    block = m50.build_multi_50_tracking(per_day, dates, today_pools=today, min_50=2)
    md = m50.render_md(block)
    assert "短周期高频雷达" in md
    idx_radar = md.find("短周期高频雷达")
    idx_all = md.find("全部多次 50%+ 方法")
    assert 0 < idx_radar < idx_all  # radar sits above the big table
    assert "FAST" in md[idx_radar:idx_all]


def test_render_md_radar_section_empty_safe():
    slow = [10] + [2] * 59 + [10] + [2] * 60
    per_day, dates = make_panel({"SLOW": slow})
    block = m50.build_multi_50_tracking(per_day, dates, min_50=2)
    md = m50.render_md(block)
    assert "短周期高频雷达" in md  # section header always present
    assert isinstance(md, str) and len(md) > 0


def test_render_md_empty_safe():
    per_day, dates = make_panel({"C": [3, 3, 3]})  # nobody clears 50+ twice
    block = m50.build_multi_50_tracking(per_day, dates, min_50=2)
    md = m50.render_md(block)
    assert isinstance(md, str) and len(md) > 0


# --------------------------------------------------------------------------- #
# 📌 今日速读 TL;DR (E120 — selection-oriented top summary)
# --------------------------------------------------------------------------- #
def test_tldr_section_present_and_top():
    fast = ([10] + [2] * 7) * 2 + [2] * 10  # short-cycle, now past threshold
    per_day, dates = make_panel({"FAST": fast})
    today = {"FAST": pool_with_hits(7)}
    block = m50.build_multi_50_tracking(per_day, dates, today_pools=today, min_50=2)
    md = m50.render_md(block)
    assert "今日速读" in md
    # TL;DR sits above the watch-list section
    assert 0 < md.find("今日速读") < md.find("👀 观察名单")


def test_tldr_lists_radar_watch_methods():
    fast = ([10] + [2] * 7) * 2 + [2] * 10
    per_day, dates = make_panel({"FAST": fast})
    today = {"FAST": pool_with_hits(7)}
    block = m50.build_multi_50_tracking(per_day, dates, today_pools=today, min_50=2)
    watch = [
        e for e in block["short_cycle_radar"] if e.get("radar_alert") in ("🎯", "⚡")
    ]
    md = m50.render_md(block)
    if watch:
        assert "监控中的短周期方法" in md
    else:
        assert "无 🎯/⚡ 预警" in md


def test_tldr_shows_consensus_numbers_when_available():
    # two methods with different pools, both cycle-due → consensus possible
    hits_a = [10] + [2] * 11 + [10] + [2] * 12
    hits_b = [10] + [2] * 12 + [10] + [2] * 11
    per_day, dates = make_panel({"A": hits_a, "B": hits_b})
    shared = set(range(1, 11)) | set(range(30, 40))
    today = {"A": shared, "B": set(range(1, 11)) | set(range(50, 60))}
    block = m50.build_multi_50_tracking(per_day, dates, today_pools=today, min_50=2)
    md = m50.render_md(block)
    if block.get("cycle_due_consensus"):
        assert "周期到位共识号" in md


def test_tldr_empty_safe():
    per_day, dates = make_panel({"C": [3, 3, 3]})
    block = m50.build_multi_50_tracking(per_day, dates, min_50=2)
    md = m50.render_md(block)
    assert "今日速读" in md  # section renders even with nothing tracked


def test_generate_writes_files(tmp_path):
    per_day, dates = make_panel({"A": [10, 10, 2], "B": [10, 2, 10]})
    date = "2026-06-15"
    fdir = tmp_path / "kl8"
    block = m50.build_multi_50_tracking(per_day, dates, min_50=2)
    out = m50.write_outputs(block, date, fdir)
    assert (fdir / date / "MULTI_50_TRACKER.md").exists()
    assert (fdir / date / "multi_50_tracker.json").exists()
    loaded = json.loads((fdir / date / "multi_50_tracker.json").read_text())
    assert loaded["date"] == date
    assert "methods" in loaded
    assert out.endswith("MULTI_50_TRACKER.md")


# --------------------------------------------------------------------------- #
# E122 — 昨日共高方法交集 (事后实录 + 今日事前参考)
# --------------------------------------------------------------------------- #
def make_draws(dates, drawn=None):
    drawn = drawn or frozenset(range(1, 21))
    return {d: drawn for d in dates}


def test_cohigh_block_finds_yesterday_pairs():
    # A and B both ≥50% yesterday with different pools → one co-high pair
    per_day, dates = make_panel({"A": [2, 20], "B": [2, 10], "C": [2, 2]})
    draws = make_draws(dates)
    block = m50.build_cohigh_block(per_day, dates, draws)
    assert block["yesterday"] == dates[-1]
    assert block["n_pairs"] == 1
    p = block["pairs"][0]
    assert {p["m1"], p["m2"]} == {"A", "B"}
    # intersection of pool_with_hits(20)=1..20 and pool_with_hits(10)=1..10,21..30
    assert p["inter_size"] == 10
    assert p["inter_hits"] == 10  # 1..10 all drawn
    assert abs(p["inter_rate"] - 1.0) < 1e-9


def test_cohigh_block_dedupes_identical_pools():
    # identical pools (same hits) must collapse to one method → no pair
    per_day, dates = make_panel({"A": [2, 20], "B": [2, 20]})
    draws = make_draws(dates)
    block = m50.build_cohigh_block(per_day, dates, draws)
    assert block["n_cohigh_methods"] == 1
    assert block["n_pairs"] == 0


def test_cohigh_block_exante_top2_today_intersection():
    per_day, dates = make_panel({"A": [2, 20], "B": [2, 10], "C": [2, 2]})
    draws = make_draws(dates)
    today = {
        "A": set(range(1, 21)),
        "B": set(range(11, 31)),
        "C": set(range(61, 81)),
    }
    block = m50.build_cohigh_block(per_day, dates, draws, today_pools=today)
    ex = block["exante"]
    assert ex is not None
    assert {ex["m1"], ex["m2"]} == {"A", "B"}
    assert ex["inter"] == sorted(set(range(11, 21)))


def test_cohigh_block_empty_safe():
    block = m50.build_cohigh_block({}, [], {})
    assert block["yesterday"] is None
    assert block["pairs"] == []
    assert block["exante"] is None


def test_render_md_includes_cohigh_section():
    per_day, dates = make_panel({"A": [2, 20], "B": [2, 10]})
    draws = make_draws(dates)
    block = m50.build_multi_50_tracking(per_day, dates, min_50=1)
    block["cohigh"] = m50.build_cohigh_block(per_day, dates, draws)
    md = m50.render_md(block)
    assert "昨日共高方法交集" in md
    assert "套套逻辑" in md  # honesty disclaimer must render
    assert "E122" in md


def test_render_md_no_cohigh_section_when_absent():
    per_day, dates = make_panel({"A": [10, 10, 2]})
    block = m50.build_multi_50_tracking(per_day, dates, min_50=2)
    md = m50.render_md(block)
    assert "昨日共高方法交集" not in md


# --------------------------------------------------------------------------- #
# E123 — 总是一起高命中的方法组 (persistent co-high groups)
# --------------------------------------------------------------------------- #
def _grouped_panel():
    # A & B co-high (≥9/20) together on 3 days with different pools; C cold
    per_day, dates = make_panel(
        {"A": [10, 9, 2, 10], "B": [9, 10, 2, 9], "C": [2, 2, 2, 2]}
    )
    today = {
        "A": set(range(1, 21)),
        "B": set(range(11, 31)),
        "C": set(range(41, 61)),
    }
    return per_day, dates, today


def test_cohigh_block_includes_persistent_groups():
    per_day, dates, today = _grouped_panel()
    draws = make_draws(dates)
    block = m50.build_cohigh_block(per_day, dates, draws, today_pools=today)
    groups = block["persistent_groups"]
    assert groups
    g = groups[0]
    assert {g["m1"], g["m2"]} == {"A", "B"}
    assert g["n_cohigh"] == 3
    assert g["inter"] == sorted(set(range(11, 21)))


def test_cohigh_block_persistent_groups_empty_without_today_pools():
    per_day, dates, _today = _grouped_panel()
    draws = make_draws(dates)
    block = m50.build_cohigh_block(per_day, dates, draws)
    assert block["persistent_groups"] == []


def test_render_md_shows_persistent_group_section():
    per_day, dates, today = _grouped_panel()
    draws = make_draws(dates)
    block = m50.build_multi_50_tracking(per_day, dates, today_pools=today, min_50=1)
    block["cohigh"] = m50.build_cohigh_block(per_day, dates, draws, today_pools=today)
    md = m50.render_md(block)
    assert "总是一起高命中" in md
    assert "E123" in md
