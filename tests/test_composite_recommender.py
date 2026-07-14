"""E129 — tests for the 规律×周期×趋势 composite daily recommender.

User 2026-07-14: YESTERDAY_HITS 看, 总是有方法高命中 — 当日推荐应综合之前各方法的
**规律** (历史 45+/50+ 频率)、**周期** (距上次高命中 vs 自身平均间隔)、**趋势**
(近 7 vs 30 期形态) 提供综合推荐; 不追求每天高命中, 追求**短周期高命中** (短观察
窗内出现 ≥45%/50% 命中日)。

Honesty: the composite score is a DESCRIPTIVE navigation aid — per-number
forward probability stays 25% (i.i.d., E104-E112); the short-cycle objective is
evaluated by a no-leakage walk-forward replay against the i.i.d. window base
rate, not by assuming any forward edge.
"""

from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "Tools"))

import composite_recommender as cr  # noqa: E402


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


def seq_of(hits: list[int]) -> list[tuple]:
    return [(f"d{i}", h) for i, h in enumerate(hits)]


# --------------------------------------------------------------------------- #
# feature extraction
# --------------------------------------------------------------------------- #
def test_method_features_summarizes_regularity_cycle_trend():
    hits = [5] * 10 + [10] + [5] * 19 + [10] + [5] * 29  # 2×50+, last 29 ago
    feat = cr.method_features(seq_of(hits))
    assert feat["n_days"] == 60
    assert feat["n50"] == 2
    assert feat["cadence_tier"] == "50+"
    assert feat["cadence"]["count"] == 2
    assert feat["cadence"]["since"] == 29
    assert feat["cadence"]["avg_gap"] == 30.0
    assert feat["trend"]["arrow"] in ("📈", "📉", "→")


def test_method_features_falls_back_to_45_cadence():
    hits = [5] * 20 + [9] + [5] * 19 + [9] + [5] * 19  # 2×45+, no 50+
    feat = cr.method_features(seq_of(hits))
    assert feat["n50"] == 0
    assert feat["cadence_tier"] == "45+"
    assert feat["cadence"]["count"] == 2


def test_method_features_empty_safe():
    feat = cr.method_features([])
    assert feat["n_days"] == 0
    assert feat["cadence"] is None and feat["cadence_tier"] is None
    assert feat["trend"]["arrow"] == "→"


# --------------------------------------------------------------------------- #
# component scores
# --------------------------------------------------------------------------- #
def test_regularity_score_monotonic_in_45_rate():
    lo = cr.method_features(seq_of([9] + [5] * 59))  # 1/60 ≈ 1.7%
    hi = cr.method_features(seq_of(([9] + [5] * 9) * 6))  # 6/60 = 10%
    assert cr.regularity_score(hi) > cr.regularity_score(lo)
    assert 0.0 <= cr.regularity_score(lo) <= 1.0
    assert cr.regularity_score(hi) <= 1.0


def test_cycle_score_due_beats_just_hit():
    due = [5] * 10 + [10] + [5] * 19 + [10] + [5] * 29  # since=29, gap=30
    just_hit = [5] * 10 + [10] + [5] * 48 + [10]  # since=0
    f_due = cr.method_features(seq_of(due))
    f_hit = cr.method_features(seq_of(just_hit))
    assert cr.cycle_score(f_due) > cr.cycle_score(f_hit)
    assert cr.cycle_score(f_hit) == 0.0


def test_cycle_score_zero_without_cadence():
    feat = cr.method_features(seq_of([5] * 60))  # never high
    assert cr.cycle_score(feat) == 0.0


def test_trend_score_rising_beats_falling():
    rising = [3] * 53 + [8] * 7
    falling = [8] * 53 + [3] * 7
    f_up = cr.method_features(seq_of(rising))
    f_dn = cr.method_features(seq_of(falling))
    assert cr.trend_score(f_up) > cr.trend_score(f_dn)
    assert 0.0 <= cr.trend_score(f_dn) <= cr.trend_score(f_up) <= 1.0


def test_composite_score_stacks_signals_and_bounded():
    strong = [5] * 4 + ([10] + [5] * 9) * 5 + [8] * 6  # regular + due-ish + hot
    weak = [4] * 60
    s, s_parts = cr.composite_score(cr.method_features(seq_of(strong)))
    w, w_parts = cr.composite_score(cr.method_features(seq_of(weak)))
    assert s > w
    assert 0.0 <= w <= s <= 1.0
    for parts in (s_parts, w_parts):
        assert set(parts) >= {"regularity", "cycle", "trend", "confidence"}


def test_composite_score_dampens_short_history():
    hits = [10, 5, 10, 5]  # crazy 50% base rate but only 4 days
    short, parts = cr.composite_score(cr.method_features(seq_of(hits)))
    assert parts["confidence"] < 1.0
    long_hits = hits * 15  # same rates, 60 days
    full, full_parts = cr.composite_score(cr.method_features(seq_of(long_hits)))
    assert full_parts["confidence"] == 1.0


# --------------------------------------------------------------------------- #
# build
# --------------------------------------------------------------------------- #
def _demo_panel():
    regular_due = [5] * 10 + [10] + [5] * 19 + [10] + [5] * 29
    flat = [4] * 60
    hot = [3] * 53 + [8] * 7
    return make_panel({"REG": regular_due, "FLAT": flat, "HOT": hot})


def test_build_composite_ranks_and_pools():
    per_day, dates = _demo_panel()
    today = {
        "REG": pool_with_hits(5),
        "FLAT": pool_with_hits(9),
        "HOT": set(range(41, 61)),
    }
    block = cr.build_composite(per_day, dates, today, top_k=2)
    methods = [e["method"] for e in block["entries"]]
    assert methods[0] == "REG"  # regularity + cycle-due dominates
    assert all(
        block["entries"][i]["composite"] >= block["entries"][i + 1]["composite"]
        for i in range(len(block["entries"]) - 1)
    )
    rec = block["recommended"]
    assert len(rec["pool"]) == cr.POOL_OUT_SIZE
    assert rec["n_pools"] == 2
    assert all(1 <= n <= 80 for n in rec["pool"])


def test_build_composite_only_today_pool_methods():
    per_day, dates = _demo_panel()
    today = {"REG": pool_with_hits(5)}  # FLAT/HOT have no pool today
    block = cr.build_composite(per_day, dates, today)
    assert [e["method"] for e in block["entries"]] == ["REG"]


def test_build_composite_dedupes_identical_pools():
    per_day, dates = _demo_panel()
    same = pool_with_hits(5)
    today = {"REG": same, "FLAT": set(same), "HOT": set(range(41, 61))}
    block = cr.build_composite(per_day, dates, today, top_k=3)
    top = block["entries"][0]
    assert top["method"] == "REG"
    assert "FLAT" in top["equivalent_methods"]
    assert block["recommended"]["n_pools"] == 2  # two distinct pools


def test_build_composite_watchlist_short_cycle_only():
    short_cycle = ([10] + [5] * 9) * 6  # 50+ every 10 draws, since=9
    long_cycle = [10] + [5] * 28 + [10] + [5] * 30  # gap 30
    per_day, dates = make_panel({"SHORT": short_cycle, "LONG": long_cycle})
    today = {"SHORT": pool_with_hits(5), "LONG": set(range(41, 61))}
    block = cr.build_composite(per_day, dates, today)
    watch = [e["method"] for e in block["watchlist"]]
    assert "SHORT" in watch
    assert "LONG" not in watch  # avg gap 30 > radar bar


def test_build_composite_empty_today_pools():
    per_day, dates = _demo_panel()
    block = cr.build_composite(per_day, dates, {})
    assert block["entries"] == []
    assert block["recommended"]["pool"] == []


# --------------------------------------------------------------------------- #
# walk-forward short-cycle replay (no leakage)
# --------------------------------------------------------------------------- #
def test_backtest_short_cycle_reports_window_stats():
    n = 80
    hits_a = [(10 if i % 10 == 0 else 5) for i in range(n)]
    hits_b = [(9 if i % 7 == 3 else 4) for i in range(n)]
    per_day, dates = make_panel({"A": hits_a, "B": hits_b})
    draws = {d: frozenset(range(1, 21)) for d in dates}
    bt = cr.backtest_short_cycle(per_day, dates, draws, min_days=20)
    assert bt is not None
    assert bt["n_days"] > 0
    assert bt["window"] == cr.SHORT_WINDOW
    assert 0.0 <= bt["win45_rate"] <= 1.0
    assert 0.0 <= bt["win50_rate"] <= bt["win45_rate"]
    assert 0.0 < bt["iid_win45"] < 1.0
    assert 0.0 <= bt["mean_hit_rate"] <= 1.0  # honesty check present


def test_backtest_short_cycle_none_when_history_too_short():
    per_day, dates = make_panel({"A": [5] * 10})
    draws = {d: frozenset(range(1, 21)) for d in dates}
    assert cr.backtest_short_cycle(per_day, dates, draws, min_days=20) is None


# --------------------------------------------------------------------------- #
# render + IO
# --------------------------------------------------------------------------- #
def test_render_md_has_key_sections_and_honesty():
    per_day, dates = _demo_panel()
    today = {
        "REG": pool_with_hits(5),
        "FLAT": pool_with_hits(9),
        "HOT": set(range(41, 61)),
    }
    draws = {d: frozenset(range(1, 21)) for d in dates}
    block = cr.build_composite(per_day, dates, today, top_k=2, draws=draws)
    md = cr.render_md(block)
    assert "E129" in md
    assert "综合推荐" in md
    assert "规律" in md and "周期" in md and "趋势" in md
    assert "短周期" in md
    assert "25%" in md  # honesty statement
    for n in block["recommended"]["pool"][:3]:
        assert str(n) in md


def test_write_outputs_creates_md_and_json(tmp_path):
    per_day, dates = _demo_panel()
    today = {"REG": pool_with_hits(5), "HOT": set(range(41, 61))}
    block = cr.build_composite(per_day, dates, today)
    md_path = cr.write_outputs(block, "2026-07-14", tmp_path)
    assert os.path.exists(md_path)
    payload = json.loads(
        (tmp_path / "2026-07-14" / "composite_recommendation.json").read_text(
            encoding="utf-8"
        )
    )
    assert payload["date"] == "2026-07-14"
    assert "recommended" in payload and "entries" in payload
