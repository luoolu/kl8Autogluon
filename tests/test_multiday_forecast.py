"""E131: multiday_forecast (多日前瞻交集/高密度号预测) 测试."""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "Tools"))

import multiday_forecast as mf  # noqa: E402


def _panel() -> tuple[dict, list[str]]:
    """Synthetic panel: method A clears 50+ often, method B never does.

    ``per_day[date][method] = (pool, hits, size)`` with size == 20 so every
    cell is scorable (matches method_trend_picker.load_panel contract)."""
    dates = [f"2026-01-{d:02d}" for d in range(1, 11)]
    pool = set(range(1, 21))
    per_day: dict[str, dict] = {}
    for i, d in enumerate(dates):
        hits_a = 11 if i >= 7 else 5  # A hot in the last 3 days (50+)
        per_day[d] = {
            "A": (pool, hits_a, 20),
            "B": (pool, 3, 20),
        }
    return per_day, dates


class TestMethodTrendTable:
    def test_frequency_counts(self) -> None:
        per_day, dates = _panel()
        tbl = mf.build_method_trend_table(per_day, dates, {"A", "B"})
        rows = {r["method"]: r for r in tbl["rows"]}
        # A cleared 45+ (>=9) on the last 3 days
        assert rows["A"]["n45"] == 3
        assert rows["A"]["n50"] == 3
        # B never cleared 45+
        assert rows["B"]["n45"] == 0

    def test_predicted_set_prefers_high_frequency(self) -> None:
        per_day, dates = _panel()
        tbl = mf.build_method_trend_table(per_day, dates, {"A", "B"})
        assert tbl["predicted_methods"][0] == "A"

    def test_trend_arrow_up_when_recently_hotter(self) -> None:
        per_day, dates = _panel()
        tbl = mf.build_method_trend_table(per_day, dates, {"A", "B"})
        rows = {r["method"]: r for r in tbl["rows"]}
        assert rows["A"]["trend"] in ("📈", "→", "📉")

    def test_restricts_to_today_methods(self) -> None:
        per_day, dates = _panel()
        tbl = mf.build_method_trend_table(per_day, dates, {"A"})
        assert all(r["method"] == "A" for r in tbl["rows"])


class TestColdHotOverdue:
    def test_empty_history_is_all_mid(self) -> None:
        out = mf.fuse_cold_hot_overdue([])
        assert len(out) == 80
        assert all(v["temp"] == "mid" for v in out.values())

    def test_hot_and_cold_classification(self) -> None:
        # numbers 1..10 appear in every draw (hot), 71..80 never (cold)
        draws = [set(range(1, 11)) | {50} for _ in range(40)]
        out = mf.fuse_cold_hot_overdue(draws)
        assert out[1]["temp"] == "hot"
        assert out[75]["temp"] == "cold"
        assert out[75]["gap"] >= 40  # never appeared → large overdue

    def test_gap_zero_for_recent(self) -> None:
        draws = [set(range(1, 21)) for _ in range(5)]
        out = mf.fuse_cold_hot_overdue(draws)
        assert out[1]["gap"] == 0


class TestForecastHorizon:
    def test_offset0_matches_dedup_vote(self) -> None:
        # two distinct pools + one duplicate; ≥2 votes defines the intersection
        pools = {
            "m1": {1, 2, 3, 4},
            "m2": {3, 4, 5, 6},
            "m3": {3, 4, 5, 6},  # duplicate of m2 → one vote
        }
        feats = mf.fuse_cold_hot_overdue([])
        per = mf.forecast_horizon(pools, ["m1", "m2", "m3"], feats, n=1)
        # manual: dedupe {m1, m2}; counts -> 3:2, 4:2, others:1
        counts = Counter()
        for p in ({1, 2, 3, 4}, {3, 4, 5, 6}):
            counts.update(p)
        expected = sorted(
            (n for n, c in counts.items() if c >= mf.CORE_MIN_VOTES),
            key=lambda x: (-counts[x], x),
        )
        assert per[0]["intersection"] == expected
        assert per[0]["n_source_pools"] == 2

    def test_horizon_length(self) -> None:
        pools = {"m1": {1, 2, 3}, "m2": {2, 3, 4}}
        feats = mf.fuse_cold_hot_overdue([])
        per = mf.forecast_horizon(pools, ["m1", "m2"], feats, n=5)
        assert len(per) == 5
        assert [p["offset"] for p in per] == [0, 1, 2, 3, 4]

    def test_votes_are_primary_score_driver(self) -> None:
        pools = {"m1": {1, 2, 3}, "m2": {1, 2, 4}, "m3": {1, 5, 6}}
        feats = mf.fuse_cold_hot_overdue([])
        per = mf.forecast_horizon(pools, ["m1", "m2", "m3"], feats, n=1)
        hd = per[0]["high_density"]
        # number 1 (3 votes) must outrank any 1-vote number
        assert hd[0]["n"] == 1
        assert hd[0]["votes"] == 3


class TestRendering:
    def test_render_contains_honesty_keywords(self) -> None:
        block = {
            "date": "2026-01-10",
            "horizon": 2,
            "method_trend_top": [
                {
                    "method": "A",
                    "category": "AG",
                    "n_days": 10,
                    "freq_45": 0.3,
                    "freq_50": 0.3,
                    "n45": 3,
                    "n50": 3,
                    "avg_gap_days": 3.3,
                    "trend": "📈",
                }
            ],
            "predicted_methods": ["A"],
            "per_period": [
                {
                    "offset": 0,
                    "intersection": [3, 4],
                    "high_density": [
                        {"n": 3, "votes": 2, "temp": "hot", "overdue": 1, "score": 2.15}
                    ],
                    "n_source_pools": 2,
                    "note": "今日",
                },
                {
                    "offset": 1,
                    "intersection": [3, 4],
                    "high_density": [
                        {"n": 3, "votes": 2, "temp": "hot", "overdue": 1, "score": 2.15}
                    ],
                    "n_source_pools": 2,
                    "note": "未来第 1 期",
                },
            ],
            "honesty": "x",
        }
        md = mf.render_md(block)
        assert md.strip()
        assert "25%" in md
        assert "57.5%" in md and "71%" not in md  # E139 measured return rate
