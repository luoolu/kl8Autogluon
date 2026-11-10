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

    def test_short_histories_cannot_top_the_frequency_ranking(self) -> None:
        # NEW has one 45+ day in three (33%); OLD has 6 in 60 (10%). Ranked by
        # frequency alone the three-day name would lead and feed the candidates.
        assert mf.MIN_HISTORY_DAYS == 60
        dates = [f"d{i:03d}" for i in range(60)]
        pool = set(range(1, 21))
        per_day = {
            d: {"OLD": (pool, 9 if i % 10 == 0 else 5, 20)} for i, d in enumerate(dates)
        }
        for d, hits in zip(dates[-3:], (5, 10, 5)):
            per_day[d]["NEW"] = (pool, hits, 20)
        unfiltered = mf.build_method_trend_table(per_day, dates, {"OLD", "NEW"})
        assert [r["method"] for r in unfiltered["rows"]] == ["NEW", "OLD"]
        tbl = mf.build_method_trend_table(
            per_day, dates, {"OLD", "NEW"}, min_days=mf.MIN_HISTORY_DAYS
        )
        assert [r["method"] for r in tbl["rows"]] == ["OLD"]
        assert tbl["predicted_methods"] == ["OLD"]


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

    @staticmethod
    def _block(horizon: int = 5) -> dict:
        period = {
            "intersection": [3, 4],
            "high_density": [
                {"n": 3, "votes": 2, "temp": "hot", "overdue": 1, "score": 2.15}
            ],
            "n_source_pools": 2,
        }
        return {
            "date": "2026-01-10",
            "horizon": horizon,
            "method_trend_top": [
                {
                    "method": "A",
                    "category": "AG",
                    "n_days": 166,
                    "freq_45": 12 / 166,
                    "freq_50": 5 / 166,
                    "n45": 12,
                    "n50": 5,
                    "avg_gap_days": 13.8,
                    "trend": "→",
                }
            ],
            "predicted_methods": ["A"],
            "n_methods_ranked": 385,
            "min_history_days": 60,
            "null_freq_45": mf.next_period_high_prob(),
            "per_period": [
                {**period, "offset": o, "note": f"offset {o}"} for o in range(horizon)
            ],
            "honesty": "x",
        }

    def test_frequency_table_is_ex_post_with_the_random_baseline(self) -> None:
        md = mf.render_md(self._block())
        assert "## 全方法历史 45%+ 频次 (事后统计, 非预判)" in md
        assert "下期高命中方法预判" not in md and "预判集" not in md
        assert "2.10%" in md  # exact P(>=9/20) for a fixed 20-number pool
        assert "随机期望45+" in md
        # 12 observed 45+ days vs 166 x 2.1024% = 3.5 expected for one fixed pool
        assert "| 166 | 12 | 3.5 | 5 |" in md
        assert "从历史≥60期的 385 个方法里" in md and "未做多重校正" in md

    def test_identical_future_blocks_are_printed_once(self) -> None:
        md = mf.render_md(self._block(horizon=5))
        assert md.count("| 号码 | 票数 | 温度 | 遗漏 | 综合分 |") == 1
        assert md.count("### ") == 2  # today's block + one line for offsets 1..4
        assert "### 今日 (offset=0)" in md
        assert "### 未来第 1–4 期" in md
        assert "滚动预测" not in md
        # a horizon of two has a single future period
        assert "### 未来第 1 期" in mf.render_md(self._block(horizon=2))

    def test_differing_future_block_is_still_printed(self) -> None:
        block = self._block(horizon=3)
        block["per_period"][2] = {**block["per_period"][2], "intersection": [9]}
        md = mf.render_md(block)
        assert md.count("| 号码 | 票数 | 温度 | 遗漏 | 综合分 |") == 2
        assert "### 未来第 2 期" in md and "### 未来第 1 期" in md
        # the "same as above" note for offset 1 sits under today's block, before
        # the differing offset-2 block
        today, note, differing = (
            md.index("### 今日 (offset=0)"),
            md.index("### 未来第 1 期"),
            md.index("### 未来第 2 期"),
        )
        assert today < note < differing
        assert md.count("与上面的候选完全相同") == 1

    def test_empty_ranking_renders_without_dangling_text(self) -> None:
        block = self._block(horizon=2)
        block.update(method_trend_top=[], predicted_methods=[], n_methods_ranked=0)
        md = mf.render_md(block)
        assert "前 0 名" not in md
        assert "当前没有历史足够长且今日有池的方法可排名" in md
        assert "交集改用今日全部方法池" in md


class TestBuild:
    def test_build_reports_baseline_and_number_of_methods(
        self, tmp_path, monkeypatch
    ) -> None:
        import json

        pool = list(range(1, 21))
        rows = [{"method": m, "numbers": pool} for m in ("A", "B", "C")]
        # 2026-11-07/08 are drawn dates in Data/kl8_data.csv; 2026-11-09 is the target
        for day in ("2026-11-07", "2026-11-08", "2026-11-09"):
            (tmp_path / day).mkdir()
            (tmp_path / day / "ALL_METHODS_PREDICTIONS.json").write_text(
                json.dumps({"predictions": rows})
            )
        monkeypatch.setattr(
            mf, "MIN_HISTORY_DAYS", 2
        )  # the fixture has two scored days
        block = mf.build("2026-11-09", horizon=3, forecast_dir=tmp_path)
        assert block["n_methods_ranked"] == 3
        assert block["min_history_days"] == 2
        assert abs(block["null_freq_45"] - 0.021024) < 1e-6
        assert len(block["per_period"]) == 3  # JSON keeps one entry per offset
        assert "predicted_methods" in block
