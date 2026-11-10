"""Tests for method_hit_tracker reliability scoring (E100)."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Tools"))

import method_hit_tracker as mht  # noqa: E402


def test_load_draws_orders_complete_axis_by_issue(tmp_path, monkeypatch):
    import csv

    data = tmp_path / "draws.csv"
    fields = ["issue", "date"] + [f"num_{i}" for i in range(1, 21)]
    with data.open("w") as f:
        writer = csv.writer(f)
        writer.writerow(fields)
        writer.writerow([2026052, "2026-02-25", *range(1, 21)])
        writer.writerow([2026051, "2026-02-14", *range(1, 21)])
    monkeypatch.setattr(mht, "DATA_CSV", data)
    assert list(mht.load_draws()) == ["2026-02-14", "2026-02-25"]


def test_compute_stats_excludes_invalid_pools_and_does_not_backfill_recent_window(
    tmp_path, monkeypatch
):
    import csv
    import json

    data = tmp_path / "draws.csv"
    forecast = tmp_path / "forecast"
    forecast.mkdir()
    with data.open("w") as f:
        writer = csv.writer(f)
        writer.writerow(["issue", "date", *[f"num_{i}" for i in range(1, 21)]])
        for i in range(1, 18):
            writer.writerow([2026000 + i, f"2026-01-{i:02}", *range(1, 21)])
    invalid = [
        ([], 20),
        ([1, 1], 2),
        ([0, 81], 2),
        ([1.5, 2], 2),
        ([1, 2], 20),
        ([True, 2], 2),
    ]
    for i in (1, 2, 3, 17):
        directory = forecast / f"2026-01-{i:02}"
        directory.mkdir()
        predictions = [
            {"method": "A", "size": 20, "numbers": list(range(1, 21)) if i < 17 else []}
        ]
        predictions += [
            {"method": f"invalid_{j}", "size": size, "numbers": numbers}
            for j, (numbers, size) in enumerate(invalid)
        ]
        predictions += [
            None,
            "bad row",
            {},
            {"numbers": [1, 2], "size": 2},
            {"method": None, "numbers": [1, 2], "size": 2},
        ]
        (directory / "ALL_METHODS_PREDICTIONS.json").write_text(
            json.dumps({"predictions": predictions})
        )
    monkeypatch.setattr(mht, "DATA_CSV", data)
    monkeypatch.setattr(mht, "FORECAST_DIR", forecast)
    # this fixture has a 3-day history; lower the ranking gate so it is listed
    monkeypatch.setattr(mht, "MIN_DAYS_FOR_RANKING", 3)
    mht.compute_stats("2026-01-18")
    report = json.loads((forecast / "2026-01-18" / "method_stats.json").read_text())
    assert report["total_methods"] == 1
    entry = report["top_methods"][0]
    assert entry["n_days"] == 3
    assert entry["recent_hits"] == []
    assert entry["recent_rate"] is None
    assert entry["trend"] is None
    assert entry["recent_expected_n"] == 14
    week = report["windowed_high_hit_tracking"]["tracked"][0]["windows"]["近1周"]
    assert week["n"] == 0
    assert week["missing_n"] == 7


def _pool_with_hits(hits: int, shift: int = 0) -> list[int]:
    """20 numbers, exactly ``hits`` of them inside the fixed draw 1..20."""
    inside = [((i + shift) % 20) + 1 for i in range(hits)]
    outside = [21 + ((i + shift) % 60) for i in range(20 - hits)]
    return sorted(inside + outside)


def _run_history(tmp_path, monkeypatch, histories: dict[str, list[int]], n_days=70):
    """Score ``histories`` (hits per day, aligned to the last days) and return
    (method_stats.json, METHOD_STATS.md, out_dir). Every draw is 1..20."""
    import csv
    import json
    from datetime import date, timedelta

    data = tmp_path / "draws.csv"
    forecast = tmp_path / "forecast"
    forecast.mkdir()
    days = [(date(2026, 1, 1) + timedelta(days=i)).isoformat() for i in range(n_days)]
    target = (date(2026, 1, 1) + timedelta(days=n_days)).isoformat()
    with data.open("w") as f:
        writer = csv.writer(f)
        writer.writerow(["issue", "date", *[f"num_{i}" for i in range(1, 21)]])
        for i, day in enumerate(days):
            writer.writerow([2026001 + i, day, *range(1, 21)])
    names = sorted(histories)
    for i, day in enumerate(days):
        rows = []
        for j, name in enumerate(names):
            hits = histories[name]
            offset = i - (n_days - len(hits))
            if offset >= 0:
                rows.append(
                    {
                        "method": name,
                        "size": 20,
                        "numbers": _pool_with_hits(hits[offset], shift=3 * j),
                    }
                )
        (forecast / day).mkdir()
        (forecast / day / "ALL_METHODS_PREDICTIONS.json").write_text(
            json.dumps({"predictions": rows})
        )
    out_dir = forecast / target
    out_dir.mkdir()
    today = [
        {"method": name, "size": 20, "numbers": _pool_with_hits(5, shift=7 * j)}
        for j, name in enumerate(names)
    ]
    (out_dir / "ALL_METHODS_PREDICTIONS.json").write_text(
        json.dumps({"predictions": today})
    )
    monkeypatch.setattr(mht, "DATA_CSV", data)
    monkeypatch.setattr(mht, "FORECAST_DIR", forecast)
    mht.compute_stats(target)
    report = json.loads((out_dir / "method_stats.json").read_text())
    return report, (out_dir / "METHOD_STATS.md").read_text(), out_dir


def test_ranking_and_recommendation_need_sixty_scored_days(tmp_path, monkeypatch):
    assert mht.MIN_DAYS_FOR_RANKING == 60
    report, md, _ = _run_history(
        tmp_path,
        monkeypatch,
        {
            "LSTM_long": [6, 7] * 35,  # 32.5% over 70 days
            "xLSTM_long": [7, 6, 6] * 23 + [7],  # 31.6% over 70 days
            "DensityOpt_short": [10] * 59,  # 50% but one day short of the gate
            "LSTM_tiny": [10, 10, 10],  # 50% over 3 days: the old n>=3 admission
        },
    )
    long_names = {"LSTM_long", "xLSTM_long"}
    assert {m["method"] for m in report["top_methods"]} == long_names
    assert report["active_methods"] == 2
    assert {m["method"] for m in report["reliable_methods"]} <= long_names
    recommended = {r["method"] for r in report["today_recommended_top3"]}
    assert recommended and recommended <= long_names
    assert {r["method"] for r in report["sharpe_top15"]} == long_names
    assert set(report["goal_pools"]["voters"]) <= long_names
    assert {t["method"] for t in report["multi_ticket"]["tickets"]} <= long_names
    ranking = md.split("## 🏆 命中率 Top-30", 1)[1].split("## 🗑️", 1)[0]
    assert "LSTM_long" in ranking
    assert "DensityOpt_short" not in ranking and "LSTM_tiny" not in ranking
    for section in ("## 🔗 组合建议", "## 📐 Sharpe稳定性"):
        tail = md.split(section, 1)[1]
        assert "DensityOpt_short" not in tail and "LSTM_tiny" not in tail
    assert "不代表未来" in md
    assert "适合组合使用" not in md and "越高=越稳定可靠" not in md


def test_yesterdays_top_method_is_not_filtered_as_a_reversal(tmp_path, monkeypatch):
    """Regression to the mean is not a signal: the best long-history method stays
    recommendable the day after it hit 40%, and no reversal alert is emitted."""
    report, md, _ = _run_history(
        tmp_path,
        monkeypatch,
        {
            "LSTM_hot": [6, 7] * 34 + [7, 8],  # yesterday 8/20 = 40% (>= 35%)
            "xLSTM_flat": [5, 6] * 35,
            "DensityOpt_cold": [6, 7] * 34 + [7, 2],  # yesterday 10% but history 32%
        },
    )
    assert report["reversal_avoid"] == [] and report["reversal_prefer"] == []
    assert not [a for a in report["alerts"] if a["type"].startswith("REVERSAL")]
    assert report["today_recommended_top3"][0]["method"] == "LSTM_hot"
    assert "反转" not in md and "反弹" not in md and "回避" not in md


def test_report_text_states_null_expectations_not_literals(tmp_path, monkeypatch):
    report, md, _ = _run_history(
        tmp_path,
        monkeypatch,
        {
            "LSTM_a": [6, 7] * 35,
            "xLSTM_b": [7, 6, 6] * 23 + [7],
            "DensityOpt_c": [6, 6, 7] * 23 + [6],
        },
    )
    union = report["multi_ticket"]["union"]
    assert len(report["multi_ticket"]["tickets"]) >= 2
    expected = f"随机期望 {0.25 * len(union):.2f} 命中"
    assert expected in report["multi_ticket"]["backtest"]
    assert expected in md
    assert "单池期望命中率恒为 25%" in md
    for stale in (
        "~32%",
        "最优实战打法",
        "稳定提升",
        "~36号",
        "回测均值≈10",
        "回测 mean≈9.1",
        "上限 ~10/30",
        "最可能全中",
        "密度最高",
        "结构上限",
    ):
        assert stale not in md, stale
    n35 = len(report["goal_pools"]["goal1_big"]["pool_35"])
    assert f"**size-{n35}** (随机期望 {0.25 * n35:g})" in md
    assert "最可能全中" not in report["goal_pools"]["goal2_allhit"]["note"]


def test_daily_sota_block_carries_the_multiple_testing_qualifier(tmp_path):
    out_dir = tmp_path
    (out_dir / "DAILY_SOTA.md").write_text("# body\n", encoding="utf-8")
    rec = {
        "method": "AG_X_q0.3",
        "reliability": "tentative+",
        "numbers": list(range(1, 21)),
        "hit_rate": 0.286,
        "ci_lo": 0.263,
        "ci_hi": 0.311,
        "n_days": 74,
    }
    union = list(range(1, 42))
    multi = {
        "tickets": [{"method": "A", "numbers": list(range(1, 21))}],
        "union": union,
    }
    mht.inject_daily_sota(out_dir, [rec], multi, {})
    text = (out_dir / "DAILY_SOTA.md").read_text(encoding="utf-8")
    assert "最稳" not in text and "回测均值≈10" not in text
    assert "未通过多重校正" in text
    assert "随机期望 10.25 命中" in text  # 0.25 x 41 numbers
    assert text.rstrip().endswith("# body")

    mht.inject_daily_sota(out_dir, [{**rec, "reliability": "reliable+"}], {}, {})
    text = (out_dir / "DAILY_SOTA.md").read_text(encoding="utf-8")
    assert "未通过多重校正" not in text and "通过多重校正" in text
    assert text.count(mht._SOTA_MARK_START) == 1  # idempotent replace


class TestBootstrapCI:
    def test_empty(self):
        assert mht.bootstrap_ci([]) == (0.0, 0.0)

    def test_single(self):
        lo, hi = mht.bootstrap_ci([0.4])
        assert lo == hi == 0.4

    def test_deterministic(self):
        rates = [0.3, 0.35, 0.32, 0.28, 0.31, 0.33, 0.29, 0.34, 0.30]
        a = mht.bootstrap_ci(rates)
        b = mht.bootstrap_ci(rates)
        assert a == b  # seeded → reproducible

    def test_ci_brackets_mean(self):
        rates = [0.3, 0.35, 0.32, 0.28, 0.31, 0.33, 0.29, 0.34, 0.30]
        lo, hi = mht.bootstrap_ci(rates)
        mean = sum(rates) / len(rates)
        assert lo <= mean <= hi


class TestClassifyReliability:
    def _const(self, rate, n, size=20):
        return [rate] * n, [size] * n

    def test_reliable_positive(self):
        # consistently 0.32 over 9 days → CI_lo should exceed 0.25
        rates, sizes = self._const(0.32, 9)
        r = mht.classify_reliability(rates, sizes, "DensityOpt_lstm_x")
        assert r["reliability"] == "reliable+"
        assert r["ci_lo"] > 0.25
        assert not r["dead"]

    def test_dead_mechanism(self):
        rates, sizes = self._const(0.30, 9)  # good rate but degenerate mechanism
        r = mht.classify_reliability(rates, sizes, "Sparse_Theta_s10")
        assert r["reliability"] == "dead"
        assert r["dead"]
        assert r["dead_reason"] == "mechanism-degenerate"

    def test_dead_statistical_long_history(self):
        rates, sizes = self._const(0.21, 40)  # long history, below baseline
        r = mht.classify_reliability(rates, sizes, "AG_SeasonalNaive_q0.1")
        assert r["dead"]
        assert "statistically-dead" in r["dead_reason"]

    def test_short_history_low_rate_not_dead(self):
        rates, sizes = self._const(0.22, 9)  # below baseline but only 9 days
        r = mht.classify_reliability(rates, sizes, "xLSTM_h256_w7")
        assert not r["dead"]
        assert r["reliability"] == "neutral"

    def test_tentative_positive_short_history(self):
        # >27% but high variance so CI_lo may dip below 0.25 → tentative not reliable
        rates = [0.45, 0.15, 0.40, 0.20, 0.45, 0.15, 0.40, 0.20, 0.45]
        sizes = [20] * 9
        r = mht.classify_reliability(rates, sizes, "LSTM_new_config")
        assert r["reliability"] in ("tentative+", "reliable+")
        assert not r["dead"]


class TestPickDiverseTickets:
    def _setup(self):
        pools = {
            "a": set(range(1, 21)),  # DensityOpt
            "a2": set(range(1, 21)),  # near-duplicate of a
            "b": set(range(11, 31)),  # xLSTM, overlaps a by 10
            "c": set(range(40, 60)),  # LSTM, disjoint
        }
        cats = {"a": "DensityOpt", "a2": "DensityOpt", "b": "xLSTM", "c": "LSTM"}
        return pools, cats

    def test_skips_near_duplicate_pool(self):
        pools, cats = self._setup()
        picked = mht.pick_diverse_tickets(
            ["a", "a2", "b", "c"], lambda m: pools[m], lambda m: cats[m], k=3
        )
        assert "a2" not in picked  # near-duplicate of a dropped
        assert picked[0] == "a"

    def test_first_two_distinct_categories(self):
        pools, cats = self._setup()
        picked = mht.pick_diverse_tickets(
            ["a", "a2", "b", "c"], lambda m: pools[m], lambda m: cats[m], k=3
        )
        assert cats[picked[0]] != cats[picked[1]]

    def test_respects_k(self):
        pools, cats = self._setup()
        picked = mht.pick_diverse_tickets(
            ["a", "b", "c"], lambda m: pools[m], lambda m: cats[m], k=2
        )
        assert len(picked) == 2

    def test_empty_pools_skipped(self):
        picked = mht.pick_diverse_tickets(
            ["x", "y"], lambda m: set(), lambda m: "C", k=3
        )
        assert picked == []


class TestRecentForm:
    """Recent-form lens for the Top-30 table (window bumped to 14 days, E111+)."""

    def test_default_window_is_14(self):
        assert mht.RECENT_WINDOW == 14

    def test_takes_trailing_window(self):
        # 20 days of hits; the last 14 should drive recent_rate
        hits = list(range(20))  # 0,1,...,19
        recent, recent_rate, trend = mht.recent_form(hits, avg_size=20.0, hit_rate=0.25)
        assert recent == hits[-14:]
        assert len(recent) == 14
        # recent mean = mean(6..19) = 12.5 ; rate = 12.5/20
        assert recent_rate == pytest.approx(12.5 / 20)
        assert trend == pytest.approx(12.5 / 20 - 0.25)

    def test_short_history_uses_all(self):
        hits = [5, 6, 4]  # fewer than 14 days
        recent, recent_rate, trend = mht.recent_form(hits, avg_size=20.0, hit_rate=0.25)
        assert recent == [5, 6, 4]
        assert recent_rate == pytest.approx(5.0 / 20)

    def test_custom_window(self):
        hits = [2, 4, 6, 8, 10]
        recent, recent_rate, _ = mht.recent_form(
            hits, avg_size=20.0, hit_rate=0.25, window=2
        )
        assert recent == [8, 10]
        assert recent_rate == pytest.approx(9.0 / 20)

    def test_empty_and_zero_size_safe(self):
        assert mht.recent_form([], avg_size=20.0, hit_rate=0.25) == ([], 0.0, -0.25)
        recent, rate, _ = mht.recent_form([5, 6], avg_size=0.0, hit_rate=0.0)
        assert rate == 0.0  # no division by zero

    def test_deterministic(self):
        hits = [3, 7, 5, 6, 8, 4, 9, 5, 6, 7, 6, 8, 5, 7, 6]
        assert mht.recent_form(hits, 20.0, 0.25) == mht.recent_form(hits, 20.0, 0.25)
