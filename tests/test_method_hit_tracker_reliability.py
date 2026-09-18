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
