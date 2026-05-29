"""Tests for method_hit_tracker reliability scoring (E100)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Tools"))

import method_hit_tracker as mht  # noqa: E402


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
