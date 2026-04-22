import importlib.util
import unittest
from pathlib import Path

import pandas as pd


def load_accuracy_first_module():
    module_path = Path(__file__).resolve().parents[1] / "Tools" / "accuracy_first_engine.py"
    spec = importlib.util.spec_from_file_location("accuracy_first_engine", module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestAccuracyFirstEngine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = load_accuracy_first_module()

    def test_find_signal_match_handles_truncated_cq_model_names(self):
        all_signals = {
            "CQ_ChronosWithRegressor[bolt_small]_ge5": {11, 22},
            "CQ_DirectTabular_ge6": {3, 4},
        }

        matched = self.mod.find_signal_match("CQ_ChronosWithRegressor_ge5", all_signals)

        self.assertEqual(matched, "CQ_ChronosWithRegressor[bolt_small]_ge5")

    def test_tier_rule_descriptions_are_centralized(self):
        dates = pd.date_range("2025-01-01", periods=120, freq="D")
        df = pd.DataFrame({"date": dates})

        self.assertEqual(self.mod.DEFAULT_BACKTEST_PERIODS, 100)
        self.assertEqual(self.mod.resolve_backtest_start_date(df, periods=100), "2025-01-21")
        # v6.6.0: S threshold was lowered from 8 to 6 for wider coverage
        self.assertEqual(self.mod.TIER_RULES["S"]["min_calibrated"], 6)
        self.assertEqual(self.mod.TIER_RULES["S"]["min_confirmations"], 2)
        self.assertEqual(self.mod.describe_tier_rule("S"), "校准分>=6 且 2+维确认")
        self.assertEqual(self.mod.describe_tier_rule("A"), "校准分>=2 且 2+维确认")

    def test_summarize_strategy_results_tracks_eligible_days_and_exact_p_value(self):
        records = [
            {"date": "2026-03-01", "pool": 2, "hits": 1, "prec": 0.5},
            {"date": "2026-03-03", "pool": 3, "hits": 2, "prec": 2 / 3},
        ]

        summary = self.mod.summarize_strategy_results(records, eligible_days=4)

        self.assertEqual(summary["days"], 2)
        self.assertEqual(summary["eligible_days"], 4)
        self.assertAlmostEqual(summary["coverage"], 0.5)
        self.assertAlmostEqual(summary["avg_pool"], 2.5)
        self.assertEqual(summary["total_hits"], 3)
        self.assertEqual(summary["total_pool"], 5)
        self.assertAlmostEqual(summary["expected_hits"], 1.25)
        self.assertIn("p_value_exact", summary)
        self.assertGreaterEqual(summary["p_value_exact"], 0.0)
        self.assertLessEqual(summary["p_value_exact"], 1.0)


    # ── v6.3.0: normalize_rank_scores tiebreaker tests ──

    def test_normalize_rank_scores_no_tiebreaker_all_half(self):
        """Without tiebreaker, unseen numbers get 0.5 (old behavior preserved)."""
        scores = {5: 3.0, 50: 1.0}
        result = self.mod.normalize_rank_scores(scores)
        self.assertEqual(result[5], 1.0)  # highest ranked
        self.assertEqual(result[50], 0.0)  # lowest ranked
        self.assertEqual(result[1], 0.5)  # unseen → 0.5
        self.assertEqual(result[80], 0.5)

    def test_normalize_rank_scores_with_tiebreaker_breaks_ties(self):
        """With tiebreaker, unseen numbers spread across [-0.5, -0.01]."""
        scores = {5: 3.0, 50: 1.0}
        tb = {n: n / 80.0 for n in range(1, 81)}  # linear tiebreaker
        result = self.mod.normalize_rank_scores(scores, tiebreaker=tb)
        # Scored numbers still use rank normalization
        self.assertEqual(result[5], 1.0)
        self.assertEqual(result[50], 0.0)
        # Unseen numbers should NOT all be 0.5
        unseen_vals = [result[n] for n in range(1, 81) if n not in scores]
        self.assertFalse(all(v == 0.5 for v in unseen_vals))
        # All unseen values in [-0.5, -0.01] (below scored range)
        for v in unseen_vals:
            self.assertGreaterEqual(v, -0.5 - 1e-9)
            self.assertLessEqual(v, -0.01 + 1e-9)
        # All scored numbers rank above all unseen numbers
        min_scored = min(result[5], result[50])
        max_unseen = max(unseen_vals)
        self.assertGreater(min_scored, max_unseen,
            "Scored numbers must always rank above unseen")

    def test_normalize_rank_scores_tiebreaker_zone_balance(self):
        """Critical: sparse scores + tiebreaker must not bias toward zone 1-20."""
        scores = {12: 3.0, 33: 2.0, 55: 1.5, 70: 1.0}
        # Uniform-ish tiebreaker (simulating cross_family)
        import random
        rng = random.Random(42)
        tb = {n: rng.random() for n in range(1, 81)}
        result = self.mod.normalize_rank_scores(scores, tiebreaker=tb)
        # Sort by score descending, take top 20
        top20 = sorted(range(1, 81), key=lambda n: -result[n])[:20]
        zones = [0] * 4
        for n in top20:
            zones[(n - 1) // 20] += 1
        # No zone should have more than 10 of 20 (50%)
        for i, count in enumerate(zones):
            self.assertLessEqual(count, 10,
                f"Zone {i*20+1}-{(i+1)*20} has {count}/20 — bias detected")

    def test_normalize_rank_scores_empty_scores_with_tiebreaker(self):
        """Empty score_map + tiebreaker → all values in [0.25, 0.75]."""
        tb = {n: n for n in range(1, 81)}
        result = self.mod.normalize_rank_scores({}, tiebreaker=tb)
        self.assertEqual(len(result), 80)
        self.assertAlmostEqual(result[1], 0.25, places=3)
        self.assertAlmostEqual(result[80], 0.75, places=3)

    def test_normalize_rank_scores_identical_tiebreaker_values(self):
        """All tiebreaker values same → unseen all get same value, no division by zero."""
        scores = {10: 5.0}
        tb = {n: 0.3 for n in range(1, 81)}
        result = self.mod.normalize_rank_scores(scores, tiebreaker=tb)
        # All unseen should get identical value
        unseen_vals = {result[n] for n in range(1, 81) if n != 10}
        self.assertEqual(len(unseen_vals), 1, "All unseen should be identical")
        # Scored number (0.5) should rank ABOVE unseen (negative)
        self.assertGreater(result[10], list(unseen_vals)[0])

    def test_normalize_rank_scores_empty_all(self):
        """Empty scores + no tiebreaker → all 0.5."""
        result = self.mod.normalize_rank_scores({})
        self.assertTrue(all(v == 0.5 for v in result.values()))
        self.assertEqual(len(result), 80)


if __name__ == "__main__":
    unittest.main()
