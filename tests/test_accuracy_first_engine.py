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
        self.assertEqual(self.mod.TIER_RULES["S"]["min_calibrated"], 12)
        self.assertEqual(self.mod.TIER_RULES["S"]["min_confirmations"], 2)
        self.assertEqual(self.mod.describe_tier_rule("S"), "校准分>=12 且 2+维确认")
        self.assertEqual(self.mod.describe_tier_rule("A"), "校准分>=6 且 2+维确认")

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


if __name__ == "__main__":
    unittest.main()
