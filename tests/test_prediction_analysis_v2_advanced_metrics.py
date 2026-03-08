import unittest
import importlib.util
from pathlib import Path


def load_prediction_analysis_module():
    repo_root = Path(__file__).resolve().parents[1]
    candidate_paths = [
        repo_root / "Tools" / "prediction_analysis_v2.py",
        repo_root / "_archive" / "legacy_tools" / "prediction_analysis_v2.py",
    ]
    module_path = next((path for path in candidate_paths if path.exists()), None)
    if module_path is None:
        raise FileNotFoundError("prediction_analysis_v2.py not found in Tools/ or _archive/legacy_tools/")
    spec = importlib.util.spec_from_file_location("prediction_analysis_v2", module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestPredictionAnalysisAdvancedMetrics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = load_prediction_analysis_module()

    def test_summarize_backtest_exposes_empirical_tail_probabilities(self):
        daily_records = [
            {"hits": 8, "hit_rate": 0.40, "pool_size": 20},
            {"hits": 10, "hit_rate": 0.50, "pool_size": 20},
            {"hits": 12, "hit_rate": 0.60, "pool_size": 20},
            {"hits": 9, "hit_rate": 0.45, "pool_size": 20},
        ]

        summary = self.mod.summarize_backtest(daily_records)

        self.assertAlmostEqual(summary["empirical_p_ge_10"], 0.5)
        self.assertAlmostEqual(summary["empirical_p_ge_12"], 0.25)
        self.assertAlmostEqual(summary["empirical_p_ge_15"], 0.0)

    def test_compute_hit_tail_metrics_uses_at_least_semantics(self):
        metrics = self.mod.compute_hit_tail_metrics(20)

        expected_ge_10 = self.mod.compute_prob_exceeds_threshold(20, 9)
        expected_20_of_20 = self.mod.compute_prob_exceeds_threshold(20, 19)

        self.assertAlmostEqual(metrics["prob_ge_10"], expected_ge_10)
        self.assertAlmostEqual(metrics["prob_20_of_20"], expected_20_of_20)


if __name__ == "__main__":
    unittest.main()
