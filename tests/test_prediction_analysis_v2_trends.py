import unittest
from datetime import datetime, timedelta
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


class TestPredictionAnalysisTrends(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = load_prediction_analysis_module()

    def test_analyze_series_trend_improving(self):
        series = list(range(1, 21))
        result = self.mod.analyze_series_trend(series)
        self.assertEqual(result["trend"], "improving")
        self.assertGreater(result["slope"], 0)
        self.assertLess(result["p_value"], 0.05)

    def test_analyze_series_trend_declining(self):
        series = list(range(20, 0, -1))
        result = self.mod.analyze_series_trend(series)
        self.assertEqual(result["trend"], "declining")
        self.assertLess(result["slope"], 0)
        self.assertLess(result["p_value"], 0.05)

    def test_analyze_series_trend_insufficient(self):
        series = [1, 2, 3]
        result = self.mod.analyze_series_trend(series)
        self.assertEqual(result["trend"], "insufficient_data")

    def test_summarize_combo_trend_recent_change(self):
        start = datetime(2026, 1, 1)
        details = []
        for i in range(14):
            details.append({
                "date": start + timedelta(days=i),
                "hits": i + 1,
                "hit_rate": (i + 1) / 20.0
            })

        summary = self.mod.summarize_combo_trend(details, recent_window=7)
        self.assertEqual(summary["trend_hit_rate"], "improving")
        self.assertGreater(summary["recent_hit_rate"], summary["earlier_hit_rate"])
        self.assertGreater(summary["recent_hits"], summary["earlier_hits"])


if __name__ == "__main__":
    unittest.main()
