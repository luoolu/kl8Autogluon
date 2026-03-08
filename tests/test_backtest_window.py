import tempfile
import unittest
import importlib.util
from pathlib import Path

import pandas as pd

from kl8Forecasting import backtest_window


def load_batch_backtest_module():
    module_path = Path(__file__).resolve().parents[1] / "Tools" / "batch_backtest_expanded.py"
    spec = importlib.util.spec_from_file_location("batch_backtest_expanded", module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestBacktestWindow(unittest.TestCase):
    def test_resolve_backtest_start_date_returns_latest_100th_date(self):
        df = pd.DataFrame({
            "date": pd.date_range("2025-01-01", periods=120, freq="D")
        })

        start = backtest_window.resolve_backtest_start_date(df, periods=100)

        self.assertEqual(start, "2025-01-21")

    def test_generate_backtest_dates_uses_recent_periods_when_start_date_missing(self):
        batch = load_batch_backtest_module()

        df = pd.DataFrame({
            "date": pd.date_range("2025-01-01", periods=6, freq="D"),
            "num_1": [1, 2, 3, 4, 5, 6],
        })

        with tempfile.TemporaryDirectory() as tmp_dir:
            csv_path = Path(tmp_dir) / "kl8_data.csv"
            df.to_csv(csv_path, index=False)

            dates = batch.generate_all_lottery_dates(str(csv_path), periods=4)

        self.assertEqual(
            dates,
            ["2025-01-03", "2025-01-04", "2025-01-05", "2025-01-06"],
        )


if __name__ == "__main__":
    unittest.main()
