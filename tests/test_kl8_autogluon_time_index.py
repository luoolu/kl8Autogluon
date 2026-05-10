"""Tests that KL8 AutoGluon pipelines use issue numbers as their time axis."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[1]
KL8_PATH = REPO_ROOT / "kl8Forecasting" / "kl8_forecasting.py"
BATCH_PATH = REPO_ROOT / "Tools" / "batch_backtest_expanded.py"


def _load_kl8_module():
    spec = importlib.util.spec_from_file_location("kl8_forecasting", KL8_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_batch_module():
    spec = importlib.util.spec_from_file_location("batch_backtest_expanded", BATCH_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_kl8_csv(path: Path) -> None:
    rows = []
    for issue, date in ((2026111, "2026-05-01"), (2026112, "2026-05-02"), (2026113, "2026-05-03")):
        row = {"issue": issue, "date": date}
        for i in range(1, 21):
            row[f"num_{i}"] = i
        rows.append(row)
    pd.DataFrame(rows).to_csv(path, index=False)


def test_kl8_main_autogluon_uses_raw_issue_index(tmp_path) -> None:
    mod = _load_kl8_module()
    csv_path = tmp_path / "kl8.csv"
    _write_kl8_csv(csv_path)

    df, target_cols = mod.load_and_preprocess_data(csv_path)

    assert df["_ts_index"].tolist() == [2026111, 2026112, 2026113]
    future = mod.prepare_known_covariates_future(df, target_cols, prediction_length=1)
    future_ts = future.index.get_level_values("timestamp")
    assert {ts.value for ts in future_ts} == {2026114}


def test_kl8_batch_autogluon_uses_raw_issue_index(tmp_path) -> None:
    mod = _load_batch_module()
    csv_path = tmp_path / "kl8.csv"
    _write_kl8_csv(csv_path)

    df, target_cols = mod.load_and_preprocess_for_date(csv_path, "2026-05-04")

    assert df["_ts_index"].tolist() == [2026111, 2026112, 2026113]
    future = mod.prepare_future_cov(df, target_cols, "2026-05-04")
    future_ts = future.index.get_level_values("timestamp")
    assert {ts.value for ts in future_ts} == {2026114}
