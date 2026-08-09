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
    for issue, date in (
        (2026111, "2026-05-01"),
        (2026112, "2026-05-02"),
        (2026113, "2026-05-03"),
    ):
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

    # 时间轴来自 issue 顺序（不是 date），期号原值保留在 _issue 里
    assert df["_issue"].tolist() == [2026111, 2026112, 2026113]
    assert df["_ts_index"].tolist() == [0, 1, 2]
    future = mod.prepare_known_covariates_future(df, target_cols, prediction_length=1)
    future_ts = future.index.get_level_values("timestamp")
    assert {ts.value for ts in future_ts} == {3}


def test_kl8_batch_autogluon_uses_raw_issue_index(tmp_path) -> None:
    mod = _load_batch_module()
    csv_path = tmp_path / "kl8.csv"
    _write_kl8_csv(csv_path)

    df, target_cols = mod.load_and_preprocess_for_date(csv_path, "2026-05-04")

    assert df["_issue"].tolist() == [2026111, 2026112, 2026113]
    assert df["_ts_index"].tolist() == [0, 1, 2]
    future = mod.prepare_future_cov(df, target_cols, "2026-05-04")
    future_ts = future.index.get_level_values("timestamp")
    assert {ts.value for ts in future_ts} == {3}


def _write_kl8_csv_across_year(path: Path) -> None:
    """跨年数据：期号从 2025xxx 跳到 2026001，正是触发 NaN 膨胀的形状。"""
    rows = []
    spec = [
        (2025362, "2025-12-29"),
        (2025363, "2025-12-30"),
        (2025364, "2025-12-31"),
        (2026001, "2026-01-01"),
        (2026002, "2026-01-02"),
    ]
    for offset, (issue, date) in enumerate(spec):
        row = {"issue": issue, "date": date}
        for i in range(1, 21):
            row[f"num_{i}"] = ((i + offset) % 80) + 1
        rows.append(row)
    pd.DataFrame(rows).to_csv(path, index=False)


def test_year_boundary_does_not_inflate_axis_with_nans(tmp_path) -> None:
    """回归测试：期号跨年跳变不得让 AutoGluon 把时间轴补成 NaN。

    期号原值当时间戳 + ``freq='ns'`` 时，AutoGluon 会在
    ``predictor.py`` 的 ``convert_frequency`` 分支把 2025364 -> 2026001
    这段缺口补成 ~637 行空数据。真实生产数据里这让 2031 期变成 6210 步、
    67.3% 的 target 是 NaN。
    """
    from autogluon.timeseries import TimeSeriesDataFrame

    mod = _load_kl8_module()
    csv_path = tmp_path / "kl8_year.csv"
    _write_kl8_csv_across_year(csv_path)

    df, target_cols = mod.load_and_preprocess_data(csv_path)
    ts_data = mod.prepare_timeseries_data(df, target_cols)

    n_draws = len(df)
    assert n_draws == 5

    # 每条序列的步数必须等于真实开奖期数，不多一步
    assert len(ts_data) == n_draws * len(target_cols)

    # 关键断言：按 predictor 用的 freq='ns' 重采样后不产生任何空行
    resampled: TimeSeriesDataFrame = ts_data.convert_frequency(freq="ns")
    assert len(resampled) == len(ts_data)
    assert not resampled["target"].isna().any()
