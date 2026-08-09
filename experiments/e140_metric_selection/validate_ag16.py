#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""E140: 在独立 venv 里验证 kl8 管线能否直接跑在 AutoGluon 1.6.1 上。

目的不是换生产（主 venv 留 1.5.0），而是给"以后要不要升"攒证据：
  1. API 兼容性：现有 kl8_forecasting.py 的数据准备/predictor 参数在 1.6 下能否原样跑
  2. 新指标：MQL / MAEB / WAPEB / BIAS 能否正常评分（1.5 里没有）
  3. 分位扇面校准诊断在 1.6 下是否可用

用短 time_limit + 独立输出目录，不碰 Forecasted/ 下的当日报表。
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def load_kl8_module():
    path = REPO / "kl8Forecasting" / "kl8_forecasting.py"
    spec = importlib.util.spec_from_file_location("kl8_forecasting", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--time-limit", type=int, default=600)
    parser.add_argument("--preset", default="high_quality")
    parser.add_argument("--calib-cutoffs", type=int, default=10)
    args = parser.parse_args()

    import autogluon.timeseries as agts
    from autogluon.timeseries import TimeSeriesPredictor
    from autogluon.timeseries.metrics import AVAILABLE_METRICS

    print(f"AutoGluon TimeSeries {agts.__version__}")
    print(f"可用 metric: {sorted(AVAILABLE_METRICS)}\n")

    mod = load_kl8_module()

    print("[1/4] 数据准备（复用生产代码路径）...")
    df, target_cols = mod.load_and_preprocess_data(str(REPO / "Data" / "kl8_data.csv"))
    ts_data = mod.prepare_timeseries_data(df, target_cols)
    future_cov = mod.prepare_known_covariates_future(df, target_cols, 1)

    # 关键兼容性断言：1.6 的 convert_frequency 也不该补出空行
    resampled = ts_data.convert_frequency(freq="ns")
    nan_frac = float(resampled["target"].isna().mean())
    print(f"  freq='ns' 重采样后 NaN 比例: {nan_frac:.4f}  (期望 0.0000)")
    assert nan_frac == 0.0, "1.6 下时间轴仍被补空，修复未生效"

    with tempfile.TemporaryDirectory(prefix="ag16_kl8_") as tmpdir:
        print(f"\n[2/4] 训练 (preset={args.preset}, time_limit={args.time_limit}s)...")
        predictor = TimeSeriesPredictor(
            prediction_length=1,
            path=str(Path(tmpdir) / "ag_models"),
            target="target",
            eval_metric="SQL",
            eval_metric_seasonal_period=1,
            quantile_levels=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
            known_covariates_names=["_day_of_week", "_day_gap"],
            freq="ns",
        )
        predictor.fit(
            train_data=ts_data,
            presets=args.preset,
            time_limit=args.time_limit,
            num_val_windows=2,
        )

        print("\n[3/4] 排行榜:")
        lb = predictor.leaderboard(ts_data)
        print(lb.to_string())

        print("\n[4/4] 诊断（含 1.6 新指标 MQL/MAEB/WAPEB/BIAS）...")
        diag = mod.report_forecast_diagnostics(
            predictor, ts_data, tmpdir, n_cutoffs=args.calib_cutoffs
        )

        preds = predictor.predict(ts_data, known_covariates=future_cov)
        print(f"\n预测形状: {preds.shape}, 列: {list(preds.columns)}")

        print("\n=== 结论 ===")
        print(
            f"  API 兼容: 生产数据准备 + predictor 参数在 {agts.__version__} 下原样可跑"
        )
        got = sorted(diag.get("metrics", {}))
        print(f"  可评分指标: {got}")
        new_ones = [m for m in ("MQL", "MAEB", "WAPEB", "BIAS") if m in got]
        print(f"  1.6 新指标可用: {new_ones}")
        cal = diag.get("calibration", {})
        if cal:
            print(
                f"  分位校准平均绝对偏差: {cal.get('mean_abs_deviation', float('nan')):.1%}"
            )

    return 0


if __name__ == "__main__":
    sys.exit(main())
