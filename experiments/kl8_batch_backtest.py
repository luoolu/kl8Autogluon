#!/usr/bin/env python3
"""
KL8 批量回测 — 生成多天predictions用于Grid Picks回测
====================================================
对每个历史开奖日, 截断数据→训练→预测→保存
使用较短time_limit加速 (600s vs 正式1800s)

用法:
  python experiments/kl8_batch_backtest.py --periods 200
  python experiments/kl8_batch_backtest.py --periods 200 --time-limit 600
"""
import os
import sys
import argparse
import pandas as pd
import numpy as np
from datetime import timedelta
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
os.environ['HF_HUB_OFFLINE'] = '1'

from autogluon.timeseries import TimeSeriesDataFrame, TimeSeriesPredictor
from kl8Forecasting.kl8_forecasting import (
    load_and_preprocess_data, prepare_timeseries_data,
    prepare_known_covariates_future, save_predictions
)


def run_kl8_backtest(periods=200, time_limit=600):
    """KL8批量回测"""
    data_path = PROJECT_ROOT / 'Data' / 'kl8_data.csv'
    output_base = PROJECT_ROOT / 'Forecasted' / 'kl8'

    df_full, target_cols = load_and_preprocess_data(str(data_path))

    known_cov_names = ['_day_of_week', '_day_gap']

    # Get last N draw dates
    all_dates = sorted(df_full['date'].unique())
    target_dates = all_dates[-periods:]

    print(f"KL8 批量回测: {periods}期")
    print(f"日期范围: {target_dates[0]} ~ {target_dates[-1]}")
    print(f"time_limit: {time_limit}s")

    for di, target_date in enumerate(target_dates):
        target_str = pd.Timestamp(target_date).strftime('%Y-%m-%d')
        out_dir = output_base / target_str

        if (out_dir / 'predictions.csv').exists():
            print(f"  [{di+1}/{periods}] {target_str}: SKIP (exists)")
            continue

        print(f"  [{di+1}/{periods}] {target_str}: training...")
        os.makedirs(out_dir, exist_ok=True)

        # Truncate data to before target_date
        df_train = df_full[df_full['date'] < target_date].copy()
        if len(df_train) < 200:
            print(f"    SKIP: only {len(df_train)} periods (need 200+)")
            continue

        # Rebuild ts_index
        base_date = pd.Timestamp('2000-01-01')
        df_train['_ts_index'] = [base_date + pd.Timedelta(days=i) for i in range(len(df_train))]

        try:
            ts_data = prepare_timeseries_data(df_train, target_cols)
            future_cov = prepare_known_covariates_future(df_train, target_cols, prediction_length=1)

            predictor = TimeSeriesPredictor(
                prediction_length=1,
                path=str(out_dir / 'ag_models'),
                target='target',
                eval_metric='WQL',
                quantile_levels=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
                known_covariates_names=known_cov_names,
            )

            predictor.fit(
                train_data=ts_data,
                presets='high_quality',
                time_limit=time_limit,
                num_val_windows=2,
                excluded_model_types=['AutoETS', 'DynamicOptimizedTheta'],
            )

            predictions = predictor.predict(ts_data, known_covariates=future_cov)

            save_predictions(predictions, predictor,
                           pd.Timestamp(target_date),
                           str(out_dir), target_cols,
                           'high_quality', ts_data, future_cov)

            print(f"    OK: {out_dir / 'predictions.csv'}")

        except Exception as e:
            print(f"    ERROR: {e}")
            import traceback
            traceback.print_exc()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='KL8 batch backtest')
    parser.add_argument('--periods', type=int, default=200)
    parser.add_argument('--time-limit', type=int, default=600)
    args = parser.parse_args()

    run_kl8_backtest(periods=args.periods, time_limit=args.time_limit)
