#!/usr/bin/env python3
"""
SSQ + DLT 批量回测 — 生成多天predictions用于Grid Picks回测
=============================================================
对每个历史开奖日, 截断数据→训练→预测→保存
用较短time_limit加速 (红球600s, 蓝球/后区120s)

用法:
  python experiments/ssq_dlt_batch_backtest.py --lottery ssq --periods 30
  python experiments/ssq_dlt_batch_backtest.py --lottery dlt --periods 30
  python experiments/ssq_dlt_batch_backtest.py --lottery all --periods 30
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


def run_ssq_backtest(periods=30, time_limit_red=600, time_limit_blue=120):
    """SSQ批量回测"""
    from ssqForecasting.ssq_forecasting import (
        load_and_preprocess_data, prepare_timeseries_data,
        prepare_known_covariates_future, save_predictions
    )

    data_path = PROJECT_ROOT / 'Data' / 'ssq_data.csv'
    output_base = PROJECT_ROOT / 'Forecasted' / 'ssq'

    df_full, red_cols, blue_cols = load_and_preprocess_data(str(data_path))

    known_cov_names = ['_day_of_week', '_day_gap']
    red_past_covs = ['_red_sum', '_red_odd_count', '_red_zone_1', '_red_zone_2',
                     '_red_zone_3', '_red_consec', '_red_tail_entropy', '_red_sum_diff']
    blue_past_covs = ['_blue_odd', '_blue_zone']

    # Get last N draw dates
    all_dates = sorted(df_full['date'].unique())
    target_dates = all_dates[-periods:]

    print(f"SSQ 批量回测: {periods}期")
    print(f"日期范围: {target_dates[0]} ~ {target_dates[-1]}")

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
        if len(df_train) < 100:
            print(f"    SKIP: only {len(df_train)} periods")
            continue

        # Rebuild ts_index
        base_date = pd.Timestamp('2000-01-01')
        df_train['_ts_index'] = [base_date + pd.Timedelta(days=i) for i in range(len(df_train))]

        try:
            red_all_covs = known_cov_names + red_past_covs
            blue_all_covs = known_cov_names + blue_past_covs

            ts_red = prepare_timeseries_data(df_train, red_cols, red_all_covs)
            future_cov_red = prepare_known_covariates_future(df_train, red_cols, known_cov_names)

            ts_blue = prepare_timeseries_data(df_train, blue_cols, blue_all_covs)
            future_cov_blue = prepare_known_covariates_future(df_train, blue_cols, known_cov_names)

            from ssqForecasting.ssq_forecasting import train_and_predict

            preds_red, pred_red = train_and_predict(
                ts_red, future_cov_red, str(out_dir), 'red',
                known_cov_names, time_limit=time_limit_red, preset='high_quality'
            )

            preds_blue, pred_blue = train_and_predict(
                ts_blue, future_cov_blue, str(out_dir), 'blue',
                known_cov_names, time_limit=time_limit_blue, preset='high_quality'
            )

            save_predictions(
                preds_red, preds_blue,
                pred_red, pred_blue,
                target_str, str(out_dir), red_cols, blue_cols,
                'high_quality', ts_red, ts_blue,
                future_cov_red, future_cov_blue
            )
            print(f"    OK: {out_dir / 'predictions.csv'}")

        except Exception as e:
            print(f"    ERROR: {e}")
            import traceback
            traceback.print_exc()


def run_dlt_backtest(periods=30, time_limit_front=600, time_limit_back=120):
    """DLT批量回测"""
    from dltForecasting.dlt_forecasting import (
        load_and_preprocess_data, prepare_timeseries_data,
        prepare_known_covariates_future, save_predictions
    )

    data_path = PROJECT_ROOT / 'Data' / 'dlt_data.csv'
    output_base = PROJECT_ROOT / 'Forecasted' / 'dlt'

    df_full, front_cols, back_cols = load_and_preprocess_data(str(data_path))

    known_cov_names = ['_day_of_week', '_day_gap']
    front_past_covs = ['_front_sum', '_front_odd_count', '_front_zone_1', '_front_zone_2',
                       '_front_zone_3', '_front_consec', '_front_tail_entropy', '_front_sum_diff']
    back_past_covs = ['_back_odd', '_back_sum']

    all_dates = sorted(df_full['date'].unique())
    target_dates = all_dates[-periods:]

    print(f"DLT 批量回测: {periods}期")
    print(f"日期范围: {target_dates[0]} ~ {target_dates[-1]}")

    for di, target_date in enumerate(target_dates):
        target_str = pd.Timestamp(target_date).strftime('%Y-%m-%d')
        out_dir = output_base / target_str

        if (out_dir / 'predictions.csv').exists():
            print(f"  [{di+1}/{periods}] {target_str}: SKIP (exists)")
            continue

        print(f"  [{di+1}/{periods}] {target_str}: training...")
        os.makedirs(out_dir, exist_ok=True)

        df_train = df_full[df_full['date'] < target_date].copy()
        if len(df_train) < 100:
            print(f"    SKIP: only {len(df_train)} periods")
            continue

        base_date = pd.Timestamp('2000-01-01')
        df_train['_ts_index'] = [base_date + pd.Timedelta(days=i) for i in range(len(df_train))]

        try:
            front_all_covs = known_cov_names + front_past_covs
            back_all_covs = known_cov_names + back_past_covs

            ts_front = prepare_timeseries_data(df_train, front_cols, front_all_covs)
            future_cov_front = prepare_known_covariates_future(df_train, front_cols, known_cov_names)

            ts_back = prepare_timeseries_data(df_train, back_cols, back_all_covs)
            future_cov_back = prepare_known_covariates_future(df_train, back_cols, known_cov_names)

            from dltForecasting.dlt_forecasting import train_and_predict

            preds_front, pred_front = train_and_predict(
                ts_front, future_cov_front, str(out_dir), 'front',
                known_cov_names, time_limit=time_limit_front, preset='high_quality'
            )

            preds_back, pred_back = train_and_predict(
                ts_back, future_cov_back, str(out_dir), 'back',
                known_cov_names, time_limit=time_limit_back, preset='high_quality'
            )

            save_predictions(
                preds_front, preds_back,
                pred_front, pred_back,
                target_str, str(out_dir), front_cols, back_cols,
                'high_quality', ts_front, ts_back,
                future_cov_front, future_cov_back
            )
            print(f"    OK: {out_dir / 'predictions.csv'}")

        except Exception as e:
            print(f"    ERROR: {e}")
            import traceback
            traceback.print_exc()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='SSQ/DLT批量回测')
    parser.add_argument('--lottery', choices=['ssq', 'dlt', 'all'], default='all')
    parser.add_argument('--periods', type=int, default=30)
    parser.add_argument('--time-limit-main', type=int, default=600,
                       help='红球/前区训练时间(秒)')
    parser.add_argument('--time-limit-sub', type=int, default=120,
                       help='蓝球/后区训练时间(秒)')
    args = parser.parse_args()

    if args.lottery in ('ssq', 'all'):
        run_ssq_backtest(args.periods, args.time_limit_main, args.time_limit_sub)
    if args.lottery in ('dlt', 'all'):
        run_dlt_backtest(args.periods, args.time_limit_main, args.time_limit_sub)
