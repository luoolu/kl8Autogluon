#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
对照实验: nvw=2 + 正确known_covariates(仅2个)
================================================================
目的: 精确定位是nvw还是known_cov造成了信号崩塌
  - 如果nvw=2+正确known_cov ≈ 旧引擎 → known_cov bug影响不大, nvw是关键
  - 如果nvw=2+正确known_cov ≈ nvw=1 → known_cov bug才是旧引擎高精度的原因
  - 如果nvw=2+正确known_cov介于两者之间 → 两者都有影响

抽样: 20天均匀分布(足够做显著性判断, ~1.5h)
输出: experiments/nvw1_rebuild/predictions_nvw2_fixed/
"""

import os, sys, time, shutil
import pandas as pd
import numpy as np
from pathlib import Path

os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_FILE = PROJECT_ROOT / 'Data' / 'kl8_data.csv'
OUTPUT_DIR = Path(__file__).resolve().parent / 'predictions_nvw2_fixed'

sys.path.insert(0, str(PROJECT_ROOT))
from Tools.batch_backtest_expanded import (
    load_and_preprocess_for_date, prepare_ts_data_v2, prepare_future_cov
)

CONFIG = {
    'num_val_windows': 2,          # 保持nvw=2
    'known_covariates_names': ['_day_of_week', '_day_gap'],  # 修复: 仅2个known
    'preset': 'high_quality',
    'time_limit': 1800,
    'excluded_model_types': ['AutoETS', 'DynamicOptimizedTheta'],
    'quantile_levels': [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
}


def run_single(forecast_date_str, gpu_id=0):
    os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu_id)
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'

    output_dir = OUTPUT_DIR / forecast_date_str
    pred_file = output_dir / 'predictions.csv'

    if pred_file.exists():
        try:
            existing = pd.read_csv(pred_file)
            if len(existing) >= 80:
                return forecast_date_str, 'skipped', 0
        except Exception:
            pass

    start = time.time()
    try:
        from autogluon.timeseries import TimeSeriesPredictor

        df, target_cols = load_and_preprocess_for_date(str(DATA_FILE), forecast_date_str)
        if df is None or len(df) < 100:
            return forecast_date_str, f'skip_data({len(df) if df is not None else 0})', 0

        ts_data = prepare_ts_data_v2(df, target_cols)
        future_cov = prepare_future_cov(df, target_cols, forecast_date_str)

        model_dir = output_dir / 'ag_models'
        if model_dir.exists():
            shutil.rmtree(model_dir)

        predictor = TimeSeriesPredictor(
            prediction_length=1, path=str(model_dir), target='target',
            eval_metric='WQL',
            quantile_levels=CONFIG['quantile_levels'],
            known_covariates_names=CONFIG['known_covariates_names'],
            verbosity=0,
        )
        predictor.fit(
            train_data=ts_data, presets=CONFIG['preset'],
            time_limit=CONFIG['time_limit'],
            num_val_windows=CONFIG['num_val_windows'],
            excluded_model_types=CONFIG['excluded_model_types'],
        )

        leaderboard = predictor.leaderboard()
        model_names = leaderboard['model'].tolist()

        results = []
        timestamp = pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')
        for model_name in model_names:
            try:
                model_preds = predictor.predict(ts_data, model=model_name, known_covariates=future_cov)
                for quantile_col in model_preds.columns:
                    row_data = {'model': model_name, 'preset': CONFIG['preset'],
                                'timestamp': timestamp, 'quantile': quantile_col}
                    for i, target_col in enumerate(target_cols, 1):
                        try:
                            value = model_preds.loc[target_col, quantile_col].values[0]
                            row_data[f'number_{i}'] = round(value)
                        except (KeyError, IndexError):
                            row_data[f'number_{i}'] = np.nan
                    results.append(row_data)
            except Exception:
                continue

        if not results:
            return forecast_date_str, 'no_results', time.time() - start

        result_df = pd.DataFrame(results)
        number_cols = [f'number_{i}' for i in range(1, 21)]
        column_order = ['model', 'preset', 'timestamp', 'quantile'] + number_cols
        result_df = result_df[[c for c in column_order if c in result_df.columns]]
        os.makedirs(output_dir, exist_ok=True)
        result_df.to_csv(pred_file, index=False)
        leaderboard.to_csv(output_dir / 'leaderboard.csv', index=False)

        if model_dir.exists():
            shutil.rmtree(model_dir)

        elapsed = time.time() - start
        return forecast_date_str, f'ok({len(model_names)}m)', elapsed
    except Exception as e:
        model_dir = output_dir / 'ag_models'
        if model_dir.exists():
            shutil.rmtree(model_dir)
        return forecast_date_str, f'error: {str(e)[:120]}', time.time() - start


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--sample', type=int, default=20, help='Sample size')
    parser.add_argument('--full', action='store_true', help='Run all dates')
    args = parser.parse_args()

    # Get all dates from Forecasted/kl8/
    old_pred_dir = PROJECT_ROOT / 'Forecasted' / 'kl8'
    all_dates = sorted(d.name for d in old_pred_dir.iterdir()
                       if d.is_dir() and (d / 'predictions.csv').exists())

    if args.full:
        sample_dates = all_dates
    else:
        # Uniform sample
        step = max(1, len(all_dates) // args.sample)
        sample_dates = [all_dates[i] for i in range(0, len(all_dates), step)][:args.sample]

    print("=" * 70)
    print(f"对照实验: nvw=2 + 正确known_cov (仅2个)")
    print(f"  配置: nvw={CONFIG['num_val_windows']}, known_cov={CONFIG['known_covariates_names']}")
    print(f"  日期: {len(sample_dates)} 天 ({sample_dates[0]} ~ {sample_dates[-1]})")
    print(f"  输出: {OUTPUT_DIR}")
    print("=" * 70)

    # Skip completed
    remaining = []
    for d in sample_dates:
        pred_file = OUTPUT_DIR / d / 'predictions.csv'
        if pred_file.exists():
            try:
                if len(pd.read_csv(pred_file)) >= 80:
                    continue
            except Exception:
                pass
        remaining.append(d)

    print(f"待处理: {len(remaining)}, 已完成: {len(sample_dates) - len(remaining)}")
    est = len(remaining) * 7 / 60  # ~7min each with nvw=2
    print(f"预估时间: {est:.1f} 小时")
    print("-" * 70)

    for i, d in enumerate(remaining):
        date_str, status, elapsed = run_single(d)
        mins = elapsed / 60
        eta = (len(remaining) - i - 1) * elapsed / 60
        print(f"  [{i+1}/{len(remaining)}] {date_str}: {status} ({mins:.1f}m) [ETA: {eta:.0f}m]")

    print(f"\n完成! {len(sample_dates)} dates ready in {OUTPUT_DIR}")


if __name__ == '__main__':
    main()
