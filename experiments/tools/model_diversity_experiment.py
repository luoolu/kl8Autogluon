#!/usr/bin/env python3
"""
模型多样性实验 — 添加新模型提升ensemble多样性
=============================================

安全实验: 在隔离目录生成predictions, 用引擎跑回测验证
只有S★+p2 >= 47.7% 才采用

实验组:
  A: 当前8模型 (baseline)
  B: +PatchTST +DLinear (轻量DL补充)
  C: +TiDE +WaveNet (重量DL补充)
  D: +PatchTST +DLinear +TiDE +WaveNet (全DL)
  E: +PerStepTabular (ML补充)
"""

import os
import sys
import time
import json
import shutil
import numpy as np
import pandas as pd
from pathlib import Path
from collections import Counter

os.environ['HF_HUB_OFFLINE'] = '1'

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT / 'kl8Forecasting'))
from kl8_forecasting import load_and_preprocess_data, prepare_timeseries_data, prepare_known_covariates_future

from autogluon.timeseries import TimeSeriesDataFrame, TimeSeriesPredictor


def run_config(ts_data, future_cov, config, output_dir):
    """训练一组模型配置并保存predictions"""
    name = config['name']
    print(f"\n{'='*60}")
    print(f"  {name}")
    print(f"{'='*60}")

    exp_dir = output_dir / name
    os.makedirs(exp_dir, exist_ok=True)
    model_dir = exp_dir / 'ag_models'
    if model_dir.exists():
        shutil.rmtree(model_dir)

    t0 = time.time()

    predictor = TimeSeriesPredictor(
        prediction_length=1,
        path=str(model_dir),
        target='target',
        eval_metric='WQL',
        quantile_levels=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
        known_covariates_names=['_day_of_week', '_day_gap'],
        verbosity=1,
    )

    predictor.fit(
        train_data=ts_data,
        time_limit=config.get('time_limit', 1800),
        num_val_windows=2,
        hyperparameters=config['hyperparameters'],
    )

    train_time = time.time() - t0

    # 排行榜
    leaderboard = predictor.leaderboard(ts_data)
    print(f"\n排行榜:")
    print(leaderboard[['model', 'score_test']].to_string())

    # 生成predictions.csv (与kl8_forecasting格式一致)
    model_names = leaderboard['model'].tolist()
    target_cols = [f'num_{i}' for i in range(1, 21)]
    results = []
    timestamp = pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')

    for model_name in model_names:
        try:
            preds = predictor.predict(ts_data, model=model_name, known_covariates=future_cov)
            for qcol in preds.columns:
                row_data = {'model': model_name, 'preset': 'custom',
                           'timestamp': timestamp, 'quantile': qcol}
                for i, tcol in enumerate(target_cols, 1):
                    try:
                        value = preds.loc[tcol, qcol].values[0]
                        row_data[f'number_{i}'] = round(value)
                    except (KeyError, IndexError):
                        row_data[f'number_{i}'] = np.nan
                results.append(row_data)
        except Exception as e:
            print(f"  Skip {model_name}: {e}")

    result_df = pd.DataFrame(results)
    number_cols = [f'number_{i}' for i in range(1, 21)]
    column_order = ['model', 'preset', 'timestamp', 'quantile'] + number_cols
    result_df = result_df[column_order]

    pred_file = exp_dir / 'predictions.csv'
    result_df.to_csv(pred_file, index=False)

    # 清理模型(节省空间)
    if model_dir.exists():
        shutil.rmtree(model_dir)

    n_models = len(model_names)
    best = leaderboard.iloc[0]
    print(f"\n  Done: {n_models} models, {train_time:.0f}s, best={best['model']} WQL={best['score_test']:.4f}")

    return {
        'name': name,
        'n_models': n_models,
        'train_time': round(train_time),
        'best_model': best['model'],
        'best_wql': float(best['score_test']),
        'models': model_names,
    }


def main():
    print("=" * 60)
    print("  模型多样性实验")
    print("=" * 60)

    data_path = str(PROJECT_ROOT / 'Data' / 'kl8_data.csv')
    output_dir = PROJECT_ROOT / 'experiments' / 'model_diversity'
    os.makedirs(output_dir, exist_ok=True)

    df, target_cols = load_and_preprocess_data(data_path)
    ts_data = prepare_timeseries_data(df, target_cols)
    future_cov = prepare_known_covariates_future(df, target_cols, 1)
    print(f"数据: {len(df)} 期")

    # 基线(当前high_quality default)
    base_models = {
        'SeasonalNaive': {},
        'RecursiveTabular': {},
        'DirectTabular': {},
        'TemporalFusionTransformer': {},
        'DeepAR': {},
        'Chronos2': [
            {},
            {'ag_args': {'name_suffix': 'SmallFineTuned'},
             'model_path': 'autogluon/chronos-2-small',
             'fine_tune': True, 'eval_during_fine_tune': True},
        ],
        'Chronos': {
            'ag_args': {'name_suffix': 'WithRegressor'},
            'model_path': 'bolt_small',
            'target_scaler': 'standard',
            'covariate_regressor': {'model_name': 'CAT', 'model_hyperparameters': {'iterations': 1000}},
        },
    }

    configs = [
        {
            'name': 'A_baseline_8models',
            'hyperparameters': base_models,
            'time_limit': 1800,
        },
        {
            'name': 'B_plus_light_dl',
            'hyperparameters': {
                **base_models,
                'PatchTST': {},
                'DLinear': {},
            },
            'time_limit': 2400,
        },
        {
            'name': 'C_plus_heavy_dl',
            'hyperparameters': {
                **base_models,
                'TiDE': {},
                'WaveNet': {},
            },
            'time_limit': 2400,
        },
        {
            'name': 'D_all_dl',
            'hyperparameters': {
                **base_models,
                'PatchTST': {},
                'DLinear': {},
                'TiDE': {},
                'WaveNet': {},
            },
            'time_limit': 3000,
        },
        {
            'name': 'E_plus_perstep',
            'hyperparameters': {
                **base_models,
                'PerStepTabular': {},
            },
            'time_limit': 2000,
        },
    ]

    results = []
    for config in configs:
        try:
            r = run_config(ts_data, future_cov, config, output_dir)
            results.append(r)
        except Exception as e:
            print(f"\n  FAILED: {config['name']}: {e}")
            import traceback
            traceback.print_exc()
            results.append({'name': config['name'], 'error': str(e)})

    # 汇总
    print("\n" + "=" * 60)
    print("  汇总")
    print("=" * 60)
    for r in results:
        if 'error' in r:
            print(f"  {r['name']}: FAILED - {r['error']}")
        else:
            print(f"  {r['name']}: {r['n_models']}模型, {r['train_time']}s, "
                  f"best={r['best_model']} WQL={r['best_wql']:.4f}")

    with open(output_dir / 'results.json', 'w') as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\n结果: {output_dir / 'results.json'}")
    print(f"Predictions: {output_dir}/*/predictions.csv")
    print("\n下一步: 用引擎对每组predictions跑回测验证S★+p2精度")


if __name__ == '__main__':
    main()
