#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
模型训练端优化实验
==================

Phase 1: 新特征工程 (lag/滚动/跨序列)
Phase 2: TFT超参调优 (context_length/hidden_dim)
Phase 3: 训练配置 (time_limit/Chronos fine-tune)

对比基线: 当前v3.0 pipeline (WQL=-0.1068)
"""

import os
import sys
import time
import json
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import timedelta
from collections import Counter

os.environ['HF_HUB_OFFLINE'] = '1'

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / 'kl8Forecasting'))
from kl8_forecasting import load_and_preprocess_data

from autogluon.timeseries import TimeSeriesDataFrame, TimeSeriesPredictor


def build_ts_data(df, target_cols, cov_cols, known_cov_names):
    """构建TimeSeriesDataFrame"""
    records = []
    for col in target_cols:
        for _, row in df.iterrows():
            rec = {'item_id': col, 'timestamp': row['_ts_index'], 'target': row[col]}
            for cv in cov_cols:
                if cv in df.columns:
                    rec[cv] = float(row[cv])
            records.append(rec)
    ts_df = pd.DataFrame(records)
    ts_df = ts_df.sort_values(['item_id', 'timestamp']).reset_index(drop=True)
    for cv in cov_cols:
        if cv in ts_df.columns:
            ts_df[cv] = ts_df[cv].astype(float)
    return TimeSeriesDataFrame.from_data_frame(ts_df, id_column='item_id', timestamp_column='timestamp')


def build_future_cov(df, target_cols, known_cov_names):
    """构建未来协变量"""
    last_row = df.iloc[-1]
    last_ts = last_row['_ts_index']
    last_date = last_row['date']
    future_date = last_date + timedelta(days=1)
    future_ts = last_ts + pd.Timedelta(days=1)

    records = []
    for col in target_cols:
        rec = {'item_id': col, 'timestamp': future_ts}
        for kc in known_cov_names:
            if kc == '_day_of_week':
                rec[kc] = float(future_date.weekday())
            elif kc == '_day_gap':
                rec[kc] = 1.0
            else:
                rec[kc] = 0.0
        records.append(rec)
    future_df = pd.DataFrame(records)
    future_df = future_df.sort_values(['item_id', 'timestamp']).reset_index(drop=True)
    return TimeSeriesDataFrame.from_data_frame(future_df, id_column='item_id', timestamp_column='timestamp')


def add_lag_features(df, target_cols):
    """添加lag和滚动统计特征"""
    nums_array = df[target_cols].values.astype(int)

    # 每期20个号码的和值、标准差
    df['_sum'] = nums_array.sum(axis=1)
    df['_std'] = nums_array.std(axis=1)

    # lag差分
    df['_sum_lag1'] = df['_sum'].shift(1).fillna(df['_sum'].mean())
    df['_sum_lag2'] = df['_sum'].shift(2).fillna(df['_sum'].mean())
    df['_sum_diff'] = df['_sum'].diff().fillna(0)
    df['_sum_diff2'] = df['_sum'].diff().diff().fillna(0)  # 二阶差分

    # 滚动统计
    df['_sum_ma5'] = df['_sum'].rolling(5, min_periods=1).mean()
    df['_sum_ma10'] = df['_sum'].rolling(10, min_periods=1).mean()
    df['_sum_std5'] = df['_sum'].rolling(5, min_periods=1).std().fillna(0)

    # span (num_20 - num_1)
    df['_span'] = nums_array[:, -1] - nums_array[:, 0]
    df['_span_ma5'] = df['_span'].rolling(5, min_periods=1).mean()

    # 奇数个数
    df['_odd_count'] = np.sum(nums_array % 2 == 1, axis=1)
    df['_odd_diff'] = df['_odd_count'].diff().fillna(0)

    # 区间分布
    for z in range(4):
        lo, hi = z * 20 + 1, (z + 1) * 20
        df[f'_zone_{z+1}'] = np.sum((nums_array >= lo) & (nums_array <= hi), axis=1)

    # 连号
    def count_consecutive(row_nums):
        s = sorted(row_nums)
        return sum(1 for i in range(len(s) - 1) if s[i + 1] - s[i] == 1)
    df['_consec'] = [count_consecutive(nums_array[i]) for i in range(len(nums_array))]

    # 尾号熵
    def tail_entropy(row_nums):
        tails = [n % 10 for n in row_nums]
        freq = Counter(tails)
        total = sum(freq.values())
        return -sum((f / total) * np.log2(f / total + 1e-10) for f in freq.values())
    df['_tail_entropy'] = [tail_entropy(nums_array[i]) for i in range(len(nums_array))]

    # 日期特征
    df['_day_of_week'] = df['date'].dt.dayofweek
    df['_day_gap'] = df['date'].diff().dt.days.fillna(1).astype(int).clip(1, 15)

    return df


def run_experiment(df, target_cols, config, output_dir):
    """运行单个实验"""
    name = config['name']
    print(f"\n{'='*60}")
    print(f"  实验: {name}")
    print(f"{'='*60}")

    exp_dir = output_dir / name.replace(' ', '_').replace('+', 'plus')
    os.makedirs(exp_dir, exist_ok=True)

    cov_cols = config['cov_cols']
    known_cov = config['known_cov']

    ts_data = build_ts_data(df, target_cols, cov_cols, known_cov)
    future_cov = build_future_cov(df, target_cols, known_cov)

    t0 = time.time()

    predictor = TimeSeriesPredictor(
        prediction_length=1,
        path=str(exp_dir / 'ag_models'),
        target='target',
        eval_metric='WQL',
        quantile_levels=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
        known_covariates_names=known_cov,
    )

    fit_kwargs = {
        'train_data': ts_data,
        'presets': config.get('preset', 'high_quality'),
        'time_limit': config.get('time_limit', 1800),
        'num_val_windows': 2,
        'excluded_model_types': ['AutoETS', 'DynamicOptimizedTheta'],
    }

    if 'hyperparameters' in config:
        fit_kwargs['hyperparameters'] = config['hyperparameters']

    predictor.fit(**fit_kwargs)
    train_time = time.time() - t0

    # 排行榜
    leaderboard = predictor.leaderboard(ts_data)
    best_model = leaderboard.iloc[0]['model']
    best_wql = float(leaderboard.iloc[0]['score_test'])

    print(f"\n排行榜 ({name}):")
    print(leaderboard[['model', 'score_test', 'fit_time_marginal']].to_string())

    # 特征重要性
    fi = None
    try:
        fi = predictor.feature_importance(ts_data, num_iterations=3)
        print(f"\n特征重要性:")
        print(fi[['importance']].head(15).to_string())
    except Exception as e:
        print(f"  FI跳过: {e}")

    result = {
        'name': name,
        'best_wql': best_wql,
        'best_model': best_model,
        'train_time': round(train_time, 1),
        'n_covariates': len(cov_cols),
        'leaderboard': leaderboard[['model', 'score_test']].to_dict('records'),
    }
    if fi is not None:
        result['feature_importance'] = fi['importance'].head(15).to_dict()

    with open(exp_dir / 'result.json', 'w') as f:
        json.dump(result, f, indent=2, default=str)

    print(f"\n  ✓ {name}: WQL={best_wql:.4f}, time={train_time:.0f}s, best={best_model}")
    return result


def main():
    print("=" * 70)
    print("  模型训练端优化实验")
    print("=" * 70)

    data_path = str(PROJECT_ROOT / 'Data' / 'kl8_data.csv')
    output_dir = PROJECT_ROOT / 'Forecasted' / 'kl8_training_opt_exp'
    os.makedirs(output_dir, exist_ok=True)

    # 加载数据
    df, target_cols = load_and_preprocess_data(data_path)
    print(f"数据: {len(df)} 期")

    # 添加增强特征
    df = add_lag_features(df, target_cols)

    # 基线协变量
    base_cov = ['_sum', '_odd_count', '_zone_1', '_zone_2', '_zone_3', '_zone_4',
                '_consec', '_tail_entropy', '_day_of_week', '_day_gap', '_sum_diff']
    base_known = ['_day_of_week', '_day_gap']

    # 增强协变量
    enhanced_cov = base_cov + ['_sum_lag1', '_sum_lag2', '_sum_diff2',
                                '_sum_ma5', '_sum_ma10', '_sum_std5',
                                '_span', '_span_ma5', '_odd_diff', '_std']
    # 注意: lag/rolling特征都是past_covariates

    experiments = [
        # --- 基线 ---
        {
            'name': '01_baseline',
            'cov_cols': base_cov,
            'known_cov': base_known,
            'time_limit': 1800,
        },

        # --- Phase 1: 新特征 ---
        {
            'name': '02_enhanced_features',
            'cov_cols': enhanced_cov,
            'known_cov': base_known,
            'time_limit': 1800,
        },
        {
            'name': '03_minimal_features',
            'cov_cols': ['_day_of_week', '_day_gap'],  # 只保留known, 无past
            'known_cov': ['_day_of_week', '_day_gap'],
            'time_limit': 1800,
        },

        # --- Phase 2: TFT超参 ---
        {
            'name': '04_tft_context128',
            'cov_cols': base_cov,
            'known_cov': base_known,
            'time_limit': 1800,
            'hyperparameters': {
                'SeasonalNaive': {},
                'RecursiveTabular': {},
                'DirectTabular': {},
                'TemporalFusionTransformer': {'context_length': 128},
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
            },
        },
        {
            'name': '05_tft_large',
            'cov_cols': base_cov,
            'known_cov': base_known,
            'time_limit': 1800,
            'hyperparameters': {
                'SeasonalNaive': {},
                'RecursiveTabular': {},
                'DirectTabular': {},
                'TemporalFusionTransformer': {
                    'context_length': 128,
                    'hidden_dim': 64,
                    'variable_dim': 64,
                },
                'DeepAR': {'context_length': 128},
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
            },
        },

        # --- Phase 3: 训练配置 ---
        {
            'name': '06_time3600',
            'cov_cols': base_cov,
            'known_cov': base_known,
            'time_limit': 3600,
        },
        {
            'name': '07_enhanced_plus_tft_large',
            'cov_cols': enhanced_cov,
            'known_cov': base_known,
            'time_limit': 2400,
            'hyperparameters': {
                'SeasonalNaive': {},
                'RecursiveTabular': {},
                'DirectTabular': {},
                'TemporalFusionTransformer': {
                    'context_length': 128,
                    'hidden_dim': 64,
                    'variable_dim': 64,
                },
                'DeepAR': {'context_length': 128},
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
            },
        },
    ]

    results = []
    for i, config in enumerate(experiments):
        print(f"\n\n{'#'*60}")
        print(f"  实验 {i+1}/{len(experiments)}: {config['name']}")
        print(f"{'#'*60}")
        try:
            result = run_experiment(df, target_cols, config, output_dir)
            results.append(result)
        except Exception as e:
            print(f"\n  ✗ {config['name']} 失败: {e}")
            import traceback
            traceback.print_exc()
            results.append({'name': config['name'], 'error': str(e)})

    # === 汇总 ===
    print("\n\n" + "=" * 70)
    print("  汇总: 训练配置对比")
    print("=" * 70)

    valid = [r for r in results if 'error' not in r]
    valid.sort(key=lambda x: x['best_wql'])

    baseline_wql = None
    print(f"\n{'排名':>4s}  {'配置':>30s}  {'特征数':>6s}  {'WQL':>10s}  {'vs基线':>10s}  {'时间':>8s}  {'最佳模型':>25s}")
    print("-" * 105)
    for rank, r in enumerate(valid, 1):
        if '01_baseline' in r['name']:
            baseline_wql = r['best_wql']
        diff = f"({r['best_wql'] - baseline_wql:+.4f})" if baseline_wql and '01_baseline' not in r['name'] else ""
        print(f"{rank:>4d}  {r['name']:>30s}  {r.get('n_covariates', '?'):>6}  {r['best_wql']:>10.4f}  "
              f"{diff:>10s}  {r['train_time']:>7.0f}s  {r['best_model']:>25s}")

    errors = [r for r in results if 'error' in r]
    if errors:
        print("\n失败:")
        for r in errors:
            print(f"  {r['name']}: {r['error']}")

    # 保存
    results_path = output_dir / 'all_results.json'
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2, default=str)

    report_path = output_dir / 'EXPERIMENT_REPORT.md'
    with open(report_path, 'w') as f:
        f.write("# 模型训练端优化实验报告\n\n")
        f.write(f"日期: {pd.Timestamp.now().strftime('%Y-%m-%d')}\n\n")
        f.write("## 结果\n\n")
        f.write("| 排名 | 配置 | 特征数 | WQL | vs基线 | 训练时间 | 最佳模型 |\n")
        f.write("|------|------|--------|-----|--------|---------|--------|\n")
        for rank, r in enumerate(valid, 1):
            diff = f"{r['best_wql'] - baseline_wql:+.4f}" if baseline_wql and '01_baseline' not in r['name'] else "-"
            f.write(f"| {rank} | {r['name']} | {r.get('n_covariates', '?')} | "
                    f"{r['best_wql']:.4f} | {diff} | {r['train_time']:.0f}s | {r['best_model']} |\n")

    print(f"\n结果已保存: {results_path}")
    print(f"报告已保存: {report_path}")


if __name__ == '__main__':
    main()
