#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
日期特征扩展实验 — Known Covariates Enhancement
================================================

当前known_covariates仅2个: _day_of_week, _day_gap
候选扩展特征(全部可提前知道):
  公历: day_of_month, week_of_month, day_of_year, week_of_year, month, quarter, is_month_end
  农历: lunar_month, lunar_day, lunar_phase(朔望), is_lunar_holiday_proximity
  其他: is_weekend(已由dow覆盖), days_since_holiday

实验方法:
  1. 先做独立相关性分析 — 每个特征与命中率的关系
  2. 再做AutoGluon训练对比 — 特征组合vs基线
"""

import os
import sys
import json
import time
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime, timedelta, date
from collections import Counter, defaultdict
from scipy import stats as sp_stats

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / 'Data' / 'kl8_data.csv'
PRED_DIR = PROJECT_ROOT / 'Forecasted' / 'kl8'

os.environ['HF_HUB_OFFLINE'] = '1'


def compute_all_date_features(dates_series):
    """为日期序列计算所有候选日期特征"""
    from lunardate import LunarDate

    features = pd.DataFrame(index=dates_series.index)

    # === 公历特征 ===
    features['_day_of_week'] = dates_series.dt.dayofweek  # 0-6, 当前已有
    features['_day_of_month'] = dates_series.dt.day  # 1-31
    features['_week_of_month'] = (dates_series.dt.day - 1) // 7  # 0-4
    features['_day_of_year'] = dates_series.dt.dayofyear  # 1-366
    features['_week_of_year'] = dates_series.dt.isocalendar().week.astype(int)  # 1-53
    features['_month'] = dates_series.dt.month  # 1-12
    features['_quarter'] = dates_series.dt.quarter  # 1-4
    features['_is_month_start_5'] = (dates_series.dt.day <= 5).astype(int)  # 月初5天
    features['_is_month_end_5'] = (dates_series.dt.day >= 26).astype(int)  # 月末5天
    features['_is_weekend'] = (dates_series.dt.dayofweek >= 5).astype(int)

    # === 农历特征 ===
    lunar_months = []
    lunar_days = []
    lunar_phases = []  # 0=朔(初一), 7=上弦, 15=望(满月), 22=下弦

    for d in dates_series:
        try:
            ld = LunarDate.fromSolarDate(d.year, d.month, d.day)
            lunar_months.append(ld.month)
            lunar_days.append(ld.day)
            # 月相: 初一=0, 十五=15, 用lunar_day近似
            lunar_phases.append(ld.day)
        except Exception:
            lunar_months.append(0)
            lunar_days.append(0)
            lunar_phases.append(0)

    features['_lunar_month'] = lunar_months
    features['_lunar_day'] = lunar_days
    features['_lunar_phase_bin'] = pd.cut(
        pd.Series(lunar_phases),
        bins=[0, 7, 15, 22, 30],
        labels=[0, 1, 2, 3],
        include_lowest=True
    ).astype(float).fillna(0).astype(int).values

    # 农历节气proximity: 初一/十五 ±2天
    features['_near_lunar_1_15'] = [
        1 if (ld <= 2 or abs(ld - 15) <= 2) else 0
        for ld in lunar_days
    ]

    # === 间隔/周期特征 ===
    features['_day_gap'] = dates_series.diff().dt.days.fillna(1).astype(int).clip(1, 15)

    # 距最近休市结束的天数 (gap>2后的累计开奖天数)
    gaps = dates_series.diff().dt.days.fillna(1)
    days_since_holiday = []
    count = 0
    for g in gaps:
        if g > 2:
            count = 0
        else:
            count += 1
        days_since_holiday.append(min(count, 30))
    features['_days_since_holiday'] = days_since_holiday

    return features


def experiment_1_correlation(df, target_cols, features):
    """实验1: 每个日期特征与号码命中率的独立相关性"""
    print("\n" + "=" * 70)
    print("  实验1: 日期特征与命中率的独立相关性")
    print("=" * 70)

    # 对每个号码每天,计算当天是否出现
    # 然后看日期特征值与命中率的关系
    results = {}

    for feat_name in features.columns:
        feat_vals = features[feat_name].values
        unique_vals = sorted(set(feat_vals))

        if len(unique_vals) > 20:
            # 连续特征: 分5桶
            try:
                feat_bins = pd.qcut(feat_vals, 5, duplicates='drop')
            except ValueError:
                continue
            bucket_groups = {}
            for i, b in enumerate(feat_bins):
                key = str(b)
                if key not in bucket_groups:
                    bucket_groups[key] = []
                bucket_groups[key].append(i)
        else:
            # 离散特征: 按值分组
            bucket_groups = defaultdict(list)
            for i, v in enumerate(feat_vals):
                bucket_groups[v].append(i)

        # 对每个桶计算平均命中率
        bucket_rates = {}
        for bucket, indices in bucket_groups.items():
            hits = 0
            total = 0
            for idx in indices:
                if idx >= len(df):
                    continue
                row = df.iloc[idx]
                drawn = set(int(row[c]) for c in target_cols)
                # 对所有80个号码计算命中率
                hits += len(drawn)
                total += 80
            if total > 0:
                bucket_rates[bucket] = hits / total

        if len(bucket_rates) < 2:
            continue

        # 计算桶间命中率的方差(越大=特征越有区分力)
        rates = list(bucket_rates.values())
        rate_range = max(rates) - min(rates)
        rate_std = np.std(rates)

        # 简单相关: 特征值与每个号码命中的point-biserial
        # 用每天的总命中率vs特征值的相关
        daily_hit_rates = []
        for i in range(len(df)):
            if i >= len(features):
                break
            row = df.iloc[i]
            drawn = set(int(row[c]) for c in target_cols)
            daily_hit_rates.append(len(drawn) / 80)

        feat_trimmed = feat_vals[:len(daily_hit_rates)]
        if len(set(feat_trimmed)) > 1:
            corr, pval = sp_stats.pearsonr(feat_trimmed, daily_hit_rates)
        else:
            corr, pval = 0, 1

        results[feat_name] = {
            'rate_range': rate_range,
            'rate_std': rate_std,
            'corr': corr,
            'p_value': pval,
            'n_buckets': len(bucket_rates),
            'bucket_rates': {str(k): round(v, 4) for k, v in bucket_rates.items()},
        }

    # 打印结果
    print(f"\n{'特征':>25s}  {'相关系数':>8s}  {'p值':>10s}  {'桶间极差':>8s}  {'桶间std':>8s}  {'有效':>6s}")
    print("-" * 75)

    for feat in sorted(results.keys(), key=lambda x: -abs(results[x]['corr'])):
        r = results[feat]
        sig = "✓" if r['p_value'] < 0.05 else ""
        print(f"{feat:>25s}  {r['corr']:>+8.4f}  {r['p_value']:>10.4f}  {r['rate_range']:>8.4f}  {r['rate_std']:>8.4f}  {sig:>6s}")

    return results


def experiment_2_per_number_analysis(df, target_cols, features):
    """实验2: 对每个号码分别分析日期特征的影响"""
    print("\n" + "=" * 70)
    print("  实验2: 日期特征对特定号码的差异化影响")
    print("=" * 70)

    # 选几个代表性特征
    test_features = ['_day_of_week', '_day_of_month', '_month', '_lunar_day',
                     '_lunar_phase_bin', '_week_of_year', '_near_lunar_1_15',
                     '_is_month_start_5', '_is_month_end_5', '_days_since_holiday']

    significant_findings = []

    for feat_name in test_features:
        if feat_name not in features.columns:
            continue
        feat_vals = features[feat_name].values

        # 对80个号码分别做分析
        for n in range(1, 81):
            # 该号码在不同特征值下的命中率
            buckets = defaultdict(lambda: {'hit': 0, 'total': 0})
            for i in range(min(len(df), len(features))):
                row = df.iloc[i]
                drawn = set(int(row[c]) for c in target_cols)
                fv = feat_vals[i]
                buckets[fv]['total'] += 1
                if n in drawn:
                    buckets[fv]['hit'] += 1

            # 计算各桶命中率
            bucket_rates = {}
            for fv, stats in buckets.items():
                if stats['total'] >= 20:  # 最少20样本
                    bucket_rates[fv] = stats['hit'] / stats['total']

            if len(bucket_rates) < 2:
                continue

            rates = list(bucket_rates.values())
            max_rate = max(rates)
            min_rate = min(rates)

            # 找显著偏差
            if max_rate - min_rate > 0.10:  # 10pp差异
                best_bucket = max(bucket_rates, key=bucket_rates.get)
                worst_bucket = min(bucket_rates, key=bucket_rates.get)
                significant_findings.append({
                    'feature': feat_name,
                    'number': n,
                    'best_bucket': best_bucket,
                    'best_rate': max_rate,
                    'worst_bucket': worst_bucket,
                    'worst_rate': min_rate,
                    'diff': max_rate - min_rate,
                })

    # 打印显著发现 (top 20)
    significant_findings.sort(key=lambda x: -x['diff'])
    print(f"\n最大差异 Top-20 (特征值间命中率差≥10pp):")
    print(f"{'特征':>25s}  {'号码':>4s}  {'最佳桶':>8s}  {'命中率':>8s}  {'最差桶':>8s}  {'命中率':>8s}  {'差异':>8s}")
    print("-" * 80)
    for f in significant_findings[:20]:
        print(f"{f['feature']:>25s}  #{f['number']:>3d}  {str(f['best_bucket']):>8s}  {f['best_rate']:>7.1%}  "
              f"{str(f['worst_bucket']):>8s}  {f['worst_rate']:>7.1%}  {f['diff']:>+7.1%}")

    print(f"\n总显著发现: {len(significant_findings)} (特征×号码组合, diff≥10pp)")
    print(f"随机预期(80号×{len(test_features)}特征): ~{80*len(test_features)*0.05:.0f} (5%假阳性)")

    if len(significant_findings) > 80 * len(test_features) * 0.05 * 1.5:
        print("  → 显著发现数远超随机预期, 部分特征可能有效")
    else:
        print("  → 显著发现数接近随机预期, 可能是噪声")

    return significant_findings


def experiment_3_autogluon_training(df, target_cols, features):
    """实验3: AutoGluon训练对比 — 不同特征组合"""
    print("\n" + "=" * 70)
    print("  实验3: AutoGluon训练 — 特征组合对比")
    print("=" * 70)

    sys.path.insert(0, str(PROJECT_ROOT / 'kl8Forecasting'))
    from kl8_forecasting import prepare_timeseries_data
    from autogluon.timeseries import TimeSeriesDataFrame, TimeSeriesPredictor

    # 准备基础数据
    base_cov_cols = ['_sum', '_odd_count', '_zone_1', '_zone_2', '_zone_3', '_zone_4',
                     '_consec', '_tail_entropy', '_day_of_week', '_day_gap', '_sum_diff']

    # 新增日期特征
    new_date_features = ['_day_of_month', '_week_of_month', '_day_of_year',
                         '_week_of_year', '_month', '_quarter',
                         '_lunar_month', '_lunar_day', '_lunar_phase_bin',
                         '_near_lunar_1_15', '_days_since_holiday']

    configs = [
        {
            'name': 'baseline (当前2个known)',
            'known': ['_day_of_week', '_day_gap'],
            'extra_cols': [],
        },
        {
            'name': '+公历日期 (6个)',
            'known': ['_day_of_week', '_day_gap', '_day_of_month', '_week_of_month',
                      '_month', '_quarter'],
            'extra_cols': ['_day_of_month', '_week_of_month', '_month', '_quarter'],
        },
        {
            'name': '+农历日期 (4个)',
            'known': ['_day_of_week', '_day_gap', '_lunar_month', '_lunar_day',
                      '_lunar_phase_bin', '_near_lunar_1_15'],
            'extra_cols': ['_lunar_month', '_lunar_day', '_lunar_phase_bin', '_near_lunar_1_15'],
        },
        {
            'name': '+全部日期特征 (13个)',
            'known': ['_day_of_week', '_day_gap'] + new_date_features,
            'extra_cols': new_date_features,
        },
        {
            'name': '+精选特征 (周期+农历)',
            'known': ['_day_of_week', '_day_gap', '_day_of_month', '_month',
                      '_lunar_month', '_lunar_day', '_days_since_holiday'],
            'extra_cols': ['_day_of_month', '_month', '_lunar_month', '_lunar_day', '_days_since_holiday'],
        },
    ]

    output_dir = PROJECT_ROOT / 'Forecasted' / 'kl8_date_features_exp'
    os.makedirs(output_dir, exist_ok=True)

    results = []

    for cfg in configs:
        name = cfg['name']
        print(f"\n--- {name} ---")

        # 准备数据: 将新特征加入df
        df_exp = df.copy()
        for col in cfg['extra_cols']:
            if col in features.columns:
                df_exp[col] = features[col].values[:len(df_exp)]

        # 构建TimeSeriesDataFrame
        all_cov_cols = base_cov_cols + cfg['extra_cols']
        records = []
        for col in target_cols:
            for _, row in df_exp.iterrows():
                rec = {'item_id': col, 'timestamp': row['_ts_index'], 'target': row[col]}
                for cv in all_cov_cols:
                    if cv in df_exp.columns:
                        rec[cv] = float(row[cv])
                records.append(rec)

        ts_df = pd.DataFrame(records)
        ts_df = ts_df.sort_values(['item_id', 'timestamp']).reset_index(drop=True)
        for cv in all_cov_cols:
            if cv in ts_df.columns:
                ts_df[cv] = ts_df[cv].astype(float)

        ts_data = TimeSeriesDataFrame.from_data_frame(
            ts_df, id_column='item_id', timestamp_column='timestamp'
        )

        # 准备未来协变量
        last_row = df_exp.iloc[-1]
        last_ts = last_row['_ts_index']
        last_date = last_row['date']
        future_records = []
        future_date = last_date + timedelta(days=1)
        future_ts = last_ts + pd.Timedelta(days=1)

        # 计算未来日期特征
        from lunardate import LunarDate
        future_features = {}
        future_features['_day_of_week'] = float(future_date.weekday())
        future_features['_day_gap'] = 1.0
        future_features['_day_of_month'] = float(future_date.day)
        future_features['_week_of_month'] = float((future_date.day - 1) // 7)
        future_features['_day_of_year'] = float(future_date.timetuple().tm_yday)
        future_features['_week_of_year'] = float(future_date.isocalendar()[1])
        future_features['_month'] = float(future_date.month)
        future_features['_quarter'] = float((future_date.month - 1) // 3 + 1)
        try:
            fld = LunarDate.fromSolarDate(future_date.year, future_date.month, future_date.day)
            future_features['_lunar_month'] = float(fld.month)
            future_features['_lunar_day'] = float(fld.day)
            phase = fld.day
            if phase <= 7:
                future_features['_lunar_phase_bin'] = 0.0
            elif phase <= 15:
                future_features['_lunar_phase_bin'] = 1.0
            elif phase <= 22:
                future_features['_lunar_phase_bin'] = 2.0
            else:
                future_features['_lunar_phase_bin'] = 3.0
            future_features['_near_lunar_1_15'] = 1.0 if (fld.day <= 2 or abs(fld.day - 15) <= 2) else 0.0
        except Exception:
            future_features['_lunar_month'] = 1.0
            future_features['_lunar_day'] = 1.0
            future_features['_lunar_phase_bin'] = 0.0
            future_features['_near_lunar_1_15'] = 0.0
        future_features['_days_since_holiday'] = 1.0

        for col in target_cols:
            rec = {'item_id': col, 'timestamp': future_ts}
            for kc in cfg['known']:
                rec[kc] = future_features.get(kc, 0.0)
            future_records.append(rec)

        future_df = pd.DataFrame(future_records)
        future_df = future_df.sort_values(['item_id', 'timestamp']).reset_index(drop=True)
        future_cov = TimeSeriesDataFrame.from_data_frame(
            future_df, id_column='item_id', timestamp_column='timestamp'
        )

        # 训练
        exp_dir = output_dir / name.replace(' ', '_').replace('(', '').replace(')', '').replace('+', 'plus')
        t0 = time.time()

        predictor = TimeSeriesPredictor(
            prediction_length=1,
            path=str(exp_dir / 'ag_models'),
            target='target',
            eval_metric='WQL',
            quantile_levels=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
            known_covariates_names=cfg['known'],
        )

        predictor.fit(
            train_data=ts_data,
            presets='high_quality',
            time_limit=1800,
            num_val_windows=2,
            excluded_model_types=['AutoETS', 'DynamicOptimizedTheta'],
        )

        train_time = time.time() - t0

        # 排行榜
        leaderboard = predictor.leaderboard(ts_data)
        best_model = leaderboard.iloc[0]['model']
        best_wql = float(leaderboard.iloc[0]['score_test'])

        # 特征重要性
        fi = None
        try:
            fi = predictor.feature_importance(ts_data, num_iterations=3)
            print(f"\n特征重要性 ({name}):")
            print(fi[['importance']].to_string())
        except Exception as e:
            print(f"  FI跳过: {e}")

        result = {
            'name': name,
            'known_covariates': cfg['known'],
            'n_known': len(cfg['known']),
            'best_wql': best_wql,
            'best_model': best_model,
            'train_time': round(train_time, 1),
            'leaderboard': leaderboard[['model', 'score_test']].to_dict('records'),
        }
        if fi is not None:
            result['feature_importance'] = fi['importance'].to_dict()

        results.append(result)
        print(f"\n  ✓ {name}: WQL={best_wql:.4f}, time={train_time:.0f}s, best={best_model}")

    # === 汇总 ===
    print("\n\n" + "=" * 70)
    print("  汇总: 特征组合对比")
    print("=" * 70)

    results.sort(key=lambda x: x['best_wql'])  # WQL is negative, higher is better
    print(f"\n{'排名':>4s}  {'配置':>35s}  {'known数':>6s}  {'WQL':>10s}  {'时间':>8s}  {'最佳模型':>20s}")
    print("-" * 95)
    baseline_wql = None
    for rank, r in enumerate(results, 1):
        if 'baseline' in r['name']:
            baseline_wql = r['best_wql']
        diff = f"({r['best_wql'] - baseline_wql:+.4f})" if baseline_wql and 'baseline' not in r['name'] else ""
        print(f"{rank:>4d}  {r['name']:>35s}  {r['n_known']:>6d}  {r['best_wql']:>10.4f}  "
              f"{r['train_time']:>7.0f}s  {r['best_model']:>20s}  {diff}")

    # 保存
    results_path = output_dir / 'experiment_results.json'
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\n结果已保存: {results_path}")

    return results


def main():
    print("=" * 70)
    print("  日期特征扩展实验")
    print("=" * 70)

    # 加载数据
    df = pd.read_csv(DATA_PATH)
    df['date'] = pd.to_datetime(df['date'].str.strip())
    target_cols = [f'num_{i}' for i in range(1, 21)]
    for c in target_cols:
        df[c] = pd.to_numeric(df[c], errors='coerce')
    df = df.sort_values('date').drop_duplicates(subset='date', keep='last').reset_index(drop=True)

    print(f"数据: {len(df)} 期, {df['date'].min()} ~ {df['date'].max()}")

    # 计算所有候选日期特征
    print("\n计算日期特征...")
    features = compute_all_date_features(df['date'])
    print(f"候选特征: {list(features.columns)}")

    # 实验1: 相关性分析
    corr_results = experiment_1_correlation(df, target_cols, features)

    # 实验2: 号码级分析
    sig_findings = experiment_2_per_number_analysis(df, target_cols, features)

    # 实验3: AutoGluon训练对比
    # 需要_ts_index等字段
    sys.path.insert(0, str(PROJECT_ROOT / 'kl8Forecasting'))
    from kl8_forecasting import load_and_preprocess_data
    df_full, target_cols_full = load_and_preprocess_data(str(DATA_PATH))
    # 重新计算features对齐
    features_full = compute_all_date_features(df_full['date'])

    training_results = experiment_3_autogluon_training(df_full, target_cols_full, features_full)


if __name__ == '__main__':
    main()
