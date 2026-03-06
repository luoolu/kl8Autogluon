#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
KL8 批量重新预测脚本 v2.0
使用协变量+特征工程重新训练所有历史日期。
支持并行，断点续跑。
"""

import os
import sys
import pandas as pd
import numpy as np
from datetime import timedelta
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import time
import traceback
from collections import Counter

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = PROJECT_ROOT / "Data" / "kl8_data.csv"
PRED_DIR = PROJECT_ROOT / "Forecasted" / "kl8"

sys.path.insert(0, str(PROJECT_ROOT))


def compute_features(df, target_cols):
    """计算聚合特征 (与 kl8_forecasting.py v2.0 一致)"""
    nums_array = df[target_cols].values.astype(int)

    df['_sum'] = nums_array.sum(axis=1)
    df['_odd_count'] = np.sum(nums_array % 2 == 1, axis=1)

    for z in range(4):
        lo, hi = z * 20 + 1, (z + 1) * 20
        df[f'_zone_{z+1}'] = np.sum((nums_array >= lo) & (nums_array <= hi), axis=1)

    def count_consecutive(row_nums):
        s = sorted(row_nums)
        return sum(1 for i in range(len(s) - 1) if s[i + 1] - s[i] == 1)
    df['_consec'] = [count_consecutive(nums_array[i]) for i in range(len(nums_array))]

    def tail_entropy(row_nums):
        tails = [n % 10 for n in row_nums]
        freq = Counter(tails)
        total = sum(freq.values())
        ent = -sum((f / total) * np.log2(f / total + 1e-10) for f in freq.values())
        return ent
    df['_tail_entropy'] = [tail_entropy(nums_array[i]) for i in range(len(nums_array))]

    df['_day_of_week'] = df['date'].dt.dayofweek
    df['_day_gap'] = df['date'].diff().dt.days.fillna(1).astype(int).clip(1, 15)
    df['_sum_diff'] = df['_sum'].diff().fillna(0)

    return df


def load_and_preprocess_for_date(data_path, forecast_date_str):
    """加载数据，只保留 forecast_date 之前的实际开奖数据，含v2特征。"""
    df = pd.read_csv(data_path)
    df['date'] = pd.to_datetime(df['date'])

    target_cols = [f'num_{i}' for i in range(1, 21)]
    df = df[['date'] + target_cols].copy()

    for col in target_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce')

    df = df.dropna(subset=target_cols, how='all').reset_index(drop=True)
    df = df.sort_values('date').drop_duplicates(subset='date', keep='last').reset_index(drop=True)

    # 只保留 forecast_date 之前的数据
    forecast_date = pd.Timestamp(forecast_date_str)
    df = df[df['date'] < forecast_date].reset_index(drop=True)

    if len(df) == 0:
        return None, target_cols

    # 计算特征
    df = compute_features(df, target_cols)

    # 期号索引
    base_date = pd.Timestamp('2000-01-01')
    df['_ts_index'] = [base_date + pd.Timedelta(days=i) for i in range(len(df))]

    return df, target_cols


def prepare_ts_data_v2(df, target_cols):
    """准备含协变量的时序数据"""
    cov_cols = ['_sum', '_odd_count', '_zone_1', '_zone_2', '_zone_3', '_zone_4',
                '_consec', '_tail_entropy', '_day_of_week', '_day_gap', '_sum_diff']

    records = []
    for col in target_cols:
        for _, row in df.iterrows():
            rec = {
                'item_id': col,
                'timestamp': row['_ts_index'],
                'target': row[col],
            }
            for cv in cov_cols:
                if cv in df.columns:
                    rec[cv] = float(row[cv])
            records.append(rec)

    ts_df = pd.DataFrame(records)
    ts_df = ts_df.sort_values(['item_id', 'timestamp']).reset_index(drop=True)

    for cv in cov_cols:
        if cv in ts_df.columns:
            ts_df[cv] = ts_df[cv].astype(float)

    from autogluon.timeseries import TimeSeriesDataFrame
    return TimeSeriesDataFrame.from_data_frame(
        ts_df, id_column='item_id', timestamp_column='timestamp'
    )


def prepare_future_cov(df, target_cols, forecast_date_str):
    """为预测期准备未来协变量"""
    from autogluon.timeseries import TimeSeriesDataFrame

    last_row = df.iloc[-1]
    last_ts = last_row['_ts_index']
    forecast_date = pd.Timestamp(forecast_date_str)

    cov_cols = ['_sum', '_odd_count', '_zone_1', '_zone_2', '_zone_3', '_zone_4',
                '_consec', '_tail_entropy', '_day_of_week', '_day_gap', '_sum_diff']

    records = []
    future_ts = last_ts + pd.Timedelta(days=1)

    for col in target_cols:
        rec = {
            'item_id': col,
            'timestamp': future_ts,
        }
        rec['_day_of_week'] = float(forecast_date.weekday())
        rec['_day_gap'] = 1.0
        for cv in cov_cols:
            if cv not in ('_day_of_week', '_day_gap') and cv in df.columns:
                rec[cv] = float(df[cv].iloc[-30:].mean())
        records.append(rec)

    future_df = pd.DataFrame(records)
    future_df = future_df.sort_values(['item_id', 'timestamp']).reset_index(drop=True)

    return TimeSeriesDataFrame.from_data_frame(
        future_df, id_column='item_id', timestamp_column='timestamp'
    )


def run_single_forecast(forecast_date_str, gpu_id=0, force=False):
    """对单个日期用v2协变量模型重新训练+预测"""
    os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu_id)

    output_dir = PRED_DIR / forecast_date_str
    pred_file = output_dir / "predictions.csv"

    # 断点续跑
    if pred_file.exists() and not force:
        # 检查是否是v2预测(含协变量训练的)
        try:
            existing = pd.read_csv(pred_file)
            if len(existing) > 50:  # v2通常有更多行
                return forecast_date_str, "skipped(v2_exists)", 0
        except Exception:
            pass

    start = time.time()
    try:
        from autogluon.timeseries import TimeSeriesPredictor

        df, target_cols = load_and_preprocess_for_date(str(DATA_FILE), forecast_date_str)
        if df is None or len(df) < 100:
            return forecast_date_str, f"skip_insufficient({len(df) if df is not None else 0})", 0

        # 准备时序数据(含协变量)
        ts_data = prepare_ts_data_v2(df, target_cols)
        future_cov = prepare_future_cov(df, target_cols, forecast_date_str)

        known_covariates_names = ['_day_of_week', '_day_gap', '_sum', '_odd_count',
                                  '_zone_1', '_zone_2', '_zone_3', '_zone_4',
                                  '_consec', '_tail_entropy', '_sum_diff']

        # 训练
        model_dir = output_dir / "ag_models"
        # 清理旧模型
        import shutil
        if model_dir.exists():
            shutil.rmtree(model_dir)

        predictor = TimeSeriesPredictor(
            prediction_length=1,
            path=str(model_dir),
            target='target',
            eval_metric='WQL',
            quantile_levels=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
            known_covariates_names=known_covariates_names,
            verbosity=0,
        )
        predictor.fit(
            train_data=ts_data,
            presets='high_quality',
            time_limit=600,
            num_val_windows=2,
            excluded_model_types=['AutoETS', 'DynamicOptimizedTheta'],
        )

        # 获取所有模型预测
        leaderboard = predictor.leaderboard()
        model_names = leaderboard['model'].tolist()

        results = []
        timestamp = pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')

        for model_name in model_names:
            try:
                model_preds = predictor.predict(ts_data, model=model_name,
                                                known_covariates=future_cov)
                for quantile_col in model_preds.columns:
                    row_data = {
                        'model': model_name,
                        'preset': 'high_quality',
                        'timestamp': timestamp,
                        'quantile': quantile_col
                    }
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
            return forecast_date_str, "no_results", time.time() - start

        result_df = pd.DataFrame(results)
        number_cols = [f'number_{i}' for i in range(1, 21)]
        column_order = ['model', 'preset', 'timestamp', 'quantile'] + number_cols
        result_df = result_df[column_order]

        os.makedirs(output_dir, exist_ok=True)
        result_df.to_csv(pred_file, index=False)

        # 清理模型文件节省空间
        if model_dir.exists():
            shutil.rmtree(model_dir)

        elapsed = time.time() - start
        n_models = len(model_names)
        return forecast_date_str, f"ok({n_models}models)", elapsed

    except Exception as e:
        elapsed = time.time() - start
        return forecast_date_str, f"error: {str(e)[:100]}", elapsed


def worker(args):
    """进程池worker"""
    return run_single_forecast(*args)


def main():
    import argparse
    parser = argparse.ArgumentParser(description='Batch re-forecast with v2 covariates')
    parser.add_argument('--force', action='store_true', help='Force re-run all dates')
    parser.add_argument('--workers', type=int, default=2, help='Number of parallel workers')
    parser.add_argument('--dates', type=str, default=None, help='Comma-separated dates, or "all"')
    args = parser.parse_args()

    # 收集需要重跑的日期
    all_dirs = sorted([d.name for d in PRED_DIR.iterdir()
                       if d.is_dir() and d.name.startswith('2026-') and d.name != 'archive'])

    if args.dates and args.dates != 'all':
        target_dates = [d.strip() for d in args.dates.split(',')]
    else:
        target_dates = all_dirs

    print(f"={'='*60}")
    print(f"KL8 批量重新预测 v2.0 (协变量+特征工程)")
    print(f"={'='*60}")
    print(f"总日期: {len(target_dates)}")
    print(f"并行数: {args.workers}")
    print(f"强制重训: {args.force}")
    print(f"{'='*60}")

    # 分配GPU
    tasks = [(d, i % 2, args.force) for i, d in enumerate(target_dates)]

    completed = 0
    errors = []
    ok_count = 0

    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(worker, task): task[0] for task in tasks}

        for future in as_completed(futures):
            date_str = futures[future]
            try:
                d, status, elapsed = future.result()
                completed += 1
                mins = elapsed / 60
                if 'ok' in status:
                    ok_count += 1
                print(f"[{completed}/{len(tasks)}] {d}: {status} ({mins:.1f}min)")
                if 'error' in status:
                    errors.append((d, status))
            except Exception as e:
                completed += 1
                print(f"[{completed}/{len(tasks)}] {date_str}: EXCEPTION: {e}")
                errors.append((date_str, str(e)))

    print(f"\n{'='*60}")
    print(f"完成: {completed}/{len(tasks)}, 成功: {ok_count}, 错误: {len(errors)}")
    if errors:
        for d, e in errors:
            print(f"  {d}: {e}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
