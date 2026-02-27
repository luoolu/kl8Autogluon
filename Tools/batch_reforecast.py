#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
KL8 批量重新预测脚本
修复ffill后，对所有历史预测日期重新训练+预测。
支持双GPU并行，断点续跑。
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

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = PROJECT_ROOT / "Data" / "kl8_data.csv"
PRED_DIR = PROJECT_ROOT / "Forecasted" / "kl8"

sys.path.insert(0, str(PROJECT_ROOT))


def load_and_preprocess_for_date(data_path, forecast_date_str):
    """
    加载数据，只保留 forecast_date 之前的实际开奖数据。
    使用期号索引（不ffill）。
    """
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

    # 期号索引
    base_date = pd.Timestamp('2000-01-01')
    df['_ts_index'] = [base_date + pd.Timedelta(days=i) for i in range(len(df))]

    return df, target_cols


def run_single_forecast(forecast_date_str, gpu_id=0, force=False):
    """对单个日期重新训练+预测"""
    os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu_id)

    output_dir = PRED_DIR / forecast_date_str
    pred_file = output_dir / "predictions_v2.csv"

    # 断点续跑：如果已有 v2 预测，跳过
    if pred_file.exists() and not force:
        return forecast_date_str, "skipped", 0

    start = time.time()
    try:
        from autogluon.timeseries import TimeSeriesDataFrame, TimeSeriesPredictor

        df, target_cols = load_and_preprocess_for_date(str(DATA_FILE), forecast_date_str)
        if df is None or len(df) < 100:
            return forecast_date_str, f"skip_insufficient_data({len(df) if df is not None else 0})", 0

        # 准备时序数据
        records = []
        for col in target_cols:
            for _, row in df.iterrows():
                records.append({
                    'item_id': col,
                    'timestamp': row['_ts_index'],
                    'target': row[col]
                })
        ts_df = pd.DataFrame(records)
        ts_df = ts_df.sort_values(['item_id', 'timestamp']).reset_index(drop=True)
        ts_data = TimeSeriesDataFrame.from_data_frame(
            ts_df, id_column='item_id', timestamp_column='timestamp'
        )

        # 训练
        model_dir = output_dir / "ag_models_v2"
        predictor = TimeSeriesPredictor(
            prediction_length=1,
            path=str(model_dir),
            target='target',
            eval_metric='WQL',
            quantile_levels=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
            verbosity=0,
        )
        predictor.fit(
            train_data=ts_data,
            presets='high_quality',
            time_limit=None,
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
                model_preds = predictor.predict(ts_data, model=model_name)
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

        elapsed = time.time() - start
        n_models = len(model_names)
        return forecast_date_str, f"ok({n_models}models)", elapsed

    except Exception as e:
        elapsed = time.time() - start
        return forecast_date_str, f"error: {str(e)[:80]}", elapsed


def worker(args):
    """进程池worker"""
    return run_single_forecast(*args)


def main():
    import argparse
    parser = argparse.ArgumentParser(description='Batch re-forecast with fixed preprocessing')
    parser.add_argument('--force', action='store_true', help='Force re-run even if predictions_v2.csv exists')
    parser.add_argument('--workers', type=int, default=8, help='Number of parallel workers')
    parser.add_argument('--dates', type=str, default=None, help='Comma-separated dates to run, or "all"')
    args = parser.parse_args()

    # 收集需要重跑的日期
    all_dirs = sorted([d.name for d in PRED_DIR.iterdir()
                       if d.is_dir() and d.name.startswith('2026-') and d.name != 'archive'])

    if args.dates and args.dates != 'all':
        target_dates = [d.strip() for d in args.dates.split(',')]
    else:
        target_dates = all_dirs

    # 检查哪些已完成
    todo = []
    done = []
    for d in target_dates:
        pred_file = PRED_DIR / d / "predictions_v2.csv"
        if pred_file.exists() and not args.force:
            done.append(d)
        else:
            todo.append(d)

    print(f"="*60)
    print(f"KL8 批量重新预测 (修复ffill)")
    print(f"="*60)
    print(f"总日期: {len(target_dates)}")
    print(f"已完成: {len(done)}")
    print(f"待运行: {len(todo)}")
    print(f"并行数: {args.workers}")
    print(f"预计时间: ~{len(todo) * 9 / args.workers:.0f} 分钟")
    print(f"="*60)

    if not todo:
        print("全部已完成!")
        return

    # 分配GPU: 轮流分配 gpu_id
    tasks = [(d, i % args.workers, args.force) for i, d in enumerate(todo)]

    completed = 0
    errors = []

    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(worker, task): task[0] for task in tasks}

        for future in as_completed(futures):
            date_str = futures[future]
            try:
                d, status, elapsed = future.result()
                completed += 1
                mins = elapsed / 60
                print(f"[{completed}/{len(todo)}] {d}: {status} ({mins:.1f}min)")
                if 'error' in status:
                    errors.append((d, status))
            except Exception as e:
                completed += 1
                print(f"[{completed}/{len(todo)}] {date_str}: EXCEPTION: {e}")
                errors.append((date_str, str(e)))

    print(f"\n{'='*60}")
    print(f"完成: {completed}/{len(todo)}")
    if errors:
        print(f"错误: {len(errors)}")
        for d, e in errors:
            print(f"  {d}: {e}")
    print(f"{'='*60}")

    # 验证结果
    print(f"\n验证 predictions_v2.csv 文件:")
    for d in target_dates:
        v2 = PRED_DIR / d / "predictions_v2.csv"
        if v2.exists():
            n_rows = len(pd.read_csv(v2))
            print(f"  {d}: ✓ ({n_rows} rows)")
        else:
            print(f"  {d}: ✗ 缺失")


if __name__ == "__main__":
    main()
