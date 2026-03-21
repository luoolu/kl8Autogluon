#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
批量重跑 predictions — 正确配置 (nvw=1, 2 known_covariates, high_quality, 1800s)
================================================================================
修复 batch_backtest_expanded.py 中的三个问题:
  P0: known_covariates_names 包含全部11个特征(应为2个, 其余9个是past_covariates)
  P1: num_val_windows=2 (应为1, WQL最优)
  P2: time_limit=300s (应为1800s, 与生产一致)

输出: experiments/nvw1_rebuild/predictions/YYYY-MM-DD/predictions.csv
支持: 断点续跑, 进度监控, 清理ag_models节省磁盘
"""

import os
import sys
import time
import shutil
import pandas as pd
import numpy as np
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_FILE = PROJECT_ROOT / 'Data' / 'kl8_data.csv'
OUTPUT_DIR = Path(__file__).resolve().parent / 'predictions'

sys.path.insert(0, str(PROJECT_ROOT))
from Tools.batch_backtest_expanded import (
    load_and_preprocess_for_date, prepare_ts_data_v2, prepare_future_cov
)

# 正确配置 (与生产 kl8_forecasting.py 一致)
CONFIG = {
    'num_val_windows': 1,          # P1修复: nvw=1 (WQL最优, 2026-03-19确认)
    'known_covariates_names': ['_day_of_week', '_day_gap'],  # P0修复: 仅2个known
    'preset': 'high_quality',
    'time_limit': 1800,            # P2修复: 与生产一致
    'excluded_model_types': ['AutoETS', 'DynamicOptimizedTheta'],
    'quantile_levels': [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
}


def run_single(forecast_date_str, gpu_id=0):
    """对单个日期训练+预测, 使用正确配置"""
    os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu_id)
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'

    output_dir = OUTPUT_DIR / forecast_date_str
    pred_file = output_dir / 'predictions.csv'

    # 断点续跑: 已有完整预测则跳过
    if pred_file.exists():
        try:
            existing = pd.read_csv(pred_file)
            if len(existing) >= 80:  # 9 models * 10 quantiles = 90 rows minimum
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
            prediction_length=1,
            path=str(model_dir),
            target='target',
            eval_metric='WQL',
            quantile_levels=CONFIG['quantile_levels'],
            known_covariates_names=CONFIG['known_covariates_names'],
            verbosity=0,
        )

        predictor.fit(
            train_data=ts_data,
            presets=CONFIG['preset'],
            time_limit=CONFIG['time_limit'],
            num_val_windows=CONFIG['num_val_windows'],
            excluded_model_types=CONFIG['excluded_model_types'],
        )

        # 获取模型列表
        leaderboard = predictor.leaderboard()
        model_names = leaderboard['model'].tolist()

        # 保存预测结果
        results = []
        timestamp = pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')

        for model_name in model_names:
            try:
                model_preds = predictor.predict(
                    ts_data, model=model_name, known_covariates=future_cov
                )
                for quantile_col in model_preds.columns:
                    row_data = {
                        'model': model_name,
                        'preset': CONFIG['preset'],
                        'timestamp': timestamp,
                        'quantile': quantile_col,
                    }
                    for i, target_col in enumerate(target_cols, 1):
                        try:
                            value = model_preds.loc[target_col, quantile_col].values[0]
                            row_data[f'number_{i}'] = round(value)
                        except (KeyError, IndexError):
                            row_data[f'number_{i}'] = np.nan
                    results.append(row_data)
            except Exception as e:
                continue

        if not results:
            return forecast_date_str, 'no_results', time.time() - start

        result_df = pd.DataFrame(results)
        number_cols = [f'number_{i}' for i in range(1, 21)]
        column_order = ['model', 'preset', 'timestamp', 'quantile'] + number_cols
        result_df = result_df[[c for c in column_order if c in result_df.columns]]

        os.makedirs(output_dir, exist_ok=True)
        result_df.to_csv(pred_file, index=False)

        # 保存leaderboard用于审计
        leaderboard.to_csv(output_dir / 'leaderboard.csv', index=False)

        # 清理模型文件节省磁盘 (~500MB per date)
        if model_dir.exists():
            shutil.rmtree(model_dir)

        elapsed = time.time() - start
        n_models = len(model_names)
        return forecast_date_str, f'ok({n_models}m)', elapsed

    except Exception as e:
        elapsed = time.time() - start
        # 清理失败的模型目录
        model_dir = output_dir / 'ag_models'
        if model_dir.exists():
            shutil.rmtree(model_dir)
        return forecast_date_str, f'error: {str(e)[:120]}', elapsed


def worker(args):
    return run_single(*args)


def get_all_forecast_dates():
    """获取所有需要重跑的日期 (Forecasted/kl8/ 中的日期, 排除未来)"""
    from kl8Forecasting.backtest_window import load_backtest_dates_from_csv
    pred_dir = PROJECT_ROOT / 'Forecasted' / 'kl8'
    existing_dates = sorted(d.name for d in pred_dir.iterdir()
                           if d.is_dir() and (d / 'predictions.csv').exists())
    return existing_dates


def main():
    import argparse
    parser = argparse.ArgumentParser(description='Batch rebuild predictions with correct config')
    parser.add_argument('--workers', type=int, default=1,
                        help='Parallel workers (default 1 for GPU)')
    parser.add_argument('--force', action='store_true',
                        help='Force re-run all (ignore existing)')
    parser.add_argument('--limit', type=int, default=0,
                        help='Limit to N dates (0=all)')
    parser.add_argument('--dates', type=str, default=None,
                        help='Comma-separated specific dates to run')
    args = parser.parse_args()

    print("=" * 70)
    print("批量重跑 predictions — 正确配置")
    print(f"  nvw={CONFIG['num_val_windows']}, "
          f"known_cov={CONFIG['known_covariates_names']}, "
          f"preset={CONFIG['preset']}, "
          f"time_limit={CONFIG['time_limit']}s")
    print(f"  输出: {OUTPUT_DIR}")
    print("=" * 70)

    if args.dates:
        all_dates = args.dates.split(',')
    else:
        all_dates = get_all_forecast_dates()

    print(f"总日期: {len(all_dates)} ({all_dates[0]} ~ {all_dates[-1]})")

    # 分配任务
    tasks = [(d, i % max(1, args.workers)) for i, d in enumerate(all_dates)]

    if not args.force:
        remaining = []
        skipped = 0
        for t in tasks:
            pred_file = OUTPUT_DIR / t[0] / 'predictions.csv'
            if pred_file.exists():
                try:
                    existing = pd.read_csv(pred_file)
                    if len(existing) >= 80:
                        skipped += 1
                        continue
                except Exception:
                    pass
            remaining.append(t)
        print(f"已完成: {skipped}, 待处理: {len(remaining)}")
        tasks = remaining
    else:
        print(f"强制重跑全部 {len(tasks)} 天")

    if args.limit > 0:
        tasks = tasks[:args.limit]
        print(f"限制处理: {len(tasks)} 天")

    if not tasks:
        print("\n所有日期均已完成!")
        return

    est_hours = len(tasks) * 5.2 / 60 / args.workers  # ~5.2 min per date with nvw=1
    print(f"\n预估时间: {est_hours:.1f} 小时 ({args.workers} workers)")
    print(f"开始时间: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("-" * 70)

    completed = 0
    errors = []
    total_elapsed = 0

    if args.workers <= 1:
        # 串行执行 (单GPU安全)
        for task in tasks:
            d, status, elapsed = run_single(*task)
            completed += 1
            total_elapsed += elapsed
            mins = elapsed / 60
            remaining_est = (len(tasks) - completed) * (total_elapsed / completed) / 60
            if 'error' in status:
                errors.append((d, status))
                print(f"  [{completed}/{len(tasks)}] {d}: {status} ({mins:.1f}m) ⚠️")
            elif 'skip' in status:
                print(f"  [{completed}/{len(tasks)}] {d}: {status}")
            else:
                print(f"  [{completed}/{len(tasks)}] {d}: {status} ({mins:.1f}m) "
                      f"[ETA: {remaining_est:.0f}m]")
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            futures = {executor.submit(worker, task): task[0] for task in tasks}
            for future in as_completed(futures):
                d = futures[future]
                try:
                    date_str, status, elapsed = future.result()
                    completed += 1
                    total_elapsed += elapsed
                    mins = elapsed / 60
                    remaining_est = (len(tasks) - completed) * (total_elapsed / completed) / 60
                    if 'error' in status:
                        errors.append((date_str, status))
                        print(f"  [{completed}/{len(tasks)}] {date_str}: {status} ({mins:.1f}m)")
                    elif 'skip' not in status:
                        print(f"  [{completed}/{len(tasks)}] {date_str}: {status} ({mins:.1f}m) "
                              f"[ETA: {remaining_est:.0f}m]")
                except Exception as e:
                    completed += 1
                    errors.append((d, str(e)))
                    print(f"  [{completed}/{len(tasks)}] {d}: EXCEPTION: {e}")

    # 汇总
    print(f"\n{'='*70}")
    print(f"完成! {completed}/{len(tasks)} dates")
    print(f"总耗时: {total_elapsed/60:.1f} 分钟")
    if errors:
        print(f"\n失败 ({len(errors)}):")
        for d, err in errors:
            print(f"  {d}: {err}")
    print(f"{'='*70}")


if __name__ == '__main__':
    main()
