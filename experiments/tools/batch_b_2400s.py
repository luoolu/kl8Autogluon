#!/usr/bin/env python3
"""
B组配置100天batch回测 — +PatchTST+DLinear, time_limit=2400s
============================================================
修复上次time_limit=600s的混淆变量问题。
10模型需要更多训练时间: 1800×10/8 + 余量 ≈ 2400s

输出到 experiments/model_diversity/backtest_B_2400s/YYYY-MM-DD/predictions.csv
"""
import os, sys, time, shutil
import pandas as pd
import numpy as np
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

os.environ['HF_HUB_OFFLINE'] = '1'

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_FILE = PROJECT_ROOT / 'Data' / 'kl8_data.csv'
OUTPUT_DIR = PROJECT_ROOT / 'experiments' / 'model_diversity' / 'backtest_B_2400s'

sys.path.insert(0, str(PROJECT_ROOT))
from Tools.batch_backtest_expanded import (
    load_and_preprocess_for_date, prepare_ts_data_v2, prepare_future_cov
)


def run_single(forecast_date_str, gpu_id=0):
    os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu_id)
    os.environ['HF_HUB_OFFLINE'] = '1'

    output_dir = OUTPUT_DIR / forecast_date_str
    pred_file = output_dir / 'predictions.csv'
    if pred_file.exists():
        try:
            existing = pd.read_csv(pred_file)
            if len(existing) >= 100:
                return forecast_date_str, 'skipped', 0
        except Exception:
            pass

    start = time.time()
    try:
        from autogluon.timeseries import TimeSeriesPredictor

        df, target_cols = load_and_preprocess_for_date(str(DATA_FILE), forecast_date_str)
        if df is None or len(df) < 100:
            return forecast_date_str, f'skip({len(df) if df is not None else 0})', 0

        ts_data = prepare_ts_data_v2(df, target_cols)
        future_cov = prepare_future_cov(df, target_cols, forecast_date_str)
        known_covariates_names = ['_day_of_week', '_day_gap']

        model_dir = output_dir / 'ag_models'
        if model_dir.exists():
            shutil.rmtree(model_dir)

        predictor = TimeSeriesPredictor(
            prediction_length=1, path=str(model_dir), target='target',
            eval_metric='WQL',
            quantile_levels=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
            known_covariates_names=known_covariates_names, verbosity=0,
        )

        # B组 2400s: 基线8模型 + PatchTST + DLinear, nvw=1
        predictor.fit(
            train_data=ts_data, time_limit=2400, num_val_windows=1,
            hyperparameters={
                'SeasonalNaive': {},
                'RecursiveTabular': {},
                'DirectTabular': {},
                'TemporalFusionTransformer': {},
                'DeepAR': {},
                'PatchTST': {},
                'DLinear': {},
                'Chronos2': [
                    {},
                    {'ag_args': {'name_suffix': 'SmallFineTuned'},
                     'model_path': 'autogluon/chronos-2-small',
                     'fine_tune': True, 'eval_during_fine_tune': True},
                ],
                'Chronos': {
                    'ag_args': {'name_suffix': 'WithRegressor'},
                    'model_path': 'bolt_small', 'target_scaler': 'standard',
                    'covariate_regressor': {'model_name': 'CAT',
                                            'model_hyperparameters': {'iterations': 1000}},
                },
            },
        )

        leaderboard = predictor.leaderboard()
        model_names = leaderboard['model'].tolist()
        results = []
        timestamp = pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')

        for model_name in model_names:
            try:
                preds = predictor.predict(ts_data, model=model_name, known_covariates=future_cov)
                for qcol in preds.columns:
                    row = {'model': model_name, 'preset': 'B_2400s',
                           'timestamp': timestamp, 'quantile': qcol}
                    for i, tc in enumerate(target_cols, 1):
                        try:
                            row[f'number_{i}'] = round(preds.loc[tc, qcol].values[0])
                        except (KeyError, IndexError):
                            row[f'number_{i}'] = np.nan
                    results.append(row)
            except Exception:
                continue

        if not results:
            return forecast_date_str, 'no_results', time.time() - start

        result_df = pd.DataFrame(results)
        cols = ['model', 'preset', 'timestamp', 'quantile'] + [f'number_{i}' for i in range(1, 21)]
        result_df = result_df[cols]
        os.makedirs(output_dir, exist_ok=True)
        result_df.to_csv(pred_file, index=False)

        if model_dir.exists():
            shutil.rmtree(model_dir)

        return forecast_date_str, f'ok({len(model_names)}m)', time.time() - start

    except Exception as e:
        return forecast_date_str, f'error({e})', time.time() - start


def main():
    from kl8Forecasting.backtest_window import load_backtest_dates_from_csv
    dates = load_backtest_dates_from_csv(str(DATA_FILE), periods=100)

    print(f"B组2400s配置100天batch回测")
    print(f"日期: {len(dates)} ({dates[0]}~{dates[-1]})")
    print(f"输出: {OUTPUT_DIR}")

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    existing = sum(1 for d in dates if (OUTPUT_DIR / d / 'predictions.csv').exists())
    todo = len(dates) - existing
    print(f"已有: {existing}, 待处理: {todo}")

    done = 0
    with ProcessPoolExecutor(max_workers=2) as pool:
        futures = {pool.submit(run_single, d, i % 2): d for i, d in enumerate(dates)}
        for future in as_completed(futures):
            d = futures[future]
            try:
                date, status, elapsed = future.result()
                done += 1
                if 'skip' not in status:
                    eta = (len(dates) - done) * elapsed / 60 / 2
                    print(f"[{done}/{len(dates)}] {date}: {status} ({elapsed/60:.1f}min) ETA: {eta:.0f}min",
                          flush=True)
            except Exception as e:
                done += 1
                print(f"[{done}/{len(dates)}] {d}: CRASH({e})", flush=True)

    print(f"\nDone: {done}/{len(dates)}")


if __name__ == '__main__':
    main()
