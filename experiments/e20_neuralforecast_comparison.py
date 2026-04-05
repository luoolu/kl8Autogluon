#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E20: NeuralForecast vs AutoGluon Comparison
=============================================

Quick comparison: NHITS + TiDE with quantile output vs AutoGluon baseline.
Uses cross_validation() for proper out-of-sample evaluation.
"""

import os
import sys
import json
import warnings

os.environ['CUDA_VISIBLE_DEVICES'] = '0'
os.environ['MASTER_PORT'] = '29503'
warnings.filterwarnings('ignore')

from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

RESULTS_DIR = Path(__file__).resolve().parent / "e20_results"
RESULTS_DIR.mkdir(exist_ok=True)

QUANTILES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
# NeuralForecast column naming: q0.1→lo-80, q0.2→lo-60, q0.3→lo-40, q0.4→lo-20, q0.5→median
Q_COL_MAP = {
    0.1: 'lo-80.0', 0.2: 'lo-60.0', 0.3: 'lo-40.0', 0.4: 'lo-20.0',
    0.5: 'median',
    0.6: 'hi-20.0', 0.7: 'hi-40.0', 0.8: 'hi-60.0', 0.9: 'hi-80.0',
}


def main():
    from neuralforecast import NeuralForecast
    from neuralforecast.models import NHITS, TiDE
    from neuralforecast.losses.pytorch import MQLoss

    print("=" * 70)
    print("  E20: NeuralForecast vs AutoGluon")
    print("=" * 70)

    # Load data
    df = pd.read_csv('Data/kl8_data.csv')
    df['date'] = pd.to_datetime(df['date'])
    target_cols = [f'num_{i}' for i in range(1, 21)]

    # Covariates
    nums = df[target_cols].values.astype(int)
    df['_day_of_week'] = df['date'].dt.dayofweek.astype(float)
    df['_day_gap'] = df['date'].diff().dt.days.fillna(1).astype(float)

    # Melt to long format
    rows = []
    for tc in target_cols:
        sub = df[['date', tc, '_day_of_week', '_day_gap']].copy()
        sub = sub.rename(columns={'date': 'ds', tc: 'y'})
        sub['unique_id'] = tc
        sub['y'] = sub['y'].astype(float)
        rows.append(sub)

    nf_df = pd.concat(rows, ignore_index=True).sort_values(['unique_id', 'ds']).reset_index(drop=True)
    print(f"  Data: {len(df)} periods, {len(nf_df)} rows")

    # Use cross_validation with n_windows=1, test_size=30
    mq_loss = MQLoss(quantiles=QUANTILES)

    models = [
        NHITS(h=1, input_size=30, loss=mq_loss,
              futr_exog_list=['_day_of_week', '_day_gap'],
              max_steps=300, val_check_steps=50,
              early_stop_patience_steps=5,
              scaler_type='identity', random_seed=42),
        TiDE(h=1, input_size=30, loss=mq_loss,
             futr_exog_list=['_day_of_week', '_day_gap'],
             max_steps=300, val_check_steps=50,
             early_stop_patience_steps=5,
             scaler_type='identity', random_seed=42),
    ]

    nf = NeuralForecast(models=models, freq='B')

    print(f"\n  Running cross-validation (test_size=30, n_windows=1)...")
    cv_results = nf.cross_validation(df=nf_df, val_size=30, n_windows=30)
    print(f"  CV complete. Shape: {cv_results.shape}")
    print(f"  Columns: {cv_results.columns.tolist()}")

    # Evaluate: for each test date, build 9×20 quantile matrix and check hit rate
    results = {}
    model_names = ['NHITS', 'TiDE']

    for model_name in model_names:
        print(f"\n  === {model_name} ===")

        # Find columns for this model
        q_rates = {}
        for q, col_suffix in Q_COL_MAP.items():
            col_name = f'{model_name}-{col_suffix}'
            if col_name not in cv_results.columns:
                print(f"    Column {col_name} not found!")
                continue

            # Get predictions: for each test date, each target_col has a prediction
            total_hits = 0
            total_pool = 0

            test_dates = sorted(cv_results['ds'].unique())
            for test_date in test_dates:
                actual_row = df[df['date'] == test_date]
                if actual_row.empty:
                    continue
                actual_nums = set(int(actual_row.iloc[0][tc]) for tc in target_cols)

                # Collect predicted values for all 20 positions at this quantile
                pred_nums = set()
                day_preds = cv_results[cv_results['ds'] == test_date]
                for _, row in day_preds.iterrows():
                    val = int(round(max(1, min(80, row[col_name]))))
                    pred_nums.add(val)

                if pred_nums:
                    hits = len(pred_nums & actual_nums)
                    total_hits += hits
                    total_pool += len(pred_nums)

            rate = total_hits / total_pool if total_pool > 0 else 0
            q_rates[f'q{q}'] = float(rate)
            print(f"    q{q}: {rate:.3f} ({total_hits}/{total_pool})")

        avg = np.mean(list(q_rates.values())) if q_rates else 0
        print(f"    Average: {avg:.3f} (baseline=0.250)")
        results[model_name] = {'quantile_rates': q_rates, 'avg': float(avg)}

    # AutoGluon reference
    print(f"\n  === AutoGluon (100-day backtest) ===")
    print(f"    Top-5=29.8%, Top-10=28.4%, Top-20=26.1%")
    print(f"    WE quantile avg: ~25.3%")
    results['AutoGluon'] = {'avg_we_quantile': 0.253, 'top5': 0.298, 'top10': 0.284}

    # Summary
    print(f"\n  {'='*50}")
    print(f"  Summary:")
    for name, info in results.items():
        avg = info.get('avg', info.get('avg_we_quantile', 0))
        print(f"    {name}: avg quantile precision = {avg:.3f}")

    with open(RESULTS_DIR / 'e20_summary.json', 'w') as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\n  Saved: {RESULTS_DIR / 'e20_summary.json'}")


if __name__ == '__main__':
    main()
