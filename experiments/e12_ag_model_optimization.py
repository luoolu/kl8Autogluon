#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E12: AutoGluon 1.5 模型优化实验

目标: 充分挖掘AG timeseries在KL8场景的能力, 寻找提升空间。

实验:
  A. 添加Toto模型 (AG 1.5新增, 151M参数)
  B. best_quality preset (auto nvw + refit)
  C. Chronos2全量fine-tune (不仅small)
  D. 自定义超参数 (TFT epochs, tabular boosting rounds)
  E. 恢复AutoETS/Theta (之前排除的)
  F. 增大time_limit (1800→3600s)
  G. 更多quantile levels
  H. 组合最优配置

方法: 对最近5天做 train→predict→与actual对比, 度量WQL和命中率。
      CPU模式: 用缩减配置快速验证方向。
"""

import os
import sys
import time
import json
import shutil
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from Tools.accuracy_first_engine import (
    load_data, get_actual, load_predictions_raw,
    compute_cross_model_signals, compute_cross_quantile_signals,
    PRED_DIR, BACKTEST_BASELINE_HIT_RATE as BASELINE,
)
from kl8Forecasting.backtest_window import resolve_backtest_dates

# Suppress warnings
os.environ.setdefault('HF_HUB_OFFLINE', '0')  # Allow model download for Toto
import warnings
warnings.filterwarnings('ignore')

EXPERIMENT_DIR = PROJECT_ROOT / "experiments" / "e12_results"
EXPERIMENT_DIR.mkdir(exist_ok=True)

QUANTILE_LEVELS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def prepare_ts_data(df: pd.DataFrame, target_cols: list[str], cutoff_date: str):
    """Prepare TimeSeriesDataFrame up to cutoff_date (exclusive).

    Uses synthetic sequential index (same as production kl8_forecasting.py)
    to avoid frequency inference issues with gaps.
    """
    from autogluon.timeseries import TimeSeriesDataFrame

    train_df = df[df['date'] < cutoff_date].copy().reset_index(drop=True)

    # Synthetic sequential index (same as production code)
    base_date = pd.Timestamp('2000-01-01')
    train_df['_ts_index'] = [base_date + pd.Timedelta(days=i) for i in range(len(train_df))]

    # Known covariates
    train_df['_day_of_week'] = train_df['date'].dt.dayofweek.astype(float)
    train_df['__day_gap'] = train_df['date'].diff().dt.days.fillna(1).clip(1, 15).astype(float)

    # Melt to long format
    id_vars = ['_ts_index', '_day_of_week', '__day_gap']
    long_df = train_df[id_vars + target_cols].melt(
        id_vars=id_vars,
        value_vars=target_cols,
        var_name='item_id',
        value_name='target',
    )
    long_df = long_df.rename(columns={'_ts_index': 'timestamp'})
    long_df['target'] = long_df['target'].astype(float)
    long_df = long_df.sort_values(['item_id', 'timestamp']).reset_index(drop=True)

    ts_data = TimeSeriesDataFrame.from_data_frame(
        long_df, id_column='item_id', timestamp_column='timestamp'
    )
    return ts_data, len(train_df)


def prepare_future_covariates(df: pd.DataFrame, target_cols: list[str],
                               cutoff_date: str, n_train: int,
                               prediction_length: int = 1):
    """Prepare future known covariates using synthetic index."""
    from autogluon.timeseries import TimeSeriesDataFrame

    base_date = pd.Timestamp('2000-01-01')
    # Future timestamps continue from where training ended
    future_dates = [base_date + pd.Timedelta(days=n_train + i)
                    for i in range(prediction_length)]

    # Actual forecast date for day_of_week
    actual_date = pd.Timestamp(cutoff_date)
    train_df = df[df['date'] < cutoff_date]
    last_train_date = train_df['date'].max() if len(train_df) > 0 else actual_date
    day_gap = (actual_date - last_train_date).days

    records = []
    for col in target_cols:
        for d in future_dates:
            records.append({
                'item_id': col,
                'timestamp': d,
                '_day_of_week': float(actual_date.dayofweek),
                '__day_gap': float(max(1, day_gap)),
            })

    future_df = pd.DataFrame(records)
    future_df['timestamp'] = pd.to_datetime(future_df['timestamp'])

    return TimeSeriesDataFrame.from_data_frame(
        future_df, id_column='item_id', timestamp_column='timestamp'
    )


def run_single_experiment(
    config_name: str,
    hyperparameters: dict,
    preset: str | None,
    extra_fit_kwargs: dict,
    df: pd.DataFrame,
    target_cols: list[str],
    test_date: str,
    time_limit: int = 600,
) -> dict | None:
    """Run a single train→predict experiment for one date."""
    from autogluon.timeseries import TimeSeriesPredictor

    out_dir = EXPERIMENT_DIR / config_name / test_date
    out_dir.mkdir(parents=True, exist_ok=True)
    model_dir = out_dir / "ag_models"

    ts_data, n_train = prepare_ts_data(df, target_cols, test_date)
    future_cov = prepare_future_covariates(df, target_cols, test_date, n_train)

    known_cov_names = ['_day_of_week', '__day_gap']

    predictor = TimeSeriesPredictor(
        prediction_length=1,
        path=str(model_dir),
        target='target',
        eval_metric='WQL',
        quantile_levels=QUANTILE_LEVELS,
        known_covariates_names=known_cov_names,
        verbosity=0,
    )

    fit_kwargs = {
        'train_data': ts_data,
        'time_limit': time_limit,
        'num_val_windows': 2,
        'excluded_model_types': ['AutoETS', 'DynamicOptimizedTheta'],
    }

    if preset:
        fit_kwargs['presets'] = preset
    if hyperparameters:
        fit_kwargs['hyperparameters'] = hyperparameters

    fit_kwargs.update(extra_fit_kwargs)

    t0 = time.time()
    try:
        predictor.fit(**fit_kwargs)
    except Exception as e:
        print(f"    [ERROR] fit failed: {e}")
        return None
    fit_time = time.time() - t0

    # Predict
    try:
        predictions = predictor.predict(ts_data, known_covariates=future_cov)
    except Exception as e:
        print(f"    [ERROR] predict failed: {e}")
        return None

    # Extract leaderboard
    try:
        lb = predictor.leaderboard(ts_data)
        models = lb['model'].tolist()
        scores = lb['score_val'].tolist()
    except Exception:
        models = []
        scores = []

    # Extract predictions per model
    pred_raw = {}
    for model_name in models:
        try:
            model_pred = predictor.predict(ts_data, model=model_name,
                                           known_covariates=future_cov)
            pred_raw[model_name] = {}
            for qcol in model_pred.columns:
                q_str = str(qcol)
                positions = []
                for col in target_cols:
                    v = model_pred.loc[col, qcol].values[0]
                    positions.append(int(round(max(1, min(80, v)))))
                pred_raw[model_name][q_str] = {
                    'positions': positions,
                    'set': set(positions),
                }
        except Exception:
            continue

    # Evaluate
    actual = get_actual(df, target_cols, test_date)
    if actual is None:
        return None

    # WE predictions
    we_pred = pred_raw.get('WeightedEnsemble', {})
    we_nums = set()
    for q, data in we_pred.items():
        we_nums |= data['set']

    # Top-K by frequency
    num_freq = Counter()
    for model in pred_raw:
        for q, data in pred_raw[model].items():
            for n in data['set']:
                num_freq[n] += 1
    sorted_nums = sorted(num_freq.keys(), key=lambda n: -num_freq[n])
    top5 = set(sorted_nums[:5])
    top10 = set(sorted_nums[:10])
    top20 = set(sorted_nums[:20])

    # CM/CQ signals
    cm_signals, _ = compute_cross_model_signals(pred_raw)
    cq_signals = compute_cross_quantile_signals(pred_raw)

    # CM_q0.6_ge8
    cm_set = cm_signals.get('CM_q0.6_ge8', set())
    cm_hits = len(actual & cm_set) if isinstance(cm_set, set) and cm_set else 0
    cm_pool = len(cm_set) if isinstance(cm_set, set) else 0

    result = {
        'config': config_name,
        'date': test_date,
        'fit_time': round(fit_time),
        'n_models': len(models),
        'models': models[:10],
        'wql_scores': dict(zip(models[:10], [round(s, 4) for s in scores[:10]])),
        'we_unique': len(we_nums),
        'top5_hits': len(actual & top5),
        'top10_hits': len(actual & top10),
        'top20_hits': len(actual & top20),
        'cm_q06_ge8': {'pool': cm_pool, 'hits': cm_hits},
        'total_unique': len(num_freq),
    }

    # Cleanup model dir to save space
    shutil.rmtree(model_dir, ignore_errors=True)

    return result


def run_experiment_suite(
    df: pd.DataFrame, target_cols: list[str], test_dates: list[str]
) -> dict[str, list]:
    """Run all experiment configs across test dates."""

    configs = {}

    # ── Baseline: current production config ──
    configs['A_baseline'] = {
        'hyperparameters': None,  # use default from preset
        'preset': 'high_quality',
        'extra': {'excluded_model_types': ['AutoETS', 'DynamicOptimizedTheta']},
        'time_limit': 600,
    }

    # ── B: Add Toto ──
    configs['B_with_toto'] = {
        'hyperparameters': {
            "SeasonalNaive": {},
            "RecursiveTabular": {},
            "DirectTabular": {},
            "TemporalFusionTransformer": {},
            "DeepAR": {},
            "Chronos2": [
                {},
                {"ag_args": {"name_suffix": "SmallFineTuned"},
                 "model_path": "autogluon/chronos-2-small",
                 "fine_tune": True, "eval_during_fine_tune": True},
            ],
            "Chronos": {"ag_args": {"name_suffix": "WithRegressor"},
                        "model_path": "bolt_small", "target_scaler": "standard",
                        "covariate_regressor": {"model_name": "CAT",
                                                "model_hyperparameters": {"iterations": 500}}},
            "Toto": {},
        },
        'preset': None,
        'extra': {},
        'time_limit': 900,
    }

    # ── C: best_quality preset ──
    configs['C_best_quality'] = {
        'hyperparameters': None,
        'preset': 'best_quality',
        'extra': {'excluded_model_types': ['AutoETS', 'DynamicOptimizedTheta']},
        'time_limit': 900,
    }

    # ── D: Restore AutoETS + Theta ──
    configs['D_all_models'] = {
        'hyperparameters': None,
        'preset': 'high_quality',
        'extra': {},  # no exclusions
        'time_limit': 600,
    }

    # ── E: Tabular-heavy (more boosting, no deep) ──
    configs['E_tabular_heavy'] = {
        'hyperparameters': {
            "SeasonalNaive": {},
            "RecursiveTabular": {"max_num_samples": 500_000},
            "DirectTabular": {"max_num_samples": 500_000},
        },
        'preset': None,
        'extra': {},
        'time_limit': 600,
    }

    # ── F: Deep-only (TFT + DeepAR + Chronos) ──
    configs['F_deep_only'] = {
        'hyperparameters': {
            "TemporalFusionTransformer": {},
            "DeepAR": {},
            "Chronos2": [
                {},
                {"ag_args": {"name_suffix": "SmallFineTuned"},
                 "model_path": "autogluon/chronos-2-small",
                 "fine_tune": True, "eval_during_fine_tune": True},
            ],
        },
        'preset': None,
        'extra': {},
        'time_limit': 600,
    }

    # ── G: Chronos2 full fine-tune ──
    configs['G_chronos2_full_ft'] = {
        'hyperparameters': {
            "SeasonalNaive": {},
            "RecursiveTabular": {},
            "DirectTabular": {},
            "Chronos2": {"fine_tune": True, "eval_during_fine_tune": True},
        },
        'preset': None,
        'extra': {},
        'time_limit': 900,
    }

    # ── H: More quantiles (add 0.05, 0.95) — handled at predictor level ──
    # Skipped: requires changing QUANTILE_LEVELS, test separately

    all_results = {}

    for config_name, cfg in configs.items():
        print(f"\n{'='*60}")
        print(f"  Config: {config_name}")
        print(f"{'='*60}")

        results = []
        for date_str in test_dates:
            print(f"  [{date_str}] ", end='', flush=True)
            r = run_single_experiment(
                config_name=config_name,
                hyperparameters=cfg['hyperparameters'],
                preset=cfg['preset'],
                extra_fit_kwargs=cfg.get('extra', {}),
                df=df,
                target_cols=target_cols,
                test_date=date_str,
                time_limit=cfg['time_limit'],
            )
            if r:
                print(f"OK ({r['fit_time']}s, {r['n_models']}models, "
                      f"T5={r['top5_hits']}/5 T10={r['top10_hits']}/10)")
                results.append(r)
            else:
                print("FAILED")

        all_results[config_name] = results

    return all_results


def compare_results(all_results: dict) -> None:
    """Compare all configs."""
    print("\n" + "=" * 80)
    print("实验结果对比")
    print("=" * 80)

    print(f"\n  {'Config':<25} {'天数':>4} {'T5命中':>7} {'T10命中':>8} {'T20命中':>8} "
          f"{'CM_ge8':>8} {'模型数':>6} {'时间':>6}")
    print("  " + "-" * 80)

    for config_name, results in all_results.items():
        if not results:
            print(f"  {config_name:<25} FAILED")
            continue

        n = len(results)
        t5 = sum(r['top5_hits'] for r in results) / (n * 5) * 100
        t10 = sum(r['top10_hits'] for r in results) / (n * 10) * 100
        t20 = sum(r['top20_hits'] for r in results) / (n * 20) * 100
        cm_h = sum(r['cm_q06_ge8']['hits'] for r in results)
        cm_p = sum(r['cm_q06_ge8']['pool'] for r in results)
        cm_r = cm_h / cm_p * 100 if cm_p > 0 else 0
        avg_models = np.mean([r['n_models'] for r in results])
        avg_time = np.mean([r['fit_time'] for r in results])

        marker = ' ★' if t5 > 28 else ''
        print(f"  {config_name:<25} {n:>4} {t5:>6.1f}% {t10:>7.1f}% {t20:>7.1f}% "
              f"{cm_r:>7.1f}% {avg_models:>5.0f} {avg_time:>5.0f}s{marker}")

    # Per-date detail
    print(f"\n  === 逐日Top-5命中 ===")
    dates = set()
    for results in all_results.values():
        for r in results:
            dates.add(r['date'])
    dates = sorted(dates)

    header = f"  {'日期':<12}"
    for config_name in all_results:
        short = config_name[:10]
        header += f" {short:>10}"
    print(header)

    for date in dates:
        row = f"  {date:<12}"
        for config_name, results in all_results.items():
            day_r = [r for r in results if r['date'] == date]
            if day_r:
                row += f" {day_r[0]['top5_hits']:>10}/5"
            else:
                row += f" {'—':>10}"
        print(row)

    # Model lists
    print(f"\n  === 各配置模型列表 ===")
    for config_name, results in all_results.items():
        if results:
            models = results[0].get('models', [])
            print(f"  {config_name}: {models}")


def run_analysis() -> None:
    print("=" * 80)
    print("E12: AutoGluon 1.5 模型优化实验")
    print("=" * 80)

    df, target_cols = load_data()

    # 选最近5个有predictions的日期做测试
    test_dates = resolve_backtest_dates(df[['date']], periods=5)
    print(f"\n测试日期: {test_dates}")
    print(f"注意: CPU模式, time_limit缩短, 结果为方向性验证")

    all_results = run_experiment_suite(df, target_cols, test_dates)

    compare_results(all_results)

    # Save results
    out_file = EXPERIMENT_DIR / "summary.json"
    serializable = {}
    for k, v in all_results.items():
        serializable[k] = v
    with open(out_file, 'w') as f:
        json.dump(serializable, f, indent=2, ensure_ascii=False, default=str)
    print(f"\n  Saved: {out_file}")

    print("\n" + "=" * 80)
    print("完成")
    print("=" * 80)


if __name__ == "__main__":
    run_analysis()
