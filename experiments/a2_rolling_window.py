#!/usr/bin/env python3
"""
A2: 滚动训练窗口实验
=====================
测试不同训练窗口长度对预测精度的影响。
当前使用全部历史(~1900期), 尝试只用最近500/800/1200期。

由于训练需要大量时间(每天~10min), 本实验使用已有predictions
通过分析不同时间段的信号稳定性来间接评估窗口效应。

直接方法需要重新训练, 这里先做可行性分析:
1. 分析早期(2025-08~10) vs 中期(2025-11~2026-01) vs 近期(2026-01~03)的信号质量变化
2. 检查模型输出是否随时间漂移
3. 如果发现显著差异, 再决定是否投入重新训练
"""

import os
import sys
import json
import pandas as pd
import numpy as np
from pathlib import Path
from collections import Counter, defaultdict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

DATA_FILE = PROJECT_ROOT / "Data" / "kl8_data.csv"
PRED_DIR = PROJECT_ROOT / "Forecasted" / "kl8"

from experiments.e1_signal_recalibration import (
    load_draw_data, get_actual_set, load_predictions,
    compute_all_cm_signals, compute_all_cq_signals,
    compute_exact_p_value, SignalRecord, get_valid_dates,
)


def analyze_temporal_drift(dates, df, target_cols):
    """分析信号质量在不同时期的变化."""
    print(f"\n{'='*60}")
    print(f"A2: 时间段信号质量分析 ({len(dates)}天)")
    print(f"{'='*60}")

    # Split into 3 equal periods
    n = len(dates)
    period_size = n // 3
    periods = {
        'early': dates[:period_size],
        'mid': dates[period_size:2*period_size],
        'late': dates[2*period_size:],
    }
    for name, pdates in periods.items():
        print(f"  {name}: {pdates[0]} ~ {pdates[-1]} ({len(pdates)}天)")

    # Key signals to track
    key_signals = [
        'CM_q0.6_ge8', 'CQ_RecursiveTabular_ge9', 'CQ_RecursiveTabular_ge8',
        'CM_q0.8_ge3', 'CM_q0.6_ge7',
    ]

    # Track per-period stats for key signals
    for sig_name in key_signals:
        print(f"\n  {sig_name}:")
        for period_name, pdates in periods.items():
            records = []
            for date_str in pdates:
                actual = get_actual_set(df, target_cols, date_str)
                pred = load_predictions(date_str)
                if actual is None or pred is None:
                    continue

                if sig_name.startswith('CM_'):
                    sigs = compute_all_cm_signals(pred)
                else:
                    sigs = compute_all_cq_signals(pred)

                sig_nums = sigs.get(sig_name)
                if sig_nums:
                    hits = len(actual & sig_nums)
                    records.append(SignalRecord(date_str, len(sig_nums), hits,
                                              hits / len(sig_nums)))

            if records:
                tp = sum(r.pool_size for r in records)
                th = sum(r.hits for r in records)
                prec = th / tp if tp else 0
                pval = compute_exact_p_value(records)
                print(f"    {period_name}: {len(records)}天, 精度={prec:.1%}, p={pval:.4f}")
            else:
                print(f"    {period_name}: 无触发")


def analyze_model_output_drift(dates, df, target_cols):
    """分析模型输出的时间漂移."""
    print(f"\n{'='*60}")
    print(f"模型输出漂移分析")
    print(f"{'='*60}")

    n = len(dates)
    period_size = n // 3
    periods = {
        'early': dates[:period_size],
        'mid': dates[period_size:2*period_size],
        'late': dates[2*period_size:],
    }

    # For each period, compute average hit rate per model
    models_of_interest = [
        'WeightedEnsemble', 'TemporalFusionTransformer', 'DeepAR',
        'RecursiveTabular', 'DirectTabular',
        'Chronos2', 'Chronos2SmallFineTuned',
    ]

    print(f"\n  模型×分位 Top-20 命中率:")
    print(f"  {'模型':<30} {'early':>8} {'mid':>8} {'late':>8} {'trend':>8}")
    print(f"  {'-'*30} {'-'*8} {'-'*8} {'-'*8} {'-'*8}")

    for model_name in models_of_interest:
        period_precs = {}
        for period_name, pdates in periods.items():
            hits_total = 0
            pool_total = 0
            for date_str in pdates:
                actual = get_actual_set(df, target_cols, date_str)
                pred = load_predictions(date_str)
                if actual is None or pred is None:
                    continue

                for m in pred:
                    if model_name not in m:
                        continue
                    # Use mean quantile
                    if 'mean' in pred[m]:
                        nums = pred[m]['mean']
                        pool_total += len(nums)
                        hits_total += len(actual & nums)

            prec = hits_total / pool_total if pool_total else 0
            period_precs[period_name] = prec

        trend = period_precs.get('late', 0) - period_precs.get('early', 0)
        trend_str = f"{trend:+.1%}" if abs(trend) > 0.005 else "≈"
        print(f"  {model_name:<30} {period_precs.get('early',0):>7.1%} "
              f"{period_precs.get('mid',0):>7.1%} "
              f"{period_precs.get('late',0):>7.1%} {trend_str:>8}")

    # Also check: does overall Top-5 drift?
    print(f"\n  引擎Top-N精度随时间变化:")
    from Tools.accuracy_first_engine import (
        hybrid_scoring, select_accuracy_first, load_predictions_raw,
    )

    for period_name, pdates in periods.items():
        top5_hits = 0
        top5_pool = 0
        s_star_hits = 0
        s_star_pool = 0

        for date_str in pdates:
            actual = get_actual_set(df, target_cols, date_str)
            pred_raw = load_predictions_raw(date_str)
            if actual is None or pred_raw is None:
                continue
            train_df = df[df['date'] < pd.Timestamp(date_str)]
            if len(train_df) < 100:
                continue

            sr = hybrid_scoring(pred_raw, train_df, target_cols, date_str)
            sorted_final = sorted(sr['final'].items(), key=lambda x: -x[1])
            top5 = set(n for n, _ in sorted_final[:5])
            top5_hits += len(actual & top5)
            top5_pool += 5

            sel = select_accuracy_first(sr)
            s_star_nums = set(n for n, _, _, _ in sel.get('S_star', []))
            s_star_sup = set(n for n, _, _, _ in sel.get('S_star_supplement', []))
            s_star_plus = s_star_nums | s_star_sup
            if s_star_plus:
                s_star_hits += len(actual & s_star_plus)
                s_star_pool += len(s_star_plus)

        top5_prec = top5_hits / top5_pool if top5_pool else 0
        ssp_prec = s_star_hits / s_star_pool if s_star_pool else 0
        print(f"  {period_name}: Top-5={top5_prec:.1%}, S★+={ssp_prec:.1%}")


def main():
    df, target_cols = load_draw_data()
    dates = get_valid_dates(min_models=9)
    print(f"有效日期: {len(dates)} ({dates[0]} ~ {dates[-1]})")

    analyze_temporal_drift(dates, df, target_cols)
    analyze_model_output_drift(dates, df, target_cols)

    print(f"\n{'='*60}")
    print(f"结论")
    print(f"{'='*60}")
    print("  如果信号和模型精度在时期间有显著漂移,")
    print("  说明较短的训练窗口可能更好地适应当前状态。")
    print("  如果无显著漂移, 则全量训练窗口是合理的。")


if __name__ == '__main__':
    main()
