#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
单模型日间Delta实验 — 测试每个模型的9分位频率变化是否有独立预测力

当前引擎:
- 主Delta(15%权重): 全模型×4分位的跨模型共识变化 → 30%, p=0.0004
- WE Delta(+3.0加分): 仅WeightedEnsemble的9分位频率变化, delta≥+3 → 46.2%, p=0.003

实验: 对每个模型(9个)分别计算9分位频率delta≥+3的命中率
"""

import os
import sys
import numpy as np
import pandas as pd
from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from scipy import stats as sp_stats

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from Tools.accuracy_first_engine import (
    load_data, get_actual, load_predictions_raw, PRED_DIR,
    BACKTEST_WINDOW_PERIODS, BACKTEST_BASELINE_HIT_RATE,
    compute_exact_hit_p_value,
)
from kl8Forecasting.backtest_window import resolve_backtest_dates


def run_per_model_delta_experiment(periods=BACKTEST_WINDOW_PERIODS):
    df, target_cols = load_data()
    test_dates = resolve_backtest_dates(df[['date']], periods=periods)

    # {model_name: [(date, nums_with_delta_ge3, actual), ...]}
    model_delta_records = defaultdict(list)
    # 全模型联合delta
    all_model_delta_records = []

    for date_str in test_dates:
        actual = get_actual(df, target_cols, date_str)
        if actual is None:
            continue

        pred_raw = load_predictions_raw(date_str)
        if pred_raw is None:
            continue

        # 找前一天
        dt = datetime.strptime(date_str, '%Y-%m-%d')
        prev_date = None
        for days_back in range(1, 5):
            candidate = (dt - timedelta(days=days_back)).strftime('%Y-%m-%d')
            if (PRED_DIR / candidate / 'predictions.csv').exists():
                prev_date = candidate
                break

        if prev_date is None:
            continue

        prev_pred = load_predictions_raw(prev_date)
        if prev_pred is None:
            continue

        # 对每个模型计算9分位频率delta
        all_model_surge = Counter()  # 所有模型delta≥+3的联合

        for model in pred_raw:
            if model not in prev_pred:
                continue

            freq_today = Counter()
            freq_prev = Counter()

            for q in ['0.1', '0.2', '0.3', '0.4', '0.5', '0.6', '0.7', '0.8', '0.9']:
                if q in pred_raw[model]:
                    for n in pred_raw[model][q]['set']:
                        freq_today[n] += 1
                if q in prev_pred[model]:
                    for n in prev_pred[model][q]['set']:
                        freq_prev[n] += 1

            # delta≥+3号码
            surge_nums = set()
            for n in range(1, 81):
                d = freq_today.get(n, 0) - freq_prev.get(n, 0)
                if d >= 3:
                    surge_nums.add(n)
                    all_model_surge[n] += 1

            if surge_nums:
                hits = len(actual & surge_nums)
                model_delta_records[model].append({
                    'date': date_str,
                    'pool': len(surge_nums),
                    'hits': hits,
                    'prec': hits / len(surge_nums),
                    'nums': sorted(surge_nums),
                })

        # 联合: 至少2个模型delta≥+3的号码
        union_nums = set(n for n, c in all_model_surge.items() if c >= 1)
        multi_nums = set(n for n, c in all_model_surge.items() if c >= 2)
        triple_nums = set(n for n, c in all_model_surge.items() if c >= 3)

        for label, nums in [('any_model_delta3', union_nums),
                            ('2+models_delta3', multi_nums),
                            ('3+models_delta3', triple_nums)]:
            if nums:
                hits = len(actual & nums)
                all_model_delta_records.append({
                    'label': label,
                    'date': date_str,
                    'pool': len(nums),
                    'hits': hits,
                    'prec': hits / len(nums),
                })

    # 打印结果
    print(f"{'='*80}")
    print(f"单模型9分位Delta≥+3 回测 ({periods}天)")
    print(f"{'='*80}")

    print(f"\n{'Model':<35} {'Days':>5} {'AvgPool':>8} {'HitRate':>8} {'Lift':>8} {'p-value':>10} {'Sig':>4}")
    print("-" * 82)

    results = []
    for model in sorted(model_delta_records.keys()):
        records = model_delta_records[model]
        if len(records) < 5:
            continue

        total_hits = sum(r['hits'] for r in records)
        total_pool = sum(r['pool'] for r in records)
        hit_rate = total_hits / total_pool if total_pool else 0
        avg_pool = np.mean([r['pool'] for r in records])
        lift = hit_rate - BACKTEST_BASELINE_HIT_RATE
        p_val = compute_exact_hit_p_value(records)
        sig = '***' if p_val < 0.001 else '**' if p_val < 0.01 else '*' if p_val < 0.05 else ''

        results.append({
            'model': model, 'days': len(records), 'avg_pool': avg_pool,
            'hit_rate': hit_rate, 'lift': lift, 'p_value': p_val,
        })

        tag = " ★" if hit_rate > 0.35 and p_val < 0.05 else ""
        print(f"  {model:<35} {len(records):>5} {avg_pool:>8.1f} {hit_rate:>8.1%} "
              f"{lift:>+8.1%} {p_val:>10.4f} {sig:>4}{tag}")

    # 联合策略
    print(f"\n--- 跨模型联合策略 ---")
    for label in ['any_model_delta3', '2+models_delta3', '3+models_delta3']:
        records = [r for r in all_model_delta_records if r['label'] == label]
        if len(records) < 5:
            print(f"  {label}: 样本不足({len(records)}天)")
            continue

        total_hits = sum(r['hits'] for r in records)
        total_pool = sum(r['pool'] for r in records)
        hit_rate = total_hits / total_pool if total_pool else 0
        avg_pool = np.mean([r['pool'] for r in records])
        p_val = compute_exact_hit_p_value(records)
        sig = '***' if p_val < 0.001 else '**' if p_val < 0.01 else '*' if p_val < 0.05 else ''

        print(f"  {label:<25} {len(records):>5}天 pool={avg_pool:.1f} "
              f"命中={hit_rate:.1%} lift={hit_rate-BACKTEST_BASELINE_HIT_RATE:+.1%} "
              f"p={p_val:.4f}{sig}")

    # 与现有WE delta对比
    print(f"\n--- 与现有WE Delta对比 ---")
    we_records = model_delta_records.get('WeightedEnsemble', [])
    if we_records:
        we_hits = sum(r['hits'] for r in we_records)
        we_pool = sum(r['pool'] for r in we_records)
        we_rate = we_hits / we_pool if we_pool else 0
        print(f"  WE Delta≥+3 (当前引擎已集成): {we_rate:.1%}, {len(we_records)}天, "
              f"pool={np.mean([r['pool'] for r in we_records]):.1f}")

    # 找最佳单模型
    best = max(results, key=lambda x: x['hit_rate']) if results else None
    if best and best['hit_rate'] > 0.30 and best['p_value'] < 0.05:
        print(f"\n  最佳单模型: {best['model']} ({best['hit_rate']:.1%}, p={best['p_value']:.4f})")
        if best['model'] != 'WeightedEnsemble' and best['hit_rate'] > we_rate + 0.03:
            print(f"  ✅ 优于WE({we_rate:.1%}), 建议集成")
        else:
            print(f"  ➡️ 与WE({we_rate:.1%})相当或更差, 不需要额外集成")
    else:
        print(f"\n  无显著优于WE的单模型delta信号")

    # 结论
    print(f"\n{'='*80}")
    print("结论")
    print(f"{'='*80}")

    significant = [r for r in results if r['p_value'] < 0.05 and r['hit_rate'] > BACKTEST_BASELINE_HIT_RATE]
    if significant:
        print(f"  显著有效的单模型delta ({len(significant)}个):")
        for r in sorted(significant, key=lambda x: -x['hit_rate']):
            print(f"    {r['model']}: {r['hit_rate']:.1%} (p={r['p_value']:.4f})")
    else:
        print(f"  ❌ 无单模型delta信号显著优于基线")

    noise_models = [r for r in results if r['p_value'] > 0.1]
    if noise_models:
        print(f"  证伪({len(noise_models)}个): {[r['model'] for r in noise_models]}")


if __name__ == '__main__':
    run_per_model_delta_experiment()
