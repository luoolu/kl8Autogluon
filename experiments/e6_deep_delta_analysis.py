#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
KL8 日间变动信号深度研究 — 第一性原理全面分析

目标: 深挖日间变动信号的每个维度, 找到最强的可操作信号。

研究维度:
  1. 逐模型日间变动: 哪个模型的预测变化最有信息量?
  2. 逐分位日间变动: 哪个分位的变化最有信息量?
  3. 号码级频率变动: 号码在模型×分位矩阵中的出现频率变化
  4. 新入/退出号码: 今天新出现 vs 昨天消失的号码
  5. 位置级变动: 某号码在哪些位置(#1-#20)上出现的变化
  6. 集合级Jaccard日间变化: 与命中率的关系
  7. 3-fold交叉验证所有显著发现
"""

import sys
from pathlib import Path
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
from scipy import stats as sp_stats

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from Tools.accuracy_first_engine import (
    load_data, load_predictions_raw, get_actual,
    compute_cross_model_signals, compute_exact_hit_p_value,
    PRED_DIR, BACKTEST_BASELINE_HIT_RATE as BASELINE,
)
from kl8Forecasting.backtest_window import resolve_backtest_dates


def load_daily_pred_details(df, target_cols, dates):
    """加载每天的完整预测细节。"""
    daily = []
    valid_dates = []

    for date_str in dates:
        actual = get_actual(df, target_cols, date_str)
        if actual is None:
            continue
        pred_raw = load_predictions_raw(date_str)
        if pred_raw is None:
            continue

        # 每个号码在多少个model×quantile中出现
        num_freq = Counter()
        model_sets = {}
        for model in pred_raw:
            for q, data in pred_raw[model].items():
                key = f"{model}:{q}"
                model_sets[key] = data['set']
                for n in data['set']:
                    num_freq[n] += 1

        daily.append({
            'date': date_str,
            'actual': actual,
            'pred_raw': pred_raw,
            'num_freq': dict(num_freq),
            'model_sets': model_sets,
        })
        valid_dates.append(date_str)

    return daily, valid_dates


# ============================================================
# 研究1: 逐模型预测变动 vs 命中率
# ============================================================

def study_per_model_delta(daily):
    """哪个模型的日间预测变化最有预测力？"""
    print("\n" + "=" * 70)
    print("研究1: 逐模型日间变动 — 哪个模型的变化最有信息?")
    print("=" * 70)

    models = set()
    for d in daily:
        models.update(d['pred_raw'].keys())
    models = sorted(models)

    quantiles = ['0.1', '0.2', '0.3', '0.4', '0.5', '0.6', '0.7', '0.8', '0.9']

    print(f"\n  {'Model':<35} {'新入命中':>8} {'留存命中':>8} {'退出命中':>8} {'新入-留存':>10}")
    print("  " + "-" * 80)

    for model in models:
        new_hits, new_total = 0, 0
        stay_hits, stay_total = 0, 0
        exit_hits, exit_total = 0, 0

        for i in range(1, len(daily)):
            actual = daily[i]['actual']

            # 该模型所有分位的号码union
            today_union = set()
            prev_union = set()
            for q in quantiles:
                if model in daily[i]['pred_raw'] and q in daily[i]['pred_raw'][model]:
                    today_union |= daily[i]['pred_raw'][model][q]['set']
                if model in daily[i-1]['pred_raw'] and q in daily[i-1]['pred_raw'][model]:
                    prev_union |= daily[i-1]['pred_raw'][model][q]['set']

            new_nums = today_union - prev_union
            stay_nums = today_union & prev_union
            exit_nums = prev_union - today_union

            for n in new_nums:
                new_total += 1
                if n in actual:
                    new_hits += 1
            for n in stay_nums:
                stay_total += 1
                if n in actual:
                    stay_hits += 1
            for n in exit_nums:
                exit_total += 1
                if n in actual:
                    exit_hits += 1

        new_rate = new_hits / new_total if new_total else 0
        stay_rate = stay_hits / stay_total if stay_total else 0
        exit_rate = exit_hits / exit_total if exit_total else 0
        diff = new_rate - stay_rate

        marker = " ★" if abs(diff) > 0.03 else ""
        print(f"  {model:<35} {new_rate:>7.1%} {stay_rate:>7.1%} "
              f"{exit_rate:>7.1%} {diff:>+9.1%}{marker}")


# ============================================================
# 研究2: 号码频率变动幅度 vs 命中率
# ============================================================

def study_freq_delta_magnitude(daily):
    """号码在model×quantile矩阵中的出现频率变化幅度与命中率。"""
    print("\n" + "=" * 70)
    print("研究2: 号码频率变动幅度 vs 命中率")
    print("=" * 70)
    print("  频率 = 号码在多少个model×quantile组合中出现 (max~90)")

    buckets = defaultdict(lambda: {'hit': 0, 'total': 0})

    for i in range(1, len(daily)):
        actual = daily[i]['actual']
        today_freq = daily[i]['num_freq']
        prev_freq = daily[i-1]['num_freq']

        for n in range(1, 81):
            delta = today_freq.get(n, 0) - prev_freq.get(n, 0)

            if delta >= 5:
                bucket = 'surge(Δ≥+5)'
            elif delta >= 2:
                bucket = 'rise(+2~+4)'
            elif delta >= 0:
                bucket = 'stable(0~+1)'
            elif delta >= -2:
                bucket = 'dip(-1~-2)'
            else:
                bucket = 'drop(Δ≤-3)'

            buckets[bucket]['total'] += 1
            if n in actual:
                buckets[bucket]['hit'] += 1

    print(f"\n  {'Bucket':<20} {'Total':>8} {'Hits':>8} {'Rate':>7} {'vs Base':>9}")
    print("  " + "-" * 55)
    for bucket in ['surge(Δ≥+5)', 'rise(+2~+4)', 'stable(0~+1)', 'dip(-1~-2)', 'drop(Δ≤-3)']:
        d = buckets[bucket]
        if d['total'] == 0:
            continue
        rate = d['hit'] / d['total']
        print(f"  {bucket:<20} {d['total']:>8} {d['hit']:>8} {rate:>6.1%} "
              f"{rate - BASELINE:>+8.1%}")


# ============================================================
# 研究3: 条件分析 — Top-K内号码的频率变动
# ============================================================

def study_topk_freq_delta(daily):
    """仅对Top-10/20号码分析频率变动效果。"""
    print("\n" + "=" * 70)
    print("研究3: Top-K号码的频率变动 (条件分析)")
    print("=" * 70)

    for k in [10, 20]:
        buckets = defaultdict(lambda: {'hit': 0, 'total': 0})

        for i in range(1, len(daily)):
            actual = daily[i]['actual']
            today_freq = daily[i]['num_freq']
            prev_freq = daily[i-1]['num_freq']

            # Top-K by today's frequency
            sorted_nums = sorted(range(1, 81), key=lambda n: -today_freq.get(n, 0))
            topk = set(sorted_nums[:k])

            for n in topk:
                delta = today_freq.get(n, 0) - prev_freq.get(n, 0)

                if delta >= 3:
                    bucket = 'surge(Δ≥+3)'
                elif delta >= 1:
                    bucket = 'rise(+1~+2)'
                elif delta == 0:
                    bucket = 'stable(0)'
                elif delta >= -2:
                    bucket = 'dip(-1~-2)'
                else:
                    bucket = 'drop(Δ≤-3)'

                buckets[bucket]['total'] += 1
                if n in actual:
                    buckets[bucket]['hit'] += 1

        print(f"\n  Top-{k} 号码的频率变动:")
        print(f"  {'Bucket':<20} {'Total':>8} {'Hits':>8} {'Rate':>7} {'vs Base':>9}")
        print("  " + "-" * 55)
        for bucket in ['surge(Δ≥+3)', 'rise(+1~+2)', 'stable(0)', 'dip(-1~-2)', 'drop(Δ≤-3)']:
            d = buckets[bucket]
            if d['total'] == 0:
                continue
            rate = d['hit'] / d['total']
            print(f"  {bucket:<20} {d['total']:>8} {d['hit']:>8} {rate:>6.1%} "
                  f"{rate - BASELINE:>+8.1%}")


# ============================================================
# 研究4: 多日频率趋势 (2/3/5日)
# ============================================================

def study_multiday_freq_trend(daily):
    """多日频率趋势: 连续N天频率持续上升/下降的号码命中率。"""
    print("\n" + "=" * 70)
    print("研究4: 多日频率趋势 (连续上升/下降)")
    print("=" * 70)

    for window in [2, 3, 5]:
        rising_hits = {'hit': 0, 'total': 0}
        falling_hits = {'hit': 0, 'total': 0}
        mixed_hits = {'hit': 0, 'total': 0}

        for i in range(window, len(daily)):
            actual = daily[i]['actual']
            today_freq = daily[i]['num_freq']

            # Top-20 by today frequency
            sorted_nums = sorted(range(1, 81), key=lambda n: -today_freq.get(n, 0))
            top20 = set(sorted_nums[:20])

            for n in top20:
                # 过去window天的频率序列
                freqs = [daily[j]['num_freq'].get(n, 0) for j in range(i - window, i + 1)]

                # 检查是否单调
                diffs = [freqs[j+1] - freqs[j] for j in range(len(freqs)-1)]
                all_rising = all(d > 0 for d in diffs)
                all_falling = all(d < 0 for d in diffs)

                if all_rising:
                    rising_hits['total'] += 1
                    if n in actual:
                        rising_hits['hit'] += 1
                elif all_falling:
                    falling_hits['total'] += 1
                    if n in actual:
                        falling_hits['hit'] += 1
                else:
                    mixed_hits['total'] += 1
                    if n in actual:
                        mixed_hits['hit'] += 1

        print(f"\n  {window}日连续趋势 (Top-20号码):")
        for label, data in [('连续上升', rising_hits), ('混合', mixed_hits), ('连续下降', falling_hits)]:
            if data['total'] == 0:
                continue
            rate = data['hit'] / data['total']
            print(f"    {label}: {rate:.1%} ({data['hit']}/{data['total']}) "
                  f"vs基线 {rate - BASELINE:+.1%}")


# ============================================================
# 研究5: 逐分位变动分析
# ============================================================

def study_per_quantile_delta(daily):
    """哪个分位的号码变动最有预测力？"""
    print("\n" + "=" * 70)
    print("研究5: 逐分位日间变动 — 哪个分位的新入号码最准?")
    print("=" * 70)

    quantiles = ['0.1', '0.2', '0.3', '0.4', '0.5', '0.6', '0.7', '0.8', '0.9', 'mean']

    print(f"\n  {'Quantile':>10} {'新入命中':>8} {'n':>6} {'留存命中':>8} {'n':>6} {'差异':>8}")
    print("  " + "-" * 55)

    for q in quantiles:
        new_hits, new_total = 0, 0
        stay_hits, stay_total = 0, 0

        for i in range(1, len(daily)):
            actual = daily[i]['actual']

            # 该分位下所有模型的号码union
            today_q = set()
            prev_q = set()
            for model in daily[i]['pred_raw']:
                if q in daily[i]['pred_raw'][model]:
                    today_q |= daily[i]['pred_raw'][model][q]['set']
            for model in daily[i-1]['pred_raw']:
                if q in daily[i-1]['pred_raw'][model]:
                    prev_q |= daily[i-1]['pred_raw'][model][q]['set']

            for n in today_q - prev_q:
                new_total += 1
                if n in actual:
                    new_hits += 1
            for n in today_q & prev_q:
                stay_total += 1
                if n in actual:
                    stay_hits += 1

        new_rate = new_hits / new_total if new_total else 0
        stay_rate = stay_hits / stay_total if stay_total else 0
        print(f"  {q:>10} {new_rate:>7.1%} {new_total:>6} {stay_rate:>7.1%} "
              f"{stay_total:>6} {new_rate - stay_rate:>+7.1%}")


# ============================================================
# 研究6: 3-fold交叉验证关键发现
# ============================================================

def study_3fold_validation(daily):
    """对关键发现做3-fold交叉验证。"""
    print("\n" + "=" * 70)
    print("研究6: 3-fold交叉验证")
    print("=" * 70)

    n = len(daily)
    np.random.seed(42)
    indices = np.arange(1, n)  # 跳过第0天(无前日)
    np.random.shuffle(indices)
    folds = np.array_split(indices, 3)

    for fold_idx in range(3):
        test_indices = set(folds[fold_idx])

        # 频率变动分析
        surge_hits, surge_total = 0, 0
        drop_hits, drop_total = 0, 0
        new_hits, new_total = 0, 0
        stay_hits, stay_total = 0, 0

        for i in test_indices:
            actual = daily[i]['actual']
            today_freq = daily[i]['num_freq']
            prev_freq = daily[i-1]['num_freq']

            sorted_nums = sorted(range(1, 81), key=lambda nn: -today_freq.get(nn, 0))
            top10 = set(sorted_nums[:10])

            for nn in top10:
                delta = today_freq.get(nn, 0) - prev_freq.get(nn, 0)
                if delta >= 3:
                    surge_total += 1
                    if nn in actual:
                        surge_hits += 1
                elif delta <= -3:
                    drop_total += 1
                    if nn in actual:
                        drop_hits += 1

            # 新入 vs 留存 (全模型union)
            today_all = set()
            prev_all = set()
            for m in daily[i]['pred_raw']:
                for q_data in daily[i]['pred_raw'][m].values():
                    today_all |= q_data['set']
            for m in daily[i-1]['pred_raw']:
                for q_data in daily[i-1]['pred_raw'][m].values():
                    prev_all |= q_data['set']

            for nn in (today_all - prev_all) & top10:
                new_total += 1
                if nn in actual:
                    new_hits += 1
            for nn in (today_all & prev_all) & top10:
                stay_total += 1
                if nn in actual:
                    stay_hits += 1

        surge_rate = surge_hits / surge_total if surge_total else 0
        drop_rate = drop_hits / drop_total if drop_total else 0
        new_rate = new_hits / new_total if new_total else 0
        stay_rate = stay_hits / stay_total if stay_total else 0

        print(f"\n  Fold {fold_idx+1} ({len(test_indices)}天):")
        print(f"    频率激增(Δ≥+3): {surge_rate:.1%} ({surge_hits}/{surge_total})")
        print(f"    频率暴跌(Δ≤-3): {drop_rate:.1%} ({drop_hits}/{drop_total})")
        print(f"    Top-10新入者:    {new_rate:.1%} ({new_hits}/{new_total})")
        print(f"    Top-10留存者:    {stay_rate:.1%} ({stay_hits}/{stay_total})")


# ============================================================
# 研究7: 日间变动的最终综合信号
# ============================================================

def study_composite_delta_signal(daily):
    """组合最强的变动信号, 看组合效果。"""
    print("\n" + "=" * 70)
    print("研究7: 综合变动信号 (频率激增 + 新入者 + 连续上升)")
    print("=" * 70)

    all_hits, all_total = 0, 0
    any_signal_hits, any_signal_total = 0, 0

    for i in range(2, len(daily)):  # 需要至少2天历史
        actual = daily[i]['actual']
        today_freq = daily[i]['num_freq']
        prev_freq = daily[i-1]['num_freq']
        prev2_freq = daily[i-2]['num_freq']

        sorted_nums = sorted(range(1, 81), key=lambda n: -today_freq.get(n, 0))
        top10 = set(sorted_nums[:10])

        for n in top10:
            all_total += 1
            if n in actual:
                all_hits += 1

            # 综合信号: 频率激增 OR 2日连续上升
            delta1 = today_freq.get(n, 0) - prev_freq.get(n, 0)
            delta2 = prev_freq.get(n, 0) - prev2_freq.get(n, 0)

            has_surge = delta1 >= 3
            has_2day_rise = delta1 > 0 and delta2 > 0

            if has_surge or has_2day_rise:
                any_signal_total += 1
                if n in actual:
                    any_signal_hits += 1

    all_rate = all_hits / all_total if all_total else 0
    signal_rate = any_signal_hits / any_signal_total if any_signal_total else 0
    no_signal_total = all_total - any_signal_total
    no_signal_hits = all_hits - any_signal_hits
    no_signal_rate = no_signal_hits / no_signal_total if no_signal_total else 0

    print(f"\n  Top-10整体: {all_rate:.1%} ({all_hits}/{all_total})")
    print(f"  有变动信号: {signal_rate:.1%} ({any_signal_hits}/{any_signal_total}) vs基线 {signal_rate - BASELINE:+.1%}")
    print(f"  无变动信号: {no_signal_rate:.1%} ({no_signal_hits}/{no_signal_total}) vs基线 {no_signal_rate - BASELINE:+.1%}")
    print(f"  差异: {signal_rate - no_signal_rate:+.1%}")


def run_analysis():
    print("=" * 70)
    print("KL8 日间变动信号深度研究")
    print("=" * 70)

    df, target_cols = load_data()
    test_dates = resolve_backtest_dates(df[['date']], periods=201)
    print(f"\n回测窗口: {test_dates[0]} ~ {test_dates[-1]} ({len(test_dates)}天)")
    print("加载每日预测细节...", flush=True)

    daily, valid_dates = load_daily_pred_details(df, target_cols, test_dates)
    print(f"有效天数: {len(daily)}")

    study_per_model_delta(daily)
    study_freq_delta_magnitude(daily)
    study_topk_freq_delta(daily)
    study_multiday_freq_trend(daily)
    study_per_quantile_delta(daily)
    study_3fold_validation(daily)
    study_composite_delta_signal(daily)

    print("\n" + "=" * 70)
    print("完成")
    print("=" * 70)


if __name__ == "__main__":
    run_analysis()
