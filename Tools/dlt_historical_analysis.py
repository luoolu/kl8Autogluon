#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
大乐透 (DLT) 历史统计分析

在模型训练/回测之前，先分析历史数据的统计特征，
为引擎信号设计提供数据基础。

分析维度:
  1. 号码频率分布 (全量/近期)
  2. 遗漏分布特征
  3. 连号/间距/奇偶/分区规律
  4. 可预测性评估 (自相关/熵)
  5. 对比 KL8 的可预测性

用法:
    python Tools/dlt_historical_analysis.py
"""

import pandas as pd
import numpy as np
from pathlib import Path
from collections import Counter
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = PROJECT_ROOT / "Data" / "dlt_data.csv"


def load_data():
    df = pd.read_csv(DATA_FILE)
    df['date'] = pd.to_datetime(df['date'])
    df = df.sort_values('date').reset_index(drop=True)
    return df


def analyze_frequency(df, cols, num_range, zone_name):
    """号码频率分析"""
    lo, hi = num_range
    n_draw = len(cols)
    n_periods = len(df)
    expected = n_periods * n_draw / (hi - lo + 1)

    freq = Counter()
    for _, row in df.iterrows():
        for c in cols:
            freq[int(row[c])] += 1

    print(f"\n{'=' * 60}")
    print(f"  {zone_name} 频率分析 ({n_periods} 期)")
    print(f"{'=' * 60}")
    print(f"  号码范围: {lo}-{hi}, 每期开{n_draw}个")
    print(f"  理论期望频率: {expected:.1f} 次/号码")

    freqs = [freq.get(n, 0) for n in range(lo, hi + 1)]
    print(f"  实际: 均值={np.mean(freqs):.1f}, 标准差={np.std(freqs):.1f}")
    print(f"  最高: #{max(freq, key=freq.get)}={max(freqs)}次")
    print(f"  最低: #{min(freq, key=freq.get) if freq else '-'}={min(freqs)}次")

    # 卡方齐性检验
    chi2, p = stats.chisquare(freqs, f_exp=[expected] * len(freqs))
    print(f"  卡方齐性检验: chi2={chi2:.2f}, p={p:.4f}")
    if p > 0.05:
        print(f"  结论: 号码分布均匀(p={p:.4f}>0.05) — 无系统偏差")
    else:
        print(f"  结论: 号码分布不均匀(p={p:.4f}<0.05) — 存在偏差")

    # 近100期 vs 全量对比
    recent = df.tail(100)
    freq_recent = Counter()
    for _, row in recent.iterrows():
        for c in cols:
            freq_recent[int(row[c])] += 1

    expected_recent = 100 * n_draw / (hi - lo + 1)
    freqs_recent = [freq_recent.get(n, 0) for n in range(lo, hi + 1)]
    chi2_r, p_r = stats.chisquare(freqs_recent, f_exp=[expected_recent] * len(freqs_recent))
    print(f"\n  近100期卡方: chi2={chi2_r:.2f}, p={p_r:.4f}")

    return freq, freq_recent


def analyze_overdue(df, cols, num_range, zone_name):
    """遗漏分析"""
    lo, hi = num_range
    print(f"\n{'=' * 60}")
    print(f"  {zone_name} 遗漏分析")
    print(f"{'=' * 60}")

    current_gap = {}
    max_gap = {}
    avg_gap = defaultdict_float = {}

    for n in range(lo, hi + 1):
        gaps = []
        last_seen = -1
        for idx in range(len(df)):
            row_nums = set(int(df.iloc[idx][c]) for c in cols)
            if n in row_nums:
                if last_seen >= 0:
                    gaps.append(idx - last_seen)
                last_seen = idx

        current = len(df) - 1 - last_seen if last_seen >= 0 else len(df)
        current_gap[n] = current
        max_gap[n] = max(gaps) if gaps else 0
        avg_gap[n] = np.mean(gaps) if gaps else 0

    # 当前遗漏Top-10
    sorted_gap = sorted(current_gap.items(), key=lambda x: -x[1])
    print(f"  当前遗漏 Top-10:")
    for n, g in sorted_gap[:10]:
        expected_gap = (hi - lo + 1) / len(cols)
        ratio = g / expected_gap
        print(f"    #{n:2d}: {g:3d}期 (期望{expected_gap:.1f}, 倍率{ratio:.1f}x)")

    # 遗漏分布
    all_gaps = list(current_gap.values())
    print(f"\n  遗漏统计: 均值={np.mean(all_gaps):.1f}, 中位数={np.median(all_gaps):.1f}, "
          f"最大={max(all_gaps)}, 标准差={np.std(all_gaps):.1f}")

    return current_gap


def analyze_patterns(df, cols, zone_name):
    """号码模式分析: 连号/奇偶/间距"""
    print(f"\n{'=' * 60}")
    print(f"  {zone_name} 模式分析")
    print(f"{'=' * 60}")

    n_draw = len(cols)
    consecutive_counts = []
    odd_counts = []
    sums = []
    spans = []

    for _, row in df.iterrows():
        nums = sorted([int(row[c]) for c in cols])
        sums.append(sum(nums))
        odd_counts.append(sum(1 for n in nums if n % 2 == 1))
        spans.append(nums[-1] - nums[0])

        # 连号
        consec = sum(1 for i in range(len(nums) - 1) if nums[i + 1] - nums[i] == 1)
        consecutive_counts.append(consec)

    print(f"  和值: 均值={np.mean(sums):.1f}, σ={np.std(sums):.1f}, 范围={min(sums)}-{max(sums)}")
    print(f"  奇数个数: 均值={np.mean(odd_counts):.1f} (期望{n_draw/2:.1f})")
    print(f"  连号组数: 均值={np.mean(consecutive_counts):.2f}")
    print(f"  跨度: 均值={np.mean(spans):.1f}")

    # 和值自相关
    from pandas import Series
    s = Series(sums)
    ac1 = s.autocorr(lag=1)
    ac2 = s.autocorr(lag=2)
    ac3 = s.autocorr(lag=3)
    print(f"\n  和值自相关: lag1={ac1:.3f}, lag2={ac2:.3f}, lag3={ac3:.3f}")
    if abs(ac1) < 0.05:
        print(f"  结论: 和值无显著自相关 — 类随机")
    else:
        print(f"  结论: 和值有弱自相关(lag1={ac1:.3f})")

    # 号码重复率 (本期与上期重叠)
    overlaps = []
    for i in range(1, len(df)):
        prev = set(int(df.iloc[i - 1][c]) for c in cols)
        curr = set(int(df.iloc[i][c]) for c in cols)
        overlaps.append(len(prev & curr))

    print(f"\n  与上期重叠: 均值={np.mean(overlaps):.2f}个 (随机期望={n_draw**2 / (max(int(df.iloc[0][cols[0]]) for _ in [1]) if False else 35):.2f})")

    return {
        'sum_mean': np.mean(sums),
        'sum_std': np.std(sums),
        'odd_mean': np.mean(odd_counts),
        'consec_mean': np.mean(consecutive_counts),
        'autocorr_lag1': ac1,
        'overlap_mean': np.mean(overlaps),
    }


def analyze_predictability(df, cols, num_range, zone_name):
    """可预测性评估"""
    lo, hi = num_range
    n_draw = len(cols)
    pool = hi - lo + 1
    baseline = n_draw / pool

    print(f"\n{'=' * 60}")
    print(f"  {zone_name} 可预测性评估")
    print(f"{'=' * 60}")
    print(f"  随机基线: {n_draw}/{pool} = {baseline*100:.1f}%")

    # 简单策略回测
    n_test = min(200, len(df) - 30)
    strategies = {}

    # 策略1: 频率法 (近30期最高频)
    hits_freq = 0
    total_freq = 0
    for i in range(30, 30 + n_test):
        recent = df.iloc[i - 30:i]
        freq = Counter()
        for _, row in recent.iterrows():
            for c in cols:
                freq[int(row[c])] += 1
        top_n = [n for n, _ in freq.most_common(n_draw)]
        actual = set(int(df.iloc[i][c]) for c in cols)
        hits_freq += len(set(top_n) & actual)
        total_freq += len(top_n)
    strategies['频率法(top-N)'] = hits_freq / total_freq if total_freq > 0 else 0

    # 策略2: 遗漏法 (当前遗漏最长)
    hits_overdue = 0
    total_overdue = 0
    for i in range(30, 30 + n_test):
        prev = df.iloc[:i]
        overdue = {}
        for n in range(lo, hi + 1):
            gap = 0
            for idx in range(len(prev) - 1, -1, -1):
                row_nums = set(int(prev.iloc[idx][c]) for c in cols)
                if n in row_nums:
                    break
                gap += 1
            overdue[n] = gap
        top_overdue = sorted(overdue, key=overdue.get, reverse=True)[:n_draw]
        actual = set(int(df.iloc[i][c]) for c in cols)
        hits_overdue += len(set(top_overdue) & actual)
        total_overdue += len(top_overdue)
    strategies['遗漏法(top-N)'] = hits_overdue / total_overdue if total_overdue > 0 else 0

    # 策略3: 上期号码
    hits_repeat = 0
    total_repeat = 0
    for i in range(1, 1 + n_test):
        prev_nums = set(int(df.iloc[i - 1][c]) for c in cols)
        actual = set(int(df.iloc[i][c]) for c in cols)
        hits_repeat += len(prev_nums & actual)
        total_repeat += len(prev_nums)
    strategies['上期重复'] = hits_repeat / total_repeat if total_repeat > 0 else 0

    print(f"\n  简单策略回测 ({n_test}期):")
    for name, rate in strategies.items():
        lift = (rate - baseline) * 100
        p_val = stats.binomtest(int(rate * n_test * n_draw), n_test * n_draw, baseline, alternative='greater').pvalue
        star = '***' if p_val < 0.001 else '**' if p_val < 0.01 else '*' if p_val < 0.05 else ''
        print(f"    {name:<20}: {rate*100:.1f}% (lift={lift:+.1f}%, p={p_val:.4f}{star})")

    print(f"\n  随机基线: {baseline*100:.1f}%")
    best = max(strategies, key=strategies.get)
    print(f"  最佳简单策略: {best} = {strategies[best]*100:.1f}%")

    return strategies


def main():
    df = load_data()
    front_cols = [f'front_{i}' for i in range(1, 6)]
    back_cols = [f'back_{i}' for i in range(1, 3)]

    print(f"大乐透历史分析 — {len(df)} 期 ({df['date'].min().date()} ~ {df['date'].max().date()})")

    # 前区分析
    analyze_frequency(df, front_cols, (1, 35), "前区(1-35)")
    analyze_overdue(df, front_cols, (1, 35), "前区(1-35)")
    analyze_patterns(df, front_cols, "前区(1-35)")
    analyze_predictability(df, front_cols, (1, 35), "前区(1-35)")

    # 后区分析
    analyze_frequency(df, back_cols, (1, 12), "后区(1-12)")
    analyze_overdue(df, back_cols, (1, 12), "后区(1-12)")
    analyze_patterns(df, back_cols, "后区(1-12)")
    analyze_predictability(df, back_cols, (1, 12), "后区(1-12)")


if __name__ == "__main__":
    main()
