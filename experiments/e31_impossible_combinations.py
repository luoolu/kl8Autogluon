#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E31: 找出"几乎不可能"的组合特征
=================================

关键差异: 实际开奖是20选, 我们要预测的是其中10/9号子集.
因此: 直接用实际20号开奖的特征过滤10号组无意义(如和值)

正确方法: 从历史实际20号中, 抽取所有可能的10/9号子集,
看哪些特征组合"绝对不可能"(频率=0或<0.01%).

只要候选10号组的特征落在历史从未出现的区域 → 就是不可能的.

特征:
  1. sum (和)
  2. span (跨度)
  3. min, max
  4. 各区数量
  5. 奇数个数
  6. 不同尾数
  7. 最大连号长度
"""

from __future__ import annotations

import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from Tools.accuracy_first_engine import load_data, get_actual
from kl8Forecasting.backtest_window import resolve_backtest_dates


def features(nums: list[int]):
    """Compute all features of a number combination."""
    s = sorted(nums)
    sum_v = sum(s)
    span = s[-1] - s[0]
    odd = sum(1 for n in s if n % 2 == 1)
    low = sum(1 for n in s if n <= 40)
    tails = len(set(n % 10 for n in s))

    # Zone counts (1-20, 21-40, 41-60, 61-80)
    z = [0, 0, 0, 0]
    for n in s:
        if n <= 20: z[0] += 1
        elif n <= 40: z[1] += 1
        elif n <= 60: z[2] += 1
        else: z[3] += 1

    # Max consecutive run
    max_run = 1
    cur = 1
    for i in range(1, len(s)):
        if s[i] == s[i-1] + 1:
            cur += 1
            max_run = max(max_run, cur)
        else:
            cur = 1

    # AC value (count of distinct differences)
    diffs = set()
    for i in range(len(s)):
        for j in range(i+1, len(s)):
            diffs.add(s[j] - s[i])
    ac = len(diffs) - (len(s) - 1)

    return {
        "sum": sum_v, "span": span, "odd": odd, "low": low,
        "tails": tails, "z0": z[0], "z1": z[1], "z2": z[2], "z3": z[3],
        "max_run": max_run, "ac": ac,
        "min": s[0], "max": s[-1],
    }


def collect_subset_features(df, target_cols, dates, n_per_group=10, sample_per_day=200):
    """对每天实际20号, 随机抽样200个k号子集, 收集特征分布."""
    import random
    rng = random.Random(2026)

    all_features = defaultdict(list)
    n_total = 0

    for date_str in dates:
        actual = get_actual(df, target_cols, date_str)
        if actual is None or len(actual) < n_per_group:
            continue
        actual_list = sorted(actual)

        # Sample random subsets
        for _ in range(sample_per_day):
            sub = rng.sample(actual_list, n_per_group)
            f = features(sub)
            for k, v in f.items():
                all_features[k].append(v)
            n_total += 1

    return all_features, n_total


def analyze(features_dict, n_total, n_per_group):
    """Find P0/P100 boundaries for each feature."""
    print(f"\n## {n_per_group}号子集特征分布 (n={n_total})", flush=True)
    print()
    print("| 特征 | min | P1 | P5 | mean | P95 | P99 | max |", flush=True)
    print("|------|-----|----|----|------|-----|-----|-----|", flush=True)

    boundaries = {}
    for feat in ["sum", "span", "odd", "low", "tails", "z0", "z1", "z2", "z3", "max_run", "ac", "min", "max"]:
        arr = np.array(features_dict[feat])
        p1, p5, p95, p99 = np.percentile(arr, [1, 5, 95, 99])
        mn, mx, mean = arr.min(), arr.max(), arr.mean()
        boundaries[feat] = (int(mn), int(p1), int(p5), int(p95), int(p99), int(mx))
        print(f"| {feat} | {mn} | {p1:.0f} | {p5:.0f} | {mean:.1f} | {p95:.0f} | {p99:.0f} | {mx} |", flush=True)

    return boundaries


def test_filter_impact(df, target_cols, dates, boundaries, n_per_group):
    """Test if filtering by hard boundaries kills any density."""
    from Tools.we_group_generator import (
        compute_hit_rates, build_scored_pool, generate_groups,
    )

    print(f"\n## {n_per_group}号 — 用P0/P100硬过滤的影响", flush=True)
    print()

    row_rates, col_rates = compute_hit_rates(df, target_cols, n_days=60)

    rejected_no_hits = 0
    rejected_with_hits = 0
    accepted_no_hits = 0
    accepted_with_hits = 0
    avg_h_acc = []
    avg_h_rej = []

    for date_str in dates:
        actual = get_actual(df, target_cols, date_str)
        if actual is None:
            continue
        pool = build_scored_pool(date_str, row_rates, col_rates, df, target_cols,
                                 min_rate=0.26, freshness_days=1)
        if not pool or len(pool) < n_per_group:
            continue
        # Generate 200 groups
        groups = generate_groups(pool, n_per_group, 200, seed=2026)
        actual_set = set(actual)

        for g in groups:
            nums = [sn.number for sn in g]
            f = features(nums)
            hits = len(set(nums) & actual_set)

            # Check if violates any P0/P100 boundary
            rejected = False
            for feat in ["sum", "span", "tails", "max_run"]:
                mn, _, _, _, _, mx = boundaries[feat]
                if f[feat] < mn or f[feat] > mx:
                    rejected = True
                    break

            if rejected:
                avg_h_rej.append(hits)
                if hits >= n_per_group - 2:
                    rejected_with_hits += 1
                else:
                    rejected_no_hits += 1
            else:
                avg_h_acc.append(hits)
                if hits >= n_per_group - 2:
                    accepted_with_hits += 1
                else:
                    accepted_no_hits += 1

    n_rej = rejected_with_hits + rejected_no_hits
    n_acc = accepted_with_hits + accepted_no_hits
    total = n_rej + n_acc

    if total == 0:
        return

    avg_acc = sum(avg_h_acc) / len(avg_h_acc) if avg_h_acc else 0
    avg_rej = sum(avg_h_rej) / len(avg_h_rej) if avg_h_rej else 0

    print(f"- 总组数: {total}", flush=True)
    print(f"- **被拒绝**: {n_rej} ({n_rej/total*100:.1f}%)", flush=True)
    print(f"  - 含有≥{n_per_group-2}命中: {rejected_with_hits} ({rejected_with_hits/n_rej*100:.2f}%)" if n_rej else "", flush=True)
    print(f"  - 均命中: {avg_rej:.2f}", flush=True)
    print(f"- **被接受**: {n_acc} ({n_acc/total*100:.1f}%)", flush=True)
    print(f"  - 含有≥{n_per_group-2}命中: {accepted_with_hits} ({accepted_with_hits/n_acc*100:.2f}%)" if n_acc else "", flush=True)
    print(f"  - 均命中: {avg_acc:.2f}", flush=True)

    if rejected_with_hits == 0 and n_rej > 0:
        print(f"\n✅ **过滤安全**: 被拒绝的组合从未含≥{n_per_group-2}命中, 可放心淘汰{n_rej}组", flush=True)
    elif rejected_with_hits > 0:
        loss_pct = rejected_with_hits / (rejected_with_hits + accepted_with_hits) * 100
        print(f"\n⚠️ **过滤会丢失**: {rejected_with_hits}组高命中, 损失率{loss_pct:.1f}%", flush=True)


def main():
    df, target_cols = load_data()
    dates = resolve_backtest_dates(df, start_date="2025-08-16")
    dates_recent = dates[-120:]  # use 120 days for boundary stats

    print(f"# E31: 找出'几乎不可能'的组合特征", flush=True)
    print(f"> 从{len(dates_recent)}天实际开奖中, 抽样k号子集统计特征边界", flush=True)

    for n in [10, 9]:
        features_dict, n_total = collect_subset_features(df, target_cols, dates_recent, n_per_group=n)
        boundaries = analyze(features_dict, n_total, n)

        # Test filter on most recent 60 days
        test_filter_impact(df, target_cols, dates[-60:], boundaries, n)


if __name__ == "__main__":
    main()
