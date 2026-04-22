#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E33: 深度特征挖掘 — 找到更可靠的淘汰规则
=========================================

用户反馈: 单行(分位)限制不靠谱, 因WE表行/列是模型预测结构, 非物理属性.
本实验: 完全基于历史实际开奖(Data/kl8_data.csv)挖掘物理特征边界.

探索特征:
  1. 质数个数 (primes in [1,80])
  2. 012路分布 (n%3)
  3. 大中小分布 (1-27/28-54/55-80)
  4. 尾号模式 (同尾最多几个)
  5. 连号对数 (consecutive pairs)
  6. AC值 (arithmetic complexity)
  7. 最近N期重复号
  8. 跨度分位
  9. 和值奇偶
 10. 最大间隔 (max gap)

目标: 找出P0-P99.9边界 → 组合若违反则淘汰.
"""

from __future__ import annotations

import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from Tools.accuracy_first_engine import load_data, get_actual
from kl8Forecasting.backtest_window import resolve_backtest_dates

# Precomputed primes in [1,80]
PRIMES = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79}


def extract_features(nums: list[int]) -> dict:
    s = sorted(nums)
    n = len(s)

    # Primes
    primes = sum(1 for v in s if v in PRIMES)

    # 012 路
    path = [sum(1 for v in s if v % 3 == i) for i in range(3)]
    path_max = max(path)
    path_min = min(path)
    path_zero = sum(1 for c in path if c == 0)

    # 大中小 (1-27, 28-54, 55-80)
    big = sum(1 for v in s if 55 <= v <= 80)
    mid = sum(1 for v in s if 28 <= v <= 54)
    small = sum(1 for v in s if 1 <= v <= 27)

    # Tail digits
    tails = Counter(v % 10 for v in s)
    max_same_tail = max(tails.values()) if tails else 0
    distinct_tails = len(tails)

    # Consecutive pairs
    consec_pairs = sum(1 for i in range(n-1) if s[i+1] == s[i]+1)

    # AC value
    diffs = set()
    for i in range(n):
        for j in range(i+1, n):
            diffs.add(s[j] - s[i])
    ac = len(diffs) - (n - 1)

    # Gaps
    gaps = [s[i+1] - s[i] for i in range(n-1)]
    max_gap = max(gaps) if gaps else 0
    min_gap = min(gaps) if gaps else 0

    # Basic
    sum_v = sum(s)
    span = s[-1] - s[0]
    odd = sum(1 for v in s if v % 2 == 1)

    # 10-decade分布
    decades = [sum(1 for v in s if 10*i+1 <= v <= 10*i+10) for i in range(8)]
    max_decade = max(decades)
    nonzero_decades = sum(1 for c in decades if c > 0)

    # 质数+奇数
    return {
        "primes": primes,
        "path_max": path_max,  # max count in 012路
        "path_min": path_min,
        "path_zero": path_zero,  # how many paths are empty
        "big": big,
        "mid": mid,
        "small": small,
        "max_same_tail": max_same_tail,
        "distinct_tails": distinct_tails,
        "consec_pairs": consec_pairs,
        "ac": ac,
        "max_gap": max_gap,
        "min_gap": min_gap,
        "sum": sum_v,
        "span": span,
        "odd": odd,
        "max_decade": max_decade,
        "nonzero_decades": nonzero_decades,
    }


def collect(df, target_cols, dates, n_per_group, sample_per_day=500):
    rng = random.Random(2026)
    features = defaultdict(list)
    for date_str in dates:
        actual = get_actual(df, target_cols, date_str)
        if actual is None or len(actual) < n_per_group:
            continue
        actual_list = sorted(actual)
        for _ in range(sample_per_day):
            sub = rng.sample(actual_list, n_per_group)
            f = extract_features(sub)
            for k, v in f.items():
                features[k].append(v)
    return features


def report(features, n_per_group):
    print(f"\n## {n_per_group}号子集特征边界 (n={len(features['sum'])})\n", flush=True)
    print("| 特征 | min | P0.5 | P1 | P5 | P50 | P95 | P99 | P99.5 | max |", flush=True)
    print("|------|-----|------|----|----|----|----|----|------|-----|", flush=True)

    boundaries = {}
    for k, vals in features.items():
        arr = np.array(vals)
        p05, p1, p5, p50, p95, p99, p995 = np.percentile(arr, [0.5, 1, 5, 50, 95, 99, 99.5])
        print(f"| {k} | {arr.min()} | {p05:.0f} | {p1:.0f} | {p5:.0f} | {p50:.0f} | {p95:.0f} | {p99:.0f} | {p995:.0f} | {arr.max()} |", flush=True)
        boundaries[k] = {
            "min": arr.min(), "p05": p05, "p1": p1, "p5": p5,
            "p95": p95, "p99": p99, "p995": p995, "max": arr.max(),
        }

    # Distribution details for key features
    print(flush=True)
    print("### 关键特征详细分布", flush=True)
    for k in ["primes", "path_max", "path_min", "path_zero",
              "big", "max_same_tail", "distinct_tails",
              "max_gap", "nonzero_decades"]:
        arr = np.array(features[k])
        cnt = Counter(arr.tolist())
        total = len(arr)
        parts = []
        for v in sorted(cnt.keys()):
            pct = cnt[v] / total * 100
            parts.append(f"{v}:{pct:.1f}%")
        print(f"- **{k}**: {' '.join(parts)}", flush=True)

    return boundaries


def recommend_rules(boundaries, n_per_group):
    print(f"\n## {n_per_group}号组推荐淘汰规则\n", flush=True)

    rules = []

    # 012 路: path_zero > 1 means 2+ paths empty (very unlikely)
    b = boundaries["path_zero"]
    if b["p995"] == 0:
        rules.append(f"- **012路**: 三路都要有号码 (path_zero=0, P99.5)")
    elif b["p99"] <= 1:
        rules.append(f"- **012路**: 最多1路空 (path_zero≤{int(b['p99'])}, P99)")

    # path_max: 某路超过N号太集中
    b = boundaries["path_max"]
    rules.append(f"- **单路最多**: ≤{int(b['p99'])} (P99={int(b['p99'])}, max={int(b['max'])})")

    # 尾号同尾
    b = boundaries["max_same_tail"]
    rules.append(f"- **同尾最多**: ≤{int(b['p99'])} (P99={int(b['p99'])})")

    # 不同尾数
    b = boundaries["distinct_tails"]
    rules.append(f"- **不同尾数**: ≥{int(b['p1'])} (P1={int(b['p1'])})")

    # AC
    b = boundaries["ac"]
    rules.append(f"- **AC值**: ≥{int(b['p1'])} (P1={int(b['p1'])})")

    # max_gap
    b = boundaries["max_gap"]
    rules.append(f"- **最大间隔**: ≤{int(b['p99'])} (P99, max={int(b['max'])})")

    # 大号
    b = boundaries["big"]
    rules.append(f"- **大号(55-80)**: ≥{int(b['p1'])} (P1)")

    # 小号
    b = boundaries["small"]
    rules.append(f"- **小号(1-27)**: ≤{int(b['p99'])} (P99)")

    # 质数
    b = boundaries["primes"]
    rules.append(f"- **质数**: [{int(b['p1'])},{int(b['p99'])}] (P1-P99)")

    # 10宽段最多
    b = boundaries["max_decade"]
    rules.append(f"- **10宽段最多**: ≤{int(b['p99'])}")

    # 非零10宽段数 (diversity)
    b = boundaries["nonzero_decades"]
    rules.append(f"- **覆盖10宽段数**: ≥{int(b['p1'])}")

    for r in rules:
        print(r, flush=True)


def main():
    df, target_cols = load_data()
    dates = resolve_backtest_dates(df, start_date="2025-08-16")

    print(f"# E33: 深度特征挖掘", flush=True)
    print(f"> {len(dates)}天 × 500样本/天", flush=True)

    for n in [10, 9]:
        features = collect(df, target_cols, dates, n_per_group=n, sample_per_day=500)
        boundaries = report(features, n)
        recommend_rules(boundaries, n)


if __name__ == "__main__":
    main()
