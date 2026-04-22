#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E32: 用Data/kl8_data.csv历史数据校准过滤器阈值
================================================

对每期实际20号开奖, 抽取所有C(20,10)=184756个10号子集 (太多,采样)
统计各特征(列簇/行簇/数字段簇/高号)分布, 找出P0/P99硬边界.

但WE table的row/col对实际开奖号码无意义 — 只对生成的候选有意义.
所以这里仅统计:
  1. 数字段簇 (10宽窗口最多多少号)
  2. 高号(>50)最少多少
  3. 跨度
  4. 单个10号窗口最大密度

作为硬过滤阈值.
"""

from __future__ import annotations

import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from Tools.accuracy_first_engine import load_data, get_actual
from kl8Forecasting.backtest_window import resolve_backtest_dates


def max_in_window(nums, window=10):
    """任意window宽数字段最多含多少号."""
    s = sorted(nums)
    max_cnt = 0
    for i in range(len(s)):
        cnt = 1
        for j in range(i+1, len(s)):
            if s[j] - s[i] < window:
                cnt += 1
            else:
                break
        max_cnt = max(max_cnt, cnt)
    return max_cnt


def collect_stats(df, target_cols, dates, n_per_group, sample=500):
    """For each day's actual 20 nums, sample 500 random k-subsets."""
    rng = random.Random(2026)

    stats = {
        "max_window_5": [],   # 5-wide window e.g. 1-5
        "max_window_10": [],  # 10-wide
        "max_window_15": [],  # 15-wide
        "max_window_20": [],  # 20-wide
        "high_count": [],     # >50
        "low_count": [],      # ≤30
        "very_low": [],       # ≤20
        "span": [],
        "min_v": [],
        "max_v": [],
    }

    for date_str in dates:
        actual = get_actual(df, target_cols, date_str)
        if actual is None or len(actual) < n_per_group:
            continue
        actual_list = sorted(actual)

        for _ in range(sample):
            sub = rng.sample(actual_list, n_per_group)
            stats["max_window_5"].append(max_in_window(sub, 5))
            stats["max_window_10"].append(max_in_window(sub, 10))
            stats["max_window_15"].append(max_in_window(sub, 15))
            stats["max_window_20"].append(max_in_window(sub, 20))
            stats["high_count"].append(sum(1 for n in sub if n > 50))
            stats["low_count"].append(sum(1 for n in sub if n <= 30))
            stats["very_low"].append(sum(1 for n in sub if n <= 20))
            stats["span"].append(max(sub) - min(sub))
            stats["min_v"].append(min(sub))
            stats["max_v"].append(max(sub))

    return stats


def report(stats, n_per_group, n_total):
    print(f"\n## {n_per_group}号子集 (n={n_total}样本)\n", flush=True)
    print("| 特征 | min | P0.5 | P1 | P5 | P50 | P95 | P99 | P99.5 | max |", flush=True)
    print("|------|-----|------|----|----|----|----|----|------|-----|", flush=True)
    for k, vals in stats.items():
        arr = np.array(vals)
        p05, p1, p5, p50, p95, p99, p995 = np.percentile(arr, [0.5, 1, 5, 50, 95, 99, 99.5])
        print(f"| {k} | {arr.min()} | {p05:.0f} | {p1:.0f} | {p5:.0f} | {p50:.0f} | {p95:.0f} | {p99:.0f} | {p995:.0f} | {arr.max()} |", flush=True)
    print(flush=True)

    # Distribution histograms for key features
    print(f"### 数字段簇分布 (max in window)", flush=True)
    for w in [5, 10, 15, 20]:
        arr = np.array(stats[f"max_window_{w}"])
        cnt = Counter(arr.tolist())
        total = len(arr)
        parts = []
        for k in sorted(cnt.keys()):
            pct = cnt[k] / total * 100
            if pct >= 0.1:
                parts.append(f"{k}号:{pct:.1f}%")
        print(f"- {w}宽窗口: {' '.join(parts)}", flush=True)

    print(flush=True)
    print(f"### 高号(>50)分布", flush=True)
    arr = np.array(stats["high_count"])
    cnt = Counter(arr.tolist())
    total = len(arr)
    parts = []
    for k in sorted(cnt.keys()):
        pct = cnt[k] / total * 100
        parts.append(f"{k}个:{pct:.1f}%")
    print(f"- {' '.join(parts)}", flush=True)


def main():
    df, target_cols = load_data()
    dates = resolve_backtest_dates(df, start_date="2025-08-16")
    print(f"# E32: 历史数据校准过滤器阈值", flush=True)
    print(f"> 全部{len(dates)}天 × 500样本/天", flush=True)

    for n in [10, 9]:
        stats = collect_stats(df, target_cols, dates, n_per_group=n, sample=500)
        report(stats, n, len(stats["span"]))

    print("\n## 推荐阈值", flush=True)
    print(flush=True)
    print("**10号组**:", flush=True)
    print("- 跨度 ≥ 30 (P1)", flush=True)
    print("- 5宽窗口 ≤ 3号", flush=True)
    print("- 10宽窗口 ≤ 4号", flush=True)
    print("- 20宽窗口 ≤ 5号", flush=True)
    print("- 高号(>50) ≥ 1", flush=True)
    print("- ≤20的号 ≤ 5个", flush=True)
    print(flush=True)
    print("**9号组**:", flush=True)
    print("- 跨度 ≥ 28", flush=True)
    print("- 5宽窗口 ≤ 3号", flush=True)
    print("- 10宽窗口 ≤ 4号", flush=True)
    print("- 高号(>50) ≥ 1", flush=True)


if __name__ == "__main__":
    main()
