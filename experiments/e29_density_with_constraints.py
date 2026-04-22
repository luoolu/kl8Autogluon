#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E29: 严格约束后的密度验证 — 组数越少越好
======================================

测试现在 we_group_generator.py 的全约束(zone+奇偶+禁4连+min_rate=0.26)
在小组数下的命中密度.

对比组数: 1 / 3 / 5 / 10 / 15 / 20 / 30 / 50

每组指标:
  - 均命中
  - 单组≥7/≥8/≥9概率
  - K组里至少1组≥7/≥8概率 (覆盖率)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from Tools.accuracy_first_engine import load_data, get_actual
from Tools.we_grid_picker import _load_we_matrix, QUANTILES
from Tools.we_group_generator import (
    compute_hit_rates, build_scored_pool, generate_groups,
)
from kl8Forecasting.backtest_window import resolve_backtest_dates


def run(df, target_cols, dates, n_per_group):
    print(f"\n## 每组 {n_per_group} 号 (zone[2,3]+奇偶[3,7]+禁4连+≥26%)", flush=True)
    print(flush=True)

    row_rates, col_rates = compute_hit_rates(df, target_cols, n_days=60)

    max_gc = 50
    group_counts = [1, 3, 5, 10, 15, 20, 30, 50]

    all_day_hits = []  # list of list[int]
    pool_sizes = []

    for i, date_str in enumerate(dates):
        actual = get_actual(df, target_cols, date_str)
        if actual is None:
            continue
        pool = build_scored_pool(date_str, row_rates, col_rates, df, target_cols,
                                 min_rate=0.26, freshness_days=1)
        if not pool or len(pool) < n_per_group:
            continue

        groups = generate_groups(pool, n_per_group, max_gc, seed=2026)
        actual_set = set(actual)
        hits = [len(set(sn.number for sn in g) & actual_set) for g in groups]
        all_day_hits.append(hits)
        pool_sizes.append(len(pool))

    n_days = len(all_day_hits)
    avg_pool = sum(pool_sizes) / len(pool_sizes) if pool_sizes else 0
    print(f"> 有效{n_days}天, 平均池大小={avg_pool:.0f}", flush=True)
    print(flush=True)

    # Thresholds
    t7 = max(0, n_per_group - 3)
    t8 = max(0, n_per_group - 2)
    t9 = max(0, n_per_group - 1)
    tF = n_per_group

    print(f"| 组数 | 单组均命中 | 单组≥{t8} | 单组≥{t9} "
          f"| 至少1组≥{t8}天数 | 至少1组≥{t9}天数 | =全中天数 |", flush=True)
    print(f"|------|-----------|---------|---------|-----------------|-----------------|----------|", flush=True)

    for gc in group_counts:
        total_groups = 0
        total_hits = 0
        ge8_groups = 0
        ge9_groups = 0
        full_groups = 0

        days_with_ge8 = 0
        days_with_ge9 = 0
        days_with_full = 0

        for hits in all_day_hits:
            sub = hits[:gc]
            total_groups += len(sub)
            total_hits += sum(sub)
            for h in sub:
                if h >= t8: ge8_groups += 1
                if h >= t9: ge9_groups += 1
                if h >= tF: full_groups += 1
            if any(h >= t8 for h in sub): days_with_ge8 += 1
            if any(h >= t9 for h in sub): days_with_ge9 += 1
            if any(h >= tF for h in sub): days_with_full += 1

        if total_groups == 0:
            continue
        avg = total_hits / total_groups
        single_ge8 = ge8_groups / total_groups * 100
        single_ge9 = ge9_groups / total_groups * 100

        print(f"| {gc} | {avg:.2f} "
              f"| {single_ge8:.2f}% | {single_ge9:.2f}% "
              f"| {days_with_ge8}/{n_days}({days_with_ge8/n_days*100:.0f}%) "
              f"| {days_with_ge9}/{n_days}({days_with_ge9/n_days*100:.0f}%) "
              f"| {days_with_full}/{n_days}({days_with_full/n_days*100:.0f}%) |", flush=True)


def main():
    df, target_cols = load_data()
    dates = resolve_backtest_dates(df, start_date="2025-08-16")
    dates = dates[-60:]

    print(f"# E29: 严格约束后的密度验证", flush=True)
    print(f"> 60天回测, D-1新鲜度, ≥26%行列, 4区[2,3]约束, 奇偶[3,7], 禁4连号", flush=True)

    run(df, target_cols, dates, n_per_group=10)
    run(df, target_cols, dates, n_per_group=9)


if __name__ == "__main__":
    main()
