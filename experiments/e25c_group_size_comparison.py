#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E25c: 每组9号 vs 10号 规模对比
==============================

核心问题: 每组9号的命中率更容易达到9中8/9中9吗?

对比:
  每组10号: 10中7, 10中8, 10中9, 10中10
  每组9号:  9中7, 9中8, 9中9

组数: 30 / 50 / 100 / 200
新鲜度: D-1 (最优, 基于E25b结果)
策略: S1号码率 (最优, 基于E25b结果)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from Tools.accuracy_first_engine import load_data, get_actual
from Tools.we_grid_picker import _load_we_matrix, QUANTILES
from kl8Forecasting.backtest_window import resolve_backtest_dates

sys.path.insert(0, str(PROJECT_ROOT / "experiments"))
from e25b_group_scale_backtest import (
    compute_number_rates,
    generate_groups_fast,
)

PRED_DIR = PROJECT_ROOT / "Forecasted" / "kl8"


def run(df, target_cols, dates, fresh_days: int = 1):
    print(f"# E25c: 每组9号 vs 10号 规模对比", flush=True)
    print(f"> {len(dates)}天, D-{fresh_days}新鲜度, S1号码率排序", flush=True)
    print(flush=True)

    num_rates = compute_number_rates(df, target_cols, dates, fresh_days)

    # Pre-load daily data
    daily_data = []
    for i, date_str in enumerate(dates):
        actual = get_actual(df, target_cols, date_str)
        we = _load_we_matrix(date_str)
        if actual is None or we is None:
            continue

        grid = np.zeros((9, 20), dtype=int)
        for qi, q in enumerate(QUANTILES):
            if q in we:
                for ci in range(20):
                    grid[qi, ci] = we[q][ci]

        prev = [d for d in dates[:i] if d < date_str]
        exclude = set()
        for pd_ in prev[-fresh_days:] if fresh_days > 0 else []:
            ya = get_actual(df, target_cols, pd_)
            if ya:
                exclude |= set(ya)

        seen = set()
        pool_nums = []
        for r in range(9):
            for c in range(20):
                v = int(grid[r, c])
                if v < 1 or v > 80 or v in seen or v in exclude:
                    continue
                seen.add(v)
                pool_nums.append(v)

        if len(pool_nums) >= 10:
            daily_data.append((date_str, set(actual), pool_nums))

    print(f"有效回测天数: {len(daily_data)}", flush=True)
    print(flush=True)

    group_counts = [30, 50, 100, 200]
    max_gc = max(group_counts)

    for n_per_group in [10, 9]:
        print(f"\n## 每组 {n_per_group} 号", flush=True)
        print(flush=True)
        print(f"| 组数 | ≥{n_per_group-3}天数 | ≥{n_per_group-2}天数 "
              f"| ≥{n_per_group-1}天数 | ={n_per_group}天数 "
              f"| ≥{n_per_group-2}组数 | ={n_per_group-1}组数 | ={n_per_group}组数 "
              f"| 均命中 |", flush=True)
        print(f"|------|" + "------|" * 8, flush=True)

        # Pre-generate all groups (max size) per day
        all_day_hits = []
        for di, (date_str, actual_set, pool_nums) in enumerate(daily_data):
            sorted_pool = sorted(pool_nums, key=lambda v: -num_rates.get(v, 0.25))
            groups = generate_groups_fast(sorted_pool, max_gc, seed=2026, n_per_group=n_per_group)
            hits = [len(g & actual_set) for g in groups]
            all_day_hits.append(hits)

        for gc in group_counts:
            ge_minus3_days = 0  # >= n-3 hits in any group (e.g. 10中7, 9中6)
            ge_minus2_days = 0  # >= n-2 (10中8, 9中7)
            ge_minus1_days = 0  # >= n-1 (10中9, 9中8)
            full_days = 0      # = n (10中10, 9中9)

            ge_minus2_groups = 0
            minus1_groups = 0  # exactly n-1 hits
            full_groups = 0    # exactly n hits

            total_groups = 0
            total_hits = 0

            for hits in all_day_hits:
                subset = hits[:gc]
                total_groups += len(subset)
                total_hits += sum(subset)

                max_h = max(subset) if subset else 0
                if max_h >= n_per_group - 3:
                    ge_minus3_days += 1
                if max_h >= n_per_group - 2:
                    ge_minus2_days += 1
                if max_h >= n_per_group - 1:
                    ge_minus1_days += 1
                if max_h >= n_per_group:
                    full_days += 1

                for h in subset:
                    if h >= n_per_group - 2:
                        ge_minus2_groups += 1
                    if h == n_per_group - 1:
                        minus1_groups += 1
                    if h == n_per_group:
                        full_groups += 1

            n = len(all_day_hits)
            avg = total_hits / total_groups if total_groups else 0

            print(f"| {gc} "
                  f"| {ge_minus3_days}/{n}({ge_minus3_days/n*100:.0f}%) "
                  f"| {ge_minus2_days}/{n}({ge_minus2_days/n*100:.0f}%) "
                  f"| {ge_minus1_days}/{n}({ge_minus1_days/n*100:.0f}%) "
                  f"| {full_days}/{n}({full_days/n*100:.0f}%) "
                  f"| {ge_minus2_groups} "
                  f"| {minus1_groups} "
                  f"| {full_groups} "
                  f"| {avg:.2f} |", flush=True)

    print(flush=True)
    print("> 列说明:", flush=True)
    print("> - ≥N-3天数: 至少有1组达到 N中(N-3) 的天数 (e.g. 10号组的10中7, 9号组的9中6)", flush=True)
    print("> - ≥N-2天数: 10中8 / 9中7", flush=True)
    print("> - ≥N-1天数: 10中9 / 9中8", flush=True)
    print("> - =N天数:    10中10 / 9中9", flush=True)
    print("> - ≥N-2组数:  满足 N-2 命中的总组数", flush=True)


def main():
    df, target_cols = load_data()
    dates = resolve_backtest_dates(df, start_date="2025-08-16")
    dates = dates[-60:]

    # Compare D-1 (best from E25b)
    run(df, target_cols, dates, fresh_days=1)


if __name__ == "__main__":
    main()
