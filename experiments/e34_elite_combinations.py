#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E34: 精英组合枚举策略 — 用尽量少的组追求10中9/9中8
=======================================================

思路转变: 不追求多样性, 追求"全是精华"
- 从池中选top-M号码 (M = 15-20)
- 枚举所有 C(M, K) 组合 (K=10/9)
- 按 sum(个体历史命中率) 排序
- 过滤掉违反物理约束的组合
- 输出top-N

这样每个组都由高命中率号码组成, 互相可能重叠, 但命中概率最大化.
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
from Tools.we_grid_picker import _load_we_matrix, QUANTILES
from Tools.we_group_generator import (
    compute_hit_rates, build_scored_pool,
    _has_consecutive, _odd_count_ok, _column_cluster_ok,
    _distribution_ok, _max_in_window,
)
from kl8Forecasting.backtest_window import resolve_backtest_dates


def compute_per_number_rates(df, target_cols, dates, freshness=1):
    """Compute individual hit rate for each number (from dedup+D-1 pool history)."""
    num_h = Counter()
    num_t = Counter()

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
        for pd_ in prev[-freshness:] if freshness > 0 else []:
            ya = get_actual(df, target_cols, pd_)
            if ya:
                exclude |= set(ya)

        seen = set()
        actual_set = set(actual)
        for r in range(9):
            for c in range(20):
                v = int(grid[r, c])
                if v < 1 or v > 80 or v in seen or v in exclude:
                    continue
                seen.add(v)
                num_t[v] += 1
                if v in actual_set:
                    num_h[v] += 1

    return {v: num_h[v] / num_t[v] for v in num_t if num_t[v] >= 3}


def elite_enumeration(pool, num_rates, n_per_group=10, n_groups=30,
                     top_m=18, seed=2026):
    """
    Enumerate top-M highest-rate numbers and their combinations.

    Returns: list of list[ScoredNumber] sorted by expected hit rate.
    """
    if len(pool) < n_per_group:
        return []

    # Rerank pool by individual historical rate
    pool_rated = sorted(pool, key=lambda sn: -num_rates.get(sn.number, 0.25))
    elite = pool_rated[:min(top_m, len(pool_rated))]

    # Enumerate combinations and filter
    candidates = []
    total = 0
    rejected = 0

    for combo in combinations(elite, n_per_group):
        total += 1
        nums = [sn.number for sn in combo]

        if _has_consecutive(nums):
            rejected += 1
            continue
        if not _odd_count_ok(nums):
            rejected += 1
            continue
        if not _distribution_ok(nums, n_per_group):
            rejected += 1
            continue
        if not _column_cluster_ok(list(combo)):
            rejected += 1
            continue

        # Score = sum of individual hit rates (expected hits)
        score = sum(num_rates.get(sn.number, 0.25) for sn in combo)
        candidates.append((score, list(combo)))

    # Sort by expected hits descending
    candidates.sort(key=lambda x: -x[0])

    groups = [c[1] for c in candidates[:n_groups]]
    return groups, total, rejected


def run_backtest(df, target_cols, dates, n_per_group, top_m_options=(15, 18, 20, 25)):
    print(f"\n## 每组 {n_per_group} 号 — 精英枚举策略", flush=True)
    print(flush=True)

    row_rates, col_rates = compute_hit_rates(df, target_cols, n_days=60)
    num_rates = compute_per_number_rates(df, target_cols, dates)

    group_counts = [3, 5, 10, 20, 30, 50]

    for top_m in top_m_options:
        print(f"\n### Top-{top_m} 精英池 (每组{n_per_group}号)\n", flush=True)

        all_day_hits = []
        pool_sizes = []

        for i, date_str in enumerate(dates):
            actual = get_actual(df, target_cols, date_str)
            if actual is None:
                continue
            pool = build_scored_pool(date_str, row_rates, col_rates, df, target_cols,
                                     min_rate=0.26, freshness_days=1)
            if not pool or len(pool) < n_per_group:
                continue

            groups, total, rejected = elite_enumeration(
                pool, num_rates, n_per_group=n_per_group,
                n_groups=max(group_counts), top_m=top_m,
            )

            actual_set = set(actual)
            hits = [len(set(sn.number for sn in g) & actual_set) for g in groups]
            all_day_hits.append(hits)
            pool_sizes.append(len(pool))

        if not all_day_hits:
            continue

        t7 = n_per_group - 3  # e.g. 10中7
        t8 = n_per_group - 2  # 10中8
        t9 = n_per_group - 1  # 10中9
        tF = n_per_group      # 10中10

        print(f"| 组数 | G1均命中 | 均命中 | ≥{t8}组 | ≥{t9}组 | ={tF}组 | ≥{t9}天 | ={tF}天 |", flush=True)
        print(f"|------|---------|--------|--------|--------|--------|--------|--------|", flush=True)

        for gc in group_counts:
            total_g = 0
            total_h = 0
            g1_hits = []
            ge8_g = 0
            ge9_g = 0
            full_g = 0
            ge9_days = 0
            full_days = 0

            for hits in all_day_hits:
                if len(hits) == 0:
                    continue
                sub = hits[:gc]
                if sub:
                    g1_hits.append(hits[0])
                total_g += len(sub)
                total_h += sum(sub)
                day_ge9 = False
                day_full = False
                for h in sub:
                    if h >= t8: ge8_g += 1
                    if h >= t9:
                        ge9_g += 1
                        day_ge9 = True
                    if h >= tF:
                        full_g += 1
                        day_full = True
                if day_ge9: ge9_days += 1
                if day_full: full_days += 1

            if total_g == 0:
                continue
            avg = total_h / total_g
            g1 = sum(g1_hits) / len(g1_hits) if g1_hits else 0
            n_days = len(all_day_hits)

            print(f"| {gc} | {g1:.2f} | {avg:.2f} | {ge8_g} | {ge9_g} | {full_g} "
                  f"| {ge9_days}/{n_days}({ge9_days/n_days*100:.0f}%) "
                  f"| {full_days}/{n_days}({full_days/n_days*100:.0f}%) |", flush=True)


def main():
    df, target_cols = load_data()
    dates = resolve_backtest_dates(df, start_date="2025-08-16")
    dates_60 = dates[-60:]

    print(f"# E34: 精英组合枚举策略", flush=True)
    print(f"> {len(dates_60)}天回测, 从池中top-M枚举所有C(M,K)组合", flush=True)

    run_backtest(df, target_cols, dates_60, n_per_group=10)
    run_backtest(df, target_cols, dates_60, n_per_group=9)


if __name__ == "__main__":
    main()
