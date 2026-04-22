#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E25b: 组数规模回测 — 30/50/100/200组 × 4策略 × 4新鲜度
=====================================================

核心问题: 多少组能稳定出现10中8+?

策略:
  S1: 号码率排序 — 按个体历史命中率选号
  S2: 格子率排序 — 按(row,col)格子命中率选号
  S3: 行列和排序 — 当前引擎评分(row_rate+col_rate)
  S4: 纯随机(基线)

新鲜度: 仅去重 / D-1 / D-2 / D-3
组数: 30 / 50 / 100 / 200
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
from Tools.we_grid_picker import _load_we_matrix, QUANTILES
from Tools.we_group_generator import _has_consecutive
from kl8Forecasting.backtest_window import resolve_backtest_dates

PRED_DIR = PROJECT_ROOT / "Forecasted" / "kl8"
BACKTEST_START = "2025-08-16"
Q_LABELS = ["0.1", "0.2", "0.3", "0.4", "0.5", "0.6", "0.7", "0.8", "0.9"]


def compute_number_rates(df, target_cols, dates, freshness: int = 3):
    """计算每个号码在去重+D-K池中的历史命中率."""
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

        actual_set = set(actual)
        seen = set()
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


def compute_cell_rates(df, target_cols, dates, freshness: int = 3):
    """计算每个格子(row,col)的命中率."""
    cell_h = defaultdict(int)
    cell_t = defaultdict(int)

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

        actual_set = set(actual)
        for r in range(9):
            for c in range(20):
                v = int(grid[r, c])
                if v < 1 or v > 80 or v in exclude:
                    continue
                cell_t[(r, c)] += 1
                if v in actual_set:
                    cell_h[(r, c)] += 1

    return {k: cell_h[k] / cell_t[k] for k in cell_t if cell_t[k] >= 5}


def compute_row_col_rates(df, target_cols, dates, freshness: int = 3):
    """计算行/列聚合命中率."""
    row_h = [0] * 9
    row_t = [0] * 9
    col_h = [0] * 20
    col_t = [0] * 20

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

        actual_set = set(actual)
        seen = set()
        for r in range(9):
            for c in range(20):
                v = int(grid[r, c])
                if v < 1 or v > 80 or v in seen or v in exclude:
                    continue
                seen.add(v)
                row_t[r] += 1
                col_t[c] += 1
                if v in actual_set:
                    row_h[r] += 1
                    col_h[c] += 1

    rr = {r: row_h[r] / row_t[r] if row_t[r] > 0 else 0.25 for r in range(9)}
    cr = {c: col_h[c] / col_t[c] if col_t[c] > 0 else 0.25 for c in range(20)}
    return rr, cr


def generate_groups_fast(pool_sorted, n_groups, seed=2026, n_per_group=10):
    """快速生成多组: G1=top-N, G2+=多样性采样. 返回list[set[int]]."""
    if len(pool_sorted) < n_per_group:
        return []

    rng = random.Random(seed)
    n = n_per_group
    groups = []
    seen_keys = set()

    # G1: top-N
    g1 = set(pool_sorted[:n])
    groups.append(g1)
    seen_keys.add(frozenset(g1))

    # Sample from top-min(40, pool_size) for quality
    sample_pool = pool_sorted[:min(40, len(pool_sorted))]

    for g in range(1, n_groups):
        best = None
        best_val = -1
        attempts = min(200, max(50, 500 - g * 3))

        for _ in range(attempts):
            cand = set(rng.sample(sample_pool, n))
            key = frozenset(cand)
            if key in seen_keys:
                continue
            if _has_consecutive(cand):
                continue

            dists = [len(cand.symmetric_difference(gs)) for gs in groups[-5:]]  # compare recent 5
            min_d = min(dists)
            val = min_d + rng.random() * 0.5
            if val > best_val:
                best_val = val
                best = (cand, key)

        if best is None:
            # Fallback
            for _ in range(2000):
                cand = set(rng.sample(sample_pool, n))
                key = frozenset(cand)
                if key not in seen_keys and not _has_consecutive(cand):
                    best = (cand, key)
                    break

        if best is None:
            break

        groups.append(best[0])
        seen_keys.add(best[1])

    return groups


def run_comparison(df, target_cols, dates):
    """主回测: 2最优策略 × 4新鲜度 × 4组数. 一次遍历生成200组取子集."""
    import sys as _sys

    freshness_modes = [
        ("仅去重", 0),
        ("D-1", 1),
        ("D-2", 2),
        ("D-3", 3),
    ]

    group_counts = [30, 50, 100, 200]
    max_gc = 200

    print(f"# E25b: 组数规模回测 — 10中8+频率", flush=True)
    print(f"> {len(dates)}天, 2策略(号码率/随机) × 4新鲜度 × 4组数", flush=True)
    print(flush=True)

    for fresh_name, fresh_days in freshness_modes:
        print(f"\n## 新鲜度: {fresh_name}", flush=True)

        # Pre-compute rates once per freshness
        num_rates = compute_number_rates(df, target_cols, dates, fresh_days)

        # Pre-load all daily data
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

        print(f"| 策略 | 组数 | ≥7天 | ≥8天 | ≥8组 | ≥8占比 | 均命中 |", flush=True)
        print(f"|------|------|------|------|------|--------|--------|", flush=True)

        for s_name in ["S1:号码率", "S4:随机"]:
            # Generate 200 groups per day once, then slice
            all_day_hits = []  # list of list[int] — hits per group per day

            for di, (date_str, actual_set, pool_nums) in enumerate(daily_data):
                if s_name == "S1:号码率":
                    sorted_pool = sorted(pool_nums, key=lambda v: -num_rates.get(v, 0.25))
                else:
                    rng = random.Random(2026 + di)
                    sorted_pool = list(pool_nums)
                    rng.shuffle(sorted_pool)

                groups = generate_groups_fast(sorted_pool, max_gc, seed=2026)
                hits = [len(g & actual_set) for g in groups]
                all_day_hits.append(hits)

            for gc in group_counts:
                total_groups = 0
                ge8_groups = 0
                ge7_days = 0
                ge8_days = 0
                total_hits = 0

                for hits in all_day_hits:
                    subset = hits[:gc]
                    total_groups += len(subset)
                    total_hits += sum(subset)
                    day_ge8 = any(h >= 8 for h in subset)
                    day_ge7 = any(h >= 7 for h in subset)
                    ge8_groups += sum(1 for h in subset if h >= 8)
                    if day_ge7:
                        ge7_days += 1
                    if day_ge8:
                        ge8_days += 1

                n = len(all_day_hits)
                avg = total_hits / total_groups if total_groups else 0
                pct = ge8_groups / total_groups * 100 if total_groups else 0

                print(f"| {s_name} | {gc} "
                      f"| {ge7_days}/{n}({ge7_days/n*100:.0f}%) "
                      f"| {ge8_days}/{n}({ge8_days/n*100:.0f}%) "
                      f"| {ge8_groups} | {pct:.3f}% "
                      f"| {avg:.2f} |", flush=True)

        print(flush=True)


def run_best_strategy_detail(df, target_cols, dates):
    """最优策略(号码率+D-3)的详细日级分析."""
    print("\n## 最优策略详细分析: S1号码率 + D-3")
    print()

    num_rates = compute_number_rates(df, target_cols, dates, freshness=3)

    gc = 200
    daily_results = []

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
        for pd_ in prev[-3:]:
            ya = get_actual(df, target_cols, pd_)
            if ya:
                exclude |= set(ya)

        actual_set = set(actual)
        seen = set()
        pool = []
        for r in range(9):
            for c in range(20):
                v = int(grid[r, c])
                if v < 1 or v > 80 or v in seen or v in exclude:
                    continue
                seen.add(v)
                pool.append(v)

        if len(pool) < 10:
            continue

        pool_sorted = sorted(pool, key=lambda v: -num_rates.get(v, 0.25))
        groups = generate_groups_fast(pool_sorted, gc, seed=2026)

        hit_counts = []
        for group in groups:
            h = len(group & actual_set)
            hit_counts.append(h)

        max_h = max(hit_counts) if hit_counts else 0
        ge7 = sum(1 for h in hit_counts if h >= 7)
        ge8 = sum(1 for h in hit_counts if h >= 8)

        daily_results.append({
            "date": date_str,
            "pool": len(pool),
            "max_hit": max_h,
            "ge7": ge7,
            "ge8": ge8,
            "groups": len(groups),
        })

    # Show days with ≥8
    print(f"200组/天, {len(daily_results)}天回测:")
    print()
    print("**≥8命中的日子:**")
    print("| 日期 | 池 | 最高命中 | ≥7组数 | ≥8组数 |")
    print("|------|-----|---------|--------|--------|")
    for r in daily_results:
        if r["max_hit"] >= 7:
            print(f"| {r['date']} | {r['pool']} | {r['max_hit']}/10 | {r['ge7']} | {r['ge8']} |")

    # Summary
    ge7_days = sum(1 for r in daily_results if r["max_hit"] >= 7)
    ge8_days = sum(1 for r in daily_results if r["ge8"] > 0)
    n = len(daily_results)
    print()
    print(f"**汇总**: ≥7天数={ge7_days}/{n}({ge7_days/n*100:.0f}%), "
          f"≥8天数={ge8_days}/{n}({ge8_days/n*100:.0f}%)")

    # Hit distribution histogram
    all_hits = []
    for r in daily_results:
        # We don't store all hits, just max. Recount.
        pass

    print()


def main():
    df, target_cols = load_data()
    dates = resolve_backtest_dates(df, start_date=BACKTEST_START)
    dates = dates[-60:]

    run_comparison(df, target_cols, dates)
    run_best_strategy_detail(df, target_cols, dates)


if __name__ == "__main__":
    main()
