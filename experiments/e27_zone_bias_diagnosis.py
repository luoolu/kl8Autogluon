#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E27: 列概率选号的分布短板诊断 + 17500.cn传统技巧验证
===================================================

分两部分:
A. 诊断当前D-1+列概率选号的分布偏斜 (小号偏多?)
B. 验证传统彩民技巧的统计有效性:
   - 和值范围 (sum of 20 numbers)
   - 奇偶比
   - 大小比 (≤40 vs >40)
   - 5区间分布 (1-16, 17-32, 33-48, 49-64, 65-80)
   - 跨度
   - 尾数分布
   - AC值 (算术复杂度)

输出: 哪些传统约束能提升命中密度
"""

from __future__ import annotations

import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from Tools.accuracy_first_engine import load_data, get_actual
from Tools.we_grid_picker import _load_we_matrix, QUANTILES
from kl8Forecasting.backtest_window import resolve_backtest_dates

PRED_DIR = PROJECT_ROOT / "Forecasted" / "kl8"

# 5 zones of 16 each
def zone_of(n: int) -> int:
    if n <= 16: return 0
    if n <= 32: return 1
    if n <= 48: return 2
    if n <= 64: return 3
    return 4

ZONE_LABELS = ["1-16", "17-32", "33-48", "49-64", "65-80"]


def build_d1_pool(df, target_cols, date_str, dates, i):
    """Build dedup+D-1 pool (no rate filter, pure)."""
    we = _load_we_matrix(date_str)
    if we is None:
        return None

    grid = np.zeros((9, 20), dtype=int)
    for qi, q in enumerate(QUANTILES):
        if q in we:
            for ci in range(20):
                grid[qi, ci] = we[q][ci]

    prev = [d for d in dates[:i] if d < date_str]
    exclude = set()
    if prev:
        ya = get_actual(df, target_cols, prev[-1])
        if ya:
            exclude = set(ya)

    seen = set()
    pool = []
    for r in range(9):
        for c in range(20):
            v = int(grid[r, c])
            if v < 1 or v > 80 or v in seen or v in exclude:
                continue
            seen.add(v)
            pool.append(v)
    return pool


def exp_a_diagnosis(df, target_cols, dates):
    """A: 诊断当前D-1池的分布偏斜."""
    print("## A: 当前 D-1去重池 的分布诊断")
    print()

    # Track per-day: pool zone distribution vs actual zone distribution
    pool_zones = [0, 0, 0, 0, 0]  # sum across days
    actual_zones = [0, 0, 0, 0, 0]
    pool_odd_even = [0, 0]  # odd, even
    actual_odd_even = [0, 0]
    pool_sum_list = []
    actual_sum_list = []
    pool_span_list = []
    actual_span_list = []
    pool_low_high = [0, 0]  # ≤40, >40
    actual_low_high = [0, 0]

    days = 0

    for i, date_str in enumerate(dates):
        actual = get_actual(df, target_cols, date_str)
        pool = build_d1_pool(df, target_cols, date_str, dates, i)
        if pool is None or actual is None:
            continue

        days += 1
        actual_list = sorted(actual)

        # Zones
        for n in pool:
            pool_zones[zone_of(n)] += 1
        for n in actual_list:
            actual_zones[zone_of(n)] += 1

        # Odd/Even
        for n in pool:
            pool_odd_even[n % 2] += 1
        for n in actual_list:
            actual_odd_even[n % 2] += 1

        # Low/High (≤40)
        for n in pool:
            pool_low_high[0 if n <= 40 else 1] += 1
        for n in actual_list:
            actual_low_high[0 if n <= 40 else 1] += 1

        # Sum (scale to 20 picks for comparison)
        if len(pool) > 0:
            pool_sum_list.append(sum(pool) * 20 / len(pool))
        actual_sum_list.append(sum(actual_list))

        # Span
        pool_span_list.append(max(pool) - min(pool) if pool else 0)
        actual_span_list.append(max(actual_list) - min(actual_list))

    total_pool = sum(pool_zones)
    total_actual = sum(actual_zones)

    print("**区间分布对比 (D-1池 vs 实际开奖)**:")
    print()
    print("| 区间 | D-1池占比 | 实际占比 | 偏差 |")
    print("|------|-----------|---------|------|")
    for zi, lbl in enumerate(ZONE_LABELS):
        p_pct = pool_zones[zi] / total_pool * 100
        a_pct = actual_zones[zi] / total_actual * 100
        diff = p_pct - a_pct
        sig = " ⚠️" if abs(diff) > 2 else ""
        print(f"| {lbl} | {p_pct:.1f}% | {a_pct:.1f}% | {diff:+.1f}pp{sig} |")

    print()
    print("**奇偶 (D-1池 vs 实际)**:")
    print(f"- D-1池: 奇={pool_odd_even[1]/total_pool*100:.1f}%, 偶={pool_odd_even[0]/total_pool*100:.1f}%")
    print(f"- 实际:  奇={actual_odd_even[1]/total_actual*100:.1f}%, 偶={actual_odd_even[0]/total_actual*100:.1f}%")
    print()
    print("**大小 (≤40 vs >40)**:")
    print(f"- D-1池: 小={pool_low_high[0]/total_pool*100:.1f}%, 大={pool_low_high[1]/total_pool*100:.1f}%")
    print(f"- 实际:  小={actual_low_high[0]/total_actual*100:.1f}%, 大={actual_low_high[1]/total_actual*100:.1f}%")
    print()

    avg_pool_sum = sum(pool_sum_list) / len(pool_sum_list)
    avg_actual_sum = sum(actual_sum_list) / len(actual_sum_list)
    print(f"**和值 (归一到20号)**: D-1池={avg_pool_sum:.0f}, 实际={avg_actual_sum:.0f}, 理论均值=810")
    print(f"**跨度**: D-1池={sum(pool_span_list)/days:.0f}, 实际={sum(actual_span_list)/days:.0f}, 理论均值=76")
    print()


def exp_b_actual_distribution(df, target_cols, dates):
    """B: 实际开奖的各特征分布, 找合理范围作为过滤条件."""
    print("## B: 实际开奖特征分布 — 找约束范围")
    print()

    sums = []
    spans = []
    odd_counts = []
    low_counts = []  # ≤40
    zone_dists = []  # list of [z0, z1, z2, z3, z4]
    consec_counts = []  # number of 2+ consecutive runs
    tail_distincts = []  # distinct tail digits

    for date_str in dates:
        actual = get_actual(df, target_cols, date_str)
        if actual is None:
            continue
        nums = sorted(actual)

        sums.append(sum(nums))
        spans.append(max(nums) - min(nums))
        odd_counts.append(sum(1 for n in nums if n % 2 == 1))
        low_counts.append(sum(1 for n in nums if n <= 40))

        zd = [0, 0, 0, 0, 0]
        for n in nums:
            zd[zone_of(n)] += 1
        zone_dists.append(zd)

        # Consecutive runs
        runs = 0
        in_run = False
        for i in range(1, len(nums)):
            if nums[i] == nums[i-1] + 1:
                if not in_run:
                    runs += 1
                    in_run = True
            else:
                in_run = False
        consec_counts.append(runs)

        tails = set(n % 10 for n in nums)
        tail_distincts.append(len(tails))

    def _stats(name, data):
        arr = np.array(data)
        p5 = np.percentile(arr, 5)
        p95 = np.percentile(arr, 95)
        mean = arr.mean()
        return f"| {name} | {mean:.1f} | {p5:.0f} | {p95:.0f} |"

    print("| 特征 | 均值 | P5 | P95 |")
    print("|------|------|-----|-----|")
    print(_stats("和值", sums))
    print(_stats("跨度", spans))
    print(_stats("奇数个数", odd_counts))
    print(_stats("≤40个数", low_counts))
    print(_stats("2+连号组数", consec_counts))
    print(_stats("不同尾数个数", tail_distincts))
    print()

    # Zone distribution
    print("**5区间每期分布 (均值±std, 合理区间应为3-5)**:")
    zd_arr = np.array(zone_dists)
    for zi, lbl in enumerate(ZONE_LABELS):
        col = zd_arr[:, zi]
        print(f"- {lbl}: 均值={col.mean():.2f}, std={col.std():.2f}, 范围=[{int(col.min())},{int(col.max())}]")
    print()

    # Empty zones
    empty_zone_count = sum(1 for zd in zone_dists if 0 in zd)
    print(f"**含空区间的期数**: {empty_zone_count}/{len(zone_dists)} ({empty_zone_count/len(zone_dists)*100:.1f}%)")
    print()

    return {
        "sum_range": (np.percentile(sums, 5), np.percentile(sums, 95)),
        "span_range": (np.percentile(spans, 5), np.percentile(spans, 95)),
        "odd_range": (np.percentile(odd_counts, 5), np.percentile(odd_counts, 95)),
        "low_range": (np.percentile(low_counts, 5), np.percentile(low_counts, 95)),
    }


def exp_c_rebalance_strategy(df, target_cols, dates):
    """C: 区间平衡策略 — 每区选固定数量，测试命中密度."""
    print("## C: 区间平衡选号策略验证")
    print()

    # Strategy: from D-1 pool, pick top-K per zone (2 per zone = 10 numbers)
    # Compare: zone-balanced vs naive top-10

    strategies = [
        ("朴素D-1池top10", "naive"),
        ("每区2号(共10)", "zone_2"),
        ("每区3号(共15)", "zone_3"),
        ("每区4号(共20)", "zone_4"),
    ]

    # Pre-compute number hit rates from history
    from Tools.we_group_generator import compute_hit_rates
    row_rates, col_rates = compute_hit_rates(df, target_cols, n_days=60)

    for name, mode in strategies:
        pool_h = 0
        pool_t = 0
        pool_sizes = []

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
            if prev:
                ya = get_actual(df, target_cols, prev[-1])
                if ya:
                    exclude = set(ya)

            # Build scored dedup pool
            seen = set()
            scored = []  # (num, score, zone)
            for r in range(9):
                for c in range(20):
                    v = int(grid[r, c])
                    if v < 1 or v > 80 or v in seen or v in exclude:
                        continue
                    seen.add(v)
                    score = row_rates.get(r, 0.25) + col_rates.get(c, 0.25)
                    scored.append((v, score, zone_of(v)))

            scored.sort(key=lambda x: -x[1])

            if mode == "naive":
                picked = [x[0] for x in scored[:10]]
            else:
                # Zone-balanced: take top-K per zone
                per_zone = int(mode.split("_")[1])
                by_zone = defaultdict(list)
                for n, s, z in scored:
                    by_zone[z].append(n)
                picked = []
                for z in range(5):
                    picked.extend(by_zone[z][:per_zone])

            actual_set = set(actual)
            hits = sum(1 for n in picked if n in actual_set)
            pool_h += hits
            pool_t += len(picked)
            pool_sizes.append(len(picked))

        if pool_t == 0:
            continue
        rate = pool_h / pool_t
        avg = sum(pool_sizes) / len(pool_sizes)
        lift = rate - 0.25
        sig = "★★" if lift > 0.03 else ("★" if lift > 0.015 else "")
        print(f"- **{name}**: 日均{avg:.1f}号, 命中率{rate*100:.2f}% ({lift*100:+.2f}pp) {sig}")
    print()


def exp_d_constraint_filter(df, target_cols, dates, ranges):
    """D: 用和值/大小比/奇偶比约束过滤D-1池."""
    print("## D: 和值/奇偶/大小 约束过滤")
    print()
    print(f"约束基于实际开奖P5-P95区间:")
    print(f"- 和值: {ranges['sum_range'][0]:.0f}-{ranges['sum_range'][1]:.0f}")
    print(f"- 奇数个数: {ranges['odd_range'][0]:.0f}-{ranges['odd_range'][1]:.0f} (20选)")
    print(f"- ≤40个数: {ranges['low_range'][0]:.0f}-{ranges['low_range'][1]:.0f} (20选)")
    print()

    print("策略: 从D-1池随机采样10号 × 1000次, 过滤不满足约束的, 取剩余均值命中率")
    print()

    from Tools.we_group_generator import compute_hit_rates
    row_rates, col_rates = compute_hit_rates(df, target_cols, n_days=60)

    import random as rnd

    # Extrapolate constraints to 10-number groups
    # For 10 picks: sum ~ 10/20 * total_sum, odd_count ~ 10/20 * total_odd
    sum_lo, sum_hi = ranges['sum_range'][0] / 2, ranges['sum_range'][1] / 2
    odd_lo, odd_hi = ranges['odd_range'][0] / 2, ranges['odd_range'][1] / 2
    low_lo, low_hi = ranges['low_range'][0] / 2, ranges['low_range'][1] / 2

    modes = [
        ("朴素top10", "naive"),
        ("和值约束", "sum"),
        ("大小约束", "low_high"),
        ("奇偶约束", "odd_even"),
        ("全部约束", "all"),
    ]

    for name, mode in modes:
        pool_h = 0
        pool_t = 0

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
            if prev:
                ya = get_actual(df, target_cols, prev[-1])
                if ya:
                    exclude = set(ya)

            seen = set()
            scored = []
            for r in range(9):
                for c in range(20):
                    v = int(grid[r, c])
                    if v < 1 or v > 80 or v in seen or v in exclude:
                        continue
                    seen.add(v)
                    score = row_rates.get(r, 0.25) + col_rates.get(c, 0.25)
                    scored.append((v, score))

            scored.sort(key=lambda x: -x[1])

            if mode == "naive":
                picked = [x[0] for x in scored[:10]]
            else:
                # Try 1000 random samples from top-30, keep best that satisfies constraint
                top_pool = [x[0] for x in scored[:min(30, len(scored))]]
                rng = rnd.Random(2026 + i)
                best = None
                for _ in range(500):
                    cand = rng.sample(top_pool, min(10, len(top_pool)))
                    s = sum(cand)
                    o = sum(1 for n in cand if n % 2 == 1)
                    lo = sum(1 for n in cand if n <= 40)

                    ok = True
                    if mode in ("sum", "all") and not (sum_lo <= s <= sum_hi):
                        ok = False
                    if mode in ("odd_even", "all") and not (odd_lo <= o <= odd_hi):
                        ok = False
                    if mode in ("low_high", "all") and not (low_lo <= lo <= low_hi):
                        ok = False
                    if ok:
                        best = cand
                        break

                picked = best if best else [x[0] for x in scored[:10]]

            actual_set = set(actual)
            hits = sum(1 for n in picked if n in actual_set)
            pool_h += hits
            pool_t += len(picked)

        if pool_t == 0:
            continue
        rate = pool_h / pool_t
        lift = rate - 0.25
        sig = "★★" if lift > 0.03 else ("★" if lift > 0.015 else "")
        print(f"- **{name}**: 命中率{rate*100:.2f}% ({lift*100:+.2f}pp) {sig}")

    print()


def main():
    df, target_cols = load_data()
    dates = resolve_backtest_dates(df, start_date="2025-08-16")
    dates = dates[-120:]

    print(f"# E27: 列概率选号分布诊断 + 传统技巧验证")
    print(f"> 回测{len(dates)}天, 诊断D-1池偏斜 + 验证17500.cn社区传统技巧")
    print()

    exp_a_diagnosis(df, target_cols, dates)
    ranges = exp_b_actual_distribution(df, target_cols, dates)
    exp_c_rebalance_strategy(df, target_cols, dates)
    exp_d_constraint_filter(df, target_cols, dates, ranges)


if __name__ == "__main__":
    main()
