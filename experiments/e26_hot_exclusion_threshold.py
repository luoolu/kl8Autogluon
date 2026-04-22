#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E26: 连热排除阈值研究
====================

核心问题: 号码最近连续K期开出时, 下一期命中率是多少? 何时排除最优?

已知(E14): 连热≥3天命中率断崖(21.6%→10.5%)

本实验:
  1. 计算每个号码的"连开天数"分布
  2. 分K=1,2,3,4,5+统计下一期命中率
  3. 找到最优排除阈值 (命中率<随机基线25%的起点)
  4. 对比不同阈值排除后池子变化和命中率提升
  5. 输出建议阈值供 we_table_viewer.html / we_group_generator 使用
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


def compute_hot_streak(df, target_cols, dates):
    """
    对每个日期的每个号码计算: 该号码在本期之前的连续开出天数K.
    返回: {date_str: {number: streak_len}}
    """
    result = {}
    # Build a per-date set of drawn numbers
    drawn_by_date = {}
    for _, row in df.iterrows():
        ds = row["date"].strftime("%Y-%m-%d")
        drawn_by_date[ds] = set(int(row[c]) for c in target_cols)

    all_dates_sorted = sorted(drawn_by_date.keys())

    for target_date in dates:
        if target_date not in drawn_by_date:
            continue
        # For each number 1-80, count consecutive prior draws
        streaks = {}
        # Find index of target_date
        try:
            idx = all_dates_sorted.index(target_date)
        except ValueError:
            continue

        for n in range(1, 81):
            k = 0
            for j in range(idx - 1, -1, -1):
                if n in drawn_by_date[all_dates_sorted[j]]:
                    k += 1
                else:
                    break
            streaks[n] = k
        result[target_date] = streaks

    return result, drawn_by_date


def exp_a_hot_hit_rate(df, target_cols, dates, streaks, drawn_by_date):
    """按连热天数K统计下一期命中率."""
    print("## A: 连热K天后 — 下一期命中率")
    print()

    # K -> (hits, total)
    stats = defaultdict(lambda: [0, 0])

    for date_str in dates:
        if date_str not in streaks or date_str not in drawn_by_date:
            continue
        actual = drawn_by_date[date_str]
        s = streaks[date_str]
        for n in range(1, 81):
            k = s.get(n, 0)
            stats[k][1] += 1
            if n in actual:
                stats[k][0] += 1

    print("| K(已连开) | 号码数 | 命中数 | 命中率 | vs25% |")
    print("|-----------|--------|--------|--------|-------|")

    for k in sorted(stats.keys()):
        h, t = stats[k]
        if t < 50:
            continue
        rate = h / t
        lift = rate - 0.25
        sig = "★★" if abs(lift) > 0.05 else ("★" if abs(lift) > 0.02 else "")
        print(f"| K={k} | {t} | {h} | {rate*100:.2f}% | {lift*100:+.2f}pp {sig} |")

    print()

    # Aggregated: K>=X
    print("**累积(K≥X):**")
    print()
    print("| K≥X | 号码数 | 命中数 | 命中率 | vs25% |")
    print("|-----|--------|--------|--------|-------|")
    all_items = sorted(stats.items())
    for threshold in [1, 2, 3, 4, 5, 6]:
        tot_h = sum(stats[k][0] for k in stats if k >= threshold)
        tot_t = sum(stats[k][1] for k in stats if k >= threshold)
        if tot_t < 50:
            continue
        rate = tot_h / tot_t
        lift = rate - 0.25
        sig = "★★" if abs(lift) > 0.05 else ("★" if abs(lift) > 0.02 else "")
        print(f"| ≥{threshold} | {tot_t} | {tot_h} | {rate*100:.2f}% | {lift*100:+.2f}pp {sig} |")
    print()


def exp_b_exclusion_impact(df, target_cols, dates, streaks, drawn_by_date, thresholds=(2, 3, 4, 5)):
    """在WE去重池中按不同阈值排除连热号码, 看命中率变化."""
    print("## B: WE去重池中连热排除阈值对比")
    print()

    # For each threshold, track: pool hit rate before/after exclusion
    for thresh in thresholds:
        pool_h_before = 0
        pool_t_before = 0
        pool_h_after = 0
        pool_t_after = 0
        excluded_h = 0
        excluded_t = 0
        days = 0

        for i, date_str in enumerate(dates):
            actual = drawn_by_date.get(date_str)
            we = _load_we_matrix(date_str)
            if actual is None or we is None or date_str not in streaks:
                continue

            grid = np.zeros((9, 20), dtype=int)
            for qi, q in enumerate(QUANTILES):
                if q in we:
                    for ci in range(20):
                        grid[qi, ci] = we[q][ci]

            s = streaks[date_str]

            # Dedup pool
            seen = set()
            dedup_pool = []
            for r in range(9):
                for c in range(20):
                    v = int(grid[r, c])
                    if v < 1 or v > 80 or v in seen:
                        continue
                    seen.add(v)
                    dedup_pool.append(v)

            hits_set = actual
            pool_t_before += len(dedup_pool)
            pool_h_before += sum(1 for v in dedup_pool if v in hits_set)

            # Apply exclusion
            after = [v for v in dedup_pool if s.get(v, 0) < thresh]
            excluded = [v for v in dedup_pool if s.get(v, 0) >= thresh]

            pool_t_after += len(after)
            pool_h_after += sum(1 for v in after if v in hits_set)
            excluded_t += len(excluded)
            excluded_h += sum(1 for v in excluded if v in hits_set)
            days += 1

        if pool_t_before == 0:
            continue

        rate_before = pool_h_before / pool_t_before
        rate_after = pool_h_after / pool_t_after if pool_t_after > 0 else 0
        rate_excluded = excluded_h / excluded_t if excluded_t > 0 else 0
        lift = rate_after - rate_before

        print(f"**排除连热≥{thresh}天的号码**:")
        print(f"- 排除前池: {pool_t_before} → 命中率 {rate_before*100:.2f}%")
        print(f"- 排除后池: {pool_t_after} ({pool_t_after*100/pool_t_before:.1f}%) → 命中率 {rate_after*100:.2f}% ({lift*100:+.2f}pp)")
        print(f"- 被排除: {excluded_t} ({excluded_t*100/pool_t_before:.1f}%) → 命中率 {rate_excluded*100:.2f}%")
        print(f"- 日均排除: {excluded_t/days:.1f}个号码")
        print()


def exp_c_combined_filter(df, target_cols, dates, streaks, drawn_by_date):
    """连热排除 + D-1新鲜度 组合效果."""
    print("## C: 连热排除 + D-1新鲜度 组合策略")
    print()
    print("对比5种策略:")
    print("- 仅去重")
    print("- D-1")
    print("- D-1 + 排除连热≥2")
    print("- D-1 + 排除连热≥3")
    print("- D-1 + 排除连热≥4")
    print()

    strategies = [
        ("仅去重", 0, None),
        ("D-1", 1, None),
        ("D-1 + hot≥2排除", 1, 2),
        ("D-1 + hot≥3排除", 1, 3),
        ("D-1 + hot≥4排除", 1, 4),
    ]

    print("| 策略 | 日均池 | 命中率 | vs25% |")
    print("|------|--------|--------|-------|")

    for name, fresh, hot_thresh in strategies:
        pool_h = 0
        pool_t = 0
        pool_sizes = []

        for i, date_str in enumerate(dates):
            actual = drawn_by_date.get(date_str)
            we = _load_we_matrix(date_str)
            if actual is None or we is None:
                continue

            grid = np.zeros((9, 20), dtype=int)
            for qi, q in enumerate(QUANTILES):
                if q in we:
                    for ci in range(20):
                        grid[qi, ci] = we[q][ci]

            # D-K exclusion (from actual drawn)
            prev = [d for d in dates[:i] if d < date_str]
            yest_excl = set()
            for pd_ in prev[-fresh:] if fresh > 0 else []:
                ya = drawn_by_date.get(pd_)
                if ya:
                    yest_excl |= ya

            s = streaks.get(date_str, {})

            seen = set()
            pool = []
            for r in range(9):
                for c in range(20):
                    v = int(grid[r, c])
                    if v < 1 or v > 80 or v in seen or v in yest_excl:
                        continue
                    seen.add(v)
                    if hot_thresh is not None and s.get(v, 0) >= hot_thresh:
                        continue
                    pool.append(v)

            pool_sizes.append(len(pool))
            pool_t += len(pool)
            pool_h += sum(1 for v in pool if v in actual)

        if pool_t == 0:
            continue
        rate = pool_h / pool_t
        avg_pool = sum(pool_sizes) / len(pool_sizes) if pool_sizes else 0
        lift = rate - 0.25
        sig = "★★" if lift > 0.03 else ("★" if lift > 0.015 else "")
        print(f"| {name} | {avg_pool:.1f} | {rate*100:.2f}% | {lift*100:+.2f}pp {sig} |")

    print()


def main():
    df, target_cols = load_data()
    # Use full historical data for robust stats
    dates_full = resolve_backtest_dates(df, start_date="2025-08-16")
    # Use recent 120 days for cleaner signal + enough sample
    dates = dates_full[-120:]

    print(f"# E26: 连热排除阈值研究")
    print(f"> 回测{len(dates)}天, 基于Data/kl8_data.csv逐号连开统计")
    print()

    print("计算连开天数...")
    streaks, drawn_by_date = compute_hot_streak(df, target_cols, dates_full)
    print()

    exp_a_hot_hit_rate(df, target_cols, dates, streaks, drawn_by_date)
    exp_b_exclusion_impact(df, target_cols, dates, streaks, drawn_by_date)
    exp_c_combined_filter(df, target_cols, dates, streaks, drawn_by_date)

    # Conclusion
    print("## 建议阈值")
    print()
    print("基于A节断崖+B节池缩减+C节组合效果:")
    print()
    print("→ 如果A表显示 K≥3 命中率 <22% (vs 25%基线): 推荐 **排除连热≥3天**")
    print("→ 如果K=4才断崖: 推荐 **排除连热≥4天**")
    print("→ C表选命中率最高且池子大小≥20的策略")


if __name__ == "__main__":
    main()
