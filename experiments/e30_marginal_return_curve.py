#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E30: 全中/接近全中事件 — 边际收益曲线
=====================================

测试组数 30 → 1000, 看 max(hits) 分布:
  - 多少组能稳定产生 10中9 / 9中8?
  - 10中10 / 9中9 是否可行?

理论:
  随机基线 P(K中K) = (20/80)^K = 0.25^K
  - 10中10: 0.25^10 = 9.5e-7 (1/百万)
  - 10中9: C(10,9) * 0.25^9 * 0.75 = 2.86e-5 (1/35000)
  - 9中9: 0.25^9 = 3.8e-6 (1/263K)
  - 9中8: C(9,8) * 0.25^8 * 0.75 = 1.03e-4 (1/9700)

实际池中号码命中率~30%, 收益更高:
  - 10中9: C(10,9)*0.3^9*0.7 = 1.4e-4 (1/7000)
  - 9中8:  C(9,8)*0.3^8*0.7  = 4.13e-4 (1/2400)
"""

from __future__ import annotations

import sys
from collections import Counter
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


def run(df, target_cols, dates, n_per_group, group_counts):
    print(f"\n## 每组 {n_per_group} 号", flush=True)

    row_rates, col_rates = compute_hit_rates(df, target_cols, n_days=60)
    max_gc = max(group_counts)

    all_day_hits = []
    for date_str in dates:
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

    n_days = len(all_day_hits)
    print(f"> 有效{n_days}天\n", flush=True)

    # Targets to track
    if n_per_group == 10:
        targets = [(8, "10中8"), (9, "10中9"), (10, "10中10")]
    else:  # n=9
        targets = [(7, "9中7"), (8, "9中8"), (9, "9中9")]

    # Header
    h = "| 组数 |"
    for _, lbl in targets:
        h += f" {lbl}单组 | {lbl}天数 |"
    h += " 单组峰值 | 平均池均命中 |"
    print(h, flush=True)
    sep = "|------|" + "------|------|" * len(targets) + "------|------|"
    print(sep, flush=True)

    for gc in group_counts:
        # Ensure we have enough groups
        if all_day_hits and len(all_day_hits[0]) < gc:
            continue

        target_stats = {t: {"single": 0, "days": 0, "groups_seen": 0} for t, _ in targets}
        total_groups = 0
        total_hits = 0
        max_h_per_day = []

        for hits in all_day_hits:
            sub = hits[:gc]
            total_groups += len(sub)
            total_hits += sum(sub)
            max_h_per_day.append(max(sub) if sub else 0)

            for t, _ in targets:
                gs = sum(1 for h in sub if h >= t)
                target_stats[t]["groups_seen"] += gs
                target_stats[t]["single"] += gs
                if gs > 0:
                    target_stats[t]["days"] += 1

        if total_groups == 0:
            continue

        avg = total_hits / total_groups
        peak = max(max_h_per_day) if max_h_per_day else 0

        row = f"| {gc} |"
        for t, _ in targets:
            s = target_stats[t]
            single_pct = s["single"] / total_groups * 100
            row += f" {s['single']}({single_pct:.3f}%) | {s['days']}/{n_days}({s['days']/n_days*100:.0f}%) |"
        row += f" {peak}/{n_per_group} | {avg:.2f} |"
        print(row, flush=True)


def theoretical_upper_bound():
    """理论极限分析."""
    import math
    print("\n## 理论极限 (假设池号码独立, 命中率p)", flush=True)
    print()
    print("| p | 10中8 | 10中9 | 10中10 | 9中7 | 9中8 | 9中9 |", flush=True)
    print("|---|-------|-------|--------|------|------|------|", flush=True)
    for p in [0.25, 0.30, 0.33, 0.35, 0.40]:
        line = f"| {p:.0%} |"
        for n, k in [(10, 8), (10, 9), (10, 10)]:
            prob = math.comb(n, k) * p**k * (1-p)**(n-k)
            ge = sum(math.comb(n, kk) * p**kk * (1-p)**(n-kk) for kk in range(k, n+1))
            line += f" {ge*100:.4f}% |"
        for n, k in [(9, 7), (9, 8), (9, 9)]:
            prob = math.comb(n, k) * p**k * (1-p)**(n-k)
            ge = sum(math.comb(n, kk) * p**kk * (1-p)**(n-kk) for kk in range(k, n+1))
            line += f" {ge*100:.4f}% |"
        print(line, flush=True)
    print()
    print("> 推论: 池中30%命中率下, 10中9 ~1/700组, 9中8 ~1/240组")


def main():
    df, target_cols = load_data()
    dates = resolve_backtest_dates(df, start_date="2025-08-16")
    dates = dates[-60:]

    print(f"# E30: 接近全中事件 — 边际收益曲线", flush=True)
    print(f"> 60天回测, D-1, ≥26%, score-first, 奇偶[3,7], 禁4连号", flush=True)

    theoretical_upper_bound()

    group_counts = [30, 50, 75, 100, 150, 200, 300, 500, 1000]

    run(df, target_cols, dates, n_per_group=10, group_counts=group_counts)
    run(df, target_cols, dates, n_per_group=9, group_counts=group_counts)


if __name__ == "__main__":
    main()
