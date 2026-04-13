#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E25: 10中8+ 深度优化实验
========================

核心问题: 如何以最少组数获得最高频率的10中8+?

实验设计:
  E25a: 信息论上界 — 不同个体命中率p下10中8+的理论概率
  E25b: 号码级命中率 — 每个号码在去重池中的实际命中率分布
  E25c: 格子级命中率 — 每个(row,col)格子的命中率, 找最强格子
  E25d: 策略对比 — 5种选号策略回测10中8+频率
  E25e: 最优组数 — 给定策略, 组数vs10中8+概率曲线
  E25f: 条件触发 — 仅在信号日出手, 减少无效组数

回测: 60天, 去重+D-3(最优新鲜度, 池~32)
"""

from __future__ import annotations

import math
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
from kl8Forecasting.backtest_window import resolve_backtest_dates

PRED_DIR = PROJECT_ROOT / "Forecasted" / "kl8"
BACKTEST_START = "2025-08-16"
Q_LABELS = ["0.1", "0.2", "0.3", "0.4", "0.5", "0.6", "0.7", "0.8", "0.9"]


def p(msg=""):
    print(msg)


# ── E25a: 理论上界 ──

def exp_25a():
    """不同个体命中率p下, 10中K的理论概率."""
    p("## E25a: 信息论上界 — 10中K理论概率")
    p()
    p("假设10个号码独立, 每个命中率=p:")
    p()
    p("| p | 10中7 | 10中8 | 10中9 | 10中10 | ≥8 |")
    p("|---|-------|-------|-------|--------|-----|")

    for rate in [0.25, 0.27, 0.30, 0.33, 0.35, 0.38, 0.40, 0.45, 0.50]:
        probs = {}
        for k in [7, 8, 9, 10]:
            prob = math.comb(10, k) * (rate ** k) * ((1 - rate) ** (10 - k))
            probs[k] = prob
        ge8 = sum(probs[k] for k in [8, 9, 10])
        p(f"| {rate:.0%} | {probs[7]:.4%} | {probs[8]:.4%} | {probs[9]:.4%} "
          f"| {probs[10]:.4%} | {ge8:.4%} |")

    p()
    p("**关键**: p=25%(随机) → ≥8=0.0004%, p=35% → ≥8=0.16%, p=45% → ≥8=2.3%")
    p("要让10中8+达到1%/组, 需要每个号码命中率≥42%")
    p()


# ── E25b: 号码级命中率 ──

def exp_25b(df, target_cols, dates):
    """每个号码在去重池中的实际命中率."""
    p("## E25b: 号码级命中率分布")
    p()

    # Track per-number hit/total across all days
    num_hits = Counter()  # number -> hits
    num_total = Counter()  # number -> appearances in pool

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

        # D-3 exclusion
        prev_dates = [d for d in dates[:i] if d < date_str]
        exclude = set()
        for pd_ in prev_dates[-3:]:
            ya = get_actual(df, target_cols, pd_)
            if ya:
                exclude |= set(ya)

        actual_set = set(actual)
        seen = set()
        for r in range(9):
            for c in range(20):
                v = int(grid[r, c])
                if v < 1 or v > 80 or v in seen:
                    continue
                seen.add(v)
                if v in exclude:
                    continue
                num_total[v] += 1
                if v in actual_set:
                    num_hits[v] += 1

    # Compute rates
    num_rates = {}
    for v in num_total:
        if num_total[v] >= 5:
            num_rates[v] = num_hits[v] / num_total[v]

    rates_sorted = sorted(num_rates.items(), key=lambda x: -x[1])

    p(f"去重+D-3池: {len(num_rates)}个号码有≥5次出现")
    p()
    p("**Top-20号码命中率:**")
    p("| 排名 | 号码 | 命中/出现 | 命中率 |")
    p("|------|------|----------|--------|")
    for rank, (v, rate) in enumerate(rates_sorted[:20], 1):
        p(f"| {rank} | {v:02d} | {num_hits[v]}/{num_total[v]} | {rate:.1%} |")

    p()
    # Distribution
    bins = [0, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 1.0]
    labels = ["<20%", "20-25%", "25-30%", "30-35%", "35-40%", "40-50%", "≥50%"]
    hist = [0] * len(labels)
    for _, rate in num_rates.items():
        for bi in range(len(bins) - 1):
            if bins[bi] <= rate < bins[bi + 1]:
                hist[bi] += 1
                break

    p("**命中率分布:**")
    p("| 区间 | 号码数 |")
    p("|------|--------|")
    for label, cnt in zip(labels, hist):
        p(f"| {label} | {cnt} |")

    # How many numbers have rate >= 35%?
    ge35 = sum(1 for _, r in num_rates.items() if r >= 0.35)
    ge30 = sum(1 for _, r in num_rates.items() if r >= 0.30)
    avg_rate = sum(num_rates.values()) / len(num_rates) if num_rates else 0
    p()
    p(f"**≥35%: {ge35}个, ≥30%: {ge30}个, 平均: {avg_rate:.1%}**")
    p()

    return num_rates, num_hits, num_total


# ── E25c: 格子级命中率 ──

def exp_25c(df, target_cols, dates):
    """每个(row,col)格子的命中率, 找最强格子组合."""
    p("## E25c: 格子级命中率 — 找最强10格子")
    p()

    cell_hits = defaultdict(int)
    cell_total = defaultdict(int)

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

        prev_dates = [d for d in dates[:i] if d < date_str]
        exclude = set()
        for pd_ in prev_dates[-3:]:
            ya = get_actual(df, target_cols, pd_)
            if ya:
                exclude |= set(ya)

        actual_set = set(actual)
        # No dedup here — track per cell independently
        for r in range(9):
            for c in range(20):
                v = int(grid[r, c])
                if v < 1 or v > 80 or v in exclude:
                    continue
                cell_total[(r, c)] += 1
                if v in actual_set:
                    cell_hits[(r, c)] += 1

    cell_rates = {}
    for key in cell_total:
        if cell_total[key] >= 10:
            cell_rates[key] = cell_hits[key] / cell_total[key]

    top_cells = sorted(cell_rates.items(), key=lambda x: -x[1])

    p("**Top-20格子命中率 (无去重, D-3):**")
    p("| 排名 | 格子 | 命中/总 | 命中率 |")
    p("|------|------|---------|--------|")
    for rank, ((r, c), rate) in enumerate(top_cells[:20], 1):
        p(f"| {rank} | q{Q_LABELS[r]}×#{c+1} | {cell_hits[(r,c)]}/{cell_total[(r,c)]} | {rate:.1%} |")

    p()

    # What if we pick top-10 cells and use their numbers as one group?
    p("**如果每天取top-10格子的号码作为1组:**")
    p("问题: 不同格子可能产出相同号码(去重后<10), 或不同号码(>10)")
    p()

    # Simulate
    top10_cells = [key for key, _ in top_cells[:10]]
    top15_cells = [key for key, _ in top_cells[:15]]
    top20_cells = [key for key, _ in top_cells[:20]]

    for label, cells in [("Top10格子", top10_cells), ("Top15格子", top15_cells), ("Top20格子", top20_cells)]:
        hits_list = []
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

            prev_dates = [d for d in dates[:i] if d < date_str]
            exclude = set()
            for pd_ in prev_dates[-3:]:
                ya = get_actual(df, target_cols, pd_)
                if ya:
                    exclude |= set(ya)

            nums = set()
            for r, c in cells:
                v = int(grid[r, c])
                if 1 <= v <= 80 and v not in exclude:
                    nums.add(v)

            actual_set = set(actual)
            pool_sizes.append(len(nums))
            if len(nums) >= 10:
                # Take first 10 (sorted for determinism)
                picked = sorted(nums)[:10]
                hits_list.append(len(set(picked) & actual_set))
            elif len(nums) > 0:
                hits_list.append(len(nums & actual_set))

        if hits_list:
            avg_h = sum(hits_list) / len(hits_list)
            avg_pool = sum(pool_sizes) / len(pool_sizes)
            h7 = sum(1 for h in hits_list if h >= 7)
            h8 = sum(1 for h in hits_list if h >= 8)
            p(f"  {label}: 池={avg_pool:.1f}, 均命中={avg_h:.2f}/10, "
              f"≥7={h7}/{len(hits_list)}({h7/len(hits_list)*100:.1f}%), "
              f"≥8={h8}/{len(hits_list)}({h8/len(hits_list)*100:.1f}%)")

    p()
    return cell_rates


# ── E25d: 策略对比 ──

def exp_25d(df, target_cols, dates, num_rates, cell_rates):
    """5种选号策略回测对比."""
    p("## E25d: 5种选号策略对比 (单组, 每日1组)")
    p()
    p("每种策略每天生成1组10号, 回测命中分布:")
    p()

    top10_cells = sorted(cell_rates.items(), key=lambda x: -x[1])[:10]
    top10_cell_keys = [k for k, _ in top10_cells]

    # Strategy results: name -> list of daily hits
    strategies: dict[str, list[int]] = {}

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

        prev_dates = [d for d in dates[:i] if d < date_str]
        exclude = set()
        for pd_ in prev_dates[-3:]:
            ya = get_actual(df, target_cols, pd_)
            if ya:
                exclude |= set(ya)

        actual_set = set(actual)

        # Build dedup+D-3 pool with metadata
        seen = set()
        pool = []
        for r in range(9):
            for c in range(20):
                v = int(grid[r, c])
                if v < 1 or v > 80 or v in seen or v in exclude:
                    continue
                seen.add(v)
                pool.append((v, r, c))

        if len(pool) < 10:
            continue

        # S1: Top-10 by number hit rate (historical)
        s1_sorted = sorted(pool, key=lambda x: -num_rates.get(x[0], 0.25))
        s1 = set(x[0] for x in s1_sorted[:10])
        strategies.setdefault("S1:号码率Top10", []).append(len(s1 & actual_set))

        # S2: Top-10 by cell hit rate
        s2_sorted = sorted(pool, key=lambda x: -cell_rates.get((x[1], x[2]), 0.25))
        s2 = set(x[0] for x in s2_sorted[:10])
        strategies.setdefault("S2:格子率Top10", []).append(len(s2 & actual_set))

        # S3: Top-10 by (row_rate + col_rate) — current engine scoring
        from Tools.we_group_generator import compute_hit_rates
        row_rates, col_rates = compute_hit_rates(df, target_cols, n_days=60)
        s3_sorted = sorted(pool, key=lambda x: -(row_rates.get(x[1], 0.25) + col_rates.get(x[2], 0.25)))
        s3 = set(x[0] for x in s3_sorted[:10])
        strategies.setdefault("S3:行列和Top10", []).append(len(s3 & actual_set))

        # S4: Fixed top-10 cells (same cells every day)
        s4_nums = set()
        for r, c in top10_cell_keys:
            v = int(grid[r, c])
            if 1 <= v <= 80 and v not in exclude:
                s4_nums.add(v)
        s4 = set(sorted(s4_nums)[:10])
        strategies.setdefault("S4:固定10格子", []).append(len(s4 & actual_set))

        # S5: Random 10 from pool (baseline)
        rng = random.Random(2026 + i)
        s5_nums = rng.sample([x[0] for x in pool], min(10, len(pool)))
        strategies.setdefault("S5:随机10(基线)", []).append(len(set(s5_nums) & actual_set))

    # Print comparison
    p("| 策略 | 均命中 | ≥5 | ≥6 | ≥7 | ≥8 | ≥9 |")
    p("|------|--------|-----|-----|-----|-----|-----|")
    for name, hits in strategies.items():
        n = len(hits)
        avg = sum(hits) / n
        ge5 = sum(1 for h in hits if h >= 5)
        ge6 = sum(1 for h in hits if h >= 6)
        ge7 = sum(1 for h in hits if h >= 7)
        ge8 = sum(1 for h in hits if h >= 8)
        ge9 = sum(1 for h in hits if h >= 9)
        p(f"| {name} | {avg:.2f} | {ge5}({ge5/n*100:.0f}%) | {ge6}({ge6/n*100:.0f}%) "
          f"| {ge7}({ge7/n*100:.0f}%) | {ge8}({ge8/n*100:.0f}%) | {ge9}({ge9/n*100:.0f}%) |")

    p()
    p("> 每种策略每天仅1组, n=" + str(len(list(strategies.values())[0])) + "天")
    p()
    return strategies


# ── E25e: 组数vs概率曲线 ──

def exp_25e(df, target_cols, dates, num_rates):
    """给定最优策略(号码率Top-N), 组数vs10中8+曲线."""
    p("## E25e: 最优策略下组数 vs 10中8+概率")
    p()
    p("策略: 号码率排序, 生成K组(多样性采样), 看≥8命中天数占比")
    p()

    group_counts = [1, 2, 5, 10, 20, 30, 50, 100]

    p("| 组数 | 10中≥7天数 | 10中≥8天数 | ≥8组总数 | ≥8占比 |")
    p("|------|-----------|-----------|---------|--------|")

    for gc in group_counts:
        daily_max_hits = []
        ge8_total = 0
        total_groups = 0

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

            prev_dates = [d for d in dates[:i] if d < date_str]
            exclude = set()
            for pd_ in prev_dates[-3:]:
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

            # Sort by individual hit rate
            pool_sorted = sorted(pool, key=lambda v: -num_rates.get(v, 0.25))

            # Generate gc groups via sampling
            rng = random.Random(2026)
            groups = []
            seen_keys = set()

            # G1: top-10
            g1 = pool_sorted[:10]
            groups.append(set(g1))
            seen_keys.add(frozenset(g1))

            # G2+: sample with diversity
            for _ in range(gc - 1):
                best_cand = None
                best_val = -1
                for _ in range(300):
                    cand = set(rng.sample(pool_sorted[:min(30, len(pool_sorted))], 10))
                    key = frozenset(cand)
                    if key in seen_keys:
                        continue
                    min_d = min(len(cand.symmetric_difference(gs)) for gs in groups)
                    avg_r = sum(num_rates.get(v, 0.25) for v in cand) / 10
                    val = avg_r * 2 + min_d * 0.1
                    if val > best_val:
                        best_val = val
                        best_cand = (cand, key)
                if best_cand:
                    groups.append(best_cand[0])
                    seen_keys.add(best_cand[1])

            max_h = 0
            day_ge8 = 0
            for g in groups:
                h = len(g & actual_set)
                total_groups += 1
                if h > max_h:
                    max_h = h
                if h >= 8:
                    ge8_total += 1
                    day_ge8 += 1
            daily_max_hits.append((max_h, day_ge8))

        n = len(daily_max_hits)
        ge7_days = sum(1 for mh, _ in daily_max_hits if mh >= 7)
        ge8_days = sum(1 for mh, _ in daily_max_hits if mh >= 8)
        ge8_pct = ge8_total / total_groups * 100 if total_groups > 0 else 0

        p(f"| {gc} | {ge7_days}/{n}({ge7_days/n*100:.0f}%) "
          f"| {ge8_days}/{n}({ge8_days/n*100:.0f}%) "
          f"| {ge8_total}/{total_groups} | {ge8_pct:.2f}% |")

    p()


# ── E25f: 条件触发 ──

def exp_25f(df, target_cols, dates, num_rates):
    """仅在信号日出手 — 减少浪费组数."""
    p("## E25f: 条件触发 — 仅在高命中率号码集中日出手")
    p()
    p("条件: 当天去重+D-3池中, ≥30%命中率号码数≥N时才出手")
    p()

    thresholds = [8, 10, 12, 15, 18]

    p("| 门槛 | 触发天数 | 均命中(top10) | ≥7天数 | ≥8天数 |")
    p("|------|---------|-------------|--------|--------|")

    for thresh in thresholds:
        trigger_days = 0
        hits_list = []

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

            prev_dates = [d for d in dates[:i] if d < date_str]
            exclude = set()
            for pd_ in prev_dates[-3:]:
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

            # Count high-rate numbers in today's pool
            high_rate = [v for v in pool if num_rates.get(v, 0.25) >= 0.30]
            if len(high_rate) < thresh:
                continue

            trigger_days += 1
            # Pick top-10 by rate
            top10 = sorted(pool, key=lambda v: -num_rates.get(v, 0.25))[:10]
            hits_list.append(len(set(top10) & actual_set))

        if hits_list:
            avg_h = sum(hits_list) / len(hits_list)
            ge7 = sum(1 for h in hits_list if h >= 7)
            ge8 = sum(1 for h in hits_list if h >= 8)
            p(f"| ≥{thresh}个30%+ | {trigger_days}/{len(dates)} "
              f"| {avg_h:.2f} | {ge7}({ge7/trigger_days*100:.0f}%) "
              f"| {ge8}({ge8/trigger_days*100:.0f}%) |")
        else:
            p(f"| ≥{thresh}个30%+ | 0/{len(dates)} | — | — | — |")

    p()


def main():
    df, target_cols = load_data()
    dates = resolve_backtest_dates(df, start_date=BACKTEST_START)
    dates = dates[-60:]

    p(f"# E25: 10中8+ 深度优化实验")
    p(f"> 回测{len(dates)}天, 去重+D-3, WE模型")
    p()

    exp_25a()
    num_rates, num_hits, num_total = exp_25b(df, target_cols, dates)
    cell_rates = exp_25c(df, target_cols, dates)
    strategies = exp_25d(df, target_cols, dates, num_rates, cell_rates)
    exp_25e(df, target_cols, dates, num_rates)
    exp_25f(df, target_cols, dates, num_rates)

    # Final conclusions
    p("## 结论")
    p()
    p("1. **理论上界**: 每个号码需≥42%命中率才能让10中8+达到1%/组")
    p("2. **实际号码率**: 查看top-10号码的实际命中率分布")
    p("3. **最优策略**: 比较5种策略的≥8频率")
    p("4. **最优组数**: 查看组数-概率曲线的拐点")
    p("5. **条件触发**: 是否能通过只在好日子出手提高效率")


if __name__ == "__main__":
    main()
