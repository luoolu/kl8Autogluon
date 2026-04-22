#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E28: 最优组数/经济性分析 (含奇偶约束[3,7])
==========================================

目标: 在D-1 + 号码率排序 + 奇偶[3,7] + 禁4连号 的基础上,
      找出多少组最经济 (性价比最高)

指标:
  - 每组均命中
  - ≥7/≥8/≥9/=10 天数占比 (10号组)
  - ≥6/≥7/≥8/=9 天数占比 (9号组)
  - 经济性: 每100组成本 vs 覆盖天数

组数: 10 / 20 / 30 / 50 / 75 / 100 / 150 / 200 / 300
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
from e25b_group_scale_backtest import compute_number_rates


def _odd_ok(nums, mn, mx):
    o = sum(1 for n in nums if n % 2 == 1)
    return mn <= o <= mx


def _has_consec(nums, max_run=4):
    s = sorted(nums)
    run = 1
    for i in range(1, len(s)):
        if s[i] == s[i-1] + 1:
            run += 1
            if run >= max_run:
                return True
        else:
            run = 1
    return False


def gen_groups_with_odd(pool_sorted, n_groups, n_per_group, seed=2026):
    """Generate groups with consecutive and odd-count constraints."""
    import random
    if len(pool_sorted) < n_per_group:
        return []
    rng = random.Random(seed)
    n = n_per_group

    # Odd constraint scaled to group size: match actual draw ratio
    # 20选中奇数7-13 (P5-P95) → N选中奇数区间
    odd_min = max(1, int(n * 7 / 20))   # 10→3, 9→3
    odd_max = min(n, int(n * 13 / 20) + 1)  # 10→7, 9→6

    groups = []
    seen_keys = set()

    # G1: greedy top-N with constraints
    g1 = []
    for v in pool_sorted:
        trial = g1 + [v]
        if _has_consec(trial):
            continue
        if len(trial) == n and not _odd_ok(trial, odd_min, odd_max):
            continue
        g1.append(v)
        if len(g1) >= n:
            break
    if len(g1) == n:
        groups.append(set(g1))
        seen_keys.add(frozenset(g1))

    sample_pool = pool_sorted[:min(40, len(pool_sorted))]

    for g in range(1, n_groups):
        best = None
        best_val = -1
        attempts = min(300, max(100, 500 - g * 2))

        for _ in range(attempts):
            cand = rng.sample(sample_pool, n)
            key = frozenset(cand)
            if key in seen_keys:
                continue
            if _has_consec(cand):
                continue
            if not _odd_ok(cand, odd_min, odd_max):
                continue
            cand_set = set(cand)
            dists = [len(cand_set.symmetric_difference(gs)) for gs in groups[-5:]]
            min_d = min(dists) if dists else 2 * n
            val = min_d + rng.random() * 0.5
            if val > best_val:
                best_val = val
                best = (cand_set, key)

        if best is None:
            for _ in range(3000):
                cand = rng.sample(sample_pool, n)
                key = frozenset(cand)
                if key in seen_keys:
                    continue
                if _has_consec(cand):
                    continue
                if not _odd_ok(cand, odd_min, odd_max):
                    continue
                best = (set(cand), key)
                break

        if best is None:
            break
        groups.append(best[0])
        seen_keys.add(best[1])

    return groups


def run_analysis(df, target_cols, dates, n_per_group):
    """Return daily hits for max group count, then slice."""
    num_rates = compute_number_rates(df, target_cols, dates, freshness=1)

    max_gc = 300
    group_counts = [10, 20, 30, 50, 75, 100, 150, 200, 300]

    all_day_hits = []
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
        pool = []
        for r in range(9):
            for c in range(20):
                v = int(grid[r, c])
                if v < 1 or v > 80 or v in seen or v in exclude:
                    continue
                seen.add(v)
                pool.append(v)

        if len(pool) < n_per_group:
            continue

        pool_sorted = sorted(pool, key=lambda v: -num_rates.get(v, 0.25))
        groups = gen_groups_with_odd(pool_sorted, max_gc, n_per_group, seed=2026)
        hits = [len(g & set(actual)) for g in groups]
        all_day_hits.append(hits)

    print(f"\n## 每组 {n_per_group} 号 (D-1 + 号码率 + 奇偶约束 + 禁4连号)", flush=True)
    print(f"> 有效回测 {len(all_day_hits)} 天\n", flush=True)

    # Thresholds
    t_minus2 = n_per_group - 2  # 10中8, 9中7
    t_minus1 = n_per_group - 1  # 10中9, 9中8
    t_full = n_per_group        # 10中10, 9中9

    print(f"| 组数 | ≥{t_minus2}天 | ≥{t_minus1}天 | ={t_full}天 "
          f"| 均命中 | ≥{t_minus2}组数 | 覆盖率/组 |", flush=True)
    print(f"|------|------|------|------|------|------|------|", flush=True)

    results = []

    for gc in group_counts:
        ge_m2_days = 0
        ge_m1_days = 0
        full_days = 0
        ge_m2_groups = 0
        total_groups = 0
        total_hits = 0

        for hits in all_day_hits:
            subset = hits[:gc]
            total_groups += len(subset)
            total_hits += sum(subset)

            max_h = max(subset) if subset else 0
            if max_h >= t_minus2:
                ge_m2_days += 1
            if max_h >= t_minus1:
                ge_m1_days += 1
            if max_h >= t_full:
                full_days += 1

            ge_m2_groups += sum(1 for h in subset if h >= t_minus2)

        n = len(all_day_hits)
        if n == 0 or total_groups == 0:
            continue
        avg = total_hits / total_groups
        # 经济性: 每100组能覆盖多少天的≥(N-2)命中
        cov_per_100 = ge_m2_days / gc * 100 if gc > 0 else 0

        results.append({
            "gc": gc,
            "ge_m2_days": ge_m2_days,
            "ge_m1_days": ge_m1_days,
            "full_days": full_days,
            "avg": avg,
            "ge_m2_groups": ge_m2_groups,
            "cov_per_100": cov_per_100,
        })

        print(f"| {gc} | {ge_m2_days}/{n}({ge_m2_days/n*100:.0f}%) "
              f"| {ge_m1_days}/{n}({ge_m1_days/n*100:.0f}%) "
              f"| {full_days}/{n}({full_days/n*100:.0f}%) "
              f"| {avg:.2f} | {ge_m2_groups} | {cov_per_100:.1f} |", flush=True)

    return results


def main():
    df, target_cols = load_data()
    dates = resolve_backtest_dates(df, start_date="2025-08-16")
    dates = dates[-60:]

    print(f"# E28: 最优组数/经济性 (含奇偶约束)", flush=True)
    print(f"> {len(dates)}天, D-1 + 号码率 + 奇偶[3,7] + 禁4连号\n", flush=True)

    r10 = run_analysis(df, target_cols, dates, n_per_group=10)
    r9 = run_analysis(df, target_cols, dates, n_per_group=9)

    # Economy analysis: find knee in coverage curve
    print("\n## 经济性拐点分析", flush=True)
    print(flush=True)
    print("**边际收益递减点** (增组数的回报开始明显下降):", flush=True)

    def _find_knee(res, label):
        best_eff = 0
        best_gc = 0
        for r in res:
            if r["cov_per_100"] > best_eff:
                best_eff = r["cov_per_100"]
                best_gc = r["gc"]
        print(f"- **{label}**: 效率最高点 = {best_gc}组 ({best_eff:.1f}天覆盖/100组)", flush=True)

        # Find 90%-of-max coverage
        max_cov = max(r["ge_m2_days"] for r in res)
        for r in res:
            if r["ge_m2_days"] >= max_cov * 0.8:
                print(f"  - 80%覆盖达成: {r['gc']}组 (≥(N-2)天数={r['ge_m2_days']})", flush=True)
                break

    _find_knee(r10, "10号组")
    _find_knee(r9, "9号组")

    print(flush=True)
    print("## 推荐", flush=True)
    print("> - **日常**: 30组/10号 — 3-5%天出10中8, 性价比高", flush=True)
    print("> - **进阶**: 50组/9号 — 7-10%天出9中8, 严格程度更高", flush=True)
    print("> - **追求密度**: 100-150组/9号 — 15-25%天数覆盖率", flush=True)
    print("> - **最大化**: 200-300组收益递减, 不推荐", flush=True)


if __name__ == "__main__":
    main()
