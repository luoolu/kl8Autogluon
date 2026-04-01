#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E13 Step 5: 最优格子数量搜索 + Step 6: 全中组合穷举

Step 5:
  - 对N=5,10,12,15,18,20,25,30,40: 选top-N格子by WF-test
  - 计算去重号码池大小、命中率、p值、高命中日
  - 绘制Pareto前沿: pool_size vs hit_rate
  - 贪心选择: 逐格子添加，最大化边际收益

Step 6:
  - C(top_cells, 3) 穷举3格全中组合
  - 贪心组选择: 逐组添加，最大化 any-group-all-hit
  - 与当前A-G组对比
"""

import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from experiments.e13_shared import (
    load_all_grid_data,
    compute_pool_stats,
    temporal_cv_3fold,
    walk_forward_validate,
    bonferroni_threshold,
    BASELINE,
    GridDay,
)
from Tools.we_grid_picker import QUANTILES, WE_FIXED_10_CELLS

RESULTS_DIR = Path(__file__).parent / "e13_results"


def load_cell_profiles() -> list[dict]:
    """加载Step 2结果."""
    fp = RESULTS_DIR / "cell_profiles.json"
    if not fp.exists():
        raise FileNotFoundError(f"先运行 e13_grid_cell_profiling.py: {fp}")
    with open(fp) as f:
        return json.load(f)


def cells_to_pool(
    data: list[GridDay],
    cells: list[tuple[int, int]],
) -> tuple[list[set[int]], list[frozenset]]:
    """给定cell列表，返回每天的去重号码池."""
    pool_per_day = []
    actual_per_day = []
    for d in data:
        pool = set()
        for qi, ci in cells:
            val = d.grid[qi, ci]
            if 1 <= val <= 80:
                pool.add(val)
        pool_per_day.append(pool)
        actual_per_day.append(d.actual)
    return pool_per_day, actual_per_day


# ============================================================
# Step 5: 最优格子数量
# ============================================================

def run_cell_count_search(data: list[GridDay], profiles: list[dict]) -> list[dict]:
    """测试不同数量的top格子."""
    print("\n" + "=" * 100)
    print("E13 Step 5: 最优格子数量搜索")
    print("=" * 100)

    # 按WF-test排序
    by_wf = sorted(profiles, key=lambda x: -x["wf_test"])

    results = []
    test_ns = [5, 8, 10, 12, 15, 18, 20, 25, 30, 40, 50]
    print(f"\n  {'N':>4} {'Pool':>6} {'Hit%':>7} {'p':>9} {'CV_mean':>7} {'CV_min':>7} {'WF_test':>8} {'≥9天':>5} {'≥10天':>5}")
    print("  " + "-" * 75)

    for n in test_ns:
        top_n_cells = [(p["qi"], p["ci"]) for p in by_wf[:n]]

        # 全样本
        pool_pd, actual_pd = cells_to_pool(data, top_n_cells)
        stats = compute_pool_stats(pool_pd, actual_pd)

        # CV + WF
        def _metric(subset: list[GridDay]) -> float:
            p, a = cells_to_pool(subset, top_n_cells)
            s = compute_pool_stats(p, a)
            return s["hit_rate"]

        cv = temporal_cv_3fold(data, _metric)
        wf = walk_forward_validate(data, _metric)

        hh = stats.get("high_hit_days", {})
        r = {
            "n_cells": n,
            "cells": [(p["qi"], p["ci"]) for p in by_wf[:n]],
            "avg_pool": stats["avg_pool"],
            "hit_rate": round(stats["hit_rate"] * 100, 3),
            "p_value": round(stats["p_value"], 6),
            "cv_mean": round(cv["mean"] * 100, 2),
            "cv_min": round(cv["min"] * 100, 2),
            "wf_test": round(wf["test"] * 100, 2),
            "ge9_days": hh.get(9, 0),
            "ge10_days": hh.get(10, 0),
        }
        results.append(r)
        print(f"  {n:>4} {r['avg_pool']:>5.1f} {r['hit_rate']:>6.1f}% {r['p_value']:>9.6f} "
              f"{r['cv_mean']:>6.1f}% {r['cv_min']:>6.1f}% {r['wf_test']:>7.1f}% "
              f"{r['ge9_days']:>5} {r['ge10_days']:>5}")

    # === 贪心选择 ===
    print(f"\n  [Greedy] 贪心格子选择 (逐格子添加，最大化边际WF命中率):")
    greedy_cells = []
    remaining = [(p["qi"], p["ci"]) for p in by_wf]

    # WF split
    n_total = len(data)
    split = int(n_total * 0.6)
    test_data = data[split:]

    for step in range(min(30, len(remaining))):
        best_cell = None
        best_rate = -1.0

        for qi, ci in remaining:
            candidate = greedy_cells + [(qi, ci)]
            pool_pd, actual_pd = cells_to_pool(test_data, candidate)
            stats = compute_pool_stats(pool_pd, actual_pd)
            if stats["hit_rate"] > best_rate:
                best_rate = stats["hit_rate"]
                best_cell = (qi, ci)

        if best_cell is None:
            break
        greedy_cells.append(best_cell)
        remaining.remove(best_cell)

        if (step + 1) in {5, 10, 15, 18, 20, 25, 30}:
            pool_pd, actual_pd = cells_to_pool(test_data, greedy_cells)
            stats = compute_pool_stats(pool_pd, actual_pd)
            p = next(x for x in profiles if x["qi"] == best_cell[0] and x["ci"] == best_cell[1])
            print(f"    Step {step+1:>2}: add {p['cell_label']:>12} → pool={stats['avg_pool']:.1f} "
                  f"WF_rate={stats['hit_rate']*100:.1f}%")

    return results


# ============================================================
# Step 6: 全中组合穷举
# ============================================================

def run_allhit_search(data: list[GridDay], profiles: list[dict]) -> list[dict]:
    """穷举3-cell全中组合."""
    print("\n" + "=" * 100)
    print("E13 Step 6: 3-Cell全中组合穷举")
    print("=" * 100)

    # 预筛: 只搜索个体命中率≥26%的格子 (减少搜索空间)
    high_cells = [(p["qi"], p["ci"]) for p in profiles if p["full_rate"] >= 26.0]
    n_high = len(high_cells)
    n_combos = n_high * (n_high - 1) * (n_high - 2) // 6
    print(f"\n  高命中率格子(≥26%): {n_high}个, C({n_high},3)={n_combos}个组合")

    # 预计算每天的cell值
    n_days = len(data)
    cell_values = {}  # (qi, ci) -> array of values
    cell_hits = {}    # (qi, ci) -> bool array
    for qi, ci in high_cells:
        vals = np.array([d.grid[qi, ci] for d in data])
        hits = np.array([d.grid[qi, ci] in d.actual for d in data])
        cell_values[(qi, ci)] = vals
        cell_hits[(qi, ci)] = hits

    # 穷举3-cell全中
    results = []
    for combo in combinations(high_cells, 3):
        c1, c2, c3 = combo
        # 全中 = 三个cell在同一天都命中 AND 三个cell的号码不同
        allhit_days = 0
        for day_i in range(n_days):
            if cell_hits[c1][day_i] and cell_hits[c2][day_i] and cell_hits[c3][day_i]:
                # 检查号码不同
                v1, v2, v3 = cell_values[c1][day_i], cell_values[c2][day_i], cell_values[c3][day_i]
                if v1 != v2 and v1 != v3 and v2 != v3:
                    allhit_days += 1

        allhit_rate = allhit_days / n_days if n_days else 0.0
        results.append({
            "cells": [list(c) for c in combo],
            "cell_labels": [f"q{QUANTILES[c[0]]}×#{c[1]+1}" for c in combo],
            "allhit_days": allhit_days,
            "allhit_rate": round(allhit_rate * 100, 2),
            "frequency": round(n_days / allhit_days, 1) if allhit_days > 0 else float("inf"),
        })

    results.sort(key=lambda x: -x["allhit_days"])

    # Top-20
    print(f"\n  Top-20 3-cell全中组合:")
    print(f"  {'Rank':>4} {'Cell1':>12} {'Cell2':>12} {'Cell3':>12} {'全中天':>6} {'全中率':>7} {'频率':>8}")
    for i, r in enumerate(results[:20]):
        print(f"  {i+1:>4} {r['cell_labels'][0]:>12} {r['cell_labels'][1]:>12} {r['cell_labels'][2]:>12} "
              f"{r['allhit_days']:>6} {r['allhit_rate']:>6.1f}% {r['frequency']:>7.1f}天")

    # === 贪心组选择 ===
    print(f"\n  [Greedy] 贪心组选择 (逐组添加，最大化any-group-all-hit):")
    top_groups = results[:100]  # 从top-100中选

    selected_groups = []
    covered_days = set()

    for step in range(10):
        best_group = None
        best_new_days = 0

        for group in top_groups:
            if group in selected_groups:
                continue
            # 计算该组覆盖的新天数
            cells = [tuple(c) for c in group["cells"]]
            new_days = set()
            for day_i in range(n_days):
                if day_i in covered_days:
                    continue
                if all(cell_hits[c][day_i] for c in cells):
                    vs = [cell_values[c][day_i] for c in cells]
                    if len(set(vs)) == 3:
                        new_days.add(day_i)
            if len(new_days) > best_new_days:
                best_new_days = len(new_days)
                best_group = group
                best_group["_new_days"] = new_days

        if best_group is None or best_new_days == 0:
            break

        selected_groups.append(best_group)
        covered_days |= best_group["_new_days"]
        coverage = len(covered_days) / n_days * 100
        freq = n_days / len(covered_days) if covered_days else float("inf")
        labels = " + ".join(best_group["cell_labels"])
        print(f"    组{step+1}: {labels} (新增{best_new_days}天) 累计覆盖={coverage:.1f}% (每{freq:.1f}天)")

    # 对比当前A-G
    print(f"\n    贪心选择 vs 当前A-G (47.3%):")
    print(f"    贪心 {len(selected_groups)}组: {len(covered_days)/n_days*100:.1f}%")

    return results[:50], selected_groups


def save_results(
    count_results: list[dict],
    allhit_top: list[dict],
    greedy_groups: list[dict],
) -> None:
    """保存结果."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Clean non-serializable data
    clean_groups = []
    for g in greedy_groups:
        cg = {}
        for k, v in g.items():
            if k == "_new_days":
                continue
            if isinstance(v, (set, frozenset)):
                cg[k] = list(v)
            elif isinstance(v, float) and (v == float("inf") or v != v):
                cg[k] = None
            else:
                cg[k] = v
        clean_groups.append(cg)

    # Clean allhit_top for JSON
    clean_allhit = []
    for item in allhit_top:
        ci = {}
        for k, v in item.items():
            if isinstance(v, float) and (v == float("inf") or v != v):
                ci[k] = None
            else:
                ci[k] = v
        clean_allhit.append(ci)

    # Clean count_results
    clean_counts = []
    for item in count_results:
        ci = {}
        for k, v in item.items():
            if isinstance(v, (set, frozenset)):
                ci[k] = list(v)
            elif isinstance(v, np.floating):
                ci[k] = float(v)
            elif isinstance(v, np.integer):
                ci[k] = int(v)
            else:
                ci[k] = v
        clean_counts.append(ci)

    out = RESULTS_DIR / "cell_count_allhit.json"
    with open(out, "w") as f:
        json.dump({
            "cell_count_search": clean_counts,
            "allhit_top50": clean_allhit,
            "greedy_groups": clean_groups,
        }, f, indent=2, ensure_ascii=False)
    print(f"\n  结果已保存: {out}")


def main() -> None:
    print("=" * 100)
    print("E13 Steps 5+6: 格子数量优化 + 全中组合穷举")
    print("=" * 100)

    print("\n[Loading] 加载回测数据...")
    data = load_all_grid_data()
    print(f"  {len(data)}天, {data[0].date} ~ {data[-1].date}")

    print("\n[Loading] 加载cell_profiles.json...")
    profiles = load_cell_profiles()
    print(f"  {len(profiles)}个格子")

    count_results = run_cell_count_search(data, profiles)
    allhit_top, greedy_groups = run_allhit_search(data, profiles)
    save_results(count_results, allhit_top, greedy_groups)

    print(f"\n{'='*100}")
    print("完成")
    print(f"{'='*100}")


if __name__ == "__main__":
    main()
