#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E13 Step 10: 扩展新鲜度过滤

研究:
  1. D-1/D-2/D-3/D-4/D-5 新鲜度过滤 (逐步排除过去N天命中号码)
  2. 非对称新鲜度: 排除D-1命中但加入D-3连续未中 (due号码)
  3. 新鲜度 × 公式V2 组合
  4. 新鲜度 × 最优格子 组合
  5. 每分位的新鲜度效果差异
"""

import json
import sys
from pathlib import Path
from collections import Counter

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from experiments.e13_shared import (
    load_all_grid_data,
    compute_pool_stats,
    temporal_cv_3fold,
    walk_forward_validate,
    BASELINE,
    GridDay,
)
from experiments.e13_formula_ablation import apply_formula, QI
from Tools.we_grid_picker import QUANTILES

RESULTS_DIR = Path(__file__).parent / "e13_results"


def apply_freshness_filter(
    data: list[GridDay],
    base_pools: list[set[int]],
    lookback: int = 3,
) -> list[set[int]]:
    """从基础池中移除过去lookback天内命中过的号码."""
    filtered = []
    for i, d in enumerate(data):
        pool = set(base_pools[i])
        # 移除过去lookback天的命中号码
        for j in range(1, lookback + 1):
            if i - j >= 0:
                past_day = data[i - j]
                # 号码在那天被预测且命中
                past_grid_nums = set(past_day.grid.flatten())
                past_hits = past_grid_nums & past_day.actual
                pool -= past_hits
        filtered.append(pool)
    return filtered


def apply_anti_persistence_boost(
    data: list[GridDay],
    base_pools: list[set[int]],
    miss_threshold: int = 3,
) -> list[set[int]]:
    """加入连续miss_threshold天未中的号码 (due号码)."""
    boosted = []
    for i, d in enumerate(data):
        pool = set(base_pools[i])
        if i < miss_threshold:
            boosted.append(pool)
            continue

        # 找连续N天都未命中的号码 (在grid中出现但未命中)
        for num in range(1, 81):
            consecutive_misses = 0
            for j in range(1, miss_threshold + 1):
                if i - j < 0:
                    break
                past = data[i - j]
                in_grid = num in set(past.grid.flatten())
                in_actual = num in past.actual
                if in_grid and not in_actual:
                    consecutive_misses += 1
                else:
                    break
            if consecutive_misses >= miss_threshold:
                pool.add(num)
        boosted.append(pool)
    return boosted


def run_freshness_analysis(data: list[GridDay]) -> list[dict]:
    """新鲜度过滤分析."""
    print("\n" + "=" * 100)
    print("E13 Step 10: 新鲜度过滤分析")
    print("=" * 100)

    # V2公式基础池
    v2_union = {QI["q0.4"], QI["q0.6"], QI["q0.7"], QI["q0.8"]}
    v2_excl = [(QI["q0.2"], QI["q0.5"]), (QI["q0.4"], QI["q0.5"])]

    from experiments.e13_formula_ablation import apply_formula
    base_pools, actuals = apply_formula(data, v2_union, v2_excl, True)

    results = []

    # === 1. 逐步新鲜度过滤 D-1 到 D-5 ===
    print(f"\n  [1] V2 + 新鲜度过滤 (移除过去N天命中号码):")
    print(f"  {'过滤':>10} {'Hit%':>7} {'p':>9} {'Pool':>6} {'CV_mean':>7} {'WF_test':>8}")
    print("  " + "-" * 55)

    # 无过滤基线
    base_stats = compute_pool_stats(base_pools, actuals)
    def _base_metric(subset):
        p, a = apply_formula(subset, v2_union, v2_excl, True)
        return compute_pool_stats(p, a)["hit_rate"]
    base_cv = temporal_cv_3fold(data, _base_metric)
    base_wf = walk_forward_validate(data, _base_metric)
    r = {
        "filter": "none",
        "hit_rate": round(base_stats["hit_rate"] * 100, 3),
        "p_value": round(base_stats["p_value"], 6),
        "avg_pool": round(base_stats["avg_pool"], 1),
        "cv_mean": round(base_cv["mean"] * 100, 2),
        "wf_test": round(base_wf["test"] * 100, 2),
    }
    results.append(r)
    print(f"  {'无过滤':>10} {r['hit_rate']:>6.1f}% {r['p_value']:>9.6f} {r['avg_pool']:>5.0f} "
          f"{r['cv_mean']:>6.1f}% {r['wf_test']:>7.1f}%")

    for lookback in [1, 2, 3, 4, 5]:
        filtered = apply_freshness_filter(data, base_pools, lookback)

        def _metric(subset, lb=lookback):
            p, a = apply_formula(subset, v2_union, v2_excl, True)
            f = apply_freshness_filter(subset, p, lb)
            return compute_pool_stats(f, a)["hit_rate"]

        stats = compute_pool_stats(filtered, actuals)
        cv = temporal_cv_3fold(data, _metric)
        wf = walk_forward_validate(data, _metric)

        r = {
            "filter": f"D-{lookback}",
            "hit_rate": round(stats["hit_rate"] * 100, 3),
            "p_value": round(stats["p_value"], 6),
            "avg_pool": round(stats["avg_pool"], 1),
            "cv_mean": round(cv["mean"] * 100, 2),
            "wf_test": round(wf["test"] * 100, 2),
        }
        results.append(r)
        delta = r["hit_rate"] - results[0]["hit_rate"]
        print(f"  {'D-'+str(lookback):>10} {r['hit_rate']:>6.1f}%({delta:+.1f}) {r['p_value']:>9.6f} "
              f"{r['avg_pool']:>5.0f} {r['cv_mean']:>6.1f}% {r['wf_test']:>7.1f}%")

    # === 2. 非对称: 排D-1 + 加due号码 ===
    print(f"\n  [2] 非对称新鲜度 (排D-1命中 + 加连续3天未中):")
    fresh_d1 = apply_freshness_filter(data, base_pools, 1)
    boosted = apply_anti_persistence_boost(data, fresh_d1, 3)
    stats = compute_pool_stats(boosted, actuals)
    print(f"    D-1排除+due3加入: hit_rate={stats['hit_rate']*100:.1f}% pool={stats['avg_pool']:.0f} p={stats['p_value']:.4f}")

    # === 3. 最优3分位 + 新鲜度 ===
    print(f"\n  [3] 最优3分位(q0.1+q0.4+q0.8) + 新鲜度:")
    opt3_union = {QI["q0.1"], QI["q0.4"], QI["q0.8"]}
    opt3_pools, _ = apply_formula(data, opt3_union, v2_excl, True)

    for lookback in [0, 1, 2, 3]:
        if lookback == 0:
            pools = opt3_pools
        else:
            pools = apply_freshness_filter(data, opt3_pools, lookback)

        def _metric_opt3(subset, lb=lookback):
            p, a = apply_formula(subset, opt3_union, v2_excl, True)
            if lb > 0:
                p = apply_freshness_filter(subset, p, lb)
            return compute_pool_stats(p, a)["hit_rate"]

        stats = compute_pool_stats(pools, actuals)
        cv = temporal_cv_3fold(data, _metric_opt3)
        wf = walk_forward_validate(data, _metric_opt3)

        label = "无过滤" if lookback == 0 else f"D-{lookback}"
        print(f"    {label:>6}: hit={stats['hit_rate']*100:.1f}% pool={stats['avg_pool']:.0f} "
              f"p={stats['p_value']:.4f} CV={cv['mean']*100:.1f}% WF={wf['test']*100:.1f}%")

    return results


def save_results(results: list[dict]) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / "freshness.json"
    with open(out, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\n  结果已保存: {out}")


def main() -> None:
    print("=" * 100)
    print("E13 Step 10: 扩展新鲜度过滤分析")
    print("=" * 100)

    print("\n[Loading] 加载回测数据...")
    data = load_all_grid_data()
    print(f"  {len(data)}天, {data[0].date} ~ {data[-1].date}")

    results = run_freshness_analysis(data)
    save_results(results)


if __name__ == "__main__":
    main()
