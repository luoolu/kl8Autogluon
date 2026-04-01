#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E13 Step 12: Pareto前沿综合分析

汇总所有Phase 2-4的发现，构建:
  A: V2 baseline (30号, 26.1%)
  B: WE∩TFT共识 (17号, 26.5%)
  C: 最优格子top-N (5-50号)
  D: V2 + D-3新鲜度 (13号, 26.8%)
  E: 3q_q0.1+q0.4+q0.8 (21号, 26.2%)
  F: 3q + D-3新鲜度 (9号, 27.7%)
  G: 格子+公式交集
  H: 格子+公式+新鲜度 全组合
"""

import json
import sys
from pathlib import Path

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
from experiments.e13_freshness_analysis import apply_freshness_filter
from experiments.e13_cell_count_optimization import cells_to_pool, load_cell_profiles
from Tools.we_grid_picker import QUANTILES

RESULTS_DIR = Path(__file__).parent / "e13_results"


def build_strategies(data: list[GridDay], profiles: list[dict]) -> list[dict]:
    """构建所有策略组合."""
    results = []
    actuals = [d.actual for d in data]
    by_wf = sorted(profiles, key=lambda x: -x["wf_test"])

    v2_union = {QI["q0.4"], QI["q0.6"], QI["q0.7"], QI["q0.8"]}
    v2_excl = [(QI["q0.2"], QI["q0.5"]), (QI["q0.4"], QI["q0.5"])]
    opt3_union = {QI["q0.1"], QI["q0.4"], QI["q0.8"]}

    strategies = {}

    # === A: V2 baseline ===
    pools_a, _ = apply_formula(data, v2_union, v2_excl, True)
    strategies["A_V2_baseline"] = pools_a

    # === B: V2 简化 (去掉无效减法项) ===
    pools_b, _ = apply_formula(data, v2_union, [], True)
    strategies["B_V2_simplified"] = pools_b

    # === C: 最优3分位 q0.1+q0.4+q0.8 ===
    pools_c, _ = apply_formula(data, opt3_union, v2_excl, True)
    strategies["C_3q_opt"] = pools_c

    # === D: V2 + D-3新鲜度 ===
    strategies["D_V2_D3"] = apply_freshness_filter(data, pools_a, 3)

    # === E: 3q + D-3新鲜度 ===
    strategies["E_3q_D3"] = apply_freshness_filter(data, pools_c, 3)

    # === F: Top-12 格子 ===
    top12 = [(p["qi"], p["ci"]) for p in by_wf[:12]]
    pools_f, _ = cells_to_pool(data, top12)
    strategies["F_top12_cells"] = pools_f

    # === G: Top-18 格子 (当前) ===
    from Tools.we_grid_picker import WE_FIXED_10_CELLS
    pools_g, _ = cells_to_pool(data, WE_FIXED_10_CELLS)
    strategies["G_current_18cells"] = pools_g

    # === H: Top-18格子 (优化后) ===
    top18_new = [(p["qi"], p["ci"]) for p in by_wf[:18]]
    pools_h, _ = cells_to_pool(data, top18_new)
    strategies["H_optimal_18cells"] = pools_h

    # === I: 格子∩公式 (只选既在格子又在公式中的号码) ===
    strategies["I_cells12_AND_V2"] = [
        pools_f[i] & pools_a[i] for i in range(len(data))
    ]

    # === J: 格子∩3q (只选既在格子又在3q中的号码) ===
    strategies["J_cells12_AND_3q"] = [
        pools_f[i] & pools_c[i] for i in range(len(data))
    ]

    # === K: 格子+公式+新鲜度 ===
    strategies["K_cells12_AND_V2_D3"] = [
        (pools_f[i] & pools_a[i]) for i in range(len(data))
    ]
    strategies["K_cells12_AND_V2_D3"] = apply_freshness_filter(
        data, strategies["K_cells12_AND_V2_D3"], 3
    )

    # === L: V2 + D-5 极端新鲜度 ===
    strategies["L_V2_D5"] = apply_freshness_filter(data, pools_a, 5)

    # === M: 3q + D-2 ===
    strategies["M_3q_D2"] = apply_freshness_filter(data, pools_c, 2)

    # 评估所有策略
    print(f"\n  Pareto前沿分析 ({len(strategies)}个策略):")
    print(f"  {'Strategy':>28} {'Hit%':>7} {'Pool':>6} {'p':>9} {'CV_mean':>7} {'CV_min':>7} {'WF_test':>8}")
    print("  " + "-" * 80)

    for name, pools in strategies.items():
        stats = compute_pool_stats(pools, actuals)

        def _metric(subset, n=name):
            # Reconstruct pool for this subset
            if n.startswith("A_"):
                p, _ = apply_formula(subset, v2_union, v2_excl, True)
            elif n.startswith("B_"):
                p, _ = apply_formula(subset, v2_union, [], True)
            elif n.startswith("C_") or n == "E_3q_D3" or n == "M_3q_D2":
                p, _ = apply_formula(subset, opt3_union, v2_excl, True)
                if "D3" in n:
                    p = apply_freshness_filter(subset, p, 3)
                elif "D2" in n:
                    p = apply_freshness_filter(subset, p, 2)
            elif n.startswith("D_"):
                p, _ = apply_formula(subset, v2_union, v2_excl, True)
                p = apply_freshness_filter(subset, p, 3)
            elif n.startswith("F_"):
                p, _ = cells_to_pool(subset, top12)
            elif n.startswith("G_"):
                p, _ = cells_to_pool(subset, list(WE_FIXED_10_CELLS))
            elif n.startswith("H_"):
                p, _ = cells_to_pool(subset, top18_new)
            elif n.startswith("I_"):
                p1, _ = cells_to_pool(subset, top12)
                p2, _ = apply_formula(subset, v2_union, v2_excl, True)
                p = [p1[i] & p2[i] for i in range(len(subset))]
            elif n.startswith("J_"):
                p1, _ = cells_to_pool(subset, top12)
                p2, _ = apply_formula(subset, opt3_union, v2_excl, True)
                p = [p1[i] & p2[i] for i in range(len(subset))]
            elif n.startswith("K_"):
                p1, _ = cells_to_pool(subset, top12)
                p2, _ = apply_formula(subset, v2_union, v2_excl, True)
                p = [p1[i] & p2[i] for i in range(len(subset))]
                p = apply_freshness_filter(subset, p, 3)
            elif n.startswith("L_"):
                p, _ = apply_formula(subset, v2_union, v2_excl, True)
                p = apply_freshness_filter(subset, p, 5)
            else:
                p = pools[:len(subset)]
            a = [s.actual for s in subset]
            return compute_pool_stats(p, a)["hit_rate"]

        cv = temporal_cv_3fold(data, _metric)
        wf = walk_forward_validate(data, _metric)

        r = {
            "strategy": name,
            "hit_rate": round(stats["hit_rate"] * 100, 2),
            "avg_pool": round(stats["avg_pool"], 1),
            "p_value": round(stats["p_value"], 6),
            "cv_mean": round(cv["mean"] * 100, 2),
            "cv_min": round(cv["min"] * 100, 2),
            "wf_test": round(wf["test"] * 100, 2),
            "high_hit_days": stats.get("high_hit_days", {}),
        }
        results.append(r)
        print(f"  {name:>28} {r['hit_rate']:>6.1f}% {r['avg_pool']:>5.1f} {r['p_value']:>9.6f} "
              f"{r['cv_mean']:>6.1f}% {r['cv_min']:>6.1f}% {r['wf_test']:>7.1f}%")

    # Pareto前沿标识
    print(f"\n  Pareto前沿 (更少号码+更高命中率的最优边界):")
    sorted_by_pool = sorted(results, key=lambda x: x["avg_pool"])
    pareto = []
    best_rate = 0.0
    for r in sorted_by_pool:
        if r["hit_rate"] >= best_rate:
            pareto.append(r)
            best_rate = r["hit_rate"]
    for r in pareto:
        print(f"    ★ {r['strategy']:>28}: pool={r['avg_pool']:.0f} hit={r['hit_rate']:.1f}% WF={r['wf_test']:.1f}%")

    return results, pareto


def save_results(results: list[dict], pareto: list[dict]) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / "pareto_frontier.json"
    with open(out, "w") as f:
        json.dump({
            "all_strategies": results,
            "pareto_frontier": pareto,
        }, f, indent=2, ensure_ascii=False)
    print(f"\n  结果已保存: {out}")


def main() -> None:
    print("=" * 100)
    print("E13 Step 12: Pareto前沿综合分析")
    print("=" * 100)

    print("\n[Loading]...")
    data = load_all_grid_data()
    profiles = load_cell_profiles()
    print(f"  {len(data)}天, {len(profiles)}个格子")

    results, pareto = build_strategies(data, profiles)
    save_results(results, pareto)

    print(f"\n{'='*100}")
    print("E13 研究完成")
    print(f"{'='*100}")


if __name__ == "__main__":
    main()
