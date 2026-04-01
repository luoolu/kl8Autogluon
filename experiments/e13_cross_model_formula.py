#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E13 Step 9: 跨模型公式融合

研究:
  1. 对每个模型独立应用Formula V2，比较命中率
  2. 模型交集: WE_v2 ∩ TFT_v2 (已知最强=26.51%)
  3. 多模型格子共识: 每个(qi,ci)被几个模型预测为同一号码
  4. TFT格子分析: TFT的top cells vs WE的top cells相关性
  5. 三模型融合: WE∩TFT∩DeepAR
"""

import json
import sys
from pathlib import Path

import numpy as np
from collections import Counter

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from experiments.e13_shared import (
    load_multi_model_grid_data,
    compute_pool_stats,
    temporal_cv_3fold,
    walk_forward_validate,
    bonferroni_threshold,
    BASELINE,
    MODELS,
    MultiModelGridDay,
)
from Tools.we_grid_picker import QUANTILES

RESULTS_DIR = Path(__file__).parent / "e13_results"
QI = {f"q{q}": i for i, q in enumerate(QUANTILES)}


def apply_formula_to_model(
    data: list[MultiModelGridDay],
    model: str,
    union_qis: set[int],
    exclude_pairs: list[tuple[int, int]],
    exclude_ge3: bool = True,
) -> tuple[list[set[int]], list[frozenset]]:
    """对指定模型应用公式."""
    pool_per_day = []
    actual_per_day = []

    for d in data:
        if model not in d.grids:
            continue

        grid = d.grids[model]
        pool = set()
        for qi in union_qis:
            for ci in range(20):
                val = grid[qi, ci]
                if 1 <= val <= 80:
                    pool.add(val)

        if exclude_pairs:
            for qi_a, qi_b in exclude_pairs:
                row_a = set(grid[qi_a, ci] for ci in range(20) if 1 <= grid[qi_a, ci] <= 80)
                row_b = set(grid[qi_b, ci] for ci in range(20) if 1 <= grid[qi_b, ci] <= 80)
                pool -= (row_a & row_b)

        if exclude_ge3:
            num_counts = Counter()
            for qi in range(9):
                for ci in range(20):
                    val = grid[qi, ci]
                    if 1 <= val <= 80:
                        num_counts[val] += 1
            pool -= {n for n, c in num_counts.items() if c >= 3}

        pool_per_day.append(pool)
        actual_per_day.append(d.actual)

    return pool_per_day, actual_per_day


def run_per_model_analysis(data: list[MultiModelGridDay]) -> list[dict]:
    """每个模型独立应用V2公式."""
    print("\n" + "=" * 100)
    print("E13 Step 9.1: 每模型独立V2公式")
    print("=" * 100)

    v2_union = {QI["q0.4"], QI["q0.6"], QI["q0.7"], QI["q0.8"]}
    v2_excl = [(QI["q0.2"], QI["q0.5"]), (QI["q0.4"], QI["q0.5"])]

    results = []
    print(f"\n  {'Model':>30} {'Hit%':>7} {'p':>9} {'Pool':>6} {'≥9天':>5} {'≥10天':>5}")
    print("  " + "-" * 70)

    for model in MODELS:
        pool_pd, actual_pd = apply_formula_to_model(data, model, v2_union, v2_excl, True)
        if not pool_pd:
            continue
        stats = compute_pool_stats(pool_pd, actual_pd)
        hh = stats.get("high_hit_days", {})
        r = {
            "model": model,
            "hit_rate": round(stats["hit_rate"] * 100, 3),
            "p_value": round(stats["p_value"], 6),
            "avg_pool": round(stats["avg_pool"], 1),
            "ge9_days": hh.get(9, 0),
            "ge10_days": hh.get(10, 0),
        }
        results.append(r)
        print(f"  {model:>30} {r['hit_rate']:>6.1f}% {r['p_value']:>9.6f} "
              f"{r['avg_pool']:>5.0f} {r['ge9_days']:>5} {r['ge10_days']:>5}")

    results.sort(key=lambda x: -x["hit_rate"])
    return results


def run_intersection_analysis(data: list[MultiModelGridDay]) -> list[dict]:
    """模型交集分析."""
    print("\n" + "=" * 100)
    print("E13 Step 9.2: 模型V2公式交集分析")
    print("=" * 100)

    v2_union = {QI["q0.4"], QI["q0.6"], QI["q0.7"], QI["q0.8"]}
    v2_excl = [(QI["q0.2"], QI["q0.5"]), (QI["q0.4"], QI["q0.5"])]

    # 预计算每个模型每天的V2池
    model_pools = {}
    for model in MODELS:
        pool_pd, _ = apply_formula_to_model(data, model, v2_union, v2_excl, True)
        model_pools[model] = pool_pd

    actuals = [d.actual for d in data]
    n_days = len(data)

    results = []

    # 双模型交集
    print(f"\n  双模型交集:")
    print(f"  {'A':>20} {'B':>20} {'Hit%':>7} {'p':>9} {'Pool':>6}")
    print("  " + "-" * 65)

    top_models = ['WeightedEnsemble', 'TemporalFusionTransformer', 'DeepAR',
                  'Chronos2SmallFineTuned', 'Chronos2']

    from itertools import combinations as combs
    for m_a, m_b in combs(top_models, 2):
        if m_a not in model_pools or m_b not in model_pools:
            continue
        intersect_pools = [
            model_pools[m_a][i] & model_pools[m_b][i]
            for i in range(min(len(model_pools[m_a]), len(model_pools[m_b])))
        ]
        act = actuals[:len(intersect_pools)]
        stats = compute_pool_stats(intersect_pools, act)
        r = {
            "type": "intersection",
            "models": [m_a, m_b],
            "hit_rate": round(stats["hit_rate"] * 100, 3),
            "p_value": round(stats["p_value"], 6),
            "avg_pool": round(stats["avg_pool"], 1),
        }
        results.append(r)
        print(f"  {m_a:>20} {m_b:>20} {r['hit_rate']:>6.1f}% {r['p_value']:>9.6f} {r['avg_pool']:>5.0f}")

    # 三模型交集 (top-3)
    print(f"\n  三模型交集:")
    for m_a, m_b, m_c in combs(top_models[:4], 3):
        intersect_pools = [
            model_pools[m_a][i] & model_pools[m_b][i] & model_pools[m_c][i]
            for i in range(min(len(model_pools[m_a]), len(model_pools[m_b]), len(model_pools[m_c])))
        ]
        act = actuals[:len(intersect_pools)]
        stats = compute_pool_stats(intersect_pools, act)
        r = {
            "type": "intersection_3",
            "models": [m_a, m_b, m_c],
            "hit_rate": round(stats["hit_rate"] * 100, 3),
            "p_value": round(stats["p_value"], 6),
            "avg_pool": round(stats["avg_pool"], 1),
        }
        results.append(r)
        print(f"  {m_a[:10]:>10}∩{m_b[:10]:>10}∩{m_c[:10]:>10} "
              f"{r['hit_rate']:>6.1f}% {r['p_value']:>9.6f} pool={r['avg_pool']:.0f}")

    return results


def run_multi_model_grid(data: list[MultiModelGridDay]) -> list[dict]:
    """多模型格子共识分析."""
    print("\n" + "=" * 100)
    print("E13 Step 9.3: 多模型格子共识")
    print("=" * 100)

    n_days = len(data)

    # 对每个模型的每个cell(qi,ci)计算命中率
    model_cell_rates = {}
    for model in MODELS:
        rates = np.zeros((9, 20))
        count = 0
        for d in data:
            if model not in d.hit_matrices:
                continue
            rates += d.hit_matrices[model].astype(float)
            count += 1
        if count > 0:
            model_cell_rates[model] = rates / count

    # WE vs TFT 格子相关性
    if 'WeightedEnsemble' in model_cell_rates and 'TemporalFusionTransformer' in model_cell_rates:
        we = model_cell_rates['WeightedEnsemble'].flatten()
        tft = model_cell_rates['TemporalFusionTransformer'].flatten()
        corr = np.corrcoef(we, tft)[0, 1]
        print(f"\n  WE vs TFT 格子命中率相关: r={corr:.3f}")

        # TFT top-18
        tft_flat = [(qi, ci, model_cell_rates['TemporalFusionTransformer'][qi, ci])
                    for qi in range(9) for ci in range(20)]
        tft_flat.sort(key=lambda x: -x[2])
        tft_top18 = set((qi, ci) for qi, ci, _ in tft_flat[:18])
        we_top18 = set((qi, ci) for qi, ci, _ in
                      sorted([(qi, ci, model_cell_rates['WeightedEnsemble'][qi, ci])
                              for qi in range(9) for ci in range(20)],
                             key=lambda x: -x[2])[:18])
        overlap = tft_top18 & we_top18
        print(f"  WE top-18 ∩ TFT top-18 = {len(overlap)}个重叠")

        print(f"\n  TFT top-18 格子 (不在WE top-18中的):")
        for qi, ci in sorted(tft_top18 - we_top18):
            r = model_cell_rates['TemporalFusionTransformer'][qi, ci]
            print(f"    q{QUANTILES[qi]}×#{ci+1}: TFT_rate={r*100:.1f}%")

    # 多模型投票: 对每天的每个号码，计算几个模型在V2池中包含它
    print(f"\n  多模型投票分析 (几个模型的V2池包含某号码):")
    vote_thresholds = [2, 3, 4, 5]
    v2_union = {QI["q0.4"], QI["q0.6"], QI["q0.7"], QI["q0.8"]}
    v2_excl = [(QI["q0.2"], QI["q0.5"]), (QI["q0.4"], QI["q0.5"])]

    model_pools_daily = {}
    for model in MODELS:
        pools, _ = apply_formula_to_model(data, model, v2_union, v2_excl, True)
        model_pools_daily[model] = pools

    results = []
    print(f"  {'≥N模型':>8} {'Hit%':>7} {'p':>9} {'Pool':>6}")
    for threshold in vote_thresholds:
        vote_pools = []
        actuals = []
        for i, d in enumerate(data):
            votes = Counter()
            for model in MODELS:
                if i < len(model_pools_daily[model]):
                    for num in model_pools_daily[model][i]:
                        votes[num] += 1
            pool = {n for n, c in votes.items() if c >= threshold}
            vote_pools.append(pool)
            actuals.append(d.actual)

        stats = compute_pool_stats(vote_pools, actuals)
        r = {
            "threshold": threshold,
            "hit_rate": round(stats["hit_rate"] * 100, 3),
            "p_value": round(stats["p_value"], 6),
            "avg_pool": round(stats["avg_pool"], 1),
        }
        results.append(r)
        print(f"  ≥{threshold}模型{' ':>4} {r['hit_rate']:>6.1f}% {r['p_value']:>9.6f} {r['avg_pool']:>5.0f}")

    return results


def save_results(
    per_model: list[dict],
    intersections: list[dict],
    multi_model: list[dict],
) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / "cross_model.json"
    with open(out, "w") as f:
        json.dump({
            "per_model_v2": per_model,
            "intersections": intersections,
            "multi_model_vote": multi_model,
        }, f, indent=2, ensure_ascii=False)
    print(f"\n  结果已保存: {out}")


def main() -> None:
    print("=" * 100)
    print("E13 Step 9: 跨模型公式融合")
    print("=" * 100)

    print("\n[Loading] 加载多模型回测数据...")
    data = load_multi_model_grid_data()
    print(f"  {len(data)}天, {len(data[0].grids)}个模型")

    per_model = run_per_model_analysis(data)
    intersections = run_intersection_analysis(data)
    multi_model = run_multi_model_grid(data)

    save_results(per_model, intersections, multi_model)


if __name__ == "__main__":
    main()
