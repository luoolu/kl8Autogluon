#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E14 Practical Strategy: Fixed18 + Hot-Exclusion + D-3 Freshness
================================================================

基于E14发现的可操作策略:
1. Fixed18格子 (E13最优, WF=32.5%)
2. Hot-Exclusion: 格子连续命中≥3天 → 排除 (hot3=21.6%, hot4=10.5%)
3. D-3 Freshness: 格子值在前3天已开出 → 排除 (delta=+1.87pp, p=0.002)

回测: 210天 walk-forward (60/40)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from experiments.e13_shared import (
    BASELINE,
    load_all_grid_data,
    compute_pool_stats,
    walk_forward_validate,
    temporal_cv_3fold,
    binomial_p_value,
    GridDay,
)
from Tools.we_grid_picker import WE_FIXED_10_CELLS

RESULTS_DIR = Path(__file__).resolve().parent / "e14_results"
QUANTILE_LABELS = ["0.1", "0.2", "0.3", "0.4", "0.5", "0.6", "0.7", "0.8", "0.9"]


def strategy_fixed18(data: list[GridDay], day_idx: int) -> set[int]:
    """Baseline: 固定18格子取号码."""
    grid = data[day_idx].grid
    nums = set()
    for qi, ci in WE_FIXED_10_CELLS:
        v = grid[qi, ci]
        if 1 <= v <= 80:
            nums.add(v)
    return nums


def strategy_fixed18_hot_exclusion(
    data: list[GridDay], day_idx: int, hot_threshold: int = 3
) -> set[int]:
    """Fixed18 + 排除连续命中≥hot_threshold天的格子."""
    grid = data[day_idx].grid
    nums = set()
    for qi, ci in WE_FIXED_10_CELLS:
        # 检查该格子最近hot_threshold天是否全部命中
        is_hot = True
        for k in range(1, hot_threshold + 1):
            if day_idx - k < 0 or not data[day_idx - k].hit_matrix[qi, ci]:
                is_hot = False
                break
        if is_hot:
            continue  # 排除过热格子
        v = grid[qi, ci]
        if 1 <= v <= 80:
            nums.add(v)
    return nums


def strategy_fixed18_d3_freshness(
    data: list[GridDay], day_idx: int
) -> set[int]:
    """Fixed18 + 排除前3天已开出的号码."""
    grid = data[day_idx].grid
    # 前3天的所有开奖号码
    recent = set()
    for k in range(1, 4):
        if day_idx - k >= 0:
            recent |= data[day_idx - k].actual

    nums = set()
    for qi, ci in WE_FIXED_10_CELLS:
        v = grid[qi, ci]
        if 1 <= v <= 80 and v not in recent:
            nums.add(v)
    return nums


def strategy_fixed18_combined(
    data: list[GridDay], day_idx: int,
    hot_threshold: int = 3
) -> set[int]:
    """Fixed18 + Hot-Exclusion + D-3 Freshness (组合)."""
    grid = data[day_idx].grid
    recent = set()
    for k in range(1, 4):
        if day_idx - k >= 0:
            recent |= data[day_idx - k].actual

    nums = set()
    for qi, ci in WE_FIXED_10_CELLS:
        # Hot exclusion
        is_hot = True
        for k in range(1, hot_threshold + 1):
            if day_idx - k < 0 or not data[day_idx - k].hit_matrix[qi, ci]:
                is_hot = False
                break
        if is_hot:
            continue

        v = grid[qi, ci]
        if 1 <= v <= 80 and v not in recent:
            nums.add(v)
    return nums


def strategy_fixed18_hot_excl_only_fire_when_small(
    data: list[GridDay], day_idx: int,
    max_pool: int = 10
) -> set[int]:
    """组合策略, 但只在pool≤max_pool时出手 (追求密度)."""
    nums = strategy_fixed18_combined(data, day_idx)
    if len(nums) > max_pool:
        return set()  # 不出手
    return nums


def backtest_strategy(data: list[GridDay], strategy_fn, name: str,
                      start_idx: int = 3, **kwargs) -> dict:
    """对策略进行全量回测."""
    pools = []
    actuals = []
    daily_records = []

    for d in range(start_idx, len(data)):
        nums = strategy_fn(data, d, **kwargs)
        actual = data[d].actual
        pools.append(nums)
        actuals.append(actual)

        if nums:
            hits = len(nums & actual)
            daily_records.append({
                "date": data[d].date,
                "pool": len(nums),
                "hits": hits,
                "density": hits / len(nums),
            })

    active_days = sum(1 for p in pools if len(p) > 0)
    total_days = len(pools)

    if active_days == 0:
        return {"name": name, "active_days": 0}

    total_hits = sum(len(p & a) for p, a in zip(pools, actuals) if len(p) > 0)
    total_pool = sum(len(p) for p in pools if len(p) > 0)
    hit_rate = total_hits / total_pool if total_pool else 0

    p_value = compute_pool_stats(
        [p for p in pools if len(p) > 0],
        [a for p, a in zip(pools, actuals) if len(p) > 0],
    )["p_value"]

    densities = [r["density"] for r in daily_records]

    # 密度分布
    ge40 = sum(1 for d in densities if d >= 0.40)
    ge50 = sum(1 for d in densities if d >= 0.50)
    ge60 = sum(1 for d in densities if d >= 0.60)

    # Pool size分布
    pool_sizes = [r["pool"] for r in daily_records]

    return {
        "name": name,
        "active_days": active_days,
        "total_days": total_days,
        "coverage": round(active_days / total_days, 3),
        "avg_pool": round(np.mean(pool_sizes), 1),
        "median_pool": round(float(np.median(pool_sizes)), 1),
        "min_pool": min(pool_sizes),
        "max_pool": max(pool_sizes),
        "total_hits": total_hits,
        "total_pool": total_pool,
        "hit_rate": round(hit_rate, 4),
        "p_value": round(p_value, 6),
        "lift_pct": round((hit_rate - BASELINE) / BASELINE * 100, 1),
        "density_mean": round(float(np.mean(densities)), 4),
        "density_std": round(float(np.std(densities)), 4),
        "density_max": round(float(np.max(densities)), 4),
        "ge40_days": ge40,
        "ge50_days": ge50,
        "ge60_days": ge60,
        "ge40_pct": round(ge40 / active_days * 100, 1),
    }


def main():
    print("=" * 70)
    print("E14 Practical Strategy Backtest")
    print("=" * 70)

    data = load_all_grid_data()
    print(f"Loaded {len(data)} days ({data[0].date} ~ {data[-1].date})")

    strategies = [
        ("S0_fixed18_baseline", strategy_fixed18, {}),
        ("S1_hot_excl_ge2", strategy_fixed18_hot_exclusion, {"hot_threshold": 2}),
        ("S2_hot_excl_ge3", strategy_fixed18_hot_exclusion, {"hot_threshold": 3}),
        ("S3_d3_freshness", strategy_fixed18_d3_freshness, {}),
        ("S4_combined_hot3_d3", strategy_fixed18_combined, {"hot_threshold": 3}),
        ("S5_combined_hot2_d3", strategy_fixed18_combined, {"hot_threshold": 2}),
        ("S6_burst_pool10", strategy_fixed18_hot_excl_only_fire_when_small, {"max_pool": 10}),
        ("S7_burst_pool8", strategy_fixed18_hot_excl_only_fire_when_small, {"max_pool": 8}),
        ("S8_burst_pool6", strategy_fixed18_hot_excl_only_fire_when_small, {"max_pool": 6}),
    ]

    results = []
    for name, fn, kwargs in strategies:
        r = backtest_strategy(data, fn, name, **kwargs)
        results.append(r)

    print(f"\n{'Strategy':<25} {'Active':>6} {'Cover':>6} {'Pool':>6} {'HitRate':>8} "
          f"{'Lift':>7} {'p-value':>8} {'≥40%':>5} {'≥50%':>5} {'≥60%':>5} {'DenMax':>7}")
    print("-" * 100)
    for r in results:
        if r["active_days"] == 0:
            print(f"{r['name']:<25} {'(never fired)':>75}")
            continue
        print(f"{r['name']:<25} {r['active_days']:>6} {r['coverage']*100:>5.0f}% "
              f"{r['avg_pool']:>5.1f} {r['hit_rate']*100:>7.1f}% {r['lift_pct']:>+6.1f}% "
              f"{r['p_value']:>8.4f} {r['ge40_days']:>5} {r['ge50_days']:>5} "
              f"{r['ge60_days']:>5} {r['density_max']*100:>6.1f}%")

    # Walk-forward validation for top strategies
    print(f"\n{'='*70}")
    print("Walk-Forward Validation (60/40 split)")
    print(f"{'='*70}")

    split = int(len(data) * 0.6)
    train_data = data[:split]
    test_data = data[split:]
    print(f"  Train: {len(train_data)} days ({train_data[0].date} ~ {train_data[-1].date})")
    print(f"  Test:  {len(test_data)} days ({test_data[0].date} ~ {test_data[-1].date})")

    wf_results = []
    for name, fn, kwargs in strategies:
        train_r = backtest_strategy(train_data, fn, f"{name}_train", **kwargs)
        test_r = backtest_strategy(test_data, fn, f"{name}_test", **kwargs)
        wf = {
            "name": name,
            "train_hit_rate": train_r.get("hit_rate", 0),
            "test_hit_rate": test_r.get("hit_rate", 0),
            "train_active": train_r.get("active_days", 0),
            "test_active": test_r.get("active_days", 0),
            "train_pool": train_r.get("avg_pool", 0),
            "test_pool": test_r.get("avg_pool", 0),
            "test_p": test_r.get("p_value", 1.0),
            "drop": round(train_r.get("hit_rate", 0) - test_r.get("hit_rate", 0), 4),
        }
        wf_results.append(wf)

    print(f"\n{'Strategy':<25} {'TrainHR':>8} {'TestHR':>8} {'Drop':>7} {'TestP':>8} "
          f"{'TrainN':>7} {'TestN':>7}")
    print("-" * 80)
    for w in wf_results:
        print(f"{w['name']:<25} {w['train_hit_rate']*100:>7.1f}% {w['test_hit_rate']*100:>7.1f}% "
              f"{w['drop']*100:>+6.1f}% {w['test_p']:>8.4f} {w['train_active']:>7} {w['test_active']:>7}")

    # 3-fold CV
    print(f"\n{'='*70}")
    print("3-Fold Temporal CV")
    print(f"{'='*70}")

    for name, fn, kwargs in strategies[:6]:  # Top 6
        def metric_fn(subset, _fn=fn, _kw=kwargs):
            r = backtest_strategy(subset, _fn, "cv", **_kw)
            return r.get("hit_rate", 0)

        cv = temporal_cv_3fold(data, metric_fn)
        print(f"  {name:<25} mean={cv['mean']*100:.1f}% std={cv['std']*100:.1f}% "
              f"min={cv['min']*100:.1f}% folds={[round(f*100,1) for f in cv['folds']]}")

    # Save all results
    output = {
        "full_backtest": [{k: v for k, v in r.items()} for r in results],
        "walk_forward": wf_results,
    }
    with open(RESULTS_DIR / "e14_practical_results.json", "w") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print(f"\n结果已保存: {RESULTS_DIR / 'e14_practical_results.json'}")

    # Executive summary
    print(f"\n{'='*70}")
    print("RECOMMENDATION")
    print(f"{'='*70}")

    best = max(results, key=lambda r: r.get("hit_rate", 0))
    best_density = max(results, key=lambda r: r.get("ge50_days", 0))

    print(f"\n  最高命中率: {best['name']} → {best['hit_rate']*100:.1f}% (p={best['p_value']:.4f})")
    print(f"  最多≥50%密度日: {best_density['name']} → {best_density['ge50_days']}天")
    print(f"\n  策略选择取决于目标:")
    print(f"    - 每日稳定命中 → S0 (fixed18, 32.5%)")
    print(f"    - 提升精度 → S4/S5 (combined, 过滤后更精确)")
    print(f"    - 追求爆发密度 → S7/S8 (burst, 只在小pool时出手)")


if __name__ == "__main__":
    main()
