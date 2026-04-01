#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E13 Step 7+8: 公式V2消融 + 分位并集穷举搜索

Step 7 — 消融实验:
  - 移除每个减法项: -(q0.2∩q0.5), -(q0.4∩q0.5), -(≥3共识)
  - 移除每个并集项: q0.4, q0.6, q0.7, q0.8
  - 添加新减法项/并集项

Step 8 — 穷举搜索:
  - ALL C(9,2)=36 两分位并集
  - ALL C(9,3)=84 三分位并集
  - ALL C(9,4)=126 四分位并集
  - 带最佳减法项组合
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
from Tools.we_grid_picker import QUANTILES

RESULTS_DIR = Path(__file__).parent / "e13_results"

# 分位索引映射
QI = {f"q{q}": i for i, q in enumerate(QUANTILES)}  # e.g. QI["q0.4"] = 3


def apply_formula(
    data: list[GridDay],
    union_qis: set[int],
    exclude_pairs: list[tuple[int, int]] | None = None,
    exclude_ge3: bool = True,
) -> tuple[list[set[int]], list[frozenset]]:
    """应用分位公式，返回每天的号码池和实际开奖.

    Formula:
      pool = ∪(union_qis rows) - ∪(exclude_pairs intersections) - (≥3 quantile consensus)
    """
    pool_per_day = []
    actual_per_day = []

    for d in data:
        # Step 1: Union of selected quantile rows
        pool = set()
        for qi in union_qis:
            for ci in range(20):
                val = d.grid[qi, ci]
                if 1 <= val <= 80:
                    pool.add(val)

        # Step 2: Remove intersection pairs (negative consensus)
        if exclude_pairs:
            for qi_a, qi_b in exclude_pairs:
                row_a = set(d.grid[qi_a, ci] for ci in range(20) if 1 <= d.grid[qi_a, ci] <= 80)
                row_b = set(d.grid[qi_b, ci] for ci in range(20) if 1 <= d.grid[qi_b, ci] <= 80)
                pool -= (row_a & row_b)

        # Step 3: Remove numbers appearing in ≥3 quantiles
        if exclude_ge3:
            from collections import Counter
            num_counts = Counter()
            for qi in range(9):
                for ci in range(20):
                    val = d.grid[qi, ci]
                    if 1 <= val <= 80:
                        num_counts[val] += 1
            ge3_nums = {n for n, c in num_counts.items() if c >= 3}
            pool -= ge3_nums

        pool_per_day.append(pool)
        actual_per_day.append(d.actual)

    return pool_per_day, actual_per_day


def evaluate_formula(
    data: list[GridDay],
    union_qis: set[int],
    exclude_pairs: list[tuple[int, int]] | None = None,
    exclude_ge3: bool = True,
    label: str = "",
) -> dict:
    """评估一个公式的全样本/CV/WF统计."""
    pool_per_day, actual_per_day = apply_formula(data, union_qis, exclude_pairs, exclude_ge3)
    full_stats = compute_pool_stats(pool_per_day, actual_per_day)

    # 3-fold CV
    def _metric(subset: list[GridDay]) -> float:
        p, a = apply_formula(subset, union_qis, exclude_pairs, exclude_ge3)
        stats = compute_pool_stats(p, a)
        return stats["hit_rate"]

    cv = temporal_cv_3fold(data, _metric)
    wf = walk_forward_validate(data, _metric)

    return {
        "label": label,
        "union_qis": sorted(union_qis),
        "exclude_pairs": exclude_pairs or [],
        "exclude_ge3": exclude_ge3,
        "hit_rate": round(full_stats["hit_rate"] * 100, 3),
        "p_value": round(full_stats["p_value"], 6),
        "avg_pool": round(full_stats["avg_pool"], 1),
        "avg_hits": round(full_stats["avg_hits"], 1),
        "high_hit_days": full_stats.get("high_hit_days", {}),
        "cv_mean": round(cv["mean"] * 100, 2),
        "cv_std": round(cv["std"] * 100, 2),
        "cv_min": round(cv["min"] * 100, 2),
        "cv_folds": [round(f * 100, 2) for f in cv.get("folds", [])],
        "wf_train": round(wf["train"] * 100, 2),
        "wf_test": round(wf["test"] * 100, 2),
        "wf_drop": round(wf["drop"] * 100, 2),
    }


# ============================================================
# Step 7: 消融实验
# ============================================================

def run_ablation(data: list[GridDay]) -> list[dict]:
    """系统性消融实验."""
    print("\n" + "=" * 100)
    print("E13 Step 7: 公式V2消融实验")
    print("=" * 100)

    # 当前V2公式基线
    v2_union = {QI["q0.4"], QI["q0.6"], QI["q0.7"], QI["q0.8"]}
    v2_excl = [(QI["q0.2"], QI["q0.5"]), (QI["q0.4"], QI["q0.5"])]
    v2_ge3 = True

    results = []

    # --- 基线 ---
    print("\n  [Baseline] V2完整公式...")
    r = evaluate_formula(data, v2_union, v2_excl, v2_ge3, "V2_baseline")
    results.append(r)
    print(f"    {r['label']}: {r['hit_rate']:.1f}% p={r['p_value']:.4f} pool={r['avg_pool']:.0f} "
          f"CV={r['cv_mean']:.1f}±{r['cv_std']:.1f}% WF_test={r['wf_test']:.1f}%")

    # --- 减法项消融 ---
    print("\n  [消融] 移除减法项:")
    ablations = [
        ("V2_no_q02q05", v2_union, [(QI["q0.4"], QI["q0.5"])], v2_ge3),
        ("V2_no_q04q05", v2_union, [(QI["q0.2"], QI["q0.5"])], v2_ge3),
        ("V2_no_ge3", v2_union, v2_excl, False),
        ("V2_no_excl_all", v2_union, [], v2_ge3),
        ("V2_no_excl_no_ge3", v2_union, [], False),
    ]
    for label, union, excl, ge3 in ablations:
        r = evaluate_formula(data, union, excl, ge3, label)
        results.append(r)
        delta = r["hit_rate"] - results[0]["hit_rate"]
        print(f"    {label:>25}: {r['hit_rate']:.1f}%({delta:+.1f}) p={r['p_value']:.4f} "
              f"pool={r['avg_pool']:.0f} CV_min={r['cv_min']:.1f}% WF_test={r['wf_test']:.1f}%")

    # --- 并集项消融 ---
    print("\n  [消融] 移除并集项:")
    for qi_name in ["q0.4", "q0.6", "q0.7", "q0.8"]:
        reduced = v2_union - {QI[qi_name]}
        label = f"V2_no_{qi_name}"
        r = evaluate_formula(data, reduced, v2_excl, v2_ge3, label)
        results.append(r)
        delta = r["hit_rate"] - results[0]["hit_rate"]
        print(f"    {label:>25}: {r['hit_rate']:.1f}%({delta:+.1f}) p={r['p_value']:.4f} "
              f"pool={r['avg_pool']:.0f} CV_min={r['cv_min']:.1f}% WF_test={r['wf_test']:.1f}%")

    # --- 新增并集项 ---
    print("\n  [扩展] 添加新分位:")
    for qi_name in ["q0.1", "q0.2", "q0.3", "q0.5", "q0.9"]:
        expanded = v2_union | {QI[qi_name]}
        label = f"V2_add_{qi_name}"
        r = evaluate_formula(data, expanded, v2_excl, v2_ge3, label)
        results.append(r)
        delta = r["hit_rate"] - results[0]["hit_rate"]
        print(f"    {label:>25}: {r['hit_rate']:.1f}%({delta:+.1f}) p={r['p_value']:.4f} "
              f"pool={r['avg_pool']:.0f} CV_min={r['cv_min']:.1f}% WF_test={r['wf_test']:.1f}%")

    # --- 新增减法项 ---
    print("\n  [扩展] 添加新减法项:")
    extra_excl_candidates = [
        (QI["q0.3"], QI["q0.9"]),
        (QI["q0.1"], QI["q0.2"]),
        (QI["q0.1"], QI["q0.9"]),
        (QI["q0.3"], QI["q0.5"]),
    ]
    for qi_a, qi_b in extra_excl_candidates:
        excl = v2_excl + [(qi_a, qi_b)]
        label = f"V2_excl_+q{QUANTILES[qi_a]}∩q{QUANTILES[qi_b]}"
        r = evaluate_formula(data, v2_union, excl, v2_ge3, label)
        results.append(r)
        delta = r["hit_rate"] - results[0]["hit_rate"]
        print(f"    {label:>35}: {r['hit_rate']:.1f}%({delta:+.1f}) p={r['p_value']:.4f} "
              f"pool={r['avg_pool']:.0f} CV_min={r['cv_min']:.1f}% WF_test={r['wf_test']:.1f}%")

    return results


# ============================================================
# Step 8: 分位并集穷举搜索
# ============================================================

def run_union_search(data: list[GridDay]) -> list[dict]:
    """穷举所有2/3/4分位并集."""
    print("\n" + "=" * 100)
    print("E13 Step 8: 分位并集穷举搜索")
    print("=" * 100)

    # 使用V2的减法项和ge3 (由Step 7确认)
    v2_excl = [(QI["q0.2"], QI["q0.5"]), (QI["q0.4"], QI["q0.5"])]

    all_results = []

    for k in [2, 3, 4]:
        combos = list(combinations(range(9), k))
        n_combos = len(combos)
        bonf = bonferroni_threshold(n_combos)
        print(f"\n  [{k}分位并集] C(9,{k})={n_combos}, Bonferroni p<{bonf:.6f}")

        combo_results = []
        for union_qis in combos:
            union_set = set(union_qis)
            q_labels = "+".join(f"q{QUANTILES[qi]}" for qi in union_qis)

            # 快速全样本评估 (不做CV/WF, 太慢)
            pool_per_day, actual_per_day = apply_formula(data, union_set, v2_excl, True)
            stats = compute_pool_stats(pool_per_day, actual_per_day)

            combo_results.append({
                "k": k,
                "union_qis": sorted(union_set),
                "label": q_labels,
                "hit_rate": round(stats["hit_rate"] * 100, 3),
                "p_value": round(stats["p_value"], 6),
                "avg_pool": round(stats["avg_pool"], 1),
                "avg_hits": round(stats["avg_hits"], 1),
                "high_hit_days": stats.get("high_hit_days", {}),
            })

        # 排序并打印top-10
        combo_results.sort(key=lambda x: -x["hit_rate"])
        print(f"\n    Top-10 {k}-分位并集 (有V2减法项+ge3):")
        print(f"    {'Rank':>4} {'组合':>30} {'命中率':>7} {'p值':>9} {'池子':>6} {'≥9天':>5} {'≥10天':>5}")
        for i, r in enumerate(combo_results[:10]):
            hh = r.get("high_hit_days", {})
            ge9 = hh.get(9, 0)
            ge10 = hh.get(10, 0)
            print(f"    {i+1:>4} {r['label']:>30} {r['hit_rate']:>6.1f}% {r['p_value']:>9.6f} "
                  f"{r['avg_pool']:>5.0f} {ge9:>5} {ge10:>5}")

        # 标记当前V2
        if k == 4:
            v2_qis = {QI["q0.4"], QI["q0.6"], QI["q0.7"], QI["q0.8"]}
            v2_result = next((r for r in combo_results if set(r["union_qis"]) == v2_qis), None)
            if v2_result:
                v2_rank = combo_results.index(v2_result) + 1
                print(f"\n    当前V2 ({v2_result['label']}) 在4分位并集中排名: #{v2_rank}/{n_combos}")

        all_results.extend(combo_results)

    # === 对top候选做CV/WF验证 ===
    print("\n  [验证] Top候选3-fold CV + Walk-Forward:")
    # 取每个k的top-3做完整验证
    verified = []
    for k in [2, 3, 4]:
        top3 = sorted(
            [r for r in all_results if r["k"] == k],
            key=lambda x: -x["hit_rate"],
        )[:3]
        for r in top3:
            full_r = evaluate_formula(
                data,
                set(r["union_qis"]),
                v2_excl,
                True,
                f"{k}q_{r['label']}",
            )
            verified.append(full_r)
            print(f"    {full_r['label']:>30}: {full_r['hit_rate']:.1f}% p={full_r['p_value']:.4f} "
                  f"CV={full_r['cv_mean']:.1f}±{full_r['cv_std']:.1f}% WF_test={full_r['wf_test']:.1f}%")

    return all_results, verified


def save_results(ablation: list[dict], union_results: list[dict], verified: list[dict]) -> None:
    """保存结果."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / "formula_ablation.json"
    with open(out, "w") as f:
        json.dump({
            "ablation": ablation,
            "union_search": union_results,
            "verified_top": verified,
        }, f, indent=2, ensure_ascii=False)
    print(f"\n  结果已保存: {out}")


def main() -> None:
    print("=" * 100)
    print("E13 Steps 7+8: 公式V2消融 + 分位并集穷举搜索")
    print("=" * 100)

    print("\n[Loading] 加载回测数据...")
    data = load_all_grid_data()
    print(f"  {len(data)}天, {data[0].date} ~ {data[-1].date}")

    # Step 7: 消融
    ablation = run_ablation(data)

    # Step 8: 穷举
    union_results, verified = run_union_search(data)

    save_results(ablation, union_results, verified)

    # 总结
    print(f"\n{'='*100}")
    print("总结:")
    best_ablation = max(ablation, key=lambda x: x["wf_test"])
    print(f"  消融最佳: {best_ablation['label']} WF_test={best_ablation['wf_test']:.1f}%")
    if verified:
        best_verified = max(verified, key=lambda x: x["wf_test"])
        print(f"  并集搜索最佳(已验证): {best_verified['label']} WF_test={best_verified['wf_test']:.1f}%")
    baseline = next(r for r in ablation if r["label"] == "V2_baseline")
    print(f"  V2基线: WF_test={baseline['wf_test']:.1f}%")
    print(f"{'='*100}")


if __name__ == "__main__":
    main()
