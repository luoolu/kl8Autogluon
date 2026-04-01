#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E13 Step 2: 180格子穷举分析 (守株待兔 Deep Dive)

核心问题:
  1. 当前18固定格子是否walk-forward最优18?
  2. 哪些格子被遗漏? 哪些应该替换?
  3. Bonferroni校正后有多少格子真正显著?

方法:
  - 209天全样本命中率 + binomial p值
  - 3-fold 时间CV (mean/std/min)
  - Walk-Forward (60/40) 命中率
  - 与当前18格子对比
"""

import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from experiments.e13_shared import (
    load_all_grid_data,
    cell_hit_series,
    cell_hit_rate,
    temporal_cv_3fold,
    walk_forward_validate,
    binomial_p_value,
    bonferroni_threshold,
    BASELINE,
    GridDay,
)
from Tools.we_grid_picker import QUANTILES, WE_FIXED_10_CELLS

RESULTS_DIR = Path(__file__).parent / "e13_results"


def profile_all_cells(data: list[GridDay]) -> list[dict]:
    """对180个格子进行全面分析."""
    n_days = len(data)
    bonf = bonferroni_threshold(180)
    print(f"\n  Bonferroni校正阈值: p < {bonf:.6f} (0.05/180)")

    profiles = []
    for qi in range(9):
        for ci in range(20):
            series = cell_hit_series(data, qi, ci)
            hits = int(series.sum())
            rate = float(series.mean())
            p_val = binomial_p_value(hits, n_days)

            # 3-fold CV
            def _metric(subset: list[GridDay]) -> float:
                return cell_hit_rate(subset, qi, ci)

            cv = temporal_cv_3fold(data, _metric)
            wf = walk_forward_validate(data, _metric)

            is_current = (qi, ci) in WE_FIXED_10_CELLS
            profiles.append({
                "qi": qi,
                "ci": ci,
                "q_label": f"q{QUANTILES[qi]}",
                "pos_label": f"#{ci + 1}",
                "cell_label": f"q{QUANTILES[qi]}×#{ci + 1}",
                "full_rate": round(rate * 100, 2),
                "full_hits": hits,
                "full_p": round(p_val, 6),
                "significant_bonf": p_val < bonf,
                "cv_mean": round(cv["mean"] * 100, 2),
                "cv_std": round(cv["std"] * 100, 2),
                "cv_min": round(cv["min"] * 100, 2),
                "cv_folds": [round(f * 100, 2) for f in cv["folds"]],
                "wf_train": round(wf["train"] * 100, 2),
                "wf_test": round(wf["test"] * 100, 2),
                "wf_drop": round(wf["drop"] * 100, 2),
                "is_current_fixed": is_current,
            })

    return profiles


def analyze_rankings(profiles: list[dict]) -> None:
    """分析排名，对比当前18格子 vs 最优18."""
    print("\n" + "=" * 100)
    print("E13 Step 2: 180格子穷举分析")
    print("=" * 100)

    n_days = profiles[0]["full_hits"] / (profiles[0]["full_rate"] / 100) if profiles[0]["full_rate"] > 0 else 0

    # === 1. 按WF-test排序 (最重要) ===
    by_wf = sorted(profiles, key=lambda x: -x["wf_test"])
    print(f"\n  [1] Top-30 by Walk-Forward Test Hit Rate (后40%, 约{by_wf[0].get('wf_test', 0):.1f}天):")
    print(f"  {'Rank':>4} {'Cell':>12} {'Full%':>7} {'p':>9} {'Bonf':>5} {'CV_mean':>7} {'CV_min':>7} {'WF_train':>9} {'WF_test':>8} {'Drop':>6} {'固定?':>5}")
    print("  " + "-" * 95)
    for i, p in enumerate(by_wf[:30]):
        marker = "✓" if p["is_current_fixed"] else " "
        bonf_mark = "***" if p["significant_bonf"] else ""
        print(f"  {i+1:>4} {p['cell_label']:>12} {p['full_rate']:>6.1f}% {p['full_p']:>9.6f}{bonf_mark:>3} "
              f"{p['cv_mean']:>6.1f}% {p['cv_min']:>6.1f}% {p['wf_train']:>8.1f}% {p['wf_test']:>7.1f}% "
              f"{p['wf_drop']:>+5.1f}% {marker:>5}")

    # === 2. 当前18格子在WF排名 ===
    print("\n  [2] 当前18固定格子的WF-test排名:")
    current_cells = [p for p in by_wf if p["is_current_fixed"]]
    current_ranks = [by_wf.index(p) + 1 for p in current_cells]
    for p in sorted(current_cells, key=lambda x: -x["wf_test"]):
        rank = by_wf.index(p) + 1
        print(f"    #{rank:>3}: {p['cell_label']:>12} WF_test={p['wf_test']:.1f}% WF_drop={p['wf_drop']:+.1f}%")
    print(f"\n    当前18格子WF-test中位排名: {int(np.median(current_ranks))}/180")
    print(f"    当前18格子在top-18中: {sum(1 for r in current_ranks if r <= 18)}/18")

    # === 3. 最优18 (by WF-test) vs 当前18 ===
    optimal_18 = set((p["qi"], p["ci"]) for p in by_wf[:18])
    current_18 = set(WE_FIXED_10_CELLS)
    overlap = optimal_18 & current_18
    only_optimal = optimal_18 - current_18
    only_current = current_18 - optimal_18
    print(f"\n  [3] 最优18 vs 当前18:")
    print(f"    重叠: {len(overlap)}个")
    print(f"    仅在最优18: {len(only_optimal)}个 (应考虑加入)")
    for qi, ci in sorted(only_optimal):
        p = next(x for x in profiles if x["qi"] == qi and x["ci"] == ci)
        rank = by_wf.index(p) + 1
        print(f"      #{rank:>2}: {p['cell_label']:>12} WF_test={p['wf_test']:.1f}%")
    print(f"    仅在当前18: {len(only_current)}个 (应考虑移除)")
    for qi, ci in sorted(only_current):
        p = next(x for x in profiles if x["qi"] == qi and x["ci"] == ci)
        rank = by_wf.index(p) + 1
        print(f"      #{rank:>2}: {p['cell_label']:>12} WF_test={p['wf_test']:.1f}%")

    # === 4. Bonferroni显著格子 ===
    bonf_sig = [p for p in profiles if p["significant_bonf"]]
    print(f"\n  [4] Bonferroni显著格子 (p < {bonferroni_threshold(180):.6f}): {len(bonf_sig)}个")
    for p in sorted(bonf_sig, key=lambda x: x["full_p"]):
        marker = "✓固定" if p["is_current_fixed"] else "  新"
        print(f"    {p['cell_label']:>12} rate={p['full_rate']:.1f}% p={p['full_p']:.6f} WF_test={p['wf_test']:.1f}% {marker}")

    # === 5. 分位行平均 ===
    print(f"\n  [5] 分位行平均WF-test命中率:")
    for qi in range(9):
        row_cells = [p for p in profiles if p["qi"] == qi]
        avg_wf = np.mean([p["wf_test"] for p in row_cells])
        avg_full = np.mean([p["full_rate"] for p in row_cells])
        best = max(row_cells, key=lambda x: x["wf_test"])
        print(f"    q{QUANTILES[qi]}: avg_full={avg_full:.1f}% avg_wf_test={avg_wf:.1f}% "
              f"best=#{best['ci']+1}({best['wf_test']:.1f}%)")

    # === 6. 位置列平均 ===
    print(f"\n  [6] 位置列平均WF-test命中率 (top-5):")
    col_avgs = []
    for ci in range(20):
        col_cells = [p for p in profiles if p["ci"] == ci]
        avg_wf = np.mean([p["wf_test"] for p in col_cells])
        col_avgs.append((ci, avg_wf))
    for ci, avg in sorted(col_avgs, key=lambda x: -x[1])[:5]:
        print(f"    #{ci+1:>2}: avg_wf_test={avg:.1f}%")

    # === 7. 过拟合警告 ===
    overfit = [p for p in profiles if p["full_rate"] >= 28.0 and p["wf_test"] < 25.0]
    if overfit:
        print(f"\n  [7] ⚠ 过拟合警告 ({len(overfit)}个格子: 全样本≥28%但WF-test<25%):")
        for p in sorted(overfit, key=lambda x: -x["full_rate"]):
            print(f"    {p['cell_label']:>12} full={p['full_rate']:.1f}% wf_test={p['wf_test']:.1f}% DROP={p['wf_drop']:+.1f}%")

    # === 8. 180格子热力图 (WF-test) ===
    print(f"\n  [8] WF-Test命中率热力图 (9×20):")
    print(f"  {'':>6}", end='')
    for ci in range(20):
        print(f"  #{ci+1:>2}", end='')
    print()
    print("  " + "-" * 106)

    wf_matrix = np.zeros((9, 20))
    for p in profiles:
        wf_matrix[p["qi"], p["ci"]] = p["wf_test"]

    for qi in range(9):
        print(f"  q{QUANTILES[qi]:>3} |", end='')
        for ci in range(20):
            r = wf_matrix[qi, ci]
            marker = '*' if r >= 30 else '.' if r >= 27 else ' '
            fixed = '▪' if (qi, ci) in set(WE_FIXED_10_CELLS) else ' '
            print(f"{r:>4.0f}{marker}{fixed}", end='')
        row_avg = wf_matrix[qi, :].mean()
        print(f"  | {row_avg:.1f}%")
    print("  " + "-" * 106)

    return by_wf, optimal_18


def save_results(profiles: list[dict]) -> None:
    """保存结果到JSON."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / "cell_profiles.json"
    with open(out, "w") as f:
        json.dump(profiles, f, indent=2, ensure_ascii=False)
    print(f"\n  结果已保存: {out}")


def main() -> None:
    print("=" * 100)
    print("E13 Step 2: 180格子穷举分析 — 守株待兔 Deep Dive")
    print("=" * 100)

    print("\n[Loading] 加载回测数据...")
    data = load_all_grid_data()
    print(f"  {len(data)}天, {data[0].date} ~ {data[-1].date}")

    print("\n[Profiling] 分析180个格子...")
    profiles = profile_all_cells(data)

    by_wf, optimal_18 = analyze_rankings(profiles)
    save_results(profiles)

    # 简短总结
    bonf_count = sum(1 for p in profiles if p["significant_bonf"])
    current_in_top18 = sum(1 for i, p in enumerate(by_wf[:18]) if p["is_current_fixed"])
    print(f"\n{'='*100}")
    print(f"总结:")
    print(f"  Bonferroni显著格子: {bonf_count}/180")
    print(f"  当前18固定格子在WF top-18中: {current_in_top18}/18")
    print(f"  建议替换: {18 - current_in_top18}个格子")
    print(f"{'='*100}")


if __name__ == "__main__":
    main()
