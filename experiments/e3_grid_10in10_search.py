#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
WE格子10中10穷举搜索 — 守株待兔策略优化

目标: 从WE的9分位×20位置=180个格子中，找到10个不同号码的格子组合，
     使得在201天历史上全部命中(10中10)的天数最多。

方法:
  1. 计算每个格子的逐日命中记录 (180×201矩阵)
  2. 单格子命中率排名
  3. 格子对联合命中率 (相关性分析)
  4. 贪心搜索: 逐步添加格子, 最大化联合命中天数
  5. 估计10中10的等待周期
  6. 与现有方案对比
"""

import sys
from pathlib import Path
from collections import Counter, defaultdict
from itertools import combinations

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from Tools.accuracy_first_engine import (
    load_data, load_predictions_raw, get_actual, PRED_DIR,
)
from kl8Forecasting.backtest_window import resolve_backtest_dates


def build_hit_matrix(
    df: pd.DataFrame,
    target_cols: list[str],
    dates: list[str],
) -> tuple[np.ndarray, list[str], list[tuple[str, int]], list[str]]:
    """构建WE格子命中矩阵。

    Returns:
        hit_matrix: (n_cells, n_days) 布尔矩阵
        cell_labels: 每个cell的标签 (q, pos)
        cell_numbers: 每天每个cell对应的号码
        valid_dates: 有效日期列表
    """
    quantiles = ['0.1', '0.2', '0.3', '0.4', '0.5', '0.6', '0.7', '0.8', '0.9']
    positions = list(range(1, 21))  # number_1 to number_20

    cell_labels = [(q, p) for q in quantiles for p in positions]
    n_cells = len(cell_labels)

    daily_hits = []      # (n_days, n_cells) 命中记录
    daily_numbers = []   # (n_days, n_cells) 每个cell的号码
    valid_dates = []

    for date_str in dates:
        actual = get_actual(df, target_cols, date_str)
        if actual is None:
            continue
        pred_raw = load_predictions_raw(date_str)
        if pred_raw is None or 'WeightedEnsemble' not in pred_raw:
            continue

        we_data = pred_raw['WeightedEnsemble']
        day_hits = []
        day_nums = []

        for q, pos in cell_labels:
            if q not in we_data:
                day_hits.append(False)
                day_nums.append(0)
                continue
            positions_list = we_data[q].get('positions', [])
            if pos - 1 < len(positions_list) and positions_list[pos - 1] is not None:
                num = positions_list[pos - 1]
                day_hits.append(num in actual)
                day_nums.append(num)
            else:
                day_hits.append(False)
                day_nums.append(0)

        daily_hits.append(day_hits)
        daily_numbers.append(day_nums)
        valid_dates.append(date_str)

    hit_matrix = np.array(daily_hits, dtype=bool).T  # (n_cells, n_days)
    num_matrix = np.array(daily_numbers).T            # (n_cells, n_days)

    return hit_matrix, cell_labels, num_matrix, valid_dates


def analyze_single_cells(
    hit_matrix: np.ndarray,
    cell_labels: list,
    num_matrix: np.ndarray,
) -> None:
    """单格子命中率分析。"""
    print("\n" + "=" * 70)
    print("Part 1: 单格子命中率排名 (WE 9分位×20位置 = 180格子)")
    print("=" * 70)

    n_cells, n_days = hit_matrix.shape
    rates = hit_matrix.sum(axis=1) / n_days

    # 按命中率排序
    sorted_indices = np.argsort(-rates)

    print(f"\n  总天数: {n_days}, 基线: 25.0%")
    print(f"\n  Top-30 格子:")
    print(f"  {'Rank':>4} {'Cell':>12} {'Rate':>7} {'Hits':>5} {'AvgNum':>7}")
    print("  " + "-" * 45)

    for rank, idx in enumerate(sorted_indices[:30]):
        q, pos = cell_labels[idx]
        rate = rates[idx]
        hits = hit_matrix[idx].sum()
        avg_num = num_matrix[idx][num_matrix[idx] > 0].mean() if (num_matrix[idx] > 0).any() else 0
        print(f"  {rank+1:>4} q{q}×P{pos:>2}   {rate:>6.1%} {hits:>5} {avg_num:>7.1f}")

    print(f"\n  Bottom-10 格子:")
    for rank, idx in enumerate(sorted_indices[-10:]):
        q, pos = cell_labels[idx]
        rate = rates[idx]
        print(f"  {n_cells-9+rank:>4} q{q}×P{pos:>2}   {rate:>6.1%}")

    print(f"\n  统计: mean={rates.mean():.1%}, std={rates.std():.1%}, "
          f"max={rates.max():.1%}, min={rates.min():.1%}")


def greedy_search_allhit(
    hit_matrix: np.ndarray,
    num_matrix: np.ndarray,
    cell_labels: list,
    max_cells: int = 10,
    require_unique_numbers: bool = True,
) -> list[tuple]:
    """贪心搜索: 逐步添加格子, 最大化联合命中天数。

    如果require_unique_numbers=True, 每天选中的格子必须产生不同号码。
    """
    n_cells, n_days = hit_matrix.shape
    selected = []
    # 当前联合命中: 所有已选格子同时命中的天
    joint_hits = np.ones(n_days, dtype=bool)  # 初始全True

    for step in range(max_cells):
        best_idx = -1
        best_count = -1

        for idx in range(n_cells):
            if idx in [s[0] for s in selected]:
                continue  # 已选

            # 联合命中: 已选+当前格子全部命中
            new_joint = joint_hits & hit_matrix[idx]

            if require_unique_numbers:
                # 还需要检查号码不重复
                valid_days = 0
                for d in range(n_days):
                    if not new_joint[d]:
                        continue
                    # 检查当前格子号码与已选格子号码不重复
                    curr_num = num_matrix[idx, d]
                    existing_nums = set(num_matrix[s[0], d] for s in selected)
                    if curr_num not in existing_nums and curr_num > 0:
                        valid_days += 1
                if valid_days > best_count:
                    best_count = valid_days
                    best_idx = idx
            else:
                count = new_joint.sum()
                if count > best_count:
                    best_count = count
                    best_idx = idx

        if best_idx < 0 or best_count == 0:
            break

        joint_hits = joint_hits & hit_matrix[best_idx]
        q, pos = cell_labels[best_idx]
        rate = hit_matrix[best_idx].sum() / n_days
        selected.append((best_idx, q, pos, rate, best_count))
        print(f"    Step {step+1}: + q{q}×P{pos:>2} (单格{rate:.1%}) → "
              f"联合{best_count}天/{n_days} ({best_count/n_days:.2%})")

    return selected


def exhaustive_search_small(
    hit_matrix: np.ndarray,
    num_matrix: np.ndarray,
    cell_labels: list,
    n_select: int,
    top_k_cells: int = 30,
) -> list[tuple]:
    """小规模穷举: 从top_k_cells个最佳格子中穷举C(k, n)组合。"""
    n_cells, n_days = hit_matrix.shape
    rates = hit_matrix.sum(axis=1) / n_days
    sorted_indices = np.argsort(-rates)[:top_k_cells]

    best_combo = None
    best_count = 0

    total_combos = 1
    for i in range(n_select):
        total_combos = total_combos * (top_k_cells - i) // (i + 1)

    checked = 0
    for combo in combinations(range(len(sorted_indices)), n_select):
        checked += 1
        if checked % 100000 == 0:
            print(f"    ...checked {checked}/{total_combos} combos", flush=True)

        indices = [sorted_indices[c] for c in combo]

        # 联合命中
        joint = np.ones(n_days, dtype=bool)
        for idx in indices:
            joint &= hit_matrix[idx]

        count = joint.sum()
        if count > best_count:
            # 验证号码唯一性
            all_unique = True
            for d in range(n_days):
                if not joint[d]:
                    continue
                nums = [num_matrix[idx, d] for idx in indices]
                if len(set(nums)) < len(nums) or 0 in nums:
                    all_unique = False
                    break
            if not all_unique:
                continue
            best_count = count
            best_combo = indices

    return best_combo, best_count


def run_analysis() -> None:
    print("=" * 70)
    print("WE格子10中10穷举搜索 — 守株待兔策略优化")
    print("=" * 70)

    df, target_cols = load_data()
    test_dates = resolve_backtest_dates(df[['date']], periods=201)
    print(f"\n回测窗口: {test_dates[0]} ~ {test_dates[-1]} ({len(test_dates)}天)")
    print("构建命中矩阵...", flush=True)

    hit_matrix, cell_labels, num_matrix, valid_dates = build_hit_matrix(
        df, target_cols, test_dates
    )
    n_cells, n_days = hit_matrix.shape
    print(f"格子数: {n_cells}, 有效天数: {n_days}")

    # Part 1: 单格子分析
    analyze_single_cells(hit_matrix, cell_labels, num_matrix)

    # Part 2: 贪心搜索N中N (N=3,4,5,6,7,8,9,10)
    print("\n" + "=" * 70)
    print("Part 2: 贪心搜索 — N中N全中 (不同号码)")
    print("=" * 70)

    for n in [3, 4, 5, 6, 7, 8, 9, 10]:
        print(f"\n  ── {n}中{n} 贪心搜索 ──")
        selected = greedy_search_allhit(
            hit_matrix, num_matrix, cell_labels, max_cells=n,
        )
        if selected:
            final_count = selected[-1][4]
            freq = n_days / final_count if final_count > 0 else float('inf')
            print(f"  结果: {final_count}/{n_days} ({final_count/n_days:.2%}), "
                  f"等待周期: 每{freq:.0f}天")
            cells_str = ', '.join(f'q{s[1]}×P{s[2]}' for s in selected)
            print(f"  格子: {cells_str}")
        else:
            print(f"  结果: 0/{n_days} — 不存在")

    # Part 3: 小规模穷举 (N=3,4,5 从Top-20格子中)
    print("\n" + "=" * 70)
    print("Part 3: 穷举搜索 — 从Top-20格子中找最优N中N")
    print("=" * 70)

    for n in [3, 4, 5]:
        print(f"\n  ── {n}中{n} 穷举 (Top-20格子, C(20,{n})) ──")
        best_combo, best_count = exhaustive_search_small(
            hit_matrix, num_matrix, cell_labels,
            n_select=n, top_k_cells=20,
        )
        if best_combo is not None and best_count > 0:
            freq = n_days / best_count if best_count > 0 else float('inf')
            cells_str = ', '.join(f'q{cell_labels[i][0]}×P{cell_labels[i][1]}' for i in best_combo)
            print(f"  最优: {best_count}/{n_days} ({best_count/n_days:.2%}), "
                  f"等待周期: 每{freq:.1f}天")
            print(f"  格子: {cells_str}")
        else:
            print(f"  最优: 0/{n_days} — 不存在")

    # Part 4: 信息论分析
    print("\n" + "=" * 70)
    print("Part 4: 信息论极限分析")
    print("=" * 70)

    rates = hit_matrix.sum(axis=1) / n_days
    max_rate = rates.max()
    mean_top10 = np.sort(rates)[-10:].mean()

    print(f"\n  最佳单格子命中率: {max_rate:.1%}")
    print(f"  Top-10格子平均命中率: {mean_top10:.1%}")
    print(f"\n  若格子独立, N中N全中概率估算:")
    for n in [3, 5, 7, 10]:
        # 假设用top-N格子的平均命中率
        top_n_mean = np.sort(rates)[-n:].mean()
        p_indep = top_n_mean ** n
        wait = 1 / p_indep if p_indep > 0 else float('inf')
        print(f"    {n}中{n} (avg rate={top_n_mean:.1%}): "
              f"理论P={p_indep:.6f}, 等待{wait:.0f}天")

    print(f"\n  但格子不独立! 相关性使实际全中率 >> 独立假设.")
    print(f"  贪心搜索给出的实际结果是考虑了相关性后的真实值.")

    # 总结
    print("\n" + "=" * 70)
    print("总结")
    print("=" * 70)
    print(f"\n  基线随机10中10: (20/80)^10 ≈ {(20/80)**10:.2e} = 每{1/(20/80)**10:.0f}天")


if __name__ == "__main__":
    run_analysis()
