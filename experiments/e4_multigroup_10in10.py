#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
多组10中10搜索 — 跨模型并行策略

核心思路: 八组选3的成功(47.3%)来自多组并行。
同样策略应用到10中10:
  - 不是1组10个格子，而是5/10/15/20组
  - 每组10个格子(不同号码)
  - 每天只要任意1组全中就算成功
  - 组间可以来自不同模型(增加独立性)

搜索空间: 9模型 × 10分位 × 20位置 = 1800个格子
"""

import sys
from pathlib import Path
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from Tools.accuracy_first_engine import (
    load_data, load_predictions_raw, get_actual, PRED_DIR,
)
from kl8Forecasting.backtest_window import resolve_backtest_dates


def build_full_hit_matrix(
    df: pd.DataFrame,
    target_cols: list[str],
    dates: list[str],
) -> tuple[np.ndarray, list[tuple], np.ndarray, list[str]]:
    """构建全模型命中矩阵 (9模型×10分位×20位置 = 1800格子)。"""
    quantiles = ['0.1', '0.2', '0.3', '0.4', '0.5', '0.6', '0.7', '0.8', '0.9']
    positions = list(range(1, 21))

    # 先确定模型列表
    sample_pred = None
    for d in dates:
        sample_pred = load_predictions_raw(d)
        if sample_pred:
            break
    if not sample_pred:
        return None, None, None, None

    models = sorted(sample_pred.keys())
    cell_labels = [(m, q, p) for m in models for q in quantiles for p in positions]
    n_cells = len(cell_labels)

    daily_hits = []
    daily_numbers = []
    valid_dates = []

    for date_str in dates:
        actual = get_actual(df, target_cols, date_str)
        if actual is None:
            continue
        pred_raw = load_predictions_raw(date_str)
        if pred_raw is None:
            continue

        day_hits = []
        day_nums = []

        for model, q, pos in cell_labels:
            if model not in pred_raw or q not in pred_raw[model]:
                day_hits.append(False)
                day_nums.append(0)
                continue
            positions_list = pred_raw[model][q].get('positions', [])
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

    hit_matrix = np.array(daily_hits, dtype=bool).T
    num_matrix = np.array(daily_numbers).T

    return hit_matrix, cell_labels, num_matrix, valid_dates


def greedy_find_group(
    hit_matrix: np.ndarray,
    num_matrix: np.ndarray,
    cell_labels: list,
    n_select: int = 10,
    excluded_cells: set = None,
    target_days: np.ndarray = None,
) -> tuple[list, int]:
    """贪心找一组N个格子，最大化在target_days中的全中天数。"""
    n_cells, n_days = hit_matrix.shape
    if excluded_cells is None:
        excluded_cells = set()
    if target_days is None:
        target_days = np.ones(n_days, dtype=bool)

    selected = []
    joint_hits = target_days.copy()

    for step in range(n_select):
        best_idx = -1
        best_count = -1

        for idx in range(n_cells):
            if idx in excluded_cells or idx in set(s[0] for s in selected):
                continue

            new_joint = joint_hits & hit_matrix[idx]
            # 快速检查: 号码唯一性
            valid_days = 0
            existing_indices = [s[0] for s in selected]
            for d in np.where(new_joint)[0]:
                curr_num = num_matrix[idx, d]
                if curr_num == 0:
                    continue
                existing_nums = set(num_matrix[si, d] for si in existing_indices)
                if curr_num not in existing_nums:
                    valid_days += 1

            if valid_days > best_count:
                best_count = valid_days
                best_idx = idx

        if best_idx < 0 or best_count == 0:
            break

        joint_hits_new = np.zeros(n_days, dtype=bool)
        existing_indices = [s[0] for s in selected]
        for d in range(n_days):
            if not (joint_hits[d] and hit_matrix[best_idx, d]):
                continue
            curr_num = num_matrix[best_idx, d]
            if curr_num == 0:
                continue
            existing_nums = set(num_matrix[si, d] for si in existing_indices)
            if curr_num not in existing_nums:
                joint_hits_new[d] = True
        joint_hits = joint_hits_new

        m, q, pos = cell_labels[best_idx]
        selected.append((best_idx, m, q, pos, best_count))

    final_count = joint_hits.sum()
    return selected, final_count, joint_hits


def find_multiple_groups(
    hit_matrix: np.ndarray,
    num_matrix: np.ndarray,
    cell_labels: list,
    n_select: int = 10,
    n_groups: int = 10,
) -> tuple[list, int]:
    """找多个组，每组N个格子，最大化union全中天数。"""
    n_cells, n_days = hit_matrix.shape
    groups = []
    union_hits = np.zeros(n_days, dtype=bool)
    excluded = set()  # 已用过的cell不再用(可选)

    for g in range(n_groups):
        # 优先找能覆盖尚未覆盖天数的组
        # 但不排除已覆盖天(因为组间独立)
        group, count, group_hits = greedy_find_group(
            hit_matrix, num_matrix, cell_labels,
            n_select=n_select,
            excluded_cells=set(),  # 允许cell重用跨组
        )

        if count == 0:
            break

        union_hits |= group_hits
        cells_str = ', '.join(f'{s[1][:6]}:q{s[2]}×P{s[3]}' for s in group[:3])
        print(f"    组{g+1}: {count}天全中 | union={union_hits.sum()}天 | {cells_str}...")
        groups.append((group, count, group_hits))

    return groups, union_hits.sum()


def find_diverse_groups(
    hit_matrix: np.ndarray,
    num_matrix: np.ndarray,
    cell_labels: list,
    n_select: int = 10,
    n_groups: int = 20,
) -> tuple[list, int]:
    """找多个多样化的组：每组尽量来自不同模型，且优先覆盖新天。"""
    n_cells, n_days = hit_matrix.shape

    # 按模型分桶
    model_cells = defaultdict(list)
    for idx, (m, q, p) in enumerate(cell_labels):
        model_cells[m].append(idx)

    models = sorted(model_cells.keys())
    groups = []
    union_hits = np.zeros(n_days, dtype=bool)

    for g in range(n_groups):
        # 目标天: 尚未被覆盖的天优先
        uncovered = ~union_hits
        if uncovered.sum() == 0:
            # 全覆盖了
            break

        # 尝试找一个组: 优先覆盖未覆盖天
        target = np.ones(n_days, dtype=bool)
        group, count, group_hits = greedy_find_group(
            hit_matrix, num_matrix, cell_labels,
            n_select=n_select,
            target_days=target,
        )

        if count == 0:
            break

        union_hits |= group_hits
        new_covered = (group_hits & ~(union_hits ^ group_hits)).sum()  # 新增覆盖
        cells_models = set(s[1] for s in group)
        print(f"    组{g+1}: {count}天 | union={union_hits.sum()}天 "
              f"| 模型数={len(cells_models)} | {sorted(cells_models)[:3]}")
        groups.append((group, count, group_hits))

    return groups, union_hits.sum()


def run_analysis() -> None:
    print("=" * 70)
    print("多组10中10搜索 — 跨模型并行策略")
    print("=" * 70)

    df, target_cols = load_data()
    test_dates = resolve_backtest_dates(df[['date']], periods=201)
    print(f"\n回测窗口: {test_dates[0]} ~ {test_dates[-1]} ({len(test_dates)}天)")
    print("构建全模型命中矩阵 (1800格子)...", flush=True)

    hit_matrix, cell_labels, num_matrix, valid_dates = build_full_hit_matrix(
        df, target_cols, test_dates
    )
    n_cells, n_days = hit_matrix.shape
    print(f"格子数: {n_cells}, 有效天数: {n_days}")

    # 全模型单格子统计
    rates = hit_matrix.sum(axis=1) / n_days
    print(f"\n全模型格子命中率: mean={rates.mean():.1%}, max={rates.max():.1%}, "
          f"min={rates.min():.1%}")

    # 不同N值的多组搜索
    for n_select in [10, 7, 5]:
        print(f"\n{'='*70}")
        print(f"搜索: {n_select}中{n_select} 多组并行")
        print(f"{'='*70}")

        for n_groups in [5, 10, 20]:
            print(f"\n  ── {n_groups}组 × {n_select}中{n_select} ──")
            groups, union_total = find_multiple_groups(
                hit_matrix, num_matrix, cell_labels,
                n_select=n_select,
                n_groups=n_groups,
            )
            freq = n_days / union_total if union_total > 0 else float('inf')
            print(f"  Union全中: {union_total}/{n_days} ({union_total/n_days:.1%}), "
                  f"等待周期: 每{freq:.1f}天")

    # 对比: 八组选3(现有方案)
    print(f"\n{'='*70}")
    print("对比: 现有八组选3方案")
    print(f"{'='*70}")
    for n_select in [3, 4]:
        print(f"\n  ── 8组 × {n_select}中{n_select} ──")
        groups, union_total = find_multiple_groups(
            hit_matrix, num_matrix, cell_labels,
            n_select=n_select,
            n_groups=8,
        )
        freq = n_days / union_total if union_total > 0 else float('inf')
        print(f"  Union全中: {union_total}/{n_days} ({union_total/n_days:.1%}), "
              f"等待周期: 每{freq:.1f}天")

    # 信息论极限
    print(f"\n{'='*70}")
    print("信息论极限")
    print(f"{'='*70}")
    print(f"\n  贪心搜索警告: 所有结果可能包含过拟合!")
    print(f"  v5.6.0 3-fold验证显示: 贪心法选4-10中N全部归零(100%过拟合)")
    print(f"  仅选3的八组并行在3-fold验证后仍有47.3% — 因为每组只有3个格子")
    print(f"  10中10要求10个格子同时命中 = 远超信息论上界(0.5bits/cell × 10 = 5bits << 23bits)")
    print(f"\n  结论: 多组并行可以提高union覆盖率,")
    print(f"  但单组10中10的真实(非过拟合)概率极低,")
    print(f"  多组的union可能也是过拟合的放大版")
    print()


if __name__ == "__main__":
    run_analysis()
