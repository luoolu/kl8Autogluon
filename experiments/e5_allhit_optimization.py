#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
全中方案优化 — 选3/4/5的格子穷举 + Walk-Forward验证

目标:
  1. 选3: 当前47.3%(八组), 能否提升到50%+?
  2. 选4: 当前8.4%(两组), 能否扩展到更多组?
  3. 选5: 当前2.9%(一组), 可行性研究

方法:
  - 用201天全量数据构建全模型命中矩阵(1620格子)
  - 贪心+穷举搜索最优N中N组合
  - Walk-Forward验证: 前半训练, 后半测试
  - 多组增量搜索: 每组优先覆盖未覆盖天
"""

import sys
from pathlib import Path
from collections import defaultdict
from itertools import combinations

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from Tools.accuracy_first_engine import (
    load_data, load_predictions_raw, get_actual, PRED_DIR,
)
from kl8Forecasting.backtest_window import resolve_backtest_dates


def build_full_matrix(df, target_cols, dates):
    """构建全模型命中矩阵。"""
    quantiles = ['0.1', '0.2', '0.3', '0.4', '0.5', '0.6', '0.7', '0.8', '0.9']
    positions = list(range(1, 21))

    sample_pred = None
    for d in dates:
        sample_pred = load_predictions_raw(d)
        if sample_pred:
            break
    models = sorted(sample_pred.keys())
    cell_labels = [(m, qi, ci) for m in models for qi, q in enumerate(quantiles) for ci in range(20)]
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
        for model, qi, ci in cell_labels:
            q = quantiles[qi]
            if model not in pred_raw or q not in pred_raw[model]:
                day_hits.append(False)
                day_nums.append(0)
                continue
            positions_list = pred_raw[model][q].get('positions', [])
            if ci < len(positions_list) and positions_list[ci] is not None:
                num = positions_list[ci]
                day_hits.append(num in actual)
                day_nums.append(num)
            else:
                day_hits.append(False)
                day_nums.append(0)

        daily_hits.append(day_hits)
        daily_numbers.append(day_nums)
        valid_dates.append(date_str)

    return (np.array(daily_hits, dtype=bool).T,
            np.array(daily_numbers).T,
            cell_labels, valid_dates)


def greedy_group(hit_matrix, num_matrix, cell_labels, n_pick,
                 excluded=None, day_mask=None):
    """贪心找一组n_pick格子, 最大化联合命中天数(号码不同)。"""
    n_cells, n_days = hit_matrix.shape
    if excluded is None:
        excluded = set()
    if day_mask is None:
        day_mask = np.ones(n_days, dtype=bool)

    selected = []
    joint = day_mask.copy()

    for step in range(n_pick):
        best_idx, best_count = -1, -1
        sel_indices = [s[0] for s in selected]

        for idx in range(n_cells):
            if idx in excluded:
                continue
            new_joint = joint & hit_matrix[idx]
            if new_joint.sum() <= best_count:
                continue

            # 检查号码唯一性
            valid = 0
            for d in np.where(new_joint)[0]:
                n = num_matrix[idx, d]
                if n == 0:
                    continue
                if n not in set(num_matrix[si, d] for si in sel_indices):
                    valid += 1
            if valid > best_count:
                best_count = valid
                best_idx = idx

        if best_idx < 0 or best_count == 0:
            break

        # 更新joint
        sel_indices_new = sel_indices + [best_idx]
        new_joint = np.zeros(n_days, dtype=bool)
        for d in range(n_days):
            if not (joint[d] and hit_matrix[best_idx, d]):
                continue
            n = num_matrix[best_idx, d]
            if n == 0:
                continue
            if n not in set(num_matrix[si, d] for si in sel_indices):
                new_joint[d] = True
        joint = new_joint

        m, qi, ci = cell_labels[best_idx]
        selected.append((best_idx, m, qi, ci, best_count))

    return selected, joint


def find_groups_incremental(hit_matrix, num_matrix, cell_labels,
                            n_pick, max_groups, day_mask=None):
    """增量式多组搜索: 每组优先覆盖新天。"""
    n_cells, n_days = hit_matrix.shape
    if day_mask is None:
        day_mask = np.ones(n_days, dtype=bool)

    groups = []
    union_hits = np.zeros(n_days, dtype=bool)

    for g in range(max_groups):
        # 找新组
        group, group_hits = greedy_group(
            hit_matrix, num_matrix, cell_labels, n_pick,
            day_mask=day_mask,
        )
        if not group or group_hits.sum() == 0:
            break

        new_days = (group_hits & ~union_hits).sum()
        union_hits |= group_hits
        total_union = union_hits.sum()
        total_days = day_mask.sum()

        # 格式化格子信息
        cells = [(s[1][:8], s[2], s[3]) for s in group]
        cells_str = '+'.join(f'{m}:q{qi}c{ci}' for m, qi, ci in cells[:3])

        print(f"  组{g+1:>2}: {group_hits.sum():>3}天 "
              f"(新增{new_days:>2}) union={total_union:>3}/{total_days} "
              f"({total_union/total_days:.1%}) | {cells_str}...")

        groups.append((group, group_hits))

        if total_union >= total_days:
            break

    return groups, union_hits


def walk_forward_validate(hit_matrix, num_matrix, cell_labels, n_pick, n_groups):
    """Walk-Forward验证: 前半训练找格子, 后半测试。"""
    n_cells, n_days = hit_matrix.shape
    mid = n_days // 2

    train_mask = np.zeros(n_days, dtype=bool)
    train_mask[:mid] = True
    test_mask = np.zeros(n_days, dtype=bool)
    test_mask[mid:] = True

    # 在前半数据上搜索最优组合
    train_groups, train_union = find_groups_incremental(
        hit_matrix, num_matrix, cell_labels,
        n_pick, n_groups, day_mask=train_mask,
    )

    # 用找到的格子在后半数据上测试
    test_union = np.zeros(n_days, dtype=bool)
    train_total = train_mask.sum()
    test_total = test_mask.sum()

    print(f"\n  Walk-Forward验证 (前{train_total}天训练 → 后{test_total}天测试):")
    for g, (group, _) in enumerate(train_groups):
        # 用训练时找到的格子计算测试集命中
        indices = [s[0] for s in group]
        test_joint = test_mask.copy()
        for idx in indices:
            test_joint &= hit_matrix[idx]

        # 号码唯一性检查
        test_valid = np.zeros(n_days, dtype=bool)
        for d in np.where(test_joint)[0]:
            nums = [num_matrix[idx, d] for idx in indices]
            if len(set(nums)) == len(nums) and 0 not in nums:
                test_valid[d] = True

        test_union |= test_valid
        new = (test_valid & ~(test_union ^ test_valid)).sum()

    test_count = test_union.sum()
    train_count = train_union.sum()
    print(f"  训练: {train_count}/{train_total} ({train_count/train_total:.1%})")
    print(f"  测试: {test_count}/{test_total} ({test_count/test_total:.1%})")
    decay = 1 - test_count/test_total / (train_count/train_total) if train_count > 0 else 1
    print(f"  衰减: {decay:.0%}")

    return train_count, train_total, test_count, test_total


def run_analysis():
    print("=" * 70)
    print("全中方案优化 — 选3/4/5 穷举 + Walk-Forward验证")
    print("=" * 70)

    df, target_cols = load_data()
    test_dates = resolve_backtest_dates(df[['date']], periods=201)
    print(f"\n回测窗口: {test_dates[0]} ~ {test_dates[-1]} ({len(test_dates)}天)")
    print("构建全模型命中矩阵...", flush=True)

    hit_matrix, num_matrix, cell_labels, valid_dates = build_full_matrix(
        df, target_cols, test_dates
    )
    n_cells, n_days = hit_matrix.shape
    print(f"格子数: {n_cells}, 有效天数: {n_days}")

    for n_pick in [3, 4, 5]:
        print(f"\n{'='*70}")
        print(f"选{n_pick}全中 — 多组增量搜索")
        print(f"{'='*70}")

        # 全量搜索
        print(f"\n── 全量201天 (最多12组) ──")
        groups, union_hits = find_groups_incremental(
            hit_matrix, num_matrix, cell_labels,
            n_pick=n_pick, max_groups=12,
        )
        total = union_hits.sum()
        freq = n_days / total if total > 0 else float('inf')
        print(f"\n  全量结果: {total}/{n_days} ({total/n_days:.1%}), 每{freq:.1f}天")

        # Walk-Forward验证
        print(f"\n── Walk-Forward验证 (最多12组) ──")
        walk_forward_validate(
            hit_matrix, num_matrix, cell_labels,
            n_pick=n_pick, n_groups=12,
        )

    # 总结对比
    print(f"\n{'='*70}")
    print("对比: 现有方案 vs 新搜索")
    print(f"{'='*70}")
    print(f"\n  选3: 现有八组=47.3%(每2.1天) | 新搜索=见上")
    print(f"  选4: 现有两组=8.4%(每12天) | 新搜索=见上")
    print(f"  选5: 现有一组=2.9%(每26天) | 新搜索=见上")
    print()


if __name__ == "__main__":
    run_analysis()
