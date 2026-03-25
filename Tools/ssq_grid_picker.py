#!/usr/bin/env python3
"""
SSQ Grid Picker v2 — 固定最优格子选红球
========================================
基于100天回测穷举最优格子组合:
  选3全中: 3.0% (每33天)
  选4全中: 2.0% (每50天)
  选6: 无全中记录, 使用命中率最高的6格

红球: 33选6, 9分位×6位置 = 54格
篮球: 沿用引擎

用法: python Tools/ssq_grid_picker.py [日期]
"""
import pandas as pd
import sys
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PRED_DIR = PROJECT_ROOT / "Forecasted" / "ssq"
QUANTILES = ['0.1', '0.2', '0.3', '0.4', '0.5', '0.6', '0.7', '0.8', '0.9']

# v2: 回测穷举最优固定格子
# 选6用命中率最高的6格 (按单格命中率排序)
GRID_CELLS = [
    (5, 0),  # q0.6 × R1 — 25.0% (top-1)
    (2, 0),  # q0.3 × R1 — 23.0%
    (1, 2),  # q0.2 × R3 — 22.0%
    (2, 3),  # q0.3 × R4 — 22.0%
    (6, 4),  # q0.7 × R5 — 22.0%
    (3, 1),  # q0.4 × R2 — 21.0%
]

FALLBACK_CELLS = [
    (8, 0),  # q0.9 × R1 — 23.0%
    (1, 1),  # q0.2 × R2 — 21.0%
    (0, 0),  # q0.1 × R1 — 21.0%
    (4, 0),  # q0.5 × R1 — 21.0%
    (5, 4),  # q0.6 × R5 — 21.0%
    (7, 2),  # q0.8 × R3 — 21.0%
]

# 单日全中最优固定格子 (100天穷举)
ALLHIT_CELLS = {
    3: [(2, 0), (6, 4), (3, 1)],      # q0.3×R1+q0.7×R5+q0.4×R2 → 3.0% (每33天)
    4: [(2, 0), (1, 2), (6, 4), (3, 1)],  # q0.3×R1+q0.2×R3+q0.7×R5+q0.4×R2 → 2.0% (每50天)
}


def _load_we_red_matrix(date_str):
    """加载WE红球分位矩阵"""
    pf = PRED_DIR / date_str / "predictions.csv"
    if not pf.exists():
        return None

    preds = pd.read_csv(pf)
    we_red = preds[(preds['model'] == 'WeightedEnsemble') & (preds['zone'] == 'red')]

    q_data = {}
    for _, r in we_red.iterrows():
        q = str(r['quantile'])
        if q == 'mean':
            continue
        q_data[q] = [int(round(max(1, min(33, r[f'red_{i+1}'])))) for i in range(6)]

    if len(q_data) < 9:
        return None
    return q_data


def pick_red_numbers(date_str, n_pick=6):
    """从WE红球分位矩阵中选N个不同号码"""
    q_data = _load_we_red_matrix(date_str)
    if q_data is None:
        return None

    selected = []
    used_nums = set()
    all_cells = GRID_CELLS + FALLBACK_CELLS

    for qi, ci in all_cells:
        if len(selected) >= n_pick:
            break
        val = q_data[QUANTILES[qi]][ci]
        if 1 <= val <= 33 and val not in used_nums:
            selected.append({
                'cell': f'q{QUANTILES[qi]}×R{ci+1}',
                'number': val,
                'qi': qi,
                'ci': ci,
            })
            used_nums.add(val)

    return selected


def pick_allhit(date_str, n_pick=3):
    """单日全中选号 — 从最优固定格子读取"""
    if n_pick not in ALLHIT_CELLS:
        return None

    q_data = _load_we_red_matrix(date_str)
    if q_data is None:
        return None

    cells = ALLHIT_CELLS[n_pick]
    selected = []
    used_nums = set()

    for qi, ci in cells:
        val = q_data[QUANTILES[qi]][ci]
        val = max(1, min(33, val))
        if val not in used_nums:
            selected.append({
                'cell': f'q{QUANTILES[qi]}×R{ci+1}',
                'number': val,
                'qi': qi,
                'ci': ci,
            })
            used_nums.add(val)

    return selected if len(selected) >= n_pick else None


def main():
    if len(sys.argv) > 1:
        date_str = sys.argv[1]
    else:
        dates = sorted(d.name for d in PRED_DIR.iterdir()
                      if d.is_dir() and (d / 'predictions.csv').exists())
        date_str = dates[-1] if dates else None

    if not date_str:
        print("No SSQ predictions found")
        return

    print(f"SSQ Grid Picker v2 — {date_str}")
    print("=" * 50)

    picks = pick_red_numbers(date_str)
    if not picks:
        print("No WE red data")
        return

    print(f"\n{'Cell':>14} {'Number':>8}")
    print("-" * 24)
    for p in picks:
        print(f"  {p['cell']:>12} → {p['number']:>4}")

    nums = sorted(p['number'] for p in picks)
    print(f"\n红球Grid选号: {nums}")

    # Allhit picks
    for n in [3, 4]:
        ah = pick_allhit(date_str, n)
        if ah:
            ah_nums = sorted(a['number'] for a in ah)
            print(f"选{n}全中号: {ah_nums}")


if __name__ == '__main__':
    main()
