#!/usr/bin/env python3
"""
WE Grid Picker — 从WE分位矩阵中固定10格选号
==============================================
每列(位置)选1个最优分位行, 取Top-10列, 确保10个不同号码
如有重复, 用下一最优列替换

用法: python Tools/we_grid_picker.py [日期]
"""
import pandas as pd
import numpy as np
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PRED_DIR = PROJECT_ROOT / "Forecasted" / "kl8"
QUANTILES = ['0.1','0.2','0.3','0.4','0.5','0.6','0.7','0.8','0.9']

# 固定格子选择 (基于115天历史最优, 每列选1个最优分位行)
GRID_CELLS = [
    (7, 5),   # q0.8 × #6  (40%)
    (5, 14),  # q0.6 × #15 (35%)
    (4, 18),  # q0.5 × #19 (35%)
    (6, 6),   # q0.7 × #7  (34%)
    (3, 7),   # q0.4 × #8  (33%)
    (1, 1),   # q0.2 × #2  (32%)
    (1, 8),   # q0.2 × #9  (32%)
    (6, 2),   # q0.7 × #3  (31%)
    (7, 17),  # q0.8 × #18 (31%)
    (4, 11),  # q0.5 × #12 (30%)
]

# 备用格子 (如有重复号码时替换)
BACKUP_CELLS = [
    (2, 16),  # q0.3 × #17 (30%)
    (5, 3),   # q0.6 × #4  (30%)
    (8, 4),   # q0.9 × #5  (30%)
    (3, 13),  # q0.4 × #14 (30%)
    (3, 15),  # q0.4 × #16 (30%)
    (3, 19),  # q0.4 × #20 (30%)
    (3, 0),   # q0.4 × #1  (29%)
    (6, 12),  # q0.7 × #13 (29%)
    (2, 9),   # q0.3 × #10 (27%)
    (5, 10),  # q0.6 × #11 (27%)
]


def pick_numbers(date_str):
    """从WE分位矩阵中选10个不同号码"""
    pf = PRED_DIR / date_str / "predictions.csv"
    if not pf.exists():
        print(f"ERROR: {pf} not found")
        return None

    preds = pd.read_csv(pf)
    we = preds[preds['model'].str.contains('WeightedEnsemble')]
    q_data = {}
    for _, r in we.iterrows():
        q = str(r['quantile'])
        if q == 'mean':
            continue
        q_data[q] = [int(round(max(1, min(80, r[f'number_{i}']))))
                     for i in range(1, 21)]

    if len(q_data) < 9:
        print("ERROR: WE quantile data incomplete")
        return None

    # Pick from primary cells, handle duplicates
    selected = []
    used_nums = set()
    all_cells = GRID_CELLS + BACKUP_CELLS

    for qi, ci in all_cells:
        if len(selected) >= 10:
            break
        val = q_data[QUANTILES[qi]][ci]
        if 1 <= val <= 80 and val not in used_nums:
            selected.append({
                'cell': f'q{QUANTILES[qi]}×#{ci+1}',
                'number': val,
                'qi': qi,
                'ci': ci,
            })
            used_nums.add(val)

    return selected


def main():
    if len(sys.argv) > 1:
        date_str = sys.argv[1]
    else:
        # Find latest prediction
        dates = sorted(d.name for d in PRED_DIR.iterdir()
                      if d.is_dir() and (d / 'predictions.csv').exists())
        date_str = dates[-1] if dates else None

    if not date_str:
        print("No predictions found")
        return

    print(f"WE Grid Picker — {date_str}")
    print("=" * 50)

    picks = pick_numbers(date_str)
    if not picks:
        return

    print(f"\n{'Cell':>14} {'Number':>8}")
    print("-" * 24)
    for p in picks:
        print(f"  {p['cell']:>12} → {p['number']:>4}")

    nums = sorted(p['number'] for p in picks)
    print(f"\n选号: {nums}")
    print(f"共 {len(nums)} 个号码")


if __name__ == '__main__':
    main()
