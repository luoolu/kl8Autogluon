#!/usr/bin/env python3
"""
DLT Grid Picker — 从WE分位矩阵中固定5格选前区号码
==================================================
前区: 5个位置(front_1~front_5), 每列选1个最优分位行, 1-35
后区: 沿用引擎现有方式 (2个号码, 1-12)

用法: python Tools/dlt_grid_picker.py [日期]
"""
import pandas as pd
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PRED_DIR = PROJECT_ROOT / "Forecasted" / "dlt"
QUANTILES = ['0.1', '0.2', '0.3', '0.4', '0.5', '0.6', '0.7', '0.8', '0.9']

# 5个前区位置的默认分位选择
GRID_CELLS = [
    (3, 0),  # q0.4 × front_1
    (3, 1),  # q0.4 × front_2
    (4, 2),  # q0.5 × front_3
    (5, 3),  # q0.6 × front_4
    (5, 4),  # q0.6 × front_5
]

BACKUP_CELLS = [
    (2, 0),  # q0.3 × front_1
    (6, 4),  # q0.7 × front_5
    (5, 2),  # q0.6 × front_3
    (4, 1),  # q0.5 × front_2
    (6, 3),  # q0.7 × front_4
    (4, 0),  # q0.5 × front_1
]


def pick_front_numbers(date_str):
    """从WE前区分位矩阵中选5个不同号码"""
    pf = PRED_DIR / date_str / "predictions.csv"
    if not pf.exists():
        return None

    preds = pd.read_csv(pf)
    we_front = preds[(preds['model'] == 'WeightedEnsemble') & (preds['zone'] == 'front')]

    q_data = {}
    for _, r in we_front.iterrows():
        q = str(r['quantile'])
        if q == 'mean':
            continue
        q_data[q] = [int(round(max(1, min(35, r[f'front_{i+1}'])))) for i in range(5)]

    if len(q_data) < 9:
        return None

    selected = []
    used_nums = set()
    all_cells = GRID_CELLS + BACKUP_CELLS

    for qi, ci in all_cells:
        if len(selected) >= 5:
            break
        val = q_data[QUANTILES[qi]][ci]
        if 1 <= val <= 35 and val not in used_nums:
            selected.append({
                'cell': f'q{QUANTILES[qi]}×F{ci+1}',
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
        dates = sorted(d.name for d in PRED_DIR.iterdir()
                      if d.is_dir() and (d / 'predictions.csv').exists())
        date_str = dates[-1] if dates else None

    if not date_str:
        print("No DLT predictions found")
        return

    print(f"DLT Grid Picker — {date_str}")
    print("=" * 50)

    picks = pick_front_numbers(date_str)
    if not picks:
        print("No WE front data")
        return

    print(f"\n{'Cell':>14} {'Number':>8}")
    print("-" * 24)
    for p in picks:
        print(f"  {p['cell']:>12} → {p['number']:>4}")

    nums = sorted(p['number'] for p in picks)
    print(f"\n前区Grid选号: {nums}")


if __name__ == '__main__':
    main()
