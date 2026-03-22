#!/usr/bin/env python3
"""
SSQ Grid Picker — 从WE分位矩阵中固定6格选红球号码
==================================================
红球: 6个位置(red_1~red_6), 每列选1个最优分位行
篮球: 沿用引擎现有方式

初始版: 无历史数据优化, 使用合理默认分位
  - 位置1-2(小号端): q0.4 (偏低分位, 小号更集中)
  - 位置3-4(中间): q0.5 (中位数)
  - 位置5-6(大号端): q0.6 (偏高分位)

用法: python Tools/ssq_grid_picker.py [日期]
"""
import pandas as pd
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PRED_DIR = PROJECT_ROOT / "Forecasted" / "ssq"
QUANTILES = ['0.1', '0.2', '0.3', '0.4', '0.5', '0.6', '0.7', '0.8', '0.9']

# 6个红球位置的默认分位选择
# 后续有历史数据后可用回测优化
GRID_CELLS = [
    (3, 0),  # q0.4 × red_1
    (3, 1),  # q0.4 × red_2
    (4, 2),  # q0.5 × red_3
    (4, 3),  # q0.5 × red_4
    (5, 4),  # q0.6 × red_5
    (5, 5),  # q0.6 × red_6
]

BACKUP_CELLS = [
    (2, 0),  # q0.3 × red_1
    (6, 5),  # q0.7 × red_6
    (5, 2),  # q0.6 × red_3
    (3, 4),  # q0.4 × red_5
    (6, 1),  # q0.7 × red_2
    (4, 4),  # q0.5 × red_5
]


def pick_red_numbers(date_str):
    """从WE红球分位矩阵中选6个不同号码"""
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

    selected = []
    used_nums = set()
    all_cells = GRID_CELLS + BACKUP_CELLS

    for qi, ci in all_cells:
        if len(selected) >= 6:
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

    print(f"SSQ Grid Picker — {date_str}")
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


if __name__ == '__main__':
    main()
