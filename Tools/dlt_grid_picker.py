#!/usr/bin/env python3
"""
DLT Grid Picker v2.0 — 前区WE网格 + 后区跨模型融合
==================================================
前区: 5个位置(front_1~front_5), 每列选1个最优分位行, 1-35
后区: 跨模型融合 (DAR+TFT), 101天回测6.9% (vs 单模型最高5.9%)

v2.0:
- 借鉴KL8 v5.1.0跨模型融合方法
- 后区最优: DAR:q0.5×b2 + TFT:q0.2×b1 → 6.9% (7/101)
- 前区单模型最优: ChrReg 4/101=4.0%
- 前区跨模型: 101天样本不足, 无显著提升

用法: python Tools/dlt_grid_picker.py [日期]
"""
import pandas as pd
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PRED_DIR = PROJECT_ROOT / "Forecasted" / "dlt"
QUANTILES = ['0.1', '0.2', '0.3', '0.4', '0.5', '0.6', '0.7', '0.8', '0.9']

# 5个前区位置的默认分位选择 (WE单模型)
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

# v2.0: 前区单模型最优全中格子 (101天穷举)
FRONT_ALLHIT_CELLS = {
    3: [(7, 0), (0, 2), (5, 1)],  # ChrReg: q0.8×f1+q0.1×f3+q0.6×f2 → 4.0% (4/101)
}
FRONT_ALLHIT_MODEL = 'ChronosWithRegressor[bolt_small]'

# v2.0: 后区跨模型融合全中格子 (101天穷举)
# DAR:q0.5×b2 + TFT:q0.2×b1 → 6.9% (7/101)
BACK_CROSS_MODEL = [
    ('DeepAR', 4, 1),              # DAR: q0.5 × back_2
    ('TemporalFusionTransformer', 1, 0),  # TFT: q0.2 × back_1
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


def pick_front_allhit(date_str, n_pick=3):
    """前区固定格子全中选号 (ChrReg最优, 101天: 4.0%)"""
    if n_pick not in FRONT_ALLHIT_CELLS:
        return None

    pf = PRED_DIR / date_str / "predictions.csv"
    if not pf.exists():
        return None

    preds = pd.read_csv(pf)
    m_front = preds[(preds['model'] == FRONT_ALLHIT_MODEL) & (preds['zone'] == 'front')]

    q_data = {}
    for _, r in m_front.iterrows():
        q = str(r['quantile'])
        if q == 'mean':
            continue
        q_data[q] = [int(round(max(1, min(35, r[f'front_{i+1}'])))) for i in range(5)]

    if len(q_data) < 9:
        return None

    cells = FRONT_ALLHIT_CELLS[n_pick]
    selected = []
    used_nums = set()
    for qi, ci in cells:
        val = q_data[QUANTILES[qi]][ci]
        if val not in used_nums:
            selected.append({
                'cell': f'{FRONT_ALLHIT_MODEL.split("[")[0][:6]}:q{QUANTILES[qi]}×F{ci+1}',
                'number': val,
                'qi': qi, 'ci': ci,
            })
            used_nums.add(val)

    return selected if len(selected) >= n_pick else None


def pick_back_cross_model(date_str):
    """后区跨模型融合全中选号 (DAR+TFT, 101天: 6.9%)"""
    pf = PRED_DIR / date_str / "predictions.csv"
    if not pf.exists():
        return None

    preds = pd.read_csv(pf)
    selected = []
    used_nums = set()

    for model_name, qi, ci in BACK_CROSS_MODEL:
        m_back = preds[(preds['model'] == model_name) & (preds['zone'] == 'back')]
        q_row = m_back[m_back['quantile'] == QUANTILES[qi]]
        if len(q_row) == 0:
            return None
        val = int(round(max(1, min(12, q_row.iloc[0][f'back_{ci+1}']))))
        if val not in used_nums:
            selected.append({
                'cell': f'{model_name.split("[")[0][:6]}:q{QUANTILES[qi]}×B{ci+1}',
                'number': val,
                'model': model_name,
                'qi': qi, 'ci': ci,
            })
            used_nums.add(val)

    return selected if len(selected) >= 2 else None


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

    print(f"DLT Grid Picker v2.0 — {date_str}")
    print("=" * 50)

    picks = pick_front_numbers(date_str)
    if picks:
        print(f"\n前区Grid选号 (WE):")
        for p in picks:
            print(f"  {p['cell']:>14} → {p['number']:>4}")
        print(f"  号码: {sorted(p['number'] for p in picks)}")

    ah = pick_front_allhit(date_str, 3)
    if ah:
        print(f"\n前区全中选号 (ChrReg, 回测4.0%):")
        print(f"  号码: {sorted(p['number'] for p in ah)}")

    back = pick_back_cross_model(date_str)
    if back:
        print(f"\n后区跨模型全中 (DAR+TFT, 回测6.9%):")
        for p in back:
            print(f"  {p['cell']:>30} → {p['number']:>4}")
        print(f"  号码: {sorted(p['number'] for p in back)}")


if __name__ == '__main__':
    main()
