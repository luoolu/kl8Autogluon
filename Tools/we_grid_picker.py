#!/usr/bin/env python3
"""
WE Grid Picker v2.3 — 从WE分位矩阵中选10/20个不同号码
=====================================================
v2.3 改进 (E13, 2026-04-01):
- WE_FIXED_10_CELLS: 209天WF验证, 替换9/18低效格子
- COLUMN_PRIORITY: 按WF-test重排 (原按full-sample, 有过拟合风险)
v2.2 改进 (v5.0.4):
- ALLHIT_CELLS: 203天穷举+WF稳定性优选 (选3=5.9%/17天, 选4=3.0%/34天)
v2.1:
- AVOID过滤, 高分位fallback, 矩阵标注/渲染

用法: python Tools/we_grid_picker.py [日期] [--top N]
"""
import pandas as pd
import numpy as np
import sys
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PRED_DIR = PROJECT_ROOT / "Forecasted" / "kl8"
QUANTILES = ['0.1', '0.2', '0.3', '0.4', '0.5', '0.6', '0.7', '0.8', '0.9']

# 每列最优分位行 (E13: 209天WF-test排序, 防过拟合)
# 格式: (qi, ci, wf_test_pct)
COLUMN_PRIORITY = [
    (3, 13, 38),  # q0.4 × #14 — WF=38.1% (full=28.7%)
    (1,  7, 36),  # q0.2 × #8  — WF=35.7% (full=28.7%)
    (1,  1, 35),  # q0.2 × #2  — WF=34.5% (full=27.3%)
    (7,  6, 35),  # q0.8 × #7  — WF=34.5% (full=26.8%)
    (4, 18, 33),  # q0.5 × #19 — WF=33.3% (full=30.1%)
    (6,  5, 33),  # q0.7 × #6  — WF=33.3% (full=27.8%)
    (6, 10, 33),  # q0.7 × #11 — WF=33.3% (full=25.4%) [E13新增]
    (8, 13, 33),  # q0.9 × #14 — WF=33.3% (full=27.8%) [E13新增]
    (1, 14, 32),  # q0.2 × #15 — WF=32.1% (full=24.9%) [E13新增]
    (3, 15, 32),  # q0.4 × #16 — WF=32.1% (full=30.6%) [E13新增]
    (5, 10, 32),  # q0.6 × #11 — WF=32.1% (full=29.7%) [E13新增]
    (5, 14, 32),  # q0.6 × #15 — WF=32.1% (full=28.7%)
    (6,  2, 32),  # q0.7 × #3  — WF=32.1% (full=27.3%)
    (7,  5, 32),  # q0.8 × #6  — WF=32.1% (full=31.1%)
    (8,  7, 32),  # q0.9 × #8  — WF=32.1% (full=23.4%) [E13新增]
    (1,  0, 31),  # q0.2 × #1  — WF=30.9% (full=23.0%) [E13新增]
    (2, 13, 31),  # q0.3 × #14 — WF=30.9% (full=24.9%) [E13新增]
    (3, 16, 31),  # q0.4 × #17 — WF=30.9% (full=27.8%) [E13新增]
    (0, 17, 30),  # q0.1 × #18 — WF=29.8% (full=29.7%)
    (8,  5, 30),  # q0.9 × #6  — WF=30.9% (full=31.1%)
]

# v2.1: Fallback分位顺序 — 高分位优先 (基于WE_high evidence: p=0.034*)
FALLBACK_QI_ORDER = [7, 6, 8, 5, 4, 3, 2, 1, 0]  # q0.8→q0.7→q0.9→q0.6→...→q0.1

# v5.1.0: 单日全中最优固定格子 (203天穷举+WF稳定性优选)
# 选3-A (WE单模型): 12/203=5.9% (每17天)
# 选3-B (跨模型融合): 17/203=8.4% (每12天, Bonferroni p<0.001)
# A∩B=0 (完全互补!) → Union: 29/203=14.3% (每7天)
ALLHIT_CELLS = {
    3: [(6, 6), (0, 16), (5, 1)],      # WE: q0.7×#7+q0.1×#17+q0.6×#2 → 5.9% (每17天)
    4: [(6, 6), (7, 5), (5, 15), (8, 3)],  # WE: q0.7×#7+q0.8×#6+q0.6×#16+q0.9×#4 → 3.0% (每34天)
    5: [(6, 6), (7, 5), (2, 16), (3, 15), (1, 18)],  # WE: q0.7×#7+q0.8×#6+q0.3×#17+q0.4×#16+q0.2×#19 → 1.0% (每101天)
}

# v5.2.0: 跨模型融合全中格子 — B组 + C组 (三组并行)
# B组: Chr2+DirTab+SN → 8.4% (17/203), A∩B=0
# C组: Chr2FT+DirTab+WE → 8.4% (17/203), 与A∪B仅1天重叠
# A∪B∪C = 45/203 = 22.2% (每5天全中其中一组!)
CROSS_MODEL_ALLHIT = {
    3: [('Chronos2', 5, 3), ('DirectTabular', 4, 15), ('SeasonalNaive', 2, 19)],
       # B组: Chr2:q0.6×#4 + DirTab:q0.5×#16 + SN:q0.3×#20 → 8.4%
    4: [('Chronos2', 4, 6), ('DirectTabular', 4, 15), ('RecursiveTabular', 0, 3), ('WeightedEnsemble', 3, 7)],
       # Chr2:q0.5×#7 + DirTab:q0.5×#16 + RecTab:q0.1×#4 + WE:q0.4×#8 → 4.4%
}

# C组: 与A∪B几乎不重叠的第三组
CROSS_MODEL_ALLHIT_C = {
    3: [('Chronos2SmallFineTuned', 4, 2), ('DirectTabular', 2, 18), ('WeightedEnsemble', 7, 5)],
       # Chr2FT:q0.5×#3 + DirTab:q0.3×#19 + WE:q0.8×#6 → 8.4% (17/203, 新增16天)
}

# D组: 与A∪B∪C不重叠的第四组
CROSS_MODEL_ALLHIT_D = {
    3: [('ChronosWithRegressor[bolt_small]', 4, 15), ('DirectTabular', 7, 5), ('RecursiveTabular', 8, 1)],
       # ChrReg:q0.5×#16 + DirTab:q0.8×#6 + RecTab:q0.9×#2 → 5.9% (12/203, 新增12天)
       # A∪B∪C∪D = 57/203 = 28.1% (每3.6天!)
}

# E组: 与A∪B∪C∪D不重叠的第五组
CROSS_MODEL_ALLHIT_E = {
    3: [('SeasonalNaive', 8, 9), ('TemporalFusionTransformer', 8, 13), ('WeightedEnsemble', 3, 7)],
       # SN:q0.9×#10 + TFT:q0.9×#14 + WE:q0.4×#8 → 5.9% (12/203, 新增11天)
}

# F组: 与A∪B∪C∪D∪E不重叠的第六组
CROSS_MODEL_ALLHIT_F = {
    3: [('Chronos2SmallFineTuned', 7, 1), ('DeepAR', 0, 17), ('TemporalFusionTransformer', 6, 16)],
       # Chr2FT:q0.8×#2 + DAR:q0.1×#18 + TFT:q0.7×#17 → 6.9% (14/203, 新增10天)
       # A∪B∪C∪D∪E∪F = 78/203 = 38.4% (每2.6天!)
}

# G组: 与A~F不重叠的第七组
CROSS_MODEL_ALLHIT_G = {
    3: [('Chronos2SmallFineTuned', 7, 2), ('ChronosWithRegressor[bolt_small]', 4, 15), ('RecursiveTabular', 7, 19)],
       # Chr2FT:q0.8×#3 + ChrReg:q0.5×#16 + RecTab:q0.8×#20 → 5.9% (12/203, 新增9天)
}

# H组: 与A~G不重叠的第八组
CROSS_MODEL_ALLHIT_H = {
    3: [('Chronos2', 5, 3), ('ChronosWithRegressor[bolt_small]', 7, 3), ('RecursiveTabular', 2, 8)],
       # Chr2:q0.6×#4 + ChrReg:q0.8×#4 + RecTab:q0.3×#9 → (新增9天)
       # A~H = 96/203 = 47.3% (每2.1天!)
}

# 选4全中 (WF-后半最优)
CROSS_MODEL_ALLHIT_4A = {
    4: [('Chronos2', 2, 4), ('Chronos2SmallFineTuned', 4, 2), ('ChronosWithRegressor[bolt_small]', 5, 4), ('WeightedEnsemble', 8, 5)],
       # Chr2:q0.3×#5+Chr2FT:q0.5×#3+ChrReg:q0.6×#5+WE:q0.9×#6 → 8/204, WF后半7/102
}
CROSS_MODEL_ALLHIT_4B = {
    4: [('Chronos2SmallFineTuned', 4, 2), ('ChronosWithRegressor[bolt_small]', 7, 3), ('DirectTabular', 2, 18), ('WeightedEnsemble', 7, 5)],
       # Chr2FT:q0.5×#3+ChrReg:q0.8×#4+DirTab:q0.3×#19+WE:q0.8×#6 → 9/204, WF后半6/102
}

# 选5全中 (WF-后半最优)
CROSS_MODEL_ALLHIT_5 = {
    5: [('Chronos2SmallFineTuned', 4, 2), ('DeepAR', 7, 2), ('DirectTabular', 5, 3), ('SeasonalNaive', 3, 3), ('TemporalFusionTransformer', 8, 13)],
       # Chr2FT:q0.5×#3+DAR:q0.8×#3+DirTab:q0.6×#4+SN:q0.4×#4+TFT:q0.9×#14 → 6/204, WF后半4/102(每26天)
}

# 选6全中 (WF-后半最优, 边缘)
CROSS_MODEL_ALLHIT_6 = {
    6: [('Chronos2', 2, 4), ('Chronos2SmallFineTuned', 7, 1), ('DeepAR', 7, 2), ('DirectTabular', 2, 18), ('SeasonalNaive', 2, 2), ('TemporalFusionTransformer', 6, 16)],
       # 3/204, WF后半2/102(每51天, 边缘)
}

# E13 v2.3: WE固定格子 (209天WF-test验证, 替换9/18低效格子)
# 设计: WF-test top-18, 覆盖8个分位(q0.2最多3个)
# E13发现: 旧q0.1×#8(rank#67), q0.3×#2(#71), q0.3×#4(#72)等应移除
WE_FIXED_10_CELLS = [
    (3, 13),  # q0.4×#14 WF=38.1% ← 冠军格
    (1,  7),  # q0.2×#8  WF=35.7%
    (1,  1),  # q0.2×#2  WF=34.5%
    (7,  6),  # q0.8×#7  WF=34.5%
    (4, 18),  # q0.5×#19 WF=33.3%
    (6,  5),  # q0.7×#6  WF=33.3%
    (6, 10),  # q0.7×#11 WF=33.3% [E13新增]
    (8, 13),  # q0.9×#14 WF=33.3% [E13新增]
    (1, 14),  # q0.2×#15 WF=32.1% [E13新增]
    (3, 15),  # q0.4×#16 WF=32.1% [E13新增]
    (5, 10),  # q0.6×#11 WF=32.1% [E13新增]
    (5, 14),  # q0.6×#15 WF=32.1%
    (6,  2),  # q0.7×#3  WF=32.1%
    (7,  5),  # q0.8×#6  WF=32.1%
    (8,  7),  # q0.9×#8  WF=32.1% [E13新增]
    (1,  0),  # q0.2×#1  WF=30.9% [E13新增]
    (2, 13),  # q0.3×#14 WF=30.9% [E13新增]
    (3, 16),  # q0.4×#17 WF=30.9% [E13新增]
]


def pick_we_fixed10(date_str):
    """
    WE固定格子选10 — 18cells(每分位top-2)取前10个不同号码

    204天回测: 10中10=0, 10中7=3/102(每34天), 10中5=13/102(每8天)
    """
    q_data = _load_we_matrix(date_str)
    if q_data is None:
        return None

    seen = set()
    selected = []
    for qi, ci in WE_FIXED_10_CELLS:
        val = q_data[QUANTILES[qi]][ci]
        if val not in seen:
            selected.append({'number': val, 'cell': f'q{QUANTILES[qi]}×#{ci+1}'})
            seen.add(val)
        if len(selected) >= 10:
            break

    if len(selected) < 10:
        print(f"  ⚠ WE固定格子仅产出{len(selected)}个不同号码(需10个), 返回部分结果")
    return selected if selected else None


# v5.6.0: Pool-20投票法 (top-20 WF后半cells投票取top-N号码)
# 204天回测Pool-20: 10中10=0, 10中7=1(每102天), 10中5=18(每6天)
# 7中7=0, 7中6=1(每102天), 7中4=15(每7天)
# 用20个高准确率cells投票,取出现次数最多的N个号码
POOL20_CELLS = [
    ('Chronos2', 2, 4),            # Chr2:q0.3×#5  WF后半=40/102(39.2%)
    ('TemporalFusionTransformer', 2, 7),  # TFT:q0.3×#8  WF后半=39/102(38.2%)
    ('Chronos2', 5, 3),            # Chr2:q0.6×#4  WF后半=37/102(36.3%)
    ('ChronosWithRegressor[bolt_small]', 7, 5),  # ChrReg:q0.8×#6 WF后半=37/102
    ('DeepAR', 4, 7),              # DAR:q0.5×#8   WF后半=37/102
    ('DeepAR', 7, 2),              # DAR:q0.8×#3   WF后半=37/102
    ('SeasonalNaive', 2, 2),       # SN:q0.3×#3    WF后半=37/102
    ('SeasonalNaive', 3, 7),       # SN:q0.4×#8    WF后半=37/102
    ('SeasonalNaive', 8, 4),       # SN:q0.9×#5    WF后半=37/102
    ('Chronos2SmallFineTuned', 7, 2),  # Chr2FT:q0.8×#3  WF后半=36/102
    ('Chronos2SmallFineTuned', 7, 10), # Chr2FT:q0.8×#11 WF后半=36/102
    ('Chronos2SmallFineTuned', 8, 13), # Chr2FT:q0.9×#14 WF后半=36/102
    ('ChronosWithRegressor[bolt_small]', 4, 15),  # ChrReg:q0.5×#16 WF后半=36/102
    ('DeepAR', 4, 6),              # DAR:q0.5×#7   WF后半=36/102
    ('DirectTabular', 2, 4),       # DirTab:q0.3×#5 WF后半=36/102
    ('DirectTabular', 2, 7),       # DirTab:q0.3×#8 WF后半=36/102
    ('DirectTabular', 2, 18),      # DirTab:q0.3×#19 WF后半=36/102
    ('SeasonalNaive', 0, 6),       # SN:q0.1×#7    WF后半=36/102
    ('TemporalFusionTransformer', 8, 13),  # TFT:q0.9×#14 WF后半=36/102
    ('WeightedEnsemble', 7, 5),    # WE:q0.8×#6    WF后半=36/102
]


def _load_we_matrix(date_str):
    """加载WE分位矩阵, 返回 {quantile_str: [20 ints]}"""
    pf = PRED_DIR / date_str / "predictions.csv"
    if not pf.exists():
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
        return None
    return q_data


def pick_numbers(date_str, n_pick=10, avoid=None):
    """
    从WE分位矩阵中选N个不同号码 (贪心去重)

    v2.1改进:
    - fallback使用高分位优先顺序 (q0.8→q0.7→q0.9→...)
    - 支持AVOID过滤 (排除引擎标记的负信号号码)
    """
    q_data = _load_we_matrix(date_str)
    if q_data is None:
        return None

    avoid_set = set(avoid) if avoid else set()
    selected = []
    used_nums = set()

    for qi_primary, ci, _ in COLUMN_PRIORITY:
        if len(selected) >= n_pick:
            break

        # 尝试该列的最优分位
        val = q_data[QUANTILES[qi_primary]][ci]
        if 1 <= val <= 80 and val not in used_nums and val not in avoid_set:
            selected.append({
                'cell': f'q{QUANTILES[qi_primary]}×#{ci+1}',
                'number': val,
                'qi': qi_primary,
                'ci': ci,
            })
            used_nums.add(val)
            continue

        # 最优分位重复或被AVOID, 按高分位优先顺序尝试其他分位
        found = False
        for qi_alt in FALLBACK_QI_ORDER:
            if qi_alt == qi_primary:
                continue
            val_alt = q_data[QUANTILES[qi_alt]][ci]
            if 1 <= val_alt <= 80 and val_alt not in used_nums and val_alt not in avoid_set:
                selected.append({
                    'cell': f'q{QUANTILES[qi_alt]}×#{ci+1}',
                    'number': val_alt,
                    'qi': qi_alt,
                    'ci': ci,
                })
                used_nums.add(val_alt)
                found = True
                break

        if not found:
            pass  # 该列所有分位号码都重复或AVOID, 跳过

    return selected


def pick_numbers_20(date_str, avoid=None):
    """选20个不同号码"""
    return pick_numbers(date_str, n_pick=20, avoid=avoid)


def pick_allhit(date_str, n_pick=3):
    """
    单日全中选号 — 从最优固定格子读取号码

    基于203天穷举+WF稳定性优选的格子组合, 目标是最大化单日ALL-HIT概率:
      选3: 5.9% (每17天1次)  WF: 6.9%/4.9% (gap=2.0%)
      选4: 3.0% (每34天1次)
      选5: 1.0% (每101天1次)
    """
    if n_pick not in ALLHIT_CELLS:
        return None

    q_data = _load_we_matrix(date_str)
    if q_data is None:
        return None

    cells = ALLHIT_CELLS[n_pick]
    selected = []
    used_nums = set()

    for qi, ci in cells:
        val = q_data[QUANTILES[qi]][ci]
        val = max(1, min(80, val))
        if val not in used_nums:
            selected.append({
                'cell': f'q{QUANTILES[qi]}×#{ci+1}',
                'number': val,
                'qi': qi,
                'ci': ci,
            })
            used_nums.add(val)

    return selected if len(selected) >= n_pick else None


def pick_cross_model_allhit(date_str, n_pick=3):
    """
    跨模型融合全中选号 — 从不同模型的最优格子读取号码

    利用模型间互补性, 203天回测全中率显著高于单模型:
      选3: 8.4% (每12天, WF=9.9%/6.9%, Bonferroni p<0.001)
      选4: 4.4% (每23天)
    与WE单模型ALLHIT完全互补 (overlap=0), union=14.3% (每7天)
    """
    if n_pick not in CROSS_MODEL_ALLHIT:
        return None

    pf = PRED_DIR / date_str / "predictions.csv"
    if not pf.exists():
        return None

    import pandas as _pd
    preds = _pd.read_csv(pf)

    cells = CROSS_MODEL_ALLHIT[n_pick]
    selected = []
    used_nums = set()

    for model_name, qi, ci in cells:
        m_data = preds[preds['model'] == model_name]
        q_row = m_data[m_data['quantile'] == QUANTILES[qi]]
        if len(q_row) == 0:
            return None
        val = int(round(q_row.iloc[0][f'number_{ci+1}']))
        val = max(1, min(80, val))
        if val not in used_nums:
            selected.append({
                'cell': f'{model_name.split("[")[0][:6]}:q{QUANTILES[qi]}×#{ci+1}',
                'number': val,
                'model': model_name,
                'qi': qi,
                'ci': ci,
            })
            used_nums.add(val)

    return selected if len(selected) >= n_pick else None


def pick_cross_model_allhit_c(date_str, n_pick=3):
    """
    C组跨模型全中选号 — 与A∪B几乎不重叠的第三组

    203天回测: 17/203=8.4%, 与A∪B仅1天重叠, 新增16天
    A∪B∪C = 45/203 = 22.2% (每5天全中其中一组!)
    """
    if n_pick not in CROSS_MODEL_ALLHIT_C:
        return None

    pf = PRED_DIR / date_str / "predictions.csv"
    if not pf.exists():
        return None

    import pandas as _pd
    preds = _pd.read_csv(pf)

    cells = CROSS_MODEL_ALLHIT_C[n_pick]
    selected = []
    used_nums = set()

    for model_name, qi, ci in cells:
        m_data = preds[preds['model'] == model_name]
        q_row = m_data[m_data['quantile'] == QUANTILES[qi]]
        if len(q_row) == 0:
            return None
        val = int(round(q_row.iloc[0][f'number_{ci+1}']))
        val = max(1, min(80, val))
        if val not in used_nums:
            selected.append({
                'cell': f'{model_name.split("[")[0][:6]}:q{QUANTILES[qi]}×#{ci+1}',
                'number': val,
                'model': model_name,
                'qi': qi,
                'ci': ci,
            })
            used_nums.add(val)

    return selected if len(selected) >= n_pick else None


def pick_cross_model_allhit_d(date_str, n_pick=3):
    """
    D组跨模型全中选号 — 与A∪B∪C不重叠的第四组

    203天回测: 12/203=5.9%, 与A∪B∪C不重叠, 新增12天
    A∪B∪C∪D = 57/203 = 28.1% (每3.6天!)
    """
    if n_pick not in CROSS_MODEL_ALLHIT_D:
        return None

    pf = PRED_DIR / date_str / "predictions.csv"
    if not pf.exists():
        return None

    import pandas as _pd
    preds = _pd.read_csv(pf)

    cells = CROSS_MODEL_ALLHIT_D[n_pick]
    selected = []
    used_nums = set()

    for model_name, qi, ci in cells:
        m_data = preds[preds['model'] == model_name]
        q_row = m_data[m_data['quantile'] == QUANTILES[qi]]
        if len(q_row) == 0:
            return None
        val = int(round(q_row.iloc[0][f'number_{ci+1}']))
        val = max(1, min(80, val))
        if val not in used_nums:
            selected.append({
                'cell': f'{model_name.split("[")[0][:6]}:q{QUANTILES[qi]}×#{ci+1}',
                'number': val,
                'model': model_name,
                'qi': qi,
                'ci': ci,
            })
            used_nums.add(val)

    return selected if len(selected) >= n_pick else None


def _pick_cross_generic(date_str, cells_dict, n_pick=3):
    """通用跨模型picker — 从指定cells_dict读取"""
    if n_pick not in cells_dict:
        return None
    pf = PRED_DIR / date_str / "predictions.csv"
    if not pf.exists():
        return None
    import pandas as _pd
    preds = _pd.read_csv(pf)
    cells = cells_dict[n_pick]
    selected = []
    used_nums = set()
    for model_name, qi, ci in cells:
        m_data = preds[preds['model'] == model_name]
        q_row = m_data[m_data['quantile'] == QUANTILES[qi]]
        if len(q_row) == 0:
            return None
        val = int(round(q_row.iloc[0][f'number_{ci+1}']))
        val = max(1, min(80, val))
        if val not in used_nums:
            selected.append({
                'cell': f'{model_name.split("[")[0][:6]}:q{QUANTILES[qi]}×#{ci+1}',
                'number': val, 'model': model_name, 'qi': qi, 'ci': ci,
            })
            used_nums.add(val)
    return selected if len(selected) >= n_pick else None


def pick_cross_model_allhit_e(date_str, n_pick=3):
    """E组跨模型全中选号"""
    return _pick_cross_generic(date_str, CROSS_MODEL_ALLHIT_E, n_pick)


def pick_cross_model_allhit_f(date_str, n_pick=3):
    """F组跨模型全中选号"""
    return _pick_cross_generic(date_str, CROSS_MODEL_ALLHIT_F, n_pick)


def pick_cross_model_allhit_g(date_str, n_pick=3):
    """G组跨模型全中选号"""
    return _pick_cross_generic(date_str, CROSS_MODEL_ALLHIT_G, n_pick)

def pick_cross_model_allhit_h(date_str, n_pick=3):
    """H组跨模型全中选号"""
    return _pick_cross_generic(date_str, CROSS_MODEL_ALLHIT_H, n_pick)

def pick_cross_4a(date_str):
    """选4全中A组 (WF后半最优)"""
    return _pick_cross_generic(date_str, CROSS_MODEL_ALLHIT_4A, 4)

def pick_cross_4b(date_str):
    """选4全中B组"""
    return _pick_cross_generic(date_str, CROSS_MODEL_ALLHIT_4B, 4)

def pick_cross_5(date_str):
    """选5全中 (WF后半最优)"""
    return _pick_cross_generic(date_str, CROSS_MODEL_ALLHIT_5, 5)

def pick_cross_6(date_str):
    """选6全中 (WF后半最优, 边缘)"""
    return _pick_cross_generic(date_str, CROSS_MODEL_ALLHIT_6, 6)

def pick_pool_topN(date_str, N=10):
    """
    Pool-20投票法 — 20个高准确率cells投票取top-N号码

    204天回测(N=10): 10中10=0, 10中7=1(每102天), 10中5=18(每6天)
    204天回测(N=7):  7中7=0, 7中6=1(每102天), 7中4=15(每7天)
    """
    pf = PRED_DIR / date_str / "predictions.csv"
    if not pf.exists():
        return None

    import pandas as _pd
    from collections import Counter as _Counter
    preds = _pd.read_csv(pf)

    counter = _Counter()
    for model_name, qi, ci in POOL20_CELLS:
        m_data = preds[preds['model'] == model_name]
        q_row = m_data[m_data['quantile'] == QUANTILES[qi]]
        if len(q_row) == 0:
            continue
        val = int(round(q_row.iloc[0][f'number_{ci+1}']))
        val = max(1, min(80, val))
        counter[val] += 1

    # 取出现次数最多的N个号码
    top_n = [x[0] for x in counter.most_common(N)]
    if len(top_n) < N:
        return None
    return [{'number': v, 'votes': counter[v]} for v in top_n]


def pick_select10(date_str):
    """兼容旧接口: 选10号码"""
    return pick_pool_topN(date_str, N=10)


# ============================================================
# E48 位置模板池 (Position Template Replay, 2026-04-17)
# ============================================================
# 洞见: 格子位置有局部持续性 — 最近 25-50 期模板 lift 3-6× (尾部保住)
# 预算越小 (越近), lift 越强; 预算越大 (越远), 稀释到随机
# 60 天 × 25 budget 实测: N=9 B=25 lift 3.03× (¥3000/3939 来自 1 次 8/9 命中)
# ⚠ 小样本警告 — 需 150+ 天验证. 日报用作娱乐策略, 不做盈利承诺.

def _dedup_grid_and_map(date_str: str):
    """Return (9x20 raw grid, {num: (row, col)} first-occurrence dedup map).

    Returns None if WE matrix unavailable.
    """
    import numpy as _np
    we = _load_we_matrix(date_str)
    if we is None:
        return None
    raw = _np.zeros((9, 20), dtype=int)
    for qi, q in enumerate(QUANTILES):
        if q in we:
            for ci in range(20):
                raw[qi, ci] = we[q][ci]
    num_to_cell: dict[int, tuple[int, int]] = {}
    for r in range(9):
        for c in range(20):
            v = int(raw[r, c])
            if 1 <= v <= 80 and v not in num_to_cell:
                num_to_cell[v] = (r, c)
    return raw, num_to_cell


def _build_template_for_date(src_date: str, actual_nums: set[int], N: int):
    """Extract first-N (row,col) positions where drawn numbers appeared in src_date's dedup WE.
    Returns None if fewer than N positions found."""
    res = _dedup_grid_and_map(src_date)
    if res is None:
        return None
    _, num_to_cell = res
    positions = sorted(
        (num_to_cell[n] for n in actual_nums if n in num_to_cell),
        key=lambda p: (p[0], p[1]),
    )
    if len(positions) < N:
        return None
    return positions[:N]


def pick_calibrated_combo(target_date: str, budget: int = 25, N: int = 10,
                           df=None, target_cols=None,
                           cm_quantile: str = "0.8",
                           cm_threshold: int = 7):
    """E49 + E50 calibrated_combo: E48 position templates ∪ CM_q×_ge× calibrated signal.

    Default upgraded in E50 (2026-04-18): q0.6_ge8 → **q0.8_ge7** based on 150-day
    threshold sweep over 20 (q, ge) combinations:
      - q0.8_ge7: lift 1.18×, tail_lift 9.41× (5 jackpot hits in 3750 tickets) ★
      - q0.5_ge8: lift 1.16×, tail_lift 9.41× (5 hits) — equally good alternative
      - q0.6_ge8 (E49 baseline): lift 1.08×, tail_lift 7.53× (4 hits)

    Mechanism: CM_q0.8_ge7 captures upper-quantile predictions with ≥7 model
    consensus → high-confidence "ceiling" picks seed each template, position
    diversity fills remaining slots. Best balance of mean ≈ random + jackpot
    tail clump elevation.

    Args:
        target_date: YYYY-MM-DD
        budget: how many groups (default 25)
        N: numbers per group (default 10 = 选10)
        cm_quantile: "0.5"/"0.6"/"0.7"/"0.8" — quantile band
        cm_threshold: minimum cross-model count to qualify (default 7)
    Returns:
        List[{'source_date', 'numbers', 'cm_count'}] or None.
    """
    target_res = _dedup_grid_and_map(target_date)
    if target_res is None:
        return None
    target_raw, _ = target_res

    if df is None or target_cols is None:
        from Tools.accuracy_first_engine import load_data as _ld
        df, target_cols = _ld()
    from Tools.accuracy_first_engine import get_actual as _ga
    from kl8Forecasting.backtest_window import resolve_backtest_dates as _rbd

    # Extract CM signal from today's predictions (parameterized in E50)
    pred_path = PRED_DIR / target_date / "predictions.csv"
    cm_nums: set[int] = set()
    if pred_path.exists():
        try:
            import pandas as _pd
            from collections import Counter as _Counter
            preds = _pd.read_csv(pred_path)
            sub = preds[preds['quantile'] == cm_quantile]
            cnt = _Counter()
            for _, row in sub.iterrows():
                for c in [f'number_{i+1}' for i in range(20)]:
                    if c in row.index:
                        v = int(round(row[c]))
                        if 1 <= v <= 80:
                            cnt[v] += 1
            cm_nums = {n for n, c in cnt.items() if c >= cm_threshold}
        except Exception:
            pass

    # E48 position templates from past
    all_dates = _rbd(df, start_date="2025-08-16")
    past_dates = [d for d in all_dates if d < target_date]

    # FIX (2026-04-18): avoid 25 groups all sharing the same CM numbers.
    # Strategy: rotate which CM numbers are forced into each group based on
    # (a) total CM signal count and (b) per-group hash, so different groups
    # see different CM combinations. When CM count = 1, only inject into a
    # subset (~50%) of groups to diversify bets.
    cm_list = sorted(cm_nums)
    cm_size = len(cm_list)

    # How many CM nums per group?
    if cm_size == 0:
        cm_per_group = 0  # fallback to pure template
    elif cm_size >= N:
        cm_per_group = N  # all CM, no template needed
    else:
        # mix: ~25-40% of slots are CM, capped at cm_size
        cm_per_group = max(1, min(cm_size, max(N // 3, 1)))

    # Inclusion ratio: if CM is tiny (1-2), only force into ~50% of groups
    # to avoid all-25-share-1 problem
    if cm_size <= 2:
        cm_inject_freq = 2  # every 2nd group includes CM
    else:
        cm_inject_freq = 1  # every group includes some CM

    groups = []
    g_idx = 0
    for src in reversed(past_dates):
        if len(groups) >= budget:
            break
        actual = _ga(df, target_cols, src)
        if not actual:
            continue
        tmpl = _build_template_for_date(src, set(actual), N)
        if tmpl is None:
            continue
        # Read template numbers from today
        seen: set[int] = set()
        nums: list[int] = []
        for (r, c) in tmpl:
            v = int(target_raw[r, c])
            if 1 <= v <= 80 and v not in seen:
                seen.add(v)
                nums.append(v)
        if len(nums) < N:
            continue

        # Decide whether to inject CM in this group
        inject_cm = (g_idx % cm_inject_freq == 0) and cm_per_group > 0

        if inject_cm and cm_size > 0:
            # Rotate which CM nums to use (based on g_idx)
            if cm_size <= cm_per_group:
                cm_picked = list(cm_list)
            else:
                start = (g_idx * cm_per_group) % cm_size
                idx = [(start + i) % cm_size for i in range(cm_per_group)]
                cm_picked = sorted({cm_list[i] for i in idx})
            # Build group: CM nums first, then fill from template
            fill = [n for n in nums if n not in cm_picked][: N - len(cm_picked)]
            final = sorted(set(cm_picked + fill))
        else:
            # Pure template
            final = sorted(set(nums[:N]))
            cm_picked = []

        if len(final) >= N:
            groups.append({
                'source_date': src,
                'numbers': final[:N],
                'cm_count': len(set(final) & cm_nums),
            })
            g_idx += 1
    groups.reverse()  # chronological
    return groups


def pick_position_templates(target_date: str, budget: int = 25, N: int = 10,
                             df=None, target_cols=None):
    """E48: Generate `budget` groups of N numbers by applying recent historical
    position templates to today's WE matrix.

    Args:
        target_date: YYYY-MM-DD, the forecast date.
        budget: how many recent past templates to use (typically 25, 50, 100).
        N: numbers per group (10/9/8).
        df, target_cols: lottery data (loaded lazily if None).

    Returns:
        List of dicts: [{'source_date': str, 'numbers': list[int]}] of length up to budget,
        or None if target WE unavailable. Groups where template reads duplicate/invalid
        numbers are skipped.
    """
    from kl8Forecasting.backtest_window import resolve_backtest_dates as _rbd

    target_res = _dedup_grid_and_map(target_date)
    if target_res is None:
        return None
    target_raw, _ = target_res

    if df is None or target_cols is None:
        from Tools.accuracy_first_engine import load_data as _ld
        df, target_cols = _ld()
    from Tools.accuracy_first_engine import get_actual as _ga

    # Collect recent past dates (before target, with known actuals)
    all_dates = _rbd(df, start_date="2025-08-16")
    past_dates = [d for d in all_dates if d < target_date]
    # Walk back collecting valid templates
    templates: list[tuple[str, list[tuple[int, int]]]] = []
    for src in reversed(past_dates):
        if len(templates) >= budget:
            break
        actual = _ga(df, target_cols, src)
        if actual is None:
            continue
        tmpl = _build_template_for_date(src, set(actual), N)
        if tmpl is not None:
            templates.append((src, tmpl))
    # Reverse so oldest-in-budget first (chronological)
    templates.reverse()

    groups = []
    for src, tmpl in templates:
        nums_raw = [int(target_raw[r, c]) for (r, c) in tmpl]
        # Dedup within this group; skip if too few unique
        seen = set()
        nums = []
        for v in nums_raw:
            if 1 <= v <= 80 and v not in seen:
                seen.add(v)
                nums.append(v)
        if len(nums) >= N:
            groups.append({'source_date': src, 'numbers': sorted(nums[:N])})
    return groups


def pick_numbers_coverage(date_str, n_pick=20, avoid=None, already_hit=None):
    """
    Coverage-aware picker: 排除已命中号码, 最大化覆盖速度

    v2.1最优策略: Grid-20 + 排除已命中 → 10/10平均2.2天 (vs 标准3.9天)
    """
    combined_avoid = set(avoid) if avoid else set()
    if already_hit:
        combined_avoid |= set(already_hit)
    return pick_numbers(date_str, n_pick=n_pick, avoid=list(combined_avoid))


def get_annotated_matrix(date_str, actual_nums=None, picked_nums=None):
    """
    返回带标注的9×20 WE分位矩阵

    返回:
        {
            'matrix': {q: [20 ints]},
            'picked_cells': set of (qi, ci),
            'hit_cells': set of (qi, ci),
            'picked_nums': set,
            'hit_nums': set,
        }
    """
    q_data = _load_we_matrix(date_str)
    if q_data is None:
        return None

    picked_set = set(picked_nums) if picked_nums else set()
    actual_set = set(actual_nums) if actual_nums else set()

    picked_cells = set()
    hit_cells = set()

    for qi, q in enumerate(QUANTILES):
        for ci, val in enumerate(q_data[q]):
            if val in picked_set:
                picked_cells.add((qi, ci))
            if val in actual_set:
                hit_cells.add((qi, ci))

    return {
        'matrix': q_data,
        'picked_cells': picked_cells,
        'hit_cells': hit_cells,
        'picked_nums': picked_set,
        'hit_nums': picked_set & actual_set if actual_set else set(),
    }


def render_matrix_markdown(date_str, actual_nums=None, picked_nums=None):
    """
    渲染带标注的9×20 WE分位矩阵为Markdown表格

    标记:
        [XX] = Grid Pick (被选中的格子)
        *XX* = 命中 (号码出现在实际开奖中)
        [*XX*] = 选中 + 命中
    """
    ann = get_annotated_matrix(date_str, actual_nums, picked_nums)
    if ann is None:
        return None

    q_data = ann['matrix']
    lines = []

    # Header
    cols = ' | '.join(f'#{i+1:>2}' for i in range(20))
    lines.append(f'| 分位 | {cols} |')
    lines.append(f'|------|' + '|'.join(['-----'] * 20) + '|')

    for qi, q in enumerate(QUANTILES):
        cells = []
        for ci, val in enumerate(q_data[q]):
            is_pick = (qi, ci) in ann['picked_cells']
            is_hit = (qi, ci) in ann['hit_cells']
            vs = f'{val:02d}'
            if is_pick and is_hit:
                cells.append(f'[**{vs}**]')
            elif is_pick:
                cells.append(f'[{vs}]')
            elif is_hit:
                cells.append(f'*{vs}*')
            else:
                cells.append(f' {vs} ')
        row = ' | '.join(cells)
        lines.append(f'| {q}  | {row} |')

    lines.append('')
    lines.append('图例: `[XX]`=Grid Pick, `*XX*`=命中, `[**XX**]`=Pick+命中')

    return '\n'.join(lines)


def render_matrix_image(date_str, actual_nums=None, picked_nums=None,
                        picked_10=None, engine_top20=None, avoid=None,
                        save_path=None, title_extra=None):
    """
    渲染9×20 WE分位矩阵为高对比度PNG图像

    颜色方案:
        - 白色底: 普通格子
        - 蓝色边框: Grid Pick (被选中)
        - 红色底: 命中 (号码在实际开奖中)
        - 金色底+蓝框: Pick + 命中
        - 浅绿底: Grid-10 pick (前10高置信)
        - 浅灰底: AVOID号码
        - 数字标在格子中央
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    from matplotlib.font_manager import FontProperties
    # CJK font for Chinese text
    _cjk_font = FontProperties(family='Noto Sans CJK SC', size=10)
    _mono_font = FontProperties(family='monospace', size=10)

    ann = get_annotated_matrix(date_str, actual_nums, picked_nums)
    if ann is None:
        return None

    q_data = ann['matrix']
    picked_cells = ann['picked_cells']
    hit_cells = ann['hit_cells']
    picked_set = ann['picked_nums']
    actual_set = set(actual_nums) if actual_nums else set()
    pick10_set = set(picked_10) if picked_10 else set()
    top20_set = set(engine_top20) if engine_top20 else set()
    avoid_set = set(avoid) if avoid else set()

    nrows, ncols = 9, 20
    cell_w, cell_h = 1.8, 1.2
    fig_w = ncols * cell_w + 3.0
    fig_h = nrows * cell_h + 3.0

    fig, ax = plt.subplots(1, 1, figsize=(fig_w, fig_h), dpi=120)
    ax.set_xlim(-0.5, ncols * cell_w + 0.5)
    ax.set_ylim(-0.5, nrows * cell_h + 1.0)
    ax.set_aspect('equal')
    ax.axis('off')

    # Colors — high contrast scheme
    C_BG = '#FAFAFA'
    C_HIT = '#E53935'          # 鲜红 - 命中
    C_PICK_HIT = '#FFB300'     # 琥珀金 - pick+命中
    C_PICK10 = '#C8E6C9'       # 绿色 - Grid-10 pick (更饱和)
    C_PICK20 = '#BBDEFB'       # 蓝色 - Grid-20 pick
    C_AVOID = '#EEEEEE'        # 浅灰 - AVOID
    C_BORDER_PICK = '#1565C0'  # 深蓝边框 - pick
    C_BORDER_PICK10 = '#2E7D32' # 深绿边框 - Grid-10 pick
    C_BORDER_HIT = '#B71C1C'   # 深红边框 - hit
    C_BORDER_BOTH = '#E65100'  # 深橙边框 - both
    C_TEXT = '#212121'
    C_TEXT_HIT = '#FFFFFF'
    C_GRID = '#BDBDBD'

    # Stats counters
    grid10_hits = 0
    grid20_hits = 0
    matrix_hits = 0

    for qi in range(nrows):
        q = QUANTILES[qi]
        for ci in range(ncols):
            val = q_data[q][ci]
            x = ci * cell_w
            y = (nrows - 1 - qi) * cell_h

            is_pick = (qi, ci) in picked_cells
            is_hit = (qi, ci) in hit_cells
            is_pick10 = val in pick10_set
            is_top20 = val in top20_set
            is_avoid = val in avoid_set

            if is_hit:
                matrix_hits += 1

            # Determine cell color
            if is_pick and is_hit:
                fc = C_PICK_HIT
                ec = C_BORDER_BOTH
                lw = 3.5
                tc = C_TEXT
                if is_pick10:
                    grid10_hits += 1
                grid20_hits += 1
            elif is_pick:
                fc = C_PICK10 if is_pick10 else C_PICK20
                ec = C_BORDER_PICK10 if is_pick10 else C_BORDER_PICK
                lw = 2.5
                tc = C_TEXT
            elif is_hit:
                fc = C_HIT
                ec = C_BORDER_HIT
                lw = 2.0
                tc = C_TEXT_HIT
            elif is_avoid:
                fc = C_AVOID
                ec = C_GRID
                lw = 0.5
                tc = '#9E9E9E'
            else:
                fc = C_BG
                ec = C_GRID
                lw = 0.5
                tc = '#616161'

            rect = mpatches.FancyBboxPatch(
                (x + 0.05, y + 0.05), cell_w - 0.1, cell_h - 0.1,
                boxstyle="round,pad=0.05",
                facecolor=fc, edgecolor=ec, linewidth=lw
            )
            ax.add_patch(rect)

            # Number text
            fontsize = 12 if (is_pick or is_hit) else 10
            fontweight = 'bold' if (is_pick or is_hit) else 'normal'
            ax.text(x + cell_w / 2, y + cell_h / 2, str(val),
                    ha='center', va='center', fontsize=fontsize,
                    fontweight=fontweight, color=tc,
                    fontfamily='monospace')

    # Row labels (quantiles)
    for qi, q in enumerate(QUANTILES):
        y = (nrows - 1 - qi) * cell_h
        ax.text(-0.4, y + cell_h / 2, f'q{q}',
                ha='right', va='center', fontsize=9,
                fontweight='bold', fontfamily='monospace', color='#424242')

    # Column labels
    for ci in range(ncols):
        x = ci * cell_w
        ax.text(x + cell_w / 2, nrows * cell_h + 0.3, f'#{ci+1}',
                ha='center', va='bottom', fontsize=8,
                fontweight='bold', fontfamily='monospace', color='#616161')

    # Title
    title_parts = [f'{date_str}  WE Quantile Matrix']
    if actual_set:
        if pick10_set:
            title_parts.append(f'Grid-10: {grid10_hits}/{len(pick10_set)}')
        if picked_set:
            title_parts.append(f'Grid-20: {grid20_hits}/{len(picked_set)}')
        title_parts.append(f'Matrix hits: {matrix_hits}/180')
    if title_extra:
        title_parts.append(title_extra)

    ax.text(ncols * cell_w / 2, nrows * cell_h + 0.9,
            '  |  '.join(title_parts),
            ha='center', va='bottom', fontsize=12,
            fontweight='bold', color='#212121')

    # Legend
    legend_items = [
        (C_PICK10, C_BORDER_PICK10, 'Grid-10 Pick'),
        (C_PICK20, C_BORDER_PICK, 'Grid-20 Pick'),
        (C_HIT, C_BORDER_HIT, 'Hit (actual)'),
        (C_PICK_HIT, C_BORDER_BOTH, 'Pick + Hit'),
    ]
    if avoid_set:
        legend_items.append((C_AVOID, C_GRID, 'AVOID'))

    legend_y = -0.4
    legend_x_start = 0.5
    for i, (fc, ec, label) in enumerate(legend_items):
        lx = legend_x_start + i * (ncols * cell_w / len(legend_items))
        rect = mpatches.FancyBboxPatch(
            (lx, legend_y), 0.6, 0.4,
            boxstyle="round,pad=0.03",
            facecolor=fc, edgecolor=ec, linewidth=1.5
        )
        ax.add_patch(rect)
        ax.text(lx + 0.8, legend_y + 0.2, label,
                ha='left', va='center', fontsize=7.5, color='#424242')

    plt.tight_layout(pad=0.5)

    if save_path:
        fig.savefig(save_path, dpi=120, bbox_inches='tight',
                    facecolor='white', edgecolor='none')
        plt.close(fig)
        return str(save_path)
    else:
        plt.close(fig)
        return fig


def main():
    n_pick = 10
    date_str = None

    args = sys.argv[1:]
    for arg in args:
        if arg.startswith('--top'):
            continue
        elif arg.isdigit() and int(arg) <= 20:
            n_pick = int(arg)
        elif arg.startswith('2'):
            date_str = arg

    if '--top' in sys.argv:
        idx = sys.argv.index('--top')
        if idx + 1 < len(sys.argv):
            n_pick = int(sys.argv[idx + 1])

    if date_str is None:
        dates = sorted(d.name for d in PRED_DIR.iterdir()
                      if d.is_dir() and (d / 'predictions.csv').exists())
        date_str = dates[-1] if dates else None

    if not date_str:
        print("No predictions found")
        return

    print(f"WE Grid Picker v2.1 — {date_str} (Top-{n_pick})")
    print("=" * 50)

    # 尝试从daily_report.json读取AVOID
    report_path = PRED_DIR / date_str / "daily_report.json"
    avoid = None
    if report_path.exists():
        with open(report_path) as f:
            rdata = json.load(f)
        avoid = rdata.get('avoid')

    picks = pick_numbers(date_str, n_pick, avoid=avoid)
    if not picks:
        return

    print(f"\n{'#':>3} {'Cell':>14} {'Number':>8}")
    print("-" * 30)
    for i, p in enumerate(picks, 1):
        print(f"  {i:>2} {p['cell']:>14} → {p['number']:>4}")

    nums = sorted(p['number'] for p in picks)
    print(f"\nGrid-{n_pick} 选号: {nums}")
    print(f"共 {len(set(nums))} 个不同号码")


if __name__ == '__main__':
    main()
