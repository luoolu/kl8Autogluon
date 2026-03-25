#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
大乐透 (DLT) 选号引擎 v2.0 — DLT专属架构

前区: 从35个号码中选5个 (基线 5/35 = 14.3%)
后区: 从12个号码中选2个 (基线 2/12 = 16.7%)

v2.0 核心发现与设计 (与KL8根本不同):
  1. DLT号码是排序的(front_1<front_2<...<front_5)
     → 每个位置有固定数值范围: front_1均值6.2, front_5均值30.3
     → 模型的位置预测本身含结构信息, 不同于KL8的无序20位
  2. 后区位置分布极不对称:
     → back_1集中在1-5(74%), back_2集中在7-12(76.5%)
     → 后区应分位置分析, 不应展开为12号码池
  3. 后区优先(用户需求):
     → 后区中2个是保本的关键, 前区5个是利润来源
     → 引擎输出必须给出5+2完整号码
  4. 历史统计确认:
     → 前区: 简单策略均不显著(最佳频率法15.6%, p=0.13)
     → 后区: 简单策略全部低于基线
     → 可预测性极弱, 与KL8一致

引擎架构 (DLT专属):
  A. 前区: 位置级分位分析 → 每位置取中位/众数 → 跨模型共识筛选
  B. 后区: 分位矩阵加权 + 位置约束(back_1<back_2) → 高置信选号
  C. 输出: 必须给出5+2完整号码
"""

import os
import sys
import json
import argparse
import pandas as pd
import numpy as np
from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from scipy import stats as sp_stats

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = PROJECT_ROOT / "Data" / "dlt_data.csv"
PRED_DIR = PROJECT_ROOT / "Forecasted" / "dlt"

ENGINE_NAME = "DLT-AccuracyFirst"
ENGINE_VERSION = "v2.3"

# ============================================================
# 校准信号权重 (30期滚动推理回测, 2026-03-21)
# ============================================================
# 后区信号 (基线16.7%):
#   CQ_RecursiveTabular_ge5: 77.5% p<0.0001*** — 极强!
#   CQ_RecursiveTabular_ge6: 78.9% p<0.0001***
#   CM_q0.1_ge7: 38.7% p=0.0028**
#   CM_q0.1_ge5: 32.7% p=0.0035**
#   Top-3: 33.3% p=0.0001***
#
# 前区信号 (基线14.3%):
#   CQ_DirectTabular_ge4: 37.7% p<0.0001*** — 极强!
#   CQ_DirectTabular_ge5: 47.8% p=0.0001***
#   Top-3: 24.4% p=0.0145*
# ============================================================
BACK_CALIBRATED_SIGNALS = {
    'CQ_RecursiveTabular_ge5': +15.0,   # 77.5% p<0.0001
    'CQ_RecursiveTabular_ge6': +20.0,   # 78.9% p<0.0001
    'CQ_RecursiveTabular_ge7': +25.0,   # 80.0% p<0.0001
    'CM_q0.1_ge7': +8.0,               # 38.7% p=0.0028
    'CM_q0.1_ge5': +5.0,               # 32.7% p=0.0035
    'CM_q0.1_ge8': +10.0,              # 42.1% p=0.0079
    'CM_q0.6_ge4': +3.0,               # 28.3% p=0.0164
    'CM_q0.9_ge8': +6.0,               # 38.9% p=0.0206
}

FRONT_CALIBRATED_SIGNALS = {
    'CQ_DirectTabular_ge4': +10.0,      # 37.7% p<0.0001
    'CQ_DirectTabular_ge5': +15.0,      # 47.8% p=0.0001
}

# 模型质量权重 (基于首次leaderboard)
MODEL_QUALITY = {
    # 前区 (WQL排序): Chronos2 > WE=DeepAR > Chronos2SF > ChronosReg > TFT > DT > RT > SN
    'WeightedEnsemble': 1.3,
    'Chronos2': 1.3,
    'DeepAR': 1.2,
    'Chronos2SmallFineTuned': 1.1,
    'ChronosWithRegressor': 1.0,
    'TemporalFusionTransformer': 0.95,
    'DirectTabular': 0.85,
    'RecursiveTabular': 0.75,
    'SeasonalNaive': 0.5,
}

# 后区模型质量权重 (不同于前区!)
BACK_MODEL_QUALITY = {
    # 后区 (WQL排序): WE=TFT > RT > ChronosReg > Chronos2SF > Chronos2 > DeepAR > DT > SN
    'WeightedEnsemble': 1.4,
    'TemporalFusionTransformer': 1.4,
    'RecursiveTabular': 1.2,
    'ChronosWithRegressor': 1.0,
    'Chronos2SmallFineTuned': 0.9,
    'Chronos2': 0.85,
    'DeepAR': 0.8,
    'DirectTabular': 0.75,
    'SeasonalNaive': 0.4,
}


def get_model_weight(model_name, zone='front'):
    quality = MODEL_QUALITY if zone == 'front' else BACK_MODEL_QUALITY
    for key, weight in quality.items():
        if key in model_name:
            return weight
    return 1.0


# ── 数据加载 ──────────────────────────────────────────────

def load_data():
    df = pd.read_csv(DATA_FILE)
    df['date'] = pd.to_datetime(df['date'])
    df = df.sort_values('date').reset_index(drop=True)
    front_cols = [f'front_{i}' for i in range(1, 6)]
    back_cols = [f'back_{i}' for i in range(1, 3)]
    return df, front_cols, back_cols


def load_predictions_raw(date_str, zone='front'):
    pf = PRED_DIR / date_str / "predictions.csv"
    if not pf.exists():
        return None
    preds = pd.read_csv(pf)
    zone_preds = preds[preds['zone'] == zone]
    if zone_preds.empty:
        return None

    if zone == 'front':
        col_prefix, n_cols, num_range = 'front', 5, (1, 35)
    else:
        col_prefix, n_cols, num_range = 'back', 2, (1, 12)

    result = {}
    for _, row in zone_preds.iterrows():
        model = row['model']
        q = str(row['quantile'])
        positions = []
        for i in range(1, n_cols + 1):
            col_name = f'{col_prefix}_{i}'
            if col_name in row and pd.notna(row[col_name]):
                v = int(round(max(num_range[0], min(num_range[1], row[col_name]))))
                positions.append(v)
            else:
                positions.append(None)
        nums = set(v for v in positions if v is not None)
        if model not in result:
            result[model] = {}
        result[model][q] = {'positions': positions, 'set': nums}
    return result


# ── 前区分析: 位置级方法 (DLT专属) ──────────────────────

def analyze_front_positions(pred_raw):
    """
    前区位置级分析: 每个位置(1-5)收集所有模型×分位的预测值,
    分析中位数/众数/IQR, 提取高置信号码。

    核心洞见: front_1~5是排序的, 每位置数值范围不同,
    所以应该按位置分析, 而非展开为35号码池。
    """
    position_analysis = {}

    for pos in range(5):  # 0-indexed
        all_values = []
        weighted_values = []

        for model, quantiles in pred_raw.items():
            w = get_model_weight(model, 'front')
            for q, data in quantiles.items():
                if pos < len(data['positions']) and data['positions'][pos] is not None:
                    v = data['positions'][pos]
                    all_values.append(v)
                    weighted_values.extend([v] * int(w * 10))

        if not all_values:
            continue

        freq = Counter(all_values)
        median_val = int(round(np.median(all_values)))
        mode_val = freq.most_common(1)[0][0]
        mean_val = np.mean(all_values)
        iqr = np.percentile(all_values, 75) - np.percentile(all_values, 25)
        std = np.std(all_values)

        # 加权众数 (考虑模型质量)
        wfreq = Counter(weighted_values)
        weighted_mode = wfreq.most_common(1)[0][0]

        # Top-3 最高频号码
        top3 = [n for n, _ in freq.most_common(3)]

        position_analysis[pos + 1] = {
            'median': median_val,
            'mode': mode_val,
            'weighted_mode': weighted_mode,
            'mean': round(mean_val, 1),
            'iqr': round(iqr, 1),
            'std': round(std, 1),
            'top3': top3,
            'freq': dict(freq),
            'n_samples': len(all_values),
            'convergence': 'HIGH' if iqr <= 3 else 'MEDIUM' if iqr <= 6 else 'LOW',
        }

    return position_analysis


def select_front_numbers(position_analysis, pred_raw):
    """
    前区选号策略:
    1. 每位置取加权众数作为候选
    2. 交叉验证: 检查号码在跨模型共识中的表现
    3. 去重+排序约束(front_1 < front_2 < ... < front_5)
    """
    # 每位置候选
    position_candidates = {}
    for pos in range(1, 6):
        pa = position_analysis.get(pos, {})
        top3 = pa.get('top3', [])
        weighted_mode = pa.get('weighted_mode', pa.get('median', pos * 7))
        position_candidates[pos] = {
            'primary': weighted_mode,
            'alternatives': top3,
        }

    # 号码池评分 (跨模型共识 + 校准信号)
    number_scores = defaultdict(float)
    number_positions = defaultdict(set)  # 号码出现在哪些位置
    calibrated_hits = defaultdict(list)

    for model, quantiles in pred_raw.items():
        w = get_model_weight(model, 'front')
        for q, data in quantiles.items():
            for pos, v in enumerate(data['positions']):
                if v is not None and 1 <= v <= 35:
                    number_scores[v] += w
                    number_positions[v].add(pos + 1)

    # v2.1: 校准信号加分
    # CQ信号: 同一模型跨分位共识
    for model in pred_raw:
        num_counter = Counter()
        for q, data in pred_raw[model].items():
            for n in data['set']:
                if 1 <= n <= 35:
                    num_counter[n] += 1
        for sig_key, weight in FRONT_CALIBRATED_SIGNALS.items():
            if model.replace('WeightedEnsemble', '') == '' and 'WeightedEnsemble' not in sig_key:
                continue
            parts = sig_key.split('_ge')
            sig_model = sig_key.split('_')[1]  # e.g. "DirectTabular"
            threshold = int(parts[-1])
            if sig_model in model:
                for n, c in num_counter.items():
                    if c >= threshold:
                        number_scores[n] += weight
                        calibrated_hits[n].append(f'{sig_key}(+{weight:.0f})')

    # 选号: 每位置取最高频, 确保排序
    selected = []
    used = set()

    for pos in range(1, 6):
        pa = position_analysis.get(pos, {})
        candidates = pa.get('top3', [])

        # 按评分排序候选
        scored = [(n, number_scores.get(n, 0)) for n in candidates if n not in used]
        scored.sort(key=lambda x: -x[1])

        if scored:
            chosen = scored[0][0]
            # 排序约束: chosen必须大于前一个
            if selected and chosen <= selected[-1]:
                # 找下一个大于前一个的候选
                for n, s in scored:
                    if n > selected[-1]:
                        chosen = n
                        break
                else:
                    # 用中位数
                    chosen = pa.get('median', selected[-1] + 1)
                    if chosen <= selected[-1]:
                        chosen = selected[-1] + 1

            selected.append(chosen)
            used.add(chosen)
        else:
            fallback = pa.get('median', (selected[-1] + 1) if selected else pos * 7)
            if selected and fallback <= selected[-1]:
                fallback = selected[-1] + 1
            selected.append(min(35, fallback))

    return sorted(selected[:5]), number_scores, position_candidates


# ── 后区分析: 分位矩阵 + 位置约束 (DLT专属) ──────────────

def analyze_back_positions(pred_raw):
    """
    后区位置级分析:
    - back_1: 倾向小号(1-6, 占74%)
    - back_2: 倾向大号(7-12, 占76.5%)
    - 分开分析, 不混合
    """
    position_analysis = {}

    for pos in range(2):
        all_values = []

        for model, quantiles in pred_raw.items():
            w = get_model_weight(model, 'back')
            for q, data in quantiles.items():
                if pos < len(data['positions']) and data['positions'][pos] is not None:
                    v = data['positions'][pos]
                    all_values.append((v, w))

        if not all_values:
            continue

        # 加权频率
        weighted_freq = defaultdict(float)
        raw_freq = Counter()
        for v, w in all_values:
            weighted_freq[v] += w
            raw_freq[v] += 1

        vals = [v for v, _ in all_values]
        median_val = int(round(np.median(vals)))
        iqr = np.percentile(vals, 75) - np.percentile(vals, 25)

        # 加权Top-3
        sorted_weighted = sorted(weighted_freq.items(), key=lambda x: -x[1])
        top3_weighted = [(n, round(s, 1)) for n, s in sorted_weighted[:3]]

        position_analysis[pos + 1] = {
            'median': median_val,
            'iqr': round(iqr, 1),
            'top3_weighted': top3_weighted,
            'raw_freq': dict(raw_freq),
            'weighted_freq': dict(weighted_freq),
            'convergence': 'HIGH' if iqr <= 2 else 'MEDIUM' if iqr <= 4 else 'LOW',
        }

    return position_analysis


def select_back_numbers(back_analysis, pred_raw=None):
    """
    后区选号策略 v2.1:
    1. 位置级加权 + 校准信号(CQ_RT_ge5=77.5%)
    2. back_1: 小号位, back_2: 大号位
    3. 约束: back_1 < back_2
    """
    b1_analysis = back_analysis.get(1, {})
    b2_analysis = back_analysis.get(2, {})

    b1_top = b1_analysis.get('top3_weighted', [(6, 0)])
    b2_top = b2_analysis.get('top3_weighted', [(6, 0)])

    # v2.1: 校准信号加分 (CQ_RecursiveTabular是后区最强信号!)
    calibrated_boost = defaultdict(float)
    calibrated_details = defaultdict(list)
    if pred_raw:
        for model in pred_raw:
            num_counter = Counter()
            for q, data in pred_raw[model].items():
                for n in data['set']:
                    if 1 <= n <= 12:
                        num_counter[n] += 1
            for sig_key, weight in BACK_CALIBRATED_SIGNALS.items():
                if sig_key.startswith('CQ_'):
                    sig_model = sig_key.split('_')[1]
                    parts = sig_key.split('_ge')
                    threshold = int(parts[-1])
                    if sig_model in model:
                        for n, c in num_counter.items():
                            if c >= threshold:
                                calibrated_boost[n] += weight
                                calibrated_details[n].append(sig_key)

        # CM信号
        quantiles = set()
        for m in pred_raw:
            quantiles.update(pred_raw[m].keys())
        for q in quantiles:
            num_counter = Counter()
            for m in pred_raw:
                if q in pred_raw[m]:
                    for n in pred_raw[m][q]['set']:
                        num_counter[n] += 1
            for sig_key, weight in BACK_CALIBRATED_SIGNALS.items():
                if sig_key.startswith('CM_'):
                    parts = sig_key.split('_ge')
                    sig_q = sig_key.split('_')[1]  # e.g. q0.1
                    threshold = int(parts[-1])
                    if sig_q == f'q{q}':
                        for n, c in num_counter.items():
                            if c >= threshold:
                                calibrated_boost[n] += weight
                                calibrated_details[n].append(sig_key)

    # 综合评分: 位置加权 + 校准信号
    combined_scores = defaultdict(float)
    for pos_data in [b1_analysis, b2_analysis]:
        for n, s in pos_data.get('weighted_freq', {}).items():
            combined_scores[n] += s
    for n, boost in calibrated_boost.items():
        combined_scores[n] += boost

    # back_1: 取综合最高分(倾向1-6)
    b1_candidates = sorted(
        [(n, combined_scores.get(n, 0)) for n in range(1, 13)],
        key=lambda x: -x[1]
    )
    back_1 = b1_candidates[0][0]

    # back_2: 综合最高分 且 > back_1
    back_2 = None
    for n, s in b1_candidates:
        if n > back_1:
            back_2 = n
            break
    if back_2 is None:
        back_2 = min(12, back_1 + 1)

    return [back_1, back_2], b1_top, b2_top, calibrated_boost, calibrated_details


# ── 统计画像 ──────────────────────────────────────────────

def compute_stat_profile(df, target_date):
    """大乐透统计画像"""
    train = df[df['date'] < target_date]
    front_cols = [f'front_{i}' for i in range(1, 6)]
    back_cols = [f'back_{i}' for i in range(1, 3)]

    stat = {'n_periods': len(train)}
    if len(train) < 30:
        return stat

    last = train.iloc[-1]
    stat['last_front'] = sorted(int(last[c]) for c in front_cols)
    stat['last_back'] = sorted(int(last[c]) for c in back_cols)

    # 前区和值
    front_sums = [sum(int(row[c]) for c in front_cols) for _, row in train.tail(30).iterrows()]
    stat['front_sum_last'] = sum(stat['last_front'])
    stat['front_sum_mean'] = round(np.mean(front_sums), 1)

    # 前区遗漏
    overdue = {}
    for n in range(1, 36):
        gap = 0
        for idx in range(len(train) - 1, -1, -1):
            row_nums = set(int(train.iloc[idx][c]) for c in front_cols)
            if n in row_nums:
                break
            gap += 1
        overdue[n] = gap
    stat['front_overdue'] = overdue

    # 后区遗漏
    back_overdue = {}
    for n in range(1, 13):
        gap = 0
        for idx in range(len(train) - 1, -1, -1):
            row_nums = set(int(train.iloc[idx][c]) for c in back_cols)
            if n in row_nums:
                break
            gap += 1
        back_overdue[n] = gap
    stat['back_overdue'] = back_overdue

    return stat


# ── 报告生成 ──────────────────────────────────────────────

def generate_report(target_date, save=True):
    df, front_cols, back_cols = load_data()
    train_df = df[df['date'] < target_date]

    pred_front = load_predictions_raw(target_date, 'front')
    pred_back = load_predictions_raw(target_date, 'back')

    if pred_front is None and pred_back is None:
        print(f"ERROR: No predictions for {target_date}")
        return None

    stat = compute_stat_profile(df, target_date)

    report_lines = []
    report_data = {
        'date': target_date,
        'engine': ENGINE_NAME,
        'version': ENGINE_VERSION,
        'generated_at': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
    }

    def p(line=''):
        report_lines.append(line)
        print(line)

    p(f"# 大乐透 选号日报 {ENGINE_VERSION} — {target_date}")
    p()
    p(f"**Engine**: {ENGINE_NAME} {ENGINE_VERSION} (位置级分位分析 + 后区优先)")
    p(f"**数据**: {len(train_df)} 期")
    p()

    # ── 统计画像 ──
    p("## 1. 统计画像")
    p()
    if 'last_front' in stat:
        p(f"上期前区: {stat['last_front']} (和值 {stat['front_sum_last']}, 30期均值 {stat['front_sum_mean']})")
        p(f"上期后区: {stat['last_back']}")

        # 前区遗漏Top-5
        overdue = stat.get('front_overdue', {})
        overdue_top = sorted(overdue.items(), key=lambda x: -x[1])[:5]
        p(f"前区遗漏: {', '.join(f'#{n}({g}期)' for n, g in overdue_top)}")

        # 后区遗漏
        back_od = stat.get('back_overdue', {})
        back_od_top = sorted(back_od.items(), key=lambda x: -x[1])[:5]
        p(f"后区遗漏: {', '.join(f'#{n}({g}期)' for n, g in back_od_top)}")
    p()
    p("---")
    p()

    # ════════════════════════════════════════════
    # 后区优先 (Section 2)
    # ════════════════════════════════════════════
    if pred_back:
        p("## 2. 后区分析 (2/12, 基线16.7%) — 优先!")
        p()
        p("> 后区中2个是保本关键。位置约束: back_1 < back_2")
        p("> back_1 倾向小号(1-6占74%), back_2 倾向大号(7-12占76.5%)")
        p()

        back_analysis = analyze_back_positions(pred_back)
        back_selected, b1_top, b2_top, cal_boost, cal_details = select_back_numbers(back_analysis, pred_back)

        report_data['back'] = {
            'recommended': back_selected,
            'back_1_top3': b1_top,
            'back_2_top3': b2_top,
        }

        p(f"### 推荐后区: **{back_selected[0]:02d} + {back_selected[1]:02d}**")
        p()

        # v2.1: 校准信号命中
        if cal_boost:
            p("**校准信号命中 (30期回测验证):**")
            for n in sorted(cal_boost.keys(), key=lambda x: -cal_boost[x]):
                sigs = cal_details.get(n, [])
                unique_sigs = sorted(set(sigs))
                p(f"  #{n:02d}: +{cal_boost[n]:.0f}分 ← {', '.join(unique_sigs)}")
            p()

        # back_1 分析
        b1a = back_analysis.get(1, {})
        p(f"**back_1 (小号位):** 中位数={b1a.get('median', '-')}, IQR={b1a.get('iqr', '-')}, 收敛={b1a.get('convergence', '-')}")
        p(f"  加权Top-3: {b1_top}")
        if b1a.get('raw_freq'):
            p(f"  频率分布:")
            for n in range(1, 13):
                cnt = b1a['raw_freq'].get(n, 0)
                if cnt > 0:
                    bar = '#' * cnt
                    p(f"    #{n:2d}: {cnt:2d}次 {bar}")
        p()

        # back_2 分析
        b2a = back_analysis.get(2, {})
        p(f"**back_2 (大号位):** 中位数={b2a.get('median', '-')}, IQR={b2a.get('iqr', '-')}, 收敛={b2a.get('convergence', '-')}")
        p(f"  加权Top-3: {b2_top}")
        if b2a.get('raw_freq'):
            p(f"  频率分布:")
            for n in range(1, 13):
                cnt = b2a['raw_freq'].get(n, 0)
                if cnt > 0:
                    bar = '#' * cnt
                    p(f"    #{n:2d}: {cnt:2d}次 {bar}")
        p()

    # ════════════════════════════════════════════
    # 前区分析 (Section 3)
    # ════════════════════════════════════════════
    if pred_front:
        p("## 3. 前区分析 (5/35, 基线14.3%)")
        p()
        p("> 排序号码: front_1(均6.2) < front_2(均12.3) < front_3(均18.6) < front_4(均24.5) < front_5(均30.3)")
        p()

        front_analysis = analyze_front_positions(pred_front)
        front_selected, front_scores, front_candidates = select_front_numbers(front_analysis, pred_front)

        report_data['front'] = {
            'recommended': front_selected,
        }

        p(f"### 推荐前区: {' '.join(f'{n:02d}' for n in front_selected)}")
        p()

        # 位置级分析表
        p("### 位置级分位分析")
        p()
        p("| 位置 | 中位数 | 加权众数 | IQR | 收敛度 | Top-3 号码 |")
        p("|------|--------|---------|-----|--------|-----------|")
        for pos in range(1, 6):
            pa = front_analysis.get(pos, {})
            p(f"| front_{pos} | {pa.get('median', '-')} | {pa.get('weighted_mode', '-')} | "
              f"{pa.get('iqr', '-')} | {pa.get('convergence', '-')} | {pa.get('top3', [])} |")
        p()

        # 前区号码评分Top-10
        sorted_scores = sorted(front_scores.items(), key=lambda x: -x[1])
        p("### 前区号码评分 Top-10 (跨模型加权)")
        p()
        p("| 号码 | 加权分 | 出现位置 |")
        p("|------|--------|---------|")
        number_positions = defaultdict(set)
        for model, quantiles in pred_front.items():
            for q, data in quantiles.items():
                for pos, v in enumerate(data['positions']):
                    if v is not None:
                        number_positions[v].add(pos + 1)

        for n, s in sorted_scores[:10]:
            positions = sorted(number_positions.get(n, set()))
            p(f"| **{n:02d}** | {s:.1f} | pos {positions} |")
        p()

    # ════════════════════════════════════════════
    # 汇总
    # ════════════════════════════════════════════
    p("---")
    p()
    p("## 4. 最终推荐")
    p()
    front_rec = report_data.get('front', {}).get('recommended', [])
    back_rec = report_data.get('back', {}).get('recommended', [])
    p(f"**前区**: {' '.join(f'{n:02d}' for n in front_rec)}")
    p(f"**后区**: {' '.join(f'{n:02d}' for n in back_rec)}")
    p()
    p(f"### {' '.join(f'{n:02d}' for n in front_rec)} + {' '.join(f'{n:02d}' for n in back_rec)}")
    p()

    # ── Section 5: Grid Picks v2.0 ──
    p("## 5. Grid Picks v2.0 (前区WE + 后区跨模型)")
    p()
    sys.path.insert(0, str(PROJECT_ROOT))
    from Tools.dlt_grid_picker import pick_front_numbers as dlt_gp_pick, pick_front_allhit, pick_back_cross_model
    grid_picks = dlt_gp_pick(target_date)
    if grid_picks:
        p("### 前区Grid (WE)")
        p("| 格子 | 号码 |")
        p("|------|------|")
        for gp in grid_picks:
            p(f"| {gp['cell']} | **{gp['number']:02d}** |")
        gp_nums = sorted(gp['number'] for gp in grid_picks)
        p()

    # 前区全中选号
    ah_front = pick_front_allhit(target_date, 3)
    if ah_front:
        ah_f_nums = sorted(p_item['number'] for p_item in ah_front)
        ah_f_cells = ', '.join(p_item['cell'] for p_item in ah_front)
        p(f"### 前区全中 (ChrReg, 回测4.0%)")
        p(f"- 格子: {ah_f_cells}")
        p(f"- 号码: **{ah_f_nums}**")
        p()

    # 后区跨模型全中
    back_cross = pick_back_cross_model(target_date)
    if back_cross:
        bc_nums = sorted(p_item['number'] for p_item in back_cross)
        bc_cells = ', '.join(p_item['cell'] for p_item in back_cross)
        p(f"### 后区跨模型全中 (DAR+TFT, 回测6.9%)")
        p(f"- 格子: {bc_cells}")
        p(f"- 号码: **{bc_nums}**")
        p()
    else:
        bc_nums = back_rec

    if grid_picks:
        p(f"**Grid前区: {' '.join(f'{n:02d}' for n in gp_nums)}**")
        p(f"**Grid完整: {' '.join(f'{n:02d}' for n in gp_nums)} + {' '.join(f'{n:02d}' for n in back_rec)}**")
        if back_cross:
            p(f"**跨模型完整: {' '.join(f'{n:02d}' for n in gp_nums)} + {' '.join(f'{n:02d}' for n in bc_nums)}**")
        p()
        report_data['grid_picks'] = {
            'front_numbers': gp_nums,
            'back_numbers': back_rec,
            'cells': [gp['cell'] for gp in grid_picks],
        }
        if ah_front:
            report_data['front_allhit'] = ah_f_nums
        if back_cross:
            report_data['back_cross_model'] = bc_nums
    p()

    p("## 6. 风险与方法论")
    p()
    p("- 前区基线: 14.3% (5/35) | 后区基线: 16.7% (2/12)")
    p("- v2.3: 借鉴KL8 v5.1.0跨模型融合方法")
    p("- 后区跨模型 (DAR+TFT): 6.9%全中率 (vs 单模型最高5.9%)")
    p("- 前区101天样本不足, 跨模型无显著提升, 待数据积累")
    p("- 后区利用位置分布不对称性(back_1偏小, back_2偏大)")

    # 保存
    if save:
        out_dir = PRED_DIR / target_date
        os.makedirs(out_dir, exist_ok=True)

        report_path = out_dir / "PRECISION_REPORT.md"
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(report_lines))
        print(f"\n  Saved: {report_path}")

        json_path = out_dir / "daily_report.json"
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(report_data, f, indent=2, ensure_ascii=False)
        print(f"  Saved: {json_path}")

    return report_data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='大乐透选号引擎')
    parser.add_argument('--date', type=str, default=None, help='目标日期')
    args = parser.parse_args()

    if args.date:
        target = args.date
    else:
        dirs = sorted([
            d.name for d in PRED_DIR.iterdir()
            if d.is_dir() and d.name.startswith('2')
            and (d / 'predictions.csv').exists()
        ]) if PRED_DIR.exists() else []
        if not dirs:
            print("ERROR: No prediction directories found")
            sys.exit(1)
        target = dirs[-1]

    generate_report(target)
