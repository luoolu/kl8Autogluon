#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Prediction Signal Miner — 从predictions.csv中挖掘未利用的信号

15个候选信号的回测验证, Bonferroni校正(α=0.05/15=0.0033)

方向A: 位置级模型一致性 (3个)
方向B: 分位分布形状 (3个)
方向C: 模型对级信号 (2个)
方向D: 多日动量 (3个)
方向E: 预测内部结构 (2个)
方向F: 模型日级信心 (2个)
"""

import os
import sys
import json
import pandas as pd
import numpy as np
from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from scipy import stats as sp_stats
from itertools import combinations

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

DATA_FILE = PROJECT_ROOT / "Data" / "kl8_data.csv"
PRED_DIR = PROJECT_ROOT / "Forecasted" / "kl8"

BONFERRONI_ALPHA = 0.05 / 15  # 0.00333

# Reuse engine's prediction loader
from Tools.accuracy_first_engine import (
    load_predictions_raw, load_data, get_actual,
    compute_exact_hit_p_value, BACKTEST_BASELINE_HIT_RATE,
    get_model_weight,
)


def get_available_dates():
    """Get all dates with predictions.csv sorted chronologically."""
    dates = []
    for d in sorted(PRED_DIR.iterdir()):
        if d.is_dir() and (d / "predictions.csv").exists():
            dates.append(d.name)
    return sorted(dates)


# ============================================================
# 方向A: 位置级模型一致性
# ============================================================

def signal_A1_position_consensus(pred_raw):
    """
    A1: Position Consensus Score
    对每个位置i(0-19), 计算所有模型mean分位预测值的标准差
    低std=模型一致 → 该位置的中位预测值可信度高
    返回: {number: score} (高分=高一致性)
    """
    scores = {}
    # Collect mean predictions per position across models
    pos_values = defaultdict(list)  # {pos: [val1, val2, ...]}
    for model, q_data in pred_raw.items():
        if 'mean' in q_data:
            positions = q_data['mean']['positions']
            for i, v in enumerate(positions):
                if v is not None and 1 <= v <= 80:
                    pos_values[i].append(v)

    # For each position, compute std and median
    high_consensus_nums = Counter()
    for pos in range(20):
        vals = pos_values.get(pos, [])
        if len(vals) >= 3:
            std = np.std(vals)
            median = int(round(np.median(vals)))
            if 1 <= median <= 80:
                # Lower std = higher consensus → higher score
                # Invert: score = max(0, 5 - std)
                consensus_score = max(0, 5 - std)
                high_consensus_nums[median] += consensus_score

    return dict(high_consensus_nums)


def signal_A2_position_entropy(pred_raw):
    """
    A2: Position Entropy Weighting
    对每个位置, 计算跨模型预测值的熵 (归一化到1-80)
    低熵位置的预测值权重更高
    返回: {number: score}
    """
    scores = Counter()
    for pos in range(20):
        vals = []
        for model, q_data in pred_raw.items():
            if 'mean' in q_data:
                v = q_data['mean']['positions'][pos]
                if v is not None and 1 <= v <= 80:
                    vals.append(v)

        if len(vals) < 3:
            continue

        # Bin values into groups of 5 for entropy calculation
        bins = [0] * 16  # 16 bins of 5
        for v in vals:
            bins[min((v - 1) // 5, 15)] += 1
        total = sum(bins)
        if total == 0:
            continue
        probs = [b / total for b in bins if b > 0]
        entropy = -sum(p * np.log2(p) for p in probs)
        max_entropy = np.log2(len(probs)) if len(probs) > 1 else 1

        # Low entropy = high agreement
        norm_entropy = entropy / max_entropy if max_entropy > 0 else 1
        weight = max(0, 1 - norm_entropy)  # 0-1, higher = more agreement

        median = int(round(np.median(vals)))
        if 1 <= median <= 80:
            scores[median] += weight * len(vals)  # weight by model count too

    return dict(scores)


def signal_A3_boundary_consensus(pred_raw):
    """
    A3: Boundary Number Signal
    number_1(最小值)和number_20(最大值)跨模型的一致性
    如果多模型对边界位置高度一致, 边界附近号码更可信
    返回: {number: score}
    """
    scores = Counter()
    for boundary_pos in [0, 19]:  # position 0 (min) and 19 (max)
        vals = []
        for model, q_data in pred_raw.items():
            if 'mean' in q_data:
                v = q_data['mean']['positions'][boundary_pos]
                if v is not None and 1 <= v <= 80:
                    vals.append(v)

        if len(vals) < 3:
            continue

        std = np.std(vals)
        median = int(round(np.median(vals)))

        # Low std at boundary → boundary is well-defined
        if std <= 3 and 1 <= median <= 80:
            # Boost numbers near the boundary
            for n in range(max(1, median - 2), min(80, median + 2) + 1):
                scores[n] += max(0, 3 - std)

    return dict(scores)


# ============================================================
# 方向B: 分位分布形状
# ============================================================

def signal_B4_quantile_kurtosis(pred_raw):
    """
    B4: Quantile Kurtosis
    每个模型每个位置: 9个分位值的峰度
    高峰度=分位值高度集中(模型确信)
    返回: {number: score}
    """
    scores = Counter()
    for model, q_data in pred_raw.items():
        weight = get_model_weight(model)
        numeric_qs = {}
        for q_str, data in q_data.items():
            if q_str == 'mean':
                continue
            try:
                numeric_qs[float(q_str)] = data['positions']
            except ValueError:
                continue

        if len(numeric_qs) < 5:
            continue

        sorted_q = sorted(numeric_qs.keys())
        for pos in range(20):
            vals = []
            for q_level in sorted_q:
                v = numeric_qs[q_level][pos]
                if v is not None and 1 <= v <= 80:
                    vals.append(v)
            if len(vals) >= 5:
                kurt = sp_stats.kurtosis(vals, fisher=True)  # excess kurtosis
                median = int(round(np.median(vals)))
                if 1 <= median <= 80 and kurt > 0:
                    # High kurtosis = concentrated → confident
                    scores[median] += weight * min(kurt, 10)  # cap at 10

    return dict(scores)


def signal_B5_bimodal_detection(pred_raw):
    """
    B5: Bimodal Detection
    位置级: 检查分位值是否出现双峰 (Hartigan's dip test简化版)
    双峰 = 模型内部分裂 → 不可靠信号(负)
    返回: {number: score} (负分=双峰=不可靠)
    """
    scores = Counter()
    for model, q_data in pred_raw.items():
        weight = get_model_weight(model)
        numeric_qs = {}
        for q_str, data in q_data.items():
            if q_str == 'mean':
                continue
            try:
                numeric_qs[float(q_str)] = data['positions']
            except ValueError:
                continue

        if len(numeric_qs) < 7:
            continue

        sorted_q = sorted(numeric_qs.keys())
        for pos in range(20):
            vals = []
            for q_level in sorted_q:
                v = numeric_qs[q_level][pos]
                if v is not None:
                    vals.append(v)
            if len(vals) >= 7:
                # Simple bimodality check: gap between consecutive sorted values
                sorted_vals = sorted(vals)
                max_gap = max(sorted_vals[i + 1] - sorted_vals[i] for i in range(len(sorted_vals) - 1))
                total_range = sorted_vals[-1] - sorted_vals[0]
                if total_range > 0:
                    gap_ratio = max_gap / total_range
                    median = int(round(np.median(vals)))
                    if gap_ratio > 0.4 and 1 <= median <= 80:
                        # Large gap = bimodal → penalize
                        scores[median] -= weight * gap_ratio * 5

    return dict(scores)


def signal_B6_quantile_asymmetry(pred_raw):
    """
    B6: Quantile Asymmetry
    (q0.9-q0.5) vs (q0.5-q0.1) 的比值
    >1 = 上偏(高值更不确定), <1 = 下偏
    返回: {number: score} (偏向=不对称=可能有信息)
    """
    scores = Counter()
    for model, q_data in pred_raw.items():
        weight = get_model_weight(model)
        for pos in range(20):
            q01 = q09 = q05 = None
            if '0.1' in q_data:
                q01 = q_data['0.1']['positions'][pos]
            if '0.9' in q_data:
                q09 = q_data['0.9']['positions'][pos]
            if '0.5' in q_data:
                q05 = q_data['0.5']['positions'][pos]

            if all(v is not None for v in [q01, q05, q09]):
                upper = q09 - q05
                lower = q05 - q01
                if lower > 0:
                    asym = upper / lower
                    median = int(round(q05))
                    if 1 <= median <= 80:
                        # Strong asymmetry (either direction) might indicate directional confidence
                        if asym < 0.6:  # bottom-heavy → model confident about upper bound
                            scores[median] += weight * (1 - asym)
                        elif asym > 1.5:  # top-heavy → model confident about lower bound
                            scores[median] += weight * min(asym - 1, 2)

    return dict(scores)


# ============================================================
# 方向C: 模型对级信号
# ============================================================

def signal_C7_best_pair_intersection(pred_raw):
    """
    C7: Best Pair Intersection
    对关键分位(0.8, mean, 0.5), 找所有模型对交集
    返回: 特定高价值模型对交集中的号码

    Note: 最佳模型对在回测中确定, 这里先用Top-3质量模型对
    """
    # Top quality models
    top_models = ['DirectTabular', 'WeightedEnsemble', 'RecursiveTabular']
    scores = Counter()

    for q in ['0.8', 'mean', '0.5']:
        model_sets = {}
        for model in pred_raw:
            if q in pred_raw[model]:
                model_sets[model] = pred_raw[model][q]['set']

        # Find intersections of top model pairs
        for m1, m2 in combinations(top_models, 2):
            s1 = None
            s2 = None
            for mk in model_sets:
                if m1 in mk:
                    s1 = model_sets[mk]
                if m2 in mk:
                    s2 = model_sets[mk]
            if s1 is not None and s2 is not None:
                intersection = s1 & s2
                for n in intersection:
                    scores[n] += 1

    return dict(scores)


def signal_C8_ensemble_surplus(pred_raw):
    """
    C8: Ensemble Surplus
    WE预测但所有单模型mean都不预测的号码 → ensemble创造的合成信号
    返回: {number: score}
    """
    scores = {}
    we_set = set()
    single_union = set()

    for model, q_data in pred_raw.items():
        if 'mean' in q_data:
            nums = q_data['mean']['set']
            if 'WeightedEnsemble' in model:
                we_set = nums
            else:
                single_union |= nums

    surplus = we_set - single_union
    for n in surplus:
        scores[n] = 1.0

    return scores


# ============================================================
# 方向D: 多日动量
# ============================================================

def _load_daily_consensus(date_str, quantiles=('0.8', 'mean', '0.5')):
    """Load consensus count per number for a given date."""
    pred = load_predictions_raw(date_str)
    if pred is None:
        return None
    consensus = Counter()
    for q in quantiles:
        for model in pred:
            if q in pred[model]:
                for n in pred[model][q]['set']:
                    consensus[n] += 1
    return consensus


def signal_D9_three_day_trend(target_date, all_dates):
    """
    D9: 3-Day Trend
    连续3天共识递增的号码
    返回: {number: score}
    """
    target_dt = datetime.strptime(target_date, '%Y-%m-%d')
    # Find 3 previous dates
    prev_dates = []
    for days_back in range(1, 8):
        candidate = (target_dt - timedelta(days=days_back)).strftime('%Y-%m-%d')
        if candidate in all_dates:
            prev_dates.append(candidate)
        if len(prev_dates) >= 3:
            break

    if len(prev_dates) < 2:
        return {}

    # Load consensus for each date
    today_cons = _load_daily_consensus(target_date)
    if today_cons is None:
        return {}

    prev_cons = []
    for d in prev_dates:
        c = _load_daily_consensus(d)
        if c is not None:
            prev_cons.append(c)

    if len(prev_cons) < 2:
        return {}

    scores = {}
    for n in range(1, 81):
        vals = [today_cons.get(n, 0)]
        for c in prev_cons:
            vals.append(c.get(n, 0))
        # vals[0] = today, vals[1] = D-1, vals[2] = D-2, ...
        # Check if monotonically increasing (today > D-1 > D-2)
        if len(vals) >= 3 and vals[0] > vals[1] > vals[2]:
            scores[n] = vals[0] - vals[2]  # total increase
        elif len(vals) >= 3 and vals[0] > vals[1] and vals[0] > vals[2]:
            scores[n] = (vals[0] - vals[1]) * 0.5  # partial increase

    return scores


def signal_D10_consensus_acceleration(target_date, all_dates):
    """
    D10: Consensus Acceleration (delta of delta)
    今天共识增量 vs 昨天增量
    返回: {number: score}
    """
    target_dt = datetime.strptime(target_date, '%Y-%m-%d')
    prev_dates = []
    for days_back in range(1, 8):
        candidate = (target_dt - timedelta(days=days_back)).strftime('%Y-%m-%d')
        if candidate in all_dates:
            prev_dates.append(candidate)
        if len(prev_dates) >= 2:
            break

    if len(prev_dates) < 2:
        return {}

    today = _load_daily_consensus(target_date)
    d1 = _load_daily_consensus(prev_dates[0])
    d2 = _load_daily_consensus(prev_dates[1])
    if any(x is None for x in [today, d1, d2]):
        return {}

    scores = {}
    for n in range(1, 81):
        delta_today = today.get(n, 0) - d1.get(n, 0)
        delta_yesterday = d1.get(n, 0) - d2.get(n, 0)
        accel = delta_today - delta_yesterday
        if accel > 0:
            scores[n] = accel

    return scores


def signal_D11_prediction_volatility(target_date, all_dates):
    """
    D11: Prediction Volatility
    号码在过去5天的共识波动率
    低波动+高共识=稳定信号(正); 高波动=不稳定(负)
    返回: {number: score}
    """
    target_dt = datetime.strptime(target_date, '%Y-%m-%d')
    prev_dates = []
    for days_back in range(0, 10):
        candidate = (target_dt - timedelta(days=days_back)).strftime('%Y-%m-%d')
        if candidate in all_dates:
            prev_dates.append(candidate)
        if len(prev_dates) >= 5:
            break

    if len(prev_dates) < 3:
        return {}

    daily_cons = []
    for d in prev_dates:
        c = _load_daily_consensus(d)
        if c is not None:
            daily_cons.append(c)

    if len(daily_cons) < 3:
        return {}

    scores = {}
    for n in range(1, 81):
        vals = [c.get(n, 0) for c in daily_cons]
        mean_cons = np.mean(vals)
        std_cons = np.std(vals)
        if mean_cons > 5:  # Only for numbers with reasonable consensus
            # Low volatility + high consensus = stable signal
            stability = mean_cons / (std_cons + 1)
            scores[n] = stability

    return scores


# ============================================================
# 方向E: 预测内部结构
# ============================================================

def signal_E12_predicted_zone_imbalance(pred_raw):
    """
    E12: Predicted Zone Imbalance
    每个模型预测20个数的4区分布, 多模型一致的区域偏重
    返回: {number: score} (偏重区域中的号码加分)
    """
    zone_votes = np.zeros(4)
    n_models = 0
    for model, q_data in pred_raw.items():
        if 'mean' in q_data:
            nums = q_data['mean']['set']
            z_counts = [0, 0, 0, 0]
            for n in nums:
                if 1 <= n <= 80:
                    z_counts[(n - 1) // 20] += 1
            zone_votes += np.array(z_counts)
            n_models += 1

    if n_models == 0:
        return {}

    zone_avg = zone_votes / n_models
    expected = 5.0  # 20 numbers / 4 zones
    scores = {}
    for n in range(1, 81):
        z = (n - 1) // 20
        excess = zone_avg[z] - expected
        if abs(excess) > 0.5:
            scores[n] = excess  # positive = hot zone

    return scores


def signal_E13_predicted_consecutive(pred_raw):
    """
    E13: Predicted Consecutive Count
    多模型都预测了同一连续对(n, n+1)
    返回: {number: score}
    """
    pair_votes = Counter()
    for model, q_data in pred_raw.items():
        if 'mean' in q_data:
            nums = sorted(q_data['mean']['set'])
            for i in range(len(nums) - 1):
                if nums[i + 1] - nums[i] == 1:
                    pair_votes[(nums[i], nums[i + 1])] += 1

    scores = Counter()
    for (a, b), cnt in pair_votes.items():
        if cnt >= 3:  # at least 3 models predict this consecutive pair
            scores[a] += cnt
            scores[b] += cnt

    return dict(scores)


# ============================================================
# 方向F: 模型日级信心
# ============================================================

def signal_F14_day_level_confidence(pred_raw):
    """
    F14: Average Position IQR (Day-Level)
    当天所有位置的平均IQR → 模型整体信心
    返回: scalar (低=高信心, 高=低信心)
    Note: 这是日级信号, 不是号码级信号
    """
    iqrs = []
    for model, q_data in pred_raw.items():
        numeric_qs = {}
        for q_str, data in q_data.items():
            if q_str == 'mean':
                continue
            try:
                numeric_qs[float(q_str)] = data['positions']
            except ValueError:
                continue

        if len(numeric_qs) < 5:
            continue

        sorted_q = sorted(numeric_qs.keys())
        for pos in range(20):
            vals = []
            for q_level in sorted_q:
                v = numeric_qs[q_level][pos]
                if v is not None:
                    vals.append(v)
            if len(vals) >= 5:
                iqr = np.percentile(vals, 75) - np.percentile(vals, 25)
                iqrs.append(iqr)

    return np.mean(iqrs) if iqrs else 10.0  # default = uncertain


def signal_F15_model_disagreement(pred_raw):
    """
    F15: Model Disagreement Index
    当天各模型mean预测集合的平均Jaccard距离
    返回: scalar (高=分歧大, 低=一致)
    """
    model_sets = []
    for model, q_data in pred_raw.items():
        if 'mean' in q_data:
            model_sets.append(q_data['mean']['set'])

    if len(model_sets) < 2:
        return 0.5

    distances = []
    for s1, s2 in combinations(model_sets, 2):
        if s1 | s2:
            jaccard = 1 - len(s1 & s2) / len(s1 | s2)
            distances.append(jaccard)

    return np.mean(distances) if distances else 0.5


# ============================================================
# 回测框架
# ============================================================

def backtest_number_signal(signal_func, df, target_cols, all_dates, top_k=5,
                           needs_dates=False, label="signal"):
    """
    对号码级信号进行回测
    signal_func(pred_raw) → {number: score} 或
    signal_func(target_date, all_dates) → {number: score} (needs_dates=True)

    返回: {top_k: records, ...}
    """
    records = {k: [] for k in [5, 10]}
    date_set = set(all_dates)

    for date_str in all_dates:
        actual = get_actual(df, target_cols, date_str)
        if actual is None:
            continue

        if needs_dates:
            scores = signal_func(date_str, date_set)
        else:
            pred_raw = load_predictions_raw(date_str)
            if pred_raw is None:
                continue
            scores = signal_func(pred_raw)

        if not scores:
            continue

        sorted_nums = sorted(scores.items(), key=lambda x: -x[1])

        for k in [5, 10]:
            top_nums = set(n for n, _ in sorted_nums[:k])
            if top_nums:
                hits = len(actual & top_nums)
                records[k].append({
                    'date': date_str,
                    'pool': len(top_nums),
                    'hits': hits,
                    'prec': hits / len(top_nums),
                    'nums': sorted(top_nums),
                })

    return records


def backtest_day_signal(day_signal_func, df, target_cols, all_dates,
                        threshold_high=None, threshold_low=None, label="day_signal"):
    """
    对日级信号进行回测: 高信心日 vs 低信心日的S★+命中率对比
    day_signal_func(pred_raw) → scalar

    这里简化: 用引擎的Top-5作为代理
    """
    from Tools.accuracy_first_engine import hybrid_scoring, select_accuracy_first

    day_records = []
    for date_str in all_dates:
        actual = get_actual(df, target_cols, date_str)
        if actual is None:
            continue

        pred_raw = load_predictions_raw(date_str)
        if pred_raw is None:
            continue

        signal_val = day_signal_func(pred_raw)
        train_df = df[df['date'] < pd.Timestamp(date_str)]
        if len(train_df) < 100:
            continue

        sr = hybrid_scoring(pred_raw, train_df, target_cols, date_str)
        sel = select_accuracy_first(sr)

        s_star_nums = set(n for n, _, _, _ in sel.get('S_star', []))
        s_star_plus = s_star_nums | set(n for n, _, _, _ in sel.get('S_star_supplement', []))

        if s_star_plus:
            hits = len(actual & s_star_plus)
            day_records.append({
                'date': date_str,
                'signal_val': signal_val,
                'pool': len(s_star_plus),
                'hits': hits,
                'prec': hits / len(s_star_plus),
            })

    return day_records


def summarize_records(records, baseline=0.25):
    """Summarize backtest records with p-value."""
    if not records:
        return None
    total_pool = sum(r['pool'] for r in records)
    total_hits = sum(r['hits'] for r in records)
    prec = total_hits / total_pool if total_pool else 0
    p = compute_exact_hit_p_value(records)
    n_days = len(records)
    lift = (prec - baseline) / baseline * 100 if baseline else 0

    # Walk-Forward: first half vs second half
    mid = n_days // 2
    first_half = records[:mid]
    second_half = records[mid:]
    prec_1 = sum(r['hits'] for r in first_half) / sum(r['pool'] for r in first_half) if first_half else 0
    prec_2 = sum(r['hits'] for r in second_half) / sum(r['pool'] for r in second_half) if second_half else 0

    return {
        'days': n_days,
        'total_pool': total_pool,
        'total_hits': total_hits,
        'precision': prec,
        'lift_pct': lift,
        'p_value': p,
        'significant': p < BONFERRONI_ALPHA,
        'wf_first': prec_1,
        'wf_second': prec_2,
        'wf_stable': abs(prec_1 - prec_2) < 0.05,
    }


# ============================================================
# 主流程
# ============================================================

def main():
    print("=" * 80)
    print("Prediction Signal Miner — 15个候选信号回测")
    print(f"Bonferroni α = {BONFERRONI_ALPHA:.4f}")
    print("=" * 80)

    df, target_cols = load_data()
    all_dates = get_available_dates()
    print(f"\n可用预测日期: {len(all_dates)} 天 ({all_dates[0]} ~ {all_dates[-1]})")

    # ============================================================
    # Phase 1: 号码级信号回测
    # ============================================================
    number_signals = {
        'A1_pos_consensus': (signal_A1_position_consensus, False),
        'A2_pos_entropy': (signal_A2_position_entropy, False),
        'A3_boundary': (signal_A3_boundary_consensus, False),
        'B4_kurtosis': (signal_B4_quantile_kurtosis, False),
        'B5_bimodal': (signal_B5_bimodal_detection, False),
        'B6_asymmetry': (signal_B6_quantile_asymmetry, False),
        'C7_best_pair': (signal_C7_best_pair_intersection, False),
        'C8_ensemble_surplus': (signal_C8_ensemble_surplus, False),
        'D9_3day_trend': (signal_D9_three_day_trend, True),
        'D10_acceleration': (signal_D10_consensus_acceleration, True),
        'D11_volatility': (signal_D11_prediction_volatility, True),
        'E12_zone_imbal': (signal_E12_predicted_zone_imbalance, False),
        'E13_consec': (signal_E13_predicted_consecutive, False),
    }

    print(f"\n{'Signal':<25} {'K':>3} {'Days':>5} {'Pool':>6} {'Hits':>5} {'Prec':>7} "
          f"{'Lift':>7} {'p-value':>10} {'Sig':>5} {'WF1':>6} {'WF2':>6} {'Stable':>6}")
    print("-" * 110)

    results = {}
    for name, (func, needs_dates) in number_signals.items():
        if needs_dates:
            recs = backtest_number_signal(func, df, target_cols, all_dates,
                                          needs_dates=True, label=name)
        else:
            recs = backtest_number_signal(func, df, target_cols, all_dates,
                                          needs_dates=False, label=name)

        for k in [5, 10]:
            summary = summarize_records(recs[k])
            key = f"{name}_top{k}"
            results[key] = summary

            if summary:
                sig_mark = '***' if summary['p_value'] < 0.001 else '**' if summary['p_value'] < BONFERRONI_ALPHA else '*' if summary['p_value'] < 0.05 else ''
                stable_mark = 'Y' if summary['wf_stable'] else 'N'
                print(f"  {name:<23} {k:>3} {summary['days']:>5} {summary['total_pool']:>6} "
                      f"{summary['total_hits']:>5} {summary['precision']:>6.1%} "
                      f"{summary['lift_pct']:>+6.1f}% {summary['p_value']:>10.6f} "
                      f"{sig_mark:>5} {summary['wf_first']:>5.1%} {summary['wf_second']:>5.1%} "
                      f"{stable_mark:>6}")
            else:
                print(f"  {name:<23} {k:>3}   N/A")

    # ============================================================
    # Phase 2: 日级信号回测
    # ============================================================
    print(f"\n{'='*80}")
    print("日级信号: 高信心日 vs 低信心日的S★+命中率对比")
    print(f"{'='*80}")

    for day_label, day_func in [
        ('F14_day_confidence', signal_F14_day_level_confidence),
        ('F15_model_disagreement', signal_F15_model_disagreement),
    ]:
        day_records = backtest_day_signal(day_func, df, target_cols, all_dates, label=day_label)
        if not day_records:
            print(f"\n  {day_label}: 无数据")
            continue

        # Split by median
        vals = [r['signal_val'] for r in day_records]
        median_val = np.median(vals)

        # For F14 (confidence), LOW value = HIGH confidence
        # For F15 (disagreement), LOW value = HIGH agreement
        if 'confidence' in day_label:
            high_conf = [r for r in day_records if r['signal_val'] <= median_val]
            low_conf = [r for r in day_records if r['signal_val'] > median_val]
            split_label = f"IQR median={median_val:.1f} (low IQR=high confidence)"
        else:
            high_conf = [r for r in day_records if r['signal_val'] <= median_val]
            low_conf = [r for r in day_records if r['signal_val'] > median_val]
            split_label = f"Jaccard median={median_val:.3f} (low Jaccard=high agreement)"

        print(f"\n  {day_label}: {split_label}")

        for label_str, subset in [('High confidence', high_conf), ('Low confidence', low_conf)]:
            if subset:
                total_p = sum(r['pool'] for r in subset)
                total_h = sum(r['hits'] for r in subset)
                prec = total_h / total_p if total_p else 0
                p = compute_exact_hit_p_value(subset)
                print(f"    {label_str:>18}: {len(subset):>3} days, "
                      f"pool={total_p}, hits={total_h}, "
                      f"prec={prec:.1%}, p={p:.6f}")

        # Correlation with daily precision
        if len(day_records) >= 20:
            signal_vals = [r['signal_val'] for r in day_records]
            precs = [r['prec'] for r in day_records]
            corr, corr_p = sp_stats.pearsonr(signal_vals, precs)
            print(f"    Correlation with S★+ precision: r={corr:.3f}, p={corr_p:.4f}")

    # ============================================================
    # Phase 3: 独立性分析 (显著信号 vs S★+)
    # ============================================================
    significant_signals = {k: v for k, v in results.items() if v and v['p_value'] < 0.05}

    if significant_signals:
        print(f"\n{'='*80}")
        print(f"显著信号独立性分析 (p<0.05, {len(significant_signals)} signals)")
        print(f"{'='*80}")

        # Compute S★+ for comparison
        from Tools.accuracy_first_engine import hybrid_scoring, select_accuracy_first
        s_star_plus_days = {}
        for date_str in all_dates:
            actual = get_actual(df, target_cols, date_str)
            if actual is None:
                continue
            pred_raw = load_predictions_raw(date_str)
            if pred_raw is None:
                continue
            train_df = df[df['date'] < pd.Timestamp(date_str)]
            if len(train_df) < 100:
                continue
            sr = hybrid_scoring(pred_raw, train_df, target_cols, date_str)
            sel = select_accuracy_first(sr)
            s_star_nums = set(n for n, _, _, _ in sel.get('S_star', []))
            s_star_plus = s_star_nums | set(n for n, _, _, _ in sel.get('S_star_supplement', []))
            s_star_plus_days[date_str] = s_star_plus

        for sig_name, sig_summary in significant_signals.items():
            # Re-compute signal selections for Jaccard
            parts = sig_name.rsplit('_top', 1)
            base_name = parts[0]
            k = int(parts[1])
            func, needs_dates = number_signals.get(base_name, (None, None))
            if func is None:
                continue

            overlaps = []
            independent_hits = 0
            total_sig_hits = 0
            for date_str in all_dates:
                actual = get_actual(df, target_cols, date_str)
                if actual is None:
                    continue
                if needs_dates:
                    scores = func(date_str, set(all_dates))
                else:
                    pred_raw = load_predictions_raw(date_str)
                    if pred_raw is None:
                        continue
                    scores = func(pred_raw)
                if not scores:
                    continue

                sig_top = set(n for n, _ in sorted(scores.items(), key=lambda x: -x[1])[:k])
                ssp = s_star_plus_days.get(date_str, set())
                if sig_top and ssp:
                    jaccard = len(sig_top & ssp) / len(sig_top | ssp) if (sig_top | ssp) else 0
                    overlaps.append(jaccard)
                    # Independent hits: hit by signal but NOT by S★+
                    if actual:
                        sig_hits = actual & sig_top
                        ssp_hits = actual & ssp
                        total_sig_hits += len(sig_hits)
                        independent_hits += len(sig_hits - ssp_hits)

            if overlaps:
                avg_jaccard = np.mean(overlaps)
                independence = independent_hits / total_sig_hits if total_sig_hits else 0
                print(f"  {sig_name}: avg_Jaccard={avg_jaccard:.3f}, "
                      f"独立命中={independent_hits}/{total_sig_hits} ({independence:.0%})")

    # ============================================================
    # Summary
    # ============================================================
    print(f"\n{'='*80}")
    print("总结")
    print(f"{'='*80}")

    bonf_sig = {k: v for k, v in results.items() if v and v['significant']}
    nominal_sig = {k: v for k, v in results.items() if v and v['p_value'] < 0.05 and not v['significant']}
    falsified = {k: v for k, v in results.items() if v and v['p_value'] >= 0.05}

    print(f"\n  Bonferroni显著 (p<{BONFERRONI_ALPHA:.4f}): {len(bonf_sig)}")
    for k, v in sorted(bonf_sig.items(), key=lambda x: x[1]['p_value']):
        print(f"    {k}: {v['precision']:.1%} (p={v['p_value']:.6f})")

    print(f"\n  名义显著 (p<0.05但未过Bonferroni): {len(nominal_sig)}")
    for k, v in sorted(nominal_sig.items(), key=lambda x: x[1]['p_value']):
        print(f"    {k}: {v['precision']:.1%} (p={v['p_value']:.6f})")

    print(f"\n  证伪 (p≥0.05): {len(falsified)}")
    for k, v in sorted(falsified.items(), key=lambda x: -x[1]['p_value']):
        print(f"    {k}: {v['precision']:.1%} (p={v['p_value']:.4f})")

    print(f"\n  总计: {len(bonf_sig)} Bonferroni显著 / {len(nominal_sig)} 名义显著 / {len(falsified)} 证伪")
    print(f"  (共{len(results)} 个候选, {len(bonf_sig)+len(nominal_sig)+len(falsified)} 有结果)")


if __name__ == '__main__':
    main()
