#!/usr/bin/env python
# -*- coding: utf-8 -*-
# @Time    : 2026-01-31
# @Author  : AI Assistant
# @File    : kl8_quantile_fusion_analysis.py
# @Description: KL8彩票分位数融合分析系统
#               核心策略：分位数组合缩小范围 → 多模型融合 → 趋势/冷热号分析

import os
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from collections import Counter, defaultdict
from itertools import combinations
import warnings
warnings.filterwarnings('ignore')


# ============================================================================
# 第一部分：数据加载
# ============================================================================

def load_historical_data(data_path):
    """加载历史开奖数据"""
    df = pd.read_csv(data_path)
    df['date'] = pd.to_datetime(df['date'])
    num_cols = [f'num_{i}' for i in range(1, 21)]
    for col in num_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    return df[['issue', 'date'] + num_cols].copy()


def load_predictions(predictions_path):
    """加载预测数据"""
    return pd.read_csv(predictions_path)


def get_actual_numbers(df_row, num_cols):
    """获取某期的实际开奖号码"""
    return set(int(df_row[col]) for col in num_cols if pd.notna(df_row[col]))


# ============================================================================
# 第二部分：核心策略 - 分位数区间分析与缩小范围
# ============================================================================

def quantile_range_analysis(predictions_df):
    """
    核心策略1：分位数区间分析
    利用不同分位数预测值确定每个位置的可能范围

    原理：
    - 0.1分位 = 下限估计
    - 0.9分位 = 上限估计
    - 0.3-0.7分位 = 高置信区间
    - 多分位交叉验证缩小范围
    """
    print("\n" + "="*70)
    print("【核心策略1】分位数区间分析 - 缩小号码范围")
    print("="*70)

    pred_num_cols = [f'number_{i}' for i in range(1, 21)]
    models = predictions_df['model'].unique()

    # 1. 按位置分析分位数分布
    position_analysis = {}

    for pos_idx, col in enumerate(pred_num_cols, 1):
        pos_data = {
            'by_quantile': {},
            'by_model': {},
            'consensus_range': None
        }

        # 收集每个分位数下该位置的预测值
        for _, row in predictions_df.iterrows():
            model = row['model']
            quantile = row['quantile']
            val = row[col]

            if pd.notna(val):
                val = int(val)
                if 1 <= val <= 80:
                    if quantile not in pos_data['by_quantile']:
                        pos_data['by_quantile'][quantile] = []
                    pos_data['by_quantile'][quantile].append(val)

                    if model not in pos_data['by_model']:
                        pos_data['by_model'][model] = []
                    pos_data['by_model'][model].append(val)

        position_analysis[pos_idx] = pos_data

    # 2. 计算每个位置的置信区间
    print("\n1. 各位置分位数置信区间分析:")
    print(f"{'位置':<6}{'Q0.1(下界)':<12}{'Q0.3':<8}{'Q0.5(中位)':<12}{'Q0.7':<8}{'Q0.9(上界)':<12}{'置信范围':<15}")
    print("-" * 75)

    position_ranges = {}
    key_quantiles = ['0.1', '0.3', '0.5', '0.7', '0.9']

    for pos_idx in range(1, 21):
        pos_data = position_analysis[pos_idx]

        # 计算各分位数的中位数
        quantile_medians = {}
        for q in key_quantiles:
            if q in pos_data['by_quantile']:
                vals = pos_data['by_quantile'][q]
                quantile_medians[q] = int(np.median(vals))
            elif 'mean' in pos_data['by_quantile']:
                vals = pos_data['by_quantile']['mean']
                quantile_medians[q] = int(np.median(vals))

        # 置信范围 = Q0.3 到 Q0.7 (高置信区间)
        q_low = quantile_medians.get('0.3', quantile_medians.get('0.1', 0))
        q_high = quantile_medians.get('0.7', quantile_medians.get('0.9', 80))

        position_ranges[pos_idx] = {
            'lower_bound': quantile_medians.get('0.1', 1),
            'q30': q_low,
            'median': quantile_medians.get('0.5', (q_low + q_high) // 2),
            'q70': q_high,
            'upper_bound': quantile_medians.get('0.9', 80),
            'confidence_range': (q_low, q_high)
        }

        r = position_ranges[pos_idx]
        print(f"{pos_idx:>4}   {r['lower_bound']:>6}       {r['q30']:>4}    {r['median']:>6}       {r['q70']:>4}    {r['upper_bound']:>6}       [{r['q30']}-{r['q70']}]")

    return position_analysis, position_ranges


def quantile_consensus_numbers(predictions_df, position_ranges):
    """
    核心策略2：分位数共识号码提取
    找出在多个分位数预测中都出现的号码
    """
    print("\n" + "="*70)
    print("【核心策略2】分位数共识分析 - 跨分位验证")
    print("="*70)

    pred_num_cols = [f'number_{i}' for i in range(1, 21)]

    # 1. 统计每个号码在不同分位数中的出现次数
    quantile_support = defaultdict(lambda: defaultdict(int))

    for _, row in predictions_df.iterrows():
        quantile = row['quantile']
        for col in pred_num_cols:
            if pd.notna(row[col]):
                val = int(row[col])
                if 1 <= val <= 80:
                    quantile_support[val][quantile] += 1

    # 2. 分析各号码的分位数覆盖情况
    key_quantiles = ['0.1', '0.2', '0.3', '0.4', '0.5', '0.6', '0.7', '0.8', '0.9', 'mean']
    core_quantiles = ['0.3', '0.4', '0.5', '0.6', '0.7']  # 核心分位区间

    number_scores = {}
    for num in range(1, 81):
        qs = quantile_support[num]

        # 核心分位覆盖度 (0.3-0.7)
        core_coverage = sum(1 for q in core_quantiles if qs.get(q, 0) > 0)

        # 全分位覆盖度
        total_coverage = sum(1 for q in key_quantiles if qs.get(q, 0) > 0)

        # 核心分位出现次数
        core_count = sum(qs.get(q, 0) for q in core_quantiles)

        # 总出现次数
        total_count = sum(qs.values())

        number_scores[num] = {
            'core_coverage': core_coverage,
            'total_coverage': total_coverage,
            'core_count': core_count,
            'total_count': total_count,
            'quantile_detail': dict(qs)
        }

    # 3. 按核心分位覆盖度排序
    sorted_by_core = sorted(number_scores.items(),
                            key=lambda x: (x[1]['core_coverage'], x[1]['core_count']),
                            reverse=True)

    print("\n1. 核心分位区间(0.3-0.7)高覆盖号码:")
    print(f"{'排名':<4}{'号码':<6}{'核心覆盖':<10}{'核心出现':<10}{'全分位覆盖':<12}{'总出现':<8}")
    print("-" * 55)

    consensus_numbers = []
    for i, (num, data) in enumerate(sorted_by_core[:30], 1):
        consensus_numbers.append(num)
        marker = "★" if data['core_coverage'] >= 4 else ""
        print(f"{i:>2}   {num:>2} {marker:<3}{data['core_coverage']:>6}      {data['core_count']:>6}      "
              f"{data['total_coverage']:>8}       {data['total_count']:>6}")

    # 4. 找出"稳定号码" - 在核心分位中全覆盖
    stable_numbers = [num for num, data in number_scores.items()
                      if data['core_coverage'] >= 4]

    print(f"\n⚡ 稳定号码 (核心分位≥4覆盖): {sorted(stable_numbers)}")
    print(f"   共 {len(stable_numbers)} 个号码")

    return number_scores, consensus_numbers, stable_numbers


def quantile_combination_optimization(predictions_df, position_ranges):
    """
    核心策略3：分位数组合优化
    找出最优分位数组合，缩小号码分布范围
    """
    print("\n" + "="*70)
    print("【核心策略3】分位数组合优化")
    print("="*70)

    pred_num_cols = [f'number_{i}' for i in range(1, 21)]

    # 1. 分析各分位数预测的号码集特征
    quantile_sets = defaultdict(set)

    for _, row in predictions_df.iterrows():
        quantile = str(row['quantile'])
        for col in pred_num_cols:
            if pd.notna(row[col]):
                val = int(row[col])
                if 1 <= val <= 80:
                    quantile_sets[quantile].add(val)

    print("\n1. 各分位数号码集大小:")
    for q in sorted(quantile_sets.keys()):
        print(f"   分位数 {q}: {len(quantile_sets[q])} 个号码")

    # 2. 分位数交集分析 - 缩小范围
    core_quantiles = ['0.3', '0.4', '0.5', '0.6', '0.7']
    available_core = [q for q in core_quantiles if q in quantile_sets]

    if len(available_core) >= 2:
        # 核心分位交集
        core_intersection = quantile_sets[available_core[0]]
        for q in available_core[1:]:
            core_intersection = core_intersection & quantile_sets[q]

        print(f"\n2. 核心分位(0.3-0.7)交集: {len(core_intersection)} 个号码")
        print(f"   号码: {sorted(core_intersection)}")
    else:
        core_intersection = set()

    # 3. 扩展分位交集 (0.2-0.8)
    extended_quantiles = ['0.2', '0.3', '0.4', '0.5', '0.6', '0.7', '0.8']
    available_extended = [q for q in extended_quantiles if q in quantile_sets]

    if len(available_extended) >= 3:
        # 至少在3个分位中都出现的号码
        number_in_quantiles = defaultdict(int)
        for q in available_extended:
            for num in quantile_sets[q]:
                number_in_quantiles[num] += 1

        extended_consensus = {num for num, count in number_in_quantiles.items()
                             if count >= len(available_extended) * 0.6}

        print(f"\n3. 扩展分位(0.2-0.8)高频号码 (≥60%分位覆盖): {len(extended_consensus)} 个")
        print(f"   号码: {sorted(extended_consensus)}")
    else:
        extended_consensus = set()

    # 4. 分位数跨度分析 - 找出稳定预测的位置号码
    print("\n4. 位置稳定性分析 (跨分位预测稳定的位置):")

    stable_positions = {}
    for pos_idx in range(1, 21):
        col = f'number_{pos_idx}'
        pos_vals = []

        for _, row in predictions_df.iterrows():
            if pd.notna(row[col]):
                val = int(row[col])
                if 1 <= val <= 80:
                    pos_vals.append(val)

        if pos_vals:
            std = np.std(pos_vals)
            mean = np.mean(pos_vals)
            cv = std / mean if mean > 0 else 999  # 变异系数

            stable_positions[pos_idx] = {
                'mean': round(mean),
                'std': round(std, 2),
                'cv': round(cv, 3),
                'min': min(pos_vals),
                'max': max(pos_vals),
                'range': max(pos_vals) - min(pos_vals)
            }

    # 找出稳定位置 (变异系数低)
    sorted_by_stability = sorted(stable_positions.items(), key=lambda x: x[1]['cv'])

    print(f"{'位置':<6}{'均值':<8}{'标准差':<8}{'变异系数':<10}{'范围':<10}")
    print("-" * 45)
    for pos, data in sorted_by_stability[:10]:
        stable_marker = "★" if data['cv'] < 0.15 else ""
        print(f"{pos:>4}   {data['mean']:>4}    {data['std']:>5}    {data['cv']:>7}    [{data['min']}-{data['max']}] {stable_marker}")

    return {
        'quantile_sets': quantile_sets,
        'core_intersection': core_intersection,
        'extended_consensus': extended_consensus,
        'stable_positions': stable_positions
    }


# ============================================================================
# 第三部分：多模型融合分析
# ============================================================================

def multi_model_fusion(predictions_df):
    """
    多模型融合分析
    找出多个模型共同预测的号码
    """
    print("\n" + "="*70)
    print("【核心策略4】多模型融合分析")
    print("="*70)

    pred_num_cols = [f'number_{i}' for i in range(1, 21)]
    models = predictions_df['model'].unique()

    print(f"\n模型列表: {list(models)}")
    print(f"共 {len(models)} 个模型")

    # 1. 每个模型的预测号码集 (使用0.5分位或mean)
    model_predictions = {}

    for model in models:
        model_df = predictions_df[predictions_df['model'] == model]

        # 优先使用0.5分位，否则用mean
        preferred_quantiles = ['0.5', 'mean', '0.4', '0.6']
        model_nums = set()

        for q in preferred_quantiles:
            q_df = model_df[model_df['quantile'] == q]
            if len(q_df) > 0:
                for _, row in q_df.iterrows():
                    for col in pred_num_cols:
                        if pd.notna(row[col]):
                            val = int(row[col])
                            if 1 <= val <= 80:
                                model_nums.add(val)
                break

        model_predictions[model] = model_nums

    # 2. 统计每个号码被多少个模型预测
    model_support = Counter()
    for model, nums in model_predictions.items():
        for num in nums:
            model_support[num] += 1

    print("\n1. 号码的多模型支持度:")
    print(f"{'号码':<6}{'模型数':<8}{'支持率':<10}")
    print("-" * 25)

    for num, count in model_support.most_common(20):
        rate = count / len(models) * 100
        marker = "★★★" if count >= len(models) * 0.8 else ("★★" if count >= len(models) * 0.6 else ("★" if count >= len(models) * 0.4 else ""))
        print(f"{num:>4}    {count:>4}     {rate:>5.1f}%   {marker}")

    # 3. 找出高共识号码
    high_consensus = [num for num, count in model_support.items()
                      if count >= len(models) * 0.6]
    medium_consensus = [num for num, count in model_support.items()
                        if count >= len(models) * 0.4]

    print(f"\n⚡ 高共识号码 (≥60%模型支持): {sorted(high_consensus)}")
    print(f"   中共识号码 (≥40%模型支持): {sorted(medium_consensus)}")

    # 4. 模型间相似度分析
    print("\n2. 模型预测相似度矩阵 (Jaccard):")

    model_list = list(models)[:6]  # 只显示前6个

    print(f"{'模型':<20}", end="")
    for m in model_list:
        print(f"{m[:8]:<10}", end="")
    print()

    for m1 in model_list:
        print(f"{m1:<20}", end="")
        for m2 in model_list:
            s1, s2 = model_predictions.get(m1, set()), model_predictions.get(m2, set())
            if s1 and s2:
                jaccard = len(s1 & s2) / len(s1 | s2)
                print(f"{jaccard:.2f}      ", end="")
            else:
                print("N/A       ", end="")
        print()

    return {
        'model_predictions': model_predictions,
        'model_support': model_support,
        'high_consensus': high_consensus,
        'medium_consensus': medium_consensus
    }


# ============================================================================
# 第四部分：趋势与冷热号分析（辅助策略）
# ============================================================================

def trend_hot_cold_analysis(history_df, num_cols, predictions_df):
    """
    趋势与冷热号分析（辅助策略）
    在分位数/模型筛选后的号码池中进一步优化
    """
    print("\n" + "="*70)
    print("【辅助策略】趋势与冷热号分析")
    print("="*70)

    pred_num_cols = [f'number_{i}' for i in range(1, 21)]

    # 1. 计算不同周期的热号
    periods = [7, 15, 30, 50]
    period_hot = {}

    for period in periods:
        recent_df = history_df.tail(period)
        numbers = []
        for col in num_cols:
            numbers.extend(recent_df[col].dropna().astype(int).tolist())
        freq = Counter(numbers)
        period_hot[period] = freq

    print("\n1. 各周期热号分析:")
    for period in periods:
        freq = period_hot[period]
        top_10 = [num for num, _ in freq.most_common(10)]
        print(f"   近{period:2d}期热号 Top10: {top_10}")

    # 2. 趋势分析 - 近期热度上升的号码
    print("\n2. 趋势分析 (热度变化):")

    trend_scores = {}
    for num in range(1, 81):
        freq_7 = period_hot[7].get(num, 0)
        freq_15 = period_hot[15].get(num, 0)
        freq_30 = period_hot[30].get(num, 0)

        # 归一化
        norm_7 = freq_7 / 7 * 10  # 转换为每10期频率
        norm_15 = freq_15 / 15 * 10
        norm_30 = freq_30 / 30 * 10

        # 趋势 = 短期频率 vs 长期频率
        if norm_30 > 0:
            trend = (norm_7 - norm_30) / norm_30
        else:
            trend = norm_7

        trend_scores[num] = {
            'freq_7': freq_7,
            'freq_15': freq_15,
            'freq_30': freq_30,
            'trend': trend
        }

    # 热度上升的号码
    rising = sorted([(num, data) for num, data in trend_scores.items()
                     if data['trend'] > 0.3 and data['freq_7'] > 0],
                    key=lambda x: -x[1]['trend'])[:15]

    # 热度下降的号码
    falling = sorted([(num, data) for num, data in trend_scores.items()
                      if data['trend'] < -0.3 and data['freq_30'] > 2],
                     key=lambda x: x[1]['trend'])[:10]

    print("   ↑ 热度上升号码:")
    for num, data in rising[:10]:
        print(f"      {num:2d}: 近7期{data['freq_7']}次, 近30期{data['freq_30']}次, 趋势+{data['trend']:.1%}")

    print("\n   ↓ 热度下降号码:")
    for num, data in falling[:5]:
        print(f"      {num:2d}: 近7期{data['freq_7']}次, 近30期{data['freq_30']}次, 趋势{data['trend']:.1%}")

    # 3. 遗漏分析
    print("\n3. 遗漏值分析:")

    missing_periods = {}
    for num in range(1, 81):
        for idx in range(len(history_df) - 1, -1, -1):
            row_nums = get_actual_numbers(history_df.iloc[idx], num_cols)
            if num in row_nums:
                missing_periods[num] = len(history_df) - 1 - idx
                break
        if num not in missing_periods:
            missing_periods[num] = len(history_df)

    # 高遗漏号码
    high_missing = sorted([(num, m) for num, m in missing_periods.items()],
                          key=lambda x: -x[1])[:15]

    print("   高遗漏号码 (可能回补):")
    for num, miss in high_missing[:10]:
        print(f"      {num:2d}: 遗漏{miss}期")

    # 4. 模型预测中的冷号
    predicted_numbers = set()
    for _, row in predictions_df.iterrows():
        for col in pred_num_cols:
            if pd.notna(row[col]):
                val = int(row[col])
                if 1 <= val <= 80:
                    predicted_numbers.add(val)

    # 模型预测的高遗漏号码 - 变盘信号
    reversal_signals = [(num, miss) for num, miss in high_missing
                        if num in predicted_numbers and miss > 5]

    if reversal_signals:
        print("\n   ⚡ 变盘信号 (高遗漏 + 模型预测):")
        for num, miss in reversal_signals[:8]:
            print(f"      {num:2d}: 遗漏{miss}期, 模型已捕捉")

    return {
        'period_hot': period_hot,
        'trend_scores': trend_scores,
        'rising': rising,
        'falling': falling,
        'missing_periods': missing_periods,
        'reversal_signals': reversal_signals
    }


# ============================================================================
# 第五部分：综合评分系统
# ============================================================================

def comprehensive_scoring_v2(quantile_scores, stable_numbers, quantile_opt,
                             model_fusion, trend_analysis,
                             history_df, predictions_df, num_cols):
    """
    综合评分系统 v2
    优先级：分位数共识 > 多模型融合 > 趋势/冷热分析
    """
    print("\n" + "="*70)
    print("【综合评分系统】分位数优先的多维度融合")
    print("="*70)

    pred_num_cols = [f'number_{i}' for i in range(1, 21)]

    # 权重配置 - 分位数优先
    weights = {
        'quantile_core': 0.30,      # 核心分位覆盖
        'quantile_stable': 0.15,    # 分位稳定性
        'model_consensus': 0.25,    # 多模型共识
        'trend': 0.15,              # 趋势热度
        'reversal': 0.10,           # 遗漏回补
        'historical': 0.05          # 历史频率
    }

    print("\n评分权重配置:")
    for k, v in weights.items():
        print(f"   {k}: {v:.0%}")

    # 初始化评分
    scores = {num: 0.0 for num in range(1, 81)}
    score_breakdown = {num: {} for num in range(1, 81)}

    # 1. 分位数核心覆盖得分 (最重要)
    if quantile_scores:
        max_core = max(d['core_count'] for d in quantile_scores.values()) or 1
        for num, data in quantile_scores.items():
            # 核心分位覆盖得分
            coverage_score = data['core_coverage'] / 5  # 5个核心分位
            count_score = data['core_count'] / max_core
            s = weights['quantile_core'] * (0.6 * coverage_score + 0.4 * count_score)
            scores[num] += s
            score_breakdown[num]['quantile_core'] = s

    # 2. 分位数稳定性得分
    if stable_numbers:
        for num in stable_numbers:
            s = weights['quantile_stable']
            scores[num] += s
            score_breakdown[num]['quantile_stable'] = s

    # 3. 核心/扩展分位交集额外加分
    if quantile_opt:
        for num in quantile_opt.get('core_intersection', set()):
            scores[num] += 0.05  # 额外加分
            score_breakdown[num]['intersection_bonus'] = 0.05

        for num in quantile_opt.get('extended_consensus', set()):
            scores[num] += 0.03
            score_breakdown[num]['extended_bonus'] = 0.03

    # 4. 多模型共识得分
    if model_fusion and 'model_support' in model_fusion:
        num_models = len(model_fusion.get('model_predictions', {})) or 1
        for num, count in model_fusion['model_support'].items():
            s = weights['model_consensus'] * (count / num_models)
            scores[num] += s
            score_breakdown[num]['model_consensus'] = s

    # 5. 趋势热度得分
    if trend_analysis:
        # 热度上升号码
        if 'rising' in trend_analysis:
            for i, (num, data) in enumerate(trend_analysis['rising'][:20]):
                s = weights['trend'] * (1 - i / 20) * 0.8
                scores[num] += s
                score_breakdown[num]['trend'] = s

        # 近期高频
        if 'period_hot' in trend_analysis and 7 in trend_analysis['period_hot']:
            freq_7 = trend_analysis['period_hot'][7]
            max_freq = max(freq_7.values()) if freq_7 else 1
            for num, freq in freq_7.items():
                s = weights['trend'] * 0.2 * (freq / max_freq)
                scores[num] += s
                score_breakdown[num]['hot_7'] = s

    # 6. 遗漏回补得分 (变盘信号)
    if trend_analysis and 'reversal_signals' in trend_analysis:
        for i, (num, miss) in enumerate(trend_analysis['reversal_signals'][:15]):
            s = weights['reversal'] * (1 - i / 15)
            scores[num] += s
            score_breakdown[num]['reversal'] = s

    # 7. 历史频率基准分
    all_numbers = []
    for col in num_cols:
        all_numbers.extend(history_df.tail(100)[col].dropna().astype(int).tolist())
    hist_freq = Counter(all_numbers)
    max_hist = max(hist_freq.values()) if hist_freq else 1

    for num in range(1, 81):
        s = weights['historical'] * (hist_freq.get(num, 0) / max_hist)
        scores[num] += s
        score_breakdown[num]['historical'] = s

    # 排序
    sorted_scores = sorted(scores.items(), key=lambda x: -x[1])

    # 显示结果
    print("\n" + "="*70)
    print("【号码综合评分排名】")
    print("="*70)

    print(f"\n{'排名':<4}{'号码':<6}{'综合分':<10}{'分位核心':<10}{'分位稳定':<10}{'模型共识':<10}{'趋势':<8}{'回补':<8}")
    print("-" * 80)

    for i, (num, total) in enumerate(sorted_scores[:35], 1):
        bd = score_breakdown[num]
        print(f"{i:>2}   {num:>2}    {total:.4f}    "
              f"{bd.get('quantile_core', 0):.3f}     "
              f"{bd.get('quantile_stable', 0):.3f}     "
              f"{bd.get('model_consensus', 0):.3f}     "
              f"{bd.get('trend', 0) + bd.get('hot_7', 0):.3f}   "
              f"{bd.get('reversal', 0):.3f}")

    # 生成推荐
    def ensure_zone_coverage(candidates, target):
        zones = [(1, 20), (21, 40), (41, 60), (61, 80)]
        result = []
        used = set()

        if target >= 8:
            for start, end in zones:
                zone_cands = [(n, s) for n, s in candidates if start <= n <= end and n not in used]
                if zone_cands:
                    per_zone = max(1, target // 4)
                    for n, _ in zone_cands[:per_zone]:
                        result.append(n)
                        used.add(n)

        for n, _ in candidates:
            if len(result) >= target:
                break
            if n not in used:
                result.append(n)
                used.add(n)

        return sorted(result[:target])

    predictions = {
        'top_4': [n for n, _ in sorted_scores[:4]],
        'top_7': [n for n, _ in sorted_scores[:7]],
        'top_10': ensure_zone_coverage(sorted_scores, 10),
        'top_15': ensure_zone_coverage(sorted_scores, 15),
        'top_20': ensure_zone_coverage(sorted_scores, 20),
        'all_scores': sorted_scores
    }

    print("\n" + "="*70)
    print("【最终推荐号码】")
    print("="*70)
    print(f"\n★★★ Top 4 (核心号): {sorted(predictions['top_4'])}")
    print(f"★★ Top 7 (精选): {sorted(predictions['top_7'])}")
    print(f"★ Top 10: {predictions['top_10']}")
    print(f"  Top 15: {predictions['top_15']}")
    print(f"  Top 20: {predictions['top_20']}")

    return predictions, scores, score_breakdown


# ============================================================================
# 第六部分：7天回溯验证
# ============================================================================

def seven_day_backtest(history_df, prediction_dirs, num_cols):
    """7天历史预测验证"""
    print("\n" + "="*70)
    print("【7天回溯验证】历史预测准确度分析")
    print("="*70)

    pred_num_cols = [f'number_{i}' for i in range(1, 21)]
    results = []

    for pred_dir in prediction_dirs:
        pred_path = os.path.join(pred_dir, 'predictions.csv')
        if not os.path.exists(pred_path):
            continue

        date_str = os.path.basename(pred_dir)
        try:
            pred_date = datetime.strptime(date_str, '%Y-%m-%d')
        except:
            continue

        actual_row = history_df[history_df['date'] == pred_date]
        if len(actual_row) == 0:
            continue

        actual_numbers = get_actual_numbers(actual_row.iloc[0], num_cols)
        pred_df = pd.read_csv(pred_path)

        # 分析各分位数的命中率
        quantile_hits = defaultdict(list)
        for _, row in pred_df.iterrows():
            predicted = set()
            for col in pred_num_cols:
                if pd.notna(row[col]):
                    val = int(row[col])
                    if 1 <= val <= 80:
                        predicted.add(val)

            hits = len(predicted & actual_numbers)
            quantile_hits[str(row['quantile'])].append(hits)

            results.append({
                'date': pred_date,
                'model': row['model'],
                'quantile': row['quantile'],
                'hits': hits
            })

    if not results:
        print("没有找到可验证的历史预测数据")
        return None

    # 按分位数统计
    print("\n1. 各分位数7天平均命中率:")
    quantile_avg = {}
    for q, hits_list in quantile_hits.items():
        avg = np.mean(hits_list)
        quantile_avg[q] = avg
        print(f"   分位数 {q}: 平均命中 {avg:.2f}")

    # 找出最佳分位数组合
    best_quantiles = sorted(quantile_avg.items(), key=lambda x: -x[1])[:5]
    print(f"\n⚡ 最佳分位数: {[q for q, _ in best_quantiles[:3]]}")

    return {
        'results': pd.DataFrame(results),
        'quantile_avg': quantile_avg,
        'best_quantiles': best_quantiles
    }


# ============================================================================
# 第七部分：生成报告
# ============================================================================

def generate_report(all_results, output_dir):
    """生成分析报告"""
    os.makedirs(output_dir, exist_ok=True)

    report_path = os.path.join(output_dir, 'QUANTILE_FUSION_ANALYSIS.md')

    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("# KL8彩票分位数融合分析报告\n\n")
        f.write(f"**生成时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")

        # 核心策略说明
        f.write("## 分析策略\n\n")
        f.write("本分析采用**分位数优先**的多层融合策略：\n\n")
        f.write("1. **分位数区间分析** (30%) - 利用0.1-0.9分位确定号码置信区间\n")
        f.write("2. **分位数共识筛选** (15%) - 找出跨分位高覆盖的稳定号码\n")
        f.write("3. **多模型融合** (25%) - 多模型预测共识验证\n")
        f.write("4. **趋势热度分析** (15%) - 近期热号与趋势变化\n")
        f.write("5. **遗漏回补信号** (10%) - 高遗漏+模型预测的变盘信号\n")
        f.write("6. **历史频率基准** (5%) - 长期统计稳定性\n\n")

        # 最终推荐
        if 'predictions' in all_results:
            preds = all_results['predictions']
            f.write("## 最终推荐号码\n\n")
            f.write(f"- **★★★ Top 4 (核心号)**: {sorted(preds['top_4'])}\n")
            f.write(f"- **★★ Top 7 (精选)**: {sorted(preds['top_7'])}\n")
            f.write(f"- **★ Top 10**: {preds['top_10']}\n")
            f.write(f"- **Top 15**: {preds['top_15']}\n")
            f.write(f"- **Top 20**: {preds['top_20']}\n\n")

        # 分位数分析结果
        if 'stable_numbers' in all_results:
            f.write("## 分位数稳定号码\n\n")
            f.write(f"核心分位(0.3-0.7)高覆盖号码: {sorted(all_results['stable_numbers'])}\n\n")

        # 多模型共识
        if 'model_fusion' in all_results:
            mf = all_results['model_fusion']
            if 'high_consensus' in mf:
                f.write("## 多模型共识号码\n\n")
                f.write(f"高共识号码 (≥60%模型): {sorted(mf['high_consensus'])}\n\n")

        # 评分表
        if 'predictions' in all_results and 'all_scores' in all_results['predictions']:
            f.write("## 号码综合评分 (Top 30)\n\n")
            f.write("| 排名 | 号码 | 综合分 |\n")
            f.write("|------|------|--------|\n")
            for i, (num, score) in enumerate(all_results['predictions']['all_scores'][:30], 1):
                f.write(f"| {i} | {num} | {score:.4f} |\n")
            f.write("\n")

        f.write("---\n")
        f.write("*本报告基于分位数融合分析生成，仅供参考*\n")

    print(f"\n✓ 分析报告已保存: {report_path}")

    # 保存数据文件
    if 'predictions' in all_results and 'all_scores' in all_results['predictions']:
        scores_df = pd.DataFrame(all_results['predictions']['all_scores'],
                                columns=['number', 'score'])
        scores_df.to_csv(os.path.join(output_dir, 'quantile_fusion_scores.csv'), index=False)

        final_pred = {
            'level': ['top_4', 'top_7', 'top_10', 'top_15', 'top_20'],
            'numbers': [
                str(sorted(all_results['predictions']['top_4'])),
                str(sorted(all_results['predictions']['top_7'])),
                str(all_results['predictions']['top_10']),
                str(all_results['predictions']['top_15']),
                str(all_results['predictions']['top_20'])
            ]
        }
        pd.DataFrame(final_pred).to_csv(
            os.path.join(output_dir, 'quantile_fusion_predictions.csv'), index=False
        )

    return report_path


# ============================================================================
# 主程序
# ============================================================================

def main():
    # 路径配置
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_path = os.path.join(project_root, 'Data', 'kl8_data.csv')
    predictions_path = os.path.join(project_root, 'Forecasted', 'kl8', '2026-01-31', 'predictions.csv')
    output_dir = os.path.join(project_root, 'Forecasted', 'kl8', '2026-01-31', 'analysis_quantile_fusion')

    pred_base = os.path.join(project_root, 'Forecasted', 'kl8')
    prediction_dirs = [os.path.join(pred_base, f'2026-01-{d:02d}') for d in range(24, 31)]

    num_cols = [f'num_{i}' for i in range(1, 21)]

    print("="*80)
    print("KL8 彩票分位数融合分析系统")
    print("="*80)
    print(f"\n核心策略: 分位数组合 → 多模型融合 → 趋势/冷热分析")
    print(f"数据文件: {data_path}")
    print(f"预测文件: {predictions_path}")

    # 加载数据
    print("\n加载数据...")
    history_df = load_historical_data(data_path)
    print(f"历史数据: {len(history_df)} 期")

    predictions_df = load_predictions(predictions_path)
    print(f"预测数据: {len(predictions_df)} 条记录")

    all_results = {}

    # 核心策略1: 分位数区间分析
    position_analysis, position_ranges = quantile_range_analysis(predictions_df)
    all_results['position_ranges'] = position_ranges

    # 核心策略2: 分位数共识分析
    quantile_scores, consensus_numbers, stable_numbers = quantile_consensus_numbers(
        predictions_df, position_ranges)
    all_results['quantile_scores'] = quantile_scores
    all_results['stable_numbers'] = stable_numbers

    # 核心策略3: 分位数组合优化
    quantile_opt = quantile_combination_optimization(predictions_df, position_ranges)
    all_results['quantile_opt'] = quantile_opt

    # 核心策略4: 多模型融合
    model_fusion = multi_model_fusion(predictions_df)
    all_results['model_fusion'] = model_fusion

    # 辅助策略: 趋势与冷热号分析
    trend_analysis = trend_hot_cold_analysis(history_df, num_cols, predictions_df)
    all_results['trend_analysis'] = trend_analysis

    # 7天回溯验证
    backtest = seven_day_backtest(history_df, prediction_dirs, num_cols)
    all_results['backtest'] = backtest

    # 综合评分
    predictions, scores, breakdown = comprehensive_scoring_v2(
        quantile_scores, stable_numbers, quantile_opt,
        model_fusion, trend_analysis,
        history_df, predictions_df, num_cols
    )
    all_results['predictions'] = predictions
    all_results['scores'] = scores

    # 生成报告
    generate_report(all_results, output_dir)

    print("\n" + "="*80)
    print("分位数融合分析完成!")
    print("="*80)

    return all_results


if __name__ == "__main__":
    main()
