#!/usr/bin/env python
# -*- coding: utf-8 -*-
# @Time    : 2026-01-31
# @Author  : AI Assistant
# @File    : kl8_advanced_analysis.py
# @Description: KL8彩票高级分析系统 - 综合多维度策略分析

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
# 第二部分：策略1 - 趋势跟踪法 (Trend Following)
# ============================================================================

def trend_following_analysis(history_df, predictions_df, num_cols, lookback=50):
    """
    趋势跟踪法：寻找模型高票推荐且近期活跃的号码
    原理：利用"惯性效应"，短期内号码聚集现象
    """
    print("\n" + "="*70)
    print("【策略1】趋势跟踪法 (Trend Following)")
    print("="*70)

    pred_num_cols = [f'number_{i}' for i in range(1, 21)]

    # 1. 统计模型预测频次
    model_support = Counter()
    for _, row in predictions_df.iterrows():
        for col in pred_num_cols:
            if pd.notna(row[col]):
                val = int(row[col])
                if 1 <= val <= 80:
                    model_support[val] += 1

    # 2. 统计近期历史活跃度
    recent_df = history_df.tail(lookback)
    recent_numbers = []
    for col in num_cols:
        recent_numbers.extend(recent_df[col].dropna().astype(int).tolist())
    recent_freq = Counter(recent_numbers)

    # 3. 综合评分：模型支持度 × 历史活跃度
    trend_scores = {}
    max_support = max(model_support.values()) if model_support else 1
    max_freq = max(recent_freq.values()) if recent_freq else 1

    for num in range(1, 81):
        support_score = model_support.get(num, 0) / max_support
        freq_score = recent_freq.get(num, 0) / max_freq
        # 趋势分 = 模型支持度(60%) + 历史活跃度(40%)
        trend_scores[num] = 0.6 * support_score + 0.4 * freq_score

    # 排序
    sorted_trends = sorted(trend_scores.items(), key=lambda x: -x[1])

    print(f"\n近{lookback}期趋势分析:")
    print("模型高票推荐 + 近期活跃的号码:")
    for i, (num, score) in enumerate(sorted_trends[:15], 1):
        support = model_support.get(num, 0)
        freq = recent_freq.get(num, 0)
        print(f"  {i:2d}. 号码 {num:2d}: 综合分={score:.3f} (模型支持={support}, 近期出现={freq}次)")

    return {
        'scores': trend_scores,
        'top_20': [n for n, _ in sorted_trends[:20]],
        'model_support': model_support,
        'recent_freq': recent_freq
    }


# ============================================================================
# 第三部分：策略2 - 遗漏回补狙击法 (Mean Reversion)
# ============================================================================

def mean_reversion_analysis(history_df, predictions_df, num_cols):
    """
    遗漏回补狙击法：追踪被模型捕捉到的冷号
    原理：长期未出的号码存在回补概率，但只追模型预测的冷号
    """
    print("\n" + "="*70)
    print("【策略2】遗漏回补狙击法 (Mean Reversion)")
    print("="*70)

    pred_num_cols = [f'number_{i}' for i in range(1, 21)]

    # 1. 计算每个号码的遗漏期数
    missing_periods = {}
    for num in range(1, 81):
        for idx in range(len(history_df) - 1, -1, -1):
            row_nums = get_actual_numbers(history_df.iloc[idx], num_cols)
            if num in row_nums:
                missing_periods[num] = len(history_df) - 1 - idx
                break
        if num not in missing_periods:
            missing_periods[num] = len(history_df)

    # 2. 统计模型预测频次
    model_support = Counter()
    for _, row in predictions_df.iterrows():
        for col in pred_num_cols:
            if pd.notna(row[col]):
                val = int(row[col])
                if 1 <= val <= 80:
                    model_support[val] += 1

    # 3. 找出高遗漏但模型密集预测的号码（变盘信号）
    reversion_candidates = []
    avg_missing = np.mean(list(missing_periods.values()))

    for num in range(1, 81):
        missing = missing_periods.get(num, 0)
        support = model_support.get(num, 0)

        # 遗漏期数高于平均且模型有预测
        if missing > avg_missing and support > 0:
            reversion_score = (missing / len(history_df)) * (support / max(model_support.values()))
            reversion_candidates.append({
                'number': num,
                'missing': missing,
                'support': support,
                'score': reversion_score
            })

    reversion_candidates.sort(key=lambda x: -x['score'])

    print(f"\n平均遗漏期数: {avg_missing:.1f}")
    print("\n⚡ 变盘信号号码 (高遗漏 + 模型密集预测):")
    for i, c in enumerate(reversion_candidates[:10], 1):
        print(f"  {i:2d}. 号码 {c['number']:2d}: 遗漏{c['missing']}期, 模型支持={c['support']}, 变盘分={c['score']:.4f}")

    return {
        'candidates': reversion_candidates,
        'missing_periods': missing_periods,
        'top_10': [c['number'] for c in reversion_candidates[:10]]
    }


# ============================================================================
# 第四部分：策略3 - 区域聚类空间分析 (Spatial Clustering)
# ============================================================================

def spatial_clustering_analysis(history_df, predictions_df, num_cols):
    """
    区域聚类空间分析：分析连号、同尾号等聚集现象
    原理：KL8连号和同尾号多发，分析高密度区域
    """
    print("\n" + "="*70)
    print("【策略3】区域聚类空间分析 (Spatial Clustering)")
    print("="*70)

    pred_num_cols = [f'number_{i}' for i in range(1, 21)]

    # 1. 分析连号频率
    consecutive_freq = Counter()
    for idx in range(len(history_df)):
        row_nums = sorted(get_actual_numbers(history_df.iloc[idx], num_cols))
        for i in range(len(row_nums) - 1):
            if row_nums[i+1] - row_nums[i] == 1:
                consecutive_freq[(row_nums[i], row_nums[i+1])] += 1

    # 近30期连号统计
    recent_consecutive = Counter()
    for idx in range(max(0, len(history_df)-30), len(history_df)):
        row_nums = sorted(get_actual_numbers(history_df.iloc[idx], num_cols))
        for i in range(len(row_nums) - 1):
            if row_nums[i+1] - row_nums[i] == 1:
                recent_consecutive[(row_nums[i], row_nums[i+1])] += 1

    print("\n1. 连号分析 (近30期热门连号对):")
    for pair, count in recent_consecutive.most_common(10):
        print(f"   {pair[0]:2d}-{pair[1]:2d}: 出现{count}次")

    # 2. 同尾号分析
    tail_groups = defaultdict(list)
    for col in num_cols:
        for val in history_df.tail(50)[col].dropna().astype(int):
            tail_groups[val % 10].append(val)

    print("\n2. 尾数热度分析 (近50期):")
    tail_freq = {tail: len(nums) for tail, nums in tail_groups.items()}
    for tail in sorted(tail_freq.keys(), key=lambda x: -tail_freq[x]):
        hot_nums = Counter(tail_groups[tail]).most_common(3)
        hot_str = ", ".join([f"{n}({c}次)" for n, c in hot_nums])
        print(f"   尾数{tail}: 共{tail_freq[tail]}次 → 热号: {hot_str}")

    # 3. 区间密度分析
    zones = [(1, 20), (21, 40), (41, 60), (61, 80)]
    zone_density = {}
    recent_df = history_df.tail(30)

    for start, end in zones:
        zone_nums = []
        for col in num_cols:
            for val in recent_df[col].dropna().astype(int):
                if start <= val <= end:
                    zone_nums.append(val)
        zone_density[(start, end)] = {
            'count': len(zone_nums),
            'hot_nums': Counter(zone_nums).most_common(5)
        }

    print("\n3. 区间密度分析 (近30期):")
    for (start, end), data in zone_density.items():
        hot_str = ", ".join([f"{n}({c})" for n, c in data['hot_nums']])
        print(f"   区间{start:2d}-{end:2d}: {data['count']}次 → 热号: {hot_str}")

    # 4. 预测号码的聚类分析
    pred_clusters = []
    for _, row in predictions_df.iterrows():
        nums = []
        for col in pred_num_cols:
            if pd.notna(row[col]):
                val = int(row[col])
                if 1 <= val <= 80:
                    nums.append(val)
        nums = sorted(nums)

        # 检查连号
        consecutive = sum(1 for i in range(len(nums)-1) if nums[i+1] - nums[i] == 1)
        pred_clusters.append({
            'model': row['model'],
            'quantile': row['quantile'],
            'consecutive': consecutive,
            'numbers': nums
        })

    # 找出预测中的高频连号区域
    predicted_consecutive = Counter()
    for pc in pred_clusters:
        nums = pc['numbers']
        for i in range(len(nums) - 1):
            if nums[i+1] - nums[i] == 1:
                predicted_consecutive[(nums[i], nums[i+1])] += 1

    print("\n4. 模型预测的连号热点:")
    for pair, count in predicted_consecutive.most_common(10):
        print(f"   {pair[0]:2d}-{pair[1]:2d}: {count}个模型预测")

    return {
        'consecutive_freq': consecutive_freq,
        'recent_consecutive': recent_consecutive,
        'tail_groups': tail_groups,
        'zone_density': zone_density,
        'predicted_consecutive': predicted_consecutive
    }


# ============================================================================
# 第五部分：策略4 - 尾数势力图 (Tail Analysis)
# ============================================================================

def tail_analysis(history_df, predictions_df, num_cols):
    """
    尾数势力图分析：分析尾数偏态
    原理：模型往往捕捉到某类尾数集体走热
    """
    print("\n" + "="*70)
    print("【策略4】尾数势力图分析 (Tail Analysis)")
    print("="*70)

    pred_num_cols = [f'number_{i}' for i in range(1, 21)]

    # 1. 历史尾数分布
    all_tails = []
    for col in num_cols:
        for val in history_df[col].dropna().astype(int):
            all_tails.append(val % 10)

    hist_tail_freq = Counter(all_tails)
    total_tails = len(all_tails)

    # 2. 近期尾数趋势 (近7/15/30期)
    periods = [7, 15, 30]
    tail_trends = {}

    for period in periods:
        recent_tails = []
        for col in num_cols:
            for val in history_df.tail(period)[col].dropna().astype(int):
                recent_tails.append(val % 10)
        tail_trends[period] = Counter(recent_tails)

    print("\n1. 尾数历史分布 vs 近期趋势:")
    print(f"{'尾数':<6}{'历史占比':<12}{'近7期':<10}{'近15期':<10}{'近30期':<10}{'趋势':<10}")
    print("-" * 58)

    for tail in range(10):
        hist_pct = hist_tail_freq.get(tail, 0) / total_tails * 100
        t7 = tail_trends[7].get(tail, 0)
        t15 = tail_trends[15].get(tail, 0)
        t30 = tail_trends[30].get(tail, 0)

        # 判断趋势
        avg_expected = len(history_df.tail(7)) * 2  # 每期20个号，每个尾数期望2个
        if t7 > avg_expected * 1.3:
            trend = "↑↑ 热"
        elif t7 > avg_expected * 1.1:
            trend = "↑ 升"
        elif t7 < avg_expected * 0.7:
            trend = "↓↓ 冷"
        elif t7 < avg_expected * 0.9:
            trend = "↓ 降"
        else:
            trend = "→ 平"

        print(f"  {tail:<4}{hist_pct:>6.1f}%{t7:>8}{t15:>10}{t30:>10}{trend:>10}")

    # 3. 模型预测的尾数分布
    pred_tails = []
    for _, row in predictions_df.iterrows():
        for col in pred_num_cols:
            if pd.notna(row[col]):
                val = int(row[col])
                if 1 <= val <= 80:
                    pred_tails.append(val % 10)

    pred_tail_freq = Counter(pred_tails)
    total_pred = len(pred_tails)

    print("\n2. 模型预测尾数偏好:")
    hot_tails = []
    for tail, count in pred_tail_freq.most_common():
        pct = count / total_pred * 100
        indicator = "★" if pct > 12 else ""
        print(f"   尾数 {tail}: {count}次 ({pct:.1f}%) {indicator}")
        if pct > 12:
            hot_tails.append(tail)

    print(f"\n⚡ 热门尾数: {hot_tails}")

    # 4. 推荐号码（基于热门尾数）
    recommended_by_tail = []
    recent_freq = Counter()
    for col in num_cols:
        recent_freq.update(history_df.tail(30)[col].dropna().astype(int).tolist())

    for tail in hot_tails:
        tail_nums = [(n, recent_freq.get(n, 0)) for n in range(tail, 81, 10) if n > 0]
        tail_nums.sort(key=lambda x: -x[1])
        recommended_by_tail.extend([n for n, _ in tail_nums[:3]])

    print(f"\n推荐号码(基于热门尾数): {sorted(set(recommended_by_tail))}")

    return {
        'hist_tail_freq': hist_tail_freq,
        'tail_trends': tail_trends,
        'pred_tail_freq': pred_tail_freq,
        'hot_tails': hot_tails,
        'recommended': sorted(set(recommended_by_tail))
    }


# ============================================================================
# 第六部分：策略5 - 黄金搭档链 (Golden Pairs / Co-occurrence)
# ============================================================================

def golden_pairs_analysis(history_df, predictions_df, num_cols, min_cooccurrence=10):
    """
    黄金搭档链分析：利用条件概率寻找伴生号
    原理：如果A出现，B出现概率极高的号码组合
    """
    print("\n" + "="*70)
    print("【策略5】黄金搭档链 (Golden Pairs / Co-occurrence)")
    print("="*70)

    pred_num_cols = [f'number_{i}' for i in range(1, 21)]

    # 1. 统计号码共现频率
    cooccurrence = defaultdict(int)
    single_occurrence = Counter()

    for idx in range(len(history_df)):
        row_nums = list(get_actual_numbers(history_df.iloc[idx], num_cols))
        for num in row_nums:
            single_occurrence[num] += 1
        for pair in combinations(sorted(row_nums), 2):
            cooccurrence[pair] += 1

    # 2. 计算条件概率 P(B|A)
    conditional_probs = {}
    for (a, b), co_count in cooccurrence.items():
        if single_occurrence[a] >= 20:  # 确保样本量足够
            prob_b_given_a = co_count / single_occurrence[a]
            conditional_probs[(a, b)] = {
                'co_count': co_count,
                'a_count': single_occurrence[a],
                'prob': prob_b_given_a
            }

    # 3. 找出高条件概率的配对
    strong_pairs = sorted(conditional_probs.items(), key=lambda x: -x[1]['prob'])[:50]

    print("\n1. 历史高关联号码对 (P(B|A) > 15%):")
    for (a, b), data in strong_pairs[:20]:
        if data['prob'] > 0.15:
            print(f"   {a:2d} → {b:2d}: P={data['prob']:.1%} (共现{data['co_count']}次/{data['a_count']}次)")

    # 4. 获取模型预测的号码
    predicted_numbers = set()
    for _, row in predictions_df.iterrows():
        for col in pred_num_cols:
            if pd.notna(row[col]):
                val = int(row[col])
                if 1 <= val <= 80:
                    predicted_numbers.add(val)

    # 5. 找出模型同时预测的强关联对
    golden_pairs_in_prediction = []
    for (a, b), data in strong_pairs:
        if a in predicted_numbers and b in predicted_numbers:
            golden_pairs_in_prediction.append({
                'pair': (a, b),
                'prob': data['prob'],
                'co_count': data['co_count']
            })

    golden_pairs_in_prediction.sort(key=lambda x: -x['prob'])

    print("\n2. ⚡ 黄金搭档 (历史强关联 + 模型同时预测):")
    golden_numbers = set()
    for gp in golden_pairs_in_prediction[:15]:
        print(f"   {gp['pair'][0]:2d} ↔ {gp['pair'][1]:2d}: 关联度={gp['prob']:.1%}, 共现{gp['co_count']}次")
        golden_numbers.add(gp['pair'][0])
        golden_numbers.add(gp['pair'][1])

    print(f"\n黄金搭档号码池: {sorted(golden_numbers)}")

    return {
        'cooccurrence': cooccurrence,
        'conditional_probs': conditional_probs,
        'golden_pairs': golden_pairs_in_prediction,
        'golden_numbers': sorted(golden_numbers)
    }


# ============================================================================
# 第七部分：策略6 - 宏观极值修正 (Macro Deviation)
# ============================================================================

def macro_deviation_analysis(history_df, predictions_df, num_cols):
    """
    宏观极值修正：检查预测集的整体属性偏离
    原理：和值、奇偶比偏离历史均值可能预警变盘或过拟合
    """
    print("\n" + "="*70)
    print("【策略6】宏观极值修正 (Macro Deviation)")
    print("="*70)

    pred_num_cols = [f'number_{i}' for i in range(1, 21)]

    # 1. 计算历史统计特征
    hist_stats = []
    for idx in range(len(history_df)):
        row_nums = list(get_actual_numbers(history_df.iloc[idx], num_cols))
        if len(row_nums) == 20:
            hist_stats.append({
                'sum': sum(row_nums),
                'odd_count': len([n for n in row_nums if n % 2 == 1]),
                'even_count': len([n for n in row_nums if n % 2 == 0]),
                'zone_1_20': len([n for n in row_nums if 1 <= n <= 20]),
                'zone_21_40': len([n for n in row_nums if 21 <= n <= 40]),
                'zone_41_60': len([n for n in row_nums if 41 <= n <= 60]),
                'zone_61_80': len([n for n in row_nums if 61 <= n <= 80]),
                'span': max(row_nums) - min(row_nums)
            })

    hist_df = pd.DataFrame(hist_stats)

    print("\n1. 历史统计特征:")
    print(f"   和值范围: {hist_df['sum'].min()} ~ {hist_df['sum'].max()}, 均值={hist_df['sum'].mean():.1f}, 标准差={hist_df['sum'].std():.1f}")
    print(f"   奇数个数: 均值={hist_df['odd_count'].mean():.1f}, 范围={hist_df['odd_count'].min()}-{hist_df['odd_count'].max()}")
    print(f"   跨度: 均值={hist_df['span'].mean():.1f}")

    zone_cols = ['zone_1_20', 'zone_21_40', 'zone_41_60', 'zone_61_80']
    for col in zone_cols:
        print(f"   {col}: 均值={hist_df[col].mean():.1f}")

    # 2. 分析预测集的统计特征
    print("\n2. 模型预测统计特征分析:")

    pred_stats = []
    for _, row in predictions_df.iterrows():
        nums = []
        for col in pred_num_cols:
            if pd.notna(row[col]):
                val = int(row[col])
                if 1 <= val <= 80:
                    nums.append(val)

        if len(nums) == 20:
            pred_stats.append({
                'model': row['model'],
                'quantile': row['quantile'],
                'sum': sum(nums),
                'odd_count': len([n for n in nums if n % 2 == 1]),
                'zone_1_20': len([n for n in nums if 1 <= n <= 20]),
                'zone_21_40': len([n for n in nums if 21 <= n <= 40]),
                'zone_41_60': len([n for n in nums if 41 <= n <= 60]),
                'zone_61_80': len([n for n in nums if 61 <= n <= 80]),
                'span': max(nums) - min(nums)
            })

    pred_stat_df = pd.DataFrame(pred_stats)

    # 3. 检查偏离
    sum_mean = hist_df['sum'].mean()
    sum_std = hist_df['sum'].std()
    odd_mean = hist_df['odd_count'].mean()

    deviations = []
    for _, row in pred_stat_df.iterrows():
        sum_z = (row['sum'] - sum_mean) / sum_std
        odd_dev = abs(row['odd_count'] - odd_mean)

        deviation_level = "正常"
        if abs(sum_z) > 2:
            deviation_level = "⚠️ 和值极端偏离"
        elif abs(sum_z) > 1.5:
            deviation_level = "注意: 和值偏高/低"

        if odd_dev > 3:
            deviation_level = "⚠️ 奇偶比极端"

        deviations.append({
            'model': row['model'],
            'quantile': row['quantile'],
            'sum': row['sum'],
            'sum_z': sum_z,
            'odd_count': row['odd_count'],
            'deviation': deviation_level
        })

    # 显示极端偏离的预测
    extreme = [d for d in deviations if "⚠️" in d['deviation']]
    if extreme:
        print("\n⚠️ 极端偏离预测 (可能需要修正):")
        for d in extreme[:10]:
            print(f"   {d['model']}/{d['quantile']}: 和值={d['sum']}(z={d['sum_z']:.2f}), 奇数={d['odd_count']}")
    else:
        print("\n✓ 所有预测的宏观特征在正常范围内")

    # 4. 推荐的宏观参数范围
    print("\n3. 推荐的选号宏观参数:")
    print(f"   和值范围: {int(sum_mean - sum_std)} ~ {int(sum_mean + sum_std)} (1σ)")
    print(f"   奇数个数: {int(odd_mean - 2)} ~ {int(odd_mean + 2)}")
    print(f"   每区间号码: 4-6个 (均衡分布)")

    return {
        'hist_stats': hist_df,
        'pred_stats': pred_stat_df,
        'deviations': deviations,
        'recommended_sum_range': (int(sum_mean - sum_std), int(sum_mean + sum_std)),
        'recommended_odd_range': (int(odd_mean - 2), int(odd_mean + 2))
    }


# ============================================================================
# 第八部分：7天预测回溯验证
# ============================================================================

def seven_day_validation(history_df, prediction_dirs, num_cols):
    """
    验证过去7天预测与实际结果的对比
    """
    print("\n" + "="*70)
    print("【回溯验证】过去7天预测准确度分析")
    print("="*70)

    pred_num_cols = [f'number_{i}' for i in range(1, 21)]
    results = []

    for pred_dir in prediction_dirs:
        pred_path = os.path.join(pred_dir, 'predictions.csv')
        if not os.path.exists(pred_path):
            continue

        # 从目录名提取日期
        date_str = os.path.basename(pred_dir)
        try:
            pred_date = datetime.strptime(date_str, '%Y-%m-%d')
        except:
            continue

        # 找到对应的实际开奖数据
        actual_row = history_df[history_df['date'] == pred_date]
        if len(actual_row) == 0:
            continue

        actual_numbers = get_actual_numbers(actual_row.iloc[0], num_cols)

        # 加载预测
        pred_df = pd.read_csv(pred_path)

        # 统计每个模型的命中情况
        model_hits = []
        for _, row in pred_df.iterrows():
            predicted = set()
            for col in pred_num_cols:
                if pd.notna(row[col]):
                    val = int(row[col])
                    if 1 <= val <= 80:
                        predicted.add(val)

            hits = len(predicted & actual_numbers)
            model_hits.append({
                'date': pred_date,
                'model': row['model'],
                'quantile': row['quantile'],
                'hits': hits,
                'predicted': predicted,
                'actual': actual_numbers
            })

        results.extend(model_hits)

    if not results:
        print("没有找到可验证的历史预测数据")
        return None

    results_df = pd.DataFrame(results)

    # 按模型统计
    print("\n1. 各模型7天平均命中率:")
    model_perf = results_df.groupby('model')['hits'].agg(['mean', 'std', 'max']).round(2)
    model_perf = model_perf.sort_values('mean', ascending=False)
    for model, row in model_perf.iterrows():
        print(f"   {model:<35}: 平均={row['mean']:.2f}, 标准差={row['std']:.2f}, 最大={row['max']}")

    # 按quantile统计
    print("\n2. 各Quantile 7天平均命中率:")
    quantile_perf = results_df.groupby('quantile')['hits'].agg(['mean', 'max']).round(2)
    quantile_perf = quantile_perf.sort_values('mean', ascending=False)
    for q, row in quantile_perf.iterrows():
        print(f"   quantile={q}: 平均={row['mean']:.2f}, 最大={row['max']}")

    # 最佳组合
    print("\n3. 最佳模型-Quantile组合:")
    combo_perf = results_df.groupby(['model', 'quantile'])['hits'].mean().reset_index()
    combo_perf = combo_perf.sort_values('hits', ascending=False).head(10)
    for _, row in combo_perf.iterrows():
        print(f"   {row['model']}/{row['quantile']}: {row['hits']:.2f}")

    return {
        'results_df': results_df,
        'model_perf': model_perf,
        'quantile_perf': quantile_perf,
        'best_combos': combo_perf
    }


# ============================================================================
# 第九部分：综合评分系统
# ============================================================================

def comprehensive_scoring(trend_result, reversion_result, spatial_result,
                         tail_result, pairs_result, macro_result,
                         history_df, predictions_df, num_cols):
    """
    综合多维度策略，生成最终号码评分
    """
    print("\n" + "="*70)
    print("【综合评分系统】多维度策略融合")
    print("="*70)

    pred_num_cols = [f'number_{i}' for i in range(1, 21)]

    # 初始化评分
    scores = {num: 0.0 for num in range(1, 81)}
    score_breakdown = {num: {} for num in range(1, 81)}

    # 权重配置
    weights = {
        'trend': 0.25,      # 趋势跟踪
        'reversion': 0.10,  # 遗漏回补
        'spatial': 0.15,    # 空间聚类
        'tail': 0.15,       # 尾数分析
        'pairs': 0.20,      # 黄金搭档
        'model': 0.15       # 模型支持
    }

    # 1. 趋势跟踪分
    if trend_result and 'scores' in trend_result:
        max_trend = max(trend_result['scores'].values()) or 1
        for num, score in trend_result['scores'].items():
            s = weights['trend'] * (score / max_trend)
            scores[num] += s
            score_breakdown[num]['trend'] = s

    # 2. 遗漏回补分
    if reversion_result and 'candidates' in reversion_result:
        for c in reversion_result['candidates'][:20]:
            s = weights['reversion'] * (1 - reversion_result['candidates'].index(c) / 20)
            scores[c['number']] += s
            score_breakdown[c['number']]['reversion'] = s

    # 3. 空间聚类分 (连号/尾数热点)
    if spatial_result:
        if 'predicted_consecutive' in spatial_result:
            for pair, count in spatial_result['predicted_consecutive'].most_common(20):
                s = weights['spatial'] * 0.5 * (count / max(spatial_result['predicted_consecutive'].values()))
                scores[pair[0]] += s
                scores[pair[1]] += s
                score_breakdown[pair[0]]['spatial'] = score_breakdown[pair[0]].get('spatial', 0) + s
                score_breakdown[pair[1]]['spatial'] = score_breakdown[pair[1]].get('spatial', 0) + s

    # 4. 尾数分析分
    if tail_result and 'recommended' in tail_result:
        for i, num in enumerate(tail_result['recommended']):
            s = weights['tail'] * (1 - i / len(tail_result['recommended']))
            scores[num] += s
            score_breakdown[num]['tail'] = s

    # 5. 黄金搭档分
    if pairs_result and 'golden_numbers' in pairs_result:
        for i, num in enumerate(pairs_result['golden_numbers']):
            s = weights['pairs'] * (1 - i / max(len(pairs_result['golden_numbers']), 1))
            scores[num] += s
            score_breakdown[num]['pairs'] = s

    # 6. 模型支持分
    model_support = Counter()
    for _, row in predictions_df.iterrows():
        for col in pred_num_cols:
            if pd.notna(row[col]):
                val = int(row[col])
                if 1 <= val <= 80:
                    model_support[val] += 1

    max_support = max(model_support.values()) if model_support else 1
    for num in range(1, 81):
        s = weights['model'] * (model_support.get(num, 0) / max_support)
        scores[num] += s
        score_breakdown[num]['model'] = s

    # 排序
    sorted_scores = sorted(scores.items(), key=lambda x: -x[1])

    print("\n1. 综合评分Top 30:")
    print(f"{'排名':<4}{'号码':<6}{'综合分':<10}{'趋势':<8}{'回补':<8}{'聚类':<8}{'尾数':<8}{'搭档':<8}{'模型':<8}")
    print("-" * 74)

    for i, (num, total) in enumerate(sorted_scores[:30], 1):
        bd = score_breakdown[num]
        print(f"{i:>2}   {num:>2}    {total:.4f}    "
              f"{bd.get('trend', 0):.3f}   "
              f"{bd.get('reversion', 0):.3f}   "
              f"{bd.get('spatial', 0):.3f}   "
              f"{bd.get('tail', 0):.3f}   "
              f"{bd.get('pairs', 0):.3f}   "
              f"{bd.get('model', 0):.3f}")

    # 生成不同级别的推荐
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
# 第十部分：生成报告
# ============================================================================

def generate_advanced_report(all_results, output_dir):
    """生成高级分析报告"""
    os.makedirs(output_dir, exist_ok=True)

    report_path = os.path.join(output_dir, 'ADVANCED_ANALYSIS_REPORT.md')

    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("# KL8彩票高级多维度分析报告\n\n")
        f.write(f"**生成时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")

        # 策略说明
        f.write("## 分析策略说明\n\n")
        f.write("本报告综合运用以下六大分析策略：\n\n")
        f.write("| 策略 | 原理 | 权重 |\n")
        f.write("|------|------|------|\n")
        f.write("| 趋势跟踪法 | 寻找模型高票推荐且近期活跃的号码 | 25% |\n")
        f.write("| 遗漏回补狙击法 | 追踪被模型捕捉到的冷号变盘信号 | 10% |\n")
        f.write("| 区域聚类分析 | 分析连号、同尾号等聚集现象 | 15% |\n")
        f.write("| 尾数势力图 | 分析尾数偏态和热门尾数 | 15% |\n")
        f.write("| 黄金搭档链 | 利用条件概率寻找伴生号组合 | 20% |\n")
        f.write("| 模型支持度 | 多模型预测共识度 | 15% |\n\n")

        # 最终推荐
        if 'predictions' in all_results:
            preds = all_results['predictions']
            f.write("## 最终推荐号码\n\n")
            f.write(f"- **★★★ Top 4 (核心号)**: {sorted(preds['top_4'])}\n")
            f.write(f"- **★★ Top 7 (精选)**: {sorted(preds['top_7'])}\n")
            f.write(f"- **★ Top 10**: {preds['top_10']}\n")
            f.write(f"- **Top 15**: {preds['top_15']}\n")
            f.write(f"- **Top 20**: {preds['top_20']}\n\n")

        # 综合评分表
        if 'all_scores' in all_results['predictions']:
            f.write("## 号码综合评分 (Top 30)\n\n")
            f.write("| 排名 | 号码 | 综合分 |\n")
            f.write("|------|------|--------|\n")
            for i, (num, score) in enumerate(all_results['predictions']['all_scores'][:30], 1):
                f.write(f"| {i} | {num} | {score:.4f} |\n")
            f.write("\n")

        # 趋势分析
        if 'trend' in all_results:
            f.write("## 策略1: 趋势跟踪分析\n\n")
            f.write(f"近期活跃 + 模型推荐的热号: {all_results['trend']['top_20'][:10]}\n\n")

        # 遗漏回补
        if 'reversion' in all_results and all_results['reversion']['top_10']:
            f.write("## 策略2: 遗漏回补信号\n\n")
            f.write(f"变盘信号号码: {all_results['reversion']['top_10']}\n\n")

        # 黄金搭档
        if 'pairs' in all_results and all_results['pairs']['golden_numbers']:
            f.write("## 策略5: 黄金搭档号码\n\n")
            f.write(f"强关联配对号码池: {all_results['pairs']['golden_numbers'][:15]}\n\n")

        # 尾数分析
        if 'tail' in all_results:
            f.write("## 策略4: 尾数势力图\n\n")
            f.write(f"热门尾数: {all_results['tail']['hot_tails']}\n")
            f.write(f"基于热门尾数的推荐: {all_results['tail']['recommended']}\n\n")

        # 宏观参数
        if 'macro' in all_results:
            f.write("## 策略6: 宏观参数推荐\n\n")
            f.write(f"- 和值范围: {all_results['macro']['recommended_sum_range']}\n")
            f.write(f"- 奇数个数: {all_results['macro']['recommended_odd_range']}\n\n")

        f.write("---\n")
        f.write("*本报告基于历史数据和多维度策略分析生成，仅供参考*\n")

    print(f"\n✓ 高级分析报告已保存: {report_path}")

    # 保存评分数据
    if 'predictions' in all_results and 'all_scores' in all_results['predictions']:
        scores_df = pd.DataFrame(all_results['predictions']['all_scores'],
                                 columns=['number', 'score'])
        scores_df.to_csv(os.path.join(output_dir, 'advanced_scores.csv'), index=False)

        # 保存最终预测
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
            os.path.join(output_dir, 'advanced_predictions.csv'), index=False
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
    output_dir = os.path.join(project_root, 'Forecasted', 'kl8', '2026-01-31', 'analysis_advanced')

    # 历史预测目录
    pred_base = os.path.join(project_root, 'Forecasted', 'kl8')
    prediction_dirs = [
        os.path.join(pred_base, f'2026-01-{d:02d}')
        for d in range(24, 31)
    ]

    num_cols = [f'num_{i}' for i in range(1, 21)]

    print("="*80)
    print("KL8 彩票高级多维度分析系统")
    print("="*80)
    print(f"\n数据文件: {data_path}")
    print(f"预测文件: {predictions_path}")
    print(f"输出目录: {output_dir}")

    # 加载数据
    print("\n加载数据...")
    history_df = load_historical_data(data_path)
    print(f"历史数据: {len(history_df)} 期 ({history_df['date'].min().strftime('%Y-%m-%d')} 到 {history_df['date'].max().strftime('%Y-%m-%d')})")

    predictions_df = load_predictions(predictions_path)
    print(f"预测数据: {len(predictions_df)} 条记录")

    # 执行各策略分析
    all_results = {}

    # 1. 趋势跟踪
    all_results['trend'] = trend_following_analysis(history_df, predictions_df, num_cols)

    # 2. 遗漏回补
    all_results['reversion'] = mean_reversion_analysis(history_df, predictions_df, num_cols)

    # 3. 区域聚类
    all_results['spatial'] = spatial_clustering_analysis(history_df, predictions_df, num_cols)

    # 4. 尾数势力图
    all_results['tail'] = tail_analysis(history_df, predictions_df, num_cols)

    # 5. 黄金搭档链
    all_results['pairs'] = golden_pairs_analysis(history_df, predictions_df, num_cols)

    # 6. 宏观极值修正
    all_results['macro'] = macro_deviation_analysis(history_df, predictions_df, num_cols)

    # 7. 7天回溯验证
    all_results['validation'] = seven_day_validation(history_df, prediction_dirs, num_cols)

    # 8. 综合评分
    predictions, scores, breakdown = comprehensive_scoring(
        all_results['trend'],
        all_results['reversion'],
        all_results['spatial'],
        all_results['tail'],
        all_results['pairs'],
        all_results['macro'],
        history_df, predictions_df, num_cols
    )
    all_results['predictions'] = predictions
    all_results['scores'] = scores
    all_results['breakdown'] = breakdown

    # 9. 生成报告
    generate_advanced_report(all_results, output_dir)

    print("\n" + "="*80)
    print("高级分析完成!")
    print("="*80)

    return all_results


if __name__ == "__main__":
    main()
