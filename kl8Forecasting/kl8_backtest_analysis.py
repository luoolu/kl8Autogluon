#!/usr/bin/env python
# -*- coding: utf-8 -*-
# @Time    : 2026-01-31
# @Author  : AI Assistant
# @File    : kl8_backtest_analysis.py
# @Description: KL8彩票回测分析与预测优化

import os
import pandas as pd
import numpy as np
from datetime import timedelta
from collections import Counter
from itertools import combinations
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# 第一部分：数据加载与预处理
# ============================================================================

def load_historical_data(data_path):
    """加载历史开奖数据"""
    df = pd.read_csv(data_path)
    df['date'] = pd.to_datetime(df['date'])
    
    # 提取中奖号码列
    num_cols = [f'num_{i}' for i in range(1, 21)]
    for col in num_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    
    return df[['issue', 'date'] + num_cols].copy()


def load_predictions(predictions_path):
    """加载预测数据"""
    return pd.read_csv(predictions_path)


# ============================================================================
# 第二部分：回测分析（避免数据泄漏）
# ============================================================================

def rolling_backtest(df, backtest_days_list=[3, 7, 15, 30]):
    """
    滚动窗口回测分析
    使用历史数据模拟预测，评估不同策略的命中率
    
    避免数据泄漏：
    - 仅使用历史数据进行"预测"
    - 预测基于截止日期前的统计特征
    """
    results = {}
    num_cols = [f'num_{i}' for i in range(1, 21)]
    
    for backtest_days in backtest_days_list:
        print(f"\n{'='*60}")
        print(f"回测天数: {backtest_days} 天")
        print('='*60)
        
        # 确保有足够的数据进行回测
        if len(df) < backtest_days + 100:  # 至少需要100天历史数据
            print(f"数据不足，跳过 {backtest_days} 天回测")
            continue
        
        backtest_results = []
        
        # 从第100期开始回测（确保有足够的历史数据）
        start_idx = max(100, len(df) - backtest_days * 3)
        
        for test_idx in range(start_idx, len(df) - 1):
            # 训练数据：test_idx之前的所有数据（避免数据泄漏）
            train_df = df.iloc[:test_idx].copy()
            
            # 测试数据：test_idx对应的实际开奖号码
            actual_numbers = set()
            for col in num_cols:
                actual_numbers.add(int(df.iloc[test_idx][col]))
            
            # 基于历史统计的多种预测策略
            strategies = generate_prediction_strategies(train_df, num_cols)
            
            # 评估每种策略
            for strategy_name, predicted_numbers in strategies.items():
                hits = len(actual_numbers & set(predicted_numbers[:20]))
                backtest_results.append({
                    'test_date': df.iloc[test_idx]['date'],
                    'strategy': strategy_name,
                    'hits': hits,
                    'predicted': predicted_numbers[:20],
                    'actual': list(actual_numbers)
                })
        
        # 汇总统计
        results[backtest_days] = analyze_backtest_results(backtest_results)
    
    return results


def generate_prediction_strategies(train_df, num_cols):
    """
    生成多种预测策略（基于历史数据统计，无数据泄漏）
    """
    strategies = {}
    all_numbers = []
    
    # 收集所有历史号码
    for col in num_cols:
        all_numbers.extend(train_df[col].dropna().astype(int).tolist())
    
    # 1. 频率统计策略（热号）
    freq_counter = Counter(all_numbers)
    hot_numbers = [num for num, _ in freq_counter.most_common(30)]
    strategies['hot_30'] = hot_numbers[:20]
    strategies['hot_25'] = hot_numbers[:25]
    
    # 2. 冷号策略
    all_possible = set(range(1, 81))
    cold_numbers = sorted(all_possible - set(hot_numbers[:40]), 
                         key=lambda x: freq_counter.get(x, 0))
    strategies['cold_20'] = cold_numbers[:20]
    
    # 3. 近期热号（最近30期）
    recent_numbers = []
    recent_df = train_df.tail(30)
    for col in num_cols:
        recent_numbers.extend(recent_df[col].dropna().astype(int).tolist())
    recent_freq = Counter(recent_numbers)
    recent_hot = [num for num, _ in recent_freq.most_common(25)]
    strategies['recent_hot_30d'] = recent_hot[:20]
    
    # 4. 近期热号（最近7期）
    recent_7_numbers = []
    recent_7_df = train_df.tail(7)
    for col in num_cols:
        recent_7_numbers.extend(recent_7_df[col].dropna().astype(int).tolist())
    recent_7_freq = Counter(recent_7_numbers)
    recent_7_hot = [num for num, _ in recent_7_freq.most_common(25)]
    strategies['recent_hot_7d'] = recent_7_hot[:20]
    
    # 5. 均衡策略（热号+冷号组合）
    balanced = hot_numbers[:10] + cold_numbers[:10]
    strategies['balanced'] = sorted(balanced)[:20]
    
    # 6. 区间均衡策略（每个区间选取高频号）
    zone_numbers = []
    zones = [(1, 20), (21, 40), (41, 60), (61, 80)]
    for start, end in zones:
        zone_freq = {k: v for k, v in freq_counter.items() if start <= k <= end}
        zone_hot = sorted(zone_freq.items(), key=lambda x: -x[1])[:5]
        zone_numbers.extend([num for num, _ in zone_hot])
    strategies['zone_balanced'] = sorted(zone_numbers)[:20]
    
    # 7. 移动平均策略（基于位置预测）
    ma_predictions = []
    for col in num_cols:
        recent_vals = train_df[col].tail(7).dropna()
        if len(recent_vals) > 0:
            ma_val = int(round(recent_vals.mean()))
            ma_predictions.append(max(1, min(80, ma_val)))
    strategies['ma_7'] = sorted(list(set(ma_predictions)))[:20]
    
    # 8. 加权移动平均策略
    wma_predictions = []
    for col in num_cols:
        recent_vals = train_df[col].tail(7).dropna().tolist()
        if len(recent_vals) > 0:
            weights = list(range(1, len(recent_vals) + 1))
            wma_val = int(round(np.average(recent_vals, weights=weights)))
            wma_predictions.append(max(1, min(80, wma_val)))
    strategies['wma_7'] = sorted(list(set(wma_predictions)))[:20]
    
    # 9. 分位数策略（模拟quantile预测）
    for quantile in [0.3, 0.5, 0.7]:
        q_predictions = []
        for col in num_cols:
            recent_vals = train_df[col].tail(30).dropna()
            if len(recent_vals) > 0:
                q_val = int(round(recent_vals.quantile(quantile)))
                q_predictions.append(max(1, min(80, q_val)))
        strategies[f'quantile_{quantile}'] = sorted(list(set(q_predictions)))[:20]
    
    # 10. 遗漏值策略（选择遗漏期数大的号码）
    last_appearance = {}
    for num in range(1, 81):
        for idx in range(len(train_df) - 1, -1, -1):
            row_nums = set()
            for col in num_cols:
                row_nums.add(int(train_df.iloc[idx][col]))
            if num in row_nums:
                last_appearance[num] = len(train_df) - 1 - idx
                break
        if num not in last_appearance:
            last_appearance[num] = len(train_df)
    
    missing_sorted = sorted(last_appearance.items(), key=lambda x: -x[1])
    strategies['high_missing'] = [num for num, _ in missing_sorted[:20]]
    
    return strategies


def analyze_backtest_results(backtest_results):
    """分析回测结果"""
    df = pd.DataFrame(backtest_results)
    
    # 按策略分组统计
    strategy_stats = df.groupby('strategy').agg({
        'hits': ['mean', 'std', 'min', 'max', 'count']
    }).round(3)
    
    strategy_stats.columns = ['avg_hits', 'std', 'min_hits', 'max_hits', 'count']
    strategy_stats = strategy_stats.sort_values('avg_hits', ascending=False)
    
    print("\n策略表现排名：")
    print(strategy_stats)
    
    return {
        'stats': strategy_stats,
        'details': df
    }


# ============================================================================
# 第三部分：预测文件模型/Quantile分析
# ============================================================================

def analyze_predictions_vs_history(predictions_df, history_df, lookback_days=30):
    """
    分析预测结果与历史数据的关系
    评估各模型和quantile的可靠性
    """
    num_cols = [f'num_{i}' for i in range(1, 21)]
    pred_num_cols = [f'number_{i}' for i in range(1, 21)]
    
    # 获取最近N天的历史数据用于评估
    recent_history = history_df.tail(lookback_days)
    
    # 统计历史号码频率
    all_recent_numbers = []
    for col in num_cols:
        all_recent_numbers.extend(recent_history[col].dropna().astype(int).tolist())
    recent_freq = Counter(all_recent_numbers)
    
    # 评估每个模型-quantile组合
    model_scores = []
    
    for _, row in predictions_df.iterrows():
        model = row['model']
        quantile = row['quantile']
        
        # 获取预测号码
        predicted = []
        for col in pred_num_cols:
            val = row[col]
            if pd.notna(val):
                predicted.append(int(val))
        
        # 计算与历史高频号的重叠
        top_freq_numbers = set([num for num, _ in recent_freq.most_common(30)])
        overlap_with_hot = len(set(predicted) & top_freq_numbers)
        
        # 计算预测号码的历史出现频率
        pred_freq_score = sum([recent_freq.get(n, 0) for n in predicted])
        
        # 计算号码分布均匀度
        zones = [(1, 20), (21, 40), (41, 60), (61, 80)]
        zone_counts = [len([n for n in predicted if start <= n <= end]) 
                      for start, end in zones]
        distribution_score = -np.std(zone_counts)  # 越小越均匀
        
        model_scores.append({
            'model': model,
            'quantile': quantile,
            'overlap_with_hot': overlap_with_hot,
            'freq_score': pred_freq_score,
            'distribution_score': distribution_score,
            'predicted_numbers': predicted
        })
    
    scores_df = pd.DataFrame(model_scores)
    
    # 综合评分
    scores_df['normalized_overlap'] = (scores_df['overlap_with_hot'] - scores_df['overlap_with_hot'].min()) / \
                                       (scores_df['overlap_with_hot'].max() - scores_df['overlap_with_hot'].min() + 0.001)
    scores_df['normalized_freq'] = (scores_df['freq_score'] - scores_df['freq_score'].min()) / \
                                    (scores_df['freq_score'].max() - scores_df['freq_score'].min() + 0.001)
    scores_df['normalized_dist'] = (scores_df['distribution_score'] - scores_df['distribution_score'].min()) / \
                                    (scores_df['distribution_score'].max() - scores_df['distribution_score'].min() + 0.001)
    
    # 综合得分（可调整权重）
    scores_df['total_score'] = (0.4 * scores_df['normalized_overlap'] + 
                                0.4 * scores_df['normalized_freq'] + 
                                0.2 * scores_df['normalized_dist'])
    
    return scores_df.sort_values('total_score', ascending=False)


# ============================================================================
# 第四部分：概率分析与号码筛选
# ============================================================================

def probability_analysis(history_df, lookback_periods=[7, 15, 30, 60]):
    """
    多维度概率分析
    """
    num_cols = [f'num_{i}' for i in range(1, 21)]
    
    results = {}
    
    for period in lookback_periods:
        recent_df = history_df.tail(period)
        all_numbers = []
        for col in num_cols:
            all_numbers.extend(recent_df[col].dropna().astype(int).tolist())
        
        freq = Counter(all_numbers)
        total = len(all_numbers)
        
        # 计算每个号码的出现概率
        probs = {num: count / total for num, count in freq.items()}
        
        # 补充未出现的号码
        for num in range(1, 81):
            if num not in probs:
                probs[num] = 0
        
        results[period] = {
            'frequency': freq,
            'probability': probs,
            'top_20': [num for num, _ in freq.most_common(20)],
            'top_15': [num for num, _ in freq.most_common(15)],
            'top_10': [num for num, _ in freq.most_common(10)]
        }
    
    return results


def calculate_number_scores(history_df, predictions_df=None):
    """
    综合计算每个号码的得分
    考虑因素：
    1. 历史频率
    2. 近期趋势
    3. 遗漏值
    4. 预测模型支持度
    """
    num_cols = [f'num_{i}' for i in range(1, 21)]
    
    scores = {num: 0 for num in range(1, 81)}
    
    # 1. 全局历史频率得分（权重：20%）
    all_numbers = []
    for col in num_cols:
        all_numbers.extend(history_df[col].dropna().astype(int).tolist())
    global_freq = Counter(all_numbers)
    max_freq = max(global_freq.values()) if global_freq else 1
    
    for num in range(1, 81):
        scores[num] += 0.20 * (global_freq.get(num, 0) / max_freq)
    
    # 2. 近期热度得分（30天，权重：25%）
    recent_30 = history_df.tail(30)
    recent_numbers = []
    for col in num_cols:
        recent_numbers.extend(recent_30[col].dropna().astype(int).tolist())
    recent_freq = Counter(recent_numbers)
    max_recent = max(recent_freq.values()) if recent_freq else 1
    
    for num in range(1, 81):
        scores[num] += 0.25 * (recent_freq.get(num, 0) / max_recent)
    
    # 3. 短期热度得分（7天，权重：20%）
    recent_7 = history_df.tail(7)
    short_numbers = []
    for col in num_cols:
        short_numbers.extend(recent_7[col].dropna().astype(int).tolist())
    short_freq = Counter(short_numbers)
    max_short = max(short_freq.values()) if short_freq else 1
    
    for num in range(1, 81):
        scores[num] += 0.20 * (short_freq.get(num, 0) / max_short)
    
    # 4. 遗漏值回补得分（权重：15%）
    last_appearance = {}
    for num in range(1, 81):
        for idx in range(len(history_df) - 1, -1, -1):
            row_nums = set()
            for col in num_cols:
                row_nums.add(int(history_df.iloc[idx][col]))
            if num in row_nums:
                last_appearance[num] = len(history_df) - 1 - idx
                break
        if num not in last_appearance:
            last_appearance[num] = len(history_df)
    
    max_missing = max(last_appearance.values()) if last_appearance else 1
    # 遗漏值适中的号码得分更高（不是太热也不是太冷）
    for num in range(1, 81):
        missing = last_appearance.get(num, 0)
        # 遗漏5-15期的号码得分较高
        if 5 <= missing <= 15:
            scores[num] += 0.15
        elif 3 <= missing <= 20:
            scores[num] += 0.10
        else:
            scores[num] += 0.05 * (1 - abs(missing - 10) / max_missing)
    
    # 5. 模型预测支持度（权重：20%）
    if predictions_df is not None:
        pred_num_cols = [f'number_{i}' for i in range(1, 21)]
        model_support = Counter()
        
        for _, row in predictions_df.iterrows():
            for col in pred_num_cols:
                val = row[col]
                if pd.notna(val) and 1 <= int(val) <= 80:
                    model_support[int(val)] += 1
        
        max_support = max(model_support.values()) if model_support else 1
        for num in range(1, 81):
            scores[num] += 0.20 * (model_support.get(num, 0) / max_support)
    
    return scores


def generate_final_predictions(scores, history_df, predictions_df=None):
    """
    生成最终预测号码
    """
    # 按得分排序
    sorted_numbers = sorted(scores.items(), key=lambda x: -x[1])
    
    # Top N 预测
    top_20 = [num for num, _ in sorted_numbers[:20]]
    top_15 = [num for num, _ in sorted_numbers[:15]]
    top_10 = [num for num, _ in sorted_numbers[:10]]
    top_7 = [num for num, _ in sorted_numbers[:7]]
    top_4 = [num for num, _ in sorted_numbers[:4]]
    
    # 确保区间分布合理
    def ensure_zone_coverage(numbers, target_count):
        """确保每个区间都有号码覆盖"""
        zones = [(1, 20), (21, 40), (41, 60), (61, 80)]
        result = list(numbers)
        
        for start, end in zones:
            zone_nums = [n for n in result if start <= n <= end]
            if not zone_nums and target_count >= 8:
                # 从该区间选择得分最高的号码
                zone_candidates = [(n, s) for n, s in sorted_numbers if start <= n <= end]
                if zone_candidates:
                    best = zone_candidates[0][0]
                    if best not in result:
                        result.append(best)
        
        return sorted(result[:target_count])
    
    return {
        'top_20': ensure_zone_coverage(top_20, 20),
        'top_15': ensure_zone_coverage(top_15, 15),
        'top_10': ensure_zone_coverage(top_10, 10),
        'top_7': top_7,
        'top_4': top_4,
        'all_scores': sorted_numbers
    }


# ============================================================================
# 第五部分：综合分析报告
# ============================================================================

def generate_analysis_report(history_df, predictions_df, output_dir):
    """生成综合分析报告"""
    
    print("\n" + "="*80)
    print("KL8 彩票综合分析报告")
    print("="*80)
    
    # 1. 回测分析
    print("\n" + "-"*40)
    print("【第一部分】回测分析")
    print("-"*40)
    backtest_results = rolling_backtest(history_df, [3, 7, 15, 30])
    
    # 找出最佳回测天数
    best_backtest_days = None
    best_avg_hits = 0
    for days, result in backtest_results.items():
        if 'stats' in result:
            max_hits = result['stats']['avg_hits'].max()
            if max_hits > best_avg_hits:
                best_avg_hits = max_hits
                best_backtest_days = days
    
    print(f"\n最佳回测天数: {best_backtest_days} 天 (平均命中: {best_avg_hits:.2f})")
    
    # 2. 模型/Quantile分析
    print("\n" + "-"*40)
    print("【第二部分】模型与Quantile分析")
    print("-"*40)
    model_scores = analyze_predictions_vs_history(predictions_df, history_df, 30)
    
    print("\n模型-Quantile综合评分排名（前15）：")
    print(model_scores[['model', 'quantile', 'overlap_with_hot', 'freq_score', 'total_score']].head(15))
    
    # 最佳模型和quantile
    best_model = model_scores.iloc[0]['model']
    best_quantile = model_scores.iloc[0]['quantile']
    print(f"\n最佳模型: {best_model}")
    print(f"最佳Quantile: {best_quantile}")
    
    # 3. 概率分析
    print("\n" + "-"*40)
    print("【第三部分】概率分析")
    print("-"*40)
    prob_results = probability_analysis(history_df)
    
    print("\n不同周期的高频号码：")
    for period, data in prob_results.items():
        print(f"  近{period}期 Top10: {data['top_10']}")
    
    # 4. 综合得分计算
    print("\n" + "-"*40)
    print("【第四部分】综合号码得分")
    print("-"*40)
    scores = calculate_number_scores(history_df, predictions_df)
    final_predictions = generate_final_predictions(scores, history_df, predictions_df)
    
    print("\n号码综合得分排名（前30）：")
    for i, (num, score) in enumerate(final_predictions['all_scores'][:30], 1):
        print(f"  {i:2d}. 号码 {num:2d}: {score:.4f}")
    
    # 5. 最终预测
    print("\n" + "-"*40)
    print("【第五部分】最终预测号码")
    print("-"*40)
    
    print(f"\nTop 20 预测: {final_predictions['top_20']}")
    print(f"Top 15 预测: {final_predictions['top_15']}")
    print(f"Top 10 预测: {final_predictions['top_10']}")
    print(f"Top 7 预测:  {final_predictions['top_7']}")
    print(f"Top 4 预测:  {final_predictions['top_4']}")
    
    # 6. 保存结果
    save_analysis_results(backtest_results, model_scores, prob_results, 
                          final_predictions, output_dir)
    
    return {
        'backtest': backtest_results,
        'model_scores': model_scores,
        'probability': prob_results,
        'final_predictions': final_predictions,
        'best_model': best_model,
        'best_quantile': best_quantile
    }


def save_analysis_results(backtest_results, model_scores, prob_results, 
                          final_predictions, output_dir):
    """保存分析结果到文件"""
    os.makedirs(output_dir, exist_ok=True)
    
    # 保存模型评分
    model_scores.to_csv(os.path.join(output_dir, 'model_quantile_scores.csv'), index=False)
    
    # 保存最终预测
    predictions_summary = {
        'level': ['top_20', 'top_15', 'top_10', 'top_7', 'top_4'],
        'numbers': [
            str(final_predictions['top_20']),
            str(final_predictions['top_15']),
            str(final_predictions['top_10']),
            str(final_predictions['top_7']),
            str(final_predictions['top_4'])
        ]
    }
    pd.DataFrame(predictions_summary).to_csv(
        os.path.join(output_dir, 'final_predictions_summary.csv'), index=False
    )
    
    # 保存号码得分
    scores_df = pd.DataFrame(final_predictions['all_scores'], columns=['number', 'score'])
    scores_df.to_csv(os.path.join(output_dir, 'number_scores.csv'), index=False)
    
    print(f"\n分析结果已保存到: {output_dir}")


# ============================================================================
# 主程序入口
# ============================================================================

def main():
    # 路径配置
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_path = os.path.join(project_root, 'Data', 'kl8_data.csv')
    predictions_path = os.path.join(project_root, 'Forecasted', 'kl8', '2026-01-31', 'predictions.csv')
    output_dir = os.path.join(project_root, 'Forecasted', 'kl8', '2026-01-31', 'analysis')
    
    print("="*80)
    print("KL8 彩票回测分析与预测优化系统")
    print("="*80)
    print(f"\n数据文件: {data_path}")
    print(f"预测文件: {predictions_path}")
    print(f"输出目录: {output_dir}")
    
    # 加载数据
    print("\n加载数据...")
    history_df = load_historical_data(data_path)
    print(f"历史数据: {len(history_df)} 期 ({history_df['date'].min()} 到 {history_df['date'].max()})")
    
    predictions_df = load_predictions(predictions_path)
    print(f"预测数据: {len(predictions_df)} 条记录")
    
    # 运行分析
    results = generate_analysis_report(history_df, predictions_df, output_dir)
    
    print("\n" + "="*80)
    print("分析完成!")
    print("="*80)
    
    return results


if __name__ == '__main__':
    main()
