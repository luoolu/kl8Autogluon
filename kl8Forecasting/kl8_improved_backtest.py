#!/usr/bin/env python
# -*- coding: utf-8 -*-
# @Time    : 2026-01-31
# @Author  : AI Assistant
# @File    : kl8_improved_backtest.py
# @Description: KL8彩票改进版回测分析系统 - 7天滚动回测与预测优化

import os
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from collections import Counter
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# 第一部分：数据加载与基础工具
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


def calculate_hits(predicted, actual):
    """计算命中数量"""
    return len(set(predicted) & set(actual))


# ============================================================================
# 第二部分：改进的预测策略（模拟模型预测）
# ============================================================================

class PredictionStrategy:
    """预测策略基类"""
    
    def __init__(self, train_df, num_cols):
        self.train_df = train_df
        self.num_cols = num_cols
        self.all_numbers = self._collect_all_numbers()
    
    def _collect_all_numbers(self):
        numbers = []
        for col in self.num_cols:
            numbers.extend(self.train_df[col].dropna().astype(int).tolist())
        return numbers
    
    def predict(self, top_n=20):
        raise NotImplementedError


class HotNumberStrategy(PredictionStrategy):
    """热号策略 - 选择高频号码"""
    
    def predict(self, top_n=20, lookback=None):
        if lookback:
            numbers = []
            for col in self.num_cols:
                numbers.extend(self.train_df.tail(lookback)[col].dropna().astype(int).tolist())
        else:
            numbers = self.all_numbers
        freq = Counter(numbers)
        return [num for num, _ in freq.most_common(top_n)]


class ColdNumberStrategy(PredictionStrategy):
    """冷号策略 - 选择低频或遗漏号码"""
    
    def predict(self, top_n=20):
        freq = Counter(self.all_numbers)
        all_possible = set(range(1, 81))
        # 按频率升序排列
        sorted_nums = sorted(all_possible, key=lambda x: freq.get(x, 0))
        return sorted_nums[:top_n]


class MissingValueStrategy(PredictionStrategy):
    """遗漏值策略 - 选择遗漏期数大的号码"""
    
    def predict(self, top_n=20):
        last_appearance = {}
        for num in range(1, 81):
            for idx in range(len(self.train_df) - 1, -1, -1):
                row_nums = get_actual_numbers(self.train_df.iloc[idx], self.num_cols)
                if num in row_nums:
                    last_appearance[num] = len(self.train_df) - 1 - idx
                    break
            if num not in last_appearance:
                last_appearance[num] = len(self.train_df)
        
        sorted_nums = sorted(last_appearance.items(), key=lambda x: -x[1])
        return [num for num, _ in sorted_nums[:top_n]]


class WeightedMovingAverageStrategy(PredictionStrategy):
    """加权移动平均策略 - 模拟时间序列预测"""
    
    def predict(self, top_n=20, window=7):
        predictions = []
        for col in self.num_cols:
            recent_vals = self.train_df[col].tail(window).dropna().tolist()
            if len(recent_vals) > 0:
                weights = list(range(1, len(recent_vals) + 1))
                wma_val = int(round(np.average(recent_vals, weights=weights)))
                predictions.append(max(1, min(80, wma_val)))
        return sorted(list(set(predictions)))[:top_n]


class QuantileStrategy(PredictionStrategy):
    """分位数策略 - 模拟quantile预测"""
    
    def predict(self, top_n=20, quantile=0.5, window=30):
        predictions = []
        for col in self.num_cols:
            recent_vals = self.train_df[col].tail(window).dropna()
            if len(recent_vals) > 0:
                q_val = int(round(recent_vals.quantile(quantile)))
                predictions.append(max(1, min(80, q_val)))
        return sorted(list(set(predictions)))[:top_n]


class ZoneBalancedStrategy(PredictionStrategy):
    """区间均衡策略 - 确保各区间覆盖"""
    
    def predict(self, top_n=20, lookback=30):
        numbers = []
        for col in self.num_cols:
            numbers.extend(self.train_df.tail(lookback)[col].dropna().astype(int).tolist())
        freq = Counter(numbers)
        
        zone_numbers = []
        zones = [(1, 20), (21, 40), (41, 60), (61, 80)]
        per_zone = top_n // 4
        
        for start, end in zones:
            zone_freq = {k: v for k, v in freq.items() if start <= k <= end}
            zone_hot = sorted(zone_freq.items(), key=lambda x: -x[1])[:per_zone + 2]
            zone_numbers.extend([num for num, _ in zone_hot])
        
        return sorted(zone_numbers)[:top_n]


class HybridStrategy(PredictionStrategy):
    """混合策略 - 综合多种方法"""
    
    def predict(self, top_n=20):
        # 短期热号(权重40%)
        hot_7 = HotNumberStrategy(self.train_df, self.num_cols).predict(30, lookback=7)
        # 中期热号(权重30%)
        hot_30 = HotNumberStrategy(self.train_df, self.num_cols).predict(30, lookback=30)
        # WMA预测(权重20%)
        wma = WeightedMovingAverageStrategy(self.train_df, self.num_cols).predict(25)
        # 遗漏值回补(权重10%)
        missing = MissingValueStrategy(self.train_df, self.num_cols).predict(15)
        
        # 综合评分
        scores = Counter()
        for num in hot_7[:20]:
            scores[num] += 4
        for num in hot_30[:20]:
            scores[num] += 3
        for num in wma[:20]:
            scores[num] += 2
        for num in missing[:10]:
            scores[num] += 1
        
        sorted_nums = sorted(scores.items(), key=lambda x: -x[1])
        return [num for num, _ in sorted_nums[:top_n]]


# ============================================================================
# 第三部分：7天滚动回测系统
# ============================================================================

def run_7day_rolling_backtest(history_df, num_cols):
    """
    执行7天滚动回测
    模拟过去7天每天的预测并与实际结果对比
    """
    print("\n" + "="*80)
    print("【7天滚动回测分析】")
    print("="*80)
    
    results = []
    
    # 获取最近8天的数据（7天回测 + 确保有足够训练数据）
    # 回测第N天 = 用N天之前的数据预测第N天
    total_rows = len(history_df)
    
    for days_back in range(7, 0, -1):
        test_idx = total_rows - days_back
        if test_idx < 100:  # 确保有足够训练数据
            continue
        
        # 训练数据：test_idx之前的所有数据
        train_df = history_df.iloc[:test_idx].copy()
        
        # 测试数据（实际开奖）
        test_row = history_df.iloc[test_idx]
        test_date = test_row['date']
        actual_numbers = get_actual_numbers(test_row, num_cols)
        
        print(f"\n{'─'*60}")
        print(f"回测日期: {test_date.strftime('%Y-%m-%d')} (距今{days_back}天)")
        print(f"实际开奖: {sorted(actual_numbers)}")
        
        # 运行各种预测策略
        strategies = {
            'hot_7': HotNumberStrategy(train_df, num_cols).predict(20, lookback=7),
            'hot_15': HotNumberStrategy(train_df, num_cols).predict(20, lookback=15),
            'hot_30': HotNumberStrategy(train_df, num_cols).predict(20, lookback=30),
            'cold': ColdNumberStrategy(train_df, num_cols).predict(20),
            'missing': MissingValueStrategy(train_df, num_cols).predict(20),
            'wma_7': WeightedMovingAverageStrategy(train_df, num_cols).predict(20, window=7),
            'wma_15': WeightedMovingAverageStrategy(train_df, num_cols).predict(20, window=15),
            'quantile_0.3': QuantileStrategy(train_df, num_cols).predict(20, quantile=0.3),
            'quantile_0.5': QuantileStrategy(train_df, num_cols).predict(20, quantile=0.5),
            'quantile_0.7': QuantileStrategy(train_df, num_cols).predict(20, quantile=0.7),
            'zone_balanced': ZoneBalancedStrategy(train_df, num_cols).predict(20),
            'hybrid': HybridStrategy(train_df, num_cols).predict(20),
        }
        
        # 评估每种策略
        day_results = []
        for strategy_name, predicted in strategies.items():
            hits = calculate_hits(predicted, actual_numbers)
            day_results.append({
                'date': test_date,
                'days_back': days_back,
                'strategy': strategy_name,
                'predicted': predicted,
                'actual': list(actual_numbers),
                'hits': hits,
                'hit_rate': hits / 20
            })
        
        # 显示当天最佳策略
        best = max(day_results, key=lambda x: x['hits'])
        print(f"最佳策略: {best['strategy']} (命中{best['hits']}个)")
        print(f"预测号码: {best['predicted']}")
        
        results.extend(day_results)
    
    return pd.DataFrame(results)


def analyze_backtest_results(backtest_df):
    """分析回测结果"""
    print("\n" + "="*80)
    print("【回测结果统计分析】")
    print("="*80)
    
    # 按策略统计
    strategy_stats = backtest_df.groupby('strategy').agg({
        'hits': ['mean', 'std', 'min', 'max', 'sum']
    }).round(3)
    strategy_stats.columns = ['平均命中', '标准差', '最小', '最大', '总命中']
    strategy_stats = strategy_stats.sort_values('平均命中', ascending=False)
    
    print("\n各策略7天回测表现：")
    print(strategy_stats)
    
    # 找出最佳策略
    best_strategy = strategy_stats.index[0]
    best_avg_hits = strategy_stats.iloc[0]['平均命中']
    
    print(f"\n✓ 最佳策略: {best_strategy} (平均命中: {best_avg_hits:.2f})")
    
    # 按天统计
    daily_stats = backtest_df.groupby('date').apply(
        lambda x: x.loc[x['hits'].idxmax()]
    )[['strategy', 'hits']]
    
    print("\n每日最佳策略：")
    for date, row in daily_stats.iterrows():
        print(f"  {date.strftime('%Y-%m-%d')}: {row['strategy']} (命中{row['hits']}个)")
    
    return strategy_stats, best_strategy


# ============================================================================
# 第四部分：预测文件分析与问题诊断
# ============================================================================

def analyze_predictions_quality(predictions_df, history_df, num_cols):
    """分析预测文件质量，诊断问题"""
    print("\n" + "="*80)
    print("【预测质量诊断】")
    print("="*80)
    
    pred_num_cols = [f'number_{i}' for i in range(1, 21)]
    
    # 收集近期历史号码
    recent_30 = history_df.tail(30)
    recent_numbers = []
    for col in num_cols:
        recent_numbers.extend(recent_30[col].dropna().astype(int).tolist())
    recent_freq = Counter(recent_numbers)
    hot_30 = set([num for num, _ in recent_freq.most_common(30)])
    
    recent_7 = history_df.tail(7)
    recent_7_numbers = []
    for col in num_cols:
        recent_7_numbers.extend(recent_7[col].dropna().astype(int).tolist())
    recent_7_freq = Counter(recent_7_numbers)
    hot_7 = set([num for num, _ in recent_7_freq.most_common(25)])
    
    # 分析每个模型-quantile组合
    analysis_results = []
    
    for _, row in predictions_df.iterrows():
        model = row['model']
        quantile = row['quantile']
        
        predicted = []
        for col in pred_num_cols:
            if pd.notna(row[col]):
                val = int(row[col])
                if 1 <= val <= 80:
                    predicted.append(val)
        
        if not predicted:
            continue
        
        # 分析指标
        overlap_30 = len(set(predicted) & hot_30)
        overlap_7 = len(set(predicted) & hot_7)
        
        # 区间分布
        zones = [(1, 20), (21, 40), (41, 60), (61, 80)]
        zone_dist = [len([n for n in predicted if s <= n <= e]) for s, e in zones]
        zone_balance = 1 - (np.std(zone_dist) / np.mean(zone_dist) if np.mean(zone_dist) > 0 else 1)
        
        # 连号检查
        consecutive = sum(1 for i in range(len(predicted)-1) if predicted[i+1] - predicted[i] == 1)
        
        # 奇偶比
        odd_count = len([n for n in predicted if n % 2 == 1])
        even_count = len(predicted) - odd_count
        odd_even_balance = 1 - abs(odd_count - even_count) / len(predicted)
        
        analysis_results.append({
            'model': model,
            'quantile': quantile,
            'predicted': predicted,
            'overlap_30d': overlap_30,
            'overlap_7d': overlap_7,
            'zone_balance': round(zone_balance, 3),
            'consecutive': consecutive,
            'odd_even_balance': round(odd_even_balance, 3),
            'zone_dist': zone_dist
        })
    
    analysis_df = pd.DataFrame(analysis_results)
    
    # 诊断问题
    print("\n问题诊断：")
    
    # 1. 检查热号覆盖
    avg_overlap_30 = analysis_df['overlap_30d'].mean()
    avg_overlap_7 = analysis_df['overlap_7d'].mean()
    print(f"  1. 与近30天热号平均重叠: {avg_overlap_30:.1f}/20 个")
    print(f"     与近7天热号平均重叠: {avg_overlap_7:.1f}/20 个")
    
    if avg_overlap_30 < 8:
        print("     ⚠️ 问题：预测号码与近期热号重叠过少，可能遗漏高概率号码")
    
    # 2. 检查区间分布
    avg_balance = analysis_df['zone_balance'].mean()
    print(f"  2. 区间分布均衡度: {avg_balance:.3f} (1.0为完美均衡)")
    
    if avg_balance < 0.7:
        print("     ⚠️ 问题：区间分布不均衡，某些区间覆盖不足")
    
    # 3. 检查模型一致性
    model_overlap = {}
    for m1 in analysis_df['model'].unique():
        m1_preds = set()
        for _, r in analysis_df[analysis_df['model'] == m1].iterrows():
            m1_preds.update(r['predicted'])
        model_overlap[m1] = m1_preds
    
    # 找出所有模型共同预测的号码
    common_numbers = None
    for preds in model_overlap.values():
        if common_numbers is None:
            common_numbers = preds
        else:
            common_numbers = common_numbers & preds
    
    print(f"  3. 所有模型共同预测的号码: {sorted(common_numbers) if common_numbers else '无'}")
    
    return analysis_df


def calculate_improved_scores(history_df, predictions_df, backtest_results, num_cols):
    """
    改进的号码评分系统
    基于回测结果动态调整权重
    """
    print("\n" + "="*80)
    print("【改进号码评分系统】")
    print("="*80)
    
    pred_num_cols = [f'number_{i}' for i in range(1, 21)]
    
    # 根据回测结果确定最佳策略权重
    if backtest_results is not None and len(backtest_results) > 0:
        strategy_perf = backtest_results.groupby('strategy')['hits'].mean()
        total_perf = strategy_perf.sum()
        strategy_weights = (strategy_perf / total_perf).to_dict()
    else:
        strategy_weights = {
            'hot_7': 0.20, 'hot_15': 0.15, 'hot_30': 0.10,
            'wma_7': 0.15, 'hybrid': 0.20, 'zone_balanced': 0.10,
            'quantile_0.5': 0.10
        }
    
    print(f"\n策略权重(基于回测):")
    for s, w in sorted(strategy_weights.items(), key=lambda x: -x[1])[:5]:
        print(f"  {s}: {w:.3f}")
    
    scores = {num: 0.0 for num in range(1, 81)}
    
    # 1. 短期热度(近7天) - 动态权重
    weight_7d = strategy_weights.get('hot_7', 0.15) * 2
    recent_7 = history_df.tail(7)
    numbers_7 = []
    for col in num_cols:
        numbers_7.extend(recent_7[col].dropna().astype(int).tolist())
    freq_7 = Counter(numbers_7)
    max_freq_7 = max(freq_7.values()) if freq_7 else 1
    
    for num in range(1, 81):
        scores[num] += weight_7d * (freq_7.get(num, 0) / max_freq_7)
    
    # 2. 中期热度(近15天)
    weight_15d = strategy_weights.get('hot_15', 0.12) * 2
    recent_15 = history_df.tail(15)
    numbers_15 = []
    for col in num_cols:
        numbers_15.extend(recent_15[col].dropna().astype(int).tolist())
    freq_15 = Counter(numbers_15)
    max_freq_15 = max(freq_15.values()) if freq_15 else 1
    
    for num in range(1, 81):
        scores[num] += weight_15d * (freq_15.get(num, 0) / max_freq_15)
    
    # 3. 长期趋势(近30天)
    weight_30d = strategy_weights.get('hot_30', 0.08) * 2
    recent_30 = history_df.tail(30)
    numbers_30 = []
    for col in num_cols:
        numbers_30.extend(recent_30[col].dropna().astype(int).tolist())
    freq_30 = Counter(numbers_30)
    max_freq_30 = max(freq_30.values()) if freq_30 else 1
    
    for num in range(1, 81):
        scores[num] += weight_30d * (freq_30.get(num, 0) / max_freq_30)
    
    # 4. 遗漏值回补(适度遗漏的号码)
    weight_missing = 0.15
    last_appearance = {}
    for num in range(1, 81):
        for idx in range(len(history_df) - 1, -1, -1):
            row_nums = get_actual_numbers(history_df.iloc[idx], num_cols)
            if num in row_nums:
                last_appearance[num] = len(history_df) - 1 - idx
                break
        if num not in last_appearance:
            last_appearance[num] = len(history_df)
    
    for num in range(1, 81):
        missing = last_appearance.get(num, 0)
        # 遗漏3-10期的号码得分较高(回补概率高)
        if 3 <= missing <= 7:
            scores[num] += weight_missing * 1.0
        elif 7 < missing <= 12:
            scores[num] += weight_missing * 0.8
        elif 1 <= missing < 3:
            scores[num] += weight_missing * 0.5
        else:
            scores[num] += weight_missing * 0.3
    
    # 5. 模型预测共识(多模型支持)
    weight_model = 0.20
    if predictions_df is not None:
        model_support = Counter()
        for _, row in predictions_df.iterrows():
            for col in pred_num_cols:
                if pd.notna(row[col]):
                    val = int(row[col])
                    if 1 <= val <= 80:
                        model_support[val] += 1
        
        max_support = max(model_support.values()) if model_support else 1
        for num in range(1, 81):
            scores[num] += weight_model * (model_support.get(num, 0) / max_support)
    
    # 6. 连号惩罚/奖励
    # 检查近期连号出现频率
    consecutive_bonus = 0.05
    for num in range(1, 80):
        both_appeared = 0
        for idx in range(max(0, len(history_df)-7), len(history_df)):
            row_nums = get_actual_numbers(history_df.iloc[idx], num_cols)
            if num in row_nums and (num+1) in row_nums:
                both_appeared += 1
        if both_appeared >= 2:
            scores[num] += consecutive_bonus
            scores[num+1] += consecutive_bonus
    
    return scores


def generate_optimized_predictions(scores, history_df, num_cols):
    """生成优化后的预测号码"""
    print("\n" + "="*80)
    print("【优化预测结果】")
    print("="*80)
    
    # 按得分排序
    sorted_scores = sorted(scores.items(), key=lambda x: -x[1])
    
    # 确保区间覆盖的函数
    def ensure_coverage(candidates, target_count):
        zones = [(1, 20), (21, 40), (41, 60), (61, 80)]
        result = []
        used = set()
        
        # 首先从每个区间选择top号码
        if target_count >= 8:
            for start, end in zones:
                zone_candidates = [(n, s) for n, s in candidates if start <= n <= end and n not in used]
                if zone_candidates:
                    per_zone = max(1, target_count // 4)
                    for n, _ in zone_candidates[:per_zone]:
                        result.append(n)
                        used.add(n)
        
        # 补充剩余名额
        for n, _ in candidates:
            if len(result) >= target_count:
                break
            if n not in used:
                result.append(n)
                used.add(n)
        
        return sorted(result[:target_count])
    
    predictions = {
        'top_4': [n for n, _ in sorted_scores[:4]],
        'top_7': [n for n, _ in sorted_scores[:7]],
        'top_10': ensure_coverage(sorted_scores, 10),
        'top_15': ensure_coverage(sorted_scores, 15),
        'top_20': ensure_coverage(sorted_scores, 20),
        'all_scores': sorted_scores
    }
    
    # 显示结果
    print(f"\n🎯 Top 4:  {sorted(predictions['top_4'])}")
    print(f"🎯 Top 7:  {sorted(predictions['top_7'])}")
    print(f"🎯 Top 10: {predictions['top_10']}")
    print(f"🎯 Top 15: {predictions['top_15']}")
    print(f"🎯 Top 20: {predictions['top_20']}")
    
    # 显示号码得分
    print("\n号码综合得分(Top 30):")
    for i, (num, score) in enumerate(sorted_scores[:30], 1):
        freq_7 = sum(1 for idx in range(max(0, len(history_df)-7), len(history_df))
                    if num in get_actual_numbers(history_df.iloc[idx], num_cols))
        print(f"  {i:2d}. 号码 {num:2d}: {score:.4f} (近7期出现{freq_7}次)")
    
    return predictions


# ============================================================================
# 第五部分：保存结果
# ============================================================================

def save_improved_results(backtest_df, analysis_df, predictions, output_dir):
    """保存改进后的分析结果"""
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. 保存7天回测详细结果
    backtest_file = os.path.join(output_dir, 'backtest_7days_detail.csv')
    backtest_df.to_csv(backtest_file, index=False)
    print(f"\n✓ 7天回测详情已保存: {backtest_file}")
    
    # 2. 保存每日回测汇总
    daily_summary = backtest_df.groupby(['date', 'strategy']).agg({
        'hits': 'first',
        'hit_rate': 'first'
    }).reset_index()
    daily_best = backtest_df.loc[backtest_df.groupby('date')['hits'].idxmax()]
    daily_best[['date', 'strategy', 'hits', 'predicted']].to_csv(
        os.path.join(output_dir, 'backtest_daily_best.csv'), index=False
    )
    
    # 3. 保存策略统计
    strategy_stats = backtest_df.groupby('strategy').agg({
        'hits': ['mean', 'std', 'min', 'max']
    }).round(3)
    strategy_stats.columns = ['avg_hits', 'std', 'min', 'max']
    strategy_stats.to_csv(os.path.join(output_dir, 'strategy_performance.csv'))
    
    # 4. 保存预测质量分析
    if analysis_df is not None:
        analysis_df.to_csv(os.path.join(output_dir, 'prediction_quality_analysis.csv'), index=False)
    
    # 5. 保存最终优化预测
    final_pred = {
        'level': ['top_4', 'top_7', 'top_10', 'top_15', 'top_20'],
        'numbers': [
            str(sorted(predictions['top_4'])),
            str(sorted(predictions['top_7'])),
            str(predictions['top_10']),
            str(predictions['top_15']),
            str(predictions['top_20'])
        ]
    }
    pd.DataFrame(final_pred).to_csv(
        os.path.join(output_dir, 'optimized_predictions.csv'), index=False
    )
    
    # 6. 保存号码得分
    scores_df = pd.DataFrame(predictions['all_scores'], columns=['number', 'score'])
    scores_df.to_csv(os.path.join(output_dir, 'number_scores_improved.csv'), index=False)
    
    # 7. 生成综合报告
    generate_report(backtest_df, analysis_df, predictions, output_dir)
    
    print(f"✓ 所有结果已保存到: {output_dir}")


def generate_report(backtest_df, analysis_df, predictions, output_dir):
    """生成Markdown格式综合报告"""
    report_path = os.path.join(output_dir, 'IMPROVED_ANALYSIS_REPORT.md')
    
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("# KL8彩票改进分析报告\n\n")
        f.write(f"**生成时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        
        # 回测结果
        f.write("## 一、7天滚动回测结果\n\n")
        
        strategy_stats = backtest_df.groupby('strategy')['hits'].agg(['mean', 'std', 'max']).round(2)
        strategy_stats = strategy_stats.sort_values('mean', ascending=False)
        
        f.write("### 策略表现排名\n\n")
        f.write("| 策略 | 平均命中 | 标准差 | 最大命中 |\n")
        f.write("|------|----------|--------|----------|\n")
        for strategy, row in strategy_stats.iterrows():
            f.write(f"| {strategy} | {row['mean']:.2f} | {row['std']:.2f} | {row['max']:.0f} |\n")
        
        f.write(f"\n**最佳策略**: {strategy_stats.index[0]} (平均命中: {strategy_stats.iloc[0]['mean']:.2f})\n\n")
        
        # 每日回测
        f.write("### 每日回测详情\n\n")
        daily_best = backtest_df.loc[backtest_df.groupby('date')['hits'].idxmax()]
        f.write("| 日期 | 最佳策略 | 命中数 |\n")
        f.write("|------|----------|--------|\n")
        for _, row in daily_best.iterrows():
            f.write(f"| {row['date'].strftime('%Y-%m-%d')} | {row['strategy']} | {row['hits']} |\n")
        
        avg_best = daily_best['hits'].mean()
        f.write(f"\n**7天平均最佳命中**: {avg_best:.2f}\n\n")
        
        # 最终预测
        f.write("## 二、优化预测号码\n\n")
        f.write(f"- **Top 4**: {sorted(predictions['top_4'])}\n")
        f.write(f"- **Top 7**: {sorted(predictions['top_7'])}\n")
        f.write(f"- **Top 10**: {predictions['top_10']}\n")
        f.write(f"- **Top 15**: {predictions['top_15']}\n")
        f.write(f"- **Top 20**: {predictions['top_20']}\n\n")
        
        # 号码分析
        f.write("## 三、高分号码分析\n\n")
        f.write("| 排名 | 号码 | 得分 |\n")
        f.write("|------|------|------|\n")
        for i, (num, score) in enumerate(predictions['all_scores'][:20], 1):
            f.write(f"| {i} | {num} | {score:.4f} |\n")
        
        f.write("\n---\n")
        f.write("*本报告基于历史数据统计分析生成，仅供参考*\n")
    
    print(f"✓ 分析报告已保存: {report_path}")


# ============================================================================
# 主程序
# ============================================================================

def main():
    # 路径配置
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_path = os.path.join(project_root, 'Data', 'kl8_data.csv')
    predictions_path = os.path.join(project_root, 'Forecasted', 'kl8', '2026-01-31', 'predictions.csv')
    output_dir = os.path.join(project_root, 'Forecasted', 'kl8', '2026-01-31', 'analysis_improved')
    
    num_cols = [f'num_{i}' for i in range(1, 21)]
    
    print("="*80)
    print("KL8 彩票改进版回测分析系统")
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
    
    # 1. 执行7天滚动回测
    backtest_df = run_7day_rolling_backtest(history_df, num_cols)
    
    # 2. 分析回测结果
    strategy_stats, best_strategy = analyze_backtest_results(backtest_df)
    
    # 3. 分析预测质量
    analysis_df = analyze_predictions_quality(predictions_df, history_df, num_cols)
    
    # 4. 计算改进评分
    scores = calculate_improved_scores(history_df, predictions_df, backtest_df, num_cols)
    
    # 5. 生成优化预测
    predictions = generate_optimized_predictions(scores, history_df, num_cols)
    
    # 6. 保存结果
    save_improved_results(backtest_df, analysis_df, predictions, output_dir)
    
    print("\n" + "="*80)
    print("分析完成!")
    print("="*80)


if __name__ == "__main__":
    main()
