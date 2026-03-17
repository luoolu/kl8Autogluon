#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
方向3: 外部信号源 — 不依赖predictions.csv的独立信息
====================================================

从历史开奖数据本身提取更深层的统计模式:
1. 号码转移矩阵 — P(n_t | n_{t-1}) 条件概率
2. 号码共现网络 — 哪些号码倾向于一起出现
3. 周期性模式 — 号码出现的周期性(如每7期回归)
4. 号码聚类 — 基于历史共现将80号码聚类, 预测哪个簇会活跃
5. 熵信号 — 选号集合的信息熵变化趋势
6. 号码"温度" — 基于最近出现频率的指数加权移动平均

108天回测验证
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path
from collections import Counter, defaultdict
from scipy import stats as sp_stats

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_PATH = PROJECT_ROOT / 'Data' / 'kl8_data.csv'
PRED_DIR = PROJECT_ROOT / 'Forecasted' / 'kl8'


def load_data():
    df = pd.read_csv(DATA_PATH)
    df['date'] = pd.to_datetime(df['date'].str.strip())
    df = df.sort_values('date').drop_duplicates(subset='date', keep='last').reset_index(drop=True)
    target_cols = [f'num_{i}' for i in range(1, 21)]
    for c in target_cols:
        df[c] = pd.to_numeric(df[c], errors='coerce')
    return df, target_cols


def get_valid_dates():
    draws = {}
    df = pd.read_csv(DATA_PATH)
    for _, row in df.iterrows():
        date = row['date'].strip()
        nums = set(int(row[f'num_{i}']) for i in range(1, 21))
        draws[date] = nums
    dates = []
    for d in sorted(PRED_DIR.iterdir()):
        if d.is_dir() and d.name.startswith('2') and (d / 'predictions.csv').exists():
            if d.name in draws:
                dates.append(d.name)
    return dates, draws


# ================================================================
# 信号1: 号码转移概率 — P(n出现 | 上期开奖集合)
# ================================================================
def signal_transition_probability(df, target_cols, test_start_idx):
    """
    构建一阶转移矩阵: 如果号码a在t期出现, 号码b在t+1期出现的概率。
    预测: 给定上期开奖集合, 计算每个号码的转移概率加权和。
    """
    nums_array = df[target_cols].values.astype(int)
    N = len(df)

    # 构建转移计数 (用训练数据)
    transition = np.zeros((81, 81))  # transition[a][b] = count(a在t期, b在t+1期)
    for i in range(test_start_idx - 1):
        curr = set(nums_array[i])
        nxt = set(nums_array[i + 1])
        for a in curr:
            for b in nxt:
                transition[a][b] += 1

    # 归一化
    row_sums = transition.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1
    trans_prob = transition / row_sums

    # 对测试期预测
    scores_by_date = {}
    for i in range(test_start_idx, N):
        date_str = df.iloc[i]['date'].strftime('%Y-%m-%d')
        prev_set = set(nums_array[i - 1])
        scores = {}
        for n in range(1, 81):
            # P(n) = avg P(n|a) for a in prev_set
            prob = np.mean([trans_prob[a][n] for a in prev_set])
            scores[n] = prob
        scores_by_date[date_str] = scores

    return scores_by_date


# ================================================================
# 信号2: 号码"温度" — 指数加权移动平均
# ================================================================
def signal_number_temperature(df, target_cols, test_start_idx, alpha=0.1):
    """
    EWMA温度: 号码最近出现越频繁, 温度越高。
    温度高=热号(可能持续), 温度低=冷号(可能回归)。
    测试两种策略: 高温选号 vs 低温选号(均值回归)。
    """
    nums_array = df[target_cols].values.astype(int)
    N = len(df)

    scores_hot = {}
    scores_cold = {}

    for i in range(test_start_idx, N):
        date_str = df.iloc[i]['date'].strftime('%Y-%m-%d')
        # 计算每个号码的EWMA温度(用截断到i-1的数据)
        temps = np.zeros(81)
        for j in range(min(i, 200)):  # 最多看200期
            idx = i - 1 - j
            if idx < 0:
                break
            decay = (1 - alpha) ** j
            drawn = set(nums_array[idx])
            for n in drawn:
                temps[n] += decay

        hot = {n: temps[n] for n in range(1, 81)}
        cold = {n: -temps[n] for n in range(1, 81)}  # 反转: 冷号得高分
        scores_hot[date_str] = hot
        scores_cold[date_str] = cold

    return scores_hot, scores_cold


# ================================================================
# 信号3: 号码周期性 — 基于gap分布的条件概率
# ================================================================
def signal_periodicity(df, target_cols, test_start_idx):
    """
    对每个号码, 统计它出现间隔(gap)的分布。
    给定当前gap, 计算P(下期出现 | gap=g)。
    """
    nums_array = df[target_cols].values.astype(int)
    N = len(df)

    # 构建gap→出现概率的条件分布(用训练数据)
    gap_hit = defaultdict(lambda: [0, 0])  # gap_hit[g] = [hit, total]
    for n in range(1, 81):
        current_gap = 0
        for i in range(test_start_idx):
            drawn = set(nums_array[i])
            if n in drawn:
                if current_gap > 0:
                    gap_hit[current_gap][0] += 1  # hit at this gap
                current_gap = 0
            else:
                current_gap += 1
                if i < test_start_idx - 1:
                    gap_hit[current_gap][1] += 1

    # P(hit | gap=g)
    gap_probs = {}
    for g, (hits, total) in gap_hit.items():
        if total > 10:
            gap_probs[g] = hits / total

    # 预测
    scores_by_date = {}
    for i in range(test_start_idx, N):
        date_str = df.iloc[i]['date'].strftime('%Y-%m-%d')
        scores = {}
        for n in range(1, 81):
            # 计算当前gap
            gap = 0
            for j in range(i - 1, max(0, i - 50) - 1, -1):
                if n in set(nums_array[j]):
                    break
                gap += 1
            prob = gap_probs.get(gap, 0.25)
            scores[n] = prob
        scores_by_date[date_str] = scores

    return scores_by_date


# ================================================================
# 信号4: 选号集合熵变化
# ================================================================
def signal_entropy_momentum(df, target_cols, test_start_idx):
    """
    计算最近几期开奖集合的信息熵。
    熵上升=号码分布变散=下期可能集中; 熵下降=号码集中=下期可能分散。
    用熵的变化方向预测号码区间偏向。
    """
    nums_array = df[target_cols].values.astype(int)
    N = len(df)

    scores_by_date = {}
    for i in range(test_start_idx, N):
        date_str = df.iloc[i]['date'].strftime('%Y-%m-%d')

        # 计算最近5期的区间熵
        recent_zone_counts = [0, 0, 0, 0]
        for j in range(max(0, i - 5), i):
            for v in nums_array[j]:
                recent_zone_counts[(v - 1) // 20] += 1
        total = sum(recent_zone_counts)
        if total > 0:
            probs = [c / total for c in recent_zone_counts]
            entropy = -sum(p * np.log2(p + 1e-10) for p in probs)
        else:
            entropy = 2.0

        # 上一期各区间偏差 → 预测均值回归
        prev_zones = [0, 0, 0, 0]
        for v in nums_array[i - 1]:
            prev_zones[(v - 1) // 20] += 1

        mean_zone = 5.0  # 期望每区5个
        scores = {}
        for n in range(1, 81):
            z = (n - 1) // 20
            deficit = mean_zone - prev_zones[z]
            # 缺失的区间号码加分
            scores[n] = max(0, deficit) * 0.5
        scores_by_date[date_str] = scores

    return scores_by_date


# ================================================================
# 信号5: 号码共现强度
# ================================================================
def signal_cooccurrence(df, target_cols, test_start_idx, top_k=5):
    """
    构建号码共现矩阵。给定上期的20个号码,
    找历史上与它们共现最多的号码作为预测。
    """
    nums_array = df[target_cols].values.astype(int)
    N = len(df)

    # 共现矩阵(用训练数据)
    cooc = np.zeros((81, 81))
    for i in range(test_start_idx):
        drawn = list(set(nums_array[i]))
        for a in drawn:
            for b in drawn:
                if a != b:
                    cooc[a][b] += 1

    # 归一化
    row_sums = cooc.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1
    cooc_norm = cooc / row_sums

    scores_by_date = {}
    for i in range(test_start_idx, N):
        date_str = df.iloc[i]['date'].strftime('%Y-%m-%d')
        prev_set = set(nums_array[i - 1])
        scores = {}
        for n in range(1, 81):
            if n in prev_set:
                scores[n] = 0  # 跳过上期已出现的(不太可能连续出现所有)
            else:
                # 与上期号码的平均共现强度
                scores[n] = np.mean([cooc_norm[a][n] for a in prev_set])
        scores_by_date[date_str] = scores

    return scores_by_date


# ================================================================
# 评估
# ================================================================
def evaluate(scores_by_date, draws, top_ns=[5, 10, 15, 20]):
    results = {}
    for top_n in top_ns:
        hits = []
        for date, scores in scores_by_date.items():
            if date not in draws:
                continue
            actual = draws[date]
            top = sorted(scores.items(), key=lambda x: -x[1])[:top_n]
            for n, s in top:
                hits.append(1 if n in actual else 0)
        if hits:
            rate = np.mean(hits)
            p = sp_stats.binomtest(sum(hits), len(hits), 0.25, alternative='greater').pvalue
            sig = '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else ''
            results[f'top{top_n}'] = {'rate': rate, 'n': len(hits), 'p': p, 'sig': sig}
    return results


def main():
    print("=" * 70)
    print("  方向3: 外部信号源 — 历史数据深层统计模式")
    print("=" * 70)

    df, target_cols = load_data()
    dates, draws = get_valid_dates()
    N = len(df)
    test_size = 108
    test_start = N - test_size
    print(f"数据: {N} 期, 测试: {test_size} 期")

    signals = {}

    # 信号1: 转移概率
    print("\n计算信号1: 转移概率...")
    signals['transition'] = signal_transition_probability(df, target_cols, test_start)

    # 信号2: 温度(EWMA)
    print("计算信号2: 号码温度...")
    hot, cold = signal_number_temperature(df, target_cols, test_start)
    signals['temperature_hot'] = hot
    signals['temperature_cold'] = cold

    # 信号3: 周期性
    print("计算信号3: 周期性...")
    signals['periodicity'] = signal_periodicity(df, target_cols, test_start)

    # 信号4: 熵动量
    print("计算信号4: 熵动量...")
    signals['entropy_momentum'] = signal_entropy_momentum(df, target_cols, test_start)

    # 信号5: 共现
    print("计算信号5: 共现强度...")
    signals['cooccurrence'] = signal_cooccurrence(df, target_cols, test_start)

    # 评估所有信号
    print("\n" + "=" * 70)
    print("  Top-N 命中率")
    print("=" * 70)

    summary = {}
    print(f"\n{'信号':>25s}  {'Top-5':>12s}  {'Top-10':>12s}  {'Top-15':>12s}  {'Top-20':>12s}")
    print("-" * 75)

    for name, data in signals.items():
        results = evaluate(data, draws)
        summary[name] = results
        cols = []
        for tn in [5, 10, 15, 20]:
            key = f'top{tn}'
            if key in results:
                r = results[key]
                cols.append(f"{r['rate']:.1%}{r['sig']}")
            else:
                cols.append("N/A")
        print(f"{name:>25s}  {cols[0]:>12s}  {cols[1]:>12s}  {cols[2]:>12s}  {cols[3]:>12s}")

    # 汇总
    print("\n" + "=" * 70)
    print("  汇总")
    print("=" * 70)

    effective = []
    for name, results in summary.items():
        for key in ['top5', 'top10']:
            r = results.get(key, {})
            if r and r.get('rate', 0) > 0.27 and r.get('p', 1) < 0.05:
                effective.append({'signal': name, 'config': key, 'rate': r['rate'], 'p': r['p'], 'sig': r['sig']})
                break

    if effective:
        print("\n有效信号:")
        for e in sorted(effective, key=lambda x: -x['rate']):
            print(f"  {e['signal']:>25s}  {e['config']}  {e['rate']:.1%}  p={e['p']:.4f}{e['sig']}")
    else:
        print("\n无有效外部信号 — 历史数据深层模式全部等于随机")

    # 保存
    output_path = Path(__file__).parent / 'results.json'
    save = {'summary': {k: {kk: {kkk: float(vvv) if isinstance(vvv, (np.floating, float)) else vvv
                                   for kkk, vvv in vv.items()} for kk, vv in v.items()} for k, v in summary.items()},
            'effective': effective}
    with open(output_path, 'w') as f:
        json.dump(save, f, indent=2, default=str)
    print(f"\n结果已保存: {output_path}")


if __name__ == '__main__':
    main()
