#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
WeightedEnsemble 位置命中模式深度分析
=====================================

分析WE预测的20个位置(num_1~num_20)中:
1. 各位置命中率分布
2. 分位×位置热力图
3. 命中邻域效应
4. 位置偏差方向
5. 连续命中模式
6. 位置命中→因子提取
7. 全模型位置对比

108天全量回测
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path
from collections import defaultdict, Counter
from scipy import stats as sp_stats

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PRED_DIR = PROJECT_ROOT / 'Forecasted' / 'kl8'
DATA_PATH = PROJECT_ROOT / 'Data' / 'kl8_data.csv'


def load_actual_draws():
    df = pd.read_csv(DATA_PATH)
    draws = {}
    for _, row in df.iterrows():
        date = row['date'].strip()
        nums = set(int(row[f'num_{i}']) for i in range(1, 21))
        draws[date] = nums
    return draws


def load_predictions_csv(date_str):
    pred_file = PRED_DIR / date_str / 'predictions.csv'
    if not pred_file.exists():
        return None
    df = pd.read_csv(pred_file)
    result = {}
    for _, row in df.iterrows():
        model = row['model']
        q = str(row['quantile'])
        vals = []
        for i in range(1, 21):
            v = row.get(f'number_{i}', None)
            vals.append(int(round(float(v))) if pd.notna(v) else None)
        if model not in result:
            result[model] = {}
        result[model][q] = vals
    return result


def get_valid_dates(draws):
    dates = []
    for d in sorted(PRED_DIR.iterdir()):
        if d.is_dir() and d.name.startswith('2') and (d / 'predictions.csv').exists():
            if d.name in draws:
                dates.append(d.name)
    return dates


def main():
    print("=" * 70)
    print("  WeightedEnsemble 位置命中模式深度分析 (108天)")
    print("=" * 70)

    draws = load_actual_draws()
    dates = get_valid_dates(draws)
    print(f"回测天数: {len(dates)}")

    # ================================================================
    # 分析1: 各位置×各分位的命中率
    # ================================================================
    print("\n" + "=" * 70)
    print("  分析1: WE 位置×分位 命中率热力图")
    print("=" * 70)

    q_list = ['0.1', '0.2', '0.3', '0.4', '0.5', '0.6', '0.7', '0.8', '0.9', 'mean']
    # hit_map[q][pos] = [hit_count, total]
    hit_map = {q: {pos: [0, 0] for pos in range(20)} for q in q_list}

    for date in dates:
        actual = draws[date]
        pred = load_predictions_csv(date)
        if not pred or 'WeightedEnsemble' not in pred:
            continue
        we = pred['WeightedEnsemble']
        for q in q_list:
            if q not in we:
                continue
            vals = we[q]
            for pos in range(20):
                if vals[pos] is not None:
                    hit_map[q][pos][1] += 1
                    if vals[pos] in actual:
                        hit_map[q][pos][0] += 1

    # 打印热力图
    print(f"\n{'位置':>6s}", end='')
    for q in q_list:
        print(f"  {q:>6s}", end='')
    print(f"  {'均值':>6s}")
    print("-" * (8 + 8 * len(q_list) + 8))

    pos_avg_rates = []
    for pos in range(20):
        rates = []
        print(f"num_{pos+1:>2d}", end='')
        for q in q_list:
            h, t = hit_map[q][pos]
            rate = h / max(t, 1)
            rates.append(rate)
            marker = '★' if rate >= 0.30 else '·' if rate >= 0.27 else ' '
            print(f"  {rate:>5.1%}{marker}", end='')
        avg = np.mean(rates)
        pos_avg_rates.append(avg)
        print(f"  {avg:>5.1%}")

    # 各分位的平均命中率
    print(f"{'分位均':>6s}", end='')
    q_avg_rates = []
    for q in q_list:
        rates = [hit_map[q][pos][0] / max(hit_map[q][pos][1], 1) for pos in range(20)]
        avg = np.mean(rates)
        q_avg_rates.append(avg)
        print(f"  {avg:>5.1%} ", end='')
    print()

    # ================================================================
    # 分析2: 位置命中率排序 — 哪些位置系统性高/低?
    # ================================================================
    print("\n" + "=" * 70)
    print("  分析2: 位置命中率排序 (q0.8)")
    print("=" * 70)

    q08_pos_rates = []
    for pos in range(20):
        h, t = hit_map['0.8'][pos]
        rate = h / max(t, 1)
        q08_pos_rates.append((pos, rate, h, t))

    q08_pos_rates.sort(key=lambda x: -x[1])
    print(f"\n{'排名':>4s}  {'位置':>6s}  {'命中率':>8s}  {'命中/总':>10s}  {'vs基线':>8s}")
    print("-" * 45)
    for rank, (pos, rate, h, t) in enumerate(q08_pos_rates, 1):
        baseline = 0.25
        print(f"{rank:>4d}  num_{pos+1:>2d}  {rate:>7.1%}  {h:>4d}/{t:<4d}  {rate-baseline:>+7.1%}")

    # 统计检验: 位置间命中率是否显著不同
    chi2_data = [[hit_map['0.8'][pos][0], hit_map['0.8'][pos][1] - hit_map['0.8'][pos][0]] for pos in range(20)]
    chi2, p_chi2 = sp_stats.chisquare([row[0] for row in chi2_data])
    print(f"\n卡方检验 (位置间均匀性): chi2={chi2:.2f}, p={p_chi2:.4f}")
    if p_chi2 < 0.05:
        print("  → 位置命中率存在显著差异! ✓")
    else:
        print("  → 位置命中率无显著差异 (均匀)")

    # ================================================================
    # 分析3: 命中邻域效应
    # ================================================================
    print("\n" + "=" * 70)
    print("  分析3: 命中邻域效应 — 相邻位置联合命中")
    print("=" * 70)

    # 如果num_k命中, num_k±1的条件命中率
    cond_hits = {-2: [], -1: [], 0: [], 1: [], 2: []}
    for date in dates:
        actual = draws[date]
        pred = load_predictions_csv(date)
        if not pred or 'WeightedEnsemble' not in pred:
            continue
        vals = pred['WeightedEnsemble'].get('0.8', [])
        if len(vals) < 20:
            continue
        for pos in range(20):
            if vals[pos] in actual:
                # pos命中了, 检查邻居
                for offset in [-2, -1, 0, 1, 2]:
                    npos = pos + offset
                    if 0 <= npos < 20 and offset != 0:
                        cond_hits[offset].append(1 if vals[npos] in actual else 0)
                    elif offset == 0:
                        cond_hits[0].append(1)

    print(f"\n条件: 当num_k命中时, num_k+offset的命中率")
    print(f"{'offset':>8s}  {'样本':>6s}  {'条件命中率':>10s}  {'vs无条件':>10s}")
    print("-" * 40)
    uncond_rate = np.mean([hit_map['0.8'][pos][0] / max(hit_map['0.8'][pos][1], 1) for pos in range(20)])
    for offset in [-2, -1, 1, 2]:
        hits = cond_hits[offset]
        if hits:
            rate = np.mean(hits)
            print(f"{offset:>+8d}  {len(hits):>6d}  {rate:>9.1%}  {rate-uncond_rate:>+9.1%}")

    # ================================================================
    # 分析4: 位置偏差方向
    # ================================================================
    print("\n" + "=" * 70)
    print("  分析4: 位置偏差方向 — 预测值vs最近实际值")
    print("=" * 70)

    # 对每个位置, 预测值与最近实际号码的偏差
    pos_bias = {pos: [] for pos in range(20)}
    for date in dates:
        actual = sorted(draws[date])
        pred = load_predictions_csv(date)
        if not pred or 'WeightedEnsemble' not in pred:
            continue
        vals = pred['WeightedEnsemble'].get('0.8', [])
        if len(vals) < 20:
            continue
        for pos in range(20):
            predicted = vals[pos]
            # 找最近的实际号码
            if actual:
                nearest = min(actual, key=lambda x: abs(x - predicted))
                bias = predicted - nearest
                pos_bias[pos].append(bias)

    print(f"\n{'位置':>6s}  {'平均偏差':>8s}  {'偏差std':>8s}  {'偏高%':>8s}  {'偏低%':>8s}  {'方向':>8s}")
    print("-" * 55)
    for pos in range(20):
        biases = pos_bias[pos]
        if biases:
            mean_b = np.mean(biases)
            std_b = np.std(biases)
            pct_high = sum(1 for b in biases if b > 0) / len(biases)
            pct_low = sum(1 for b in biases if b < 0) / len(biases)
            direction = "偏高" if mean_b > 0.5 else "偏低" if mean_b < -0.5 else "准确"
            print(f"num_{pos+1:>2d}  {mean_b:>+7.1f}  {std_b:>7.1f}  {pct_high:>7.1%}  {pct_low:>7.1%}  {direction:>8s}")

    # ================================================================
    # 分析5: 全模型位置命中率对比
    # ================================================================
    print("\n" + "=" * 70)
    print("  分析5: 全模型 q0.8 位置命中率 (取平均)")
    print("=" * 70)

    model_pos_rates = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    for date in dates:
        actual = draws[date]
        pred = load_predictions_csv(date)
        if not pred:
            continue
        for model, qs in pred.items():
            vals = qs.get('0.8', [])
            if len(vals) < 20:
                continue
            for pos in range(20):
                if vals[pos] is not None:
                    model_pos_rates[model][pos][1] += 1
                    if vals[pos] in actual:
                        model_pos_rates[model][pos][0] += 1

    print(f"\n{'模型':>35s}  {'最强位置':>10s}  {'最强率':>8s}  {'最弱位置':>10s}  {'最弱率':>8s}  {'平均':>8s}")
    print("-" * 95)
    for model in sorted(model_pos_rates.keys()):
        rates = [(pos, model_pos_rates[model][pos][0] / max(model_pos_rates[model][pos][1], 1))
                 for pos in range(20)]
        rates.sort(key=lambda x: -x[1])
        best_pos, best_rate = rates[0]
        worst_pos, worst_rate = rates[-1]
        avg_rate = np.mean([r for _, r in rates])
        print(f"{model:>35s}  num_{best_pos+1:>2d}  {best_rate:>7.1%}  "
              f"num_{worst_pos+1:>2d}  {worst_rate:>7.1%}  {avg_rate:>7.1%}")

    # ================================================================
    # 分析6: 位置命中→因子提取
    # ================================================================
    print("\n" + "=" * 70)
    print("  分析6: 因子提取 — 高命中率位置的预测值")
    print("=" * 70)

    # 找WE q0.8中命中率最高的5个位置
    top5_positions = [pos for pos, _, _, _ in q08_pos_rates[:5]]
    bot5_positions = [pos for pos, _, _, _ in q08_pos_rates[-5:]]

    print(f"\n高命中率位置(Top-5): {['num_'+str(p+1) for p in top5_positions]}")
    print(f"低命中率位置(Bot-5): {['num_'+str(p+1) for p in bot5_positions]}")

    # 因子: 只用高命中率位置的预测值
    factor_top_pos = {}
    factor_bot_pos = {}
    factor_top_minus_bot = {}

    for date in dates:
        actual = draws[date]
        pred = load_predictions_csv(date)
        if not pred or 'WeightedEnsemble' not in pred:
            continue

        # 对所有分位都取高命中率位置的值
        top_nums = Counter()
        bot_nums = Counter()
        for q in ['0.5', '0.8', 'mean', '0.7', '0.6']:
            vals = pred['WeightedEnsemble'].get(q, [])
            if len(vals) < 20:
                continue
            for pos in top5_positions:
                v = vals[pos]
                if v and 1 <= v <= 80:
                    top_nums[v] += 1
            for pos in bot5_positions:
                v = vals[pos]
                if v and 1 <= v <= 80:
                    bot_nums[v] += 1

        factor_top_pos[date] = dict(top_nums)
        factor_bot_pos[date] = dict(bot_nums)

        # 差分因子: top位置出现 - bot位置出现
        diff = {}
        for n in range(1, 81):
            diff[n] = top_nums.get(n, 0) - bot_nums.get(n, 0)
        factor_top_minus_bot[date] = diff

    # 评估因子
    for fname, fdata in [('top5_positions', factor_top_pos),
                          ('bot5_positions', factor_bot_pos),
                          ('top_minus_bot', factor_top_minus_bot)]:
        hits = []
        for date in dates:
            actual = draws[date]
            scores = fdata.get(date, {})
            if not scores:
                continue
            top = sorted(scores.items(), key=lambda x: -x[1])[:10]
            for n, s in top:
                if s > 0:
                    hits.append(1 if n in actual else 0)
        if hits:
            rate = np.mean(hits)
            p = sp_stats.binomtest(sum(hits), len(hits), 0.25, alternative='greater').pvalue
            sig = '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else ''
            print(f"  {fname:>20s}: Top-10 = {rate:.1%} (n={len(hits)}) p={p:.4f}{sig}")

    # ================================================================
    # 分析7: 跨模型位置共识 — 多模型在同一位置预测同一号码
    # ================================================================
    print("\n" + "=" * 70)
    print("  分析7: 跨模型位置共识 — 多模型同位置同号码")
    print("=" * 70)

    # 对每个位置, 统计有多少模型在q0.8预测了相同的号码
    pos_consensus_factor = {}
    for date in dates:
        actual = draws[date]
        pred = load_predictions_csv(date)
        if not pred:
            continue

        scores = Counter()
        for pos in range(20):
            pos_vals = Counter()
            for model, qs in pred.items():
                vals = qs.get('0.8', [])
                if len(vals) > pos and vals[pos] is not None:
                    v = vals[pos]
                    if 1 <= v <= 80:
                        pos_vals[v] += 1

            # 在该位置被最多模型预测的号码
            for v, count in pos_vals.items():
                if count >= 3:  # 至少3个模型在同一位置预测同一号码
                    scores[v] += count

        pos_consensus_factor[date] = dict(scores)

    # 评估
    for top_n in [5, 8, 10]:
        hits = []
        for date in dates:
            actual = draws[date]
            scores = pos_consensus_factor.get(date, {})
            if not scores:
                continue
            top = sorted(scores.items(), key=lambda x: -x[1])[:top_n]
            for n, s in top:
                if s > 0:
                    hits.append(1 if n in actual else 0)
        if hits:
            rate = np.mean(hits)
            p = sp_stats.binomtest(sum(hits), len(hits), 0.25, alternative='greater').pvalue
            sig = '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else ''
            print(f"  位置共识(≥3模型同位置) Top-{top_n}: {rate:.1%} (n={len(hits)}) p={p:.4f}{sig}")

    # ================================================================
    # 分析8: 位置命中连续性模式
    # ================================================================
    print("\n" + "=" * 70)
    print("  分析8: 连续位置命中模式")
    print("=" * 70)

    # 对每天, 找连续命中的位置段 (如num_7,num_8,num_9都命中)
    consec_stats = defaultdict(list)  # run_length → hit_rate of those numbers
    for date in dates:
        actual = draws[date]
        pred = load_predictions_csv(date)
        if not pred or 'WeightedEnsemble' not in pred:
            continue
        vals = pred['WeightedEnsemble'].get('0.8', [])
        if len(vals) < 20:
            continue

        # 构建命中向量
        hit_vec = [1 if (vals[pos] is not None and vals[pos] in actual) else 0 for pos in range(20)]

        # 找连续命中段
        run = 0
        for i in range(20):
            if hit_vec[i]:
                run += 1
            else:
                if run >= 1:
                    consec_stats[run].append(1)
                run = 0
        if run >= 1:
            consec_stats[run].append(1)

        # 统计: 每天命中了几个位置?
        total_hits = sum(hit_vec)
        consec_stats['daily_hits'].append(total_hits)

    print(f"\n每天WE q0.8的位置命中数:")
    daily_hits = consec_stats.pop('daily_hits', [])
    if daily_hits:
        print(f"  平均: {np.mean(daily_hits):.1f} / 20")
        print(f"  范围: {min(daily_hits)} ~ {max(daily_hits)}")
        print(f"  分布: {Counter(daily_hits).most_common()}")

    print(f"\n连续命中段长度分布:")
    for run_len in sorted(consec_stats.keys()):
        count = len(consec_stats[run_len])
        print(f"  连续{run_len}个: {count}次")

    # ================================================================
    # 汇总
    # ================================================================
    print("\n" + "=" * 70)
    print("  汇总")
    print("=" * 70)

    # 保存
    output_path = PROJECT_ROOT / 'Forecasted' / 'kl8_date_features_exp' / 'position_hit_analysis.json'
    results = {
        'n_days': len(dates),
        'q08_position_rates': {f'num_{pos+1}': {'rate': hit_map['0.8'][pos][0] / max(hit_map['0.8'][pos][1], 1),
                                                  'hits': hit_map['0.8'][pos][0], 'total': hit_map['0.8'][pos][1]}
                                for pos in range(20)},
        'daily_hits_avg': float(np.mean(daily_hits)) if daily_hits else 0,
    }
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\n结果已保存: {output_path}")


if __name__ == '__main__':
    main()
