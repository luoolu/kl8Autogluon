#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
日间变动信号深度实验 — Delta Signal Analysis & Optimization
===========================================================

核心问题: 用户反馈 "目前的方案总是把潜在的号码淘汰了"

实验项目:
  1. Delta信号独立评估: 正Delta vs 负Delta 各自命中率
  2. HighVote+Falling硬排除的误杀率分析
  3. Rank归一化 vs Sigmoid归一化 vs MinMax归一化对比
  4. Delta作为加分(只加不减) vs 当前方案(加减都有)
  5. 淘汰机制剖析: 统计被淘汰号码的实际命中率
  6. 最佳delta阈值搜索

评估方法: 100天滚动回测, 精确统计
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime, timedelta
from collections import defaultdict, Counter

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / 'Tools'))

PRED_DIR = PROJECT_ROOT / 'Forecasted' / 'kl8'
DATA_PATH = PROJECT_ROOT / 'Data' / 'kl8_data.csv'


def load_actual_draws():
    """加载实际开奖数据"""
    df = pd.read_csv(DATA_PATH)
    draws = {}
    for _, row in df.iterrows():
        date = row['date'].strip()
        nums = set()
        for i in range(1, 21):
            nums.add(int(row[f'num_{i}']))
        draws[date] = nums
    return draws


def load_predictions_raw(date_str):
    """加载原始预测数据"""
    pred_file = PRED_DIR / date_str / 'predictions.csv'
    if not pred_file.exists():
        return None
    df = pd.read_csv(pred_file)
    result = {}
    for _, row in df.iterrows():
        model = row['model']
        quantile = str(row['quantile'])
        nums = set()
        for i in range(1, 21):
            v = row.get(f'number_{i}', None)
            if pd.notna(v):
                n = int(round(float(v)))
                if 1 <= n <= 80:
                    nums.add(n)
        if model not in result:
            result[model] = {}
        result[model][quantile] = {'set': nums}
    return result


def compute_delta_scores(today_preds, yest_preds):
    """计算delta信号 (复刻引擎逻辑)"""
    q_weights = {'0.8': 2.5, 'mean': 2.0, '0.5': 1.5, '0.2': 1.0}
    scores = defaultdict(float)

    for q_str, w in q_weights.items():
        t_counter = Counter()
        y_counter = Counter()
        for m in today_preds:
            if q_str in today_preds[m]:
                for n in today_preds[m][q_str]['set']:
                    t_counter[n] += 1
        for m in yest_preds:
            if q_str in yest_preds[m]:
                for n in yest_preds[m][q_str]['set']:
                    y_counter[n] += 1
        for n in range(1, 81):
            delta = t_counter.get(n, 0) - y_counter.get(n, 0)
            if delta != 0:
                scores[n] += delta * w

    return dict(scores)


def compute_prediction_stability(pred_raw):
    """计算预测稳定度(总票数)"""
    votes = Counter()
    for model, qs in pred_raw.items():
        if model == 'WeightedEnsemble':
            continue
        for q_str, data in qs.items():
            for n in data['set']:
                votes[n] += 1
    return dict(votes)


def normalize_rank(score_map):
    """当前引擎的rank归一化"""
    if not score_map:
        return {n: 0.5 for n in range(1, 81)}
    sorted_items = sorted(score_map.items(), key=lambda item: item[1])
    item_count = len(sorted_items)
    if item_count <= 1:
        return {n: 0.5 for n in range(1, 81)}
    rank_scores = {}
    for rank, (num, _) in enumerate(sorted_items):
        rank_scores[num] = rank / (item_count - 1)
    return {n: rank_scores.get(n, 0.5) for n in range(1, 81)}


def normalize_sigmoid(score_map, scale=5.0):
    """Sigmoid归一化 — 保留量级信息"""
    if not score_map:
        return {n: 0.5 for n in range(1, 81)}
    result = {}
    for n in range(1, 81):
        v = score_map.get(n, 0)
        result[n] = 1.0 / (1.0 + np.exp(-v / scale))
    return result


def normalize_positive_only(score_map):
    """只用正delta加分, 负delta不惩罚 (=0.5 中性)"""
    if not score_map:
        return {n: 0.5 for n in range(1, 81)}
    max_val = max(score_map.values()) if score_map else 1
    if max_val <= 0:
        return {n: 0.5 for n in range(1, 81)}
    result = {}
    for n in range(1, 81):
        v = score_map.get(n, 0)
        if v > 0:
            result[n] = 0.5 + 0.5 * (v / max_val)
        else:
            result[n] = 0.5  # 中性, 不惩罚
    return result


def normalize_asymmetric(score_map, pos_scale=1.0, neg_scale=0.3):
    """非对称归一化 — 正delta正常, 负delta削弱"""
    if not score_map:
        return {n: 0.5 for n in range(1, 81)}
    max_pos = max((v for v in score_map.values() if v > 0), default=1)
    max_neg = abs(min((v for v in score_map.values() if v < 0), default=-1))
    result = {}
    for n in range(1, 81):
        v = score_map.get(n, 0)
        if v > 0:
            result[n] = 0.5 + 0.5 * pos_scale * (v / max_pos)
        elif v < 0:
            result[n] = 0.5 - 0.5 * neg_scale * (abs(v) / max_neg)
        else:
            result[n] = 0.5
    return result


def get_available_dates():
    """获取所有有预测数据的日期"""
    dates = []
    for d in PRED_DIR.iterdir():
        if d.is_dir() and d.name.startswith('2') and (d / 'predictions.csv').exists():
            dates.append(d.name)
    return sorted(dates)


def main():
    print("=" * 70)
    print("  日间变动信号深度实验")
    print("=" * 70)

    draws = load_actual_draws()
    dates = get_available_dates()
    print(f"可用预测日期: {len(dates)} 天")
    print(f"开奖数据: {len(draws)} 期")

    # 收集有delta的日期对
    delta_days = []
    for i, date in enumerate(dates):
        if date not in draws:
            continue
        # 找前一天
        prev_date = None
        dt = datetime.strptime(date, '%Y-%m-%d')
        for days_back in range(1, 5):
            candidate = (dt - timedelta(days=days_back)).strftime('%Y-%m-%d')
            if candidate in dates:
                prev_date = candidate
                break
        if prev_date:
            delta_days.append((date, prev_date))

    # 限制最近100天
    delta_days = delta_days[-100:]
    print(f"Delta可用天数: {len(delta_days)}")

    # ================================================================
    # 实验1: Delta信号分组命中率统计
    # ================================================================
    print("\n\n" + "=" * 70)
    print("  实验1: Delta信号分桶命中率")
    print("=" * 70)

    delta_buckets = {
        'very_neg (≤-10)': [], 'neg (-10,-3]': [], 'weak_neg (-3,0)': [],
        'zero (=0)': [], 'weak_pos (0,3)': [],
        'pos [3,10)': [], 'very_pos (≥10)': []
    }

    all_delta_hit = []  # (delta_score, hit_or_not)
    hv_falling_stats = {'eliminated': 0, 'eliminated_hit': 0,
                        'kept': 0, 'kept_hit': 0}

    # 每天统计
    daily_stats = []

    for date, prev_date in delta_days:
        actual = draws.get(date, set())
        if not actual:
            continue

        today_preds = load_predictions_raw(date)
        yest_preds = load_predictions_raw(prev_date)
        if not today_preds or not yest_preds:
            continue

        delta_scores = compute_delta_scores(today_preds, yest_preds)
        stability = compute_prediction_stability(today_preds)

        day_eliminated_hit = 0
        day_eliminated_miss = 0

        for n in range(1, 81):
            d = delta_scores.get(n, 0)
            hit = 1 if n in actual else 0
            all_delta_hit.append((d, hit))

            # 分桶
            if d <= -10:
                delta_buckets['very_neg (≤-10)'].append(hit)
            elif d <= -3:
                delta_buckets['neg (-10,-3]'].append(hit)
            elif d < 0:
                delta_buckets['weak_neg (-3,0)'].append(hit)
            elif d == 0:
                delta_buckets['zero (=0)'].append(hit)
            elif d < 3:
                delta_buckets['weak_pos (0,3)'].append(hit)
            elif d < 10:
                delta_buckets['pos [3,10)'].append(hit)
            else:
                delta_buckets['very_pos (≥10)'].append(hit)

            # HighVote+Falling分析
            votes = stability.get(n, 0)
            if votes >= 25 and d <= -3:
                hv_falling_stats['eliminated'] += 1
                hv_falling_stats['eliminated_hit'] += hit
                if hit:
                    day_eliminated_hit += 1
                else:
                    day_eliminated_miss += 1
            elif votes >= 25:
                hv_falling_stats['kept'] += 1
                hv_falling_stats['kept_hit'] += hit

        daily_stats.append({
            'date': date,
            'eliminated_hit': day_eliminated_hit,
            'eliminated_miss': day_eliminated_miss,
        })

    print("\n### Delta分桶命中率:")
    print(f"{'桶':>20s}  {'样本':>6s}  {'命中率':>8s}  {'基线差':>8s}")
    print("-" * 50)
    for bucket, hits in delta_buckets.items():
        if len(hits) > 0:
            rate = np.mean(hits)
            lift = rate - 0.25
            print(f"{bucket:>20s}  {len(hits):>6d}  {rate:>7.1%}  {lift:>+7.1%}")

    # ================================================================
    # 实验2: HighVote+Falling误杀统计
    # ================================================================
    print("\n\n" + "=" * 70)
    print("  实验2: HighVote+Falling硬排除误杀分析")
    print("=" * 70)

    elim = hv_falling_stats['eliminated']
    elim_hit = hv_falling_stats['eliminated_hit']
    kept = hv_falling_stats['kept']
    kept_hit = hv_falling_stats['kept_hit']

    print(f"\n被淘汰 (HV≥25 ∩ delta≤-3):")
    print(f"  总次数: {elim}")
    print(f"  命中次数: {elim_hit}")
    print(f"  命中率: {elim_hit/max(elim,1):.1%}")
    print(f"\n未被淘汰 (HV≥25 ∩ delta>-3):")
    print(f"  总次数: {kept}")
    print(f"  命中次数: {kept_hit}")
    print(f"  命中率: {kept_hit/max(kept,1):.1%}")
    print(f"\n淘汰误杀率: {elim_hit/max(elim,1):.1%} (理想<25%)")
    print(f"淘汰正确率: {1-elim_hit/max(elim,1):.1%} (应>75%才有效)")

    # 每天被误杀的情况
    days_with_false_neg = sum(1 for d in daily_stats if d['eliminated_hit'] > 0)
    print(f"\n有误杀的天数: {days_with_false_neg}/{len(daily_stats)} ({days_with_false_neg/max(len(daily_stats),1):.1%})")

    # ================================================================
    # 实验3: Delta正向 vs 负向非对称贡献
    # ================================================================
    print("\n\n" + "=" * 70)
    print("  实验3: Delta正向vs负向 — 独立贡献测量")
    print("=" * 70)

    # Top-N by positive delta
    top_n_tests = [5, 8, 10, 15, 20]
    print(f"\n### 正Delta Top-N 命中率:")
    print(f"{'TopN':>6s}  {'总天':>6s}  {'命中率':>8s}  {'基线差':>8s}")

    for top_n in top_n_tests:
        hits = []
        for date, prev_date in delta_days:
            actual = draws.get(date, set())
            if not actual:
                continue
            today_preds = load_predictions_raw(date)
            yest_preds = load_predictions_raw(prev_date)
            if not today_preds or not yest_preds:
                continue
            delta_scores = compute_delta_scores(today_preds, yest_preds)
            if not delta_scores:
                continue
            # Top-N by positive delta
            top_pos = sorted(delta_scores.items(), key=lambda x: -x[1])[:top_n]
            for n, d in top_pos:
                if d > 0:
                    hits.append(1 if n in actual else 0)
        if hits:
            rate = np.mean(hits)
            print(f"{top_n:>6d}  {len(hits):>6d}  {rate:>7.1%}  {rate-0.25:>+7.1%}")

    # Bottom-N by negative delta (被淘汰方向)
    print(f"\n### 负Delta Bottom-N 命中率 (被淘汰方向):")
    print(f"{'BotN':>6s}  {'总天':>6s}  {'命中率':>8s}  {'基线差':>8s}  {'意义':>8s}")

    for top_n in top_n_tests:
        hits = []
        for date, prev_date in delta_days:
            actual = draws.get(date, set())
            if not actual:
                continue
            today_preds = load_predictions_raw(date)
            yest_preds = load_predictions_raw(prev_date)
            if not today_preds or not yest_preds:
                continue
            delta_scores = compute_delta_scores(today_preds, yest_preds)
            if not delta_scores:
                continue
            # Bottom-N by delta
            bot = sorted(delta_scores.items(), key=lambda x: x[1])[:top_n]
            for n, d in bot:
                if d < 0:
                    hits.append(1 if n in actual else 0)
        if hits:
            rate = np.mean(hits)
            sig = "有效✓" if rate < 0.23 else ("弱" if rate < 0.25 else "无效✗")
            print(f"{top_n:>6d}  {len(hits):>6d}  {rate:>7.1%}  {rate-0.25:>+7.1%}  {sig:>8s}")

    # ================================================================
    # 实验4: 归一化方法对比
    # ================================================================
    print("\n\n" + "=" * 70)
    print("  实验4: 归一化方法对比 (对S★+精度的影响)")
    print("=" * 70)

    normalization_methods = {
        'rank (当前)': normalize_rank,
        'sigmoid(5)': lambda m: normalize_sigmoid(m, 5.0),
        'sigmoid(3)': lambda m: normalize_sigmoid(m, 3.0),
        'positive_only': normalize_positive_only,
        'asymmetric(1.0/0.3)': lambda m: normalize_asymmetric(m, 1.0, 0.3),
        'asymmetric(1.0/0.1)': lambda m: normalize_asymmetric(m, 1.0, 0.1),
    }

    # 简化模拟: 用delta归一化后的加权分数影响来评估top排序变化
    # 我们不重跑完整引擎, 而是统计delta归一化值与命中的相关性
    for method_name, norm_fn in normalization_methods.items():
        corrs = []
        for date, prev_date in delta_days:
            actual = draws.get(date, set())
            if not actual:
                continue
            today_preds = load_predictions_raw(date)
            yest_preds = load_predictions_raw(prev_date)
            if not today_preds or not yest_preds:
                continue
            delta_scores = compute_delta_scores(today_preds, yest_preds)
            if not delta_scores:
                continue

            normed = norm_fn(delta_scores)
            # 计算归一化分与命中的pointbiserial相关
            norm_vals = [normed.get(n, 0.5) for n in range(1, 81)]
            hit_vals = [1 if n in actual else 0 for n in range(1, 81)]
            corr = np.corrcoef(norm_vals, hit_vals)[0, 1]
            if not np.isnan(corr):
                corrs.append(corr)

        mean_corr = np.mean(corrs) if corrs else 0
        print(f"  {method_name:>25s}:  mean r = {mean_corr:.4f}  (n={len(corrs)})")

    # ================================================================
    # 实验5: Delta阈值搜索 — 正面选号最佳阈值
    # ================================================================
    print("\n\n" + "=" * 70)
    print("  实验5: Delta阈值搜索 (正向选号 / 负向排除)")
    print("=" * 70)

    print("\n### 正向选号: delta≥T 的命中率")
    print(f"{'阈值':>8s}  {'总样本':>8s}  {'命中率':>8s}  {'日均个数':>8s}  {'lift':>8s}")
    for threshold in [0, 3, 5, 7, 10, 12, 15]:
        hits = []
        daily_counts = []
        for date, prev_date in delta_days:
            actual = draws.get(date, set())
            if not actual:
                continue
            today_preds = load_predictions_raw(date)
            yest_preds = load_predictions_raw(prev_date)
            if not today_preds or not yest_preds:
                continue
            delta_scores = compute_delta_scores(today_preds, yest_preds)
            if not delta_scores:
                continue
            selected = [n for n, d in delta_scores.items() if d >= threshold]
            daily_counts.append(len(selected))
            for n in selected:
                hits.append(1 if n in actual else 0)
        if hits:
            rate = np.mean(hits)
            avg_n = np.mean(daily_counts) if daily_counts else 0
            print(f"{threshold:>8d}  {len(hits):>8d}  {rate:>7.1%}  {avg_n:>8.1f}  {rate-0.25:>+7.1%}")

    print("\n### 负向排除: delta≤-T 的命中率 (应<25%才有效)")
    print(f"{'阈值':>8s}  {'总样本':>8s}  {'命中率':>8s}  {'日均个数':>8s}  {'排除有效':>10s}")
    for threshold in [0, 3, 5, 7, 10, 12, 15]:
        hits = []
        daily_counts = []
        for date, prev_date in delta_days:
            actual = draws.get(date, set())
            if not actual:
                continue
            today_preds = load_predictions_raw(date)
            yest_preds = load_predictions_raw(prev_date)
            if not today_preds or not yest_preds:
                continue
            delta_scores = compute_delta_scores(today_preds, yest_preds)
            if not delta_scores:
                continue
            avoided = [n for n, d in delta_scores.items() if d <= -threshold]
            daily_counts.append(len(avoided))
            for n in avoided:
                hits.append(1 if n in actual else 0)
        if hits:
            rate = np.mean(hits)
            avg_n = np.mean(daily_counts) if daily_counts else 0
            effective = "有效✓" if rate < 0.23 else ("边缘" if rate < 0.25 else "无效✗")
            print(f"{'-'+str(threshold):>8s}  {len(hits):>8d}  {rate:>7.1%}  {avg_n:>8.1f}  {effective:>10s}")

    # ================================================================
    # 实验6: "被淘汰号码"的真实命中率追踪
    # ================================================================
    print("\n\n" + "=" * 70)
    print("  实验6: 被各机制淘汰的号码 — 真实命中率")
    print("=" * 70)

    # 加载daily_report.json来分析
    report_analysis = {'avoid_cal_hits': [], 'avoid_hv_hits': [],
                       's_tier_hits': [], 'a_tier_hits': [],
                       'delta_top8_hits': [], 'delta_top8_not_selected_hits': []}

    for date, prev_date in delta_days:
        actual = draws.get(date, set())
        if not actual:
            continue

        report_file = PRED_DIR / date / 'daily_report.json'
        if not report_file.exists():
            continue

        with open(report_file) as f:
            report = json.load(f)

        # Avoid列表分析
        avoid = set(report.get('avoid', []))
        avoid_hv = set(report.get('avoid_hv_falling', []))
        avoid_cal = avoid - avoid_hv

        for n in avoid_cal:
            report_analysis['avoid_cal_hits'].append(1 if n in actual else 0)
        for n in avoid_hv:
            report_analysis['avoid_hv_hits'].append(1 if n in actual else 0)

        # S/A tier
        s_nums = set(report.get('s_star_plus', []))
        s_nums.update(report.get('s_regular', []))
        a_nums = set(report.get('a_tier', []))

        for n in s_nums:
            report_analysis['s_tier_hits'].append(1 if n in actual else 0)
        for n in a_nums:
            report_analysis['a_tier_hits'].append(1 if n in actual else 0)

        # Delta Top-8分析
        today_preds = load_predictions_raw(date)
        yest_preds = load_predictions_raw(prev_date)
        if today_preds and yest_preds:
            delta_scores = compute_delta_scores(today_preds, yest_preds)
            if delta_scores:
                top8_delta = set(n for n, _ in sorted(delta_scores.items(), key=lambda x: -x[1])[:8])
                selected = s_nums | a_nums
                for n in top8_delta:
                    report_analysis['delta_top8_hits'].append(1 if n in actual else 0)
                    if n not in selected:
                        report_analysis['delta_top8_not_selected_hits'].append(1 if n in actual else 0)

    print(f"\n{'机制':>30s}  {'样本':>6s}  {'命中率':>8s}  {'vs基线':>8s}")
    print("-" * 60)
    for key, hits in report_analysis.items():
        if hits:
            rate = np.mean(hits)
            name = key.replace('_', ' ')
            print(f"{name:>30s}  {len(hits):>6d}  {rate:>7.1%}  {rate-0.25:>+7.1%}")

    # ================================================================
    # 实验7: 最优策略 — Delta Top-8 ∩ 非AVOID 的命中率
    # ================================================================
    print("\n\n" + "=" * 70)
    print("  实验7: Delta补充策略 — 高Delta且未被引擎选中的号码")
    print("=" * 70)

    # 如果引擎没选但delta很高，是否应该加入?
    for delta_threshold in [5, 8, 10, 12, 15]:
        supplement_hits = []
        supplement_days = 0
        for date, prev_date in delta_days:
            actual = draws.get(date, set())
            if not actual:
                continue
            report_file = PRED_DIR / date / 'daily_report.json'
            if not report_file.exists():
                continue
            with open(report_file) as f:
                report = json.load(f)

            today_preds = load_predictions_raw(date)
            yest_preds = load_predictions_raw(prev_date)
            if not today_preds or not yest_preds:
                continue
            delta_scores = compute_delta_scores(today_preds, yest_preds)
            if not delta_scores:
                continue

            # 引擎已选
            selected = set(report.get('s_star_plus', []))
            selected.update(report.get('s_regular', []))
            selected.update(report.get('a_tier', []))
            avoid = set(report.get('avoid', []))

            # Delta高但未选且非AVOID
            supplements = [n for n, d in delta_scores.items()
                           if d >= delta_threshold and n not in selected and n not in avoid]

            if supplements:
                supplement_days += 1
                for n in supplements:
                    supplement_hits.append(1 if n in actual else 0)

        if supplement_hits:
            rate = np.mean(supplement_hits)
            avg_per_day = len(supplement_hits) / max(supplement_days, 1)
            print(f"  delta≥{delta_threshold:>2d}: {rate:.1%} ({len(supplement_hits)}样本, "
                  f"{supplement_days}天有补充, 日均{avg_per_day:.1f}个) "
                  f"{'✓值得加入' if rate > 0.27 else '✗不显著'}")

    # ================================================================
    # 实验8: HV+Falling软化 — 改为惩罚而非淘汰
    # ================================================================
    print("\n\n" + "=" * 70)
    print("  实验8: HV+Falling软化实验 — 从硬排除到软惩罚")
    print("=" * 70)

    # 对比: 当前硬排除 vs 假设不排除(只降分)
    hard_miss = 0  # 硬排除但实际命中(误杀)
    hard_correct = 0  # 硬排除且未命中(正确)
    soft_rescue_potential = []

    for date, prev_date in delta_days:
        actual = draws.get(date, set())
        if not actual:
            continue
        report_file = PRED_DIR / date / 'daily_report.json'
        if not report_file.exists():
            continue
        with open(report_file) as f:
            report = json.load(f)

        avoid_hv = set(report.get('avoid_hv_falling', []))
        s_tier = set(report.get('s_star_plus', []))

        for n in avoid_hv:
            if n in actual:
                hard_miss += 1
                # 如果这个号码原本在S tier候选中, 那就是真正的误杀
                soft_rescue_potential.append({
                    'date': date, 'num': n,
                    'was_in_s': n in s_tier,
                })
            else:
                hard_correct += 1

    total_hv = hard_miss + hard_correct
    print(f"\nHighVote+Falling硬排除统计:")
    print(f"  总排除次数: {total_hv}")
    print(f"  正确排除(未命中): {hard_correct} ({hard_correct/max(total_hv,1):.1%})")
    print(f"  误杀(实际命中): {hard_miss} ({hard_miss/max(total_hv,1):.1%})")
    print(f"  误杀比例 vs 基线25%: {hard_miss/max(total_hv,1)-0.25:+.1%}")

    if soft_rescue_potential:
        print(f"\n被误杀的详情 (共{len(soft_rescue_potential)}次):")
        for item in soft_rescue_potential[-10:]:
            print(f"  {item['date']} #{item['num']} (原在S级: {'是' if item['was_in_s'] else '否'})")

    # ================================================================
    # 汇总与建议
    # ================================================================
    print("\n\n" + "=" * 70)
    print("  汇总与建议")
    print("=" * 70)

    # 保存完整结果
    results = {
        'delta_buckets': {k: {'n': len(v), 'rate': float(np.mean(v)) if v else 0}
                          for k, v in delta_buckets.items()},
        'hv_falling': hv_falling_stats,
        'hard_miss': hard_miss,
        'hard_correct': hard_correct,
        'report_analysis': {k: {'n': len(v), 'rate': float(np.mean(v)) if v else 0}
                            for k, v in report_analysis.items()},
    }

    output_path = PROJECT_ROOT / 'Forecasted' / 'kl8_w1_backtest' / 'delta_experiment_results.json'
    os.makedirs(output_path.parent, exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\n结果已保存: {output_path}")


if __name__ == '__main__':
    main()
