#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
KL8 分位趋势跟踪分析器 v1.0

功能:
  1. 单模型分位命中趋势 — 每模型每分位的滚动命中率
  2. 跨模型分位趋势 — 同分位下多模型共识趋势
  3. 分位组合趋势 — 多分位组合的命中效果
  4. 交并集逻辑运算 — 模型/分位交集并集的命中分析
  5. 命中数量/命中率跟踪 — 滚动窗口+趋势可视化

用法:
    python Tools/quantile_trend_tracker.py                    # 全量分析
    python Tools/quantile_trend_tracker.py --days 30          # 最近30天
    python Tools/quantile_trend_tracker.py --date 2026-03-11  # 截至某日
    python Tools/quantile_trend_tracker.py --save             # 保存结果到文件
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
from itertools import combinations

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from Tools.accuracy_first_engine import (
    load_data, load_predictions_raw, get_actual,
    PRED_DIR, MODEL_QUALITY,
)

# ============================================================
# 数据加载
# ============================================================

def load_all_dates(max_days=None, end_date=None):
    """加载所有有预测+实际开奖的日期数据"""
    df, target_cols = load_data()

    # 收集有效日期
    pred_dates = sorted([
        d.name for d in PRED_DIR.iterdir()
        if d.is_dir() and d.name.startswith('202')
        and (d / 'predictions.csv').exists()
    ])

    if end_date:
        pred_dates = [d for d in pred_dates if d <= end_date]
    if max_days:
        pred_dates = pred_dates[-max_days:]

    records = []
    for date_str in pred_dates:
        actual = get_actual(df, target_cols, date_str)
        if actual is None:
            continue
        pred_raw = load_predictions_raw(date_str)
        if pred_raw is None:
            continue
        records.append({
            'date': date_str,
            'actual': actual,
            'pred_raw': pred_raw,
            'models': sorted(pred_raw.keys()),
        })

    return records


# ============================================================
# 1. 单模型分位命中趋势
# ============================================================

def analyze_single_model_quantile(records):
    """每模型每分位的命中率及滚动趋势"""
    print("\n" + "=" * 80)
    print("  1. 单模型×分位 命中率矩阵 (全量)")
    print("=" * 80)

    # 收集所有模型和分位
    all_models = set()
    all_quantiles = set()
    for r in records:
        for m in r['pred_raw']:
            all_models.add(m)
            all_quantiles.update(r['pred_raw'][m].keys())
    all_models = sorted(all_models)
    all_quantiles = sorted(all_quantiles, key=lambda q: (q != 'mean', q))

    # 计算命中率
    hit_matrix = defaultdict(lambda: defaultdict(list))
    for r in records:
        actual = r['actual']
        for m in r['pred_raw']:
            for q, data in r['pred_raw'][m].items():
                nums = data['set']
                hits = len(actual & nums)
                hit_matrix[m][q].append(hits / len(nums) if nums else 0)

    # 打印矩阵
    q_header = ['mean'] + [q for q in all_quantiles if q != 'mean']
    print(f"\n{'Model':<32}", end='')
    for q in q_header:
        print(f" q{q:>5}", end='')
    print(f"  {'Best':>6}")
    print("-" * (32 + 7 * len(q_header) + 8))

    model_best = {}
    for m in all_models:
        short_name = m[:30]
        print(f"{short_name:<32}", end='')
        best_q, best_rate = '', 0
        for q in q_header:
            rates = hit_matrix[m].get(q, [])
            avg = np.mean(rates) * 100 if rates else 0
            if avg > best_rate:
                best_rate = avg
                best_q = q
            marker = '*' if avg >= 26.5 else ' '
            print(f" {avg:5.1f}{marker}", end='')
        print(f"  q{best_q}={best_rate:.1f}%")
        model_best[m] = (best_q, best_rate)

    # 最佳组合排行
    print(f"\n{'Baseline':>32}: 25.0% (random 20/80)")
    ranked = sorted([(m, q, np.mean(hit_matrix[m][q]) * 100)
                     for m in all_models for q in all_quantiles if hit_matrix[m].get(q)],
                    key=lambda x: -x[2])
    print(f"\nTop-10 模型×分位组合:")
    for i, (m, q, rate) in enumerate(ranked[:10]):
        print(f"  {i+1:2}. {m[:25]:<25} q{q:<5} {rate:.1f}% ({rate-25:+.1f}pp)")

    return hit_matrix, all_models, all_quantiles


def analyze_rolling_trends(records, hit_matrix, all_models, window=14):
    """滚动窗口趋势分析"""
    print(f"\n" + "=" * 80)
    print(f"  1b. 单模型最佳分位 滚动{window}天趋势")
    print("=" * 80)

    n = len(records)
    if n < window:
        print(f"  数据不足{window}天, 跳过")
        return

    # 每模型的最佳分位的滚动命中率
    for m in sorted(all_models)[:5]:  # Top-5 models
        best_q = max(hit_matrix[m], key=lambda q: np.mean(hit_matrix[m][q]))
        daily_rates = hit_matrix[m][best_q]

        print(f"\n  {m[:30]} (best: q{best_q})")
        # 分段显示
        segments = []
        for start in range(0, n, window):
            end = min(start + window, n)
            seg_rates = daily_rates[start:end]
            avg = np.mean(seg_rates) * 100
            date_range = f"{records[start]['date']}~{records[end-1]['date']}"
            segments.append((date_range, avg, len(seg_rates)))

        for date_range, avg, cnt in segments:
            bar = '█' * int(avg * 2 - 48) if avg > 24 else '░' * int(50 - avg * 2)
            print(f"    {date_range} ({cnt:2}d): {avg:5.1f}% {bar}")


# ============================================================
# 2. 跨模型分位趋势
# ============================================================

def analyze_cross_model_quantile(records):
    """同一分位下跨模型共识趋势"""
    print("\n" + "=" * 80)
    print("  2. 跨模型共识趋势 (同分位≥N模型共识)")
    print("=" * 80)

    quantiles = ['0.8', 'mean', '0.5', '0.3', '0.2']
    thresholds = [3, 4, 5, 6, 7, 8]

    for q in quantiles:
        print(f"\n  分位 q{q}:")
        print(f"    {'门槛':<8} {'覆盖率':<10} {'平均池':<10} {'命中率':<10} {'Lift':<10}")
        print(f"    {'-'*48}")

        for thresh in thresholds:
            daily_pools = []
            daily_hits = []
            active_days = 0

            for r in records:
                counter = Counter()
                n_models = 0
                for m in r['pred_raw']:
                    if q in r['pred_raw'][m]:
                        for n in r['pred_raw'][m][q]['set']:
                            counter[n] += 1
                        n_models += 1

                if n_models < thresh:
                    continue

                consensus_nums = {n for n, c in counter.items() if c >= thresh}
                if not consensus_nums:
                    continue

                active_days += 1
                hits = len(r['actual'] & consensus_nums)
                daily_pools.append(len(consensus_nums))
                daily_hits.append(hits)

            if active_days == 0:
                continue

            total_pool = sum(daily_pools)
            total_hits = sum(daily_hits)
            hit_rate = total_hits / total_pool * 100 if total_pool else 0
            avg_pool = np.mean(daily_pools)
            coverage = active_days / len(records) * 100

            print(f"    ≥{thresh}模型  {coverage:6.1f}%    {avg_pool:6.1f}    "
                  f"{hit_rate:6.1f}%    {hit_rate - 25:+5.1f}pp")


# ============================================================
# 3. 分位组合趋势
# ============================================================

def analyze_quantile_combinations(records):
    """多分位组合的命中效果"""
    print("\n" + "=" * 80)
    print("  3. 分位组合策略命中分析")
    print("=" * 80)

    # 定义组合策略
    strategies = {
        'q0.8单分位': {'quantiles': ['0.8'], 'min_models': 5},
        'q0.8+mean': {'quantiles': ['0.8', 'mean'], 'min_models': 4},
        'q0.8+q0.5+mean': {'quantiles': ['0.8', '0.5', 'mean'], 'min_models': 3},
        '全分位(0.2-0.8)': {'quantiles': ['0.2', '0.3', '0.4', '0.5', '0.6', '0.7', '0.8'], 'min_models': 2},
        '两端(q0.2+q0.8)': {'quantiles': ['0.2', '0.8'], 'min_models': 4},
        '高端(q0.7+q0.8+q0.9)': {'quantiles': ['0.7', '0.8', '0.9'], 'min_models': 3},
        '低端(q0.1+q0.2+q0.3)': {'quantiles': ['0.1', '0.2', '0.3'], 'min_models': 3},
    }

    print(f"\n{'策略':<25} {'覆盖率':<8} {'平均池':<8} {'命中率':<8} {'Lift':<8} {'日均命中':<8}")
    print("-" * 65)

    for name, cfg in strategies.items():
        qs = cfg['quantiles']
        min_m = cfg['min_models']
        daily_pools = []
        daily_hits = []

        for r in records:
            # 在指定分位中投票
            vote_counter = Counter()
            for m in r['pred_raw']:
                for q in qs:
                    if q in r['pred_raw'][m]:
                        for n in r['pred_raw'][m][q]['set']:
                            vote_counter[n] += 1

            # 总票数门槛 = min_models × len(quantiles)
            total_threshold = min_m * len(qs)
            selected = {n for n, c in vote_counter.items() if c >= total_threshold}

            if not selected:
                continue

            hits = len(r['actual'] & selected)
            daily_pools.append(len(selected))
            daily_hits.append(hits)

        if not daily_pools:
            print(f"{name:<25} {'N/A'}")
            continue

        total_pool = sum(daily_pools)
        total_hits = sum(daily_hits)
        hit_rate = total_hits / total_pool * 100 if total_pool else 0
        avg_pool = np.mean(daily_pools)
        coverage = len(daily_pools) / len(records) * 100
        avg_hits = np.mean(daily_hits)

        print(f"{name:<25} {coverage:5.1f}%  {avg_pool:6.1f}  "
              f"{hit_rate:6.1f}%  {hit_rate - 25:+5.1f}pp  {avg_hits:5.1f}")


# ============================================================
# 4. 交并集逻辑运算
# ============================================================

def analyze_set_operations(records):
    """模型/分位的交集并集命中分析"""
    print("\n" + "=" * 80)
    print("  4. 交并集逻辑运算 — 命中分析")
    print("=" * 80)

    # 4a. 模型交集: Top-K模型在最佳分位的交集
    top_models = ['DirectTabular', 'WeightedEnsemble', 'RecursiveTabular',
                  'Chronos2SmallFineTuned', 'Chronos2']
    best_q = '0.8'

    print(f"\n  4a. Top模型在q{best_q}的交集/并集")
    print(f"  {'操作':<35} {'覆盖率':<8} {'平均池':<8} {'命中率':<8} {'Lift':<8}")
    print(f"  {'-'*67}")

    for k in [2, 3, 4, 5]:
        for op_name, op_func in [('交集(∩)', 'intersection'), ('并集(∪)', 'union')]:
            daily_pools = []
            daily_hits = []

            for r in records:
                model_sets = []
                for m_short in top_models[:k]:
                    for m_full in r['pred_raw']:
                        if m_short in m_full and best_q in r['pred_raw'][m_full]:
                            model_sets.append(r['pred_raw'][m_full][best_q]['set'])
                            break

                if len(model_sets) < k:
                    continue

                if op_func == 'intersection':
                    result = model_sets[0]
                    for s in model_sets[1:]:
                        result = result & s
                else:
                    result = set()
                    for s in model_sets:
                        result = result | s

                if not result:
                    continue

                hits = len(r['actual'] & result)
                daily_pools.append(len(result))
                daily_hits.append(hits)

            if not daily_pools:
                continue

            total_pool = sum(daily_pools)
            total_hits = sum(daily_hits)
            hit_rate = total_hits / total_pool * 100 if total_pool else 0
            avg_pool = np.mean(daily_pools)
            coverage = len(daily_pools) / len(records) * 100

            desc = f"Top-{k} {op_name}"
            print(f"  {desc:<35} {coverage:5.1f}%  {avg_pool:6.1f}  "
                  f"{hit_rate:6.1f}%  {hit_rate - 25:+5.1f}pp")

    # 4b. 分位交集: 同号码跨多分位出现
    print(f"\n  4b. 跨分位稳定号码 (同号码在≥N个分位被≥M个模型预测)")
    print(f"  {'条件':<35} {'覆盖率':<8} {'平均池':<8} {'命中率':<8} {'Lift':<8}")
    print(f"  {'-'*67}")

    for min_quantiles in [3, 4, 5, 6, 7]:
        for min_models in [2, 3]:
            daily_pools = []
            daily_hits = []

            for r in records:
                # 对每个号码: 它在多少个分位中被≥min_models个模型预测
                num_q_count = defaultdict(int)
                for q_str in ['0.1', '0.2', '0.3', '0.4', '0.5', '0.6', '0.7', '0.8', '0.9']:
                    model_counter = Counter()
                    for m in r['pred_raw']:
                        if q_str in r['pred_raw'][m]:
                            for n in r['pred_raw'][m][q_str]['set']:
                                model_counter[n] += 1
                    for n, cnt in model_counter.items():
                        if cnt >= min_models:
                            num_q_count[n] += 1

                selected = {n for n, qc in num_q_count.items() if qc >= min_quantiles}
                if not selected:
                    continue

                hits = len(r['actual'] & selected)
                daily_pools.append(len(selected))
                daily_hits.append(hits)

            if not daily_pools:
                continue

            total_pool = sum(daily_pools)
            total_hits = sum(daily_hits)
            hit_rate = total_hits / total_pool * 100 if total_pool else 0
            avg_pool = np.mean(daily_pools)
            coverage = len(daily_pools) / len(records) * 100

            desc = f"≥{min_quantiles}分位×≥{min_models}模型"
            print(f"  {desc:<35} {coverage:5.1f}%  {avg_pool:6.1f}  "
                  f"{hit_rate:6.1f}%  {hit_rate - 25:+5.1f}pp")

    # 4c. 模型A∩分位B: 特定模型在特定分位的交集
    print(f"\n  4c. 最强模型×最强分位 交集")
    print(f"  {'组合':<45} {'覆盖率':<8} {'平均池':<8} {'命中率':<8} {'Lift':<8}")
    print(f"  {'-'*77}")

    model_q_combos = [
        (['DirectTabular', 'WeightedEnsemble'], ['0.8']),
        (['DirectTabular', 'RecursiveTabular'], ['0.8', 'mean']),
        (['DirectTabular', 'WeightedEnsemble', 'RecursiveTabular'], ['0.8']),
        (['Chronos2', 'Chronos2SmallFineTuned'], ['0.8']),
    ]

    for model_list, q_list in model_q_combos:
        daily_pools = []
        daily_hits = []

        for r in records:
            sets_to_intersect = []
            for m_short in model_list:
                combined = set()
                for m_full in r['pred_raw']:
                    if m_short in m_full:
                        for q in q_list:
                            if q in r['pred_raw'][m_full]:
                                combined |= r['pred_raw'][m_full][q]['set']
                if combined:
                    sets_to_intersect.append(combined)

            if len(sets_to_intersect) < len(model_list):
                continue

            result = sets_to_intersect[0]
            for s in sets_to_intersect[1:]:
                result = result & s

            if not result:
                continue

            hits = len(r['actual'] & result)
            daily_pools.append(len(result))
            daily_hits.append(hits)

        if not daily_pools:
            continue

        total_pool = sum(daily_pools)
        total_hits = sum(daily_hits)
        hit_rate = total_hits / total_pool * 100 if total_pool else 0
        avg_pool = np.mean(daily_pools)
        coverage = len(daily_pools) / len(records) * 100

        m_str = '∩'.join([m[:8] for m in model_list])
        q_str = '+'.join([f'q{q}' for q in q_list])
        desc = f"{m_str} @ {q_str}"
        print(f"  {desc:<45} {coverage:5.1f}%  {avg_pool:6.1f}  "
              f"{hit_rate:6.1f}%  {hit_rate - 25:+5.1f}pp")


# ============================================================
# 5. 命中数量/命中率滚动跟踪
# ============================================================

def analyze_hit_tracking(records, window=7):
    """滚动窗口命中率跟踪"""
    print("\n" + "=" * 80)
    print(f"  5. 命中率滚动跟踪 ({window}天窗口)")
    print("=" * 80)

    n = len(records)
    if n < window:
        print(f"  数据不足, 跳过")
        return

    # 跟踪多个策略
    strategies = {
        'q0.8≥6共识': lambda r: _consensus_set(r, '0.8', 6),
        'q0.8≥7共识': lambda r: _consensus_set(r, '0.8', 7),
        'Top模型交集(DT∩WE)@q0.8': lambda r: _model_intersect(r, ['DirectTabular', 'WeightedEnsemble'], '0.8'),
        'q0.8+mean≥8票': lambda r: _multi_q_vote(r, ['0.8', 'mean'], 8),
        '跨5+分位≥3模型': lambda r: _cross_q_stable(r, 5, 3),
    }

    print(f"\n  {'日期':<12}", end='')
    for name in strategies:
        print(f" {name[:12]:>12}", end='')
    print()
    print(f"  {'-'*(12 + 13 * len(strategies))}")

    # 逐日滚动
    for i in range(window - 1, n):
        window_records = records[i - window + 1:i + 1]
        date_str = records[i]['date']

        if i >= n - 10 or i == window - 1:  # 只显示最近10天和第一天
            print(f"  {date_str:<12}", end='')
            for name, func in strategies.items():
                total_pool = 0
                total_hits = 0
                for wr in window_records:
                    selected = func(wr)
                    if selected:
                        total_pool += len(selected)
                        total_hits += len(wr['actual'] & selected)
                rate = total_hits / total_pool * 100 if total_pool else 0
                marker = '★' if rate >= 30 else '●' if rate >= 26 else '○'
                print(f" {rate:5.1f}%{marker:>5}", end='')
            print()

    # 全量趋势总结
    print(f"\n  全量({n}天)汇总:")
    print(f"  {'策略':<30} {'平均池':<8} {'命中率':<8} {'Lift':<8}")
    print(f"  {'-'*54}")
    for name, func in strategies.items():
        total_pool = 0
        total_hits = 0
        for r in records:
            selected = func(r)
            if selected:
                total_pool += len(selected)
                total_hits += len(r['actual'] & selected)
        rate = total_hits / total_pool * 100 if total_pool else 0
        avg_pool = total_pool / n
        print(f"  {name:<30} {avg_pool:6.1f}  {rate:6.1f}%  {rate - 25:+5.1f}pp")


def _consensus_set(r, q, threshold):
    counter = Counter()
    for m in r['pred_raw']:
        if q in r['pred_raw'][m]:
            for n in r['pred_raw'][m][q]['set']:
                counter[n] += 1
    return {n for n, c in counter.items() if c >= threshold}


def _model_intersect(r, model_names, q):
    sets = []
    for m_short in model_names:
        for m_full in r['pred_raw']:
            if m_short in m_full and q in r['pred_raw'][m_full]:
                sets.append(r['pred_raw'][m_full][q]['set'])
                break
    if len(sets) < len(model_names):
        return set()
    result = sets[0]
    for s in sets[1:]:
        result &= s
    return result


def _multi_q_vote(r, quantiles, threshold):
    counter = Counter()
    for m in r['pred_raw']:
        for q in quantiles:
            if q in r['pred_raw'][m]:
                for n in r['pred_raw'][m][q]['set']:
                    counter[n] += 1
    return {n for n, c in counter.items() if c >= threshold}


def _cross_q_stable(r, min_q, min_m):
    num_q_count = defaultdict(int)
    for q_str in ['0.1', '0.2', '0.3', '0.4', '0.5', '0.6', '0.7', '0.8', '0.9']:
        model_counter = Counter()
        for m in r['pred_raw']:
            if q_str in r['pred_raw'][m]:
                for n in r['pred_raw'][m][q_str]['set']:
                    model_counter[n] += 1
        for n, cnt in model_counter.items():
            if cnt >= min_m:
                num_q_count[n] += 1
    return {n for n, qc in num_q_count.items() if qc >= min_q}


# ============================================================
# 6. 综合摘要 + JSON输出
# ============================================================

def generate_summary(records, save_path=None):
    """生成综合摘要JSON"""
    summary = {
        'analysis_date': datetime.now().strftime('%Y-%m-%d'),
        'data_range': f"{records[0]['date']} ~ {records[-1]['date']}",
        'total_days': len(records),
        'strategies': {},
    }

    # 关键策略命中率
    for name, func in [
        ('q0.8_ge6_consensus', lambda r: _consensus_set(r, '0.8', 6)),
        ('q0.8_ge7_consensus', lambda r: _consensus_set(r, '0.8', 7)),
        ('top_model_intersect_q08', lambda r: _model_intersect(r, ['DirectTabular', 'WeightedEnsemble'], '0.8')),
        ('cross_5q_3m_stable', lambda r: _cross_q_stable(r, 5, 3)),
    ]:
        total_pool = 0
        total_hits = 0
        daily_rates = []
        for r in records:
            selected = func(r)
            if selected:
                hits = len(r['actual'] & selected)
                total_pool += len(selected)
                total_hits += hits
                daily_rates.append(hits / len(selected))

        hit_rate = total_hits / total_pool if total_pool else 0
        summary['strategies'][name] = {
            'hit_rate': round(hit_rate * 100, 2),
            'avg_pool': round(total_pool / len(records), 1),
            'active_days': len(daily_rates),
            'lift_pp': round((hit_rate - 0.25) * 100, 2),
        }

    if save_path:
        with open(save_path, 'w') as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        print(f"\n  Summary saved: {save_path}")

    return summary


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="KL8 分位趋势跟踪分析器 v1.0")
    parser.add_argument('--days', type=int, default=None, help='最近N天')
    parser.add_argument('--date', type=str, default=None, help='截至日期')
    parser.add_argument('--save', action='store_true', help='保存结果')
    parser.add_argument('--window', type=int, default=7, help='滚动窗口大小')
    args = parser.parse_args()

    print("=" * 80)
    print("  KL8 分位趋势跟踪分析器 v1.0")
    print("=" * 80)

    print("\n加载数据...")
    records = load_all_dates(max_days=args.days, end_date=args.date)
    print(f"  有效日期: {len(records)} 天 ({records[0]['date']} ~ {records[-1]['date']})")
    print(f"  模型数: {len(records[0]['models'])}")

    # 1. 单模型分位分析
    hit_matrix, all_models, all_quantiles = analyze_single_model_quantile(records)

    # 1b. 滚动趋势
    analyze_rolling_trends(records, hit_matrix, all_models, window=14)

    # 2. 跨模型分位趋势
    analyze_cross_model_quantile(records)

    # 3. 分位组合趋势
    analyze_quantile_combinations(records)

    # 4. 交并集逻辑运算
    analyze_set_operations(records)

    # 5. 命中率滚动跟踪
    analyze_hit_tracking(records, window=args.window)

    # 6. 综合摘要
    save_path = None
    if args.save:
        out_dir = PRED_DIR / records[-1]['date']
        save_path = out_dir / "quantile_trend_analysis.json"
    summary = generate_summary(records, save_path)

    print("\n" + "=" * 80)
    print("  分析完成!")
    print("=" * 80)
    print(f"\n  核心结论:")
    for name, data in summary['strategies'].items():
        print(f"    {name}: {data['hit_rate']:.1f}% (pool={data['avg_pool']:.1f}, lift={data['lift_pp']:+.1f}pp)")
    print()


if __name__ == "__main__":
    main()
