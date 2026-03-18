#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
三明治号码因子实验 + 跨族共识跟踪
==================================

三明治号码的多种解读:

1. 分位包络三明治: 单模型某位置(num_k)的q0.1~q0.9形成区间,
   被多个位置区间同时覆盖的号码 = "被三明治夹住" = 模型认为它大概率出现

2. 分位出没三明治: 号码在某模型的分位中间消失但两端出现
   (如q0.1有, q0.3-q0.7没有, q0.9有) = 异常模式

3. 分位连续出现: 号码在连续分位中不间断出现(如q0.3-q0.8全部有)
   = 模型对该号码有稳定预期

4. 位置区间重叠: 多个位置的[q0.2, q0.8]区间重叠覆盖同一个号码
   = 号码被多个位置的置信区间"夹住"

5. 跨模型包络共识: 多个模型的位置区间都覆盖同一个号码
   = "被多个模型的三明治夹住"

全部108天回测验证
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


def load_predictions_full(date_str):
    pred_file = PRED_DIR / date_str / 'predictions.csv'
    if not pred_file.exists():
        return None
    df = pd.read_csv(pred_file)
    result = {}
    for _, row in df.iterrows():
        model = row['model']
        quantile = str(row['quantile'])
        positions = []
        nums_set = set()
        for i in range(1, 21):
            v = row.get(f'number_{i}', None)
            if pd.notna(v):
                n = int(round(float(v)))
                positions.append(n)
                if 1 <= n <= 80:
                    nums_set.add(n)
            else:
                positions.append(None)
        if model not in result:
            result[model] = {}
        result[model][quantile] = {'set': nums_set, 'positions': positions}
    return result


def get_valid_dates(draws):
    dates = []
    for d in sorted(PRED_DIR.iterdir()):
        if d.is_dir() and d.name.startswith('2') and (d / 'predictions.csv').exists():
            if d.name in draws:
                dates.append(d.name)
    return dates


# ================================================================
# 三明治因子1: 位置区间覆盖度
# ================================================================
def sandwich_1_interval_coverage(pred_raw):
    """
    对每个模型每个位置(num_k), q0.2和q0.8形成一个置信区间[lo, hi]。
    一个号码被多少个位置的区间覆盖 = 该号码的"三明治覆盖度"。
    覆盖度高 = 模型认为该号码在多个位置的合理范围内。
    """
    coverage = Counter()
    for model, qs in pred_raw.items():
        if '0.2' not in qs or '0.8' not in qs:
            continue
        pos_q02 = qs['0.2']['positions']
        pos_q08 = qs['0.8']['positions']
        for k in range(20):
            lo = pos_q02[k] if pos_q02[k] is not None else 0
            hi = pos_q08[k] if pos_q08[k] is not None else 0
            if lo > hi:
                lo, hi = hi, lo
            for n in range(max(1, lo), min(81, hi + 1)):
                coverage[n] += 1
    return dict(coverage)


# ================================================================
# 三明治因子2: 分位连续出现长度
# ================================================================
def sandwich_2_consecutive_quantile_run(pred_raw):
    """
    对每个号码n在每个模型中, 计算它连续出现在多少个相邻分位中。
    例如: n出现在q0.3,q0.4,q0.5,q0.6,q0.7 → 连续5个。
    多模型的最大连续长度之和 = 该号码的"分位连续度"。
    """
    q_order = ['0.1', '0.2', '0.3', '0.4', '0.5', '0.6', '0.7', '0.8', '0.9']
    scores = defaultdict(float)

    for model, qs in pred_raw.items():
        for n in range(1, 81):
            # 构建出现向量
            present = [1 if (q in qs and n in qs[q]['set']) else 0 for q in q_order]
            # 找最长连续1
            max_run = 0
            current_run = 0
            for p in present:
                if p == 1:
                    current_run += 1
                    max_run = max(max_run, current_run)
                else:
                    current_run = 0
            scores[n] += max_run

    return dict(scores)


# ================================================================
# 三明治因子3: 分位出没间断(非连续模式)
# ================================================================
def sandwich_3_gap_pattern(pred_raw):
    """
    号码在某模型的分位序列中有"间断"(出现→消失→再出现)。
    间断数多 = 模型对该号码的预测不稳定 / 处于决策边界。
    """
    q_order = ['0.1', '0.2', '0.3', '0.4', '0.5', '0.6', '0.7', '0.8', '0.9']
    gap_scores = defaultdict(float)

    for model, qs in pred_raw.items():
        for n in range(1, 81):
            present = [1 if (q in qs and n in qs[q]['set']) else 0 for q in q_order]
            # 计算间断: 从第一个1到最后一个1之间的0的个数
            first_one = -1
            last_one = -1
            for i, p in enumerate(present):
                if p == 1:
                    if first_one == -1:
                        first_one = i
                    last_one = i
            if first_one >= 0 and last_one > first_one:
                internal = present[first_one:last_one + 1]
                gaps = sum(1 for p in internal if p == 0)
                gap_scores[n] += gaps

    return dict(gap_scores)


# ================================================================
# 三明治因子4: q0.2-q0.8窄区间内一致出现
# ================================================================
def sandwich_4_core_quantile_presence(pred_raw):
    """
    号码在核心分位(q0.3-q0.7)中出现的模型数。
    核心分位 = "最可能"的预测区域, 比极端分位(q0.1/q0.9)更可靠。
    """
    core_qs = ['0.3', '0.4', '0.5', '0.6', '0.7']
    scores = defaultdict(int)

    for model, qs in pred_raw.items():
        for n in range(1, 81):
            core_count = sum(1 for q in core_qs if q in qs and n in qs[q]['set'])
            scores[n] += core_count

    return dict(scores)


# ================================================================
# 三明治因子5: 跨模型位置区间重叠
# ================================================================
def sandwich_5_cross_model_interval(pred_raw):
    """
    对每个号码n, 统计有多少个(模型×位置)的[q0.3, q0.7]区间包含n。
    被多个模型的多个位置"三明治夹住" = 极强信号。
    """
    coverage = Counter()
    for model, qs in pred_raw.items():
        if '0.3' not in qs or '0.7' not in qs:
            continue
        pos_q03 = qs['0.3']['positions']
        pos_q07 = qs['0.7']['positions']
        for k in range(20):
            lo = pos_q03[k] if pos_q03[k] is not None else 0
            hi = pos_q07[k] if pos_q07[k] is not None else 0
            if lo > hi:
                lo, hi = hi, lo
            for n in range(max(1, lo), min(81, hi + 1)):
                coverage[n] += 1
    return dict(coverage)


# ================================================================
# 三明治因子6: 单模型分位阶梯一致性
# ================================================================
def sandwich_6_quantile_monotonic(pred_raw):
    """
    对每个号码n每个模型, 检查它在各分位的出现是否单调递增
    (即从低分位不出现→高分位出现, 中间没有回退)。
    单调递增 = 模型预测该号码是"概率从低到高逐渐确信"的。
    """
    q_order = ['0.1', '0.2', '0.3', '0.4', '0.5', '0.6', '0.7', '0.8', '0.9']
    scores = defaultdict(float)

    for model, qs in pred_raw.items():
        for n in range(1, 81):
            present = [1 if (q in qs and n in qs[q]['set']) else 0 for q in q_order]
            # 检查是否单调: 一旦出现就不再消失
            seen_one = False
            seen_zero_after = False
            monotonic = True
            for p in present:
                if p == 1:
                    seen_one = True
                    if seen_zero_after:
                        monotonic = False
                        break
                elif seen_one:
                    seen_zero_after = True

            if seen_one and monotonic:
                # 加分 = 连续出现的长度
                run = sum(present)
                scores[n] += run

    return dict(scores)


# ================================================================
# 评估函数
# ================================================================
def evaluate_factor(factor_data, dates, draws, top_ns=[5, 8, 10, 15, 20]):
    results = {}
    for top_n in top_ns:
        hits = []
        for date in dates:
            actual = draws[date]
            scores = factor_data.get(date, {})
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
            results[f'top{top_n}'] = {'rate': rate, 'n': len(hits), 'p': p, 'sig': sig}
    return results


def evaluate_factor_buckets(factor_data, dates, draws, n_buckets=5):
    all_scores = []
    all_hits = []
    for date in dates:
        actual = draws[date]
        scores = factor_data.get(date, {})
        for n in range(1, 81):
            all_scores.append(scores.get(n, 0))
            all_hits.append(1 if n in actual else 0)

    if not all_scores or len(set(all_scores)) < 3:
        return {}

    try:
        bins = pd.qcut(all_scores, n_buckets, duplicates='drop')
    except ValueError:
        return {}

    bucket_results = {}
    for b in sorted(set(bins)):
        mask = [bins[i] == b for i in range(len(bins))]
        bucket_hits = [all_hits[i] for i in range(len(mask)) if mask[i]]
        if bucket_hits:
            bucket_results[str(b)] = {'rate': np.mean(bucket_hits), 'n': len(bucket_hits)}
    return bucket_results


def check_overlap_with_existing(factor_data, dates, draws):
    """检查与现有CM_q0.8共识的重叠度"""
    overlaps = []
    for date in dates:
        pred_raw = load_predictions_full(date)
        if not pred_raw:
            continue
        q08_counter = Counter()
        for m in pred_raw:
            if '0.8' in pred_raw[m]:
                for n in pred_raw[m]['0.8']['set']:
                    q08_counter[n] += 1
        cm_top10 = set(n for n, _ in q08_counter.most_common(10))

        scores = factor_data.get(date, {})
        new_top10 = set(n for n, _ in sorted(scores.items(), key=lambda x: -x[1])[:10])
        overlap = len(cm_top10 & new_top10) / 10
        overlaps.append(overlap)
    return np.mean(overlaps) if overlaps else 0


def main():
    print("=" * 70)
    print("  三明治号码因子实验 (108天全量)")
    print("=" * 70)

    draws = load_actual_draws()
    dates = get_valid_dates(draws)
    print(f"回测天数: {len(dates)} ({dates[0]} ~ {dates[-1]})")

    # 预计算6个三明治因子
    factors = {
        'S1_interval_coverage': {},
        'S2_consecutive_run': {},
        'S3_gap_pattern': {},
        'S4_core_q_presence': {},
        'S5_cross_model_interval': {},
        'S6_monotonic_rise': {},
    }

    print("\n计算6个三明治因子...")
    for i, date in enumerate(dates):
        if i % 20 == 0:
            print(f"  {i+1}/{len(dates)}...")
        pred_raw = load_predictions_full(date)
        if not pred_raw:
            continue
        factors['S1_interval_coverage'][date] = sandwich_1_interval_coverage(pred_raw)
        factors['S2_consecutive_run'][date] = sandwich_2_consecutive_quantile_run(pred_raw)
        factors['S3_gap_pattern'][date] = sandwich_3_gap_pattern(pred_raw)
        factors['S4_core_q_presence'][date] = sandwich_4_core_quantile_presence(pred_raw)
        factors['S5_cross_model_interval'][date] = sandwich_5_cross_model_interval(pred_raw)
        factors['S6_monotonic_rise'][date] = sandwich_6_quantile_monotonic(pred_raw)

    # === Phase 1: Top-N评估 ===
    print("\n" + "=" * 70)
    print("  三明治因子 Top-N 命中率")
    print("=" * 70)

    summary = {}
    print(f"\n{'因子':>30s}  {'Top-5':>12s}  {'Top-8':>12s}  {'Top-10':>12s}  {'Top-15':>12s}  {'Top-20':>12s}")
    print("-" * 95)

    for name, data in factors.items():
        results = evaluate_factor(data, dates, draws)
        summary[name] = results
        cols = []
        for tn in [5, 8, 10, 15, 20]:
            key = f'top{tn}'
            if key in results:
                r = results[key]
                cols.append(f"{r['rate']:.1%}{r['sig']}")
            else:
                cols.append("N/A")
        print(f"{name:>30s}  {cols[0]:>12s}  {cols[1]:>12s}  {cols[2]:>12s}  {cols[3]:>12s}  {cols[4]:>12s}")

    # 反向: gap_pattern可能是负信号(间断=不确定→低命中)
    print("\n--- 反向评估 (Bottom-N, 分数最低=可能是好号码) ---")
    for name in ['S3_gap_pattern']:
        # 反转分数
        reversed_data = {}
        for date, scores in factors[name].items():
            reversed_data[date] = {n: -s for n, s in scores.items()}
        results = evaluate_factor(reversed_data, dates, draws)
        cols = []
        for tn in [5, 8, 10, 15, 20]:
            key = f'top{tn}'
            if key in results:
                r = results[key]
                cols.append(f"{r['rate']:.1%}{r['sig']}")
            else:
                cols.append("N/A")
        print(f"{'S3_gap_zero(无间断)':>30s}  {cols[0]:>12s}  {cols[1]:>12s}  {cols[2]:>12s}  {cols[3]:>12s}  {cols[4]:>12s}")

    # === 分桶分析 ===
    print("\n" + "=" * 70)
    print("  关键因子分桶命中率")
    print("=" * 70)

    for name in factors:
        buckets = evaluate_factor_buckets(factors[name], dates, draws)
        if buckets:
            print(f"\n{name}:")
            for b, stats in sorted(buckets.items()):
                rate = stats['rate']
                marker = " ✓" if rate > 0.27 else " ✗" if rate < 0.23 else ""
                print(f"  {b:>35s}  {rate:.1%} (n={stats['n']}){marker}")

    # === 冗余度检查 ===
    print("\n" + "=" * 70)
    print("  与现有CM_q0.8信号的冗余度")
    print("=" * 70)

    for name, data in factors.items():
        overlap = check_overlap_with_existing(data, dates, draws)
        independence = 1 - overlap
        marker = "独立✓" if independence > 0.6 else "部分冗余" if independence > 0.3 else "高冗余✗"
        print(f"  {name:>30s}  重叠={overlap:.1%}  独立度={independence:.1%}  {marker}")

    # === Walk-Forward ===
    print("\n" + "=" * 70)
    print("  Walk-Forward稳定性 (前半 vs 后半)")
    print("=" * 70)

    mid = len(dates) // 2
    for name, data in factors.items():
        h1_hits, h2_hits = [], []
        for date in dates[:mid]:
            actual = draws[date]
            scores = data.get(date, {})
            top = sorted(scores.items(), key=lambda x: -x[1])[:10]
            for n, s in top:
                if s > 0:
                    h1_hits.append(1 if n in actual else 0)
        for date in dates[mid:]:
            actual = draws[date]
            scores = data.get(date, {})
            top = sorted(scores.items(), key=lambda x: -x[1])[:10]
            for n, s in top:
                if s > 0:
                    h2_hits.append(1 if n in actual else 0)
        r1 = np.mean(h1_hits) if h1_hits else 0
        r2 = np.mean(h2_hits) if h2_hits else 0
        stable = "稳定✓" if abs(r1 - r2) < 0.04 else "⚠️"
        print(f"  {name:>30s}  前={r1:.1%}  后={r2:.1%}  {stable}")

    # === 与S★+交叉 ===
    print("\n" + "=" * 70)
    print("  与S★+的交叉效果")
    print("=" * 70)

    for name, data in factors.items():
        hits_intersect = []
        hits_only_factor = []
        for date in dates:
            actual = draws[date]
            report_file = PRED_DIR / date / 'daily_report.json'
            if not report_file.exists():
                continue
            with open(report_file) as f:
                report = json.load(f)
            splus = set(report.get('s_star_plus', []))
            splus.update(report.get('s_star', []))

            scores = data.get(date, {})
            top10 = set(n for n, _ in sorted(scores.items(), key=lambda x: -x[1])[:10])

            for n in splus & top10:
                hits_intersect.append(1 if n in actual else 0)
            for n in top10 - splus:
                hits_only_factor.append(1 if n in actual else 0)

        r_int = np.mean(hits_intersect) if hits_intersect else 0
        r_only = np.mean(hits_only_factor) if hits_only_factor else 0
        print(f"  {name:>30s}  S★+∩top10={r_int:.1%}({len(hits_intersect)})  "
              f"top10-S★+={r_only:.1%}({len(hits_only_factor)})")

    # === 汇总 ===
    print("\n" + "=" * 70)
    print("  汇总")
    print("=" * 70)

    effective = []
    for name, results in summary.items():
        for key in ['top5', 'top8', 'top10']:
            r = results.get(key, {})
            if r and r.get('rate', 0) > 0.27 and r.get('p', 1) < 0.05:
                effective.append({
                    'factor': name, 'config': key,
                    'rate': r['rate'], 'p': r['p'], 'sig': r['sig']
                })
                break

    if effective:
        print("\n有效三明治因子:")
        for e in sorted(effective, key=lambda x: -x['rate']):
            print(f"  {e['factor']:>30s}  {e['config']}  {e['rate']:.1%}  p={e['p']:.4f}{e['sig']}")
    else:
        print("\n无有效三明治因子 (所有≤27% 或 p≥0.05)")

    # 保存
    output_path = PROJECT_ROOT / 'Forecasted' / 'kl8_date_features_exp' / 'sandwich_results.json'
    os.makedirs(output_path.parent, exist_ok=True)
    save_data = {
        'n_days': len(dates),
        'summary': {k: {kk: {kkk: float(vvv) if isinstance(vvv, (np.floating, float)) else vvv
                              for kkk, vvv in vv.items()}
                        for kk, vv in v.items()}
                    for k, v in summary.items()},
        'effective': effective,
    }
    with open(output_path, 'w') as f:
        json.dump(save_data, f, indent=2, default=str)
    print(f"\n结果已保存: {output_path}")


if __name__ == '__main__':
    main()
