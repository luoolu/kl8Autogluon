#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
AutoGluon深度挖掘 — 从predictions.csv提取未利用的结构性信号
=============================================================

前序实验已挖掘的维度:
  CM跨模型共识/CQ跨分位/加权共识/IQR收敛/分位斜率/稳定度/日间变动/跨族共识
  + 三明治6因子(全无效) + 日期特征13个(全无效)

本实验探索predictions.csv的"位置结构"信号——不是看号码出现与否，
而是看预测值的空间分布模式:

1. 位置间距异常 — 相邻位置预测值间距小=模型犹豫=号码边界区域
2. 分位区间密度 — [q0.2, q0.8]覆盖的号码密度，密度高=高概率区
3. 跨模型位置偏差 — 同一号码在不同模型的排位差异
4. 分位区间边界号码 — 恰好在q0.8边界上的号码(刚入选/刚落选)
5. 多模型区间交集 — 多个模型的置信区间重叠区域的号码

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
    """加载predictions.csv, 返回{model: {quantile: [number_1..number_20]}}"""
    pred_file = PRED_DIR / date_str / 'predictions.csv'
    if not pred_file.exists():
        return None
    df = pd.read_csv(pred_file)
    result = {}
    for _, row in df.iterrows():
        model = row['model']
        q = str(row['quantile'])
        vals = [int(round(float(row[f'number_{i}']))) for i in range(1, 21) if pd.notna(row.get(f'number_{i}'))]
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


# ================================================================
# 因子1: 位置间距异常 — 间距小的位置边界号码
# ================================================================
def factor_gap_boundary(pred_data):
    """
    对每个模型每个分位, 找相邻位置间距最小的地方。
    间距=1意味着两个相邻位置预测了连续号码(如num_5=24, num_6=25)。
    这些"紧密"位置的号码 = 模型认为该区域概率密集。
    score = 被多少个(模型×分位)的紧密区域覆盖
    """
    dense_region_nums = Counter()  # 号码被覆盖的次数

    for model, qs in pred_data.items():
        for q, positions in qs.items():
            if len(positions) < 20:
                continue
            # 找间距≤2的相邻位置对
            for i in range(len(positions) - 1):
                gap = positions[i + 1] - positions[i]
                if gap <= 2 and gap >= 0:
                    # 这两个位置之间和周围的号码都是密集区
                    lo = positions[i]
                    hi = positions[i + 1]
                    for n in range(max(1, lo - 1), min(81, hi + 2)):
                        dense_region_nums[n] += 1

    return dict(dense_region_nums)


# ================================================================
# 因子2: 分位区间密度 — 号码被多少个位置的区间覆盖
# ================================================================
def factor_quantile_density(pred_data):
    """
    对每个模型, 用q0.2和q0.8构建每个位置的置信区间。
    号码n被多少个位置的区间[q0.2_k, q0.8_k]覆盖 = 该号码的"概率密度"。
    跨模型汇总。
    """
    coverage = Counter()
    for model, qs in pred_data.items():
        q02 = qs.get('0.2', [])
        q08 = qs.get('0.8', [])
        if len(q02) < 20 or len(q08) < 20:
            continue
        for k in range(20):
            lo = min(q02[k], q08[k])
            hi = max(q02[k], q08[k])
            for n in range(max(1, lo), min(81, hi + 1)):
                coverage[n] += 1
    return dict(coverage)


# ================================================================
# 因子3: q0.8边界号码 — 恰好在q0.8值上的号码
# ================================================================
def factor_q08_boundary(pred_data):
    """
    对每个模型, q0.8分位的20个预测值就是"入选门槛"。
    恰好等于这些值的号码 = 在入选边界 = 模型刚好认为会出现。
    被多个模型的q0.8命中的号码 = 高共识边界号码。

    同时加入q0.7和q0.9作为±1级边界。
    """
    boundary = Counter()
    for model, qs in pred_data.items():
        for q_str in ['0.7', '0.8', '0.9']:
            vals = qs.get(q_str, [])
            weight = 2.0 if q_str == '0.8' else 1.0
            for v in vals:
                if 1 <= v <= 80:
                    boundary[v] += weight
    return dict(boundary)


# ================================================================
# 因子4: 位置跨模型方差 — 同一位置不同模型预测的方差
# ================================================================
def factor_position_variance(pred_data):
    """
    对每个位置(num_1-num_20), 收集所有模型mean分位的预测值。
    方差小 = 模型对该位置的排序共识强。
    然后将低方差位置的预测值转换为号码分数。
    """
    scores = Counter()
    for pos in range(20):
        model_vals = []
        for model, qs in pred_data.items():
            if 'mean' in qs and len(qs['mean']) > pos:
                model_vals.append(qs['mean'][pos])

        if len(model_vals) >= 3:
            var = np.var(model_vals)
            mean_val = int(round(np.mean(model_vals)))
            # 低方差 = 高共识 → 该号码得分高
            if var > 0:
                score = 1.0 / (var + 1)
            else:
                score = 2.0  # 完美一致
            if 1 <= mean_val <= 80:
                scores[mean_val] += score
                # ±1也给分(因为整数化误差)
                if mean_val > 1:
                    scores[mean_val - 1] += score * 0.5
                if mean_val < 80:
                    scores[mean_val + 1] += score * 0.5
    return dict(scores)


# ================================================================
# 因子5: 多模型区间交集 — 所有模型[q0.3, q0.7]都覆盖的号码
# ================================================================
def factor_universal_interval(pred_data):
    """
    对每个模型每个位置, [q0.3, q0.7]是核心预测区间。
    号码n被ALL模型的至少1个位置的核心区间覆盖 = "通用共识号码"。
    score = 覆盖n的模型数的最小值(类似cross_family_min的位置版)
    """
    # 对每个模型计算覆盖集
    per_model_coverage = {}
    for model, qs in pred_data.items():
        q03 = qs.get('0.3', [])
        q07 = qs.get('0.7', [])
        if len(q03) < 20 or len(q07) < 20:
            continue
        coverage = set()
        for k in range(20):
            lo = min(q03[k], q07[k])
            hi = max(q03[k], q07[k])
            for n in range(max(1, lo), min(81, hi + 1)):
                coverage.add(n)
        per_model_coverage[model] = coverage

    if not per_model_coverage:
        return {}

    # 对每个号码, score = 有多少模型的核心区间覆盖了它
    scores = {}
    for n in range(1, 81):
        count = sum(1 for cov in per_model_coverage.values() if n in cov)
        scores[n] = count
    return scores


# ================================================================
# 因子6: 分位梯度信号 — q0.5处号码的确信度
# ================================================================
def factor_median_confidence(pred_data):
    """
    q0.5(中位数)是模型最"正常"的预测。
    对每个模型q0.5的20个号码, 统计跨模型出现频次。
    高频次 = 多模型中位数都预测的号码 = 核心确信号码。
    这与CM共识类似但仅用q0.5, 可能更纯净。
    """
    q05_counter = Counter()
    for model, qs in pred_data.items():
        vals = qs.get('0.5', [])
        for v in vals:
            if 1 <= v <= 80:
                q05_counter[v] += 1
    return dict(q05_counter)


# ================================================================
# 因子7: 预测值小数精度信号(from整数差分)
# ================================================================
def factor_fractional_signal(pred_data):
    """
    虽然predictions.csv是整数, 但同一号码在不同分位的出现/消失模式
    隐含了小数精度信息。

    例如: 号码40在某模型q0.4有, q0.5没有, q0.6有 →
    说明40恰好在q0.5的边界(小数≈40.5被四舍五入)。

    score = 号码在分位序列中的"进出频率"(出现→消失→出现的次数)
    高进出 = 号码在预测边界上 = 高不确定性 = 可能是有趣的信号
    """
    boundary_score = Counter()
    q_order = ['0.1', '0.2', '0.3', '0.4', '0.5', '0.6', '0.7', '0.8', '0.9']

    for model, qs in pred_data.items():
        for n in range(1, 81):
            # 构建出现序列
            present = []
            for q in q_order:
                if q in qs:
                    present.append(1 if n in set(qs[q]) else 0)

            if len(present) < 5:
                continue

            # 计算0→1和1→0的转换次数
            transitions = sum(1 for i in range(len(present)-1) if present[i] != present[i+1])

            # 只有在高分位出现的号码(transitions=1, 从0→1)是边界号码
            if transitions == 1 and present[-1] == 1 and present[0] == 0:
                # 找到从0→1的转换点
                for i in range(len(present)-1):
                    if present[i] == 0 and present[i+1] == 1:
                        # 转换发生在q_order[i]→q_order[i+1]
                        # 越高分位转换 = 越边界
                        boundary_score[n] += (i + 1) / len(q_order)
                        break

    return dict(boundary_score)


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


def check_overlap_cm(factor_data, dates):
    """与CM_q0.8共识的重叠度"""
    overlaps = []
    for date in dates:
        pred = load_predictions_csv(date)
        if not pred:
            continue
        q08_counter = Counter()
        for m in pred:
            vals = pred[m].get('0.8', [])
            for v in vals:
                if 1 <= v <= 80:
                    q08_counter[v] += 1
        cm_top10 = set(n for n, _ in q08_counter.most_common(10))

        scores = factor_data.get(date, {})
        new_top10 = set(n for n, _ in sorted(scores.items(), key=lambda x: -x[1])[:10])
        overlap = len(cm_top10 & new_top10) / max(len(cm_top10), 1)
        overlaps.append(overlap)
    return np.mean(overlaps) if overlaps else 0


def main():
    print("=" * 70)
    print("  AutoGluon深度挖掘 — 位置结构信号 (108天)")
    print("=" * 70)

    draws = load_actual_draws()
    dates = get_valid_dates(draws)
    print(f"回测天数: {len(dates)} ({dates[0]} ~ {dates[-1]})")

    factors = {
        'D1_gap_boundary': {},
        'D2_quantile_density': {},
        'D3_q08_boundary': {},
        'D4_position_variance': {},
        'D5_universal_interval': {},
        'D6_median_confidence': {},
        'D7_fractional_signal': {},
    }

    print("\n计算7个结构性因子...")
    for i, date in enumerate(dates):
        if i % 20 == 0:
            print(f"  {i+1}/{len(dates)}...")
        pred = load_predictions_csv(date)
        if not pred:
            continue
        factors['D1_gap_boundary'][date] = factor_gap_boundary(pred)
        factors['D2_quantile_density'][date] = factor_quantile_density(pred)
        factors['D3_q08_boundary'][date] = factor_q08_boundary(pred)
        factors['D4_position_variance'][date] = factor_position_variance(pred)
        factors['D5_universal_interval'][date] = factor_universal_interval(pred)
        factors['D6_median_confidence'][date] = factor_median_confidence(pred)
        factors['D7_fractional_signal'][date] = factor_fractional_signal(pred)

    # === Top-N评估 ===
    print("\n" + "=" * 70)
    print("  Top-N 命中率评估")
    print("=" * 70)

    summary = {}
    print(f"\n{'因子':>25s}  {'Top-5':>12s}  {'Top-8':>12s}  {'Top-10':>12s}  {'Top-15':>12s}  {'Top-20':>12s}")
    print("-" * 90)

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
        print(f"{name:>25s}  {cols[0]:>12s}  {cols[1]:>12s}  {cols[2]:>12s}  {cols[3]:>12s}  {cols[4]:>12s}")

    # === 冗余度 ===
    print("\n" + "=" * 70)
    print("  与现有CM_q0.8的冗余度")
    print("=" * 70)

    for name, data in factors.items():
        overlap = check_overlap_cm(data, dates)
        independence = 1 - overlap
        marker = "独立✓" if independence > 0.6 else "部分冗余" if independence > 0.3 else "高冗余✗"
        print(f"  {name:>25s}  重叠={overlap:.1%}  独立度={independence:.1%}  {marker}")

    # === Walk-Forward ===
    print("\n" + "=" * 70)
    print("  Walk-Forward (前半 vs 后半)")
    print("=" * 70)

    mid = len(dates) // 2
    for name, data in factors.items():
        h1, h2 = [], []
        for date in dates[:mid]:
            actual = draws[date]
            scores = data.get(date, {})
            top = sorted(scores.items(), key=lambda x: -x[1])[:10]
            for n, s in top:
                if s > 0:
                    h1.append(1 if n in actual else 0)
        for date in dates[mid:]:
            actual = draws[date]
            scores = data.get(date, {})
            top = sorted(scores.items(), key=lambda x: -x[1])[:10]
            for n, s in top:
                if s > 0:
                    h2.append(1 if n in actual else 0)
        r1 = np.mean(h1) if h1 else 0
        r2 = np.mean(h2) if h2 else 0
        stable = "稳定✓" if abs(r1 - r2) < 0.04 else "⚠️"
        print(f"  {name:>25s}  前={r1:.1%}  后={r2:.1%}  {stable}")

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
        print("\n有效因子:")
        for e in sorted(effective, key=lambda x: -x['rate']):
            print(f"  {e['factor']:>25s}  {e['config']}  {e['rate']:.1%}  p={e['p']:.4f}{e['sig']}")
    else:
        print("\n无新有效因子 — AutoGluon输出的位置结构信号已被充分挖掘")

    ineffective = [f for f in summary if f not in [e['factor'] for e in effective]]
    if ineffective:
        print(f"\n无效因子:")
        for f in ineffective:
            t10 = summary[f].get('top10', {})
            if t10:
                print(f"  {f:>25s}  top10={t10.get('rate',0):.1%}  p={t10.get('p',1):.3f}")

    # 保存
    output_path = PROJECT_ROOT / 'Forecasted' / 'kl8_date_features_exp' / 'autogluon_deep_mining.json'
    save = {
        'n_days': len(dates),
        'summary': {k: {kk: {kkk: float(vvv) if isinstance(vvv, (np.floating, float)) else vvv
                              for kkk, vvv in vv.items()} for kk, vv in v.items()} for k, v in summary.items()},
        'effective': effective,
    }
    with open(output_path, 'w') as f:
        json.dump(save, f, indent=2, default=str)
    print(f"\n结果已保存: {output_path}")


if __name__ == '__main__':
    main()
