#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
predictions.csv 因子挖掘全面审查
=================================

从9模型×10分位×20位置的1800维预测矩阵中，系统挖掘所有未利用的因子。

已利用的维度(7个):
  1. CM跨模型共识  2. CQ跨分位稳定  3. 加权共识  4. IQR收敛度
  5. 分位斜率     6. 预测稳定度     7. 日间变动

待检验的新候选维度(7个):
  A. 位置一致性 — 号码在各模型同一位置出现的一致性
  B. 位置偏差   — 号码实际位置vs期望位置的偏差
  C. 模型分歧度 — 不同模型对同一号码的位置方差
  D. 分位跨度   — 号码出现的分位范围(首现分位~末现分位)
  E. 位置稳定性 — 同一模型内分位间位置跳跃
  F. 模型子集共识 — Chronos族/Tabular族/DL族独立共识
  G. 极端分位信号 — q0.1独有/q0.9独有号码

方法: 全部108天回测(全量), 不截断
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
    """加载predictions.csv, 返回结构化数据包含positions"""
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
# 因子A: 位置一致性 — 号码在各模型的排位一致性
# ================================================================
def factor_a_position_consistency(pred_raw):
    """
    对每个号码n, 找它在每个模型mean分位中的位置(num_k中的k)。
    如果多个模型把n放在相似位置(如都在num_15附近), 说明位置共识强。
    返回 {n: consistency_score}, score = 出现模型数 / 位置标准差
    """
    scores = {}
    for n in range(1, 81):
        positions = []
        for model, qs in pred_raw.items():
            # 用mean分位
            if 'mean' in qs:
                pos_list = qs['mean']['positions']
                for k, v in enumerate(pos_list):
                    if v == n:
                        positions.append(k)
                        break
            # 也检查0.5分位
            if '0.5' in qs:
                pos_list = qs['0.5']['positions']
                for k, v in enumerate(pos_list):
                    if v == n:
                        positions.append(k)
                        break
        if len(positions) >= 2:
            scores[n] = len(positions) / (np.std(positions) + 1)
        else:
            scores[n] = 0
    return scores


# ================================================================
# 因子B: 位置偏差 — 号码出现位置vs期望位置
# ================================================================
def factor_b_position_deviation(pred_raw):
    """
    num_k的期望值≈4k (num_1≈4, num_10≈40, num_20≈80)
    如果号码n出现在num_k且n远小于期望值, 说明模型认为n"意外地低"
    deviation = 实际值 - 期望值, 负偏差=模型认为该号码排序偏低
    """
    scores = defaultdict(list)
    for model, qs in pred_raw.items():
        for q_str, data in qs.items():
            if q_str == 'mean':
                continue
            positions = data['positions']
            for k, v in enumerate(positions):
                if v is not None and 1 <= v <= 80:
                    expected = 4 * (k + 1)  # num_1期望≈4, num_20期望≈80
                    deviation = v - expected
                    scores[v].append(deviation)

    result = {}
    for n in range(1, 81):
        devs = scores.get(n, [])
        if devs:
            result[n] = np.mean(devs)
        else:
            result[n] = 0
    return result


# ================================================================
# 因子C: 模型分歧度 — 不同模型对同一号码的位置方差
# ================================================================
def factor_c_model_disagreement(pred_raw):
    """
    对每个号码n, 收集它在各模型q0.5分位中出现的位置k。
    位置方差大=模型分歧大; 方差小=模型对该号码的排位达成共识。
    """
    scores = {}
    for n in range(1, 81):
        model_positions = []
        for model, qs in pred_raw.items():
            if '0.5' in qs:
                for k, v in enumerate(qs['0.5']['positions']):
                    if v == n:
                        model_positions.append(k)
                        break
        if len(model_positions) >= 2:
            scores[n] = -np.std(model_positions)  # 负方差: 越小(越一致)分数越高
        else:
            scores[n] = 0
    return scores


# ================================================================
# 因子D: 分位跨度 — 号码出现的分位范围
# ================================================================
def factor_d_quantile_span(pred_raw):
    """
    对每个号码n, 找它第一次出现的最低分位和最后出现的最高分位。
    span = max_q - min_q。
    宽跨度(如0.1-0.9)=模型在所有确信度下都预测该号码。
    窄跨度(如仅0.7-0.8)=仅在高分位出现。
    """
    scores = {}
    for n in range(1, 81):
        appearing_qs = []
        for model, qs in pred_raw.items():
            for q_str, data in qs.items():
                if q_str == 'mean':
                    continue
                if n in data['set']:
                    try:
                        appearing_qs.append(float(q_str))
                    except ValueError:
                        pass
        if appearing_qs:
            scores[n] = max(appearing_qs) - min(appearing_qs)
        else:
            scores[n] = 0
    return scores


# ================================================================
# 因子E: 位置稳定性 — 同一模型内分位间位置跳跃
# ================================================================
def factor_e_position_stability(pred_raw):
    """
    对每个号码n每个模型, 跟踪它在q0.1→q0.9的位置变化。
    位置稳定(如都在num_15±1)=模型对该号码确信度高。
    """
    scores = defaultdict(list)
    for model, qs in pred_raw.items():
        for n in range(1, 81):
            pos_across_q = []
            for q_str in ['0.1', '0.2', '0.3', '0.4', '0.5', '0.6', '0.7', '0.8', '0.9']:
                if q_str in qs:
                    for k, v in enumerate(qs[q_str]['positions']):
                        if v == n:
                            pos_across_q.append(k)
                            break
            if len(pos_across_q) >= 3:
                scores[n].append(np.std(pos_across_q))

    result = {}
    for n in range(1, 81):
        stds = scores.get(n, [])
        if stds:
            result[n] = -np.mean(stds)  # 负: 越稳定(std越小)分数越高
        else:
            result[n] = 0
    return result


# ================================================================
# 因子F: 模型子集共识
# ================================================================
def factor_f_model_subset_consensus(pred_raw):
    """
    按模型族分组:
    - Chronos族: Chronos2, Chronos2SmallFineTuned, ChronosWithRegressor
    - Tabular族: DirectTabular, RecursiveTabular
    - DL族: TemporalFusionTransformer, DeepAR
    - Ensemble: WeightedEnsemble

    对每个号码计算各族内的共识度
    """
    families = {
        'chronos': ['Chronos2', 'Chronos2SmallFineTuned', 'ChronosWithRegressor'],
        'tabular': ['DirectTabular', 'RecursiveTabular'],
        'dl': ['TemporalFusionTransformer', 'DeepAR'],
    }

    results = {}
    for family_name, members in families.items():
        family_scores = {}
        for n in range(1, 81):
            votes = 0
            total_qs = 0
            for model in pred_raw:
                if not any(m in model for m in members):
                    continue
                for q_str, data in pred_raw[model].items():
                    total_qs += 1
                    if n in data['set']:
                        votes += 1
            family_scores[n] = votes / max(total_qs, 1)
        results[family_name] = family_scores

    # 跨族一致性: 3个族都强=最强信号
    cross_family = {}
    for n in range(1, 81):
        rates = [results[f].get(n, 0) for f in families]
        cross_family[n] = min(rates)  # 最弱族的投票率=瓶颈
    results['cross_family_min'] = cross_family

    # 跨族不一致性: 族间差异大的号码
    family_disagreement = {}
    for n in range(1, 81):
        rates = [results[f].get(n, 0) for f in families]
        family_disagreement[n] = max(rates) - min(rates)
    results['family_disagreement'] = family_disagreement

    return results


# ================================================================
# 因子G: 极端分位信号
# ================================================================
def factor_g_extreme_quantile(pred_raw):
    """
    q0.1独有号码(仅在低分位出现, 高分位消失) — "模型认为不太可能但有可能"
    q0.9独有号码(仅在高分位出现) — "模型非常确定会出现"
    q0.1∩q0.9(两端都出现) — "模型认为该号码概率分布宽"
    """
    q01_only = {}
    q09_only = {}
    both_extreme = {}

    for n in range(1, 81):
        in_q01 = 0
        in_q09 = 0
        in_mid = 0  # q0.3-q0.7
        total_models = 0

        for model in pred_raw:
            total_models += 1
            if '0.1' in pred_raw[model] and n in pred_raw[model]['0.1']['set']:
                in_q01 += 1
            if '0.9' in pred_raw[model] and n in pred_raw[model]['0.9']['set']:
                in_q09 += 1
            for q in ['0.3', '0.4', '0.5', '0.6', '0.7']:
                if q in pred_raw[model] and n in pred_raw[model][q]['set']:
                    in_mid += 1
                    break

        # q0.9独有: 在q0.9出现多但中间分位少
        q09_only[n] = max(0, in_q09 - in_mid)
        # q0.1独有: 在q0.1出现多但中间分位少
        q01_only[n] = max(0, in_q01 - in_mid)
        # 两极都出现
        both_extreme[n] = min(in_q01, in_q09)

    return {'q09_only': q09_only, 'q01_only': q01_only, 'both_extreme': both_extreme}


# ================================================================
# 主实验
# ================================================================
def evaluate_factor(factor_scores, dates, draws, factor_name, top_ns=[5, 8, 10, 15, 20]):
    """评估单个因子的Top-N命中率"""
    results = {}
    for top_n in top_ns:
        hits = []
        for date in dates:
            actual = draws[date]
            scores = factor_scores[date]
            if not scores:
                continue
            top = sorted(scores.items(), key=lambda x: -x[1])[:top_n]
            for n, s in top:
                if s > 0:
                    hits.append(1 if n in actual else 0)
        if hits:
            rate = np.mean(hits)
            n_samples = len(hits)
            # 二项检验
            p_val = sp_stats.binomtest(sum(hits), n_samples, 0.25, alternative='greater').pvalue
            results[f'top{top_n}'] = {
                'rate': rate, 'n': n_samples, 'p': p_val,
                'lift': rate - 0.25, 'sig': '***' if p_val < 0.001 else '**' if p_val < 0.01 else '*' if p_val < 0.05 else ''
            }
    return results


def evaluate_factor_buckets(factor_scores, dates, draws, factor_name, n_buckets=5):
    """评估因子分桶命中率"""
    all_scores = []
    all_hits = []
    for date in dates:
        actual = draws[date]
        scores = factor_scores[date]
        for n in range(1, 81):
            s = scores.get(n, 0)
            all_scores.append(s)
            all_hits.append(1 if n in actual else 0)

    if not all_scores or len(set(all_scores)) < 2:
        return {}

    try:
        bins = pd.qcut(all_scores, n_buckets, duplicates='drop')
    except ValueError:
        return {}

    bucket_results = {}
    for b in sorted(set(bins)):
        mask = [bins.iloc[i] == b if hasattr(bins, 'iloc') else bins[i] == b for i in range(len(bins))]
        bucket_hits = [all_hits[i] for i in range(len(mask)) if mask[i]]
        if bucket_hits:
            bucket_results[str(b)] = {
                'rate': np.mean(bucket_hits),
                'n': len(bucket_hits),
            }
    return bucket_results


def main():
    print("=" * 70)
    print("  predictions.csv 因子挖掘全面审查")
    print("=" * 70)

    draws = load_actual_draws()
    dates = get_valid_dates(draws)
    print(f"有效回测天数: {len(dates)} ({dates[0]} ~ {dates[-1]})")

    # 预计算所有因子
    print("\n计算7个候选因子...")
    all_factors = {
        'A_position_consistency': {},
        'B_position_deviation': {},
        'C_model_disagreement': {},
        'D_quantile_span': {},
        'E_position_stability': {},
        'F_chronos_consensus': {},
        'F_tabular_consensus': {},
        'F_dl_consensus': {},
        'F_cross_family_min': {},
        'F_family_disagreement': {},
        'G_q09_only': {},
        'G_q01_only': {},
        'G_both_extreme': {},
    }

    for i, date in enumerate(dates):
        if i % 20 == 0:
            print(f"  处理 {i+1}/{len(dates)}...")
        pred_raw = load_predictions_full(date)
        if not pred_raw:
            continue

        all_factors['A_position_consistency'][date] = factor_a_position_consistency(pred_raw)
        all_factors['B_position_deviation'][date] = factor_b_position_deviation(pred_raw)
        all_factors['C_model_disagreement'][date] = factor_c_model_disagreement(pred_raw)
        all_factors['D_quantile_span'][date] = factor_d_quantile_span(pred_raw)
        all_factors['E_position_stability'][date] = factor_e_position_stability(pred_raw)

        f_results = factor_f_model_subset_consensus(pred_raw)
        all_factors['F_chronos_consensus'][date] = f_results['chronos']
        all_factors['F_tabular_consensus'][date] = f_results['tabular']
        all_factors['F_dl_consensus'][date] = f_results['dl']
        all_factors['F_cross_family_min'][date] = f_results['cross_family_min']
        all_factors['F_family_disagreement'][date] = f_results['family_disagreement']

        g_results = factor_g_extreme_quantile(pred_raw)
        all_factors['G_q09_only'][date] = g_results['q09_only']
        all_factors['G_q01_only'][date] = g_results['q01_only']
        all_factors['G_both_extreme'][date] = g_results['both_extreme']

    # === 评估所有因子 ===
    print("\n" + "=" * 70)
    print("  Phase 1: 全因子Top-N命中率评估")
    print("=" * 70)

    summary = {}
    print(f"\n{'因子':>30s}  {'Top-5':>12s}  {'Top-8':>12s}  {'Top-10':>12s}  {'Top-15':>12s}  {'Top-20':>12s}")
    print("-" * 95)

    for factor_name, factor_data in all_factors.items():
        results = evaluate_factor(factor_data, dates, draws, factor_name)
        summary[factor_name] = results

        cols = []
        for tn in [5, 8, 10, 15, 20]:
            key = f'top{tn}'
            if key in results:
                r = results[key]
                cols.append(f"{r['rate']:.1%}{r['sig']}")
            else:
                cols.append("N/A")
        print(f"{factor_name:>30s}  {cols[0]:>12s}  {cols[1]:>12s}  {cols[2]:>12s}  {cols[3]:>12s}  {cols[4]:>12s}")

    # === 分桶分析 ===
    print("\n" + "=" * 70)
    print("  Phase 1b: 关键因子分桶命中率")
    print("=" * 70)

    for factor_name in ['A_position_consistency', 'D_quantile_span', 'F_cross_family_min',
                         'F_dl_consensus', 'G_q09_only', 'E_position_stability']:
        bucket_results = evaluate_factor_buckets(all_factors[factor_name], dates, draws, factor_name)
        if bucket_results:
            print(f"\n{factor_name}:")
            for bucket, stats in sorted(bucket_results.items()):
                rate = stats['rate']
                marker = " ✓" if rate > 0.27 else " ✗" if rate < 0.23 else ""
                print(f"  {bucket:>30s}  {rate:.1%} (n={stats['n']}){marker}")

    # === 与现有信号的相关性 ===
    print("\n" + "=" * 70)
    print("  Phase 1c: 新因子与现有CM/CQ信号的冗余度")
    print("=" * 70)

    # 计算现有总票数(pred_stability proxy)
    for factor_name in all_factors:
        # 检查新因子top-10与CM_q0.8共识top-10的重叠度
        overlaps = []
        for date in dates:
            pred_raw = load_predictions_full(date)
            if not pred_raw:
                continue
            # CM_q0.8 top-10
            q08_counter = Counter()
            for m in pred_raw:
                if '0.8' in pred_raw[m]:
                    for n in pred_raw[m]['0.8']['set']:
                        q08_counter[n] += 1
            cm_top10 = set(n for n, _ in q08_counter.most_common(10))

            # 新因子top-10
            factor_scores = all_factors[factor_name].get(date, {})
            if not factor_scores:
                continue
            new_top10 = set(n for n, _ in sorted(factor_scores.items(), key=lambda x: -x[1])[:10])

            overlap = len(cm_top10 & new_top10) / 10
            overlaps.append(overlap)

        if overlaps:
            mean_overlap = np.mean(overlaps)
            independence = 1 - mean_overlap
            marker = "独立✓" if independence > 0.6 else "部分冗余" if independence > 0.3 else "高冗余✗"
            print(f"  {factor_name:>30s}  重叠={mean_overlap:.1%}  独立度={independence:.1%}  {marker}")

    # === 最终汇总 ===
    print("\n" + "=" * 70)
    print("  汇总: 有效因子识别")
    print("=" * 70)

    effective = []
    for factor_name, results in summary.items():
        top5 = results.get('top5', {})
        top8 = results.get('top8', {})
        top10 = results.get('top10', {})

        best = None
        for r in [top5, top8, top10]:
            if r and r.get('rate', 0) > 0.27 and r.get('p', 1) < 0.05:
                if best is None or r['rate'] > best['rate']:
                    best = r
                    best['key'] = f"top{5 if r is top5 else 8 if r is top8 else 10}"

        if best:
            effective.append({
                'factor': factor_name,
                'best_config': best.get('key', ''),
                'rate': best['rate'],
                'lift': best['lift'],
                'p': best['p'],
                'sig': best['sig'],
            })

    if effective:
        effective.sort(key=lambda x: -x['rate'])
        print(f"\n有效因子 (命中率>27%, p<0.05):")
        print(f"{'因子':>30s}  {'配置':>8s}  {'命中率':>8s}  {'lift':>8s}  {'p值':>10s}")
        print("-" * 70)
        for e in effective:
            print(f"{e['factor']:>30s}  {e['best_config']:>8s}  {e['rate']:>7.1%}  {e['lift']:>+7.1%}  {e['p']:>10.4f}{e['sig']}")
    else:
        print("\n无有效新因子 — predictions.csv的信号已被现有引擎充分挖掘")

    print(f"\n无效因子 (命中率≤27% 或 p≥0.05):")
    ineffective = [f for f in summary if f not in [e['factor'] for e in effective]]
    for f in ineffective:
        top10 = summary[f].get('top10', {})
        if top10:
            print(f"  {f:>30s}  top10={top10.get('rate', 0):.1%} p={top10.get('p', 1):.3f}")

    # 保存
    output_path = PROJECT_ROOT / 'Forecasted' / 'kl8_date_features_exp' / 'factor_mining_results.json'
    os.makedirs(output_path.parent, exist_ok=True)
    save_data = {
        'n_days': len(dates),
        'date_range': f"{dates[0]}~{dates[-1]}",
        'summary': {k: {kk: {kkk: float(vvv) if isinstance(vvv, (np.floating, float)) else vvv
                              for kkk, vvv in vv.items()}
                        for kk, vv in v.items()}
                    for k, v in summary.items()},
        'effective_factors': effective,
    }
    with open(output_path, 'w') as f:
        json.dump(save_data, f, indent=2, default=str)
    print(f"\n结果已保存: {output_path}")


if __name__ == '__main__':
    main()
