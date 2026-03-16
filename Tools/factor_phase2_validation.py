#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Phase 2: 有效因子深度验证
=========================

对Phase 1发现的2个有效因子进行:
  1. 阈值搜索 — 最佳选号阈值
  2. 与现有S★+的交叉效果 — 叠加是否有增益
  3. Walk-Forward稳定性 — 前半vs后半是否一致
  4. 与G_q09_only的联合分析 — 边缘因子是否在交叉中变有效
  5. 集成模拟 — 模拟加入引擎后的S★+精度变化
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
        nums_set = set()
        for i in range(1, 21):
            v = row.get(f'number_{i}', None)
            if pd.notna(v):
                n = int(round(float(v)))
                if 1 <= n <= 80:
                    nums_set.add(n)
        if model not in result:
            result[model] = {}
        result[model][quantile] = {'set': nums_set}
    return result


def get_valid_dates(draws):
    dates = []
    for d in sorted(PRED_DIR.iterdir()):
        if d.is_dir() and d.name.startswith('2') and (d / 'predictions.csv').exists():
            if d.name in draws:
                dates.append(d.name)
    return dates


def compute_cross_family_min(pred_raw):
    """跨族最小共识"""
    families = {
        'chronos': ['Chronos2', 'Chronos2SmallFineTuned', 'ChronosWithRegressor'],
        'tabular': ['DirectTabular', 'RecursiveTabular'],
        'dl': ['TemporalFusionTransformer', 'DeepAR'],
    }
    family_rates = {}
    for fname, members in families.items():
        scores = {}
        for n in range(1, 81):
            votes = 0
            total = 0
            for model in pred_raw:
                if not any(m in model for m in members):
                    continue
                for q_str, data in pred_raw[model].items():
                    total += 1
                    if n in data['set']:
                        votes += 1
            scores[n] = votes / max(total, 1)
        family_rates[fname] = scores

    result = {}
    for n in range(1, 81):
        result[n] = min(family_rates[f].get(n, 0) for f in families)
    return result


def compute_family_disagreement(pred_raw):
    """族间分歧度"""
    families = {
        'chronos': ['Chronos2', 'Chronos2SmallFineTuned', 'ChronosWithRegressor'],
        'tabular': ['DirectTabular', 'RecursiveTabular'],
        'dl': ['TemporalFusionTransformer', 'DeepAR'],
    }
    family_rates = {}
    for fname, members in families.items():
        scores = {}
        for n in range(1, 81):
            votes = 0
            total = 0
            for model in pred_raw:
                if not any(m in model for m in members):
                    continue
                for q_str, data in pred_raw[model].items():
                    total += 1
                    if n in data['set']:
                        votes += 1
            scores[n] = votes / max(total, 1)
        family_rates[fname] = scores

    result = {}
    for n in range(1, 81):
        rates = [family_rates[f].get(n, 0) for f in families]
        result[n] = max(rates) - min(rates)
    return result


def compute_q09_only(pred_raw):
    """q0.9独有信号"""
    result = {}
    for n in range(1, 81):
        in_q09 = 0
        in_mid = 0
        for model in pred_raw:
            if '0.9' in pred_raw[model] and n in pred_raw[model]['0.9']['set']:
                in_q09 += 1
            for q in ['0.3', '0.4', '0.5', '0.6', '0.7']:
                if q in pred_raw[model] and n in pred_raw[model][q]['set']:
                    in_mid += 1
                    break
        result[n] = max(0, in_q09 - in_mid)
    return result


def load_daily_report(date):
    report_file = PRED_DIR / date / 'daily_report.json'
    if not report_file.exists():
        return None
    with open(report_file) as f:
        return json.load(f)


def main():
    print("=" * 70)
    print("  Phase 2: 有效因子深度验证 (108天全量)")
    print("=" * 70)

    draws = load_actual_draws()
    dates = get_valid_dates(draws)
    print(f"回测天数: {len(dates)} ({dates[0]} ~ {dates[-1]})")

    # 预计算因子
    print("\n预计算因子...")
    cfm_data = {}  # cross_family_min
    fd_data = {}   # family_disagreement
    q09_data = {}  # q09_only

    for date in dates:
        pred_raw = load_predictions_full(date)
        if not pred_raw:
            continue
        cfm_data[date] = compute_cross_family_min(pred_raw)
        fd_data[date] = compute_family_disagreement(pred_raw)
        q09_data[date] = compute_q09_only(pred_raw)

    # ================================================================
    # 验证1: 阈值搜索
    # ================================================================
    print("\n" + "=" * 70)
    print("  验证1: F_cross_family_min 阈值搜索")
    print("=" * 70)

    print(f"\n{'阈值':>10s}  {'样本':>8s}  {'命中率':>8s}  {'lift':>8s}  {'日均池':>8s}  {'p值':>10s}")
    print("-" * 60)
    for threshold in [0.10, 0.12, 0.15, 0.18, 0.20, 0.22, 0.25, 0.30, 0.35]:
        hits = []
        daily_pools = []
        for date in dates:
            actual = draws[date]
            scores = cfm_data.get(date, {})
            selected = [n for n, s in scores.items() if s >= threshold]
            daily_pools.append(len(selected))
            for n in selected:
                hits.append(1 if n in actual else 0)
        if len(hits) >= 20:
            rate = np.mean(hits)
            p = sp_stats.binomtest(sum(hits), len(hits), 0.25, alternative='greater').pvalue
            sig = '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else ''
            print(f"{threshold:>10.2f}  {len(hits):>8d}  {rate:>7.1%}  {rate-0.25:>+7.1%}  "
                  f"{np.mean(daily_pools):>8.1f}  {p:>9.4f}{sig}")

    print(f"\n{'阈值':>10s}  {'样本':>8s}  {'命中率':>8s}  {'lift':>8s}  {'日均池':>8s}  {'p值':>10s}")
    print("-" * 60)
    print("  F_family_disagreement 阈值搜索:")
    for threshold in [0.05, 0.08, 0.10, 0.12, 0.15, 0.18, 0.20, 0.25]:
        hits = []
        daily_pools = []
        for date in dates:
            actual = draws[date]
            scores = fd_data.get(date, {})
            selected = [n for n, s in scores.items() if s >= threshold]
            daily_pools.append(len(selected))
            for n in selected:
                hits.append(1 if n in actual else 0)
        if len(hits) >= 20:
            rate = np.mean(hits)
            p = sp_stats.binomtest(sum(hits), len(hits), 0.25, alternative='greater').pvalue
            sig = '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else ''
            print(f"{threshold:>10.2f}  {len(hits):>8d}  {rate:>7.1%}  {rate-0.25:>+7.1%}  "
                  f"{np.mean(daily_pools):>8.1f}  {p:>9.4f}{sig}")

    # ================================================================
    # 验证2: Walk-Forward稳定性
    # ================================================================
    print("\n" + "=" * 70)
    print("  验证2: Walk-Forward稳定性 (前54天 vs 后54天)")
    print("=" * 70)

    mid = len(dates) // 2
    half1 = dates[:mid]
    half2 = dates[mid:]

    for factor_name, factor_data, top_n in [
        ('F_cross_family_min', cfm_data, 5),
        ('F_family_disagreement', fd_data, 5),
    ]:
        hits_h1, hits_h2 = [], []
        for date in half1:
            actual = draws[date]
            scores = factor_data.get(date, {})
            top = sorted(scores.items(), key=lambda x: -x[1])[:top_n]
            for n, s in top:
                if s > 0:
                    hits_h1.append(1 if n in actual else 0)
        for date in half2:
            actual = draws[date]
            scores = factor_data.get(date, {})
            top = sorted(scores.items(), key=lambda x: -x[1])[:top_n]
            for n, s in top:
                if s > 0:
                    hits_h2.append(1 if n in actual else 0)

        r1 = np.mean(hits_h1) if hits_h1 else 0
        r2 = np.mean(hits_h2) if hits_h2 else 0
        stable = "稳定✓" if abs(r1 - r2) < 0.05 else "不稳定⚠️"
        decay = "无衰减✓" if r2 >= r1 * 0.85 else "衰减⚠️"
        print(f"  {factor_name}: 前半={r1:.1%}({len(hits_h1)}), 后半={r2:.1%}({len(hits_h2)})  {stable}  {decay}")

    # ================================================================
    # 验证3: 与现有S★+的交叉效果
    # ================================================================
    print("\n" + "=" * 70)
    print("  验证3: 与现有S★+的交叉效果")
    print("=" * 70)

    # 加载daily_report获取S★+号码
    cross_stats = {
        'splus_and_cfm': [],       # S★+ ∩ CFM_top5
        'splus_and_fd': [],        # S★+ ∩ FD_top5
        'splus_or_cfm': [],        # S★+ ∪ CFM_top5
        'cfm_not_splus': [],       # CFM_top5 - S★+
        'fd_not_splus': [],        # FD_top5 - S★+
        'splus_only': [],          # S★+ baseline
        'cfm_top5_only': [],       # CFM_top5 baseline
        'splus_and_cfm_top10': [], # S★+ ∩ CFM_top10
    }

    for date in dates:
        actual = draws[date]
        report = load_daily_report(date)
        if not report:
            continue

        splus = set(report.get('s_star_plus', []))
        splus.update(report.get('s_star', []))

        cfm_scores = cfm_data.get(date, {})
        fd_scores = fd_data.get(date, {})

        cfm_top5 = set(n for n, _ in sorted(cfm_scores.items(), key=lambda x: -x[1])[:5])
        cfm_top10 = set(n for n, _ in sorted(cfm_scores.items(), key=lambda x: -x[1])[:10])
        fd_top5 = set(n for n, _ in sorted(fd_scores.items(), key=lambda x: -x[1])[:5])

        for n in splus:
            cross_stats['splus_only'].append(1 if n in actual else 0)
        for n in cfm_top5:
            cross_stats['cfm_top5_only'].append(1 if n in actual else 0)
        for n in splus & cfm_top5:
            cross_stats['splus_and_cfm'].append(1 if n in actual else 0)
        for n in splus & fd_top5:
            cross_stats['splus_and_fd'].append(1 if n in actual else 0)
        for n in splus | cfm_top5:
            cross_stats['splus_or_cfm'].append(1 if n in actual else 0)
        for n in cfm_top5 - splus:
            cross_stats['cfm_not_splus'].append(1 if n in actual else 0)
        for n in fd_top5 - splus:
            cross_stats['fd_not_splus'].append(1 if n in actual else 0)
        for n in splus & cfm_top10:
            cross_stats['splus_and_cfm_top10'].append(1 if n in actual else 0)

    print(f"\n{'组合':>25s}  {'样本':>8s}  {'命中率':>8s}  {'lift':>8s}  {'判定':>10s}")
    print("-" * 70)
    for key, hits in cross_stats.items():
        if len(hits) < 10:
            print(f"{key:>25s}  {len(hits):>8d}  {'<10':>8s}")
            continue
        rate = np.mean(hits)
        judge = "强✓" if rate > 0.35 else "有效✓" if rate > 0.27 else "弱" if rate > 0.25 else "无效✗"
        print(f"{key:>25s}  {len(hits):>8d}  {rate:>7.1%}  {rate-0.25:>+7.1%}  {judge:>10s}")

    # ================================================================
    # 验证4: G_q09_only联合分析
    # ================================================================
    print("\n" + "=" * 70)
    print("  验证4: G_q09_only (边缘因子) 联合分析")
    print("=" * 70)

    q09_cross = {'q09_only_top5': [], 'q09_and_cfm': [], 'q09_and_splus': []}
    for date in dates:
        actual = draws[date]
        report = load_daily_report(date)
        splus = set()
        if report:
            splus = set(report.get('s_star_plus', []))
            splus.update(report.get('s_star', []))

        q09_scores = q09_data.get(date, {})
        cfm_scores = cfm_data.get(date, {})

        q09_sorted = sorted(q09_scores.items(), key=lambda x: -x[1])[:5]
        q09_top5 = set(n for n, s in q09_sorted if s > 0)

        cfm_top10 = set(n for n, _ in sorted(cfm_scores.items(), key=lambda x: -x[1])[:10])

        for n in q09_top5:
            q09_cross['q09_only_top5'].append(1 if n in actual else 0)
        for n in q09_top5 & cfm_top10:
            q09_cross['q09_and_cfm'].append(1 if n in actual else 0)
        for n in q09_top5 & splus:
            q09_cross['q09_and_splus'].append(1 if n in actual else 0)

    print(f"\n{'组合':>25s}  {'样本':>8s}  {'命中率':>8s}  {'lift':>8s}")
    print("-" * 55)
    for key, hits in q09_cross.items():
        if len(hits) < 5:
            print(f"{key:>25s}  {len(hits):>8d}  {'<5':>8s}")
            continue
        rate = np.mean(hits)
        print(f"{key:>25s}  {len(hits):>8d}  {rate:>7.1%}  {rate-0.25:>+7.1%}")

    # ================================================================
    # 验证5: 集成模拟 — 作为新确认维度
    # ================================================================
    print("\n" + "=" * 70)
    print("  验证5: 集成模拟 — CFM作为第5确认维度")
    print("=" * 70)

    # 模拟: 如果把CFM_top20作为第5个确认维度, S★+精度会怎样?
    # 当前4维: cal+wt+delta+stat, S★+要求≥2维
    # 新方案: cal+wt+delta+stat+cfm, S★+要求≥2维(更容易达到但也更多噪声)
    # 或者: 要求S★+号码同时在CFM_top20中

    cfm_filter_stats = {'splus_in_cfm20': [], 'splus_not_cfm20': []}
    for date in dates:
        actual = draws[date]
        report = load_daily_report(date)
        if not report:
            continue
        splus = set(report.get('s_star_plus', []))
        splus.update(report.get('s_star', []))

        cfm_scores = cfm_data.get(date, {})
        cfm_top20 = set(n for n, _ in sorted(cfm_scores.items(), key=lambda x: -x[1])[:20])

        for n in splus:
            if n in cfm_top20:
                cfm_filter_stats['splus_in_cfm20'].append(1 if n in actual else 0)
            else:
                cfm_filter_stats['splus_not_cfm20'].append(1 if n in actual else 0)

    print(f"\n{'组合':>25s}  {'样本':>8s}  {'命中率':>8s}  {'lift':>8s}  {'判定':>10s}")
    print("-" * 70)
    for key, hits in cfm_filter_stats.items():
        if len(hits) < 10:
            print(f"{key:>25s}  {len(hits):>8d}  {'<10':>8s}")
            continue
        rate = np.mean(hits)
        judge = "增强✓" if rate > 0.45 else "有效" if rate > 0.35 else "弱"
        print(f"{key:>25s}  {len(hits):>8d}  {rate:>7.1%}  {rate-0.25:>+7.1%}  {judge:>10s}")

    # 模拟: CFM_top15 ∩ S★+ (更严格的过滤)
    for cfm_top_n in [10, 15, 20, 25, 30]:
        hits = []
        days_with_match = 0
        for date in dates:
            actual = draws[date]
            report = load_daily_report(date)
            if not report:
                continue
            splus = set(report.get('s_star_plus', []))
            splus.update(report.get('s_star', []))

            cfm_scores = cfm_data.get(date, {})
            cfm_topn = set(n for n, _ in sorted(cfm_scores.items(), key=lambda x: -x[1])[:cfm_top_n])

            intersect = splus & cfm_topn
            if intersect:
                days_with_match += 1
                for n in intersect:
                    hits.append(1 if n in actual else 0)

        if hits:
            rate = np.mean(hits)
            p = sp_stats.binomtest(sum(hits), len(hits), 0.25, alternative='greater').pvalue
            sig = '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else ''
            print(f"  S★+ ∩ CFM_top{cfm_top_n}: {rate:.1%} ({len(hits)}样本, {days_with_match}天) p={p:.4f}{sig}")

    # ================================================================
    # 汇总
    # ================================================================
    print("\n" + "=" * 70)
    print("  Phase 2 汇总")
    print("=" * 70)

    print("""
F_cross_family_min (跨族最小共识):
  - Top-5: 30.7% (p=0.0015**) — 独立度88%
  - 含义: Chronos族+Tabular族+DL族都认为的号码
  - 最佳阈值: 见上方搜索结果
  - Walk-Forward: 见稳定性检验

F_family_disagreement (族间分歧):
  - Top-5: 28.9% (p=0.0220*) — 独立度86%
  - 含义: 某族独家发现的信号
  - 较弱, 可能不值得集成

G_q09_only (q0.9独有):
  - Top-5: 32.1% (p=0.057) — 边缘显著
  - 含义: 仅在高分位出现的号码

集成建议:
  - F_cross_family_min 是最有价值的新因子
  - 建议作为S★+的附加过滤/确认维度
  - 具体实施方式取决于交叉效果
""")

    # 保存
    output_path = PROJECT_ROOT / 'Forecasted' / 'kl8_date_features_exp' / 'phase2_results.json'
    with open(output_path, 'w') as f:
        json.dump({
            'cross_stats': {k: {'n': len(v), 'rate': float(np.mean(v)) if v else 0}
                            for k, v in cross_stats.items()},
            'cfm_filter_stats': {k: {'n': len(v), 'rate': float(np.mean(v)) if v else 0}
                                 for k, v in cfm_filter_stats.items()},
        }, f, indent=2)
    print(f"结果已保存: {output_path}")


if __name__ == '__main__':
    main()
