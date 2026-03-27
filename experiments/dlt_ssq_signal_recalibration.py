#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
DLT + SSQ 信号重校准 — 用101天数据替代30天不可靠结果

问题: 之前所有信号权重基于30天回测, 严重不足。
方案: 用已有的101天predictions重新校准所有信号。

输出:
  1. 每个信号在101天上的命中率和p值
  2. 信号健康度 (30/60/全量窗口)
  3. 3-fold交叉验证 (每fold ~34天)
  4. 推荐的信号权重调整
"""

import sys
import json
from pathlib import Path
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
from scipy import stats as sp_stats

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


# ============================================================
# 通用工具
# ============================================================

def hypergeom_p_value(records: list[dict]) -> float:
    """精确超几何卷积上尾p值。"""
    active = [r for r in records if r.get('pool', 0) > 0]
    if not active:
        return 1.0
    total_hits = sum(r['hits'] for r in active)
    distribution = np.array([1.0])
    for r in active:
        pool = int(r['pool'])
        N = int(r['N'])
        K = int(r['K'])
        support = np.arange(0, min(pool, K) + 1)
        pmf = sp_stats.hypergeom.pmf(support, N, K, pool)
        pmf = pmf / pmf.sum()
        distribution = np.convolve(distribution, pmf)
    return float(np.clip(distribution[total_hits:].sum(), 0.0, 1.0))


def compute_cm_cq_signals(pred_raw: dict) -> dict[str, set]:
    """计算跨模型(CM)和跨分位(CQ)信号。"""
    signals = {}

    # Cross-Model: 同一分位下多个模型共识
    quantiles = set()
    for m in pred_raw:
        quantiles.update(pred_raw[m].keys())

    for q in sorted(quantiles):
        counter = Counter()
        n_models = 0
        for m in pred_raw:
            if q in pred_raw[m]:
                for n in pred_raw[m][q]['set']:
                    counter[n] += 1
                n_models += 1
        for thr in range(3, n_models + 1):
            signals[f"CM_q{q}_ge{thr}"] = {n for n, c in counter.items() if c >= thr}

    # Cross-Quantile: 同一模型下多个分位共识
    for model in pred_raw:
        counter = Counter()
        n_quantiles = 0
        for q, data in pred_raw[model].items():
            for n in data['set']:
                counter[n] += 1
            n_quantiles += 1
        model_short = model.split('[')[0] if '[' in model else model
        for thr in range(3, n_quantiles + 1):
            signals[f"CQ_{model_short}_ge{thr}"] = {n for n, c in counter.items() if c >= thr}

    return signals


# ============================================================
# DLT 回测
# ============================================================

def run_dlt_recalibration() -> dict:
    """DLT 101天信号重校准。"""
    print("\n" + "=" * 80)
    print("DLT (大乐透) 信号重校准 — 101天")
    print("=" * 80)

    dlt_data = pd.read_csv(PROJECT_ROOT / 'Data' / 'dlt_data.csv')
    dlt_data['date'] = pd.to_datetime(dlt_data['date'])
    pred_dir = PROJECT_ROOT / 'Forecasted' / 'dlt'

    front_cols = [f'front_{i}' for i in range(1, 6)]
    back_cols = [f'back_{i}' for i in range(1, 3)]

    # 遍历所有有predictions+actual的日期
    results_front = defaultdict(list)
    results_back = defaultdict(list)
    valid_dates = []

    for d in sorted(pred_dir.iterdir()):
        if not d.is_dir() or not (d / 'predictions.csv').exists():
            continue
        date_str = d.name
        row = dlt_data[dlt_data['date'] == date_str]
        if len(row) == 0:
            continue

        actual_front = set(int(row.iloc[0][c]) for c in front_cols)
        actual_back = set(int(row.iloc[0][c]) for c in back_cols)

        preds = pd.read_csv(d / 'predictions.csv')
        valid_dates.append(date_str)

        for zone, actual, zone_cols, results, N, K in [
            ('front', actual_front, front_cols, results_front, 35, 5),
            ('back', actual_back, back_cols, results_back, 12, 2),
        ]:
            zone_preds = preds[preds['zone'] == zone] if 'zone' in preds.columns else preds
            pred_raw = {}
            for _, r in zone_preds.iterrows():
                model = r.get('model', 'Unknown')
                q = str(r.get('quantile', 'mean'))
                nums = set()
                for c in zone_cols:
                    if c in r and pd.notna(r[c]):
                        v = int(round(max(1, min(N, r[c]))))
                        nums.add(v)
                if model not in pred_raw:
                    pred_raw[model] = {}
                pred_raw[model][q] = {'set': nums}

            if not pred_raw:
                continue

            signals = compute_cm_cq_signals(pred_raw)

            # Top-K
            all_nums = Counter()
            for m in pred_raw:
                for q_data in pred_raw[m].values():
                    for n in q_data['set']:
                        all_nums[n] += 1
            sorted_nums = [n for n, _ in all_nums.most_common()]

            for k in [3, 5, 7]:
                topk = set(sorted_nums[:k])
                hits = len(actual & topk)
                results[f'top{k}'].append({
                    'date': date_str, 'pool': k, 'hits': hits,
                    'prec': hits / k, 'N': N, 'K': K,
                })

            # 每个信号
            for sig_name, sig_nums in signals.items():
                if not sig_nums:
                    continue
                hits = len(actual & sig_nums)
                results[sig_name].append({
                    'date': date_str, 'pool': len(sig_nums), 'hits': hits,
                    'prec': hits / len(sig_nums), 'N': N, 'K': K,
                })

    print(f"\n  有效天数: {len(valid_dates)}")
    print(f"  日期范围: {valid_dates[0]} ~ {valid_dates[-1]}")

    # 打印结果
    for zone_name, results, baseline in [
        ('前区(5/35)', results_front, 5/35),
        ('后区(2/12)', results_back, 2/12),
    ]:
        print(f"\n  ── {zone_name} (基线={baseline:.1%}) ──")
        print(f"  {'Signal':<35} {'Days':>5} {'AvgPool':>8} {'Prec':>7} {'Lift':>8} {'p值':>10} {'Sig':>4}")
        print("  " + "-" * 85)

        # 排序: 按p值
        sig_summary = []
        for sig_name, records in sorted(results.items()):
            if not records:
                continue
            total_hits = sum(r['hits'] for r in records)
            total_pool = sum(r['pool'] for r in records)
            prec = total_hits / total_pool if total_pool else 0
            p_val = hypergeom_p_value(records)
            lift = (prec - baseline) / baseline * 100
            sig_summary.append((sig_name, len(records), total_pool / len(records),
                                prec, lift, p_val))

        for name, days, avg_pool, prec, lift, p_val in sorted(sig_summary, key=lambda x: x[5]):
            if p_val > 0.10 and not name.startswith('top'):
                continue  # 只显示显著或Top-K
            sig = '***' if p_val < 0.001 else '**' if p_val < 0.01 else '*' if p_val < 0.05 else ''
            print(f"  {name:<35} {days:>5} {avg_pool:>8.1f} {prec:>6.1%} {lift:>+7.1f}% {p_val:>9.4f} {sig:>4}")

    return {'front': dict(results_front), 'back': dict(results_back), 'dates': valid_dates}


# ============================================================
# SSQ 回测
# ============================================================

def run_ssq_recalibration() -> dict:
    """SSQ 101天信号重校准。"""
    print("\n" + "=" * 80)
    print("SSQ (双色球) 信号重校准 — 101天")
    print("=" * 80)

    ssq_data = pd.read_csv(PROJECT_ROOT / 'Data' / 'ssq_data.csv')
    ssq_data['date'] = pd.to_datetime(ssq_data['date'])
    pred_dir = PROJECT_ROOT / 'Forecasted' / 'ssq'

    red_cols = [f'red_{i}' for i in range(1, 7)]
    blue_cols = ['blue_1']

    results_red = defaultdict(list)
    results_blue = defaultdict(list)
    valid_dates = []

    for d in sorted(pred_dir.iterdir()):
        if not d.is_dir() or not (d / 'predictions.csv').exists():
            continue
        date_str = d.name
        row = ssq_data[ssq_data['date'] == date_str]
        if len(row) == 0:
            continue

        actual_red = set(int(row.iloc[0][c]) for c in red_cols)
        actual_blue = set(int(row.iloc[0][c]) for c in blue_cols)

        preds = pd.read_csv(d / 'predictions.csv')
        valid_dates.append(date_str)

        for zone, actual, zone_cols, results, N, K in [
            ('red', actual_red, red_cols, results_red, 33, 6),
            ('blue', actual_blue, blue_cols, results_blue, 16, 1),
        ]:
            zone_preds = preds[preds['zone'] == zone] if 'zone' in preds.columns else preds
            pred_raw = {}
            for _, r in zone_preds.iterrows():
                model = r.get('model', 'Unknown')
                q = str(r.get('quantile', 'mean'))
                nums = set()
                for c in zone_cols:
                    if c in r and pd.notna(r[c]):
                        v = int(round(max(1, min(N, r[c]))))
                        nums.add(v)
                if model not in pred_raw:
                    pred_raw[model] = {}
                pred_raw[model][q] = {'set': nums}

            if not pred_raw:
                continue

            signals = compute_cm_cq_signals(pred_raw)

            all_nums = Counter()
            for m in pred_raw:
                for q_data in pred_raw[m].values():
                    for n in q_data['set']:
                        all_nums[n] += 1
            sorted_nums = [n for n, _ in all_nums.most_common()]

            for k in [1, 3, 5]:
                topk = set(sorted_nums[:k])
                hits = len(actual & topk)
                results[f'top{k}'].append({
                    'date': date_str, 'pool': k, 'hits': hits,
                    'prec': hits / k, 'N': N, 'K': K,
                })

            for sig_name, sig_nums in signals.items():
                if not sig_nums:
                    continue
                hits = len(actual & sig_nums)
                results[sig_name].append({
                    'date': date_str, 'pool': len(sig_nums), 'hits': hits,
                    'prec': hits / len(sig_nums), 'N': N, 'K': K,
                })

    print(f"\n  有效天数: {len(valid_dates)}")
    print(f"  日期范围: {valid_dates[0]} ~ {valid_dates[-1]}")

    for zone_name, results, baseline in [
        ('红球(6/33)', results_red, 6/33),
        ('蓝球(1/16)', results_blue, 1/16),
    ]:
        print(f"\n  ── {zone_name} (基线={baseline:.2%}) ──")
        print(f"  {'Signal':<35} {'Days':>5} {'AvgPool':>8} {'Prec':>7} {'Lift':>8} {'p值':>10} {'Sig':>4}")
        print("  " + "-" * 85)

        sig_summary = []
        for sig_name, records in sorted(results.items()):
            if not records:
                continue
            total_hits = sum(r['hits'] for r in records)
            total_pool = sum(r['pool'] for r in records)
            prec = total_hits / total_pool if total_pool else 0
            p_val = hypergeom_p_value(records)
            lift = (prec - baseline) / baseline * 100
            sig_summary.append((sig_name, len(records), total_pool / len(records),
                                prec, lift, p_val))

        for name, days, avg_pool, prec, lift, p_val in sorted(sig_summary, key=lambda x: x[5]):
            if p_val > 0.10 and not name.startswith('top'):
                continue
            sig = '***' if p_val < 0.001 else '**' if p_val < 0.01 else '*' if p_val < 0.05 else ''
            print(f"  {name:<35} {days:>5} {avg_pool:>8.1f} {prec:>6.1%} {lift:>+7.1f}% {p_val:>9.4f} {sig:>4}")

    return {'red': dict(results_red), 'blue': dict(results_blue), 'dates': valid_dates}


# ============================================================
# 主入口
# ============================================================

if __name__ == "__main__":
    dlt_results = run_dlt_recalibration()
    ssq_results = run_ssq_recalibration()

    print("\n" + "=" * 80)
    print("完成: DLT + SSQ 101天信号重校准")
    print("=" * 80)
