#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
大乐透 (DLT) 回测分析工具 v1.0

策略:
  不做滚动重训练(每期40min不现实)，而是:
  1. 对历史N期数据，逐期截断→预测→与实际对比
  2. 统计CM/CQ信号在各期的命中率
  3. 计算p值(超几何检验) + walk-forward稳定性
  4. 输出校准后的信号权重

用法:
    python Tools/dlt_batch_backtest.py --periods 100
    python Tools/dlt_batch_backtest.py --periods 50 --zone front
"""

import os
import sys
import json
import argparse
import pandas as pd
import numpy as np
from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime
from scipy import stats as sp_stats

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
DATA_FILE = PROJECT_ROOT / "Data" / "dlt_data.csv"
PRED_DIR = PROJECT_ROOT / "Forecasted" / "dlt"


# ── 数据加载 ──────────────────────────────────────────────

def load_data():
    df = pd.read_csv(DATA_FILE)
    df['date'] = pd.to_datetime(df['date'])
    df = df.sort_values('date').reset_index(drop=True)
    front_cols = [f'front_{i}' for i in range(1, 6)]
    back_cols = [f'back_{i}' for i in range(1, 3)]
    return df, front_cols, back_cols


def get_actual(df, cols, date_str):
    """获取某日实际开奖号码"""
    row = df[df['date'] == date_str]
    if len(row) == 0:
        return None
    return set(int(row.iloc[0][c]) for c in cols)


def load_predictions_raw(date_str, zone='front'):
    """加载指定日期/区域的预测"""
    pf = PRED_DIR / date_str / "predictions.csv"
    if not pf.exists():
        return None
    preds = pd.read_csv(pf)
    zone_preds = preds[preds['zone'] == zone]
    if zone_preds.empty:
        return None

    if zone == 'front':
        col_prefix, n_cols, num_range = 'front', 5, (1, 35)
    else:
        col_prefix, n_cols, num_range = 'back', 2, (1, 12)

    result = {}
    for _, row in zone_preds.iterrows():
        model = row['model']
        q = str(row['quantile'])
        positions = []
        for i in range(1, n_cols + 1):
            col_name = f'{col_prefix}_{i}'
            if col_name in row and pd.notna(row[col_name]):
                v = int(round(max(num_range[0], min(num_range[1], row[col_name]))))
                positions.append(v)
            else:
                positions.append(None)
        nums = set(v for v in positions if v is not None)
        if model not in result:
            result[model] = {}
        result[model][q] = {'positions': positions, 'set': nums}
    return result


# ── 信号计算 ──────────────────────────────────────────────

def get_model_weight(model_name):
    weights = {
        'WeightedEnsemble': 1.3,
        'TemporalFusionTransformer': 1.2,
        'DeepAR': 1.1,
        'DirectTabular': 1.0,
        'RecursiveTabular': 1.0,
        'Chronos': 0.9,
        'SeasonalNaive': 0.8,
        'PatchTST': 1.0,
        'DLinear': 1.0,
    }
    for key, w in weights.items():
        if key in model_name:
            return w
    return 1.0


def compute_all_signals(pred_raw):
    """计算所有CM和CQ信号"""
    signals = {}

    # 跨模型共识 (CM)
    quantiles = set()
    for m in pred_raw:
        quantiles.update(pred_raw[m].keys())

    for q in sorted(quantiles):
        num_counter = Counter()
        n_models = 0
        for m in pred_raw:
            if q in pred_raw[m]:
                for n in pred_raw[m][q]['set']:
                    num_counter[n] += 1
                n_models += 1
        for threshold in range(2, n_models + 1):
            key = f"CM_q{q}_ge{threshold}"
            signals[key] = {n for n, c in num_counter.items() if c >= threshold}

    # 跨分位共识 (CQ)
    for model in pred_raw:
        num_counter = Counter()
        n_q = len(pred_raw[model])
        for q, data in pred_raw[model].items():
            for n in data['set']:
                num_counter[n] += 1
        for threshold in range(3, n_q + 1):
            key = f"CQ_{model}_ge{threshold}"
            signals[key] = {n for n, c in num_counter.items() if c >= threshold}

    return signals


def compute_top_n(pred_raw, num_range, top_n=5):
    """计算加权评分的Top-N号码"""
    lo, hi = num_range
    scores = defaultdict(float)

    for model in pred_raw:
        w = get_model_weight(model)
        for q, data in pred_raw[model].items():
            for n in data['set']:
                if lo <= n <= hi:
                    scores[n] += w

    sorted_nums = sorted(scores.items(), key=lambda x: -x[1])
    return [n for n, _ in sorted_nums[:top_n]]


# ── 回测核心 ──────────────────────────────────────────────

def backtest_signal(signal_name, signal_hits_per_day, actual_per_day, num_range, n_draw):
    """
    回测单个信号的命中率。

    signal_hits_per_day: {date_str: set of predicted numbers}
    actual_per_day: {date_str: set of actual numbers}
    """
    lo, hi = num_range
    pool_size = hi - lo + 1

    total_predicted = 0
    total_hit = 0
    daily_results = []

    for date_str in sorted(signal_hits_per_day.keys()):
        predicted = signal_hits_per_day[date_str]
        actual = actual_per_day.get(date_str)
        if actual is None or len(predicted) == 0:
            continue

        hits = predicted & actual
        total_predicted += len(predicted)
        total_hit += len(hits)
        daily_results.append({
            'date': date_str,
            'predicted': len(predicted),
            'hit': len(hits),
            'hit_rate': len(hits) / len(predicted) if len(predicted) > 0 else 0,
        })

    if total_predicted == 0:
        return None

    hit_rate = total_hit / total_predicted
    baseline = n_draw / pool_size
    n_days = len(daily_results)

    # p值: 精确二项检验
    p_value = sp_stats.binomtest(total_hit, total_predicted, baseline, alternative='greater').pvalue

    # Walk-forward: 前半 vs 后半
    half = n_days // 2
    first_half = daily_results[:half]
    second_half = daily_results[half:]

    def calc_rate(results):
        tp = sum(r['predicted'] for r in results)
        th = sum(r['hit'] for r in results)
        return th / tp if tp > 0 else 0

    wf_first = calc_rate(first_half)
    wf_second = calc_rate(second_half)

    return {
        'signal': signal_name,
        'hit_rate': round(hit_rate * 100, 1),
        'baseline': round(baseline * 100, 1),
        'lift': round((hit_rate - baseline) * 100, 1),
        'p_value': round(p_value, 6),
        'n_days': n_days,
        'total_predicted': total_predicted,
        'total_hit': total_hit,
        'avg_per_day': round(total_predicted / n_days, 1),
        'wf_first': round(wf_first * 100, 1),
        'wf_second': round(wf_second * 100, 1),
        'wf_stable': abs(wf_first - wf_second) < 0.10,
    }


def run_backtest(zone='front', periods=100):
    """运行完整回测"""
    df, front_cols, back_cols = load_data()

    if zone == 'front':
        target_cols = front_cols
        num_range = (1, 35)
        n_draw = 5
    else:
        target_cols = back_cols
        num_range = (1, 12)
        n_draw = 2

    # 找所有有预测的日期
    if not PRED_DIR.exists():
        print("ERROR: No prediction directory")
        return

    pred_dates = sorted([
        d.name for d in PRED_DIR.iterdir()
        if d.is_dir() and d.name.startswith('2')
        and (d / 'predictions.csv').exists()
    ])

    if not pred_dates:
        print("ERROR: No prediction files found")
        return

    # 限制到最近N期
    pred_dates = pred_dates[-periods:]
    print(f"回测范围: {pred_dates[0]} ~ {pred_dates[-1]} ({len(pred_dates)} 期)")
    print(f"区域: {zone}, 号码范围: {num_range}, 每期开{n_draw}个")

    # 收集每日信号和实际结果
    all_signal_hits = defaultdict(dict)  # {signal_name: {date: set}}
    top_n_hits = defaultdict(dict)  # {top_n: {date: set}}
    actual_per_day = {}

    valid_days = 0
    for date_str in pred_dates:
        actual = get_actual(df, target_cols, date_str)
        if actual is None:
            continue
        actual_per_day[date_str] = actual

        pred_raw = load_predictions_raw(date_str, zone)
        if pred_raw is None:
            continue

        valid_days += 1
        signals = compute_all_signals(pred_raw)

        for sig_name, sig_nums in signals.items():
            if len(sig_nums) > 0:
                all_signal_hits[sig_name][date_str] = sig_nums

        # Top-N 评分
        for top_n in [3, 5, 7, 10]:
            top_nums = compute_top_n(pred_raw, num_range, top_n)
            top_n_hits[f"Top-{top_n}"][date_str] = set(top_nums)

    print(f"有效回测天数: {valid_days}")
    if valid_days < 10:
        print("ERROR: Too few valid days for backtesting")
        return

    # 回测所有信号
    results = []

    # Top-N
    for name, hits in top_n_hits.items():
        r = backtest_signal(name, hits, actual_per_day, num_range, n_draw)
        if r:
            results.append(r)

    # CM/CQ 信号
    for sig_name, hits in all_signal_hits.items():
        if len(hits) < 10:  # 至少10天触发
            continue
        r = backtest_signal(sig_name, hits, actual_per_day, num_range, n_draw)
        if r:
            results.append(r)

    # 排序: p值升序
    results.sort(key=lambda x: x['p_value'])

    # 输出
    print(f"\n{'=' * 80}")
    print(f"  {zone.upper()} 区信号回测结果 ({valid_days} 天)")
    print(f"{'=' * 80}")
    print(f"  基线命中率: {n_draw}/{num_range[1]-num_range[0]+1} = {n_draw/(num_range[1]-num_range[0]+1)*100:.1f}%")
    print()

    print(f"{'信号':<35} {'命中率':>6} {'基线':>5} {'lift':>6} {'p值':>10} {'天数':>4} {'avg/day':>7} {'WF前':>5} {'WF后':>5} {'稳定':>4}")
    print("-" * 100)

    significant = []
    for r in results:
        star = '***' if r['p_value'] < 0.001 else '**' if r['p_value'] < 0.01 else '*' if r['p_value'] < 0.05 else ''
        stable_mark = 'Y' if r['wf_stable'] else 'N'
        print(f"{r['signal']:<35} {r['hit_rate']:>5.1f}% {r['baseline']:>4.1f}% {r['lift']:>+5.1f}% {r['p_value']:>10.6f}{star:<3} {r['n_days']:>4} {r['avg_per_day']:>7.1f} {r['wf_first']:>4.1f}% {r['wf_second']:>4.1f}% {stable_mark:>4}")

        if r['p_value'] < 0.05 and r['lift'] > 0:
            significant.append(r)

    print(f"\n显著信号 (p<0.05, lift>0): {len(significant)} / {len(results)}")

    # 保存结果
    output_dir = PROJECT_ROOT / "experiments" / "dlt_backtest"
    os.makedirs(output_dir, exist_ok=True)

    output_file = output_dir / f"backtest_{zone}_{valid_days}days.json"
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump({
            'zone': zone,
            'num_range': num_range,
            'n_draw': n_draw,
            'valid_days': valid_days,
            'date_range': [pred_dates[0], pred_dates[-1]],
            'results': results,
            'significant': significant,
        }, f, indent=2, ensure_ascii=False)
    print(f"\n结果已保存: {output_file}")

    return results, significant


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='大乐透回测分析')
    parser.add_argument('--periods', type=int, default=100, help='回测期数')
    parser.add_argument('--zone', type=str, default='both', choices=['front', 'back', 'both'])
    args = parser.parse_args()

    if args.zone == 'both':
        for z in ['front', 'back']:
            run_backtest(z, args.periods)
            print()
    else:
        run_backtest(args.zone, args.periods)
