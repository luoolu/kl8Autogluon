#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SSQ 滚动推理回测: 用已训练模型对历史窗口逐期推理，评估信号精度。
"""

import os, sys, json
import pandas as pd
import numpy as np
from pathlib import Path
from collections import Counter, defaultdict
from scipy import stats as sp_stats
from autogluon.timeseries import TimeSeriesDataFrame, TimeSeriesPredictor

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ssqForecasting.ssq_forecasting import (
    load_and_preprocess_data,
    prepare_timeseries_data,
    prepare_known_covariates_future,
)


def rolling_backtest(zone='red', n_periods=30):
    data_path = PROJECT_ROOT / 'Data' / 'ssq_data.csv'
    # Find the prediction directory
    pred_base = PROJECT_ROOT / 'Forecasted' / 'ssq'
    pred_dirs = sorted([d.name for d in pred_base.iterdir() if d.is_dir()]) if pred_base.exists() else []
    if not pred_dirs:
        print("ERROR: No SSQ prediction dirs")
        return
    latest = pred_dirs[-1]
    model_path = pred_base / latest / f'ag_models_{zone}'

    if not model_path.exists():
        print(f"ERROR: Model not found at {model_path}")
        return

    df, red_cols, blue_cols = load_and_preprocess_data(str(data_path))

    if zone == 'red':
        target_cols = red_cols
        num_range = (1, 33)
        n_draw = 6
        known_cov = ['_day_of_week', '_day_gap']
        all_covs = known_cov + ['_red_sum', '_red_odd_count', '_red_zone_1', '_red_zone_2',
                                '_red_zone_3', '_red_consec', '_red_tail_entropy', '_red_sum_diff']
    else:
        target_cols = blue_cols
        num_range = (1, 16)
        n_draw = 1
        known_cov = ['_day_of_week', '_day_gap']
        all_covs = known_cov + ['_blue_odd', '_blue_zone']

    lo, hi = num_range
    baseline = n_draw / (hi - lo + 1)

    print(f"加载{zone}模型...")
    predictor = TimeSeriesPredictor.load(str(model_path))

    print(f"滚动推理回测: 最近{n_periods}期, {zone}区")
    print(f"基线: {n_draw}/{hi-lo+1} = {baseline*100:.1f}%")

    signal_hits = defaultdict(lambda: {'total': 0, 'hit': 0, 'days': 0})
    top_n_results = {1: [], 3: [], 5: []} if zone == 'blue' else {3: [], 5: [], 7: []}
    position_results = defaultdict(list)

    total_periods = len(df)
    start_idx = total_periods - n_periods - 1

    for test_idx in range(start_idx, total_periods - 1):
        train_slice = df.iloc[:test_idx + 1]
        actual_row = df.iloc[test_idx + 1]
        actual_nums = set(int(actual_row[c]) for c in target_cols)

        ts_data = prepare_timeseries_data(train_slice, target_cols, all_covs)
        future_cov = prepare_known_covariates_future(train_slice, target_cols, known_cov)

        try:
            pred_raw = {}
            lb = predictor.leaderboard()
            for model_name in lb['model'].tolist():
                try:
                    preds = predictor.predict(ts_data, model=model_name, known_covariates=future_cov)
                    model_preds = {}
                    for q_col in preds.columns:
                        positions = []
                        for tc in target_cols:
                            v = preds.loc[tc, q_col].values[0]
                            v = int(round(max(lo, min(hi, v))))
                            positions.append(v)
                        nums = set(positions)
                        model_preds[str(q_col)] = {'positions': positions, 'set': nums}
                    pred_raw[model_name] = model_preds
                except:
                    continue

            if not pred_raw:
                continue

            # CM signals
            for q in set(q for m in pred_raw for q in pred_raw[m]):
                num_counter = Counter()
                n_models = 0
                for m in pred_raw:
                    if q in pred_raw[m]:
                        for n in pred_raw[m][q]['set']:
                            num_counter[n] += 1
                        n_models += 1
                for threshold in range(2, n_models + 1):
                    key = f"CM_q{q}_ge{threshold}"
                    sig_nums = {n for n, c in num_counter.items() if c >= threshold}
                    if sig_nums:
                        hits = sig_nums & actual_nums
                        signal_hits[key]['total'] += len(sig_nums)
                        signal_hits[key]['hit'] += len(hits)
                        signal_hits[key]['days'] += 1

            # CQ signals
            for model in pred_raw:
                num_counter = Counter()
                for q, data in pred_raw[model].items():
                    for n in data['set']:
                        num_counter[n] += 1
                for threshold in range(3, 10):
                    key = f"CQ_{model}_ge{threshold}"
                    sig_nums = {n for n, c in num_counter.items() if c >= threshold}
                    if sig_nums:
                        hits = sig_nums & actual_nums
                        signal_hits[key]['total'] += len(sig_nums)
                        signal_hits[key]['hit'] += len(hits)
                        signal_hits[key]['days'] += 1

            # Top-N
            scores = defaultdict(float)
            for model in pred_raw:
                for q, data in pred_raw[model].items():
                    for n in data['set']:
                        scores[n] += 1
            sorted_scores = sorted(scores.items(), key=lambda x: -x[1])
            for top_n in top_n_results:
                top_nums = set(n for n, _ in sorted_scores[:top_n])
                hits = top_nums & actual_nums
                top_n_results[top_n].append(len(hits) / max(len(top_nums), 1))

            # Position accuracy
            for pos, tc in enumerate(target_cols):
                actual_val = int(actual_row[tc])
                pos_preds = []
                for model in pred_raw:
                    for q, data in pred_raw[model].items():
                        if pos < len(data['positions']):
                            pos_preds.append(data['positions'][pos])
                if pos_preds:
                    median_pred = int(round(np.median(pos_preds)))
                    position_results[pos].append({
                        'actual': actual_val,
                        'median': median_pred,
                        'exact_hit': median_pred == actual_val,
                        'close_hit': abs(median_pred - actual_val) <= 2,
                    })

        except Exception as e:
            continue

    # Output
    valid_days = sum(1 for v in top_n_results.values() if v for _ in [1])
    valid_days = len(list(top_n_results.values())[0]) if any(top_n_results.values()) else 0

    print(f"\n{'='*80}")
    print(f"  {zone.upper()} 滚动推理回测结果 ({valid_days}期)")
    print(f"{'='*80}")

    print(f"\nTop-N 命中率:")
    for top_n in sorted(top_n_results.keys()):
        rates = top_n_results[top_n]
        if rates:
            mean_rate = np.mean(rates)
            total = sum(min(top_n, n_draw) for _ in rates)
            total_hits = int(mean_rate * len(rates) * top_n)
            p_val = sp_stats.binomtest(total_hits, len(rates) * top_n, baseline, 'greater').pvalue
            print(f"  Top-{top_n}: {mean_rate*100:.1f}% (基线{baseline*100:.1f}%, p={p_val:.4f})")

    if zone == 'blue':
        print(f"\n蓝球精确命中:")
        for pos in sorted(position_results.keys()):
            results = position_results[pos]
            exact = sum(1 for r in results if r['exact_hit'])
            close = sum(1 for r in results if r['close_hit'])
            n = len(results)
            print(f"  精确命中={exact}/{n}({exact/n*100:.1f}%), ±2={close}/{n}({close/n*100:.1f}%)")
    else:
        print(f"\n位置级精度:")
        for pos in sorted(position_results.keys()):
            results = position_results[pos]
            exact = sum(1 for r in results if r['exact_hit'])
            close = sum(1 for r in results if r['close_hit'])
            n = len(results)
            col_name = target_cols[pos]
            print(f"  {col_name}: 精确={exact}/{n}({exact/n*100:.1f}%), ±2={close}/{n}({close/n*100:.1f}%)")

    print(f"\n显著信号 (p<0.05):")
    sig_results = []
    for key, data in signal_hits.items():
        if data['total'] < 5 or data['days'] < 3:
            continue
        rate = data['hit'] / data['total']
        p_val = sp_stats.binomtest(data['hit'], data['total'], baseline, 'greater').pvalue
        sig_results.append({
            'signal': key, 'rate': rate, 'p': p_val,
            'total': data['total'], 'hit': data['hit'], 'days': data['days'],
        })

    sig_results.sort(key=lambda x: x['p'])
    for r in sig_results[:15]:
        star = '***' if r['p'] < 0.001 else '**' if r['p'] < 0.01 else '*' if r['p'] < 0.05 else ''
        print(f"  {r['signal']:<35} {r['rate']*100:5.1f}% p={r['p']:.4f}{star} "
              f"({r['hit']}/{r['total']}, {r['days']}天)")

    output = {
        'zone': zone, 'n_periods': n_periods, 'baseline': baseline,
        'valid_days': valid_days,
        'top_n': {str(k): round(np.mean(v)*100, 1) for k, v in top_n_results.items() if v},
        'significant_signals': [r for r in sig_results if r['p'] < 0.05],
    }
    out_path = PROJECT_ROOT / 'experiments' / 'ssq_backtest' / f'rolling_{zone}_{valid_days}.json'
    os.makedirs(out_path.parent, exist_ok=True)
    with open(out_path, 'w') as f:
        json.dump(output, f, indent=2, ensure_ascii=False, default=str)
    print(f"\nSaved: {out_path}")

    return sig_results


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--zone', default='both', choices=['red', 'blue', 'both'])
    parser.add_argument('--periods', type=int, default=30)
    args = parser.parse_args()

    if args.zone == 'both':
        for z in ['blue', 'red']:
            rolling_backtest(z, args.periods)
            print()
    else:
        rolling_backtest(args.zone, args.periods)
