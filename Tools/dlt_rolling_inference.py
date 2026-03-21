#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
DLT 滚动推理回测: 用已训练模型对历史窗口逐期推理，评估信号精度。
不重新训练，仅用最新模型做推理 → 快速评估信号有效性。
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

from dltForecasting.dlt_forecasting import (
    load_and_preprocess_data,
    prepare_timeseries_data,
    prepare_known_covariates_future,
)


def rolling_backtest(zone='front', n_periods=30):
    """用已训练模型对最近N期做滚动推理"""
    data_path = PROJECT_ROOT / 'Data' / 'dlt_data.csv'
    model_path = PROJECT_ROOT / 'Forecasted' / 'dlt' / '2026-03-21' / f'ag_models_{zone}'

    if not model_path.exists():
        print(f"ERROR: Model not found at {model_path}")
        return

    df, front_cols, back_cols = load_and_preprocess_data(str(data_path))

    if zone == 'front':
        target_cols = front_cols
        num_range = (1, 35)
        n_draw = 5
        known_cov = ['_day_of_week', '_day_gap']
        all_covs = known_cov + ['_front_sum', '_front_odd_count', '_front_zone_1', '_front_zone_2',
                                '_front_consec', '_front_tail_entropy', '_front_sum_diff']
    else:
        target_cols = back_cols
        num_range = (1, 12)
        n_draw = 2
        known_cov = ['_day_of_week', '_day_gap']
        all_covs = known_cov + ['_back_sum', '_back_odd_count', '_back_diff']

    lo, hi = num_range
    baseline = n_draw / (hi - lo + 1)

    print(f"加载{zone}模型...")
    predictor = TimeSeriesPredictor.load(str(model_path))

    print(f"滚动推理回测: 最近{n_periods}期, {zone}区")
    print(f"基线: {n_draw}/{hi-lo+1} = {baseline*100:.1f}%")
    print()

    # 信号收集
    signal_hits = defaultdict(lambda: {'total': 0, 'hit': 0, 'days': 0})
    top_n_results = {3: [], 5: [], 7: []}
    position_results = defaultdict(list)  # pos → [(predicted, actual_hit)]

    total_periods = len(df)
    start_idx = total_periods - n_periods - 1

    for test_idx in range(start_idx, total_periods - 1):
        train_slice = df.iloc[:test_idx + 1]
        actual_row = df.iloc[test_idx + 1]
        actual_nums = set(int(actual_row[c]) for c in target_cols)
        test_date = actual_row['date']

        # 准备时间序列
        ts_data = prepare_timeseries_data(train_slice, target_cols, all_covs)
        future_cov = prepare_known_covariates_future(train_slice, target_cols, known_cov)

        try:
            # 获取所有模型预测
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

            # 计算CM信号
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

            # 计算CQ信号
            for model in pred_raw:
                num_counter = Counter()
                for q, data in pred_raw[model].items():
                    for n in data['set']:
                        num_counter[n] += 1
                for threshold in range(4, 10):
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
            for top_n in [3, 5, 7]:
                top_nums = set(n for n, _ in sorted_scores[:top_n])
                hits = top_nums & actual_nums
                top_n_results[top_n].append(len(hits) / len(top_nums))

            # 位置级精度 (DLT专属)
            for pos, tc in enumerate(target_cols):
                actual_val = int(actual_row[tc])
                pos_preds = []
                for model in pred_raw:
                    for q, data in pred_raw[model].items():
                        if pos < len(data['positions']):
                            pos_preds.append(data['positions'][pos])
                if pos_preds:
                    median_pred = int(round(np.median(pos_preds)))
                    mode_pred = Counter(pos_preds).most_common(1)[0][0]
                    position_results[pos].append({
                        'actual': actual_val,
                        'median': median_pred,
                        'mode': mode_pred,
                        'median_hit': median_pred == actual_val,
                        'median_close': abs(median_pred - actual_val) <= 2,
                    })

        except Exception as e:
            print(f"  期{test_idx}推理失败: {e}")
            continue

    # 输出结果
    print(f"\n{'='*80}")
    print(f"  {zone.upper()} 滚动推理回测结果 ({n_periods}期)")
    print(f"{'='*80}")

    # Top-N
    print(f"\nTop-N 命中率:")
    for top_n in [3, 5, 7]:
        rates = top_n_results[top_n]
        if rates:
            mean_rate = np.mean(rates)
            p_val = sp_stats.binomtest(int(mean_rate * len(rates) * top_n),
                                        len(rates) * top_n, baseline, 'greater').pvalue
            print(f"  Top-{top_n}: {mean_rate*100:.1f}% (基线{baseline*100:.1f}%, p={p_val:.4f})")

    # 位置级精度
    print(f"\n位置级精度 (DLT专属):")
    for pos in sorted(position_results.keys()):
        results = position_results[pos]
        exact_hits = sum(1 for r in results if r['median_hit'])
        close_hits = sum(1 for r in results if r['median_close'])
        n = len(results)
        col_name = target_cols[pos]
        print(f"  {col_name}: 精确命中={exact_hits}/{n}({exact_hits/n*100:.1f}%), "
              f"±2命中={close_hits}/{n}({close_hits/n*100:.1f}%)")

    # CM/CQ信号
    print(f"\n显著信号 (p<0.05):")
    sig_results = []
    for key, data in signal_hits.items():
        if data['total'] < 10 or data['days'] < 5:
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

    # 保存
    output = {
        'zone': zone, 'n_periods': n_periods, 'baseline': baseline,
        'top_n': {str(k): round(np.mean(v)*100, 1) for k, v in top_n_results.items() if v},
        'significant_signals': [r for r in sig_results if r['p'] < 0.05],
    }
    out_path = PROJECT_ROOT / 'experiments' / 'dlt_backtest' / f'rolling_{zone}_{n_periods}.json'
    os.makedirs(out_path.parent, exist_ok=True)
    with open(out_path, 'w') as f:
        json.dump(output, f, indent=2, ensure_ascii=False, default=str)
    print(f"\nSaved: {out_path}")


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--zone', default='both', choices=['front', 'back', 'both'])
    parser.add_argument('--periods', type=int, default=30)
    args = parser.parse_args()

    if args.zone == 'both':
        for z in ['back', 'front']:
            rolling_backtest(z, args.periods)
            print()
    else:
        rolling_backtest(args.zone, args.periods)
