#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
num_val_windows 完整回测 — 对最近N天重新训练w=1, 对比w=2(现有)

设计:
1. 取最近N天有actual+w=2预测的日期
2. 对每天用w=1重新训练 → 生成predictions
3. 用引擎对w=1和w=2两组predictions分别评分
4. 对比S★+/S★+sweet/top5等策略命中率

用法:
  python Tools/val_windows_backtest.py --days 30
  python Tools/val_windows_backtest.py --days 30 --skip-train --analyze-only
"""

import os
import sys
import shutil
import numpy as np
import pandas as pd
from pathlib import Path
from collections import defaultdict
from datetime import datetime, timedelta

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

os.environ['HF_HUB_OFFLINE'] = '1'

DATA_FILE = PROJECT_ROOT / "Data" / "kl8_data.csv"
PRED_BASE = PROJECT_ROOT / "Forecasted" / "kl8"
W1_BASE = PROJECT_ROOT / "Forecasted" / "kl8_w1_backtest"


def get_backtest_dates(n_days=30):
    """获取最近N天有w=2预测且有actual的日期"""
    from Tools.accuracy_first_engine import load_data, get_actual
    df, target_cols = load_data()

    # 找所有有predictions.csv且有actual的日期
    valid_dates = []
    pred_dirs = sorted(PRED_BASE.iterdir(), reverse=True)

    for d in pred_dirs:
        if not d.is_dir():
            continue
        date_str = d.name
        try:
            datetime.strptime(date_str, '%Y-%m-%d')
        except ValueError:
            continue

        pred_file = d / "predictions.csv"
        if not pred_file.exists():
            continue

        actual = get_actual(df, target_cols, date_str)
        if actual is None:
            continue

        valid_dates.append(date_str)
        if len(valid_dates) >= n_days:
            break

    return sorted(valid_dates)


def train_w1_for_date(target_date, time_limit=600):
    """对指定日期用w=1训练"""
    from autogluon.timeseries import TimeSeriesPredictor
    from kl8Forecasting.kl8_forecasting import (
        load_and_preprocess_data, prepare_timeseries_data,
        prepare_known_covariates_future, save_predictions
    )

    out_dir = str(W1_BASE / target_date)
    pred_file = Path(out_dir) / "predictions.csv"
    if pred_file.exists():
        print(f"  {target_date}: 已存在w=1 predictions, 跳过训练")
        return True

    os.makedirs(out_dir, exist_ok=True)

    # 加载截断到target_date前一天的数据
    df_full, target_cols = load_and_preprocess_data(str(DATA_FILE))
    target_dt = pd.Timestamp(target_date)
    df = df_full[df_full['date'] < target_dt].copy()

    if len(df) < 100:
        print(f"  {target_date}: 数据不足({len(df)}期), 跳过")
        return False

    ts_data = prepare_timeseries_data(df, target_cols)
    known_covariates_names = ['_day_of_week', '_day_gap', '_sum', '_odd_count',
                              '_zone_1', '_zone_2', '_zone_3', '_zone_4',
                              '_consec', '_tail_entropy', '_sum_diff']
    future_cov = prepare_known_covariates_future(df, target_cols, 1)
    forecast_date = df['date'].max() + timedelta(days=1)

    predictor = TimeSeriesPredictor(
        prediction_length=1,
        path=os.path.join(out_dir, 'ag_models'),
        target='target',
        eval_metric='WQL',
        quantile_levels=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
        known_covariates_names=known_covariates_names,
    )

    predictor.fit(
        train_data=ts_data,
        presets='high_quality',
        time_limit=time_limit,
        num_val_windows=1,  # ← KEY: w=1
        excluded_model_types=['AutoETS', 'DynamicOptimizedTheta'],
    )

    predictions = predictor.predict(ts_data, known_covariates=future_cov)
    save_predictions(predictions, predictor, forecast_date, out_dir,
                     target_cols, 'high_quality', ts_data, future_cov)

    # 清理ag_models
    ag_path = os.path.join(out_dir, 'ag_models')
    if os.path.exists(ag_path):
        shutil.rmtree(ag_path)

    return True


def load_pred_raw(pred_dir):
    """从指定目录加载predictions"""
    pred_file = Path(pred_dir) / "predictions.csv"
    if not pred_file.exists():
        return None

    preds = pd.read_csv(pred_file)
    result = {}
    for _, row in preds.iterrows():
        model = row['model']
        q = str(row['quantile'])
        positions = []
        for i in range(1, 21):
            v = row[f'number_{i}']
            if pd.notna(v):
                positions.append(int(round(max(1, min(80, v)))))
            else:
                positions.append(None)
        nums = set(v for v in positions if v is not None and 1 <= v <= 80)
        if model not in result:
            result[model] = {}
        result[model][q] = {'positions': positions, 'set': nums}
    return result


def run_backtest_comparison(dates):
    """对比w=1 vs w=2的回测结果"""
    from Tools.accuracy_first_engine import (
        load_data, get_actual, hybrid_scoring, select_accuracy_first,
        compute_exact_hit_p_value,
    )

    df, target_cols = load_data()

    results_w1 = defaultdict(list)
    results_w2 = defaultdict(list)
    eligible = 0

    for date_str in dates:
        actual = get_actual(df, target_cols, date_str)
        if actual is None:
            continue

        train_df = df[df['date'] < pd.Timestamp(date_str)]
        if len(train_df) < 100:
            continue

        # w=2 predictions (existing)
        pred_w2 = load_pred_raw(PRED_BASE / date_str)
        # w=1 predictions (newly trained)
        pred_w1 = load_pred_raw(W1_BASE / date_str)

        if pred_w2 is None or pred_w1 is None:
            continue

        eligible += 1

        for label, pred_raw, res_dict in [('w1', pred_w1, results_w1), ('w2', pred_w2, results_w2)]:
            sr = hybrid_scoring(pred_raw, train_df, target_cols, date_str)
            sel = select_accuracy_first(sr)

            # S★+
            sp = (set(n for n, _, _, _ in sel.get('S_star', []))
                  | set(n for n, _, _, _ in sel.get('S_star_supplement', [])))
            if sp:
                hits = len(actual & sp)
                res_dict['S*+'].append({
                    'date': date_str, 'pool': len(sp), 'hits': hits,
                    'prec': hits / len(sp)})

            # S★+sweet
            pred_stab = sr.get('pred_stability', {})
            sweet = set(n for n in sp if 20 <= pred_stab.get(n, 0) <= 29)
            if sweet:
                hits = len(actual & sweet)
                res_dict['S*+sweet'].append({
                    'date': date_str, 'pool': len(sweet), 'hits': hits,
                    'prec': hits / len(sweet)})

            # S★+HV
            vote_ann = sel.get('vote_annotations', {})
            hv = set(n for n in sp if vote_ann.get(n, {}).get('high_vote', False))
            if hv:
                hits = len(actual & hv)
                res_dict['S*+HV'].append({
                    'date': date_str, 'pool': len(hv), 'hits': hits,
                    'prec': hits / len(hv)})

            # Top-5
            top5 = set(n for n, _ in sel['all_sorted'][:5])
            hits5 = len(actual & top5)
            res_dict['top5'].append({
                'date': date_str, 'pool': 5, 'hits': hits5,
                'prec': hits5 / 5})

            # AVOID
            avoid = set(sel.get('avoid', []))
            if avoid:
                hits_a = len(actual & avoid)
                res_dict['AVOID'].append({
                    'date': date_str, 'pool': len(avoid), 'hits': hits_a,
                    'prec': hits_a / len(avoid)})

    # 打印结果
    print(f"\n{'='*80}")
    print(f"num_val_windows 回测对比 ({eligible}天)")
    print(f"{'='*80}")

    strategies = ['S*+', 'S*+sweet', 'S*+HV', 'top5', 'AVOID']

    print(f"\n{'Strategy':<12} {'w1 Prec':>8} {'w1 Days':>8} {'w1 Pool':>8} "
          f"{'w2 Prec':>8} {'w2 Days':>8} {'w2 Pool':>8} {'Delta':>8} {'Winner':>7}")
    print("-" * 85)

    for strat in strategies:
        d1 = results_w1.get(strat, [])
        d2 = results_w2.get(strat, [])

        if d1:
            p1 = sum(r['hits'] for r in d1) / sum(r['pool'] for r in d1)
            n1 = len(d1)
            pool1 = np.mean([r['pool'] for r in d1])
        else:
            p1, n1, pool1 = 0, 0, 0

        if d2:
            p2 = sum(r['hits'] for r in d2) / sum(r['pool'] for r in d2)
            n2 = len(d2)
            pool2 = np.mean([r['pool'] for r in d2])
        else:
            p2, n2, pool2 = 0, 0, 0

        delta = p1 - p2
        winner = "w=1" if delta > 0.005 else "w=2" if delta < -0.005 else "同"

        print(f"  {strat:<12} {p1:>8.1%} {n1:>8} {pool1:>8.1f} "
              f"{p2:>8.1%} {n2:>8} {pool2:>8.1f} {delta:>+8.1%} {winner:>7}")

    # p值比较
    print(f"\n--- p值对比 ---")
    for strat in ['S*+', 'S*+sweet', 'top5']:
        d1 = results_w1.get(strat, [])
        d2 = results_w2.get(strat, [])
        if d1:
            p1 = compute_exact_hit_p_value(d1)
        else:
            p1 = 1.0
        if d2:
            p2 = compute_exact_hit_p_value(d2)
        else:
            p2 = 1.0
        print(f"  {strat}: w1 p={p1:.6f}, w2 p={p2:.6f}")

    # 逐日对比
    print(f"\n--- 逐日S★+对比 (前20天) ---")
    print(f"{'Date':<12} {'w1 Pool':>8} {'w1 Hit':>7} {'w1 Prec':>8}  "
          f"{'w2 Pool':>8} {'w2 Hit':>7} {'w2 Prec':>8} {'Better':>7}")
    print("-" * 80)

    # Build per-date lookup
    w1_by_date = {r['date']: r for r in results_w1.get('S*+', [])}
    w2_by_date = {r['date']: r for r in results_w2.get('S*+', [])}

    n_w1_better = 0
    n_w2_better = 0
    n_same = 0

    for date_str in dates[:20]:
        r1 = w1_by_date.get(date_str)
        r2 = w2_by_date.get(date_str)

        p1s = f"{r1['pool']}" if r1 else "0"
        h1s = f"{r1['hits']}" if r1 else "-"
        pr1 = f"{r1['prec']:.0%}" if r1 else "-"

        p2s = f"{r2['pool']}" if r2 else "0"
        h2s = f"{r2['hits']}" if r2 else "-"
        pr2 = f"{r2['prec']:.0%}" if r2 else "-"

        pr1v = r1['prec'] if r1 else 0
        pr2v = r2['prec'] if r2 else 0
        if pr1v > pr2v + 0.01:
            better = "w=1"
            n_w1_better += 1
        elif pr2v > pr1v + 0.01:
            better = "w=2"
            n_w2_better += 1
        else:
            better = "同"
            n_same += 1

        print(f"  {date_str:<12} {p1s:>8} {h1s:>7} {pr1:>8}  "
              f"{p2s:>8} {h2s:>7} {pr2:>8} {better:>7}")

    # Pool size comparison
    print(f"\n--- 池大小分布 ---")
    for label, res in [('w=1', results_w1), ('w=2', results_w2)]:
        sp_data = res.get('S*+', [])
        pools = [r['pool'] for r in sp_data]
        no_pool = eligible - len(sp_data)
        print(f"  {label}: Pool=0:{no_pool}天, Pool=1:{pools.count(1) if pools else 0}天, "
              f"Pool≥2:{sum(1 for p in pools if p >= 2)}天, "
              f"avg={np.mean(pools):.1f}" if pools else f"  {label}: 无数据")

    # 结论
    print(f"\n{'='*80}")
    print("结论")
    print(f"{'='*80}")

    sp1 = results_w1.get('S*+', [])
    sp2 = results_w2.get('S*+', [])
    if sp1 and sp2:
        p1_final = sum(r['hits'] for r in sp1) / sum(r['pool'] for r in sp1)
        p2_final = sum(r['hits'] for r in sp2) / sum(r['pool'] for r in sp2)
        delta = p1_final - p2_final

        if delta > 0.02:
            print(f"  ✅ w=1优于w=2: S★+ {p1_final:.1%} vs {p2_final:.1%} (+{delta:.1%})")
            print(f"  建议: 将num_val_windows改为1")
        elif delta < -0.02:
            print(f"  ❌ w=2优于w=1: S★+ {p2_final:.1%} vs {p1_final:.1%}")
            print(f"  建议: 保持当前num_val_windows=2")
        else:
            print(f"  ➡️ 无显著差异: w1={p1_final:.1%} vs w2={p2_final:.1%} (差{delta:+.1%})")
            print(f"  建议: 保持当前num_val_windows=2(稳健选择)")
    else:
        print("  数据不足, 无法得出结论")


def main():
    import argparse
    parser = argparse.ArgumentParser(description='val_windows完整回测')
    parser.add_argument('--days', type=int, default=30)
    parser.add_argument('--time-limit', type=int, default=600)
    parser.add_argument('--skip-train', action='store_true')
    parser.add_argument('--analyze-only', action='store_true')
    args = parser.parse_args()

    dates = get_backtest_dates(args.days)
    print(f"回测日期: {len(dates)}天 ({dates[0]} ~ {dates[-1]})")

    if not args.skip_train and not args.analyze_only:
        print(f"\n开始w=1训练 ({len(dates)}天 × ~10min = ~{len(dates)*10//60}h{len(dates)*10%60}min)")
        os.makedirs(str(W1_BASE), exist_ok=True)

        for i, date_str in enumerate(dates):
            print(f"\n[{i+1}/{len(dates)}] {date_str}")
            train_w1_for_date(date_str, time_limit=args.time_limit)

    # 分析
    run_backtest_comparison(dates)


if __name__ == '__main__':
    main()
