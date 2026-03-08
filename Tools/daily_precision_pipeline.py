#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
KL8 每日精准 Pipeline — 整合模型预测 + 统计分析

流程:
1. 模型预测信号 (precision_selector v2: 跨模型/跨分位交集)
2. 历史统计信号 (stats_analyzer: 和值/分区/尾号/奇偶/质合/升平降/AC值)
3. 信号融合 → 号码评分排名
4. 生成报告
"""

import os
import sys
import json
import pandas as pd
import numpy as np
from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime, timedelta

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from kl8Forecasting.backtest_window import (
    DEFAULT_BACKTEST_PERIODS,
    describe_backtest_window,
    resolve_backtest_dates,
)

sys.path.insert(0, str(PROJECT_ROOT / "Tools"))

from precision_selector import (
    load_data, load_predictions, get_actual,
    precision_score_v2, compute_cross_model_signals,
    compute_cross_quantile_signals, compute_stat_signals,
    backtest_v2, CALIBRATED_SIGNALS
)
from stats_analyzer import (
    compute_all_features, predict_ranges, score_number_by_stats,
    calc_sum, calc_odd_even, calc_prime_composite, calc_zones_4,
    calc_consecutive, calc_ac_value, PRIMES
)

PRED_DIR = PROJECT_ROOT / "Forecasted" / "kl8"
BACKTEST_WINDOW_PERIODS = DEFAULT_BACKTEST_PERIODS


def integrated_score(pred_dict, df, target_cols, target_date):
    """
    综合评分 = 模型信号(60%) + 统计信号(40%)
    """
    # 模型信号
    model_scores, model_details, all_signals = precision_score_v2(
        pred_dict, df, target_cols, target_date
    )

    # 统计信号
    train_df = df[df['date'] < target_date].copy()
    feat_df = compute_all_features(train_df, target_cols)
    predictions = predict_ranges(feat_df, lookback=30)

    stat_scores = {}
    stat_details_map = {}
    for n in range(1, 81):
        s, d = score_number_by_stats(n, predictions, feat_df)
        stat_scores[n] = s
        stat_details_map[n] = d

    # 归一化
    model_vals = list(model_scores.values())
    stat_vals = list(stat_scores.values())

    if max(model_vals) != min(model_vals):
        model_norm = {n: (model_scores.get(n, 0) - min(model_vals)) / (max(model_vals) - min(model_vals))
                      for n in range(1, 81)}
    else:
        model_norm = {n: 0.5 for n in range(1, 81)}

    if max(stat_vals) != min(stat_vals):
        stat_norm = {n: (stat_scores.get(n, 0) - min(stat_vals)) / (max(stat_vals) - min(stat_vals))
                     for n in range(1, 81)}
    else:
        stat_norm = {n: 0.5 for n in range(1, 81)}

    # 融合: 模型60% + 统计40%
    final_scores = {}
    final_details = {}
    for n in range(1, 81):
        final_scores[n] = model_norm[n] * 60 + stat_norm[n] * 40
        m_dets = model_details.get(n, [])
        s_dets = stat_details_map.get(n, [])
        final_details[n] = m_dets + ['|'] + s_dets if s_dets else m_dets

    return final_scores, final_details, model_scores, stat_scores, predictions, feat_df


def backtest_integrated(df, target_cols, start_date=None, periods=BACKTEST_WINDOW_PERIODS):
    """回验整合策略"""
    test_dates = resolve_backtest_dates(df[['date']], start_date=start_date, periods=periods)
    tier_results = defaultdict(list)

    for date_str in test_dates:
        actual = get_actual(df, target_cols, date_str)
        if actual is None:
            continue
        pred_dict = load_predictions(date_str)
        if pred_dict is None:
            continue
        train_df = df[df['date'] < pd.Timestamp(date_str)]
        if len(train_df) < 100:
            continue

        scores, _, _, _, _, _ = integrated_score(pred_dict, train_df, target_cols, date_str)
        sorted_nums = sorted(scores.items(), key=lambda x: -x[1])

        for tier_size in [5, 8, 10, 12, 15, 20]:
            tier_nums = set(n for n, _ in sorted_nums[:tier_size])
            hits = len(actual & tier_nums)
            tier_results[tier_size].append({
                'date': date_str,
                'hits': hits,
                'precision': hits / tier_size,
                'numbers': sorted(tier_nums),
                'hit_numbers': sorted(actual & tier_nums)
            })

    return tier_results


def generate_report(target_date=None):
    if target_date is None:
        latest = load_data()[0]['date'].max()
        target_date = (latest + timedelta(days=1)).strftime('%Y-%m-%d')

    df, target_cols = load_data()
    train_df = df[df['date'] < target_date]

    pred_dict = load_predictions(target_date)
    if pred_dict is None:
        print(f"ERROR: No predictions for {target_date}. Run model training first.")
        return

    print(f"{'='*72}")
    print(f"  KL8 精准日报 — {target_date}")
    print(f"  Engine: Integrated Precision v2 (Model 60% + Stats 40%)")
    print(f"{'='*72}")
    print(f"  Data: {len(train_df)} periods | Models: {len(pred_dict)}")
    print()

    # 综合评分
    final_scores, final_details, model_scores, stat_scores, predictions, feat_df = \
        integrated_score(pred_dict, train_df, target_cols, target_date)

    sorted_nums = sorted(final_scores.items(), key=lambda x: -x[1])

    # ============================================================
    # Section 1: 今日统计画像
    # ============================================================
    print("=" * 72)
    print("  Section 1: 下期统计特征预测")
    print("=" * 72)

    feature_table = [
        ('和值', 'sum'), ('跨距', 'span'), ('奇数', 'odd'),
        ('质数', 'prime'), ('AC值', 'ac'), ('连号数', 'consec_count'),
        ('跟随数', 'follow'),
    ]
    for label, key in feature_table:
        if key in predictions:
            p = predictions[key]
            trend = p['trend_3']
            arrow = '↑' if trend > 1 else '↓' if trend < -1 else '→'
            print(f"  {label:6s}: 预测 {p['p25']:.0f}~{p['p75']:.0f} (均={p['mean']:.0f}) "
                  f"上期={p['last']:.0f} 趋势={arrow}{abs(trend):.1f}")

    print()

    # 分区
    print("  分区预测 (Zone 1-4):")
    for z in range(1, 5):
        key = f'zone4_{z}'
        if key in predictions:
            p = predictions[key]
            lo, hi = (z-1)*20+1, z*20
            deficit = p['mean'] - p['last']
            tag = 'DEFICIT' if deficit > 0.8 else 'EXCESS' if deficit < -0.8 else 'NORMAL'
            print(f"    Z{z}({lo:2d}-{hi:2d}): 均={p['mean']:.1f} 上期={p['last']:.0f} "
                  f"{'>>>' if tag=='DEFICIT' else '<<<' if tag=='EXCESS' else '   '} {tag}")

    print()

    # ============================================================
    # Section 2: 高精度模型信号
    # ============================================================
    print("=" * 72)
    print("  Section 2: 模型交叉信号 (校准命中率)")
    print("=" * 72)

    cm_signals = compute_cross_model_signals(pred_dict)

    # 最强正信号
    top_sigs = [
        ('CM_q0.8_ge7', 34.7), ('CM_q0.8_ge6', 32.4),
        ('CM_qmean_ge7', 32.7), ('CM_q0.5_ge7', 31.7),
        ('CM_q0.8_ge5', 27.8), ('CM_q0.3_ge5', 26.6),
    ]
    for sig, cal in top_sigs:
        nums = cm_signals.get(sig, set())
        if nums:
            print(f"  {sig:20s} [cal={cal:.1f}%] => {sorted(nums)}")

    # 最强负信号
    neg_sigs = [('CM_q0.7_ge7', 17.8), ('CM_q0.1_ge7', 20.9)]
    for sig, cal in neg_sigs:
        nums = cm_signals.get(sig, set())
        if nums:
            print(f"  {sig:20s} [cal={cal:.1f}%] => AVOID {sorted(nums)}")

    print()

    # ============================================================
    # Section 3: 精准选号结果
    # ============================================================
    print("=" * 72)
    print("  Section 3: 精准选号 — 号码排名")
    print("=" * 72)

    tiers = [
        ('Tier-1 (5号, 最高确信)', 0, 5),
        ('Tier-2 (6-10号, 高确信)', 5, 10),
        ('Tier-3 (11-15号, 中确信)', 10, 15),
        ('Tier-4 (16-20号)', 15, 20),
    ]

    for label, start, end in tiers:
        print(f"\n  --- {label} ---")
        for n, s in sorted_nums[start:end]:
            m_score = model_scores.get(n, 0)
            s_score = stat_scores.get(n, 0)
            dets = final_details.get(n, [])
            sig_str = ' '.join(str(d) for d in dets[:6] if d != '|')
            print(f"    #{n:2d}  final={s:.1f}  model={m_score:.0f}  stats={s_score:+.1f}  [{sig_str}]")

    # Summary
    tier1 = sorted([n for n, _ in sorted_nums[:5]])
    tier2 = sorted([n for n, _ in sorted_nums[:10]])
    tier3 = sorted([n for n, _ in sorted_nums[:15]])
    full20 = sorted([n for n, _ in sorted_nums[:20]])
    avoid = sorted([n for n, _ in sorted_nums[-10:]])

    print(f"\n{'='*72}")
    print(f"  FINAL SELECTION")
    print(f"{'='*72}")
    print(f"  Tier-1 (5号):  {tier1}")
    print(f"  Tier-2 (10号): {tier2}")
    print(f"  Tier-3 (15号): {tier3}")
    print(f"  Full (20号):   {full20}")
    print(f"  AVOID (底10):  {avoid}")

    # 特征描述
    print()
    pred_sum = sum(full20)
    pred_odd = sum(1 for n in full20 if n % 2 == 1)
    pred_prime = sum(1 for n in full20 if n in PRIMES)
    pred_zones = [0]*4
    for n in full20:
        pred_zones[(n-1)//20] += 1
    pred_consec, _ = calc_consecutive(full20)
    pred_ac = calc_ac_value(full20)

    print(f"  选号特征: sum={pred_sum} odd:even={pred_odd}:{20-pred_odd} "
          f"prime:comp={pred_prime}:{20-pred_prime}")
    print(f"            zones=[{pred_zones[0]},{pred_zones[1]},{pred_zones[2]},{pred_zones[3]}] "
          f"AC={pred_ac} consec={pred_consec}")

    # ============================================================
    # Section 4: 回验
    # ============================================================
    print(f"\n{'='*72}")
    print(f"  Section 4: 历史回验")
    print(f"{'='*72}")

    window = describe_backtest_window(df[['date']], periods=BACKTEST_WINDOW_PERIODS)
    print(f"  窗口: 最近{window['periods']}期 ({window['start_date']} ~ {window['end_date']})")
    tier_results = backtest_integrated(df, target_cols, periods=BACKTEST_WINDOW_PERIODS)

    from scipy import stats as sp_stats
    print(f"  {'Tier':>6} {'Pool':>5} {'AvgHits':>8} {'Expect':>7} {'Precision':>10} {'Lift':>7} {'p-val':>8}")
    print(f"  {'-'*60}")
    for pool_size in [5, 8, 10, 12, 15, 20]:
        if pool_size not in tier_results:
            continue
        results = tier_results[pool_size]
        hits = [r['hits'] for r in results]
        expected = 20 * pool_size / 80
        avg_hits = np.mean(hits)
        avg_prec = np.mean([r['precision'] for r in results])
        lift = (avg_hits - expected) / expected * 100
        t, p = sp_stats.ttest_1samp(hits, expected)
        tier_name = {5: 'T1', 8: 'T1+', 10: 'T2', 12: 'T2+', 15: 'T3', 20: 'Full'}
        sig = '**' if p < 0.01 else '*' if p < 0.05 else ''
        print(f"  {tier_name.get(pool_size,''):>6} {pool_size:>5} {avg_hits:>8.2f} "
              f"{expected:>7.2f} {avg_prec:>10.1%} {lift:>+6.1f}% {p:>7.4f}{sig}")

    # ============================================================
    # Section 5: 03-05 验证
    # ============================================================
    actual_latest = get_actual(df, target_cols, train_df.iloc[-1]['date'].strftime('%Y-%m-%d'))
    if actual_latest:
        print(f"\n{'='*72}")
        print(f"  Section 5: 上期验证 ({train_df.iloc[-1]['date'].strftime('%Y-%m-%d')})")
        print(f"{'='*72}")
        print(f"  实际开奖: {sorted(actual_latest)}")
        for pool_size in [5, 10, 15, 20]:
            sel = set(n for n, _ in sorted_nums[:pool_size])
            hits = actual_latest & sel
            # 这是用今天的模型做的，不是真正的回验。标注。
            # 真正回验在 Section 4
        print(f"  (注: 上期精度请参考 Section 4 回验)")

    # Save
    output = {
        'date': target_date,
        'engine': 'integrated_precision_v2',
        'tier1': tier1,
        'tier2': tier2,
        'tier3': tier3,
        'full20': full20,
        'avoid': avoid,
        'predictions': {
            'sum_range': f"{predictions.get('sum',{}).get('p25',0):.0f}~{predictions.get('sum',{}).get('p75',0):.0f}",
            'odd': predictions.get('odd', {}).get('mean', 10),
            'prime': predictions.get('prime', {}).get('mean', 5.5),
        }
    }
    out_path = PRED_DIR / target_date / "integrated_daily_report.json"
    os.makedirs(PRED_DIR / target_date, exist_ok=True)
    with open(out_path, 'w') as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    print(f"\n  Saved: {out_path}")
    print(f"{'='*72}")

    return output


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--date', type=str, default=None)
    args = parser.parse_args()
    target_date = args.date
    if target_date is None:
        df, _ = load_data()
        latest = df['date'].max()
        target_date = (latest + timedelta(days=1)).strftime('%Y-%m-%d')
    generate_report(target_date)
