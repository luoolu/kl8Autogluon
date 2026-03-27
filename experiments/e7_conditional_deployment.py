#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
条件部署优化 — 识别"今天适合出手"vs"今天应该放弃"

研究问题:
  1. S级Pool大小与命中率的精确关系
  2. 校准信号触发数量 vs 命中率
  3. 高精度天的特征画像 (哪些条件组合最优)
  4. 最优条件部署策略: 精度×覆盖率的Pareto前沿
  5. 3-fold验证所有条件策略
"""

import sys
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from Tools.accuracy_first_engine import (
    load_data, load_predictions_raw, get_actual,
    hybrid_scoring, select_accuracy_first,
    compute_cross_model_signals, compute_cross_quantile_signals,
    compute_exact_hit_p_value,
    CALIBRATED_SIGNALS, PRED_DIR, BACKTEST_BASELINE_HIT_RATE as BASELINE,
)
from kl8Forecasting.backtest_window import resolve_backtest_dates


def collect_daily_features(df, target_cols, dates):
    """收集每天的部署决策特征。"""
    daily = []
    for date_str in dates:
        actual = get_actual(df, target_cols, date_str)
        if actual is None:
            continue
        pred_raw = load_predictions_raw(date_str)
        if pred_raw is None:
            continue
        train_df = df[df['date'] < pd.Timestamp(date_str)]
        if len(train_df) < 100:
            continue

        sr = hybrid_scoring(pred_raw, train_df, target_cols, date_str)
        sel = select_accuracy_first(sr)
        sorted_final = sel['all_sorted']
        cal = sr['calibrated']

        # S级号码
        s_nums = set(n for n, _, _, _ in sel['S'])
        s_star_nums = set(n for n, _, _, _ in sel.get('S_star', []))
        s_star_supp = set(n for n, _, _, _ in sel.get('S_star_supplement', []))
        s_star_plus = s_star_nums | s_star_supp

        # Top-K命中
        top5 = set(n for n, _ in sorted_final[:5])
        top10 = set(n for n, _ in sorted_final[:10])
        top5_hits = len(actual & top5)
        top10_hits = len(actual & top10)

        # 校准信号触发数量
        cm_signals, _ = compute_cross_model_signals(pred_raw)
        cq_signals = compute_cross_quantile_signals(pred_raw)
        all_signals = {}
        all_signals.update(cm_signals)
        all_signals.update(cq_signals)

        active_signals = 0
        for sig_key in CALIBRATED_SIGNALS:
            from Tools.accuracy_first_engine import find_signal_match
            matched = find_signal_match(sig_key, all_signals)
            if matched and all_signals[matched]:
                active_signals += 1

        # 最高校准分
        max_cal = max(cal.values()) if cal else 0
        # 校准分>0的号码数
        cal_positive = sum(1 for v in cal.values() if v > 0)

        # 星期
        from datetime import datetime
        dow = datetime.strptime(date_str, '%Y-%m-%d').weekday()

        daily.append({
            'date': date_str,
            'actual': actual,
            's_pool': len(s_nums),
            's_star_pool': len(s_star_plus),
            'top5_hits': top5_hits,
            'top10_hits': top10_hits,
            'top5_prec': top5_hits / 5,
            'active_signals': active_signals,
            'max_cal': max_cal,
            'cal_positive': cal_positive,
            'dow': dow,
            'is_weekend': dow >= 5,
        })

    return daily


def study_pool_size_precision(daily):
    """S级Pool大小与Top-5/10命中率的精确关系。"""
    print("\n" + "=" * 70)
    print("研究1: S级Pool大小 vs 命中率")
    print("=" * 70)

    pool_buckets = defaultdict(lambda: {'top5_hits': 0, 'top5_total': 0,
                                        'top10_hits': 0, 'top10_total': 0, 'days': 0})
    for d in daily:
        pool = d['s_pool']
        if pool == 0:
            bucket = '0(无S)'
        elif pool == 1:
            bucket = '1'
        elif pool <= 3:
            bucket = '2-3'
        elif pool <= 5:
            bucket = '4-5'
        else:
            bucket = '6+'

        pool_buckets[bucket]['top5_hits'] += d['top5_hits']
        pool_buckets[bucket]['top5_total'] += 5
        pool_buckets[bucket]['top10_hits'] += d['top10_hits']
        pool_buckets[bucket]['top10_total'] += 10
        pool_buckets[bucket]['days'] += 1

    print(f"\n  {'Pool':>8} {'Days':>5} {'Top5':>8} {'Top10':>8}")
    print("  " + "-" * 35)
    for bucket in ['0(无S)', '1', '2-3', '4-5', '6+']:
        b = pool_buckets[bucket]
        if b['days'] == 0:
            continue
        t5 = b['top5_hits'] / b['top5_total'] if b['top5_total'] else 0
        t10 = b['top10_hits'] / b['top10_total'] if b['top10_total'] else 0
        print(f"  {bucket:>8} {b['days']:>5} {t5:>7.1%} {t10:>7.1%}")


def study_signal_count_precision(daily):
    """活跃校准信号数量 vs 命中率。"""
    print("\n" + "=" * 70)
    print("研究2: 活跃校准信号数量 vs 命中率")
    print("=" * 70)

    sig_buckets = defaultdict(lambda: {'top5_hits': 0, 'top5_total': 0, 'days': 0})
    for d in daily:
        n_sig = d['active_signals']
        sig_buckets[n_sig]['top5_hits'] += d['top5_hits']
        sig_buckets[n_sig]['top5_total'] += 5
        sig_buckets[n_sig]['days'] += 1

    print(f"\n  {'#Signals':>8} {'Days':>5} {'Top5':>8} {'vs Base':>9}")
    print("  " + "-" * 35)
    for n in sorted(sig_buckets.keys()):
        b = sig_buckets[n]
        t5 = b['top5_hits'] / b['top5_total'] if b['top5_total'] else 0
        print(f"  {n:>8} {b['days']:>5} {t5:>7.1%} {t5 - BASELINE:>+8.1%}")


def study_max_cal_precision(daily):
    """最高校准分 vs 命中率。"""
    print("\n" + "=" * 70)
    print("研究3: 最高校准分 vs 命中率")
    print("=" * 70)

    buckets = defaultdict(lambda: {'top5_hits': 0, 'top5_total': 0, 'days': 0})
    for d in daily:
        mc = d['max_cal']
        if mc >= 10:
            bucket = '≥10(有CM_q0.6_ge8)'
        elif mc >= 3:
            bucket = '3-9(有CQ_RT)'
        elif mc > 0:
            bucket = '0.5-2.9(仅OVERDUE)'
        else:
            bucket = '0(无信号)'

        buckets[bucket]['top5_hits'] += d['top5_hits']
        buckets[bucket]['top5_total'] += 5
        buckets[bucket]['days'] += 1

    print(f"\n  {'MaxCal':>25} {'Days':>5} {'Top5':>8} {'vs Base':>9}")
    print("  " + "-" * 50)
    for bucket in ['≥10(有CM_q0.6_ge8)', '3-9(有CQ_RT)', '0.5-2.9(仅OVERDUE)', '0(无信号)']:
        b = buckets[bucket]
        if b['days'] == 0:
            continue
        t5 = b['top5_hits'] / b['top5_total'] if b['top5_total'] else 0
        print(f"  {bucket:>25} {b['days']:>5} {t5:>7.1%} {t5 - BASELINE:>+8.1%}")


def study_weekend_effect(daily):
    """周末效应。"""
    print("\n" + "=" * 70)
    print("研究4: 周末 vs 工作日")
    print("=" * 70)

    for label, cond in [('工作日', lambda d: not d['is_weekend']),
                        ('周末', lambda d: d['is_weekend'])]:
        filtered = [d for d in daily if cond(d)]
        if not filtered:
            continue
        t5_hits = sum(d['top5_hits'] for d in filtered)
        t5_total = len(filtered) * 5
        t5 = t5_hits / t5_total
        print(f"  {label}: Top5={t5:.1%} ({len(filtered)}天) vs基线 {t5 - BASELINE:+.1%}")


def study_pareto_conditions(daily):
    """条件部署Pareto前沿: 精度×覆盖率。"""
    print("\n" + "=" * 70)
    print("研究5: 条件部署 Pareto前沿")
    print("=" * 70)
    print("  策略: 只在满足条件的天部署, 其余天放弃")

    conditions = [
        ('无条件(全部)', lambda d: True),
        ('有S级号码', lambda d: d['s_pool'] > 0),
        ('S Pool≥2', lambda d: d['s_pool'] >= 2),
        ('S Pool≥3', lambda d: d['s_pool'] >= 3),
        ('MaxCal≥10', lambda d: d['max_cal'] >= 10),
        ('MaxCal≥3', lambda d: d['max_cal'] >= 3),
        ('信号≥2', lambda d: d['active_signals'] >= 2),
        ('信号≥3', lambda d: d['active_signals'] >= 3),
        ('工作日+S', lambda d: not d['is_weekend'] and d['s_pool'] > 0),
        ('工作日+MaxCal≥10', lambda d: not d['is_weekend'] and d['max_cal'] >= 10),
        ('MaxCal≥10+信号≥2', lambda d: d['max_cal'] >= 10 and d['active_signals'] >= 2),
        ('Cal正号≥3+工作日', lambda d: d['cal_positive'] >= 3 and not d['is_weekend']),
    ]

    n_total = len(daily)
    print(f"\n  {'条件':<25} {'天数':>5} {'覆盖':>7} {'Top5':>7} {'Lift':>7} {'价值':>8}")
    print("  " + "-" * 65)

    for name, cond in conditions:
        filtered = [d for d in daily if cond(d)]
        if not filtered:
            continue
        n = len(filtered)
        coverage = n / n_total
        t5_hits = sum(d['top5_hits'] for d in filtered)
        t5_total = n * 5
        t5 = t5_hits / t5_total
        lift = t5 - BASELINE
        # 价值 = lift × coverage (平衡精度和覆盖率)
        value = lift * coverage * 100
        print(f"  {name:<25} {n:>5} {coverage:>6.0%} {t5:>6.1%} {lift:>+6.1%} {value:>7.1f}")


def study_3fold_conditions(daily):
    """3-fold验证Top条件策略。"""
    print("\n" + "=" * 70)
    print("研究6: 3-fold交叉验证关键条件策略")
    print("=" * 70)

    n = len(daily)
    np.random.seed(42)
    indices = np.arange(n)
    np.random.shuffle(indices)
    folds = np.array_split(indices, 3)

    conditions = [
        ('无条件', lambda d: True),
        ('MaxCal≥10', lambda d: d['max_cal'] >= 10),
        ('MaxCal≥3', lambda d: d['max_cal'] >= 3),
        ('有S级', lambda d: d['s_pool'] > 0),
        ('信号≥2', lambda d: d['active_signals'] >= 2),
    ]

    print(f"\n  {'条件':<15} {'F1 prec':>8} {'F1 cov':>7} {'F2 prec':>8} {'F2 cov':>7} {'F3 prec':>8} {'F3 cov':>7} {'Mean':>7} {'Std':>6}")
    print("  " + "-" * 85)

    for name, cond in conditions:
        fold_precs = []
        fold_covs = []
        for fold in folds:
            test_days = [daily[i] for i in fold]
            filtered = [d for d in test_days if cond(d)]
            if not filtered:
                fold_precs.append(0)
                fold_covs.append(0)
                continue
            t5_hits = sum(d['top5_hits'] for d in filtered)
            t5_total = len(filtered) * 5
            fold_precs.append(t5_hits / t5_total)
            fold_covs.append(len(filtered) / len(test_days))

        mean_p = np.mean(fold_precs)
        std_p = np.std(fold_precs)
        print(f"  {name:<15} {fold_precs[0]:>7.1%} {fold_covs[0]:>6.0%} "
              f"{fold_precs[1]:>7.1%} {fold_covs[1]:>6.0%} "
              f"{fold_precs[2]:>7.1%} {fold_covs[2]:>6.0%} "
              f"{mean_p:>6.1%} {std_p:>5.1%}")


def run_analysis():
    print("=" * 70)
    print("条件部署优化 + 信号退化审查")
    print("=" * 70)

    df, target_cols = load_data()
    test_dates = resolve_backtest_dates(df[['date']], periods=201)
    print(f"\n回测窗口: {test_dates[0]} ~ {test_dates[-1]} ({len(test_dates)}天)")
    print("收集每日特征...", flush=True)

    daily = collect_daily_features(df, target_cols, test_dates)
    print(f"有效天数: {len(daily)}")

    study_pool_size_precision(daily)
    study_signal_count_precision(daily)
    study_max_cal_precision(daily)
    study_weekend_effect(daily)
    study_pareto_conditions(daily)
    study_3fold_conditions(daily)

    print("\n" + "=" * 70)
    print("完成")
    print("=" * 70)


if __name__ == "__main__":
    run_analysis()
