#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
方向2: Occam's Razor — 评分层数简化实验

第一性原理：
  单cell信号 ≈ 0.5 bits。5层评分+三层过滤的参数空间 >> 可用信号量。
  更简单的模型在样本外可能更稳定（奥卡姆剃刀）。

实验设计：
  A: 当前引擎 (5层, 40/17/10/18/15权重)
  B: 仅层1+层2 (校准信号+加权共识, 2层)
  C: 仅层1 (校准信号, 1层)
  D: 纯共识门槛 (无评分, 直接用CM/CQ信号集合)
  E: 层1+层2+层5 (3层, 去掉收敛度和统计信号)

每个配置在201天回测上评估Top-5/10/20和S*+等策略。
使用3-fold交叉验证防止选配偏差。
"""

import sys
from pathlib import Path
from collections import Counter, defaultdict
from copy import deepcopy

import numpy as np
import pandas as pd
from scipy import stats as sp_stats

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from Tools.accuracy_first_engine import (
    load_data,
    load_predictions_raw,
    get_actual,
    compute_cross_model_signals,
    compute_cross_quantile_signals,
    compute_convergence_signals,
    compute_enhanced_stat_signals,
    compute_prediction_stability,
    compute_cross_family_consensus,
    compute_exact_hit_p_value,
    normalize_rank_scores,
    select_accuracy_first,
    CALIBRATED_SIGNALS,
    BEST_CONSENSUS_QUANTILES,
    BACKTEST_BASELINE_HIT_RATE,
    PRED_DIR,
)
from kl8Forecasting.backtest_window import resolve_backtest_dates


# ============================================================
# 简化评分引擎配置
# ============================================================

def scoring_config_A(pred_raw, df, target_cols, target_date):
    """配置A: 当前完整引擎 (5层)"""
    from Tools.accuracy_first_engine import hybrid_scoring
    return hybrid_scoring(pred_raw, df, target_cols, target_date)


def scoring_config_B(pred_raw, df, target_cols, target_date):
    """配置B: 层1(校准信号) + 层2(加权共识) — 2层"""
    cm_signals, weighted_consensus = compute_cross_model_signals(pred_raw)
    cq_signals = compute_cross_quantile_signals(pred_raw)

    calibrated_scores = defaultdict(float)
    signal_hits = defaultdict(list)
    all_signals = {}
    all_signals.update(cm_signals)
    all_signals.update(cq_signals)

    # 层4先行(仅为提取overdue/hot信号名)
    stat_scores, stat_details, stat_raw = compute_enhanced_stat_signals(
        df, target_cols, target_date
    )
    overdue = stat_raw.get('overdue', {})
    all_signals['OVERDUE_ge8'] = {n for n, gap in overdue.items() if gap >= 8}
    freq = stat_raw.get('freq', {})
    hot_10 = freq.get(10, Counter())
    all_signals['HOT_ge4'] = {n for n, c in hot_10.items() if c >= 4}

    from Tools.accuracy_first_engine import find_signal_match
    for signal_key, weight in CALIBRATED_SIGNALS.items():
        matched_key = find_signal_match(signal_key, all_signals)
        if matched_key:
            nums = all_signals[matched_key]
            if isinstance(nums, set):
                for n in nums:
                    calibrated_scores[n] += weight
                    signal_hits[n].append((signal_key, weight))

    weighted_scores = defaultdict(float)
    for q in BEST_CONSENSUS_QUANTILES:
        if q in weighted_consensus:
            for n, w in weighted_consensus[q].items():
                weighted_scores[n] += w

    # 仅2层融合
    cal_norm = normalize_rank_scores(calibrated_scores)
    wt_norm = normalize_rank_scores(weighted_scores)

    final_scores = {}
    for n in range(1, 81):
        final_scores[n] = cal_norm[n] * 70 + wt_norm[n] * 30

    # 最小确认维度 (仅cal + wt)
    sorted_cal = sorted(calibrated_scores.items(), key=lambda x: -x[1])
    top20_cal = set(n for n, _ in sorted_cal[:20])
    sorted_wt = sorted(weighted_scores.items(), key=lambda x: -x[1])
    top20_wt = set(n for n, _ in sorted_wt[:20])

    confirmations = {}
    for n in range(1, 81):
        dims = 0
        if n in top20_cal:
            dims += 1
        if n in top20_wt:
            dims += 1
        confirmations[n] = dims

    neg_nums = set()
    for sig_key, weight in CALIBRATED_SIGNALS.items():
        if weight < -3.0:
            matched_key = find_signal_match(sig_key, all_signals)
            if matched_key:
                matched = all_signals[matched_key]
                if isinstance(matched, set):
                    neg_nums.update(matched)

    return {
        'final': final_scores,
        'calibrated': calibrated_scores,
        'weighted': weighted_scores,
        'convergence': {},
        'stat': {},
        'stat_details': {},
        'stat_raw': stat_raw,
        'delta': {},
        'delta_prev_date': None,
        'q_slopes': {},
        'pred_stability': compute_prediction_stability(pred_raw),
        'we_freq_delta': {},
        'cross_family': compute_cross_family_consensus(pred_raw),
        'we_high_only': set(),
        'confirmations': confirmations,
        'signal_hits': signal_hits,
        'neg_nums': neg_nums,
        'cm_signals': cm_signals,
        'dim_sets': {
            'cal_top20': top20_cal,
            'wt_top20': top20_wt,
            'conv_top20': set(),
            'stat_top20': set(),
            'delta_top20': set(),
        },
        'vote_annotations': {},
    }


def scoring_config_C(pred_raw, df, target_cols, target_date):
    """配置C: 仅层1(校准信号) — 1层"""
    cm_signals, _ = compute_cross_model_signals(pred_raw)
    cq_signals = compute_cross_quantile_signals(pred_raw)

    calibrated_scores = defaultdict(float)
    signal_hits = defaultdict(list)
    all_signals = {}
    all_signals.update(cm_signals)
    all_signals.update(cq_signals)

    stat_scores, stat_details, stat_raw = compute_enhanced_stat_signals(
        df, target_cols, target_date
    )
    overdue = stat_raw.get('overdue', {})
    all_signals['OVERDUE_ge8'] = {n for n, gap in overdue.items() if gap >= 8}
    freq = stat_raw.get('freq', {})
    hot_10 = freq.get(10, Counter())
    all_signals['HOT_ge4'] = {n for n, c in hot_10.items() if c >= 4}

    from Tools.accuracy_first_engine import find_signal_match
    for signal_key, weight in CALIBRATED_SIGNALS.items():
        matched_key = find_signal_match(signal_key, all_signals)
        if matched_key:
            nums = all_signals[matched_key]
            if isinstance(nums, set):
                for n in nums:
                    calibrated_scores[n] += weight
                    signal_hits[n].append((signal_key, weight))

    # 纯校准评分
    cal_norm = normalize_rank_scores(calibrated_scores)
    final_scores = {n: cal_norm[n] * 100 for n in range(1, 81)}

    sorted_cal = sorted(calibrated_scores.items(), key=lambda x: -x[1])
    top20_cal = set(n for n, _ in sorted_cal[:20])

    confirmations = {n: (1 if n in top20_cal else 0) for n in range(1, 81)}

    neg_nums = set()
    for sig_key, weight in CALIBRATED_SIGNALS.items():
        if weight < -3.0:
            matched_key = find_signal_match(sig_key, all_signals)
            if matched_key:
                matched = all_signals[matched_key]
                if isinstance(matched, set):
                    neg_nums.update(matched)

    return {
        'final': final_scores,
        'calibrated': calibrated_scores,
        'weighted': {},
        'convergence': {},
        'stat': {},
        'stat_details': {},
        'stat_raw': stat_raw,
        'delta': {},
        'delta_prev_date': None,
        'q_slopes': {},
        'pred_stability': compute_prediction_stability(pred_raw),
        'we_freq_delta': {},
        'cross_family': compute_cross_family_consensus(pred_raw),
        'we_high_only': set(),
        'confirmations': confirmations,
        'signal_hits': signal_hits,
        'neg_nums': neg_nums,
        'cm_signals': cm_signals,
        'dim_sets': {
            'cal_top20': top20_cal,
            'wt_top20': set(),
            'conv_top20': set(),
            'stat_top20': set(),
            'delta_top20': set(),
        },
        'vote_annotations': {},
    }


def scoring_config_D(pred_raw, df, target_cols, target_date):
    """配置D: 纯共识门槛 (无评分层, 直接用CM/CQ信号集合排序)

    最简方案: 将CM和CQ信号的出现次数作为直接得分。
    不经过任何归一化或加权融合。
    """
    cm_signals, weighted_consensus = compute_cross_model_signals(pred_raw)
    cq_signals = compute_cross_quantile_signals(pred_raw)

    # 直接计数: 每个号码在所有CM和CQ信号中出现的次数
    raw_counts = Counter()
    for key, nums in cm_signals.items():
        if isinstance(nums, set):
            for n in nums:
                raw_counts[n] += 1
    for key, nums in cq_signals.items():
        if isinstance(nums, set):
            for n in nums:
                raw_counts[n] += 1

    # 加上weighted consensus的加权值作为tie-breaker
    for q in BEST_CONSENSUS_QUANTILES:
        if q in weighted_consensus:
            for n, w in weighted_consensus[q].items():
                raw_counts[n] += w * 0.01  # 微小权重, 仅用于打破平局

    final_scores = {n: raw_counts.get(n, 0) for n in range(1, 81)}

    sorted_final = sorted(final_scores.items(), key=lambda x: -x[1])
    top20 = set(n for n, _ in sorted_final[:20])
    confirmations = {n: (1 if n in top20 else 0) for n in range(1, 81)}

    stat_scores, stat_details, stat_raw = compute_enhanced_stat_signals(
        df, target_cols, target_date
    )

    return {
        'final': final_scores,
        'calibrated': {},
        'weighted': {},
        'convergence': {},
        'stat': {},
        'stat_details': {},
        'stat_raw': stat_raw,
        'delta': {},
        'delta_prev_date': None,
        'q_slopes': {},
        'pred_stability': compute_prediction_stability(pred_raw),
        'we_freq_delta': {},
        'cross_family': compute_cross_family_consensus(pred_raw),
        'we_high_only': set(),
        'confirmations': confirmations,
        'signal_hits': {},
        'neg_nums': set(),
        'cm_signals': cm_signals,
        'dim_sets': {
            'cal_top20': top20,
            'wt_top20': set(),
            'conv_top20': set(),
            'stat_top20': set(),
            'delta_top20': set(),
        },
        'vote_annotations': {},
    }


def scoring_config_E(pred_raw, df, target_cols, target_date):
    """配置E: 层1+层2+层5 (3层, 去掉收敛度和统计信号)"""
    from Tools.accuracy_first_engine import (
        compute_day_delta_signals,
        find_signal_match,
    )

    cm_signals, weighted_consensus = compute_cross_model_signals(pred_raw)
    cq_signals = compute_cross_quantile_signals(pred_raw)

    calibrated_scores = defaultdict(float)
    signal_hits = defaultdict(list)
    all_signals = {}
    all_signals.update(cm_signals)
    all_signals.update(cq_signals)

    stat_scores, stat_details, stat_raw = compute_enhanced_stat_signals(
        df, target_cols, target_date
    )
    overdue = stat_raw.get('overdue', {})
    all_signals['OVERDUE_ge8'] = {n for n, gap in overdue.items() if gap >= 8}
    freq = stat_raw.get('freq', {})
    hot_10 = freq.get(10, Counter())
    all_signals['HOT_ge4'] = {n for n, c in hot_10.items() if c >= 4}

    for signal_key, weight in CALIBRATED_SIGNALS.items():
        matched_key = find_signal_match(signal_key, all_signals)
        if matched_key:
            nums = all_signals[matched_key]
            if isinstance(nums, set):
                for n in nums:
                    calibrated_scores[n] += weight
                    signal_hits[n].append((signal_key, weight))

    weighted_scores = defaultdict(float)
    for q in BEST_CONSENSUS_QUANTILES:
        if q in weighted_consensus:
            for n, w in weighted_consensus[q].items():
                weighted_scores[n] += w

    delta_scores, delta_prev_date = compute_day_delta_signals(target_date)
    delta_map = delta_scores if delta_scores else {}

    # 3层融合 (cal 55% + wt 25% + delta 20%)
    cal_norm = normalize_rank_scores(calibrated_scores)
    wt_norm = normalize_rank_scores(weighted_scores)
    delta_norm = normalize_rank_scores(delta_map)

    final_scores = {}
    for n in range(1, 81):
        final_scores[n] = cal_norm[n] * 55 + wt_norm[n] * 25 + delta_norm[n] * 20

    sorted_cal = sorted(calibrated_scores.items(), key=lambda x: -x[1])
    top20_cal = set(n for n, _ in sorted_cal[:20])
    sorted_wt = sorted(weighted_scores.items(), key=lambda x: -x[1])
    top20_wt = set(n for n, _ in sorted_wt[:20])
    top20_delta = set(n for n, _ in sorted(delta_map.items(), key=lambda x: -x[1])[:20]) if delta_map else set()

    confirmations = {}
    for n in range(1, 81):
        dims = sum([n in top20_cal, n in top20_wt, n in top20_delta])
        confirmations[n] = dims

    neg_nums = set()
    for sig_key, weight in CALIBRATED_SIGNALS.items():
        if weight < -3.0:
            matched_key = find_signal_match(sig_key, all_signals)
            if matched_key:
                matched = all_signals[matched_key]
                if isinstance(matched, set):
                    neg_nums.update(matched)

    return {
        'final': final_scores,
        'calibrated': calibrated_scores,
        'weighted': weighted_scores,
        'convergence': {},
        'stat': {},
        'stat_details': {},
        'stat_raw': stat_raw,
        'delta': delta_map,
        'delta_prev_date': delta_prev_date,
        'q_slopes': {},
        'pred_stability': compute_prediction_stability(pred_raw),
        'we_freq_delta': {},
        'cross_family': compute_cross_family_consensus(pred_raw),
        'we_high_only': set(),
        'confirmations': confirmations,
        'signal_hits': signal_hits,
        'neg_nums': neg_nums,
        'cm_signals': cm_signals,
        'dim_sets': {
            'cal_top20': top20_cal,
            'wt_top20': top20_wt,
            'conv_top20': set(),
            'stat_top20': set(),
            'delta_top20': top20_delta,
        },
        'vote_annotations': {},
    }


# ============================================================
# 回测引擎
# ============================================================

CONFIGS = {
    'A_full_5layer': scoring_config_A,
    'B_cal_wt_2layer': scoring_config_B,
    'C_cal_only_1layer': scoring_config_C,
    'D_raw_consensus': scoring_config_D,
    'E_cal_wt_delta_3layer': scoring_config_E,
}


def run_backtest_config(
    config_name: str,
    config_fn,
    df: pd.DataFrame,
    target_cols: list[str],
    dates: list[str],
) -> dict:
    """对单个配置运行回测。"""
    results = defaultdict(list)
    eligible = 0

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
        eligible += 1

        sr = config_fn(pred_raw, train_df, target_cols, date_str)
        sel = select_accuracy_first(sr)
        sorted_final = sel['all_sorted']

        # Top-K
        for k in [5, 10, 20]:
            nums = set(n for n, _ in sorted_final[:k])
            hits = len(actual & nums)
            results[f'top{k}'].append({
                'date': date_str, 'pool': k, 'hits': hits,
                'prec': hits / k,
            })

        # S*+
        s_star_nums = set(n for n, _, _, _ in sel.get('S_star', []))
        s_star_plus_nums = s_star_nums | set(n for n, _, _, _ in sel.get('S_star_supplement', []))
        if s_star_plus_nums:
            hits = len(actual & s_star_plus_nums)
            results['S*+'].append({
                'date': date_str, 'pool': len(s_star_plus_nums), 'hits': hits,
                'prec': hits / len(s_star_plus_nums),
            })

        # CFM_top5
        cfm_top5_nums = set(sel.get('cfm_top5', []))
        if cfm_top5_nums:
            hits = len(actual & cfm_top5_nums)
            results['CFM_top5'].append({
                'date': date_str, 'pool': len(cfm_top5_nums), 'hits': hits,
                'prec': hits / len(cfm_top5_nums),
            })

    results['_meta'] = {'eligible_days': eligible}
    return dict(results)


def summarize_config(results: dict) -> dict:
    """汇总单个配置的结果。"""
    summary = {}
    eligible = results['_meta']['eligible_days']

    for key in ['top5', 'top10', 'top20', 'S*+', 'CFM_top5']:
        data = results.get(key, [])
        if not data:
            summary[key] = {'prec': 0, 'p': 1.0, 'days': 0, 'avg_pool': 0}
            continue

        total_hits = sum(r['hits'] for r in data)
        total_pool = sum(r['pool'] for r in data)
        prec = total_hits / total_pool if total_pool else 0
        p_val = compute_exact_hit_p_value(data)

        summary[key] = {
            'prec': prec,
            'p': p_val,
            'days': len(data),
            'eligible': eligible,
            'avg_pool': total_pool / len(data) if data else 0,
            'total_hits': total_hits,
            'total_pool': total_pool,
        }

    return summary


def run_3fold_cv(
    df: pd.DataFrame,
    target_cols: list[str],
    all_dates: list[str],
    n_folds: int = 3,
) -> dict:
    """3-fold交叉验证。"""
    np.random.seed(42)
    indices = np.arange(len(all_dates))
    np.random.shuffle(indices)
    folds = np.array_split(indices, n_folds)

    fold_results = {name: [] for name in CONFIGS}

    for fold_idx in range(n_folds):
        test_indices = set(folds[fold_idx])
        test_dates = [all_dates[i] for i in sorted(test_indices)]
        print(f"\n  Fold {fold_idx + 1}/{n_folds}: {len(test_dates)} test days "
              f"({test_dates[0]}~{test_dates[-1]})")

        for config_name, config_fn in CONFIGS.items():
            res = run_backtest_config(config_name, config_fn, df, target_cols, test_dates)
            fold_results[config_name].append(summarize_config(res))

    return fold_results


def run_analysis() -> None:
    """运行完整Occam's Razor实验。"""
    print("=" * 90)
    print("方向2: Occam's Razor — 评分层数简化实验")
    print("=" * 90)

    df, target_cols = load_data()
    all_dates = resolve_backtest_dates(df[['date']], periods=201)
    print(f"\n回测窗口: {all_dates[0]} ~ {all_dates[-1]} ({len(all_dates)}天)")

    # ── Part 1: 全量回测 ──
    print("\n" + "─" * 80)
    print("Part 1: 全量201天回测 — 5个配置对比")
    print("─" * 80)

    full_summaries = {}
    for config_name, config_fn in CONFIGS.items():
        print(f"\n  Running {config_name}...", flush=True)
        res = run_backtest_config(config_name, config_fn, df, target_cols, all_dates)
        full_summaries[config_name] = summarize_config(res)

    # 打印对比表
    strategies = ['top5', 'top10', 'top20']
    print(f"\n  {'Config':<25} ", end="")
    for s in strategies:
        print(f"{'':>3}{s:>7} {'p':>10} ", end="")
    print()
    print("  " + "-" * 85)

    for config_name in CONFIGS:
        s = full_summaries[config_name]
        print(f"  {config_name:<25} ", end="")
        for strat in strategies:
            d = s[strat]
            sig = '***' if d['p'] < 0.001 else '**' if d['p'] < 0.01 else '*' if d['p'] < 0.05 else ''
            print(f"   {d['prec']:>6.1%} {d['p']:>9.4f}{sig:<3} ", end="")
        print()

    # S*+ 和 CFM_top5
    print(f"\n  {'Config':<25}   {'S*+ prec':>8} {'S*+ p':>10} {'S*+ days':>8} "
          f"  {'CFM5 prec':>9} {'CFM5 p':>10}")
    print("  " + "-" * 85)
    for config_name in CONFIGS:
        s = full_summaries[config_name]
        sp = s.get('S*+', {})
        cf = s.get('CFM_top5', {})
        sp_sig = '***' if sp.get('p', 1) < 0.001 else '**' if sp.get('p', 1) < 0.01 else '*' if sp.get('p', 1) < 0.05 else ''
        cf_sig = '***' if cf.get('p', 1) < 0.001 else '**' if cf.get('p', 1) < 0.01 else '*' if cf.get('p', 1) < 0.05 else ''
        print(f"  {config_name:<25}   {sp.get('prec', 0):>7.1%} {sp.get('p', 1):>9.4f}{sp_sig:<3} "
              f"{sp.get('days', 0):>8}   {cf.get('prec', 0):>8.1%} {cf.get('p', 1):>9.4f}{cf_sig:<3}")

    # ── Part 2: 3-fold交叉验证 ──
    print("\n" + "─" * 80)
    print("Part 2: 3-fold交叉验证 — 泛化能力评估")
    print("─" * 80)

    fold_results = run_3fold_cv(df, target_cols, all_dates)

    print(f"\n  Top-5 3-fold CV:")
    print(f"  {'Config':<25} {'Fold1':>8} {'Fold2':>8} {'Fold3':>8} {'Mean':>8} {'Std':>8} {'Min':>8}")
    print("  " + "-" * 75)

    for config_name in CONFIGS:
        folds = fold_results[config_name]
        precs = [f['top5']['prec'] for f in folds]
        print(f"  {config_name:<25} {precs[0]:>7.1%} {precs[1]:>7.1%} {precs[2]:>7.1%} "
              f"{np.mean(precs):>7.1%} {np.std(precs):>7.1%} {min(precs):>7.1%}")

    print(f"\n  Top-10 3-fold CV:")
    print(f"  {'Config':<25} {'Fold1':>8} {'Fold2':>8} {'Fold3':>8} {'Mean':>8} {'Std':>8} {'Min':>8}")
    print("  " + "-" * 75)

    for config_name in CONFIGS:
        folds = fold_results[config_name]
        precs = [f['top10']['prec'] for f in folds]
        print(f"  {config_name:<25} {precs[0]:>7.1%} {precs[1]:>7.1%} {precs[2]:>7.1%} "
              f"{np.mean(precs):>7.1%} {np.std(precs):>7.1%} {min(precs):>7.1%}")

    # ── Part 3: 结论 ──
    print("\n" + "=" * 90)
    print("结论")
    print("=" * 90)

    # 找到3-fold CV中Top-5 mean最高的配置
    best_config = max(CONFIGS.keys(),
                      key=lambda c: np.mean([f['top5']['prec'] for f in fold_results[c]]))
    best_mean = np.mean([f['top5']['prec'] for f in fold_results[best_config]])
    best_std = np.std([f['top5']['prec'] for f in fold_results[best_config]])

    print(f"\n  3-fold CV Top-5 最佳: {best_config} ({best_mean:.1%} ± {best_std:.1%})")

    # 复杂度 vs 精度对比
    complexity = {
        'A_full_5layer': 5,
        'B_cal_wt_2layer': 2,
        'C_cal_only_1layer': 1,
        'D_raw_consensus': 0,
        'E_cal_wt_delta_3layer': 3,
    }

    print(f"\n  {'Config':<25} {'Layers':>6} {'Full':>8} {'CV Mean':>8} {'CV Min':>8} {'判定':>8}")
    print("  " + "-" * 70)
    for config_name in sorted(CONFIGS.keys(), key=lambda c: complexity[c]):
        full_prec = full_summaries[config_name]['top5']['prec']
        cv_precs = [f['top5']['prec'] for f in fold_results[config_name]]
        cv_mean = np.mean(cv_precs)
        cv_min = min(cv_precs)
        layers = complexity[config_name]

        if cv_mean > BACKTEST_BASELINE_HIT_RATE + 0.03:
            verdict = "强"
        elif cv_mean > BACKTEST_BASELINE_HIT_RATE + 0.01:
            verdict = "有效"
        elif cv_mean > BACKTEST_BASELINE_HIT_RATE:
            verdict = "边缘"
        else:
            verdict = "无效"

        print(f"  {config_name:<25} {layers:>6} {full_prec:>7.1%} {cv_mean:>7.1%} "
              f"{cv_min:>7.1%} {verdict:>8}")

    print()


if __name__ == "__main__":
    run_analysis()
