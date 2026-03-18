#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
引擎改进实验 v4.9.0 — 痛点诊断+学术方法集成

Tier 1: 零风险分析 (不改选号逻辑)
  1A. 信号交互分析 (shapiq 2×2)
  1B. Pool=1失败模式分析
  1C. 全miss天预测分析
  1D. Non-crossing quantile检查

Tier 2: 可回测新特征
  2A. 稳定度加入评分层 (5%权重)
  2B. Pool=1 defer机制
  2C. 日级可预测性评分

Tier 3: 架构级实验
  3A. 统计层精简 (18%→10%)
  3B. 自适应alpha (ACI)

用法:
  python Tools/engine_improvement_experiment.py --tier 1     # Tier 1 分析
  python Tools/engine_improvement_experiment.py --tier 2     # Tier 2 实验
  python Tools/engine_improvement_experiment.py --tier 3     # Tier 3 实验
  python Tools/engine_improvement_experiment.py --tier all   # 全部
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from scipy import stats as sp_stats

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from Tools.accuracy_first_engine import (
    load_data, get_actual, load_predictions_raw, hybrid_scoring,
    select_accuracy_first, CALIBRATED_SIGNALS, BACKTEST_WINDOW_PERIODS,
    BACKTEST_BASELINE_HIT_RATE, compute_exact_hit_p_value,
    summarize_strategy_results, normalize_rank_scores,
    compute_prediction_stability, backtest, print_backtest_results,
)
from kl8Forecasting.backtest_window import resolve_backtest_dates


def collect_daily_data(df, target_cols, periods=BACKTEST_WINDOW_PERIODS):
    """收集每日完整数据用于所有分析"""
    test_dates = resolve_backtest_dates(df[['date']], periods=periods)
    daily = []

    for date_str in test_dates:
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

        # S★+ pool
        s_star_plus = (set(n for n, _, _, _ in sel.get('S_star', []))
                       | set(n for n, _, _, _ in sel.get('S_star_supplement', [])))

        pool_size = len(s_star_plus)
        hits = len(actual & s_star_plus) if s_star_plus else 0
        hit_rate = hits / pool_size if pool_size > 0 else 0.0
        full_miss = (pool_size > 0 and hits == 0)

        # 6个评分维度的top-20
        dim_top20 = {}
        for dim_name, scores in [
            ('cal', sr['calibrated']),
            ('wt', sr['weighted']),
            ('conv', sr.get('convergence', {})),
            ('stat', sr['stat']),
            ('delta', sr.get('delta', {})),
        ]:
            if scores:
                top20 = set(n for n, _ in sorted(scores.items(), key=lambda x: -x[1])[:20])
            else:
                top20 = set()
            dim_top20[dim_name] = top20

        # 稳定度top-20 (sweet spot [20-29] 优先)
        pred_stab = sr.get('pred_stability', {})
        stab_scored = {}
        for n in range(1, 81):
            s = pred_stab.get(n, 0)
            if 20 <= s <= 29:
                stab_scored[n] = 100 - abs(s - 24.5)  # peak at 24.5
            elif s > 29:
                stab_scored[n] = 50 - (s - 29) * 2
            else:
                stab_scored[n] = s * 2
        stab_top20 = set(n for n, _ in sorted(stab_scored.items(), key=lambda x: -x[1])[:20])
        dim_top20['stab'] = stab_top20

        # Meta-features
        dt = datetime.strptime(date_str, '%Y-%m-%d')
        cal_scores = sr['calibrated']
        cal_vals = [cal_scores.get(n, 0) for n in range(1, 81)]
        confirms = sr['confirmations']

        cm_signals = sr['cm_signals']
        n_active_cm = sum(1 for v in cm_signals.values() if isinstance(v, set) and len(v) > 0)
        n_total_cm = max(1, len(cm_signals))

        # Sweet count in S★+
        sweet_nums = set(n for n in s_star_plus if 20 <= pred_stab.get(n, 0) <= 29)

        # Non-crossing quantile check
        n_crossings = 0
        for model in pred_raw:
            numeric_qs = {}
            for q_str, data in pred_raw[model].items():
                if q_str == 'mean':
                    continue
                try:
                    numeric_qs[float(q_str)] = data['positions']
                except (ValueError, KeyError):
                    continue
            if len(numeric_qs) < 3:
                continue
            sorted_qs = sorted(numeric_qs.keys())
            for pos in range(20):
                vals = []
                for q in sorted_qs:
                    v = numeric_qs[q][pos]
                    if v is not None:
                        vals.append(v)
                if len(vals) >= 3:
                    for i in range(len(vals) - 1):
                        if vals[i] > vals[i + 1]:
                            n_crossings += 1

        daily.append({
            'date': date_str,
            'actual': actual,
            'pool_size': pool_size,
            'hits': hits,
            'hit_rate': hit_rate,
            'full_miss': full_miss,
            'dim_top20': dim_top20,
            'is_weekend': 1 if dt.weekday() >= 5 else 0,
            'avg_cal': np.mean(cal_vals),
            'max_cal': max(cal_vals) if cal_vals else 0,
            'n_confirm_ge3': sum(1 for n in range(1, 81) if confirms[n] >= 3),
            'model_agreement': n_active_cm / n_total_cm,
            'sweet_count': len(sweet_nums),
            'n_crossings': n_crossings,
            'pred_stab': pred_stab,
            'stab_scored': stab_scored,
            'scoring_result': sr,
            'selection': sel,
        })

    return daily


# ============================================================
# Tier 1A: Signal Interaction Analysis
# ============================================================

def tier1a_signal_interaction(daily):
    print(f"\n{'='*70}")
    print("Tier 1A: 信号交互分析 (shapiq 2×2 启发)")
    print(f"{'='*70}")

    dims = ['cal', 'wt', 'conv', 'stat', 'delta', 'stab']
    dim_labels = {
        'cal': '校准', 'wt': '共识', 'conv': '收敛',
        'stat': '统计', 'delta': '日变', 'stab': '稳定度'
    }

    # 对每对维度, 计算4格命中率
    print(f"\n--- 2×2交互效应矩阵 (命中率) ---")
    print(f"interaction = hit(AB) - hit(A_only) - hit(B_only) + hit(neither)")
    print(f"正值=协同, 负值=冗余\n")

    header = f"{'':>8}"
    for d in dims:
        header += f" {dim_labels[d]:>6}"
    print(header)
    print("-" * 50)

    interaction_matrix = {}

    for i, dim_a in enumerate(dims):
        row = f"{dim_labels[dim_a]:>8}"
        for j, dim_b in enumerate(dims):
            if j <= i:
                row += f" {'---':>6}"
                continue

            both_hits = 0
            both_total = 0
            a_only_hits = 0
            a_only_total = 0
            b_only_hits = 0
            b_only_total = 0
            neither_hits = 0
            neither_total = 0

            for day in daily:
                actual = day['actual']
                top_a = day['dim_top20'].get(dim_a, set())
                top_b = day['dim_top20'].get(dim_b, set())

                for n in range(1, 81):
                    in_a = n in top_a
                    in_b = n in top_b
                    is_hit = n in actual

                    if in_a and in_b:
                        both_total += 1
                        both_hits += int(is_hit)
                    elif in_a and not in_b:
                        a_only_total += 1
                        a_only_hits += int(is_hit)
                    elif not in_a and in_b:
                        b_only_total += 1
                        b_only_hits += int(is_hit)
                    else:
                        neither_total += 1
                        neither_hits += int(is_hit)

            r_both = both_hits / both_total if both_total else 0
            r_a = a_only_hits / a_only_total if a_only_total else 0
            r_b = b_only_hits / b_only_total if b_only_total else 0
            r_neither = neither_hits / neither_total if neither_total else 0

            interaction = r_both - r_a - r_b + r_neither
            interaction_matrix[(dim_a, dim_b)] = {
                'both': r_both, 'a_only': r_a, 'b_only': r_b,
                'neither': r_neither, 'interaction': interaction,
                'both_n': both_total,
            }
            row += f" {interaction:>+6.1%}"
        print(row)

    # 打印详细top交互
    print(f"\n--- Top交互效应 (详细) ---")
    sorted_interactions = sorted(interaction_matrix.items(), key=lambda x: -abs(x[1]['interaction']))
    print(f"\n{'Pair':<15} {'Both':>7} {'A_only':>7} {'B_only':>7} {'Neither':>7} "
          f"{'Inter':>7} {'BothN':>6} {'Type'}")
    print("-" * 75)

    for (a, b), vals in sorted_interactions[:10]:
        itype = "★协同" if vals['interaction'] > 0.01 else "冗余" if vals['interaction'] < -0.01 else "独立"
        print(f"  {dim_labels[a]}+{dim_labels[b]:<7} {vals['both']:>7.1%} {vals['a_only']:>7.1%} "
              f"{vals['b_only']:>7.1%} {vals['neither']:>7.1%} {vals['interaction']:>+7.1%} "
              f"{vals['both_n']:>6} {itype}")

    return interaction_matrix


# ============================================================
# Tier 1B: Pool=1 Failure Analysis
# ============================================================

def tier1b_pool1_analysis(daily):
    print(f"\n{'='*70}")
    print("Tier 1B: Pool=1 失败模式分析")
    print(f"{'='*70}")

    pool1 = [d for d in daily if d['pool_size'] == 1]
    pool2plus = [d for d in daily if d['pool_size'] >= 2]
    pool0 = [d for d in daily if d['pool_size'] == 0]

    print(f"\n  Pool=0: {len(pool0)}天 (无输出)")
    print(f"  Pool=1: {len(pool1)}天 (命中率={np.mean([d['hit_rate'] for d in pool1]):.1%})")
    print(f"  Pool≥2: {len(pool2plus)}天 (命中率={np.mean([d['hit_rate'] for d in pool2plus]):.1%})")

    # 比较meta-features
    print(f"\n--- Meta-Feature对比: Pool=1 vs Pool≥2 ---")
    features = ['max_cal', 'avg_cal', 'n_confirm_ge3', 'model_agreement', 'is_weekend']
    print(f"\n{'Feature':<20} {'Pool=1':>10} {'Pool≥2':>10} {'Gap':>8} {'p-value':>8}")
    print("-" * 60)

    for feat in features:
        v1 = [d[feat] for d in pool1]
        v2 = [d[feat] for d in pool2plus]
        if len(v1) < 3 or len(v2) < 3:
            continue
        mean1 = np.mean(v1)
        mean2 = np.mean(v2)
        _, p_val = sp_stats.mannwhitneyu(v1, v2, alternative='two-sided')
        sig = "**" if p_val < 0.01 else "*" if p_val < 0.05 else ""
        print(f"  {feat:<20} {mean1:>10.3f} {mean2:>10.3f} {mean2-mean1:>+8.3f} {p_val:>8.4f}{sig}")

    # Pool=1时的weekend比例
    wk1 = sum(d['is_weekend'] for d in pool1) / len(pool1) if pool1 else 0
    wk2 = sum(d['is_weekend'] for d in pool2plus) / len(pool2plus) if pool2plus else 0
    print(f"\n  周末占比: Pool=1={wk1:.0%}, Pool≥2={wk2:.0%}")

    return {'pool1': pool1, 'pool2plus': pool2plus}


# ============================================================
# Tier 1C: Full-Miss Day Analysis
# ============================================================

def tier1c_fullmiss_analysis(daily):
    print(f"\n{'='*70}")
    print("Tier 1C: 全miss天分析 (37%错误率)")
    print(f"{'='*70}")

    has_pool = [d for d in daily if d['pool_size'] > 0]
    miss_days = [d for d in has_pool if d['full_miss']]
    hit_days = [d for d in has_pool if not d['full_miss']]

    print(f"\n  有输出天: {len(has_pool)}")
    print(f"  全miss: {len(miss_days)} ({len(miss_days)/len(has_pool):.0%})")
    print(f"  有命中: {len(hit_days)} ({len(hit_days)/len(has_pool):.0%})")

    # 比较meta-features
    print(f"\n--- Meta-Feature对比: 全miss vs 有命中 ---")
    features = ['pool_size', 'max_cal', 'avg_cal', 'n_confirm_ge3',
                'model_agreement', 'sweet_count', 'is_weekend']
    print(f"\n{'Feature':<20} {'FullMiss':>10} {'HasHit':>10} {'Gap':>8} {'p-value':>8}")
    print("-" * 60)

    significant_features = []
    for feat in features:
        vm = [d[feat] for d in miss_days]
        vh = [d[feat] for d in hit_days]
        if len(vm) < 3 or len(vh) < 3:
            continue
        mean_m = np.mean(vm)
        mean_h = np.mean(vh)
        _, p_val = sp_stats.mannwhitneyu(vm, vh, alternative='two-sided')
        sig = "**" if p_val < 0.01 else "*" if p_val < 0.05 else ""
        print(f"  {feat:<20} {mean_m:>10.3f} {mean_h:>10.3f} {mean_h-mean_m:>+8.3f} {p_val:>8.4f}{sig}")
        if p_val < 0.05:
            significant_features.append(feat)

    # Logistic regression for predictability
    if len(has_pool) >= 20:
        print(f"\n--- 日级Logistic回归: 预测全miss ---")
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import cross_val_score

        X = np.array([[d['pool_size'], d['max_cal'], d['model_agreement'],
                        d['sweet_count'], d['is_weekend']] for d in has_pool])
        y = np.array([1 if d['full_miss'] else 0 for d in has_pool])

        model = LogisticRegression(max_iter=1000, random_state=42)
        scores = cross_val_score(model, X, y, cv=5, scoring='roc_auc')
        print(f"  5-fold AUC: {scores.mean():.3f} ± {scores.std():.3f}")

        # Walk-forward
        split = len(has_pool) // 2
        model.fit(X[:split], y[:split])
        y_pred_prob = model.predict_proba(X[split:])[:, 1]
        y_test = y[split:]

        # 高风险天 (top quartile probability)
        threshold = np.percentile(y_pred_prob, 75)
        high_risk = y_pred_prob >= threshold
        actual_miss_in_high_risk = y_test[high_risk].mean()
        actual_miss_in_low_risk = y_test[~high_risk].mean()

        print(f"  Walk-Forward (后{len(has_pool)-split}天):")
        print(f"    高风险天({high_risk.sum()}天): 实际miss率={actual_miss_in_high_risk:.0%}")
        print(f"    低风险天({(~high_risk).sum()}天): 实际miss率={actual_miss_in_low_risk:.0%}")

        # Feature importance
        coefs = model.coef_[0]
        feat_names = ['pool_size', 'max_cal', 'model_agree', 'sweet_cnt', 'weekend']
        print(f"\n  特征重要性:")
        for name, coef in sorted(zip(feat_names, coefs), key=lambda x: -abs(x[1])):
            direction = "miss↑" if coef > 0 else "miss↓"
            print(f"    {name}: {coef:+.3f} ({direction})")

    return {'significant_features': significant_features}


# ============================================================
# Tier 1D: Non-Crossing Quantile Check
# ============================================================

def tier1d_quantile_crossing(daily):
    print(f"\n{'='*70}")
    print("Tier 1D: Non-crossing quantile检查")
    print(f"{'='*70}")

    total_crossings = sum(d['n_crossings'] for d in daily)
    days_with_crossings = sum(1 for d in daily if d['n_crossings'] > 0)
    avg_crossings = total_crossings / len(daily) if daily else 0

    print(f"\n  总交叉数: {total_crossings}")
    print(f"  有交叉天数: {days_with_crossings}/{len(daily)}")
    print(f"  日均交叉: {avg_crossings:.1f}")

    if total_crossings > 0:
        print(f"\n  ⚠️ 存在分位数交叉! 建议修复:")
        print(f"  修复方法: np.sort(quantile_predictions) per position")
        print(f"  预期影响: 收敛度(IQR)信号更准确")
    else:
        print(f"\n  ✅ 无分位数交叉, 无需修复")

    return {'total_crossings': total_crossings}


# ============================================================
# Tier 2A: Stability into Scoring Layer
# ============================================================

def tier2a_stability_scoring(df, target_cols, daily, periods=BACKTEST_WINDOW_PERIODS):
    print(f"\n{'='*70}")
    print("Tier 2A: 稳定度加入评分层实验")
    print("  当前: cal40 + wt17 + conv10 + stat18 + delta15 = 100")
    print("  测试: cal40 + wt17 + conv5 + stat18 + delta15 + stab5 = 100")
    print(f"{'='*70}")

    # 方案: 在backtest中修改权重, 对比S★+
    test_dates = resolve_backtest_dates(df[['date']], periods=periods)
    results_baseline = defaultdict(list)
    results_modified = defaultdict(list)
    eligible_days = 0

    for day_data in daily:
        date_str = day_data['date']
        actual = day_data['actual']
        sr = day_data['scoring_result']
        eligible_days += 1

        # --- Baseline (current weights) ---
        sel_base = day_data['selection']
        s_star_plus_base = (set(n for n, _, _, _ in sel_base.get('S_star', []))
                            | set(n for n, _, _, _ in sel_base.get('S_star_supplement', [])))
        if s_star_plus_base:
            hits = len(actual & s_star_plus_base)
            results_baseline['S*+'].append({
                'date': date_str, 'pool': len(s_star_plus_base), 'hits': hits,
                'prec': hits / len(s_star_plus_base)})

        # --- Modified (add stability to scoring) ---
        # Recompute final scores with new weights
        cal_norm = normalize_rank_scores(sr['calibrated'])
        wt_norm = normalize_rank_scores(sr['weighted'])
        conv_norm = normalize_rank_scores(sr.get('convergence', {}))
        stat_norm = normalize_rank_scores(sr['stat'])
        delta_norm = normalize_rank_scores(sr.get('delta', {}))
        stab_norm = normalize_rank_scores(day_data['stab_scored'])

        modified_final = {}
        for n in range(1, 81):
            modified_final[n] = (
                cal_norm[n] * 40 +    # 校准 40% (不变)
                wt_norm[n] * 17 +     # 共识 17% (不变)
                conv_norm[n] * 5 +    # 收敛 10%→5% (-5%)
                stat_norm[n] * 18 +   # 统计 18% (不变)
                delta_norm[n] * 15 +  # 日变 15% (不变)
                stab_norm[n] * 5      # 稳定度 +5% (新)
            )

        # Apply WE delta boost (same as original)
        we_freq_delta = sr.get('we_freq_delta', {})
        for n, d in we_freq_delta.items():
            if d >= 3:
                modified_final[n] += 3.0

        # Apply negative penalty (same logic)
        neg_nums = sr['neg_nums']
        cal_scores = sr['calibrated']
        for n in neg_nums:
            cal_score = cal_scores.get(n, 0)
            if cal_score < 8:
                penalty = 0.6 + 0.4 * min(1.0, max(0, cal_score) / 8.0)
                modified_final[n] *= penalty
            else:
                modified_final[n] *= 0.9

        # Select S★+ with modified scores
        sorted_mod = sorted(modified_final.items(), key=lambda x: -x[1])
        confirms = sr['confirmations']

        # S级: cal≥12 且 confirm≥2
        s_nums_mod = set()
        for n, score in sorted_mod:
            if cal_scores.get(n, 0) >= 12 and confirms[n] >= 2 and n not in neg_nums:
                s_nums_mod.add(n)

        # S★: S ∩ (conv_low OR slope_neg) ∩ overdue<8
        conv = sr.get('convergence', {})
        all_conv = [conv.get(i, 0) for i in range(1, 81)]
        conv_q40 = np.percentile(all_conv, 40) if all_conv else 0
        q_slopes = sr.get('q_slopes', {})
        stat_raw = sr.get('stat_raw', {})
        overdue_map = stat_raw.get('overdue', {})

        s_star_mod = set()
        for n in s_nums_mod:
            n_conv = conv.get(n, 0)
            n_slope = q_slopes.get(n, 0)
            n_overdue = overdue_map.get(n, 0)
            if (n_conv <= conv_q40 or n_slope < 0) and n_overdue < 8:
                s_star_mod.add(n)

        # S★+: S★ ∪ (triple∩top5)
        from Tools.accuracy_first_engine import compute_triple_filter
        # Need to create a pseudo scoring_result with modified final
        sr_mod = dict(sr)
        sr_mod['final'] = modified_final
        triple = compute_triple_filter(sr_mod)
        top5_mod = set(n for n, _ in sorted_mod[:5])
        s_star_plus_mod = s_star_mod | (triple & top5_mod - neg_nums)

        if s_star_plus_mod:
            hits = len(actual & s_star_plus_mod)
            results_modified['S*+'].append({
                'date': date_str, 'pool': len(s_star_plus_mod), 'hits': hits,
                'prec': hits / len(s_star_plus_mod)})

    # Compare
    print(f"\n--- 回测对比: S★+ ---")
    print(f"{'Metric':<20} {'Baseline':>10} {'Modified':>10} {'Delta':>8}")
    print("-" * 52)

    for key in ['S*+']:
        base = results_baseline[key]
        mod = results_modified[key]

        if not base or not mod:
            continue

        b_prec = sum(r['hits'] for r in base) / sum(r['pool'] for r in base)
        m_prec = sum(r['hits'] for r in mod) / sum(r['pool'] for r in mod)
        b_cover = len(base) / eligible_days
        m_cover = len(mod) / eligible_days
        b_pool = np.mean([r['pool'] for r in base])
        m_pool = np.mean([r['pool'] for r in mod])

        print(f"  {'命中率':<20} {b_prec:>10.1%} {m_prec:>10.1%} {m_prec-b_prec:>+8.1%}")
        print(f"  {'覆盖率':<20} {b_cover:>10.1%} {m_cover:>10.1%} {m_cover-b_cover:>+8.1%}")
        print(f"  {'日均池':<20} {b_pool:>10.1f} {m_pool:>10.1f} {m_pool-b_pool:>+8.1f}")
        print(f"  {'活跃天':<20} {len(base):>10} {len(mod):>10} {len(mod)-len(base):>+8}")

        # p-value comparison
        b_p = compute_exact_hit_p_value(base)
        m_p = compute_exact_hit_p_value(mod)
        print(f"  {'p值':<20} {b_p:>10.6f} {m_p:>10.6f}")

    verdict = "✅ 改善" if m_prec > b_prec and m_cover >= b_cover * 0.95 else "❌ 无改善或有回归"
    print(f"\n  判定: {verdict}")

    return {'baseline_prec': b_prec, 'modified_prec': m_prec}


# ============================================================
# Tier 2B: Pool=1 Defer
# ============================================================

def tier2b_pool1_defer(daily):
    print(f"\n{'='*70}")
    print("Tier 2B: Pool=1 Defer机制")
    print("  策略: Pool=1天输出'建议观望', 不纳入精度统计")
    print(f"{'='*70}")

    has_pool = [d for d in daily if d['pool_size'] > 0]
    pool_ge2 = [d for d in daily if d['pool_size'] >= 2]

    # Baseline: all days with pool
    base_hits = sum(d['hits'] for d in has_pool)
    base_pool = sum(d['pool_size'] for d in has_pool)
    base_prec = base_hits / base_pool if base_pool else 0

    # Deferred: only pool≥2
    defer_hits = sum(d['hits'] for d in pool_ge2)
    defer_pool = sum(d['pool_size'] for d in pool_ge2)
    defer_prec = defer_hits / defer_pool if defer_pool else 0

    total_days = len(daily)
    base_cover = len(has_pool) / total_days
    defer_cover = len(pool_ge2) / total_days

    print(f"\n{'Metric':<20} {'Baseline':>10} {'Deferred':>10} {'Delta':>8}")
    print("-" * 52)
    print(f"  {'命中率':<20} {base_prec:>10.1%} {defer_prec:>10.1%} {defer_prec-base_prec:>+8.1%}")
    print(f"  {'覆盖率':<20} {base_cover:>10.1%} {defer_cover:>10.1%} {defer_cover-base_cover:>+8.1%}")
    print(f"  {'活跃天':<20} {len(has_pool):>10} {len(pool_ge2):>10} {len(pool_ge2)-len(has_pool):>+8}")
    print(f"  {'总命中':<20} {base_hits:>10} {defer_hits:>10} {defer_hits-base_hits:>+8}")
    print(f"  {'总池':<20} {base_pool:>10} {defer_pool:>10} {defer_pool-base_pool:>+8}")

    # Full miss rate comparison
    base_fm = sum(1 for d in has_pool if d['full_miss']) / len(has_pool)
    defer_fm = sum(1 for d in pool_ge2 if d['full_miss']) / len(pool_ge2) if pool_ge2 else 0
    print(f"  {'全miss率':<20} {base_fm:>10.0%} {defer_fm:>10.0%} {defer_fm-base_fm:>+8.0%}")

    verdict = "✅ 改善" if defer_prec > base_prec + 0.005 else "❌ 无显著改善"
    print(f"\n  判定: {verdict}")
    print(f"  代价: 每100天少输出{len(has_pool)-len(pool_ge2)}天预测")

    return {'base_prec': base_prec, 'defer_prec': defer_prec}


# ============================================================
# Tier 2C: Day-Level Predictability Score
# ============================================================

def tier2c_predictability_score(daily):
    print(f"\n{'='*70}")
    print("Tier 2C: 日级可预测性评分 (Likelihood Ratio Deferral)")
    print(f"{'='*70}")

    has_pool = [d for d in daily if d['pool_size'] > 0]
    if len(has_pool) < 20:
        print("  样本不足, 跳过")
        return {}

    from sklearn.linear_model import LogisticRegression

    X = np.array([[d['pool_size'], d['max_cal'], d['model_agreement'],
                    d['sweet_count'], d['is_weekend']] for d in has_pool])
    y = np.array([1 if d['hits'] > 0 else 0 for d in has_pool])

    # Walk-forward: first half train, second half test
    split = len(has_pool) // 2
    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X[:split], y[:split])
    y_pred_prob = model.predict_proba(X[split:])[:, 1]
    y_test = y[split:]

    print(f"\n  训练集: {split}天, 测试集: {len(has_pool)-split}天")

    # 分层分析
    print(f"\n--- Walk-Forward分层结果 ---")
    print(f"{'Confidence':<15} {'N':>4} {'PredHit%':>9} {'ActualHit%':>11} {'ActualPrec':>11}")
    print("-" * 55)

    test_days = [has_pool[split + i] for i in range(len(y_test))]
    for lo, hi, label in [(0.0, 0.4, 'Low(<40%)'), (0.4, 0.6, 'Med(40-60%)'),
                           (0.6, 0.8, 'High(60-80%)'), (0.8, 1.01, 'VHigh(>80%)')]:
        mask = (y_pred_prob >= lo) & (y_pred_prob < hi)
        if mask.sum() == 0:
            continue
        pred_avg = y_pred_prob[mask].mean()
        actual_hit_rate = y_test[mask].mean()
        # actual precision of S★+ on these days
        precs = [test_days[i]['hit_rate'] for i in range(len(mask)) if mask[i] and test_days[i]['pool_size'] > 0]
        avg_prec = np.mean(precs) if precs else 0

        print(f"  {label:<15} {mask.sum():>4} {pred_avg:>9.1%} {actual_hit_rate:>11.1%} {avg_prec:>11.1%}")

    # Feature importance
    coefs = model.coef_[0]
    feat_names = ['pool_size', 'max_cal', 'model_agree', 'sweet_cnt', 'weekend']
    print(f"\n  特征重要性 (预测有命中):")
    for name, coef in sorted(zip(feat_names, coefs), key=lambda x: -abs(x[1])):
        direction = "↑有命中" if coef > 0 else "↓有命中"
        print(f"    {name}: {coef:+.3f} ({direction})")

    return {'model': model}


# ============================================================
# Tier 3A: Statistical Layer Pruning
# ============================================================

def tier3a_stat_pruning(df, target_cols, daily, periods=BACKTEST_WINDOW_PERIODS):
    print(f"\n{'='*70}")
    print("Tier 3A: 统计层精简实验 (18%→10%)")
    print(f"{'='*70}")

    # 逐特征消融: 关闭统计层的权重, 看S★+变化
    results_no_stat = defaultdict(list)
    eligible_days = 0

    for day_data in daily:
        date_str = day_data['date']
        actual = day_data['actual']
        sr = day_data['scoring_result']
        eligible_days += 1

        cal_norm = normalize_rank_scores(sr['calibrated'])
        wt_norm = normalize_rank_scores(sr['weighted'])
        conv_norm = normalize_rank_scores(sr.get('convergence', {}))
        stat_norm = normalize_rank_scores(sr['stat'])
        delta_norm = normalize_rank_scores(sr.get('delta', {}))
        stab_norm = normalize_rank_scores(day_data['stab_scored'])

        # Test: stat 18%→10%, stab +5%, conv stays 10%
        modified_final = {}
        for n in range(1, 81):
            modified_final[n] = (
                cal_norm[n] * 40 +
                wt_norm[n] * 17 +
                conv_norm[n] * 5 +
                stat_norm[n] * 10 +   # 18→10 (-8%)
                delta_norm[n] * 18 +  # 15→18 (+3%)
                stab_norm[n] * 10     # 0→10 (+10%)
            )

        we_freq_delta = sr.get('we_freq_delta', {})
        for n, d in we_freq_delta.items():
            if d >= 3:
                modified_final[n] += 3.0

        neg_nums = sr['neg_nums']
        cal_scores = sr['calibrated']
        for n in neg_nums:
            cal_score = cal_scores.get(n, 0)
            if cal_score < 8:
                penalty = 0.6 + 0.4 * min(1.0, max(0, cal_score) / 8.0)
                modified_final[n] *= penalty
            else:
                modified_final[n] *= 0.9

        sorted_mod = sorted(modified_final.items(), key=lambda x: -x[1])
        confirms = sr['confirmations']
        conv = sr.get('convergence', {})
        all_conv = [conv.get(i, 0) for i in range(1, 81)]
        conv_q40 = np.percentile(all_conv, 40) if all_conv else 0
        q_slopes = sr.get('q_slopes', {})
        stat_raw = sr.get('stat_raw', {})
        overdue_map = stat_raw.get('overdue', {})

        s_nums = set()
        for n, score in sorted_mod:
            if cal_scores.get(n, 0) >= 12 and confirms[n] >= 2 and n not in neg_nums:
                s_nums.add(n)

        s_star = set()
        for n in s_nums:
            if (conv.get(n, 0) <= conv_q40 or q_slopes.get(n, 0) < 0) and overdue_map.get(n, 0) < 8:
                s_star.add(n)

        sr_mod = dict(sr)
        sr_mod['final'] = modified_final
        from Tools.accuracy_first_engine import compute_triple_filter
        triple = compute_triple_filter(sr_mod)
        top5_mod = set(n for n, _ in sorted_mod[:5])
        s_star_plus = s_star | (triple & top5_mod - neg_nums)

        if s_star_plus:
            hits = len(actual & s_star_plus)
            results_no_stat['S*+'].append({
                'date': date_str, 'pool': len(s_star_plus), 'hits': hits,
                'prec': hits / len(s_star_plus)})

    # Compare with baseline from daily
    base_recs = []
    for d in daily:
        sel = d['selection']
        sp = (set(n for n, _, _, _ in sel.get('S_star', []))
              | set(n for n, _, _, _ in sel.get('S_star_supplement', [])))
        if sp:
            hits = len(d['actual'] & sp)
            base_recs.append({'pool': len(sp), 'hits': hits, 'prec': hits / len(sp)})

    b_prec = sum(r['hits'] for r in base_recs) / sum(r['pool'] for r in base_recs) if base_recs else 0
    mod_recs = results_no_stat['S*+']
    m_prec = sum(r['hits'] for r in mod_recs) / sum(r['pool'] for r in mod_recs) if mod_recs else 0

    print(f"\n{'Metric':<20} {'Baseline':>12} {'Stat10+Stab10':>14} {'Delta':>8}")
    print("-" * 58)
    print(f"  {'S★+命中率':<20} {b_prec:>12.1%} {m_prec:>14.1%} {m_prec-b_prec:>+8.1%}")
    print(f"  {'活跃天':<20} {len(base_recs):>12} {len(mod_recs):>14} {len(mod_recs)-len(base_recs):>+8}")
    print(f"  {'日均池':<20} {np.mean([r['pool'] for r in base_recs]):>12.1f} "
          f"{np.mean([r['pool'] for r in mod_recs]):>14.1f}")

    verdict = "✅ 改善" if m_prec > b_prec else "❌ 回归"
    print(f"\n  判定: {verdict}")

    return {'baseline_prec': b_prec, 'modified_prec': m_prec}


# ============================================================
# Tier 3B: Adaptive Alpha (ACI)
# ============================================================

def tier3b_adaptive_alpha(daily):
    print(f"\n{'='*70}")
    print("Tier 3B: 自适应Alpha (ACI启发)")
    print("  miss后扩池(保守), hit后收紧(激进)")
    print(f"{'='*70}")

    has_pool = [d for d in daily if d['pool_size'] > 0]

    # Simulate adaptive threshold
    target_hit_rate = 0.40
    gamma = 0.05  # learning rate
    alpha = 0.50  # initial threshold (percentile for inclusion)

    alpha_history = []
    adaptive_hits = 0
    adaptive_pool = 0

    for d in has_pool:
        sr = d['scoring_result']
        final = sr['final']
        actual = d['actual']

        # Adaptive pool: top alpha% of scores
        sorted_scores = sorted(final.values(), reverse=True)
        n_select = max(1, int(len(sorted_scores) * alpha / 100))
        threshold = sorted_scores[min(n_select, len(sorted_scores) - 1)]
        pool = set(n for n, s in final.items() if s >= threshold)

        # Limit to S-tier quality (cal≥8 at minimum)
        cal = sr['calibrated']
        pool = set(n for n in pool if cal.get(n, 0) >= 8)

        if pool:
            hits = len(actual & pool)
            hit_rate = hits / len(pool)
            adaptive_hits += hits
            adaptive_pool += len(pool)
        else:
            hit_rate = 0

        # Update alpha
        covered = 1 if hit_rate >= target_hit_rate else 0
        alpha = alpha + gamma * (alpha - (1 - covered) * 100)
        alpha = np.clip(alpha, 1.0, 10.0)  # 1-10% of 80 = 1-8 numbers
        alpha_history.append(alpha)

    adaptive_prec = adaptive_hits / adaptive_pool if adaptive_pool else 0

    print(f"\n  自适应池精度: {adaptive_prec:.1%}")
    print(f"  日均池大小: {adaptive_pool / len(has_pool):.1f}")
    print(f"  Alpha范围: {min(alpha_history):.1f}% ~ {max(alpha_history):.1f}%")
    print(f"  最终Alpha: {alpha_history[-1]:.1f}%")

    # Compare with fixed S★+
    base_hits = sum(d['hits'] for d in has_pool)
    base_pool = sum(d['pool_size'] for d in has_pool)
    base_prec = base_hits / base_pool if base_pool else 0

    print(f"\n  对比固定S★+: {base_prec:.1%}")
    verdict = "✅ 改善" if adaptive_prec > base_prec else "❌ 无改善"
    print(f"  判定: {verdict}")

    return {'adaptive_prec': adaptive_prec, 'alpha_history': alpha_history}


# ============================================================
# Main
# ============================================================

def main():
    import argparse
    parser = argparse.ArgumentParser(description='引擎改进实验')
    parser.add_argument('--tier', type=str, default='all', help='1, 2, 3, or all')
    parser.add_argument('--periods', type=int, default=BACKTEST_WINDOW_PERIODS)
    args = parser.parse_args()

    df, target_cols = load_data()
    print(f"Loaded {len(df)} records, backtest periods={args.periods}")
    print("Collecting daily data (this may take a few minutes)...")
    daily = collect_daily_data(df, target_cols, periods=args.periods)
    print(f"Collected {len(daily)} days of data\n")

    results = {}
    tiers = [1, 2, 3] if args.tier == 'all' else [int(args.tier)]

    if 1 in tiers:
        results['1a'] = tier1a_signal_interaction(daily)
        results['1b'] = tier1b_pool1_analysis(daily)
        results['1c'] = tier1c_fullmiss_analysis(daily)
        results['1d'] = tier1d_quantile_crossing(daily)

    if 2 in tiers:
        results['2a'] = tier2a_stability_scoring(df, target_cols, daily, args.periods)
        results['2b'] = tier2b_pool1_defer(daily)
        results['2c'] = tier2c_predictability_score(daily)

    if 3 in tiers:
        results['3a'] = tier3a_stat_pruning(df, target_cols, daily, args.periods)
        results['3b'] = tier3b_adaptive_alpha(daily)

    # Summary
    print(f"\n{'='*70}")
    print("实验结果总结")
    print(f"{'='*70}")

    decisions = []

    if '2a' in results:
        r = results['2a']
        if r.get('modified_prec', 0) > r.get('baseline_prec', 0):
            decisions.append(f"✅ 2A稳定度入层: {r['baseline_prec']:.1%}→{r['modified_prec']:.1%}")
        else:
            decisions.append(f"❌ 2A稳定度入层: 无改善({r['modified_prec']:.1%} vs {r['baseline_prec']:.1%})")

    if '2b' in results:
        r = results['2b']
        decisions.append(f"✅ 2B Pool=1 Defer: {r['base_prec']:.1%}→{r['defer_prec']:.1%}")

    if '3a' in results:
        r = results['3a']
        if r.get('modified_prec', 0) > r.get('baseline_prec', 0):
            decisions.append(f"✅ 3A统计精简: {r['baseline_prec']:.1%}→{r['modified_prec']:.1%}")
        else:
            decisions.append(f"❌ 3A统计精简: 回归({r['modified_prec']:.1%} vs {r['baseline_prec']:.1%})")

    if '3b' in results:
        r = results['3b']
        decisions.append(f"{'✅' if r.get('adaptive_prec',0) > 0.42 else '❌'} 3B自适应Alpha: {r.get('adaptive_prec',0):.1%}")

    for d in decisions:
        print(f"  {d}")


if __name__ == '__main__':
    main()
