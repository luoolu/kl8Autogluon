#!/usr/bin/env python3
"""
E1 深度分析: 稀疏信号fold分析 + 全引擎集成测试
==============================================
Phase 1结果中CM_q0.6_ge8(45.3%, p=0.001)未通过3-fold CV。
原因可能是43天分3-fold后每fold仅~14天, 方差大。
本脚本:
1. 分析CM_q0.6_ge8的fold-by-fold表现
2. 分析CQ_RT_ge8 (p=0.007, 167天)的CV表现
3. 在全引擎中A/B测试新旧信号配置
4. 提出具体的引擎更新建议
"""

import os
import sys
import json
import pandas as pd
import numpy as np
from pathlib import Path
from collections import Counter, defaultdict
from scipy import stats as sp_stats

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

DATA_FILE = PROJECT_ROOT / "Data" / "kl8_data.csv"
PRED_DIR = PROJECT_ROOT / "Forecasted" / "kl8"

from experiments.e1_signal_recalibration import (
    load_draw_data, get_actual_set, load_predictions,
    compute_all_cm_signals, compute_all_cq_signals,
    compute_exact_p_value, SignalRecord, get_valid_dates,
)


def analyze_sparse_signal(dates, df, target_cols, signal_name, signal_func):
    """Detailed fold-by-fold analysis for a sparse signal."""
    print(f"\n--- {signal_name} 详细分析 ---")

    # Collect all records
    records = []
    for date_str in dates:
        actual = get_actual_set(df, target_cols, date_str)
        pred = load_predictions(date_str)
        if actual is None or pred is None:
            continue
        sig_nums = signal_func(pred, date_str)
        if sig_nums:
            hits = len(actual & sig_nums)
            records.append({
                'date': date_str,
                'pool': len(sig_nums),
                'hits': hits,
                'prec': hits / len(sig_nums),
                'nums': sorted(sig_nums),
            })

    if not records:
        print("  无记录")
        return None

    total_pool = sum(r['pool'] for r in records)
    total_hits = sum(r['hits'] for r in records)
    overall_prec = total_hits / total_pool if total_pool else 0

    print(f"  总体: {len(records)}天活跃, 均池{total_pool/len(records):.1f}, "
          f"精度={overall_prec:.1%}")

    # 3-fold analysis
    n = len(records)
    fold_size = n // 3
    print(f"\n  3-fold (按触发日期分):")
    for fi in range(3):
        start = fi * fold_size
        end = start + fold_size if fi < 2 else n
        fold = records[start:end]
        fp = sum(r['pool'] for r in fold)
        fh = sum(r['hits'] for r in fold)
        fprec = fh / fp if fp else 0
        fold_sr = [SignalRecord(r['date'], r['pool'], r['hits'], r['prec']) for r in fold]
        fp_val = compute_exact_p_value(fold_sr)
        print(f"    Fold {fi+1}: {len(fold)}天, 精度={fprec:.1%}, p={fp_val:.4f} "
              f"({fold[0]['date']}~{fold[-1]['date']})")

    # 2-fold (half-half) analysis
    mid = n // 2
    for label, half in [("前半", records[:mid]), ("后半", records[mid:])]:
        hp = sum(r['pool'] for r in half)
        hh = sum(r['hits'] for r in half)
        hprec = hh / hp if hp else 0
        half_sr = [SignalRecord(r['date'], r['pool'], r['hits'], r['prec']) for r in half]
        hp_val = compute_exact_p_value(half_sr)
        print(f"  {label}: {len(half)}天, 精度={hprec:.1%}, p={hp_val:.4f}")

    # Monthly breakdown
    print(f"\n  月度分布:")
    monthly = defaultdict(list)
    for r in records:
        month = r['date'][:7]
        monthly[month].append(r)
    for month in sorted(monthly):
        recs = monthly[month]
        mp = sum(r['pool'] for r in recs)
        mh = sum(r['hits'] for r in recs)
        mprec = mh / mp if mp else 0
        print(f"    {month}: {len(recs)}天, 精度={mprec:.1%}")

    return records


def full_engine_ab_test(dates, df, target_cols):
    """A/B test: current v5.0.0 signals vs proposed new configuration.

    Tests the full scoring pipeline impact, not just individual signals.
    """
    print(f"\n{'='*60}")
    print(f"全引擎A/B测试 ({len(dates)}天)")
    print(f"{'='*60}")

    # Import engine functions
    from Tools.accuracy_first_engine import (
        compute_cross_model_signals, compute_cross_quantile_signals,
        compute_convergence_signals, compute_enhanced_stat_signals,
        compute_day_delta_signals, normalize_rank_scores,
        get_model_weight, find_signal_match,
    )
    from Tools.accuracy_first_engine import load_predictions_raw

    # Config A: current v5.0.0
    config_a = {
        'CM_q0.6_ge8': +10.0,
        'CQ_RecursiveTabular_ge9': +2.8,
        'CM_q0.8_ge3': +0.4,
        'OVERDUE_ge8': +1.1,
        'HOT_ge4': -1.3,
    }

    # Config B: updated based on E1 findings
    # - Keep CM_q0.6_ge8 (still p=0.001, but note it could be sparse)
    # - Keep CQ_RecursiveTabular_ge9 (cross-validated stable)
    # - Add CQ_RecursiveTabular_ge8 (p=0.007, 167 days, more coverage)
    # - Remove CM_q0.8_ge3 (p=0.111, lost significance)
    # - Keep OVERDUE_ge8 with reduced weight (p=0.098, borderline)
    # - Remove HOT_ge4 (24.3%, BELOW baseline)
    config_b = {
        'CM_q0.6_ge8': +10.0,
        'CQ_RecursiveTabular_ge9': +2.8,
        'CQ_RecursiveTabular_ge8': +1.5,
        'OVERDUE_ge8': +0.5,
    }

    # Config C: conservative (only cross-validated signals)
    config_c = {
        'CM_q0.6_ge8': +10.0,
        'CQ_RecursiveTabular_ge9': +2.8,
    }

    configs = {'A_v500': config_a, 'B_updated': config_b, 'C_minimal': config_c}

    for config_name, signals in configs.items():
        print(f"\n  --- Config {config_name} ---")
        for sig, w in sorted(signals.items(), key=lambda x: -abs(x[1])):
            print(f"    {sig}: {w:+.1f}")

    # Run backtest for each config
    results = {}
    for config_name, cal_signals in configs.items():
        strat_records = defaultdict(list)
        eligible = 0

        for di, date_str in enumerate(dates):
            actual = get_actual_set(df, target_cols, date_str)
            pred_raw = load_predictions_raw(date_str)
            if actual is None or pred_raw is None:
                continue

            train_df = df[df['date'] < pd.Timestamp(date_str)]
            if len(train_df) < 100:
                continue
            eligible += 1

            # ---- Compute signals ----
            cm_signals, weighted_consensus = compute_cross_model_signals(pred_raw)
            cq_signals = compute_cross_quantile_signals(pred_raw)
            stat_scores, stat_details, stat_raw = compute_enhanced_stat_signals(
                train_df, target_cols, date_str)

            all_signals = {}
            all_signals.update(cm_signals)
            all_signals.update(cq_signals)

            overdue = stat_raw.get('overdue', {})
            all_signals['OVERDUE_ge8'] = {n for n, gap in overdue.items() if gap >= 8}
            freq = stat_raw.get('freq', {})
            hot_10 = freq.get(10, Counter())
            all_signals['HOT_ge4'] = {n for n, c in hot_10.items() if c >= 4}

            # ---- Calibrated scores ----
            calibrated_scores = defaultdict(float)
            for signal_key, weight in cal_signals.items():
                matched_key = find_signal_match(signal_key, all_signals)
                if matched_key and isinstance(all_signals.get(matched_key), set):
                    for n in all_signals[matched_key]:
                        calibrated_scores[n] += weight

            # ---- Weighted consensus ----
            weighted_scores = defaultdict(float)
            for q in ['0.8', 'mean', '0.5']:
                if q in weighted_consensus:
                    for n, w in weighted_consensus[q].items():
                        weighted_scores[n] += w

            # ---- Convergence ----
            convergence = compute_convergence_signals(pred_raw)

            # ---- Delta ----
            delta_scores, _ = compute_day_delta_signals(date_str)
            delta_map = delta_scores if delta_scores else {}

            # ---- Fuse ----
            cal_norm = normalize_rank_scores(calibrated_scores)
            wt_norm = normalize_rank_scores(weighted_scores)
            conv_norm = normalize_rank_scores(convergence)
            stat_norm = normalize_rank_scores(stat_scores)
            delta_norm = normalize_rank_scores(delta_map)

            final = {}
            for n in range(1, 81):
                final[n] = (
                    cal_norm[n] * 40 +
                    wt_norm[n] * 17 +
                    conv_norm[n] * 10 +
                    stat_norm[n] * 18 +
                    delta_norm[n] * 15
                )

            sorted_final = sorted(final.items(), key=lambda x: -x[1])

            # ---- Evaluate Top-N strategies ----
            for top_n in [5, 10, 15, 20]:
                top_nums = set(n for n, _ in sorted_final[:top_n])
                hits = len(actual & top_nums)
                strat_records[f'Top-{top_n}'].append({
                    'pool': top_n, 'hits': hits,
                    'prec': hits / top_n,
                })

            # ---- S-tier: cal >= 8 AND 2+ confirmations ----
            top20_cal = set(n for n, _ in sorted(calibrated_scores.items(), key=lambda x: -x[1])[:20])
            top20_wt = set(n for n, _ in sorted(weighted_scores.items(), key=lambda x: -x[1])[:20])
            top20_stat = set(n for n, _ in sorted(stat_scores.items(), key=lambda x: -x[1])[:20])
            top20_delta = set(n for n, _ in sorted(delta_map.items(), key=lambda x: -x[1])[:20]) if delta_map else set()

            for n in range(1, 81):
                dims = sum([
                    n in top20_cal, n in top20_wt,
                    n in top20_delta, n in top20_stat,
                ])
                if calibrated_scores.get(n, 0) >= 8 and dims >= 2:
                    # S-tier number
                    pass  # handled below

            s_nums = set(n for n in range(1, 81)
                        if calibrated_scores.get(n, 0) >= 8
                        and sum([n in top20_cal, n in top20_wt,
                                n in top20_delta, n in top20_stat]) >= 2)
            if s_nums:
                hits = len(actual & s_nums)
                strat_records['S级'].append({
                    'pool': len(s_nums), 'hits': hits,
                    'prec': hits / len(s_nums),
                })

        # Summarize
        results[config_name] = {}
        for strat, recs in strat_records.items():
            tp = sum(r['pool'] for r in recs)
            th = sum(r['hits'] for r in recs)
            prec = th / tp if tp else 0
            sr = [SignalRecord('', r['pool'], r['hits'], r['prec']) for r in recs]
            pval = compute_exact_p_value(sr)
            results[config_name][strat] = {
                'days': len(recs),
                'precision': prec,
                'p_value': pval,
                'total_hits': th,
                'total_pool': tp,
            }

    # Print comparison table
    strategies = ['Top-5', 'Top-10', 'Top-15', 'Top-20', 'S级']
    print(f"\n  {'策略':<8}", end='')
    for config_name in configs:
        print(f"  {config_name:>15}", end='')
    print()
    print(f"  {'-'*8}", end='')
    for _ in configs:
        print(f"  {'-'*15}", end='')
    print()

    for strat in strategies:
        print(f"  {strat:<8}", end='')
        for config_name in configs:
            r = results[config_name].get(strat, {})
            prec = r.get('precision', 0)
            pval = r.get('p_value', 1)
            sig = "***" if pval < 0.001 else "**" if pval < 0.01 else "*" if pval < 0.05 else ""
            print(f"  {prec:>6.1%} p={pval:.3f}{sig:>4}", end='')
        print()

    # Fold-by-fold for each config
    print(f"\n  --- 3-fold稳定性 (Top-5) ---")
    n = len(dates)
    fold_size = n // 3
    folds = [dates[:fold_size], dates[fold_size:2*fold_size], dates[2*fold_size:]]

    for config_name, cal_signals in configs.items():
        fold_precs = []
        for fi, fold_dates in enumerate(folds):
            fold_records = []
            for date_str in fold_dates:
                actual = get_actual_set(df, target_cols, date_str)
                pred_raw = load_predictions_raw(date_str)
                if actual is None or pred_raw is None:
                    continue
                train_df = df[df['date'] < pd.Timestamp(date_str)]
                if len(train_df) < 100:
                    continue

                cm_signals, weighted_consensus = compute_cross_model_signals(pred_raw)
                cq_signals = compute_cross_quantile_signals(pred_raw)
                stat_scores, _, stat_raw = compute_enhanced_stat_signals(
                    train_df, target_cols, date_str)

                all_sigs = {}
                all_sigs.update(cm_signals)
                all_sigs.update(cq_signals)
                overdue = stat_raw.get('overdue', {})
                all_sigs['OVERDUE_ge8'] = {n for n, gap in overdue.items() if gap >= 8}
                freq = stat_raw.get('freq', {})
                hot_10 = freq.get(10, Counter())
                all_sigs['HOT_ge4'] = {n for n, c in hot_10.items() if c >= 4}

                cal_scores = defaultdict(float)
                for sig_key, weight in cal_signals.items():
                    mk = find_signal_match(sig_key, all_sigs)
                    if mk and isinstance(all_sigs.get(mk), set):
                        for num in all_sigs[mk]:
                            cal_scores[num] += weight

                wt_scores = defaultdict(float)
                for q in ['0.8', 'mean', '0.5']:
                    if q in weighted_consensus:
                        for num, w in weighted_consensus[q].items():
                            wt_scores[num] += w

                conv = compute_convergence_signals(pred_raw)
                delta, _ = compute_day_delta_signals(date_str)
                dm = delta if delta else {}

                cn = normalize_rank_scores(cal_scores)
                wn = normalize_rank_scores(wt_scores)
                cvn = normalize_rank_scores(conv)
                sn = normalize_rank_scores(stat_scores)
                dn = normalize_rank_scores(dm)

                final = {}
                for num in range(1, 81):
                    final[num] = cn[num]*40 + wn[num]*17 + cvn[num]*10 + sn[num]*18 + dn[num]*15

                top5 = sorted(final.items(), key=lambda x: -x[1])[:5]
                top5_set = set(num for num, _ in top5)
                hits = len(actual & top5_set)
                fold_records.append(hits / 5)

            fold_prec = np.mean(fold_records) if fold_records else 0
            fold_precs.append(fold_prec)

        mean_p = np.mean(fold_precs)
        std_p = np.std(fold_precs)
        print(f"  {config_name}: {[f'{p:.1%}' for p in fold_precs]} "
              f"mean={mean_p:.1%} ±{std_p:.1%}")

    return results


def main():
    df, target_cols = load_draw_data()
    dates = get_valid_dates(min_models=9)
    print(f"有效日期: {len(dates)} ({dates[0]} ~ {dates[-1]})")

    # 1. CM_q0.6_ge8 deep analysis
    def get_cm_q06_ge8(pred, date_str):
        cm = compute_all_cm_signals(pred)
        return cm.get('CM_q0.6_ge8')

    analyze_sparse_signal(dates, df, target_cols, "CM_q0.6_ge8", get_cm_q06_ge8)

    # 2. CQ_RecursiveTabular_ge8 analysis
    def get_cq_rt_ge8(pred, date_str):
        cq = compute_all_cq_signals(pred)
        return cq.get('CQ_RecursiveTabular_ge8')

    analyze_sparse_signal(dates, df, target_cols, "CQ_RecursiveTabular_ge8", get_cq_rt_ge8)

    # 3. CQ_RecursiveTabular_ge9 analysis
    def get_cq_rt_ge9(pred, date_str):
        cq = compute_all_cq_signals(pred)
        return cq.get('CQ_RecursiveTabular_ge9')

    analyze_sparse_signal(dates, df, target_cols, "CQ_RecursiveTabular_ge9", get_cq_rt_ge9)

    # 4. CM_q0.8_ge3 analysis (suspected decay)
    def get_cm_q08_ge3(pred, date_str):
        cm = compute_all_cm_signals(pred)
        return cm.get('CM_q0.8_ge3')

    analyze_sparse_signal(dates, df, target_cols, "CM_q0.8_ge3", get_cm_q08_ge3)

    # 5. HOT_ge4 analysis (suspected harmful)
    print(f"\n--- HOT_ge4 检查 ---")
    print(f"  Phase 1显示: 24.3% (p=0.875) — 低于25%基线, 有害")

    # 6. Full engine A/B test
    ab_results = full_engine_ab_test(dates, df, target_cols)

    # Save results
    output_dir = PROJECT_ROOT / "experiments" / "e1_signal_recalibration_results"
    with open(output_dir / "deep_analysis.json", 'w') as f:
        json.dump(ab_results, f, indent=2, default=str)
    print(f"\n结果已保存: {output_dir / 'deep_analysis.json'}")


if __name__ == '__main__':
    main()
