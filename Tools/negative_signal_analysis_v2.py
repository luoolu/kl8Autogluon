#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
KL8 Negative Signal / Avoid List Analysis v2

Refined thresholds based on actual stability distribution:
- Stability ranges 3-38 across 100 days, median ~21
- Bottom quintile: stab <= 16 (~10% of numbers)
- Sweet spot for "avoid": stab <= 18 (~22% of numbers)

Tests both negative filters and exclusion-boost for S★/S★+.
"""

import os
import sys
import numpy as np
import pandas as pd
from pathlib import Path
from collections import Counter, defaultdict
from scipy import stats as sp_stats

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from Tools.accuracy_first_engine import (
    load_data, get_actual, load_predictions_raw, hybrid_scoring,
    select_accuracy_first, compute_prediction_stability,
    compute_exact_hit_p_value, PRED_DIR, normalize_rank_scores,
)
from kl8Forecasting.backtest_window import resolve_backtest_dates

BASELINE = 0.25


def compute_neg_p_value(records):
    """Lower-tail p-value under hypergeometric null."""
    active = [r for r in records if r.get("pool", 0) > 0]
    if not active:
        return 1.0
    total_hits = sum(r["hits"] for r in active)
    dist = np.array([1.0])
    for r in active:
        pool = int(r["pool"])
        support = np.arange(0, pool + 1)
        pmf = sp_stats.hypergeom.pmf(support, 80, 20, pool)
        pmf = pmf / pmf.sum()
        dist = np.convolve(dist, pmf)
    return float(np.clip(dist[:int(total_hits) + 1].sum(), 0.0, 1.0))


def summarize(records, label, eligible_days):
    if not records:
        return None
    pools = [r["pool"] for r in records]
    hits = [r["hits"] for r in records]
    total_pool = sum(pools)
    total_hits = sum(hits)
    prec = total_hits / total_pool if total_pool else 0
    avg_pool = np.mean(pools) if pools else 0
    expected = total_pool * BASELINE
    p_lower = compute_neg_p_value(records)
    p_upper = compute_exact_hit_p_value(records)
    return {
        "label": label, "days": len(records), "eligible": eligible_days,
        "coverage": len(records) / eligible_days if eligible_days else 0,
        "avg_pool": avg_pool, "total_pool": total_pool,
        "total_hits": total_hits, "expected": expected,
        "precision": prec, "lift_pp": (prec - BASELINE) * 100,
        "p_lower": p_lower, "p_upper": p_upper,
    }


def print_table(summaries):
    print(f"\n{'Strategy':<45} {'Days':>5} {'Cover':>6} {'AvgP':>5} {'TotP':>6} "
          f"{'Hits':>5} {'Exp':>6} {'Rate':>7} {'Lift':>8} {'p_low':>9} {'p_up':>9} {'Sig':>4}")
    print("-" * 130)
    for s in summaries:
        if s is None:
            continue
        sig = ""
        if s["precision"] < BASELINE:
            sig = "***" if s["p_lower"] < 0.001 else "**" if s["p_lower"] < 0.01 else "*" if s["p_lower"] < 0.05 else ""
        elif s["precision"] > BASELINE:
            sig = "+++" if s["p_upper"] < 0.001 else "++" if s["p_upper"] < 0.01 else "+" if s["p_upper"] < 0.05 else ""
        print(f"  {s['label']:<43} {s['days']:>5} {s['coverage']:>6.0%} {s['avg_pool']:>5.1f} "
              f"{s['total_pool']:>6} {s['total_hits']:>5} {s['expected']:>6.1f} "
              f"{s['precision']:>7.1%} {s['lift_pp']:>+7.1f}pp "
              f"{s['p_lower']:>9.5f} {s['p_upper']:>9.5f} {sig:>4}")


def make_record(nums, actual):
    if not nums:
        return None
    h = len(actual & nums)
    return {"pool": len(nums), "hits": h, "prec": h / len(nums)}


def main():
    print("=" * 80)
    print("KL8 Negative Signal Analysis v2 (refined stability thresholds)")
    print("=" * 80)

    df, target_cols = load_data()
    test_dates = resolve_backtest_dates(df[['date']], periods=100)
    print(f"Backtest: {test_dates[0]} to {test_dates[-1]}, {len(test_dates)} dates")

    R = defaultdict(list)
    eligible_days = 0

    for i, date_str in enumerate(test_dates):
        actual = get_actual(df, target_cols, date_str)
        if actual is None:
            continue
        pred_raw = load_predictions_raw(date_str)
        if pred_raw is None:
            continue
        train_df = df[df['date'] < pd.Timestamp(date_str)]
        if len(train_df) < 100:
            continue
        eligible_days += 1

        sr = hybrid_scoring(pred_raw, train_df, target_cols, date_str)
        sel = select_accuracy_first(sr)

        cal = sr['calibrated']
        conv = sr['convergence']
        confirms = sr['confirmations']
        final = sr['final']
        neg_nums = sr['neg_nums']
        stab = sr['pred_stability']
        q_slopes = sr.get('q_slopes', {})
        delta = sr.get('delta', {})

        sorted_final = sel['all_sorted']
        sorted_cal = sorted(cal.items(), key=lambda x: x[1])

        # Percentiles for the day
        stab_arr = np.array([stab.get(n, 0) for n in range(1, 81)])
        cal_arr = np.array([cal.get(n, 0) for n in range(1, 81)])
        conv_arr = np.array([conv.get(n, 0) for n in range(1, 81)])
        final_arr = np.array([final.get(n, 0) for n in range(1, 81)])

        stab_q20 = np.percentile(stab_arr, 20)
        stab_q10 = np.percentile(stab_arr, 10)
        cal_q20 = np.percentile(cal_arr, 20)
        cal_q10 = np.percentile(cal_arr, 10)
        conv_q20 = np.percentile(conv_arr, 20)

        # ================================================================
        # SECTION 1: STABILITY-BASED NEGATIVE FILTERS
        # ================================================================
        for thresh_pct, label_suffix in [(10, 'Q10'), (20, 'Q20'), (30, 'Q30')]:
            thresh = np.percentile(stab_arr, thresh_pct)
            nums = {n for n in range(1, 81) if stab.get(n, 0) <= thresh}
            r = make_record(nums, actual)
            if r: R[f'stab<=P{thresh_pct}'].append(r)

        # Fixed stability thresholds
        for thresh in [14, 16, 18, 20]:
            nums = {n for n in range(1, 81) if stab.get(n, 0) <= thresh}
            r = make_record(nums, actual)
            if r: R[f'stab<={thresh}'].append(r)

        # ================================================================
        # SECTION 2: CALIBRATION-BASED NEGATIVE FILTERS
        # ================================================================
        for thresh_pct in [10, 20, 30]:
            thresh = np.percentile(cal_arr, thresh_pct)
            nums = {n for n in range(1, 81) if cal.get(n, 0) <= thresh}
            r = make_record(nums, actual)
            if r: R[f'cal<=P{thresh_pct}'].append(r)

        cal_neg = {n for n in range(1, 81) if cal.get(n, 0) < 0}
        r = make_record(cal_neg, actual)
        if r: R['cal<0'].append(r)

        cal_neg5 = {n for n in range(1, 81) if cal.get(n, 0) < -5}
        r = make_record(cal_neg5, actual)
        if r: R['cal<-5'].append(r)

        # ================================================================
        # SECTION 3: BOTTOM-N BY FINAL/CAL/STAB
        # ================================================================
        for k in [5, 10, 15, 20]:
            bot_final = set(n for n, _ in sorted_final[-k:])
            r = make_record(bot_final, actual)
            if r: R[f'bot{k}_final'].append(r)

            bot_cal = set(n for n, _ in sorted_cal[:k])
            r = make_record(bot_cal, actual)
            if r: R[f'bot{k}_cal'].append(r)

            stab_sorted = sorted(stab.items(), key=lambda x: x[1])
            bot_stab = set(n for n, _ in stab_sorted[:k])
            r = make_record(bot_stab, actual)
            if r: R[f'bot{k}_stab'].append(r)

        # ================================================================
        # SECTION 4: CONFIRMATION AND CONVERGENCE
        # ================================================================
        conf0 = {n for n in range(1, 81) if confirms.get(n, 0) == 0}
        r = make_record(conf0, actual)
        if r: R['conf=0'].append(r)

        conv_zero = {n for n in range(1, 81) if conv.get(n, 0) == 0}
        r = make_record(conv_zero, actual)
        if r: R['conv=0'].append(r)

        # Low convergence AND low stability (percentile-based)
        low_conv_low_stab = {n for n in range(1, 81)
                             if conv.get(n, 0) <= conv_q20 and stab.get(n, 0) <= stab_q20}
        r = make_record(low_conv_low_stab, actual)
        if r: R['conv<=P20+stab<=P20'].append(r)

        # ================================================================
        # SECTION 5: ENGINE SIGNALS
        # ================================================================
        r = make_record(neg_nums, actual)
        if r: R['neg_signal_set'].append(r)

        avoid = set(sel['avoid'])
        r = make_record(avoid, actual)
        if r: R['avoid_list'].append(r)

        # ================================================================
        # SECTION 6: MULTI-SIGNAL INTERSECTIONS
        # ================================================================
        # neg AND cal<0
        r = make_record(neg_nums & cal_neg, actual)
        if r: R['neg+cal<0'].append(r)

        # neg AND low stability (percentile-based)
        low_stab_p20 = {n for n in range(1, 81) if stab.get(n, 0) <= stab_q20}
        r = make_record(neg_nums & low_stab_p20, actual)
        if r: R['neg+stab<=P20'].append(r)

        # cal<0 AND conf=0
        r = make_record(cal_neg & conf0, actual)
        if r: R['cal<0+conf=0'].append(r)

        # cal<0 AND low stability
        r = make_record(cal_neg & low_stab_p20, actual)
        if r: R['cal<0+stab<=P20'].append(r)

        # bot10_final AND conf=0
        bot10f = set(n for n, _ in sorted_final[-10:])
        r = make_record(bot10f & conf0, actual)
        if r: R['bot10f+conf=0'].append(r)

        # Triple: cal<0 + conf=0 + low_stab
        r = make_record(cal_neg & conf0 & low_stab_p20, actual)
        if r: R['cal<0+conf=0+stab<=P20'].append(r)

        # cal<=P10 + stab<=P10 (extreme bottom on both)
        extreme_bot = {n for n in range(1, 81)
                       if cal.get(n, 0) <= cal_q10 and stab.get(n, 0) <= stab_q10}
        r = make_record(extreme_bot, actual)
        if r: R['cal<=P10+stab<=P10'].append(r)

        # ================================================================
        # SECTION 7: SLOPE/DELTA NEGATIVE
        # ================================================================
        # Positive slope (rising predictions) + negative calibration = unreliable rise
        pos_slope_neg_cal = {n for n in range(1, 81)
                             if q_slopes.get(n, 0) > 0 and cal.get(n, 0) < 0}
        r = make_record(pos_slope_neg_cal, actual)
        if r: R['slope>0+cal<0'].append(r)

        # Negative delta (declining day-over-day) + low cal
        if delta:
            neg_delta_low_cal = {n for n in range(1, 81)
                                 if delta.get(n, 0) < 0 and cal.get(n, 0) < 0}
            r = make_record(neg_delta_low_cal, actual)
            if r: R['delta<0+cal<0'].append(r)

            # Bottom-20 by delta
            sorted_delta = sorted(delta.items(), key=lambda x: x[1])
            bot20_delta = set(n for n, _ in sorted_delta[:20])
            r = make_record(bot20_delta, actual)
            if r: R['bot20_delta'].append(r)

        # ================================================================
        # SECTION 8: QUANTILE DISPERSION ANALYSIS
        # ================================================================
        # Per-number: count how many quantile-levels have >= 3 models predicting it
        # Low spread = models agree it should NOT be included
        q_spread = {}
        for n in range(1, 81):
            q_model_counts = defaultdict(int)
            for m in pred_raw:
                for q_str in pred_raw[m]:
                    if n in pred_raw[m][q_str]['set']:
                        q_model_counts[q_str] += 1
            q_spread[n] = sum(1 for q, c in q_model_counts.items() if c >= 3)

        # Spread = 0: no quantile has >= 3 models agreeing
        spread0 = {n for n in range(1, 81) if q_spread[n] == 0}
        r = make_record(spread0, actual)
        if r: R['spread=0'].append(r)

        spread_le1 = {n for n in range(1, 81) if q_spread[n] <= 1}
        r = make_record(spread_le1, actual)
        if r: R['spread<=1'].append(r)

        spread_le2 = {n for n in range(1, 81) if q_spread[n] <= 2}
        r = make_record(spread_le2, actual)
        if r: R['spread<=2'].append(r)

        # ================================================================
        # SECTION 9: S★/S★+ EXCLUSION BOOST
        # ================================================================
        s_star = set(n for n, _, _, _ in sel.get('S_star', []))
        s_star_supp = set(n for n, _, _, _ in sel.get('S_star_supplement', []))
        s_star_plus = s_star | s_star_supp

        r = make_record(s_star, actual)
        if r: R['S★_raw'].append(r)

        r = make_record(s_star_plus, actual)
        if r: R['S★+_raw'].append(r)

        # S★ excluding low stability percentile
        r = make_record(s_star - low_stab_p20, actual)
        if r: R['S★_excl_stab<=P20'].append(r)

        # S★+ excluding bot20_stability
        stab_sorted = sorted(stab.items(), key=lambda x: x[1])
        bot20_stab_set = set(n for n, _ in stab_sorted[:20])
        r = make_record(s_star_plus - bot20_stab_set, actual)
        if r: R['S★+_excl_bot20stab'].append(r)

        # S★+ excluding spread<=1
        r = make_record(s_star_plus - spread_le1, actual)
        if r: R['S★+_excl_spread<=1'].append(r)

        # S★+ excluding conf=0
        r = make_record(s_star_plus - conf0, actual)
        if r: R['S★+_excl_conf=0'].append(r)

        # S★ with stab in sweet spot [20-29]
        s_star_sweet = {n for n in s_star if 20 <= stab.get(n, 0) <= 29}
        r = make_record(s_star_sweet, actual)
        if r: R['S★_stab[20-29]'].append(r)

        # S★+ with stab in sweet spot [20-29]
        s_star_plus_sweet = {n for n in s_star_plus if 20 <= stab.get(n, 0) <= 29}
        r = make_record(s_star_plus_sweet, actual)
        if r: R['S★+_stab[20-29]'].append(r)

        if (i + 1) % 25 == 0:
            print(f"  Processed {i+1}/{len(test_dates)} dates...")

    print(f"\nEligible days: {eligible_days}")

    # ================================================================
    # RESULTS
    # ================================================================
    print("\n" + "=" * 80)
    print("PART A: STABILITY-BASED NEGATIVE FILTERS")
    print("=" * 80)
    keys = [('stab<=P10', 'Stability <= P10 (bottom 10%)'),
            ('stab<=P20', 'Stability <= P20 (bottom 20%)'),
            ('stab<=P30', 'Stability <= P30 (bottom 30%)'),
            ('stab<=14', 'Stability <= 14'),
            ('stab<=16', 'Stability <= 16'),
            ('stab<=18', 'Stability <= 18'),
            ('stab<=20', 'Stability <= 20')]
    print_table([summarize(R.get(k, []), l, eligible_days) for k, l in keys])

    print("\n" + "=" * 80)
    print("PART B: CALIBRATION-BASED NEGATIVE FILTERS")
    print("=" * 80)
    keys = [('cal<=P10', 'Calibration <= P10'),
            ('cal<=P20', 'Calibration <= P20'),
            ('cal<=P30', 'Calibration <= P30'),
            ('cal<0', 'Calibration < 0'),
            ('cal<-5', 'Calibration < -5')]
    print_table([summarize(R.get(k, []), l, eligible_days) for k, l in keys])

    print("\n" + "=" * 80)
    print("PART C: BOTTOM-N RANKINGS")
    print("=" * 80)
    keys = []
    for metric in ['final', 'cal', 'stab']:
        for k in [5, 10, 15, 20]:
            keys.append((f'bot{k}_{metric}', f'Bottom-{k} by {metric}'))
    print_table([summarize(R.get(k, []), l, eligible_days) for k, l in keys])

    print("\n" + "=" * 80)
    print("PART D: CONFIRMATION / CONVERGENCE / SPREAD")
    print("=" * 80)
    keys = [('conf=0', 'Confirmations = 0'),
            ('conv=0', 'Convergence = 0'),
            ('conv<=P20+stab<=P20', 'Conv<=P20 + Stab<=P20'),
            ('spread=0', 'Spread=0 (no Q has 3+ models)'),
            ('spread<=1', 'Spread<=1'),
            ('spread<=2', 'Spread<=2')]
    print_table([summarize(R.get(k, []), l, eligible_days) for k, l in keys])

    print("\n" + "=" * 80)
    print("PART E: ENGINE SIGNALS & SLOPE/DELTA")
    print("=" * 80)
    keys = [('neg_signal_set', 'Engine neg_nums set'),
            ('avoid_list', 'Engine AVOID list'),
            ('slope>0+cal<0', 'Slope>0 + Cal<0'),
            ('delta<0+cal<0', 'Delta<0 + Cal<0'),
            ('bot20_delta', 'Bottom-20 by delta')]
    print_table([summarize(R.get(k, []), l, eligible_days) for k, l in keys])

    print("\n" + "=" * 80)
    print("PART F: MULTI-SIGNAL INTERSECTIONS")
    print("=" * 80)
    keys = [('neg+cal<0', 'NegSignal + Cal<0'),
            ('neg+stab<=P20', 'NegSignal + Stab<=P20'),
            ('cal<0+conf=0', 'Cal<0 + Conf=0'),
            ('cal<0+stab<=P20', 'Cal<0 + Stab<=P20'),
            ('bot10f+conf=0', 'Bot10Final + Conf=0'),
            ('cal<0+conf=0+stab<=P20', 'Cal<0 + Conf=0 + Stab<=P20'),
            ('cal<=P10+stab<=P10', 'Cal<=P10 + Stab<=P10')]
    print_table([summarize(R.get(k, []), l, eligible_days) for k, l in keys])

    print("\n" + "=" * 80)
    print("PART G: S★/S★+ EXCLUSION BOOST")
    print("=" * 80)
    keys = [('S★_raw', 'S★ baseline'),
            ('S★_excl_stab<=P20', 'S★ EXCL stab<=P20'),
            ('S★_stab[20-29]', 'S★ stab in [20-29] sweet spot'),
            ('S★+_raw', 'S★+ baseline'),
            ('S★+_excl_bot20stab', 'S★+ EXCL bot20_stability'),
            ('S★+_excl_spread<=1', 'S★+ EXCL spread<=1'),
            ('S★+_excl_conf=0', 'S★+ EXCL conf=0'),
            ('S★+_stab[20-29]', 'S★+ stab in [20-29] sweet spot')]
    print_table([summarize(R.get(k, []), l, eligible_days) for k, l in keys])

    # ================================================================
    # GRAND SUMMARY
    # ================================================================
    print("\n" + "=" * 80)
    print("GRAND SUMMARY: ALL FILTERS BELOW 25% (sorted by lift)")
    print("=" * 80)
    all_keys = set(R.keys())
    all_sums = []
    for k in all_keys:
        s = summarize(R[k], k, eligible_days)
        if s and s['precision'] < BASELINE:
            all_sums.append(s)
    all_sums.sort(key=lambda x: x['lift_pp'])
    print_table(all_sums[:30])

    print("\n" + "=" * 80)
    print("GRAND SUMMARY: ALL FILTERS ABOVE 25% (positive strategies, sorted by lift)")
    print("=" * 80)
    above_sums = []
    for k in all_keys:
        s = summarize(R[k], k, eligible_days)
        if s and s['precision'] > BASELINE:
            above_sums.append(s)
    above_sums.sort(key=lambda x: -x['lift_pp'])
    print_table(above_sums[:20])

    # AVOID list consistency
    avoid_recs = R.get('avoid_list', [])
    if avoid_recs:
        precs = [r['prec'] for r in avoid_recs]
        print(f"\n--- AVOID list daily precision ---")
        print(f"  Mean: {np.mean(precs):.1%}, Median: {np.median(precs):.1%}")
        print(f"  StdDev: {np.std(precs):.1%}")
        print(f"  Days <25%: {sum(1 for p in precs if p < 0.25)}/{len(precs)}")
        print(f"  Days >40%: {sum(1 for p in precs if p > 0.40)}/{len(precs)}")

    # Best negative signal candidate
    bot10_cal_s = summarize(R.get('bot10_cal', []), 'bot10_cal', eligible_days)
    if bot10_cal_s:
        print(f"\n--- RECOMMENDED AVOID SIGNAL ---")
        print(f"  Bot-10 by calibration: {bot10_cal_s['precision']:.1%} hit rate, "
              f"p_lower={bot10_cal_s['p_lower']:.5f}")
        cal_p20_s = summarize(R.get('cal<=P20', []), 'cal<=P20', eligible_days)
        if cal_p20_s:
            print(f"  Cal<=P20: {cal_p20_s['precision']:.1%} hit rate, "
                  f"p_lower={cal_p20_s['p_lower']:.5f}")


if __name__ == "__main__":
    main()
