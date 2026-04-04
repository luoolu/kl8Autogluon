#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E16: Calibration Signal & Freshness Deep Analysis
===================================================

6个子实验:
  E16a: 全信号空间扫描 — 发现遗漏信号
  E16b: 现有信号时间稳定性
  E16c: 新鲜度参数优化
  E16d: 信号组合交互效应
  E16e: 号码层面微观分析
  E16f: 新信号类型探索

依赖: e13_shared.py + accuracy_first_engine.py
输出: experiments/e16_results/
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sp_stats

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from experiments.e13_shared import (
    BASELINE, BACKTEST_START, MODELS,
    load_all_grid_data, bonferroni_threshold, binomial_p_value,
    walk_forward_validate, temporal_cv_3fold,
)
from Tools.accuracy_first_engine import (
    load_data, get_actual, load_predictions_raw,
    compute_cross_model_signals, compute_cross_quantile_signals,
    compute_convergence_signals, PRED_DIR, MODEL_QUALITY,
    CALIBRATED_SIGNALS, get_model_weight,
)
from kl8Forecasting.backtest_window import resolve_backtest_dates

RESULTS_DIR = Path(__file__).resolve().parent / "e16_results"
RESULTS_DIR.mkdir(exist_ok=True)


# ── Data Loading ──────────────────────────────────────────────────

def load_signal_data() -> list[dict]:
    """Load all backtest days with signals + actuals."""
    df, target_cols = load_data()
    dates = resolve_backtest_dates(df, start_date=BACKTEST_START)

    results = []
    for date_str in dates:
        actual = get_actual(df, target_cols, date_str)
        pred_raw = load_predictions_raw(date_str)
        if actual is None or pred_raw is None:
            continue

        cm_signals, weighted_consensus = compute_cross_model_signals(pred_raw)
        cq_signals = compute_cross_quantile_signals(pred_raw)

        all_signals = {}
        all_signals.update(cm_signals)
        all_signals.update(cq_signals)

        # Overdue
        train_df = df[df['date'] < date_str]
        last_seen = {}
        for idx, (_, row) in enumerate(train_df.iterrows()):
            for c in target_cols:
                last_seen[int(row[c])] = idx
        total_rows = len(train_df)
        overdue = {n: total_rows - 1 - last_seen.get(n, -1) for n in range(1, 81)}
        all_signals['OVERDUE_ge8'] = {n for n, gap in overdue.items() if gap >= 8}
        all_signals['OVERDUE_ge10'] = {n for n, gap in overdue.items() if gap >= 10}
        all_signals['OVERDUE_ge12'] = {n for n, gap in overdue.items() if gap >= 12}
        all_signals['OVERDUE_ge6'] = {n for n, gap in overdue.items() if gap >= 6}

        # Hot
        freq_10 = Counter()
        for _, row in train_df.tail(10).iterrows():
            for c in target_cols:
                freq_10[int(row[c])] += 1
        all_signals['HOT_ge4'] = {n for n, c in freq_10.items() if c >= 4}
        all_signals['HOT_ge3'] = {n for n, c in freq_10.items() if c >= 3}
        all_signals['HOT_ge5'] = {n for n, c in freq_10.items() if c >= 5}

        # Convergence
        convergence = compute_convergence_signals(pred_raw)
        conv_top10 = {n for n, _ in sorted(convergence.items(), key=lambda x: -x[1])[:10]}
        conv_top20 = {n for n, _ in sorted(convergence.items(), key=lambda x: -x[1])[:20]}
        all_signals['CONV_top10'] = conv_top10
        all_signals['CONV_top20'] = conv_top20

        # Weighted consensus thresholds
        for q, wc in weighted_consensus.items():
            for thresh in [4.0, 5.0, 6.0, 7.0]:
                key = f"WC_q{q}_ge{thresh:.0f}"
                all_signals[key] = {n for n, w in wc.items() if w >= thresh}

        # Recent actuals for freshness
        recent_actuals = {}
        prev_dates = sorted(
            d.name for d in PRED_DIR.iterdir()
            if d.is_dir() and d.name.startswith('2') and d.name < date_str
            and (d / 'predictions.csv').exists()
        )
        for k in range(1, 6):
            combined = set()
            for pd_ in prev_dates[-k:]:
                a = get_actual(df, target_cols, pd_)
                if a:
                    combined |= set(a)
            recent_actuals[k] = combined

        results.append({
            'date': date_str,
            'actual': frozenset(actual),
            'signals': all_signals,
            'weighted_consensus': weighted_consensus,
            'overdue': overdue,
            'pred_raw': pred_raw,
            'recent_actuals': recent_actuals,
            'convergence': convergence,
        })

    return results


def signal_precision(data: list[dict], signal_key: str) -> dict:
    """Compute signal precision across all days."""
    total_pool = 0
    total_hits = 0
    active_days = 0
    daily_rates = []

    for day in data:
        nums = day['signals'].get(signal_key, set())
        if not nums:
            continue
        active_days += 1
        hits = len(nums & day['actual'])
        total_pool += len(nums)
        total_hits += hits
        daily_rates.append(hits / len(nums))

    if total_pool == 0:
        return {'rate': 0, 'p': 1.0, 'active': 0, 'avg_pool': 0, 'total': 0}

    rate = total_hits / total_pool
    p = binomial_p_value(total_hits, total_pool, BASELINE)
    return {
        'rate': float(rate),
        'p': float(p),
        'active': active_days,
        'avg_pool': total_pool / active_days,
        'total': total_pool,
        'hits': total_hits,
    }


def signal_wf_cv(data: list[dict], signal_key: str) -> dict:
    """Walk-forward + 3-fold CV for a signal."""
    n = len(data)
    split = int(n * 0.6)

    def _prec(subset):
        tp, th = 0, 0
        for day in subset:
            nums = day['signals'].get(signal_key, set())
            if nums:
                tp += len(nums)
                th += len(nums & day['actual'])
        return th / tp if tp > 0 else 0

    train_r = _prec(data[:split])
    test_r = _prec(data[split:])

    # 3-fold
    fold_size = n // 3
    folds = [_prec(data[i*fold_size:(i+1)*fold_size]) for i in range(3)]

    return {
        'wf_train': float(train_r),
        'wf_test': float(test_r),
        'wf_drop': float(train_r - test_r),
        'cv_mean': float(np.mean(folds)),
        'cv_std': float(np.std(folds)),
        'cv_min': float(np.min(folds)),
        'cv_folds': [float(f) for f in folds],
    }


# ══════════════════════════════════════════════════════════════════
# E16a: Full Signal Space Scan
# ══════════════════════════════════════════════════════════════════

def exp_16a_signal_scan(data: list[dict]) -> dict:
    """Exhaustive scan of all CM/CQ/OVERDUE/HOT/WC signals."""
    print("\n=== E16a: Full Signal Space Scan ===")

    # Collect all unique signal keys across all days
    all_keys = set()
    for day in data:
        all_keys.update(day['signals'].keys())

    # Filter to interesting patterns
    candidates = sorted(k for k in all_keys
                        if k.startswith(('CM_', 'CQ_', 'OVERDUE_', 'HOT_', 'WC_', 'CONV_')))

    print(f"  Total candidate signals: {len(candidates)}")

    results = []
    for sig_key in candidates:
        prec = signal_precision(data, sig_key)
        if prec['active'] < 10 or prec['total'] < 50:
            continue  # Skip too rare signals

        results.append({
            'signal': sig_key,
            **prec,
        })

    # Sort by precision (descending)
    results.sort(key=lambda x: -x['rate'])
    n_tests = len(results)
    bonf = bonferroni_threshold(max(n_tests, 1))

    print(f"  Testable signals (active>=10, total>=50): {n_tests}")
    print(f"  Bonferroni threshold: p<{bonf:.4f}")
    print()

    # Print top signals
    print(f"  {'Signal':<30s} {'Rate':>6s} {'p-val':>8s} {'Active':>6s} {'Pool':>6s} {'Sig':>5s}")
    print(f"  {'-'*65}")

    significant = []
    for r in results[:40]:
        sig = ""
        if r['p'] < bonf:
            sig = "***B"
            significant.append(r)
        elif r['p'] < 0.01:
            sig = "**"
        elif r['p'] < 0.05:
            sig = "*"
        print(f"  {r['signal']:<30s} {r['rate']:5.3f} {r['p']:8.4f} {r['active']:6d} "
              f"{r['avg_pool']:6.1f} {sig:>5s}")

    # Deep validate top signals with WF + CV
    print(f"\n  Walk-Forward + 3-fold CV for top signals (p<0.05):")
    validated = []
    for r in results:
        if r['p'] >= 0.05:
            continue
        wf = signal_wf_cv(data, r['signal'])
        r.update(wf)
        drop = wf['wf_train'] - wf['wf_test']
        status = "PASS" if wf['wf_test'] > BASELINE and wf['cv_min'] > BASELINE else "FAIL"
        print(f"    {r['signal']:<30s} train={wf['wf_train']:.3f} test={wf['wf_test']:.3f} "
              f"drop={drop:+.3f} CV_min={wf['cv_min']:.3f} [{status}]")
        if status == "PASS":
            validated.append(r)

    print(f"\n  ★ Validated signals (WF_test>25% AND CV_min>25%): {len(validated)}")
    for v in validated:
        is_current = v['signal'] in CALIBRATED_SIGNALS or any(
            v['signal'].startswith(k.split('_')[0] + '_') and v['signal'].endswith(k.split('_')[-1])
            for k in CALIBRATED_SIGNALS
        )
        tag = "[CURRENT]" if is_current else "[NEW!]"
        print(f"    {tag} {v['signal']}: rate={v['rate']:.3f} p={v['p']:.4f} "
              f"WF={v['wf_test']:.3f} CV_min={v['cv_min']:.3f}")

    return {
        'n_candidates': len(candidates),
        'n_testable': n_tests,
        'n_significant_bonf': len(significant),
        'top_signals': results[:20],
        'validated': validated,
    }


# ══════════════════════════════════════════════════════════════════
# E16b: Signal Temporal Stability
# ══════════════════════════════════════════════════════════════════

def exp_16b_stability(data: list[dict]) -> dict:
    """Time stability of active calibrated signals."""
    print("\n=== E16b: Signal Temporal Stability ===")

    active_signals = ['CM_q0.6_ge8', 'CQ_RecursiveTabular_ge9',
                      'CQ_RecursiveTabular_ge8', 'OVERDUE_ge8']

    stability_results = {}
    n_days = len(data)

    for sig_key in active_signals:
        print(f"\n  --- {sig_key} ---")

        # Build daily precision series
        daily_prec = []
        for day in data:
            nums = day['signals'].get(sig_key, set())
            if not nums:
                daily_prec.append(None)
            else:
                hits = len(nums & day['actual'])
                daily_prec.append(hits / len(nums))

        # Rolling window analysis
        windows = {}
        for w in [30, 60, 90]:
            rolling_prec = []
            rolling_p = []
            for i in range(w, n_days):
                subset = data[i-w:i]
                prec = signal_precision(subset, sig_key)
                if prec['active'] >= 3:
                    rolling_prec.append(prec['rate'])
                    rolling_p.append(prec['p'])

            if rolling_prec:
                windows[w] = {
                    'mean': float(np.mean(rolling_prec)),
                    'std': float(np.std(rolling_prec)),
                    'min': float(np.min(rolling_prec)),
                    'max': float(np.max(rolling_prec)),
                    'last': float(rolling_prec[-1]),
                    'trend_slope': float(sp_stats.linregress(
                        range(len(rolling_prec)), rolling_prec).slope) if len(rolling_prec) > 5 else 0,
                }
                print(f"    w={w}: mean={windows[w]['mean']:.3f} last={windows[w]['last']:.3f} "
                      f"slope={windows[w]['trend_slope']:.5f}/day")

        # Half-half comparison
        mid = n_days // 2
        first_half = signal_precision(data[:mid], sig_key)
        second_half = signal_precision(data[mid:], sig_key)
        print(f"    First half: {first_half['rate']:.3f} (p={first_half['p']:.4f})")
        print(f"    Second half: {second_half['rate']:.3f} (p={second_half['p']:.4f})")

        # Degradation assessment
        if second_half['rate'] < first_half['rate'] - 0.03:
            status = "DEGRADING"
        elif second_half['rate'] > first_half['rate'] + 0.03:
            status = "IMPROVING"
        else:
            status = "STABLE"

        print(f"    Status: {status}")

        stability_results[sig_key] = {
            'windows': windows,
            'first_half': {'rate': first_half['rate'], 'p': first_half['p']},
            'second_half': {'rate': second_half['rate'], 'p': second_half['p']},
            'status': status,
        }

    return stability_results


# ══════════════════════════════════════════════════════════════════
# E16c: Freshness Parameter Optimization
# ══════════════════════════════════════════════════════════════════

def exp_16c_freshness(data: list[dict]) -> dict:
    """Optimize D-K freshness parameter."""
    print("\n=== E16c: Freshness Parameter Optimization ===")

    # Test D-1 through D-5 on number-level filtering
    print("\n  --- Number-level freshness (exclude numbers drawn in last K days) ---")
    freshness_results = {}

    for k in range(1, 6):
        # For each day, start with top-20 numbers (from calibrated scores)
        # then filter by freshness
        total_pool = 0
        total_hits = 0
        active_days = 0

        for day in data:
            if k not in day['recent_actuals']:
                continue

            recent = day['recent_actuals'][k]
            # Get ALL numbers from signals as base pool
            base_pool = set()
            for sig_key, weight in CALIBRATED_SIGNALS.items():
                sig_nums = day['signals'].get(sig_key, set())
                if not sig_nums:
                    # Try fuzzy match
                    for alt_key in day['signals']:
                        if sig_key.startswith('CQ_'):
                            parts = sig_key.split('_')
                            if alt_key.startswith('CQ_') and alt_key.endswith(parts[-1]):
                                sig_nums = day['signals'][alt_key]
                                break
                for n in sig_nums:
                    base_pool.add(n)

            if not base_pool:
                continue

            # Apply freshness filter
            filtered = base_pool - recent
            if not filtered:
                continue

            active_days += 1
            hits = len(filtered & day['actual'])
            total_pool += len(filtered)
            total_hits += hits

        if total_pool > 0:
            rate = total_hits / total_pool
            p = binomial_p_value(total_hits, total_pool, BASELINE)
            avg_pool = total_pool / active_days if active_days > 0 else 0
            print(f"  D-{k}: rate={rate:.4f} (lift={rate-BASELINE:+.4f}), "
                  f"avg_pool={avg_pool:.1f}, active={active_days}, p={p:.4f}")
            freshness_results[f'D_{k}'] = {
                'rate': float(rate), 'p': float(p),
                'avg_pool': float(avg_pool), 'active': active_days,
            }

    # Test frequency-based freshness: exclude numbers appearing >= K times in last N days
    print("\n  --- Frequency freshness (exclude freq>=K in last N draws) ---")
    df, target_cols = load_data()
    dates = [d['date'] for d in data]

    for n_days_back, freq_thresh in [(5, 2), (5, 3), (10, 3), (10, 4), (10, 5)]:
        total_pool = 0
        total_hits = 0
        active_count = 0

        for day in data:
            date_str = day['date']
            train_df = df[df['date'] < date_str]
            if len(train_df) < n_days_back:
                continue

            recent_draws = train_df.tail(n_days_back)
            freq = Counter()
            for _, row in recent_draws.iterrows():
                for c in target_cols:
                    freq[int(row[c])] += 1

            hot_nums = {n for n, c in freq.items() if c >= freq_thresh}

            base_pool = set()
            for sig_key in CALIBRATED_SIGNALS:
                sig_nums = day['signals'].get(sig_key, set())
                base_pool |= sig_nums

            if not base_pool:
                continue

            filtered = base_pool - hot_nums
            if not filtered:
                continue

            active_count += 1
            hits = len(filtered & day['actual'])
            total_pool += len(filtered)
            total_hits += hits

        if total_pool > 0:
            rate = total_hits / total_pool
            p = binomial_p_value(total_hits, total_pool, BASELINE)
            avg_pool = total_pool / active_count if active_count > 0 else 0
            print(f"  freq>={freq_thresh} in {n_days_back}d: rate={rate:.4f} "
                  f"(lift={rate-BASELINE:+.4f}), avg_pool={avg_pool:.1f}, p={p:.4f}")
            freshness_results[f'freq_ge{freq_thresh}_in{n_days_back}d'] = {
                'rate': float(rate), 'p': float(p), 'avg_pool': float(avg_pool),
            }

    return freshness_results


# ══════════════════════════════════════════════════════════════════
# E16d: Signal Combination Effects
# ══════════════════════════════════════════════════════════════════

def exp_16d_combinations(data: list[dict]) -> dict:
    """Test signal AND/OR/conditional combinations."""
    print("\n=== E16d: Signal Combination Effects ===")
    results = {}

    sig_pairs = [
        ('CM_q0.6_ge8', 'OVERDUE_ge8'),
        ('CM_q0.6_ge8', 'CQ_RecursiveTabular_ge8'),
        ('OVERDUE_ge8', 'CQ_RecursiveTabular_ge8'),
        ('CM_q0.6_ge8', 'CONV_top20'),
    ]

    # AND combinations
    print("\n  --- AND combinations (both signals fire) ---")
    for s1, s2 in sig_pairs:
        total_pool = 0
        total_hits = 0
        active = 0
        for day in data:
            n1 = day['signals'].get(s1, set())
            n2 = day['signals'].get(s2, set())
            intersection = n1 & n2
            if not intersection:
                continue
            active += 1
            hits = len(intersection & day['actual'])
            total_pool += len(intersection)
            total_hits += hits

        if total_pool > 0:
            rate = total_hits / total_pool
            p = binomial_p_value(total_hits, total_pool, BASELINE)
            print(f"  {s1} ∩ {s2}: rate={rate:.3f} active={active} "
                  f"avg_pool={total_pool/active:.1f} p={p:.4f}")
            results[f'AND_{s1}__{s2}'] = {
                'rate': float(rate), 'p': float(p),
                'active': active, 'avg_pool': total_pool / active,
            }

    # OR combinations (wider pool)
    print("\n  --- OR combinations (either signal fires) ---")
    for s1, s2 in sig_pairs[:3]:
        total_pool = 0
        total_hits = 0
        active = 0
        for day in data:
            n1 = day['signals'].get(s1, set())
            n2 = day['signals'].get(s2, set())
            union = n1 | n2
            if not union:
                continue
            active += 1
            hits = len(union & day['actual'])
            total_pool += len(union)
            total_hits += hits

        if total_pool > 0:
            rate = total_hits / total_pool
            p = binomial_p_value(total_hits, total_pool, BASELINE)
            print(f"  {s1} ∪ {s2}: rate={rate:.3f} active={active} "
                  f"avg_pool={total_pool/active:.1f} p={p:.4f}")
            results[f'OR_{s1}__{s2}'] = {
                'rate': float(rate), 'p': float(p),
                'active': active, 'avg_pool': total_pool / active,
            }

    # Negative signal enhancement
    print("\n  --- Negative signal exclusion ---")
    neg_signals = ['CM_q0.7_ge7', 'CM_q0.1_ge7']
    for neg_sig in neg_signals:
        total_pool = 0
        total_hits = 0
        active = 0
        for day in data:
            # Start with calibrated top-20
            cal_scores = defaultdict(float)
            for sig_key, weight in CALIBRATED_SIGNALS.items():
                matched = day['signals'].get(sig_key, set())
                for n in matched:
                    cal_scores[n] += weight
            top20 = set(n for n, _ in sorted(cal_scores.items(), key=lambda x: -x[1])[:20])
            neg_nums = day['signals'].get(neg_sig, set())

            filtered = top20 - neg_nums
            if not filtered:
                continue
            active += 1
            hits = len(filtered & day['actual'])
            total_pool += len(filtered)
            total_hits += hits

        if total_pool > 0:
            rate = total_hits / total_pool
            p = binomial_p_value(total_hits, total_pool, BASELINE)
            print(f"  top20 - {neg_sig}: rate={rate:.3f} active={active} "
                  f"avg_pool={total_pool/active:.1f} p={p:.4f}")
            results[f'NEG_excl_{neg_sig}'] = {
                'rate': float(rate), 'p': float(p),
                'active': active, 'avg_pool': total_pool / active,
            }

    # No-neg baseline
    total_pool = 0
    total_hits = 0
    active = 0
    for day in data:
        cal_scores = defaultdict(float)
        for sig_key, weight in CALIBRATED_SIGNALS.items():
            matched = day['signals'].get(sig_key, set())
            for n in matched:
                cal_scores[n] += weight
        top20 = set(n for n, _ in sorted(cal_scores.items(), key=lambda x: -x[1])[:20])
        if not top20:
            continue
        active += 1
        hits = len(top20 & day['actual'])
        total_pool += len(top20)
        total_hits += hits

    rate = total_hits / total_pool if total_pool > 0 else 0
    p = binomial_p_value(total_hits, total_pool, BASELINE) if total_pool > 0 else 1
    print(f"  [baseline] top20 no exclusion: rate={rate:.3f} active={active} p={p:.4f}")
    results['baseline_top20'] = {'rate': float(rate), 'p': float(p), 'active': active}

    return results


# ══════════════════════════════════════════════════════════════════
# E16e: Number-Level Micro Analysis
# ══════════════════════════════════════════════════════════════════

def exp_16e_number_analysis(data: list[dict]) -> dict:
    """Analyze which numbers are favored by calibration signals."""
    print("\n=== E16e: Number-Level Micro Analysis ===")

    # Count how often each number appears in each signal
    num_freq = defaultdict(lambda: defaultdict(int))  # num -> signal -> count
    num_hit_when_signaled = defaultdict(lambda: defaultdict(int))  # num -> signal -> hits

    for day in data:
        for sig_key in CALIBRATED_SIGNALS:
            nums = day['signals'].get(sig_key, set())
            for n in nums:
                num_freq[n][sig_key] += 1
                if n in day['actual']:
                    num_hit_when_signaled[n][sig_key] += 1

    # Number bias analysis for CM_q0.6_ge8 (the star signal)
    star_sig = 'CM_q0.6_ge8'
    print(f"\n  --- {star_sig} number frequency distribution ---")
    star_nums = []
    for n in range(1, 81):
        freq = num_freq[n].get(star_sig, 0)
        hits = num_hit_when_signaled[n].get(star_sig, 0)
        if freq > 0:
            star_nums.append((n, freq, hits, hits / freq if freq > 0 else 0))

    star_nums.sort(key=lambda x: -x[1])
    print(f"  Numbers ever selected by {star_sig}: {len(star_nums)}")
    if star_nums:
        freqs = [x[1] for x in star_nums]
        print(f"  Frequency range: {min(freqs)}-{max(freqs)}, mean={np.mean(freqs):.1f}")

        # Zone distribution
        zones = [0, 0, 0, 0]
        for n, freq, _, _ in star_nums:
            zones[(n - 1) // 20] += freq
        total_freq = sum(zones)
        zone_pcts = [z / total_freq * 100 if total_freq > 0 else 0 for z in zones]
        print(f"  Zone distribution: Z1={zone_pcts[0]:.1f}% Z2={zone_pcts[1]:.1f}% "
              f"Z3={zone_pcts[2]:.1f}% Z4={zone_pcts[3]:.1f}% (expected 25% each)")

        # Top-10 most frequent numbers in star signal
        print(f"\n  Top-10 most selected by {star_sig}:")
        print(f"  {'Num':>4s} {'Freq':>5s} {'Hits':>5s} {'Rate':>6s}")
        for n, freq, hits, rate in star_nums[:10]:
            print(f"  #{n:2d}  {freq:5d} {hits:5d} {rate:5.3f}")

    # Overall: which numbers have highest calibrated signal frequency?
    print(f"\n  --- All-signal combined number frequency ---")
    combined_freq = Counter()
    combined_hits = Counter()
    for n in range(1, 81):
        for sig_key in CALIBRATED_SIGNALS:
            combined_freq[n] += num_freq[n].get(sig_key, 0)
            combined_hits[n] += num_hit_when_signaled[n].get(sig_key, 0)

    # Entropy of number distribution
    freqs = np.array([combined_freq[n] for n in range(1, 81)], dtype=float)
    freqs_norm = freqs / freqs.sum() if freqs.sum() > 0 else freqs
    entropy = -sum(f * np.log2(f) if f > 0 else 0 for f in freqs_norm)
    max_entropy = np.log2(80)
    print(f"  Entropy: {entropy:.2f} / {max_entropy:.2f} = {entropy/max_entropy*100:.1f}% "
          f"(100%=perfectly uniform)")

    # Is there a correlation between signal frequency and actual hit rate?
    actual_rates = []
    for n in range(1, 81):
        hits_total = sum(1 for day in data if n in day['actual'])
        actual_rates.append(hits_total / len(data))

    freq_vals = [combined_freq[n] for n in range(1, 81)]
    r, p = sp_stats.pearsonr(freq_vals, actual_rates)
    print(f"  Correlation(signal_freq, actual_rate): r={r:.3f} p={p:.4f}")
    print(f"  {'Signals preferentially select winning numbers!' if p < 0.05 else 'No number preference bias'}")

    return {
        'n_star_numbers': len(star_nums),
        'star_top10': [(n, f, h, r) for n, f, h, r in star_nums[:10]],
        'entropy_ratio': float(entropy / max_entropy),
        'freq_hit_corr_r': float(r),
        'freq_hit_corr_p': float(p),
        'zone_distribution': zone_pcts if star_nums else [],
    }


# ══════════════════════════════════════════════════════════════════
# E16f: New Signal Type Exploration
# ══════════════════════════════════════════════════════════════════

def exp_16f_new_signals(data: list[dict]) -> dict:
    """Explore novel signal types not in current engine."""
    print("\n=== E16f: New Signal Type Exploration ===")
    results = {}

    # Signal 1: CM ∩ CQ double confirmation
    print("\n  --- Signal 1: CM ∩ CQ double confirmation ---")
    total_pool = 0
    total_hits = 0
    active = 0
    for day in data:
        cm_nums = set()
        cq_nums = set()
        for k, v in day['signals'].items():
            if k.startswith('CM_') and isinstance(v, set):
                cm_nums |= v
            if k.startswith('CQ_') and isinstance(v, set):
                cq_nums |= v
        double = cm_nums & cq_nums
        if not double:
            continue
        active += 1
        hits = len(double & day['actual'])
        total_pool += len(double)
        total_hits += hits

    if total_pool > 0:
        rate = total_hits / total_pool
        p = binomial_p_value(total_hits, total_pool, BASELINE)
        print(f"  CM∩CQ: rate={rate:.3f} active={active} avg_pool={total_pool/active:.1f} p={p:.4f}")
        results['CM_AND_CQ'] = {'rate': float(rate), 'p': float(p), 'active': active}

    # Signal 2: Convergence ∩ Calibrated
    print("\n  --- Signal 2: Convergence ∩ Calibrated ---")
    for conv_sig in ['CONV_top10', 'CONV_top20']:
        total_pool = 0
        total_hits = 0
        active = 0
        for day in data:
            conv = day['signals'].get(conv_sig, set())
            cal_nums = set()
            for sig_key in CALIBRATED_SIGNALS:
                cal_nums |= day['signals'].get(sig_key, set())
            intersection = conv & cal_nums
            if not intersection:
                continue
            active += 1
            hits = len(intersection & day['actual'])
            total_pool += len(intersection)
            total_hits += hits

        if total_pool > 0:
            rate = total_hits / total_pool
            p = binomial_p_value(total_hits, total_pool, BASELINE)
            print(f"  {conv_sig} ∩ Calibrated: rate={rate:.3f} active={active} "
                  f"avg_pool={total_pool/active:.1f} p={p:.4f}")
            results[f'{conv_sig}_AND_cal'] = {'rate': float(rate), 'p': float(p), 'active': active}

    # Signal 3: Multi-model mean consensus (number appears in mean predictions of >= K models)
    print("\n  --- Signal 3: Multi-model mean consensus ---")
    for min_models in [5, 6, 7, 8]:
        total_pool = 0
        total_hits = 0
        active = 0
        for day in data:
            pred_raw = day['pred_raw']
            mean_counter = Counter()
            for model, q_data in pred_raw.items():
                if 'mean' in q_data:
                    for n in q_data['mean']['set']:
                        mean_counter[n] += 1
            consensus = {n for n, c in mean_counter.items() if c >= min_models}
            if not consensus:
                continue
            active += 1
            hits = len(consensus & day['actual'])
            total_pool += len(consensus)
            total_hits += hits

        if total_pool > 0:
            rate = total_hits / total_pool
            p = binomial_p_value(total_hits, total_pool, BASELINE)
            print(f"  mean_consensus>={min_models}: rate={rate:.3f} active={active} "
                  f"avg_pool={total_pool/active:.1f} p={p:.4f}")
            results[f'mean_consensus_ge{min_models}'] = {
                'rate': float(rate), 'p': float(p), 'active': active,
                'avg_pool': total_pool / active if active > 0 else 0,
            }

    # Signal 4: Number appearing in top-20 for >= 3 consecutive days
    print("\n  --- Signal 4: Persistence signal (top-20 for >= K consecutive days) ---")
    # Build daily top-20 based on calibrated scores
    daily_top20 = []
    for day in data:
        cal_scores = defaultdict(float)
        for sig_key, weight in CALIBRATED_SIGNALS.items():
            matched = day['signals'].get(sig_key, set())
            for n in matched:
                cal_scores[n] += weight
        top20 = set(n for n, _ in sorted(cal_scores.items(), key=lambda x: -x[1])[:20])
        daily_top20.append(top20)

    for min_consec in [2, 3, 4]:
        total_pool = 0
        total_hits = 0
        active = 0
        for d in range(min_consec, len(data)):
            # Numbers in top-20 for last min_consec days AND today
            persistent = daily_top20[d]
            for back in range(1, min_consec):
                persistent = persistent & daily_top20[d - back]
            if not persistent:
                continue
            active += 1
            hits = len(persistent & data[d]['actual'])
            total_pool += len(persistent)
            total_hits += hits

        if total_pool > 0:
            rate = total_hits / total_pool
            p = binomial_p_value(total_hits, total_pool, BASELINE)
            print(f"  persist>={min_consec}d: rate={rate:.3f} active={active} "
                  f"avg_pool={total_pool/active:.1f} p={p:.4f}")
            results[f'persist_ge{min_consec}d'] = {
                'rate': float(rate), 'p': float(p), 'active': active,
            }

    # Signal 5: OVERDUE + freshness D-2 combination (both are positive signals)
    print("\n  --- Signal 5: OVERDUE ∩ D-2 fresh ---")
    total_pool = 0
    total_hits = 0
    active = 0
    for day in data:
        overdue_nums = day['signals'].get('OVERDUE_ge8', set())
        recent_2d = day['recent_actuals'].get(2, set())
        # OVERDUE AND fresh (not in last 2 days)
        combo = overdue_nums - recent_2d
        if not combo:
            continue
        active += 1
        hits = len(combo & day['actual'])
        total_pool += len(combo)
        total_hits += hits

    if total_pool > 0:
        rate = total_hits / total_pool
        p = binomial_p_value(total_hits, total_pool, BASELINE)
        print(f"  OVERDUE_ge8 - D2_recent: rate={rate:.3f} active={active} "
              f"avg_pool={total_pool/active:.1f} p={p:.4f}")
        results['OVERDUE_fresh_D2'] = {'rate': float(rate), 'p': float(p), 'active': active}

    # WF validate all promising new signals (p<0.05)
    print("\n  --- Walk-Forward validation ---")
    n = len(data)
    split = int(n * 0.6)
    for sig_name, sig_info in results.items():
        if sig_info.get('p', 1) >= 0.10:
            continue
        # We can't easily recompute custom signals in WF without refactoring
        # So just report which ones look promising
        print(f"    {sig_name}: rate={sig_info['rate']:.3f} p={sig_info['p']:.4f} [needs WF validation]")

    return results


# ══════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════

def main():
    print("=" * 70)
    print("  E16: Calibration Signal & Freshness Deep Analysis")
    print("=" * 70)

    print("\nLoading signal data (this takes a minute)...")
    data = load_signal_data()
    print(f"  Loaded {len(data)} days: {data[0]['date']} ~ {data[-1]['date']}")

    all_results = {
        'n_days': len(data),
        'date_range': f"{data[0]['date']}~{data[-1]['date']}",
    }

    all_results['e16a'] = exp_16a_signal_scan(data)
    all_results['e16b'] = exp_16b_stability(data)
    all_results['e16c'] = exp_16c_freshness(data)
    all_results['e16d'] = exp_16d_combinations(data)
    all_results['e16e'] = exp_16e_number_analysis(data)
    all_results['e16f'] = exp_16f_new_signals(data)

    # Final summary
    print("\n" + "=" * 70)
    print("  E16 FINAL SUMMARY")
    print("=" * 70)

    # E16a: new signals found?
    validated = all_results['e16a'].get('validated', [])
    new_sigs = [v for v in validated if v['signal'] not in CALIBRATED_SIGNALS]
    print(f"\n  E16a: {all_results['e16a']['n_testable']} signals tested, "
          f"{len(validated)} pass WF+CV, {len(new_sigs)} NEW")
    for s in new_sigs:
        print(f"    NEW: {s['signal']} rate={s['rate']:.3f} p={s['p']:.4f} "
              f"WF_test={s.get('wf_test', 'N/A')}")

    # E16b: stability
    print(f"\n  E16b: Signal stability:")
    for sig, info in all_results['e16b'].items():
        print(f"    {sig}: {info['status']} "
              f"(1st={info['first_half']['rate']:.3f} → 2nd={info['second_half']['rate']:.3f})")

    # E16c: best freshness
    print(f"\n  E16c: Best freshness parameters:")
    best_fresh = None
    best_lift = 0
    for k, v in all_results['e16c'].items():
        lift = v['rate'] - BASELINE
        if lift > best_lift and v['p'] < 0.1:
            best_lift = lift
            best_fresh = k
    if best_fresh:
        v = all_results['e16c'][best_fresh]
        print(f"    Best: {best_fresh} rate={v['rate']:.4f} lift={v['rate']-BASELINE:+.4f} p={v['p']:.4f}")
    else:
        print(f"    No freshness parameter with p<0.1")

    # E16d: best combination
    print(f"\n  E16d: Best signal combination:")
    best_combo = max(all_results['e16d'].items(),
                     key=lambda x: x[1].get('rate', 0) if x[1].get('active', 0) > 10 else 0)
    print(f"    {best_combo[0]}: rate={best_combo[1].get('rate', 0):.3f}")

    # E16f: new signal types
    print(f"\n  E16f: Promising new signal types:")
    for k, v in all_results['e16f'].items():
        if v.get('p', 1) < 0.05 and v.get('active', 0) > 20:
            print(f"    {k}: rate={v['rate']:.3f} p={v['p']:.4f}")

    # Save
    def clean(obj):
        if isinstance(obj, dict):
            return {str(k): clean(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [clean(x) for x in obj]
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating, np.float64)):
            return float(obj)
        if isinstance(obj, np.bool_):
            return bool(obj)
        if isinstance(obj, frozenset):
            return list(obj)
        return obj

    # Don't save pred_raw (too large)
    save_results = {k: v for k, v in all_results.items() if k != 'data'}

    with open(RESULTS_DIR / 'e16_summary.json', 'w') as f:
        json.dump(clean(save_results), f, indent=2, ensure_ascii=False)
    print(f"\n  Saved: {RESULTS_DIR / 'e16_summary.json'}")


if __name__ == '__main__':
    main()
