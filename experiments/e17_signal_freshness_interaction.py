#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E17: Signal × Freshness Interaction Deep Study
================================================

E16已覆盖: 全局D-1~D-5, 固定权重, 信号AND/OR
E17新角度:
  E17a: 每个信号的最优D-K (信号×新鲜度交互)
  E17b: 信号条件强度 (pool_size/zone/DOW/streak)
  E17c: 软排除 vs 硬排除 (降权代替删除)
  E17d: 权重grid search (最优配比)
  E17e: 新鲜度残余分析 (排除后的fresh pool结构)
  E17f: 号码生命周期追踪 (信号→命中的lag)

依赖: e16_signal_deep_analysis.py (load_signal_data)
输出: experiments/e17_results/
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sp_stats

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from experiments.e16_signal_deep_analysis import load_signal_data, signal_precision
from experiments.e13_shared import BASELINE, binomial_p_value, bonferroni_threshold
from Tools.accuracy_first_engine import (
    CALIBRATED_SIGNALS, load_data, get_actual, PRED_DIR,
)

RESULTS_DIR = Path(__file__).resolve().parent / "e17_results"
RESULTS_DIR.mkdir(exist_ok=True)

ACTIVE_SIGNALS = ['CM_q0.6_ge8', 'WC_q0.6_ge7', 'CQ_RecursiveTabular_ge9',
                  'CQ_RecursiveTabular_ge8', 'OVERDUE_ge8']


# ══════════════════════════════════════════════════════════════════
# E17a: Per-Signal Optimal D-K
# ══════════════════════════════════════════════════════════════════

def exp_17a_signal_freshness(data: list[dict]) -> dict:
    """Test D-1~D-5 freshness for each signal separately."""
    print("\n=== E17a: Per-Signal Optimal D-K ===")
    results = {}

    for sig_key in ACTIVE_SIGNALS:
        print(f"\n  --- {sig_key} ---")
        sig_results = {}

        # Baseline: no freshness filter
        base = signal_precision(data, sig_key)
        if base['active'] < 10:
            print(f"    Too few active days ({base['active']}), skip")
            continue
        print(f"    Baseline: rate={base['rate']:.4f} active={base['active']} p={base['p']:.4f}")

        for k in range(1, 6):
            total_pool = 0
            total_hits = 0
            active = 0
            for day in data:
                nums = day['signals'].get(sig_key, set())
                if not nums:
                    continue
                recent = day['recent_actuals'].get(k, set())
                filtered = nums - recent
                if not filtered:
                    continue
                active += 1
                hits = len(filtered & day['actual'])
                total_pool += len(filtered)
                total_hits += hits

            if total_pool > 0:
                rate = total_hits / total_pool
                p = binomial_p_value(total_hits, total_pool, BASELINE)
                lift_vs_base = rate - base['rate']
                print(f"    D-{k}: rate={rate:.4f} (vs base: {lift_vs_base:+.4f}) "
                      f"active={active} p={p:.4f}")
                sig_results[f'D_{k}'] = {
                    'rate': float(rate), 'p': float(p), 'active': active,
                    'lift_vs_base': float(lift_vs_base),
                    'avg_pool': total_pool / active,
                }

        # Find optimal D-K for this signal
        if sig_results:
            best_k = max(sig_results.items(), key=lambda x: x[1]['rate'])
            print(f"    ★ Best: {best_k[0]} rate={best_k[1]['rate']:.4f}")
            sig_results['best'] = best_k[0]
            sig_results['baseline'] = {'rate': base['rate'], 'p': base['p']}

        results[sig_key] = sig_results

    return results


# ══════════════════════════════════════════════════════════════════
# E17b: Signal Conditional Strength
# ══════════════════════════════════════════════════════════════════

def exp_17b_conditional(data: list[dict]) -> dict:
    """Analyze when each signal is strongest/weakest."""
    print("\n=== E17b: Signal Conditional Strength ===")
    df, target_cols = load_data()
    results = {}

    for sig_key in ACTIVE_SIGNALS:
        print(f"\n  --- {sig_key} ---")
        sig_results = {}

        # Collect per-day signal performance
        daily_records = []
        for i, day in enumerate(data):
            nums = day['signals'].get(sig_key, set())
            if not nums:
                continue
            hits = len(nums & day['actual'])
            pool = len(nums)
            rate = hits / pool

            # Context features
            actual_list = sorted(day['actual'])
            draw_sum = sum(actual_list)
            zones = [0, 0, 0, 0]
            for n in actual_list:
                zones[(n - 1) // 20] += 1
            dow = pd.Timestamp(day['date']).dayofweek

            # Previous day hit?
            prev_hit = None
            if i > 0:
                prev_nums = data[i - 1]['signals'].get(sig_key, set())
                if prev_nums:
                    prev_hits = len(prev_nums & data[i - 1]['actual'])
                    prev_hit = prev_hits > 0

            daily_records.append({
                'date': day['date'], 'hits': hits, 'pool': pool, 'rate': rate,
                'draw_sum': draw_sum, 'dow': dow, 'pool_size': pool,
                'zones': zones, 'prev_hit': prev_hit,
            })

        if len(daily_records) < 20:
            print(f"    Too few records ({len(daily_records)}), skip")
            continue

        # 1. Pool size effect
        small_pool = [r for r in daily_records if r['pool_size'] <= 1]
        large_pool = [r for r in daily_records if r['pool_size'] >= 2]
        if small_pool and large_pool:
            small_rate = sum(r['hits'] for r in small_pool) / sum(r['pool'] for r in small_pool)
            large_rate = sum(r['hits'] for r in large_pool) / sum(r['pool'] for r in large_pool)
            print(f"    Pool=1: {small_rate:.3f} ({len(small_pool)}d) | "
                  f"Pool>=2: {large_rate:.3f} ({len(large_pool)}d)")
            sig_results['pool_1'] = float(small_rate)
            sig_results['pool_ge2'] = float(large_rate)

        # 2. Previous day hit streak
        after_hit = [r for r in daily_records if r['prev_hit'] is True]
        after_miss = [r for r in daily_records if r['prev_hit'] is False]
        if after_hit and after_miss:
            hit_rate = sum(r['hits'] for r in after_hit) / sum(r['pool'] for r in after_hit)
            miss_rate = sum(r['hits'] for r in after_miss) / sum(r['pool'] for r in after_miss)
            print(f"    After hit: {hit_rate:.3f} ({len(after_hit)}d) | "
                  f"After miss: {miss_rate:.3f} ({len(after_miss)}d)")
            sig_results['after_hit'] = float(hit_rate)
            sig_results['after_miss'] = float(miss_rate)

        # 3. Day of week
        dow_rates = {}
        for dow in range(7):
            dow_records = [r for r in daily_records if r['dow'] == dow]
            if len(dow_records) >= 5:
                dr = sum(r['hits'] for r in dow_records) / sum(r['pool'] for r in dow_records)
                dow_rates[dow] = float(dr)
        if dow_rates:
            best_dow = max(dow_rates.items(), key=lambda x: x[1])
            worst_dow = min(dow_rates.items(), key=lambda x: x[1])
            dow_names = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
            print(f"    Best DOW: {dow_names[best_dow[0]]}={best_dow[1]:.3f} | "
                  f"Worst: {dow_names[worst_dow[0]]}={worst_dow[1]:.3f}")
            sig_results['dow_rates'] = dow_rates

        # 4. Zone distribution of signal hits
        zone_hits = [0, 0, 0, 0]
        zone_total = [0, 0, 0, 0]
        for day in data:
            nums = day['signals'].get(sig_key, set())
            for n in nums:
                z = (n - 1) // 20
                zone_total[z] += 1
                if n in day['actual']:
                    zone_hits[z] += 1
        zone_rates = [zone_hits[z] / zone_total[z] if zone_total[z] > 0 else 0 for z in range(4)]
        print(f"    Zone rates: Z1={zone_rates[0]:.3f} Z2={zone_rates[1]:.3f} "
              f"Z3={zone_rates[2]:.3f} Z4={zone_rates[3]:.3f}")
        sig_results['zone_rates'] = [float(r) for r in zone_rates]

        results[sig_key] = sig_results

    return results


# ══════════════════════════════════════════════════════════════════
# E17c: Soft vs Hard Exclusion
# ══════════════════════════════════════════════════════════════════

def exp_17c_soft_exclusion(data: list[dict]) -> dict:
    """Compare soft (weight reduction) vs hard (removal) freshness."""
    print("\n=== E17c: Soft vs Hard Exclusion ===")
    results = {}

    schemes = {
        'hard_D1': {1: 0.0},                       # Current: remove D-1
        'hard_D2': {1: 0.0, 2: 0.0},               # Remove D-1 and D-2
        'soft_D1_50': {1: 0.5},                     # D-1 at 50% weight
        'soft_D1_30': {1: 0.3},                     # D-1 at 30% weight
        'gradient_D2': {1: 0.3, 2: 0.7},            # Gradient: D-1=30%, D-2=70%
        'gradient_D3': {1: 0.2, 2: 0.5, 3: 0.8},   # 3-level gradient
        'none': {},                                  # No exclusion (baseline)
    }

    for scheme_name, weights in schemes.items():
        total_weighted_pool = 0
        total_weighted_hits = 0
        active = 0

        for day in data:
            # Build calibrated score per number
            cal_scores = defaultdict(float)
            for sig_key, weight in CALIBRATED_SIGNALS.items():
                matched = day['signals'].get(sig_key, set())
                for n in matched:
                    cal_scores[n] += weight

            if not cal_scores:
                continue

            # Apply freshness scheme
            adjusted_scores = {}
            for n, score in cal_scores.items():
                freshness_factor = 1.0
                for d_back, factor in weights.items():
                    recent = day['recent_actuals'].get(d_back, set())
                    if n in recent:
                        freshness_factor = min(freshness_factor, factor)
                adjusted_scores[n] = score * freshness_factor

            # Select top-20 by adjusted score
            top20 = set(n for n, _ in sorted(adjusted_scores.items(),
                                             key=lambda x: -x[1])[:20])
            if not top20:
                continue
            active += 1
            hits = len(top20 & day['actual'])
            total_weighted_pool += len(top20)
            total_weighted_hits += hits

        if total_weighted_pool > 0:
            rate = total_weighted_hits / total_weighted_pool
            p = binomial_p_value(total_weighted_hits, total_weighted_pool, BASELINE)
            print(f"  {scheme_name:<20s}: rate={rate:.4f} (lift={rate-BASELINE:+.4f}) p={p:.4f}")
            results[scheme_name] = {'rate': float(rate), 'p': float(p), 'active': active}

    # Walk-forward top 3
    print(f"\n  Walk-Forward validation (top schemes):")
    sorted_schemes = sorted(results.items(), key=lambda x: -x[1]['rate'])
    n = len(data)
    split = int(n * 0.6)

    for scheme_name, _ in sorted_schemes[:4]:
        scheme_weights = schemes[scheme_name]
        for subset_name, subset in [('train', data[:split]), ('test', data[split:])]:
            tp, th = 0, 0
            for day in subset:
                cal_scores = defaultdict(float)
                for sig_key, weight in CALIBRATED_SIGNALS.items():
                    matched = day['signals'].get(sig_key, set())
                    for n_num in matched:
                        cal_scores[n_num] += weight
                if not cal_scores:
                    continue
                adjusted = {}
                for n_num, score in cal_scores.items():
                    ff = 1.0
                    for d_back, factor in scheme_weights.items():
                        recent = day['recent_actuals'].get(d_back, set())
                        if n_num in recent:
                            ff = min(ff, factor)
                    adjusted[n_num] = score * ff
                top20 = set(n_num for n_num, _ in sorted(adjusted.items(),
                                                         key=lambda x: -x[1])[:20])
                if top20:
                    tp += len(top20)
                    th += len(top20 & day['actual'])
            rate = th / tp if tp > 0 else 0
            results.setdefault(f'{scheme_name}_wf', {})[subset_name] = float(rate)
        wf = results[f'{scheme_name}_wf']
        print(f"  {scheme_name:<20s}: train={wf['train']:.4f} test={wf['test']:.4f} "
              f"drop={wf['train']-wf['test']:+.4f}")

    return results


# ══════════════════════════════════════════════════════════════════
# E17d: Weight Grid Search
# ══════════════════════════════════════════════════════════════════

def exp_17d_weight_search(data: list[dict]) -> dict:
    """Grid search optimal signal weights."""
    print("\n=== E17d: Weight Grid Search ===")

    # Current: CM=10, WC=2, CQ9=0.5(downweighted), CQ8=1.5, OD=0.5
    # Search space (relative to CM=10 fixed, scale others)
    wc_range = [0, 1, 2, 3, 4]
    cq_range = [0, 0.5, 1.0, 1.5, 2.0]
    od_range = [0, 0.5, 1.0, 1.5]

    n = len(data)
    split = int(n * 0.6)
    train_data = data[:split]

    # Evaluate on train set only
    best_rate = 0
    best_config = None
    all_configs = []

    for wc, cq, od in product(wc_range, cq_range, od_range):
        weights = {
            'CM_q0.6_ge8': 10.0,
            'WC_q0.6_ge7': wc,
            'CQ_RecursiveTabular_ge9': cq,
            'CQ_RecursiveTabular_ge8': cq,
            'OVERDUE_ge8': od,
        }

        tp, th = 0, 0
        for day in train_data:
            cal_scores = defaultdict(float)
            for sig_key, w in weights.items():
                if w == 0:
                    continue
                matched = day['signals'].get(sig_key, set())
                for n_num in matched:
                    cal_scores[n_num] += w
            if not cal_scores:
                continue
            # Apply D-1 freshness
            recent = day['recent_actuals'].get(1, set())
            for n_num in recent:
                cal_scores.pop(n_num, None)
            top5 = set(n_num for n_num, _ in sorted(cal_scores.items(),
                                                     key=lambda x: -x[1])[:5])
            if top5:
                tp += len(top5)
                th += len(top5 & day['actual'])

        rate = th / tp if tp > 0 else 0
        all_configs.append((wc, cq, od, rate))
        if rate > best_rate:
            best_rate = rate
            best_config = (wc, cq, od)

    # Sort by rate
    all_configs.sort(key=lambda x: -x[3])
    print(f"  Top-10 configs (train, top-5 precision):")
    print(f"  {'WC':>4s} {'CQ':>4s} {'OD':>4s} {'Rate':>7s}")
    for wc, cq, od, rate in all_configs[:10]:
        marker = " ★" if (wc, cq, od) == best_config else ""
        print(f"  {wc:4.1f} {cq:4.1f} {od:4.1f} {rate:6.4f}{marker}")

    # Current config performance
    curr = next((r for wc, cq, od, r in all_configs
                 if wc == 2.0 and cq == 0.5 and od == 0.5), 0)
    print(f"\n  Current (WC=2, CQ=0.5, OD=0.5): {curr:.4f}")
    print(f"  Best found: WC={best_config[0]}, CQ={best_config[1]}, OD={best_config[2]}: {best_rate:.4f}")

    # Validate top-3 on test set
    print(f"\n  Walk-Forward validation (test set):")
    test_data = data[split:]
    validated = []
    for wc, cq, od, train_rate in all_configs[:5]:
        weights = {
            'CM_q0.6_ge8': 10.0,
            'WC_q0.6_ge7': wc,
            'CQ_RecursiveTabular_ge9': cq,
            'CQ_RecursiveTabular_ge8': cq,
            'OVERDUE_ge8': od,
        }
        tp, th = 0, 0
        for day in test_data:
            cal_scores = defaultdict(float)
            for sig_key, w in weights.items():
                if w == 0:
                    continue
                matched = day['signals'].get(sig_key, set())
                for n_num in matched:
                    cal_scores[n_num] += w
            if not cal_scores:
                continue
            recent = day['recent_actuals'].get(1, set())
            for n_num in recent:
                cal_scores.pop(n_num, None)
            top5 = set(n_num for n_num, _ in sorted(cal_scores.items(),
                                                     key=lambda x: -x[1])[:5])
            if top5:
                tp += len(top5)
                th += len(top5 & day['actual'])
        test_rate = th / tp if tp > 0 else 0
        drop = train_rate - test_rate
        status = "OK" if test_rate > BASELINE else "FAIL"
        print(f"  WC={wc} CQ={cq} OD={od}: train={train_rate:.4f} test={test_rate:.4f} "
              f"drop={drop:+.4f} [{status}]")
        validated.append({'wc': wc, 'cq': cq, 'od': od,
                          'train': float(train_rate), 'test': float(test_rate)})

    return {
        'best_train': {'wc': best_config[0], 'cq': best_config[1], 'od': best_config[2],
                       'rate': float(best_rate)},
        'current_train': float(curr),
        'validated': validated,
        'top10': [{'wc': w, 'cq': c, 'od': o, 'rate': float(r)}
                  for w, c, o, r in all_configs[:10]],
    }


# ══════════════════════════════════════════════════════════════════
# E17e: Freshness Residual Analysis
# ══════════════════════════════════════════════════════════════════

def exp_17e_residual(data: list[dict]) -> dict:
    """Analyze structure of fresh vs stale pools after D-1 filtering."""
    print("\n=== E17e: Freshness Residual Analysis ===")
    results = {}

    # Zone distribution: fresh pool vs stale pool
    fresh_zone_hits = [0, 0, 0, 0]
    fresh_zone_total = [0, 0, 0, 0]
    stale_zone_hits = [0, 0, 0, 0]
    stale_zone_total = [0, 0, 0, 0]

    # Consecutive freshness
    consec_fresh_hits = defaultdict(int)
    consec_fresh_total = defaultdict(int)
    prev_fresh = set()

    for day in data:
        cal_scores = defaultdict(float)
        for sig_key, weight in CALIBRATED_SIGNALS.items():
            matched = day['signals'].get(sig_key, set())
            for n in matched:
                cal_scores[n] += weight

        if not cal_scores:
            prev_fresh = set()
            continue

        recent = day['recent_actuals'].get(1, set())
        fresh = {n for n in cal_scores if n not in recent}
        stale = {n for n in cal_scores if n in recent}

        for n in fresh:
            z = (n - 1) // 20
            fresh_zone_total[z] += 1
            if n in day['actual']:
                fresh_zone_hits[z] += 1

        for n in stale:
            z = (n - 1) // 20
            stale_zone_total[z] += 1
            if n in day['actual']:
                stale_zone_hits[z] += 1

        # Consecutive freshness: numbers fresh for 2+ days
        consec = fresh & prev_fresh
        new_fresh = fresh - prev_fresh
        if consec:
            hits = len(consec & day['actual'])
            consec_fresh_total['consec'] += len(consec)
            consec_fresh_hits['consec'] += hits
        if new_fresh:
            hits = len(new_fresh & day['actual'])
            consec_fresh_total['new'] += len(new_fresh)
            consec_fresh_hits['new'] += hits

        prev_fresh = fresh

    # Print zone analysis
    print(f"\n  Fresh pool zone hit rates:")
    for z in range(4):
        fr = fresh_zone_hits[z] / fresh_zone_total[z] if fresh_zone_total[z] > 0 else 0
        sr = stale_zone_hits[z] / stale_zone_total[z] if stale_zone_total[z] > 0 else 0
        print(f"    Z{z+1}: fresh={fr:.3f} (n={fresh_zone_total[z]}) | "
              f"stale={sr:.3f} (n={stale_zone_total[z]})")
        results[f'fresh_Z{z+1}'] = float(fr)
        results[f'stale_Z{z+1}'] = float(sr)

    # Consecutive freshness
    print(f"\n  Consecutive freshness effect:")
    for cat in ['consec', 'new']:
        total = consec_fresh_total[cat]
        hits = consec_fresh_hits[cat]
        rate = hits / total if total > 0 else 0
        print(f"    {cat}: rate={rate:.4f} (n={total})")
        results[f'consec_{cat}'] = {'rate': float(rate), 'n': total}

    # Middle freshness: excluded by D-1 but NOT by D-3
    print(f"\n  Middle freshness (stale D-1, fresh D-3):")
    mid_total = 0
    mid_hits = 0
    for day in data:
        recent_1 = day['recent_actuals'].get(1, set())
        recent_3 = day['recent_actuals'].get(3, set())
        cal_nums = set()
        for sig_key in CALIBRATED_SIGNALS:
            cal_nums |= day['signals'].get(sig_key, set())
        middle = (cal_nums & recent_1) - recent_3  # In D-1 stale, but NOT in D-3 stale
        if middle:
            mid_total += len(middle)
            mid_hits += len(middle & day['actual'])

    if mid_total > 0:
        mid_rate = mid_hits / mid_total
        p = binomial_p_value(mid_hits, mid_total, BASELINE)
        print(f"    rate={mid_rate:.4f} (n={mid_total}) p={p:.4f}")
        results['middle_freshness'] = {'rate': float(mid_rate), 'p': float(p), 'n': mid_total}

    return results


# ══════════════════════════════════════════════════════════════════
# E17f: Number Lifecycle Tracking
# ══════════════════════════════════════════════════════════════════

def exp_17f_lifecycle(data: list[dict]) -> dict:
    """Track number lifecycle: signal selection → actual hit lag."""
    print("\n=== E17f: Number Lifecycle Tracking ===")
    results = {}

    # For each number selected by calibrated signals, track:
    # - How many consecutive days it stays in the pool
    # - When it actually gets drawn
    # - Lag from first selection to hit

    num_appearances = defaultdict(list)  # num -> [(first_day_idx, duration, hit_day_idx or None)]

    # Build daily calibrated pools
    daily_pools = []
    for day in data:
        cal_scores = defaultdict(float)
        for sig_key, weight in CALIBRATED_SIGNALS.items():
            matched = day['signals'].get(sig_key, set())
            for n in matched:
                cal_scores[n] += weight
        top20 = set(n for n, _ in sorted(cal_scores.items(), key=lambda x: -x[1])[:20])
        daily_pools.append(top20)

    # Track streaks
    active_streaks = {}  # num -> start_day_idx

    for d in range(len(data)):
        pool = daily_pools[d]
        actual = data[d]['actual']

        # Update streaks
        new_active = {}
        for n in pool:
            if n in active_streaks:
                new_active[n] = active_streaks[n]
            else:
                new_active[n] = d  # Start new streak

        # Numbers leaving pool
        for n, start in active_streaks.items():
            if n not in pool:
                duration = d - start
                # Did it hit during the streak?
                hit_day = None
                for check_d in range(start, d):
                    if n in data[check_d]['actual']:
                        hit_day = check_d - start
                        break
                num_appearances[n].append((start, duration, hit_day))

        active_streaks = new_active

    # Analyze: hit rate by streak day (lag from first appearance)
    lag_hits = defaultdict(int)
    lag_total = defaultdict(int)

    for n, appearances in num_appearances.items():
        for start, duration, hit_day in appearances:
            for lag in range(min(duration, 10)):
                lag_total[lag] += 1
                if n in data[start + lag]['actual']:
                    lag_hits[lag] += 1

    print(f"\n  Hit rate by lag (days since signal first selected):")
    print(f"  {'Lag':>4s} {'Total':>7s} {'Hits':>6s} {'Rate':>7s} {'Lift':>7s}")
    for lag in range(min(10, max(lag_total.keys()) + 1)):
        total = lag_total[lag]
        hits = lag_hits[lag]
        rate = hits / total if total > 0 else 0
        lift = rate - BASELINE
        print(f"  {lag:4d} {total:7d} {hits:6d} {rate:6.4f} {lift:+6.4f}")
        results[f'lag_{lag}'] = {'rate': float(rate), 'total': total}

    # Average streak duration
    all_durations = []
    for appearances in num_appearances.values():
        for _, dur, _ in appearances:
            all_durations.append(dur)

    if all_durations:
        print(f"\n  Streak duration stats:")
        print(f"    mean={np.mean(all_durations):.1f} median={np.median(all_durations):.0f} "
              f"max={max(all_durations)}")
        results['duration_mean'] = float(np.mean(all_durations))
        results['duration_median'] = float(np.median(all_durations))

    # Hit rate: first day in pool vs day 2+ in pool
    first_day_hits = lag_hits.get(0, 0)
    first_day_total = lag_total.get(0, 0)
    later_hits = sum(lag_hits[k] for k in lag_hits if k > 0)
    later_total = sum(lag_total[k] for k in lag_total if k > 0)
    if first_day_total > 0 and later_total > 0:
        fd_rate = first_day_hits / first_day_total
        lt_rate = later_hits / later_total
        print(f"\n  First day in pool: {fd_rate:.4f} ({first_day_total})")
        print(f"  Day 2+ in pool:   {lt_rate:.4f} ({later_total})")
        print(f"  Diff: {fd_rate - lt_rate:+.4f}")
        results['first_day_rate'] = float(fd_rate)
        results['later_day_rate'] = float(lt_rate)

    return results


# ══════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════

def main():
    print("=" * 70)
    print("  E17: Signal × Freshness Interaction Deep Study")
    print("=" * 70)

    print("\nLoading signal data...")
    data = load_signal_data()
    print(f"  Loaded {len(data)} days: {data[0]['date']} ~ {data[-1]['date']}")

    all_results = {
        'n_days': len(data),
        'date_range': f"{data[0]['date']}~{data[-1]['date']}",
    }

    all_results['e17a'] = exp_17a_signal_freshness(data)
    all_results['e17b'] = exp_17b_conditional(data)
    all_results['e17c'] = exp_17c_soft_exclusion(data)
    all_results['e17d'] = exp_17d_weight_search(data)
    all_results['e17e'] = exp_17e_residual(data)
    all_results['e17f'] = exp_17f_lifecycle(data)

    # Summary
    print("\n" + "=" * 70)
    print("  E17 FINAL SUMMARY")
    print("=" * 70)

    # E17a: per-signal optimal D-K
    print(f"\n  E17a: Per-signal optimal freshness:")
    for sig, info in all_results['e17a'].items():
        if isinstance(info, dict) and 'best' in info:
            best = info['best']
            best_rate = info[best]['rate']
            base_rate = info.get('baseline', {}).get('rate', 0)
            print(f"    {sig}: best={best} ({best_rate:.4f} vs base {base_rate:.4f})")

    # E17c: best exclusion scheme
    print(f"\n  E17c: Best exclusion scheme:")
    scheme_rates = {k: v['rate'] for k, v in all_results['e17c'].items()
                    if isinstance(v, dict) and 'rate' in v}
    if scheme_rates:
        best_scheme = max(scheme_rates.items(), key=lambda x: x[1])
        print(f"    {best_scheme[0]}: {best_scheme[1]:.4f}")

    # E17d: optimal weights
    print(f"\n  E17d: Weight optimization:")
    wd = all_results['e17d']
    print(f"    Current train: {wd['current_train']:.4f}")
    print(f"    Best train: {wd['best_train']}")
    if wd['validated']:
        best_v = max(wd['validated'], key=lambda x: x['test'])
        print(f"    Best WF test: WC={best_v['wc']} CQ={best_v['cq']} OD={best_v['od']} "
              f"test={best_v['test']:.4f}")

    # E17f: lifecycle
    print(f"\n  E17f: Lifecycle insight:")
    lf = all_results['e17f']
    if 'first_day_rate' in lf:
        print(f"    First day: {lf['first_day_rate']:.4f} vs Later: {lf['later_day_rate']:.4f}")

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

    with open(RESULTS_DIR / 'e17_summary.json', 'w') as f:
        json.dump(clean(all_results), f, indent=2, ensure_ascii=False)
    print(f"\n  Saved: {RESULTS_DIR / 'e17_summary.json'}")


if __name__ == '__main__':
    main()
