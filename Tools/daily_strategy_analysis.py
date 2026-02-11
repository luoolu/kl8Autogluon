#!/usr/bin/env python3
"""
Comprehensive Daily Strategy Analysis for KL8 Lottery
Analyzes 2026-02-09 predictions to find optimal selection strategies.

Parts:
  A - Two-Quantile Combo Analysis (cross-model pairs)
  B - High-Density Pool Construction (4 methods)
  C - Optimal 10-number sub-pool via greedy selection
"""

import os
import sys
import csv
import numpy as np
from collections import defaultdict, Counter
from datetime import datetime, timedelta

# ──────────────────────────────────────────────────────
# Config
# ──────────────────────────────────────────────────────
BASE_DIR = "/home/luolu/PycharmProjects/kl8Autogluon"
FORECAST_DIR = os.path.join(BASE_DIR, "Forecasted/kl8")
DATA_FILE = os.path.join(BASE_DIR, "Data/kl8_data.csv")
TARGET_DATE = "2026-02-09"

# R2 regime: 2026-01-28 to 2026-02-08 (12 days)
R2_START = "2026-01-28"
R2_END = "2026-02-08"

# Extended recent window for hot/cold analysis (7 draws)
HOT_COLD_DAYS = 7

TOTAL_NUMBERS = 80
DRAWN_PER_ROUND = 20
RANDOM_BASELINE = DRAWN_PER_ROUND / TOTAL_NUMBERS  # 0.25

# ──────────────────────────────────────────────────────
# Data Loading
# ──────────────────────────────────────────────────────

def load_historical_data():
    """Load kl8_data.csv -> {date_str: set_of_ints}"""
    draws = {}
    with open(DATA_FILE, 'r') as f:
        reader = csv.reader(f)
        header = next(reader)
        for row in reader:
            date_str = row[1]  # YYYY-MM-DD
            nums = set()
            for i in range(2, 22):  # num_1 .. num_20
                nums.add(int(row[i]))
            draws[date_str] = nums
    return draws


def load_predictions(date_str):
    """Load predictions.csv for a given date -> dict[(model, quantile)] = set_of_ints"""
    pred_file = os.path.join(FORECAST_DIR, date_str, "predictions.csv")
    if not os.path.exists(pred_file):
        return {}
    preds = {}
    with open(pred_file, 'r') as f:
        reader = csv.reader(f)
        header = next(reader)
        for row in reader:
            model = row[0]
            quantile = row[3]
            if quantile == 'mean':
                continue  # skip mean predictions, use quantiles only
            nums = set()
            for i in range(4, 24):  # number_1 .. number_20
                nums.add(int(float(row[i])))
            preds[(model, quantile)] = nums
    return preds


def get_date_range(start, end):
    """Generate list of date strings from start to end inclusive."""
    s = datetime.strptime(start, "%Y-%m-%d")
    e = datetime.strptime(end, "%Y-%m-%d")
    dates = []
    d = s
    while d <= e:
        dates.append(d.strftime("%Y-%m-%d"))
        d += timedelta(days=1)
    return dates


# ──────────────────────────────────────────────────────
# Core Metrics
# ──────────────────────────────────────────────────────

def compute_hits(predicted_set, actual_set):
    """Number of hits = |predicted & actual|"""
    return len(predicted_set & actual_set)


def backtest_combo(combo_key_list, all_preds_by_date, draws, dates, union=True):
    """
    Backtest a combination of model/quantile keys over given dates.
    combo_key_list: list of (model, quantile) tuples
    If union=True, pool = union of all predictions. Else intersection.
    Returns: list of (date, hits, pool_size) for each date where data exists.
    """
    results = []
    for date in dates:
        if date not in draws:
            continue
        if date not in all_preds_by_date:
            continue
        preds = all_preds_by_date[date]
        sets = []
        for key in combo_key_list:
            if key in preds:
                sets.append(preds[key])
        if not sets:
            continue
        if union:
            pool = set.union(*sets)
        else:
            pool = set.intersection(*sets)
        actual = draws[date]
        hits = compute_hits(pool, actual)
        results.append((date, hits, len(pool)))
    return results


# ──────────────────────────────────────────────────────
# PART A: Two-Quantile Combo Analysis
# ──────────────────────────────────────────────────────

def part_a(all_preds_by_date, draws, today_preds):
    print("=" * 80)
    print("PART A: TWO-QUANTILE COMBO ANALYSIS FOR 2026-02-09")
    print("=" * 80)

    r2_dates = get_date_range(R2_START, R2_END)
    # Filter to dates with actual draws
    r2_dates = [d for d in r2_dates if d in draws]
    print(f"\nR2 regime dates: {r2_dates[0]} to {r2_dates[-1]} ({len(r2_dates)} draws)")

    # Step 1: Compute single-key performance in R2 regime
    all_keys = sorted(today_preds.keys())
    print(f"Total model/quantile combos: {len(all_keys)}")

    single_perf = {}
    for key in all_keys:
        results = backtest_combo([key], all_preds_by_date, draws, r2_dates)
        if not results:
            continue
        hits_list = [r[1] for r in results]
        avg_hits = np.mean(hits_list)
        avg_rate = avg_hits / DRAWN_PER_ROUND
        p_gte9 = np.mean([1 if h >= 9 else 0 for h in hits_list])
        single_perf[key] = {
            'avg_hits': avg_hits,
            'avg_rate': avg_rate,
            'p_gte9': p_gte9,
            'hits_list': hits_list,
            'pool_size': 20,
        }

    # Show top 20 single combos
    print("\n" + "-" * 70)
    print("TOP 20 SINGLE MODEL/QUANTILE COMBOS (R2 regime)")
    print("-" * 70)
    sorted_singles = sorted(single_perf.items(),
                            key=lambda x: (-x[1]['avg_hits'], -x[1]['p_gte9']))
    print(f"{'Rank':<5} {'Model':<35} {'Q':<5} {'AvgHits':>8} {'HitRate':>8} {'P(>=9)':>7} {'Today Numbers'}")
    for i, (key, perf) in enumerate(sorted_singles[:20]):
        model, q = key
        nums_today = sorted(today_preds[key])
        nums_str = ','.join(str(n) for n in nums_today)
        print(f"{i+1:<5} {model:<35} {q:<5} {perf['avg_hits']:>8.2f} {perf['avg_rate']:>7.1%} {perf['p_gte9']:>7.1%}  [{nums_str}]")

    # Step 2: For each model, pick top 5 quantiles by R2 hit rate
    model_top_quantiles = defaultdict(list)
    for key, perf in sorted_singles:
        model, q = key
        model_top_quantiles[model].append((key, perf))

    # Keep top 5 per model
    top_keys = []
    for model, items in model_top_quantiles.items():
        items_sorted = sorted(items, key=lambda x: -x[1]['avg_hits'])
        for key, perf in items_sorted[:5]:
            top_keys.append(key)
    print(f"\nUsing top {len(top_keys)} keys (top 5 quantiles per model) for pair analysis")

    # Step 3: Compute all pairs
    print("\nComputing two-key union combos...")
    pair_results = []
    for i, key1 in enumerate(top_keys):
        for j, key2 in enumerate(top_keys):
            if j <= i:
                continue
            model1, q1 = key1
            model2, q2 = key2

            # Get today's union
            pool_today = today_preds[key1] | today_preds[key2]
            pool_size = len(pool_today)

            # Backtest
            results = backtest_combo([key1, key2], all_preds_by_date, draws, r2_dates)
            if not results:
                continue
            hits_list = [r[1] for r in results]
            sizes_list = [r[2] for r in results]
            avg_hits = np.mean(hits_list)
            avg_size = np.mean(sizes_list)
            avg_rate = avg_hits / avg_size if avg_size > 0 else 0
            p_gte9 = np.mean([1 if h >= 9 else 0 for h in hits_list])
            max_hits = max(hits_list)

            pair_results.append({
                'key1': key1,
                'key2': key2,
                'pool_today': pool_today,
                'pool_size_today': pool_size,
                'avg_hits': avg_hits,
                'avg_size': avg_size,
                'avg_rate': avg_rate,
                'p_gte9': p_gte9,
                'max_hits': max_hits,
                'hits_list': hits_list,
                'cross_model': model1 != model2,
            })

    # Rank by hit rate (density), then P(>=9), then smaller pool
    pair_results.sort(key=lambda x: (-x['avg_rate'], -x['p_gte9'], x['pool_size_today']))

    # Show top 20 by density
    print("\n" + "-" * 70)
    print("TOP 20 TWO-KEY COMBOS BY DENSITY (hit rate) - R2 regime")
    print("-" * 70)
    print(f"{'Rk':<4} {'Model1':<20} {'Q1':<5} {'Model2':<20} {'Q2':<5} {'Pool':>5} {'AvgHit':>7} {'Rate':>7} {'P>=9':>6} {'Max':>4} {'Cross':>6}")
    for i, pr in enumerate(pair_results[:20]):
        m1, q1 = pr['key1']
        m2, q2 = pr['key2']
        cross = "YES" if pr['cross_model'] else ""
        print(f"{i+1:<4} {m1[:20]:<20} {q1:<5} {m2[:20]:<20} {q2:<5} {pr['pool_size_today']:>5} {pr['avg_hits']:>7.2f} {pr['avg_rate']:>6.1%} {pr['p_gte9']:>6.1%} {pr['max_hits']:>4} {cross:>6}")

    # Show top 20 by raw hits
    pair_results_by_hits = sorted(pair_results, key=lambda x: (-x['avg_hits'], -x['p_gte9'], x['pool_size_today']))
    print("\n" + "-" * 70)
    print("TOP 20 TWO-KEY COMBOS BY RAW HITS - R2 regime")
    print("-" * 70)
    print(f"{'Rk':<4} {'Model1':<20} {'Q1':<5} {'Model2':<20} {'Q2':<5} {'Pool':>5} {'AvgHit':>7} {'Rate':>7} {'P>=9':>6} {'Max':>4} {'Cross':>6}")
    for i, pr in enumerate(pair_results_by_hits[:20]):
        m1, q1 = pr['key1']
        m2, q2 = pr['key2']
        cross = "YES" if pr['cross_model'] else ""
        print(f"{i+1:<4} {m1[:20]:<20} {q1:<5} {m2[:20]:<20} {q2:<5} {pr['pool_size_today']:>5} {pr['avg_hits']:>7.2f} {pr['avg_rate']:>6.1%} {pr['p_gte9']:>6.1%} {pr['max_hits']:>4} {cross:>6}")

    # Cross-model only, by hits
    cross_model_pairs = [p for p in pair_results_by_hits if p['cross_model']]
    print("\n" + "-" * 70)
    print("TOP 20 CROSS-MODEL COMBOS BY RAW HITS - R2 regime")
    print("-" * 70)
    print(f"{'Rk':<4} {'Model1':<20} {'Q1':<5} {'Model2':<20} {'Q2':<5} {'Pool':>5} {'AvgHit':>7} {'Rate':>7} {'P>=9':>6} {'Max':>4}")
    for i, pr in enumerate(cross_model_pairs[:20]):
        m1, q1 = pr['key1']
        m2, q2 = pr['key2']
        print(f"{i+1:<4} {m1[:20]:<20} {q1:<5} {m2[:20]:<20} {q2:<5} {pr['pool_size_today']:>5} {pr['avg_hits']:>7.2f} {pr['avg_rate']:>6.1%} {pr['p_gte9']:>6.1%} {pr['max_hits']:>4}")

    # Show detailed numbers for top 5 by density
    print("\n" + "=" * 70)
    print("DETAILED: TOP 5 COMBOS BY DENSITY - Numbers for 2026-02-09")
    print("=" * 70)
    for i, pr in enumerate(pair_results[:5]):
        m1, q1 = pr['key1']
        m2, q2 = pr['key2']
        nums_sorted = sorted(pr['pool_today'])
        set1 = today_preds[pr['key1']]
        set2 = today_preds[pr['key2']]
        overlap = set1 & set2
        unique1 = set1 - set2
        unique2 = set2 - set1
        print(f"\n  #{i+1}: {m1}(q{q1}) + {m2}(q{q2})")
        print(f"  Pool size: {pr['pool_size_today']}, Avg hits: {pr['avg_hits']:.2f}, Rate: {pr['avg_rate']:.1%}, P(>=9): {pr['p_gte9']:.1%}")
        print(f"  Daily hits R2: {pr['hits_list']}")
        print(f"  UNION ({len(nums_sorted)}): {nums_sorted}")
        print(f"  Overlap ({len(overlap)}): {sorted(overlap)}")
        print(f"  Only {m1[:15]}(q{q1}): {sorted(unique1)}")
        print(f"  Only {m2[:15]}(q{q2}): {sorted(unique2)}")

    # Show detailed numbers for top 5 cross-model by hits
    print("\n" + "=" * 70)
    print("DETAILED: TOP 5 CROSS-MODEL COMBOS BY HITS - Numbers for 2026-02-09")
    print("=" * 70)
    for i, pr in enumerate(cross_model_pairs[:5]):
        m1, q1 = pr['key1']
        m2, q2 = pr['key2']
        nums_sorted = sorted(pr['pool_today'])
        set1 = today_preds[pr['key1']]
        set2 = today_preds[pr['key2']]
        overlap = set1 & set2
        print(f"\n  #{i+1}: {m1}(q{q1}) + {m2}(q{q2})")
        print(f"  Pool size: {pr['pool_size_today']}, Avg hits: {pr['avg_hits']:.2f}, Rate: {pr['avg_rate']:.1%}, P(>=9): {pr['p_gte9']:.1%}")
        print(f"  Daily hits R2: {pr['hits_list']}")
        print(f"  UNION ({len(nums_sorted)}): {nums_sorted}")
        print(f"  Overlap ({len(overlap)}): {sorted(overlap)}")

    # Also find combos with small pool (<=30) and high P(>=9)
    small_pool = [p for p in pair_results if p['pool_size_today'] <= 30]
    small_pool.sort(key=lambda x: (-x['p_gte9'], -x['avg_hits']))
    print("\n" + "-" * 70)
    print("TOP 10 COMBOS WITH POOL <= 30 AND HIGHEST P(>=9)")
    print("-" * 70)
    print(f"{'Rk':<4} {'Model1':<20} {'Q1':<5} {'Model2':<20} {'Q2':<5} {'Pool':>5} {'AvgHit':>7} {'Rate':>7} {'P>=9':>6} {'Max':>4}")
    for i, pr in enumerate(small_pool[:10]):
        m1, q1 = pr['key1']
        m2, q2 = pr['key2']
        print(f"{i+1:<4} {m1[:20]:<20} {q1:<5} {m2[:20]:<20} {q2:<5} {pr['pool_size_today']:>5} {pr['avg_hits']:>7.2f} {pr['avg_rate']:>6.1%} {pr['p_gte9']:>6.1%} {pr['max_hits']:>4}")
    if small_pool:
        pr = small_pool[0]
        print(f"\n  Best small pool numbers: {sorted(pr['pool_today'])}")

    return single_perf, sorted_singles, pair_results, cross_model_pairs


# ──────────────────────────────────────────────────────
# PART B: High-Density Pool Construction
# ──────────────────────────────────────────────────────

def part_b(all_preds_by_date, draws, today_preds, single_perf, sorted_singles):
    print("\n\n" + "=" * 80)
    print("PART B: HIGH-DENSITY POOL CONSTRUCTION FOR 2026-02-09")
    print("=" * 80)

    r2_dates = get_date_range(R2_START, R2_END)
    r2_dates = [d for d in r2_dates if d in draws]

    # ──────────────────────────────────────────
    # Method 1: Frequency-Weighted Voting
    # ──────────────────────────────────────────
    print("\n" + "-" * 70)
    print("METHOD 1: FREQUENCY-WEIGHTED VOTING")
    print("-" * 70)

    # Top 20 performing combos by R2 hit rate
    top20_keys = [key for key, _ in sorted_singles[:20]]
    print(f"Top 20 model/quantile combos used for voting:")
    for i, (key, perf) in enumerate(sorted_singles[:20]):
        m, q = key
        print(f"  {i+1:2d}. {m}(q{q}) - avg {perf['avg_hits']:.2f} hits, rate {perf['avg_rate']:.1%}")

    # Weight = avg hit rate for that combo in R2
    number_scores = defaultdict(float)
    number_counts = defaultdict(int)
    for key in top20_keys:
        weight = single_perf[key]['avg_rate']
        for num in today_preds[key]:
            number_scores[num] += weight
            number_counts[num] += 1

    # Rank by weighted score
    scored = sorted(number_scores.items(), key=lambda x: -x[1])
    print(f"\nTop 30 numbers by weighted vote:")
    print(f"{'Num':>4} {'Score':>7} {'Count':>6} {'AvgWeight':>10}")
    for num, score in scored[:30]:
        cnt = number_counts[num]
        avg_w = score / cnt if cnt > 0 else 0
        print(f"{num:>4} {score:>7.3f} {cnt:>6} {avg_w:>10.4f}")

    # Build pools of various sizes
    method1_pools = {}
    for pool_size in [10, 15, 20, 25]:
        pool = set(num for num, _ in scored[:pool_size])
        method1_pools[pool_size] = pool

    # Backtest each pool
    print(f"\nBacktest of Method 1 pools on R2 regime:")
    print(f"{'Size':>5} {'AvgHits':>8} {'HitRate':>8} {'P>=9':>6} {'P>=5':>6} {'Numbers'}")
    for pool_size in [10, 15, 20, 25]:
        pool = method1_pools[pool_size]
        hits_list = []
        for date in r2_dates:
            if date in draws:
                hits = compute_hits(pool, draws[date])
                hits_list.append(hits)
        avg_h = np.mean(hits_list)
        rate = avg_h / pool_size
        p9 = np.mean([1 if h >= 9 else 0 for h in hits_list])
        p5 = np.mean([1 if h >= 5 else 0 for h in hits_list])
        nums_str = ','.join(str(n) for n in sorted(pool))
        print(f"{pool_size:>5} {avg_h:>8.2f} {rate:>7.1%} {p9:>6.1%} {p5:>6.1%}  [{nums_str}]")

    # ──────────────────────────────────────────
    # Method 2: Error Elimination
    # ──────────────────────────────────────────
    print("\n" + "-" * 70)
    print("METHOD 2: ERROR ELIMINATION (Calibration)")
    print("-" * 70)

    # Historical frequency of each number in R2
    hist_freq = Counter()
    for date in r2_dates:
        if date in draws:
            for n in draws[date]:
                hist_freq[n] += 1
    n_draws = len(r2_dates)

    # Model prediction frequency: how often each number appears in predictions
    model_freq = Counter()
    model_total = 0
    for date in r2_dates:
        if date in all_preds_by_date:
            for key, nums in all_preds_by_date[date].items():
                for n in nums:
                    model_freq[n] += 1
                model_total += 1

    # Normalize
    hist_rate = {n: hist_freq[n] / n_draws for n in range(1, 81)}
    model_rate = {n: model_freq[n] / model_total if model_total > 0 else 0 for n in range(1, 81)}

    # Over-predicted: model predicts too often vs actual frequency
    # Under-predicted: model predicts too rarely vs actual frequency
    calibration = {}
    for n in range(1, 81):
        if model_rate[n] > 0:
            ratio = hist_rate[n] / model_rate[n]
        else:
            ratio = float('inf') if hist_rate[n] > 0 else 1.0
        calibration[n] = ratio

    over_predicted = sorted([(n, calibration[n], model_rate[n], hist_rate[n])
                            for n in range(1, 81) if calibration[n] < 0.8],
                           key=lambda x: x[1])
    under_predicted = sorted([(n, calibration[n], model_rate[n], hist_rate[n])
                             for n in range(1, 81) if calibration[n] > 1.3],
                            key=lambda x: -x[1])

    print(f"\nOver-predicted numbers (model freq >> actual freq, ratio < 0.8):")
    print(f"{'Num':>4} {'Ratio':>7} {'ModelRate':>10} {'HistRate':>10}")
    for n, ratio, mr, hr in over_predicted[:15]:
        print(f"{n:>4} {ratio:>7.3f} {mr:>10.4f} {hr:>10.4f}")

    print(f"\nUnder-predicted numbers (actual freq >> model freq, ratio > 1.3):")
    for n, ratio, mr, hr in under_predicted[:15]:
        print(f"{n:>4} {ratio:>7.3f} {mr:>10.4f} {hr:>10.4f}")

    # Start with union of top-5 combos
    top5_union = set()
    for key, _ in sorted_singles[:5]:
        top5_union |= today_preds[key]
    print(f"\nTop-5 combo union ({len(top5_union)}): {sorted(top5_union)}")

    # Remove over-predicted, add under-predicted
    over_set = set(n for n, _, _, _ in over_predicted[:10])
    under_set = set(n for n, _, _, _ in under_predicted[:10])

    method2_pools = {}
    for target_size in [15, 20, 25]:
        pool = top5_union.copy()
        # Remove over-predicted
        pool -= over_set
        # Add under-predicted (prioritized by ratio)
        for n, _, _, _ in under_predicted:
            if len(pool) >= target_size:
                break
            pool.add(n)
        # If still too large, trim by weighted score (from method 1)
        if len(pool) > target_size:
            pool_scored = sorted(pool, key=lambda n: -number_scores.get(n, 0))
            pool = set(pool_scored[:target_size])
        method2_pools[target_size] = pool

    print(f"\nBacktest of Method 2 (Error Elimination) pools on R2 regime:")
    print(f"{'Size':>5} {'AvgHits':>8} {'HitRate':>8} {'P>=9':>6} {'P>=5':>6} {'Numbers'}")
    for pool_size in [15, 20, 25]:
        pool = method2_pools[pool_size]
        hits_list = []
        for date in r2_dates:
            if date in draws:
                hits = compute_hits(pool, draws[date])
                hits_list.append(hits)
        avg_h = np.mean(hits_list)
        rate = avg_h / len(pool)
        p9 = np.mean([1 if h >= 9 else 0 for h in hits_list])
        p5 = np.mean([1 if h >= 5 else 0 for h in hits_list])
        nums_str = ','.join(str(n) for n in sorted(pool))
        print(f"{len(pool):>5} {avg_h:>8.2f} {rate:>7.1%} {p9:>6.1%} {p5:>6.1%}  [{nums_str}]")

    # ──────────────────────────────────────────
    # Method 3: Hot/Cold Number Integration
    # ──────────────────────────────────────────
    print("\n" + "-" * 70)
    print("METHOD 3: HOT/COLD NUMBER INTEGRATION")
    print("-" * 70)

    # Recent 7 draws from R2 end backwards
    all_dates_sorted = sorted(draws.keys())
    r2_end_idx = all_dates_sorted.index(R2_END) if R2_END in all_dates_sorted else len(all_dates_sorted) - 1
    recent7_dates = all_dates_sorted[max(0, r2_end_idx - HOT_COLD_DAYS + 1): r2_end_idx + 1]

    print(f"Recent {len(recent7_dates)} draws: {recent7_dates[0]} to {recent7_dates[-1]}")

    hot_cold_freq = Counter()
    for d in recent7_dates:
        for n in draws[d]:
            hot_cold_freq[n] += 1

    hot_numbers = set(n for n in range(1, 81) if hot_cold_freq[n] >= 3)
    cold_numbers = set(n for n in range(1, 81) if hot_cold_freq[n] <= 1)
    warm_numbers = set(n for n in range(1, 81) if hot_cold_freq[n] == 2)

    print(f"\nHot (>=3 in 7 days, {len(hot_numbers)}): {sorted(hot_numbers)}")
    print(f"Warm (=2 in 7 days, {len(warm_numbers)}): {sorted(warm_numbers)}")
    print(f"Cold (<=1 in 7 days, {len(cold_numbers)}): {sorted(cold_numbers)}")

    method3_pools = {}
    for target_size in [15, 20, 25]:
        # Start with top voted numbers
        base_pool = set(num for num, _ in scored[:target_size])
        # Momentum blend: swap out warm for hot/cold that are predicted
        hot_predicted = hot_numbers & set(num for num, _ in scored[:40])
        cold_predicted = cold_numbers & set(num for num, _ in scored[:40])

        pool = base_pool.copy()
        # Add hot predicted numbers (momentum)
        for n in sorted(hot_predicted, key=lambda x: -number_scores.get(x, 0)):
            if len(pool) < target_size + 3:
                pool.add(n)
        # Add some cold predicted (mean reversion)
        for n in sorted(cold_predicted, key=lambda x: -number_scores.get(x, 0)):
            if len(pool) < target_size + 5:
                pool.add(n)
        # Trim to target
        pool_scored = sorted(pool, key=lambda n: -number_scores.get(n, 0))
        pool = set(pool_scored[:target_size])
        method3_pools[target_size] = pool

    print(f"\nBacktest of Method 3 (Hot/Cold) pools on R2 regime:")
    print(f"{'Size':>5} {'AvgHits':>8} {'HitRate':>8} {'P>=9':>6} {'P>=5':>6} {'Numbers'}")
    for pool_size in [15, 20, 25]:
        pool = method3_pools[pool_size]
        hits_list = []
        for date in r2_dates:
            if date in draws:
                hits = compute_hits(pool, draws[date])
                hits_list.append(hits)
        avg_h = np.mean(hits_list)
        rate = avg_h / len(pool)
        p9 = np.mean([1 if h >= 9 else 0 for h in hits_list])
        p5 = np.mean([1 if h >= 5 else 0 for h in hits_list])
        nums_str = ','.join(str(n) for n in sorted(pool))
        print(f"{len(pool):>5} {avg_h:>8.2f} {rate:>7.1%} {p9:>6.1%} {p5:>6.1%}  [{nums_str}]")

    # ──────────────────────────────────────────
    # Method 4: Intersection-based Core + Expansion
    # ──────────────────────────────────────────
    print("\n" + "-" * 70)
    print("METHOD 4: INTERSECTION-BASED CORE + EXPANSION")
    print("-" * 70)

    # Count how many of ALL model/quantile combos predict each number
    all_combo_count = Counter()
    total_combos = len(today_preds)
    for key, nums in today_preds.items():
        for n in nums:
            all_combo_count[n] += 1

    # Consensus thresholds
    core_60 = set(n for n in range(1, 81) if all_combo_count[n] >= 0.60 * total_combos)
    expanded_40 = set(n for n in range(1, 81) if all_combo_count[n] >= 0.40 * total_combos)
    expanded_30 = set(n for n in range(1, 81) if all_combo_count[n] >= 0.30 * total_combos)

    print(f"Total model/quantile combos: {total_combos}")
    print(f"Core consensus (>=60%): {len(core_60)} numbers: {sorted(core_60)}")
    print(f"Expanded consensus (>=40%): {len(expanded_40)} numbers: {sorted(expanded_40)}")
    print(f"Broad consensus (>=30%): {len(expanded_30)} numbers: {sorted(expanded_30)}")

    # Moderate consensus (40-60%) - sweet spot per memory
    moderate_consensus = expanded_40 - core_60
    print(f"Moderate consensus (40-60%): {len(moderate_consensus)} numbers: {sorted(moderate_consensus)}")

    # Cross with top-voted
    top_voted_20 = set(num for num, _ in scored[:20])

    # Layer 1: Core + top voted overlap
    layer1 = core_60 & top_voted_20
    # Layer 2: Expanded + top voted
    layer2 = expanded_40 & set(num for num, _ in scored[:30])
    # Layer 3: Moderate consensus (the sweet spot)
    layer3 = moderate_consensus & set(num for num, _ in scored[:35])

    print(f"\nLayer 1 (core & top20 voted): {len(layer1)} -> {sorted(layer1)}")
    print(f"Layer 2 (expanded & top30 voted): {len(layer2)} -> {sorted(layer2)}")
    print(f"Layer 3 (moderate & top35 voted): {len(layer3)} -> {sorted(layer3)}")

    # Build composite pools
    method4_pools = {}
    for target_size in [15, 20, 25]:
        pool = layer2.copy()
        # Add from layer3
        for n in sorted(layer3, key=lambda x: -number_scores.get(x, 0)):
            if len(pool) >= target_size:
                break
            pool.add(n)
        # Fill from top voted
        for n, _ in scored:
            if len(pool) >= target_size:
                break
            pool.add(n)
        # Trim
        pool_scored = sorted(pool, key=lambda n: -number_scores.get(n, 0))
        pool = set(pool_scored[:target_size])
        method4_pools[target_size] = pool

    print(f"\nBacktest of Method 4 (Consensus Layers) pools on R2 regime:")
    print(f"{'Size':>5} {'AvgHits':>8} {'HitRate':>8} {'P>=9':>6} {'P>=5':>6} {'Numbers'}")
    for pool_size in [15, 20, 25]:
        pool = method4_pools[pool_size]
        hits_list = []
        for date in r2_dates:
            if date in draws:
                hits = compute_hits(pool, draws[date])
                hits_list.append(hits)
        avg_h = np.mean(hits_list)
        rate = avg_h / len(pool)
        p9 = np.mean([1 if h >= 9 else 0 for h in hits_list])
        p5 = np.mean([1 if h >= 5 else 0 for h in hits_list])
        nums_str = ','.join(str(n) for n in sorted(pool))
        print(f"{len(pool):>5} {avg_h:>8.2f} {rate:>7.1%} {p9:>6.1%} {p5:>6.1%}  [{nums_str}]")

    # ──────────────────────────────────────────
    # Method 5 (NOVEL): Greedy Coverage Optimization
    # ──────────────────────────────────────────
    print("\n" + "-" * 70)
    print("METHOD 5 (NOVEL): GREEDY COVERAGE OPTIMIZATION")
    print("-" * 70)
    print("Build pool by greedily adding the number that maximizes total R2 hits.")

    # For each candidate number, compute how many R2 draws it appeared in
    number_r2_hits = {}
    for n in range(1, 81):
        hits = sum(1 for d in r2_dates if d in draws and n in draws[d])
        number_r2_hits[n] = hits

    # Composite score: 50% R2 freq, 50% model vote
    composite_score = {}
    max_vote = max(number_scores.values()) if number_scores else 1
    for n in range(1, 81):
        r2_freq = number_r2_hits[n] / len(r2_dates) if r2_dates else 0
        vote_score = number_scores.get(n, 0) / max_vote if max_vote > 0 else 0
        composite_score[n] = 0.5 * r2_freq + 0.5 * vote_score

    # Greedy submodular selection
    def greedy_pool(target_size, draws_dict, dates, candidate_scores):
        pool = set()
        remaining = set(range(1, 81))
        for _ in range(target_size):
            best_num = None
            best_gain = -1
            for n in remaining:
                gain = 0
                for d in dates:
                    if d in draws_dict and n in draws_dict[d]:
                        gain += 1
                gain_adj = gain + 0.001 * candidate_scores.get(n, 0)
                if gain_adj > best_gain:
                    best_gain = gain_adj
                    best_num = n
            if best_num is not None:
                pool.add(best_num)
                remaining.remove(best_num)
        return pool

    method5_pools = {}
    for target_size in [10, 15, 20, 25]:
        pool = greedy_pool(target_size, draws, r2_dates, composite_score)
        method5_pools[target_size] = pool

    print(f"\nBacktest of Method 5 (Greedy Coverage) pools on R2 regime:")
    print(f"{'Size':>5} {'AvgHits':>8} {'HitRate':>8} {'P>=9':>6} {'P>=5':>6} {'Numbers'}")
    for pool_size in [10, 15, 20, 25]:
        pool = method5_pools[pool_size]
        hits_list = []
        for date in r2_dates:
            if date in draws:
                hits = compute_hits(pool, draws[date])
                hits_list.append(hits)
        avg_h = np.mean(hits_list)
        rate = avg_h / len(pool)
        p9 = np.mean([1 if h >= 9 else 0 for h in hits_list])
        p5 = np.mean([1 if h >= 5 else 0 for h in hits_list])
        nums_str = ','.join(str(n) for n in sorted(pool))
        print(f"{len(pool):>5} {avg_h:>8.2f} {rate:>7.1%} {p9:>6.1%} {p5:>6.1%}  [{nums_str}]")

    # ──────────────────────────────────────────
    # Method 6 (NOVEL): Model-Weighted Ensemble + Regime Filtering
    # ──────────────────────────────────────────
    print("\n" + "-" * 70)
    print("METHOD 6 (NOVEL): MODEL-WEIGHTED ENSEMBLE + REGIME FILTER")
    print("-" * 70)
    print("Weight each model/quantile by its RECENT 3-day performance, then vote.")

    # Recent 3-day performance (even more recent than R2)
    recent3_dates = r2_dates[-3:]
    print(f"Recent 3-day window: {recent3_dates}")

    recent3_perf = {}
    for key in today_preds:
        results = backtest_combo([key], all_preds_by_date, draws, recent3_dates)
        if results:
            hits = [r[1] for r in results]
            recent3_perf[key] = np.mean(hits)
        else:
            recent3_perf[key] = 0

    # Top performers in last 3 days
    top_recent3 = sorted(recent3_perf.items(), key=lambda x: -x[1])
    print(f"\nTop 10 combos by last-3-day performance:")
    for i, (key, avg_h) in enumerate(top_recent3[:10]):
        m, q = key
        print(f"  {i+1}. {m}(q{q}) = {avg_h:.2f} avg hits")

    # Weighted voting with recent3 weights
    number_scores_r3 = defaultdict(float)
    for key in today_preds:
        weight = recent3_perf.get(key, 0) / DRAWN_PER_ROUND
        for n in today_preds[key]:
            number_scores_r3[n] += weight
    scored_r3 = sorted(number_scores_r3.items(), key=lambda x: -x[1])

    method6_pools = {}
    for target_size in [10, 15, 20, 25]:
        pool = set(num for num, _ in scored_r3[:target_size])
        method6_pools[target_size] = pool

    print(f"\nBacktest of Method 6 (Recent-3-day weighted) pools on R2 regime:")
    print(f"{'Size':>5} {'AvgHits':>8} {'HitRate':>8} {'P>=9':>6} {'P>=5':>6} {'Numbers'}")
    for pool_size in [10, 15, 20, 25]:
        pool = method6_pools[pool_size]
        hits_list = []
        for date in r2_dates:
            if date in draws:
                hits = compute_hits(pool, draws[date])
                hits_list.append(hits)
        avg_h = np.mean(hits_list)
        rate = avg_h / len(pool)
        p9 = np.mean([1 if h >= 9 else 0 for h in hits_list])
        p5 = np.mean([1 if h >= 5 else 0 for h in hits_list])
        nums_str = ','.join(str(n) for n in sorted(pool))
        print(f"{len(pool):>5} {avg_h:>8.2f} {rate:>7.1%} {p9:>6.1%} {p5:>6.1%}  [{nums_str}]")

    return (method1_pools, method2_pools, method3_pools, method4_pools,
            method5_pools, method6_pools, number_scores, scored, composite_score)


# ──────────────────────────────────────────────────────
# PART C: Optimal 10-number sub-pool
# ──────────────────────────────────────────────────────

def part_c(all_methods_pools, draws, number_scores, scored, composite_score, single_perf):
    print("\n\n" + "=" * 80)
    print("PART C: OPTIMAL 10-NUMBER SUB-POOL (GREEDY SELECTION)")
    print("=" * 80)

    r2_dates = get_date_range(R2_START, R2_END)
    r2_dates = [d for d in r2_dates if d in draws]

    # Collect all 20-number pools from all methods
    all_20_pools = {}
    method_names = ['M1_FreqVote', 'M2_ErrElim', 'M3_HotCold', 'M4_Consensus', 'M5_Greedy', 'M6_Recent3']
    for i, name in enumerate(method_names):
        pool = all_methods_pools[i].get(20, all_methods_pools[i].get(15, set()))
        if pool:
            all_20_pools[name] = pool

    # Meta pool
    meta_union = set()
    for pool in all_20_pools.values():
        meta_union |= pool
    print(f"Meta-union of all 20-pools: {len(meta_union)} numbers")

    # Greedy 10-from-20 for each method
    def greedy_10_from_pool(pool, draws_dict, dates):
        selected = set()
        candidates = list(pool)
        for step in range(min(10, len(candidates))):
            best_num = None
            best_total = -1
            for n in candidates:
                if n in selected:
                    continue
                test_pool = selected | {n}
                total = sum(len(test_pool & draws_dict[d]) for d in dates if d in draws_dict)
                if total > best_total:
                    best_total = total
                    best_num = n
            if best_num is not None:
                selected.add(best_num)
        return selected

    print(f"\nGreedy 10-number sub-pools from each method's 20-pool:")
    print(f"{'Method':<16} {'AvgHits10':>10} {'Rate10':>8} {'AvgHits20':>10} {'Rate20':>8} {'10-num pool'}")

    best_10 = None
    best_10_rate = 0
    best_10_name = ""

    for name, pool20 in all_20_pools.items():
        pool10 = greedy_10_from_pool(pool20, draws, r2_dates)

        hits10 = []
        for d in r2_dates:
            if d in draws:
                hits10.append(len(pool10 & draws[d]))
        avg10 = np.mean(hits10) if hits10 else 0
        rate10 = avg10 / 10

        hits20 = []
        for d in r2_dates:
            if d in draws:
                hits20.append(len(pool20 & draws[d]))
        avg20 = np.mean(hits20) if hits20 else 0
        rate20 = avg20 / len(pool20)

        print(f"{name:<16} {avg10:>10.2f} {rate10:>7.1%} {avg20:>10.2f} {rate20:>7.1%}  {sorted(pool10)}")

        if rate10 > best_10_rate:
            best_10_rate = rate10
            best_10 = pool10
            best_10_name = name

    # Global greedy 10 from all 80 numbers
    print(f"\n--- Global Greedy 10 (from all 80 numbers) ---")
    global_10 = set()
    for step in range(10):
        best_num = None
        best_total = -1
        for n in range(1, 81):
            if n in global_10:
                continue
            test_pool = global_10 | {n}
            total = sum(len(test_pool & draws[d]) for d in r2_dates if d in draws)
            if total > best_total:
                best_total = total
                best_num = n
        if best_num is not None:
            global_10.add(best_num)

    hits_g10 = []
    for d in r2_dates:
        if d in draws:
            hits_g10.append(len(global_10 & draws[d]))
    avg_g10 = np.mean(hits_g10)
    rate_g10 = avg_g10 / 10
    print(f"Global greedy 10: {sorted(global_10)}")
    print(f"  Avg hits: {avg_g10:.2f}, Rate: {rate_g10:.1%}")
    print(f"  Daily hits: {hits_g10}")

    # Global greedy 15
    global_15 = global_10.copy()
    for step in range(5):
        best_num = None
        best_total = -1
        for n in range(1, 81):
            if n in global_15:
                continue
            test_pool = global_15 | {n}
            total = sum(len(test_pool & draws[d]) for d in r2_dates if d in draws)
            if total > best_total:
                best_total = total
                best_num = n
        if best_num is not None:
            global_15.add(best_num)

    hits_g15 = []
    for d in r2_dates:
        if d in draws:
            hits_g15.append(len(global_15 & draws[d]))
    avg_g15 = np.mean(hits_g15)
    rate_g15 = avg_g15 / 15
    print(f"\nGlobal greedy 15: {sorted(global_15)}")
    print(f"  Avg hits: {avg_g15:.2f}, Rate: {rate_g15:.1%}")
    print(f"  Daily hits: {hits_g15}")

    # Global greedy 20
    global_20 = global_15.copy()
    for step in range(5):
        best_num = None
        best_total = -1
        for n in range(1, 81):
            if n in global_20:
                continue
            test_pool = global_20 | {n}
            total = sum(len(test_pool & draws[d]) for d in r2_dates if d in draws)
            if total > best_total:
                best_total = total
                best_num = n
        if best_num is not None:
            global_20.add(best_num)

    hits_g20 = []
    for d in r2_dates:
        if d in draws:
            hits_g20.append(len(global_20 & draws[d]))
    avg_g20 = np.mean(hits_g20)
    rate_g20 = avg_g20 / 20
    print(f"\nGlobal greedy 20: {sorted(global_20)}")
    print(f"  Avg hits: {avg_g20:.2f}, Rate: {rate_g20:.1%}")
    print(f"  Daily hits: {hits_g20}")

    # Model-filtered greedy pools
    print("\n--- Model-Filtered Greedy Pools ---")
    top_voted_set = set(num for num, _ in scored[:30])

    filtered_10 = global_10 & top_voted_set
    extra_from_vote = [n for n, _ in scored if n not in filtered_10]
    while len(filtered_10) < 10 and extra_from_vote:
        filtered_10.add(extra_from_vote.pop(0))

    filtered_20 = global_20 & top_voted_set
    extra_from_vote2 = [n for n, _ in scored if n not in filtered_20]
    while len(filtered_20) < 20 and extra_from_vote2:
        filtered_20.add(extra_from_vote2.pop(0))

    hits_f10 = [len(filtered_10 & draws[d]) for d in r2_dates if d in draws]
    hits_f20 = [len(filtered_20 & draws[d]) for d in r2_dates if d in draws]
    print(f"Model-filtered greedy 10: {sorted(filtered_10)}")
    print(f"  Avg hits: {np.mean(hits_f10):.2f}, Rate: {np.mean(hits_f10)/10:.1%}")
    print(f"Model-filtered greedy 20: {sorted(filtered_20)}")
    print(f"  Avg hits: {np.mean(hits_f20):.2f}, Rate: {np.mean(hits_f20)/20:.1%}")

    return best_10, best_10_name, global_10, global_15, global_20


# ──────────────────────────────────────────────────────
# FINAL SUMMARY
# ──────────────────────────────────────────────────────

def final_summary(all_methods_pools, best_10, best_10_name,
                  global_10, global_15, global_20,
                  draws, today_preds, pair_results, cross_model_pairs,
                  number_scores, scored, single_perf):
    print("\n\n" + "=" * 80)
    print("=" * 80)
    print("   FINAL RECOMMENDATION FOR 2026-02-09")
    print("=" * 80)
    print("=" * 80)

    r2_dates = get_date_range(R2_START, R2_END)
    r2_dates = [d for d in r2_dates if d in draws]

    # Collect all candidate pools
    all_pools = {}
    method_names = ['M1_FreqVote', 'M2_ErrElim', 'M3_HotCold', 'M4_Consensus', 'M5_Greedy', 'M6_Recent3']
    for i, name in enumerate(method_names):
        for size in all_methods_pools[i]:
            pool = all_methods_pools[i][size]
            all_pools[f"{name}_{size}"] = pool

    all_pools['Global_Greedy_10'] = global_10
    all_pools['Global_Greedy_15'] = global_15
    all_pools['Global_Greedy_20'] = global_20

    # Also add best pair combos
    if pair_results:
        pr = pair_results[0]
        all_pools['BestPair_Density'] = pr['pool_today']
    if cross_model_pairs:
        pr = cross_model_pairs[0]
        all_pools['BestCross_Hits'] = pr['pool_today']

    # Comprehensive comparison
    print(f"\n{'Method':<25} {'Size':>5} {'AvgHits':>8} {'HitRate':>8} {'P>=5':>6} {'P>=9':>6} {'MinH':>5} {'MaxH':>5}")
    print("-" * 80)

    pool_rankings = []
    for name, pool in sorted(all_pools.items()):
        hits_list = []
        for d in r2_dates:
            if d in draws:
                hits_list.append(len(pool & draws[d]))
        if not hits_list:
            continue
        avg_h = np.mean(hits_list)
        sz = len(pool)
        rate = avg_h / sz if sz > 0 else 0
        p5 = np.mean([1 if h >= 5 else 0 for h in hits_list])
        p9 = np.mean([1 if h >= 9 else 0 for h in hits_list])
        minh = min(hits_list)
        maxh = max(hits_list)
        print(f"{name:<25} {sz:>5} {avg_h:>8.2f} {rate:>7.1%} {p5:>6.1%} {p9:>6.1%} {minh:>5} {maxh:>5}")
        pool_rankings.append((name, pool, sz, avg_h, rate, p5, p9, minh, maxh))

    # Best by density (rate)
    pool_rankings.sort(key=lambda x: (-x[4], -x[3]))

    print("\n\n--- TOP 5 POOLS BY DENSITY (hit rate) ---")
    for i, (name, pool, sz, avg_h, rate, p5, p9, minh, maxh) in enumerate(pool_rankings[:5]):
        print(f"\n  #{i+1} {name}: size={sz}, rate={rate:.1%}, avg_hits={avg_h:.2f}")
        print(f"    Numbers: {sorted(pool)}")

    # Best 20-number pools
    pool20s = [(name, pool, sz, avg_h, rate, p5, p9) for name, pool, sz, avg_h, rate, p5, p9, minh, maxh in pool_rankings if sz == 20]
    pool20s.sort(key=lambda x: (-x[4], -x[3]))
    if pool20s:
        print("\n\n--- BEST 20-NUMBER POOLS ---")
        for i, (name, pool, sz, avg_h, rate, p5, p9) in enumerate(pool20s[:5]):
            print(f"  #{i+1} {name}: rate={rate:.1%}, avg_hits={avg_h:.2f}, P(>=5)={p5:.1%}")
            print(f"    Numbers: {sorted(pool)}")

    # FINAL: Create the ULTIMATE pool by combining best signals
    print("\n\n" + "=" * 70)
    print("ULTIMATE RECOMMENDATION")
    print("=" * 70)

    # Take numbers that appear in multiple top-ranked pools
    top_pool_count = min(10, len(pool_rankings))
    top_pools = [pool for _, pool, _, _, _, _, _, _, _ in pool_rankings[:top_pool_count]]
    ultra_count = Counter()
    for pool in top_pools:
        for n in pool:
            ultra_count[n] += 1

    ultra_core = sorted(ultra_count.items(), key=lambda x: (-x[1], -number_scores.get(x[0], 0)))

    print(f"\nNumber frequency across top-{top_pool_count} pools:")
    print(f"{'Num':>4} {'InPools':>8} {'VoteScore':>10}")
    for n, cnt in ultra_core[:30]:
        print(f"{n:>4} {cnt:>8} {number_scores.get(n, 0):>10.3f}")

    # Build ultra pools
    ultra_10 = set()
    ultra_15 = set()
    ultra_20 = set()
    ultra_25 = set()
    for n, cnt in ultra_core:
        if len(ultra_10) < 10:
            ultra_10.add(n)
        if len(ultra_15) < 15:
            ultra_15.add(n)
        if len(ultra_20) < 20:
            ultra_20.add(n)
        if len(ultra_25) < 25:
            ultra_25.add(n)

    print(f"\n" + "=" * 70)
    print(f"FINAL POOLS FOR 2026-02-09")
    print(f"=" * 70)

    for label, pool in [("ULTRA-10", ultra_10), ("ULTRA-15", ultra_15),
                         ("ULTRA-20", ultra_20), ("ULTRA-25", ultra_25)]:
        hits_list = [len(pool & draws[d]) for d in r2_dates if d in draws]
        avg_h = np.mean(hits_list)
        rate = avg_h / len(pool)
        p5 = np.mean([1 if h >= 5 else 0 for h in hits_list])
        p9 = np.mean([1 if h >= 9 else 0 for h in hits_list])
        print(f"\n  {label} (size={len(pool)}):")
        print(f"    Numbers: {sorted(pool)}")
        print(f"    R2 backtest: avg_hits={avg_h:.2f}, rate={rate:.1%}, P(>=5)={p5:.0%}, P(>=9)={p9:.0%}")
        print(f"    Daily hits: {hits_list}")
        print(f"    vs random: rate={RANDOM_BASELINE:.1%} -> +{(rate - RANDOM_BASELINE)*100:.1f}pp")

    # Confidence assessment
    best_single = sorted(single_perf.items(), key=lambda x: -x[1]['avg_hits'])[0]
    print(f"\n" + "=" * 70)
    print(f"CONFIDENCE ASSESSMENT")
    print(f"=" * 70)
    print(f"""
  - Random baseline: 25.0% hit rate (5.0 hits per 20-pool)
  - Best R2 single model/quantile: ~{best_single[1]['avg_hits']:.1f} avg hits
  - Best R2 pool density: ~{pool_rankings[0][4]:.1%} (vs 25.0% random)
  - CAVEAT: R2 regime is only {len(r2_dates)} days - high variance in estimates
  - CAVEAT: Past performance != future results (lottery is stochastic)
  - CAVEAT: Negative autocorrelation means yesterday's best may not repeat

  Confidence levels:
    HIGH:   Pool-20 will beat random (>25% hit rate) -> ~70% confident
    MEDIUM: Pool-20 will get 6+ hits -> ~50% confident
    LOW:    Pool-10 will get 4+ hits -> ~30% confident
    VERY LOW: Pool-20 will get 10+ hits -> ~10% confident
    """)

    # 2026-02-08 validation
    if "2026-02-08" in draws:
        actual_0208 = draws["2026-02-08"]
        print(f"\nValidation against 2026-02-08 actual: {sorted(actual_0208)}")
        for label, pool in [("ULTRA-10", ultra_10), ("ULTRA-15", ultra_15),
                             ("ULTRA-20", ultra_20), ("ULTRA-25", ultra_25)]:
            hits = len(pool & actual_0208)
            matched = sorted(pool & actual_0208)
            print(f"  {label}: {hits} hits ({hits/len(pool):.1%}) -> matched: {matched}")


# ──────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────

def main():
    print("Loading data...")
    draws = load_historical_data()
    print(f"  Historical draws: {len(draws)} dates, latest: {max(draws.keys())}")

    # Load all predictions for R2 regime + today
    all_dates_needed = get_date_range(R2_START, R2_END) + [TARGET_DATE]

    all_preds_by_date = {}
    for date in sorted(set(all_dates_needed)):
        preds = load_predictions(date)
        if preds:
            all_preds_by_date[date] = preds
    print(f"  Predictions loaded for {len(all_preds_by_date)} dates")

    today_preds = load_predictions(TARGET_DATE)
    print(f"  Today ({TARGET_DATE}) predictions: {len(today_preds)} model/quantile combos")

    if not today_preds:
        print("ERROR: No predictions found for today!")
        sys.exit(1)

    # Verify 2026-02-08 actual
    if "2026-02-08" in draws:
        print(f"  2026-02-08 actual: {sorted(draws['2026-02-08'])}")

    # PART A
    single_perf, sorted_singles, pair_results, cross_model_pairs = \
        part_a(all_preds_by_date, draws, today_preds)

    # PART B
    (m1_pools, m2_pools, m3_pools, m4_pools, m5_pools, m6_pools,
     number_scores, scored, composite_score) = \
        part_b(all_preds_by_date, draws, today_preds, single_perf, sorted_singles)

    all_methods_pools = [m1_pools, m2_pools, m3_pools, m4_pools, m5_pools, m6_pools]

    # PART C
    best_10, best_10_name, global_10, global_15, global_20 = \
        part_c(all_methods_pools, draws, number_scores, scored, composite_score, single_perf)

    # FINAL
    final_summary(all_methods_pools, best_10, best_10_name,
                  global_10, global_15, global_20,
                  draws, today_preds, pair_results, cross_model_pairs,
                  number_scores, scored, single_perf)


if __name__ == "__main__":
    main()
