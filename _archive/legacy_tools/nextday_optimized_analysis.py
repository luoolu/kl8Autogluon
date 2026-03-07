#!/usr/bin/env python3
"""
Next-Day Optimized Prediction Analysis for KL8 Lottery
======================================================
Analyzes recent performance windows (R2 regime, last-7-day) to build
an optimized recommendation for 2026-02-09.

Author: Claude Code
Date: 2026-02-09
"""

import pandas as pd
import numpy as np
from pathlib import Path
from collections import Counter
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# Configuration
# ============================================================
BASE_DIR = Path("/home/luolu/PycharmProjects/kl8Autogluon")
DATA_FILE = BASE_DIR / "Data" / "kl8_data.csv"
FORECAST_DIR = BASE_DIR / "Forecasted" / "kl8"
TODAY_DATE = "2026-02-09"
YESTERDAY_DATE = "2026-02-08"

# Regime dates
R2_START = "2026-01-28"
R2_END = "2026-02-08"
LAST7_START = "2026-02-02"
LAST7_END = "2026-02-08"
FULL_START = "2026-01-02"
FULL_END = "2026-02-08"

# Yesterday's recommendations to evaluate
YESTERDAY_CORE8 = {4, 24, 26, 31, 43, 44, 65, 70}
YESTERDAY_TOP20 = {2, 4, 8, 20, 24, 26, 27, 28, 31, 34, 35, 43, 44, 48, 52, 53, 55, 62, 65, 70}

# High-dim pool numbers
HIGHDIM_POOL = {11, 15, 19, 22, 26, 27, 28, 30, 31, 34, 43, 49, 53, 55, 62}

# Actual results for 2026-02-08
ACTUAL_0208 = {3, 5, 13, 17, 22, 27, 36, 38, 40, 43, 49, 50, 51, 61, 62, 64, 68, 73, 78, 80}

QUANTILES = ['0.1', '0.2', '0.3', '0.4', '0.5', '0.6', '0.7', '0.8', '0.9']
RANDOM_BASELINE = 0.25  # 20/80

# ============================================================
# Data Loading
# ============================================================

def load_actual_results():
    """Load actual lottery results from kl8_data.csv"""
    df = pd.read_csv(DATA_FILE)
    results = {}
    for _, row in df.iterrows():
        date_str = str(row['date'])
        nums = set()
        for i in range(1, 21):
            nums.add(int(row[f'num_{i}']))
        results[date_str] = nums
    return results


def load_predictions(date_str):
    """Load predictions for a specific date"""
    pred_file = FORECAST_DIR / date_str / "predictions.csv"
    if not pred_file.exists():
        return None
    df = pd.read_csv(pred_file)
    # Filter out 'mean' quantile, keep only numeric quantiles
    df = df[df['quantile'].isin(QUANTILES)]
    predictions = {}
    for _, row in df.iterrows():
        model = row['model']
        quantile = str(row['quantile'])
        nums = set()
        for i in range(1, 21):
            val = int(row[f'number_{i}'])
            if 1 <= val <= 80:
                nums.add(val)
        key = (model, quantile)
        predictions[key] = nums
    return predictions


def compute_hit_rate(predicted_set, actual_set):
    """Compute hit rate = |intersection| / |actual| (actual always has 20)"""
    if not predicted_set or not actual_set:
        return 0.0
    return len(predicted_set & actual_set) / len(actual_set)


# ============================================================
# Main Analysis
# ============================================================

def main():
    print("=" * 80)
    print("  KL8 NEXT-DAY OPTIMIZED ANALYSIS")
    print(f"  Target prediction date: {TODAY_DATE}")
    print(f"  Analysis date: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print("=" * 80)

    # Load data
    actual_results = load_actual_results()
    
    # Determine all available prediction dates (with actual results to compare)
    all_pred_dates = sorted([
        d.name for d in FORECAST_DIR.iterdir()
        if d.is_dir() and (d / "predictions.csv").exists()
        and d.name in actual_results  # must have actual results to evaluate
        and d.name != TODAY_DATE  # exclude today (no actual yet)
    ])
    
    print(f"\n  Available dates with both predictions and actuals: {len(all_pred_dates)}")
    print(f"  Range: {all_pred_dates[0]} to {all_pred_dates[-1]}")
    
    # Define windows
    full_dates = [d for d in all_pred_dates if FULL_START <= d <= FULL_END]
    r2_dates = [d for d in all_pred_dates if R2_START <= d <= R2_END]
    last7_dates = [d for d in all_pred_dates if LAST7_START <= d <= LAST7_END]
    
    print(f"\n  Full period: {len(full_dates)} days ({FULL_START} to {FULL_END})")
    print(f"  R2 regime:   {len(r2_dates)} days ({R2_START} to {R2_END})")
    print(f"  Last 7 days: {len(last7_dates)} days ({LAST7_START} to {LAST7_END})")
    
    # ============================================================
    # Compute hit rates for each combo across windows
    # ============================================================
    
    # Collect all model/quantile combos
    sample_preds = load_predictions(all_pred_dates[-1])
    all_combos = sorted(sample_preds.keys())
    
    def compute_window_stats(dates, label):
        """Compute hit rates for all combos over a date window"""
        combo_hits = {combo: [] for combo in all_combos}
        
        for date_str in dates:
            preds = load_predictions(date_str)
            actual = actual_results[date_str]
            if preds is None:
                continue
            for combo in all_combos:
                if combo in preds:
                    hr = compute_hit_rate(preds[combo], actual)
                    combo_hits[combo].append(hr)
        
        # Compute mean and std
        stats = {}
        for combo, hits in combo_hits.items():
            if hits:
                stats[combo] = {
                    'mean': np.mean(hits),
                    'std': np.std(hits),
                    'min': np.min(hits),
                    'max': np.max(hits),
                    'n': len(hits),
                    'hits_list': hits,
                    'last_hr': hits[-1] if hits else 0.0,
                }
        return stats
    
    print("\n  Computing hit rates for all windows...")
    full_stats = compute_window_stats(full_dates, "Full")
    r2_stats = compute_window_stats(r2_dates, "R2")
    last7_stats = compute_window_stats(last7_dates, "Last7")
    
    # ============================================================
    # SECTION 1: R2 Regime Top Performers
    # ============================================================
    print("\n" + "=" * 80)
    print("  SECTION 1: R2 REGIME TOP PERFORMERS (2026-01-28 to 2026-02-08)")
    print("=" * 80)
    
    r2_ranked = sorted(r2_stats.items(), key=lambda x: x[1]['mean'], reverse=True)
    
    print(f"\n  {'Rank':<5} {'Model':<35} {'Quantile':<10} {'R2 Mean':>9} {'Full Mean':>10} {'Delta':>8} {'R2 Std':>8} {'R2 Last':>8}")
    print("  " + "-" * 93)
    
    for rank, (combo, stats) in enumerate(r2_ranked[:30], 1):
        model, quant = combo
        full_mean = full_stats.get(combo, {}).get('mean', 0)
        delta = stats['mean'] - full_mean
        delta_str = f"{delta:+.2%}"
        print(f"  {rank:<5} {model:<35} {quant:<10} {stats['mean']:>8.2%} {full_mean:>9.2%} {delta_str:>8} {stats['std']:>7.2%} {stats['last_hr']:>7.2%}")
    
    # ============================================================
    # SECTION 2: Last-7-Day Top Performers
    # ============================================================
    print("\n" + "=" * 80)
    print("  SECTION 2: LAST-7-DAY TOP PERFORMERS (2026-02-02 to 2026-02-08)")
    print("=" * 80)
    
    last7_ranked = sorted(last7_stats.items(), key=lambda x: x[1]['mean'], reverse=True)
    
    print(f"\n  {'Rank':<5} {'Model':<35} {'Quantile':<10} {'7d Mean':>9} {'R2 Mean':>9} {'Full Mean':>10} {'7d Std':>8} {'7d Last':>8}")
    print("  " + "-" * 98)
    
    for rank, (combo, stats) in enumerate(last7_ranked[:30], 1):
        model, quant = combo
        r2_mean = r2_stats.get(combo, {}).get('mean', 0)
        full_mean = full_stats.get(combo, {}).get('mean', 0)
        print(f"  {rank:<5} {model:<35} {quant:<10} {stats['mean']:>8.2%} {r2_mean:>8.2%} {full_mean:>9.2%} {stats['std']:>7.2%} {stats['last_hr']:>7.2%}")
    
    # ============================================================
    # SECTION 3: Yesterday's Recommendation Performance
    # ============================================================
    print("\n" + "=" * 80)
    print("  SECTION 3: YESTERDAY'S RECOMMENDATION PERFORMANCE (2026-02-08)")
    print("=" * 80)
    
    actual_0208 = actual_results.get(YESTERDAY_DATE, ACTUAL_0208)
    
    core8_hits = YESTERDAY_CORE8 & actual_0208
    top20_hits = YESTERDAY_TOP20 & actual_0208
    
    print(f"\n  Actual 2026-02-08: {sorted(actual_0208)}")
    print(f"\n  Core 8 recommendation: {sorted(YESTERDAY_CORE8)}")
    print(f"  Core 8 hits: {sorted(core8_hits)} ({len(core8_hits)}/8 = {len(core8_hits)/8:.1%})")
    print(f"  Core 8 hit rate (vs 20 actual): {len(core8_hits)/20:.1%}")
    
    print(f"\n  Top 20 recommendation: {sorted(YESTERDAY_TOP20)}")
    print(f"  Top 20 hits: {sorted(top20_hits)} ({len(top20_hits)}/20 = {len(top20_hits)/20:.1%})")
    print(f"  Top 20 hit rate: {len(top20_hits)/20:.1%} (random baseline: 25%)")
    
    # Which recommended numbers did NOT appear?
    core8_miss = YESTERDAY_CORE8 - actual_0208
    top20_miss = YESTERDAY_TOP20 - actual_0208
    print(f"\n  Core 8 misses: {sorted(core8_miss)}")
    print(f"  Top 20 misses: {sorted(top20_miss)}")
    
    # Which actual numbers were NOT in top 20?
    missed_actual = actual_0208 - YESTERDAY_TOP20
    print(f"  Actual numbers missed by top 20: {sorted(missed_actual)}")
    
    # Check highdim pool performance
    highdim_hits = HIGHDIM_POOL & actual_0208
    print(f"\n  Highdim pool {sorted(HIGHDIM_POOL)}")
    print(f"  Highdim pool hits: {sorted(highdim_hits)} ({len(highdim_hits)/15:.1%} of pool)")
    print(f"  Highdim hit rate (vs 20 actual): {len(highdim_hits)/20:.1%}")
    
    # ============================================================
    # SECTION 4: Today's Predictions from Top Combos
    # ============================================================
    print("\n" + "=" * 80)
    print("  SECTION 4: TODAY'S PREDICTIONS (2026-02-09) FROM TOP COMBOS")
    print("=" * 80)
    
    today_preds = load_predictions(TODAY_DATE)
    if today_preds is None:
        print("  ERROR: No predictions found for today!")
        return
    
    # Show top-performing combos' predictions for today
    print(f"\n  --- Top R2 combos' predictions for {TODAY_DATE} ---")
    print(f"  {'Model':<35} {'Q':<5} {'R2 HR':>7} {'7d HR':>7} {'Predicted Numbers'}")
    print("  " + "-" * 100)
    
    for combo, stats in r2_ranked[:15]:
        model, quant = combo
        if combo in today_preds:
            nums = sorted(today_preds[combo])
            l7_mean = last7_stats.get(combo, {}).get('mean', 0)
            print(f"  {model:<35} {quant:<5} {stats['mean']:>6.1%} {l7_mean:>6.1%}  {nums}")
    
    print(f"\n  --- Top Last-7-day combos' predictions for {TODAY_DATE} ---")
    print(f"  {'Model':<35} {'Q':<5} {'7d HR':>7} {'R2 HR':>7} {'Predicted Numbers'}")
    print("  " + "-" * 100)
    
    for combo, stats in last7_ranked[:15]:
        model, quant = combo
        if combo in today_preds:
            nums = sorted(today_preds[combo])
            r2_mean = r2_stats.get(combo, {}).get('mean', 0)
            print(f"  {model:<35} {quant:<5} {stats['mean']:>6.1%} {r2_mean:>6.1%}  {nums}")

    # ============================================================
    # SECTION 5: Build Optimized Recommendation
    # ============================================================
    print("\n" + "=" * 80)
    print("  SECTION 5: NEXT-DAY OPTIMIZED RECOMMENDATION FOR 2026-02-09")
    print("=" * 80)
    
    # --- Strategy: Weighted voting across recent top combos ---
    # Weight = w_r2 * r2_mean + w_7d * 7d_mean + w_reversion * reversion_bonus
    
    number_scores = Counter()
    combo_weights = {}
    
    # For each combo, compute a composite weight
    for combo in all_combos:
        r2_mean = r2_stats.get(combo, {}).get('mean', 0)
        l7_mean = last7_stats.get(combo, {}).get('mean', 0)
        full_mean = full_stats.get(combo, {}).get('mean', 0)
        
        # Recent last hit rate (was it good or bad yesterday?)
        last_hr = r2_stats.get(combo, {}).get('last_hr', 0)
        
        # Mean reversion: if combo was below its own average recently, it might bounce
        # Mild bonus for combos that underperformed last day vs their R2 average
        reversion_bonus = 0
        if r2_mean > 0 and last_hr < r2_mean:
            reversion_bonus = (r2_mean - last_hr) * 0.3  # mild reversion weight
        
        # Composite weight: emphasize recent windows
        # R2 weight: 0.35, last-7d weight: 0.45, full weight: 0.10, reversion: 0.10
        w = 0.35 * r2_mean + 0.45 * l7_mean + 0.10 * full_mean + 0.10 * reversion_bonus
        
        # Only consider combos above random baseline in at least one recent window
        if r2_mean >= RANDOM_BASELINE or l7_mean >= RANDOM_BASELINE:
            combo_weights[combo] = w
    
    # Rank combos by composite weight
    ranked_combos = sorted(combo_weights.items(), key=lambda x: x[1], reverse=True)
    
    print(f"\n  --- Composite-Weighted Top Combos ---")
    print(f"  {'Rank':<5} {'Model':<35} {'Q':<5} {'Weight':>8} {'R2':>7} {'7d':>7} {'Full':>7}")
    print("  " + "-" * 80)
    
    for rank, (combo, w) in enumerate(ranked_combos[:20], 1):
        model, quant = combo
        r2_m = r2_stats.get(combo, {}).get('mean', 0)
        l7_m = last7_stats.get(combo, {}).get('mean', 0)
        full_m = full_stats.get(combo, {}).get('mean', 0)
        print(f"  {rank:<5} {model:<35} {quant:<5} {w:>7.4f} {r2_m:>6.1%} {l7_m:>6.1%} {full_m:>6.1%}")
    
    # --- Vote across top combos using today's predictions ---
    # Top 25 combos vote, weighted by composite score
    n_voting_combos = 25
    top_combos_for_voting = ranked_combos[:n_voting_combos]
    
    for combo, weight in top_combos_for_voting:
        if combo in today_preds:
            for num in today_preds[combo]:
                if 1 <= num <= 80:
                    number_scores[num] += weight
    
    # Normalize by total weight
    total_weight = sum(w for _, w in top_combos_for_voting if _ in today_preds)
    
    # --- Apply highdim pool bonus ---
    # Numbers in the highdim pool get a bonus (known to achieve 29.9% pool hit rate)
    highdim_bonus_factor = 1.15  # 15% bonus
    for num in HIGHDIM_POOL:
        if num in number_scores:
            number_scores[num] *= highdim_bonus_factor
    
    # --- Apply anti-over-consensus penalty ---
    # Count how many of the top combos predict each number
    number_combo_count = Counter()
    for combo, weight in top_combos_for_voting:
        if combo in today_preds:
            for num in today_preds[combo]:
                if 1 <= num <= 80:
                    number_combo_count[num] += 1
    
    # Numbers predicted by too many combos (over-consensus) get penalized
    # Based on finding: over-consensus (6+ models) is NEGATIVE signal
    n_total_voters = sum(1 for c, _ in top_combos_for_voting if c in today_preds)
    over_consensus_threshold = n_total_voters * 0.85  # if 85%+ predict it, penalize
    
    for num, count in number_combo_count.items():
        if count >= over_consensus_threshold:
            number_scores[num] *= 0.85  # 15% penalty
    
    # --- Rank numbers ---
    ranked_numbers = sorted(number_scores.items(), key=lambda x: x[1], reverse=True)
    
    print(f"\n  --- Number Voting Results (top {n_voting_combos} combos, weighted) ---")
    print(f"  Total voting combos: {n_total_voters}, Over-consensus threshold: {over_consensus_threshold:.0f}")
    print(f"  {'Rank':<5} {'Number':>7} {'Score':>10} {'Votes':>7} {'InPool':>7}")
    print("  " + "-" * 40)
    
    for rank, (num, score) in enumerate(ranked_numbers[:40], 1):
        in_pool = "YES" if num in HIGHDIM_POOL else ""
        votes = number_combo_count.get(num, 0)
        print(f"  {rank:<5} {num:>7} {score:>10.4f} {votes:>7} {in_pool:>7}")
    
    # ============================================================
    # Apply mean reversion adjustments
    # ============================================================
    
    # Count number appearances over last 7 days
    number_freq_7d = Counter()
    for d in last7_dates:
        if d in actual_results:
            for n in actual_results[d]:
                number_freq_7d[n] += 1
    
    hot_numbers = {n for n, c in number_freq_7d.items() if c >= 4}  # appeared 4+ out of 7 days
    cold_numbers = {n for n in range(1, 81) if number_freq_7d.get(n, 0) == 0}  # never appeared
    
    print(f"\n  --- 7-Day Number Frequency Analysis ---")
    print(f"  Hot numbers (4+ appearances in 7 days): {sorted(hot_numbers)}")
    print(f"  Cold numbers (0 appearances in 7 days): {sorted(cold_numbers)}")
    print(f"  Yesterday's actual: {sorted(ACTUAL_0208)}")
    
    # Apply mild number-level mean reversion: yesterday's actual numbers get slight downweight
    # (based on -0.368 negative autocorrelation finding)
    final_scores = dict(number_scores)
    for num in ACTUAL_0208:
        if num in final_scores:
            final_scores[num] *= 0.92  # 8% penalty for yesterday's numbers
    
    # Cold number bonus (numbers due to appear)
    for num in cold_numbers:
        if num in final_scores:
            final_scores[num] *= 1.08  # 8% bonus
    
    # Re-rank after reversion adjustments
    final_ranked = sorted(final_scores.items(), key=lambda x: x[1], reverse=True)
    
    core8_final = sorted([num for num, _ in final_ranked[:8]])
    standard20_final = sorted([num for num, _ in final_ranked[:20]])
    extended30_final = sorted([num for num, _ in final_ranked[:30]])
    
    # ============================================================
    # FINAL OUTPUT
    # ============================================================
    print("\n" + "=" * 80)
    print("  FINAL OPTIMIZED RECOMMENDATIONS FOR 2026-02-09")
    print("=" * 80)
    
    print(f"\n  === CORE 8 (highest confidence) ===")
    print(f"  {core8_final}")
    
    print(f"\n  === STANDARD 20 ===")
    print(f"  {standard20_final}")
    
    print(f"\n  === EXTENDED 30 ===")
    print(f"  {extended30_final}")
    
    # Show overlap with key sets
    core8_set = set(core8_final)
    std20_set = set(standard20_final)
    ext30_set = set(extended30_final)
    
    print(f"\n  --- Cross-Reference Summary ---")
    print(f"  Core 8 in highdim pool:       {sorted(core8_set & HIGHDIM_POOL)} ({len(core8_set & HIGHDIM_POOL)}/8)")
    print(f"  Std 20 in highdim pool:       {sorted(std20_set & HIGHDIM_POOL)} ({len(std20_set & HIGHDIM_POOL)}/15)")
    print(f"  Ext 30 in highdim pool:       {sorted(ext30_set & HIGHDIM_POOL)} ({len(ext30_set & HIGHDIM_POOL)}/15)")
    print(f"  Core 8 from yesterday actual: {sorted(core8_set & ACTUAL_0208)} ({len(core8_set & ACTUAL_0208)}/8)")
    print(f"  Std 20 from yesterday actual: {sorted(std20_set & ACTUAL_0208)} ({len(std20_set & ACTUAL_0208)}/20)")
    print(f"  Core 8 hot numbers:           {sorted(core8_set & hot_numbers)}")
    print(f"  Core 8 cold numbers:          {sorted(core8_set & cold_numbers)}")
    
    # Show score breakdown for core 8
    print(f"\n  --- Core 8 Score Breakdown ---")
    print(f"  {'Number':>7} {'Raw Score':>10} {'Final Score':>12} {'Votes':>7} {'Pool':>6} {'Yesterday':>10} {'7d Freq':>8}")
    print("  " + "-" * 65)
    for num in core8_final:
        raw = number_scores.get(num, 0)
        final = final_scores.get(num, 0)
        votes = number_combo_count.get(num, 0)
        pool = "Y" if num in HIGHDIM_POOL else ""
        yest = "Y" if num in ACTUAL_0208 else ""
        freq = number_freq_7d.get(num, 0)
        print(f"  {num:>7} {raw:>10.4f} {final:>12.4f} {votes:>7} {pool:>6} {yest:>10} {freq:>8}")
    
    # Show score breakdown for standard 20
    print(f"\n  --- Standard 20 Score Breakdown ---")
    print(f"  {'Number':>7} {'Raw Score':>10} {'Final Score':>12} {'Votes':>7} {'Pool':>6} {'Yesterday':>10} {'7d Freq':>8}")
    print("  " + "-" * 65)
    for num in standard20_final:
        raw = number_scores.get(num, 0)
        final = final_scores.get(num, 0)
        votes = number_combo_count.get(num, 0)
        pool = "Y" if num in HIGHDIM_POOL else ""
        yest = "Y" if num in ACTUAL_0208 else ""
        freq = number_freq_7d.get(num, 0)
        print(f"  {num:>7} {raw:>10.4f} {final:>12.4f} {votes:>7} {pool:>6} {yest:>10} {freq:>8}")
    
    # ============================================================
    # Bonus: Per-day hit rate trajectory for top combos
    # ============================================================
    print("\n" + "=" * 80)
    print("  BONUS: DAILY HIT RATE TRAJECTORY (R2 regime)")
    print("=" * 80)
    
    top5_r2 = r2_ranked[:5]
    top5_7d = last7_ranked[:5]
    
    # Combine unique top combos
    trajectory_combos = []
    seen = set()
    for combo, _ in top5_r2 + top5_7d:
        if combo not in seen:
            trajectory_combos.append(combo)
            seen.add(combo)
    
    header = f"  {'Date':<12}"
    for combo in trajectory_combos[:8]:
        model, quant = combo
        short_name = model[:12] + "_q" + quant
        header += f" {short_name:>18}"
    print(header)
    print("  " + "-" * (12 + 19 * min(8, len(trajectory_combos))))
    
    for date_str in r2_dates:
        preds = load_predictions(date_str)
        actual = actual_results.get(date_str)
        if preds is None or actual is None:
            continue
        row = f"  {date_str:<12}"
        for combo in trajectory_combos[:8]:
            if combo in preds:
                hr = compute_hit_rate(preds[combo], actual)
                row += f" {hr:>17.1%}"
            else:
                row += f" {'N/A':>17}"
        print(row)
    
    # ============================================================
    # Summary Statistics
    # ============================================================
    print("\n" + "=" * 80)
    print("  SUMMARY STATISTICS")
    print("=" * 80)
    
    # Expected hit rate based on weighted performance
    top_r2_hr = r2_ranked[0][1]['mean'] if r2_ranked else 0
    top_7d_hr = last7_ranked[0][1]['mean'] if last7_ranked else 0
    avg_top5_r2 = np.mean([s['mean'] for _, s in r2_ranked[:5]])
    avg_top5_7d = np.mean([s['mean'] for _, s in last7_ranked[:5]])
    
    print(f"\n  Best single combo R2 hit rate:      {top_r2_hr:.2%}")
    print(f"  Best single combo 7d hit rate:      {top_7d_hr:.2%}")
    print(f"  Average top-5 R2 hit rate:          {avg_top5_r2:.2%}")
    print(f"  Average top-5 7d hit rate:          {avg_top5_7d:.2%}")
    print(f"  Random baseline:                    {RANDOM_BASELINE:.2%}")
    print(f"  Yesterday's top20 actual hit rate:   {len(top20_hits)/20:.2%}")
    print(f"  Yesterday's core8 actual hit rate:   {len(core8_hits)/8:.2%}")
    
    # Regime comparison
    print(f"\n  --- Regime Comparison (top-10 combo average) ---")
    avg_full_top10 = np.mean([full_stats[c]['mean'] for c, _ in r2_ranked[:10] if c in full_stats])
    avg_r2_top10 = np.mean([s['mean'] for _, s in r2_ranked[:10]])
    avg_7d_top10 = np.mean([s['mean'] for _, s in last7_ranked[:10]])
    print(f"  Full period avg:  {avg_full_top10:.2%}")
    print(f"  R2 regime avg:    {avg_r2_top10:.2%}")
    print(f"  Last 7 days avg:  {avg_7d_top10:.2%}")
    
    regime_shift = avg_r2_top10 - avg_full_top10
    print(f"  R2 vs Full delta: {regime_shift:+.2%}")
    if regime_shift > 0.02:
        print(f"  >> R2 regime IMPROVED prediction quality")
    elif regime_shift < -0.02:
        print(f"  >> R2 regime DEGRADED prediction quality")
    else:
        print(f"  >> No significant regime shift in prediction quality")
    
    # ============================================================
    # Model diversity check
    # ============================================================
    print(f"\n  --- Model Diversity in Standard 20 ---")
    # Which models/quantiles contributed most to the top 20 numbers?
    top20_contributors = Counter()
    for combo, weight in top_combos_for_voting:
        if combo in today_preds:
            overlap = set(standard20_final) & today_preds[combo]
            if overlap:
                model, quant = combo
                top20_contributors[(model, quant)] = len(overlap)
    
    contrib_ranked = sorted(top20_contributors.items(), key=lambda x: x[1], reverse=True)
    for (model, quant), count in contrib_ranked[:10]:
        print(f"  {model:<35} q{quant}  covers {count}/20 of recommended numbers")
    
    print(f"\n  {'='*80}")
    print(f"  Analysis complete. Good luck with 2026-02-09!")
    print(f"  {'='*80}")


if __name__ == "__main__":
    main()
