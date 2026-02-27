#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Pool shrinking analysis for 2026-02-24 predictions."""

import pandas as pd
import numpy as np
from pathlib import Path
from collections import Counter
from itertools import combinations

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = PROJECT_ROOT / "Data" / "kl8_data.csv"
PRED_FILE = PROJECT_ROOT / "Forecasted" / "kl8" / "2026-02-24" / "predictions.csv"

TOTAL_NUMBERS = 80
WINNING_COUNT = 20
BASELINE_HIT_RATE = 0.25

def load_data():
    df = pd.read_csv(DATA_FILE)
    num_cols = [f'num_{i}' for i in range(1, 21)]
    draws = []
    for _, row in df.iterrows():
        draws.append(set(int(row[c]) for c in num_cols))
    dates = df['date'].tolist()
    return draws, dates, df

def load_predictions():
    pred = pd.read_csv(PRED_FILE)
    pred_cols = [f'number_{i}' for i in range(1, 21)]
    results = {}
    for _, row in pred.iterrows():
        model = row['model']
        q = str(row['quantile'])
        if q == 'mean':
            continue
        nums = set(int(row[c]) for c in pred_cols)
        results[(model, q)] = nums
    return results

def compute_frequency_scores(predictions):
    """Compute how many (model, quantile) pairs predict each number."""
    freq = Counter()
    for nums in predictions.values():
        freq.update(nums)
    return freq

def compute_recent_stats(draws, n=30):
    """Compute recent n-draw frequency and omission for each number."""
    recent = draws[-n:]
    freq = Counter()
    for d in recent:
        freq.update(d)
    # Omission from last draw
    omission = {}
    for num in range(1, 81):
        for i in range(len(draws) - 1, -1, -1):
            if num in draws[i]:
                omission[num] = len(draws) - 1 - i
                break
        else:
            omission[num] = len(draws)
    return freq, omission

def compute_consecutive_patterns(draws, n=30):
    """Find consecutive number patterns in recent draws."""
    recent = draws[-n:]
    consec_counts = Counter()
    for d in recent:
        sorted_d = sorted(d)
        for i in range(len(sorted_d) - 1):
            if sorted_d[i+1] - sorted_d[i] == 1:
                consec_counts[(sorted_d[i], sorted_d[i+1])] += 1
    return consec_counts

def lottery_ticket_pruning(predictions, threshold_pct=0.3):
    """Inspired by Lottery Ticket Hypothesis (Frankle & Carlin 2019):
    Identify 'winning ticket' numbers that maintain predictive power
    even when the network is pruned. Numbers that appear consistently
    across diverse model architectures are the 'winning tickets'."""
    model_families = {
        'statistical': ['SeasonalNaive', 'AutoETS', 'DynamicOptimizedTheta'],
        'deep_learning': ['DeepAR', 'TemporalFusionTransformer', 'WeightedEnsemble'],
        'foundation': ['Chronos2', 'ChronosWithRegressor[bolt_small]', 'Chronos2SmallFineTuned'],
        'tabular': ['RecursiveTabular', 'DirectTabular'],
    }
    family_votes = {n: set() for n in range(1, 81)}
    for (model, q), nums in predictions.items():
        for family, members in model_families.items():
            if model in members:
                for n in nums:
                    if 1 <= n <= 80:
                        family_votes[n].add(family)
    # 'Winning tickets' appear in >= threshold families
    min_families = max(1, int(len(model_families) * threshold_pct))
    tickets = {n: len(fams) for n, fams in family_votes.items() if len(fams) >= min_families}
    return tickets

def information_theoretic_filter(predictions, draws):
    """Use mutual information concept: numbers with highest
    information gain (appear in high-performing model-quantile combos
    and correlate with actual draw patterns)."""
    last_draw = draws[-1]
    recent5 = draws[-5:]
    # Score based on co-occurrence with recently drawn numbers
    cooccur = Counter()
    for d in recent5:
        for n1 in d:
            for n2 in d:
                if n1 != n2:
                    cooccur[(min(n1, n2), max(n1, n2))] += 1
    # For each predicted number, sum co-occurrence with last draw
    scores = {}
    for n in range(1, 81):
        score = 0
        for ln in last_draw:
            pair = (min(n, ln), max(n, ln))
            score += cooccur.get(pair, 0)
        scores[n] = score
    return scores

def multi_intersection_shrink(predictions):
    """Shrink pool by finding numbers in multiple strategy intersections."""
    we_preds = {q: nums for (m, q), nums in predictions.items() if m == 'WeightedEnsemble'}
    rt_preds = {q: nums for (m, q), nums in predictions.items() if m == 'RecursiveTabular'}
    dt_preds = {q: nums for (m, q), nums in predictions.items() if m == 'DirectTabular'}
    
    strategies = {}
    # WE 0.5+0.6 union
    if '0.5' in we_preds and '0.6' in we_preds:
        strategies['WE_56_union'] = we_preds['0.5'] | we_preds['0.6']
    # WE 0.2 & 0.8 intersection
    if '0.2' in we_preds and '0.8' in we_preds:
        strategies['WE_28_intersect'] = we_preds['0.2'] & we_preds['0.8']
    # RT 0.9 + DT 0.6
    if '0.9' in rt_preds and '0.6' in dt_preds:
        strategies['RT9_DT6'] = rt_preds['0.9'] | dt_preds['0.6']
    # WE 0.6 + RT 0.7
    if '0.6' in we_preds and '0.7' in rt_preds:
        strategies['WE6_RT7'] = we_preds['0.6'] | rt_preds['0.7']
    # Multi-quantile intersections for WE
    for q1, q2 in [('0.3','0.7'), ('0.4','0.6'), ('0.1','0.9')]:
        if q1 in we_preds and q2 in we_preds:
            strategies[f'WE_{q1}_{q2}_int'] = we_preds[q1] & we_preds[q2]
    
    # Count how many strategies each number appears in
    num_strategy_count = Counter()
    for name, nums in strategies.items():
        num_strategy_count.update(nums)
    
    return strategies, num_strategy_count

def structural_constraint_filter(candidates, last_draw, target_sum_range=(750, 870)):
    """Apply structural constraints: odd/even balance, sum range, consecutive pairs."""
    # Sort candidates by some default ordering
    sorted_cands = sorted(candidates)
    # We'll score each number for structural fit
    scores = {}
    for n in sorted_cands:
        score = 0.0
        # Bonus for having a consecutive neighbor in candidates
        if (n - 1) in candidates or (n + 1) in candidates:
            score += 1.0
        # Bonus for being in underrepresented zones based on last draw
        last_zones = [0, 0, 0, 0]
        for ln in last_draw:
            last_zones[(ln - 1) // 20] += 1
        zone = (n - 1) // 20
        # Favor zones that were weak last time (transfer rule)
        if last_zones[zone] <= 4:
            score += 0.5
        # Overlap with last draw (expect ~5 repeats)
        if n in last_draw:
            score += 0.3
        scores[n] = score
    return scores

def composite_scoring(predictions, draws, dates):
    """Multi-dimensional composite scoring for pool shrinking."""
    freq_scores = compute_frequency_scores(predictions)
    recent_freq, omission = compute_recent_stats(draws, n=30)
    cooccur_scores = information_theoretic_filter(predictions, draws)
    lth_scores = lottery_ticket_pruning(predictions, threshold_pct=0.5)
    strategies, strategy_counts = multi_intersection_shrink(predictions)
    struct_scores = structural_constraint_filter(set(range(1, 81)), draws[-1])
    
    last_draw = draws[-1]
    
    # Normalize each dimension to [0, 1]
    def normalize(d):
        if not d:
            return {}
        vals = list(d.values())
        mn, mx = min(vals), max(vals)
        if mx == mn:
            return {k: 0.5 for k in d}
        return {k: (v - mn) / (mx - mn) for k, v in d.items()}
    
    n_freq = normalize(freq_scores)
    n_recent = normalize(recent_freq)
    n_cooccur = normalize(cooccur_scores)
    n_lth = normalize(lth_scores)
    n_strat = normalize(strategy_counts)
    n_struct = normalize(struct_scores)
    
    # Omission bonus (mild, for diversity)
    omit_bonus = {}
    for n in range(1, 81):
        o = omission.get(n, 0)
        if 7 <= o <= 15:
            omit_bonus[n] = 0.3
        elif o > 15:
            omit_bonus[n] = 0.1
        else:
            omit_bonus[n] = 0.0
    
    # Composite score with weights
    composite = {}
    for n in range(1, 81):
        score = (
            0.25 * n_freq.get(n, 0) +          # Model prediction frequency
            0.15 * n_recent.get(n, 0) +         # Recent draw frequency
            0.15 * n_cooccur.get(n, 0) +        # Co-occurrence information
            0.15 * n_lth.get(n, 0) +            # Lottery ticket cross-family
            0.15 * n_strat.get(n, 0) +          # Multi-strategy count
            0.10 * n_struct.get(n, 0) +         # Structural constraints
            0.05 * omit_bonus.get(n, 0)         # Omission diversity bonus
        )
        composite[n] = round(score, 4)
    
    return composite, {
        'freq': freq_scores,
        'recent': recent_freq,
        'cooccur': cooccur_scores,
        'lth': lth_scores,
        'strategy_count': strategy_counts,
        'struct': struct_scores,
        'omission': omission,
        'strategies': strategies,
    }

def select_pool(composite, details, target_sizes=[10, 15, 20, 25]):
    """Select pools of various sizes with zone balancing."""
    sorted_nums = sorted(composite.keys(), key=lambda x: -composite[x])
    pools = {}
    for size in target_sizes:
        # Take top candidates, then balance zones
        candidates = sorted_nums[:int(size * 1.5)]
        selected = []
        zone_count = [0, 0, 0, 0]
        max_per_zone = (size // 4) + 2
        
        for n in candidates:
            if len(selected) >= size:
                break
            zone = (n - 1) // 20
            if zone_count[zone] < max_per_zone:
                selected.append(n)
                zone_count[zone] += 1
        
        pools[size] = sorted(selected)
    return pools

def main():
    print("[1/4] Loading data...")
    draws, dates, df = load_data()
    print(f"  Total draws: {len(draws)}, last: {dates[-1]}")
    
    print("[2/4] Loading predictions...")
    predictions = load_predictions()
    print(f"  Prediction sets: {len(predictions)}")
    
    print("[3/4] Computing composite scores...")
    composite, details = composite_scoring(predictions, draws, dates)
    
    print("[4/4] Selecting pools...")
    pools = select_pool(composite, details)
    
    # Print results
    print("\n" + "=" * 60)
    print("POOL SHRINKING ANALYSIS RESULTS")
    print("=" * 60)
    
    # Top 30 numbers
    top30 = sorted(composite.keys(), key=lambda x: -composite[x])[:30]
    print("\nTop-30 Composite Scores:")
    print(f"{'#':>3} {'Num':>4} {'Score':>7} {'Freq':>5} {'Recent':>7} {'Omit':>5} {'Strat':>5} {'LTH':>4}")
    for i, n in enumerate(top30):
        print(f"{i+1:>3} {n:>4} {composite[n]:>7.4f} "
              f"{details['freq'].get(n,0):>5} "
              f"{details['recent'].get(n,0):>7} "
              f"{details['omission'].get(n,0):>5} "
              f"{details['strategy_count'].get(n,0):>5} "
              f"{details['lth'].get(n,0):>4}")
    
    # Strategies
    print("\nStrategy Pools:")
    for name, nums in details['strategies'].items():
        print(f"  {name}: {len(nums)} nums -> {sorted(nums)}")
    
    # Final pools
    print("\nRecommended Pools:")
    for size, nums in pools.items():
        zones = [0, 0, 0, 0]
        for n in nums:
            zones[(n - 1) // 20] += 1
        odd = sum(1 for n in nums if n % 2 == 1)
        total_sum = sum(nums)
        print(f"  Pool-{size}: {nums}")
        print(f"    Zones: {zones}, Odd/Even: {odd}/{size-odd}, Sum: {total_sum}")
    
    return composite, details, pools

if __name__ == "__main__":
    composite, details, pools = main()
