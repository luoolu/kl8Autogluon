#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
KL8 Advanced Analysis Report Generator for 2026-02-25
Incorporates: Conformal Prediction, Negative Selection, Calibrated Elimination,
WE 0.5+0.6 deep dive, and arxiv-inspired methods.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from collections import Counter, defaultdict
from itertools import combinations
import json
import warnings
warnings.filterwarnings('ignore')

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = PROJECT_ROOT / "Data" / "kl8_data.csv"
PRED_DIR = PROJECT_ROOT / "Forecasted" / "kl8"

TOTAL_NUMBERS = 80
WINNING_COUNT = 20
BASELINE = WINNING_COUNT / TOTAL_NUMBERS  # 0.25

# ============================================================
# 1. DATA LOADING
# ============================================================
def load_draws():
    df = pd.read_csv(DATA_FILE)
    num_cols = [f'num_{i}' for i in range(1, 21)]
    draws = []
    dates = []
    for _, row in df.iterrows():
        draws.append(set(int(row[c]) for c in num_cols))
        dates.append(str(row['date']).strip())
    return draws, dates

def load_predictions(date_str):
    pred_file = PRED_DIR / date_str / "predictions.csv"
    if not pred_file.exists():
        return {}
    pred = pd.read_csv(pred_file)
    pred_cols = [f'number_{i}' for i in range(1, 21)]
    results = {}
    for _, row in pred.iterrows():
        model = row['model']
        q = str(row['quantile'])
        nums = []
        for c in pred_cols:
            v = int(row[c])
            if 1 <= v <= 80:
                nums.append(v)
        results[(model, q)] = set(nums)
    return results

def load_all_historical_predictions():
    """Load predictions for all dates that have both predictions and actual results."""
    pred_dates = sorted([d.name for d in PRED_DIR.iterdir()
                        if d.is_dir() and d.name.startswith('2026-') and d.name != 'archive'
                        and (d / 'predictions.csv').exists()])
    return pred_dates

# ============================================================
# 2. EVALUATE 2026-02-24 PREDICTIONS VS ACTUAL
# ============================================================
def evaluate_predictions(predictions, actual_set):
    """Evaluate each (model, quantile) prediction against actual draw."""
    results = {}
    for (model, q), pred_set in predictions.items():
        if q == 'mean':
            continue
        valid_pred = {n for n in pred_set if 1 <= n <= 80}
        hits = valid_pred & actual_set
        results[(model, q)] = {
            'predicted': sorted(valid_pred),
            'hits': sorted(hits),
            'hit_count': len(hits),
            'hit_rate': len(hits) / len(valid_pred) if valid_pred else 0,
            'pool_size': len(valid_pred)
        }
    return results

# ============================================================
# 3. WE 0.5 + 0.6 HISTORICAL DEEP ANALYSIS
# ============================================================
def we_quantile_backtest(draws, dates):
    """Backtest WE 0.5 and 0.6 across all available dates."""
    pred_dates = load_all_historical_predictions()

    we_results = {'0.5': [], '0.6': [], 'union': [], 'intersect': []}
    date_to_draw = {d: s for d, s in zip(dates, draws)}

    for pd_date in pred_dates:
        if pd_date not in date_to_draw:
            continue
        preds = load_predictions(pd_date)
        actual = date_to_draw[pd_date]

        we5 = preds.get(('WeightedEnsemble', '0.5'), set())
        we6 = preds.get(('WeightedEnsemble', '0.6'), set())

        if not we5 or not we6:
            continue

        we5_valid = {n for n in we5 if 1 <= n <= 80}
        we6_valid = {n for n in we6 if 1 <= n <= 80}
        union = we5_valid | we6_valid
        intersect = we5_valid & we6_valid

        we_results['0.5'].append({
            'date': pd_date,
            'hits': len(we5_valid & actual),
            'pool': len(we5_valid),
            'numbers': sorted(we5_valid)
        })
        we_results['0.6'].append({
            'date': pd_date,
            'hits': len(we6_valid & actual),
            'pool': len(we6_valid),
            'numbers': sorted(we6_valid)
        })
        we_results['union'].append({
            'date': pd_date,
            'hits': len(union & actual),
            'pool': len(union),
            'numbers': sorted(union)
        })
        we_results['intersect'].append({
            'date': pd_date,
            'hits': len(intersect & actual),
            'pool': len(intersect),
            'numbers': sorted(intersect)
        })

    return we_results

# ============================================================
# 4. CONFORMAL PREDICTION INSPIRED SCORING
# ============================================================
def conformal_nonconformity_scores(draws, dates, pred_dates_with_actuals):
    """
    Conformal Prediction (Vovk et al., 2005; Romano et al., 2019):
    Compute non-conformity scores for each number based on historical
    prediction-vs-actual calibration.

    For each number n, the non-conformity score =
    1 - (historical_hit_rate_when_predicted / baseline)

    Lower non-conformity = more reliable prediction = higher priority.
    """
    # Track per-number: times predicted, times hit when predicted
    num_predicted = Counter()
    num_hit_when_predicted = Counter()

    date_to_draw = {d: s for d, s in zip(dates, draws)}

    for pd_date in pred_dates_with_actuals:
        if pd_date not in date_to_draw:
            continue
        preds = load_predictions(pd_date)
        actual = date_to_draw[pd_date]

        # Aggregate across all model-quantile combos
        for (model, q), pred_set in preds.items():
            if q == 'mean':
                continue
            valid = {n for n in pred_set if 1 <= n <= 80}
            for n in valid:
                num_predicted[n] += 1
                if n in actual:
                    num_hit_when_predicted[n] += 1

    # Compute calibrated reliability score
    scores = {}
    for n in range(1, 81):
        if num_predicted[n] > 0:
            hit_rate = num_hit_when_predicted[n] / num_predicted[n]
            # Non-conformity: how far from reliable
            scores[n] = {
                'predicted_count': num_predicted[n],
                'hit_count': num_hit_when_predicted[n],
                'hit_rate': hit_rate,
                'reliability': hit_rate / BASELINE,  # >1 means better than random
                'nonconformity': 1 - hit_rate  # lower = more conforming to being drawn
            }
        else:
            scores[n] = {
                'predicted_count': 0, 'hit_count': 0,
                'hit_rate': 0, 'reliability': 0, 'nonconformity': 1.0
            }
    return scores

# ============================================================
# 5. NEGATIVE SELECTION / ANTI-CONSENSUS
# ============================================================
def negative_selection_analysis(predictions, conformal_scores):
    """
    Anti-consensus strategy inspired by findings:
    - 6+ model consensus → 22% hit rate (BELOW random)
    - 9 model consensus → 17.5%

    Strategy: Identify numbers with excessive consensus and EXCLUDE them.
    """
    # Count per-quantile model consensus
    quantile_consensus = defaultdict(lambda: Counter())

    for (model, q), nums in predictions.items():
        if q == 'mean':
            continue
        for n in nums:
            if 1 <= n <= 80:
                quantile_consensus[q][n] += 1

    # Overall consensus across all (model, q)
    total_consensus = Counter()
    for (model, q), nums in predictions.items():
        if q == 'mean':
            continue
        for n in nums:
            if 1 <= n <= 80:
                total_consensus[n] += 1

    # Find over-consensus numbers (predicted by too many model-q combos)
    total_combos = len([k for k in predictions.keys() if k[1] != 'mean'])

    over_consensus = {}
    under_consensus = {}
    sweet_spot = {}

    for n in range(1, 81):
        count = total_consensus[n]
        pct = count / total_combos if total_combos > 0 else 0

        if pct > 0.45:  # >45% of all combos predict this number
            over_consensus[n] = count
        elif 0.20 <= pct <= 0.40:  # Sweet spot: moderate consensus
            sweet_spot[n] = count
        elif pct < 0.15 and conformal_scores[n]['reliability'] > 0.9:
            under_consensus[n] = count  # Rarely predicted but reliable when predicted

    return {
        'over_consensus': over_consensus,
        'sweet_spot': sweet_spot,
        'under_consensus': under_consensus,
        'total_consensus': total_consensus,
        'total_combos': total_combos,
    }

# ============================================================
# 6. CALIBRATED ELIMINATION (Conformal Risk Control)
# ============================================================
def calibrated_elimination(predictions, conformal_scores, draws):
    """
    Inspired by Angelopoulos et al. (2024) "Conformal Risk Control":
    Instead of selecting numbers, ELIMINATE numbers with highest
    conformal non-conformity (least reliable when predicted).

    Also: numbers that are systematically over-predicted (high prediction
    frequency but low actual frequency) should be eliminated.
    """
    last_30_draws = draws[-30:]
    recent_freq = Counter()
    for d in last_30_draws:
        recent_freq.update(d)

    # Prediction frequency for current predictions
    pred_freq = Counter()
    for (model, q), nums in predictions.items():
        if q == 'mean':
            continue
        for n in nums:
            if 1 <= n <= 80:
                pred_freq[n] += 1

    # Compute over/under prediction ratio
    elimination_scores = {}
    for n in range(1, 81):
        pred_pct = pred_freq[n] / max(1, sum(pred_freq.values())) * 80
        actual_pct = recent_freq[n] / 30  # frequency in last 30 draws

        if pred_pct > 0 and actual_pct > 0:
            ratio = pred_pct / (actual_pct / BASELINE)  # over-prediction ratio
        elif pred_pct > 0:
            ratio = 2.0  # predicted but never appeared recently = eliminate
        else:
            ratio = 0.5

        elimination_scores[n] = {
            'pred_freq': pred_freq[n],
            'recent_freq': recent_freq[n],
            'over_pred_ratio': ratio,
            'conformal_reliability': conformal_scores[n]['reliability'],
            # Should eliminate if: high over-prediction AND low reliability
            'eliminate_score': ratio * (2 - conformal_scores[n]['reliability']),
        }

    return elimination_scores

# ============================================================
# 7. STRUCTURAL CONSTRAINTS
# ============================================================
def apply_structural_constraints(candidates, last_draw, recent_draws):
    """Apply KL8 structural rules: consecutive pairs, odd/even, sum, zone balance."""
    # Zone distribution of last draw
    last_zones = [0, 0, 0, 0]
    for n in last_draw:
        last_zones[(n - 1) // 20] += 1

    # Zone transition expectations
    # From findings: after 1-20 heavy → 61-80 rises; after 41-60 heavy → 21-40 rises
    zone_bonus = [0, 0, 0, 0]
    dominant_zones = [i for i in range(4) if last_zones[i] >= 6]
    weak_zones = [i for i in range(4) if last_zones[i] <= 3]

    for z in weak_zones:
        zone_bonus[z] += 0.3  # Weak zones expected to strengthen

    # Consecutive pair analysis from recent draws
    consec_freq = Counter()
    for d in recent_draws[-10:]:
        sd = sorted(d)
        for i in range(len(sd) - 1):
            if sd[i+1] - sd[i] == 1:
                consec_freq[sd[i]] += 1
                consec_freq[sd[i+1]] += 1

    scores = {}
    for n in candidates:
        score = 0.0
        zone = (n - 1) // 20
        score += zone_bonus[zone]

        # Consecutive neighbor bonus
        if (n-1) in candidates or (n+1) in candidates:
            score += 0.4

        # Recent consecutive frequency
        if consec_freq[n] >= 3:
            score += 0.2

        # Last draw repeat (expect ~5 repeats)
        if n in last_draw:
            score += 0.2

        scores[n] = score

    return scores

# ============================================================
# 8. MULTI-QUANTILE INTERSECTION MINING
# ============================================================
def mine_quantile_intersections(predictions):
    """Find all valuable quantile intersections for WE model."""
    we_preds = {}
    for (model, q), nums in predictions.items():
        if model == 'WeightedEnsemble' and q != 'mean':
            we_preds[q] = {n for n in nums if 1 <= n <= 80}

    results = {}
    quantiles = sorted(we_preds.keys())

    for i, q1 in enumerate(quantiles):
        for q2 in quantiles[i+1:]:
            inter = we_preds[q1] & we_preds[q2]
            union = we_preds[q1] | we_preds[q2]
            if inter:
                gap = abs(float(q2) - float(q1))
                results[f'{q1}∩{q2}'] = {
                    'intersection': sorted(inter),
                    'size': len(inter),
                    'gap': gap,
                    'union_size': len(union),
                    'density': len(inter) / len(union) if union else 0,
                }

    return results

# ============================================================
# 9. CROSS-MODEL DIVERSITY SCORING
# ============================================================
def cross_model_diversity(predictions):
    """Score numbers by cross-family diversity (enhanced LTH)."""
    model_families = {
        'statistical': ['SeasonalNaive', 'AutoETS', 'DynamicOptimizedTheta'],
        'deep_learning': ['DeepAR', 'TemporalFusionTransformer', 'WeightedEnsemble'],
        'foundation': ['Chronos2', 'ChronosWithRegressor[bolt_small]', 'Chronos2SmallFineTuned'],
        'tabular': ['RecursiveTabular', 'DirectTabular'],
    }

    # Per-number: which families predict it, at which quantiles
    family_quantile_votes = defaultdict(lambda: defaultdict(set))

    for (model, q), nums in predictions.items():
        if q == 'mean':
            continue
        for family, members in model_families.items():
            if model in members:
                for n in nums:
                    if 1 <= n <= 80:
                        family_quantile_votes[n][family].add(q)

    scores = {}
    for n in range(1, 81):
        families = family_quantile_votes[n]
        num_families = len(families)
        # Diversity score: number of families × breadth of quantiles
        quantile_breadth = sum(len(qs) for qs in families.values())
        scores[n] = {
            'family_count': num_families,
            'total_quantile_votes': quantile_breadth,
            'families': {f: sorted(qs) for f, qs in families.items()},
            'diversity_score': num_families * 0.6 + min(quantile_breadth / 30, 1) * 0.4,
        }

    return scores

# ============================================================
# 10. COMPOSITE MEGA-SCORING (12-DIMENSIONAL)
# ============================================================
def mega_composite_score(predictions, draws, dates, conformal_scores,
                          neg_sel, elim_scores, diversity_scores):
    """12-dimensional composite scoring with calibrated weights."""

    last_draw = draws[-1]
    recent_30 = draws[-30:]

    # Dimension 1: Model prediction frequency
    pred_freq = Counter()
    for (model, q), nums in predictions.items():
        if q == 'mean':
            continue
        for n in nums:
            if 1 <= n <= 80:
                pred_freq[n] += 1

    # Dimension 2: Recent draw frequency
    recent_freq = Counter()
    for d in recent_30:
        recent_freq.update(d)

    # Dimension 3: Conformal reliability
    conf_rel = {n: conformal_scores[n]['reliability'] for n in range(1, 81)}

    # Dimension 4: Negative selection (sweet spot bonus)
    sweet_bonus = {n: 1.0 if n in neg_sel['sweet_spot'] else
                   (-0.3 if n in neg_sel['over_consensus'] else 0.0)
                   for n in range(1, 81)}

    # Dimension 5: Anti-elimination (inverse of elimination score)
    anti_elim = {n: max(0, 1 - elim_scores[n]['eliminate_score'] / 3)
                 for n in range(1, 81)}

    # Dimension 6: Cross-family diversity
    div_scores = {n: diversity_scores[n]['diversity_score'] for n in range(1, 81)}

    # Dimension 7: Omission recovery
    omission = {}
    for n in range(1, 81):
        for i in range(len(draws) - 1, -1, -1):
            if n in draws[i]:
                omission[n] = len(draws) - 1 - i
                break
        else:
            omission[n] = len(draws)

    omit_score = {}
    for n in range(1, 81):
        o = omission[n]
        if 8 <= o <= 18:
            omit_score[n] = 0.5
        elif o > 18:
            omit_score[n] = 0.2
        else:
            omit_score[n] = 0.0

    # Dimension 8: Structural fit
    struct_scores = apply_structural_constraints(
        set(range(1, 81)), last_draw, draws)

    # Dimension 9: WE 0.5+0.6 membership
    we5 = predictions.get(('WeightedEnsemble', '0.5'), set())
    we6 = predictions.get(('WeightedEnsemble', '0.6'), set())
    we56_union = {n for n in (we5 | we6) if 1 <= n <= 80}
    we56_score = {n: (1.0 if n in we56_union else 0.0) for n in range(1, 81)}

    # Dimension 10: WE remote intersection membership
    we2 = predictions.get(('WeightedEnsemble', '0.2'), set())
    we8 = predictions.get(('WeightedEnsemble', '0.8'), set())
    we28_inter = {n for n in (we2 & we8) if 1 <= n <= 80}
    we28_score = {n: (2.0 if n in we28_inter else 0.0) for n in range(1, 81)}

    # Dimension 11: Co-occurrence with last draw
    cooccur = Counter()
    for d in draws[-5:]:
        for n1 in d:
            for n2 in d:
                if n1 != n2:
                    cooccur[(min(n1, n2), max(n1, n2))] += 1

    cooccur_score = {}
    for n in range(1, 81):
        score = 0
        for ln in last_draw:
            pair = (min(n, ln), max(n, ln))
            score += cooccur.get(pair, 0)
        cooccur_score[n] = score

    # Dimension 12: Multi-strategy intersection count
    strategies = mine_quantile_intersections(predictions)
    strat_membership = Counter()
    for name, data in strategies.items():
        for n in data['intersection']:
            strat_membership[n] += 1

    # Normalize all dimensions
    def normalize(d):
        if not d:
            return {n: 0.5 for n in range(1, 81)}
        vals = [d.get(n, 0) for n in range(1, 81)]
        mn, mx = min(vals), max(vals)
        if mx == mn:
            return {n: 0.5 for n in range(1, 81)}
        return {n: (d.get(n, 0) - mn) / (mx - mn) for n in range(1, 81)}

    n1 = normalize(pred_freq)
    n2 = normalize(recent_freq)
    n3 = normalize(conf_rel)
    n4 = normalize(sweet_bonus)
    n5 = normalize(anti_elim)
    n6 = normalize(div_scores)
    n7 = normalize(omit_score)
    n8 = normalize(struct_scores)
    n9 = normalize(we56_score)
    n10 = normalize(we28_score)
    n11 = normalize(cooccur_score)
    n12 = normalize(strat_membership)

    # Weighted composite
    weights = {
        'pred_freq': 0.12,       # Model prediction frequency
        'recent_freq': 0.10,     # Recent draw frequency
        'conformal_rel': 0.12,   # Conformal reliability (NEW)
        'sweet_spot': 0.08,      # Anti-consensus sweet spot (NEW)
        'anti_elim': 0.10,       # Calibrated elimination inverse (NEW)
        'diversity': 0.08,       # Cross-family diversity
        'omission': 0.04,        # Omission recovery
        'structural': 0.08,      # Structural fit
        'we56': 0.10,            # WE 0.5+0.6 union membership
        'we28': 0.06,            # WE 0.2∩0.8 core
        'cooccur': 0.06,         # Co-occurrence signal
        'multi_strat': 0.06,     # Multi-strategy intersection
    }

    composite = {}
    details = {}
    for n in range(1, 81):
        score = (
            weights['pred_freq'] * n1[n] +
            weights['recent_freq'] * n2[n] +
            weights['conformal_rel'] * n3[n] +
            weights['sweet_spot'] * n4[n] +
            weights['anti_elim'] * n5[n] +
            weights['diversity'] * n6[n] +
            weights['omission'] * n7[n] +
            weights['structural'] * n8[n] +
            weights['we56'] * n9[n] +
            weights['we28'] * n10[n] +
            weights['cooccur'] * n11[n] +
            weights['multi_strat'] * n12[n]
        )
        composite[n] = round(score, 4)
        details[n] = {
            'pred_freq': pred_freq.get(n, 0),
            'recent_freq': recent_freq.get(n, 0),
            'conformal_rel': round(conformal_scores[n]['reliability'], 3),
            'sweet_spot': n in neg_sel['sweet_spot'],
            'over_consensus': n in neg_sel['over_consensus'],
            'diversity_families': diversity_scores[n]['family_count'],
            'omission': omission[n],
            'we56': n in we56_union,
            'we28': n in we28_inter,
            'struct': round(struct_scores.get(n, 0), 2),
        }

    return composite, details

# ============================================================
# 11. POOL SELECTION WITH CONSTRAINTS
# ============================================================
def select_optimized_pools(composite, details, last_draw, target_sizes=[10, 15, 20, 25, 30]):
    """Select pools with zone balance, odd/even, consecutive pairs."""
    sorted_nums = sorted(range(1, 81), key=lambda x: -composite[x])

    pools = {}
    for size in target_sizes:
        # Take expanded candidate pool
        candidates = sorted_nums[:int(size * 2)]
        selected = []
        zone_count = [0, 0, 0, 0]
        max_per_zone = max(3, (size // 4) + 2)

        # First pass: top candidates with zone balance
        for n in candidates:
            if len(selected) >= size:
                break
            zone = (n - 1) // 20
            if zone_count[zone] < max_per_zone:
                selected.append(n)
                zone_count[zone] += 1

        # Ensure at least 2 per zone for size >= 15
        if size >= 15:
            for zone in range(4):
                if zone_count[zone] < 2:
                    for n in candidates:
                        if n not in selected and (n - 1) // 20 == zone:
                            # Replace lowest-scoring selected in over-represented zone
                            over_zones = [z for z in range(4) if zone_count[z] > max_per_zone - 1]
                            if over_zones:
                                removable = [s for s in selected if (s-1)//20 in over_zones]
                                if removable:
                                    worst = min(removable, key=lambda x: composite[x])
                                    wz = (worst - 1) // 20
                                    selected.remove(worst)
                                    zone_count[wz] -= 1
                                    selected.append(n)
                                    zone_count[zone] += 1
                                    break

        pools[size] = sorted(selected)

    return pools

# ============================================================
# MAIN ANALYSIS
# ============================================================
def main():
    print("=" * 70)
    print("KL8 ADVANCED ANALYSIS - 2026-02-25")
    print("=" * 70)

    # Load data
    print("\n[1/10] Loading historical draws...")
    draws, dates = load_draws()
    print(f"  Total draws: {len(draws)}, Latest: {dates[-1]}")

    # The actual 2026-02-24 draw
    actual_0224 = draws[-1]  # Last draw in data
    print(f"  2026-02-24 actual: {sorted(actual_0224)}")

    # Load 2026-02-24 predictions (to evaluate)
    print("\n[2/10] Evaluating 2026-02-24 predictions vs actual...")
    preds_0224 = load_predictions('2026-02-24')
    eval_0224 = evaluate_predictions(preds_0224, actual_0224)

    # Print top performers
    sorted_eval = sorted(eval_0224.items(), key=lambda x: -x[1]['hit_count'])
    print("\n  Top 20 model-quantile combos for 2026-02-24:")
    for (model, q), res in sorted_eval[:20]:
        print(f"    {model}({q}): {res['hit_count']}/{res['pool_size']} "
              f"= {res['hit_rate']:.1%} | Hits: {res['hits']}")

    # WE 0.5 and 0.6 specific analysis
    print("\n  WE(0.5) hits:", eval_0224.get(('WeightedEnsemble', '0.5'), {}).get('hit_count', 'N/A'))
    print("  WE(0.6) hits:", eval_0224.get(('WeightedEnsemble', '0.6'), {}).get('hit_count', 'N/A'))

    we5_set = preds_0224.get(('WeightedEnsemble', '0.5'), set())
    we6_set = preds_0224.get(('WeightedEnsemble', '0.6'), set())
    we56_union = {n for n in (we5_set | we6_set) if 1 <= n <= 80}
    we56_hits = we56_union & actual_0224
    print(f"  WE(0.5+0.6) union: {len(we56_union)} numbers, {len(we56_hits)} hits = {len(we56_hits)/max(1,len(we56_union)):.1%}")
    print(f"  WE(0.5+0.6) hit numbers: {sorted(we56_hits)}")

    # WE 0.2 ∩ 0.8
    we2_set = preds_0224.get(('WeightedEnsemble', '0.2'), set())
    we8_set = preds_0224.get(('WeightedEnsemble', '0.8'), set())
    we28_inter = {n for n in (we2_set & we8_set) if 1 <= n <= 80}
    we28_hits = we28_inter & actual_0224
    print(f"  WE(0.2∩0.8): {len(we28_inter)} numbers, {len(we28_hits)} hits")

    # Pool shrink report evaluation
    pool_shrink_20 = {8, 13, 16, 19, 23, 24, 27, 28, 29, 33, 43, 49, 52, 56, 68, 72, 73, 74, 76, 79}
    ps_hits = pool_shrink_20 & actual_0224
    print(f"  POOL_SHRINK Pool-20: {len(ps_hits)} hits = {len(ps_hits)/20:.1%} | {sorted(ps_hits)}")

    # findings.md strategies evaluation
    strat_a = {6, 7, 11, 14, 16, 18, 23, 27, 29, 36, 44, 49, 52, 54, 58, 63, 69, 73, 74, 78}
    strat_d = {7, 11, 16, 19, 24, 27, 29, 36, 42, 44, 49, 54, 56, 58, 68, 69, 73, 74, 78, 79}
    print(f"  findings.md Strategy A: {len(strat_a & actual_0224)} hits | {sorted(strat_a & actual_0224)}")
    print(f"  findings.md Strategy D: {len(strat_d & actual_0224)} hits | {sorted(strat_d & actual_0224)}")

    # WE backtest
    print("\n[3/10] WE 0.5+0.6 historical backtest...")
    we_bt = we_quantile_backtest(draws, dates)
    if we_bt['union']:
        avg_union_hits = np.mean([r['hits'] for r in we_bt['union']])
        avg_union_pool = np.mean([r['pool'] for r in we_bt['union']])
        avg_05_hits = np.mean([r['hits'] for r in we_bt['0.5']])
        avg_06_hits = np.mean([r['hits'] for r in we_bt['0.6']])
        print(f"  WE(0.5) avg hits: {avg_05_hits:.2f}/20")
        print(f"  WE(0.6) avg hits: {avg_06_hits:.2f}/20")
        print(f"  WE(0.5+0.6) union avg: {avg_union_hits:.2f} hits in {avg_union_pool:.1f}-number pool")
        print(f"  WE(0.5+0.6) union hit rate: {avg_union_hits/avg_union_pool:.2%}")

        # Find best single-day performances
        best_days = sorted(we_bt['union'], key=lambda x: -x['hits'])[:5]
        print("  Best 5 union hit days:")
        for d in best_days:
            print(f"    {d['date']}: {d['hits']}/{d['pool']} = {d['hits']/d['pool']:.1%}")

    # Load 2026-02-25 predictions
    print("\n[4/10] Loading 2026-02-25 predictions...")
    preds_0225 = load_predictions('2026-02-25')
    print(f"  Prediction sets: {len(preds_0225)}")

    # Conformal scoring
    print("\n[5/10] Computing conformal non-conformity scores...")
    pred_dates = [d for d in load_all_historical_predictions() if d in set(dates)]
    conformal = conformal_nonconformity_scores(draws, dates, pred_dates)

    top_reliable = sorted(range(1, 81), key=lambda n: -conformal[n]['reliability'])[:15]
    print("  Top 15 most reliable numbers (when predicted):")
    for n in top_reliable:
        c = conformal[n]
        print(f"    #{n}: reliability={c['reliability']:.3f}, "
              f"hit_rate={c['hit_rate']:.3f}, "
              f"predicted={c['predicted_count']}, hits={c['hit_count']}")

    # Negative selection
    print("\n[6/10] Negative selection analysis...")
    neg_sel = negative_selection_analysis(preds_0225, conformal)
    print(f"  Over-consensus (>45%): {sorted(neg_sel['over_consensus'].keys())}")
    print(f"  Sweet spot (20-40%): {len(neg_sel['sweet_spot'])} numbers")
    print(f"  Under-consensus but reliable: {sorted(neg_sel['under_consensus'].keys())}")

    # Calibrated elimination
    print("\n[7/10] Calibrated elimination scoring...")
    elim = calibrated_elimination(preds_0225, conformal, draws)

    top_eliminate = sorted(range(1, 81), key=lambda n: -elim[n]['eliminate_score'])[:15]
    print("  Top 15 numbers to ELIMINATE (highest over-prediction + low reliability):")
    for n in top_eliminate:
        e = elim[n]
        print(f"    #{n}: elim_score={e['eliminate_score']:.3f}, "
              f"over_pred_ratio={e['over_pred_ratio']:.3f}, "
              f"conformal_rel={e['conformal_reliability']:.3f}")

    top_keep = sorted(range(1, 81), key=lambda n: elim[n]['eliminate_score'])[:15]
    print("  Top 15 numbers to KEEP (lowest elimination score):")
    for n in top_keep:
        e = elim[n]
        print(f"    #{n}: elim_score={e['eliminate_score']:.3f}, "
              f"recent_freq={e['recent_freq']}, pred_freq={e['pred_freq']}")

    # Cross-model diversity
    print("\n[8/10] Cross-model diversity analysis...")
    diversity = cross_model_diversity(preds_0225)

    # Quantile intersections
    print("\n[9/10] Mining WE quantile intersections for 2026-02-25...")
    q_inters = mine_quantile_intersections(preds_0225)
    for name, data in sorted(q_inters.items(), key=lambda x: -x[1]['size']):
        if data['size'] >= 1:
            print(f"  WE({name}): {data['size']} numbers → {data['intersection']}")

    # Mega composite scoring
    print("\n[10/10] Computing 12-dimensional mega composite scores...")
    composite, details = mega_composite_score(
        preds_0225, draws, dates, conformal, neg_sel, elim, diversity)

    # Select pools
    pools = select_optimized_pools(composite, details, actual_0224)

    # Print results
    print("\n" + "=" * 70)
    print("FINAL RESULTS")
    print("=" * 70)

    top40 = sorted(range(1, 81), key=lambda n: -composite[n])[:40]
    print("\nTop-40 Composite Scores:")
    print(f"{'#':>3} {'Num':>4} {'Score':>7} {'Freq':>5} {'Rec30':>6} {'Conf':>6} "
          f"{'Sweet':>5} {'OC':>3} {'Div':>4} {'Omit':>5} {'WE56':>4} {'WE28':>4}")
    for i, n in enumerate(top40):
        d = details[n]
        print(f"{i+1:>3} {n:>4} {composite[n]:>7.4f} {d['pred_freq']:>5} "
              f"{d['recent_freq']:>6} {d['conformal_rel']:>6.3f} "
              f"{'✓' if d['sweet_spot'] else ' ':>5} "
              f"{'✗' if d['over_consensus'] else ' ':>3} "
              f"{d['diversity_families']:>4} {d['omission']:>5} "
              f"{'✓' if d['we56'] else ' ':>4} {'★' if d['we28'] else ' ':>4}")

    # Bottom 15 (to eliminate)
    bottom15 = sorted(range(1, 81), key=lambda n: composite[n])[:15]
    print("\nBottom-15 (ELIMINATE):")
    for n in bottom15:
        d = details[n]
        print(f"  #{n}: score={composite[n]:.4f}, pred_freq={d['pred_freq']}, "
              f"recent={d['recent_freq']}, conf_rel={d['conformal_rel']:.3f}")

    print("\n" + "=" * 70)
    print("RECOMMENDED POOLS")
    print("=" * 70)

    for size, nums in pools.items():
        zones = [0, 0, 0, 0]
        for n in nums:
            zones[(n - 1) // 20] += 1
        odd = sum(1 for n in nums if n % 2 == 1)
        total_sum = sum(nums)
        # Count consecutive pairs
        consec_pairs = sum(1 for i in range(len(nums)-1) if nums[i+1] - nums[i] == 1)
        # Hits against last draw
        repeat = len(set(nums) & actual_0224)

        print(f"\n  Pool-{size}: {nums}")
        print(f"    Zones: {zones}, Odd/Even: {odd}/{size-odd}, Sum: {total_sum}")
        print(f"    Consecutive pairs: {consec_pairs}, Last draw repeats: {repeat}")
        print(f"    Sum target ~810: {'✓' if abs(total_sum - 810) < 100 else '△' if abs(total_sum - 810) < 150 else '✗'}")

    # Save results
    results = {
        'analysis_date': '2026-02-25',
        'last_draw_date': dates[-1],
        'last_draw': sorted(actual_0224),
        'eval_0224': {
            'we5_hits': eval_0224.get(('WeightedEnsemble', '0.5'), {}).get('hit_count', 0),
            'we6_hits': eval_0224.get(('WeightedEnsemble', '0.6'), {}).get('hit_count', 0),
            'we56_union_hits': len(we56_hits),
            'we56_union_size': len(we56_union),
            'pool_shrink_hits': len(ps_hits),
        },
        'we_backtest': {
            'avg_05_hits': float(avg_05_hits) if we_bt['union'] else 0,
            'avg_06_hits': float(avg_06_hits) if we_bt['union'] else 0,
            'avg_union_hits': float(avg_union_hits) if we_bt['union'] else 0,
            'avg_union_pool': float(avg_union_pool) if we_bt['union'] else 0,
        },
        'pools': {str(k): v for k, v in pools.items()},
        'top30_scores': {str(n): composite[n] for n in top40[:30]},
        'we28_intersection': sorted(we28_inter) if we28_inter else [],
        'over_consensus_eliminate': sorted(neg_sel['over_consensus'].keys()),
    }

    output_file = PRED_DIR / '2026-02-25' / 'advanced_analysis_results.json'
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nResults saved to: {output_file}")

    return composite, details, pools, results, we_bt, eval_0224, neg_sel, elim, conformal, q_inters

if __name__ == "__main__":
    main()
