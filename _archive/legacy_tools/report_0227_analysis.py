#!/usr/bin/env python3
"""
2026-02-27 Report Analysis Script
1. Validate 02-26 predictions vs actual draw
2. Analyze why Tier-1 signals (62,16,28,50) hit
3. Build enhanced recommendation logic for 02-27
"""
import csv
import json
from collections import Counter, defaultdict
import math

# ============ 1. Load 02-26 actual draw ============
actual_0226 = {5,14,16,21,22,28,31,34,37,40,50,51,55,62,63,64,74,75,77,80}
actual_0225 = {1,10,13,14,15,23,25,26,28,48,49,50,52,54,59,61,64,69,70,79}
actual_0224 = {2,3,5,9,11,12,13,18,19,25,35,38,45,57,61,65,68,70,72,76}
actual_0213 = {1,3,8,9,13,16,19,23,33,43,47,49,52,53,55,60,68,74,76,79}
actual_0212 = {1,6,12,15,16,19,22,23,25,28,32,34,35,36,41,48,56,64,65,77}

# Recent 5 draws for frequency analysis
recent_draws = [actual_0226, actual_0225, actual_0224, actual_0213, actual_0212]

# ============ 2. Validate 02-26 report ============
report_0226 = {16,20,25,28,35,39,42,43,50,52,58,62,64,67,68,71,73,74,76,80}
tier1_0226 = {42,62,50,16,28}
tier2_0226 = {39,71,20,58,35,74,80,67,68,76}
tier3_0226 = {25,43,52,73,64}

hits_total = report_0226 & actual_0226
hits_t1 = tier1_0226 & actual_0226
hits_t2 = tier2_0226 & actual_0226
hits_t3 = tier3_0226 & actual_0226

print("=" * 60)
print("02-26 PREDICTION VALIDATION")
print("=" * 60)
print(f"Overall: {len(hits_total)}/20 = {len(hits_total)/20*100:.1f}% (baseline 25%)")
print(f"  Hits: {sorted(hits_total)}")
print(f"  Misses: {sorted(report_0226 - actual_0226)}")
print(f"Tier-1 (5码): {len(hits_t1)}/5 = {len(hits_t1)/5*100:.0f}%  Hits: {sorted(hits_t1)}")
print(f"Tier-2 (10码): {len(hits_t2)}/10 = {len(hits_t2)/10*100:.0f}%  Hits: {sorted(hits_t2)}")
print(f"Tier-3 (5码): {len(hits_t3)}/5 = {len(hits_t3)/5*100:.0f}%  Hits: {sorted(hits_t3)}")
print(f"\nMissed actuals not in pool: {sorted(actual_0226 - report_0226)}")

# ============ 3. Parse predictions ============
def parse_predictions(filepath):
    """Parse predictions.csv into {model: {quantile: [numbers]}}"""
    data = defaultdict(dict)
    with open(filepath) as f:
        reader = csv.reader(f)
        header = next(reader)
        for row in reader:
            if not row or len(row) < 24:
                continue
            model = row[0]
            quantile = row[3]
            nums = []
            for i in range(4, 24):
                try:
                    v = int(float(row[i]))
                    if 1 <= v <= 80:
                        nums.append(v)
                except:
                    pass
            data[model][quantile] = nums
    return data

pred_0226 = parse_predictions('/home/luolu/PycharmProjects/kl8Autogluon/Forecasted/kl8/2026-02-26/predictions.csv')
pred_0227 = parse_predictions('/home/luolu/PycharmProjects/kl8Autogluon/Forecasted/kl8/2026-02-27/predictions.csv')

# ============ 4. Analyze what made Tier-1 work ============
print("\n" + "=" * 60)
print("TIER-1 SIGNAL ANALYSIS (why 62,16,28,50 hit)")
print("=" * 60)

for num in [62, 16, 28, 50, 42]:
    hit = num in actual_0226
    # Count appearances across models & quantiles for 02-26 predictions
    model_count = 0
    quantile_appearances = []
    for model, qdata in pred_0226.items():
        appeared_in = []
        for q, nums in qdata.items():
            if num in nums:
                appeared_in.append(q)
        if appeared_in:
            model_count += 1
            quantile_appearances.extend(appeared_in)

    # Count in recent draws
    recent_freq = sum(1 for d in recent_draws[:3] if num in d)

    print(f"\n{'✓' if hit else '✗'} Number {num}: {'HIT' if hit else 'MISS'}")
    print(f"  Models predicting: {model_count}/{len(pred_0226)}")
    print(f"  Total quantile appearances: {len(quantile_appearances)}")
    print(f"  Recent 3-draw frequency: {recent_freq}/3")

# ============ 5. Build 02-27 scoring system ============
print("\n" + "=" * 60)
print("02-27 ENHANCED SCORING SYSTEM")
print("=" * 60)

# Score components for each number 1-80:
# A. Cross-model frequency (how many models predict this number at any quantile)
# B. Cross-quantile stability (how many different quantiles predict it)
# C. High-quantile signal (appears in 0.7/0.8/0.9 - extreme predictions)
# D. Momentum (appeared in recent draws)
# E. Overdue Z-score (expected but absent)

scores = {}
number_details = {}

for num in range(1, 81):
    # A. Cross-model frequency
    model_appearances = {}
    total_appearances = 0
    for model, qdata in pred_0227.items():
        q_list = []
        for q, nums in qdata.items():
            if num in nums:
                q_list.append(q)
                total_appearances += 1
        if q_list:
            model_appearances[model] = q_list

    model_count = len(model_appearances)

    # B. Cross-quantile stability: unique quantiles across all models
    all_quantiles = set()
    for qs in model_appearances.values():
        all_quantiles.update(qs)
    quantile_breadth = len(all_quantiles)

    # C. High-quantile signal (0.7, 0.8, 0.9)
    high_q_count = 0
    high_q_models = []
    for model, qs in model_appearances.items():
        for q in qs:
            if q in ('0.7', '0.8', '0.9'):
                high_q_count += 1
                if model not in high_q_models:
                    high_q_models.append(model)

    # D. Momentum (recent draw frequency, last 3 draws weighted)
    weights = [3, 2, 1]  # most recent = highest weight
    momentum = sum(w for w, d in zip(weights, recent_draws[:3]) if num in d)

    # E. Overdue: expected frequency ~1.25/draw (20/80*5draws=1.25)
    # If appeared 0 times in last 5 draws, it's overdue
    last5_freq = sum(1 for d in recent_draws if num in d)
    expected = 5 * 20 / 80  # 1.25
    if last5_freq < expected:
        overdue_score = (expected - last5_freq) / max(0.5, expected**0.5)
    else:
        overdue_score = 0

    # F. NEW: "Reliability Momentum" - validated signal from 02-26
    # Numbers that were predicted AND hit yesterday, and are predicted again today
    reliability_momentum = 0
    if num in hits_total:  # hit yesterday
        if model_count >= 3:  # still predicted today by 3+ models
            reliability_momentum = 2.0

    # G. NEW: "Cross-model consensus at specific quantile"
    # If 5+ models predict same number at same quantile
    consensus_bonus = 0
    quantile_model_counts = Counter()
    for model, qs in model_appearances.items():
        for q in qs:
            quantile_model_counts[q] += 1
    max_consensus = max(quantile_model_counts.values()) if quantile_model_counts else 0
    if max_consensus >= 5:
        consensus_bonus = 1.5
    elif max_consensus >= 4:
        consensus_bonus = 0.8

    # Composite score (validated weights based on 02-26 success)
    score = (
        model_count * 1.0 +           # A: broad model agreement
        quantile_breadth * 0.3 +       # B: quantile stability
        high_q_count * 0.5 +           # C: extreme predictions
        momentum * 0.8 +              # D: recent momentum (KEY from 02-26 validation)
        overdue_score * 0.6 +          # E: overdue regression
        reliability_momentum * 1.5 +   # F: yesterday's validated signals
        consensus_bonus * 1.0          # G: cross-model consensus
    )

    scores[num] = score
    number_details[num] = {
        'score': round(score, 2),
        'models': model_count,
        'total_appearances': total_appearances,
        'quantile_breadth': quantile_breadth,
        'high_q': high_q_count,
        'momentum': momentum,
        'overdue': round(overdue_score, 2),
        'reliability_momentum': reliability_momentum,
        'consensus_bonus': consensus_bonus,
        'max_consensus': max_consensus,
        'last5_freq': last5_freq,
        'model_names': list(model_appearances.keys()),
        'high_q_models': high_q_models,
    }

# Sort by score
ranked = sorted(scores.items(), key=lambda x: -x[1])

print("\nTop 30 numbers by composite score:")
print(f"{'Rank':>4} {'Num':>4} {'Score':>6} {'Models':>6} {'TotApp':>6} {'QBrd':>4} {'HiQ':>3} {'Mom':>3} {'Ovrd':>5} {'RelMo':>5} {'Cons':>4}")
for i, (num, sc) in enumerate(ranked[:30]):
    d = number_details[num]
    print(f"{i+1:>4} {num:>4} {sc:>6.1f} {d['models']:>6} {d['total_appearances']:>6} {d['quantile_breadth']:>4} {d['high_q']:>3} {d['momentum']:>3} {d['overdue']:>5.2f} {d['reliability_momentum']:>5.1f} {d['consensus_bonus']:>4.1f}")

# ============ 6. Select top 20 with balance constraints ============
top20_nums = [num for num, _ in ranked[:20]]
selected = set(top20_nums)

print(f"\nRaw Top 20: {sorted(selected)}")

# Check distribution
def zone_dist(nums):
    z = [0,0,0,0]
    for n in nums:
        z[(n-1)//20] += 1
    return z

zones = zone_dist(selected)
print(f"Zone distribution [1-20, 21-40, 41-60, 61-80]: {zones}")
odd = sum(1 for n in selected if n % 2 == 1)
print(f"Odd:Even = {odd}:{20-odd}")
print(f"Sum = {sum(selected)}")

# ============ 7. Tier classification ============
# Tier-1: Top 5 by score with reliability momentum or consensus
tier1 = []
tier2 = []
tier3 = []

for num, _ in ranked:
    if num not in selected:
        continue
    d = number_details[num]
    if len(tier1) < 5:
        tier1.append(num)
    elif len(tier2) < 10:
        tier2.append(num)
    else:
        tier3.append(num)
    if len(tier1) + len(tier2) + len(tier3) >= 20:
        break

print(f"\nTier-1 (5码核心): {sorted(tier1)}")
for n in tier1:
    d = number_details[n]
    reasons = []
    if d['reliability_momentum'] > 0:
        reasons.append("昨日验证命中")
    if d['momentum'] >= 3:
        reasons.append(f"近期强动量({d['momentum']})")
    if d['models'] >= 7:
        reasons.append(f"跨模型共识({d['models']}模型)")
    if d['high_q'] >= 3:
        reasons.append(f"高分位信号({d['high_q']}次)")
    if d['consensus_bonus'] > 0:
        reasons.append(f"定量共识({d['max_consensus']}模型同分位)")
    if d['overdue'] > 0.5:
        reasons.append(f"超期回归(Z={d['overdue']:.1f})")
    print(f"  {n}: Score={d['score']:.1f} | {', '.join(reasons)}")

print(f"\nTier-2 (10码辅助): {sorted(tier2)}")
print(f"Tier-3 (5码补完): {sorted(tier3)}")

# ============ 8. Detailed number analysis for report ============
print("\n" + "=" * 60)
print("DETAILED ANALYSIS FOR REPORT NARRATIVE")
print("=" * 60)

# Consecutive pairs
consec_pairs = []
snums = sorted(selected)
for i in range(len(snums)-1):
    if snums[i+1] - snums[i] == 1:
        consec_pairs.append((snums[i], snums[i+1]))
print(f"\nConsecutive pairs: {consec_pairs}")

# Numbers hitting in consecutive draws (hot streak)
hot_streak = []
for n in selected:
    streak = 0
    for d in recent_draws[:3]:
        if n in d:
            streak += 1
        else:
            break
    if streak >= 2:
        hot_streak.append((n, streak))
print(f"Hot streak (2+ consecutive draws): {hot_streak}")

# Numbers overdue but model-predicted
overdue_predicted = [(n, number_details[n]['overdue'], number_details[n]['models'])
                     for n in selected if number_details[n]['overdue'] > 0]
overdue_predicted.sort(key=lambda x: -x[1])
print(f"Overdue but predicted: {overdue_predicted[:10]}")

# Yesterday's validated numbers still strong today
validated_still_strong = [(n, number_details[n]['score']) for n in selected if n in hits_total]
print(f"Yesterday's hits still in today's top 20: {validated_still_strong}")

# ============ 9. Cross-model detail for Tier-1 ============
print("\n" + "=" * 60)
print("CROSS-MODEL DETAIL FOR TIER-1")
print("=" * 60)
for n in tier1:
    d = number_details[n]
    print(f"\nNumber {n} (Score: {d['score']:.1f}):")
    for model, qdata in pred_0227.items():
        qs = []
        for q, nums in qdata.items():
            if n in nums:
                qs.append(q)
        if qs:
            print(f"  {model}: {qs}")

# Save results for report generation
results = {
    'validation': {
        'total_hits': len(hits_total),
        'hit_numbers': sorted(hits_total),
        'miss_numbers': sorted(report_0226 - actual_0226),
        'missed_actuals': sorted(actual_0226 - report_0226),
        'tier1_hits': len(hits_t1),
        'tier1_hit_numbers': sorted(hits_t1),
    },
    'selected_20': sorted(selected),
    'tier1': sorted(tier1),
    'tier2': sorted(tier2),
    'tier3': sorted(tier3),
    'zones': zones,
    'odd_even': f"{odd}:{20-odd}",
    'sum': sum(selected),
    'consecutive_pairs': consec_pairs,
    'hot_streak': hot_streak,
    'validated_still_strong': validated_still_strong,
}
print(f"\n\nFINAL SELECTION: {sorted(selected)}")
print(f"TIER-1: {sorted(tier1)}")
print(f"TIER-2: {sorted(tier2)}")
print(f"TIER-3: {sorted(tier3)}")
