#!/usr/bin/env python3
"""
KL8 Optimal Pool Search: Find smallest number pools with highest hit density.
6 methods compared, all backtested on R2 regime (2026-01-28 to 2026-02-08).
"""

import numpy as np
import pandas as pd
from pathlib import Path
from itertools import combinations
from collections import Counter, defaultdict
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# CONFIGURATION
# ============================================================
BASE_DIR = Path("/home/luolu/PycharmProjects/kl8Autogluon")
DATA_FILE = BASE_DIR / "Data" / "kl8_data.csv"
FORECAST_DIR = BASE_DIR / "Forecasted" / "kl8"
TARGET_DATE = "2026-02-09"
R2_START = "2026-01-28"
R2_END = "2026-02-08"
N_TOTAL = 80
N_DRAWN = 20
RANDOM_BASELINE = N_DRAWN / N_TOTAL  # 0.25

# ============================================================
# DATA LOADING
# ============================================================
def load_lottery_data():
    """Load actual lottery draws as date -> set of numbers."""
    df = pd.read_csv(DATA_FILE)
    draws = {}
    num_cols = [f"num_{i}" for i in range(1, 21)]
    for _, row in df.iterrows():
        date = str(row['date'])
        nums = set(int(row[c]) for c in num_cols)
        draws[date] = nums
    return draws

def load_predictions(date_str):
    """Load predictions for a date. Returns list of (model, quantile, set_of_20_numbers)."""
    pred_file = FORECAST_DIR / date_str / "predictions.csv"
    if not pred_file.exists():
        return []
    df = pd.read_csv(pred_file)
    num_cols = [c for c in df.columns if c.startswith("number_")]
    results = []
    for _, row in df.iterrows():
        model = row['model']
        q = str(row['quantile'])
        nums = set(int(row[c]) for c in num_cols)
        results.append((model, q, nums))
    return results

def encode_binary(num_set, n=80):
    """Encode a set of numbers as an 80-dim binary vector."""
    vec = np.zeros(n, dtype=np.int8)
    for num in num_set:
        if 1 <= num <= n:
            vec[num - 1] = 1
    return vec

# ============================================================
# LOAD ALL DATA
# ============================================================
print("=" * 80)
print("KL8 OPTIMAL POOL SEARCH - SMALLEST POOLS, HIGHEST HIT DENSITY")
print("=" * 80)

draws = load_lottery_data()

# R2 regime dates (dates with both predictions and lottery data)
all_dates = sorted([d for d in draws.keys() if R2_START <= d <= R2_END])
print(f"\nR2 regime dates ({R2_START} to {R2_END}): {len(all_dates)} days")
print(f"Dates: {all_dates}")

# Load predictions for all R2 dates + target
all_preds = {}
for d in all_dates + [TARGET_DATE]:
    preds = load_predictions(d)
    if preds:
        all_preds[d] = preds

print(f"Dates with predictions: {sorted(all_preds.keys())}")

# Get unique model/quantile combos (excluding 'mean')
sample_preds = all_preds[all_dates[0]]
all_combos = [(m, q) for m, q, _ in sample_preds if q != 'mean']
print(f"Total model/quantile combos (excl mean): {len(all_combos)}")

# Build binary matrices for R2 regime
combo_names = [f"{m}|{q}" for m, q in all_combos]
n_combos = len(all_combos)
n_dates = len(all_dates)

pred_matrix = np.zeros((n_combos, n_dates, N_TOTAL), dtype=np.int8)
actual_matrix = np.zeros((n_dates, N_TOTAL), dtype=np.int8)

for di, date in enumerate(all_dates):
    actual_matrix[di] = encode_binary(draws[date])
    preds = all_preds[date]
    pred_lookup = {(m, q): nums for m, q, nums in preds}
    for ci, (m, q) in enumerate(all_combos):
        if (m, q) in pred_lookup:
            pred_matrix[ci, di] = encode_binary(pred_lookup[(m, q)])

# Compute hit counts for each combo on each date
hits_matrix = np.sum(pred_matrix & actual_matrix[np.newaxis, :, :], axis=2)  # (n_combos, n_dates)

# Average hit rate per combo over R2
avg_hits = hits_matrix.mean(axis=1)
avg_rates = avg_hits / N_DRAWN

# Rank combos by R2 hit rate
combo_ranking = np.argsort(-avg_hits)
print(f"\n{'='*80}")
print("TOP-15 MODEL/QUANTILE COMBOS BY R2 HIT RATE")
print(f"{'='*80}")
print(f"{'Rank':<5} {'Combo':<45} {'Avg Hits':<10} {'Hit Rate':<10} {'Hits by day'}")
for rank, ci in enumerate(combo_ranking[:15]):
    name = combo_names[ci]
    day_hits = hits_matrix[ci]
    print(f"{rank+1:<5} {name:<45} {avg_hits[ci]:<10.2f} {avg_rates[ci]:<10.3f} {list(day_hits)}")

# Load target date predictions
target_preds = all_preds.get(TARGET_DATE, [])
target_lookup = {(m, q): nums for m, q, nums in target_preds if q != 'mean'}

# ============================================================
# METHOD 1: Intersection of top-K performers
# ============================================================
print(f"\n{'='*80}")
print("METHOD 1: INTERSECTION OF TOP-K PERFORMERS")
print(f"{'='*80}")

def backtest_pool(pool_set, actual_matrix, all_dates):
    """Backtest a fixed pool against R2 actual draws."""
    pool_vec = encode_binary(pool_set)
    hits_per_day = []
    for di in range(len(all_dates)):
        h = int(np.sum(pool_vec & actual_matrix[di]))
        hits_per_day.append(h)
    return hits_per_day

for K in [3, 5, 7, 10]:
    top_k_indices = combo_ranking[:K]
    top_k_combos = [all_combos[ci] for ci in top_k_indices]

    # Get target date predictions for top-K
    target_sets = []
    for m, q in top_k_combos:
        if (m, q) in target_lookup:
            target_sets.append(target_lookup[(m, q)])

    if not target_sets:
        print(f"\nTop-{K}: No target predictions available")
        continue

    # Intersection = numbers in ALL top-K predictions
    intersection = set.intersection(*target_sets)

    # Backtest: for each R2 date, compute intersection of top-K, then measure hits
    r2_hits_list = []
    for di, date in enumerate(all_dates):
        preds = all_preds[date]
        pred_lookup_day = {(m, q): nums for m, q, nums in preds}
        day_sets = [pred_lookup_day[(m, q)] for m, q in top_k_combos if (m, q) in pred_lookup_day]
        if day_sets:
            day_inter = set.intersection(*day_sets)
            day_hits = len(day_inter & draws[date])
            r2_hits_list.append((len(day_inter), day_hits))
        else:
            r2_hits_list.append((0, 0))

    pool_sizes = [s for s, h in r2_hits_list]
    hit_counts = [h for s, h in r2_hits_list]
    avg_pool = np.mean(pool_sizes)
    avg_hit = np.mean(hit_counts)
    density = avg_hit / avg_pool if avg_pool > 0 else 0

    print(f"\nTop-{K} intersection:")
    print(f"  Target {TARGET_DATE} pool: {sorted(intersection)} (size={len(intersection)})")
    print(f"  R2 backtest pool sizes: {pool_sizes} (avg={avg_pool:.1f})")
    print(f"  R2 backtest hits:       {hit_counts} (avg={avg_hit:.2f})")
    print(f"  Hit density: {density:.3f} (random baseline: {RANDOM_BASELINE:.3f})")
    print(f"  Top-K combos: {[combo_names[ci] for ci in top_k_indices]}")

# ============================================================
# METHOD 2: Multi-layer intersection pyramid
# ============================================================
print(f"\n{'='*80}")
print("METHOD 2: MULTI-LAYER INTERSECTION PYRAMID")
print(f"{'='*80}")

def compute_layer(top_k_indices, threshold_frac, all_combos, target_lookup, all_preds, all_dates, draws, actual_matrix):
    K = len(top_k_indices)
    top_k_combos = [all_combos[ci] for ci in top_k_indices]
    threshold = int(np.ceil(threshold_frac * K))

    # Target date
    target_counts = Counter()
    for m, q in top_k_combos:
        if (m, q) in target_lookup:
            for n in target_lookup[(m, q)]:
                target_counts[n] += 1
    target_pool = sorted([n for n, c in target_counts.items() if c >= threshold])

    # Backtest
    r2_results = []
    for di, date in enumerate(all_dates):
        preds = all_preds[date]
        pred_lookup_day = {(m, q): nums for m, q, nums in preds}
        day_counts = Counter()
        for m, q in top_k_combos:
            if (m, q) in pred_lookup_day:
                for n in pred_lookup_day[(m, q)]:
                    day_counts[n] += 1
        day_pool = set(n for n, c in day_counts.items() if c >= threshold)
        day_hits = len(day_pool & draws[date])
        r2_results.append((len(day_pool), day_hits))

    return target_pool, r2_results

layers = [
    ("Platinum (top-3 ALL)", combo_ranking[:3], 1.0),
    ("Gold (top-5 ALL)", combo_ranking[:5], 1.0),
    ("Silver (top-10 80%)", combo_ranking[:10], 0.8),
    ("Bronze (top-10 60%)", combo_ranking[:10], 0.6),
]

for name, indices, frac in layers:
    pool, r2_results = compute_layer(indices, frac, all_combos, target_lookup, all_preds, all_dates, draws, actual_matrix)
    sizes = [s for s, h in r2_results]
    hits = [h for s, h in r2_results]
    avg_s = np.mean(sizes)
    avg_h = np.mean(hits)
    density = avg_h / avg_s if avg_s > 0 else 0

    print(f"\n{name}:")
    print(f"  Target pool: {pool} (size={len(pool)})")
    print(f"  R2 backtest sizes: {sizes} (avg={avg_s:.1f})")
    print(f"  R2 backtest hits:  {hits} (avg={avg_h:.2f})")
    print(f"  Hit density: {density:.3f} | Min/Max hits: {min(hits)}/{max(hits)}")

# ============================================================
# METHOD 3: Conditional frequency boosting
# ============================================================
print(f"\n{'='*80}")
print("METHOD 3: CONDITIONAL FREQUENCY BOOSTING")
print(f"{'='*80}")

top5_indices = combo_ranking[:5]
top5_combos = [all_combos[ci] for ci in top5_indices]
print(f"Using top-5 combos: {[combo_names[ci] for ci in top5_indices]}")

# For each number 1-80, compute conditional probability
cond_pred_count = np.zeros(N_TOTAL)
cond_hit_count = np.zeros(N_TOTAL)

for di, date in enumerate(all_dates):
    preds = all_preds[date]
    pred_lookup_day = {(m, q): nums for m, q, nums in preds}

    for num in range(1, N_TOTAL + 1):
        predicted_by_any = False
        for m, q in top5_combos:
            if (m, q) in pred_lookup_day and num in pred_lookup_day[(m, q)]:
                predicted_by_any = True
                break
        if predicted_by_any:
            cond_pred_count[num - 1] += 1
            if num in draws[date]:
                cond_hit_count[num - 1] += 1

cond_rate = np.zeros(N_TOTAL)
for i in range(N_TOTAL):
    if cond_pred_count[i] > 0:
        cond_rate[i] = cond_hit_count[i] / cond_pred_count[i]

# Also compute per-combo conditional (predicted by ALL top-5)
all5_pred_count = np.zeros(N_TOTAL)
all5_hit_count = np.zeros(N_TOTAL)
for di, date in enumerate(all_dates):
    preds = all_preds[date]
    pred_lookup_day = {(m, q): nums for m, q, nums in preds}
    for num in range(1, N_TOTAL + 1):
        predicted_by_all = all(
            (m, q) in pred_lookup_day and num in pred_lookup_day[(m, q)]
            for m, q in top5_combos
        )
        if predicted_by_all:
            all5_pred_count[num - 1] += 1
            if num in draws[date]:
                all5_hit_count[num - 1] += 1

all5_rate = np.zeros(N_TOTAL)
for i in range(N_TOTAL):
    if all5_pred_count[i] > 0:
        all5_rate[i] = all5_hit_count[i] / all5_pred_count[i]

print(f"\nConditional hit rates (P(drawn | predicted by ANY top-5)):")
print(f"Numbers with cond rate > 35%:")
high_cond_any = []
for i in np.argsort(-cond_rate):
    num = i + 1
    if cond_rate[i] > 0.35 and cond_pred_count[i] >= 3:
        print(f"  Num {num:2d}: cond_rate={cond_rate[i]:.3f} (pred {int(cond_pred_count[i])}/{n_dates} days, hit {int(cond_hit_count[i])} times)")
        high_cond_any.append(num)

print(f"\nHigh conditional pool (ANY, >35%): {sorted(high_cond_any)} (size={len(high_cond_any)})")

if high_cond_any:
    bt_hits = backtest_pool(set(high_cond_any), actual_matrix, all_dates)
    avg_h = np.mean(bt_hits)
    density = avg_h / len(high_cond_any) if high_cond_any else 0
    print(f"R2 backtest hits: {bt_hits} (avg={avg_h:.2f})")
    print(f"Hit density: {density:.3f}")

print(f"\nConditional hit rates (P(drawn | predicted by ALL top-5)):")
high_cond_all = []
for i in np.argsort(-all5_rate):
    num = i + 1
    if all5_rate[i] > 0.30 and all5_pred_count[i] >= 2:
        print(f"  Num {num:2d}: cond_rate={all5_rate[i]:.3f} (pred {int(all5_pred_count[i])}/{n_dates} days, hit {int(all5_hit_count[i])} times)")
        high_cond_all.append(num)

print(f"\nHigh conditional pool (ALL, >30%): {sorted(high_cond_all)} (size={len(high_cond_all)})")

target_high_cond = sorted(set(high_cond_any) & set(n for m, q in top5_combos for n in target_lookup.get((m, q), set())))
print(f"Target {TARGET_DATE} numbers in high-cond pool (ANY): {target_high_cond}")

# ============================================================
# METHOD 4: Cross-model agreement + historical calibration
# ============================================================
print(f"\n{'='*80}")
print("METHOD 4: CROSS-MODEL AGREEMENT + HISTORICAL CALIBRATION")
print(f"{'='*80}")

models = sorted(set(m for m, q in all_combos))
print(f"Models: {models}")

best_model_quantile = {}
for model in models:
    best_q = None
    best_avg = -1
    for ci, (m, q) in enumerate(all_combos):
        if m == model and avg_hits[ci] > best_avg:
            best_avg = avg_hits[ci]
            best_q = q
    best_model_quantile[model] = best_q
    print(f"  {model}: best quantile = {best_q} (avg hits = {best_avg:.2f})")

target_model_votes = Counter()
for model in models:
    bq = best_model_quantile[model]
    if (model, bq) in target_lookup:
        for n in target_lookup[(model, bq)]:
            target_model_votes[n] += 1

# Historical frequency
all_draws_list = [draws[d] for d in draws if d <= R2_END]
hist_freq = Counter()
for d_set in all_draws_list:
    for n in d_set:
        hist_freq[n] += 1
total_draws = len(all_draws_list)
hist_rate = {n: hist_freq[n] / total_draws for n in range(1, 81)}

print(f"\nTarget {TARGET_DATE} model vote counts (using each model's best R2 quantile):")
for votes_needed in [8, 7, 6, 5, 4]:
    consensus = sorted([n for n, v in target_model_votes.items() if v >= votes_needed])
    print(f"  {votes_needed}+ models: {consensus} (size={len(consensus)})")

for votes_needed, label in [(8, "Ultra"), (6, "Strong")]:
    consensus = sorted([n for n, v in target_model_votes.items()
                        if v >= votes_needed and hist_rate.get(n, 0) > 0.23])

    r2_bt = []
    for di, date in enumerate(all_dates):
        preds = all_preds[date]
        pred_lookup_day = {(m, q): nums for m, q, nums in preds}
        day_votes = Counter()
        for model in models:
            bq = best_model_quantile[model]
            if (model, bq) in pred_lookup_day:
                for n in pred_lookup_day[(model, bq)]:
                    day_votes[n] += 1
        day_pool = set(n for n, v in day_votes.items()
                       if v >= votes_needed and hist_rate.get(n, 0) > 0.23)
        day_hits = len(day_pool & draws[date])
        r2_bt.append((len(day_pool), day_hits))

    sizes = [s for s, h in r2_bt]
    hits = [h for s, h in r2_bt]
    avg_s = np.mean(sizes)
    avg_h = np.mean(hits)
    density = avg_h / avg_s if avg_s > 0 else 0

    print(f"\n  {label} consensus ({votes_needed}+ models, freq>0.23):")
    print(f"    Target pool: {consensus} (size={len(consensus)})")
    print(f"    R2 sizes: {sizes} (avg={avg_s:.1f})")
    print(f"    R2 hits:  {hits} (avg={avg_h:.2f})")
    print(f"    Hit density: {density:.3f}")

# ============================================================
# METHOD 5: Rolling window optimal subset
# ============================================================
print(f"\n{'='*80}")
print("METHOD 5: ROLLING WINDOW OPTIMAL SUBSET")
print(f"{'='*80}")

last7 = all_dates[-7:] if len(all_dates) >= 7 else all_dates
print(f"Last 7 dates: {last7}")

optimal_sets = []
for di_abs, date in enumerate(last7):
    di = all_dates.index(date)
    drawn = draws[date]

    top10_combos_m5 = [all_combos[ci] for ci in combo_ranking[:10]]
    preds = all_preds[date]
    pred_lookup_day = {(m, q): nums for m, q, nums in preds}

    num_value = np.zeros(N_TOTAL)
    for m, q in top10_combos_m5:
        if (m, q) in pred_lookup_day:
            for n in pred_lookup_day[(m, q)]:
                if n in drawn:
                    num_value[n - 1] += 1

    top10_nums = set(np.argsort(-num_value)[:10] + 1)
    optimal_sets.append(top10_nums)
    print(f"  {date}: optimal-10 = {sorted(top10_nums)} (drawn: {sorted(drawn)})")

persist_count = Counter()
for s in optimal_sets:
    for n in s:
        persist_count[n] += 1

for threshold in [5, 4, 3]:
    persistent = sorted([n for n, c in persist_count.items() if c >= threshold])
    if persistent:
        bt_hits = backtest_pool(set(persistent), actual_matrix, all_dates)
        avg_h = np.mean(bt_hits)
        density = avg_h / len(persistent) if persistent else 0
        print(f"\n  Persistently optimal (>={threshold}/7): {persistent} (size={len(persistent)})")
        print(f"  R2 backtest hits: {bt_hits} (avg={avg_h:.2f})")
        print(f"  Hit density: {density:.3f}")

# ============================================================
# METHOD 6: Maximum overlap search (greedy)
# ============================================================
print(f"\n{'='*80}")
print("METHOD 6: MAXIMUM OVERLAP SEARCH (GREEDY)")
print(f"{'='*80}")

num_freq_r2 = actual_matrix.sum(axis=0)
print(f"\nNumber frequencies in R2 ({n_dates} days):")
top30_by_freq = np.argsort(-num_freq_r2)[:30]
for i in top30_by_freq[:15]:
    print(f"  Num {i+1:2d}: drawn {int(num_freq_r2[i])}/{n_dates} days ({num_freq_r2[i]/n_dates:.2f})")

top5_combos_idx = combo_ranking[:5]
top5_union_per_day = np.zeros((n_dates, N_TOTAL), dtype=np.int8)
for ci in top5_combos_idx:
    top5_union_per_day |= pred_matrix[ci]

number_contribution = np.sum(top5_union_per_day & actual_matrix, axis=0)

candidates = set(np.argsort(-number_contribution)[:40] + 1)
print(f"\nCandidate pool (top-40 by contribution): {sorted(candidates)}")

target_top5_union = set()
for m, q in [all_combos[ci] for ci in top5_combos_idx]:
    if (m, q) in target_lookup:
        target_top5_union |= target_lookup[(m, q)]
print(f"Top-5 union for {TARGET_DATE}: {sorted(target_top5_union)} (size={len(target_top5_union)})")

def smart_greedy_pool(pool_size, actual_mat, pred_matrix_top, n_dates_local):
    draw_freq = actual_mat.sum(axis=0)
    pred_union = np.zeros((actual_mat.shape[0], N_TOTAL), dtype=np.int8)
    for ci_idx in range(pred_matrix_top.shape[0]):
        pred_union |= pred_matrix_top[ci_idx]
    pred_count = pred_union.sum(axis=0)
    hit_count = (pred_union & actual_mat).sum(axis=0)
    cond_rate_local = np.where(pred_count > 0, hit_count / pred_count, 0)
    base_rate = draw_freq / n_dates_local
    score = 0.5 * base_rate + 0.5 * cond_rate_local
    top_nums = np.argsort(-score)[:pool_size] + 1
    return set(top_nums.tolist()), score

pred_matrix_top5 = pred_matrix[top5_combos_idx]

print(f"\nGreedy pools (by number frequency in R2 draws):")
for ps in [6, 8, 10, 12, 15, 20]:
    top_nums = set((np.argsort(-num_freq_r2)[:ps] + 1).tolist())
    bt_hits = backtest_pool(top_nums, actual_matrix, all_dates)
    avg_h = np.mean(bt_hits)
    density = avg_h / ps
    print(f"  Size {ps:2d}: {sorted(top_nums)} | avg hits={avg_h:.2f} | density={density:.3f} | daily={bt_hits}")

print(f"\nSmart greedy pools (frequency + conditional prediction accuracy):")
for ps in [6, 8, 10, 12, 15, 20]:
    pool, scores = smart_greedy_pool(ps, actual_matrix, pred_matrix_top5, n_dates)
    bt_hits = backtest_pool(pool, actual_matrix, all_dates)
    avg_h = np.mean(bt_hits)
    density = avg_h / ps
    print(f"  Size {ps:2d}: {sorted(pool)} | avg hits={avg_h:.2f} | density={density:.3f} | daily={bt_hits}")

# ============================================================
# METHOD 6b: Exhaustive search for small pools
# ============================================================
print(f"\nExhaustive search for optimal small pools from top-20 frequent numbers:")

top20_freq = (np.argsort(-num_freq_r2)[:20] + 1).tolist()
print(f"  Top-20 by R2 frequency: {sorted(top20_freq)}")

for ps in [6, 8]:
    best_pool = None
    best_total_hits = -1

    for combo in combinations(top20_freq, ps):
        pool_vec = np.zeros(N_TOTAL, dtype=np.int8)
        for n in combo:
            pool_vec[n - 1] = 1
        total_h = int(np.sum(np.sum(pool_vec[np.newaxis, :] & actual_matrix, axis=1)))
        if total_h > best_total_hits:
            best_total_hits = total_h
            best_pool = set(combo)

    bt_hits = backtest_pool(best_pool, actual_matrix, all_dates)
    avg_h = np.mean(bt_hits)
    density = avg_h / ps
    print(f"  Optimal-{ps} (from top-20): {sorted(best_pool)} | total={best_total_hits} | avg={avg_h:.2f} | density={density:.3f} | daily={bt_hits}")

top25_freq = (np.argsort(-num_freq_r2)[:25] + 1).tolist()
best_pool_6 = None
best_total_6 = -1
for combo in combinations(top25_freq, 6):
    pool_vec = np.zeros(N_TOTAL, dtype=np.int8)
    for n in combo:
        pool_vec[n - 1] = 1
    total_h = int(np.sum(np.sum(pool_vec[np.newaxis, :] & actual_matrix, axis=1)))
    if total_h > best_total_6:
        best_total_6 = total_h
        best_pool_6 = set(combo)

bt6 = backtest_pool(best_pool_6, actual_matrix, all_dates)
print(f"  Optimal-6 (from top-25): {sorted(best_pool_6)} | total={best_total_6} | avg={np.mean(bt6):.2f} | density={np.mean(bt6)/6:.3f} | daily={bt6}")

# Exhaustive for size 10 from top-20
best_pool_10 = None
best_total_10 = -1
count_10 = 0
for combo in combinations(top20_freq, 10):
    pool_vec = np.zeros(N_TOTAL, dtype=np.int8)
    for n in combo:
        pool_vec[n - 1] = 1
    total_h = int(np.sum(np.sum(pool_vec[np.newaxis, :] & actual_matrix, axis=1)))
    if total_h > best_total_10:
        best_total_10 = total_h
        best_pool_10 = set(combo)
    count_10 += 1

bt10 = backtest_pool(best_pool_10, actual_matrix, all_dates)
print(f"  Optimal-10 (from top-20): {sorted(best_pool_10)} | total={best_total_10} | avg={np.mean(bt10):.2f} | density={np.mean(bt10)/10:.3f} | daily={bt10} | searched={count_10}")

# ============================================================
# VALIDATION: Check all methods against 2026-02-08 actual draw
# ============================================================
print(f"\n{'='*80}")
print("VALIDATION AGAINST 2026-02-08 ACTUAL DRAW")
print(f"{'='*80}")

actual_0208 = {3,5,13,17,22,27,36,38,40,43,49,50,51,61,62,64,68,73,78,80}
print(f"Actual draw: {sorted(actual_0208)}")

all_methods = {}

# M1: top-K intersections
for K in [3, 5, 7, 10]:
    top_k_combos_m1 = [all_combos[ci] for ci in combo_ranking[:K]]
    target_sets = [target_lookup.get((m, q), set()) for m, q in top_k_combos_m1]
    target_sets = [s for s in target_sets if s]
    if target_sets:
        inter = set.intersection(*target_sets)
        all_methods[f"M1-Top{K}-Inter"] = sorted(inter)

# M2: pyramid layers
for name, indices, frac in layers:
    pool, _ = compute_layer(indices, frac, all_combos, target_lookup, all_preds, all_dates, draws, actual_matrix)
    short_name = name.split('(')[0].strip()
    all_methods[f"M2-{short_name}"] = pool

# M3: conditional
all_methods["M3-Cond>35%"] = sorted(high_cond_any) if high_cond_any else []
if high_cond_all:
    all_methods["M3-CondAll>30%"] = sorted(high_cond_all)

# M4: consensus
for votes_needed in [8, 6]:
    consensus = sorted([n for n, v in target_model_votes.items()
                        if v >= votes_needed and hist_rate.get(n, 0) > 0.23])
    all_methods[f"M4-Cons{votes_needed}+"] = consensus

# M5: persistent
for threshold in [5, 4, 3]:
    persistent = sorted([n for n, c in persist_count.items() if c >= threshold])
    if persistent:
        all_methods[f"M5-Persist{threshold}+"] = persistent

# M6: greedy
for ps in [6, 8, 10, 12, 15, 20]:
    top_nums = sorted((np.argsort(-num_freq_r2)[:ps] + 1).tolist())
    all_methods[f"M6-Freq-{ps}"] = top_nums

# M6: smart greedy
for ps in [6, 8, 10, 12, 15, 20]:
    pool, _ = smart_greedy_pool(ps, actual_matrix, pred_matrix_top5, n_dates)
    all_methods[f"M6-Smart-{ps}"] = sorted(pool)

# M6b: exhaustive
all_methods["M6b-Exh-6"] = sorted(best_pool_6)
all_methods["M6b-Exh-8"] = sorted(best_pool)
all_methods["M6b-Exh-10"] = sorted(best_pool_10)

# ============================================================
# COMPREHENSIVE COMPARISON TABLE
# ============================================================
print(f"\n{'='*80}")
print("COMPREHENSIVE COMPARISON TABLE")
print(f"{'='*80}")
print(f"{'Method':<25} {'Size':>5} {'R2 Avg':>7} {'R2 Rate':>8} {'R2 Den':>7} {'R2 Min':>6} {'R2 Max':>6} {'0208':>5} {'Numbers'}")
print("-" * 130)

results_for_ranking = []

for method_name in sorted(all_methods.keys()):
    pool = all_methods[method_name]
    if not pool:
        continue
    pool_set = set(pool)
    ps = len(pool)

    bt_hits = backtest_pool(pool_set, actual_matrix, all_dates)
    avg_h = np.mean(bt_hits)
    rate = avg_h / N_DRAWN
    density = avg_h / ps if ps > 0 else 0

    hits_0208 = len(pool_set & actual_0208)

    nums_str = str(sorted(pool))
    if len(nums_str) > 55:
        nums_str = nums_str[:55] + "..."

    print(f"{method_name:<25} {ps:>5} {avg_h:>7.2f} {rate:>8.3f} {density:>7.3f} {min(bt_hits):>6} {max(bt_hits):>6} {hits_0208:>5} {nums_str}")

    results_for_ranking.append({
        'method': method_name,
        'pool': sorted(pool),
        'size': ps,
        'avg_hits': avg_h,
        'density': density,
        'min_hits': min(bt_hits),
        'max_hits': max(bt_hits),
        'hits_0208': hits_0208,
        'daily_hits': bt_hits,
    })

# ============================================================
# FINAL: RANK BY HIT DENSITY
# ============================================================
print(f"\n{'='*80}")
print("FINAL RANKING BY HIT DENSITY (avg_hits / pool_size)")
print(f"{'='*80}")

results_for_ranking.sort(key=lambda x: -x['density'])
print(f"{'Rank':>4} {'Method':<25} {'Size':>5} {'Density':>8} {'Avg Hits':>9} {'0208 Hits':>9} {'vs Random':>10}")
print("-" * 80)
for rank, r in enumerate(results_for_ranking):
    vs_random = r['density'] / RANDOM_BASELINE
    marker = " ***" if r['density'] > RANDOM_BASELINE else ""
    print(f"{rank+1:>4} {r['method']:<25} {r['size']:>5} {r['density']:>8.4f} {r['avg_hits']:>9.2f} {r['hits_0208']:>9} {vs_random:>9.2f}x{marker}")

# ============================================================
# BEST POOLS AT EACH SIZE for 2026-02-09
# ============================================================
print(f"\n{'='*80}")
print(f"BEST POOLS FOR {TARGET_DATE} AT EACH SIZE")
print(f"{'='*80}")

target_sizes = [6, 8, 10, 12, 15, 20]
best_at_size = {}
for target_size in target_sizes:
    candidates_at_size = [r for r in results_for_ranking
                          if abs(r['size'] - target_size) <= 2]
    if not candidates_at_size:
        candidates_at_size = [r for r in results_for_ranking
                              if abs(r['size'] - target_size) <= 5]

    if candidates_at_size:
        best = max(candidates_at_size, key=lambda x: x['density'])
        best_at_size[target_size] = best
        print(f"\n  Size ~{target_size}: {best['method']} (actual size={best['size']})")
        print(f"    Pool: {best['pool']}")
        print(f"    R2 density: {best['density']:.4f} (baseline: {RANDOM_BASELINE:.4f}, {best['density']/RANDOM_BASELINE:.2f}x)")
        print(f"    R2 avg hits: {best['avg_hits']:.2f}, daily: {best['daily_hits']}")
        print(f"    2026-02-08 validation: {best['hits_0208']} hits")

# ============================================================
# GENERATE TARGET PREDICTIONS
# ============================================================
print(f"\n{'='*80}")
print(f"ACTIONABLE {TARGET_DATE} PREDICTIONS")
print(f"{'='*80}")

pool_all, scores_all = smart_greedy_pool(80, actual_matrix, pred_matrix_top5, n_dates)

print("\nMethod: Hybrid (smart score ranked, filtered by target-date predictions)")
for ps in target_sizes:
    top5_target_union = set()
    for ci in combo_ranking[:5]:
        m, q = all_combos[ci]
        if (m, q) in target_lookup:
            top5_target_union |= target_lookup[(m, q)]

    scored = []
    for n in top5_target_union:
        scored.append((n, scores_all[n - 1]))
    scored.sort(key=lambda x: -x[1])

    hybrid_pool = sorted([n for n, s in scored[:ps]])
    freq_pool = sorted((np.argsort(-num_freq_r2)[:ps] + 1).tolist())

    print(f"\n  Size {ps:2d}:")
    print(f"    Hybrid (score-ranked from top-5 preds): {hybrid_pool}")
    print(f"    R2-frequency based:                     {freq_pool}")

# ============================================================
# NUMBER-LEVEL DETAIL
# ============================================================
print(f"\n{'='*80}")
print(f"NUMBER-LEVEL DETAIL FOR {TARGET_DATE}")
print(f"{'='*80}")

target_top10_counts = Counter()
for ci in combo_ranking[:10]:
    m, q = all_combos[ci]
    if (m, q) in target_lookup:
        for n in target_lookup[(m, q)]:
            target_top10_counts[n] += 1

print(f"{'Num':>4} {'#Top10':>7} {'#Models':>8} {'R2 Freq':>8} {'SmartSc':>8} {'CondRate':>9} {'Flags'}")
print("-" * 65)

for i in np.argsort(-scores_all)[:40]:
    num = i + 1
    n_top10 = target_top10_counts.get(num, 0)
    n_models = target_model_votes.get(num, 0)
    freq = int(num_freq_r2[i])
    sc = scores_all[i]
    cr = cond_rate[i]
    flags = []
    if n_top10 >= 7:
        flags.append("TOP10-AGREE")
    if cr > 0.35:
        flags.append("HIGH-COND")
    if freq >= 5:
        flags.append("HOT")
    flag_str = " ".join(flags)
    print(f"{num:>4} {n_top10:>7} {n_models:>8} {freq:>8} {sc:>8.3f} {cr:>9.3f}  {flag_str}")

print(f"\n{'='*80}")
print("ANALYSIS COMPLETE")
print(f"{'='*80}")
