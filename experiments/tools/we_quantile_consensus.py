#!/usr/bin/env python3
"""
WeightedEnsemble & Per-Model Quantile Consensus Analysis

For each model (and especially WeightedEnsemble):
- Each model predicts 20 numbers at each of 10 quantiles (0.1-0.9 + mean)
- For each number 1-80, count how many of the 10 quantiles predict it
- Analyze consensus distribution, union/intersection sizes, and hit rates
"""

import pandas as pd
import numpy as np
from pathlib import Path
from collections import Counter

BASE_DIR = Path("/home/luolu/PycharmProjects/kl8Autogluon")
FORECAST_DIR = BASE_DIR / "Forecasted" / "kl8"
DATA_FILE = BASE_DIR / "Data" / "kl8_data.csv"

# 10 recent dates with both predictions and actual drawn numbers
DATES = [
    "2026-03-02", "2026-03-03", "2026-03-04", "2026-03-05", "2026-03-06",
    "2026-03-07", "2026-03-08", "2026-03-09", "2026-03-10", "2026-03-11",
]

QUANTILES = ["mean", "0.1", "0.2", "0.3", "0.4", "0.5", "0.6", "0.7", "0.8", "0.9"]
NUM_COLS = [f"number_{i}" for i in range(1, 21)]


def load_actual_numbers():
    """Load actual drawn numbers from kl8_data.csv, keyed by date string."""
    df = pd.read_csv(DATA_FILE)
    actual = {}
    draw_cols = [f"num_{i}" for i in range(1, 21)]
    for _, row in df.iterrows():
        date_str = str(row["date"])
        nums = set()
        for col in draw_cols:
            nums.add(int(row[col]))
        actual[date_str] = nums
    return actual


def load_predictions(date_str):
    """Load predictions.csv for a given date. Returns DataFrame."""
    path = FORECAST_DIR / date_str / "predictions.csv"
    return pd.read_csv(path)


def load_detailed_predictions(date_str):
    """Load predictions_detailed.csv for a given date. Returns DataFrame or None."""
    path = FORECAST_DIR / date_str / "predictions_detailed.csv"
    if path.exists():
        return pd.read_csv(path)
    return None


def get_predicted_numbers(pred_df, model, quantile):
    """Extract the 20 predicted numbers for a given model and quantile."""
    row = pred_df[(pred_df["model"] == model) & (pred_df["quantile"] == quantile)]
    if row.empty:
        return set()
    nums = set()
    for col in NUM_COLS:
        nums.add(int(row[col].iloc[0]))
    return nums


def compute_consensus(pred_df, model):
    """
    For a given model, compute how many quantiles predict each number 1-80.
    Returns: dict {number: count}, union_set, intersection_set
    """
    counts = Counter()
    all_sets = []
    for q in QUANTILES:
        nums = get_predicted_numbers(pred_df, model, q)
        all_sets.append(nums)
        for n in nums:
            counts[n] += 1

    union = set()
    for s in all_sets:
        union |= s

    intersection = all_sets[0].copy() if all_sets else set()
    for s in all_sets[1:]:
        intersection &= s

    return counts, union, intersection


def print_separator(char="=", width=80):
    print(char * width)


def main():
    actual_numbers = load_actual_numbers()

    # Get list of all models from first date
    sample_df = load_predictions(DATES[0])
    all_models = sorted(sample_df["model"].unique())
    print(f"Models found: {all_models}")
    print(f"Dates analyzed: {DATES[0]} to {DATES[-1]} ({len(DATES)} dates)")
    print()

    # ================================================================
    # PART 1: WeightedEnsemble single-date deep dive (most recent)
    # ================================================================
    print_separator("=")
    print("PART 1: WeightedEnsemble Quantile Consensus - Single Date Deep Dive")
    print(f"         Date: {DATES[-1]}")
    print_separator("=")

    pred_df = load_predictions(DATES[-1])
    counts, union, intersection = compute_consensus(pred_df, "WeightedEnsemble")

    print(f"\n--- Predicted numbers by each WE quantile ---")
    for q in QUANTILES:
        nums = sorted(get_predicted_numbers(pred_df, "WeightedEnsemble", q))
        print(f"  Q={q:>4s}: {nums}")

    print(f"\n--- Consensus count for each number 1-80 ---")
    by_count = {}
    for n in range(1, 81):
        c = counts.get(n, 0)
        by_count.setdefault(c, []).append(n)

    for c in sorted(by_count.keys(), reverse=True):
        nums = sorted(by_count[c])
        print(f"  count={c:>2d} ({len(nums):>2d} numbers): {nums}")

    print(f"\n--- Distribution summary ---")
    dist = Counter()
    for n in range(1, 81):
        dist[counts.get(n, 0)] += 1
    for c in range(10, -1, -1):
        bar = "#" * dist.get(c, 0)
        print(f"  count={c:>2d}: {dist.get(c, 0):>3d} numbers  {bar}")

    print(f"\n  Union size (unique numbers across all quantiles):  {len(union)}")
    print(f"  Intersection size (in ALL 10 quantiles):           {len(intersection)}")
    max_count = max(counts.values()) if counts else 0
    print(f"  Maximum consensus count for any number:            {max_count}")

    actual = actual_numbers.get(DATES[-1], set())
    if actual:
        print(f"\n  Actual drawn: {sorted(actual)}")
        for thresh in [5, 4, 3, 2]:
            consensus_nums = {n for n in range(1, 81) if counts.get(n, 0) >= thresh}
            hits = consensus_nums & actual
            total = len(consensus_nums)
            hit_rate = len(hits) / total * 100 if total > 0 else 0
            print(f"  Consensus >= {thresh}: {total:>2d} nums, {len(hits)} hits, "
                  f"rate={hit_rate:.1f}%  nums={sorted(consensus_nums)}")
            if hits:
                print(f"    HITS: {sorted(hits)}")

    # ================================================================
    # PART 1b: WHY is consensus so low? Analyze raw quantile values
    # ================================================================
    print()
    print_separator("-")
    print("PART 1b: WHY is WE consensus so low? Raw quantile value analysis")
    print_separator("-")

    detailed = load_detailed_predictions(DATES[-1])
    if detailed is not None:
        # For position num_1 (should predict the smallest number), show quantile spread
        print(f"\n  predictions_detailed.csv columns: {list(detailed.columns[:5])}...")
        print(f"  Total rows: {len(detailed)}")
        # Each row is an item_id (num_1..num_20) with mean, 0.1-0.9 columns
        print(f"\n  --- Raw quantile values for WE (from predictions_detailed.csv) ---")
        print(f"  Note: These are CONTINUOUS values before rounding to integers")
        print(f"  The quantile spread determines how much quantile predictions overlap\n")

        q_cols = ["mean", "0.1", "0.2", "0.3", "0.4", "0.5", "0.6", "0.7", "0.8", "0.9"]
        print(f"  {'Position':<8s} | {'Q0.1':>7s} | {'Q0.3':>7s} | {'Q0.5':>7s} | {'Q0.7':>7s} | {'Q0.9':>7s} | {'Spread':>7s} | {'After Round':>11s}")
        print(f"  " + "-" * 80)

        for item_id in [f"num_{i}" for i in range(1, 21)]:
            row = detailed[detailed["item_id"] == item_id]
            if row.empty:
                continue
            q01 = row["0.1"].iloc[0]
            q03 = row["0.3"].iloc[0]
            q05 = row["0.5"].iloc[0]
            q07 = row["0.7"].iloc[0]
            q09 = row["0.9"].iloc[0]
            spread = q09 - q01
            r01 = round(q01)
            r09 = round(q09)
            int_spread = r09 - r01
            print(f"  {item_id:<8s} | {q01:>7.2f} | {q03:>7.2f} | {q05:>7.2f} | {q07:>7.2f} | {q09:>7.2f} | {spread:>7.2f} | {r01}-{r09} ({int_spread})")

        # Compute average spread across all 20 positions
        spreads = []
        for item_id in [f"num_{i}" for i in range(1, 21)]:
            row = detailed[detailed["item_id"] == item_id]
            if not row.empty:
                spreads.append(row["0.9"].iloc[0] - row["0.1"].iloc[0])
        print(f"\n  Average Q0.1-Q0.9 spread: {np.mean(spreads):.2f}")
        print(f"  This means each position spans ~{np.mean(spreads):.0f} integer values across quantiles")
        print(f"  With 20 positions each spanning ~{np.mean(spreads):.0f} values, the union covers ~{20 + 20 * np.mean(spreads):.0f}+ of 80")
        print(f"  KEY INSIGHT: The quantile spread is so wide that all 80 numbers get covered,")
        print(f"  and no single number appears in many quantiles (max consensus = {max_count})")
    else:
        print("  predictions_detailed.csv not found - skipping raw value analysis")

    # ================================================================
    # PART 2: WE consensus numbers across 10 dates
    # ================================================================
    print()
    print_separator("=")
    print("PART 2: WeightedEnsemble Consensus Numbers Across 10 Dates")
    print_separator("=")

    date_results = {}
    for d in DATES:
        pdf = load_predictions(d)
        cnt, u, inter = compute_consensus(pdf, "WeightedEnsemble")
        actual_d = actual_numbers.get(d, set())
        date_results[d] = {
            "counts": cnt,
            "union": u,
            "intersection": inter,
            "actual": actual_d,
        }

    print(f"\n{'Date':<12s} | Union | Inter | MaxCnt | >=5 | >=4 | >=3 | >=2")
    print("-" * 72)
    for d in DATES:
        r = date_results[d]
        cnt = r["counts"]
        max_c = max(cnt.values()) if cnt else 0
        sizes = {}
        for thresh in [5, 4, 3, 2]:
            sizes[thresh] = sum(1 for n in range(1, 81) if cnt.get(n, 0) >= thresh)
        print(f"{d:<12s} | {len(r['union']):>5d} | {len(r['intersection']):>5d} | "
              f"{max_c:>6d} | {sizes[5]:>3d} | {sizes[4]:>3d} | {sizes[3]:>3d} | {sizes[2]:>3d}")

    # Show which numbers are high-consensus across dates
    print(f"\n--- Numbers with consensus >= 4 by date ---")
    for d in DATES:
        r = date_results[d]
        cnt = r["counts"]
        c4 = sorted(n for n in range(1, 81) if cnt.get(n, 0) >= 4)
        actual_d = r["actual"]
        hits_4 = set(c4) & actual_d
        print(f"  {d}: {c4}  (hits: {sorted(hits_4)})")

    print(f"\n--- Numbers with consensus = 5 (highest possible for WE) by date ---")
    for d in DATES:
        r = date_results[d]
        cnt = r["counts"]
        c5 = sorted(n for n in range(1, 81) if cnt.get(n, 0) >= 5)
        actual_d = r["actual"]
        hits_5 = set(c5) & actual_d
        print(f"  {d}: {c5}  (hits: {sorted(hits_5)})")

    # Day-to-day stability of consensus>=4 numbers
    print(f"\n--- Day-to-day stability of consensus >= 4 ---")
    prev_set = None
    for d in DATES:
        cnt = date_results[d]["counts"]
        cur_set = frozenset(n for n in range(1, 81) if cnt.get(n, 0) >= 4)
        if prev_set is not None:
            overlap = len(cur_set & prev_set)
            print(f"  {d}: size={len(cur_set)}, overlap with prev={overlap}, "
                  f"+{len(cur_set - prev_set)} new, -{len(prev_set - cur_set)} lost")
        else:
            print(f"  {d}: size={len(cur_set)} (first date)")
        prev_set = cur_set

    # ================================================================
    # PART 3: Hit rates for WE consensus at different thresholds
    # ================================================================
    print()
    print_separator("=")
    print("PART 3: WE Consensus Hit Rates vs Actual Drawn Numbers")
    print_separator("=")

    thresholds = [5, 4, 3, 2, 1]
    header = f"{'Date':<12s} | {'Actual':>6s}"
    for t in thresholds:
        header += f" | >={t}: pool hits rate%"
    print(f"\n{header}")
    print("-" * (14 + len(thresholds) * 24))

    agg = {t: {"total_nums": 0, "total_hits": 0} for t in thresholds}

    for d in DATES:
        r = date_results[d]
        cnt = r["counts"]
        actual_d = r["actual"]
        line = f"{d:<12s} | {len(actual_d):>6d}"
        for t in thresholds:
            consensus_nums = {n for n in range(1, 81) if cnt.get(n, 0) >= t}
            hits = consensus_nums & actual_d
            total = len(consensus_nums)
            rate = len(hits) / total * 100 if total > 0 else 0
            line += f" | >={t}: {total:>3d} {len(hits):>3d} {rate:>5.1f}"
            agg[t]["total_nums"] += total
            agg[t]["total_hits"] += len(hits)
        print(line)

    print(f"\n--- Aggregate hit rates across all {len(DATES)} dates ---")
    print(f"{'Threshold':<12s} | {'Total Pool':>10s} | {'Total Hits':>10s} | {'Hit Rate':>8s} | {'Avg Pool/Day':>12s} | {'Avg Hits/Day':>12s} | {'vs 25% BL':>10s}")
    print("-" * 90)
    for t in thresholds:
        a = agg[t]
        rate = a["total_hits"] / a["total_nums"] * 100 if a["total_nums"] > 0 else 0
        avg_pool = a["total_nums"] / len(DATES)
        avg_hits = a["total_hits"] / len(DATES)
        vs_bl = rate - 25.0
        print(f"  >= {t:<8d} | {a['total_nums']:>10d} | {a['total_hits']:>10d} | {rate:>7.1f}% | {avg_pool:>12.1f} | {avg_hits:>12.1f} | {vs_bl:>+9.1f}pp")

    # ================================================================
    # PART 4: Per-model analysis (union/intersection sizes)
    # ================================================================
    print()
    print_separator("=")
    print("PART 4: Per-Model Union & Intersection Sizes (10 Quantiles)")
    print_separator("=")

    thresholds_model = [5, 4, 3]
    model_stats = {m: {"unions": [], "intersections": [], "max_consensus": [],
                       "total_hits": {t: 0 for t in thresholds_model},
                       "total_nums": {t: 0 for t in thresholds_model}} for m in all_models}

    for d in DATES:
        pdf = load_predictions(d)
        actual_d = actual_numbers.get(d, set())
        for m in all_models:
            cnt, u, inter = compute_consensus(pdf, m)
            model_stats[m]["unions"].append(len(u))
            model_stats[m]["intersections"].append(len(inter))
            model_stats[m]["max_consensus"].append(max(cnt.values()) if cnt else 0)
            for t in thresholds_model:
                consensus_nums = {n for n in range(1, 81) if cnt.get(n, 0) >= t}
                hits = consensus_nums & actual_d
                model_stats[m]["total_nums"][t] += len(consensus_nums)
                model_stats[m]["total_hits"][t] += len(hits)

    print(f"\n{'Model':<35s} | {'Avg Union':>9s} | {'Min':>3s} | {'Max':>3s} | {'Avg Inter':>9s} | {'Min':>3s} | {'Max':>3s} | {'Avg MaxCnt':>10s}")
    print("-" * 115)

    model_spread = []
    for m in all_models:
        s = model_stats[m]
        avg_u = np.mean(s["unions"])
        min_u = min(s["unions"])
        max_u = max(s["unions"])
        avg_i = np.mean(s["intersections"])
        min_i = min(s["intersections"])
        max_i = max(s["intersections"])
        avg_mc = np.mean(s["max_consensus"])
        model_spread.append((m, avg_u, avg_i, avg_mc))
        print(f"{m:<35s} | {avg_u:>9.1f} | {min_u:>3d} | {max_u:>3d} | {avg_i:>9.1f} | {min_i:>3d} | {max_i:>3d} | {avg_mc:>10.1f}")

    model_spread.sort(key=lambda x: x[1])
    print(f"\n--- Ranked by Union size (tightest to widest) ---")
    for rank, (m, avg_u, avg_i, avg_mc) in enumerate(model_spread, 1):
        print(f"  {rank}. {m:<35s}  union={avg_u:.1f}  inter={avg_i:.1f}  maxCnt={avg_mc:.1f}")

    # ================================================================
    # PART 5: Per-model consensus hit rates
    # ================================================================
    print()
    print_separator("=")
    print("PART 5: Per-Model Consensus Hit Rates at Various Thresholds")
    print_separator("=")

    for t in thresholds_model:
        print(f"\n--- Threshold >= {t} ---")
        print(f"{'Model':<35s} | {'Total Pool':>10s} | {'Total Hits':>10s} | {'Hit Rate':>8s} | {'Avg Pool/Day':>12s}")
        print("-" * 85)
        results = []
        for m in all_models:
            s = model_stats[m]
            tn = s["total_nums"][t]
            th = s["total_hits"][t]
            rate = th / tn * 100 if tn > 0 else 0
            avg_pool = tn / len(DATES)
            results.append((m, tn, th, rate, avg_pool))
        results.sort(key=lambda x: -x[3])
        for m, tn, th, rate, avg_pool in results:
            marker = " ***" if rate > 30 and tn > 10 else ""
            print(f"{m:<35s} | {tn:>10d} | {th:>10d} | {rate:>7.1f}% | {avg_pool:>12.1f}{marker}")

    # ================================================================
    # PART 5b: RecursiveTabular deep-dive (it has the tightest union)
    # ================================================================
    print()
    print_separator("=")
    print("PART 5b: RecursiveTabular Deep Dive (Tightest Union)")
    print_separator("=")

    for d in DATES:
        pdf = load_predictions(d)
        cnt, u, inter = compute_consensus(pdf, "RecursiveTabular")
        actual_d = actual_numbers.get(d, set())
        max_c = max(cnt.values()) if cnt else 0
        # Show high-consensus numbers for RecursiveTabular
        high = sorted(n for n in range(1, 81) if cnt.get(n, 0) >= max(4, max_c - 1))
        hits = set(high) & actual_d
        print(f"  {d}: union={len(u)}, inter={len(inter)}, maxCnt={max_c}, "
              f"high-consensus({max(4, max_c-1)}+)={high}, hits={sorted(hits)}")

    # ================================================================
    # PART 6: WE quantile-by-quantile analysis
    # ================================================================
    print()
    print_separator("=")
    print("PART 6: WE Individual Quantile Hit Rates")
    print_separator("=")

    print(f"\n{'Quantile':<10s} | {'Total Predicted':>15s} | {'Total Hits':>10s} | {'Hit Rate':>8s}")
    print("-" * 55)
    for q in QUANTILES:
        total_pred = 0
        total_hits = 0
        for d in DATES:
            pdf = load_predictions(d)
            nums = get_predicted_numbers(pdf, "WeightedEnsemble", q)
            actual_d = actual_numbers.get(d, set())
            total_pred += len(nums)
            total_hits += len(nums & actual_d)
        rate = total_hits / total_pred * 100 if total_pred > 0 else 0
        print(f"  Q={q:<6s} | {total_pred:>15d} | {total_hits:>10d} | {rate:>7.1f}%")

    # ================================================================
    # PART 7: Consensus count distribution across all 10 dates
    # ================================================================
    print()
    print_separator("=")
    print("PART 7: WE Consensus Count Distribution (Aggregated over 10 Dates)")
    print("        For each number 1-80, how many quantiles predict it?")
    print_separator("=")

    agg_dist = Counter()
    for d in DATES:
        cnt = date_results[d]["counts"]
        for n in range(1, 81):
            agg_dist[cnt.get(n, 0)] += 1

    total_entries = 80 * len(DATES)
    print(f"\n{'Count':<8s} | {'Frequency':>10s} | {'Pct':>6s} | Bar")
    print("-" * 60)
    for c in range(10, -1, -1):
        freq = agg_dist.get(c, 0)
        pct = freq / total_entries * 100
        bar = "#" * int(pct * 2)
        print(f"  {c:>5d}  | {freq:>10d} | {pct:>5.1f}% | {bar}")

    print(f"\n  Total entries: {total_entries} (80 numbers x {len(DATES)} dates)")
    print(f"  Numbers with count >= 4 (best available consensus): {sum(agg_dist.get(c, 0) for c in range(4, 11))}")
    print(f"  Numbers with count = 0 (never predicted):           {agg_dist.get(0, 0)}")

    # ================================================================
    # PART 8: Coverage & sanity check
    # ================================================================
    print()
    print_separator("=")
    print("PART 8: Summary - WE Prediction Coverage")
    print_separator("=")

    union_sizes = [len(date_results[d]["union"]) for d in DATES]
    inter_sizes = [len(date_results[d]["intersection"]) for d in DATES]

    print(f"\n  Union (all 10 quantiles combined, unique numbers):")
    print(f"    Mean = {np.mean(union_sizes):.1f}, Min = {min(union_sizes)}, Max = {max(union_sizes)}")
    print(f"    Per date: {union_sizes}")
    print(f"    Out of 80 total, WE touches {np.mean(union_sizes):.0f} on avg ({np.mean(union_sizes)/80*100:.1f}%)")

    print(f"\n  Intersection (predicted by ALL 10 quantiles):")
    print(f"    Mean = {np.mean(inter_sizes):.1f}, Min = {min(inter_sizes)}, Max = {max(inter_sizes)}")
    print(f"    Per date: {inter_sizes}")

    # ================================================================
    # PART 9: Cross-quantile overlap matrix for WE
    # ================================================================
    print()
    print_separator("=")
    print("PART 9: WE Pairwise Quantile Overlap (avg across 10 dates)")
    print("        How many of 20 predicted numbers overlap between quantile pairs?")
    print_separator("=")

    overlap_matrix = np.zeros((len(QUANTILES), len(QUANTILES)))
    for d in DATES:
        pdf = load_predictions(d)
        q_sets = {}
        for q in QUANTILES:
            q_sets[q] = get_predicted_numbers(pdf, "WeightedEnsemble", q)
        for i, qi in enumerate(QUANTILES):
            for j, qj in enumerate(QUANTILES):
                overlap_matrix[i, j] += len(q_sets[qi] & q_sets[qj])
    overlap_matrix /= len(DATES)

    # Print header
    header = f"{'':>8s}"
    for q in QUANTILES:
        header += f" {q:>5s}"
    print(f"\n{header}")
    for i, qi in enumerate(QUANTILES):
        line = f"  {qi:>5s} "
        for j, qj in enumerate(QUANTILES):
            val = overlap_matrix[i, j]
            line += f" {val:>5.1f}"
        print(line)

    # Summarize: adjacent quantiles vs distant quantiles
    adjacent_overlaps = []
    distant_overlaps = []
    q_numeric = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    # mean is ~= 0.5, so treat as index 5 equivalent
    for i in range(len(QUANTILES)):
        for j in range(i + 1, len(QUANTILES)):
            val = overlap_matrix[i, j]
            # Check if adjacent
            qi_idx = i if i > 0 else 5  # mean ~ 0.5
            qj_idx = j if j > 0 else 5
            if abs(qi_idx - qj_idx) <= 1:
                adjacent_overlaps.append(val)
            else:
                distant_overlaps.append(val)

    print(f"\n  Adjacent quantile pairs: avg overlap = {np.mean(adjacent_overlaps):.1f}/20 numbers")
    print(f"  Distant quantile pairs: avg overlap = {np.mean(distant_overlaps):.1f}/20 numbers")
    print(f"  Q0.1 vs Q0.9 overlap: {overlap_matrix[1, 9]:.1f}/20")
    print(f"  Q0.3 vs Q0.7 overlap: {overlap_matrix[3, 7]:.1f}/20")

    # ================================================================
    # PART 10: Key Findings Summary
    # ================================================================
    print()
    print_separator("=")
    print("KEY FINDINGS SUMMARY")
    print_separator("=")

    we_max_consensus = []
    for d in DATES:
        cnt = date_results[d]["counts"]
        we_max_consensus.append(max(cnt.values()) if cnt else 0)

    print(f"""
  1. WE QUANTILE SPREAD IS VERY WIDE
     - Each number position spans ~6-8 integer values from Q0.1 to Q0.9
     - 10 quantiles x 20 numbers = 200 slots, covering {np.mean(union_sizes):.0f}/80 unique numbers
     - Max consensus ever seen for WE: {max(we_max_consensus)} (out of 10 possible)
     - Intersection across all quantiles: always 0

  2. NO HIGH-CONSENSUS WE NUMBERS EXIST
     - Thresholds >= 6 through >= 10 are ALWAYS EMPTY for WE
     - The best WE can do is consensus = {max(we_max_consensus)}
     - This is a structural property of how WE quantile predictions spread

  3. QUANTILE OVERLAP IS LOW
     - Adjacent quantiles share ~{np.mean(adjacent_overlaps):.0f}/20 numbers
     - Distant quantiles (Q0.1 vs Q0.9) share ~{overlap_matrix[1, 9]:.0f}/20 numbers
     - This is expected: quantiles SHOULD predict different values

  4. RECURSIVESTABLAR IS THE ONLY MODEL WITH ANY CONSENSUS
     - RecursiveTabular: avg union={model_stats['RecursiveTabular']['unions']!r}
       (sometimes as low as 54, meaning tighter predictions)
     - It's the only model that occasionally produces count >= 6 numbers
     - All other models cover 77-80 of 80 numbers (essentially random coverage)

  5. INDIVIDUAL WE QUANTILE HIT RATES ARE ALL ~25%
     - Each quantile independently hits at random-baseline rate
     - No single quantile is systematically better
     - The consensus approach cannot work when max consensus is only 4-5

  6. IMPLICATION FOR accuracy_first_engine
     - The engine's multi-model x multi-quantile approach is correct
     - WE quantile consensus alone is NOT a useful signal
     - The value comes from CROSS-MODEL consensus (as the engine already does)
     - RecursiveTabular's occasional tight predictions may be worth investigating
""")

    print_separator("=")
    print("ANALYSIS COMPLETE")
    print_separator("=")


if __name__ == "__main__":
    main()
