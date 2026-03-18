#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
KL8 Day-over-Day Delta Backtest v1.0

Analyzes day-over-day changes in quantile predictions to discover momentum
and convergence signals for KL8 lottery number selection.

Signals:
  1. Cross-model consensus delta: change in how many models predict each number
  2. IQR convergence delta: change in WeightedEnsemble position-level IQR
  3. Multi-day momentum: 2-day and 3-day sustained trends
  4. Combined with existing engine tiers for intersection analysis

Usage:
  HF_HUB_OFFLINE=1 .venv/bin/python Tools/day_delta_backtest.py
"""

import os
import sys
import numpy as np
import pandas as pd
from pathlib import Path
from collections import Counter, defaultdict
from scipy import stats as sp_stats

os.environ.setdefault("HF_HUB_OFFLINE", "1")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from kl8Forecasting.backtest_window import (
    DEFAULT_BACKTEST_PERIODS,
    describe_backtest_window,
    resolve_backtest_dates,
)

DATA_FILE = PROJECT_ROOT / "Data" / "kl8_data.csv"
PRED_DIR = PROJECT_ROOT / "Forecasted" / "kl8"
BASELINE_HIT_RATE = 0.25
BEST_CONSENSUS_QUANTILES = ["0.8", "mean", "0.5"]

MODEL_QUALITY = {
    "DirectTabular": 1.3,
    "WeightedEnsemble": 1.25,
    "RecursiveTabular": 1.1,
    "Chronos2SmallFineTuned": 1.0,
    "Chronos2": 0.95,
    "ChronosWithRegressor": 0.9,
    "SeasonalNaive": 0.8,
    "TemporalFusionTransformer": 0.75,
    "DeepAR": 0.6,
}

# Engine tier rules (mirrored from accuracy_first_engine.py)
TIER_RULES = {
    "S": {"min_calibrated": 10, "min_confirmations": 2},
    "A": {"min_calibrated": 5, "min_confirmations": 2, "top_limit": 10},
}


# ============================================================
# Data loading
# ============================================================

def load_data():
    df = pd.read_csv(DATA_FILE)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    target_cols = [f"num_{i}" for i in range(1, 21)]
    return df, target_cols


def get_actual(df, target_cols, date_str):
    row = df[df["date"] == date_str]
    if len(row) == 0:
        return None
    return set(int(row.iloc[0][c]) for c in target_cols)


def get_model_weight(model_name):
    for key, weight in MODEL_QUALITY.items():
        if key in model_name:
            return weight
    return 1.0


def load_predictions_raw(date_str):
    """Load predictions.csv: {model: {quantile: {positions, set}}}"""
    pf = PRED_DIR / date_str / "predictions.csv"
    if not pf.exists():
        return None
    preds = pd.read_csv(pf)
    result = {}
    for _, row in preds.iterrows():
        model = row["model"]
        q = str(row["quantile"])
        positions = []
        for i in range(1, 21):
            v = row[f"number_{i}"]
            if pd.notna(v):
                positions.append(int(round(max(1, min(80, v)))))
            else:
                positions.append(None)
        nums = set(v for v in positions if v is not None and 1 <= v <= 80)
        if model not in result:
            result[model] = {}
        result[model][q] = {"positions": positions, "set": nums}
    return result


def load_predictions_detailed(date_str):
    """Load predictions_detailed.csv (WeightedEnsemble quantile predictions)."""
    pf = PRED_DIR / date_str / "predictions_detailed.csv"
    if not pf.exists():
        return None
    return pd.read_csv(pf)


# ============================================================
# Signal computation: per-number consensus counts
# ============================================================

def compute_consensus_counts(pred_raw):
    """
    For each quantile level, count how many models predict each number (1-80).
    Also compute weighted consensus.
    Returns: {quantile: {number: count}}, {quantile: {number: weighted_count}}
    """
    counts = {}
    weighted = {}
    quantiles = set()
    for m in pred_raw:
        quantiles.update(pred_raw[m].keys())

    for q in sorted(quantiles):
        num_counter = Counter()
        w_counter = defaultdict(float)
        for m in pred_raw:
            if q in pred_raw[m]:
                weight = get_model_weight(m)
                for n in pred_raw[m][q]["set"]:
                    num_counter[n] += 1
                    w_counter[n] += weight
        counts[q] = dict(num_counter)
        weighted[q] = dict(w_counter)

    return counts, weighted


def compute_iqr_per_position(pred_detailed):
    """
    From predictions_detailed.csv, compute IQR for each position (num_1..num_20).
    Returns: {position_idx: iqr_value} and {position_idx: median_number}
    """
    if pred_detailed is None:
        return {}, {}

    quantile_cols = ["0.1", "0.2", "0.3", "0.4", "0.5", "0.6", "0.7", "0.8", "0.9"]
    iqrs = {}
    medians = {}

    for _, row in pred_detailed.iterrows():
        item_id = row["item_id"]  # e.g. 'num_1'
        try:
            pos_idx = int(item_id.split("_")[1])
        except (IndexError, ValueError):
            continue

        vals = []
        for qc in quantile_cols:
            if qc in row and pd.notna(row[qc]):
                vals.append(float(row[qc]))

        if len(vals) >= 5:
            q25 = np.percentile(vals, 25)
            q75 = np.percentile(vals, 75)
            iqrs[pos_idx] = q75 - q25
            medians[pos_idx] = int(round(np.median(vals)))

    return iqrs, medians


# ============================================================
# Day-delta computation
# ============================================================

def compute_day_delta(pred_raw_today, pred_raw_yesterday,
                      detailed_today, detailed_yesterday):
    """
    Compute day-over-day delta signals for all 80 numbers.

    Returns dict: {number: {consensus_delta, weighted_delta, iqr_delta, composite}}
    """
    # 1. Consensus delta per number across best quantiles
    counts_today, weighted_today = compute_consensus_counts(pred_raw_today)
    counts_yesterday, weighted_yesterday = compute_consensus_counts(pred_raw_yesterday)

    consensus_delta = defaultdict(float)
    weighted_delta = defaultdict(float)

    for q in BEST_CONSENSUS_QUANTILES:
        ct = counts_today.get(q, {})
        cy = counts_yesterday.get(q, {})
        wt = weighted_today.get(q, {})
        wy = weighted_yesterday.get(q, {})
        for n in range(1, 81):
            consensus_delta[n] += ct.get(n, 0) - cy.get(n, 0)
            weighted_delta[n] += wt.get(n, 0.0) - wy.get(n, 0.0)

    # 2. IQR convergence/divergence
    iqr_today, med_today = compute_iqr_per_position(detailed_today)
    iqr_yesterday, med_yesterday = compute_iqr_per_position(detailed_yesterday)

    # Map IQR delta to number space via median predictions
    iqr_delta_by_num = {}
    for pos in iqr_today:
        if pos in iqr_yesterday and pos in med_today:
            delta_iqr = iqr_yesterday[pos] - iqr_today[pos]  # positive = converging
            target_num = med_today[pos]
            if 1 <= target_num <= 80:
                # If multiple positions map to same number, take max convergence
                if target_num not in iqr_delta_by_num or delta_iqr > iqr_delta_by_num[target_num]:
                    iqr_delta_by_num[target_num] = delta_iqr

    # 3. Composite score
    result = {}
    for n in range(1, 81):
        cd = consensus_delta[n]
        wd = weighted_delta[n]
        iqr_d = iqr_delta_by_num.get(n, 0.0)

        # Normalize components
        # Consensus delta: range roughly -9 to +9 (3 quantiles x 3 models max change)
        # Weighted delta: similar scale
        # IQR delta: range roughly -5 to +5

        composite = (
            0.35 * cd +        # raw consensus change
            0.35 * wd +        # weighted consensus change
            0.30 * iqr_d       # IQR convergence signal
        )

        result[n] = {
            "consensus_delta": cd,
            "weighted_delta": wd,
            "iqr_delta": iqr_d,
            "composite": composite,
        }

    return result


# ============================================================
# Multi-day momentum
# ============================================================

def compute_momentum(delta_history, window=2):
    """
    Given a list of delta dicts (oldest first), compute momentum signals.
    Numbers with sustained positive delta for `window` consecutive days.

    Returns: {number: momentum_score}
    """
    if len(delta_history) < window:
        return {}

    recent = delta_history[-window:]
    momentum = {}

    for n in range(1, 81):
        composites = [d[n]["composite"] for d in recent]
        # All positive = sustained momentum
        if all(c > 0 for c in composites):
            momentum[n] = sum(composites)
        elif all(c < 0 for c in composites):
            momentum[n] = sum(composites)  # negative momentum
        else:
            momentum[n] = 0.0

    return momentum


# ============================================================
# Engine tier simulation (simplified)
# ============================================================

def simulate_engine_tiers(pred_raw):
    """
    Simplified engine tier classification using cross-model consensus.
    Returns S-tier and A-tier number sets.
    """
    counts, weighted = compute_consensus_counts(pred_raw)

    # Calibration score approximation: count signals
    cal_scores = defaultdict(float)
    for q in counts:
        for n, c in counts[q].items():
            if c >= 7:
                cal_scores[n] += 9.0
            elif c >= 6:
                cal_scores[n] += 7.0
            elif c >= 5:
                cal_scores[n] += 3.0
            elif c >= 4:
                cal_scores[n] += 2.0

    s_tier = set()
    a_tier = set()

    for n in range(1, 81):
        if cal_scores[n] >= 10:
            s_tier.add(n)
        elif cal_scores[n] >= 5:
            a_tier.add(n)

    return s_tier, a_tier


# ============================================================
# P-value computation (exact hypergeometric convolution)
# ============================================================

def compute_exact_hit_p_value(records):
    """Exact upper-tail p-value via hypergeometric convolution."""
    active_records = [r for r in records if r.get("pool", 0) > 0]
    if not active_records:
        return 1.0

    total_hits = sum(r["hits"] for r in active_records)
    distribution = np.array([1.0])
    for r in active_records:
        pool_size = int(r["pool"])
        support = np.arange(0, pool_size + 1)
        pmf = sp_stats.hypergeom.pmf(support, 80, 20, pool_size)
        pmf = pmf / pmf.sum()
        distribution = np.convolve(distribution, pmf)

    return float(np.clip(distribution[int(total_hits):].sum(), 0.0, 1.0))


def summarize_strategy(records, eligible_days):
    """Compute summary stats for a backtest strategy."""
    if not records:
        return None
    active_days = len(records)
    pools = [r["pool"] for r in records]
    hits = [r["hits"] for r in records]
    total_pool = sum(pools)
    total_hits = sum(hits)
    precision = total_hits / total_pool if total_pool else 0.0
    lift = (precision - BASELINE_HIT_RATE) / BASELINE_HIT_RATE * 100 if total_pool else 0.0
    p_val = compute_exact_hit_p_value(records)

    return {
        "days": active_days,
        "eligible_days": eligible_days,
        "coverage": active_days / eligible_days if eligible_days else 0.0,
        "avg_pool": np.mean(pools),
        "avg_hits": np.mean(hits),
        "precision": precision,
        "total_hits": total_hits,
        "total_pool": total_pool,
        "lift": lift,
        "p_value": p_val,
    }


# ============================================================
# Main backtest
# ============================================================

def run_backtest(start_date=None, periods=DEFAULT_BACKTEST_PERIODS, verbose=False):
    print("=" * 80)
    print("KL8 Day-Delta Backtest v1.0")
    print("=" * 80)

    df, target_cols = load_data()

    # Resolve backtest dates
    test_dates = resolve_backtest_dates(
        df[["date"]], start_date=start_date, periods=periods
    )
    window_info = describe_backtest_window(
        df[["date"]], start_date=start_date, periods=periods
    )
    print(f"\nBacktest window: {window_info['start_date']} to {window_info['end_date']}"
          f" ({window_info['periods']} periods)")

    # Find all available prediction dates (sorted)
    all_pred_dates = sorted([
        d.name for d in PRED_DIR.iterdir()
        if d.is_dir() and len(d.name) == 10 and d.name[0] == "2"
    ])

    print(f"Available prediction dates: {len(all_pred_dates)}")
    print(f"Test dates in window: {len(test_dates)}")

    # Preload all predictions needed (test dates + their predecessors)
    needed_dates = set(test_dates)
    for d in test_dates:
        idx = all_pred_dates.index(d) if d in all_pred_dates else -1
        if idx > 0:
            needed_dates.add(all_pred_dates[idx - 1])
            if idx > 1:
                needed_dates.add(all_pred_dates[idx - 2])
            if idx > 2:
                needed_dates.add(all_pred_dates[idx - 3])

    # Strategies results
    strategies = {
        # Delta-only strategies
        "delta_top5": [],
        "delta_top8": [],
        "delta_top10": [],
        "delta_top15": [],
        "delta_top20": [],
        # Momentum strategies
        "mom2d_top5": [],
        "mom2d_top10": [],
        "mom3d_top5": [],
        "mom3d_top10": [],
        # Convergence-only
        "conv_top5": [],
        "conv_top10": [],
        # Engine tier strategies
        "engine_SA": [],
        # Combined: engine + delta
        "SA_pos_delta": [],   # S/A tier AND positive delta
        "SA_neg_delta": [],   # S/A tier AND negative delta
        "SA_or_delta": [],    # S/A tier OR top delta
        # Negative delta (contrarian)
        "neg_delta_top10": [],
    }

    eligible_days = 0
    delta_history = []  # list of (date, delta_dict) tuples

    for date_str in test_dates:
        actual = get_actual(df, target_cols, date_str)
        if actual is None:
            continue

        pred_raw = load_predictions_raw(date_str)
        if pred_raw is None:
            continue

        # Find previous date
        idx_in_all = all_pred_dates.index(date_str) if date_str in all_pred_dates else -1
        if idx_in_all < 1:
            continue

        prev_date = all_pred_dates[idx_in_all - 1]
        pred_raw_prev = load_predictions_raw(prev_date)
        if pred_raw_prev is None:
            continue

        eligible_days += 1

        # Load detailed predictions
        detailed_today = load_predictions_detailed(date_str)
        detailed_prev = load_predictions_detailed(prev_date)

        # Compute day delta
        delta = compute_day_delta(pred_raw, pred_raw_prev, detailed_today, detailed_prev)

        # Track delta history for momentum
        delta_history.append((date_str, delta))

        # Sort numbers by composite delta score (descending)
        sorted_by_delta = sorted(
            range(1, 81), key=lambda n: delta[n]["composite"], reverse=True
        )

        # Sort by IQR convergence only
        sorted_by_conv = sorted(
            range(1, 81), key=lambda n: delta[n]["iqr_delta"], reverse=True
        )

        # Sort by negative delta (contrarian: biggest drops)
        sorted_by_neg_delta = sorted(
            range(1, 81), key=lambda n: delta[n]["composite"]
        )

        # Engine tiers
        s_tier, a_tier = simulate_engine_tiers(pred_raw)
        sa_tier = s_tier | a_tier

        # Helper to record
        def record(nums_set, date=date_str):
            h = len(actual & nums_set)
            return {
                "date": date, "pool": len(nums_set), "hits": h,
                "prec": h / len(nums_set) if nums_set else 0,
            }

        # Delta-only strategies
        for k, key in [(5, "delta_top5"), (8, "delta_top8"),
                        (10, "delta_top10"), (15, "delta_top15"),
                        (20, "delta_top20")]:
            nums = set(sorted_by_delta[:k])
            strategies[key].append(record(nums))

        # Convergence-only
        for k, key in [(5, "conv_top5"), (10, "conv_top10")]:
            nums = set(sorted_by_conv[:k])
            strategies[key].append(record(nums))

        # Negative delta (contrarian)
        nums = set(sorted_by_neg_delta[:10])
        strategies["neg_delta_top10"].append(record(nums))

        # Engine S+A
        if sa_tier:
            strategies["engine_SA"].append(record(sa_tier))

        # Combined: S/A with positive delta
        positive_delta_nums = set(n for n in range(1, 81) if delta[n]["composite"] > 0)
        sa_pos = sa_tier & positive_delta_nums
        if sa_pos:
            strategies["SA_pos_delta"].append(record(sa_pos))

        # S/A with negative delta
        sa_neg = sa_tier - positive_delta_nums
        if sa_neg:
            strategies["SA_neg_delta"].append(record(sa_neg))

        # S/A union top-10 delta
        top10_delta = set(sorted_by_delta[:10])
        sa_or = sa_tier | top10_delta
        if sa_or:
            strategies["SA_or_delta"].append(record(sa_or))

        # Momentum strategies
        if len(delta_history) >= 2:
            mom2 = compute_momentum([d for _, d in delta_history], window=2)
            pos_mom2 = sorted(
                [n for n in range(1, 81) if mom2.get(n, 0) > 0],
                key=lambda n: mom2[n], reverse=True
            )
            if len(pos_mom2) >= 5:
                strategies["mom2d_top5"].append(record(set(pos_mom2[:5])))
            if len(pos_mom2) >= 10:
                strategies["mom2d_top10"].append(record(set(pos_mom2[:10])))

        if len(delta_history) >= 3:
            mom3 = compute_momentum([d for _, d in delta_history], window=3)
            pos_mom3 = sorted(
                [n for n in range(1, 81) if mom3.get(n, 0) > 0],
                key=lambda n: mom3[n], reverse=True
            )
            if len(pos_mom3) >= 5:
                strategies["mom3d_top5"].append(record(set(pos_mom3[:5])))
            if len(pos_mom3) >= 10:
                strategies["mom3d_top10"].append(record(set(pos_mom3[:10])))

        if verbose:
            top5 = sorted_by_delta[:5]
            top5_hits = len(actual & set(top5))
            sa_hits = len(actual & sa_tier) if sa_tier else 0
            print(f"  {date_str}: delta_top5={top5}->hits={top5_hits}  "
                  f"SA[{len(sa_tier)}]->{sa_hits}")

    # ============================================================
    # Print results
    # ============================================================
    print(f"\n{'=' * 80}")
    print(f"BACKTEST RESULTS  ({eligible_days} eligible days)")
    print(f"{'=' * 80}")

    print(f"\n{'Strategy':<18} {'Days':<6} {'Cover':<7} {'AvgPool':<8} "
          f"{'Prec':<8} {'Lift':<8} {'p-value':<10} {'Sig'}")
    print("-" * 78)

    ordered_keys = [
        # Delta-only
        ("--- Day-Delta Only ---", None),
        ("delta_top5", "Delta Top-5"),
        ("delta_top8", "Delta Top-8"),
        ("delta_top10", "Delta Top-10"),
        ("delta_top15", "Delta Top-15"),
        ("delta_top20", "Delta Top-20"),
        ("", None),
        # Convergence
        ("--- Convergence Only ---", None),
        ("conv_top5", "Conv Top-5"),
        ("conv_top10", "Conv Top-10"),
        ("", None),
        # Contrarian
        ("--- Contrarian ---", None),
        ("neg_delta_top10", "NegDelta Top10"),
        ("", None),
        # Momentum
        ("--- Multi-Day Momentum ---", None),
        ("mom2d_top5", "Mom-2d Top-5"),
        ("mom2d_top10", "Mom-2d Top-10"),
        ("mom3d_top5", "Mom-3d Top-5"),
        ("mom3d_top10", "Mom-3d Top-10"),
        ("", None),
        # Engine comparison
        ("--- Engine Comparison ---", None),
        ("engine_SA", "Engine S+A"),
        ("", None),
        # Combined
        ("--- Combined (Engine+Delta) ---", None),
        ("SA_pos_delta", "SA+PosDelta"),
        ("SA_neg_delta", "SA+NegDelta"),
        ("SA_or_delta", "SA|Top10Delta"),
    ]

    for key, label in ordered_keys:
        if key == "":
            continue
        if key.startswith("---"):
            print(f"\n  {key}")
            continue

        data = strategies.get(key, [])
        if not data:
            print(f"  {label or key:<18} {'--':>5} {'--':>6} {'--':>7} "
                  f"{'--':>7} {'--':>7} {'--':>9}")
            continue

        s = summarize_strategy(data, eligible_days)
        p = s["p_value"]
        sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""

        print(f"  {label or key:<18} {s['days']:<6} {s['coverage']:<7.1%} "
              f"{s['avg_pool']:<8.1f} {s['precision']:<8.1%} "
              f"{s['lift']:+7.1f}% {p:<10.4f} {sig}")

    # ============================================================
    # Detailed daily breakdown for best strategies
    # ============================================================
    print(f"\n{'=' * 80}")
    print("DAILY BREAKDOWN: Delta Top-10")
    print(f"{'=' * 80}")
    print(f"{'Date':<12} {'Pool':<6} {'Hits':<6} {'Prec':<8} {'vs 25%'}")
    print("-" * 45)

    for r in strategies["delta_top10"]:
        prec = r["prec"]
        vs = "+" if prec > BASELINE_HIT_RATE else "-" if prec < BASELINE_HIT_RATE else "="
        print(f"  {r['date']:<12} {r['pool']:<6} {r['hits']:<6} "
              f"{prec:<8.1%} {vs}")

    # Summary statistics
    print(f"\n{'=' * 80}")
    print("SIGNAL DISTRIBUTION ANALYSIS")
    print(f"{'=' * 80}")

    # Analyze how delta signals distribute
    if delta_history:
        all_composites = []
        for _, delta in delta_history:
            for n in range(1, 81):
                all_composites.append(delta[n]["composite"])

        composites_arr = np.array(all_composites)
        print(f"\n  Composite delta score distribution:")
        print(f"    Mean:   {composites_arr.mean():.3f}")
        print(f"    Std:    {composites_arr.std():.3f}")
        print(f"    Min:    {composites_arr.min():.3f}")
        print(f"    Max:    {composites_arr.max():.3f}")
        print(f"    >0:     {(composites_arr > 0).sum()} / {len(composites_arr)} "
              f"({(composites_arr > 0).mean():.1%})")

    # Analyze momentum frequency
    if strategies["mom2d_top5"]:
        print(f"\n  2-day momentum signal frequency:")
        print(f"    Active days: {len(strategies['mom2d_top5'])} / {eligible_days} "
              f"({len(strategies['mom2d_top5'])/eligible_days:.1%})")
    if strategies["mom3d_top5"]:
        print(f"  3-day momentum signal frequency:")
        print(f"    Active days: {len(strategies['mom3d_top5'])} / {eligible_days} "
              f"({len(strategies['mom3d_top5'])/eligible_days:.1%})")

    # Key findings
    print(f"\n{'=' * 80}")
    print("KEY FINDINGS")
    print(f"{'=' * 80}")

    # Find best strategy
    best_key = None
    best_lift = -999
    for key in strategies:
        data = strategies[key]
        if not data:
            continue
        s = summarize_strategy(data, eligible_days)
        if s and s["lift"] > best_lift and s["days"] >= 10:
            best_lift = s["lift"]
            best_key = key

    if best_key:
        s = summarize_strategy(strategies[best_key], eligible_days)
        print(f"\n  Best delta strategy: {best_key}")
        print(f"    Precision: {s['precision']:.1%} (lift: {s['lift']:+.1f}% vs 25%)")
        print(f"    p-value: {s['p_value']:.4f}")
        print(f"    Active days: {s['days']}/{eligible_days}")

    # Compare SA+PosDelta vs SA+NegDelta
    sa_pos = strategies["SA_pos_delta"]
    sa_neg = strategies["SA_neg_delta"]
    if sa_pos and sa_neg:
        sp = summarize_strategy(sa_pos, eligible_days)
        sn = summarize_strategy(sa_neg, eligible_days)
        print(f"\n  Engine S/A + Positive Delta: {sp['precision']:.1%} "
              f"(p={sp['p_value']:.4f})")
        print(f"  Engine S/A + Negative Delta: {sn['precision']:.1%} "
              f"(p={sn['p_value']:.4f})")
        if sp["precision"] > sn["precision"]:
            print(f"  -> Positive delta IMPROVES engine precision by "
                  f"{(sp['precision'] - sn['precision'])*100:.1f}pp")
        else:
            print(f"  -> Negative delta has HIGHER precision (contrarian signal)")

    print()
    return strategies


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="KL8 Day-Delta Backtest")
    parser.add_argument("--start", default=None, help="Start date (YYYY-MM-DD)")
    parser.add_argument("--periods", type=int, default=DEFAULT_BACKTEST_PERIODS,
                        help="Number of periods")
    parser.add_argument("--verbose", "-v", action="store_true")
    args = parser.parse_args()

    run_backtest(start_date=args.start, periods=args.periods, verbose=args.verbose)
