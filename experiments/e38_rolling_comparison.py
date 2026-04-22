#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E38: 30 天滚动回测 — E36 vs E37 方法对比
==========================================

为最近 30 天, 每天生成:
- E36 N=10 full (75) + elite (top-5 by eliteness)
- E37 cells N=10 (50)
然后对比 vs 当天实际开奖.

优化: 审计/rates 全局一次, 每天只重算候选池 + greedy.
"""
from __future__ import annotations

import json
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from Tools.accuracy_first_engine import load_data, get_actual
from Tools.we_grid_picker import _load_we_matrix, QUANTILES
from Tools.we_group_generator import (
    compute_hit_rates, build_scored_pool, _compute_per_number_rates,
)
from kl8Forecasting.backtest_window import resolve_backtest_dates
from experiments.e35_filter_audit_and_setcover import (
    build_candidate_pool, _compute_hot_exclusions,
)
from experiments.e36_elite_filter_audit import (
    audit, select_tier_filters, ALL_FILTERS, eliteness_score,
)
from experiments.e37_cell_group_generator import (
    compute_cell_rates, load_cells_for_date, generate_cell_groups,
)

RESULTS = PROJECT_ROOT / "experiments" / "e38_results"
RESULTS.mkdir(parents=True, exist_ok=True)

BACKTEST_START = "2025-08-16"
N = 10
N_FULL = 75
N_ELITE = 5
N_CELLS = 50
DIVERSITY_MIN = 6


def run_e36_for_date(date_str, n, row_rates, col_rates, num_rates,
                     A_filters, AB_filters, ABC_filters,
                     ws_sample, target_full):
    """Fast single-day E36 generation. Returns (full_groups, elite_groups, pool_size)."""
    df, tc = load_data()
    pool = build_scored_pool(date_str, row_rates, col_rates, df, tc,
                              min_rate=0.26, freshness_days=1)
    if not pool or len(pool) < n:
        pool = build_scored_pool(date_str, row_rates, col_rates, df, tc,
                                  min_rate=0.0, freshness_days=1)
    if not pool or len(pool) < n:
        return None, None, 0
    hot = _compute_hot_exclusions(date_str)
    pool = [sn for sn in pool if sn.number not in hot]
    if len(pool) < n:
        return None, None, 0

    # Candidate pool with A+B+C, fallback to A+B
    tight = ABC_filters
    cands = build_candidate_pool(pool, n, tight, num_rates, row_rates, col_rates,
                                   max_candidates=15000)
    if len(cands) < 50:
        cands = build_candidate_pool(pool, n, AB_filters, num_rates, row_rates, col_rates,
                                       max_candidates=15000)
    if not cands:
        return None, None, len(pool)

    scored = []
    for key, prob, combo in cands:
        nums = sorted(sn.number for sn in combo)
        es = eliteness_score(nums, n, num_rates, ABC_filters, ws_sample)
        scored.append((es, nums, key))
    scored.sort(key=lambda x: -x[0])

    # Greedy top with diversity + anchor
    selected = []
    selected_keys = []
    number_counts = Counter()
    max_anchor = int(target_full * 0.67)

    for es, nums, key in scored:
        if len(selected) >= target_full:
            break
        if any(len(key.symmetric_difference(k)) < DIVERSITY_MIN for k in selected_keys):
            continue
        if any(number_counts[v] + 1 > max_anchor for v in nums):
            continue
        selected.append(nums)
        selected_keys.append(key)
        for v in nums:
            number_counts[v] += 1
    # Loosen if short
    if len(selected) < target_full:
        for es, nums, key in scored:
            if len(selected) >= target_full:
                break
            if key in selected_keys:
                continue
            if any(number_counts[v] + 1 > max_anchor for v in nums):
                continue
            if any(len(key.symmetric_difference(k)) < 3 for k in selected_keys):
                continue
            selected.append(nums)
            selected_keys.append(key)
            for v in nums:
                number_counts[v] += 1

    full = selected
    elite = selected[:N_ELITE]
    return full, elite, len(pool)


def score_groups(groups, actual, n):
    if not groups:
        return {"hits": [], "max": 0, "mean": 0, "ge7": 0, "ge8": 0, "ge9": 0,
                "full_hit": 0, "near_hit": 0, "first_near_rank": None, "first_full_rank": None}
    actual_set = set(actual)
    hits = [len(set(g) & actual_set) for g in groups]
    first_near = next((i+1 for i, h in enumerate(hits) if h >= n-1), None)
    first_full = next((i+1 for i, h in enumerate(hits) if h >= n), None)
    return {
        "hits": hits,
        "max": max(hits),
        "mean": round(sum(hits)/len(hits), 2),
        "ge7": sum(1 for h in hits if h >= 7),
        "ge8": sum(1 for h in hits if h >= 8),
        "ge9": sum(1 for h in hits if h >= 9),
        "full_hit": sum(1 for h in hits if h >= n),
        "near_hit": sum(1 for h in hits if h >= n-1),
        "first_near_rank": first_near,
        "first_full_rank": first_full,
    }


def main():
    days = 30
    print(f"[E38] Loading data + pre-computing rates/audit/cells...")
    df, tc = load_data()
    row_rates, col_rates = compute_hit_rates(df, tc, n_days=60)
    num_rates = _compute_per_number_rates(df, tc, n_days=60, freshness_days=1)
    cell_rates = compute_cell_rates(200, 1)

    audit_df = audit(N)
    A_filters = select_tier_filters(audit_df, ALL_FILTERS, "A", N, 0.95)
    AB_filters = select_tier_filters(audit_df, ALL_FILTERS, "B", N, 0.92)
    ABC_filters = select_tier_filters(audit_df, ALL_FILTERS, "C", N, 0.85)
    print(f"[E38] Filters: A={len(A_filters)}, A+B={len(AB_filters)}, A+B+C={len(ABC_filters)}")

    # Pre-sample winners for eliteness
    actuals_all = []
    dates_all = resolve_backtest_dates(df, start_date=BACKTEST_START)[-200:]
    for d in dates_all:
        a = get_actual(df, tc, d)
        if a: actuals_all.append(sorted(a))
    rng = random.Random(2026)
    ws_sample = []
    for a in actuals_all:
        for _ in range(5):
            ws_sample.append(rng.sample(a, N))

    # Eval days (last 30 with actual draws)
    eval_dates = []
    for d in resolve_backtest_dates(df, start_date=BACKTEST_START)[-days-2:]:
        a = get_actual(df, tc, d)
        if a:
            eval_dates.append(d)
    eval_dates = eval_dates[-days:]
    print(f"[E38] Evaluating {len(eval_dates)} days: {eval_dates[0]} → {eval_dates[-1]}")

    records = []
    for i, d in enumerate(eval_dates):
        actual = get_actual(df, tc, d)
        if not actual: continue

        # E36
        try:
            e36_full, e36_elite, pool = run_e36_for_date(
                d, N, row_rates, col_rates, num_rates,
                A_filters, AB_filters, ABC_filters, ws_sample, N_FULL
            )
        except Exception as e:
            print(f"  [E36 FAIL] {d}: {e}")
            e36_full, e36_elite, pool = None, None, 0

        # E37
        try:
            _, e37_nums = generate_cell_groups(d, N, N_CELLS, rates=cell_rates)
        except Exception as e:
            print(f"  [E37 FAIL] {d}: {e}")
            e37_nums = None

        s_e36_full = score_groups(e36_full, actual, N) if e36_full else None
        s_e36_elite = score_groups(e36_elite, actual, N) if e36_elite else None
        s_e37 = score_groups(e37_nums, actual, N) if e37_nums else None

        rec = {"date": d, "pool": pool}
        if s_e36_full: rec["e36_full"] = {k: v for k, v in s_e36_full.items() if k != "hits"}
        if s_e36_elite: rec["e36_elite"] = {k: v for k, v in s_e36_elite.items() if k != "hits"}
        if s_e37: rec["e37"] = {k: v for k, v in s_e37.items() if k != "hits"}
        records.append(rec)
        print(f"  [{i+1}/{len(eval_dates)}] {d}: E36-full max={s_e36_full['max'] if s_e36_full else '-'}/mean={s_e36_full['mean'] if s_e36_full else '-'}, "
              f"E36-elite max={s_e36_elite['max'] if s_e36_elite else '-'}, "
              f"E37 max={s_e37['max'] if s_e37 else '-'}/mean={s_e37['mean'] if s_e37 else '-'}")

    # Aggregate
    def agg(key):
        vals = [r.get(key) for r in records if r.get(key)]
        if not vals: return None
        return {
            "n_days": len(vals),
            "mean_of_mean_hits": round(np.mean([v["mean"] for v in vals]), 3),
            "mean_of_max_hits": round(np.mean([v["max"] for v in vals]), 2),
            "median_max": int(np.median([v["max"] for v in vals])),
            "p90_max": int(np.percentile([v["max"] for v in vals], 90)),
            "days_max_ge_7": sum(1 for v in vals if v["max"] >= 7),
            "days_max_ge_8": sum(1 for v in vals if v["max"] >= 8),
            "days_max_ge_9": sum(1 for v in vals if v["max"] >= 9),
            "days_full_hit": sum(1 for v in vals if v["full_hit"] > 0),
            "days_near_hit": sum(1 for v in vals if v["near_hit"] > 0),
            "near_hit_ranks": [v["first_near_rank"] for v in vals if v["first_near_rank"]],
        }

    summary = {
        "eval_days": len(records),
        "date_range": [records[0]["date"], records[-1]["date"]] if records else None,
        "e36_full": agg("e36_full"),
        "e36_elite": agg("e36_elite"),
        "e37": agg("e37"),
        "records": records,
    }
    out = RESULTS / "rolling30_n10.json"
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\n[E38] Saved {out}")

    # Print summary table
    print(f"\n{'='*78}\n  30 DAY ROLLING COMPARISON (N=10)\n{'='*78}")
    print(f"{'Method':<18} {'days':>5} {'mean_hits':>10} {'max_hits':>10} {'med_max':>8} {'≥7':>4} {'≥8':>4} {'≥9':>4} {'full':>5} {'near':>5}")
    for label, key in [("E36 full (75)", "e36_full"), ("E36 elite (5)", "e36_elite"), ("E37 cells (50)", "e37")]:
        a = summary[key]
        if not a: continue
        print(f"{label:<18} {a['n_days']:>5} {a['mean_of_mean_hits']:>10} {a['mean_of_max_hits']:>10} {a['median_max']:>8} "
              f"{a['days_max_ge_7']:>4} {a['days_max_ge_8']:>4} {a['days_max_ge_9']:>4} {a['days_full_hit']:>5} {a['days_near_hit']:>5}")
    print(f"\nRandom baseline (10/80): mean_hits = 2.50")


if __name__ == "__main__":
    main()
