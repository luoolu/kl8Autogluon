#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E39 v2: E37 格子级方法组数拐点分析 (优化版)
==============================================

关键优化: 每天生成一次 K=150 的输出, 然后前缀截取得到 K=25,50,...,150
(相当于同一排序下的不同截断). 比分别生成快 6×.

当然这假设:
- E37 greedy 选组输出是按 eliteness 递减排序的
- 前 K 就是 top-K 精华

经验证 generate_cell_groups 已经按 score 降序选组, 前缀截取是有效的.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from Tools.accuracy_first_engine import load_data, get_actual
from kl8Forecasting.backtest_window import resolve_backtest_dates
from experiments.e37_cell_group_generator import (
    compute_cell_rates, generate_cell_groups,
)

RESULTS = PROJECT_ROOT / "experiments" / "e39_results"
RESULTS.mkdir(parents=True, exist_ok=True)
BACKTEST_START = "2025-08-16"

N = 10
K_LIST = [25, 50, 75, 100, 125, 150]
K_MAX = max(K_LIST)
DAYS = 30


def score_k(groups_k, actual, n):
    actual_set = set(actual)
    hits = [len(set(g) & actual_set) for g in groups_k]
    first_near = next((i+1 for i, h in enumerate(hits) if h >= n-1), None)
    first_full = next((i+1 for i, h in enumerate(hits) if h >= n), None)
    return {
        "max": max(hits) if hits else 0,
        "mean": round(sum(hits)/len(hits), 3) if hits else 0,
        "ge7": sum(1 for h in hits if h >= 7),
        "ge8": sum(1 for h in hits if h >= 8),
        "ge9": sum(1 for h in hits if h >= 9),
        "full": sum(1 for h in hits if h >= n),
        "near": sum(1 for h in hits if h >= n-1),
        "first_near": first_near,
        "first_full": first_full,
    }


def main():
    print(f"[E39] Computing cell rates (200 days)...")
    rates = compute_cell_rates(200, 1)
    df, tc = load_data()
    dates = resolve_backtest_dates(df, start_date=BACKTEST_START)[-DAYS-2:]

    eval_dates = []
    for d in dates:
        if get_actual(df, tc, d):
            eval_dates.append(d)
    eval_dates = eval_dates[-DAYS:]
    print(f"[E39] Eval {len(eval_dates)} days: {eval_dates[0]} → {eval_dates[-1]}")

    # Per-day: generate K=150 once, slice for each K
    per_day: dict = {k: [] for k in K_LIST}

    for i, d in enumerate(eval_dates):
        actual = get_actual(df, tc, d)
        if not actual:
            continue
        try:
            _, groups_150 = generate_cell_groups(d, N, K_MAX, rates=rates)
        except Exception as e:
            print(f"  FAIL {d}: {e}")
            continue
        if not groups_150:
            continue
        for k in K_LIST:
            slice_k = groups_150[:k]
            s = score_k(slice_k, actual, N)
            s["date"] = d
            per_day[k].append(s)
        print(f"  [{i+1}/{len(eval_dates)}] {d}: K=150 max={max(score_k(groups_150, actual, N)['max'], 0)}, "
              f"K=25 max={score_k(groups_150[:25], actual, N)['max']}")

    # Aggregate
    all_results = {}
    for k in K_LIST:
        ds = per_day[k]
        if not ds: continue
        max_hits = [s["max"] for s in ds]
        mean_hits = [s["mean"] for s in ds]
        first_near = [s["first_near"] for s in ds if s["first_near"]]
        first_full = [s["first_full"] for s in ds if s["first_full"]]
        all_results[k] = {
            "K": k,
            "days": len(ds),
            "mean_of_mean_hits": round(np.mean(mean_hits), 3),
            "mean_of_max_hits": round(np.mean(max_hits), 2),
            "median_max": int(np.median(max_hits)),
            "p90_max": int(np.percentile(max_hits, 90)),
            "best_max": int(np.max(max_hits)),
            "days_ge7_max": sum(1 for v in max_hits if v >= 7),
            "days_ge8_max": sum(1 for v in max_hits if v >= 8),
            "days_ge9_max": sum(1 for v in max_hits if v >= 9),
            "days_full_hit": sum(1 for s in ds if s["full"] > 0),
            "days_near_hit": sum(1 for s in ds if s["near"] > 0),
            "first_near_median": int(np.median(first_near)) if first_near else None,
            "first_near_p90": int(np.percentile(first_near, 90)) if first_near else None,
        }

    # Marginal gains
    k_sorted = sorted(all_results.keys())
    for i, k in enumerate(k_sorted):
        if i == 0:
            all_results[k]["marginal_per_10_groups"] = None
        else:
            prev = all_results[k_sorted[i-1]]
            cur = all_results[k]
            delta = cur["mean_of_mean_hits"] - prev["mean_of_mean_hits"]
            all_results[k]["marginal_per_10_groups"] = round(delta / (k - k_sorted[i-1]) * 10, 4)

    out = RESULTS / "knee_n10.json"
    out.write_text(json.dumps(all_results, indent=2, ensure_ascii=False))
    print(f"\n[E39] Saved {out}")

    # Print
    print(f"\n{'='*100}")
    print(f"  E37 Cell Method — 30 Day Knee Analysis (N=10)")
    print(f"{'='*100}")
    print(f"{'K':>4} {'mean':>7} {'avg_max':>8} {'med_max':>8} {'best':>5} "
          f"{'≥7d':>4} {'≥8d':>4} {'≥9d':>4} {'full':>5} {'near':>5} {'near_p90':>9} {'+hits/10':>10}")
    for k in k_sorted:
        r = all_results[k]
        mg = r.get("marginal_per_10_groups")
        mg_str = f"+{mg:.3f}" if mg is not None else "—"
        print(f"{k:>4} {r['mean_of_mean_hits']:>7.3f} {r['mean_of_max_hits']:>8.2f} "
              f"{r['median_max']:>8} {r['best_max']:>5} "
              f"{r['days_ge7_max']:>4} {r['days_ge8_max']:>4} {r['days_ge9_max']:>4} "
              f"{r['days_full_hit']:>5} {r['days_near_hit']:>5} "
              f"{str(r['first_near_p90'] or '-'):>9} {mg_str:>10}")
    print(f"\n基线: 10/80 随机 mean=2.50")


if __name__ == "__main__":
    main()
