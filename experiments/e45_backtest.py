#!/usr/bin/env python3
"""E45 Phase 3: Jackpot-objective backtest.

Tracks per-group hit counts across 30 days and reports for K ∈ {25, 50, 75}:
    days_any_ge5   days with at least one group hitting >=5
    days_any_ge7   same, >=7
    days_any_ge8   >=8
    days_any_ge10  >=10 (perfect)
    total_ge7      sum over 30 days of count(hits>=7)
    total_ge8      same, >=8
    mean           traditional mean hit (cost metric)

Compares: E43 (baseline), E45/setcover, E45/partition, E45/hybrid.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from Tools.accuracy_first_engine import load_data, get_actual  # noqa: E402
from kl8Forecasting.backtest_window import resolve_backtest_dates  # noqa: E402

from experiments.e43_cell_pattern_generator import generate as gen_e43  # noqa: E402
from experiments.e45_jackpot_generator import generate as gen_e45  # noqa: E402

BACKTEST_START = "2025-08-16"
TEST_DAYS = 30
K_VALUES = (25, 50, 75)
THRESHOLDS = (5, 7, 8, 10)


def _hit_matrix(groups, actual_set: set[int]) -> list[int]:
    return [sum(1 for c in grp if c.number in actual_set) for grp in groups]


def run(strategy: str, n: int, n_groups: int = 75, **kwargs) -> dict:
    df, tc = load_data()
    dates = resolve_backtest_dates(df, start_date=BACKTEST_START)[-TEST_DAYS:]

    per_day = []
    for d in dates:
        actual = get_actual(df, tc, d)
        if not actual:
            continue
        aset = set(actual)
        try:
            if strategy == "e43":
                groups, _ = gen_e43(d, n=n, n_groups=n_groups, seed=2026)
            else:
                groups, _ = gen_e45(d, n=n, n_groups=n_groups, strategy=strategy,
                                    seed=2026, **kwargs)
        except RuntimeError:
            continue
        hits = _hit_matrix(groups, aset)
        per_day.append({"date": d, "hits": hits})

    out: dict = {"strategy": strategy, "n": n, "days": len(per_day)}
    for K in K_VALUES:
        k_hits_per_day = [hits[:K] for _, hits in [(d["date"], d["hits"]) for d in per_day]]
        # Note: top-K is by position (groups are already sorted by generator)
        mean_all = np.mean([h for day_hits in k_hits_per_day for h in day_hits])
        sub = {"mean": float(mean_all), "mean_max": float(np.mean([max(h) for h in k_hits_per_day]))}
        for T in THRESHOLDS:
            days_any = sum(1 for h in k_hits_per_day if any(x >= T for x in h))
            total = sum(sum(1 for x in h if x >= T) for h in k_hits_per_day)
            sub[f"days_any_ge{T}"] = days_any
            sub[f"total_ge{T}"] = total
        out[f"K={K}"] = sub
    out["per_day"] = per_day
    return out


def print_report(res: dict) -> None:
    print(f"\n=== {res['strategy'].upper()} N={res['n']} ({res['days']} days) ===")
    print(f"{'K':>4} {'mean':>6} {'maxmn':>6} "
          f"{'d≥5':>4} {'d≥7':>4} {'d≥8':>4} {'d≥10':>5} "
          f"{'tot≥5':>6} {'tot≥7':>6} {'tot≥8':>6} {'tot≥10':>7}")
    for K in K_VALUES:
        s = res[f"K={K}"]
        print(f"{K:>4} {s['mean']:>6.2f} {s['mean_max']:>6.2f} "
              f"{s['days_any_ge5']:>4} {s['days_any_ge7']:>4} "
              f"{s['days_any_ge8']:>4} {s['days_any_ge10']:>5} "
              f"{s['total_ge5']:>6} {s['total_ge7']:>6} "
              f"{s['total_ge8']:>6} {s['total_ge10']:>7}")


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=10)
    parser.add_argument("--strategies", nargs="+",
                        default=["e43", "setcover", "partition", "hybrid"])
    args = parser.parse_args()

    results = []
    for strat in args.strategies:
        res = run(strat, args.n, n_groups=75)
        print_report(res)
        results.append(res)

    out = PROJECT_ROOT / "experiments" / "e45_results" / f"backtest_n{args.n}.json"
    out.parent.mkdir(exist_ok=True)
    with open(out, "w") as f:
        json.dump(results, f, indent=2, default=int)
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
