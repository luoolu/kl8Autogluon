#!/usr/bin/env python3
"""E43 Phase 4: 30-day held-out backtest vs E37 baseline.

Re-runs both generators on the last 30 days that have complete WE+draw data
and compares mean_hit, avg_max, and count of days with >=7/>=8 hits.

E37 baseline figures come from memory/project_e36_elite_audit.md:
    N=10 E37 cells (50): mean=2.86, avg_max=5.3, >=7=5, >=8=1
    N=9  E37 cells (50): mean=2.59, avg_max=4.77, >=7=0, >=8=0
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from Tools.accuracy_first_engine import load_data, get_actual  # noqa: E402
from kl8Forecasting.backtest_window import resolve_backtest_dates  # noqa: E402

from experiments.e43_cell_pattern_generator import generate  # noqa: E402


BACKTEST_START = "2025-08-16"
TEST_DAYS = 30


def run(n: int, n_groups: int = 75) -> dict:
    df, tc = load_data()
    all_dates = resolve_backtest_dates(df, start_date=BACKTEST_START)
    test_dates = all_dates[-TEST_DAYS:]

    per_day = []
    for d in test_dates:
        actual = get_actual(df, tc, d)
        if not actual:
            continue
        actual_set = set(actual)
        try:
            groups, _ = generate(d, n=n, n_groups=n_groups, seed=2026)
        except RuntimeError:
            continue
        hits = [sum(1 for c in grp if c.number in actual_set) for grp in groups]
        per_day.append({
            "date": d,
            "mean": float(np.mean(hits)),
            "max": int(max(hits)) if hits else 0,
        })

    mean_series = [d["mean"] for d in per_day]
    max_series = [d["max"] for d in per_day]
    return {
        "n": n,
        "days": len(per_day),
        "mean": float(np.mean(mean_series)) if mean_series else 0.0,
        "avg_max": float(np.mean(max_series)) if max_series else 0.0,
        "ge7": sum(1 for x in max_series if x >= 7),
        "ge8": sum(1 for x in max_series if x >= 8),
        "ge9": sum(1 for x in max_series if x >= 9),
        "per_day": per_day,
    }


def main() -> None:
    for n in (10, 9):
        res = run(n, n_groups=75)
        print(f"\n=== E43 N={n} ({res['days']} days) ===")
        print(f"  mean        = {res['mean']:.3f}")
        print(f"  avg_max     = {res['avg_max']:.2f}")
        print(f"  days>=7     = {res['ge7']}")
        print(f"  days>=8     = {res['ge8']}")
        print(f"  days>=9     = {res['ge9']}")
        import json
        out = PROJECT_ROOT / "experiments" / "e43_results" / f"backtest_n{n}.json"
        with open(out, "w") as f:
            json.dump(res, f, indent=2, default=int)
        print(f"  saved {out}")


if __name__ == "__main__":
    main()
