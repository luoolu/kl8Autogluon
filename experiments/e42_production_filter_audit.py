#!/usr/bin/env python3
"""E42: Audit every exact production filter threshold.

Tests each rule in ``Tools/we_group_generator.py`` (_distribution_ok,
_column_cluster_ok, _odd_count_ok, _has_consecutive) at its precise
threshold against 220 days of real KL8 draws.

Adoption criterion (same as E41):
    p_win_survive >= 0.995  AND  lift >= 1.05  AND  pool_reduction >= 0.02
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_CSV = PROJECT_ROOT / "Data" / "kl8_data.csv"
OUT_DIR = PROJECT_ROOT / "experiments" / "e42_results"
OUT_DIR.mkdir(exist_ok=True)

RNG = np.random.default_rng(20260415)
N_WINNER_SAMPLES = 500
N_RANDOM_SAMPLES = 3000
LOOKBACK_DAYS = 220
ALL_NUMS = np.arange(1, 81)


# ---------------------------------------------------------------------------
# Helpers (clones of production logic)
# ---------------------------------------------------------------------------


def _max_in_window(nums_sorted: np.ndarray, window: int) -> int:
    """Max count of numbers in any `window`-wide slice (matches production)."""
    n = len(nums_sorted)
    mx = 0
    for i in range(n):
        cnt = 1
        for j in range(i + 1, n):
            if nums_sorted[j] - nums_sorted[i] < window:
                cnt += 1
            else:
                break
        if cnt > mx:
            mx = cnt
    return mx


def _ac(nums: np.ndarray) -> int:
    n = len(nums)
    diffs = set()
    for i in range(n):
        for j in range(i + 1, n):
            diffs.add(int(nums[j] - nums[i]))
    return len(diffs) - (n - 1)


# ---------------------------------------------------------------------------
# Production rules, each as a `subset -> survives_filter` predicate
# ---------------------------------------------------------------------------

FilterFn = Callable[[np.ndarray], bool]


def _n10_rules() -> dict[str, FilterFn]:
    def _rule(name_thresh):
        return name_thresh
    # Each filter expects subset as numpy array (sorted on demand).
    return {
        "P01_span_ge42":          lambda x: (x.max() - x.min()) >= 42,
        "P02_high_ge1":           lambda x: int((x > 50).sum()) >= 1,
        "P03_very_low_le5":       lambda x: int((x <= 20).sum()) <= 5,
        "P04_small_le7":          lambda x: int((x <= 27).sum()) <= 7,
        "P05_min_le28":           lambda x: x.min() <= 28,
        "P06_max_ge53":           lambda x: x.max() >= 53,
        "P07_win5_le3":           lambda x: _max_in_window(np.sort(x), 5) <= 3,
        "P08_win10_le5":          lambda x: _max_in_window(np.sort(x), 10) <= 5,
        "P09_win20_le6":          lambda x: _max_in_window(np.sort(x), 20) <= 6,
        "P10_max_decade_le5":     lambda x: max(Counter((x - 1) // 10).values()) <= 5,
        "P11_nonzero_decades_ge4": lambda x: len(set((x - 1) // 10)) >= 4,
        "P12_same_tail_le4":      lambda x: max(Counter(x % 10).values()) <= 4,
        "P13_distinct_tails_ge5": lambda x: len(set(x % 10)) >= 5,
        "P14_path_zero_le1":      lambda x: sum(1 for c in Counter(x % 3).values() if False) + (3 - len(set(x % 3))) <= 1,
        "P15_max_gap_le37":       lambda x: (np.diff(np.sort(x)).max() if len(x) > 1 else 0) <= 37,
        "P16_ac_ge17":            lambda x: _ac(x) >= 17,
        "P17_odd_3_to_7":         lambda x: 3 <= int((x % 2).sum()) <= 7,
        "P18_no_4_consec":        lambda x: _max_consec_run(np.sort(x)) < 4,
    }


def _n9_rules() -> dict[str, FilterFn]:
    # N=9 variant uses looser thresholds from production
    return {
        "P01_span_ge38":          lambda x: (x.max() - x.min()) >= 38,
        "P02_high_ge1":           lambda x: int((x > 50).sum()) >= 1,
        "P03_very_low_le5":       lambda x: int((x <= 20).sum()) <= 5,
        "P04_small_le6":          lambda x: int((x <= 27).sum()) <= 6,
        "P05_min_le31":           lambda x: x.min() <= 31,
        "P06_max_ge50":           lambda x: x.max() >= 50,
        "P07_win5_le3":           lambda x: _max_in_window(np.sort(x), 5) <= 3,
        "P08_win10_le4":          lambda x: _max_in_window(np.sort(x), 10) <= 4,
        "P09_win20_le6":          lambda x: _max_in_window(np.sort(x), 20) <= 6,
        "P10_max_decade_le4":     lambda x: max(Counter((x - 1) // 10).values()) <= 4,
        "P11_nonzero_decades_ge4": lambda x: len(set((x - 1) // 10)) >= 4,
        "P12_same_tail_le4":      lambda x: max(Counter(x % 10).values()) <= 4,
        "P13_distinct_tails_ge4": lambda x: len(set(x % 10)) >= 4,
        "P14_path_zero_le1":      lambda x: (3 - len(set(x % 3))) <= 1,
        "P15_max_gap_le40":       lambda x: (np.diff(np.sort(x)).max() if len(x) > 1 else 0) <= 40,
        "P16_ac_ge14":            lambda x: _ac(x) >= 14,
        "P17_odd_3_to_7":         lambda x: 3 <= int((x % 2).sum()) <= 7,
        "P18_no_4_consec":        lambda x: _max_consec_run(np.sort(x)) < 4,
    }


def _max_consec_run(sorted_nums: np.ndarray) -> int:
    if len(sorted_nums) == 0:
        return 0
    run = best = 1
    for i in range(1, len(sorted_nums)):
        if sorted_nums[i] == sorted_nums[i - 1] + 1:
            run += 1
            best = max(best, run)
        else:
            run = 1
    return best


# Fix P14 (three bucket 0/1/2 mod 3 - empty bucket count)
# The original lambda was convoluted; use this simpler version:
def _path_zero_ok(x: np.ndarray, max_empty: int = 1) -> bool:
    mods = set(int(v % 3) for v in x)
    empty = 3 - len(mods)
    return empty <= max_empty


# ---------------------------------------------------------------------------
# Sampling + audit
# ---------------------------------------------------------------------------


def load_draws(lookback: int) -> np.ndarray:
    df = pd.read_csv(DATA_CSV, usecols=["date"] + [f"num_{i}" for i in range(1, 21)])
    df = df.sort_values("date").tail(lookback)
    return df[[f"num_{i}" for i in range(1, 21)]].to_numpy(dtype=np.int16)


def audit(n_per_group: int, rules: dict[str, FilterFn]) -> pd.DataFrame:
    # Override P14 with the clean version
    rules = dict(rules)
    rules["P14_path_zero_le1"] = _path_zero_ok

    draws = load_draws(LOOKBACK_DAYS)
    n_days = len(draws)

    winner_subsets = np.empty((n_days * N_WINNER_SAMPLES, n_per_group), dtype=np.int16)
    for d, draw in enumerate(draws):
        for s in range(N_WINNER_SAMPLES):
            winner_subsets[d * N_WINNER_SAMPLES + s] = RNG.choice(draw, n_per_group, replace=False)

    random_subsets = np.empty((n_days * N_RANDOM_SAMPLES, n_per_group), dtype=np.int16)
    for s in range(n_days * N_RANDOM_SAMPLES):
        random_subsets[s] = RNG.choice(ALL_NUMS, n_per_group, replace=False)

    rows = []
    for name, fn in rules.items():
        p_win = float(np.mean([fn(r) for r in winner_subsets]))
        p_rand = float(np.mean([fn(r) for r in random_subsets]))
        cut_w, cut_r = 1.0 - p_win, 1.0 - p_rand
        lift = cut_r / cut_w if cut_w > 1e-9 else float("inf")
        safe = p_win >= 0.995
        discrim = lift >= 1.05
        trims = cut_r >= 0.02
        if safe and discrim and trims:
            verdict = "ADOPT"
        elif safe and trims and lift >= 1.0:
            verdict = "KEEP_BORDERLINE"
        elif safe and cut_r < 0.02:
            verdict = "NO_OP"
        elif not safe and lift < 1.05:
            verdict = "REMOVE_HARMFUL"
        else:
            verdict = "REMOVE_UNSAFE"
        rows.append({
            "rule": name,
            "p_win": round(p_win, 5),
            "p_rand": round(p_rand, 5),
            "lift": round(lift, 3),
            "pool_red": round(cut_r, 4),
            "verdict": verdict,
        })
    return pd.DataFrame(rows).sort_values(["verdict", "lift"], ascending=[True, False])


def main() -> None:
    for n, rules in ((10, _n10_rules()), (9, _n9_rules())):
        df = audit(n, rules)
        out = OUT_DIR / f"audit_n{n}.csv"
        df.to_csv(out, index=False)
        print(f"\n=== N={n}  (N_win={N_WINNER_SAMPLES}, N_rand={N_RANDOM_SAMPLES}, days={LOOKBACK_DAYS}) ===")
        print(df.to_string(index=False))
        print(f"Saved {out}")


if __name__ == "__main__":
    main()
