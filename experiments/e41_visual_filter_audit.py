#!/usr/bin/env python3
"""E41: Visual-Impossibility Filter Audit.

Scans candidate filters against 220 days of real KL8 draws to distinguish
statistically meaningful exclusion rules from lift-neutral pool trimmers.

Triple criterion for adoption:
    p_win_survive >= 0.995   (safe: keeps >=99.5% of real winners)
    lift          >= 1.05    (discriminative: cuts >=5% more randoms than winners)
    pool_red      >= 0.02    (actually trims the pool by >=2%)
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from itertools import combinations
from math import log
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_CSV = PROJECT_ROOT / "Data" / "kl8_data.csv"
OUT_DIR = PROJECT_ROOT / "experiments" / "e41_results"
OUT_DIR.mkdir(exist_ok=True)

RNG = np.random.default_rng(20260415)
N_WINNER_SAMPLES = 200   # per day: subsets sampled from the 20 real winners
N_RANDOM_SAMPLES = 2000  # per day: subsets sampled from full 1..80 pool
LOOKBACK_DAYS = 220
ALL_NUMS = np.arange(1, 81)


# ---------------------------------------------------------------------------
# Filter definitions. Each returns True if the subset SURVIVES (passes) the
# filter; False means "filter would discard this subset". We want p_win high
# and p_rand low → lift high.
# ---------------------------------------------------------------------------

FilterFn = Callable[[np.ndarray], bool]


def _decade_entropy(xs: np.ndarray) -> float:
    decs = xs // 10
    _, counts = np.unique(decs, return_counts=True)
    p = counts / counts.sum()
    return float(-(p * np.log2(p)).sum())


def _max_gap(xs: np.ndarray) -> int:
    s = np.sort(xs)
    return int(np.diff(s).max()) if len(s) > 1 else 0


def _consec_pairs(xs: np.ndarray) -> int:
    s = np.sort(xs)
    return int(np.sum(np.diff(s) == 1))


def _triple_consec(xs: np.ndarray) -> bool:
    s = np.sort(xs)
    d = np.diff(s)
    for i in range(len(d) - 1):
        if d[i] == 1 and d[i + 1] == 1:
            return True
    return False


def _mod5_max(xs: np.ndarray) -> int:
    _, counts = np.unique(xs % 5, return_counts=True)
    return int(counts.max())


def _quartile_cov(xs: np.ndarray) -> int:
    q = np.minimum(3, (xs - 1) // 20)
    return int(len(np.unique(q)))


FILTERS: dict[str, FilterFn] = {
    # --- visual anomaly targets (candidates) -------------------------------
    "X_max_ge70":          lambda x: x.max() >= 70,
    "X_max_ge65":          lambda x: x.max() >= 65,
    "X_min_le10":          lambda x: x.min() <= 10,
    "X_min_le15":          lambda x: x.min() <= 15,
    "X_no_triple_consec":  lambda x: not _triple_consec(x),
    "X_consec_pairs_le3":  lambda x: _consec_pairs(x) <= 3,
    "X_consec_pairs_le2":  lambda x: _consec_pairs(x) <= 2,
    "X_max_gap_le20":      lambda x: _max_gap(x) <= 20,
    "X_max_gap_le18":      lambda x: _max_gap(x) <= 18,
    "X_max_gap_le15":      lambda x: _max_gap(x) <= 15,
    "X_dec_entropy_ge1_8": lambda x: _decade_entropy(x) >= 1.8,
    "X_dec_entropy_ge2_0": lambda x: _decade_entropy(x) >= 2.0,
    "X_quartile_cov_ge3":  lambda x: _quartile_cov(x) >= 3,
    "X_quartile_cov_ge4":  lambda x: _quartile_cov(x) == 4,
    "X_sum_120_520":       lambda x: 120 <= x.sum() <= 520,
    "X_sum_180_460":       lambda x: 180 <= x.sum() <= 460,
    "X_sum_220_420":       lambda x: 220 <= x.sum() <= 420,
    "X_mod5_cap4":         lambda x: _mod5_max(x) <= 4,
    "X_mod5_cap3":         lambda x: _mod5_max(x) <= 3,
    "X_not_all_low50":     lambda x: x.max() > 50,           # baseline (E36 Tier B)
    "X_not_all_high30":    lambda x: x.min() <= 30,          # baseline (E36 Tier B)
    "X_span_ge40":         lambda x: (x.max() - x.min()) >= 40,
    "X_span_ge50":         lambda x: (x.max() - x.min()) >= 50,
    "X_span_ge60":         lambda x: (x.max() - x.min()) >= 60,
    "X_odd_3_to_7":        lambda x: 3 <= int((x % 2).sum()) <= 7,   # E35 killer re-test
    "X_odd_2_to_8":        lambda x: 2 <= int((x % 2).sum()) <= 8,
}


# ---------------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------------


def load_draws(lookback: int) -> np.ndarray:
    df = pd.read_csv(DATA_CSV, usecols=["date"] + [f"num_{i}" for i in range(1, 21)])
    df = df.sort_values("date").tail(lookback)
    return df[[f"num_{i}" for i in range(1, 21)]].to_numpy(dtype=np.int16)


def audit(n_per_group: int) -> pd.DataFrame:
    draws = load_draws(LOOKBACK_DAYS)
    n_days = len(draws)

    # Pre-allocate subset buffers
    winner_subsets = np.empty((n_days * N_WINNER_SAMPLES, n_per_group), dtype=np.int16)
    random_subsets = np.empty((n_days * N_RANDOM_SAMPLES, n_per_group), dtype=np.int16)

    for d, draw in enumerate(draws):
        # Winner subsets: sample N-combos of this day's 20 real winners
        for s in range(N_WINNER_SAMPLES):
            winner_subsets[d * N_WINNER_SAMPLES + s] = RNG.choice(draw, n_per_group, replace=False)

    # Random subsets (day-invariant but kept paired for shape)
    for s in range(n_days * N_RANDOM_SAMPLES):
        random_subsets[s] = RNG.choice(ALL_NUMS, n_per_group, replace=False)

    rows = []
    for name, fn in FILTERS.items():
        p_win = float(np.mean([fn(r) for r in winner_subsets]))
        p_rand = float(np.mean([fn(r) for r in random_subsets]))
        cut_win = 1.0 - p_win
        cut_rand = 1.0 - p_rand
        lift = (cut_rand / cut_win) if cut_win > 1e-9 else float("inf")
        safe = p_win >= 0.995
        discrim = lift >= 1.05
        trims = cut_rand >= 0.02
        verdict = "ADOPT" if (safe and discrim and trims) else (
            "BORDERLINE" if (safe and trims) else (
                "LIFT_NEUTRAL" if (safe and not discrim) else "DANGEROUS"
            )
        )
        rows.append({
            "filter": name,
            "p_win_survive": round(p_win, 5),
            "p_rand_survive": round(p_rand, 5),
            "lift": round(lift, 3),
            "pool_reduction": round(cut_rand, 4),
            "safe": safe, "discriminative": discrim, "trims_pool": trims,
            "verdict": verdict,
        })

    return pd.DataFrame(rows).sort_values(["verdict", "lift"], ascending=[True, False])


def main() -> None:
    for n in (10, 9):
        df = audit(n)
        out = OUT_DIR / f"audit_n{n}.csv"
        df.to_csv(out, index=False)
        print(f"\n=== N={n} (N_win={N_WINNER_SAMPLES}, N_rand={N_RANDOM_SAMPLES}, days={LOOKBACK_DAYS}) ===")
        print(df.to_string(index=False))
        print(f"Saved {out}")


if __name__ == "__main__":
    main()
