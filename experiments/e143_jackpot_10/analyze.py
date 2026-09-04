#!/usr/bin/env python3
"""E143 — "10 numbers most likely to hit the jackpot in the next 30 draws".

The honest answer to that question has two independent parts, and this script
computes both from ``Data/kl8_data.csv`` rather than asserting them.

Part 1 — P(jackpot) is IDENTICAL for every 10-number set
--------------------------------------------------------
For a 20-of-80 draw, P(a given 10-set ⊆ the drawn 20) = C(70,10)/C(80,20),
which depends on nothing but the *size* of the set. Hot, cold, overdue, AI-ranked
or picked blindfolded — every 10-number combination has exactly the same
probability. E100–E142 (now 30 independent confirmations, E142 added today)
found no per-number signal, so there is no selection rule that raises this.
The script verifies the identity numerically on real historical draws.

Part 2 — what a pick CAN legitimately optimise: payout dilution
---------------------------------------------------------------
The jackpot is shared among all winners of that draw. E139 found KL8 winner
counts are **8.1× overdispersed** relative to Poisson — the draws are uniform,
but the *betting* is not: players crowd onto certain patterns. Avoiding a crowded
pattern does not change P(win); it raises the expected payout *conditional on*
winning, because fewer people share the pot.

E139 found exactly one crowding feature that survived four-season stability
(consecutive runs); birthday numbers (≤31) and the digit-4 / lucky-6-8 folk
beliefs did not. This script re-tests that on current data with a permutation
test **plus** a per-quarter sign-stability check — E138's rule: a permutation
p-value alone cannot establish a signal, it must also be stable across segments.

Nothing here makes KL8 profitable: the measured return rate is ~57.5% (E139).
"""

from __future__ import annotations

import json
import sys
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[1]
DATA = PROJECT_ROOT / "Data" / "kl8_data.csv"

N_NUMBERS, DRAW_SIZE, PICK = 80, 20, 10
HORIZON = 30
N_PERM = 20000
SEED = 20260903

# extra_1 = sales, extra_2 = pool, then (winners, prize-per-winner) pairs:
# extra_3/4 = 选十 中10 (the jackpot), extra_5/6 = 选十 中9, ...
COL_JACKPOT_WINNERS = "extra_3"
COL_MATCH9_WINNERS = "extra_5"


def _num(series: pd.Series) -> np.ndarray:
    return pd.to_numeric(
        series.astype(str).str.replace(",", "", regex=False), errors="coerce"
    ).to_numpy(dtype=float)


def max_consecutive_run(numbers) -> int:
    """Longest run of consecutive integers in a drawn set (E139's crowding proxy)."""
    s = sorted(int(n) for n in numbers)
    best = run = 1
    for a, b in zip(s, s[1:]):
        run = run + 1 if b == a + 1 else 1
        best = max(best, run)
    return best


def permutation_corr(x: np.ndarray, y: np.ndarray, *, n_perm: int, seed: int):
    """Pearson r with a time-shuffle permutation p — winner counts are heavily
    overdispersed, so the parametric p-value would be anti-conservative."""
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if x.size < 30 or x.std() == 0 or y.std() == 0:
        return float("nan"), float("nan"), int(x.size)
    r = float(np.corrcoef(x, y)[0, 1])
    rng = np.random.default_rng(seed)
    null = np.empty(n_perm)
    for i in range(n_perm):
        null[i] = np.corrcoef(rng.permutation(x), y)[0, 1]
    p = float((np.abs(null) >= abs(r)).mean())
    return r, p, int(x.size)


def build_uncrowded_pick(rng: np.random.Generator, n_try: int = 200000) -> list[int]:
    """Pick 10 numbers that avoid every crowding pattern E139 could measure.

    Constraints (all are *payout-dilution* heuristics, NOT probability boosts):
      * no two consecutive numbers  — the one stability-surviving crowding feature
      * ≤2 numbers per decade       — defeats "column" picks on the bet slip
      * 4–6 numbers ≤ 31            — neither a birthday set nor a deliberate
                                      anti-birthday set (E139 showed ≤31 crowding
                                      was a seasonal artifact; stay neutral)
      * ≤3 sharing any final digit  — defeats digit-pattern picks
      * spread balanced around the midpoint (sum near the 10-number expectation)
    Among all candidates satisfying these, the one with the most even spacing wins;
    every candidate has exactly the same probability of hitting.
    """
    target_sum = PICK * (N_NUMBERS + 1) / 2  # 405
    best, best_key = None, None
    for _ in range(n_try):
        cand = np.sort(
            rng.choice(np.arange(1, N_NUMBERS + 1), size=PICK, replace=False)
        )
        if max_consecutive_run(cand) > 1:
            continue
        decades = np.bincount((cand - 1) // 10, minlength=8)
        if decades.max() > 2:
            continue
        low = int((cand <= 31).sum())
        if not 4 <= low <= 6:
            continue
        digits = np.bincount(cand % 10, minlength=10)
        if digits.max() > 3:
            continue
        gaps = np.diff(cand)
        key = (abs(cand.sum() - target_sum), float(gaps.std()))
        if best_key is None or key < best_key:
            best, best_key = cand, key
    return [int(n) for n in best]


def main() -> int:
    df = (
        pd.read_csv(DATA)
        .sort_values("issue")
        .drop_duplicates("issue", keep="last")
        .reset_index(drop=True)
    )
    num_cols = [f"num_{i}" for i in range(1, DRAW_SIZE + 1)]
    draws = df[num_cols].to_numpy(dtype=int)
    n_draws = len(df)

    # ---- Part 1: the probability is a constant -----------------------------
    p_single = comb(N_NUMBERS - PICK, DRAW_SIZE - PICK) / comb(N_NUMBERS, DRAW_SIZE)
    p_alt = comb(DRAW_SIZE, PICK) / comb(N_NUMBERS, PICK)  # equivalent formulation
    p_horizon = 1.0 - (1.0 - p_single) ** HORIZON

    # Empirical check: score EVERY historical draw against several very different
    # 10-sets. If the process is fair, their hit distributions are interchangeable.
    rng = np.random.default_rng(SEED)
    probe_sets = {
        "hottest-10 (all history)": [
            int(n)
            for n in np.argsort(-np.bincount(draws.ravel(), minlength=81)[1:])[:PICK]
            + 1
        ],
        "coldest-10 (all history)": [
            int(n)
            for n in np.argsort(np.bincount(draws.ravel(), minlength=81)[1:])[:PICK] + 1
        ],
        "1..10 (constant)": list(range(1, PICK + 1)),
        "random-10 (seeded)": sorted(
            int(n) for n in rng.choice(np.arange(1, 81), size=PICK, replace=False)
        ),
    }
    probe_stats = {}
    for name, s in probe_sets.items():
        mask = np.isin(draws, np.array(s))
        hits = mask.sum(axis=1)
        probe_stats[name] = {
            "numbers": s,
            "mean_hits_of_10": round(float(hits.mean()), 4),
            "expected_iid": PICK * DRAW_SIZE / N_NUMBERS,
            "full_10_hits_observed": int((hits == PICK).sum()),
            "full_10_hits_expected": round(p_single * n_draws, 6),
        }

    # ---- Part 2: crowding (payout dilution), re-tested on current data ------
    maxrun = np.array([max_consecutive_run(row) for row in draws], dtype=float)
    jackpot_w = _num(df[COL_JACKPOT_WINNERS])
    match9_w = _num(df[COL_MATCH9_WINNERS])

    crowd = {}
    for label, y in (("选十中10 winners", jackpot_w), ("选十中9 winners", match9_w)):
        r, p, n = permutation_corr(maxrun, y, n_perm=N_PERM, seed=SEED)
        # E138 rule: a permutation p is not enough — require sign stability.
        quarters = np.array_split(np.arange(n_draws), 4)
        signs = []
        for q in quarters:
            ok = np.isfinite(maxrun[q]) & np.isfinite(y[q])
            if ok.sum() > 30 and maxrun[q][ok].std() > 0 and y[q][ok].std() > 0:
                signs.append(float(np.corrcoef(maxrun[q][ok], y[q][ok])[0, 1]))
        stable = bool(signs) and (
            all(s > 0 for s in signs) or all(s < 0 for s in signs)
        )
        ok = np.isfinite(y)
        crowd[label] = {
            "pearson_r": round(r, 4),
            "perm_p": round(p, 5),
            "n": n,
            "quarter_r": [round(s, 4) for s in signs],
            "sign_stable_across_quarters": stable,
            "mean": round(float(np.nanmean(y)), 4),
            "var_over_mean": round(
                float(np.nanvar(y[ok]) / max(np.nanmean(y[ok]), 1e-9)), 3
            ),
            "verdict": (
                "usable (stable + p<0.05)"
                if stable and p < 0.05
                else "NOT usable (unstable or n.s.)"
            ),
        }

    pick = build_uncrowded_pick(np.random.default_rng(SEED))

    out = {
        "experiment": "E143",
        "n_draws": n_draws,
        "issue_range": [int(df["issue"].iloc[0]), int(df["issue"].iloc[-1])],
        "jackpot_probability": {
            "per_draw": p_single,
            "per_draw_alt_formula": p_alt,
            "formulas_agree": bool(abs(p_single - p_alt) < 1e-18),
            "one_in": round(1 / p_single),
            f"at_least_once_in_{HORIZON}_draws": p_horizon,
            f"one_in_over_{HORIZON}_draws": round(1 / p_horizon),
            "identical_for_every_10_set": True,
        },
        "probe_sets": probe_stats,
        "crowding": crowd,
        "recommended_pick": pick,
        "pick_properties": {
            "max_consecutive_run": max_consecutive_run(pick),
            "per_decade": np.bincount((np.array(pick) - 1) // 10, minlength=8).tolist(),
            "count_le_31": int(sum(1 for n in pick if n <= 31)),
            "sum": int(sum(pick)),
            "jackpot_probability": p_single,
        },
    }
    (HERE / "e143_results.json").write_text(json.dumps(out, indent=1))

    # ---- report ------------------------------------------------------------
    print(f"draws={n_draws}  issues {out['issue_range'][0]}–{out['issue_range'][1]}\n")
    print("== Part 1: P(jackpot) is a constant, not something to be optimised ==")
    print(f"  P(10 of 10) per draw      = {p_single:.6e}  = 1 in {1 / p_single:,.0f}")
    print(
        f"  cross-check (2nd formula) = {p_alt:.6e}   identical: {out['jackpot_probability']['formulas_agree']}"
    )
    print(
        f"  P(at least once in {HORIZON})   = {p_horizon:.6e}  = 1 in {1 / p_horizon:,.0f}"
    )
    print("\n  Same 80/20 draws scored against four very different 10-sets:")
    for name, s in probe_stats.items():
        print(
            f"    {name:26s} mean {s['mean_hits_of_10']:.4f}/10 "
            f"(iid {s['expected_iid']:.2f})  full-10 hits: "
            f"{s['full_10_hits_observed']} obs vs {s['full_10_hits_expected']:.4f} exp"
        )
    print("\n== Part 2: crowding — affects payout share, NOT probability ==")
    for label, c in crowd.items():
        print(
            f"    {label:18s} r={c['pearson_r']:+.4f} perm_p={c['perm_p']:.5f} "
            f"quarters={c['quarter_r']} stable={c['sign_stable_across_quarters']} "
            f"var/mean={c['var_over_mean']}  → {c['verdict']}"
        )
    print(f"\n== Recommended 10 ==\n  {' '.join(f'{n:02d}' for n in pick)}")
    print(f"  properties: {out['pick_properties']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
