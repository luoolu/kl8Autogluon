#!/usr/bin/env python3
"""E145 payout side: player crowding and the real return rate, through 2026246.

Refreshes E139/E143. Crowding is a fact about other players, never about the
balls: it changes the share of a prize, not the chance of winning one.

Three guards matter here and are enforced, not assumed:
  * one draw's extra_* block is misaligned in the source and must be repaired
    before use, or it injects a fake 8000-winner draw;
  * dispersion is read as crowding only for the near-Poisson top tier, because
    lower tiers are dominated by six years of sales growth;
  * the return rate is reported under three payout conventions, because the
    advertised ladder, what one ticket collects, and what the market's winning
    tickets averaged are three different numbers.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
NUM_COLS = [f"num_{i}" for i in range(1, 21)]
SEED = 20260914
N_PERM = 20000
TICKET_PRICE = 2

# Verified mapping: extra_3..extra_16 hold the seven 选十 tiers as
# (winners, prize) pairs in this order; extra_17 onward belong to 选九.
PICK10_TIERS = (10, 9, 8, 7, 6, 5, 0)
TIER_COLUMNS = {
    hits: (f"extra_{3 + 2 * j}", f"extra_{4 + 2 * j}")
    for j, hits in enumerate(PICK10_TIERS)
}
# One draw (2023-12-02, issue 2023322) has its whole extra_* block shifted left
# by one from extra_4 on, so the ten-hit prize field is absent. Evidence for the
# shift over the rival "pair transposed" reading: under the shift every fixed
# prize lands exactly on its legal value and every winner count lands within
# 42% of the neighbouring draws' median (median deviation 0.11), whereas the
# transposition reading puts winner counts 4.2x off (median deviation 4.22).
TIER_COLUMNS_SHIFTED = {
    hits: (
        ("extra_3", None) if j == 0 else (f"extra_{2 + 2 * j}", f"extra_{3 + 2 * j}")
    )
    for j, hits in enumerate(PICK10_TIERS)
}
NOMINAL_PRIZES = {10: 5_000_000, 9: 8_000, 8: 800, 7: 80, 6: 5, 5: 3, 0: 2}
# 8 hits pays 720 or 800; 0 hits is doubled to 4 in promotional draws.
ALLOWED_FIXED_PRIZES = {
    9: (8_000.0,),
    8: (720.0, 800.0),
    7: (80.0,),
    6: (5.0,),
    5: (3.0,),
    0: (2.0, 4.0),
}
CROWDING_TIERS = (10,)  # only tier whose count is near-Poisson


def to_number(value):
    if pd.isna(value):
        return np.nan
    return float(str(value).replace(",", ""))


def column(data: pd.DataFrame, name: str) -> np.ndarray:
    return data[name].map(to_number).to_numpy(dtype=float)


def max_run(sorted_numbers) -> int:
    best = run = 1
    for a, b in zip(sorted_numbers, sorted_numbers[1:]):
        run = run + 1 if b == a + 1 else 1
        best = max(best, run)
    return best


def bh_qvalues(pvalues):
    arr = np.asarray(pvalues, dtype=float)
    order = np.argsort(arr)
    ranked = arr[order] * len(arr) / np.arange(1, len(arr) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    q = np.empty(len(arr))
    q[order] = np.minimum(ranked, 1.0)
    return q.tolist()


def misaligned_rows(data: pd.DataFrame) -> np.ndarray:
    """Rows where a fixed-prize tier shows an illegal prize -> block misaligned."""
    bad = np.zeros(len(data), dtype=bool)
    for hits, (wcol, pcol) in TIER_COLUMNS.items():
        if hits not in ALLOWED_FIXED_PRIZES:
            continue
        winners, prize = column(data, wcol), column(data, pcol)
        paying = np.isfinite(winners) & np.isfinite(prize) & (winners > 0)
        bad |= paying & ~np.isin(prize, ALLOWED_FIXED_PRIZES[hits])
    return bad


def tier_values(data: pd.DataFrame, hits: int, drop_misaligned: bool = False):
    """Winners and prize for one tier; the misaligned row is repaired or dropped."""
    winners, prize = (column(data, c) for c in TIER_COLUMNS[hits])
    bad = misaligned_rows(data)
    if bad.any():
        if drop_misaligned:
            winners, prize = winners[~bad], prize[~bad]
        else:
            swcol, spcol = TIER_COLUMNS_SHIFTED[hits]
            winners, prize = winners.copy(), prize.copy()
            winners[bad] = column(data, swcol)[bad]
            prize[bad] = 0.0 if spcol is None else column(data, spcol)[bad]
    if hits in ALLOWED_FIXED_PRIZES:
        paying = np.isfinite(winners) & np.isfinite(prize) & (winners > 0)
        legal = ALLOWED_FIXED_PRIZES[hits]
        assert np.isin(prize[paying], legal).all(), f"tier {hits}: illegal prize left"
    return winners, prize, int(bad.sum())


def descriptive_correlation(feature, winners, rng):
    observed = float(np.corrcoef(feature, winners)[0, 1])
    hits = sum(
        abs(np.corrcoef(rng.permutation(feature), winners)[0, 1]) >= abs(observed)
        for _ in range(N_PERM)
    )
    quarters = [
        float(np.corrcoef(feature[idx], winners[idx])[0, 1])
        for idx in np.array_split(np.arange(len(winners)), 4)
    ]
    return {
        "pearson_r": observed,
        "descriptive_permutation_p": float((1 + hits) / (N_PERM + 1)),
        "quartile_r": quarters,
        "sign_stable_across_quartiles": bool(
            all(q > 0 for q in quarters) or all(q < 0 for q in quarters)
        ),
    }


def return_rate(data: pd.DataFrame, drop_misaligned: bool = False) -> dict:
    """Return rate under three conventions; they answer three different questions.

    nominal            advertised ladder; a strict upper bound.
    single_ticket      what one ticket collects: unweighted mean over draws,
                       counting a zero-winner draw at the undiluted prize, since
                       a lone winner would have been paid in full.
    market_per_ticket  winner-weighted; what the average winning ticket in the
                       market actually received. Lower, because the heavily
                       diluted draws are exactly the ones with many winners.

    A single ticket's honest expectation sits between the two measured figures:
    adding one more jackpot winner adds liability that can itself trigger the
    dilution, so the counterfactual bound is optimistic.
    """
    totals = {"nominal": 0.0, "single_ticket": 0.0, "market_per_ticket": 0.0}
    detail, n_bad = {}, 0
    for hits in PICK10_TIERS:
        winners, prize, bad = tier_values(data, hits, drop_misaligned)
        n_bad = max(n_bad, bad)
        paying = np.isfinite(winners) & np.isfinite(prize) & (winners > 0)
        nominal = float(NOMINAL_PRIZES[hits])
        market = float((winners[paying] * prize[paying]).sum() / winners[paying].sum())
        single = float((prize[paying].sum() + nominal * (~paying).sum()) / len(prize))
        probability = math.comb(20, hits) * math.comb(60, 10 - hits) / math.comb(80, 10)
        totals["nominal"] += probability * nominal
        totals["single_ticket"] += probability * single
        totals["market_per_ticket"] += probability * market
        detail[str(hits)] = {
            "probability": probability,
            "nominal_prize_yuan": nominal,
            "single_ticket_mean_prize_yuan": single,
            "market_winner_weighted_mean_prize_yuan": market,
            "n_paying_draws": int(paying.sum()),
        }
    out = {
        "tiers": detail,
        "n_misaligned_rows": n_bad,
        "misaligned_row_handling": "dropped"
        if drop_misaligned
        else "repaired_by_shift",
        "nominal_return_rate_upper_bound": totals["nominal"] / TICKET_PRICE,
        "single_ticket_return_rate": totals["single_ticket"] / TICKET_PRICE,
        "market_per_ticket_return_rate": totals["market_per_ticket"] / TICKET_PRICE,
        "data_quality_note": (
            "Data/kl8_data.csv has the whole extra_* block of 2023-12-02 (issue "
            "2023322) shifted left by one from extra_4 on, so the ten-hit prize "
            "field is missing. Repaired here, not in the source file. Under the "
            "correct alignment the ten-hit winner count is 0, matching "
            "neighbours, so the top-tier crowding result is unaffected; the "
            "nine-hit dispersion was inflated ~17x before the repair."
        ),
    }
    for key in ("nominal_return_rate_upper_bound", "market_per_ticket_return_rate"):
        assert 0.5 < out[key] < 0.6, key
    return out


def main():
    data = pd.read_csv(ROOT / "Data/kl8_data.csv").sort_values("issue")
    draws = np.sort(data[NUM_COLS].to_numpy(dtype=int), axis=1)
    features = {
        "max_consecutive_run": np.array([max_run(row) for row in draws], dtype=float),
        "n_le_31": (draws <= 31).sum(axis=1).astype(float),
    }
    rng = np.random.default_rng(SEED)
    out = {
        "n_draws": int(len(data)),
        "issue_range": [int(data.issue.min()), int(data.issue.max())],
        "n_misaligned_rows": int(misaligned_rows(data).sum()),
        "crowding": {},
        "crowding_scope_note": (
            "Dispersion and correlations are computed only for the top tier, "
            "whose count is near-Poisson. Lower tiers carry a strong "
            "sales-growth trend, so their var/mean measures market size, not "
            "player crowding. p-values are descriptive: draws are shared across "
            "tests and the quartile sign check is the actual gate."
        ),
    }
    tests = []
    for hits in CROWDING_TIERS:
        winners, prize, bad = tier_values(data, hits)
        ok = np.isfinite(winners)
        w = winners[ok]
        entry = {
            "n_draws_with_data": int(ok.sum()),
            "n_misaligned_rows_repaired": bad,
            "mean_winners": float(w.mean()),
            "var_over_mean": float(w.var(ddof=1) / w.mean()),
            "poisson_reference_var_over_mean": 1.0,
            "max_winners": float(w.max()),
        }
        for name, feature in features.items():
            entry[name] = descriptive_correlation(feature[ok], w, rng)
            tests.append((hits, name))
        paid = ok & np.isfinite(prize) & (winners > 0)
        entry["top_prize_yuan"] = {
            "n_draws_with_a_winner": int(paid.sum()),
            "median": float(np.median(prize[paid])),
            "min": float(prize[paid].min()),
            "n_below_nominal": int((prize[paid] < NOMINAL_PRIZES[hits]).sum()),
            "share_below_nominal": float((prize[paid] < NOMINAL_PRIZES[hits]).mean()),
        }
        out["crowding"][f"pick10_hit{hits}"] = entry
    qvalues = bh_qvalues(
        [
            out["crowding"][f"pick10_hit{h}"][n]["descriptive_permutation_p"]
            for h, n in tests
        ]
    )
    for (hits, name), q in zip(tests, qvalues):
        out["crowding"][f"pick10_hit{hits}"][name]["bh_fdr_q"] = q
    out["return_rate"] = return_rate(data)
    dropped = return_rate(data, drop_misaligned=True)
    out["return_rate_sensitivity_row_dropped"] = {
        key: dropped[key]
        for key in (
            "misaligned_row_handling",
            "nominal_return_rate_upper_bound",
            "single_ticket_return_rate",
            "market_per_ticket_return_rate",
        )
    }
    (HERE / "dilution_results.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False) + "\n"
    )
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
