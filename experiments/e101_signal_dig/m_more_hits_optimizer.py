"""MORE-HITS optimizer (E102 max-over-k).

For the ~10 days with saved category pools, define source category pools:
  - AG-vote      : predictions.csv WeightedEnsemble `mean` top-20
  - NF-PatchTST  : nf_predictions.csv PatchTST_MAE top-20
  - LSTM-density : lstm_density_optimizer.json today_candidates[lstm_h256w50_core15_cold5]
  - LSTM-vote    : today_candidates[top5_vote20]
  - xLSTM-joint  : today_candidates[joint_lstm_xlstm_all_vote20]
  - core17_cold5_22 : today_candidates[lstm_core17_cold5_22]
  - core20_cold5_25 : today_candidates[lstm_core20_cold5_25]

For k in {3,4,5} search ALL k-subsets of the 7 categories. For each combo compute,
per scored day:
  - max-of-k hits = max over the k pools of (pool ∩ actual_draw)
  - union pool = set-union of the k pools
  - union coverage = |union ∩ actual_draw|
Average across days, with bootstrap CIs. Report the combo maximizing max-of-k mean.

This is a MECHANICAL max-over-k buy-multiple-tickets construction, NOT per-ticket
predictive edge: max-of-k mean rises trivially with k and with low pairwise overlap
(de-correlated pools). The single best pool's mean is the honest per-ticket number.

Causal note: each saved pool was produced for that date BEFORE its draw, so scoring a
pool against its own date's draw is leakage-free (genuine OOS). The 2026-05-30 pool
targets issue 2026140 (not yet drawn) -> reported only as today_union_pool, not scored.
"""

from __future__ import annotations

import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from harness import load_draws  # noqa: E402

ROOT = HERE.parent.parent
FC = ROOT / "Forecasted" / "kl8"

DATES = [
    "2026-05-20",
    "2026-05-21",
    "2026-05-22",
    "2026-05-23",
    "2026-05-24",
    "2026-05-25",
    "2026-05-26",
    "2026-05-27",
    "2026-05-28",
    "2026-05-29",
]
TODAY = "2026-05-30"

CATEGORIES = [
    "AG-vote",
    "NF-PatchTST",
    "LSTM-density",
    "LSTM-vote",
    "xLSTM-joint",
    "core17_cold5_22",
    "core20_cold5_25",
]

_TC_KEY = {
    "LSTM-density": "lstm_h256w50_core15_cold5",
    "LSTM-vote": "top5_vote20",
    "xLSTM-joint": "joint_lstm_xlstm_all_vote20",
    "core17_cold5_22": "lstm_core17_cold5_22",
    "core20_cold5_25": "lstm_core20_cold5_25",
}


def _ag_vote(date: str) -> set[int]:
    df = pd.read_csv(FC / date / "predictions.csv")
    r = df[(df["model"] == "WeightedEnsemble") & (df["quantile"] == "mean")].iloc[0]
    return {int(r[f"number_{i}"]) for i in range(1, 21)}


def _nf_patchtst(date: str) -> set[int]:
    df = pd.read_csv(FC / date / "nf_predictions.csv")
    row = df[df["window"] == "PatchTST_MAE"].iloc[0]
    return {int(row[f"num_{i}"]) for i in range(1, 21)}


def _tc_pool(date: str, key: str) -> set[int]:
    d = json.load(open(FC / date / "lstm_density_optimizer.json"))
    return set(d["today_candidates"][key]["pool"])


def pools_for(date: str) -> dict[str, set[int]]:
    out = {"AG-vote": _ag_vote(date), "NF-PatchTST": _nf_patchtst(date)}
    for cat, key in _TC_KEY.items():
        out[cat] = _tc_pool(date, key)
    return out


def jaccard(a: set[int], b: set[int]) -> float:
    u = a | b
    return len(a & b) / len(u) if u else 0.0


def bootstrap_ci(per_day: np.ndarray, n_boot: int = 2000, seed: int = 0):
    if len(per_day) == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    n = len(per_day)
    means = np.array([per_day[rng.integers(0, n, n)].mean() for _ in range(n_boot)])
    return (float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)))


def main() -> None:
    draws = load_draws()
    issue_to_idx = {int(iss): i for i, iss in enumerate(draws.issues)}
    date_to_issue = {
        str(pd.Timestamp(draws.dates[i]).date()): int(draws.issues[i])
        for i in range(draws.T)
        if not np.isnat(draws.dates[i])
    }

    # Build per-day pools + actual draw set for each scored date.
    day_pools: list[dict[str, set[int]]] = []
    day_actual: list[set[int]] = []
    used_dates: list[str] = []
    for date in DATES:
        if date not in date_to_issue:
            continue
        idx = issue_to_idx[date_to_issue[date]]
        actual = set(draws.numbers_at(idx).tolist())
        day_pools.append(pools_for(date))
        day_actual.append(actual)
        used_dates.append(date)

    n_days = len(used_dates)

    # Per-category single-pool hits per day (honest per-ticket numbers).
    single_hits = {
        c: np.array(
            [len(dp[c] & da) for dp, da in zip(day_pools, day_actual)], dtype=float
        )
        for c in CATEGORIES
    }
    single_mean = {c: float(single_hits[c].mean()) for c in CATEGORIES}
    single_best_cat = max(single_mean, key=single_mean.get)
    single_best_mean = single_mean[single_best_cat]

    # Mean pairwise Jaccard per category pair (averaged over days) — de-correlation diag.
    cat_idx = {c: i for i, c in enumerate(CATEGORIES)}

    def pjkey(a: str, b: str) -> tuple[str, str]:
        return (a, b) if cat_idx[a] <= cat_idx[b] else (b, a)

    pair_jacc: dict[tuple[str, str], float] = {}
    for a, b in combinations(CATEGORIES, 2):
        vals = [jaccard(dp[a], dp[b]) for dp in day_pools]
        pair_jacc[pjkey(a, b)] = float(np.mean(vals))

    # Search all k-subsets for k in {3,4,5}.
    results = []
    n_combos_total = 0
    for k in (3, 4, 5):
        for combo in combinations(CATEGORIES, k):
            n_combos_total += 1
            maxk = np.empty(n_days)
            ucov = np.empty(n_days)
            usize = np.empty(n_days)
            for di, (dp, da) in enumerate(zip(day_pools, day_actual)):
                hits = [len(dp[c] & da) for c in combo]
                maxk[di] = max(hits)
                union = set().union(*(dp[c] for c in combo))
                usize[di] = len(union)
                ucov[di] = len(union & da)
            mlo, mhi = bootstrap_ci(maxk)
            ulo, uhi = bootstrap_ci(ucov)
            # mean pairwise jaccard within combo (de-correlation metric)
            js = [pair_jacc[pjkey(a, b)] for a, b in combinations(combo, 2)]
            results.append(
                {
                    "k": k,
                    "combo": list(combo),
                    "maxk_mean": float(maxk.mean()),
                    "maxk_ci": [mlo, mhi],
                    "union_coverage_mean": float(ucov.mean()),
                    "union_coverage_ci": [ulo, uhi],
                    "union_size_mean": float(usize.mean()),
                    "mean_pairwise_jaccard": float(np.mean(js)),
                }
            )

    results.sort(key=lambda r: r["maxk_mean"], reverse=True)
    best = results[0]
    best_per_k = {}
    for k in (3, 4, 5):
        bk = max((r for r in results if r["k"] == k), key=lambda r: r["maxk_mean"])
        best_per_k[k] = bk

    # today_union_pool for TODAY (2026-05-30) using the overall best combo.
    today_pools = pools_for(TODAY)
    today_union = sorted(set().union(*(today_pools[c] for c in best["combo"])))

    uplift = best["maxk_mean"] - single_best_mean

    out = {
        "agent": "more_hits_optimizer",
        "n_days": n_days,
        "scored_dates": used_dates,
        "categories": CATEGORIES,
        "single_pool_mean_hits": single_mean,
        "single_best_cat": single_best_cat,
        "single_best_mean": single_best_mean,
        "best_combo": best,
        "best_per_k": best_per_k,
        "top10_combos": results[:10],
        "n_combos_tried": n_combos_total,
        "mean_pairwise_jaccard_matrix": {
            f"{a}|{b}": v for (a, b), v in pair_jacc.items()
        },
        "today_date": TODAY,
        "today_union_pool": today_union,
        "today_union_size": len(today_union),
        "note": (
            "MECHANICAL max-over-k (buy-k-tickets) construction, NOT per-ticket edge. "
            "max-of-k mean rises trivially with k and with de-correlated (low-Jaccard) pools; "
            "the honest per-ticket expectation is single_best_mean. Random size-20 = 5.0 hits."
        ),
    }
    art = HERE / "m_more_hits_optimizer.json"
    json.dump(out, open(art, "w"), indent=2)

    print(f"n_days={n_days} dates={used_dates}")
    print(f"single best: {single_best_cat} mean={single_best_mean:.3f}")
    print("single means:", {c: round(v, 3) for c, v in single_mean.items()})
    print(f"\nn_combos_tried={n_combos_total}")
    print("\nBest combo overall:")
    print(f"  k={best['k']} {best['combo']}")
    print(f"  max-of-k mean={best['maxk_mean']:.3f} CI={best['maxk_ci']}")
    print(
        f"  union_cov mean={best['union_coverage_mean']:.3f} union_size~{best['union_size_mean']:.1f}"
    )
    print(f"  mean pairwise jaccard={best['mean_pairwise_jaccard']:.3f}")
    print(f"  uplift vs single_best={uplift:+.3f}")
    print("\nBest per k:")
    for k in (3, 4, 5):
        b = best_per_k[k]
        print(
            f"  k={k}: {b['combo']} maxk={b['maxk_mean']:.3f} CI={b['maxk_ci']} "
            f"ucov={b['union_coverage_mean']:.3f} usize~{b['union_size_mean']:.1f} J={b['mean_pairwise_jaccard']:.3f}"
        )
    print(f"\ntoday_union_pool ({TODAY}, n={len(today_union)}): {today_union}")
    print(f"artifact: {art}")


if __name__ == "__main__":
    main()
