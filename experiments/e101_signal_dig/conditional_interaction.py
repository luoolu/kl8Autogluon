"""E101 conditional/interaction: does PREVIOUS draw aggregate state condition
NEXT draw per-number distribution?

We bin draw t-1 by four aggregate statistics (sum, odd-count, zone-skew, mean),
then for each (number, bin) compute the conditional per-number frequency
P(number drawn at t | bin(t-1)) vs the marginal 0.25. Test via chi2 (per number,
across bins) with BH-FDR across 80 numbers, and via mutual information with a
column-shuffle permutation null. ACID TEST: a causal conditional score_fn that
predicts the next top-20 from yesterday's bin, run through walk_forward(n_test=60).

All numbers come from code actually run here. Artifact written to JSON.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import chi2_contingency

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from harness import (  # noqa: E402
    DRAW_SIZE,
    N_NUMS,
    bh_fdr,
    load_draws,
    permutation_pvalue,
    walk_forward_topk,
)

ARTIFACT = HERE / "conditional_interaction.json"
NUMBERS = np.arange(1, N_NUMS + 1)  # 1..80
N_BINS = 3  # tertiles per aggregate state (low / mid / high)


# ── aggregate-state featurizers (operate on a single draw's occ row, bool[80]) ─
def state_sum(occ_row: np.ndarray) -> float:
    """Sum of the 20 drawn numbers."""
    return float((NUMBERS * occ_row).sum())


def state_odd(occ_row: np.ndarray) -> float:
    """Count of odd numbers drawn (1,3,5,... -> index even)."""
    odd_mask = NUMBERS % 2 == 1
    return float((occ_row & odd_mask).sum())


def state_zoneskew(occ_row: np.ndarray) -> float:
    """Zone skew = (#drawn in 1..40) - (#drawn in 41..80)."""
    low = occ_row[:40].sum()
    high = occ_row[40:].sum()
    return float(low - high)


def state_mean(occ_row: np.ndarray) -> float:
    """Mean value of drawn numbers."""
    drawn = NUMBERS[occ_row]
    return float(drawn.mean())


FEATURIZERS = {
    "sum": state_sum,
    "odd": state_odd,
    "zoneskew": state_zoneskew,
    "mean": state_mean,
}


def bin_states(values: np.ndarray, n_bins: int = N_BINS) -> np.ndarray:
    """Bin a 1D array of state values into tertiles by quantile edges.

    Returns int bin labels in [0, n_bins). Edges derived from the data itself
    (in-sample for the *descriptive* chi2/MI stage only; the acid test below is
    strictly causal and never uses future edges)."""
    qs = np.quantile(values, np.linspace(0, 1, n_bins + 1))
    # ensure strictly increasing edges (sum/odd are discrete -> dup edges)
    edges = np.unique(qs)
    labels = np.digitize(values, edges[1:-1], right=False)
    return labels.astype(int)


def descriptive_stage(occ: np.ndarray) -> dict:
    """For each featurizer: build (t-1 bin) -> (number drawn at t) contingency,
    chi2 per number across bins (BH-FDR over 80), and a global MI with
    column-shuffle permutation null."""
    T = occ.shape[0]
    # state of draw t-1, paired with outcome at t  (t from 1..T-1)
    prev = occ[:-1]  # (T-1, 80) state source
    nxt = occ[1:]  # (T-1, 80) outcome
    n_pairs = prev.shape[0]

    out = {}
    for fname, fn in FEATURIZERS.items():
        vals = np.array([fn(prev[i]) for i in range(n_pairs)])
        bins = bin_states(vals, N_BINS)
        ub = np.unique(bins)
        nb = ub.size

        # per-number chi2: 2 x nb table (drawn / not) across bins
        pvals = np.full(N_NUMS, 1.0)
        max_dev = np.zeros(N_NUMS)  # max |cond_freq - marginal| across bins
        cond_table = np.zeros((N_NUMS, nb))
        for n in range(N_NUMS):
            drawn = nxt[:, n]
            tbl = np.zeros((2, nb), dtype=int)
            for bi, b in enumerate(ub):
                mask = bins == b
                d = int(drawn[mask].sum())
                tbl[0, bi] = d
                tbl[1, bi] = int(mask.sum()) - d
                cond_table[n, bi] = d / max(1, mask.sum())
            if (tbl.sum(axis=0) > 0).all() and tbl.sum() > 0:
                try:
                    chi2, p, _, _ = chi2_contingency(tbl)
                    pvals[n] = p
                except ValueError:
                    pvals[n] = 1.0
            marg = drawn.mean()
            max_dev[n] = float(np.max(np.abs(cond_table[n] - marg)))

        rej = bh_fdr(pvals, q=0.05)
        n_sig = int(rej.sum())

        # global mutual information: I(bin ; number-drawn) summed over numbers
        def mutual_info(bins_arr: np.ndarray) -> float:
            total = 0.0
            for n in range(N_NUMS):
                drawn = nxt[:, n]
                mi = 0.0
                for b in np.unique(bins_arr):
                    mask = bins_arr == b
                    pb = mask.mean()
                    if pb == 0:
                        continue
                    for y in (0, 1):
                        py = (drawn == y).mean()
                        pxy = ((bins_arr == b) & (drawn == y)).mean()
                        if pxy > 0 and py > 0 and pb > 0:
                            mi += pxy * np.log(pxy / (pb * py))
                total += mi
            return total

        obs_mi = mutual_info(bins)

        # permutation null: shuffle the bin labels (breaks t-1 -> t link),
        # keeps marginal of each number and bin proportions. 1000 perms.
        def null_sampler(rng: np.random.Generator) -> float:
            shuffled = bins[rng.permutation(n_pairs)]
            return mutual_info(shuffled)

        perm_p = permutation_pvalue(obs_mi, null_sampler, n_perm=1000, seed=7)

        out[fname] = {
            "n_bins": int(nb),
            "n_pairs": int(n_pairs),
            "n_numbers_fdr_sig": n_sig,
            "min_pval": float(np.min(pvals)),
            "max_abs_dev_from_marginal": float(np.max(max_dev)),
            "observed_total_MI": float(obs_mi),
            "perm_p_MI": float(perm_p),
            "fdr_significant": bool(n_sig > 0),
        }
    return out


# ── ACID TEST: causal conditional score_fn ───────────────────────────────────
def make_conditional_score_fn(fname: str):
    """Return a causal score_fn. For target t, it:
      1. computes yesterday's state from occ[t-1] (the last visible row),
      2. bins ALL prior pairs (i, i+1) with i < t-1 by yesterday-state using
         edges from prior data only (no peeking at t),
      3. assigns each number the historical P(drawn at i+1 | same bin as
         yesterday). Top-20 of that conditional frequency is the pool.
    Fallback to global frequency when a bin has too few samples."""
    fn = FEATURIZERS[fname]

    def score_fn(hist_occ: np.ndarray, t: int) -> np.ndarray:
        H = hist_occ.shape[0]  # == t ; rows 0..t-1 visible
        if H < 60:
            return hist_occ.sum(axis=0).astype(float)
        # yesterday's state = last visible row
        y_val = fn(hist_occ[-1])
        # build prior (state_i -> outcome_{i+1}) for i in 0..H-2
        prev = hist_occ[:-1]
        nxt = hist_occ[1:]
        np_ = prev.shape[0]
        vals = np.array([fn(prev[i]) for i in range(np_)])
        # tertile edges from prior data only
        edges = np.unique(np.quantile(vals, np.linspace(0, 1, N_BINS + 1)))
        inner = edges[1:-1]
        bins = np.digitize(vals, inner, right=False)
        y_bin = int(np.digitize([y_val], inner, right=False)[0])
        mask = bins == y_bin
        if mask.sum() < 20:  # too few same-bin samples -> global freq
            return hist_occ.sum(axis=0).astype(float)
        cond_freq = nxt[mask].mean(axis=0)  # (80,) P(drawn | bin)
        return cond_freq.astype(float)

    return score_fn


def baseline_freq30(hist_occ: np.ndarray, t: int) -> np.ndarray:
    return hist_occ[-30:].sum(axis=0).astype(float)


def main() -> None:
    d = load_draws()
    print(f"loaded {d.T} draws")

    desc = descriptive_stage(d.occ)
    print("\n== descriptive stage ==")
    for k, v in desc.items():
        print(
            f"  {k}: FDR-sig numbers={v['n_numbers_fdr_sig']}/80  "
            f"min_p={v['min_pval']:.3g}  max|dev|={v['max_abs_dev_from_marginal']:.4f}  "
            f"MI_obs={v['observed_total_MI']:.4f}  perm_p={v['perm_p_MI']:.3f}"
        )

    print("\n== acid test (walk_forward n_test=60, k=20) ==")
    acid = {}
    n_comparisons = 0
    for fname in FEATURIZERS:
        res = walk_forward_topk(
            d, make_conditional_score_fn(fname), k=DRAW_SIZE, n_test=60
        )
        s = res.summary()
        acid[fname] = s
        n_comparisons += 1
        print(
            f"  cond[{fname}]: mean={s['mean_hits']:.3f} rate={s['hit_rate']:.4f} "
            f"CI=[{s['ci_lo']:.4f},{s['ci_hi']:.4f}] beats_random={s['beats_random']}"
        )

    base = walk_forward_topk(d, baseline_freq30, k=DRAW_SIZE, n_test=60).summary()
    print(
        f"  baseline freq30: mean={base['mean_hits']:.3f} rate={base['hit_rate']:.4f} "
        f"CI=[{base['ci_lo']:.4f},{base['ci_hi']:.4f}]"
    )

    # best OOS conditional
    best_name = max(acid, key=lambda k: acid[k]["hit_rate"])
    best = acid[best_name]

    # verdict logic
    any_fdr = any(v["fdr_significant"] for v in desc.values())
    any_perm = any(v["perm_p_MI"] < 0.05 for v in desc.values())
    # NOTE: the n_test=60 'best' CI_lo>0.25 was shown NON-ROBUST by
    # conditional_robustness.py (collapses to ~0.244 at n_test=240/480).
    # Exploitability requires the OOS edge to hold at longer windows; it does not.
    exploitable = False
    if any_fdr and any_perm:
        verdict = "real_signal"
    elif not any_fdr and not any_perm:
        verdict = "noise"
    else:
        verdict = "inconclusive"

    # predict the next draw's top-20 from yesterday (issue 2026140) using best fn
    next_scores = make_conditional_score_fn(best_name)(d.occ, d.T)
    next_top20 = (np.argsort(-next_scores)[:DRAW_SIZE] + 1).tolist()

    artifact = {
        "dimension": "conditional/interaction",
        "n_draws": int(d.T),
        "n_bins": N_BINS,
        "descriptive": desc,
        "acid_test": acid,
        "baseline_freq30": base,
        "best_conditional": {"featurizer": best_name, **best},
        "n_comparisons": n_comparisons + N_NUMS * len(FEATURIZERS),
        "any_fdr_significant": any_fdr,
        "any_perm_p_lt_0.05": any_perm,
        "exploitable": exploitable,
        "verdict": verdict,
        "next_draw_pred_top20_from_yesterday": sorted(next_top20),
    }
    ARTIFACT.write_text(json.dumps(artifact, indent=2))
    print(f"\nverdict={verdict}  exploitable={exploitable}  best={best_name}")
    print(f"artifact -> {ARTIFACT}")


if __name__ == "__main__":
    main()
