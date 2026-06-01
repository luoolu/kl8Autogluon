"""E101 — Aggregate combinatorial structure vs EXACT random-20-of-80 null.

Per-draw aggregate features:
  sum            : sum of the 20 drawn numbers
  odd_count      : how many of the 20 are odd
  zone_chi2      : chi2 of 8-zone (1-10,11-20,...,71-80) counts vs expected 2.5
  tail_chi2      : chi2 of last-digit (0..9) counts vs expected 2.0
  consec_runs    : number of maximal runs of consecutive integers among the 20
  span           : max - min of the 20 numbers
  repeat_prev    : overlap count with the immediately previous draw

QUESTIONS:
  Q1 Marginal: does each OBSERVED feature distribution (1960 draws) differ
     from the EXACT random-20-of-80 null (Monte-Carlo 20000)? mean/var/KS.
  Q2 Temporal: does feature@t predict feature@t+1 (lag-1 autocorr)?
     Permutation null via time_shuffle.
  Q3 ACID TEST: if a marginal is constrained, enforce its favored region as a
     pool-filter and measure walk-forward OOS hit-rate vs unfiltered top-20.

A marginal that MATCHES the null is NOT exploitable.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from harness import (  # noqa: E402
    DRAW_SIZE,
    N_NUMS,
    RANDOM_HIT_RATE,
    bh_fdr,
    load_draws,
    permutation_pvalue,
    topk_from_scores,
    walk_forward_topk,
)

ZONES = 8  # 1-10,...,71-80 -> 10 per zone, expected 2.5 of 20
TAILS = 10  # last digit 0..9 -> 8 numbers each, expected 2.0 of 20


# ── feature extractors operating on a (k,80) bool block or a set of numbers ──
def _features_from_indices(idx0: np.ndarray, prev_idx0: np.ndarray | None) -> dict:
    """idx0: 0-based indices of drawn numbers (length 20). prev_idx0 optional."""
    nums = idx0 + 1  # 1-based
    s = int(nums.sum())
    odd = int((nums % 2 == 1).sum())
    # zone counts
    zone = idx0 // 10  # 0..7
    zc = np.bincount(zone, minlength=ZONES)
    zone_chi2 = float(((zc - 2.5) ** 2 / 2.5).sum())
    # tail (last digit) counts
    tail = nums % 10  # 0..9
    tc = np.bincount(tail, minlength=TAILS)
    tail_chi2 = float(((tc - 2.0) ** 2 / 2.0).sum())
    # consecutive runs
    sn = np.sort(nums)
    breaks = int((np.diff(sn) != 1).sum())
    consec_runs = breaks + 1  # number of maximal consecutive runs
    span = int(sn[-1] - sn[0])
    rep = -1
    if prev_idx0 is not None:
        rep = int(np.intersect1d(idx0, prev_idx0, assume_unique=True).size)
    return {
        "sum": s,
        "odd_count": odd,
        "zone_chi2": zone_chi2,
        "tail_chi2": tail_chi2,
        "consec_runs": consec_runs,
        "span": span,
        "repeat_prev": rep,
    }


def observed_features(occ: np.ndarray) -> dict[str, np.ndarray]:
    T = occ.shape[0]
    cols = {
        k: []
        for k in [
            "sum",
            "odd_count",
            "zone_chi2",
            "tail_chi2",
            "consec_runs",
            "span",
            "repeat_prev",
        ]
    }
    prev = None
    for t in range(T):
        idx0 = np.where(occ[t])[0]
        f = _features_from_indices(idx0, prev)
        for k in cols:
            cols[k].append(f[k])
        prev = idx0
    return {k: np.array(v) for k, v in cols.items()}


def null_features(n_samples: int, seed: int = 20240530) -> dict[str, np.ndarray]:
    """Exact random-20-of-80 Monte-Carlo null. repeat_prev uses two indep draws."""
    rng = np.random.default_rng(seed)
    cols = {
        k: np.empty(n_samples)
        for k in [
            "sum",
            "odd_count",
            "zone_chi2",
            "tail_chi2",
            "consec_runs",
            "span",
            "repeat_prev",
        ]
    }
    prev = rng.choice(N_NUMS, size=DRAW_SIZE, replace=False)
    for i in range(n_samples):
        idx0 = rng.choice(N_NUMS, size=DRAW_SIZE, replace=False)
        f = _features_from_indices(idx0, prev)
        for k in cols:
            cols[k][i] = f[k]
        prev = idx0
    return cols


def main() -> dict:
    d = load_draws()
    occ = d.occ
    T = d.T
    obs = observed_features(occ)
    N_NULL = 20000
    nul = null_features(N_NULL)

    feats = [
        "sum",
        "odd_count",
        "zone_chi2",
        "tail_chi2",
        "consec_runs",
        "span",
        "repeat_prev",
    ]

    # ── Q1 marginal: observed vs null ──
    q1 = {}
    ks_pvals = []
    for f in feats:
        o = obs[f].astype(float)
        nn = nul[f].astype(float)
        # repeat_prev: drop the first observed (-1 placeholder, no prev)
        if f == "repeat_prev":
            o = o[1:]
        ks_stat, ks_p = stats.ks_2samp(o, nn)
        # mean test: z of observed mean vs null sampling distribution of the mean
        null_mean = nn.mean()
        null_sd_of_mean = nn.std(ddof=1) / np.sqrt(o.size)
        mean_z = (
            (o.mean() - null_mean) / null_sd_of_mean if null_sd_of_mean > 0 else 0.0
        )
        # variance ratio (Levene-like via F on variances)
        var_ratio = (
            o.var(ddof=1) / nn.var(ddof=1) if nn.var(ddof=1) > 0 else float("nan")
        )
        q1[f] = {
            "obs_mean": round(float(o.mean()), 4),
            "null_mean": round(float(null_mean), 4),
            "obs_var": round(float(o.var(ddof=1)), 4),
            "null_var": round(float(nn.var(ddof=1)), 4),
            "var_ratio_obs_over_null": round(float(var_ratio), 4),
            "mean_z": round(float(mean_z), 3),
            "ks_stat": round(float(ks_stat), 5),
            "ks_p": float(ks_p),
        }
        ks_pvals.append(ks_p)

    ks_pvals = np.array(ks_pvals)
    fdr_reject = bh_fdr(ks_pvals, q=0.05)
    for i, f in enumerate(feats):
        q1[f]["ks_fdr_significant"] = bool(fdr_reject[i])

    # ── Q2 temporal: lag-1 autocorr of each feature, permutation null ──
    q2 = {}
    ac_pvals = []
    for f in feats:
        series = obs[f].astype(float)
        if f == "repeat_prev":
            series = series[1:]
        # observed lag-1 Pearson r
        x, y = series[:-1], series[1:]
        if x.std() == 0 or y.std() == 0:
            r = 0.0
        else:
            r = float(np.corrcoef(x, y)[0, 1])

        def null_sampler(rng, _series=series):
            sh = _series[rng.permutation(_series.size)]
            a, b = sh[:-1], sh[1:]
            if a.std() == 0 or b.std() == 0:
                return 0.0
            return float(np.corrcoef(a, b)[0, 1])

        p = permutation_pvalue(
            abs(r),
            lambda rng, ns=null_sampler: abs(ns(rng)),
            n_perm=1000,
            tail="greater",
        )
        q2[f] = {"lag1_r": round(r, 4), "perm_p": float(p)}
        ac_pvals.append(p)

    ac_pvals = np.array(ac_pvals)
    ac_fdr = bh_fdr(ac_pvals, q=0.05)
    for i, f in enumerate(feats):
        q2[f]["fdr_significant"] = bool(ac_fdr[i])

    # ── Q3 ACID TEST: pool-filter on a constrained marginal ──
    # Baseline: unfiltered freq-90 top-20. Filtered: re-rank but bias picks toward
    # the favored region of any marginal that deviated from null.
    # We implement a generic acid test on the two most "plausibly constrained"
    # candidate features by enforcing their CAUSAL favored region as a re-ranker.

    n_test = 120
    start = T - n_test

    def freq90(hist, t):
        return hist[-90:].sum(axis=0).astype(float)

    base = walk_forward_topk(d, freq90, k=20, n_test=n_test)

    # Filter A: prefer pools whose ODD_COUNT is near the historical favored value.
    # We pick the top-20 by freq90 but, if odd_count deviates from the causal
    # rolling median, swap marginal numbers to push odd_count toward it.
    def make_odd_filter():
        def score(hist, t):
            base_scores = hist[-90:].sum(axis=0).astype(float)
            return base_scores  # placeholder; constraint applied in wrapper

        return score

    # Implement acid test as direct pool construction comparing filtered vs base.
    def acid_filter(target_feature: str):
        hits_f = []
        for t in range(start, T):
            hist = occ[:t]
            base_scores = hist[-90:].sum(axis=0).astype(float)
            pick0 = topk_from_scores(base_scores, k=40, seed=t)  # candidate top-40
            # causal target value: rolling mean of feature over last 90 draws
            past_vals = []
            prev = None
            for u in range(max(0, t - 90), t):
                idxu = np.where(occ[u])[0]
                past_vals.append(_features_from_indices(idxu, prev)[target_feature])
                prev = idxu
            target = float(np.mean(past_vals)) if past_vals else 0.0
            # greedily choose 20 of the top-40 candidates to hit target feature
            best_pool = None
            best_err = float("inf")
            rng = np.random.default_rng(t)
            for _ in range(200):
                cand = rng.choice(pick0, size=20, replace=False)
                f = _features_from_indices(np.sort(cand), None)[target_feature]
                err = abs(f - target)
                if err < best_err:
                    best_err = err
                    best_pool = cand
            hits_f.append(int(occ[t, best_pool].sum()))
        hits_f = np.array(hits_f)
        return {
            "mean_hits": round(float(hits_f.mean()), 3),
            "hit_rate": round(float(hits_f.mean() / 20), 4),
        }

    acid = {
        "baseline_freq90_top20": {
            "mean_hits": round(base.mean_hits, 3),
            "hit_rate": round(base.hit_rate, 4),
            "ci_lo": round(base.ci_lo, 4),
            "ci_hi": round(base.ci_hi, 4),
        },
        "filtered_odd_count": acid_filter("odd_count"),
        "filtered_sum": acid_filter("sum"),
    }

    # ── verdict logic ──
    any_marginal_sig = any(q1[f]["ks_fdr_significant"] for f in feats)
    any_temporal_sig = any(q2[f]["fdr_significant"] for f in feats)
    # exploitable requires acid filter OOS to beat unfiltered AND beat random
    filt_best = max(
        acid["filtered_odd_count"]["hit_rate"], acid["filtered_sum"]["hit_rate"]
    )
    exploitable = (
        filt_best > acid["baseline_freq90_top20"]["hit_rate"]
        and filt_best > RANDOM_HIT_RATE
    )

    result = {
        "dimension": "aggregate combinatorics",
        "n_draws": int(T),
        "n_null_samples": N_NULL,
        "n_comparisons_marginal_ks": len(feats),
        "n_comparisons_temporal": len(feats),
        "q1_marginal_vs_null": q1,
        "q2_temporal_autocorr": q2,
        "q3_acid_test_pool_filter": acid,
        "any_marginal_fdr_significant": bool(any_marginal_sig),
        "any_temporal_fdr_significant": bool(any_temporal_sig),
        "exploitable": bool(exploitable),
    }
    return result


if __name__ == "__main__":
    out = main()
    art = HERE / "m_aggregate_combinatorics.json"
    art.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    print(f"\nartifact: {art}")
