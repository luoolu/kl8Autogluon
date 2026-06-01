"""E101 — Per-number TEMPORAL dependence (autocorr / hot-hand / overdue-hazard).

dimension = "temporal/overdue"

For each of 80 numbers (each a Bernoulli(0.25) time series of length T):
  (a) lag-1..10 autocorrelation + Ljung-Box Q over 10 lags
  (b) hot-hand:  P(drawn@t | drawn@t-1) vs marginal P(drawn)
  (c) overdue/hazard: does gap-since-last-seen predict occurrence?
      - logistic slope of occurrence ~ gap (per number)
      - hazard by gap-bin (monotone overdue would push hazard up with gap)

Multiple testing: bh_fdr across the 80 numbers within each family.
Permutation null: time_shuffle (destroys temporal order, keeps each draw intact).

ACID TEST: build a CAUSAL score_fn exploiting the strongest aggregate effect
(overdue tilt and/or anti-persistence) and walk_forward_topk(n_test=60).
real_signal only if FDR-sig AND perm_p<0.05; exploitable only if OOS CI_lo>0.25.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from harness import (  # noqa: E402
    N_NUMS,
    RANDOM_HIT_RATE,
    bh_fdr,
    load_draws,
    permutation_pvalue,
    time_shuffle,
    walk_forward_topk,
)

OUT = Path(__file__).resolve().parent / "m_temporal_overdue.json"
RNG = np.random.default_rng(20260530)


# ── per-series statistics ────────────────────────────────────────────────────
def autocorr(x: np.ndarray, lag: int) -> float:
    """Sample autocorrelation of binary series x at given lag (mean-centered)."""
    x = x.astype(float)
    xc = x - x.mean()
    denom = np.dot(xc, xc)
    if denom == 0:
        return 0.0
    return float(np.dot(xc[:-lag], xc[lag:]) / denom)


def ljung_box(x: np.ndarray, max_lag: int = 10) -> tuple[float, float]:
    """Ljung-Box Q statistic over lags 1..max_lag; returns (Q, p) chi2 df=max_lag."""
    n = len(x)
    acs = np.array([autocorr(x, k) for k in range(1, max_lag + 1)])
    q = n * (n + 2) * np.sum(acs**2 / (n - np.arange(1, max_lag + 1)))
    p = float(stats.chi2.sf(q, df=max_lag))
    return float(q), p


def hot_hand(x: np.ndarray) -> tuple[float, float]:
    """P(x_t=1 | x_{t-1}=1) and marginal P(x=1)."""
    prev1 = x[:-1] == 1
    if prev1.sum() == 0:
        return float("nan"), float(x.mean())
    cond = x[1:][prev1].mean()
    return float(cond), float(x.mean())


def gaps_and_occ(x: np.ndarray):
    """For each t (>=1), gap = #steps since last seen (>=1), and y = x_t.

    gap at t = t - last_index_where_x==1 (only defined once we've seen it once).
    Returns arrays gap, y aligned (causal: gap uses only data < t).
    """
    last = -1
    gaps = []
    ys = []
    for t in range(len(x)):
        if last >= 0:
            gaps.append(t - last)
            ys.append(int(x[t]))
        if x[t] == 1:
            last = t
    return np.array(gaps, dtype=float), np.array(ys, dtype=int)


def overdue_logit_slope(x: np.ndarray) -> float:
    """Logistic regression slope of occurrence ~ gap (single number).

    Positive slope => longer gap predicts higher occurrence (true 'overdue').
    Uses scipy minimization via closed-form Newton would be overkill; use a
    simple correlation-as-proxy AND a 1D logistic via statsmodels-free Newton.
    Returns the logit slope coefficient (NaN if degenerate).
    """
    gap, y = gaps_and_occ(x)
    if len(y) < 30 or y.sum() < 5 or y.sum() > len(y) - 5:
        return float("nan")
    # standardize gap for numeric stability
    g = (gap - gap.mean()) / (gap.std() + 1e-9)
    # Newton-Raphson 1D+intercept logistic
    b = np.zeros(2)  # [intercept, slope]
    X = np.column_stack([np.ones_like(g), g])
    for _ in range(50):
        eta = X @ b
        p = 1.0 / (1.0 + np.exp(-eta))
        W = p * (1 - p)
        grad = X.T @ (y - p)
        H = X.T @ (X * W[:, None])
        try:
            step = np.linalg.solve(H + 1e-6 * np.eye(2), grad)
        except np.linalg.LinAlgError:
            return float("nan")
        b += step
        if np.max(np.abs(step)) < 1e-8:
            break
    return float(b[1])


def main():
    d = load_draws()
    occ = d.occ  # (T, 80) bool
    T = d.T
    marginal = occ.mean()  # ~0.25
    print(f"T={T}  global marginal={marginal:.4f}")

    series = [occ[:, n].astype(int) for n in range(N_NUMS)]

    # ── family (a): lag-1 autocorr + Ljung-Box ───────────────────────────────
    lags = range(1, 11)
    ac_matrix = np.array([[autocorr(s, k) for k in lags] for s in series])  # (80,10)
    lb = [ljung_box(s, 10) for s in series]
    lb_p = np.array([p for _, p in lb])
    lb_reject = bh_fdr(lb_p, q=0.05)

    # lag-1 autocorr permutation null (aggregate): mean |lag1 ac| across 80 nums
    obs_mean_abs_lag1 = float(np.mean(np.abs(ac_matrix[:, 0])))

    def null_mean_abs_lag1(rng):
        sh = time_shuffle(occ, rng)
        acs = [autocorr(sh[:, n].astype(int), 1) for n in range(N_NUMS)]
        return float(np.mean(np.abs(acs)))

    perm_p_lag1 = permutation_pvalue(
        obs_mean_abs_lag1, null_mean_abs_lag1, n_perm=1000, tail="greater"
    )

    # ── family (b): hot-hand P(t|t-1) - marginal ─────────────────────────────
    hh = np.array([hot_hand(s) for s in series])  # (80,2): cond, marg
    hh_delta = hh[:, 0] - hh[:, 1]  # >0 persistence, <0 anti-persistence
    # per-number z-test for cond rate vs marginal (binomial)
    hh_p = np.empty(N_NUMS)
    for n in range(N_NUMS):
        s = series[n]
        prev1 = s[:-1] == 1
        n_trials = int(prev1.sum())
        if n_trials == 0:
            hh_p[n] = 1.0
            continue
        succ = int(s[1:][prev1].sum())
        # two-sided binomial test vs marginal p
        hh_p[n] = float(stats.binomtest(succ, n_trials, hh[n, 1]).pvalue)
    hh_reject = bh_fdr(hh_p, q=0.05)

    obs_mean_hh_delta = float(np.mean(hh_delta))
    obs_mean_abs_hh = float(np.mean(np.abs(hh_delta)))

    def null_hh(rng):
        sh = time_shuffle(occ, rng)
        deltas = []
        for n in range(N_NUMS):
            s = sh[:, n].astype(int)
            prev1 = s[:-1] == 1
            if prev1.sum() == 0:
                continue
            deltas.append(s[1:][prev1].mean() - s.mean())
        return float(np.mean(np.abs(deltas)))

    perm_p_hh = permutation_pvalue(
        obs_mean_abs_hh, null_hh, n_perm=1000, tail="greater"
    )

    # ── family (c): overdue hazard / logit slope ─────────────────────────────
    logit_slopes = np.array([overdue_logit_slope(s) for s in series])  # (80,)
    valid = ~np.isnan(logit_slopes)
    # per-number p via likelihood-ratio approx: use correlation test as p proxy
    od_p = np.ones(N_NUMS)
    for n in range(N_NUMS):
        gap, y = gaps_and_occ(series[n])
        if len(y) < 30 or y.sum() < 5:
            continue
        # point-biserial correlation gap vs y, two-sided
        if np.std(gap) == 0 or np.std(y) == 0:
            continue
        r, p = stats.pointbiserialr(y, gap)
        od_p[n] = float(p)
    od_reject = bh_fdr(od_p, q=0.05)

    obs_mean_slope = float(np.nanmean(logit_slopes))
    obs_mean_abs_slope = float(np.nanmean(np.abs(logit_slopes)))

    def null_overdue(rng):
        sh = time_shuffle(occ, rng)
        slopes = []
        for n in range(N_NUMS):
            sl = overdue_logit_slope(sh[:, n].astype(int))
            if not np.isnan(sl):
                slopes.append(abs(sl))
        return float(np.mean(slopes))

    perm_p_overdue = permutation_pvalue(
        obs_mean_abs_slope, null_overdue, n_perm=1000, tail="greater"
    )

    # hazard by gap-bin (aggregate over all numbers): monotone test
    all_gap, all_y = [], []
    for s in series:
        g, y = gaps_and_occ(s)
        all_gap.append(g)
        all_y.append(y)
    all_gap = np.concatenate(all_gap)
    all_y = np.concatenate(all_y)
    bins = [1, 2, 3, 4, 5, 7, 10, 1000]
    hazard_by_bin = []
    for i in range(len(bins) - 1):
        m = (all_gap >= bins[i]) & (all_gap < bins[i + 1])
        if m.sum() > 0:
            hazard_by_bin.append(
                {
                    "gap_lo": bins[i],
                    "gap_hi": bins[i + 1],
                    "n": int(m.sum()),
                    "hazard": float(all_y[m].mean()),
                }
            )
    # spearman of hazard vs gap (aggregate, individual obs)
    sp_r, sp_p = stats.spearmanr(all_gap, all_y)

    # ── ACID TEST 1: overdue tilt score (longer gap => higher score) ─────────
    def overdue_score(hist: np.ndarray, t: int) -> np.ndarray:
        # gap since last seen for each number, using only rows < t
        sc = np.zeros(N_NUMS)
        H = hist.shape[0]
        for n in range(N_NUMS):
            col = hist[:, n]
            seen = np.where(col)[0]
            sc[n] = (H - seen[-1]) if seen.size else H  # bigger gap => higher
        return sc

    res_overdue = walk_forward_topk(d, overdue_score, k=20, n_test=60)

    # ACID TEST 2: anti-persistence — avoid numbers drawn last draw (score = -recent)
    def anti_persist_score(hist: np.ndarray, t: int) -> np.ndarray:
        # last draw occupancy: penalize numbers seen at t-1
        last = hist[-1].astype(float)
        return -last + RNG.uniform(0, 1e-6, N_NUMS)  # tie-break random

    res_anti = walk_forward_topk(d, anti_persist_score, k=20, n_test=60)

    # ACID TEST 3: persistence/hot-hand — favor recently-seen (sign check)
    def persist_score(hist: np.ndarray, t: int) -> np.ndarray:
        # decay-weighted recency over last 10
        w = hist[-10:].astype(float)
        decay = np.array([0.5 ** (10 - i) for i in range(w.shape[0])])
        return (w * decay[:, None]).sum(axis=0)

    res_persist = walk_forward_topk(d, persist_score, k=20, n_test=60)

    # ── verdict logic ────────────────────────────────────────────────────────
    families = {
        "autocorr_lag1": {
            "n_fdr_sig": int(lb_reject.sum()),
            "perm_p": perm_p_lag1,
            "obs_stat": obs_mean_abs_lag1,
        },
        "hot_hand": {
            "n_fdr_sig": int(hh_reject.sum()),
            "perm_p": perm_p_hh,
            "obs_stat": obs_mean_abs_hh,
            "mean_delta_signed": obs_mean_hh_delta,
        },
        "overdue": {
            "n_fdr_sig": int(od_reject.sum()),
            "perm_p": perm_p_overdue,
            "obs_stat": obs_mean_abs_slope,
            "mean_slope_signed": obs_mean_slope,
            "spearman_gap_y": float(sp_r),
            "spearman_p": float(sp_p),
        },
    }

    acid = {
        "overdue_tilt": res_overdue.summary(),
        "anti_persist": res_anti.summary(),
        "persist": res_persist.summary(),
    }

    best = max(acid.values(), key=lambda r: r["hit_rate"])
    best_name = max(acid, key=lambda k: acid[k]["hit_rate"])
    exploitable = bool(best["ci_lo"] > RANDOM_HIT_RATE)

    any_real = any(f["n_fdr_sig"] > 0 and f["perm_p"] < 0.05 for f in families.values())
    if any_real and exploitable:
        verdict = "real_signal"
    elif any_real:
        verdict = "inconclusive"  # statistically present but not exploitable OOS
    else:
        verdict = "noise"

    n_comparisons = N_NUMS * 3  # 80 numbers x 3 families

    artifact = {
        "dimension": "temporal/overdue",
        "T": T,
        "global_marginal": marginal,
        "n_comparisons": n_comparisons,
        "families": families,
        "hazard_by_gap_bin": hazard_by_bin,
        "acid_tests": acid,
        "best_acid": {"name": best_name, **best},
        "exploitable": exploitable,
        "verdict": verdict,
        "notes": (
            "time_shuffle null; bh_fdr across 80 numbers per family; "
            "acid = causal walk_forward n_test=60 vs random 0.25"
        ),
    }
    OUT.write_text(json.dumps(artifact, indent=2))
    print(
        json.dumps(
            {
                k: artifact[k]
                for k in [
                    "families",
                    "best_acid",
                    "exploitable",
                    "verdict",
                    "n_comparisons",
                ]
            },
            indent=2,
        )
    )
    print(f"\nartifact -> {OUT}")


if __name__ == "__main__":
    main()
