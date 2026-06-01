"""E101 M-drift: Rideable DRIFT / non-stationarity in KL8.

Question: does ANY per-number recency window or EWMA decay beat the 0.25
random hit-rate OUT-OF-SAMPLE via walk_forward_topk?

We scan, with full causality / FDR / permutation rigor:
  1. Rolling-frequency windows W in {10,20,30,50,100} (top-20 each, OOS).
  2. EWMA decays lam in {0.01,0.03,0.05,0.1,0.2} (top-20 each, OOS).
  3. CUSUM drift score (top-20, OOS).
  4. Recent-90 vs global paired t per number  -> count drifting numbers + FDR.
  5. Per-number linear trend (slope) with FDR over 80 tests + permutation null.

Verdict gate (from task spec):
  real_signal  := FDR-significant AND permutation_p < 0.05
  exploitable  := real_signal AND OOS walk-forward CI_lo > 0.25
Default verdict = noise.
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
    RANDOM_HIT_RATE,
    bh_fdr,
    load_draws,
    permutation_pvalue,
    time_shuffle,
    walk_forward_topk,
)

N_TEST = 60
K = 20
WINDOWS = [10, 20, 30, 50, 100]
DECAYS = [0.01, 0.03, 0.05, 0.1, 0.2]


# ── score functions (all strictly causal: hist == occ[:t]) ──────────────────
def make_rolling(w: int):
    def score(hist: np.ndarray, t: int) -> np.ndarray:
        return hist[-w:].sum(axis=0).astype(float)

    return score


def make_ewma(lam: float):
    def score(hist: np.ndarray, t: int) -> np.ndarray:
        n = hist.shape[0]
        if n == 0:
            return np.zeros(hist.shape[1])
        # weight w_i = (1-lam)^(age); age=0 is most recent draw
        age = np.arange(n - 1, -1, -1)  # oldest .. newest -> newest age 0
        wts = (1.0 - lam) ** age
        return (hist * wts[:, None]).sum(axis=0)

    return score


def cusum_score(hist: np.ndarray, t: int) -> np.ndarray:
    """Positive CUSUM of (occ - 0.25): high when a number is recently running hot."""
    if hist.shape[0] == 0:
        return np.zeros(hist.shape[1])
    dev = hist.astype(float) - RANDOM_HIT_RATE  # (n,80)
    cum = np.cumsum(dev, axis=0)
    running_min = np.minimum.accumulate(cum, axis=0)
    pos_cusum = cum - running_min  # current positive excursion height
    return pos_cusum[-1]


def main() -> dict:
    d = load_draws()
    results: dict = {"dimension": "drift/recency", "n_test": N_TEST, "k": K}

    # ── 1. rolling windows OOS ──────────────────────────────────────────────
    oos = {}
    for w in WINDOWS:
        r = walk_forward_topk(d, make_rolling(w), k=K, n_test=N_TEST)
        oos[f"roll_{w}"] = r.summary()
    for lam in DECAYS:
        r = walk_forward_topk(d, make_ewma(lam), k=K, n_test=N_TEST)
        oos[f"ewma_{lam}"] = r.summary()
    r_cusum = walk_forward_topk(d, cusum_score, k=K, n_test=N_TEST)
    oos["cusum"] = r_cusum.summary()
    results["oos_scans"] = oos

    n_configs = len(oos)
    # best by hit_rate
    best_name = max(oos, key=lambda kk: oos[kk]["hit_rate"])
    best = oos[best_name]
    results["n_oos_configs"] = n_configs
    results["best_oos"] = {"name": best_name, **best}

    # ── 2. recency-90 vs global paired difference per number, FDR ────────────
    # For each number: is its mean occupancy in the most-recent 90 draws
    # different from its global mean? Two-proportion z per number, then BH-FDR.
    occ = d.occ.astype(float)
    T = occ.shape[0]
    recent = occ[-90:]
    p_glob = occ.mean(axis=0)  # (80,)
    p_rec = recent.mean(axis=0)
    n_rec = recent.shape[0]
    # two-proportion test recent vs (global) — use binomial exact via normal approx
    se = np.sqrt(p_glob * (1 - p_glob) / n_rec)
    se[se == 0] = np.nan
    z = (p_rec - p_glob) / se
    pvals_rec = 2 * stats.norm.sf(np.abs(z))
    rej_rec = bh_fdr(np.nan_to_num(pvals_rec, nan=1.0), q=0.05)
    results["recent90_vs_global"] = {
        "n_numbers_tested": 80,
        "n_fdr_significant": int(rej_rec.sum()),
        "min_pval": float(np.nanmin(pvals_rec)),
        "drifting_numbers_1based": (np.where(rej_rec)[0] + 1).tolist(),
    }

    # ── 3. per-number linear trend (slope of occupancy over time), FDR ──────
    x = np.arange(T, dtype=float)
    x = (x - x.mean()) / x.std()
    slopes = np.zeros(80)
    pvals_trend = np.ones(80)
    for n in range(80):
        y = occ[:, n]
        res = stats.linregress(x, y)
        slopes[n] = res.slope
        pvals_trend[n] = res.pvalue
    rej_trend = bh_fdr(pvals_trend, q=0.05)
    results["linear_trend"] = {
        "n_numbers_tested": 80,
        "n_fdr_significant": int(rej_trend.sum()),
        "min_pval": float(np.nanmin(pvals_trend)),
        "max_abs_slope": float(np.abs(slopes).max()),
        "trending_numbers_1based": (np.where(rej_trend)[0] + 1).tolist(),
    }

    # ── 4. permutation null on the BEST OOS config ──────────────────────────
    # Observed statistic = OOS mean hit-rate of best config. Null = same
    # walk-forward on time-shuffled history (destroys any drift/recency
    # structure while preserving each draw + marginal freq).
    score_map = {
        **{f"roll_{w}": make_rolling(w) for w in WINDOWS},
        **{f"ewma_{lam}": make_ewma(lam) for lam in DECAYS},
        "cusum": cusum_score,
    }
    best_fn = score_map[best_name]
    observed = best["hit_rate"]

    def null_sampler(rng: np.random.Generator) -> float:
        shuffled = time_shuffle(d.occ, rng)
        from harness import Draws

        ds = Draws(occ=shuffled, issues=d.issues, dates=d.dates)
        r = walk_forward_topk(ds, best_fn, k=K, n_test=N_TEST)
        return r.hit_rate

    perm_p = permutation_pvalue(observed, null_sampler, n_perm=1000, tail="greater")
    results["permutation_best"] = {
        "config": best_name,
        "observed_hit_rate": observed,
        "n_perm": 1000,
        "permutation_p": perm_p,
    }

    # ── verdict ─────────────────────────────────────────────────────────────
    fdr_sig = bool(rej_rec.sum() > 0 or rej_trend.sum() > 0)
    perm_sig = perm_p < 0.05
    real_signal = fdr_sig and perm_sig
    exploitable = real_signal and best["ci_lo"] > RANDOM_HIT_RATE
    # also flag if any OOS config has CI_lo>0.25 regardless (pure OOS evidence)
    any_oos_beats = any(v["beats_random"] for v in oos.values())

    if exploitable or (any_oos_beats and perm_sig):
        verdict = "real_signal"
    else:
        verdict = "noise"
    results["verdict"] = verdict
    results["fdr_significant"] = fdr_sig
    results["permutation_significant"] = perm_sig
    results["exploitable"] = bool(exploitable or (any_oos_beats and perm_sig))
    results["any_oos_ci_lo_beats_random"] = bool(any_oos_beats)
    results["n_comparisons"] = n_configs + 80 + 80  # oos configs + 2 FDR families

    return results


if __name__ == "__main__":
    out = main()
    art = HERE / "m_drift_recency_result.json"
    art.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    print(f"\nartifact: {art}")
