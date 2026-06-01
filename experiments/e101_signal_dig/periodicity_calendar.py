"""E101 — Periodicity & Calendar signal dig.

Tests, with strict causality + multiple-testing + permutation nulls:
  1. FFT per-number occupancy: dominant non-DC peak power vs time_shuffle null
     spectrum, FDR over 80 numbers.
  2. Day-of-week per-number frequency: chi2 (80x7), FDR over 80; explicit
     period-7 Fourier component power per number vs null.
  3. Holiday-gap effect: do draws immediately AFTER a date gap (>1 day) differ?
  4. ACID TEST: dow-conditioned causal score_fn, walk_forward(n_test=60),
     bootstrap CI on OOS hit-rate.

dimension = "periodicity/calendar"
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from harness import (  # noqa: E402
    N_NUMS,
    RANDOM_HIT_RATE,
    bh_fdr,
    load_draws,
    permutation_pvalue,
    walk_forward_topk,
)

ART = Path(__file__).resolve().parent / "periodicity_calendar.json"
RNG_SEED = 20260530


def fft_dominant_peak(series: np.ndarray) -> tuple[float, float]:
    """Return (dominant non-DC peak power, its frequency) of a 0/1 series.

    Power = |rfft|^2 normalized; DC (index 0) excluded.
    """
    x = series.astype(float) - series.mean()  # remove DC explicitly
    sp = np.abs(np.fft.rfft(x)) ** 2
    sp[0] = 0.0  # kill DC residue
    if sp.size <= 1:
        return 0.0, 0.0
    k = int(np.argmax(sp[1:])) + 1
    freqs = np.fft.rfftfreq(series.size)
    return float(sp[k]), float(freqs[k])


def fft_test(occ: np.ndarray, n_perm: int = 1000) -> dict:
    """Per-number FFT dominant-peak power vs time_shuffle null. FDR over 80.

    For each number we compute observed dominant non-DC peak power, then build a
    null by time-shuffling that number's series (destroys temporal order, keeps
    marginal frequency) n_perm times and recording each shuffle's dominant peak.
    p = fraction of null peaks >= observed.
    """
    rng = np.random.default_rng(RNG_SEED)
    T = occ.shape[0]
    pvals = np.empty(N_NUMS)
    obs_powers = np.empty(N_NUMS)
    obs_freqs = np.empty(N_NUMS)
    obs_periods = np.empty(N_NUMS)
    for n in range(N_NUMS):
        s = occ[:, n]
        obs, fr = fft_dominant_peak(s)
        obs_powers[n] = obs
        obs_freqs[n] = fr
        obs_periods[n] = (1.0 / fr) if fr > 0 else 0.0
        # null: dominant peak of shuffled series
        null = np.empty(n_perm)
        for j in range(n_perm):
            sh = s[rng.permutation(T)]
            null[j], _ = fft_dominant_peak(sh)
        pvals[n] = (int((null >= obs).sum()) + 1) / (n_perm + 1)
    rej = bh_fdr(pvals, q=0.05)
    return {
        "pvals": pvals.tolist(),
        "obs_powers": obs_powers.tolist(),
        "obs_dominant_period": obs_periods.tolist(),
        "n_fdr_significant": int(rej.sum()),
        "fdr_significant_numbers": (np.where(rej)[0] + 1).tolist(),
        "min_pval": float(pvals.min()),
        "n_comparisons": N_NUMS,
    }


def dow_test(occ: np.ndarray, dates: np.ndarray) -> dict:
    """Day-of-week per-number frequency: chi2 over 7 categories, FDR over 80.

    For each number, contingency = drawn vs not-drawn across 7 weekdays.
    Also explicit global period-7 chi2 across all numbers pooled, and a
    permutation null on the max single-number chi2 (shuffle dow labels).
    """
    dts = pd.to_datetime(dates)
    dow = dts.dayofweek.to_numpy()  # 0..6
    valid = dow >= 0
    dow = dow[valid]
    occv = occ[valid]
    dow_counts = np.array([(dow == k).sum() for k in range(7)], dtype=float)

    pvals = np.empty(N_NUMS)
    chi2s = np.empty(N_NUMS)
    dow_rates = np.empty((N_NUMS, 7))
    for n in range(N_NUMS):
        drawn = np.array([occv[dow == k, n].sum() for k in range(7)], dtype=float)
        dow_rates[n] = drawn / dow_counts
        notdrawn = dow_counts - drawn
        table = np.vstack([drawn, notdrawn])
        # guard against zero columns
        chi2, p, _, _ = stats.chi2_contingency(table)
        chi2s[n] = chi2
        pvals[n] = p
    rej = bh_fdr(pvals, q=0.05)

    # permutation null on MAX chi2 across numbers (shuffle dow labels jointly)
    rng = np.random.default_rng(RNG_SEED + 1)
    obs_max = float(chi2s.max())

    def null_sampler(r: np.random.Generator) -> float:
        perm = r.permutation(dow)
        mx = 0.0
        # vectorized chi2 per number is heavy; sample by recomputing for all
        for n in range(N_NUMS):
            drawn = np.array([occv[perm == k, n].sum() for k in range(7)], dtype=float)
            notdrawn = dow_counts - drawn
            exp_drawn = drawn.sum() * dow_counts / dow_counts.sum()
            exp_not = notdrawn.sum() * dow_counts / dow_counts.sum()
            with np.errstate(divide="ignore", invalid="ignore"):
                c = np.nansum((drawn - exp_drawn) ** 2 / exp_drawn) + np.nansum(
                    (notdrawn - exp_not) ** 2 / exp_not
                )
            if c > mx:
                mx = c
        return mx

    perm_p = permutation_pvalue(
        obs_max, null_sampler, n_perm=200, seed=RNG_SEED + 2, tail="greater"
    )

    return {
        "pvals": pvals.tolist(),
        "chi2s": chi2s.tolist(),
        "n_fdr_significant": int(rej.sum()),
        "fdr_significant_numbers": (np.where(rej)[0] + 1).tolist(),
        "min_pval": float(pvals.min()),
        "max_chi2": obs_max,
        "max_chi2_number": int(np.argmax(chi2s) + 1),
        "max_chi2_perm_p": perm_p,
        "dow_counts": dow_counts.tolist(),
        "n_comparisons": N_NUMS,
    }


def holiday_gap_test(occ: np.ndarray, dates: np.ndarray) -> dict:
    """Do draws immediately after a date gap (>1 day) differ from normal draws?

    Compare the distribution of per-number occupancy on post-gap draws vs
    non-post-gap draws. Test: for each number, is post-gap freq different?
    Also a global test: mean per-draw 'repeat-from-previous' overlap, post-gap
    vs normal (does a holiday break alter echo of the prior draw?).
    """
    dts = pd.to_datetime(dates)
    daydiff = dts.to_series().diff().dt.days.to_numpy()
    post_gap = np.zeros(occ.shape[0], dtype=bool)
    post_gap[1:] = daydiff[1:] > 1
    n_gap = int(post_gap.sum())

    # overlap with previous draw (echo) post-gap vs normal
    overlap = np.array(
        [int((occ[t] & occ[t - 1]).sum()) for t in range(1, occ.shape[0])]
    )
    pg = post_gap[1:]
    ov_gap = overlap[pg]
    ov_norm = overlap[~pg]
    # Mann-Whitney on overlap
    if ov_gap.size > 0:
        u, p_overlap = stats.mannwhitneyu(ov_gap, ov_norm, alternative="two-sided")
    else:
        p_overlap = float("nan")

    # per-number post-gap vs normal freq (chi2 / fisher), FDR over 80
    pvals = np.empty(N_NUMS)
    for n in range(N_NUMS):
        a = int(occ[post_gap, n].sum())
        b = n_gap - a
        c = int(occ[~post_gap, n].sum())
        dd = (occ.shape[0] - n_gap) - c
        table = np.array([[a, b], [c, dd]])
        _, pvals[n] = stats.fisher_exact(table)
    rej = bh_fdr(pvals, q=0.05)

    return {
        "n_post_gap_draws": n_gap,
        "echo_overlap_post_gap_mean": float(ov_gap.mean()) if ov_gap.size else None,
        "echo_overlap_normal_mean": float(ov_norm.mean()),
        "echo_overlap_mannwhitney_p": float(p_overlap),
        "per_number_min_pval": float(pvals.min()),
        "per_number_n_fdr_significant": int(rej.sum()),
        "n_comparisons": N_NUMS,
    }


def acid_test_dow(draws, n_test: int = 60) -> dict:
    """ACID TEST: dow-conditioned causal score_fn.

    For target draw t with weekday w, score each number by its historical
    occupancy frequency on weekday w using ONLY draws < t. Compare OOS
    walk-forward hit-rate to random 0.25.
    """
    dates = pd.to_datetime(draws.dates)
    dow_all = dates.dayofweek.to_numpy()

    def score_dow(hist_occ: np.ndarray, t: int) -> np.ndarray:
        w = dow_all[t]
        hist_dow = dow_all[: hist_occ.shape[0]]
        mask = hist_dow == w
        if mask.sum() < 5:  # not enough same-weekday history -> fall back to global
            return hist_occ.mean(axis=0)
        return hist_occ[mask].mean(axis=0)

    res = walk_forward_topk(draws, score_dow, k=20, n_test=n_test)

    # control: global frequency (no dow conditioning), same window
    def score_global(hist_occ: np.ndarray, t: int) -> np.ndarray:
        return hist_occ.mean(axis=0)

    res_ctrl = walk_forward_topk(draws, score_global, k=20, n_test=n_test)

    # permutation: shuffle dow labels -> does dow-conditioning still "help"?
    # Build a null distribution of the dow score_fn OOS mean hit-rate under
    # randomly permuted dow labels (destroys any real weekday structure).
    rng = np.random.default_rng(RNG_SEED + 3)
    obs_rate = res.hit_rate

    def null_sampler(r: np.random.Generator) -> float:
        perm = r.permutation(dow_all)

        def score_perm(hist_occ: np.ndarray, t: int) -> np.ndarray:
            w = perm[t]
            hd = perm[: hist_occ.shape[0]]
            mask = hd == w
            if mask.sum() < 5:
                return hist_occ.mean(axis=0)
            return hist_occ[mask].mean(axis=0)

        rr = walk_forward_topk(draws, score_perm, k=20, n_test=n_test)
        return rr.hit_rate

    perm_p = permutation_pvalue(
        obs_rate, null_sampler, n_perm=200, seed=RNG_SEED + 4, tail="greater"
    )

    return {
        "dow_conditioned": res.summary(),
        "global_freq_control": res_ctrl.summary(),
        "dow_vs_perm_dow_p": perm_p,
        "n_test": n_test,
    }


def main() -> None:
    d = load_draws()
    print(f"loaded {d.T} draws")

    print("running FFT test (80 numbers x 1000 perms)...")
    fft = fft_test(d.occ, n_perm=1000)
    print(
        f"  FFT FDR-significant: {fft['n_fdr_significant']}/80, min p={fft['min_pval']:.4f}"
    )

    print("running day-of-week chi2 test...")
    dow = dow_test(d.occ, d.dates)
    print(
        f"  DOW FDR-significant: {dow['n_fdr_significant']}/80, min p={dow['min_pval']:.4f}, "
        f"max-chi2 perm p={dow['max_chi2_perm_p']:.4f}"
    )

    print("running holiday-gap test...")
    gap = holiday_gap_test(d.occ, d.dates)
    print(
        f"  gap: n_post_gap={gap['n_post_gap_draws']}, echo MW p={gap['echo_overlap_mannwhitney_p']:.4f}, "
        f"per-number FDR-sig={gap['per_number_n_fdr_significant']}"
    )

    print("running ACID dow-conditioned walk-forward (n_test=60)...")
    acid = acid_test_dow(d, n_test=60)
    print(f"  dow-conditioned: {acid['dow_conditioned']}")
    print(f"  global control:  {acid['global_freq_control']}")
    print(f"  dow vs perm-dow p: {acid['dow_vs_perm_dow_p']:.4f}")

    # total comparisons across the whole dig
    total_comparisons = (
        fft["n_comparisons"] + dow["n_comparisons"] + gap["n_comparisons"] + 1
    )

    # verdict logic
    fft_real = fft["n_fdr_significant"] > 0
    dow_real = dow["n_fdr_significant"] > 0 and dow["max_chi2_perm_p"] < 0.05
    acid = acid
    acid_lo = acid["dow_conditioned"]["ci_lo"]
    acid_exploitable = acid_lo > RANDOM_HIT_RATE and acid["dow_vs_perm_dow_p"] < 0.05

    out = {
        "dimension": "periodicity/calendar",
        "n_draws": d.T,
        "target_issue": 2026140,
        "target_date": "2026-05-30",
        "target_dow": 5,
        "fft_test": fft,
        "dow_test": dow,
        "holiday_gap_test": gap,
        "acid_test": acid,
        "total_n_comparisons": total_comparisons,
        "fft_real_signal": bool(fft_real),
        "dow_real_signal": bool(dow_real),
        "acid_exploitable": bool(acid_exploitable),
    }
    ART.write_text(json.dumps(out, indent=2))
    print(f"\nartifact -> {ART}")


if __name__ == "__main__":
    main()
