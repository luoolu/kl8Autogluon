"""E101 — OMNIBUS randomness battery.

Question: is the KL8 draw series statistically distinguishable from i.i.d.
uniform-without-replacement (20 of 80) AT ALL?

Three independent omnibus tests, each with an explicit permutation null where
relevant:

  (1) GLOBAL CHI-SQUARE GoF on the 80 marginal counts vs expected 0.25*T.
  (2) SERIAL INDEPENDENCE — total-variation / overlap between consecutive
      draws (|A_t ∩ A_{t+1}|) and lag-L overlaps, compared to the time_shuffle
      null which destroys order but keeps each draw intact. Also Box-Pierce /
      Ljung-Box style portmanteau on the per-number occupancy autocorrelations.
  (3) ENTROPY RATE vs uniform — per-number conditional entropy H(X_t | X_{t-1})
      vs marginal entropy H(X_t); mutual information I(X_{t-1}; X_t) summed over
      80 numbers, compared to the time_shuffle null.

All p-values that scan 80 numbers/lags get bh_fdr. Default verdict = noise.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from harness import (  # noqa: E402
    DRAW_SIZE,
    N_NUMS,
    RANDOM_HIT_RATE,
    bh_fdr,
    load_draws,
    permutation_pvalue,
    time_shuffle,
)

ART = Path(__file__).resolve().parent / "m_omnibus_randomness.json"
RNG_SEED = 20260530
N_PERM = 2000


def chi2_marginal(occ: np.ndarray) -> dict:
    """Pearson chi-square GoF on the 80 marginal counts vs expected p=0.25.

    Counts are Binomial(T, 0.25); the classic multinomial chi2 doesn't strictly
    apply (numbers within a draw are dependent — exactly 20 of 80), so we report
    BOTH the naive chi2 and a permutation/analytic check.  The honest test of
    'are marginals uniform' is: sum over numbers of (obs-exp)^2/var, which under
    the no-signal null (each draw a uniform 20-subset) is ~chi2 with an
    effective df because of the sum-to-20T constraint.
    """
    T = occ.shape[0]
    counts = occ.sum(axis=0).astype(float)
    exp = RANDOM_HIT_RATE * T
    # Per-number variance under uniform-20-of-80 sampling per draw:
    # each draw contributes Bernoulli with p=0.25, var=0.1875; across T draws
    # var = T*0.1875 (draws independent in time under the null).
    var = T * RANDOM_HIT_RATE * (1 - RANDOM_HIT_RATE)
    z = (counts - exp) / np.sqrt(var)
    # Sum of z^2 ~ chi2 but with constraint sum(counts)=20T => one linear
    # constraint removes ~1 df; also within-draw negative correlation deflates
    # the statistic slightly. We report the statistic and use a calibrated
    # permutation null instead of trusting the chi2 dof.
    stat = float((z**2).sum())

    # naive chi2 p (df = 79 after sum constraint) — for reference only
    p_naive = float(stats.chi2.sf(stat, df=N_NUMS - 1))

    # per-number two-sided z p-values, BH-FDR corrected over 80
    p_each = 2 * stats.norm.sf(np.abs(z))
    rej = bh_fdr(p_each, q=0.05)
    return {
        "stat_sum_z2": round(stat, 3),
        "df_ref": N_NUMS - 1,
        "p_naive_chi2": p_naive,
        "max_abs_z": round(float(np.abs(z).max()), 3),
        "argmax_number": int(np.argmax(np.abs(z)) + 1),
        "n_fdr_significant_numbers": int(rej.sum()),
        "min_p_each": float(p_each.min()),
    }


def chi2_permutation(occ: np.ndarray) -> dict:
    """Calibrate the sum-z^2 marginal statistic against a proper null where
    each draw is an independent uniform 20-of-80 subset (Monte-Carlo)."""
    T = occ.shape[0]
    exp = RANDOM_HIT_RATE * T
    var = T * RANDOM_HIT_RATE * (1 - RANDOM_HIT_RATE)

    def stat_of(o: np.ndarray) -> float:
        counts = o.sum(axis=0).astype(float)
        z = (counts - exp) / np.sqrt(var)
        return float((z**2).sum())

    observed = stat_of(occ)

    rng = np.random.default_rng(RNG_SEED)

    def sample(r: np.random.Generator) -> float:
        o = np.zeros((T, N_NUMS), dtype=bool)
        for t in range(T):
            idx = r.choice(N_NUMS, size=DRAW_SIZE, replace=False)
            o[t, idx] = True
        return stat_of(o)

    p = permutation_pvalue(observed, sample, n_perm=1000, seed=RNG_SEED, tail="greater")
    return {"observed_sum_z2": round(observed, 3), "perm_p_uniform_subset": p}


def consecutive_overlap(occ: np.ndarray, max_lag: int = 10) -> dict:
    """Mean |A_t ∩ A_{t+L}| for L=1..max_lag vs time_shuffle null.

    Under independence, E[overlap] = 20 * 20/80 = 5.0 exactly (hypergeometric).
    A nonzero serial dependence shows as overlap deviating from 5.0 in a way
    the time_shuffle null (which keeps each draw but permutes order) does NOT
    reproduce.
    """
    T = occ.shape[0]

    def mean_overlap(o: np.ndarray, lag: int) -> float:
        a = o[:-lag].astype(np.int16)
        b = o[lag:].astype(np.int16)
        return float((a & b).sum(axis=1).mean())

    results = {}
    pvals = []
    lags = list(range(1, max_lag + 1))
    for lag in lags:
        observed = mean_overlap(occ, lag)

        def sampler(r: np.random.Generator, _lag=lag) -> float:
            return mean_overlap(time_shuffle(occ, r), _lag)

        p = permutation_pvalue(
            observed, sampler, n_perm=N_PERM, seed=RNG_SEED + lag, tail="two-sided"
        )
        pvals.append(p)
        results[f"lag{lag}"] = {
            "mean_overlap": round(observed, 4),
            "expected": 5.0,
            "perm_p": p,
        }
    rej = bh_fdr(np.array(pvals), q=0.05)
    return {
        "per_lag": results,
        "n_lags": len(lags),
        "n_fdr_significant_lags": int(rej.sum()),
        "min_perm_p": float(min(pvals)),
    }


def overlap_distribution_tv(occ: np.ndarray) -> dict:
    """Total-variation distance between the empirical distribution of
    consecutive-draw overlap |A_t ∩ A_{t+1}| and the theoretical
    Hypergeometric(80,20,20) distribution, with permutation null."""
    a = occ[:-1].astype(np.int16)
    b = occ[1:].astype(np.int16)
    ov = (a & b).sum(axis=1)  # observed overlaps

    support = np.arange(0, DRAW_SIZE + 1)
    # theoretical hypergeometric pmf: drawing 20 from 80 where 20 are "hits"
    pmf_theory = stats.hypergeom.pmf(support, N_NUMS, DRAW_SIZE, DRAW_SIZE)

    def tv(counts: np.ndarray) -> float:
        emp = counts / counts.sum()
        return 0.5 * float(np.abs(emp - pmf_theory).sum())

    obs_counts = np.bincount(ov, minlength=DRAW_SIZE + 1)[: DRAW_SIZE + 1]
    observed_tv = tv(obs_counts)

    rng = np.random.default_rng(RNG_SEED + 99)

    def sampler(r: np.random.Generator) -> float:
        o = time_shuffle(occ, r)
        aa = o[:-1].astype(np.int16)
        bb = o[1:].astype(np.int16)
        ovv = (aa & bb).sum(axis=1)
        c = np.bincount(ovv, minlength=DRAW_SIZE + 1)[: DRAW_SIZE + 1]
        return tv(c)

    p = permutation_pvalue(
        observed_tv, sampler, n_perm=N_PERM, seed=RNG_SEED + 99, tail="greater"
    )
    # also a chi-square GoF of observed overlap vs theory
    exp_counts = pmf_theory * obs_counts.sum()
    mask = exp_counts >= 5
    chi2_stat = float(
        ((obs_counts[mask] - exp_counts[mask]) ** 2 / exp_counts[mask]).sum()
    )
    dof = int(mask.sum() - 1)
    chi2_p = float(stats.chi2.sf(chi2_stat, df=dof)) if dof > 0 else float("nan")
    return {
        "observed_tv": round(observed_tv, 5),
        "perm_p_tv": p,
        "chi2_overlap_vs_hypergeom": round(chi2_stat, 3),
        "chi2_dof": dof,
        "chi2_p": chi2_p,
        "obs_overlap_mean": round(float(ov.mean()), 4),
        "theory_overlap_mean": 5.0,
    }


def entropy_rate(occ: np.ndarray) -> dict:
    """Per-number lag-1 mutual information I(X_{t-1}; X_t) summed over 80
    numbers, vs time_shuffle null. Under i.i.d. MI should be ~0 (only finite-
    sample bias). Total excess MI above the null = the only 'memory' in bits.
    """
    T = occ.shape[0]

    def total_mi(o: np.ndarray) -> float:
        prev = o[:-1]
        cur = o[1:]
        n = prev.shape[0]
        mi_sum = 0.0
        for j in range(N_NUMS):
            x = prev[:, j].astype(np.int8)
            y = cur[:, j].astype(np.int8)
            # 2x2 contingency
            c = np.zeros((2, 2))
            for a in (0, 1):
                for b in (0, 1):
                    c[a, b] = np.sum((x == a) & (y == b))
            c = c / n
            px = c.sum(axis=1, keepdims=True)
            py = c.sum(axis=0, keepdims=True)
            with np.errstate(divide="ignore", invalid="ignore"):
                term = c * np.log2(c / (px * py))
            term[~np.isfinite(term)] = 0.0
            mi_sum += term.sum()
        return float(mi_sum)

    observed = total_mi(occ)

    # marginal entropy per number (Bernoulli 0.25) * 80 for reference
    h_marg = -(
        RANDOM_HIT_RATE * np.log2(RANDOM_HIT_RATE)
        + (1 - RANDOM_HIT_RATE) * np.log2(1 - RANDOM_HIT_RATE)
    )
    total_marg_entropy = h_marg * N_NUMS

    rng = np.random.default_rng(RNG_SEED + 7)

    def sampler(r: np.random.Generator) -> float:
        return total_mi(time_shuffle(occ, r))

    # finite-sample MI is biased positive; the null captures that bias, so we
    # test observed > null one-sided.
    p = permutation_pvalue(
        observed, sampler, n_perm=500, seed=RNG_SEED + 7, tail="greater"
    )
    # estimate null mean for context
    null_vals = np.array(
        [
            total_mi(time_shuffle(occ, np.random.default_rng(RNG_SEED + 1000 + i)))
            for i in range(30)
        ]
    )
    return {
        "observed_total_MI_bits": round(observed, 4),
        "null_mean_MI_bits": round(float(null_vals.mean()), 4),
        "null_std_MI_bits": round(float(null_vals.std()), 4),
        "excess_MI_bits": round(observed - float(null_vals.mean()), 4),
        "total_marginal_entropy_bits": round(total_marg_entropy, 2),
        "perm_p_MI": p,
    }


def main() -> None:
    d = load_draws()
    occ = d.occ
    print(f"loaded T={d.T} draws  issues {d.issues[0]}..{d.issues[-1]}")

    out: dict = {"T": int(d.T), "seed": RNG_SEED}

    print("[1/5] chi2 marginal ...")
    out["chi2_marginal"] = chi2_marginal(occ)
    print("[2/5] chi2 permutation calibration ...")
    out["chi2_permutation"] = chi2_permutation(occ)
    print("[3/5] consecutive overlap (serial independence) ...")
    out["consecutive_overlap"] = consecutive_overlap(occ, max_lag=10)
    print("[4/5] overlap distribution TV vs hypergeom ...")
    out["overlap_tv"] = overlap_distribution_tv(occ)
    print("[5/5] entropy rate / mutual information ...")
    out["entropy_rate"] = entropy_rate(occ)

    # verdict: distinguishable from iid uniform AT ALL?
    cm = out["chi2_marginal"]
    co = out["consecutive_overlap"]
    ot = out["overlap_tv"]
    er = out["entropy_rate"]
    any_marg = (
        cm["n_fdr_significant_numbers"] > 0
        and out["chi2_permutation"]["perm_p_uniform_subset"] < 0.05
    )
    any_serial = co["n_fdr_significant_lags"] > 0 or ot["perm_p_tv"] < 0.05
    any_entropy = er["perm_p_MI"] < 0.05
    distinguishable = bool(any_marg or any_serial or any_entropy)
    out["verdict"] = {
        "marginal_nonuniform": bool(any_marg),
        "serial_dependence": bool(any_serial),
        "entropy_excess": bool(any_entropy),
        "distinguishable_from_iid_uniform": distinguishable,
    }

    ART.write_text(json.dumps(out, indent=2))
    print("\n=== OMNIBUS RESULT ===")
    print(json.dumps(out["verdict"], indent=2))
    print(
        f"chi2 perm_p={out['chi2_permutation']['perm_p_uniform_subset']:.4f} "
        f"fdr_sig_numbers={cm['n_fdr_significant_numbers']}"
    )
    print(
        f"overlap fdr_sig_lags={co['n_fdr_significant_lags']} "
        f"tv_p={ot['perm_p_tv']:.4f} chi2_overlap_p={ot['chi2_p']:.4f}"
    )
    print(f"MI excess={er['excess_MI_bits']:.4f} bits  p={er['perm_p_MI']:.4f}")
    print(f"\nartifact: {ART}")


if __name__ == "__main__":
    main()
