"""E101 — SET-LEVEL memory / echo.

Question: does the WHOLE draw set at time t echo (or anti-echo) the set
drawn k steps earlier, beyond what per-number marginals already imply?

Tests
-----
1. Jaccard(draw_t, draw_{t-k}) for k=1..30. Observed mean Jaccard vs a
   time_shuffle null (which destroys temporal order but keeps every draw
   set intact, so per-number marginals are preserved). FDR over the 30 lags.
2. Repeat-count R_k = |draw_t ∩ draw_{t-k}| vs the hypergeometric
   expectation (20 drawn from 80, overlap with a fixed size-20 set ~
   Hypergeom(80,20,20), mean = 20*20/80 = 5.0). Also vs time_shuffle null.
3. ACID TEST: causal score_fn favouring (echo) and avoiding (anti-echo)
   numbers from recent draws -> walk_forward_topk(n_test=60), bootstrap CI.

All per-number marginals are 0.25 (verified). The hypergeometric / time_shuffle
nulls hold marginals fixed, so any deviation is genuine SET-level structure.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from harness import (  # noqa: E402
    DRAW_SIZE,
    N_NUMS,
    RANDOM_HIT_RATE,
    bh_fdr,
    load_draws,
    time_shuffle,
    walk_forward_topk,
)

MAX_LAG = 30
N_PERM = 2000
RNG_SEED = 7


def jaccard_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Row-wise Jaccard between two boolean (m,80) arrays."""
    inter = (a & b).sum(axis=1)
    union = (a | b).sum(axis=1)
    return inter / union


def overlap_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Row-wise intersection size between two boolean (m,80) arrays."""
    return (a & b).sum(axis=1)


def lag_stats(occ: np.ndarray, k: int) -> tuple[float, float]:
    """Mean Jaccard and mean overlap between draw_t and draw_{t-k}."""
    a = occ[k:]
    b = occ[:-k]
    return float(jaccard_rows(a, b).mean()), float(overlap_rows(a, b).mean())


def main() -> dict:
    d = load_draws()
    occ = d.occ
    T = d.T
    rng = np.random.default_rng(RNG_SEED)

    # ── 1 & 2: observed lag stats ──────────────────────────────────────────
    obs_jac = np.empty(MAX_LAG)
    obs_ov = np.empty(MAX_LAG)
    for k in range(1, MAX_LAG + 1):
        obs_jac[k - 1], obs_ov[k - 1] = lag_stats(occ, k)

    hyper_mean = DRAW_SIZE * DRAW_SIZE / N_NUMS  # 5.0
    # hypergeometric variance for overlap of two independent size-20 sets
    Npop, Kdraw, ndraw = N_NUMS, DRAW_SIZE, DRAW_SIZE
    hyper_var = (
        ndraw * (Kdraw / Npop) * ((Npop - Kdraw) / Npop) * ((Npop - ndraw) / (Npop - 1))
    )
    hyper_sd = np.sqrt(hyper_var)

    # ── time_shuffle null distribution for each lag ────────────────────────
    # Under time_shuffle, draw order is permuted -> draw_t and draw_{t-k}
    # become independent draws (marginals preserved). Build null distribution
    # of mean Jaccard / mean overlap per lag.
    null_jac = np.empty((N_PERM, MAX_LAG))
    null_ov = np.empty((N_PERM, MAX_LAG))
    for p in range(N_PERM):
        sh = time_shuffle(occ, rng)
        for k in range(1, MAX_LAG + 1):
            j, o = lag_stats(sh, k)
            null_jac[p, k - 1] = j
            null_ov[p, k - 1] = o

    # permutation p-values (two-sided: echo could be + or -)
    p_jac = np.empty(MAX_LAG)
    p_ov = np.empty(MAX_LAG)
    for k in range(MAX_LAG):
        nd = null_jac[:, k]
        center = nd.mean()
        c = int((np.abs(nd - center) >= abs(obs_jac[k] - center)).sum())
        p_jac[k] = (c + 1) / (N_PERM + 1)
        nd2 = null_ov[:, k]
        center2 = nd2.mean()
        c2 = int((np.abs(nd2 - center2) >= abs(obs_ov[k] - center2)).sum())
        p_ov[k] = (c2 + 1) / (N_PERM + 1)

    fdr_jac = bh_fdr(p_jac, q=0.05)
    fdr_ov = bh_fdr(p_ov, q=0.05)

    null_jac_mean = null_jac.mean(axis=0)
    null_ov_mean = null_ov.mean(axis=0)

    lag_table = []
    for k in range(MAX_LAG):
        lag_table.append(
            {
                "lag": k + 1,
                "obs_jaccard": round(obs_jac[k], 5),
                "null_jaccard": round(null_jac_mean[k], 5),
                "p_jaccard": round(float(p_jac[k]), 4),
                "fdr_jaccard": bool(fdr_jac[k]),
                "obs_overlap": round(obs_ov[k], 4),
                "null_overlap": round(null_ov_mean[k], 4),
                "overlap_z_vs_hyper": round((obs_ov[k] - hyper_mean) / hyper_sd, 3),
                "p_overlap": round(float(p_ov[k]), 4),
                "fdr_overlap": bool(fdr_ov[k]),
            }
        )

    # ── 3: ACID TEST — causal echo / anti-echo score_fn ────────────────────
    # Echo: favour numbers that appeared in the last L draws (weighted recency).
    # Anti-echo: avoid them. Both strictly use occ[:t].
    def make_echo(L: int, sign: float):
        def fn(hist: np.ndarray, t: int) -> np.ndarray:
            recent = hist[-L:]
            # recency weights: most recent draw heaviest
            w = np.linspace(1.0, 2.0, recent.shape[0]) if recent.shape[0] else None
            if recent.shape[0] == 0:
                return np.zeros(N_NUMS)
            score = (recent * w[:, None]).sum(axis=0)
            return sign * score.astype(float)

        return fn

    acid = {}
    for L in (1, 3, 5, 10, 20):
        for sign, name in ((1.0, "echo"), (-1.0, "anti_echo")):
            res = walk_forward_topk(d, make_echo(L, sign), k=DRAW_SIZE, n_test=60)
            acid[f"{name}_L{L}"] = res.summary()

    # extra: pure "repeat from exactly k-ago" score (single lag, echo)
    def make_lag_echo(k: int, sign: float):
        def fn(hist: np.ndarray, t: int) -> np.ndarray:
            if hist.shape[0] < k:
                return np.zeros(N_NUMS)
            return sign * hist[-k].astype(float)

        return fn

    for k in (1, 2, 7):
        for sign, name in ((1.0, "echo"), (-1.0, "anti_echo")):
            res = walk_forward_topk(d, make_lag_echo(k, sign), k=DRAW_SIZE, n_test=60)
            acid[f"lag{k}_{name}"] = res.summary()

    # ── verdict logic ──────────────────────────────────────────────────────
    any_fdr = bool(fdr_jac.any() or fdr_ov.any())
    # best acid OOS by ci_lo
    best_name = max(acid, key=lambda kk: acid[kk]["ci_lo"])
    best = acid[best_name]
    exploitable = bool(best["ci_lo"] > RANDOM_HIT_RATE)

    # permutation p on the single strongest lag (lag-1 jaccard) for headline
    k0 = 0  # lag 1
    p_lag1 = float(p_jac[k0])

    if any_fdr and min(p_jac.min(), p_ov.min()) < 0.05:
        verdict = "real_signal" if not exploitable else "real_signal"
    else:
        verdict = "noise"
    # exploitable overrides only matters for the boolean; verdict stays real/noise
    if not any_fdr:
        verdict = "noise"

    artifact = {
        "dimension": "set echo",
        "T": T,
        "n_lags_tested": MAX_LAG,
        "n_comparisons": 2 * MAX_LAG,  # jaccard + overlap over 30 lags
        "n_perm": N_PERM,
        "hyper_overlap_mean": hyper_mean,
        "hyper_overlap_sd": round(float(hyper_sd), 4),
        "lag_table": lag_table,
        "any_fdr_significant": any_fdr,
        "min_p_jaccard": round(float(p_jac.min()), 4),
        "min_p_overlap": round(float(p_ov.min()), 4),
        "lag1_jaccard_obs": round(float(obs_jac[0]), 5),
        "lag1_jaccard_null": round(float(null_jac_mean[0]), 5),
        "lag1_jaccard_p": round(p_lag1, 4),
        "acid_test": acid,
        "best_acid_name": best_name,
        "best_acid_ci_lo": best["ci_lo"],
        "best_acid_hit_rate": best["hit_rate"],
        "exploitable": exploitable,
        "verdict": verdict,
    }

    out = Path(__file__).resolve().parent / "set_echo_result.json"
    out.write_text(json.dumps(artifact, indent=2))
    artifact["artifact_path"] = str(out)
    return artifact


if __name__ == "__main__":
    a = main()
    print(json.dumps({k: v for k, v in a.items() if k != "lag_table"}, indent=2))
    print("\nFDR-significant lags (jaccard):")
    for row in a["lag_table"]:
        if row["fdr_jaccard"] or row["fdr_overlap"]:
            print(row)
    print("\nlag1..5 detail:")
    for row in a["lag_table"][:5]:
        print(row)
