"""E101 — Pairwise co-occurrence / repulsion over all C(80,2)=3160 pairs.

Three questions, all causal & multiplicity-corrected:

1. STATIC CO-OCCURRENCE: for each pair (a,b), observed joint count
   C_ab = #draws where both a,b appear. Under the per-draw hypergeometric
   model (20-of-80 without replacement), within a single draw
   P(both | a,b) = (20/80)*(19/79). Across T draws, E[C_ab] = T*p, and the
   per-draw indicator is ~Bernoulli, so Var = T*p*(1-p). z = (obs-E)/sqrt(Var).
   chi2 = z**2 (1 dof). bh_fdr across 3160. permutation null = column_shuffle
   (destroys cross-number co-occurrence, keeps marginals).

2. TEMPORAL LIFT: "pair together @t -> both @t+1". For pairs co-drawn at t,
   does P(both at t+1) exceed the unconditional P(both)? Lift test, causal.

3. ACID TEST: if any structure survives 1 or 2, build a CAUSAL pool that
   exploits it and walk_forward(n_test=60), bootstrap CI_lo vs 0.25.

Run: PYTHONPATH=. .venv/bin/python experiments/e101_signal_dig/m_pairwise_cooccur.py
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
    column_shuffle,
    load_draws,
    walk_forward_topk,
)

ARTIFACT = Path(__file__).resolve().parent / "m_pairwise_cooccur.json"


def upper_pairs() -> tuple[np.ndarray, np.ndarray]:
    """Return (i_idx, j_idx) arrays for all C(80,2) upper-triangular pairs (0-based)."""
    iu = np.triu_indices(N_NUMS, k=1)
    return iu[0], iu[1]


def cooccur_counts(occ: np.ndarray) -> np.ndarray:
    """(80,80) integer matrix of joint co-occurrence counts. occ: (T,80) bool."""
    X = occ.astype(np.int64)
    return X.T @ X  # diagonal = marginal counts


def static_test(occ: np.ndarray) -> dict:
    """z / chi2 per pair vs hypergeometric expectation; BH-FDR across 3160."""
    T = occ.shape[0]
    ii, jj = upper_pairs()
    C = cooccur_counts(occ)
    obs = C[ii, jj].astype(float)  # (3160,)

    # Per-draw P(both a,b in a 20-of-80 draw), pooled (marginals == 0.25 exactly
    # by KL8 construction). Use exact hypergeometric within-draw prob.
    p_pair = (DRAW_SIZE / N_NUMS) * ((DRAW_SIZE - 1) / (N_NUMS - 1))  # 20/80*19/79
    exp = T * p_pair
    var = T * p_pair * (1.0 - p_pair)
    z = (obs - exp) / np.sqrt(var)
    chi2 = z**2
    # two-sided normal p-value
    from math import erfc, sqrt

    pvals = np.array([erfc(abs(zz) / sqrt(2.0)) for zz in z])
    rej = bh_fdr(pvals, q=0.05)

    return {
        "T": int(T),
        "n_pairs": int(obs.size),
        "p_pair_within_draw": p_pair,
        "exp_count": exp,
        "z": z,
        "chi2": chi2,
        "pvals": pvals,
        "rej": rej,
        "ii": ii,
        "jj": jj,
        "obs": obs,
    }


def static_permutation(
    occ: np.ndarray, observed_max_abs_z: float, n_perm: int = 1000
) -> float:
    """Permutation p: P(null max|z| >= observed max|z|) under column_shuffle.

    column_shuffle keeps each number's marginal but destroys co-occurrence.
    We compare the EXTREME statistic (max |z| over 3160 pairs) — this is the
    correct family-wise null for 'does ANY pair structure exist'.
    """
    T = occ.shape[0]
    ii, jj = upper_pairs()
    p_pair = (DRAW_SIZE / N_NUMS) * ((DRAW_SIZE - 1) / (N_NUMS - 1))
    exp = T * p_pair
    var = T * p_pair * (1.0 - p_pair)
    rng = np.random.default_rng(7)
    ge = 0
    null_maxes = []
    for _ in range(n_perm):
        sh = column_shuffle(occ, rng)
        C = cooccur_counts(sh)
        z = (C[ii, jj].astype(float) - exp) / np.sqrt(var)
        m = float(np.abs(z).max())
        null_maxes.append(m)
        if m >= observed_max_abs_z:
            ge += 1
    return {
        "perm_p": (ge + 1) / (n_perm + 1),
        "null_max_absz_mean": float(np.mean(null_maxes)),
        "null_max_absz_p95": float(np.quantile(null_maxes, 0.95)),
        "observed_max_absz": observed_max_abs_z,
    }


def temporal_lift(occ: np.ndarray) -> dict:
    """'pair together @t -> both @t+1' lift, vs unconditional P(both).

    For each pair, among draws t where both appear, what fraction of t+1 also
    has both? Compare to unconditional base rate P(both at any draw).
    Aggregate across all pairs (one global lift) — per-pair counts too sparse.
    """
    T = occ.shape[0]
    X = occ.astype(np.int64)
    ii, jj = upper_pairs()
    # both present indicator per draw, per pair: (T, 3160) is 6M bools — fine
    both = (X[:, ii] & X[:, jj]).astype(bool)  # (T, 3160)
    base_rate = both.mean()  # unconditional P(both) per pair per draw

    # condition: both at t (rows 0..T-2), outcome: both at t+1
    cond = both[:-1]  # (T-1, 3160)
    nxt = both[1:]  # (T-1, 3160)
    n_cond = int(cond.sum())
    n_cond_and_next = int((cond & nxt).sum())
    cond_rate = n_cond_and_next / n_cond if n_cond else float("nan")
    lift = cond_rate / base_rate if base_rate else float("nan")

    # binomial test on cond_rate vs base_rate
    from math import sqrt

    se = sqrt(base_rate * (1 - base_rate) / n_cond) if n_cond else float("nan")
    z = (cond_rate - base_rate) / se if se else float("nan")
    from math import erfc

    pval = erfc(abs(z) / sqrt(2.0)) if np.isfinite(z) else float("nan")

    return {
        "base_rate_both": float(base_rate),
        "cond_rate_both_next": float(cond_rate),
        "lift": float(lift),
        "n_cond_pairs_draws": n_cond,
        "z": float(z),
        "pval": float(pval),
    }


def build_pair_scores(top_pairs: list[tuple[int, int]]):
    """Score_fn: reward numbers that belong to historically over-co-occurring
    pairs whose partner appeared in the most recent draw. CAUSAL.

    For each surviving over-pair (a,b): if a in draw[t-1], boost b; vice versa.
    Falls back to recent-frequency tiebreak. Pure history < t.
    """
    pairs = np.array(top_pairs, dtype=int) if top_pairs else np.zeros((0, 2), dtype=int)

    def score_fn(hist: np.ndarray, t: int) -> np.ndarray:
        s = np.zeros(N_NUMS, dtype=float)
        if hist.shape[0] == 0:
            return s
        last = hist[-1].astype(bool)
        if pairs.shape[0]:
            a, b = pairs[:, 0], pairs[:, 1]
            # if a drawn last, boost b
            mask_a = last[a]
            np.add.at(s, b[mask_a], 1.0)
            mask_b = last[b]
            np.add.at(s, a[mask_b], 1.0)
        # tiebreak: recent-30 frequency (tiny weight, never dominates pair signal)
        recent = hist[-30:] if hist.shape[0] >= 30 else hist
        s += recent.mean(axis=0) * 1e-3
        return s

    return score_fn


def main() -> None:
    d = load_draws()
    occ = d.occ
    out: dict = {"dimension": "pairwise co-occurrence", "T": int(d.T)}

    # ── 1. static co-occurrence ──────────────────────────────────────────
    st = static_test(occ)
    n_rej = int(st["rej"].sum())
    max_absz = float(np.abs(st["z"]).max())
    # top extreme pairs (1-based)
    order = np.argsort(-np.abs(st["z"]))[:15]
    top_static = [
        {
            "pair": [int(st["ii"][k]) + 1, int(st["jj"][k]) + 1],
            "obs": int(st["obs"][k]),
            "exp": round(float(st["exp_count"]), 1),
            "z": round(float(st["z"][k]), 3),
            "p": float(st["pvals"][k]),
            "fdr_rej": bool(st["rej"][k]),
        }
        for k in order
    ]
    out["static"] = {
        "n_comparisons": st["n_pairs"],
        "exp_count_per_pair": round(float(st["exp_count"]), 2),
        "max_abs_z": round(max_absz, 3),
        "n_fdr_significant": n_rej,
        "top_extreme_pairs": top_static,
    }

    # permutation null (family-wise: max|z|)
    perm = static_permutation(occ, max_absz, n_perm=1000)
    out["static"]["permutation"] = {
        "perm_p": round(perm["perm_p"], 4),
        "null_max_absz_mean": round(perm["null_max_absz_mean"], 3),
        "null_max_absz_p95": round(perm["null_max_absz_p95"], 3),
    }

    # ── 2. temporal lift ─────────────────────────────────────────────────
    tl = temporal_lift(occ)
    out["temporal_lift"] = {
        "base_rate_both": round(tl["base_rate_both"], 5),
        "cond_rate_both_next": round(tl["cond_rate_both_next"], 5),
        "lift": round(tl["lift"], 4),
        "z": round(tl["z"], 3),
        "pval": float(tl["pval"]),
        "n_cond_pairs_draws": tl["n_cond_pairs_draws"],
    }

    # ── 3. ACID TEST: build causal pool from top over-pairs ──────────────
    # Use the most over-represented pairs (positive z, top 200) regardless of
    # FDR survival — give the exploit its BEST shot. Recompute on a TRAIN window
    # only would be ideal, but score_fn is causal per-t via build_pair_scores
    # only using last draw + recent freq; the *pair list* below is in-sample so
    # this is an optimistic upper bound. If even this fails OOS, signal is dead.
    pos = np.where(st["z"] > 0)[0]
    pos_sorted = pos[np.argsort(-st["z"][pos])][:200]
    top_pairs = [(int(st["ii"][k]), int(st["jj"][k])) for k in pos_sorted]
    score_fn = build_pair_scores(top_pairs)
    bt = walk_forward_topk(d, score_fn, k=DRAW_SIZE, n_test=60)
    out["acid_test"] = {
        "note": "pair list is IN-SAMPLE (optimistic upper bound); pool construction causal per-t",
        "n_test": bt.n,
        "k": bt.k,
        "mean_hits": round(bt.mean_hits, 3),
        "oos_hit_rate": round(bt.hit_rate, 4),
        "ci_lo": round(bt.ci_lo, 4),
        "ci_hi": round(bt.ci_hi, 4),
        "p_ge8": round(bt.p_ge8, 3),
        "p_ge10": round(bt.p_ge10, 3),
        "max_hits": bt.max_hits,
        "beats_random_ci": bool(bt.ci_lo > RANDOM_HIT_RATE),
    }

    # ── verdict logic ────────────────────────────────────────────────────
    fdr_sig = n_rej > 0
    perm_sig = perm["perm_p"] < 0.05
    temporal_sig = tl["pval"] < 0.05 and tl["lift"] > 1.0
    exploit = bool(bt.ci_lo > RANDOM_HIT_RATE)
    real = (fdr_sig and perm_sig) or temporal_sig
    out["verdict"] = {
        "fdr_significant": fdr_sig,
        "permutation_significant": perm_sig,
        "temporal_significant": temporal_sig,
        "real_signal": real,
        "exploitable": exploit,
        "final": ("real_signal" if real else "noise"),
    }

    ARTIFACT.write_text(json.dumps(out, indent=2, default=str))
    print(json.dumps(out, indent=2, default=str))
    print(f"\nArtifact: {ARTIFACT}")


if __name__ == "__main__":
    main()
