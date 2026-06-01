"""E101 — Per-number HOT-STREAK / higher-order Markov (mirror of overdue).

E101's temporal_overdue probed the *anti-persistence* / overdue side (how long
since a number was last drawn). This is the untested mirror: **persistence /
hot-streak / higher-order Markov**.

Three questions, per number n (causal — all stats from history only):

  1. Lag-1 Markov:  P(drawn@t | drawn@t-1)  vs marginal P(drawn) = 0.25.
     A "hot hand" => P(.|prev hit) > 0.25; "anti-persist" => < 0.25.
  2. Lag-2 Markov:  P(drawn@t | drawn@t-1 & drawn@t-2)  — does a 2-run predict
     continuation beyond what lag-1 already says?
  3. Streak-length hazard: among current runs of length L (drawn in the last L
     consecutive draws), what is P(continue to L+1)? A monotone-increasing
     hazard = genuine hot streak; flat = memoryless Bernoulli.

Rigor:
  - bh_fdr across the 80 lag-1 conditional tests.
  - permutation_pvalue per number with null = time_shuffle (destroys temporal
    order, preserves each draw and each number's marginal). Statistic =
    |P(.|prev hit) - marginal|, tail="greater".
  - ACID: a causal hot-streak-tilt score_fn -> walk_forward_topk(n_test=60).
    The tilt nudges each number's last-30 frequency by its *own* historical
    lag-1 persistence edge (only edges estimated from data < t).

Default expectation given E89/E100/E101: KL8 is i.i.d. Bernoulli(0.25) =>
lag-1 conditional == marginal, hazard flat, score_fn at/below random. Report
honestly either way.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from harness import (  # noqa: E402
    AG_CEILING_RATE,
    N_NUMS,
    RANDOM_HIT_RATE,
    bh_fdr,
    load_draws,
    time_shuffle,
    walk_forward_topk,
)

ARTIFACT = Path(__file__).resolve().parent / "hot_streak_markov2.json"
N_PERM = 1000
N_TEST = 60


# ── per-number Markov / hazard estimators (operate on a (T,80) bool matrix) ──


def lag1_conditionals(occ: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For each number: P(drawn@t | drawn@t-1) and the count of prev-hit days.

    Pairs are (t-1, t) for t in [1, T). prev = occ[:-1], cur = occ[1:].
    """
    prev = occ[:-1]  # (T-1, 80)
    cur = occ[1:]
    n_prev_hit = prev.sum(axis=0)  # times number was drawn on a "previous" day
    cont = (prev & cur).sum(axis=0)  # drawn on prev AND next
    with np.errstate(invalid="ignore", divide="ignore"):
        p_cont = np.where(n_prev_hit > 0, cont / n_prev_hit, np.nan)
    return p_cont, n_prev_hit


def lag2_conditionals(occ: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """P(drawn@t | drawn@t-1 & drawn@t-2) per number, plus the conditioning n."""
    a = occ[:-2]  # t-2
    b = occ[1:-1]  # t-1
    c = occ[2:]  # t
    both = a & b
    n_both = both.sum(axis=0)
    cont = (both & c).sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        p_cont = np.where(n_both > 0, cont / n_both, np.nan)
    return p_cont, n_both


def streak_hazard(occ: np.ndarray, max_len: int = 5) -> dict:
    """Pooled streak-length hazard across all numbers.

    For each (number, time) build the current run length L = consecutive draws
    ending at t-1. Then record whether the number is drawn at t (continuation).
    h(L) = P(drawn@t | run of exactly L ending at t-1). Memoryless Bernoulli
    => h(L) ~= 0.25 for all L.
    """
    T = occ.shape[0]
    # run length ending at each (t, n): number of consecutive Trues ending at t.
    run = np.zeros_like(occ, dtype=int)
    run[0] = occ[0].astype(int)
    for t in range(1, T):
        run[t] = np.where(occ[t], run[t - 1] + 1, 0)
    # hazard: condition on run length at t-1 == L, observe occ[t]
    cont = np.zeros(max_len + 1)
    tot = np.zeros(max_len + 1)
    prev_run = run[:-1]  # run length ending at t-1, for predicting t
    cur = occ[1:]
    for L in range(0, max_len + 1):
        if L == max_len:
            mask = prev_run >= L
        else:
            mask = prev_run == L
        tot[L] = mask.sum()
        cont[L] = (mask & cur).sum()
    with np.errstate(invalid="ignore", divide="ignore"):
        haz = np.where(tot > 0, cont / tot, np.nan)
    return {
        "hazard": [round(float(x), 4) for x in haz],
        "n_at_len": [int(x) for x in tot],
        "labels": [
            f"L>={max_len}" if L == max_len else f"L={L}" for L in range(max_len + 1)
        ],
    }


# ── score_fn for ACID walk-forward ──────────────────────────────────────────


def make_hot_streak_score(window: int = 30, tilt: float = 1.0):
    """Causal hot-streak-tilt scorer.

    Base = last-`window` frequency (proven-ish recency proxy). Tilt = multiply
    base by each number's *own* historical lag-1 persistence ratio
    (P(.|prev hit) / marginal), estimated only from history occ[:t]. If the hot
    hand is real, numbers drawn yesterday with a high persistence ratio get
    boosted and the pool beats random. If KL8 is i.i.d., ratio ~= 1 and this
    reduces to plain freq.
    """

    def score(hist: np.ndarray, t: int) -> np.ndarray:
        base = hist[-window:].sum(axis=0).astype(float) + 1e-6
        p_cont, n_prev = lag1_conditionals(hist)
        marg = hist.mean(axis=0)
        marg = np.where(marg > 0, marg, RANDOM_HIT_RATE)
        ratio = np.where((n_prev >= 20) & np.isfinite(p_cont), p_cont / marg, 1.0)
        drawn_yesterday = hist[-1].astype(float)  # only tilt numbers hot now
        mult = 1.0 + tilt * drawn_yesterday * (ratio - 1.0)
        return base * mult

    return score


def freq30(hist: np.ndarray, t: int) -> np.ndarray:
    return hist[-30:].sum(axis=0).astype(float)


def main() -> dict:
    d = load_draws()
    occ = d.occ

    # ── 1. lag-1 / lag-2 conditionals on full history ──
    marginal = occ.mean(axis=0)  # (80,)
    p1, n1 = lag1_conditionals(occ)
    p2, n2 = lag2_conditionals(occ)

    # per-number permutation p-value: statistic = |p_cont - marginal_n|
    # null = time_shuffle (preserves each draw + each marginal, destroys order).
    # Shared shuffle across all 80 numbers per permutation (one shuffle = one
    # joint null draw), then +1/+1 corrected p-value per number.
    obs_stat = np.abs(p1 - marginal)  # (80,)
    rng = np.random.default_rng(20260530)
    ge = np.zeros(N_NUMS, dtype=int)
    for _ in range(N_PERM):
        sh = time_shuffle(occ, rng)
        pc, _ = lag1_conditionals(sh)
        null_stat = np.abs(pc - sh.mean(axis=0))  # (80,)
        ge += (null_stat >= obs_stat).astype(int)
    pvals = (ge + 1) / (N_PERM + 1)

    rejected = bh_fdr(pvals, q=0.05)
    n_fdr_sig = int(rejected.sum())

    # diff stats
    diff1 = p1 - marginal
    # lag-2 marginal-continuation beyond lag-1: compare p2 to p1
    diff2 = p2 - p1

    # ── 2. streak hazard ──
    haz = streak_hazard(occ, max_len=5)

    # ── 3. ACID walk-forward ──
    hot = walk_forward_topk(d, make_hot_streak_score(30, 1.0), n_test=N_TEST)
    hot_strong = walk_forward_topk(d, make_hot_streak_score(30, 3.0), n_test=N_TEST)
    base = walk_forward_topk(d, freq30, n_test=N_TEST)

    # best of the two tilts by ci_lo
    best = max([("tilt1.0", hot), ("tilt3.0", hot_strong)], key=lambda kv: kv[1].ci_lo)
    best_name, best_res = best

    fdr_significant = n_fdr_sig > 0
    perm_min = float(np.min(pvals))
    # decision per rigor contract
    oos_real = bool(
        best_res.ci_lo > RANDOM_HIT_RATE and fdr_significant and perm_min < 0.05
    )
    if oos_real and best_res.ci_lo > AG_CEILING_RATE:
        verdict = "real_signal"
    elif best_res.ci_lo > RANDOM_HIT_RATE and fdr_significant:
        verdict = "inconclusive"
    else:
        verdict = "noise"

    # most extreme numbers (by |diff1|) for the report
    order = np.argsort(-np.abs(diff1))[:10]
    top_numbers = [
        {
            "num": int(o + 1),
            "marginal": round(float(marginal[o]), 4),
            "p_cont_lag1": round(float(p1[o]), 4),
            "diff": round(float(diff1[o]), 4),
            "n_prev_hit": int(n1[o]),
            "perm_p": round(float(pvals[o]), 4),
            "fdr_sig": bool(rejected[o]),
        }
        for o in order
    ]

    result = {
        "dimension": "hot-streak/markov2",
        "n_test": N_TEST,
        "n_comparisons": N_NUMS,
        "lag1_summary": {
            "marginal_mean": round(float(marginal.mean()), 4),
            "p_cont_mean": round(float(np.nanmean(p1)), 4),
            "diff_mean": round(float(np.nanmean(diff1)), 5),
            "diff_abs_max": round(float(np.nanmax(np.abs(diff1))), 4),
            "diff_min": round(float(np.nanmin(diff1)), 4),
            "diff_max": round(float(np.nanmax(diff1)), 4),
        },
        "lag2_summary": {
            "p2_mean": round(float(np.nanmean(p2)), 4),
            "diff2_vs_lag1_mean": round(float(np.nanmean(diff2)), 5),
            "diff2_abs_max": round(float(np.nanmax(np.abs(diff2))), 4),
            "min_n_both": int(np.nanmin(n2)),
        },
        "fdr": {
            "n_comparisons": N_NUMS,
            "n_fdr_significant": n_fdr_sig,
            "min_perm_p": round(perm_min, 4),
            "median_perm_p": round(float(np.median(pvals)), 4),
        },
        "streak_hazard": haz,
        "acid_walk_forward": {
            "hot_tilt1.0": hot.summary(),
            "hot_tilt3.0": hot_strong.summary(),
            "freq30_baseline": base.summary(),
            "best_variant": best_name,
            "best_ci_lo": round(best_res.ci_lo, 4),
        },
        "top_numbers_by_abs_diff": top_numbers,
        "fdr_significant": fdr_significant,
        "permutation_p": round(perm_min, 4),
        "oos_hit_rate": round(best_res.hit_rate, 4),
        "oos_ci_lo": round(best_res.ci_lo, 4),
        "beats_ag_ceiling": bool(best_res.ci_lo > AG_CEILING_RATE),
        "best_effect": (
            f"lag1 diff_abs_max={float(np.nanmax(np.abs(diff1))):.4f} "
            f"(marginal {marginal.mean():.3f}); hazard flat ~{np.nanmean(haz['hazard']):.3f}; "
            f"best ACID ci_lo={best_res.ci_lo:.4f} ({best_name}) vs random 0.25"
        ),
        "verdict": verdict,
    }
    return result


if __name__ == "__main__":
    res = main()
    ARTIFACT.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
    print(f"\nartifact -> {ARTIFACT}")
