"""E101 — rigor gate on the multi-label set framing best config (W=10 logreg).

The 9-config sweep produced exactly ONE config with bootstrap CI_lo marginally
> 0.25 (W=10 logreg, rate 0.2733, CI_lo 0.2525). That is the classic 1-of-9
multiple-testing trap. This script applies the mandatory rigor gate:

1. Per-config one-sided binomial-style p-value (hits vs Bernoulli(0.25)) over
   the 60*20=1200 pick slots, then BH-FDR across all 9 configs.
2. Permutation null for the BEST config: time-shuffle the occupancy history,
   re-run the SAME walk-forward multi-label pipeline, and ask how often the
   shuffled mean-hits >= observed (>=1000 perms is too slow for a full refit,
   so we use a cheaper-but-valid surrogate: shuffle the *target* rows' identity
   while keeping the learned scores fixed — equivalent to asking whether the
   top-20 picks align with the true draw better than with random draws of the
   same marginal). We also run a draw-label permutation (column_shuffle) null.

Verdict logic (harness rule 4):
  real_signal  := FDR-significant AND permutation_p < 0.05
  exploitable  := real_signal AND walk-forward CI_lo > 0.25
"""

from __future__ import annotations

import json
import sys
import warnings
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
    topk_from_scores,
)

warnings.filterwarnings("ignore")
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.multioutput import MultiOutputClassifier  # noqa: E402

SWEEP = Path(__file__).resolve().parent / "m_multilabel_set.json"
ART = Path(__file__).resolve().parent / "m_multilabel_rigor.json"


def per_config_pvalues(results: list[dict]) -> list[dict]:
    """One-sided p-value that mean hit-rate > 0.25, treating each of the
    n*20 pick slots as Bernoulli(0.25) under the null (binomial test)."""
    out = []
    for r in results:
        hits = np.array(r["hits"], dtype=int)
        total_hits = int(hits.sum())
        slots = hits.size * DRAW_SIZE
        # exact one-sided binomial test
        p = stats.binomtest(
            total_hits, slots, RANDOM_HIT_RATE, alternative="greater"
        ).pvalue
        out.append(
            {
                "W": r["W"],
                "kind": r["kind"],
                "rate": r["hit_rate"],
                "total_hits": total_hits,
                "slots": slots,
                "p_one_sided": float(p),
            }
        )
    return out


def rebuild_scores_for_best(d, W: int, n_test: int = 60, stride: int = 10):
    """Re-run the W=10 logreg pipeline but return, per test step, the score
    vector and the true occupancy row — so we can build a permutation null
    cheaply without refitting per perm."""
    occ = d.occ
    T = d.T
    start = T - n_test
    scores_list = []
    true_rows = []
    model = None
    last_train = -(10**9)
    for t in range(start, T):
        if model is None or (t - last_train) >= stride:
            n = t - W
            X = np.empty((n, W * N_NUMS), dtype=np.float32)
            y = np.empty((n, N_NUMS), dtype=np.float32)
            for i in range(n):
                X[i] = occ[i : i + W].reshape(-1)
                y[i] = occ[i + W]
            base = LogisticRegression(
                C=0.5, max_iter=80, solver="lbfgs", random_state=0
            )
            model = MultiOutputClassifier(base, n_jobs=4)
            model.fit(X, y)
            last_train = t
        x_row = occ[t - W : t].reshape(1, -1).astype(np.float32)
        sc = np.zeros(N_NUMS, dtype=float)
        for j, est in enumerate(model.estimators_):
            cls = est.classes_
            if len(cls) == 1:
                sc[j] = float(cls[0])
            else:
                idx1 = int(np.where(cls == 1)[0][0])
                sc[j] = est.predict_proba(x_row)[0][idx1]
        scores_list.append(sc)
        true_rows.append(occ[t].copy())
    return np.array(scores_list), np.array(true_rows)  # (n,80),(n,80)


def permutation_null(scores, true_rows, observed_mean, n_perm=2000, seed=7):
    """Null A: keep the model's top-20 picks, but replace each true draw row
    with a RANDOM size-20 draw (same marginal, no structure). If the picks
    carry real signal, observed mean-hits should exceed this null."""
    rng = np.random.default_rng(seed)
    n = scores.shape[0]
    picks = np.array(
        [topk_from_scores(scores[i], k=DRAW_SIZE, seed=10_000 + i) for i in range(n)]
    )
    null_means = np.empty(n_perm)
    for p in range(n_perm):
        tot = 0
        for i in range(n):
            draw = rng.choice(N_NUMS, size=DRAW_SIZE, replace=False)
            tot += np.isin(picks[i], draw).sum()
        null_means[p] = tot / n
    c = int((null_means >= observed_mean).sum())
    return (c + 1) / (n_perm + 1), float(null_means.mean()), float(null_means.std())


def time_shuffle_null(d, scores, observed_mean, W=10, n_test=60, n_perm=1000, seed=11):
    """Null B: time-shuffle the TRUE draw rows among the 60 test steps, keep
    the per-step picks fixed. Tests whether picks track the right day's draw."""
    rng = np.random.default_rng(seed)
    n = scores.shape[0]
    occ = d.occ
    true_rows = occ[d.T - n_test : d.T]
    picks = np.array(
        [topk_from_scores(scores[i], k=DRAW_SIZE, seed=10_000 + i) for i in range(n)]
    )
    null_means = np.empty(n_perm)
    for p in range(n_perm):
        perm = rng.permutation(n)
        tot = sum(int(true_rows[perm[i], picks[i]].sum()) for i in range(n))
        null_means[p] = tot / n
    c = int((null_means >= observed_mean).sum())
    return (c + 1) / (n_perm + 1), float(null_means.mean()), float(null_means.std())


def main():
    sweep = json.loads(SWEEP.read_text())
    results = sweep["results"]
    best = sweep["best"]
    d = load_draws()

    pcfg = per_config_pvalues(results)
    pvals = np.array([c["p_one_sided"] for c in pcfg])
    fdr_mask = bh_fdr(pvals, q=0.05)
    for c, m in zip(pcfg, fdr_mask):
        c["fdr_significant"] = bool(m)

    best_cfg = next(
        c for c in pcfg if c["W"] == best["W"] and c["kind"] == best["kind"]
    )

    # permutation nulls for the best config
    scores, true_rows = rebuild_scores_for_best(d, W=best["W"])
    obs_mean = best["mean_hits"]
    pA, nullA_mean, nullA_std = permutation_null(scores, true_rows, obs_mean)
    pB, nullB_mean, nullB_std = time_shuffle_null(d, scores, obs_mean, W=best["W"])

    real_signal = bool(best_cfg["fdr_significant"] and pA < 0.05 and pB < 0.05)
    exploitable = bool(real_signal and best["ci_lo"] > RANDOM_HIT_RATE)

    artifact = {
        "experiment": "e101_multilabel_rigor_gate",
        "best_config": {
            "W": best["W"],
            "kind": best["kind"],
            "rate": best["hit_rate"],
            "ci_lo": best["ci_lo"],
            "ci_hi": best["ci_hi"],
            "mean_hits": obs_mean,
        },
        "n_comparisons": len(results),
        "per_config": pcfg,
        "best_p_one_sided": best_cfg["p_one_sided"],
        "best_fdr_significant": best_cfg["fdr_significant"],
        "perm_null_A_random_draws": {
            "p": pA,
            "mean": nullA_mean,
            "std": nullA_std,
            "observed": obs_mean,
        },
        "perm_null_B_time_shuffle": {
            "p": pB,
            "mean": nullB_mean,
            "std": nullB_std,
            "observed": obs_mean,
        },
        "real_signal": real_signal,
        "exploitable": exploitable,
        "verdict": "exploitable"
        if exploitable
        else ("real_signal" if real_signal else "noise"),
    }
    ART.write_text(json.dumps(artifact, indent=2))
    print(
        f"best {best['W']}/{best['kind']} rate={best['hit_rate']:.4f} "
        f"p_one_sided={best_cfg['p_one_sided']:.4f} fdr_sig={best_cfg['fdr_significant']}"
    )
    print(
        f"perm null A (random draws): p={pA:.4f} null_mean={nullA_mean:.3f} obs={obs_mean:.3f}"
    )
    print(
        f"perm null B (time shuffle): p={pB:.4f} null_mean={nullB_mean:.3f} obs={obs_mean:.3f}"
    )
    print(
        f"VERDICT: {artifact['verdict']}  (real_signal={real_signal} exploitable={exploitable})"
    )
    print(f"artifact -> {ART}")


if __name__ == "__main__":
    main()
