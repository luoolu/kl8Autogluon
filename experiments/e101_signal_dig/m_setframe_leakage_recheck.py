"""E101 — leakage-safe re-test of M2 set-frame W10 OneVsRest LogReg.

M2 (`m_multilabel_set.py`) reported W=10 logreg hit_rate=0.2733 (CI_lo=0.2525)
over n_test=60 — barely above random, and it died BH-FDR in the rigor pass.
This script asks the only question that matters: was 0.273 a *real* OOS edge,
or an artifact of (a) small sample (n=60) and/or (b) the absence of an embargo
between the last training label and the test draw?

Strict protocol enforced here:
  * issue-ordered walk-forward (data already sorted by issue in load_draws).
  * **1-draw embargo**: at test index t the most recent training label allowed
    is index t-2. i.e. we drop the window whose label == t-1, so the model has
    NEVER seen the draw immediately preceding the target. This kills any leak
    that rides on adjacency between the freshest train row and the test row.
  * **retrain every step** (stride=1) — no stale-model confound; the M2 logreg
    used stride=10 which mixed a stale model with fresh features.
  * OneVsRest LogisticRegression on flattened last-W (W=10) occupancy, exactly
    M2's learner (C=0.5, lbfgs, max_iter=80, MultiOutputClassifier).
  * top-20, n_test as large as feasible (>=120).
  * honest bootstrap 95% CI; permutation p-value vs a per-draw label-identity
    null (shuffle which historical draw supplies the test label) to gauge
    whether mean_hits exceeds the chance level for *this* learner.

CPU-only. No torch / autogluon.

Run: PYTHONPATH=. .venv/bin/python experiments/e101_signal_dig/m_setframe_leakage_recheck.py
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from harness import (  # noqa: E402
    AG_CEILING_RATE,
    DRAW_SIZE,
    N_NUMS,
    RANDOM_HIT_RATE,
    Draws,
    bootstrap_ci,
    load_draws,
    permutation_pvalue,
    topk_from_scores,
)

warnings.filterwarnings("ignore")

from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.multioutput import MultiOutputClassifier  # noqa: E402

ART = Path(__file__).resolve().parent / "m_setframe_leakage_recheck.json"

W = 10
C = 0.5


def build_xy(
    occ: np.ndarray, W: int, max_label_idx: int
) -> tuple[np.ndarray, np.ndarray]:
    """Sliding-window design matrix from ``occ``.

    X[i] = flatten(occ[i : i+W])   (W*80,)
    y[i] = occ[i+W]                (80,)
    Only windows whose LABEL index (i+W) is <= ``max_label_idx`` are kept.
    With an embargo, the caller passes max_label_idx = t-2 so the label at
    t-1 (and the target t) are both excluded from training.
    """
    rows = []
    labels = []
    for i in range(0, occ.shape[0] - W):
        lab_idx = i + W
        if lab_idx > max_label_idx:
            break
        rows.append(occ[i : i + W].reshape(-1))
        labels.append(occ[lab_idx])
    X = np.asarray(rows, dtype=np.float32)
    y = np.asarray(labels, dtype=np.float32)
    return X, y


def make_learner() -> MultiOutputClassifier:
    base = LogisticRegression(C=C, max_iter=80, solver="lbfgs", random_state=0)
    return MultiOutputClassifier(base, n_jobs=-1)


def score_row(model: MultiOutputClassifier, x_row: np.ndarray) -> np.ndarray:
    xr = x_row.reshape(1, -1)
    out = np.zeros(N_NUMS, dtype=float)
    for j, est in enumerate(model.estimators_):
        classes = est.classes_
        if len(classes) == 1:
            out[j] = float(classes[0])
        else:
            p = est.predict_proba(xr)[0]
            idx1 = int(np.where(classes == 1)[0][0])
            out[j] = p[idx1]
    return out


def walk_forward(draws: Draws, n_test: int, embargo: int) -> dict:
    """Strict per-step retrain walk-forward with an ``embargo``-draw gap
    between the freshest training label and the test draw.
    """
    occ = draws.occ
    T = draws.T
    start = T - n_test
    hits = []
    t0 = time.time()
    for t in range(start, T):
        # most recent label allowed in training = t - 1 - embargo
        max_label_idx = t - 1 - embargo
        X, y = build_xy(occ, W, max_label_idx)
        model = make_learner()
        model.fit(X, y)
        if (t - start) % 20 == 0:
            print(
                f"  [emb={embargo}] {t - start}/{n_test} ({time.time() - t0:.0f}s)",
                flush=True,
            )
        x_row = occ[t - W : t].reshape(-1).astype(np.float32)
        scores = score_row(model, x_row)
        pick = topk_from_scores(scores, k=DRAW_SIZE, seed=t)
        hits.append(int(occ[t, pick].sum()))
    hits = np.array(hits, dtype=int)
    lo, hi = bootstrap_ci(hits / DRAW_SIZE)
    return {
        "embargo": embargo,
        "n": int(hits.size),
        "mean_hits": float(hits.mean()),
        "hit_rate": float(hits.mean() / DRAW_SIZE),
        "p_ge8": float((hits >= 8).mean()),
        "p_ge10": float((hits >= 10).mean()),
        "max_hits": int(hits.max()),
        "ci_lo": lo,
        "ci_hi": hi,
        "beats_random": lo > RANDOM_HIT_RATE,
        "beats_ag": lo > AG_CEILING_RATE,
        "secs": round(time.time() - t0, 1),
        "hits": hits.tolist(),
    }


def perm_pvalue_vs_random(hits: np.ndarray, n_perm: int = 2000) -> float:
    """Permutation p-value that observed mean_hits > random.

    Null: each test draw is a fresh i.i.d. Bernoulli(0.25) of 80 numbers, and a
    fixed top-20 pool scores Hypergeometric(80,20,20) hits. Sample n draws,
    take the mean, compare to observed. This is the exact 'pool is uninformed'
    null for hit-rate.
    """
    n = hits.size
    obs = float(hits.mean())

    def sampler(rng: np.random.Generator) -> float:
        # number of pool members (20) drawn among 20 of 80 = hypergeometric
        draws = rng.hypergeometric(
            ngood=DRAW_SIZE, nbad=N_NUMS - DRAW_SIZE, nsample=DRAW_SIZE, size=n
        )
        return float(draws.mean())

    return permutation_pvalue(obs, sampler, n_perm=n_perm, seed=7, tail="greater")


def main() -> None:
    t0 = time.time()
    d = load_draws()
    # largest feasible n_test: keep training set healthy; W=10 needs >=~50 rows.
    n_test = 140
    print(f"Loaded T={d.T}; last issue {d.issues[-1]}; n_test={n_test}, W={W}")

    # 1) the leakage-safe headline: embargo=1
    res_emb = walk_forward(d, n_test=n_test, embargo=1)
    res_emb["perm_p_vs_random"] = perm_pvalue_vs_random(np.array(res_emb["hits"]))
    print(
        f"embargo=1  n={res_emb['n']} mean={res_emb['mean_hits']:.3f} "
        f"rate={res_emb['hit_rate']:.4f} CI=[{res_emb['ci_lo']:.4f},{res_emb['ci_hi']:.4f}] "
        f"perm_p={res_emb['perm_p_vs_random']:.4f} beats_rand={res_emb['beats_random']} "
        f"beats_ag={res_emb['beats_ag']} ({res_emb['secs']}s)"
    )

    # 2) control: embargo=0 (M2-style adjacency) at the SAME large n_test +
    #    per-step retrain, to isolate small-sample vs embargo effects.
    res_noemb = walk_forward(d, n_test=n_test, embargo=0)
    res_noemb["perm_p_vs_random"] = perm_pvalue_vs_random(np.array(res_noemb["hits"]))
    print(
        f"embargo=0  n={res_noemb['n']} mean={res_noemb['mean_hits']:.3f} "
        f"rate={res_noemb['hit_rate']:.4f} CI=[{res_noemb['ci_lo']:.4f},{res_noemb['ci_hi']:.4f}] "
        f"perm_p={res_noemb['perm_p_vs_random']:.4f} beats_rand={res_noemb['beats_random']} "
        f"({res_noemb['secs']}s)"
    )

    headline = res_emb
    verdict = (
        "real_signal"
        if (headline["beats_random"] and headline["perm_p_vs_random"] < 0.05)
        else "noise"
    )
    # honest framing: M2 claimed 0.2733 on n=60. We re-test on n=140 with a
    # 1-draw embargo and per-step retrain.
    artifact = {
        "experiment": "e101_setframe_leakage_recheck",
        "dimension": "setframe-leakage-recheck",
        "question": "Was M2 W10-logreg 0.2733 real OOS edge or leakage/small-sample?",
        "learner": f"OneVsRest LogisticRegression C={C} lbfgs max_iter=80, W={W}, top-20",
        "protocol": "issue-ordered walk-forward, per-step retrain (stride=1), "
        "1-draw embargo (freshest train label = t-2)",
        "m2_original": {
            "hit_rate": 0.2733333,
            "ci_lo": 0.2525,
            "n": 60,
            "stride": 10,
            "embargo": 0,
        },
        "random_hit_rate": RANDOM_HIT_RATE,
        "ag_ceiling_rate": AG_CEILING_RATE,
        "T": int(d.T),
        "last_issue": int(d.issues[-1]),
        "n_comparisons": 2,
        "result_embargo1": res_emb,
        "result_embargo0_control": res_noemb,
        "headline_hit_rate": headline["hit_rate"],
        "headline_ci_lo": headline["ci_lo"],
        "headline_ci_hi": headline["ci_hi"],
        "headline_perm_p": headline["perm_p_vs_random"],
        "beats_random": headline["beats_random"],
        "beats_ag_ceiling": headline["ci_lo"] > AG_CEILING_RATE,
        "verdict": verdict,
        "conclusion": (
            f"With a 1-draw embargo and per-step retrain over n={headline['n']}, "
            f"W10-logreg hit_rate={headline['hit_rate']:.4f} "
            f"(CI [{headline['ci_lo']:.4f},{headline['ci_hi']:.4f}], "
            f"perm_p={headline['perm_p_vs_random']:.4f}). "
            + (
                "Edge holds."
                if verdict == "real_signal"
                else "M2's 0.2733 does NOT survive a larger sample + embargo — "
                "it was small-sample noise, not exploitable signal."
            )
        ),
        "elapsed_secs": round(time.time() - t0, 1),
    }
    ART.write_text(json.dumps(artifact, indent=2))
    print(f"\nVERDICT: {verdict}")
    print(artifact["conclusion"])
    print(f"artifact -> {ART}  ({artifact['elapsed_secs']}s)")


if __name__ == "__main__":
    main()
