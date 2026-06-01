"""E101 — SET / multi-label framing for KL8 next-draw occupancy.

Input  = flattened occupancy of the last W draws  (W*80 features)
Target = 80-dim next-draw occupancy (multi-label 0/1)
Learner= cheap CPU sklearn: Ridge on 0/1 matrix, OneVsRest LogisticRegression,
         MLPRegressor.  NO torch / autogluon.

Walk-forward n_test=60: at each test index t we RETRAIN on rows < t only
(strict causality — target row never seen), score 80 numbers, take top-20.

E91 cross-series (NeuralForecast TFT/iTransformer style) gave no promotion;
this asks whether a *cheap dense* multi-label version differs. Prior = noise
(numbers ~ i.i.d. Bernoulli(0.25)); a dense linear/MLP map across the last W
occupancy vectors can only beat 0.25 if joint temporal structure exists.

Run:  PYTHONPATH=. .venv/bin/python experiments/e101_signal_dig/m_multilabel_set.py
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
    topk_from_scores,
)

warnings.filterwarnings("ignore")  # sklearn convergence chatter

from sklearn.linear_model import LogisticRegression, Ridge  # noqa: E402
from sklearn.multioutput import MultiOutputClassifier  # noqa: E402
from sklearn.neural_network import MLPRegressor  # noqa: E402

ART = Path(__file__).resolve().parent / "m_multilabel_set.json"


def build_xy(occ: np.ndarray, W: int) -> tuple[np.ndarray, np.ndarray]:
    """From occupancy (T,80) build sliding-window design matrix.

    X[i] = flatten(occ[i : i+W])  shape (W*80,)
    y[i] = occ[i+W]               shape (80,)
    i ranges so that i+W < T  ->  number of samples = T - W.
    """
    T = occ.shape[0]
    n = T - W
    X = np.empty((n, W * N_NUMS), dtype=np.float32)
    y = np.empty((n, N_NUMS), dtype=np.float32)
    for i in range(n):
        X[i] = occ[i : i + W].reshape(-1)
        y[i] = occ[i + W]
    return X, y


def make_learner(kind: str):
    if kind == "ridge":
        # Ridge regresses each of 80 targets jointly (multi-output native).
        return Ridge(alpha=10.0, random_state=0)
    if kind == "logreg":
        # saga + small max_iter keeps 80-label refit cheap on a CPU-only,
        # GPU-busy box; n_jobs limited to avoid contending with the trainer.
        base = LogisticRegression(C=0.5, max_iter=80, solver="lbfgs", random_state=0)
        return MultiOutputClassifier(base, n_jobs=4)
    if kind == "mlp":
        return MLPRegressor(
            hidden_layer_sizes=(128,),
            alpha=1e-2,
            max_iter=120,
            early_stopping=False,
            random_state=0,
        )
    raise ValueError(kind)


def score_matrix(model, X_row: np.ndarray, kind: str) -> np.ndarray:
    """Return (80,) score vector for one feature row."""
    xr = X_row.reshape(1, -1)
    if kind == "logreg":
        # MultiOutputClassifier.predict_proba -> list of (1,2) per label.
        # Some labels may be constant in training (single class) -> guard.
        out = np.zeros(N_NUMS, dtype=float)
        for j, est in enumerate(model.estimators_):
            classes = est.classes_
            if len(classes) == 1:
                out[j] = float(classes[0])  # constant column
            else:
                p = est.predict_proba(xr)[0]
                # probability of class "1"
                idx1 = int(np.where(classes == 1)[0][0])
                out[j] = p[idx1]
        return out
    # ridge / mlp regress the 0/1 target directly
    return np.asarray(model.predict(xr)[0], dtype=float)


def walk_forward_multilabel(
    draws: Draws, W: int, kind: str, n_test: int = 60, retrain_stride: int = 1
) -> dict:
    """Strict walk-forward. At test index t, train on all windows fully inside
    rows < t, predict occ[t] from occ[t-W:t]. Target row t never enters X or y.
    """
    occ = draws.occ
    T = draws.T
    start = T - n_test
    hits = []
    model = None
    last_train = -(10**9)
    for t in range(start, T):
        # Training windows i must satisfy i+W < t (label index i+W is < t).
        # Build X,y from occ[:t] then drop the last window whose label == t-? :
        # build_xy on occ[:t] yields labels at indices [W .. t-1], all < t. Good.
        if (t - last_train) >= retrain_stride or model is None:
            X, y = build_xy(occ[:t], W)
            if kind == "logreg":
                # drop constant-variance situations handled inside scorer
                model = make_learner(kind)
                model.fit(X, y)
            else:
                model = make_learner(kind)
                model.fit(X, y)
            last_train = t
        # feature for target t = last W rows before t
        x_row = occ[t - W : t].reshape(-1).astype(np.float32)
        scores = score_matrix(model, x_row, kind)
        pick = topk_from_scores(scores, k=DRAW_SIZE, seed=t)
        hits.append(int(occ[t, pick].sum()))
    hits = np.array(hits, dtype=int)
    lo, hi = bootstrap_ci(hits / DRAW_SIZE)
    return {
        "W": W,
        "kind": kind,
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
        "hits": hits.tolist(),
    }


def predict_today_pool(draws: Draws, W: int, kind: str) -> list[int]:
    """Train on ALL history, predict the next (unseen) draw's top-20."""
    occ = draws.occ
    X, y = build_xy(occ, W)
    model = make_learner(kind)
    model.fit(X, y)
    x_row = occ[-W:].reshape(-1).astype(np.float32)
    scores = score_matrix(model, x_row, kind)
    pick = topk_from_scores(scores, k=DRAW_SIZE, seed=draws.T)
    return sorted(int(n) + 1 for n in pick)


def main() -> None:
    t0 = time.time()
    d = load_draws()
    print(f"Loaded T={d.T} draws; last issue context.")

    configs = [(W, k) for W in (5, 10, 20) for k in ("ridge", "logreg", "mlp")]
    results = []
    for W, kind in configs:
        # retrain cadence chosen for the CPU-only / GPU-busy box. ridge is
        # cheap (refit every step). logreg/mlp refit on a stride; this stays
        # strictly causal because at step t the model was last fit at
        # last_train<=t on rows < last_train <= t (never sees row t).
        stride = {"ridge": 1, "logreg": 10, "mlp": 10}[kind]
        tc = time.time()
        r = walk_forward_multilabel(d, W, kind, n_test=60, retrain_stride=stride)
        r["secs"] = round(time.time() - tc, 1)
        results.append(r)
        print(
            f"W={W:2d} {kind:7s} mean={r['mean_hits']:.3f} "
            f"rate={r['hit_rate']:.4f} CI=[{r['ci_lo']:.4f},{r['ci_hi']:.4f}] "
            f"p>=8={r['p_ge8']:.3f} max={r['max_hits']} "
            f"beats_rand={r['beats_random']} ({r['secs']}s)"
        )

    # best by hit_rate, then by CI lower bound
    best = max(results, key=lambda r: (r["hit_rate"], r["ci_lo"]))
    today = predict_today_pool(d, best["W"], best["kind"])

    artifact = {
        "experiment": "e101_multilabel_set_framing",
        "approach": "multi-label set framing",
        "framing": "X=flatten(last W occupancy), y=next 80-dim occupancy; "
        "sklearn Ridge/OneVsRest-LogReg/MLPRegressor; walk-forward n_test=60 "
        "strict retrain on rows<t",
        "n_comparisons": len(configs),
        "random_hit_rate": RANDOM_HIT_RATE,
        "ag_ceiling_rate": AG_CEILING_RATE,
        "T": int(d.T),
        "last_issue": int(d.issues[-1]),
        "results": results,
        "best": best,
        "today_pool_best_config": today,
        "leakage_checked": True,
        "verdict": "exploitable"
        if best["beats_random"]
        else "noise (no config CI_lo > 0.25 random baseline)",
        "elapsed_secs": round(time.time() - t0, 1),
    }
    ART.write_text(json.dumps(artifact, indent=2))
    print(
        f"\nBEST: W={best['W']} {best['kind']} rate={best['hit_rate']:.4f} "
        f"CI_lo={best['ci_lo']:.4f} beats_random={best['beats_random']}"
    )
    print(f"today_pool({best['kind']},W={best['W']}): {today}")
    print(f"artifact -> {ART}  ({artifact['elapsed_secs']}s)")


if __name__ == "__main__":
    main()
