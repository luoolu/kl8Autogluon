"""E151 part C scoring: per-number probability quality of the leaderboard models.

Inputs are score matrices (targets x 80) written by fm_runner.py. Probability
= clip(score, 0, 1). Metrics follow E149: Brier against the constant 0.1875,
top-20 / top-10 hit means with exact sum-of-hypergeometric p-values,
walk-forward shrinkage lambda, degeneracy (pool churn), split-half direction.

Raw Brier mostly measures the models' probability *level*, which is badly off
for a 0.25-rate 0/1 panel (even a perfectly calibrated 9-quantile mean sits at
2/9). So Brier and lambda are also computed on level-removed probabilities
(each draw's scores shifted to mean 0.25, which uses no outcome information);
that is the quantity that could reveal ranking information if any existed.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.e149_pwc_sota.metrics import (  # noqa: E402
    bh_qvalues,
    brier,
    hits,
    logloss,
    top_k,
    walk_forward_shrink,
)
from experiments.e151_jackpot_45plus.common import (  # noqa: E402
    BASE_RATE,
    mean_hits_pvalue,
    p_full_hit,
)

CONSTANT_BRIER = BASE_RATE * (1 - BASE_RATE)
FULL_KS = (10, 9, 8, 7)
# cross_learning over 80 univariate tasks is the same computation as one 80-variate series.
DUPLICATE_CHECKS = {"chronos2_cross": "chronos2_multi"}
# The constant control ranks numbers 1..80 by tie-break, i.e. the fixed {1..20} ticket.
RANKING_DUPLICATES = {"control_constant": "control_fixed_1_20"}
PREREGISTERED_MODELS = (
    "chronos2_uni",
    "chronos2_multi",
    "chronos2_lora_multi",
    "tirex2_multi",
    "tirex2_uni",
    "tinycast_uni",
    "nanoforecast_uni",
    "tirex1_uni",
)


def _jaccard(a, b) -> float:
    a, b = set(a.tolist()), set(b.tolist())
    return len(a & b) / len(a | b)


def recentre(probs) -> np.ndarray:
    """Shift each draw's scores to mean 0.25 (level removal; no outcome used)."""
    probs = np.asarray(probs, dtype=float)
    return np.clip(probs - probs.mean(axis=1, keepdims=True) + BASE_RATE, 0.0, 1.0)


def evaluate(probs, y) -> dict:
    probs = np.clip(np.asarray(probs, dtype=float), 0.0, 1.0)
    y = np.asarray(y, dtype=int)
    if probs.shape != y.shape or probs.shape[1] != 80:
        raise ValueError("probs and y must both be (targets, 80)")
    n = len(y)
    half = n // 2
    out = {"n_targets": int(n), "score_sum_per_draw": float(probs.sum(axis=1).mean())}
    for k in (20, 10):
        h = hits(probs, y, k)
        out[f"top{k}_mean_hits"] = float(h.mean())
        out[f"top{k}_expected"] = BASE_RATE * k
        out[f"top{k}_p"] = mean_hits_pvalue(int(h.sum()), n, k)
        out[f"top{k}_first_half"] = float(h[:half].mean()) if half else None
        out[f"top{k}_second_half"] = float(h[half:].mean()) if n - half else None
    for k in FULL_KS:
        h = hits(probs, y, k)
        out[f"full_hits_top{k}"] = int((h == k).sum())
        out[f"full_hits_top{k}_expected"] = float(n * float(p_full_hit(k)))
        out[f"top{k}_max_hits"] = int(h.max())
    b = brier(probs, y)
    out["brier"] = float(b.mean())
    out["brier_vs_constant_pct"] = float(
        (CONSTANT_BRIER - b.mean()) / CONSTANT_BRIER * 100
    )
    out["brier_first_half"] = float(b[:half].mean()) if half else None
    out["brier_second_half"] = float(b[half:].mean()) if n - half else None
    out["logloss"] = float(logloss(probs, y).mean())
    rc = recentre(probs)
    b_rc = brier(rc, y)
    out["brier_recentred"] = float(b_rc.mean())
    out["brier_recentred_vs_constant_pct"] = float(
        (CONSTANT_BRIER - b_rc.mean()) / CONSTANT_BRIER * 100
    )
    for label, matrix in (("", probs), ("_recentred", rc)):
        _, lambdas = walk_forward_shrink(matrix, y)
        finite = lambdas[~np.isnan(lambdas)]
        out[f"shrink_lambda{label}_median"] = (
            float(np.median(finite)) if finite.size else None
        )
        out[f"shrink_lambda{label}_last"] = float(finite[-1]) if finite.size else None
    pools = top_k(probs, 20)
    out["pool_churn_jaccard"] = (
        float(np.mean([_jaccard(pools[i], pools[i + 1]) for i in range(n - 1)]))
        if n > 1
        else None
    )
    out["score_std_mean"] = float(probs.std(axis=1).mean())
    return out


def control_probs(y_history, n_targets, seed=20261010) -> dict:
    """Constant, 365-draw frequency, fixed {1..20} and random controls."""
    rng = np.random.default_rng(seed)
    total = len(y_history)
    start = total - n_targets
    constant = np.full((n_targets, 80), BASE_RATE)
    freq = np.zeros((n_targets, 80))
    for i, pos in enumerate(range(start, total)):
        window = y_history[max(0, pos - 365) : pos]
        freq[i] = window.mean(axis=0)
    fixed = np.full((n_targets, 80), 0.2)
    fixed[:, :20] = 0.3
    random = rng.random((n_targets, 80)) * 0.5
    return {
        "control_constant": constant,
        "control_freq365": freq,
        "control_fixed_1_20": fixed,
        "control_random": random,
    }


def load_scores(results_dir: Path) -> dict:
    out = {}
    for path in sorted(Path(results_dir).glob("fm_*.json")):
        data = json.loads(path.read_text())
        positions = sorted(int(p) for p in data["scores_by_pos"])
        matrix = np.array(
            [data["scores_by_pos"][str(p)] for p in positions], dtype=float
        )
        out[data["model"]] = {
            "positions": positions,
            "scores": matrix,
            "live": np.asarray(data["live_scores"], dtype=float)
            if data.get("live_scores") is not None
            else None,
            "meta": {
                k: v
                for k, v in data.items()
                if k not in ("scores_by_pos", "live_scores")
            },
        }
    return out


def tested_names(rows: dict) -> list[str]:
    return [
        n
        for n in rows
        if not n.startswith("_")
        and not n.startswith("control_")
        and not rows[n].get("identical_to")
    ]


def analyze(results_dir: Path, y_all: np.ndarray, n_targets: int) -> dict:
    """Score every model and control on the same targets; one BH family over the hit tests."""
    y = y_all[len(y_all) - n_targets :]
    expected_positions = list(range(len(y_all) - n_targets, len(y_all)))
    loaded = load_scores(results_dir)
    rows = {}
    for name, item in loaded.items():
        if item["positions"] != expected_positions:
            raise ValueError(f"{name}: positions do not match the target window")
        if item["meta"].get("n_draws_total") not in (None, len(y_all)):
            raise ValueError(
                f"{name}: scored against {item['meta']['n_draws_total']} draws"
            )
        rows[name] = evaluate(item["scores"], y)
        rows[name]["meta"] = item["meta"]
    controls = control_probs(y_all, n_targets)
    for name, probs in controls.items():
        rows[name] = evaluate(probs, y)
    for name, twin in DUPLICATE_CHECKS.items():
        if name in loaded and twin in loaded:
            a, b = loaded[name]["scores"], loaded[twin]["scores"]
            rows[name]["identical_to"] = twin if np.allclose(a, b, atol=1e-6) else None
            rows[name]["max_abs_diff_vs_twin"] = float(np.abs(a - b).max())
    for name, twin in RANKING_DUPLICATES.items():
        if name in rows and twin in rows:
            same = np.array_equal(top_k(controls[name], 10), top_k(controls[twin], 10))
            rows[name]["identical_ranking_to"] = twin if same else None
    tested = tested_names(rows)
    missing = [m for m in PREREGISTERED_MODELS if m not in tested]
    family = [rows[n]["top20_p"] for n in tested] + [rows[n]["top10_p"] for n in tested]
    q = bh_qvalues(family) if family else []
    for i, n in enumerate(tested):
        rows[n]["top20_q"] = float(q[i])
        rows[n]["top10_q"] = float(q[len(tested) + i])
    rows["_family"] = {
        "tested": tested,
        "n_tests": len(family),
        "missing_preregistered": missing,
        "min_q": float(min(q)) if family else None,
    }
    return rows
