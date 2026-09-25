"""E149 metrics: per-number occupancy forecasts scored against 20-of-80 draws.

Hit metrics use the top 20 scores per draw (ties go to the smaller number, so a
constant forecast is the zero-information ticket {1..20}). Probabilistic
quality uses proper scoring rules against the base rate 0.25.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy.stats import hypergeom

N_NUMBERS = 80
DRAWN = 20
BASE_RATE = DRAWN / N_NUMBERS
LOGLOSS_EPS = 0.01


def top_k(scores, k=DRAWN):
    """Sorted indices of the k highest scores per row; ties favour smaller numbers."""
    order = np.argsort(-np.asarray(scores, dtype=float), axis=1, kind="stable")
    return np.sort(order[:, :k], axis=1)


def hits(scores, y, k=DRAWN):
    return np.take_along_axis(np.asarray(y), top_k(scores, k), axis=1).sum(axis=1)


@lru_cache(maxsize=64)
def _sum_pmf(n_draws):
    single = hypergeom.pmf(np.arange(DRAWN + 1), N_NUMBERS, DRAWN, DRAWN)
    dist = np.array([1.0])
    for _ in range(n_draws):
        dist = np.convolve(dist, single)
    return dist


def mean_hits_pvalue(mean_hits, n_draws):
    """Exact one-sided P(mean hits >= observed) for fixed tickets and uniform draws."""
    total = int(round(mean_hits * n_draws))
    return float(min(1.0, _sum_pmf(n_draws)[total:].sum()))


def brier(p, y):
    """Per-draw mean squared error over the 80 numbers (constant 0.25 -> 0.1875)."""
    p = np.clip(np.asarray(p, dtype=float), 0.0, 1.0)
    return ((p - np.asarray(y)) ** 2).mean(axis=1)


def logloss(p, y, eps=LOGLOSS_EPS):
    p = np.clip(np.asarray(p, dtype=float), eps, 1 - eps)
    y = np.asarray(y)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p)).mean(axis=1)


def walk_forward_shrink(p, y, min_history=10, grid=np.linspace(0, 1, 21)):
    """p_t = 0.25 + lambda_t (p_t - 0.25), lambda_t minimising Brier on draws < t only."""
    p = np.clip(np.asarray(p, dtype=float), 0.0, 1.0)
    y = np.asarray(y)
    deviation = p - BASE_RATE
    losses = np.stack(
        [((BASE_RATE + lam * deviation - y) ** 2).mean(axis=1) for lam in grid], axis=1
    )
    cumulative = np.cumsum(losses, axis=0)
    shrunk = np.full(p.shape, BASE_RATE)
    lambdas = np.full(len(p), np.nan)
    for t in range(min_history, len(p)):
        lambdas[t] = grid[int(np.argmin(cumulative[t - 1]))]
        shrunk[t] = BASE_RATE + lambdas[t] * deviation[t]
    return shrunk, lambdas


def rank_mean(score_list):
    """Scale-free combination: minus the mean descending rank (higher = preferred)."""
    ranks = [
        np.argsort(
            np.argsort(-np.asarray(s, dtype=float), axis=1, kind="stable"),
            axis=1,
            kind="stable",
        )
        for s in score_list
    ]
    return -np.mean(ranks, axis=0)


def bh_qvalues(pvalues):
    p = np.asarray(pvalues, dtype=float)
    if not len(p):
        return []
    order = np.argsort(p, kind="stable")
    ranked = p[order] * len(p) / np.arange(1, len(p) + 1)
    adjusted = np.minimum.accumulate(ranked[::-1])[::-1]
    q = np.empty(len(p))
    q[order] = np.minimum(adjusted, 1.0)
    return q.tolist()


def bootstrap_ci(values, n_boot=5000, seed=20260925):
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), (n_boot, len(values)))].mean(axis=1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def diagnostics(scores):
    """Degeneracy checks: day-to-day churn, spread, fixed-ticket days, probability mass."""
    scores = np.asarray(scores, dtype=float)
    picks = top_k(scores)
    sets = [set(row) for row in picks]
    jaccard = [len(a & b) / len(a | b) for a, b in zip(sets[:-1], sets[1:])]
    fixed = set(range(DRAWN))
    clipped = np.clip(scores, 0.0, 1.0)
    return {
        "mean_churn": float(1 - np.mean(jaccard)) if jaccard else None,
        "mean_score_std": float(scores.std(axis=1).mean()),
        "fixed_ticket_days": int(sum(s == fixed for s in sets)),
        "mean_prob_sum": float(clipped.sum(axis=1).mean()),
        "sd_prob_sum": float(clipped.sum(axis=1).std()),
    }
