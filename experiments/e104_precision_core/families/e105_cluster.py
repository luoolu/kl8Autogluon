#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E105_cluster — co-occurrence / cluster tail over-dispersion (revisit E69).

THE MECHANISM the hypergeometric theorem does NOT trivially kill:
the theorem pins E[hits]=0.25*S and the FULL hit distribution to
Hypergeometric(80,20,S) *only under i.i.d. uniform draws*.  If numbers genuinely
co-occur (positive pairwise dependence between two numbers landing in the same
draw), then a pool built from tightly co-occurring numbers could be
"over-dispersed": on a co-occurrence day many pool members hit together
(fattening the P>=10 tail) while keeping the mean unchanged.  E69 reported
co-occurrence lift <= 1.21 (weak); this family re-measures it at fixed pool size
with the exact size-matched null and a strict split-half.

A *ranked selector* (DayContext -> Iterable[int]) returns numbers in priority
order; density_evaluate takes the top-S as the pool.

Approximation notes (we do NOT reproduce any historical tool exactly):
  * Co-occurrence is computed leakage-free from ``ctx.hist_sets`` (all draws
    strictly before the predicted date).  Pair count C[i,j] = # past draws
    containing both i and j.  Marginal count m[i] = # past draws containing i.
  * Lift[i,j] = C[i,j] / E[C[i,j]] where E = N * (m[i]/N)*(m[j]/N) is the
    independence expectation (N = #past draws).  >1 means i,j co-occur more than
    chance.
  * Two pool-construction primitives:
      (a) seed_cluster: start from a high-marginal seed, greedily grow the pool
          by always adding the number with the highest summed co-occurrence lift
          to the current pool (a tight mutual cluster).
      (b) pair_union: rank candidate numbers by their best/total pairwise lift
          against a recent-hot anchor set, take the top-S (favors numbers that
          historically travel with recently-active numbers).
  * A spatial-adjacency control (tight consecutive run) is included because
    "cluster" can also mean numerically adjacent numbers, and adjacency is the
    one place a spurious "cluster lift" could hide a zone/recency artifact.

Honest expectation (theorem + E69 + my decisive Q4-drift context): NEGATIVE in
H1.  KL8 draws are ~i.i.d.; co-occurrence lift is sampling noise, so any tail
beat should appear only in H2 (Q4 zone drift) and match the fixed-low control.
"""

from __future__ import annotations

from collections import Counter

import numpy as np

from experiments.e104_precision_core.harness import DayContext

ALL = tuple(range(1, 81))


# ----------------------------------------------------------------------
# Leakage-free co-occurrence statistics (recomputed per day from hist_sets)
# ----------------------------------------------------------------------
def _cooc_lift(hist_sets, window: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (lift[80,80], marginal_count[80]) from the last ``window`` draws.

    lift[i,j] = observed co-occurrence count / independence expectation.
    Diagonal is 0.  Numbers are 0-indexed (n-1).

    Vectorized: build an (n_draws x 80) 0/1 incidence matrix M, then
    cooc = M.T @ M (off-diagonal entries are pair co-occurrence counts) and
    marg = diagonal of M.T @ M = column sums of M."""
    sets = hist_sets[-window:] if window else hist_sets
    n_draws = len(sets)
    if n_draws == 0:
        return np.zeros((80, 80)), np.zeros(80)
    M = np.zeros((n_draws, 80), dtype=np.float32)
    for r, s in enumerate(sets):
        for n in s:
            M[r, n - 1] = 1.0
    gram = M.T @ M  # 80x80; diagonal = marginal counts
    marg = np.diag(gram).astype(float).copy()
    cooc = gram.astype(float)
    np.fill_diagonal(cooc, 0.0)
    p = marg / n_draws  # per-number empirical marginal (~0.25)
    exp = n_draws * np.outer(p, p)  # independence expectation of co-occ count
    with np.errstate(divide="ignore", invalid="ignore"):
        lift = np.where(exp > 0, cooc / exp, 0.0)
    np.fill_diagonal(lift, 0.0)
    return lift, marg


# ----------------------------------------------------------------------
# Primitive (a): greedy tight mutual cluster grown from a seed
# ----------------------------------------------------------------------
def _seed_cluster_selector(window: int, n_grow: int, seed_by: str = "marginal"):
    """Grow a mutually-co-occurring cluster.

    seed: highest-marginal number (most-drawn) OR highest single-pair-lift pair.
    grow: repeatedly add the number maximizing summed co-occ lift to current set,
    until ``n_grow`` numbers; then append remaining numbers ranked by their lift
    to the cluster (so the selector yields a full priority order for any size)."""

    def sel(ctx: DayContext):
        lift, marg = _cooc_lift(ctx.hist_sets, window)
        if marg.sum() == 0:
            return list(ALL)
        if seed_by == "pair":
            flat = np.argmax(lift)
            i, j = divmod(int(flat), 80)
            chosen = [i, j]
        else:
            chosen = [int(np.argmax(marg))]
        chosen_set = set(chosen)
        # greedy growth
        while len(chosen) < n_grow:
            agg = lift[:, list(chosen)].sum(axis=1)
            agg[list(chosen_set)] = -np.inf
            nxt = int(np.argmax(agg))
            chosen.append(nxt)
            chosen_set.add(nxt)
        # priority order for the rest: lift to the cluster, then marginal
        rest = [n for n in range(80) if n not in chosen_set]
        rest_score = lift[:, list(chosen_set)].sum(axis=1)
        rest.sort(key=lambda n: (rest_score[n], marg[n]), reverse=True)
        order = chosen + rest
        return [n + 1 for n in order]

    return sel


# ----------------------------------------------------------------------
# Primitive (b): rank by pairwise co-occ lift against recent-hot anchors
# ----------------------------------------------------------------------
def _anchor_pair_selector(window: int, anchor_window: int, n_anchor: int, agg: str):
    """Rank all numbers by aggregated co-occ lift against the recent-hot anchors.

    anchors = top-``n_anchor`` most-frequent numbers in the last
    ``anchor_window`` draws (numbers currently 'running'); candidate numbers are
    scored by their summed (agg='sum') or max (agg='max') co-occ lift to those
    anchors.  Captures "numbers that travel with what is hot now"."""

    def sel(ctx: DayContext):
        lift, marg = _cooc_lift(ctx.hist_sets, window)
        if marg.sum() == 0:
            return list(ALL)
        hot = Counter()
        for s in ctx.hist_sets[-anchor_window:]:
            hot.update(s)
        anchors = [n - 1 for n, _ in hot.most_common(n_anchor)]
        if not anchors:
            anchors = [int(np.argmax(marg))]
        sub = lift[:, anchors]
        score = sub.max(axis=1) if agg == "max" else sub.sum(axis=1)
        # anchors themselves are valid pool members (hot + central) -> rank them
        # by marginal so they are not penalized by their own zero self-lift
        for a in anchors:
            score[a] = sub[a].sum() + marg[a] / max(1, len(ctx.hist_sets))
        order = sorted(range(80), key=lambda n: (score[n], marg[n]), reverse=True)
        return [n + 1 for n in order]

    return sel


# ----------------------------------------------------------------------
# Spatial-adjacency control: tightest consecutive run (numeric cluster)
# ----------------------------------------------------------------------
def _adjacency_run_selector(window: int):
    """Numeric cluster: rank numbers by recent-window frequency but bias toward
    forming a tight consecutive block.  This is a *control* — adjacency 'cluster'
    is exactly where a zone/recency artifact would masquerade as co-occurrence."""

    def sel(ctx: DayContext):
        c = Counter()
        for s in ctx.hist_sets[-window:]:
            c.update(s)
        # score = own freq + neighbors' freq (favors dense consecutive runs)
        base = np.array([c.get(n, 0) for n in ALL], dtype=float)
        padded = np.concatenate([[0.0], base, [0.0]])
        neigh = padded[:-2] + padded[2:]  # left+right neighbor freq
        score = base + 0.5 * neigh
        order = sorted(range(80), key=lambda n: score[n], reverse=True)
        return [n + 1 for n in order]

    return sel


def get_configs():
    """(name, selector) pairs. Native sizes 25 and 30 are evaluated by the
    runner; selectors yield a full 1..80 priority order so any S works."""
    cfgs = []
    # (a) greedy mutual cluster, seeded by marginal and by best pair, two windows
    for w in (200, 600):
        cfgs.append((f"seed_cluster_marg_w{w}_g25", _seed_cluster_selector(w, 25)))
        cfgs.append((f"seed_cluster_marg_w{w}_g30", _seed_cluster_selector(w, 30)))
        cfgs.append(
            (f"seed_cluster_pair_w{w}_g25", _seed_cluster_selector(w, 25, "pair"))
        )
    # full-history cluster (max stability for the lift estimate)
    cfgs.append(("seed_cluster_marg_wfull_g30", _seed_cluster_selector(0, 30)))
    # (b) anchor-pair: numbers that co-occur with recently-hot anchors
    for aw in (15, 30):
        cfgs.append(
            (f"anchor_sum_w600_a{aw}_n5", _anchor_pair_selector(600, aw, 5, "sum"))
        )
        cfgs.append(
            (f"anchor_max_w600_a{aw}_n5", _anchor_pair_selector(600, aw, 5, "max"))
        )
    cfgs.append(("anchor_sum_wfull_a30_n8", _anchor_pair_selector(0, 30, 8, "sum")))
    # adjacency control
    cfgs.append(("adjacency_run_w50", _adjacency_run_selector(50)))
    return cfgs
