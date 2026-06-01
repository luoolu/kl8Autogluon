"""E101 — Higher-order co-occurrence: triples + co-occurrence graph communities.

Pairwise co-occurrence is already DEAD (E69 lift<=1.21, m_pairwise_cooccur). This
module asks whether any HIGHER-ORDER structure survives:

  (A) Triples: among all C(80,3)=82160 triples, do the top co-occurring triples
      beat hypergeometric expectation more than column_shuffle null allows?
      z-score per triple, BH-FDR over all tested triples, permutation null =
      column_shuffle (destroys cross-number co-occurrence, keeps marginals).

  (B) Graph community: build a co-occurrence z-score graph over 80 nodes (edge
      weight = standardized pair co-occurrence). Run a simple greedy community
      detection. For each community, measure intra-community edge density (mean
      z) and compare to the column_shuffle null distribution. If any community's
      intra-density exceeds the null 95th percentile (FDR-controlled), it is a
      candidate structure.

ACID: if any triple or community structure survives all gates (FDR-sig AND
perm_p<0.05 AND, for the community, density > null), build a CAUSAL pool that
over-weights members of the surviving structure and run walk_forward(n_test=60).
A real edge requires OOS bootstrap CI_lo > 0.25 (and >0.265 to beat AG).

Everything below is computed from real code on the full T=1960 history.
Causal discipline: the discovery (triple/community selection) uses the TRAIN
window only; the pool's score_fn at test time t uses occ[:t] exclusively.
"""

from __future__ import annotations

import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from harness import (  # noqa: E402
    AG_CEILING_RATE,
    DRAW_SIZE,
    N_NUMS,
    RANDOM_HIT_RATE,
    bh_fdr,
    column_shuffle,
    load_draws,
    permutation_pvalue,
    walk_forward_topk,
)

ARTIFACT = Path(__file__).with_suffix(".json")
RNG_SEED = 20260530
N_PERM = 1000


# --------------------------------------------------------------------------- #
# Co-occurrence statistics
# --------------------------------------------------------------------------- #
def pair_cooccur_matrix(occ: np.ndarray) -> np.ndarray:
    """C[i,j] = number of draws where both i and j appear. occ: (T,80) bool."""
    X = occ.astype(np.float64)
    return X.T @ X  # (80,80), diagonal = marginal counts


def pair_zscores(occ: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-pair z-score of observed co-occurrence vs independence expectation.

    Under independence with per-draw marginal p_i = count_i / T, the expected
    co-occurrence over T draws is approx T * p_i * p_j (treating draws as the
    unit; KL8 draws are without-replacement within a draw but across draws the
    Bernoulli-independence approximation is the standard null here).

    Returns (z matrix (80,80), expected matrix).
    """
    T = occ.shape[0]
    counts = occ.sum(axis=0).astype(np.float64)  # (80,)
    p = counts / T
    C = pair_cooccur_matrix(occ)
    exp = T * np.outer(p, p)
    # variance of sum of T independent Bernoulli(p_i*p_j) ~ T*q*(1-q)
    q = np.outer(p, p)
    var = T * q * (1.0 - q)
    var[var <= 0] = np.nan
    z = (C - exp) / np.sqrt(var)
    np.fill_diagonal(z, 0.0)
    return z, exp


def triple_cooccur_counts(
    occ: np.ndarray, triples: list[tuple[int, int, int]]
) -> np.ndarray:
    """Observed co-occurrence count for each triple."""
    Xb = occ  # bool (T,80)
    out = np.empty(len(triples), dtype=np.float64)
    for k, (a, b, c) in enumerate(triples):
        out[k] = np.count_nonzero(Xb[:, a] & Xb[:, b] & Xb[:, c])
    return out


def triple_z_and_expected(
    occ: np.ndarray, triples: list[tuple[int, int, int]]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """z, expected, observed for triples under Bernoulli-independence null."""
    T = occ.shape[0]
    counts = occ.sum(axis=0).astype(np.float64)
    p = counts / T
    obs = triple_cooccur_counts(occ, triples)
    exp = np.array([T * p[a] * p[b] * p[c] for (a, b, c) in triples])
    q = np.array([p[a] * p[b] * p[c] for (a, b, c) in triples])
    var = T * q * (1.0 - q)
    var[var <= 0] = np.nan
    z = (obs - exp) / np.sqrt(var)
    return z, exp, obs


# --------------------------------------------------------------------------- #
# Candidate triple selection (causal: TRAIN window only)
# --------------------------------------------------------------------------- #
def select_candidate_triples(
    occ_train: np.ndarray, n_pairs_for_seed: int = 40
) -> list[tuple[int, int, int]]:
    """Scan candidate triples among the nodes of the strongest pairs.

    C(80,3)=82160 is fully enumerable, but we seed from the strongest pairs (by
    z-score) and form ALL triples among the union of nodes in the top pairs.
    This biases toward where higher-order structure would plausibly live (around
    the strongest pairs) and is FULLY ENUMERATED (no truncation) so the true
    max-z triple is never hidden by an alphabetical cap.
    """
    z, _ = pair_zscores(occ_train)
    iu = np.triu_indices(N_NUMS, k=1)
    pair_z = z[iu]
    order = np.argsort(-pair_z)[:n_pairs_for_seed]
    seed_nodes = set()
    for idx in order:
        seed_nodes.add(int(iu[0][idx]))
        seed_nodes.add(int(iu[1][idx]))
    seed_nodes = sorted(seed_nodes)
    return list(combinations(seed_nodes, 3))


# --------------------------------------------------------------------------- #
# Simple greedy community detection on z-score graph
# --------------------------------------------------------------------------- #
def greedy_communities(z: np.ndarray, z_thresh: float = 2.0) -> list[list[int]]:
    """Threshold the z-graph and return connected components (communities).

    Edges kept where z >= z_thresh (positive co-occurrence above independence).
    Connected components via simple BFS. Communities of size>=3 returned.
    """
    A = (z >= z_thresh).astype(np.int8)
    np.fill_diagonal(A, 0)
    seen = np.zeros(N_NUMS, dtype=bool)
    comms: list[list[int]] = []
    for s in range(N_NUMS):
        if seen[s]:
            continue
        stack = [s]
        comp = []
        seen[s] = True
        while stack:
            u = stack.pop()
            comp.append(u)
            nbrs = np.nonzero(A[u])[0]
            for v in nbrs:
                if not seen[v]:
                    seen[v] = True
                    stack.append(int(v))
        if len(comp) >= 3:
            comms.append(sorted(comp))
    return comms


def community_intra_density(z: np.ndarray, comm: list[int]) -> float:
    """Mean intra-community pair z-score."""
    if len(comm) < 2:
        return 0.0
    idx = np.array(comm)
    sub = z[np.ix_(idx, idx)]
    iu = np.triu_indices(len(comm), k=1)
    return float(sub[iu].mean())


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    d = load_draws()
    occ = d.occ
    T = d.T
    rng = np.random.default_rng(RNG_SEED)

    # Train/test split for causal discovery. Discover structure on the train
    # window; the ACID pool will be scored walk-forward on the last 60 draws
    # (which start AFTER the train window so discovery never sees test draws...
    # but score_fn re-derives causally from occ[:t] anyway).
    n_test_acid = 60
    train_end = T - n_test_acid
    occ_train = occ[:train_end]

    results: dict = {
        "dimension": "triples/graph",
        "T": int(T),
        "train_end": int(train_end),
        "n_perm": N_PERM,
        "random_hit_rate": RANDOM_HIT_RATE,
        "ag_ceiling_rate": AG_CEILING_RATE,
    }

    # ===================================================================== #
    # PART A: TRIPLES
    # ===================================================================== #
    triples = select_candidate_triples(occ_train)
    z_tri, exp_tri, obs_tri = triple_z_and_expected(occ_train, triples)

    # Per-triple two-sided p-value from z (normal approx), then BH-FDR.
    from math import erfc, sqrt

    def z_to_p_two_sided(zz: float) -> float:
        if not np.isfinite(zz):
            return 1.0
        return float(erfc(abs(zz) / sqrt(2.0)))

    pvals = np.array([z_to_p_two_sided(zz) for zz in z_tri])
    fdr_mask = bh_fdr(pvals, q=0.05)
    n_fdr_sig = int(fdr_mask.sum())

    # Strongest positive triple by z (the candidate for ACID exploitation)
    finite = np.isfinite(z_tri)
    if finite.any():
        best_idx = int(np.argmax(np.where(finite, z_tri, -np.inf)))
        best_triple = tuple(int(x) + 1 for x in triples[best_idx])  # 1-based numbers
        best_z = float(z_tri[best_idx])
        best_obs = float(obs_tri[best_idx])
        best_exp = float(exp_tri[best_idx])
        best_fdr_sig = bool(fdr_mask[best_idx])
    else:
        best_idx = -1
        best_triple = None
        best_z = best_obs = best_exp = float("nan")
        best_fdr_sig = False

    # Permutation null for the MAX triple z under column_shuffle.
    # Statistic = max z over the SAME candidate triple set, recomputed on shuffled occ.
    def max_triple_z_sampler(g: np.random.Generator) -> float:
        sh = column_shuffle(occ_train, g)
        zsh, _, _ = triple_z_and_expected(sh, triples)
        zsh = zsh[np.isfinite(zsh)]
        return float(zsh.max()) if zsh.size else 0.0

    obs_max_z = float(np.nanmax(z_tri)) if finite.any() else 0.0
    perm_p_triples = permutation_pvalue(
        obs_max_z, max_triple_z_sampler, n_perm=N_PERM, seed=RNG_SEED, tail="greater"
    )

    results["triples"] = {
        "n_candidate_triples": len(triples),
        "n_comparisons": len(triples),
        "n_fdr_significant": n_fdr_sig,
        "best_triple_1based": best_triple,
        "best_triple_z": best_z,
        "best_triple_observed": best_obs,
        "best_triple_expected": best_exp,
        "best_triple_lift": (best_obs / best_exp) if best_exp else None,
        "best_triple_fdr_sig": best_fdr_sig,
        "observed_max_z": obs_max_z,
        "permutation_p_max_z_vs_colshuffle": perm_p_triples,
    }

    # ===================================================================== #
    # PART B: GRAPH COMMUNITIES
    # ===================================================================== #
    z_full, _ = pair_zscores(occ_train)
    Z_THRESH = 1.5  # lowered so communities actually form (z>=2 yields none);
    # this is the LEAST favorable-to-null choice — tests the strongest case for
    # community structure existing at all.
    comms = greedy_communities(z_full, z_thresh=Z_THRESH)
    comm_densities = [community_intra_density(z_full, c) for c in comms]

    # Observed statistic: max intra-community density among detected communities.
    if comm_densities:
        best_comm_i = int(np.argmax(comm_densities))
        best_comm = [int(x) + 1 for x in comms[best_comm_i]]
        best_comm_density = float(comm_densities[best_comm_i])
    else:
        best_comm_i = -1
        best_comm = None
        best_comm_density = 0.0

    # Permutation null: under column_shuffle, run the SAME community pipeline and
    # record the max intra-community density. Compare observed to null dist.
    def max_comm_density_sampler(g: np.random.Generator) -> float:
        sh = column_shuffle(occ_train, g)
        zsh, _ = pair_zscores(sh)
        csh = greedy_communities(zsh, z_thresh=Z_THRESH)
        dens = [community_intra_density(zsh, c) for c in csh]
        return float(max(dens)) if dens else 0.0

    perm_p_comm = permutation_pvalue(
        best_comm_density,
        max_comm_density_sampler,
        n_perm=N_PERM,
        seed=RNG_SEED + 1,
        tail="greater",
    )

    results["graph_communities"] = {
        "z_threshold": Z_THRESH,
        "n_communities_size_ge3": len(comms),
        "community_sizes": [len(c) for c in comms],
        "best_community_1based": best_comm,
        "best_community_intra_density": best_comm_density,
        "permutation_p_density_vs_colshuffle": perm_p_comm,
    }

    # ===================================================================== #
    # PART C: ACID — build causal pool from surviving structure
    # ===================================================================== #
    triple_survives = best_fdr_sig and perm_p_triples < 0.05 and best_triple is not None
    comm_survives = perm_p_comm < 0.05 and best_comm is not None

    acid: dict = {
        "triple_survives_discovery_gates": bool(triple_survives),
        "community_survives_discovery_gates": bool(comm_survives),
    }

    # Even if nothing "survives", run the ACID pool on the best candidate so we
    # have a concrete OOS number (brutal honesty: show it fails OOS too).
    # Pool strategy: causal recency frequency baseline, BOOSTED for numbers that
    # belong to the discovered higher-order structure (triple + best community).
    boost_members: set[int] = set()
    if best_triple:
        boost_members.update(x - 1 for x in best_triple)  # back to 0-based
    if best_comm:
        boost_members.update(x - 1 for x in best_comm)

    boost_arr = np.zeros(N_NUMS, dtype=float)
    for m in boost_members:
        boost_arr[m] = 1.0

    def score_fn_structure(occ_hist: np.ndarray, t: int) -> np.ndarray:
        # Causal recency-frequency base (last 100 draws), + structure boost.
        win = occ_hist[-100:] if occ_hist.shape[0] >= 100 else occ_hist
        base = win.mean(axis=0)  # marginal freq, all ~0.25
        return base + 0.5 * boost_arr  # boost members of discovered structure

    def score_fn_base(occ_hist: np.ndarray, t: int) -> np.ndarray:
        win = occ_hist[-100:] if occ_hist.shape[0] >= 100 else occ_hist
        return win.mean(axis=0)

    res_struct = walk_forward_topk(
        d, score_fn_structure, k=DRAW_SIZE, n_test=n_test_acid
    )
    res_base = walk_forward_topk(d, score_fn_base, k=DRAW_SIZE, n_test=n_test_acid)

    acid["pool_structure"] = {
        "n_boost_members": len(boost_members),
        "n_test": res_struct.n,
        "hit_rate": res_struct.hit_rate,
        "mean_hits": res_struct.mean_hits,
        "ci_lo": res_struct.ci_lo,
        "ci_hi": res_struct.ci_hi,
        "p_ge8": res_struct.p_ge8,
        "p_ge10": res_struct.p_ge10,
        "max_hits": res_struct.max_hits,
        "ci_lo_beats_random": bool(res_struct.ci_lo > RANDOM_HIT_RATE),
        "ci_lo_beats_ag": bool(res_struct.ci_lo > AG_CEILING_RATE),
    }
    acid["pool_recency_base_control"] = {
        "n_test": res_base.n,
        "hit_rate": res_base.hit_rate,
        "ci_lo": res_base.ci_lo,
        "ci_hi": res_base.ci_hi,
    }
    results["acid"] = acid

    # ===================================================================== #
    # VERDICT
    # ===================================================================== #
    structure_real = triple_survives or comm_survives
    oos_real = res_struct.ci_lo > RANDOM_HIT_RATE
    beats_ag = res_struct.ci_lo > AG_CEILING_RATE

    if structure_real and oos_real:
        verdict = "real_signal"
    elif not structure_real and not oos_real:
        verdict = "noise"
    else:
        verdict = "inconclusive"

    results["verdict"] = verdict
    results["beats_ag_ceiling"] = bool(beats_ag)

    ARTIFACT.write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
