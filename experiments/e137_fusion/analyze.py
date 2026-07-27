#!/usr/bin/env python3
"""E137 — method fusion and complementarity across the full model bank.

User (2026-07-27): "方法之间注意融合、优缺点互补等".

What fusion can and cannot do (stated up front, because it bounds the result)
----------------------------------------------------------------------------
E105 proved a theorem this experiment cannot escape: under i.i.d. draws, ANY
leak-free size-S pool has ``E[hits] = 0.25 * S`` regardless of composition.  So
no fusion rule can raise expected hits at a fixed pool size — not voting, not
probability averaging, not expert routing.  Claiming otherwise would contradict
23 consecutive confirmations (E100-E134).

What complementarity *does* control is the geometry of a multi-pool portfolio:

* Two perfectly correlated methods give one pool's worth of coverage.
* Two decorrelated methods give a larger union, hence more expected hits — but
  only in proportion to how many more numbers you must buy (the size law again).
* For a fixed *budget* of distinct numbers, decorrelation determines how many
  effectively-independent shots you get, and therefore ``P(any pool >= t)`` —
  the one quantity E115/E116 showed is genuinely movable (18.61% for 5 disjoint
  size-12 pools) because it is a variance property, not an EV property.

So this file measures three things, in increasing order of usefulness:

1. accuracy of 6 fusion rules (expected null; reported with BH-FDR control),
2. the complementarity structure of the bank (which families decorrelate),
3. the **effective independent pool count** the bank supports, and whether a
   diversity-maximising subset beats a naive "pick the historically best"
   subset at converting the bank into portfolio coverage.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.stats import hypergeom

EXP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EXP_DIR.parent.parent
E135_RESULTS = PROJECT_ROOT / "experiments" / "e135_multiscale" / "results"
E136_RESULTS = PROJECT_ROOT / "experiments" / "e136_sota2026" / "results"

N_NUMBERS = 80
DRAW_SIZE = 20
POOL_K = 20
BASELINE = 0.25
BOOT_SEED = 20260727
N_BOOT = 2000


def top_k(scores: np.ndarray, k: int = POOL_K) -> set[int]:
    order = np.lexsort((np.arange(N_NUMBERS), -np.asarray(scores, dtype=np.float64)))
    return set((order[:k] + 1).tolist())


def jaccard(a: set, b: set) -> float:
    u = len(a | b)
    return len(a & b) / u if u else 0.0


def bootstrap_ci(values, n_boot: int = N_BOOT, seed: int = BOOT_SEED):
    arr = np.asarray(values, dtype=np.float64)
    if arr.size < 2:
        return (float(arr[0]), float(arr[0])) if arr.size else (0.0, 0.0)
    rng = np.random.default_rng(seed)
    means = arr[rng.integers(0, arr.size, size=(n_boot, arr.size))].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def bh_fdr(pvals: list[float], q: float = 0.05) -> list[bool]:
    n = len(pvals)
    if n == 0:
        return []
    order = np.argsort(pvals)
    reject = np.zeros(n, dtype=bool)
    thresh = 0
    for rank, idx in enumerate(order, start=1):
        if pvals[idx] <= q * rank / n:
            thresh = rank
    for rank, idx in enumerate(order, start=1):
        if rank <= thresh:
            reject[idx] = True
    return reject.tolist()


def one_sided_p(rates, baseline: float = BASELINE, seed: int = BOOT_SEED) -> float:
    arr = np.asarray(rates, dtype=np.float64)
    if arr.size < 2:
        return 1.0
    rng = np.random.default_rng(seed)
    means = arr[rng.integers(0, arr.size, size=(N_BOOT, arr.size))].mean(axis=1)
    return float((means <= baseline).mean())


# ------------------------------------------------------------------ bank load
def load_bank() -> tuple[dict, list[int], list[set]]:
    """Merge the E135 (multi-scale LSTM/xLSTM) and E136 (2026 architectures)
    banks. Both were produced under the identical leak-free contract on the
    same target positions, so their score vectors are directly comparable."""
    plan135 = json.loads((E135_RESULTS / "plan.json").read_text())
    positions = plan135["positions"]
    actuals = [set(a) for a in plan135["actuals"]]

    bank: dict[str, dict] = {}
    for path in sorted(E135_RESULTS.glob("*.npz")):
        z = np.load(path, allow_pickle=True)
        if list(z["positions"]) != positions:
            continue
        bank[path.stem] = {
            "family": str(z["family"]),
            "group": str(z["family"]),
            "probs": z["probs"],
        }
    if (E136_RESULTS / "plan.json").exists():
        for path in sorted(E136_RESULTS.glob("*.npz")):
            z = np.load(path, allow_pickle=True)
            if list(z["positions"]) != positions:
                continue
            bank[path.stem] = {
                "family": str(z["model"]),
                "group": "sota2026",
                "probs": z["probs"],
            }
    for entry in bank.values():
        entry["pools"] = [top_k(p) for p in entry["probs"]]
        # Per-target rank vector (rank 1 == highest score) for calibration-free
        # fusion: models differ wildly in output scale (GatedLinear sums to ~31,
        # HyBDM to ~20), so averaging raw probabilities would silently weight
        # the miscalibrated ones more.
        entry["ranks"] = np.array(
            [(-p).argsort().argsort() for p in entry["probs"]], dtype=np.float32
        )
    return bank, positions, actuals


def rate_of(pools: list[set], actuals: list[set], k: int = POOL_K) -> np.ndarray:
    return np.array([len(p & a) / k for p, a in zip(pools, actuals)], dtype=float)


# ------------------------------------------------------------------ 1. fusion
def fusion_rules(bank: dict, actuals: list[set]) -> list[dict]:
    """Six fusion rules, all leak-free (they only combine same-target outputs)."""
    tags = sorted(bank)
    n_t = len(actuals)
    rules: dict[str, list[set]] = {}

    # (a) mean probability — the naive ensemble.
    stack = np.stack([bank[t]["probs"] for t in tags])  # (M, T, 80)
    rules["prob_mean"] = [top_k(stack[:, i, :].mean(axis=0)) for i in range(n_t)]

    # (b) mean rank — calibration-free version of the same idea.
    rstack = np.stack([bank[t]["ranks"] for t in tags])
    rules["rank_mean"] = [top_k(-rstack[:, i, :].mean(axis=0)) for i in range(n_t)]

    # (c) plurality vote over each model's top-20.
    votes = np.zeros((n_t, N_NUMBERS))
    for t in tags:
        for i, pool in enumerate(bank[t]["pools"]):
            for num in pool:
                votes[i, num - 1] += 1
    rules["vote_top20"] = [top_k(votes[i]) for i in range(n_t)]

    # (d) family-balanced: average within group first so a family with many
    #     configs (LSTM has 48) cannot outvote one with few.
    groups = sorted({b["group"] for b in bank.values()})
    grp_ranks = []
    for g in groups:
        gt = [t for t in tags if bank[t]["group"] == g]
        grp_ranks.append(np.stack([bank[t]["ranks"] for t in gt]).mean(axis=0))
    gstack = np.stack(grp_ranks)
    rules["family_balanced"] = [
        top_k(-gstack[:, i, :].mean(axis=0)) for i in range(n_t)
    ]

    # (e) diversity-greedy subset then vote (see greedy_diverse_subset).
    div_tags = greedy_diverse_subset(bank, n_select=8)
    dstack = np.stack([bank[t]["ranks"] for t in div_tags])
    rules["diverse8_rankmean"] = [
        top_k(-dstack[:, i, :].mean(axis=0)) for i in range(n_t)
    ]

    # (f) max-confidence: for each number take its best score across models —
    #     the "optimistic" fusion, opposite inductive bias to averaging.
    rules["max_score"] = [top_k(stack[:, i, :].max(axis=0)) for i in range(n_t)]

    rows = []
    for name, pools in rules.items():
        rates = rate_of(pools, actuals)
        lo, hi = bootstrap_ci(rates)
        rows.append(
            {
                "rule": name,
                "mean_rate": round(float(rates.mean()), 4),
                "mean_hits": round(float(rates.mean() * POOL_K), 3),
                "max_hits": int(rates.max() * POOL_K),
                "ci_lo": round(lo, 4),
                "ci_hi": round(hi, 4),
                "beats_raw": bool(lo > BASELINE),
                "p_one_sided": round(one_sided_p(rates), 4),
            }
        )
    for row, f in zip(rows, bh_fdr([r["p_one_sided"] for r in rows])):
        row["beats_fdr"] = bool(f)
    return sorted(rows, key=lambda r: -r["mean_rate"])


# ------------------------------------------------- 2. complementarity structure
def group_complementarity(bank: dict) -> dict:
    """Mean pairwise Jaccard within and between groups.

    Lower == more complementary. This is what tells you which families are worth
    combining and which are redundant duplicates of each other.
    """
    groups = sorted({b["group"] for b in bank.values()})
    by_group = {g: [t for t in sorted(bank) if bank[t]["group"] == g] for g in groups}
    out = {"groups": {g: len(v) for g, v in by_group.items()}, "matrix": {}}
    for i, ga in enumerate(groups):
        for gb in groups[i:]:
            vals = []
            for ta in by_group[ga]:
                for tb in by_group[gb]:
                    if ta >= tb and ga == gb:
                        continue
                    if ga != gb or ta < tb:
                        vals.append(
                            float(
                                np.mean(
                                    [
                                        jaccard(x, y)
                                        for x, y in zip(
                                            bank[ta]["pools"], bank[tb]["pools"]
                                        )
                                    ]
                                )
                            )
                        )
            if vals:
                out["matrix"][f"{ga}|{gb}"] = round(float(np.mean(vals)), 4)
    return out


def greedy_diverse_subset(bank: dict, n_select: int = 8) -> list[str]:
    """Greedily pick configs that minimise mean Jaccard to those already picked.

    Deterministic: seeds with the alphabetically first tag so re-runs match.
    """
    tags = sorted(bank)
    if len(tags) <= n_select:
        return tags
    chosen = [tags[0]]
    while len(chosen) < n_select:
        best, best_j = None, None
        for t in tags:
            if t in chosen:
                continue
            j = float(
                np.mean(
                    [
                        np.mean(
                            [
                                jaccard(x, y)
                                for x, y in zip(bank[t]["pools"], bank[c]["pools"])
                            ]
                        )
                        for c in chosen
                    ]
                )
            )
            if best_j is None or j < best_j:
                best, best_j = t, j
        chosen.append(best)
    return chosen


# ----------------------------------------- 3. effective pool count / portfolio
def union_efficiency(bank: dict, tag_sets: dict, actuals: list[set]) -> dict:
    """For each candidate subset: how many distinct numbers must you buy, and
    what do you get for them?

    The size law says ``E[hits] = 0.25 * |union|``.  So the honest metric is not
    hits (which you can always raise by buying more numbers) but whether the
    realised hits track ``0.25 * |union|`` — and how large a union a given
    subset produces, i.e. how non-redundant it is.
    """
    out = {}
    for name, tags in tag_sets.items():
        unions = [
            set().union(*[bank[t]["pools"][i] for t in tags])
            for i in range(len(actuals))
        ]
        sizes = np.array([len(u) for u in unions], dtype=float)
        hits = np.array([len(u & a) for u, a in zip(unions, actuals)], dtype=float)
        density = hits / np.maximum(sizes, 1)
        lo, hi = bootstrap_ci(density)
        out[name] = {
            "n_methods": len(tags),
            "mean_union_size": round(float(sizes.mean()), 2),
            "mean_hits": round(float(hits.mean()), 3),
            "expected_hits_size_law": round(float(0.25 * sizes.mean()), 3),
            "mean_density": round(float(density.mean()), 4),
            "density_ci": [round(lo, 4), round(hi, 4)],
            # Redundancy: 1.0 == fully disjoint pools, lower == overlapping.
            "coverage_efficiency": round(float(sizes.mean() / (POOL_K * len(tags))), 4),
        }
    return out


def effective_pool_count(bank: dict, tags: list[str]) -> dict:
    """How many *effectively independent* size-20 shots does a subset give?

    Uses mean pairwise Jaccard as the correlation proxy: identical pools
    (J=1) collapse to one shot, disjoint pools (J=0) give one shot each.
    ``K_eff = K / (1 + (K-1) * Jbar)`` is the standard design-effect form applied
    to set overlap.
    """
    K = len(tags)
    if K < 2:
        return {"K": K, "mean_jaccard": 0.0, "k_eff": float(K)}
    vals = []
    for i, ta in enumerate(tags):
        for tb in tags[i + 1 :]:
            vals.append(
                float(
                    np.mean(
                        [
                            jaccard(x, y)
                            for x, y in zip(bank[ta]["pools"], bank[tb]["pools"])
                        ]
                    )
                )
            )
    jbar = float(np.mean(vals))
    return {
        "K": K,
        "mean_jaccard": round(jbar, 4),
        "k_eff": round(K / (1 + (K - 1) * jbar), 3),
    }


def disjoint_portfolio_tail(n_pools: int, size: int, threshold: float = 0.5) -> dict:
    """Exact hypergeometric tail for the *ideal* disjoint portfolio — the ceiling
    any real (overlapping) portfolio is measured against.  Mirrors E115."""
    need = int(np.ceil(threshold * size))
    p_one = float(hypergeom.sf(need - 1, N_NUMBERS, DRAW_SIZE, size))
    return {
        "pool_size": size,
        "n_pools": n_pools,
        "need_hits": need,
        "p_single_pool": round(p_one, 5),
        "p_any_pool": round(1 - (1 - p_one) ** n_pools, 5),
    }


def main() -> int:
    bank, positions, actuals = load_bank()
    print(f"bank: {len(bank)} configs x {len(actuals)} leak-free targets")
    groups = {}
    for b in bank.values():
        groups[b["group"]] = groups.get(b["group"], 0) + 1
    print("groups:", groups)

    fusion = fusion_rules(bank, actuals)
    comp = group_complementarity(bank)
    diverse8 = greedy_diverse_subset(bank, n_select=8)

    # Naive "pick the historically best" subset — the selection E107/E110 showed
    # tends to pick mutually correlated methods.
    per_method = sorted(
        ((float(rate_of(b["pools"], actuals).mean()), t) for t, b in bank.items()),
        reverse=True,
    )
    top8 = [t for _, t in per_method[:8]]

    subsets = {
        "diverse8": diverse8,
        "top8_by_rate": top8,
        "lstm_only8": sorted([t for t in bank if bank[t]["group"] == "lstm"])[:8],
    }
    if any(b["group"] == "sota2026" for b in bank.values()):
        subsets["sota2026_all"] = sorted(
            [t for t in bank if bank[t]["group"] == "sota2026"]
        )[:8]

    report = {
        "n_configs": len(bank),
        "n_targets": len(actuals),
        "groups": groups,
        "baseline": BASELINE,
        "fusion_rules": fusion,
        "any_fusion_beats_fdr": any(r["beats_fdr"] for r in fusion),
        "complementarity": comp,
        "diverse8_tags": diverse8,
        "top8_by_rate_tags": top8,
        "effective_pool_count": {
            name: effective_pool_count(bank, tags) for name, tags in subsets.items()
        },
        "union_efficiency": union_efficiency(bank, subsets, actuals),
        "disjoint_ceiling": {
            f"{k}x{s}": disjoint_portfolio_tail(k, s)
            for k, s in ((5, 12), (4, 20), (8, 10), (10, 8))
        },
    }
    (EXP_DIR / "e137_results.json").write_text(json.dumps(report, indent=2))

    print("\n--- fusion rules (leak-free) ---")
    for r in fusion:
        print(
            f"  {r['rule']:20s} rate={r['mean_rate']:.4f} CI[{r['ci_lo']:.4f},{r['ci_hi']:.4f}]"
            f" hits={r['mean_hits']:.2f} fdr={r['beats_fdr']}"
        )
    print(f"\nany fusion rule beats 0.25 under FDR: {report['any_fusion_beats_fdr']}")
    print(
        "\n--- complementarity (mean pairwise Jaccard; lower = more complementary) ---"
    )
    for k, v in sorted(comp["matrix"].items(), key=lambda kv: kv[1]):
        print(f"  {k:28s} {v:.4f}")
    print("\n--- effective independent pools ---")
    for k, v in report["effective_pool_count"].items():
        print(f"  {k:16s} K={v['K']} Jbar={v['mean_jaccard']:.4f} K_eff={v['k_eff']}")
    print("\n--- union efficiency ---")
    for k, v in report["union_efficiency"].items():
        print(
            f"  {k:16s} union={v['mean_union_size']:.1f} hits={v['mean_hits']:.2f} "
            f"(size-law {v['expected_hits_size_law']:.2f}) eff={v['coverage_efficiency']:.3f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
