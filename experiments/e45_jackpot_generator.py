#!/usr/bin/env python3
"""E45 Phase 1-2: Jackpot-seeking WE cell group generator.

High-variance alternative to E43. Explicitly optimizes P(any group >= K hits)
by minimizing cross-group correlation while preserving per-group expected hits.

Three strategies:
    setcover  — Greedy λ-penalty set-cover (default)
    partition — Hard partition of top-scored pool into near-disjoint groups
    hybrid    — setcover with fallback to top-scored to fill n_groups
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from experiments.e43_cell_pattern_generator import (  # noqa: E402
    Cell, _load_artifacts, _load_prev_actual, load_today_cells,
    group_ok, score_group,
)

PRED_DIR = PROJECT_ROOT / "Forecasted" / "kl8"


# ---------------------------------------------------------------------------
# Candidate pool
# ---------------------------------------------------------------------------


def build_candidates(cells: list[Cell], n: int, pair_lift: dict,
                     pool_size: int = 8000, elite_m: int = 30,
                     seed: int = 2026) -> list[tuple[float, list[Cell]]]:
    rng = random.Random(seed)
    elite = cells[:min(elite_m, len(cells))]

    out: dict[frozenset[int], tuple[float, list[Cell]]] = {}
    # Elite enumeration (shuffled)
    elite_combos = list(combinations(elite, n))
    rng.shuffle(elite_combos)
    ELITE_CAP = min(4000, pool_size // 2)
    for combo in elite_combos:
        if not group_ok(list(combo), n):
            continue
        key = frozenset(c.number for c in combo)
        if key in out:
            continue
        s = score_group(list(combo), pair_lift)
        out[key] = (s, list(combo))
        if len(out) >= ELITE_CAP:
            break
    # Random fill
    attempts = 0
    target = pool_size
    while len(out) < target and attempts < target * 5:
        attempts += 1
        combo = rng.sample(cells, n)
        if not group_ok(combo, n):
            continue
        key = frozenset(c.number for c in combo)
        if key in out:
            continue
        out[key] = (score_group(combo, pair_lift), combo)
    return sorted(out.values(), key=lambda x: -x[0])


# ---------------------------------------------------------------------------
# Strategy C: set-cover greedy (default)
# ---------------------------------------------------------------------------


def select_setcover(candidates: list[tuple[float, list[Cell]]], n: int,
                    n_groups: int, overlap_lambda: float = 0.25,
                    max_overlap: int = 5) -> list[list[Cell]]:
    """Greedy: start with top-scored; each subsequent pick maximizes
        value(c) = raw_score(c) - λ × max_overlap_with_chosen(c)
    subject to pairwise intersection <= max_overlap with every chosen group."""
    if not candidates:
        return []
    chosen: list[list[Cell]] = []
    chosen_sets: list[frozenset[int]] = []

    # Normalize raw score to 0-1 for comparable λ weighting
    scores = np.array([s for s, _ in candidates])
    s_lo, s_hi = scores.min(), scores.max()
    s_range = max(s_hi - s_lo, 1e-9)

    # Seed = top-scored
    top_s, top_g = candidates[0]
    chosen.append(top_g)
    chosen_sets.append(frozenset(c.number for c in top_g))

    while len(chosen) < n_groups:
        best_i = -1
        best_val = -float("inf")
        for i, (raw, grp) in enumerate(candidates):
            if raw < s_lo:
                continue
            key = frozenset(c.number for c in grp)
            # Skip if we already picked this combo
            if key in chosen_sets:
                continue
            overlaps = [len(key & cs) for cs in chosen_sets]
            max_ov = max(overlaps)
            if max_ov > max_overlap:
                continue
            norm_raw = (raw - s_lo) / s_range
            val = norm_raw - overlap_lambda * (max_ov / n)
            if val > best_val:
                best_val = val
                best_i = i
        if best_i < 0:
            # Relax max_overlap by 1 and retry once
            if max_overlap < n:
                max_overlap += 1
                continue
            break
        _, pick = candidates[best_i]
        chosen.append(pick)
        chosen_sets.append(frozenset(c.number for c in pick))
    return chosen


# ---------------------------------------------------------------------------
# Strategy A: hard partition
# ---------------------------------------------------------------------------


def select_partition(cells: list[Cell], n: int, n_groups: int,
                     pair_lift: dict, seed: int = 2026) -> list[list[Cell]]:
    """Divide deduped pool into disjoint n-blocks by cell_rate rank,
    then generate n_groups variants with minor perturbations."""
    rng = random.Random(seed)
    if len(cells) < n:
        return []
    # Primary blocks: pool // n disjoint groups
    block_count = len(cells) // n  # e.g. 80 // 10 = 8
    blocks: list[list[Cell]] = [cells[i * n:(i + 1) * n] for i in range(block_count)]
    # Filter blocks by group_ok
    blocks = [b for b in blocks if group_ok(b, n)]
    if not blocks:
        return []
    chosen: list[list[Cell]] = list(blocks)
    # Fill to n_groups via perturbations: swap 1-2 cells with next-tier
    attempts = 0
    seen = {frozenset(c.number for c in g) for g in chosen}
    while len(chosen) < n_groups and attempts < n_groups * 100:
        attempts += 1
        base = rng.choice(blocks)
        # swap 1-2 random positions with random non-block cells
        k_swap = rng.choice([1, 2])
        swap_out = rng.sample(range(n), k_swap)
        not_in = [c for c in cells if c.number not in {b.number for b in base}]
        if len(not_in) < k_swap:
            continue
        swap_in = rng.sample(not_in, k_swap)
        trial = list(base)
        for pos, new in zip(swap_out, swap_in):
            trial[pos] = new
        if not group_ok(trial, n):
            continue
        key = frozenset(c.number for c in trial)
        if key in seen:
            continue
        chosen.append(trial)
        seen.add(key)
    return chosen


# ---------------------------------------------------------------------------
# Strategy Hybrid
# ---------------------------------------------------------------------------


def select_hybrid(candidates: list[tuple[float, list[Cell]]], n: int,
                  n_groups: int, overlap_lambda: float = 0.25,
                  max_overlap: int = 5) -> list[list[Cell]]:
    setcov = select_setcover(candidates, n, n_groups, overlap_lambda, max_overlap)
    if len(setcov) >= n_groups:
        return setcov
    # Fill remaining slots with next highest-score non-duplicate
    chosen_keys = {frozenset(c.number for c in g) for g in setcov}
    for _s, combo in candidates:
        if len(setcov) >= n_groups:
            break
        key = frozenset(c.number for c in combo)
        if key in chosen_keys:
            continue
        setcov.append(combo)
        chosen_keys.add(key)
    return setcov


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


def generate(date_str: str, n: int, n_groups: int, strategy: str = "setcover",
             seed: int = 2026, overlap_lambda: float = 0.25,
             max_overlap: int = 5) -> tuple[list[list[Cell]], dict]:
    art = _load_artifacts()
    exclude = _load_prev_actual(date_str)
    cells = load_today_cells(date_str, art, exclude)
    if len(cells) < n:
        raise RuntimeError(f"Pool too small after exclusions: {len(cells)}")

    if strategy == "partition":
        chosen = select_partition(cells, n, n_groups, art["pair_lift"], seed=seed)
    else:
        cands = build_candidates(cells, n, art["pair_lift"], seed=seed,
                                 pool_size=10000, elite_m=30)
        if strategy == "setcover":
            chosen = select_setcover(cands, n, n_groups, overlap_lambda, max_overlap)
        elif strategy == "hybrid":
            chosen = select_hybrid(cands, n, n_groups, overlap_lambda, max_overlap)
        else:
            raise ValueError(f"Unknown strategy {strategy}")

    summary = {
        "date": date_str, "n": n, "n_groups": len(chosen),
        "strategy": strategy, "pool_size": len(cells),
        "overlap_lambda": overlap_lambda, "max_overlap": max_overlap,
        "excluded_prev_draw": sorted(exclude),
    }
    return chosen, summary


def write_csv(groups: list[list[Cell]], n: int, date_str: str,
              suffix: str = "jackpot") -> Path:
    out_dir = PRED_DIR / date_str
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"we_{suffix}_{n}.csv"
    with open(path, "w") as f:
        f.write("groups," + ",".join(f"num_{i+1}" for i in range(n)) + "\n")
        for gi, grp in enumerate(groups):
            nums = sorted(c.number for c in grp)[:n]
            f.write(f"g{gi+1}," + ",".join(str(v) for v in nums) + "\n")
    return path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", required=True)
    parser.add_argument("--n", type=int, default=10)
    parser.add_argument("--n-groups", type=int, default=75)
    parser.add_argument("--strategy", default="setcover",
                        choices=["setcover", "partition", "hybrid"])
    parser.add_argument("--lambda-overlap", type=float, default=0.25)
    parser.add_argument("--max-overlap", type=int, default=5)
    parser.add_argument("--suffix", default="jackpot")
    args = parser.parse_args()

    groups, summary = generate(args.date, args.n, args.n_groups,
                               strategy=args.strategy, seed=2026,
                               overlap_lambda=args.lambda_overlap,
                               max_overlap=args.max_overlap)
    # Diagnostic: pairwise intersect
    sets = [frozenset(c.number for c in g) for g in groups]
    if len(sets) >= 2:
        off = [len(a & b) for i, a in enumerate(sets) for b in sets[i + 1:]]
        summary["pair_intersect_mean"] = float(np.mean(off))
        summary["pair_intersect_max"] = int(max(off))
    freq = Counter(c.number for g in groups for c in g)
    summary["coverage"] = len(freq)
    summary["max_freq"] = max(freq.values()) if freq else 0

    csv_path = write_csv(groups, args.n, args.date, suffix=args.suffix)
    json_path = PRED_DIR / args.date / f"we_{args.suffix}_{args.n}_summary.json"
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False, default=int)

    print(f"[E45/{args.strategy}] groups={len(groups)}, "
          f"intersect_mean={summary.get('pair_intersect_mean', 0):.2f}, "
          f"coverage={summary['coverage']}/80, max_freq={summary['max_freq']}")
    print(f"[E45] saved {csv_path}")
    print(f"[E45] saved {json_path}")


if __name__ == "__main__":
    main()
