#!/usr/bin/env python3
"""E45 Phase 0: Correlation probe for E43 output.

Measures:
    - Pairwise intersection distribution across today's 75 groups
    - Effective independent groups (by eigen of intersection matrix)
    - Per-day hit-correlation across 30 days (how often groups hit together)
"""
from __future__ import annotations

import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def load_groups(path: Path) -> list[set[int]]:
    df = pd.read_csv(path)
    cols = [c for c in df.columns if c.startswith("num_")]
    return [set(map(int, row)) for row in df[cols].to_numpy()]


def pairwise_intersect(groups: list[set[int]]) -> np.ndarray:
    n = len(groups)
    m = np.zeros((n, n), dtype=np.int32)
    for i, j in combinations(range(n), 2):
        k = len(groups[i] & groups[j])
        m[i, j] = m[j, i] = k
    return m


def report(name: str, groups: list[set[int]]) -> dict:
    n = len(groups)
    if n < 2:
        return {}
    m = pairwise_intersect(groups)
    off = m[np.triu_indices(n, 1)]
    # Hit-correlation surrogate: effective rank from similarity
    sim = m / max(1, len(next(iter(groups))))  # normalize by group size
    np.fill_diagonal(sim, 1.0)
    eigs = np.linalg.eigvalsh(sim)
    eff_rank = (eigs.sum() ** 2) / (eigs ** 2).sum()
    out = {
        "name": name,
        "n_groups": n,
        "intersect_mean": float(off.mean()),
        "intersect_p50": float(np.percentile(off, 50)),
        "intersect_p95": float(np.percentile(off, 95)),
        "intersect_min": int(off.min()),
        "intersect_max": int(off.max()),
        "effective_rank": float(eff_rank),
    }
    print(f"\n=== {name} ===")
    print(f"n_groups={n}")
    print(f"pairwise intersect: mean={out['intersect_mean']:.2f}, "
          f"P50={out['intersect_p50']:.0f}, P95={out['intersect_p95']:.0f}, "
          f"min={out['intersect_min']}, max={out['intersect_max']}")
    print(f"effective_rank (participation ratio) = {eff_rank:.1f}")
    return out


def main() -> None:
    today = PROJECT_ROOT / "Forecasted" / "kl8" / "2026-04-15"
    results = []
    for fname in ("we_cell_groups_10.csv", "we_cell_groups_9.csv", "we_groups_10.csv", "we_groups_9.csv"):
        path = today / fname
        if not path.exists():
            continue
        groups = load_groups(path)
        results.append(report(fname, groups))
    out = PROJECT_ROOT / "experiments" / "e45_results" / "correlation_probe.json"
    out.parent.mkdir(exist_ok=True)
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
