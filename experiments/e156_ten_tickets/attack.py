"""E156 — try to beat the theorem by search.

Start from ten random pick-10 tickets and change one number at a time,
keeping every change that does not increase E (the draws wasted by overlap,
computed exactly). If the theorem is right no run can end below 1245, and the
runs that reach 1245 must satisfy its two conditions.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ten import (
    BASE,
    K,
    UNIVERSE,
    excess,
    meets_optimality_conditions,
    optimal_excess,
)

OUT = Path(__file__).resolve().parent / "results" / "attack.json"


def descend(rng: np.random.Generator, steps: int) -> tuple[int, bool]:
    tickets = [
        sorted(int(v) for v in rng.choice(UNIVERSE, K, replace=False) + 1)
        for _ in range(BASE)
    ]
    cost = excess(tickets)
    for _ in range(steps):
        t = int(rng.integers(BASE))
        pos = int(rng.integers(K))
        new = int(rng.integers(1, UNIVERSE + 1))
        if new in tickets[t]:
            continue
        old = tickets[t][pos]
        tickets[t][pos] = new
        trial = excess(tickets)
        if trial <= cost:
            cost = trial
        else:
            tickets[t][pos] = old
        if cost == optimal_excess(BASE):
            break
    return cost, meets_optimality_conditions(tickets)


def main() -> None:
    rng = np.random.default_rng(156)
    runs = [descend(rng, steps=40_000) for _ in range(40)]
    floor = optimal_excess(BASE)
    out = {
        "runs": len(runs),
        "theorem_minimum": floor,
        "lowest_found": min(c for c, _ in runs),
        "runs_reaching_minimum": sum(c == floor for c, _ in runs),
        "runs_below_minimum": sum(c < floor for c, _ in runs),
        "minimum_runs_all_meet_conditions": all(ok for c, ok in runs if c == floor),
        "final_costs": sorted(c for c, _ in runs),
    }
    OUT.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
