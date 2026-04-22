#!/usr/bin/env python3
"""E43 Phase 2-3: Cell-pattern-driven WE group generator.

Selects N-number groups from today's dedup WE matrix by maximizing a composite
score built from 220-day empirical statistics (Phase 1 output):

    cell_rates    per-cell hit rate (9x20)
    row_rates     per-row marginal hit rate
    col_rates     per-col marginal hit rate
    pair_lift     cell-pair co-hit lift (sparse)
    P99 / P1 envelopes for rows_used, cols_used, max_per_row, max_per_col

Hard constraints from winner percentiles:
    rows_used        >= 3  (P1 scaled for N=10 subset)
    cols_used        >= 7  (P5)
    max_per_row      <= 5  (approx P95 scaled)
    max_per_col      <= 4  (P99)
    max_per_adj2col  <= 6  (P99)

Score: sum(cell_rate) + w_row * sum(row_rate) + w_col * sum(col_rate)
       + w_pair * sum(log(pair_lift_ij)) for i<j in group

Diversity: anchor-frequency cap at 60% (same as E42).
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import NamedTuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from Tools.we_grid_picker import _load_we_matrix, QUANTILES  # noqa: E402

ARTIFACT_DIR = PROJECT_ROOT / "experiments" / "e43_results"
PRED_DIR = PROJECT_ROOT / "Forecasted" / "kl8"


class Cell(NamedTuple):
    row: int
    col: int
    number: int
    cell_rate: float
    row_rate: float
    col_rate: float


def _load_artifacts() -> dict:
    cell_rates = np.load(ARTIFACT_DIR / "cell_rates.npy")
    row_rates = np.load(ARTIFACT_DIR / "row_rates.npy")
    col_rates = np.load(ARTIFACT_DIR / "col_rates.npy")
    with open(ARTIFACT_DIR / "subset_stats.json") as f:
        stats = json.load(f)
    pair_data = np.load(ARTIFACT_DIR / "pair_lift.npz")
    pair_lift: dict[tuple[int, int], float] = {}
    for a, b, lift in zip(pair_data["a"], pair_data["b"], pair_data["lift"]):
        pair_lift[(int(a), int(b))] = float(lift)
    return {
        "cell_rates": cell_rates, "row_rates": row_rates, "col_rates": col_rates,
        "stats": stats, "pair_lift": pair_lift,
    }


def _load_prev_actual(date_str: str) -> set[int]:
    from Tools.accuracy_first_engine import load_data, get_actual
    from kl8Forecasting.backtest_window import resolve_backtest_dates
    df, tc = load_data()
    dates = resolve_backtest_dates(df, start_date="2025-08-16")
    if date_str in dates:
        i = dates.index(date_str)
        if i > 0:
            prev = get_actual(df, tc, dates[i - 1])
            return set(prev) if prev else set()
    # fallback: last date before date_str
    for d in reversed(dates):
        if d < date_str:
            prev = get_actual(df, tc, d)
            return set(prev) if prev else set()
    return set()


def load_today_cells(date_str: str, art: dict, exclude: set[int]) -> list[Cell]:
    we = _load_we_matrix(date_str)
    if not we:
        return []
    seen: dict[int, Cell] = {}
    cell_rates = art["cell_rates"]
    row_rates = art["row_rates"]
    col_rates = art["col_rates"]
    for qi, q in enumerate(QUANTILES):
        if q not in we:
            continue
        for ci in range(20):
            v = int(we[q][ci])
            if not (1 <= v <= 80) or v in exclude:
                continue
            rate = float(cell_rates[qi, ci])
            cell = Cell(qi, ci, v, rate, float(row_rates[qi]), float(col_rates[ci]))
            if v not in seen or rate > seen[v].cell_rate:
                seen[v] = cell
    return sorted(seen.values(), key=lambda c: -c.cell_rate)


def group_ok(cells: list[Cell], n: int,
             max_per_row: int = 5, max_per_col: int = 4,
             max_per_adj2col: int = 6, min_rows_used: int = 3,
             min_cols_used: int = 7) -> bool:
    if len({c.number for c in cells}) < n:
        return False
    row_count: Counter = Counter(c.row for c in cells)
    col_count = [0] * 20
    for c in cells:
        col_count[c.col] += 1
    if max(row_count.values()) > max_per_row:
        return False
    if max(col_count) > max_per_col:
        return False
    for i in range(19):
        if col_count[i] + col_count[i + 1] > max_per_adj2col:
            return False
    if len(row_count) < min_rows_used:
        return False
    if sum(1 for v in col_count if v > 0) < min_cols_used:
        return False
    return True


def score_group(cells: list[Cell], pair_lift: dict[tuple[int, int], float],
                w_row: float = 2.0, w_col: float = 2.0, w_pair: float = 0.3) -> float:
    base = sum(c.cell_rate for c in cells)
    row_bonus = w_row * sum(c.row_rate for c in cells)
    col_bonus = w_col * sum(c.col_rate for c in cells)
    pair_bonus = 0.0
    flats = sorted(c.row * 20 + c.col for c in cells)
    for i in range(len(flats)):
        for j in range(i + 1, len(flats)):
            lift = pair_lift.get((flats[i], flats[j]))
            if lift and lift > 0:
                pair_bonus += math.log(lift)
    return base + row_bonus + col_bonus + w_pair * pair_bonus


def generate(date_str: str, n: int, n_groups: int,
             seed: int = 2026, anchor_frac: float = 0.60,
             elite_m: int = 28, sample_attempts: int = 30000,
             hot10_exclude: set[int] | None = None) -> tuple[list[list[Cell]], dict]:
    art = _load_artifacts()
    exclude = _load_prev_actual(date_str)
    if hot10_exclude:
        exclude |= hot10_exclude
    cells = load_today_cells(date_str, art, exclude)
    if len(cells) < n:
        raise RuntimeError(f"Pool too small after exclusions: {len(cells)}")

    rng = random.Random(seed)
    elite = cells[:min(elite_m, len(cells))]

    # Build candidate set: elite enumeration + random fill
    candidates: dict[frozenset[int], tuple[float, list[Cell]]] = {}
    from itertools import combinations as _combs
    elite_combos = list(_combs(elite, n))
    rng.shuffle(elite_combos)
    ELITE_CAP = 4000
    for combo in elite_combos:
        if not group_ok(list(combo), n):
            continue
        key = frozenset(c.number for c in combo)
        if key in candidates:
            continue
        s = score_group(list(combo), art["pair_lift"])
        candidates[key] = (s, list(combo))
        if len(candidates) >= ELITE_CAP:
            break

    # Random fill
    attempts = 0
    while len(candidates) < sample_attempts and attempts < sample_attempts * 5:
        attempts += 1
        combo = rng.sample(cells, n)
        if not group_ok(combo, n):
            continue
        key = frozenset(c.number for c in combo)
        if key in candidates:
            continue
        s = score_group(combo, art["pair_lift"])
        candidates[key] = (s, combo)

    ranked = sorted(candidates.values(), key=lambda x: -x[0])

    # Anchor cap
    anchor_cap = max(1, int(anchor_frac * n_groups))
    usage: Counter = Counter()
    chosen: list[list[Cell]] = []
    for _s, combo in ranked:
        if len(chosen) >= n_groups:
            break
        nums = [c.number for c in combo]
        if any(usage[v] >= anchor_cap for v in nums):
            continue
        chosen.append(combo)
        for v in nums:
            usage[v] += 1

    # Fallback fill if anchor cap starved
    if len(chosen) < n_groups:
        seen = {frozenset(c.number for c in g) for g in chosen}
        for _s, combo in ranked:
            key = frozenset(c.number for c in combo)
            if key in seen:
                continue
            chosen.append(combo)
            seen.add(key)
            if len(chosen) >= n_groups:
                break

    summary = {
        "date": date_str, "n": n, "n_groups": len(chosen),
        "pool_size": len(cells), "anchor_cap": anchor_cap,
        "constraints": {
            "max_per_row": 5, "max_per_col": 4, "max_per_adj2col": 6,
            "min_rows_used": 3, "min_cols_used": 7,
        },
        "mean_score": float(np.mean([score_group(g, art["pair_lift"]) for g in chosen])) if chosen else 0.0,
        "avg_cell_rate": float(np.mean([c.cell_rate for g in chosen for c in g])) if chosen else 0.0,
        "excluded_prev_draw": sorted(exclude),
    }
    return chosen, summary


def write_csv(groups: list[list[Cell]], n: int, date_str: str) -> Path:
    out_dir = PRED_DIR / date_str
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"we_cell_groups_{n}.csv"
    with open(path, "w") as f:
        f.write("groups," + ",".join(f"num_{i+1}" for i in range(n)) + "\n")
        for gi, grp in enumerate(groups):
            nums = sorted(c.number for c in grp)[:n]
            f.write(f"g{gi+1}," + ",".join(str(v) for v in nums) + "\n")
    return path


def write_summary(groups: list[list[Cell]], summary: dict, n: int, date_str: str) -> Path:
    path = PRED_DIR / date_str / f"we_cell_groups_{n}_summary.json"
    # Extra diagnostics
    all_nums = [c.number for g in groups for c in g]
    freq = Counter(all_nums)
    summary["coverage"] = len(freq)
    summary["top5_freq"] = [{"num": int(k), "count": int(v)} for k, v in freq.most_common(5)]
    summary["mean_rows_used"] = float(np.mean([len({c.row for c in g}) for g in groups])) if groups else 0.0
    summary["mean_cols_used"] = float(np.mean([len({c.col for c in g}) for g in groups])) if groups else 0.0
    with open(path, "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False, default=int)
    return path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", required=True)
    parser.add_argument("--n", type=int, default=10)
    parser.add_argument("--n-groups", type=int, default=75)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    groups, summary = generate(args.date, args.n, args.n_groups, seed=args.seed)
    csv_path = write_csv(groups, args.n, args.date)
    json_path = write_summary(groups, summary, args.n, args.date)
    print(f"[E43] saved {csv_path}")
    print(f"[E43] saved {json_path}")
    print(f"[E43] groups={len(groups)}, coverage={summary['coverage']}/80, "
          f"mean_cell_rate={summary['avg_cell_rate']:.3f}, "
          f"mean_rows_used={summary['mean_rows_used']:.2f}, "
          f"mean_cols_used={summary['mean_cols_used']:.2f}")


if __name__ == "__main__":
    main()
