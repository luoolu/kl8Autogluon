#!/usr/bin/env python3
"""E43 Phase 1: Mine historical WE-table cell hit patterns.

Aggregates 220 days of deduped WE matrices to produce empirical distributions
used by the E43 generator:
    - per-cell hit rate (9x20, same as E37)
    - per-row and per-col marginal hit rates
    - winning-subset structural stats: rows_used, cols_used, max_per_row,
      max_per_col, max_per_adj2col  (percentiles P1/P5/P50/P95/P99)
    - cell-pair co-hit lift (only pairs with >=20 joint appearances)

Output:
    experiments/e43_results/cell_rates.npy       (9, 20) float
    experiments/e43_results/row_rates.npy        (9,) float
    experiments/e43_results/col_rates.npy        (20,) float
    experiments/e43_results/subset_stats.json    percentile thresholds
    experiments/e43_results/pair_lift.npz        sparse (cell_i, cell_j, lift)
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from Tools.accuracy_first_engine import load_data, get_actual
from Tools.we_grid_picker import _load_we_matrix, QUANTILES
from kl8Forecasting.backtest_window import resolve_backtest_dates

OUT_DIR = PROJECT_ROOT / "experiments" / "e43_results"
OUT_DIR.mkdir(exist_ok=True)

BACKTEST_START = "2025-08-16"
LOOKBACK_DAYS = 220
FRESHNESS_DAYS = 1
PAIR_MIN_JOINT = 20


def _load_grid(date_str: str) -> np.ndarray | None:
    we = _load_we_matrix(date_str)
    if not we:
        return None
    grid = np.zeros((9, 20), dtype=int)
    for qi, q in enumerate(QUANTILES):
        if q in we:
            for ci in range(20):
                grid[qi, ci] = int(we[q][ci])
    return grid


def _dedup_cells(grid: np.ndarray) -> list[tuple[int, int, int]]:
    """Return list of (row, col, number) after dedup by number."""
    seen: dict[int, tuple[int, int]] = {}
    for r in range(9):
        for c in range(20):
            v = int(grid[r, c])
            if 1 <= v <= 80 and v not in seen:
                seen[v] = (r, c)
    return [(rc[0], rc[1], num) for num, rc in seen.items()]


def main() -> None:
    df, target_cols = load_data()
    dates = resolve_backtest_dates(df, start_date=BACKTEST_START)[-LOOKBACK_DAYS:]

    # Per-cell
    cell_hits = np.zeros((9, 20))
    cell_tots = np.zeros((9, 20))
    # Per-row and per-col (marginals from dedup)
    row_hits = np.zeros(9)
    row_tots = np.zeros(9)
    col_hits = np.zeros(20)
    col_tots = np.zeros(20)
    # Winning-subset structural
    rows_used_list: list[int] = []
    cols_used_list: list[int] = []
    max_per_row_list: list[int] = []
    max_per_col_list: list[int] = []
    max_per_adj2col_list: list[int] = []
    hit_per_day: list[int] = []
    # Pair co-hit: key=(cell_a_idx, cell_b_idx) where cell_idx = r*20+c
    pair_joint: Counter = Counter()
    pair_appear: Counter = Counter()
    cell_appear_count: np.ndarray = np.zeros(180)

    for i, d in enumerate(dates):
        actual = get_actual(df, target_cols, d)
        grid = _load_grid(d)
        if actual is None or grid is None:
            continue
        actual_set = set(actual)

        # D-1 freshness
        yest: set[int] = set()
        if FRESHNESS_DAYS > 0 and i > 0:
            ya = get_actual(df, target_cols, dates[i - 1])
            if ya:
                yest = set(ya)

        dedup = [(r, c, v) for (r, c, v) in _dedup_cells(grid) if v not in yest]

        # Per-cell and marginals
        row_cells_all: dict[int, list[int]] = defaultdict(list)  # row -> [cell_flat_idx]
        col_cells_all: dict[int, list[int]] = defaultdict(list)
        for (r, c, v) in dedup:
            cell_tots[r, c] += 1
            row_tots[r] += 1
            col_tots[c] += 1
            flat = r * 20 + c
            cell_appear_count[flat] += 1
            row_cells_all[r].append(flat)
            col_cells_all[c].append(flat)
            if v in actual_set:
                cell_hits[r, c] += 1
                row_hits[r] += 1
                col_hits[c] += 1

        # Winning cells this day
        winning_cells = [(r, c) for (r, c, v) in dedup if v in actual_set]
        k_win = len(winning_cells)
        hit_per_day.append(k_win)
        if k_win >= 2:
            rows_used_list.append(len({r for r, _ in winning_cells}))
            cols_used_list.append(len({c for _, c in winning_cells}))
            rc_row = Counter(r for r, _ in winning_cells)
            rc_col = Counter(c for _, c in winning_cells)
            max_per_row_list.append(max(rc_row.values()))
            max_per_col_list.append(max(rc_col.values()))
            # adj-2-col
            cc = np.zeros(20, dtype=int)
            for c in rc_col:
                cc[c] = rc_col[c]
            adj = max(int(cc[j] + cc[j + 1]) for j in range(19))
            max_per_adj2col_list.append(adj)

        # Pair joint counts (only over deduped cells that appeared)
        win_flat = sorted({r * 20 + c for (r, c) in winning_cells})
        dedup_flat = sorted({r * 20 + c for (r, c, _) in dedup})
        # Appearances (how many days both cells were in dedup grid)
        for a_idx in range(len(dedup_flat)):
            a = dedup_flat[a_idx]
            for b in dedup_flat[a_idx + 1:]:
                pair_appear[(a, b)] += 1
        # Joint hits
        for a_idx in range(len(win_flat)):
            a = win_flat[a_idx]
            for b in win_flat[a_idx + 1:]:
                pair_joint[(a, b)] += 1

    # ----- Finalize ---------------------------------------------------------
    cell_rates = np.where(cell_tots > 0, cell_hits / cell_tots, 0.25)
    row_rates = np.where(row_tots > 0, row_hits / row_tots, 0.25)
    col_rates = np.where(col_tots > 0, col_hits / col_tots, 0.25)

    np.save(OUT_DIR / "cell_rates.npy", cell_rates)
    np.save(OUT_DIR / "row_rates.npy", row_rates)
    np.save(OUT_DIR / "col_rates.npy", col_rates)

    def pct(xs: list[int], p: float) -> float:
        return float(np.percentile(xs, p)) if xs else 0.0

    stats = {
        "n_days": len(dates),
        "n_days_with_data": int(sum(1 for _ in hit_per_day)),
        "hit_per_day_mean": float(np.mean(hit_per_day)) if hit_per_day else 0.0,
        "hit_per_day_p50": pct(hit_per_day, 50),
        "hit_per_day_p90": pct(hit_per_day, 90),
        "rows_used": {"p1": pct(rows_used_list, 1), "p5": pct(rows_used_list, 5),
                      "p50": pct(rows_used_list, 50), "p95": pct(rows_used_list, 95)},
        "cols_used": {"p1": pct(cols_used_list, 1), "p5": pct(cols_used_list, 5),
                      "p50": pct(cols_used_list, 50), "p95": pct(cols_used_list, 95)},
        "max_per_row": {"p50": pct(max_per_row_list, 50), "p95": pct(max_per_row_list, 95),
                        "p99": pct(max_per_row_list, 99)},
        "max_per_col": {"p50": pct(max_per_col_list, 50), "p95": pct(max_per_col_list, 95),
                        "p99": pct(max_per_col_list, 99)},
        "max_per_adj2col": {"p50": pct(max_per_adj2col_list, 50),
                            "p95": pct(max_per_adj2col_list, 95),
                            "p99": pct(max_per_adj2col_list, 99)},
        "row_rates": row_rates.round(4).tolist(),
        "col_rates": col_rates.round(4).tolist(),
        "cell_rate_top10": [],
    }
    flat_sorted = np.dstack(np.unravel_index(np.argsort(-cell_rates, axis=None), cell_rates.shape))[0]
    for rr, cc in flat_sorted[:10]:
        stats["cell_rate_top10"].append({
            "row": int(rr), "col": int(cc), "quantile": QUANTILES[int(rr)],
            "rate": float(cell_rates[rr, cc]),
        })

    with open(OUT_DIR / "subset_stats.json", "w") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    # Pair lift — sparse storage
    pair_ia, pair_ib, pair_lifts, pair_joint_counts = [], [], [], []
    total_days = sum(1 for _ in hit_per_day)
    for (a, b), joint_cnt in pair_joint.items():
        appear = pair_appear.get((a, b), 0)
        if appear < PAIR_MIN_JOINT:
            continue
        # baseline: P(a hit) * P(b hit) | both appeared
        ra, ca = divmod(a, 20)
        rb, cb = divmod(b, 20)
        p_a = cell_rates[ra, ca]
        p_b = cell_rates[rb, cb]
        expected = p_a * p_b * appear
        if expected < 0.5:
            continue
        lift = joint_cnt / expected
        pair_ia.append(a)
        pair_ib.append(b)
        pair_lifts.append(lift)
        pair_joint_counts.append(joint_cnt)

    np.savez(OUT_DIR / "pair_lift.npz",
             a=np.array(pair_ia, dtype=np.int32),
             b=np.array(pair_ib, dtype=np.int32),
             lift=np.array(pair_lifts, dtype=np.float32),
             joint=np.array(pair_joint_counts, dtype=np.int32))

    # ----- Print report -----------------------------------------------------
    print(f"\n=== E43 Phase 1: Historical Cell Pattern Mine ===")
    print(f"Days used: {stats['n_days_with_data']} / {LOOKBACK_DAYS}")
    print(f"Hit cells/day: mean={stats['hit_per_day_mean']:.2f}, P50={stats['hit_per_day_p50']:.0f}, P90={stats['hit_per_day_p90']:.0f}")
    print(f"\nRow hit rates (1=q0.1, 9=q0.9):")
    for r, rate in enumerate(row_rates):
        print(f"  q{QUANTILES[r]}: {rate:.4f}  (n_appear={int(row_tots[r])})")
    print(f"\nCol hit rates (rank 1-20):")
    for c in range(20):
        print(f"  #{c+1:2d}: {col_rates[c]:.4f}  (n={int(col_tots[c])})")
    print(f"\nSubset structural percentiles:")
    print(f"  rows_used: P1={stats['rows_used']['p1']:.0f}, P5={stats['rows_used']['p5']:.0f}, "
          f"P50={stats['rows_used']['p50']:.0f}, P95={stats['rows_used']['p95']:.0f}")
    print(f"  cols_used: P1={stats['cols_used']['p1']:.0f}, P5={stats['cols_used']['p5']:.0f}, "
          f"P50={stats['cols_used']['p50']:.0f}, P95={stats['cols_used']['p95']:.0f}")
    print(f"  max_per_row: P50={stats['max_per_row']['p50']:.0f}, P95={stats['max_per_row']['p95']:.0f}, "
          f"P99={stats['max_per_row']['p99']:.0f}")
    print(f"  max_per_col: P50={stats['max_per_col']['p50']:.0f}, P95={stats['max_per_col']['p95']:.0f}, "
          f"P99={stats['max_per_col']['p99']:.0f}")
    print(f"  max_per_adj2col: P50={stats['max_per_adj2col']['p50']:.0f}, "
          f"P95={stats['max_per_adj2col']['p95']:.0f}, "
          f"P99={stats['max_per_adj2col']['p99']:.0f}")
    print(f"\nTop-10 cells by hit rate:")
    for c in stats["cell_rate_top10"]:
        print(f"  q{c['quantile']}#{c['col']+1}: {c['rate']:.4f}")
    print(f"\nPair lift: {len(pair_lifts)} pairs kept (joint_cnt sum={sum(pair_joint_counts)})")
    if pair_lifts:
        pair_lifts_arr = np.array(pair_lifts)
        print(f"  lift dist: min={pair_lifts_arr.min():.2f}, P50={np.percentile(pair_lifts_arr, 50):.2f}, "
              f"P95={np.percentile(pair_lifts_arr, 95):.2f}, max={pair_lifts_arr.max():.2f}")
    print(f"\nOutputs → {OUT_DIR}")


if __name__ == "__main__":
    main()
