#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E37: 格子级分组生成器 (Cell-Based Group Selection)
===================================================

与 E35/E36 按"号码"选组不同, E37 直接按 WE 矩阵的**格子位置** (row×col) 选组.

## 动机
- E14 已验证"固定18格子 = 32.5%命中率" 远超动态选格子 (24-25%)
- E35b 发现 CROSS_ROW_lt3 反向信号: 模型单行稳定预测的号码反而更准
- 格子层有位置信号, 号码层共识稀疏

## 方法
1. 回测 200 天, 计算每个 180 格子 (9 分位 × 20 列) 的命中率
2. 选 top-K 高命中率格子 (排除明显无信号的格子)
3. 组内 10 格子: 约束列簇 (F5), 行多样性 (≥5 行), 去重后得到 10 个不同号码
4. 组间: symmetric-diff ≥ 6 + anchor spread
5. 最终每组: 10 cells → 10 nums (去重后, 不足补邻近格子)

## 输出
- `Forecasted/kl8/2026-04-14/we_cell_groups_10.csv`: 50 组
- 列: groups, cell_1..cell_10 (格式 "q0.6#8"), num_1..num_10

用法: python experiments/e37_cell_group_generator.py --date 2026-04-14 --n-groups 50
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from Tools.accuracy_first_engine import load_data, get_actual
from Tools.we_grid_picker import _load_we_matrix, QUANTILES
from Tools.we_group_generator import BACKTEST_START, Q_LABELS
from kl8Forecasting.backtest_window import resolve_backtest_dates

PRED_DIR = PROJECT_ROOT / "Forecasted" / "kl8"
RESULTS = PROJECT_ROOT / "experiments" / "e37_results"
RESULTS.mkdir(parents=True, exist_ok=True)


class Cell(NamedTuple):
    row: int
    col: int
    rate: float
    number_today: int  # number at this cell on target date


# =============================================================================
# Cell hit-rate computation
# =============================================================================

def compute_cell_rates(n_days: int = 200, freshness_days: int = 1) -> np.ndarray:
    """Compute hit rate for each of 180 cells (9x20) over last n_days."""
    df, tc = load_data()
    dates = resolve_backtest_dates(df, start_date=BACKTEST_START)
    dates = dates[-n_days:]

    hits = np.zeros((9, 20))
    tots = np.zeros((9, 20))

    for i, d in enumerate(dates):
        actual = get_actual(df, tc, d)
        we = _load_we_matrix(d)
        if not actual or not we:
            continue
        actual_set = set(actual)

        # D-K freshness exclusion
        prev_dates = [pd for pd in dates[:i]]
        yest = set()
        if freshness_days > 0 and prev_dates:
            ya = get_actual(df, tc, prev_dates[-1])
            if ya:
                yest = set(ya)

        grid = np.zeros((9, 20), dtype=int)
        for qi, q in enumerate(QUANTILES):
            if q in we:
                for ci in range(20):
                    grid[qi, ci] = we[q][ci]

        for r in range(9):
            for c in range(20):
                v = int(grid[r, c])
                if v < 1 or v > 80 or v in yest:
                    continue
                tots[r, c] += 1
                if v in actual_set:
                    hits[r, c] += 1

    with np.errstate(divide='ignore', invalid='ignore'):
        rates = np.where(tots > 0, hits / tots, 0.25)
    return rates


def load_cells_for_date(date_str: str, rates: np.ndarray) -> list[Cell]:
    """Load today's WE matrix and map each cell to (row, col, rate, number)."""
    we = _load_we_matrix(date_str)
    if not we:
        return []
    cells = []
    for qi, q in enumerate(QUANTILES):
        if q not in we:
            continue
        for ci in range(20):
            v = int(we[q][ci])
            if 1 <= v <= 80:
                cells.append(Cell(qi, ci, float(rates[qi, ci]), v))
    return cells


# =============================================================================
# Group generation
# =============================================================================

def group_ok(cells: list[Cell], n: int) -> bool:
    """Structural constraints on a cell-group."""
    # Column cluster: single col ≤3, adj-2-cols ≤5 (stricter than number-level F5)
    col_count = [0] * 20
    for c in cells:
        col_count[c.col] += 1
    if max(col_count) > 3:
        return False
    for i in range(19):
        if col_count[i] + col_count[i+1] > 5:
            return False
    # Row diversity: ≥5 distinct rows used
    rows_used = len({c.row for c in cells})
    if rows_used < 5:
        return False
    # Must have ≥n unique numbers after dedup
    nums = {c.number_today for c in cells}
    if len(nums) < n:
        return False
    return True


def cell_group_to_numbers(cells: list[Cell], n: int) -> list[int]:
    """Return sorted unique numbers from cell group, truncated/padded to n."""
    seen = []
    for c in cells:
        if c.number_today not in seen:
            seen.append(c.number_today)
    return sorted(seen[:n])


def generate_cell_groups(date_str: str, n: int = 10, n_groups: int = 50,
                         rates: np.ndarray = None,
                         diversity_min: int = 6,
                         anchor_frac: float = 0.60,
                         seed: int = 2026) -> tuple[list[list[Cell]], list[list[int]]]:
    if rates is None:
        rates = compute_cell_rates(200, 1)
    cells = load_cells_for_date(date_str, rates)
    if not cells:
        raise RuntimeError(f"No WE matrix for {date_str}")

    # Dedup: keep highest-rate cell per unique number on this date
    by_num: dict[int, Cell] = {}
    for c in cells:
        if c.number_today not in by_num or c.rate > by_num[c.number_today].rate:
            by_num[c.number_today] = c
    dedup_cells = sorted(by_num.values(), key=lambda c: -c.rate)
    print(f"[E37] Pool: 180 cells → dedup {len(dedup_cells)} unique numbers")
    print(f"[E37] Top-10 by cell rate: {[(c.number_today, round(c.rate, 3), f'q{Q_LABELS[c.row]}#{c.col+1}') for c in dedup_cells[:10]]}")

    if len(dedup_cells) < n:
        raise RuntimeError(f"Pool too small: {len(dedup_cells)}")

    # Candidate generation: elite shuffle + random
    rng = random.Random(seed)
    max_cand = max(20000, n_groups * 500)
    elite_m = min(28, len(dedup_cells))
    elite = dedup_cells[:elite_m]

    from itertools import combinations as _combs
    all_combos = list(_combs(elite, n))
    rng.shuffle(all_combos)
    candidates: dict[frozenset, tuple[float, list[Cell]]] = {}
    ELITE_CAP = min(5000, max_cand // 3)
    for combo in all_combos:
        if not group_ok(list(combo), n):
            continue
        nums = cell_group_to_numbers(list(combo), n)
        key = frozenset(nums)
        if key in candidates:
            continue
        score = sum(c.rate for c in combo)
        candidates[key] = (score, list(combo))
        if len(candidates) >= ELITE_CAP:
            break

    # Random sampling for diversity
    attempts = 0
    while len(candidates) < max_cand and attempts < max_cand * 10:
        attempts += 1
        combo = rng.sample(dedup_cells, n)
        if not group_ok(combo, n):
            continue
        nums = cell_group_to_numbers(combo, n)
        key = frozenset(nums)
        if key in candidates:
            continue
        score = sum(c.rate for c in combo)
        candidates[key] = (score, combo)

    print(f"[E37] Candidate pool: {len(candidates)} valid cell-groups")

    # Greedy with anchor spread + diversity
    cand_list = [(s, k, c) for k, (s, c) in candidates.items()]
    cand_list.sort(key=lambda x: -x[0])

    selected_keys: list[frozenset] = []
    selected_cells: list[list[Cell]] = []
    number_counts: dict = {}
    max_anchor = int(n_groups * anchor_frac)

    def _ok_anchor(nums):
        return all((number_counts.get(v, 0) + 1) <= max_anchor for v in nums)

    for score, key, combo in cand_list:
        if len(selected_keys) >= n_groups:
            break
        nums = sorted(key)
        if not _ok_anchor(nums):
            continue
        if any(len(key.symmetric_difference(k)) < diversity_min for k in selected_keys):
            continue
        selected_keys.append(key)
        selected_cells.append(combo)
        for v in nums:
            number_counts[v] = number_counts.get(v, 0) + 1

    # Loosen if under-filled
    if len(selected_keys) < n_groups:
        for score, key, combo in cand_list:
            if len(selected_keys) >= n_groups:
                break
            if key in selected_keys:
                continue
            nums = sorted(key)
            if not _ok_anchor(nums):
                continue
            if any(len(key.symmetric_difference(k)) < 4 for k in selected_keys):
                continue
            selected_keys.append(key)
            selected_cells.append(combo)
            for v in nums:
                number_counts[v] = number_counts.get(v, 0) + 1

    selected_nums = [sorted(k) for k in selected_keys]
    return selected_cells, selected_nums


# =============================================================================
# Backtest: cell-level group performance
# =============================================================================

def backtest_cell_method(n: int = 10, n_groups: int = 50, days: int = 30) -> dict:
    """Simulate: how many groups to first all-hit / near-all-hit?"""
    df, tc = load_data()
    dates = resolve_backtest_dates(df, start_date=BACKTEST_START)[-days:]
    rates = compute_cell_rates(200, 1)

    k_allhit = []
    k_nearhit = []
    hit_rates_all = []
    for d in dates:
        a = get_actual(df, tc, d)
        if not a:
            continue
        try:
            _, groups = generate_cell_groups(d, n, n_groups, rates=rates)
        except Exception:
            continue
        actual_set = set(a)
        found_n = found_nm1 = None
        hits_per_g = []
        for i, g in enumerate(groups):
            h = len(set(g) & actual_set)
            hits_per_g.append(h)
            if found_n is None and h >= n:
                found_n = i + 1
            if found_nm1 is None and h >= n - 1:
                found_nm1 = i + 1
        if found_n:
            k_allhit.append(found_n)
        if found_nm1:
            k_nearhit.append(found_nm1)
        if hits_per_g:
            hit_rates_all.append(max(hits_per_g))

    def _s(xs):
        if not xs:
            return {"days": 0}
        return {"days": len(xs), "median": int(np.median(xs)),
                "p90": int(np.percentile(xs, 90)), "max": int(np.max(xs))}

    return {
        "eval_days": days,
        f"k_{n}_of_{n}": _s(k_allhit),
        f"k_{n-1}_of_{n}": _s(k_nearhit),
        "avg_best_hits_per_day": round(np.mean(hit_rates_all), 2) if hit_rates_all else 0,
        "max_best_hits": max(hit_rates_all) if hit_rates_all else 0,
    }


# =============================================================================
# Main
# =============================================================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", type=str, required=True)
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--n-groups", type=int, default=50)
    ap.add_argument("--both", action="store_true")
    ap.add_argument("--backtest", action="store_true")
    args = ap.parse_args()

    if args.backtest:
        print("Running backtest (30 days)...")
        r = backtest_cell_method(args.n, args.n_groups, 30)
        print(json.dumps(r, indent=2))
        (RESULTS / f"backtest_n{args.n}.json").write_text(json.dumps(r, indent=2))
        return

    print(f"[E37] Computing cell hit rates (200 days)...")
    rates = compute_cell_rates(200, 1)
    print(f"[E37] Rate grid shape={rates.shape}, mean={rates.mean():.3f}, "
          f"min={rates.min():.3f}, max={rates.max():.3f}")

    ns = [10, 9] if args.both else [args.n]
    for n in ns:
        print(f"\n{'='*80}\n  E37 GENERATE N={n} for {args.date}\n{'='*80}")
        cells_list, nums_list = generate_cell_groups(
            args.date, n, args.n_groups, rates=rates,
        )

        out_dir = PRED_DIR / args.date
        out_dir.mkdir(parents=True, exist_ok=True)

        # CSV: groups, num_1..num_n (compact)
        num_cols = [f"num_{i+1}" for i in range(n)]
        rows = []
        for gi, (cells, nums) in enumerate(zip(cells_list, nums_list)):
            row = {"groups": f"g{gi+1}"}
            for ci in range(n):
                row[num_cols[ci]] = nums[ci] if ci < len(nums) else ""
            rows.append(row)
        csv_path = out_dir / f"we_cell_groups_{n}.csv"
        pd.DataFrame(rows).to_csv(csv_path, index=False)
        print(f"[E37] Wrote {csv_path} ({len(rows)} groups)")

        # Pairwise
        sets = [frozenset(nums) for nums in nums_list]
        pd_list = [len(sets[i].symmetric_difference(sets[j]))
                   for i in range(len(sets)) for j in range(i+1, len(sets))]
        if pd_list:
            print(f"[E37] Pairwise: avg={np.mean(pd_list):.2f}, min={min(pd_list)}, max={max(pd_list)}")

        # Top cells summary
        top_cells = sorted([(rates[r, c], r, c) for r in range(9) for c in range(20)], reverse=True)[:20]
        summary = {
            "date": args.date, "n": n, "n_groups": len(nums_list),
            "top20_cells": [{"rate": round(r, 4), "cell": f"q{Q_LABELS[ri]}#{ci+1}"}
                            for r, ri, ci in top_cells],
            "pairwise_avg": round(np.mean(pd_list), 2) if pd_list else 0,
        }
        (out_dir / f"we_cell_groups_{n}_summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
