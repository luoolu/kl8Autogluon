#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
WE 分组选号生成器
=================

从去重WE表(9分位×20列)中按历史命中率提取号码，生成多组选号方案。

算法:
1. 回测近60天计算每行(分位)和每列的命中率
2. 加载当天WE矩阵 → 去重 → D-1排除 → 每个号码评分 = row_rate + col_rate
3. Group1: 按评分降序取top-N
4. Group2+: 随机采样+多样性打分，最大化组间差异

用法:
    python Tools/we_group_generator.py --date 2026-04-13
    python Tools/we_group_generator.py --date 2026-04-13 --n-per-group 8 --n-groups 5
"""

from __future__ import annotations

import argparse
import json
import math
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

PRED_DIR = PROJECT_ROOT / "Forecasted" / "kl8"
BACKTEST_START = "2025-08-16"
Q_LABELS = ["0.1", "0.2", "0.3", "0.4", "0.5", "0.6", "0.7", "0.8", "0.9"]


class ScoredNumber(NamedTuple):
    number: int
    score: float
    row: int   # quantile index 0-8
    col: int   # position index 0-19


def compute_hit_rates(
    df: pd.DataFrame,
    target_cols: list[str],
    n_days: int = 60,
) -> tuple[dict[int, float], dict[int, float]]:
    """
    回测近n_days天，计算去重+D-1后每行(分位)和每列的命中率。

    Returns:
        (row_rates, col_rates) — {index: hit_rate}
    """
    from kl8Forecasting.backtest_window import resolve_backtest_dates

    dates = resolve_backtest_dates(df, start_date=BACKTEST_START)
    dates = dates[-n_days:]

    row_h = [0] * 9
    row_t = [0] * 9
    col_h = [0] * 20
    col_t = [0] * 20

    for i, date_str in enumerate(dates):
        actual = get_actual(df, target_cols, date_str)
        we = _load_we_matrix(date_str)
        if actual is None or we is None:
            continue

        grid = np.zeros((9, 20), dtype=int)
        for qi, q in enumerate(QUANTILES):
            if q in we:
                for ci in range(20):
                    grid[qi, ci] = we[q][ci]

        # Yesterday's actual for D-1 exclusion
        prev_dates = [d for d in dates[:i] if d < date_str]
        yest_actual: set[int] = set()
        if prev_dates:
            ya = get_actual(df, target_cols, prev_dates[-1])
            if ya:
                yest_actual = set(ya)

        actual_set = set(actual)
        seen: set[int] = set()
        for r in range(9):
            for c in range(20):
                v = int(grid[r, c])
                if v < 1 or v > 80 or v in seen:
                    continue
                seen.add(v)
                if v in yest_actual:
                    continue  # D-1 exclusion
                row_t[r] += 1
                col_t[c] += 1
                if v in actual_set:
                    row_h[r] += 1
                    col_h[c] += 1

    row_rates = {r: (row_h[r] / row_t[r] if row_t[r] > 0 else 0.25) for r in range(9)}
    col_rates = {c: (col_h[c] / col_t[c] if col_t[c] > 0 else 0.25) for c in range(20)}
    return row_rates, col_rates


def build_scored_pool(
    date_str: str,
    row_rates: dict[int, float],
    col_rates: dict[int, float],
    df: pd.DataFrame,
    target_cols: list[str],
    min_rate: float = 0.27,
    freshness_days: int = 1,
) -> list[ScoredNumber]:
    """
    加载当天WE矩阵 → 去重 → D-K排除 → 过滤低命中率行/列 → 评分。

    Args:
        freshness_days: 排除最近K天开奖号码 (0=不排除, 1=D-1, 2=D-2, 3=D-3)
        min_rate: 行列最低命中率过滤 (0=无过滤)

    Returns:
        Sorted list of ScoredNumber (descending by score).
    """
    we = _load_we_matrix(date_str)
    if we is None:
        return []

    grid = np.zeros((9, 20), dtype=int)
    for qi, q in enumerate(QUANTILES):
        if q in we:
            for ci in range(20):
                grid[qi, ci] = we[q][ci]

    # Filter: only rows and cols with hit rate >= min_rate
    good_rows = {r for r, rate in row_rates.items() if rate >= min_rate}
    good_cols = {c for c, rate in col_rates.items() if rate >= min_rate}

    # D-K freshness exclusion
    exclude_nums: set[int] = set()
    if freshness_days > 0:
        pred_dates = sorted(
            d.name for d in PRED_DIR.iterdir()
            if d.is_dir() and d.name.startswith("2") and d.name < date_str
            and (d / "predictions.csv").exists()
        )
        for prev_date in pred_dates[-freshness_days:]:
            ya = get_actual(df, target_cols, prev_date)
            if ya:
                exclude_nums |= set(ya)

    seen: set[int] = set()
    pool: list[ScoredNumber] = []
    for r in range(9):
        for c in range(20):
            v = int(grid[r, c])
            if v < 1 or v > 80 or v in seen:
                continue
            seen.add(v)
            if v in exclude_nums:
                continue  # D-K exclusion
            if min_rate > 0 and (r not in good_rows and c not in good_cols):
                continue  # skip if both row and col below threshold
            score = row_rates.get(r, 0.25) + col_rates.get(c, 0.25)
            pool.append(ScoredNumber(number=v, score=score, row=r, col=c))

    pool.sort(key=lambda x: -x.score)
    return pool


def _has_consecutive(numbers: list[int] | set[int], max_run: int = 4) -> bool:
    """检查是否存在>=max_run个连号。默认4: 允许3连号,禁止4+连号。"""
    if len(numbers) < max_run:
        return False
    sorted_nums = sorted(numbers)
    run = 1
    for i in range(1, len(sorted_nums)):
        if sorted_nums[i] == sorted_nums[i - 1] + 1:
            run += 1
            if run >= max_run:
                return True
        else:
            run = 1
    return False


def generate_groups(
    pool: list[ScoredNumber],
    n_per_group: int = 10,
    n_groups: int = 10,
    seed: int = 2026,
    candidates: int = 500,
) -> list[list[ScoredNumber]]:
    """
    生成多组选号方案。

    Group1: 按评分降序取top-N。
    Group2+: 随机采样+多样性打分，最大化组间差异。

    Args:
        pool: scored number pool, sorted by score descending
        n_per_group: numbers per group
        n_groups: total groups to generate
        seed: random seed for reproducibility
        candidates: random candidates per group for diversity search

    Returns:
        List of groups, each group is a list of ScoredNumber.
    """
    if not pool or n_per_group <= 0 or n_groups <= 0:
        return []

    rng = random.Random(seed)
    n = min(n_per_group, len(pool))

    groups: list[list[ScoredNumber]] = []
    prev_sets: list[set[int]] = []
    seen_keys: set[frozenset[int]] = set()

    max_possible = math.comb(len(pool), n) if len(pool) >= n else 0

    for g in range(n_groups):
        if len(seen_keys) >= max_possible:
            break

        if g == 0:
            # Group 1: top-N by score, skip consecutive runs
            # Try removing lowest-scored items that cause consecutive runs
            group = list(pool[:n])
            nums = [sn.number for sn in group]
            if _has_consecutive(nums):
                # Rebuild: greedily pick from pool, skipping those causing runs
                group = []
                for sn in pool:
                    trial = [s.number for s in group] + [sn.number]
                    if not _has_consecutive(trial):
                        group.append(sn)
                    if len(group) >= n:
                        break
            key = frozenset(sn.number for sn in group)
            groups.append(group)
            prev_sets.append(set(sn.number for sn in group))
            seen_keys.add(key)
            continue

        # Group 2+: random sampling with diversity scoring
        progress = g / max(n_groups - 1, 1)
        w_score = 1.0
        w_div = 4.0 * (1.0 - progress) + 0.5

        best_cand = None
        best_val = -1.0

        m = max(200, int(candidates * (1.0 - 0.5 * progress)))
        for _ in range(m):
            cand = rng.sample(pool, n)
            cand_key = frozenset(sn.number for sn in cand)
            if cand_key in seen_keys:
                continue
            # Reject groups with >=3 consecutive numbers
            if _has_consecutive([sn.number for sn in cand]):
                continue

            cand_nums = set(sn.number for sn in cand)
            avg_score = sum(sn.score for sn in cand) / n

            dists = [len(cand_nums.symmetric_difference(ps)) for ps in prev_sets]
            min_dist = min(dists) if dists else 2 * n
            avg_dist = sum(dists) / len(dists) if dists else 2 * n

            val = w_score * avg_score + w_div * (min_dist + 0.3 * avg_dist)
            if val > best_val:
                best_val = val
                best_cand = (cand, cand_key)

        # Fallback: retry if all candidates were duplicates or had consecutive
        if best_cand is None:
            for _ in range(5000):
                cand = rng.sample(pool, n)
                cand_key = frozenset(sn.number for sn in cand)
                if cand_key in seen_keys:
                    continue
                if _has_consecutive([sn.number for sn in cand]):
                    continue
                best_cand = (cand, cand_key)
                break

        if best_cand is None:
            break

        cand, cand_key = best_cand
        cand_sorted = sorted(cand, key=lambda sn: -sn.score)
        groups.append(cand_sorted)
        prev_sets.append(set(sn.number for sn in cand_sorted))
        seen_keys.add(cand_key)

    return groups


def run_single_day(
    date_str: str,
    n_per_group: int = 10,
    n_groups: int = 10,
    freshness_days: int = 1,
) -> dict | None:
    """
    为单日生成分组选号，保存CSV和JSON到日期文件夹。

    Returns:
        Summary dict or None on failure.
    """
    df, target_cols = load_data()

    print(f"[WE分组] 计算命中率 (近60天回测), D-{freshness_days}新鲜度...")
    row_rates, col_rates = compute_hit_rates(df, target_cols, n_days=60)

    # Show which rows/cols pass the 27% threshold
    good_rows = {r: rate for r, rate in row_rates.items() if rate >= 0.27}
    good_cols = {c: rate for c, rate in col_rates.items() if rate >= 0.27}
    row_labels = [f"q{Q_LABELS[r]}({rate*100:.1f}%)" for r, rate in sorted(good_rows.items())]
    col_labels = [f"#{c+1}({rate*100:.1f}%)" for c, rate in sorted(good_cols.items())]
    print(f"[WE分组] ≥27%行: {', '.join(row_labels)} ({len(good_rows)}/9)")
    print(f"[WE分组] ≥27%列: {', '.join(col_labels)} ({len(good_cols)}/20)")

    print(f"[WE分组] 构建评分池: {date_str}")
    pool = build_scored_pool(date_str, row_rates, col_rates, df, target_cols,
                             freshness_days=freshness_days)
    if not pool:
        print(f"[WE分组] 无可用号码池: {date_str}")
        return None

    print(f"[WE分组] 号码池大小: {len(pool)}, 生成 {n_groups} 组 × {n_per_group} 号")
    groups = generate_groups(pool, n_per_group, n_groups, seed=2026)

    # Build output
    out_dir = PRED_DIR / date_str
    out_dir.mkdir(parents=True, exist_ok=True)

    # CSV output — horizontal: groups,num_1,...,num_N
    csv_path = out_dir / "we_groups.csv"
    num_cols = [f"num_{i+1}" for i in range(n_per_group)]
    csv_rows = []
    for gi, group in enumerate(groups):
        numbers = sorted(sn.number for sn in group)
        row = {"groups": f"g{gi+1}"}
        for ci, col in enumerate(num_cols):
            row[col] = numbers[ci] if ci < len(numbers) else ""
        csv_rows.append(row)
    pd.DataFrame(csv_rows).to_csv(csv_path, index=False)

    # Compute pairwise distances
    group_sets = [set(sn.number for sn in g) for g in groups]
    pairwise_dists = []
    for i in range(len(group_sets)):
        for j in range(i + 1, len(group_sets)):
            pairwise_dists.append(len(group_sets[i].symmetric_difference(group_sets[j])))

    # JSON summary
    summary = {
        "date": date_str,
        "config": {
            "n_per_group": n_per_group,
            "n_groups": n_groups,
        },
        "row_rates": {Q_LABELS[r]: round(v, 4) for r, v in row_rates.items()},
        "col_rates": {str(c + 1): round(v, 4) for c, v in col_rates.items()},
        "pool_size": len(pool),
        "groups": [],
        "pairwise_distance": {
            "avg": round(sum(pairwise_dists) / len(pairwise_dists), 1) if pairwise_dists else 0,
            "min": min(pairwise_dists) if pairwise_dists else 0,
            "max": max(pairwise_dists) if pairwise_dists else 0,
        },
    }

    for gi, group in enumerate(groups):
        numbers = sorted(sn.number for sn in group)
        sources = [f"q{Q_LABELS[sn.row]}×#{sn.col+1}" for sn in group]
        avg_score = sum(sn.score for sn in group) / len(group) if group else 0
        summary["groups"].append({
            "id": gi + 1,
            "numbers": numbers,
            "avg_score": round(avg_score, 4),
            "sources": sources,
        })

    json_path = out_dir / "we_groups_summary.json"
    json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))

    # Also append to daily_report.json if it exists
    report_path = out_dir / "daily_report.json"
    if report_path.exists():
        try:
            report = json.loads(report_path.read_text())
        except Exception:
            report = {}
    else:
        report = {}

    report["we_groups"] = {
        "pool_size": len(pool),
        "n_per_group": n_per_group,
        "n_groups": len(groups),
        "groups": [sorted(sn.number for sn in g) for g in groups],
        "pairwise_distance": summary["pairwise_distance"],
    }
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False))

    # Print copy-friendly CSV: groups,num_1,...,num_N
    print(f"\n[WE分组] 生成 {len(groups)} 组 (池={len(pool)}, ≥27%行列过滤):")
    header = "groups," + ",".join(f"num_{i+1}" for i in range(n_per_group))
    print(header)
    for gi, group in enumerate(groups):
        numbers = sorted(sn.number for sn in group)
        row = f"g{gi+1}," + ",".join(str(n) for n in numbers)
        print(row)
    print()

    if pairwise_dists:
        print(f"[WE分组] 组间距离: avg={summary['pairwise_distance']['avg']:.1f}, "
              f"min={summary['pairwise_distance']['min']}, "
              f"max={summary['pairwise_distance']['max']}")

    print(f"[WE分组] 保存: {csv_path}")
    print(f"[WE分组] 保存: {json_path}")

    return summary


def run_backtest(
    n_per_group: int = 10,
    group_counts: tuple[int, ...] = (10, 30, 50),
    n_days: int = 60,
    min_rate: float = 0.27,
    compare_freshness: bool = False,
) -> None:
    """
    回测: 对历史每天生成分组, 统计10中K命中分布。

    Args:
        compare_freshness: True时对比5种模式 (去重/去重-昨开/去重+D1/D2/D3)
    """
    from collections import Counter
    from kl8Forecasting.backtest_window import resolve_backtest_dates

    df, target_cols = load_data()
    dates = resolve_backtest_dates(df, start_date=BACKTEST_START)
    dates = dates[-n_days:]

    if compare_freshness:
        modes = [
            ("仅去重", 0, 0),          # freshness=0, min_rate=0
            ("去重-昨开", -1, 0),       # special: exclude yesterday's drawn numbers from pool
            ("去重+D-1", 1, 0),         # freshness=1, min_rate=0
            ("去重+D-2", 2, 0),         # freshness=2
            ("去重+D-3", 3, 0),         # freshness=3
        ]
    else:
        modes = [("default", 1 if min_rate == 0 else 1, min_rate)]

    gc_list = [10, 30, 50]  # compare across group counts

    print(f"\n{'='*78}")
    print(f"  WE分组回测对比: {n_days}天, 每组{n_per_group}号, 禁4+连号")
    print(f"{'='*78}")

    # Pre-compute rates once
    row_rates, col_rates = compute_hit_rates(df, target_cols, n_days=60)
    max_gc = max(gc_list)

    # Collect all results: mode -> gc -> hit_dist, daily_ge8
    all_results: dict[str, dict] = {}

    for mode_name, fresh_days, mrate in modes:
        # Per gc -> {k: count}
        hit_dists = {gc: {k: 0 for k in range(11)} for gc in gc_list}
        daily_ge8 = {gc: [] for gc in gc_list}
        pool_sizes: list[int] = []
        total_days = 0

        for i, date_str in enumerate(dates):
            actual = get_actual(df, target_cols, date_str)
            we = _load_we_matrix(date_str)
            if actual is None or we is None:
                continue

            if fresh_days == -1:
                pool = build_scored_pool(
                    date_str, row_rates, col_rates, df, target_cols,
                    min_rate=mrate, freshness_days=0,
                )
                prev_dates = sorted(
                    d.name for d in PRED_DIR.iterdir()
                    if d.is_dir() and d.name.startswith("2") and d.name < date_str
                    and (d / "predictions.csv").exists()
                )
                yest_actual: set[int] = set()
                if prev_dates:
                    ya = get_actual(df, target_cols, prev_dates[-1])
                    if ya:
                        yest_actual = set(ya)
                pool = [sn for sn in pool if sn.number not in yest_actual]
            else:
                pool = build_scored_pool(
                    date_str, row_rates, col_rates, df, target_cols,
                    min_rate=mrate, freshness_days=fresh_days,
                )

            if len(pool) < n_per_group:
                continue

            groups = generate_groups(pool, n_per_group, max_gc, seed=2026)
            actual_set = set(actual)
            total_days += 1
            pool_sizes.append(len(pool))

            group_hits = []
            for group in groups:
                nums = set(sn.number for sn in group)
                group_hits.append(len(nums & actual_set))

            for gc in gc_list:
                subset = group_hits[:gc]
                for h in subset:
                    hit_dists[gc][h] += 1
                daily_ge8[gc].append(sum(1 for h in subset if h >= 8))

        avg_pool = sum(pool_sizes) / len(pool_sizes) if pool_sizes else 0
        all_results[mode_name] = {
            "hit_dists": hit_dists, "daily_ge8": daily_ge8,
            "total_days": total_days, "avg_pool": avg_pool,
        }

    # Print comparison table for each group count
    for gc in gc_list:
        print(f"\n--- {gc}组/天 ---")
        print(f"| 模式 | 池 | 10中7 | 10中8 | 10中9 | 10中10 | ≥8组占比 | ≥8天数 | 均命中 |")
        print(f"|------|-----|-------|-------|-------|--------|---------|--------|--------|")

        for mode_name, _, _ in modes:
            r = all_results[mode_name]
            hd = r["hit_dists"][gc]
            total_groups = sum(hd.values())
            if total_groups == 0:
                continue

            avg_hits = sum(k * v for k, v in hd.items()) / total_groups
            ge8_total = sum(hd[k] for k in range(8, 11))
            ge8_days = sum(1 for n in r["daily_ge8"][gc] if n > 0)
            td = r["total_days"]

            def _fmt(cnt: int) -> str:
                return f"{cnt}({cnt/total_groups*100:.2f}%)" if cnt > 0 else "0"

            ge8_s = f"{ge8_total}({ge8_total/total_groups*100:.2f}%)" if ge8_total > 0 else "0"

            print(f"| {mode_name:<8} | ~{r['avg_pool']:.0f} | {_fmt(hd[7])} | {_fmt(hd[8])} "
                  f"| {_fmt(hd[9])} | {_fmt(hd[10])} | {ge8_s} | {ge8_days}/{td} "
                  f"| {avg_hits:.2f} |")

    print(f"\n> 基线: 随机10/80选10, 期望命中 = 10×20/80 = 2.50/10")
    print(f"> 回测{n_days}天, 5种去重/新鲜度模式 × 3种组数(10/30/50)")


def main() -> None:
    parser = argparse.ArgumentParser(description="WE分组选号生成器")
    parser.add_argument("--date", type=str, default=None, help="目标日期 (YYYY-MM-DD)")
    parser.add_argument("--n-per-group", type=int, default=10, help="每组号码数 (默认10)")
    parser.add_argument("--n-groups", type=int, default=10, help="组数 (默认10)")
    parser.add_argument("--backtest", action="store_true", help="运行回测模式")
    parser.add_argument("--backtest-days", type=int, default=60, help="回测天数 (默认60)")
    parser.add_argument("--min-rate", type=float, default=0.27, help="行列最低命中率过滤 (默认0.27, 0=无过滤)")
    parser.add_argument("--freshness", type=int, default=1, help="D-K新鲜度排除天数 (默认1=D-1)")
    parser.add_argument("--compare-freshness", action="store_true", help="对比去重/D1/D2/D3/去重-昨开")
    args = parser.parse_args()

    if args.compare_freshness:
        run_backtest(args.n_per_group, (10, 30, 50), args.backtest_days, compare_freshness=True)
    elif args.backtest:
        run_backtest(args.n_per_group, (10, 30, 50), args.backtest_days, args.min_rate)
    else:
        if not args.date:
            parser.error("--date is required (or use --backtest)")
        result = run_single_day(args.date, args.n_per_group, args.n_groups,
                               freshness_days=args.freshness)
        if result is None:
            sys.exit(1)


if __name__ == "__main__":
    main()
