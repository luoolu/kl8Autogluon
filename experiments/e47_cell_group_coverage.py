#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E47: we_cell_group 深度覆盖研究 (含 EV 分析)
==============================================

目标:
1. 历史去重格子分布 — 过去 N 天 WE 表去重后号码池的分布特征
2. 格子命中档案 — 每 (row, col) 维度的历史命中率 + 趋势
3. 行/列置信度趋势
4. 最优覆盖曲线 — 在 N=10/9/8 每组 × 预算 25/50/75/100 组下, 覆盖 ≥K/N 命中的日概率
5. EV 分析 — 按真实 KL8 奖金结构 (选10 5M/8K/800/80/20/5/2, 选9 300K/3K/200/20/5,
   选8 50K/800/50/10/3), 对比随机基线与 ensemble 的期望回报

方法:
- 回看 2025-08-16 之后所有可回放日
- 每天固定 n_groups=100 生成 (seed=2026 确定性)
- 严格 walk-forward: 计算 row_rates/col_rates 仅用 date < t 的历史
- 对每组与实际 20 号开奖求交集, 记录命中分布
- 跨日聚合 coverage + 每 (N, budget) 组合的 EV

输出:
- experiments/e47_results/e47_coverage_stats.json
- experiments/e47_results/e47_cell_hotness.csv (180 cells)
- experiments/e47_results/e47_coverage_curve.csv
- experiments/e47_results/e47_ev_table.csv
- experiments/e47_results/e47_report.md
"""
from __future__ import annotations

import argparse
import json
import sys
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from Tools.accuracy_first_engine import load_data, get_actual
from Tools.we_grid_picker import _load_we_matrix, QUANTILES
from Tools.we_group_generator import (
    build_scored_pool, generate_groups_elite,
    generate_groups as _generate_groups_fallback,
    ScoredNumber,
)
from kl8Forecasting.backtest_window import resolve_backtest_dates

RESULTS_DIR = PROJECT_ROOT / "experiments" / "e47_results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
BACKTEST_START = "2025-08-16"

# KL8 官方奖金表 (2元票价) — 选N中K 对应奖金
PRIZE_TABLE: dict[int, dict[int, int]] = {
    10: {10: 5_000_000, 9: 8_000, 8: 800, 7: 80, 6: 20, 5: 5, 0: 2},
    9:  {9: 300_000, 8: 3_000, 7: 200, 6: 20, 5: 5, 4: 3},
    8:  {8: 50_000, 7: 800, 6: 50, 5: 10, 4: 3},
    7:  {7: 12_000, 6: 180, 5: 10, 4: 3},
    6:  {6: 3_000, 5: 30, 4: 6, 3: 3},
    5:  {5: 1_000, 4: 21, 3: 3},
    4:  {4: 100, 3: 5, 2: 3},
    3:  {3: 53, 2: 3},
}

TICKET_COST = 2.0  # 元/注


from functools import lru_cache


@lru_cache(maxsize=4096)
def _load_we_matrix_cached(date_str: str):
    return _load_we_matrix(date_str)


_RATE_CACHE: dict[str, tuple[dict, dict, dict]] = {}


def _compute_rates_up_to(
    dates: list[str],
    cutoff_date: str,
    df: pd.DataFrame,
    target_cols: list[str],
    n_days: int = 60,
) -> tuple[dict[int, float], dict[int, float], dict[int, float]]:
    """Cached per cutoff_date — rates don't depend on N."""
    if cutoff_date in _RATE_CACHE:
        return _RATE_CACHE[cutoff_date]
    """Walk-forward 安全: 仅用 date < cutoff 的数据计算行/列/号码命中率.

    Returns:
        (row_rates, col_rates, num_rates)
    """
    use_dates = [d for d in dates if d < cutoff_date][-n_days:]
    row_h, row_t = [0] * 9, [0] * 9
    col_h, col_t = [0] * 20, [0] * 20
    num_h: Counter[int] = Counter()
    num_t: Counter[int] = Counter()

    for i, d in enumerate(use_dates):
        actual = get_actual(df, target_cols, d)
        we = _load_we_matrix_cached(d)
        if actual is None or we is None:
            continue
        grid = np.zeros((9, 20), dtype=int)
        for qi, q in enumerate(QUANTILES):
            if q in we:
                for ci in range(20):
                    grid[qi, ci] = we[q][ci]
        # D-1 exclusion based on previous day in use_dates
        yest = set(get_actual(df, target_cols, use_dates[i - 1]) or []) if i > 0 else set()
        actual_set = set(actual)
        seen: set[int] = set()
        for r in range(9):
            for c in range(20):
                v = int(grid[r, c])
                if v < 1 or v > 80 or v in seen:
                    continue
                seen.add(v)
                if v in yest:
                    continue
                row_t[r] += 1
                col_t[c] += 1
                num_t[v] += 1
                if v in actual_set:
                    row_h[r] += 1
                    col_h[c] += 1
                    num_h[v] += 1

    row_rates = {r: (row_h[r] / row_t[r] if row_t[r] else 0.25) for r in range(9)}
    col_rates = {c: (col_h[c] / col_t[c] if col_t[c] else 0.25) for c in range(20)}
    num_rates = {n: (num_h[n] / num_t[n] if num_t[n] else 0.25) for n in range(1, 81)}
    _RATE_CACHE[cutoff_date] = (row_rates, col_rates, num_rates)
    return row_rates, col_rates, num_rates


def _replay_groups(
    date_str: str,
    n_per_group: int,
    n_groups: int,
    all_dates: list[str],
    df: pd.DataFrame,
    target_cols: list[str],
    freshness_days: int = 1,
) -> list[list[int]] | None:
    """Walk-forward safe replay — returns list of number lists, or None."""
    row_rates, col_rates, num_rates = _compute_rates_up_to(
        all_dates, date_str, df, target_cols, n_days=60
    )
    pool = build_scored_pool(date_str, row_rates, col_rates, df, target_cols,
                             freshness_days=freshness_days)
    if not pool:
        return None
    groups = generate_groups_elite(pool, n_per_group, n_groups,
                                   top_m=25, num_rates=num_rates)
    if len(groups) < min(n_groups, 5):
        extra = _generate_groups_fallback(pool, n_per_group, n_groups, seed=2026)
        seen = {frozenset(sn.number for sn in g) for g in groups}
        for g in extra:
            k = frozenset(sn.number for sn in g)
            if k not in seen:
                groups.append(g)
                seen.add(k)
                if len(groups) >= n_groups:
                    break
    return [sorted(sn.number for sn in g) for g in groups]


def _extract_cell_map(date_str: str) -> dict[int, tuple[int, int]]:
    """Map num -> (row_idx, col_idx) from dedup WE matrix (first occurrence)."""
    we = _load_we_matrix_cached(date_str)
    if not we:
        return {}
    num_to_cell: dict[int, tuple[int, int]] = {}
    for qi, q in enumerate(QUANTILES):
        if q not in we:
            continue
        for ci in range(20):
            n = we[q][ci]
            if n not in num_to_cell:
                num_to_cell[n] = (qi, ci)
    return num_to_cell


def _random_prize_per_ticket(N: int) -> float:
    """Expected prize per single random 选N ticket (2元), via hypergeometric."""
    from math import comb
    ev = 0.0
    total = comb(80, N)
    for k in range(0, N + 1):
        # P(X=k) = C(20,k) * C(60, N-k) / C(80, N)
        p = comb(20, k) * comb(60, N - k) / total
        ev += p * PRIZE_TABLE.get(N, {}).get(k, 0)
    return ev


def run(n_days: int, n_per_groups: list[int], n_groups: int = 100,
        freshness_days: int = 1, verbose: bool = False) -> dict[str, Any]:
    df, target_cols = load_data()
    all_dates = resolve_backtest_dates(df, start_date=BACKTEST_START)
    # skip first 60 so walk-forward rate has lookback
    dates = all_dates[60:]
    if n_days and n_days < len(dates):
        dates = dates[-n_days:]

    print(f"[E47] 回放 {len(dates)} 天 × N∈{n_per_groups} × {n_groups} 组/日")
    print(f"[E47] 随机基线 EV/ticket:")
    rand_ev = {N: _random_prize_per_ticket(N) for N in n_per_groups}
    for N, ev in rand_ev.items():
        print(f"  选{N}: 随机 EV={ev:.3f}元/票 ({ev/TICKET_COST*100:.1f}% 返奖)")

    # cell hotness aggregator
    cell_hits = np.zeros((9, 20), dtype=int)
    cell_active = np.zeros((9, 20), dtype=int)
    num_hits = Counter()
    num_active = Counter()

    # per-N per-day stats
    curves: dict[int, list[dict[str, Any]]] = {N: [] for N in n_per_groups}

    for di, date in enumerate(dates):
        actual = get_actual(df, target_cols, date)
        if actual is None:
            continue
        cell_map = _extract_cell_map(date)
        if not cell_map:
            continue
        for n, (qi, ci) in cell_map.items():
            cell_active[qi, ci] += 1
            if n in actual:
                cell_hits[qi, ci] += 1
            num_active[n] += 1
            if n in actual:
                num_hits[n] += 1

        for N in n_per_groups:
            try:
                groups = _replay_groups(date, N, n_groups, all_dates, df, target_cols,
                                        freshness_days=freshness_days)
            except Exception as e:
                if verbose:
                    print(f"  [{date}] N={N} FAIL: {e}")
                continue
            if not groups:
                continue
            per_group_hits = [len(set(g) & actual) for g in groups]
            stat = {
                "date": date,
                "n_groups": len(groups),
                "per_group_hits": per_group_hits,
                "max_hits": max(per_group_hits),
                "min_hits": min(per_group_hits),
                "mean_hits": sum(per_group_hits) / len(per_group_hits),
                "n_fullhit": sum(1 for h in per_group_hits if h == N),
            }
            curves[N].append(stat)
        if verbose and (di + 1) % 5 == 0:
            print(f"  [{di+1}/{len(dates)}] {date}", flush=True)

    # Cell hotness CSV
    rows = []
    for qi in range(9):
        for ci in range(20):
            if cell_active[qi, ci] == 0:
                continue
            rows.append({
                "row_q": QUANTILES[qi],
                "col": ci + 1,
                "active_days": int(cell_active[qi, ci]),
                "hit_days": int(cell_hits[qi, ci]),
                "hit_rate": float(cell_hits[qi, ci] / cell_active[qi, ci]),
            })
    cell_df = pd.DataFrame(rows).sort_values("hit_rate", ascending=False)
    cell_df.to_csv(RESULTS_DIR / "e47_cell_hotness.csv", index=False)

    # Coverage curves + EV table
    curve_rows = []
    ev_rows = []
    for N, day_stats in curves.items():
        if not day_stats:
            continue
        for budget in (10, 25, 50, 75, 100):
            if budget > n_groups:
                continue
            full_days = 0
            partial_days: dict[int, int] = defaultdict(int)
            mean_of_max = []
            # EV aggregator: sum prize across all groups × days / (budget × days × ticket_cost)
            total_prize = 0.0
            total_tickets = 0
            hit_dist_agg: Counter[int] = Counter()
            for stat in day_stats:
                prefix = stat["per_group_hits"][:budget]
                if not prefix:
                    continue
                max_in_budget = max(prefix)
                mean_of_max.append(max_in_budget)
                if max_in_budget == N:
                    full_days += 1
                for t in range(1, N + 1):
                    if max_in_budget >= t:
                        partial_days[t] += 1
                # per-group prize
                for h in prefix:
                    prize = PRIZE_TABLE.get(N, {}).get(h, 0)
                    total_prize += prize
                    total_tickets += 1
                    hit_dist_agg[h] += 1
            total_days = len([s for s in day_stats if s["per_group_hits"][:budget]])
            ev_per_ticket = total_prize / total_tickets if total_tickets else 0.0
            ev_per_day = total_prize / total_days if total_days else 0.0
            row = {
                "N": N,
                "budget": budget,
                "days": total_days,
                "full_hit_days": full_days,
                "full_hit_rate": full_days / total_days if total_days else 0.0,
                "mean_max_hits": float(np.mean(mean_of_max)) if mean_of_max else 0.0,
            }
            for t in range(max(1, N - 4), N + 1):
                row[f"p_max_ge_{t}"] = partial_days[t] / total_days if total_days else 0.0
            curve_rows.append(row)
            # EV comparison
            daily_cost = TICKET_COST * budget
            ev_rows.append({
                "N": N,
                "budget": budget,
                "days": total_days,
                "total_prize_yuan": round(total_prize, 2),
                "total_cost_yuan": round(total_days * daily_cost, 2),
                "net_profit_yuan": round(total_prize - total_days * daily_cost, 2),
                "ev_per_ticket": round(ev_per_ticket, 4),
                "ev_per_day": round(ev_per_day, 2),
                "rand_ev_per_ticket": round(rand_ev[N], 4),
                "lift_ratio": round(ev_per_ticket / rand_ev[N], 3) if rand_ev[N] else 0.0,
                "return_rate_pct": round(ev_per_ticket / TICKET_COST * 100, 1),
                **{f"hits_{h}_count": hit_dist_agg.get(h, 0) for h in range(0, N + 1)},
            })
    curve_df = pd.DataFrame(curve_rows)
    curve_df.to_csv(RESULTS_DIR / "e47_coverage_curve.csv", index=False)
    ev_df = pd.DataFrame(ev_rows)
    ev_df.to_csv(RESULTS_DIR / "e47_ev_table.csv", index=False)

    # ---- Multi-day window analysis (30/60/90 day rolling) ----
    # 目标不是每日命中, 是多日/多月窗口内偶尔全中.
    # 对每 (N, budget, window_days) 组合计算: 滚动窗口内 P(至少 1 次 full-hit)
    window_rows = []
    for N, day_stats in curves.items():
        if not day_stats:
            continue
        day_stats_sorted = sorted(day_stats, key=lambda s: s["date"])
        for budget in (25, 50, 75, 100):
            if budget > n_groups:
                continue
            # 每日是否有"预算内 max hits ≥ threshold"
            for threshold in range(max(1, N - 3), N + 1):
                flags = [1 if max(s["per_group_hits"][:budget]) >= threshold else 0
                         for s in day_stats_sorted]
                for window in (15, 30, 60, 90):
                    if window > len(flags):
                        continue
                    # rolling count
                    rolling_hit_days = []
                    for i in range(len(flags) - window + 1):
                        rolling_hit_days.append(sum(flags[i:i + window]))
                    n_windows_with_hit = sum(1 for r in rolling_hit_days if r >= 1)
                    frac_windows = n_windows_with_hit / len(rolling_hit_days)
                    expected_hits_per_window = float(np.mean(rolling_hit_days))
                    window_rows.append({
                        "N": N,
                        "budget": budget,
                        "threshold": threshold,
                        "window_days": window,
                        "n_windows": len(rolling_hit_days),
                        "windows_with_any_hit": n_windows_with_hit,
                        "pct_windows_with_hit": round(frac_windows * 100, 2),
                        "expected_hits_per_window": round(expected_hits_per_window, 3),
                        "expected_cost_per_window": round(window * budget * TICKET_COST, 2),
                    })
    window_df = pd.DataFrame(window_rows)
    window_df.to_csv(RESULTS_DIR / "e47_window_coverage.csv", index=False)

    # ---- Row/Col frequency trend (rolling) ----
    # 对每个 row (q0.1-0.9) 和 col (#1-20), 计算每日 hit rate, 然后 30 天 rolling mean
    row_trend_rows = []
    col_trend_rows = []
    # Gather per-day per-row/col hit counts
    all_dates_hit = []
    for date in [s["date"] for s in curves.get(n_per_groups[0], [])] if n_per_groups else []:
        actual = get_actual(df, target_cols, date)
        cell_map = _extract_cell_map(date)
        if actual is None or not cell_map:
            continue
        row_h = [0] * 9
        row_t = [0] * 9
        col_h = [0] * 20
        col_t = [0] * 20
        for n, (qi, ci) in cell_map.items():
            row_t[qi] += 1
            col_t[ci] += 1
            if n in actual:
                row_h[qi] += 1
                col_h[ci] += 1
        all_dates_hit.append({
            "date": date,
            "row_h": row_h, "row_t": row_t,
            "col_h": col_h, "col_t": col_t,
        })
    # Rolling 30/60-day trend
    for window in (30, 60):
        for qi in range(9):
            for i in range(len(all_dates_hit) - window + 1):
                window_data = all_dates_hit[i:i + window]
                h = sum(d["row_h"][qi] for d in window_data)
                t = sum(d["row_t"][qi] for d in window_data)
                row_trend_rows.append({
                    "window_days": window,
                    "row_q": QUANTILES[qi],
                    "end_date": window_data[-1]["date"],
                    "hit_rate": round(h / t, 4) if t else 0.0,
                    "n_active_cells": t,
                })
        for ci in range(20):
            for i in range(len(all_dates_hit) - window + 1):
                window_data = all_dates_hit[i:i + window]
                h = sum(d["col_h"][ci] for d in window_data)
                t = sum(d["col_t"][ci] for d in window_data)
                col_trend_rows.append({
                    "window_days": window,
                    "col": ci + 1,
                    "end_date": window_data[-1]["date"],
                    "hit_rate": round(h / t, 4) if t else 0.0,
                    "n_active_cells": t,
                })
    row_trend_df = pd.DataFrame(row_trend_rows)
    col_trend_df = pd.DataFrame(col_trend_rows)
    row_trend_df.to_csv(RESULTS_DIR / "e47_row_trend.csv", index=False)
    col_trend_df.to_csv(RESULTS_DIR / "e47_col_trend.csv", index=False)

    # Summary: stability of each row/col (mean rate + std + trend slope)
    row_stability = []
    for qi in range(9):
        sub = row_trend_df[(row_trend_df["row_q"] == QUANTILES[qi]) &
                           (row_trend_df["window_days"] == 30)]
        if len(sub) < 2:
            continue
        rates = sub["hit_rate"].values
        # slope via linear regression
        x = np.arange(len(rates))
        slope = float(np.polyfit(x, rates, 1)[0]) if len(rates) > 1 else 0.0
        row_stability.append({
            "row_q": QUANTILES[qi],
            "mean_30d": float(np.mean(rates)),
            "std_30d": float(np.std(rates)),
            "min_30d": float(np.min(rates)),
            "max_30d": float(np.max(rates)),
            "slope_per_day": round(slope, 5),
            "first_30d_mean": float(np.mean(rates[:5])) if len(rates) >= 5 else 0.0,
            "last_30d_mean": float(np.mean(rates[-5:])) if len(rates) >= 5 else 0.0,
        })
    col_stability = []
    for ci in range(20):
        sub = col_trend_df[(col_trend_df["col"] == ci + 1) &
                           (col_trend_df["window_days"] == 30)]
        if len(sub) < 2:
            continue
        rates = sub["hit_rate"].values
        x = np.arange(len(rates))
        slope = float(np.polyfit(x, rates, 1)[0]) if len(rates) > 1 else 0.0
        col_stability.append({
            "col": ci + 1,
            "mean_30d": float(np.mean(rates)),
            "std_30d": float(np.std(rates)),
            "min_30d": float(np.min(rates)),
            "max_30d": float(np.max(rates)),
            "slope_per_day": round(slope, 5),
            "first_30d_mean": float(np.mean(rates[:5])) if len(rates) >= 5 else 0.0,
            "last_30d_mean": float(np.mean(rates[-5:])) if len(rates) >= 5 else 0.0,
        })
    pd.DataFrame(row_stability).sort_values("mean_30d", ascending=False).to_csv(
        RESULTS_DIR / "e47_row_stability.csv", index=False)
    pd.DataFrame(col_stability).sort_values("mean_30d", ascending=False).to_csv(
        RESULTS_DIR / "e47_col_stability.csv", index=False)

    summary = {
        "backtest_start": BACKTEST_START,
        "n_dates_replayed": len(dates),
        "n_per_groups": n_per_groups,
        "n_groups_per_day": n_groups,
        "freshness_days": freshness_days,
        "random_baseline_ev": rand_ev,
        "cell_hotness_top20": cell_df.head(20).to_dict(orient="records"),
        "cell_hotness_bottom20": cell_df.tail(20).to_dict(orient="records"),
        "num_hotness_top20": [
            {"num": int(n), "active_days": int(num_active[n]),
             "hit_days": int(num_hits[n]),
             "hit_rate": float(num_hits[n] / num_active[n]) if num_active[n] else 0.0}
            for n, _ in num_hits.most_common(20)
        ],
        "coverage_summary": {
            str(N): {
                "days_analyzed": len(day_stats),
                "grand_mean_hits_per_group": float(
                    np.mean([h for s in day_stats for h in s["per_group_hits"]])
                ) if day_stats else 0.0,
                "grand_mean_max_per_day": float(
                    np.mean([s["max_hits"] for s in day_stats])
                ) if day_stats else 0.0,
                "n_fullhit_days_any_budget": sum(
                    1 for s in day_stats if s["n_fullhit"] > 0
                ),
                "total_fullhit_groups": sum(s["n_fullhit"] for s in day_stats),
            }
            for N, day_stats in curves.items() if day_stats
        },
        "per_day_max": {
            str(N): [{"date": s["date"], "max": s["max_hits"],
                      "mean": round(s["mean_hits"], 2), "n_full": s["n_fullhit"]}
                     for s in day_stats]
            for N, day_stats in curves.items()
        },
    }
    (RESULTS_DIR / "e47_coverage_stats.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-days", type=int, default=60)
    parser.add_argument("--n-per-group-list", nargs="+", type=int, default=[10, 9, 8])
    parser.add_argument("--n-groups", type=int, default=100)
    parser.add_argument("--freshness-days", type=int, default=1)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    n_days = 0 if args.full else args.n_days
    summary = run(n_days=n_days, n_per_groups=args.n_per_group_list,
                  n_groups=args.n_groups, freshness_days=args.freshness_days,
                  verbose=args.verbose)

    print("\n===== SUMMARY =====")
    print(f"Dates replayed: {summary['n_dates_replayed']}")
    for N, stats in summary["coverage_summary"].items():
        print(f"  N={N}: days={stats['days_analyzed']}, "
              f"mean_hit/group={stats['grand_mean_hits_per_group']:.2f}, "
              f"mean_max/day={stats['grand_mean_max_per_day']:.2f}, "
              f"fullhit_days={stats['n_fullhit_days_any_budget']}, "
              f"fullhit_groups={stats['total_fullhit_groups']}")
    print(f"\nWrote: {RESULTS_DIR}/e47_coverage_stats.json")
    print(f"       {RESULTS_DIR}/e47_cell_hotness.csv")
    print(f"       {RESULTS_DIR}/e47_coverage_curve.csv")
    print(f"       {RESULTS_DIR}/e47_ev_table.csv")
    print(f"       {RESULTS_DIR}/e47_window_coverage.csv")
    print(f"       {RESULTS_DIR}/e47_row_trend.csv")
    print(f"       {RESULTS_DIR}/e47_col_trend.csv")
    print(f"       {RESULTS_DIR}/e47_row_stability.csv")
    print(f"       {RESULTS_DIR}/e47_col_stability.csv")


if __name__ == "__main__":
    main()
