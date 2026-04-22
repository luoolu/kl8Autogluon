#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E48: 历史中奖格子位置模板 (Position-Template Replay)
======================================================

问题: 去重 WE 表上, 某期中奖号码所在的 (row, col) 位置是否有记忆性?
若有, 用"历史 xx 期的中奖格子位置"作为模板, 应用到今日 WE, 读出同位置号码
作为一组, 应当优于随机.

算法:
1. 对每个历史日 D (有 actual 开奖 A_D):
   - 加载 WE 去重矩阵 M_D (9x20)
   - 找出"中奖格子位置" positions_D = {(r, c) : M_D[r,c] ∈ A_D}
     (按去重后第一次出现; 每个 A_D 号码最多对应 1 个位置)
   - 若 |positions_D| ≥ N, 截取前 N 个 (按 row-then-col 顺序), 作为模板 T_D[N]

2. 对每个目标日 T (前向 out-of-sample):
   - 对每个预算 B ∈ {25, 50, 75, 100, 125, 150, 175, 200}:
     - 取 T 之前最近 B 个有效模板 (T_D[N] for D < T)
     - 对每个模板应用到 M_T, 读出 N 个号码 → 1 组
     - 评估该组对 A_T 的命中

3. 聚合:
   - 跨 T 统计每 B 的 hit 分布
   - 对比随机基线 (任取 10 个不同号码)
   - 多日窗口命中率 + EV

评估的 N 值: 10, 9, 8 (对应选10/选9/选8)

输出:
- experiments/e48_results/e48_template_stats.json
- experiments/e48_results/e48_template_coverage.csv
- experiments/e48_results/e48_template_ev.csv
- experiments/e48_results/e48_report.md
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from functools import lru_cache
from math import comb
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from Tools.accuracy_first_engine import load_data, get_actual
from Tools.we_grid_picker import _load_we_matrix, QUANTILES
from kl8Forecasting.backtest_window import resolve_backtest_dates

RESULTS_DIR = PROJECT_ROOT / "experiments" / "e48_results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
BACKTEST_START = "2025-08-16"

PRIZE_TABLE: dict[int, dict[int, int]] = {
    10: {10: 5_000_000, 9: 8_000, 8: 800, 7: 80, 6: 20, 5: 5, 0: 2},
    9:  {9: 300_000, 8: 3_000, 7: 200, 6: 20, 5: 5, 4: 3},
    8:  {8: 50_000, 7: 800, 6: 50, 5: 10, 4: 3},
}
TICKET_COST = 2.0


@lru_cache(maxsize=4096)
def _load_we_cached(date_str: str):
    return _load_we_matrix(date_str)


def _dedup_grid(date_str: str) -> tuple[np.ndarray, dict[int, tuple[int, int]]] | None:
    """Return (9x20 grid with first-occurrence-only, {num: (r,c)} dedup map) or None."""
    we = _load_we_cached(date_str)
    if we is None:
        return None
    raw = np.zeros((9, 20), dtype=int)
    for qi, q in enumerate(QUANTILES):
        if q in we:
            for ci in range(20):
                raw[qi, ci] = we[q][ci]
    # dedup: for each number, keep first (row, col)
    num_to_cell: dict[int, tuple[int, int]] = {}
    for r in range(9):
        for c in range(20):
            v = int(raw[r, c])
            if v < 1 or v > 80:
                continue
            if v not in num_to_cell:
                num_to_cell[v] = (r, c)
    return raw, num_to_cell


def _extract_template(date_str: str, actual: set[int], N: int) -> list[tuple[int, int]] | None:
    """Find (row, col) positions of drawn numbers in dedup WE on date_str.
    Return first N positions (row-then-col ordered) or None if <N."""
    res = _dedup_grid(date_str)
    if res is None:
        return None
    _, num_to_cell = res
    # positions of drawn numbers that appear in dedup matrix
    positions = sorted(
        (num_to_cell[n] for n in actual if n in num_to_cell),
        key=lambda p: (p[0], p[1]),
    )
    if len(positions) < N:
        return None
    return positions[:N]


def _apply_template(date_str: str, template: list[tuple[int, int]]) -> list[int] | None:
    """Read numbers at template positions from date_str's dedup WE matrix."""
    res = _dedup_grid(date_str)
    if res is None:
        return None
    raw, _ = res
    nums = []
    for (r, c) in template:
        v = int(raw[r, c])
        if 1 <= v <= 80:
            nums.append(v)
    # Dedup within the resulting group (a template position might read a repeat)
    seen = set()
    out = []
    for v in nums:
        if v not in seen:
            seen.add(v)
            out.append(v)
    return out if len(out) >= len(template) * 0.7 else None  # drop if too few unique


def _random_ev_per_ticket(N: int) -> float:
    """Hypergeometric expected prize for random 选N ticket."""
    total = comb(80, N)
    ev = 0.0
    for k in range(N + 1):
        p = comb(20, k) * comb(60, N - k) / total
        ev += p * PRIZE_TABLE.get(N, {}).get(k, 0)
    return ev


def run(n_target_days: int = 60, n_values: list[int] = (10, 9, 8),
        budgets: list[int] = (25, 50, 75, 100, 125, 150, 175, 200),
        verbose: bool = False) -> dict[str, Any]:
    df, target_cols = load_data()
    all_dates = resolve_backtest_dates(df, start_date=BACKTEST_START)
    # Want enough history for largest budget; target window = last N days
    target_dates = all_dates[-n_target_days:]

    rand_ev = {N: _random_ev_per_ticket(N) for N in n_values}
    print(f"[E48] 目标窗口: {len(target_dates)} 天 ({target_dates[0]} → {target_dates[-1]})")
    print(f"[E48] 模板 N 值: {list(n_values)}")
    print(f"[E48] 预算档位: {list(budgets)}")
    for N, ev in rand_ev.items():
        print(f"  选{N} 随机 EV/票: ¥{ev:.3f}")
    sys.stdout.flush()

    # Pre-build template pool: for each possible source-date, extract template at each N
    templates_by_N: dict[int, list[tuple[str, list[tuple[int, int]]]]] = {N: [] for N in n_values}
    for src in all_dates:
        actual = get_actual(df, target_cols, src)
        if actual is None:
            continue
        actual_set = set(actual)
        for N in n_values:
            t = _extract_template(src, actual_set, N)
            if t is not None:
                templates_by_N[N].append((src, t))
    for N in n_values:
        print(f"  N={N}: 可用模板 = {len(templates_by_N[N])} 个 (从 {len(all_dates)} 天中抽取)")
    sys.stdout.flush()

    # For each target day + N + budget, apply latest B templates strictly before target
    # Stats structure: per (N, budget) list of per-day stats
    curves: dict[tuple[int, int], list[dict[str, Any]]] = defaultdict(list)

    for di, target in enumerate(target_dates):
        target_actual = get_actual(df, target_cols, target)
        if target_actual is None:
            continue
        target_set = set(target_actual)
        target_res = _dedup_grid(target)
        if target_res is None:
            continue

        for N in n_values:
            # filter templates from dates < target
            past_templates = [(d, t) for (d, t) in templates_by_N[N] if d < target]
            past_templates.sort(key=lambda x: x[0])  # chronological
            if not past_templates:
                continue
            for B in budgets:
                use = past_templates[-B:]
                groups = []
                for (src_date, tmpl) in use:
                    nums = _apply_template(target, tmpl)
                    if nums and len(nums) >= N:
                        groups.append(nums[:N])
                if not groups:
                    continue
                per_group_hits = [len(set(g) & target_set) for g in groups]
                curves[(N, B)].append({
                    "date": target,
                    "n_groups": len(groups),
                    "per_group_hits": per_group_hits,
                    "max_hits": max(per_group_hits),
                    "mean_hits": sum(per_group_hits) / len(per_group_hits),
                    "n_fullhit": sum(1 for h in per_group_hits if h == N),
                    "n_ge_n_minus_1": sum(1 for h in per_group_hits if h >= N - 1),
                    "n_ge_n_minus_2": sum(1 for h in per_group_hits if h >= N - 2),
                    "n_ge_n_minus_3": sum(1 for h in per_group_hits if h >= N - 3),
                })

        if verbose and (di + 1) % 5 == 0:
            print(f"  [{di+1}/{len(target_dates)}] {target}", flush=True)

    # Aggregate: per (N, budget) compute hit distribution + EV + full-hit rate
    coverage_rows = []
    ev_rows = []
    window_rows = []
    for (N, B), stats in curves.items():
        if not stats:
            continue
        all_hits = [h for s in stats for h in s["per_group_hits"]]
        hit_dist = Counter(all_hits)
        total_tickets = len(all_hits)
        total_days = len(stats)
        total_prize = sum(PRIZE_TABLE.get(N, {}).get(h, 0) for h in all_hits)
        ev_per_ticket = total_prize / total_tickets if total_tickets else 0.0
        full_hit_days = sum(1 for s in stats if s["n_fullhit"] > 0)
        n_minus_1_days = sum(1 for s in stats if s["n_ge_n_minus_1"] > 0)
        n_minus_2_days = sum(1 for s in stats if s["n_ge_n_minus_2"] > 0)
        coverage_rows.append({
            "N": N,
            "budget": B,
            "days": total_days,
            "total_tickets": total_tickets,
            "full_hit_days": full_hit_days,
            "full_hit_rate": full_hit_days / total_days if total_days else 0.0,
            f"days_with_ge_{N-1}": n_minus_1_days,
            f"pct_days_ge_{N-1}": n_minus_1_days / total_days if total_days else 0.0,
            f"days_with_ge_{N-2}": n_minus_2_days,
            f"pct_days_ge_{N-2}": n_minus_2_days / total_days if total_days else 0.0,
            "mean_hits_per_group": float(np.mean(all_hits)) if all_hits else 0.0,
            "mean_max_per_day": float(np.mean([s["max_hits"] for s in stats])) if stats else 0.0,
            **{f"hits_{h}": hit_dist.get(h, 0) for h in range(0, N + 1)},
        })
        ev_rows.append({
            "N": N,
            "budget": B,
            "days": total_days,
            "total_tickets": total_tickets,
            "total_prize_yuan": round(total_prize, 2),
            "total_cost_yuan": round(total_tickets * TICKET_COST, 2),
            "net_profit_yuan": round(total_prize - total_tickets * TICKET_COST, 2),
            "ev_per_ticket": round(ev_per_ticket, 4),
            "rand_ev_per_ticket": round(rand_ev[N], 4),
            "lift_ratio": round(ev_per_ticket / rand_ev[N], 3) if rand_ev[N] else 0.0,
            "return_rate_pct": round(ev_per_ticket / TICKET_COST * 100, 1),
            "random_return_rate_pct": round(rand_ev[N] / TICKET_COST * 100, 1),
        })
        # windowed
        sorted_stats = sorted(stats, key=lambda s: s["date"])
        for window in (15, 30, 60):
            if window > len(sorted_stats):
                continue
            for threshold in range(max(1, N - 3), N + 1):
                flags = [1 if max(s["per_group_hits"]) >= threshold else 0
                         for s in sorted_stats]
                rolls = []
                for i in range(len(flags) - window + 1):
                    rolls.append(sum(flags[i:i + window]))
                if not rolls:
                    continue
                n_any = sum(1 for r in rolls if r >= 1)
                window_rows.append({
                    "N": N,
                    "budget": B,
                    "threshold": threshold,
                    "window_days": window,
                    "n_windows": len(rolls),
                    "windows_with_any_hit": n_any,
                    "pct_windows_with_hit": round(n_any / len(rolls) * 100, 2),
                    "expected_hits_per_window": round(float(np.mean(rolls)), 3),
                })

    pd.DataFrame(coverage_rows).to_csv(RESULTS_DIR / "e48_template_coverage.csv", index=False)
    pd.DataFrame(ev_rows).to_csv(RESULTS_DIR / "e48_template_ev.csv", index=False)
    pd.DataFrame(window_rows).to_csv(RESULTS_DIR / "e48_template_window.csv", index=False)

    summary = {
        "backtest_start": BACKTEST_START,
        "n_target_days": len(target_dates),
        "n_values": list(n_values),
        "budgets": list(budgets),
        "random_baseline_ev": rand_ev,
        "templates_available": {str(N): len(templates_by_N[N]) for N in n_values},
        "coverage": coverage_rows,
        "ev": ev_rows,
    }
    (RESULTS_DIR / "e48_template_stats.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-target-days", type=int, default=60)
    parser.add_argument("--n-values", nargs="+", type=int, default=[10, 9, 8])
    parser.add_argument("--budgets", nargs="+", type=int,
                        default=[25, 50, 75, 100, 125, 150, 175, 200])
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    summary = run(n_target_days=args.n_target_days, n_values=args.n_values,
                  budgets=args.budgets, verbose=args.verbose)

    print("\n===== E48 SUMMARY =====")
    print(f"Target days: {summary['n_target_days']}")
    print(f"Templates available: {summary['templates_available']}")
    print()
    # Print EV table
    ev = pd.DataFrame(summary["ev"]).sort_values(["N", "budget"])
    print(ev[["N", "budget", "total_tickets", "total_prize_yuan",
             "ev_per_ticket", "rand_ev_per_ticket", "lift_ratio",
             "return_rate_pct"]].to_string(index=False))
    print(f"\nWrote: {RESULTS_DIR}/e48_template_coverage.csv")
    print(f"       {RESULTS_DIR}/e48_template_ev.csv")
    print(f"       {RESULTS_DIR}/e48_template_window.csv")
    print(f"       {RESULTS_DIR}/e48_template_stats.json")


if __name__ == "__main__":
    main()
