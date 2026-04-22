#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E48b: 位置模板回放 — 完善版 (Extended + Bootstrap + Multi-Strategy)
======================================================================

完善 E48 的 5 项扩展:
1. **扩展回测窗口** 60d → 150-200d (验证 N=9 B=25 lift=3.03× 是否稳定)
2. **Bootstrap CI** 对每 (N, budget) lift 做 1000 次 resample → 95% CI
3. **位置频率热图** — 哪些 (row, col) 位置反复出现在中奖模板里?
4. **多模板选位规则** — first-N (E48 原始) vs top-N by row+col score vs random-N
5. **滚动 lift 稳定性** — 30 天滑动窗口的 lift 序列, 是否退化?
6. **尾部 EV 专项** — 7+/N 命中频率 + 单独尾部 lift CI

输出:
- experiments/e48b_results/e48b_extended_ev.csv
- experiments/e48b_results/e48b_bootstrap_ci.csv
- experiments/e48b_results/e48b_position_freq.csv
- experiments/e48b_results/e48b_strategy_compare.csv
- experiments/e48b_results/e48b_rolling_lift.csv
- experiments/e48b_results/e48b_tail_ev.csv
- experiments/e48b_results/e48b_dow_analysis.csv
- experiments/e48b_results/e48b_FINAL.md
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime
from functools import lru_cache
from math import comb
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from Tools.accuracy_first_engine import load_data, get_actual
from Tools.we_grid_picker import _load_we_matrix, QUANTILES
from kl8Forecasting.backtest_window import resolve_backtest_dates

RESULTS_DIR = PROJECT_ROOT / "experiments" / "e48b_results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
BACKTEST_START = "2025-08-16"
RNG_SEED = 2026

PRIZE_TABLE = {
    10: {10: 5_000_000, 9: 8_000, 8: 800, 7: 80, 6: 20, 5: 5, 0: 2},
    9:  {9: 300_000, 8: 3_000, 7: 200, 6: 20, 5: 5, 4: 3},
    8:  {8: 50_000, 7: 800, 6: 50, 5: 10, 4: 3},
}
TICKET_COST = 2.0


@lru_cache(maxsize=4096)
def _load_we_cached(date_str: str):
    return _load_we_matrix(date_str)


def _dedup_grid(date_str: str):
    we = _load_we_cached(date_str)
    if we is None:
        return None
    raw = np.zeros((9, 20), dtype=int)
    for qi, q in enumerate(QUANTILES):
        if q in we:
            for ci in range(20):
                raw[qi, ci] = we[q][ci]
    num_to_cell: dict[int, tuple[int, int]] = {}
    for r in range(9):
        for c in range(20):
            v = int(raw[r, c])
            if 1 <= v <= 80 and v not in num_to_cell:
                num_to_cell[v] = (r, c)
    return raw, num_to_cell


def _extract_template_first(date_str: str, actual: set[int], N: int) -> list[tuple[int, int]] | None:
    """E48 original: first-N positions sorted (row, col)."""
    res = _dedup_grid(date_str)
    if res is None:
        return None
    _, num_to_cell = res
    positions = sorted(
        (num_to_cell[n] for n in actual if n in num_to_cell),
        key=lambda p: (p[0], p[1]),
    )
    return positions[:N] if len(positions) >= N else None


def _extract_template_score(date_str: str, actual: set[int], N: int,
                            row_rates: dict, col_rates: dict) -> list[tuple[int, int]] | None:
    """Top-N by row_rate + col_rate (favor 'hot' cells)."""
    res = _dedup_grid(date_str)
    if res is None:
        return None
    _, num_to_cell = res
    positions = [num_to_cell[n] for n in actual if n in num_to_cell]
    if len(positions) < N:
        return None
    positions.sort(key=lambda p: -(row_rates.get(p[0], 0.25) + col_rates.get(p[1], 0.25)))
    return positions[:N]


def _extract_template_random(date_str: str, actual: set[int], N: int,
                             rng: np.random.Generator) -> list[tuple[int, int]] | None:
    """Random N from positions."""
    res = _dedup_grid(date_str)
    if res is None:
        return None
    _, num_to_cell = res
    positions = [num_to_cell[n] for n in actual if n in num_to_cell]
    if len(positions) < N:
        return None
    idx = rng.choice(len(positions), size=N, replace=False)
    return [positions[i] for i in idx]


def _apply_template(target_date: str, template: list[tuple[int, int]],
                    min_unique_frac: float = 0.7) -> list[int] | None:
    res = _dedup_grid(target_date)
    if res is None:
        return None
    raw, _ = res
    seen: set[int] = set()
    out: list[int] = []
    for (r, c) in template:
        v = int(raw[r, c])
        if 1 <= v <= 80 and v not in seen:
            seen.add(v)
            out.append(v)
    return out if len(out) >= len(template) * min_unique_frac else None


def _random_ev(N: int) -> float:
    total = comb(80, N)
    ev = 0.0
    for k in range(N + 1):
        p = comb(20, k) * comb(60, N - k) / total
        ev += p * PRIZE_TABLE.get(N, {}).get(k, 0)
    return ev


def _compute_rates_pre(dates: list[str], cutoff: str, df, target_cols, n_days=60):
    use = [d for d in dates if d < cutoff][-n_days:]
    rh, rt = [0]*9, [0]*9
    ch, ct = [0]*20, [0]*20
    for d in use:
        actual = get_actual(df, target_cols, d)
        we = _load_we_cached(d)
        if not actual or we is None:
            continue
        actual_set = set(actual)
        seen = set()
        for qi, q in enumerate(QUANTILES):
            if q not in we:
                continue
            for ci in range(20):
                v = int(we[q][ci])
                if v < 1 or v > 80 or v in seen:
                    continue
                seen.add(v)
                rt[qi] += 1
                ct[ci] += 1
                if v in actual_set:
                    rh[qi] += 1
                    ch[ci] += 1
    row_r = {r: (rh[r]/rt[r] if rt[r] else 0.25) for r in range(9)}
    col_r = {c: (ch[c]/ct[c] if ct[c] else 0.25) for c in range(20)}
    return row_r, col_r


def _bootstrap_ci(per_ticket_prizes: list[float], n_boot: int = 1000,
                  rng: np.random.Generator | None = None) -> tuple[float, float, float]:
    """Returns (mean, p2.5, p97.5) of bootstrap-resampled mean."""
    if not per_ticket_prizes:
        return 0.0, 0.0, 0.0
    if rng is None:
        rng = np.random.default_rng(RNG_SEED)
    arr = np.asarray(per_ticket_prizes)
    means = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(arr), size=len(arr))
        means.append(float(arr[idx].mean()))
    means.sort()
    return float(np.mean(arr)), float(means[int(0.025 * n_boot)]), float(means[int(0.975 * n_boot)])


def run(n_target_days: int, n_values: list[int],
        budgets: list[int], n_bootstrap: int = 1000,
        verbose: bool = False) -> dict[str, Any]:
    df, target_cols = load_data()
    all_dates = resolve_backtest_dates(df, start_date=BACKTEST_START)
    target_dates = all_dates[-n_target_days:]
    rng = np.random.default_rng(RNG_SEED)

    rand_ev = {N: _random_ev(N) for N in n_values}
    print(f"[E48b] target window: {len(target_dates)} days")
    print(f"[E48b] N values: {n_values}, budgets: {budgets}")
    sys.stdout.flush()

    # ---------- Pre-build templates per N for each strategy ----------
    # Strategies: first (E48 original), score (row+col rate), random
    strategies = ["first", "score", "random"]
    templates_by: dict[tuple[str, int], list[tuple[str, list[tuple[int, int]]]]] = defaultdict(list)
    rates_cache: dict[str, tuple[dict, dict]] = {}

    for src in all_dates:
        actual = get_actual(df, target_cols, src)
        if not actual:
            continue
        actual_set = set(actual)
        # row/col rates lookback (only for "score" strategy)
        if src not in rates_cache:
            rates_cache[src] = _compute_rates_pre(all_dates, src, df, target_cols, 60)
        row_r, col_r = rates_cache[src]
        for N in n_values:
            t1 = _extract_template_first(src, actual_set, N)
            if t1: templates_by[("first", N)].append((src, t1))
            t2 = _extract_template_score(src, actual_set, N, row_r, col_r)
            if t2: templates_by[("score", N)].append((src, t2))
            t3 = _extract_template_random(src, actual_set, N, rng)
            if t3: templates_by[("random", N)].append((src, t3))
    for (s, N), tpls in templates_by.items():
        print(f"  strategy={s} N={N}: {len(tpls)} templates")
    sys.stdout.flush()

    # ---------- Per-target-day evaluation ----------
    # For each strategy × N × budget × target → list of (per-group-hits)
    # Memory-efficient: store per-ticket prize for bootstrap
    results: dict[tuple[str, int, int], list[dict]] = defaultdict(list)

    for di, target in enumerate(target_dates):
        target_actual = get_actual(df, target_cols, target)
        if not target_actual:
            continue
        target_set = set(target_actual)
        if _dedup_grid(target) is None:
            continue
        for strategy in strategies:
            for N in n_values:
                pool = [(d, t) for (d, t) in templates_by[(strategy, N)] if d < target]
                pool.sort(key=lambda x: x[0])
                if not pool:
                    continue
                for B in budgets:
                    use = pool[-B:]
                    per_group_hits = []
                    for (src_date, tmpl) in use:
                        nums = _apply_template(target, tmpl)
                        if nums and len(nums) >= N:
                            per_group_hits.append(len(set(nums[:N]) & target_set))
                    if not per_group_hits:
                        continue
                    results[(strategy, N, B)].append({
                        "date": target,
                        "hits": per_group_hits,
                        "max": max(per_group_hits),
                        "n_full": sum(1 for h in per_group_hits if h == N),
                    })
        if verbose and (di + 1) % 10 == 0:
            print(f"  [{di+1}/{len(target_dates)}]", flush=True)

    # ---------- Aggregate: extended EV + bootstrap CI ----------
    ev_rows = []
    boot_rows = []
    tail_rows = []
    for (strategy, N, B), days in results.items():
        all_hits = [h for d in days for h in d["hits"]]
        if not all_hits:
            continue
        per_ticket_prize = [PRIZE_TABLE.get(N, {}).get(h, 0) for h in all_hits]
        mean_ev, lo_ev, hi_ev = _bootstrap_ci(per_ticket_prize, n_bootstrap, rng)
        rev = rand_ev[N]
        # Tail-only (≥ N-2 hits)
        tail_threshold = N - 2  # for selN: count ≥ N-2 as tail
        tail_hits = [h for h in all_hits if h >= tail_threshold]
        tail_prize = [PRIZE_TABLE.get(N, {}).get(h, 0) for h in tail_hits]
        rand_tail_ev = sum(
            (comb(20, k) * comb(60, N - k) / comb(80, N)) * PRIZE_TABLE.get(N, {}).get(k, 0)
            for k in range(tail_threshold, N + 1)
        )
        # Tail bootstrap
        tail_boot = []
        if tail_prize:
            arr = np.asarray(tail_prize)
            for _ in range(min(n_bootstrap, 500)):
                idx = rng.integers(0, len(arr), size=len(arr))
                tail_boot.append(float(arr[idx].mean()))
        ev_rows.append({
            "strategy": strategy,
            "N": N,
            "budget": B,
            "days": len(days),
            "tickets": len(all_hits),
            "mean_ev": round(mean_ev, 4),
            "lift": round(mean_ev / rev, 3) if rev else 0.0,
            "rand_ev": round(rev, 4),
            "ev_ci_lo": round(lo_ev, 4),
            "ev_ci_hi": round(hi_ev, 4),
            "lift_ci_lo": round(lo_ev / rev, 3) if rev else 0.0,
            "lift_ci_hi": round(hi_ev / rev, 3) if rev else 0.0,
            "n_full": sum(d["n_full"] for d in days),
            "n_max_ge_n_minus_1": sum(1 for d in days if d["max"] >= N - 1),
            "n_max_ge_n_minus_2": sum(1 for d in days if d["max"] >= N - 2),
        })
        boot_rows.append({
            "strategy": strategy,
            "N": N,
            "budget": B,
            "tickets": len(all_hits),
            "mean_ev": round(mean_ev, 4),
            "ci_lo": round(lo_ev, 4),
            "ci_hi": round(hi_ev, 4),
            "ci_width_pct": round((hi_ev - lo_ev) / mean_ev * 100, 1) if mean_ev > 0 else 0,
            "stat_significant": "Y" if (lo_ev > rev or hi_ev < rev) else "N",
        })
        if tail_prize:
            tail_rows.append({
                "strategy": strategy,
                "N": N,
                "budget": B,
                "tail_threshold": tail_threshold,
                "n_tail_hits": len(tail_hits),
                "rand_expect_tail_count": round(len(all_hits) * (rand_tail_ev / max(rev, 1e-9)) * 0.5, 2),  # heuristic
                "tail_prize_total": sum(tail_prize),
                "tail_ev_per_ticket": round(np.mean(tail_prize), 2) if tail_prize else 0.0,
                "tail_ev_ci_lo": round(np.percentile(tail_boot, 2.5), 2) if tail_boot else 0.0,
                "tail_ev_ci_hi": round(np.percentile(tail_boot, 97.5), 2) if tail_boot else 0.0,
            })

    pd.DataFrame(ev_rows).sort_values(["strategy", "N", "budget"]).to_csv(
        RESULTS_DIR / "e48b_extended_ev.csv", index=False)
    pd.DataFrame(boot_rows).sort_values(["strategy", "N", "budget"]).to_csv(
        RESULTS_DIR / "e48b_bootstrap_ci.csv", index=False)
    pd.DataFrame(tail_rows).sort_values(["strategy", "N", "budget"]).to_csv(
        RESULTS_DIR / "e48b_tail_ev.csv", index=False)

    # ---------- Position frequency analysis (using "first" strategy N=10) ----------
    pos_freq = np.zeros((9, 20), dtype=int)
    pos_active = len(templates_by[("first", 10)])
    for (_, tmpl) in templates_by[("first", 10)]:
        for (r, c) in tmpl:
            pos_freq[r, c] += 1
    pos_rows = []
    for r in range(9):
        for c in range(20):
            if pos_freq[r, c] == 0:
                continue
            pos_rows.append({
                "row_q": QUANTILES[r],
                "col": c + 1,
                "count": int(pos_freq[r, c]),
                "frac_of_templates": round(pos_freq[r, c] / pos_active, 4) if pos_active else 0,
            })
    pd.DataFrame(pos_rows).sort_values("count", ascending=False).to_csv(
        RESULTS_DIR / "e48b_position_freq.csv", index=False)

    # ---------- Strategy compare summary (N=10, B=25) ----------
    strat_rows = []
    for strategy in strategies:
        for B in budgets:
            row = {"strategy": strategy, "N": 10, "budget": B}
            sub = next((r for r in ev_rows if r["strategy"] == strategy and r["N"] == 10 and r["budget"] == B), None)
            if sub:
                row.update({"lift": sub["lift"], "ci_lo": sub["lift_ci_lo"], "ci_hi": sub["lift_ci_hi"]})
            strat_rows.append(row)
    pd.DataFrame(strat_rows).to_csv(RESULTS_DIR / "e48b_strategy_compare.csv", index=False)

    # ---------- Rolling lift (N=10 first strategy, B=25) ----------
    rolling_rows = []
    for (strategy, N, B), days in results.items():
        if strategy != "first" or N != 10 or B != 25:
            continue
        days_sorted = sorted(days, key=lambda d: d["date"])
        for window in (15, 30, 45):
            for i in range(len(days_sorted) - window + 1):
                wnd = days_sorted[i:i + window]
                wnd_hits = [h for d in wnd for h in d["hits"]]
                wnd_prize = [PRIZE_TABLE.get(N, {}).get(h, 0) for h in wnd_hits]
                if not wnd_prize:
                    continue
                ev = float(np.mean(wnd_prize))
                rolling_rows.append({
                    "window_days": window,
                    "end_date": wnd[-1]["date"],
                    "n_tickets": len(wnd_hits),
                    "ev": round(ev, 3),
                    "lift": round(ev / rand_ev[N], 3),
                })
    pd.DataFrame(rolling_rows).to_csv(RESULTS_DIR / "e48b_rolling_lift.csv", index=False)

    # ---------- Day-of-week analysis ----------
    dow_rows = []
    for (strategy, N, B), days in results.items():
        if strategy != "first" or B != 25:
            continue
        per_dow_hits: dict[int, list[int]] = defaultdict(list)
        for d in days:
            dow = datetime.strptime(d["date"], "%Y-%m-%d").weekday()
            per_dow_hits[dow].extend(d["hits"])
        for dow, hits in sorted(per_dow_hits.items()):
            if not hits:
                continue
            prize = [PRIZE_TABLE.get(N, {}).get(h, 0) for h in hits]
            dow_rows.append({
                "N": N,
                "dow": dow,
                "dow_name": ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"][dow],
                "n_tickets": len(hits),
                "mean_hits": round(float(np.mean(hits)), 3),
                "ev": round(float(np.mean(prize)), 3),
                "lift": round(float(np.mean(prize)) / rand_ev[N], 3),
            })
    pd.DataFrame(dow_rows).to_csv(RESULTS_DIR / "e48b_dow_analysis.csv", index=False)

    summary = {
        "backtest_start": BACKTEST_START,
        "n_target_days": len(target_dates),
        "n_values": list(n_values),
        "budgets": list(budgets),
        "n_bootstrap": n_bootstrap,
        "rand_ev": rand_ev,
        "templates_per_strategy_N": {f"{s}_{N}": len(templates_by[(s, N)])
                                      for s in strategies for N in n_values},
        "ev_rows_count": len(ev_rows),
    }
    (RESULTS_DIR / "e48b_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-target-days", type=int, default=150)
    parser.add_argument("--n-values", nargs="+", type=int, default=[10, 9, 8])
    parser.add_argument("--budgets", nargs="+", type=int, default=[25, 50, 75, 100, 150])
    parser.add_argument("--n-bootstrap", type=int, default=1000)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    summary = run(n_target_days=args.n_target_days, n_values=args.n_values,
                  budgets=args.budgets, n_bootstrap=args.n_bootstrap,
                  verbose=args.verbose)
    print("\n===== E48b SUMMARY =====")
    print(f"Target days: {summary['n_target_days']}")
    print(f"Templates: {summary['templates_per_strategy_N']}")
    print(f"\nWrote: {RESULTS_DIR}/")
    for f in sorted(RESULTS_DIR.glob("*.csv")):
        print(f"  {f.name}")


if __name__ == "__main__":
    main()
