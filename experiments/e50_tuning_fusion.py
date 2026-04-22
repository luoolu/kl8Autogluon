#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E50: 阈值调优 + 信号融合 + DOW 深度 (continuation of E49)
============================================================

3 个研究方向:

A. **阈值调优**: calibrated_combo 用 CM_q{0.5,0.6,0.7,0.8} × ge{6,7,8,9,10} 做矩阵扫描
   找最优 quantile × threshold 组合 (E49 用默认 q0.6_ge8)

B. **信号融合**: 测试组合策略:
   - F1: calibrated_combo (q0.6_ge8) 基线
   - F2: calibrated_combo + dow filter (只用同 dow 模板)
   - F3: 多分位融合 — CM_q0.5_ge7 ∪ CM_q0.6_ge8 ∪ CM_q0.7_ge8
   - F4: + WC_q0.6_ge7 (加权共识替代)
   - F5: + OVERDUE_ge8 (overdue 信号增强)
   - F6: 多策略 ensemble — first / calibrated_combo / dow 投票

C. **DOW 深度**: 226 历史日 ≈ 32 模板/dow
   - 7 dow × bootstrap CI
   - 哪个 dow 是真信号哪个是噪声?

输出:
- experiments/e50_results/e50_threshold_sweep.csv
- experiments/e50_results/e50_fusion.csv
- experiments/e50_results/e50_dow_extended.csv
- experiments/e50_results/e50_FINAL.md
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
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from Tools.accuracy_first_engine import load_data, get_actual
from Tools.we_grid_picker import _load_we_matrix, QUANTILES
from kl8Forecasting.backtest_window import resolve_backtest_dates

RESULTS_DIR = PROJECT_ROOT / "experiments" / "e50_results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
BACKTEST_START = "2025-08-16"
RNG_SEED = 2026

PRIZE_TABLE = {
    10: {10: 5_000_000, 9: 8_000, 8: 800, 7: 80, 6: 20, 5: 5, 0: 2},
    9: {9: 300_000, 8: 3_000, 7: 200, 6: 20, 5: 5, 4: 3},
}
TICKET_COST = 2.0


@lru_cache(maxsize=4096)
def _load_we_cached(date_str: str):
    return _load_we_matrix(date_str)


@lru_cache(maxsize=512)
def _load_predictions_cached(date_str: str):
    pf = PROJECT_ROOT / "Forecasted" / "kl8" / date_str / "predictions.csv"
    if not pf.exists():
        return None
    try:
        return pd.read_csv(pf)
    except Exception:
        return None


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


def _extract_cm_signal(date_str: str, q: str, ge_threshold: int) -> set[int]:
    """Extract CM_q×_ge× signal: numbers with ≥ge_threshold cross-model count at quantile q."""
    preds = _load_predictions_cached(date_str)
    if preds is None:
        return set()
    sub = preds[preds['quantile'] == q]
    cnt = Counter()
    for _, row in sub.iterrows():
        for c in [f'number_{i+1}' for i in range(20)]:
            if c in row.index:
                v = int(round(row[c]))
                if 1 <= v <= 80:
                    cnt[v] += 1
    return {n for n, c in cnt.items() if c >= ge_threshold}


def _extract_overdue_ge8(date_str: str, df, target_cols, lookback: int = 30) -> set[int]:
    """OVERDUE_ge8: numbers not drawn in last `lookback` days (≥ 8 days overdue cap, but here threshold = lookback)."""
    from kl8Forecasting.backtest_window import resolve_backtest_dates as _rbd
    all_dates = _rbd(df, start_date=BACKTEST_START)
    past = [d for d in all_dates if d < date_str][-lookback:]
    seen: set[int] = set()
    for d in past:
        a = get_actual(df, target_cols, d)
        if a:
            seen |= set(a)
    return set(range(1, 81)) - seen


def _build_template(src_date: str, actual: set[int], N: int) -> list[tuple[int, int]] | None:
    res = _dedup_grid(src_date)
    if res is None:
        return None
    _, m = res
    positions = sorted([m[n] for n in actual if n in m])[:N]
    return positions if len(positions) >= N else None


def _calibrated_combo_groups(target_date: str, budget: int, N: int,
                             cm_signal_nums: set[int],
                             df, target_cols, all_dates: list[str],
                             dow_filter: bool = False) -> list[list[int]]:
    target_res = _dedup_grid(target_date)
    if target_res is None:
        return []
    target_raw, _ = target_res
    target_dow = datetime.strptime(target_date, "%Y-%m-%d").weekday()
    past = [d for d in all_dates if d < target_date]
    if dow_filter:
        past = [d for d in past if datetime.strptime(d, "%Y-%m-%d").weekday() == target_dow]
    groups: list[list[int]] = []
    for src in reversed(past):
        if len(groups) >= budget:
            break
        actual = get_actual(df, target_cols, src)
        if not actual:
            continue
        tmpl = _build_template(src, set(actual), N)
        if tmpl is None:
            continue
        seen: set[int] = set()
        nums: list[int] = []
        for (r, c) in tmpl:
            v = int(target_raw[r, c])
            if 1 <= v <= 80 and v not in seen:
                seen.add(v)
                nums.append(v)
        if len(nums) < N:
            continue
        # Combine: prioritize cm_signal_nums up to N
        cm_in = sorted(cm_signal_nums)[:N]
        remaining = N - len(cm_in)
        fill = [n for n in nums if n not in cm_in][:remaining]
        final = sorted(set(cm_in + fill))[:N]
        if len(final) >= N:
            groups.append(final)
    return groups


def _random_ev(N: int) -> float:
    total = comb(80, N)
    return sum(comb(20, k) * comb(60, N - k) / total *
               PRIZE_TABLE.get(N, {}).get(k, 0) for k in range(N + 1))


def _bootstrap_mean_ci(arr: list[float], n_boot: int = 1000,
                       rng: np.random.Generator | None = None) -> tuple[float, float, float]:
    if not arr:
        return 0.0, 0.0, 0.0
    if rng is None:
        rng = np.random.default_rng(RNG_SEED)
    a = np.asarray(arr)
    means = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(a), size=len(a))
        means.append(float(a[idx].mean()))
    means.sort()
    return float(a.mean()), float(means[int(0.025 * n_boot)]), float(means[int(0.975 * n_boot)])


def _eval_groups_to_row(groups_per_day: dict[str, list[list[int]]],
                        actuals: dict[str, set[int]], N: int,
                        rng: np.random.Generator, n_boot: int = 1000,
                        label: dict[str, Any] | None = None) -> dict[str, Any]:
    """Aggregate groups across days, compute lift + tail metrics."""
    all_hits = []
    for date, groups in groups_per_day.items():
        actual = actuals.get(date)
        if not actual or not groups:
            continue
        for g in groups:
            all_hits.append(len(set(g) & actual))
    if not all_hits:
        return {}
    rev = _random_ev(N)
    prizes = [PRIZE_TABLE.get(N, {}).get(h, 0) for h in all_hits]
    mean, lo, hi = _bootstrap_mean_ci(prizes, n_boot, rng)
    tail_thresh = N - 2
    n_tail = sum(1 for h in all_hits if h >= tail_thresh)
    n_full = sum(1 for h in all_hits if h == N)
    rand_tail_p = sum(comb(20, k) * comb(60, N - k) / comb(80, N)
                      for k in range(tail_thresh, N + 1))
    rand_tail_exp = len(all_hits) * rand_tail_p
    row = dict(label or {})
    row.update({
        "tickets": len(all_hits),
        "ev": round(mean, 4),
        "lift": round(mean / rev, 3),
        "ci_lo": round(lo, 4),
        "ci_hi": round(hi, 4),
        "lift_lo": round(lo / rev, 3),
        "lift_hi": round(hi / rev, 3),
        "sig_05": "Y" if (lo > rev or hi < rev) else "N",
        "mean_hits": round(float(np.mean(all_hits)), 3),
        "max_hits": int(max(all_hits)),
        "n_full": n_full,
        "n_tail": n_tail,
        "rand_tail_exp": round(rand_tail_exp, 2),
        "tail_lift": round(n_tail / max(rand_tail_exp, 0.01), 2),
    })
    return row


def run(n_target_days: int = 150, budget: int = 25, n_bootstrap: int = 1000,
        verbose: bool = False) -> dict[str, Any]:
    df, target_cols = load_data()
    all_dates = resolve_backtest_dates(df, start_date=BACKTEST_START)
    target_dates = all_dates[-n_target_days:]
    rng = np.random.default_rng(RNG_SEED)
    actuals = {d: set(get_actual(df, target_cols, d) or []) for d in target_dates}

    print(f"[E50] target {len(target_dates)}d, budget={budget}")
    sys.stdout.flush()

    # ---------- A. Threshold sweep ----------
    quantiles = ["0.5", "0.6", "0.7", "0.8"]
    thresholds = [6, 7, 8, 9, 10]
    threshold_rows = []
    for q in quantiles:
        for thr in thresholds:
            groups_per_day = {}
            for date in target_dates:
                cm = _extract_cm_signal(date, q, thr)
                groups = _calibrated_combo_groups(date, budget, 10, cm, df, target_cols,
                                                   all_dates, dow_filter=False)
                if groups:
                    groups_per_day[date] = groups
            row = _eval_groups_to_row(groups_per_day, actuals, 10, rng, n_bootstrap,
                                       label={"q": q, "ge_threshold": thr})
            if row:
                threshold_rows.append(row)
        if verbose:
            print(f"  threshold sweep q={q} done", flush=True)

    pd.DataFrame(threshold_rows).sort_values(["q", "ge_threshold"]).to_csv(
        RESULTS_DIR / "e50_threshold_sweep.csv", index=False)

    # ---------- B. Signal fusion ----------
    fusion_rows = []

    # F1: baseline (q0.6_ge8, no dow)
    print("[E50] F1 baseline...", flush=True)
    f1_groups = {}
    for date in target_dates:
        cm = _extract_cm_signal(date, "0.6", 8)
        g = _calibrated_combo_groups(date, budget, 10, cm, df, target_cols, all_dates, dow_filter=False)
        if g: f1_groups[date] = g
    fusion_rows.append(_eval_groups_to_row(f1_groups, actuals, 10, rng, n_bootstrap,
                                            label={"variant": "F1_baseline_q0.6_ge8"}))

    # F2: + dow filter
    print("[E50] F2 dow filter...", flush=True)
    f2_groups = {}
    for date in target_dates:
        cm = _extract_cm_signal(date, "0.6", 8)
        g = _calibrated_combo_groups(date, budget, 10, cm, df, target_cols, all_dates, dow_filter=True)
        if g: f2_groups[date] = g
    fusion_rows.append(_eval_groups_to_row(f2_groups, actuals, 10, rng, n_bootstrap,
                                            label={"variant": "F2_dow_filter"}))

    # F3: multi-quantile fusion
    print("[E50] F3 multi-q...", flush=True)
    f3_groups = {}
    for date in target_dates:
        cm = (_extract_cm_signal(date, "0.5", 7) |
              _extract_cm_signal(date, "0.6", 8) |
              _extract_cm_signal(date, "0.7", 8))
        g = _calibrated_combo_groups(date, budget, 10, cm, df, target_cols, all_dates, dow_filter=False)
        if g: f3_groups[date] = g
    fusion_rows.append(_eval_groups_to_row(f3_groups, actuals, 10, rng, n_bootstrap,
                                            label={"variant": "F3_multi_q"}))

    # F4: + WC_q0.6 (proxy via q0.6_ge7 weighted, here just lower threshold)
    print("[E50] F4 wc_proxy (ge7)...", flush=True)
    f4_groups = {}
    for date in target_dates:
        cm = _extract_cm_signal(date, "0.6", 7) | _extract_cm_signal(date, "0.6", 8)
        g = _calibrated_combo_groups(date, budget, 10, cm, df, target_cols, all_dates, dow_filter=False)
        if g: f4_groups[date] = g
    fusion_rows.append(_eval_groups_to_row(f4_groups, actuals, 10, rng, n_bootstrap,
                                            label={"variant": "F4_wc_ge7+ge8"}))

    # F5: + OVERDUE
    print("[E50] F5 + overdue...", flush=True)
    f5_groups = {}
    for date in target_dates:
        cm = _extract_cm_signal(date, "0.6", 8) | _extract_overdue_ge8(date, df, target_cols, 10)
        g = _calibrated_combo_groups(date, budget, 10, cm, df, target_cols, all_dates, dow_filter=False)
        if g: f5_groups[date] = g
    fusion_rows.append(_eval_groups_to_row(f5_groups, actuals, 10, rng, n_bootstrap,
                                            label={"variant": "F5_q0.6_ge8+overdue30"}))

    # F6: ensemble of first/calibrated/dow → take from each, dedup
    print("[E50] F6 ensemble...", flush=True)
    f6_groups = {}
    for date in target_dates:
        # first
        cm0 = set()
        first_g = _calibrated_combo_groups(date, budget // 3, 10, cm0, df, target_cols, all_dates, dow_filter=False)
        # calibrated
        cm = _extract_cm_signal(date, "0.6", 8)
        cal_g = _calibrated_combo_groups(date, budget // 3, 10, cm, df, target_cols, all_dates, dow_filter=False)
        # dow
        dow_g = _calibrated_combo_groups(date, budget // 3, 10, cm, df, target_cols, all_dates, dow_filter=True)
        all_g = first_g + cal_g + dow_g
        # dedup
        seen = set()
        unique = []
        for g in all_g:
            k = tuple(sorted(g))
            if k not in seen:
                seen.add(k)
                unique.append(g)
        if unique:
            f6_groups[date] = unique
    fusion_rows.append(_eval_groups_to_row(f6_groups, actuals, 10, rng, n_bootstrap,
                                            label={"variant": "F6_3way_ensemble"}))

    pd.DataFrame(fusion_rows).to_csv(RESULTS_DIR / "e50_fusion.csv", index=False)

    # ---------- C. DOW extended ----------
    print("[E50] DOW extended...", flush=True)
    dow_rows = []
    for dow in range(7):
        # Same-dow templates only, with q0.6_ge8 calibration
        g_per_day = {}
        for date in target_dates:
            if datetime.strptime(date, "%Y-%m-%d").weekday() != dow:
                continue
            cm = _extract_cm_signal(date, "0.6", 8)
            g = _calibrated_combo_groups(date, budget, 10, cm, df, target_cols,
                                          all_dates, dow_filter=True)
            if g:
                g_per_day[date] = g
        row = _eval_groups_to_row(g_per_day, actuals, 10, rng, n_bootstrap,
                                   label={"dow": dow,
                                          "dow_name": ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"][dow]})
        if row:
            dow_rows.append(row)

    pd.DataFrame(dow_rows).to_csv(RESULTS_DIR / "e50_dow_extended.csv", index=False)

    summary = {
        "backtest_start": BACKTEST_START,
        "n_target_days": len(target_dates),
        "budget": budget,
        "n_threshold_combos": len(threshold_rows),
        "n_fusion_variants": len(fusion_rows),
        "n_dow": len(dow_rows),
        "best_threshold_lift": max((r["lift"] for r in threshold_rows), default=0),
        "best_fusion_lift": max((r["lift"] for r in fusion_rows), default=0),
    }
    (RESULTS_DIR / "e50_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                                     encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-target-days", type=int, default=150)
    parser.add_argument("--budget", type=int, default=25)
    parser.add_argument("--n-bootstrap", type=int, default=1000)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    summary = run(n_target_days=args.n_target_days, budget=args.budget,
                  n_bootstrap=args.n_bootstrap, verbose=args.verbose)

    print("\n===== E50 SUMMARY =====")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    for f in sorted(RESULTS_DIR.glob("*.csv")):
        print(f"  {f.name}")


if __name__ == "__main__":
    main()
