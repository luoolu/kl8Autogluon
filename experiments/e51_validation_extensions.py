#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E51: 完成 E50 的 4 项遗留研究 + 重新验证 diversified picker
================================================================

A. **重新验证 (CRITICAL)**: 修复 over-correlation 后, calibrated_combo q0.8_ge7 是否还
   保持 lift 1.18× / tail lift 9.41×? 用新 picker 逻辑 (diversified) 重跑 150 天.

B. **N=9 阈值扫描**: 平行 E50 对 N=10 的扫描, 找 N=9 的最优 (q × ge_threshold).

C. **q0.5_ge8 + q0.8_ge7 ensemble**: 测试 2 种融合方式
   - C1: CM 信号 union (每组用 q0.5_ge8 ∪ q0.8_ge7 的并集)
   - C2: 25 组拆分 (12 组 q0.5_ge8 + 13 组 q0.8_ge7)

D. **月度阈值漂移**: 150 天分 3 段 (每段 50 天), 找每段最优 (q, ge), 看是否漂移.

输出:
- experiments/e51_results/e51_validation.csv (A)
- experiments/e51_results/e51_n9_threshold.csv (B)
- experiments/e51_results/e51_ensemble.csv (C)
- experiments/e51_results/e51_drift.csv (D)
- experiments/e51_results/e51_FINAL.md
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

RESULTS_DIR = PROJECT_ROOT / "experiments" / "e51_results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
BACKTEST_START = "2025-08-16"
RNG_SEED = 2026

PRIZE_TABLE = {
    10: {10: 5_000_000, 9: 8_000, 8: 800, 7: 80, 6: 20, 5: 5, 0: 2},
    9: {9: 300_000, 8: 3_000, 7: 200, 6: 20, 5: 5, 4: 3},
}
TICKET_COST = 2.0


@lru_cache(maxsize=4096)
def _load_we_cached(date_str):
    return _load_we_matrix(date_str)


@lru_cache(maxsize=512)
def _load_predictions_cached(date_str):
    pf = PROJECT_ROOT / "Forecasted" / "kl8" / date_str / "predictions.csv"
    if not pf.exists():
        return None
    try:
        return pd.read_csv(pf)
    except Exception:
        return None


def _dedup_grid(date_str):
    we = _load_we_cached(date_str)
    if we is None:
        return None
    raw = np.zeros((9, 20), dtype=int)
    for qi, q in enumerate(QUANTILES):
        if q in we:
            for ci in range(20):
                raw[qi, ci] = we[q][ci]
    num_to_cell = {}
    for r in range(9):
        for c in range(20):
            v = int(raw[r, c])
            if 1 <= v <= 80 and v not in num_to_cell:
                num_to_cell[v] = (r, c)
    return raw, num_to_cell


def _extract_cm(date_str, q, threshold):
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
    return {n for n, c in cnt.items() if c >= threshold}


def _build_template(src_date, actual, N):
    res = _dedup_grid(src_date)
    if res is None:
        return None
    _, m = res
    pos = sorted([m[n] for n in actual if n in m])[:N]
    return pos if len(pos) >= N else None


def _calibrated_combo_diversified(target_date, budget, N, cm_nums, df, target_cols, all_dates):
    """NEW (post-fix) diversified picker matching production we_grid_picker.pick_calibrated_combo."""
    res = _dedup_grid(target_date)
    if res is None:
        return []
    target_raw, _ = res
    cm_list = sorted(cm_nums)
    cm_size = len(cm_list)

    if cm_size == 0:
        cm_per_group = 0
    elif cm_size >= N:
        cm_per_group = N
    else:
        cm_per_group = max(1, min(cm_size, max(N // 3, 1)))
    cm_inject_freq = 2 if cm_size <= 2 else 1

    past = [d for d in all_dates if d < target_date]
    groups = []
    g_idx = 0
    for src in reversed(past):
        if len(groups) >= budget:
            break
        actual = get_actual(df, target_cols, src)
        if not actual:
            continue
        tmpl = _build_template(src, set(actual), N)
        if tmpl is None:
            continue
        seen = set()
        nums = []
        for (r, c) in tmpl:
            v = int(target_raw[r, c])
            if 1 <= v <= 80 and v not in seen:
                seen.add(v)
                nums.append(v)
        if len(nums) < N:
            continue

        inject_cm = (g_idx % cm_inject_freq == 0) and cm_per_group > 0
        if inject_cm and cm_size > 0:
            if cm_size <= cm_per_group:
                cm_picked = list(cm_list)
            else:
                start = (g_idx * cm_per_group) % cm_size
                idx = [(start + i) % cm_size for i in range(cm_per_group)]
                cm_picked = sorted({cm_list[i] for i in idx})
            fill = [n for n in nums if n not in cm_picked][:N - len(cm_picked)]
            final = sorted(set(cm_picked + fill))
        else:
            final = sorted(set(nums[:N]))
        if len(final) >= N:
            groups.append(final[:N])
            g_idx += 1
    return groups


def _random_ev(N):
    total = comb(80, N)
    return sum(comb(20, k) * comb(60, N - k) / total *
               PRIZE_TABLE.get(N, {}).get(k, 0) for k in range(N + 1))


def _bootstrap_ci(arr, n_boot=1000, rng=None):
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


def _eval(groups_per_day, actuals, N, rng, n_boot=1000, label=None):
    all_hits = []
    for date, gs in groups_per_day.items():
        a = actuals.get(date)
        if not a or not gs:
            continue
        for g in gs:
            all_hits.append(len(set(g) & a))
    if not all_hits:
        return {}
    rev = _random_ev(N)
    prizes = [PRIZE_TABLE.get(N, {}).get(h, 0) for h in all_hits]
    mean, lo, hi = _bootstrap_ci(prizes, n_boot, rng)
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
        "sig": "Y" if (lo > rev or hi < rev) else "N",
        "mean_hits": round(float(np.mean(all_hits)), 3),
        "max_hits": int(max(all_hits)),
        "n_full": n_full,
        "n_tail": n_tail,
        "rand_tail_exp": round(rand_tail_exp, 2),
        "tail_lift": round(n_tail / max(rand_tail_exp, 0.01), 2),
    })
    return row


def run(n_target_days=150, budget=25, n_bootstrap=1000, verbose=False):
    df, target_cols = load_data()
    all_dates = resolve_backtest_dates(df, start_date=BACKTEST_START)
    target_dates = all_dates[-n_target_days:]
    rng = np.random.default_rng(RNG_SEED)
    actuals = {d: set(get_actual(df, target_cols, d) or []) for d in target_dates}
    print(f"[E51] target={len(target_dates)}d, budget={budget}")
    sys.stdout.flush()

    # ---------- A. Re-validate diversified calibrated_combo ----------
    print("[A] Re-validate diversified picker...", flush=True)
    valid_rows = []
    for q, thr in [("0.6", 8), ("0.7", 8), ("0.8", 7), ("0.5", 8)]:
        gpd = {}
        for date in target_dates:
            cm = _extract_cm(date, q, thr)
            g = _calibrated_combo_diversified(date, budget, 10, cm, df, target_cols, all_dates)
            if g:
                gpd[date] = g
        row = _eval(gpd, actuals, 10, rng, n_bootstrap,
                    label={"variant": f"DIV_q{q}_ge{thr}"})
        valid_rows.append(row)
    pd.DataFrame(valid_rows).sort_values("lift", ascending=False).to_csv(
        RESULTS_DIR / "e51_validation.csv", index=False)
    print(f"  written e51_validation.csv ({len(valid_rows)} rows)")

    # ---------- B. N=9 threshold sweep ----------
    print("[B] N=9 threshold sweep (15 configs)...", flush=True)
    n9_rows = []
    for q in ["0.5", "0.6", "0.7", "0.8"]:
        for thr in [6, 7, 8, 9]:
            gpd = {}
            for date in target_dates:
                cm = _extract_cm(date, q, thr)
                g = _calibrated_combo_diversified(date, budget, 9, cm, df, target_cols, all_dates)
                if g:
                    gpd[date] = g
            row = _eval(gpd, actuals, 9, rng, n_bootstrap,
                        label={"q": q, "ge_threshold": thr})
            if row:
                n9_rows.append(row)
        if verbose:
            print(f"  q={q} done", flush=True)
    pd.DataFrame(n9_rows).sort_values("lift", ascending=False).to_csv(
        RESULTS_DIR / "e51_n9_threshold.csv", index=False)
    print(f"  written e51_n9_threshold.csv ({len(n9_rows)} rows)")

    # ---------- C. q0.5+q0.8 ensemble ----------
    print("[C] q0.5+q0.8 ensemble...", flush=True)
    ens_rows = []
    # C1: CM union
    gpd_c1 = {}
    for date in target_dates:
        cm = _extract_cm(date, "0.5", 8) | _extract_cm(date, "0.8", 7)
        g = _calibrated_combo_diversified(date, budget, 10, cm, df, target_cols, all_dates)
        if g:
            gpd_c1[date] = g
    ens_rows.append(_eval(gpd_c1, actuals, 10, rng, n_bootstrap,
                          label={"variant": "C1_CM_union_q0.5_ge8+q0.8_ge7"}))
    # C2: split groups (half budget each, then concatenate)
    gpd_c2 = {}
    for date in target_dates:
        cm_a = _extract_cm(date, "0.5", 8)
        cm_b = _extract_cm(date, "0.8", 7)
        g_a = _calibrated_combo_diversified(date, budget // 2, 10, cm_a, df, target_cols, all_dates)
        g_b = _calibrated_combo_diversified(date, budget - budget // 2, 10, cm_b, df, target_cols, all_dates)
        merged = g_a + g_b
        if merged:
            gpd_c2[date] = merged
    ens_rows.append(_eval(gpd_c2, actuals, 10, rng, n_bootstrap,
                          label={"variant": "C2_split_q0.5+q0.8_each_half"}))
    # Reference: pure q0.8_ge7 and pure q0.5_ge8
    for tag, q, thr in [("REF_q0.8_ge7", "0.8", 7), ("REF_q0.5_ge8", "0.5", 8)]:
        gpd = {}
        for date in target_dates:
            cm = _extract_cm(date, q, thr)
            g = _calibrated_combo_diversified(date, budget, 10, cm, df, target_cols, all_dates)
            if g:
                gpd[date] = g
        ens_rows.append(_eval(gpd, actuals, 10, rng, n_bootstrap, label={"variant": tag}))
    pd.DataFrame(ens_rows).to_csv(RESULTS_DIR / "e51_ensemble.csv", index=False)
    print(f"  written e51_ensemble.csv ({len(ens_rows)} rows)")

    # ---------- D. Monthly drift ----------
    print("[D] Monthly drift...", flush=True)
    drift_rows = []
    chunk_size = len(target_dates) // 3
    for chunk_idx in range(3):
        chunk_dates = target_dates[chunk_idx * chunk_size:(chunk_idx + 1) * chunk_size]
        chunk_actuals = {d: actuals[d] for d in chunk_dates}
        chunk_label = f"chunk_{chunk_idx + 1}_{chunk_dates[0]}_to_{chunk_dates[-1]}"
        for q in ["0.5", "0.6", "0.7", "0.8"]:
            for thr in [7, 8, 9]:
                gpd = {}
                for date in chunk_dates:
                    cm = _extract_cm(date, q, thr)
                    g = _calibrated_combo_diversified(date, budget, 10, cm, df, target_cols, all_dates)
                    if g:
                        gpd[date] = g
                row = _eval(gpd, chunk_actuals, 10, rng, 500,  # smaller boot for speed
                            label={"chunk": chunk_label, "q": q, "ge_threshold": thr})
                if row:
                    drift_rows.append(row)
        if verbose:
            print(f"  chunk {chunk_idx + 1} done", flush=True)
    pd.DataFrame(drift_rows).to_csv(RESULTS_DIR / "e51_drift.csv", index=False)
    print(f"  written e51_drift.csv ({len(drift_rows)} rows)")

    summary = {
        "backtest_start": BACKTEST_START,
        "n_target_days": len(target_dates),
        "budget": budget,
        "n_bootstrap": n_bootstrap,
        "validation_count": len(valid_rows),
        "n9_count": len(n9_rows),
        "ensemble_count": len(ens_rows),
        "drift_count": len(drift_rows),
    }
    (RESULTS_DIR / "e51_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                                    encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-target-days", type=int, default=150)
    parser.add_argument("--budget", type=int, default=25)
    parser.add_argument("--n-bootstrap", type=int, default=1000)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    summary = run(n_target_days=args.n_target_days, budget=args.budget,
                  n_bootstrap=args.n_bootstrap, verbose=args.verbose)
    print("\n===== E51 SUMMARY =====")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    for f in sorted(RESULTS_DIR.glob("*.csv")):
        print(f"  {f.name}")


if __name__ == "__main__":
    main()
