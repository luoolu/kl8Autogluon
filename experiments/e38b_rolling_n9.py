#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""E38b: 30 天 N=9 滚动回测 — 镜像 E38 的 N=10 分析."""
from __future__ import annotations

import json
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from Tools.accuracy_first_engine import load_data, get_actual
from Tools.we_group_generator import (
    compute_hit_rates, build_scored_pool, _compute_per_number_rates,
)
from kl8Forecasting.backtest_window import resolve_backtest_dates
from experiments.e35_filter_audit_and_setcover import (
    build_candidate_pool, _compute_hot_exclusions,
)
from experiments.e36_elite_filter_audit import (
    audit, select_tier_filters, ALL_FILTERS, eliteness_score,
)
from experiments.e37_cell_group_generator import (
    compute_cell_rates, generate_cell_groups,
)
from experiments.e38_rolling_comparison import run_e36_for_date, score_groups

RESULTS = PROJECT_ROOT / "experiments" / "e38_results"
BACKTEST_START = "2025-08-16"
N = 9
N_FULL = 75
N_ELITE = 17  # E36 P90 for 8/9 near-hit
N_CELLS = 50


def main():
    print(f"[E38b] N={N} 30-day rolling (E36 full/elite + E37 cells)")
    df, tc = load_data()
    row_rates, col_rates = compute_hit_rates(df, tc, n_days=60)
    num_rates = _compute_per_number_rates(df, tc, n_days=60, freshness_days=1)
    cell_rates = compute_cell_rates(200, 1)

    audit_df = audit(N)
    A = select_tier_filters(audit_df, ALL_FILTERS, "A", N, 0.95)
    AB = select_tier_filters(audit_df, ALL_FILTERS, "B", N, 0.92)
    ABC = select_tier_filters(audit_df, ALL_FILTERS, "C", N, 0.85)

    actuals_all = []
    dates_all = resolve_backtest_dates(df, start_date=BACKTEST_START)[-200:]
    for d in dates_all:
        a = get_actual(df, tc, d)
        if a: actuals_all.append(sorted(a))
    rng = random.Random(2026)
    ws_sample = []
    for a in actuals_all:
        for _ in range(5):
            ws_sample.append(rng.sample(a, N))

    eval_dates = []
    for d in resolve_backtest_dates(df, start_date=BACKTEST_START)[-32:]:
        if get_actual(df, tc, d):
            eval_dates.append(d)
    eval_dates = eval_dates[-30:]
    print(f"[E38b] Eval {len(eval_dates)} days")

    records = []
    for i, d in enumerate(eval_dates):
        actual = get_actual(df, tc, d)
        if not actual: continue
        try:
            e36_full, e36_elite, pool = run_e36_for_date(
                d, N, row_rates, col_rates, num_rates, A, AB, ABC, ws_sample, N_FULL
            )
        except Exception:
            e36_full, e36_elite = None, None
        # Custom elite_k for N=9
        if e36_full:
            e36_elite = e36_full[:N_ELITE]
        try:
            _, e37 = generate_cell_groups(d, N, N_CELLS, rates=cell_rates)
        except Exception:
            e37 = None

        s_f = score_groups(e36_full, actual, N) if e36_full else None
        s_e = score_groups(e36_elite, actual, N) if e36_elite else None
        s_c = score_groups(e37, actual, N) if e37 else None
        rec = {"date": d}
        if s_f: rec["e36_full"] = {k: v for k, v in s_f.items() if k != "hits"}
        if s_e: rec["e36_elite"] = {k: v for k, v in s_e.items() if k != "hits"}
        if s_c: rec["e37"] = {k: v for k, v in s_c.items() if k != "hits"}
        records.append(rec)
        print(f"  [{i+1}/{len(eval_dates)}] {d}: E36-full max={s_f['max'] if s_f else '-'}/mean={s_f['mean'] if s_f else '-'}, "
              f"E36-elite17 max={s_e['max'] if s_e else '-'}, E37 max={s_c['max'] if s_c else '-'}/mean={s_c['mean'] if s_c else '-'}")

    def agg(key):
        vs = [r.get(key) for r in records if r.get(key)]
        if not vs: return None
        return {
            "n_days": len(vs),
            "mean_of_mean_hits": round(np.mean([v["mean"] for v in vs]), 3),
            "mean_of_max_hits": round(np.mean([v["max"] for v in vs]), 2),
            "median_max": int(np.median([v["max"] for v in vs])),
            "days_max_ge_7": sum(1 for v in vs if v["max"] >= 7),
            "days_max_ge_8": sum(1 for v in vs if v["max"] >= 8),
            "days_max_ge_9": sum(1 for v in vs if v["max"] >= 9),
            "days_full_hit": sum(1 for v in vs if v["full_hit"] > 0),
            "days_near_hit": sum(1 for v in vs if v["near_hit"] > 0),
        }

    out = RESULTS / "rolling30_n9.json"
    out.write_text(json.dumps({
        "e36_full": agg("e36_full"),
        "e36_elite": agg("e36_elite"),
        "e37": agg("e37"),
        "records": records,
    }, indent=2, ensure_ascii=False))
    print(f"\nSaved {out}")

    print(f"\n{'='*78}\n  30 DAY ROLLING (N=9)\n{'='*78}")
    print(f"{'Method':<18} {'mean':>8} {'avg_max':>8} {'med_max':>8} {'≥7':>4} {'≥8':>4} {'≥9':>4} {'full':>5} {'near':>5}")
    for label, key in [(f"E36 full (75)", "e36_full"), (f"E36 elite (17)", "e36_elite"), (f"E37 cells (50)", "e37")]:
        a = {
            "e36_full": agg("e36_full"), "e36_elite": agg("e36_elite"), "e37": agg("e37")
        }[key]
        if not a: continue
        print(f"{label:<18} {a['mean_of_mean_hits']:>8.3f} {a['mean_of_max_hits']:>8.2f} "
              f"{a['median_max']:>8} {a['days_max_ge_7']:>4} {a['days_max_ge_8']:>4} {a['days_max_ge_9']:>4} "
              f"{a['days_full_hit']:>5} {a['days_near_hit']:>5}")
    print(f"\nRandom (9/80): mean = 9*20/80 = 2.25")


if __name__ == "__main__":
    main()
