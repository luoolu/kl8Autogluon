#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E23: WE Table Dedup + D-1 Freshness Comprehensive Backtest
============================================================

全面回测各种dedup和freshness策略:
  Phase 1: 单分位行 (raw / dedup / dedup+D1)
  Phase 2: 2-分位组合 (dedup / dedup+D1)
  Phase 3: 3-分位组合 (dedup / dedup+D1)
  Phase 4: 单列 (raw / dedup / dedup+D1)
  Phase 5: 列对 / 3-列组合
  Phase 6: 分位×列交集
  Phase 7: 全网格 (180 cells, dedup, dedup+D1)
  Phase 8: 信息论极限分析
"""

from __future__ import annotations
import json, sys
from pathlib import Path
from itertools import combinations
from collections import defaultdict
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from experiments.e13_shared import load_all_grid_data, BASELINE, binomial_p_value

RESULTS_DIR = Path(__file__).resolve().parent / "e23_results"
RESULTS_DIR.mkdir(exist_ok=True)

NC = 20
Q = ["0.1", "0.2", "0.3", "0.4", "0.5", "0.6", "0.7", "0.8", "0.9"]


def main():
    print("=" * 70)
    print("  E23: WE Dedup + D-1 Freshness Backtest")
    print("=" * 70)

    data = load_all_grid_data()
    days = [d for d in data if d.actual]
    print(f"  Loaded {len(days)} days with actuals")

    # Pre-compute yesterday actual for each day
    date_to_idx = {d.date: i for i, d in enumerate(data)}
    yest_actuals = {}
    for d in days:
        idx = date_to_idx[d.date]
        if idx > 0 and data[idx-1].actual:
            yest_actuals[d.date] = data[idx-1].actual
        else:
            yest_actuals[d.date] = frozenset()

    results = {}

    # ─── Phase 1: Single quantile row (3 modes) ───
    print("\n=== Phase 1: 单分位行 ===")
    print(f"  {'分位':>4s} {'raw':>10s} {'dedup':>14s} {'+D-1':>14s}")
    p1 = {}
    for qi in range(9):
        # Raw: pool = all 20 cells
        raw_h, raw_t = 0, 0
        # Dedup row: row already has 20 unique col values, so dedup = same
        # Dedup global (within full grid scan): not applicable single row
        # +D-1: exclude yesterday's actual
        d1_h, d1_t = 0, 0
        d1_pool_sizes = []
        for d in days:
            row_nums = set(int(d.grid[qi, c]) for c in range(NC) if 1 <= d.grid[qi, c] <= 80)
            yest = yest_actuals[d.date]
            for n in row_nums:
                raw_t += 1
                if n in d.actual: raw_h += 1
            fresh = row_nums - yest
            d1_pool_sizes.append(len(fresh))
            for n in fresh:
                d1_t += 1
                if n in d.actual: d1_h += 1
        raw_rate = raw_h / raw_t if raw_t else 0
        d1_rate = d1_h / d1_t if d1_t else 0
        avg_pool_d1 = np.mean(d1_pool_sizes)
        print(f"  q{Q[qi]} {raw_rate*100:9.1f}% {raw_rate*100:13.1f}% {d1_rate*100:13.1f}% (pool~{avg_pool_d1:.1f})")
        p1[f'q{Q[qi]}'] = {'raw_rate': raw_rate, 'd1_rate': d1_rate, 'd1_pool': avg_pool_d1}
    results['phase1_quantiles'] = p1

    # ─── Phase 2: 2-quantile combos ───
    print("\n=== Phase 2: 2-分位组合 (dedup vs dedup+D1) ===")
    p2_dedup = []
    p2_d1 = []
    for combo in combinations(range(9), 2):
        h_dd, t_dd = 0, 0
        h_d1, t_d1 = 0, 0
        pool_sizes_d1 = []
        for d in days:
            yest = yest_actuals[d.date]
            seen = set()
            for qi in combo:
                for c in range(NC):
                    v = int(d.grid[qi, c])
                    if 1 <= v <= 80 and v not in seen:
                        seen.add(v)
                        t_dd += 1
                        if v in d.actual: h_dd += 1
                        if v not in yest:
                            t_d1 += 1
                            if v in d.actual: h_d1 += 1
            pool_sizes_d1.append(sum(1 for v in seen if v not in yest))
        rate_dd = h_dd/t_dd if t_dd else 0
        rate_d1 = h_d1/t_d1 if t_d1 else 0
        p2_dedup.append((combo, rate_dd, t_dd))
        p2_d1.append((combo, rate_d1, np.mean(pool_sizes_d1)))

    p2_d1.sort(key=lambda x: -x[1])
    print(f"  Top-10 by dedup+D1 rate:")
    print(f"  {'组合':>14s} {'D1_rate':>10s} {'pool':>6s}")
    for combo, rate, pool in p2_d1[:10]:
        label = '+'.join('q' + Q[i] for i in combo)
        print(f"  {label:>14s} {rate*100:9.2f}% {pool:6.1f}")
    results['phase2_2q_d1_top'] = [{'combo': '+'.join(Q[i] for i in c), 'rate': float(r), 'pool': float(p)} for c, r, p in p2_d1[:10]]

    # ─── Phase 3: 3-quantile combos (top by D1 rate) ───
    print("\n=== Phase 3: 3-分位组合 (dedup+D1, top10) ===")
    p3 = []
    for combo in combinations(range(9), 3):
        h, t = 0, 0
        pool_sizes = []
        for d in days:
            yest = yest_actuals[d.date]
            seen = set()
            for qi in combo:
                for c in range(NC):
                    v = int(d.grid[qi, c])
                    if 1 <= v <= 80 and v not in seen:
                        seen.add(v)
            fresh = seen - yest
            pool_sizes.append(len(fresh))
            for v in fresh:
                t += 1
                if v in d.actual: h += 1
        rate = h/t if t else 0
        p3.append((combo, rate, np.mean(pool_sizes)))
    p3.sort(key=lambda x: -x[1])
    print(f"  {'组合':>20s} {'D1_rate':>10s} {'pool':>6s}")
    for combo, rate, pool in p3[:10]:
        label = '+'.join('q' + Q[i] for i in combo)
        print(f"  {label:>20s} {rate*100:9.2f}% {pool:6.1f}")
    results['phase3_3q_d1_top'] = [{'combo': '+'.join(Q[i] for i in c), 'rate': float(r), 'pool': float(p)} for c, r, p in p3[:10]]

    # ─── Phase 4: Single column (raw / dedup-global / +D1) ───
    print("\n=== Phase 4: 单列 ===")
    p4 = {}
    print(f"  {'列':>4s} {'raw':>9s} {'dedup':>10s} {'+D1':>10s}")
    for ci in range(NC):
        raw_h, raw_t = 0, 0
        dd_h, dd_t = 0, 0  # dedup within col (same as raw for col)
        d1_h, d1_t = 0, 0
        for d in days:
            yest = yest_actuals[d.date]
            col_nums = set(int(d.grid[r, ci]) for r in range(9) if 1 <= d.grid[r, ci] <= 80)
            for n in col_nums:
                raw_t += 1
                if n in d.actual: raw_h += 1
            for n in col_nums:
                if n not in yest:
                    d1_t += 1
                    if n in d.actual: d1_h += 1
        raw_rate = raw_h/raw_t if raw_t else 0
        d1_rate = d1_h/d1_t if d1_t else 0
        p4[f'#{ci+1}'] = {'raw': raw_rate, 'd1': d1_rate}
        print(f"  #{ci+1:<3d} {raw_rate*100:8.1f}% {raw_rate*100:9.1f}% {d1_rate*100:9.1f}%")

    # Best columns by D-1
    p4_sorted = sorted(p4.items(), key=lambda x: -x[1]['d1'])
    top5_str = ', '.join(f"{n}={v['d1']*100:.1f}%" for n, v in p4_sorted[:5])
    print(f"\n  Top5 by D-1: {top5_str}")
    results['phase4_columns'] = p4

    # ─── Phase 5: 3-column combos (search top 12) ───
    print("\n=== Phase 5: 3-列组合 (从top12, dedup+D1) ===")
    top12_cols = [int(name[1:])-1 for name, _ in p4_sorted[:12]]
    p5 = []
    for combo in combinations(top12_cols, 3):
        h, t = 0, 0
        pool_sizes = []
        for d in days:
            yest = yest_actuals[d.date]
            seen = set()
            for c in combo:
                for r in range(9):
                    v = int(d.grid[r, c])
                    if 1 <= v <= 80: seen.add(v)
            fresh = seen - yest
            pool_sizes.append(len(fresh))
            for v in fresh:
                t += 1
                if v in d.actual: h += 1
        rate = h/t if t else 0
        p5.append((combo, rate, np.mean(pool_sizes)))
    p5.sort(key=lambda x: -x[1])
    print(f"  {'组合':>14s} {'D1_rate':>10s} {'pool':>6s}")
    for combo, rate, pool in p5[:10]:
        label = '+'.join('#' + str(c+1) for c in combo)
        print(f"  {label:>14s} {rate*100:9.2f}% {pool:6.1f}")
    results['phase5_3col_d1_top'] = [{'combo': '+'.join(str(c+1) for c in cm), 'rate': float(r), 'pool': float(p)} for cm, r, p in p5[:10]]

    # ─── Phase 6: 分位×列交集 ───
    print("\n=== Phase 6: 分位×列交集 (single q × top10 cols) ===")
    top10_cols = top12_cols[:10]
    p6 = []
    for qi in range(9):
        h, t = 0, 0
        pool_sizes = []
        for d in days:
            yest = yest_actuals[d.date]
            seen = set()
            for c in top10_cols:
                v = int(d.grid[qi, c])
                if 1 <= v <= 80: seen.add(v)
            fresh = seen - yest
            pool_sizes.append(len(fresh))
            for v in fresh:
                t += 1
                if v in d.actual: h += 1
        rate = h/t if t else 0
        p6.append((qi, rate, np.mean(pool_sizes)))
    p6.sort(key=lambda x: -x[1])
    for qi, rate, pool in p6:
        print(f"  q{Q[qi]} ∩ top10列: {rate*100:.2f}% pool~{pool:.1f}")
    results['phase6_q_x_col'] = [{'q': Q[qi], 'rate': float(r), 'pool': float(p)} for qi, r, p in p6]

    # ─── Phase 7: Full grid (180 cells) ───
    print("\n=== Phase 7: 全网格 ===")
    raw_h, raw_t = 0, 0
    dd_h, dd_t = 0, 0
    d1_h, d1_t = 0, 0
    pool_sizes_dd, pool_sizes_d1 = [], []
    for d in days:
        yest = yest_actuals[d.date]
        all_cells = []
        seen = set()
        for r in range(9):
            for c in range(NC):
                v = int(d.grid[r, c])
                if 1 <= v <= 80:
                    all_cells.append(v)
                    if v not in seen:
                        seen.add(v)
        # Raw
        for v in all_cells:
            raw_t += 1
            if v in d.actual: raw_h += 1
        # Dedup
        for v in seen:
            dd_t += 1
            if v in d.actual: dd_h += 1
        pool_sizes_dd.append(len(seen))
        # Dedup + D-1
        fresh = seen - yest
        for v in fresh:
            d1_t += 1
            if v in d.actual: d1_h += 1
        pool_sizes_d1.append(len(fresh))

    raw_rate = raw_h/raw_t
    dd_rate = dd_h/dd_t
    d1_rate = d1_h/d1_t
    print(f"  Raw 180格   : {raw_rate*100:.2f}% ({raw_h}/{raw_t})")
    print(f"  Dedup全网格 : {dd_rate*100:.2f}% ({dd_h}/{dd_t}) avg_pool={np.mean(pool_sizes_dd):.1f}")
    print(f"  Dedup+D1    : {d1_rate*100:.2f}% ({d1_h}/{d1_t}) avg_pool={np.mean(pool_sizes_d1):.1f}")
    results['phase7_full_grid'] = {
        'raw': float(raw_rate),
        'dedup': float(dd_rate), 'dedup_pool': float(np.mean(pool_sizes_dd)),
        'd1': float(d1_rate), 'd1_pool': float(np.mean(pool_sizes_d1)),
    }

    # ─── Phase 8: Summary ───
    print("\n" + "=" * 70)
    print("  E23 关键发现")
    print("=" * 70)
    print(f"\n  1. 全网格基线对比:")
    print(f"     Raw 180格      = {raw_rate*100:.2f}%")
    print(f"     Dedup~68号     = {dd_rate*100:.2f}% (lift +{(dd_rate-raw_rate)*100:.2f}pp)")
    print(f"     Dedup+D1~52号  = {d1_rate*100:.2f}% (lift +{(d1_rate-raw_rate)*100:.2f}pp)")
    print(f"\n  2. 最强单分位 (D-1后):")
    best_q = max(p1.items(), key=lambda x: x[1]['d1_rate'])
    print(f"     {best_q[0]}: {best_q[1]['d1_rate']*100:.2f}% pool~{best_q[1]['d1_pool']:.1f}")
    print(f"\n  3. 最强2分位组合 (D-1后):")
    print(f"     {p2_d1[0][0]}: rate={p2_d1[0][1]*100:.2f}% pool~{p2_d1[0][2]:.1f}")
    print(f"\n  4. 最强3分位组合 (D-1后):")
    print(f"     {p3[0][0]}: rate={p3[0][1]*100:.2f}% pool~{p3[0][2]:.1f}")
    print(f"\n  5. 最强单列 (D-1后): {p4_sorted[0]}")
    print(f"\n  6. 最强3列组合 (D-1后):")
    print(f"     {p5[0][0]}: rate={p5[0][1]*100:.2f}% pool~{p5[0][2]:.1f}")
    print(f"\n  7. 最强分位×列: {p6[0]}")

    # Save
    with open(RESULTS_DIR / 'e23_summary.json', 'w') as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\n  Saved: {RESULTS_DIR / 'e23_summary.json'}")


if __name__ == '__main__':
    main()
