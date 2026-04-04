#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E18: K-of-K All-Hit Strategy Optimization
==========================================

对2中2到10中10, 找到每个K的最优全中策略.
结合E15-E17所有发现, 生成日报推荐方案.

Phase 1: 现有组(A-H)全中率基线
Phase 2: 校准信号Top-K全中率 (2-10)
Phase 3: 多策略对比(纯校准/+D-1/+首日/CM-only/CM∪WC)
Phase 4: Walk-Forward验证最优方案

输出: experiments/e18_results/
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from experiments.e16_signal_deep_analysis import load_signal_data
from experiments.e13_shared import BASELINE, binomial_p_value
from Tools.accuracy_first_engine import (
    CALIBRATED_SIGNALS, load_data, get_actual, PRED_DIR,
)
from Tools.we_grid_picker import (
    pick_allhit, pick_cross_model_allhit, pick_cross_model_allhit_c,
    pick_cross_model_allhit_d, pick_cross_model_allhit_e,
    pick_cross_model_allhit_f, pick_cross_model_allhit_g,
    pick_cross_model_allhit_h, pick_cross_4a, pick_cross_4b,
    pick_cross_5, pick_cross_6,
)

RESULTS_DIR = Path(__file__).resolve().parent / "e18_results"
RESULTS_DIR.mkdir(exist_ok=True)


def _get_nums(picker_result):
    """Extract number list from picker result (handles both list[int] and list[dict])."""
    if picker_result is None:
        return None
    if isinstance(picker_result, list):
        if not picker_result:
            return None
        if isinstance(picker_result[0], dict):
            return [d['number'] for d in picker_result]
        return list(picker_result)
    return None


def _build_cal_pool(day, data, idx, k, with_fresh=True, with_firstday=True):
    """Build top-K calibrated pool with optional freshness and first-day bonus."""
    cal_scores = defaultdict(float)
    for sig_key, weight in CALIBRATED_SIGNALS.items():
        matched = day['signals'].get(sig_key, set())
        for n in matched:
            cal_scores[n] += weight

    if not cal_scores:
        return None

    if with_fresh:
        recent = day['recent_actuals'].get(1, set())
        for n in list(cal_scores.keys()):
            if n in recent:
                del cal_scores[n]

    if with_firstday and idx > 0:
        prev_cal = defaultdict(float)
        for sig_key, weight in CALIBRATED_SIGNALS.items():
            matched = data[idx - 1]['signals'].get(sig_key, set())
            for n in matched:
                prev_cal[n] += weight
        prev_pool = set(n for n, s in prev_cal.items() if s > 0)
        for n in cal_scores:
            if n not in prev_pool:
                cal_scores[n] *= 1.3

    topk = [n for n, _ in sorted(cal_scores.items(), key=lambda x: -x[1])[:k]]
    return topk if len(topk) >= k else None


# ══════════════════════════════════════════════════════════════
# Phase 1: Existing groups baseline
# ══════════════════════════════════════════════════════════════

def phase1(data):
    print("\n=== Phase 1: Existing Group All-Hit Rates ===")
    df, tc = load_data()
    dates = [d['date'] for d in data]

    groups_3 = [
        ('A', lambda d: _get_nums(pick_allhit(d, 3))),
        ('B', lambda d: _get_nums(pick_cross_model_allhit(d))),
        ('C', lambda d: _get_nums(pick_cross_model_allhit_c(d))),
        ('D', lambda d: _get_nums(pick_cross_model_allhit_d(d))),
        ('E', lambda d: _get_nums(pick_cross_model_allhit_e(d))),
        ('F', lambda d: _get_nums(pick_cross_model_allhit_f(d))),
        ('G', lambda d: _get_nums(pick_cross_model_allhit_g(d))),
        ('H', lambda d: _get_nums(pick_cross_model_allhit_h(d))),
    ]

    groups_other = [
        ('4A', lambda d: _get_nums(pick_cross_4a(d))),
        ('4B', lambda d: _get_nums(pick_cross_4b(d))),
        ('5', lambda d: _get_nums(pick_cross_5(d))),
        ('6', lambda d: _get_nums(pick_cross_6(d))),
    ]

    results = {}

    # Individual group rates
    for name, picker in groups_3 + groups_other:
        hits = 0
        total = 0
        for date_str in dates:
            actual = get_actual(df, tc, date_str)
            if actual is None:
                continue
            nums = picker(date_str)
            if nums is None:
                continue
            total += 1
            if set(nums).issubset(set(actual)):
                hits += 1
        rate = hits / total if total > 0 else 0
        freq = total / hits if hits > 0 else float('inf')
        n_pick = len(picker(dates[0]) or [0, 0, 0])
        print(f"  {name:4s} (选{n_pick}): {hits}/{total} = {rate:.1%} (每{freq:.0f}天)")
        results[name] = {'hits': hits, 'total': total, 'rate': float(rate)}

    # Union of 选3 groups
    print(f"\n  Union 选3 (cumulative):")
    union_allhit = set()
    for i, (name, picker) in enumerate(groups_3):
        for date_str in dates:
            actual = get_actual(df, tc, date_str)
            if actual is None:
                continue
            nums = picker(date_str)
            if nums and set(nums).issubset(set(actual)):
                union_allhit.add(date_str)
        rate = len(union_allhit) / len(dates)
        freq = len(dates) / len(union_allhit) if union_allhit else float('inf')
        labels = ''.join(g[0] for g in groups_3[:i+1])
        print(f"  A~{name}: {len(union_allhit)}/{len(dates)} = {rate:.1%} (每{freq:.1f}天)")
        results[f'union_{labels}'] = {
            'hits': len(union_allhit), 'rate': float(rate),
        }

    return results


# ══════════════════════════════════════════════════════════════
# Phase 2: Calibrated Top-K strategies (2-10)
# ══════════════════════════════════════════════════════════════

def phase2(data):
    print("\n=== Phase 2: K-of-K Strategy Comparison ===")
    results = {}

    strategies = [
        ('S1:pure_cal', False, False),
        ('S2:+D-1', True, False),
        ('S3:+D-1+NEW', True, True),
    ]

    for k in range(2, 11):
        print(f"\n  --- {k}中{k} ---")
        k_results = {}
        for s_name, use_fresh, use_fd in strategies:
            hits = 0
            total = 0
            for i, day in enumerate(data):
                topk = _build_cal_pool(day, data, i, k,
                                       with_fresh=use_fresh, with_firstday=use_fd)
                if topk is None:
                    continue
                total += 1
                if set(topk).issubset(day['actual']):
                    hits += 1

            rate = hits / total if total > 0 else 0
            freq = total / hits if hits > 0 else float('inf')
            cov = total / len(data)
            print(f"    {s_name:15s}: {hits}/{total} = {rate:.1%} "
                  f"(每{freq:.0f}天, cov={cov:.0%})")
            k_results[s_name] = {
                'hits': hits, 'total': total, 'rate': float(rate),
                'freq': float(freq), 'coverage': float(cov),
            }

        # S4: CM-only
        cm_hits = 0
        cm_total = 0
        for day in data:
            cm_nums = sorted(day['signals'].get('CM_q0.6_ge8', set()))
            recent = day['recent_actuals'].get(1, set())
            cm_fresh = [n for n in cm_nums if n not in recent]
            if len(cm_fresh) >= k:
                cm_total += 1
                if set(cm_fresh[:k]).issubset(day['actual']):
                    cm_hits += 1
        if cm_total > 0:
            rate = cm_hits / cm_total
            freq = cm_total / cm_hits if cm_hits > 0 else float('inf')
            print(f"    {'S4:CM_only':15s}: {cm_hits}/{cm_total} = {rate:.1%} "
                  f"(每{freq:.0f}天, cov={cm_total/len(data):.0%})")
            k_results['S4:CM_only'] = {
                'hits': cm_hits, 'total': cm_total, 'rate': float(rate),
                'freq': float(freq), 'coverage': cm_total / len(data),
            }

        results[f'{k}of{k}'] = k_results

    return results


# ══════════════════════════════════════════════════════════════
# Phase 3: Walk-Forward validation
# ══════════════════════════════════════════════════════════════

def phase3_wf(data):
    print("\n=== Phase 3: Walk-Forward Validation ===")
    n = len(data)
    split = int(n * 0.6)
    train = data[:split]
    test = data[split:]

    results = {}
    for k in [2, 3, 4, 5]:
        print(f"\n  --- {k}中{k} WF ---")
        for subset_name, subset in [('train', train), ('test', test)]:
            hits = 0
            total = 0
            for i, day in enumerate(subset):
                topk = _build_cal_pool(day, subset, i, k,
                                       with_fresh=True, with_firstday=True)
                if topk is None:
                    continue
                total += 1
                if set(topk).issubset(day['actual']):
                    hits += 1
            rate = hits / total if total > 0 else 0
            print(f"    {subset_name}: {hits}/{total} = {rate:.1%}")
            results.setdefault(f'{k}of{k}', {})[subset_name] = {
                'hits': hits, 'total': total, 'rate': float(rate),
            }

    return results


# ══════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════

def main():
    print("=" * 70)
    print("  E18: K-of-K All-Hit Strategy Optimization")
    print("=" * 70)

    print("\nLoading data...")
    data = load_signal_data()
    print(f"  Loaded {len(data)} days: {data[0]['date']} ~ {data[-1]['date']}")

    all_results = {
        'n_days': len(data),
        'date_range': f"{data[0]['date']}~{data[-1]['date']}",
    }

    all_results['phase1'] = phase1(data)
    all_results['phase2'] = phase2(data)
    all_results['phase3_wf'] = phase3_wf(data)

    # ── Final recommendation table ──
    print("\n" + "=" * 70)
    print("  E18 最终推荐表: 每日报告应包含的K中K方案")
    print("=" * 70)

    p2 = all_results['phase2']
    p1 = all_results['phase1']

    print(f"\n  {'K':>3s} {'最优策略':20s} {'全中率':>8s} {'频率':>10s} {'覆盖':>6s} {'推荐':>6s}")
    print(f"  {'-'*60}")

    recs = {}
    for k in range(2, 11):
        key = f'{k}of{k}'
        if key not in p2:
            continue

        # Find best strategy for this K
        best_name = None
        best_rate = 0
        best_info = None
        for s_name, info in p2[key].items():
            if info['total'] > 5 and info['rate'] > best_rate:
                best_rate = info['rate']
                best_name = s_name
                best_info = info

        if best_info is None:
            continue

        freq = best_info['freq']
        cov = best_info['coverage']

        # Feasibility: recommend if rate > random and freq < 100
        random_rate = 1.0
        for j in range(k):
            random_rate *= (20 - j) / (80 - j)
        rec = "★" if best_rate > random_rate * 3 and freq < 50 else \
              "○" if best_rate > random_rate * 2 else "△"

        print(f"  {k:3d} {best_name:20s} {best_rate:7.1%} {freq:9.0f}天 {cov:5.0%} {rec:>6s}")

        recs[key] = {
            'strategy': best_name, 'rate': float(best_rate),
            'freq': float(freq), 'coverage': float(cov),
            'random_rate': float(random_rate), 'recommend': rec,
        }

    # 选3 special: also show group union
    if 'union_ABCDEFGH' in p1:
        u = p1['union_ABCDEFGH']
        print(f"  {'3*':>3s} {'A~H组union':20s} {u['rate']:7.1%} "
              f"{len(data)/u['hits'] if u['hits'] else 0:9.1f}天 {'100%':>5s} {'★★':>6s}")
        recs['3of3_union'] = {
            'strategy': 'A~H_union', 'rate': u['rate'],
            'recommend': '★★',
        }

    all_results['recommendations'] = recs

    # Save
    def clean(obj):
        if isinstance(obj, dict):
            return {str(k): clean(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [clean(x) for x in obj]
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating, np.float64)):
            return float(obj)
        if isinstance(obj, np.bool_):
            return bool(obj)
        if isinstance(obj, frozenset):
            return sorted(list(obj))
        return obj

    with open(RESULTS_DIR / 'e18_summary.json', 'w') as f:
        json.dump(clean(all_results), f, indent=2, ensure_ascii=False)
    print(f"\n  Saved: {RESULTS_DIR / 'e18_summary.json'}")


if __name__ == '__main__':
    main()
