#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
KL8 全面回测分析引擎 v5.0
- 单模型单分位回测
- 同模型双分位并集/交集回测
- 跨模型分位组合回测
- 三分位/四分位超级组合
- 统计显著性检验
- 2026-02-25 最优策略应用
"""

import pandas as pd
import numpy as np
from pathlib import Path
from collections import Counter, defaultdict
from itertools import combinations, product
from scipy import stats
import json
import warnings
warnings.filterwarnings('ignore')

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = PROJECT_ROOT / "Data" / "kl8_data.csv"
PRED_DIR = PROJECT_ROOT / "Forecasted" / "kl8"

TOTAL = 80
WIN = 20
BASELINE = WIN / TOTAL  # 0.25

# ============================================================
# DATA LOADING
# ============================================================
def load_draws():
    df = pd.read_csv(DATA_FILE)
    cols = [f'num_{i}' for i in range(1, 21)]
    draws, dates = [], []
    for _, row in df.iterrows():
        draws.append(set(int(row[c]) for c in cols))
        dates.append(str(row['date']).strip())
    return draws, dates

def load_preds(date_str):
    f = PRED_DIR / date_str / "predictions.csv"
    if not f.exists():
        return {}
    df = pd.read_csv(f)
    cols = [f'number_{i}' for i in range(1, 21)]
    r = {}
    for _, row in df.iterrows():
        m, q = row['model'], str(row['quantile'])
        nums = set()
        for c in cols:
            v = int(row[c])
            if 1 <= v <= 80:
                nums.add(v)
        r[(m, q)] = nums
    return r

def get_backtest_dates():
    """Get dates that have both predictions and actual results."""
    draws, dates = load_draws()
    date_set = set(dates)
    pred_dirs = sorted([d.name for d in PRED_DIR.iterdir()
                       if d.is_dir() and d.name.startswith('2026-')
                       and d.name != 'archive'
                       and (d / 'predictions.csv').exists()])
    # Only dates with actual results
    valid = [d for d in pred_dirs if d in date_set]
    return valid, {d: s for d, s in zip(dates, draws)}

# ============================================================
# 1. SINGLE MODEL-QUANTILE BACKTEST
# ============================================================
def backtest_single(bt_dates, date2draw):
    """Backtest every (model, quantile) pair."""
    print("\n" + "="*70)
    print("PHASE 1: Single Model-Quantile Backtest")
    print("="*70)

    results = defaultdict(lambda: {'hits': [], 'pools': [], 'dates': []})

    for d in bt_dates:
        preds = load_preds(d)
        actual = date2draw[d]
        for (m, q), nums in preds.items():
            if q == 'mean':
                continue
            valid = {n for n in nums if 1 <= n <= 80}
            h = len(valid & actual)
            results[(m, q)]['hits'].append(h)
            results[(m, q)]['pools'].append(len(valid))
            results[(m, q)]['dates'].append(d)

    # Compute stats
    stats_list = []
    for (m, q), data in results.items():
        hits = np.array(data['hits'])
        pools = np.array(data['pools'])
        n_days = len(hits)
        if n_days < 5:
            continue
        avg_hits = hits.mean()
        avg_pool = pools.mean()
        hit_rate = avg_hits / avg_pool if avg_pool > 0 else 0
        # Binomial test vs baseline
        total_hits = hits.sum()
        total_trials = pools.sum()
        if total_trials > 0:
            p_val = stats.binomtest(int(total_hits), int(total_trials), BASELINE, alternative='greater').pvalue
        else:
            p_val = 1.0
        # Density = hit_rate / baseline
        density = hit_rate / BASELINE

        # Recent 7 days
        if n_days >= 7:
            r7_hits = hits[-7:].mean()
            r7_pool = pools[-7:].mean()
            r7_rate = r7_hits / r7_pool if r7_pool > 0 else 0
        else:
            r7_rate = hit_rate

        stats_list.append({
            'model': m, 'quantile': q,
            'n_days': n_days,
            'avg_hits': round(avg_hits, 2),
            'avg_pool': round(avg_pool, 1),
            'hit_rate': round(hit_rate, 4),
            'p_value': round(p_val, 6),
            'significant': p_val < 0.05,
            'density': round(density, 3),
            'recent7_rate': round(r7_rate, 4),
            'momentum': round((r7_rate - hit_rate) / max(hit_rate, 0.01), 3),
            'max_hits': int(hits.max()),
            'min_hits': int(hits.min()),
            'std_hits': round(hits.std(), 2),
        })

    stats_list.sort(key=lambda x: -x['hit_rate'])

    print(f"\nTotal combos: {len(stats_list)}, Days: {len(bt_dates)}")
    print(f"\n{'Model':<35} {'Q':>4} {'Days':>4} {'AvgH':>5} {'Pool':>5} "
          f"{'Rate':>6} {'p-val':>8} {'Sig':>3} {'R7':>6} {'Mom':>6} {'Max':>3}")
    print("-" * 110)

    for s in stats_list[:40]:
        sig = '✓' if s['significant'] else ' '
        print(f"{s['model']:<35} {s['quantile']:>4} {s['n_days']:>4} "
              f"{s['avg_hits']:>5} {s['avg_pool']:>5} {s['hit_rate']:>6.3f} "
              f"{s['p_value']:>8.4f} {sig:>3} {s['recent7_rate']:>6.3f} "
              f"{s['momentum']:>+6.3f} {s['max_hits']:>3}")

    # Significant ones
    sig_list = [s for s in stats_list if s['significant']]
    print(f"\n显著优于随机(p<0.05): {len(sig_list)}/{len(stats_list)}")
    for s in sig_list:
        print(f"  ✓ {s['model']}({s['quantile']}): {s['hit_rate']:.3f} p={s['p_value']:.4f} "
              f"R7={s['recent7_rate']:.3f} Mom={s['momentum']:+.3f}")

    return results, stats_list

# ============================================================
# 2. SAME-MODEL QUANTILE COMBINATIONS (UNION & INTERSECTION)
# ============================================================
def backtest_same_model_combos(bt_dates, date2draw):
    """Test all 2-quantile unions and intersections within each model."""
    print("\n" + "="*70)
    print("PHASE 2: Same-Model Quantile Combinations")
    print("="*70)

    quantiles = ['0.1','0.2','0.3','0.4','0.5','0.6','0.7','0.8','0.9']
    models = set()
    # Discover models
    sample_preds = load_preds(bt_dates[0])
    models = set(m for m, q in sample_preds.keys() if q != 'mean')

    combo_results = []

    for model in sorted(models):
        for i, q1 in enumerate(quantiles):
            for q2 in quantiles[i+1:]:
                union_hits, union_pools = [], []
                inter_hits, inter_pools = [], []

                for d in bt_dates:
                    preds = load_preds(d)
                    actual = date2draw[d]

                    s1 = {n for n in preds.get((model, q1), set()) if 1 <= n <= 80}
                    s2 = {n for n in preds.get((model, q2), set()) if 1 <= n <= 80}

                    if not s1 or not s2:
                        continue

                    u = s1 | s2
                    inter = s1 & s2

                    union_hits.append(len(u & actual))
                    union_pools.append(len(u))
                    if inter:
                        inter_hits.append(len(inter & actual))
                        inter_pools.append(len(inter))

                if len(union_hits) >= 5:
                    uh = np.array(union_hits)
                    up = np.array(union_pools)
                    u_rate = uh.sum() / up.sum() if up.sum() > 0 else 0
                    u_pval = stats.binomtest(int(uh.sum()), int(up.sum()), BASELINE, alternative='greater').pvalue if up.sum() > 0 else 1
                    combo_results.append({
                        'model': model, 'combo': f'{q1}+{q2}', 'type': 'union',
                        'n_days': len(union_hits),
                        'avg_hits': round(uh.mean(), 2),
                        'avg_pool': round(up.mean(), 1),
                        'hit_rate': round(u_rate, 4),
                        'p_value': round(u_pval, 6),
                        'significant': u_pval < 0.05,
                        'total_hits': int(uh.sum()),
                        'gap': round(float(q2) - float(q1), 1),
                    })

                if len(inter_hits) >= 5:
                    ih = np.array(inter_hits)
                    ip = np.array(inter_pools)
                    i_rate = ih.sum() / ip.sum() if ip.sum() > 0 else 0
                    i_pval = stats.binomtest(int(ih.sum()), int(ip.sum()), BASELINE, alternative='greater').pvalue if ip.sum() > 0 else 1
                    combo_results.append({
                        'model': model, 'combo': f'{q1}∩{q2}', 'type': 'intersect',
                        'n_days': len(inter_hits),
                        'avg_hits': round(ih.mean(), 2),
                        'avg_pool': round(ip.mean(), 1),
                        'hit_rate': round(i_rate, 4),
                        'p_value': round(i_pval, 6),
                        'significant': i_pval < 0.05,
                        'total_hits': int(ih.sum()),
                        'gap': round(float(q2) - float(q1), 1),
                    })

    # Sort by hit rate
    combo_results.sort(key=lambda x: -x['hit_rate'])

    # Print unions
    unions = [c for c in combo_results if c['type'] == 'union']
    print(f"\n--- UNIONS (Top-30 by hit rate) ---")
    print(f"{'Model':<30} {'Combo':>8} {'Days':>4} {'AvgH':>5} {'Pool':>5} "
          f"{'Rate':>6} {'p-val':>8} {'Sig':>3} {'Gap':>4}")
    for c in unions[:30]:
        sig = '✓' if c['significant'] else ' '
        print(f"{c['model']:<30} {c['combo']:>8} {c['n_days']:>4} "
              f"{c['avg_hits']:>5} {c['avg_pool']:>5} {c['hit_rate']:>6.3f} "
              f"{c['p_value']:>8.4f} {sig:>3} {c['gap']:>4}")

    # Print intersections
    inters = [c for c in combo_results if c['type'] == 'intersect']
    print(f"\n--- INTERSECTIONS (Top-30 by hit rate, pool>0) ---")
    print(f"{'Model':<30} {'Combo':>8} {'Days':>4} {'AvgH':>5} {'Pool':>5} "
          f"{'Rate':>6} {'p-val':>8} {'Sig':>3} {'Gap':>4}")
    for c in inters[:30]:
        sig = '✓' if c['significant'] else ' '
        print(f"{c['model']:<30} {c['combo']:>8} {c['n_days']:>4} "
              f"{c['avg_hits']:>5} {c['avg_pool']:>5} {c['hit_rate']:>6.3f} "
              f"{c['p_value']:>8.4f} {sig:>3} {c['gap']:>4}")

    sig_combos = [c for c in combo_results if c['significant']]
    print(f"\n显著组合: {len(sig_combos)}/{len(combo_results)}")
    for c in sig_combos[:20]:
        print(f"  ✓ {c['model']}({c['combo']})[{c['type']}]: "
              f"rate={c['hit_rate']:.3f} pool={c['avg_pool']:.1f} p={c['p_value']:.4f}")

    return combo_results

# ============================================================
# 3. CROSS-MODEL QUANTILE COMBINATIONS
# ============================================================
def backtest_cross_model(bt_dates, date2draw):
    """Test cross-model quantile combinations (union)."""
    print("\n" + "="*70)
    print("PHASE 3: Cross-Model Quantile Combinations")
    print("="*70)

    # Key models from different families
    families = {
        'WE': 'WeightedEnsemble',
        'RT': 'RecursiveTabular',
        'DT': 'DirectTabular',
        'DA': 'DeepAR',
        'TFT': 'TemporalFusionTransformer',
        'C2': 'Chronos2',
        'CWR': 'ChronosWithRegressor[bolt_small]',
        'C2FT': 'Chronos2SmallFineTuned',
        'SN': 'SeasonalNaive',
    }
    quantiles = ['0.1','0.2','0.3','0.4','0.5','0.6','0.7','0.8','0.9']

    cross_results = []

    # Test all cross-family pairs (different family models)
    family_groups = {
        'stat': ['SeasonalNaive'],
        'dl': ['DeepAR', 'TemporalFusionTransformer', 'WeightedEnsemble'],
        'fm': ['Chronos2', 'ChronosWithRegressor[bolt_small]', 'Chronos2SmallFineTuned'],
        'tab': ['RecursiveTabular', 'DirectTabular'],
    }

    # Pick representative models from each family
    rep_models = ['WeightedEnsemble', 'RecursiveTabular', 'DirectTabular',
                  'DeepAR', 'TemporalFusionTransformer',
                  'Chronos2', 'SeasonalNaive', 'Chronos2SmallFineTuned']

    total_combos = 0
    for m1, m2 in combinations(rep_models, 2):
        # Same family? skip some combos for speed
        same_fam = False
        for fam, members in family_groups.items():
            if m1 in members and m2 in members:
                same_fam = True
                break

        qs_to_test = quantiles if not same_fam else ['0.3', '0.5', '0.6', '0.7', '0.9']

        for q1 in qs_to_test:
            for q2 in qs_to_test:
                hits_list, pool_list = [], []

                for d in bt_dates:
                    preds = load_preds(d)
                    actual = date2draw[d]
                    s1 = {n for n in preds.get((m1, q1), set()) if 1 <= n <= 80}
                    s2 = {n for n in preds.get((m2, q2), set()) if 1 <= n <= 80}
                    if not s1 or not s2:
                        continue
                    u = s1 | s2
                    hits_list.append(len(u & actual))
                    pool_list.append(len(u))

                if len(hits_list) < 5:
                    continue

                total_combos += 1
                ha = np.array(hits_list)
                pa = np.array(pool_list)
                rate = ha.sum() / pa.sum() if pa.sum() > 0 else 0
                pval = stats.binomtest(int(ha.sum()), int(pa.sum()), BASELINE, alternative='greater').pvalue if pa.sum() > 0 else 1

                # Recent 7
                if len(ha) >= 7:
                    r7 = ha[-7:].sum() / pa[-7:].sum() if pa[-7:].sum() > 0 else 0
                else:
                    r7 = rate

                cross_results.append({
                    'model1': m1, 'q1': q1,
                    'model2': m2, 'q2': q2,
                    'combo': f'{m1[:3]}({q1})+{m2[:3]}({q2})',
                    'n_days': len(hits_list),
                    'avg_hits': round(ha.mean(), 2),
                    'avg_pool': round(pa.mean(), 1),
                    'hit_rate': round(rate, 4),
                    'p_value': round(pval, 6),
                    'significant': pval < 0.05,
                    'recent7_rate': round(r7, 4),
                    'momentum': round((r7 - rate) / max(rate, 0.01), 3),
                })

    cross_results.sort(key=lambda x: -x['hit_rate'])

    print(f"\nTotal cross-model combos tested: {total_combos}")
    print(f"\n--- Top-40 Cross-Model Unions ---")
    print(f"{'Combo':<45} {'Days':>4} {'AvgH':>5} {'Pool':>5} "
          f"{'Rate':>6} {'p-val':>8} {'Sig':>3} {'R7':>6} {'Mom':>6}")
    for c in cross_results[:40]:
        sig = '✓' if c['significant'] else ' '
        combo_str = f"{c['model1'][:15]}({c['q1']})+{c['model2'][:15]}({c['q2']})"
        print(f"{combo_str:<45} {c['n_days']:>4} "
              f"{c['avg_hits']:>5} {c['avg_pool']:>5} {c['hit_rate']:>6.3f} "
              f"{c['p_value']:>8.4f} {sig:>3} {c['recent7_rate']:>6.3f} "
              f"{c['momentum']:>+6.3f}")

    sig_cross = [c for c in cross_results if c['significant']]
    print(f"\n显著跨模型组合: {len(sig_cross)}/{len(cross_results)}")

    # Group significant by model pair
    pair_best = {}
    for c in sig_cross:
        key = tuple(sorted([c['model1'], c['model2']]))
        if key not in pair_best or c['hit_rate'] > pair_best[key]['hit_rate']:
            pair_best[key] = c

    print(f"\n--- 各模型对最优显著组合 ---")
    for key, c in sorted(pair_best.items(), key=lambda x: -x[1]['hit_rate']):
        print(f"  ✓ {c['model1'][:20]}({c['q1']}) + {c['model2'][:20]}({c['q2']}): "
              f"rate={c['hit_rate']:.3f} pool={c['avg_pool']:.1f} p={c['p_value']:.4f} "
              f"R7={c['recent7_rate']:.3f}")

    return cross_results

# ============================================================
# 4. TRIPLE & QUAD QUANTILE COMBOS (WITHIN WE)
# ============================================================
def backtest_multi_quantile(bt_dates, date2draw):
    """Test 3-quantile and 4-quantile combinations for WE."""
    print("\n" + "="*70)
    print("PHASE 4: Multi-Quantile Combinations (WE)")
    print("="*70)

    quantiles = ['0.1','0.2','0.3','0.4','0.5','0.6','0.7','0.8','0.9']
    model = 'WeightedEnsemble'

    multi_results = []

    # Triple combos - intersections of 3
    print("\n--- Testing triple intersections ---")
    for q1, q2, q3 in combinations(quantiles, 3):
        hits_list, pool_list = [], []
        for d in bt_dates:
            preds = load_preds(d)
            actual = date2draw[d]
            s1 = {n for n in preds.get((model, q1), set()) if 1 <= n <= 80}
            s2 = {n for n in preds.get((model, q2), set()) if 1 <= n <= 80}
            s3 = {n for n in preds.get((model, q3), set()) if 1 <= n <= 80}
            if not s1 or not s2 or not s3:
                continue
            inter = s1 & s2 & s3
            if inter:
                hits_list.append(len(inter & actual))
                pool_list.append(len(inter))

        if len(hits_list) >= 5 and sum(pool_list) > 0:
            ha = np.array(hits_list)
            pa = np.array(pool_list)
            rate = ha.sum() / pa.sum()
            pval = stats.binomtest(int(ha.sum()), int(pa.sum()), BASELINE, alternative='greater').pvalue
            multi_results.append({
                'combo': f'{q1}∩{q2}∩{q3}', 'type': '3-inter',
                'n_days': len(hits_list),
                'avg_hits': round(ha.mean(), 2),
                'avg_pool': round(pa.mean(), 1),
                'hit_rate': round(rate, 4),
                'p_value': round(pval, 6),
                'significant': pval < 0.05,
            })

    # Smart unions: q_low + q_mid + q_high (covering spectrum)
    print("--- Testing smart triple unions ---")
    low_qs = ['0.1', '0.2', '0.3']
    mid_qs = ['0.4', '0.5', '0.6']
    high_qs = ['0.7', '0.8', '0.9']

    for ql in low_qs:
        for qm in mid_qs:
            for qh in high_qs:
                hits_list, pool_list = [], []
                for d in bt_dates:
                    preds = load_preds(d)
                    actual = date2draw[d]
                    sl = {n for n in preds.get((model, ql), set()) if 1 <= n <= 80}
                    sm = {n for n in preds.get((model, qm), set()) if 1 <= n <= 80}
                    sh = {n for n in preds.get((model, qh), set()) if 1 <= n <= 80}
                    if not sl or not sm or not sh:
                        continue
                    u = sl | sm | sh
                    hits_list.append(len(u & actual))
                    pool_list.append(len(u))

                if len(hits_list) >= 5:
                    ha = np.array(hits_list)
                    pa = np.array(pool_list)
                    rate = ha.sum() / pa.sum()
                    pval = stats.binomtest(int(ha.sum()), int(pa.sum()), BASELINE, alternative='greater').pvalue
                    multi_results.append({
                        'combo': f'{ql}+{qm}+{qh}', 'type': '3-union',
                        'n_days': len(hits_list),
                        'avg_hits': round(ha.mean(), 2),
                        'avg_pool': round(pa.mean(), 1),
                        'hit_rate': round(rate, 4),
                        'p_value': round(pval, 6),
                        'significant': pval < 0.05,
                    })

    # Hybrid: (q1 ∪ q2) ∩ q3 — union of two, then intersect with third
    print("--- Testing hybrid (union∩quantile) ---")
    for q1, q2 in combinations(quantiles, 2):
        for q3 in quantiles:
            if q3 == q1 or q3 == q2:
                continue
            hits_list, pool_list = [], []
            for d in bt_dates:
                preds = load_preds(d)
                actual = date2draw[d]
                s1 = {n for n in preds.get((model, q1), set()) if 1 <= n <= 80}
                s2 = {n for n in preds.get((model, q2), set()) if 1 <= n <= 80}
                s3 = {n for n in preds.get((model, q3), set()) if 1 <= n <= 80}
                if not s1 or not s2 or not s3:
                    continue
                hybrid = (s1 | s2) & s3
                if hybrid:
                    hits_list.append(len(hybrid & actual))
                    pool_list.append(len(hybrid))

            if len(hits_list) >= 5 and sum(pool_list) > 0:
                ha = np.array(hits_list)
                pa = np.array(pool_list)
                rate = ha.sum() / pa.sum()
                pval = stats.binomtest(int(ha.sum()), int(pa.sum()), BASELINE, alternative='greater').pvalue
                multi_results.append({
                    'combo': f'({q1}∪{q2})∩{q3}', 'type': 'hybrid',
                    'n_days': len(hits_list),
                    'avg_hits': round(ha.mean(), 2),
                    'avg_pool': round(pa.mean(), 1),
                    'hit_rate': round(rate, 4),
                    'p_value': round(pval, 6),
                    'significant': pval < 0.05,
                })

    multi_results.sort(key=lambda x: -x['hit_rate'])

    print(f"\nTotal multi-quantile combos: {len(multi_results)}")
    print(f"\n--- Top-40 Multi-Quantile Combos (WE) ---")
    print(f"{'Combo':<25} {'Type':<8} {'Days':>4} {'AvgH':>5} {'Pool':>5} "
          f"{'Rate':>6} {'p-val':>8} {'Sig':>3}")
    for c in multi_results[:40]:
        sig = '✓' if c['significant'] else ' '
        print(f"{c['combo']:<25} {c['type']:<8} {c['n_days']:>4} "
              f"{c['avg_hits']:>5} {c['avg_pool']:>5} {c['hit_rate']:>6.3f} "
              f"{c['p_value']:>8.4f} {sig:>3}")

    sig_multi = [c for c in multi_results if c['significant']]
    print(f"\n显著多分位组合: {len(sig_multi)}/{len(multi_results)}")
    for c in sig_multi[:15]:
        print(f"  ✓ WE({c['combo']})[{c['type']}]: "
              f"rate={c['hit_rate']:.3f} pool={c['avg_pool']:.1f} p={c['p_value']:.4f}")

    return multi_results

# ============================================================
# 5. CROSS-MODEL MULTI-QUANTILE SUPER COMBOS
# ============================================================
def backtest_super_combos(bt_dates, date2draw):
    """Test the most promising cross-model multi-component strategies."""
    print("\n" + "="*70)
    print("PHASE 5: Super Combinations (Cross-Model + Multi-Quantile)")
    print("="*70)

    # Based on prior findings, test strategic combos
    strategies = [
        # (name, [(model, quantile), ...], operation)
        # operation: 'union', 'intersect', 'union_then_intersect'
        ("WE(0.5)+WE(0.6)+RT(0.5)", [('WeightedEnsemble','0.5'),('WeightedEnsemble','0.6'),('RecursiveTabular','0.5')], 'union'),
        ("WE(0.5)+WE(0.6)+DA(0.3)", [('WeightedEnsemble','0.5'),('WeightedEnsemble','0.6'),('DeepAR','0.3')], 'union'),
        ("WE(0.5)+DA(0.3)+DT(0.2)", [('WeightedEnsemble','0.5'),('DeepAR','0.3'),('DirectTabular','0.2')], 'union'),
        ("RT(0.5)+DA(0.3)+DT(0.2)", [('RecursiveTabular','0.5'),('DeepAR','0.3'),('DirectTabular','0.2')], 'union'),
        ("WE(0.6)+RT(0.7)+DA(0.5)", [('WeightedEnsemble','0.6'),('RecursiveTabular','0.7'),('DeepAR','0.5')], 'union'),
        ("WE(0.5)+RT(0.5)+SN(0.5)", [('WeightedEnsemble','0.5'),('RecursiveTabular','0.5'),('SeasonalNaive','0.5')], 'union'),
        ("DA(0.2)+DA(0.3)+DT(0.2)", [('DeepAR','0.2'),('DeepAR','0.3'),('DirectTabular','0.2')], 'union'),
        ("DA(0.1)+DA(0.2)+DA(0.3)", [('DeepAR','0.1'),('DeepAR','0.2'),('DeepAR','0.3')], 'union'),
        # Intersections for density
        ("WE(0.5)∩RT(0.5)", [('WeightedEnsemble','0.5'),('RecursiveTabular','0.5')], 'intersect'),
        ("WE(0.5)∩DA(0.5)", [('WeightedEnsemble','0.5'),('DeepAR','0.5')], 'intersect'),
        ("WE(0.5)∩SN(0.5)", [('WeightedEnsemble','0.5'),('SeasonalNaive','0.5')], 'intersect'),
        ("WE(0.6)∩DA(0.6)", [('WeightedEnsemble','0.6'),('DeepAR','0.6')], 'intersect'),
        ("RT(0.5)∩SN(0.5)", [('RecursiveTabular','0.5'),('SeasonalNaive','0.5')], 'intersect'),
        ("DA(0.3)∩DT(0.2)", [('DeepAR','0.3'),('DirectTabular','0.2')], 'intersect'),
        # Hybrid: union then intersect with another model
        ("(WE5∪WE6)∩RT5", [('WeightedEnsemble','0.5'),('WeightedEnsemble','0.6')], 'union',
         ('RecursiveTabular','0.5'), 'intersect'),
        ("(WE5∪WE6)∩DA5", [('WeightedEnsemble','0.5'),('WeightedEnsemble','0.6')], 'union',
         ('DeepAR','0.5'), 'intersect'),
        ("(DA2∪DA3)∩DT2", [('DeepAR','0.2'),('DeepAR','0.3')], 'union',
         ('DirectTabular','0.2'), 'intersect'),
        ("(WE5∪WE6)∩SN5", [('WeightedEnsemble','0.5'),('WeightedEnsemble','0.6')], 'union',
         ('SeasonalNaive','0.5'), 'intersect'),
        # Voting: numbers predicted by ≥2 of 3 models at q0.5
        ("Vote2/3(WE+RT+DA)@0.5", [('WeightedEnsemble','0.5'),('RecursiveTabular','0.5'),('DeepAR','0.5')], 'vote2'),
        ("Vote2/3(WE+DA+DT)@0.5", [('WeightedEnsemble','0.5'),('DeepAR','0.5'),('DirectTabular','0.5')], 'vote2'),
        ("Vote2/3(WE+DA+SN)@0.5", [('WeightedEnsemble','0.5'),('DeepAR','0.5'),('SeasonalNaive','0.5')], 'vote2'),
        ("Vote2/4(WE+RT+DA+DT)@0.5", [('WeightedEnsemble','0.5'),('RecursiveTabular','0.5'),('DeepAR','0.5'),('DirectTabular','0.5')], 'vote2'),
        # Low quantile specialist for small-number draws
        ("DA(0.1)+DT(0.1)+SN(0.4)", [('DeepAR','0.1'),('DirectTabular','0.1'),('SeasonalNaive','0.4')], 'union'),
        ("WE(0.2)+DA(0.2)+C2(0.2)", [('WeightedEnsemble','0.2'),('DeepAR','0.2'),('Chronos2','0.2')], 'union'),
    ]

    super_results = []

    for strat in strategies:
        if len(strat) == 3:
            name, components, op = strat
            extra_comp, extra_op = None, None
        elif len(strat) == 5:
            name, components, op, extra_comp, extra_op = strat
        else:
            continue

        hits_list, pool_list = [], []

        for d in bt_dates:
            preds = load_preds(d)
            actual = date2draw[d]

            sets = []
            for m, q in components:
                s = {n for n in preds.get((m, q), set()) if 1 <= n <= 80}
                if s:
                    sets.append(s)

            if len(sets) < len(components):
                continue

            if op == 'union':
                result_set = set.union(*sets)
            elif op == 'intersect':
                result_set = set.intersection(*sets)
            elif op == 'vote2':
                counter = Counter()
                for s in sets:
                    counter.update(s)
                threshold = 2
                result_set = {n for n, c in counter.items() if c >= threshold}
            else:
                continue

            # Apply extra operation if present
            if extra_comp and extra_op:
                extra_set = {n for n in preds.get(extra_comp, set()) if 1 <= n <= 80}
                if not extra_set:
                    continue
                if extra_op == 'intersect':
                    result_set = result_set & extra_set

            if result_set:
                hits_list.append(len(result_set & actual))
                pool_list.append(len(result_set))

        if len(hits_list) >= 5:
            ha = np.array(hits_list)
            pa = np.array(pool_list)
            rate = ha.sum() / pa.sum() if pa.sum() > 0 else 0
            pval = stats.binomtest(int(ha.sum()), int(pa.sum()), BASELINE, alternative='greater').pvalue if pa.sum() > 0 else 1

            r7 = ha[-7:].sum() / pa[-7:].sum() if len(ha) >= 7 and pa[-7:].sum() > 0 else rate

            super_results.append({
                'name': name,
                'n_days': len(hits_list),
                'avg_hits': round(ha.mean(), 2),
                'avg_pool': round(pa.mean(), 1),
                'hit_rate': round(rate, 4),
                'p_value': round(pval, 6),
                'significant': pval < 0.05,
                'recent7_rate': round(r7, 4),
                'density': round(rate / BASELINE, 3),
            })

    super_results.sort(key=lambda x: -x['hit_rate'])

    print(f"\n--- Super Combinations Results ---")
    print(f"{'Strategy':<40} {'Days':>4} {'AvgH':>5} {'Pool':>5} "
          f"{'Rate':>6} {'p-val':>8} {'Sig':>3} {'R7':>6} {'Dens':>5}")
    for c in super_results:
        sig = '✓' if c['significant'] else ' '
        print(f"{c['name']:<40} {c['n_days']:>4} "
              f"{c['avg_hits']:>5} {c['avg_pool']:>5} {c['hit_rate']:>6.3f} "
              f"{c['p_value']:>8.4f} {sig:>3} {c['recent7_rate']:>6.3f} "
              f"{c['density']:>5.2f}")

    return super_results

# ============================================================
# 6. APPLY BEST STRATEGIES TO 2026-02-25
# ============================================================
def apply_to_0225(single_stats, combo_results, cross_results, multi_results, super_results):
    """Apply the best discovered strategies to 2026-02-25 predictions."""
    print("\n" + "="*70)
    print("PHASE 6: Apply to 2026-02-25")
    print("="*70)

    preds = load_preds('2026-02-25')

    # Collect all significant strategies
    all_sig = []

    # Singles
    for s in single_stats:
        if s['significant']:
            all_sig.append({
                'name': f"{s['model']}({s['quantile']})",
                'rate': s['hit_rate'], 'p': s['p_value'],
                'type': 'single', 'r7': s['recent7_rate'],
                'mom': s['momentum'],
                'source': s,
            })

    # Same-model combos
    for c in combo_results:
        if c['significant']:
            all_sig.append({
                'name': f"{c['model'][:15]}({c['combo']})[{c['type'][:3]}]",
                'rate': c['hit_rate'], 'p': c['p_value'],
                'type': 'same_model', 'r7': 0, 'mom': 0,
                'source': c,
            })

    # Cross-model
    for c in cross_results:
        if c['significant']:
            all_sig.append({
                'name': f"{c['model1'][:10]}({c['q1']})+{c['model2'][:10]}({c['q2']})",
                'rate': c['hit_rate'], 'p': c['p_value'],
                'type': 'cross', 'r7': c['recent7_rate'],
                'mom': c['momentum'],
                'source': c,
            })

    # Multi
    for c in multi_results:
        if c['significant']:
            all_sig.append({
                'name': f"WE({c['combo']})[{c['type'][:3]}]",
                'rate': c['hit_rate'], 'p': c['p_value'],
                'type': 'multi', 'r7': 0, 'mom': 0,
                'source': c,
            })

    # Super
    for c in super_results:
        if c['significant']:
            all_sig.append({
                'name': c['name'],
                'rate': c['hit_rate'], 'p': c['p_value'],
                'type': 'super', 'r7': c['recent7_rate'],
                'mom': 0,
                'source': c,
            })

    all_sig.sort(key=lambda x: -x['rate'])

    print(f"\n总显著策略: {len(all_sig)}")
    print(f"\n--- 所有显著策略排行 (按命中率) ---")
    print(f"{'#':>3} {'Strategy':<50} {'Type':<10} {'Rate':>6} {'p-val':>8} {'R7':>6}")
    for i, s in enumerate(all_sig[:50]):
        print(f"{i+1:>3} {s['name']:<50} {s['type']:<10} "
              f"{s['rate']:>6.3f} {s['p']:>8.4f} {s['r7']:>6.3f}")

    # Now generate the actual number selections for 2026-02-25
    print(f"\n\n--- 2026-02-25 策略号码池 ---")

    def get_nums(model, q):
        return {n for n in preds.get((model, q), set()) if 1 <= n <= 80}

    pools = {}

    # Top significant singles
    for s in single_stats:
        if s['significant']:
            nums = get_nums(s['model'], s['quantile'])
            key = f"{s['model'][:15]}({s['quantile']})"
            pools[key] = sorted(nums)

    # Top same-model combos
    for c in combo_results:
        if not c['significant']:
            continue
        m = c['model']
        qs = c['combo'].replace('∩','+').split('+')
        sets = [get_nums(m, q.strip()) for q in qs]
        if c['type'] == 'intersect' and all(sets):
            result = set.intersection(*[s for s in sets if s])
        elif c['type'] == 'union' and all(sets):
            result = set.union(*[s for s in sets if s])
        else:
            continue
        key = f"{m[:15]}({c['combo']})"
        if result:
            pools[key] = sorted(result)

    # Frequency analysis across significant strategies
    freq = Counter()
    for name, nums in pools.items():
        freq.update(nums)

    print(f"\nTotal significant strategy pools: {len(pools)}")
    for name, nums in sorted(pools.items(), key=lambda x: -len(x[1]))[:20]:
        print(f"  {name}: {len(nums)} nums → {nums[:30]}{'...' if len(nums) > 30 else ''}")

    # Number frequency across all significant pools
    print(f"\n--- 号码跨策略频率 (出现在多少个显著策略池中) ---")
    top_freq = freq.most_common(30)
    print(f"{'#':>3} {'Num':>4} {'Freq':>5}")
    for n, f in top_freq:
        print(f"{'':>3} {n:>4} {f:>5}")

    # Build consensus pool: numbers in >= N significant strategies
    for threshold in [5, 4, 3, 2]:
        consensus = sorted([n for n, f in freq.items() if f >= threshold])
        if 15 <= len(consensus) <= 30:
            print(f"\n  ★ 共识池(≥{threshold}个策略): {len(consensus)} 号码 → {consensus}")

    return all_sig, pools, freq

# ============================================================
# MAIN
# ============================================================
def main():
    print("KL8 全面回测分析引擎 v5.0")
    print("=" * 70)

    bt_dates, date2draw = get_backtest_dates()
    print(f"回测日期: {len(bt_dates)} 天 ({bt_dates[0]} ~ {bt_dates[-1]})")

    # Phase 1
    single_results, single_stats = backtest_single(bt_dates, date2draw)

    # Phase 2
    combo_results = backtest_same_model_combos(bt_dates, date2draw)

    # Phase 3
    cross_results = backtest_cross_model(bt_dates, date2draw)

    # Phase 4
    multi_results = backtest_multi_quantile(bt_dates, date2draw)

    # Phase 5
    super_results = backtest_super_combos(bt_dates, date2draw)

    # Phase 6
    all_sig, pools, freq = apply_to_0225(single_stats, combo_results, cross_results,
                                         multi_results, super_results)

    # Save results — convert numpy types to native Python
    def to_native(obj):
        if isinstance(obj, dict):
            return {k: to_native(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [to_native(v) for v in obj]
        elif isinstance(obj, (np.bool_,)):
            return bool(obj)
        elif isinstance(obj, (np.integer,)):
            return int(obj)
        elif isinstance(obj, (np.floating,)):
            return float(obj)
        return obj

    output = to_native({
        'backtest_dates': bt_dates,
        'n_days': len(bt_dates),
        'single_significant': [s for s in single_stats if s['significant']],
        'combo_significant': [c for c in combo_results if c['significant']],
        'cross_significant': [c for c in cross_results if c['significant']][:30],
        'multi_significant': [c for c in multi_results if c['significant']],
        'super_significant': [c for c in super_results if c['significant']],
        'top30_numbers': freq.most_common(30),
        'pools_0225': {k: v for k, v in list(pools.items())[:20]},
    })

    out_file = PRED_DIR / '2026-02-25' / 'backtest_results_v5.json'
    with open(out_file, 'w') as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    print(f"\n结果已保存: {out_file}")

    return output

if __name__ == "__main__":
    main()
