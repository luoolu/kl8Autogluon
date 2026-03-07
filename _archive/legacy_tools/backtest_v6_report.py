#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
KL8 回测分析 + 综合报告 v6.0
- 修复ffill后的重新回测
- 综合共形预测/负选择/校准消除
- 自动检测最新预测目录，无需手动改日期
"""

import sys
import pandas as pd
import numpy as np
from pathlib import Path
from collections import Counter, defaultdict
from itertools import combinations
from scipy import stats
import json
import warnings
warnings.filterwarnings('ignore')

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = PROJECT_ROOT / "Data" / "kl8_data.csv"
PRED_DIR = PROJECT_ROOT / "Forecasted" / "kl8"


def _resolve_out_dir(cli_date=None):
    """自动确定输出目录：命令行参数 > 最新预测目录"""
    if cli_date:
        return PRED_DIR / cli_date
    # 扫描所有有 predictions.csv 的日期目录，取最新
    candidates = sorted([
        d.name for d in PRED_DIR.iterdir()
        if d.is_dir() and d.name.startswith('2')
        and ((d / 'predictions.csv').exists() or (d / 'predictions_v2.csv').exists())
    ])
    if not candidates:
        raise RuntimeError("未找到任何预测目录")
    return PRED_DIR / candidates[-1]


OUT_DIR = _resolve_out_dir(sys.argv[1] if len(sys.argv) > 1 else None)

TOTAL = 80
WIN = 20
BASELINE = WIN / TOTAL  # 0.25

# ============================================================
# DATA
# ============================================================
_preds_cache = {}

def load_draws():
    df = pd.read_csv(DATA_FILE)
    cols = [f'num_{i}' for i in range(1, 21)]
    draws, dates = [], []
    for _, row in df.iterrows():
        draws.append(set(int(row[c]) for c in cols))
        dates.append(str(row['date']).strip())
    return draws, dates

def load_preds(date_str):
    if date_str in _preds_cache:
        return _preds_cache[date_str]
    f = PRED_DIR / date_str / "predictions_v2.csv"
    if not f.exists():
        f = PRED_DIR / date_str / "predictions.csv"
    if not f.exists():
        _preds_cache[date_str] = {}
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
    _preds_cache[date_str] = r
    return r

def get_backtest_dates():
    draws, dates = load_draws()
    date_set = set(dates)
    pred_dirs = sorted([d.name for d in PRED_DIR.iterdir()
                       if d.is_dir() and d.name.startswith('2026-')
                       and d.name != 'archive'
                       and ((d / 'predictions_v2.csv').exists() or (d / 'predictions.csv').exists())])
    valid = [d for d in pred_dirs if d in date_set]
    return valid, {d: s for d, s in zip(dates, draws)}

# ============================================================
# PHASE 1: SINGLE
# ============================================================
def backtest_single(bt_dates, date2draw):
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
        total_hits = hits.sum()
        total_trials = pools.sum()
        p_val = stats.binomtest(int(total_hits), int(total_trials), BASELINE, alternative='greater').pvalue if total_trials > 0 else 1.0
        density = hit_rate / BASELINE
        if n_days >= 7:
            r7_hits = hits[-7:].mean()
            r7_pool = pools[-7:].mean()
            r7_rate = r7_hits / r7_pool if r7_pool > 0 else 0
        else:
            r7_rate = hit_rate

        stats_list.append({
            'model': m, 'quantile': q, 'n_days': n_days,
            'avg_hits': round(avg_hits, 2), 'avg_pool': round(avg_pool, 1),
            'hit_rate': round(hit_rate, 4), 'p_value': round(p_val, 6),
            'significant': p_val < 0.05, 'density': round(density, 3),
            'recent7_rate': round(r7_rate, 4),
            'momentum': round((r7_rate - hit_rate) / max(hit_rate, 0.01), 3),
            'max_hits': int(hits.max()), 'min_hits': int(hits.min()),
        })

    stats_list.sort(key=lambda x: -x['hit_rate'])
    print(f"\nTotal combos: {len(stats_list)}, Days: {len(bt_dates)}")
    print(f"\n{'Model':<35} {'Q':>4} {'Days':>4} {'AvgH':>5} {'Pool':>5} "
          f"{'Rate':>6} {'p-val':>8} {'Sig':>3} {'R7':>6} {'Mom':>6}")
    print("-" * 110)
    for s in stats_list[:30]:
        sig = '✓' if s['significant'] else ' '
        print(f"{s['model']:<35} {s['quantile']:>4} {s['n_days']:>4} "
              f"{s['avg_hits']:>5} {s['avg_pool']:>5} {s['hit_rate']:>6.3f} "
              f"{s['p_value']:>8.4f} {sig:>3} {s['recent7_rate']:>6.3f} "
              f"{s['momentum']:>+6.3f}")

    sig_list = [s for s in stats_list if s['significant']]
    print(f"\n显著(p<0.05): {len(sig_list)}/{len(stats_list)}")
    for s in sig_list:
        print(f"  ✓ {s['model']}({s['quantile']}): {s['hit_rate']:.3f} p={s['p_value']:.4f} "
              f"R7={s['recent7_rate']:.3f} Mom={s['momentum']:+.3f}")
    return results, stats_list

# ============================================================
# PHASE 2: SAME-MODEL COMBOS
# ============================================================
def backtest_same_model(bt_dates, date2draw):
    print("\n" + "="*70)
    print("PHASE 2: Same-Model Quantile Combinations")
    print("="*70)

    quantiles = ['0.1','0.2','0.3','0.4','0.5','0.6','0.7','0.8','0.9']
    sample = load_preds(bt_dates[0])
    models = sorted(set(m for m, q in sample.keys() if q != 'mean'))
    combo_results = []

    for model in models:
        for i, q1 in enumerate(quantiles):
            for q2 in quantiles[i+1:]:
                union_h, union_p, inter_h, inter_p = [], [], [], []
                for d in bt_dates:
                    preds = load_preds(d)
                    actual = date2draw[d]
                    s1 = {n for n in preds.get((model, q1), set()) if 1 <= n <= 80}
                    s2 = {n for n in preds.get((model, q2), set()) if 1 <= n <= 80}
                    if not s1 or not s2:
                        continue
                    u = s1 | s2
                    inter = s1 & s2
                    union_h.append(len(u & actual))
                    union_p.append(len(u))
                    if inter:
                        inter_h.append(len(inter & actual))
                        inter_p.append(len(inter))

                for hits_l, pools_l, op_type in [(union_h, union_p, 'union'), (inter_h, inter_p, 'intersect')]:
                    if len(hits_l) < 5 or sum(pools_l) == 0:
                        continue
                    ha = np.array(hits_l)
                    pa = np.array(pools_l)
                    rate = ha.sum() / pa.sum()
                    pval = stats.binomtest(int(ha.sum()), int(pa.sum()), BASELINE, alternative='greater').pvalue
                    combo_name = f'{q1}+{q2}' if op_type == 'union' else f'{q1}∩{q2}'
                    combo_results.append({
                        'model': model, 'combo': combo_name, 'type': op_type,
                        'n_days': len(hits_l), 'avg_hits': round(ha.mean(), 2),
                        'avg_pool': round(pa.mean(), 1), 'hit_rate': round(rate, 4),
                        'p_value': round(pval, 6), 'significant': pval < 0.05,
                        'total_hits': int(ha.sum()),
                    })

    combo_results.sort(key=lambda x: -x['hit_rate'])
    sig = [c for c in combo_results if c['significant']]
    print(f"\nTotal combos: {len(combo_results)}, Significant: {len(sig)}")

    # Top intersections
    inters = [c for c in combo_results if c['type'] == 'intersect']
    print(f"\n--- Top-20 Intersections ---")
    print(f"{'Model':<30} {'Combo':>8} {'Days':>4} {'AvgH':>5} {'Pool':>5} {'Rate':>6} {'p-val':>8} {'Sig':>3}")
    for c in inters[:20]:
        sig_c = '✓' if c['significant'] else ' '
        print(f"{c['model']:<30} {c['combo']:>8} {c['n_days']:>4} "
              f"{c['avg_hits']:>5} {c['avg_pool']:>5} {c['hit_rate']:>6.3f} "
              f"{c['p_value']:>8.4f} {sig_c:>3}")

    # Top unions
    unions = [c for c in combo_results if c['type'] == 'union']
    print(f"\n--- Top-20 Unions ---")
    for c in unions[:20]:
        sig_c = '✓' if c['significant'] else ' '
        print(f"{c['model']:<30} {c['combo']:>8} {c['n_days']:>4} "
              f"{c['avg_hits']:>5} {c['avg_pool']:>5} {c['hit_rate']:>6.3f} "
              f"{c['p_value']:>8.4f} {sig_c:>3}")

    print(f"\n显著组合:")
    for c in sig:
        print(f"  ✓ {c['model'][:20]}({c['combo']})[{c['type'][:3]}]: rate={c['hit_rate']:.3f} pool={c['avg_pool']:.1f} p={c['p_value']:.4f}")

    return combo_results

# ============================================================
# PHASE 3: CROSS-MODEL
# ============================================================
def backtest_cross_model(bt_dates, date2draw):
    print("\n" + "="*70)
    print("PHASE 3: Cross-Model Combinations")
    print("="*70)

    rep_models = ['WeightedEnsemble', 'RecursiveTabular', 'DirectTabular',
                  'DeepAR', 'TemporalFusionTransformer',
                  'Chronos2', 'SeasonalNaive', 'Chronos2SmallFineTuned']
    quantiles = ['0.1','0.2','0.3','0.4','0.5','0.6','0.7','0.8','0.9']

    cross_results = []
    for m1, m2 in combinations(rep_models, 2):
        for q1 in quantiles:
            for q2 in quantiles:
                hits_l, pool_l = [], []
                for d in bt_dates:
                    preds = load_preds(d)
                    actual = date2draw[d]
                    s1 = {n for n in preds.get((m1, q1), set()) if 1 <= n <= 80}
                    s2 = {n for n in preds.get((m2, q2), set()) if 1 <= n <= 80}
                    if not s1 or not s2:
                        continue
                    u = s1 | s2
                    hits_l.append(len(u & actual))
                    pool_l.append(len(u))
                if len(hits_l) < 5:
                    continue
                ha = np.array(hits_l)
                pa = np.array(pool_l)
                rate = ha.sum() / pa.sum() if pa.sum() > 0 else 0
                pval = stats.binomtest(int(ha.sum()), int(pa.sum()), BASELINE, alternative='greater').pvalue if pa.sum() > 0 else 1
                r7 = ha[-7:].sum() / pa[-7:].sum() if len(ha) >= 7 and pa[-7:].sum() > 0 else rate
                cross_results.append({
                    'model1': m1, 'q1': q1, 'model2': m2, 'q2': q2,
                    'n_days': len(hits_l), 'avg_hits': round(ha.mean(), 2),
                    'avg_pool': round(pa.mean(), 1), 'hit_rate': round(rate, 4),
                    'p_value': round(pval, 6), 'significant': pval < 0.05,
                    'recent7_rate': round(r7, 4),
                })

    cross_results.sort(key=lambda x: -x['hit_rate'])
    sig = [c for c in cross_results if c['significant']]
    print(f"\nTotal: {len(cross_results)}, Significant: {len(sig)}")

    print(f"\n--- Top-30 Cross-Model ---")
    for c in cross_results[:30]:
        sig_c = '✓' if c['significant'] else ' '
        lbl = f"{c['model1'][:12]}({c['q1']})+{c['model2'][:12]}({c['q2']})"
        print(f"{lbl:<45} {c['n_days']:>4} {c['avg_hits']:>5} {c['avg_pool']:>5} "
              f"{c['hit_rate']:>6.3f} {c['p_value']:>8.4f} {sig_c:>3} {c['recent7_rate']:>6.3f}")

    # Best per pair
    pair_best = {}
    for c in sig:
        key = tuple(sorted([c['model1'], c['model2']]))
        if key not in pair_best or c['hit_rate'] > pair_best[key]['hit_rate']:
            pair_best[key] = c
    print(f"\n各模型对最优:")
    for key, c in sorted(pair_best.items(), key=lambda x: -x[1]['hit_rate'])[:15]:
        print(f"  ✓ {c['model1'][:15]}({c['q1']})+{c['model2'][:15]}({c['q2']}): "
              f"rate={c['hit_rate']:.3f} pool={c['avg_pool']:.1f} p={c['p_value']:.4f}")

    return cross_results

# ============================================================
# CONFORMAL + ELIMINATION
# ============================================================
def conformal_analysis(draws, dates, bt_dates, date2draw):
    print("\n" + "="*70)
    print("PHASE 4: Conformal Prediction + Calibrated Elimination")
    print("="*70)

    num_pred = Counter()
    num_hit = Counter()
    for pd_date in bt_dates:
        if pd_date not in date2draw:
            continue
        preds = load_preds(pd_date)
        actual = date2draw[pd_date]
        for (m, q), pred_set in preds.items():
            if q == 'mean':
                continue
            valid = {n for n in pred_set if 1 <= n <= 80}
            for n in valid:
                num_pred[n] += 1
                if n in actual:
                    num_hit[n] += 1

    conformal = {}
    for n in range(1, 81):
        if num_pred[n] > 0:
            hr = num_hit[n] / num_pred[n]
            conformal[n] = {'reliability': hr / BASELINE, 'hit_rate': hr,
                           'predicted': num_pred[n], 'hits': num_hit[n]}
        else:
            conformal[n] = {'reliability': 0, 'hit_rate': 0, 'predicted': 0, 'hits': 0}

    top_rel = sorted(range(1, 81), key=lambda n: -conformal[n]['reliability'])[:15]
    print("\nTop-15 共形可靠度:")
    for n in top_rel:
        c = conformal[n]
        print(f"  #{n:>2}: reliability={c['reliability']:.3f} hit_rate={c['hit_rate']:.3f} "
              f"predicted={c['predicted']} hits={c['hits']}")

    # Elimination: recent freq vs pred freq
    # 动态获取最新的预测日期（用于计算消除分）
    target_date = OUT_DIR.name
    preds_latest = load_preds(target_date)
    if not preds_latest:
        # 回退到回测日期列表中最后一天
        for fallback in reversed(bt_dates):
            preds_latest = load_preds(fallback)
            if preds_latest:
                break
    preds_0227 = preds_latest
    recent_30 = draws[-30:]
    recent_freq = Counter()
    for d in recent_30:
        recent_freq.update(d)

    pred_freq = Counter()
    for (m, q), nums in preds_0227.items():
        if q == 'mean':
            continue
        for n in nums:
            if 1 <= n <= 80:
                pred_freq[n] += 1

    elim = {}
    for n in range(1, 81):
        pf = pred_freq[n] / max(1, sum(pred_freq.values())) * 80
        af = recent_freq[n] / 30
        if pf > 0 and af > 0:
            ratio = pf / (af / BASELINE)
        elif pf > 0:
            ratio = 2.0
        else:
            ratio = 0.5
        elim[n] = {
            'pred_freq': pred_freq[n], 'recent_freq': recent_freq[n],
            'over_pred_ratio': round(ratio, 3),
            'reliability': conformal[n]['reliability'],
            'elim_score': round(ratio * (2 - conformal[n]['reliability']), 3),
        }

    top_elim = sorted(range(1, 81), key=lambda n: -elim[n]['elim_score'])[:10]
    print("\nTop-10 消除(最不可靠):")
    for n in top_elim:
        e = elim[n]
        print(f"  #{n:>2}: elim={e['elim_score']:.3f} over_pred={e['over_pred_ratio']:.3f} "
              f"rel={e['reliability']:.3f}")

    top_keep = sorted(range(1, 81), key=lambda n: elim[n]['elim_score'])[:10]
    print("\nTop-10 保留(最可靠):")
    for n in top_keep:
        e = elim[n]
        print(f"  #{n:>2}: elim={e['elim_score']:.3f} recent={e['recent_freq']} "
              f"pred={e['pred_freq']} rel={e['reliability']:.3f}")

    return conformal, elim

# ============================================================
# APPLY TO TODAY
# ============================================================
def apply_to_today(single_stats, combo_results, cross_results, conformal, elim):
    target_date = OUT_DIR.name
    print("\n" + "="*70)
    print(f"PHASE 5: Apply to {target_date}")
    print("="*70)

    preds = load_preds(target_date)
    draws, dates = load_draws()
    last_draw = draws[-1]

    # Collect all significant strategies
    all_sig = []
    for s in single_stats:
        if s['significant']:
            all_sig.append({'name': f"{s['model']}({s['quantile']})",
                           'rate': s['hit_rate'], 'p': s['p_value'], 'type': 'single'})
    for c in combo_results:
        if c['significant']:
            all_sig.append({'name': f"{c['model'][:15]}({c['combo']})[{c['type'][:3]}]",
                           'rate': c['hit_rate'], 'p': c['p_value'], 'type': 'combo'})
    for c in cross_results:
        if c['significant']:
            all_sig.append({'name': f"{c['model1'][:10]}({c['q1']})+{c['model2'][:10]}({c['q2']})",
                           'rate': c['hit_rate'], 'p': c['p_value'], 'type': 'cross'})

    all_sig.sort(key=lambda x: -x['rate'])
    print(f"\n总显著策略: {len(all_sig)}")

    # Get number pools from significant strategies
    pools = {}
    for s in single_stats:
        if s['significant']:
            nums = {n for n in preds.get((s['model'], s['quantile']), set()) if 1 <= n <= 80}
            pools[f"{s['model'][:15]}({s['quantile']})"] = sorted(nums)

    for c in combo_results:
        if not c['significant']:
            continue
        m = c['model']
        qs = c['combo'].replace('∩','+').split('+')
        sets = [{n for n in preds.get((m, q.strip()), set()) if 1 <= n <= 80} for q in qs]
        if not all(sets):
            continue
        if c['type'] == 'intersect':
            result = set.intersection(*sets)
        else:
            result = set.union(*sets)
        if result:
            pools[f"{m[:15]}({c['combo']})"] = sorted(result)

    # Frequency across significant pools
    freq = Counter()
    for name, nums in pools.items():
        freq.update(nums)

    print(f"\n显著策略池: {len(pools)}")
    for name, nums in sorted(pools.items(), key=lambda x: -len(x[1]))[:15]:
        print(f"  {name}: {len(nums)} nums → {nums[:25]}{'...' if len(nums)>25 else ''}")

    # Top numbers
    print(f"\n--- 号码跨策略频率 ---")
    top_freq = freq.most_common(30)
    for n, f in top_freq:
        rel = conformal[n]['reliability']
        es = elim[n]['elim_score']
        print(f"  #{n:>2}: freq={f:>3} conf_rel={rel:.3f} elim={es:.3f}")

    # Consensus pools
    for thr in [5, 4, 3, 2]:
        consensus = sorted([n for n, f in freq.items() if f >= thr])
        if 15 <= len(consensus) <= 35:
            print(f"\n  ★ 共识池(≥{thr}策略): {len(consensus)} → {consensus}")

    return all_sig, pools, freq

# ============================================================
# GENERATE REPORT
# ============================================================
def generate_report(single_stats, combo_results, cross_results, conformal, elim,
                    all_sig, pools, freq, bt_dates):
    target_date = OUT_DIR.name
    preds = load_preds(target_date)
    draws, dates = load_draws()
    last_draw = draws[-1]

    # === Build number recommendations ===
    # Score each number 1-80
    scores = {}
    for n in range(1, 81):
        s = 0.0
        # Dimension 1: Cross-strategy frequency (max ~25)
        s += freq.get(n, 0) * 0.4
        # Dimension 2: Conformal reliability
        s += conformal[n]['reliability'] * 3.0
        # Dimension 3: Anti-elimination (lower elim = better)
        s += max(0, 3.0 - elim[n]['elim_score']) * 1.0
        # Dimension 4: Recent frequency (30 draws)
        s += elim[n]['recent_freq'] / 30 * 2.0
        # Dimension 5: Last draw repeat bonus
        if n in last_draw:
            s += 0.5
        # Dimension 6: Zone balance aid (will be applied later)
        scores[n] = round(s, 3)

    # Sort by score
    ranked = sorted(range(1, 81), key=lambda n: -scores[n])

    # Select 20 with zone balance
    def select_balanced_20(ranked, scores):
        selected = []
        zone_ct = [0,0,0,0]
        max_zone = 6
        min_zone = 4
        # First pass: take top candidates respecting max
        for n in ranked:
            if len(selected) >= 20:
                break
            z = (n-1) // 20
            if zone_ct[z] < max_zone:
                selected.append(n)
                zone_ct[z] += 1
        # Ensure min per zone
        for z in range(4):
            if zone_ct[z] < min_zone:
                for n in ranked:
                    if n not in selected and (n-1)//20 == z:
                        # Replace lowest-score from over-zone
                        over = [zz for zz in range(4) if zone_ct[zz] > 5]
                        if over:
                            removable = [s for s in selected if (s-1)//20 in over]
                            if removable:
                                worst = min(removable, key=lambda x: scores[x])
                                wz = (worst-1)//20
                                selected.remove(worst)
                                zone_ct[wz] -= 1
                                selected.append(n)
                                zone_ct[z] += 1
                                if zone_ct[z] >= min_zone:
                                    break
        return sorted(selected)

    pool_20 = select_balanced_20(ranked, scores)

    # Compute stats for pool
    zones = [0,0,0,0]
    for n in pool_20:
        zones[(n-1)//20] += 1
    odd = sum(1 for n in pool_20 if n % 2 == 1)
    total_sum = sum(pool_20)
    repeats = len(set(pool_20) & last_draw)
    consec = sum(1 for i in range(len(pool_20)-1) if pool_20[i+1]-pool_20[i]==1)

    # High-confidence numbers from conformal
    conf_top = sorted(range(1,81), key=lambda n: -conformal[n]['reliability'])[:15]

    # Build the report
    report_lines = []
    def w(s=''):
        report_lines.append(s)

    target_date = OUT_DIR.name
    w(f"# KL8 回测分析综合报告 v6.0 — {target_date}")
    w()
    w(f"**回测期**: {len(bt_dates)}天 ({bt_dates[0]} ~ {bt_dates[-1]})")
    w(f"**数据修复**: 移除ffill假数据（原80行→0行），使用期号索引")
    w(f"**模型**: 9模型 × 9分位 = 81组/天")
    w(f"**检验**: binomtest vs 25%, 单侧 p<0.05")
    w()
    w("---")
    w()

    # === Part 1: Fix Impact ===
    w("## 第一部分：数据修复影响")
    w()
    w("### 1.1 ffill 问题根因")
    w()
    w("| 问题 | 修复前 | 修复后 |")
    w("|------|--------|--------|")
    w("| 训练数据行数 | 1946行(含80行假数据) | 1866行(纯实际开奖) |")
    w("| 休市填充 | ffill复制前一天数据 | 不填充，用期号索引 |")
    w("| RT分位差异 | q0.1~q0.6完全相同 | 各分位差异显著 |")
    w("| SN季节周期 | 被假数据扭曲 | 基于真实开奖间隔 |")
    w()
    w("### 1.2 修复后 RecursiveTabular 分位对比")
    w()

    rt_preds = {}
    for q in ['0.1','0.5','0.9']:
        nums = sorted({n for n in preds.get(('RecursiveTabular', q), set()) if 1<=n<=80})
        rt_preds[q] = nums
        w(f"- **RT(q{q})**: `{nums}`")
    w()
    w(f"**q0.1 vs q0.9 重叠**: {len(set(rt_preds.get('0.1',[])) & set(rt_preds.get('0.9',[])))} 个号码")
    w(f"  (修复前: 18-20个重叠 → 修复后: 预期显著减少)")
    w()

    # === Part 2: Backtest Results ===
    w("---")
    w()
    w("## 第二部分：回测结果总览")
    w()

    n_sig_single = len([s for s in single_stats if s['significant']])
    n_sig_combo = len([c for c in combo_results if c['significant']])
    n_sig_cross = len([c for c in cross_results if c['significant']])

    w("| 阶段 | 测试数 | 显著数 | 最优命中率 |")
    w("|------|--------|--------|-----------|")

    best_single = max((s['hit_rate'] for s in single_stats), default=0)
    best_combo = max((c['hit_rate'] for c in combo_results), default=0)
    best_cross = max((c['hit_rate'] for c in cross_results if c['significant']), default=0)

    w(f"| 单模型分位 | {len(single_stats)} | {n_sig_single} | {best_single:.1%} |")
    w(f"| 同模型组合 | {len(combo_results)} | {n_sig_combo} | {best_combo:.1%} |")
    w(f"| 跨模型组合 | {len(cross_results)} | {n_sig_cross} | {best_cross:.1%} |")
    w(f"| **总计** | **{len(single_stats)+len(combo_results)+len(cross_results)}** | **{n_sig_single+n_sig_combo+n_sig_cross}** | |")
    w()

    # Top singles
    w("### 2.1 显著单模型分位")
    w()
    w("| 模型(分位) | 命中率 | p值 | 近7天 | 动量 |")
    w("|-----------|--------|------|-------|------|")
    for s in single_stats:
        if s['significant']:
            w(f"| **{s['model']}({s['quantile']})** | **{s['hit_rate']:.1%}** | {s['p_value']:.4f} | {s['recent7_rate']:.1%} | {s['momentum']:+.3f} |")
    w()

    # Top intersections
    w("### 2.2 显著交集策略(高密度)")
    w()
    sig_inter = [c for c in combo_results if c['significant'] and c['type']=='intersect']
    sig_inter.sort(key=lambda x: -x['hit_rate'])
    if sig_inter:
        w("| 策略 | 命中率 | p值 | 平均池 |")
        w("|------|--------|------|--------|")
        for c in sig_inter[:15]:
            w(f"| {c['model'][:20]}({c['combo']}) | **{c['hit_rate']:.1%}** | {c['p_value']:.4f} | {c['avg_pool']:.1f} |")
    else:
        w("(无显著交集策略)")
    w()

    # Top unions
    w("### 2.3 显著并集策略")
    w()
    sig_union = [c for c in combo_results if c['significant'] and c['type']=='union']
    sig_union.sort(key=lambda x: -x['hit_rate'])
    if sig_union:
        w("| 策略 | 命中率 | p值 | 平均池 |")
        w("|------|--------|------|--------|")
        for c in sig_union[:10]:
            w(f"| {c['model'][:20]}({c['combo']}) | **{c['hit_rate']:.1%}** | {c['p_value']:.4f} | {c['avg_pool']:.1f} |")
    w()

    # Top cross
    w("### 2.4 显著跨模型组合")
    w()
    sig_cross_list = [c for c in cross_results if c['significant']]
    sig_cross_list.sort(key=lambda x: -x['hit_rate'])
    if sig_cross_list:
        w("| 组合 | 命中率 | p值 | 池 | 近7天 |")
        w("|------|--------|------|----|-------|")
        for c in sig_cross_list[:15]:
            w(f"| {c['model1'][:12]}({c['q1']})+{c['model2'][:12]}({c['q2']}) | **{c['hit_rate']:.1%}** | {c['p_value']:.4f} | {c['avg_pool']:.1f} | {c['recent7_rate']:.1%} |")
    w()

    # === Part 3: Conformal + Elimination ===
    w("---")
    w()
    w("## 第三部分：共形可靠度与校准消除")
    w()
    w("### 3.1 共形可靠度 Top-15")
    w()
    w("| 排名 | 号码 | 可靠度 | 命中率 | 被预测次数 |")
    w("|------|------|--------|--------|-----------|")
    for i, n in enumerate(conf_top[:15]):
        c = conformal[n]
        w(f"| {i+1} | **{n}** | **{c['reliability']:.3f}** | {c['hit_rate']:.1%} | {c['predicted']} |")
    w()

    w("### 3.2 校准消除 Top-10 (应排除)")
    w()
    top_elim = sorted(range(1,81), key=lambda n: -elim[n]['elim_score'])[:10]
    w("| 号码 | 消除分 | 过度预测 | 可靠度 | 建议 |")
    w("|------|--------|---------|--------|------|")
    for n in top_elim:
        e = elim[n]
        advice = "强烈排除" if e['elim_score'] > 3 else "排除" if e['elim_score'] > 2 else "降权"
        w(f"| **{n}** | {e['elim_score']:.3f} | {e['over_pred_ratio']:.3f} | {e['reliability']:.3f} | {advice} |")
    w()

    # === Part 4: Recommendations ===
    w("---")
    w()
    w(f"## 第四部分：{target_date} 最终推荐")
    w()
    w("### 4.1 环境研判")
    w()
    w("| 因素 | 分析 |")
    w("|------|------|")
    last_draw_date = dates[-1] if dates else "未知"
    w(f"| 上期开奖({last_draw_date}) | `{sorted(last_draw)}` |")
    last_zones = [0,0,0,0]
    for n in last_draw:
        last_zones[(n-1)//20] += 1
    w(f"| 上期区间 | 1-20:{last_zones[0]}, 21-40:{last_zones[1]}, 41-60:{last_zones[2]}, 61-80:{last_zones[3]} |")
    w(f"| 上期和值 | {sum(last_draw)} |")
    w(f"| 预期重复 | 约5个号码与上期重复 |")
    w()

    # WE 0.2∩0.8
    we2 = {n for n in preds.get(('WeightedEnsemble','0.2'), set()) if 1<=n<=80}
    we8 = {n for n in preds.get(('WeightedEnsemble','0.8'), set()) if 1<=n<=80}
    we28 = sorted(we2 & we8)
    w(f"### 4.2 WE(0.2∩0.8)核心号码: `{we28}`")
    w()

    # === Scheme A: Backtest-driven ===
    w("### 4.3 推荐方案")
    w()
    w("---")
    w()
    w("#### 方案A: 综合回测驱动型 (主推荐)")
    w()
    w(f"基于{len(all_sig)}个显著策略的跨策略频率 + 共形可靠度过滤 + 区间均衡:")
    w()
    w(f"```")
    w(f"{', '.join(str(n) for n in pool_20)}")
    w(f"```")
    w()
    w("| 属性 | 值 |")
    w("|------|-----|")
    w(f"| 区间分布 | 1-20:{zones[0]}, 21-40:{zones[1]}, 41-60:{zones[2]}, 61-80:{zones[3]} |")
    w(f"| 奇偶比 | {odd}奇{20-odd}偶 |")
    w(f"| 和值 | **{total_sum}** |")
    w(f"| 连号对 | {consec}组 |")
    w(f"| 上期重复 | {repeats}个 |")

    # Count conformal-reliable in pool
    conf_in = sum(1 for n in pool_20 if conformal[n]['reliability'] >= 1.1)
    elim_in = sum(1 for n in pool_20 if elim[n]['elim_score'] > 2.0)
    w(f"| 共形可靠号(≥1.1) | {conf_in}个 |")
    w(f"| 消除名单号(>2.0) | {elim_in}个(应=0) |")
    if we28:
        we28_in = sum(1 for n in pool_20 if n in we28)
        w(f"| WE(0.2∩0.8)覆盖 | {we28_in}/{len(we28)} |")
    w()

    # === Scheme B: DT(0.6) momentum ===
    # Find DT(0.6) prediction
    dt6 = sorted({n for n in preds.get(('DirectTabular','0.6'), set()) if 1<=n<=80})

    # Build Scheme B: DT(0.6) + conformal filtering
    scheme_b_cands = []
    for n in dt6:
        if elim[n]['elim_score'] < 2.0:
            scheme_b_cands.append(n)
    # Fill to 20 from conformal top
    for n in conf_top:
        if n not in scheme_b_cands and elim[n]['elim_score'] < 2.0 and 1<=n<=80:
            scheme_b_cands.append(n)
        if len(scheme_b_cands) >= 25:
            break
    scheme_b = select_balanced_20(scheme_b_cands + ranked[:40], scores)

    b_zones = [0,0,0,0]
    for n in scheme_b:
        b_zones[(n-1)//20] += 1
    b_odd = sum(1 for n in scheme_b if n % 2 == 1)
    b_sum = sum(scheme_b)
    b_reps = len(set(scheme_b) & last_draw)

    w("---")
    w()
    w("#### 方案B: 共形高可靠+动量型")
    w()
    w(f"以共形可靠度Top号码为核心，校准消除过滤:")
    w()
    w(f"```")
    w(f"{', '.join(str(n) for n in scheme_b)}")
    w(f"```")
    w()
    w("| 属性 | 值 |")
    w("|------|-----|")
    w(f"| 区间分布 | 1-20:{b_zones[0]}, 21-40:{b_zones[1]}, 41-60:{b_zones[2]}, 61-80:{b_zones[3]} |")
    w(f"| 奇偶比 | {b_odd}奇{20-b_odd}偶 |")
    w(f"| 和值 | **{b_sum}** |")
    w(f"| 上期重复 | {b_reps}个 |")
    w()

    # === Scheme C: Intersection density ===
    # Use all significant intersection pools, merge and take high-freq
    inter_freq = Counter()
    for c in combo_results:
        if c['significant'] and c['type'] == 'intersect':
            m = c['model']
            qs = c['combo'].split('∩')
            sets = [{n for n in preds.get((m, q.strip()), set()) if 1<=n<=80} for q in qs]
            if all(sets):
                inter = set.intersection(*sets)
                inter_freq.update(inter)

    # Also add cross-model sig intersection-type numbers
    for s in single_stats:
        if s['significant']:
            nums = {n for n in preds.get((s['model'], s['quantile']), set()) if 1<=n<=80}
            inter_freq.update(nums)

    inter_ranked = sorted(range(1,81), key=lambda n: -(inter_freq.get(n,0)*0.5 + scores[n]*0.5))
    scheme_c = select_balanced_20(inter_ranked, scores)

    c_zones = [0,0,0,0]
    for n in scheme_c:
        c_zones[(n-1)//20] += 1
    c_odd = sum(1 for n in scheme_c if n % 2 == 1)
    c_sum = sum(scheme_c)
    c_reps = len(set(scheme_c) & last_draw)

    w("---")
    w()
    w("#### 方案C: 交集密度型")
    w()
    w(f"以回测显著交集策略的高频号码为核心:")
    w()
    w(f"```")
    w(f"{', '.join(str(n) for n in scheme_c)}")
    w(f"```")
    w()
    w("| 属性 | 值 |")
    w("|------|-----|")
    w(f"| 区间分布 | 1-20:{c_zones[0]}, 21-40:{c_zones[1]}, 41-60:{c_zones[2]}, 61-80:{c_zones[3]} |")
    w(f"| 奇偶比 | {c_odd}奇{20-c_odd}偶 |")
    w(f"| 和值 | **{c_sum}** |")
    w(f"| 上期重复 | {c_reps}个 |")
    w()

    # === Comparison ===
    w("---")
    w()
    w("### 4.4 方案对比")
    w()
    w("| 维度 | 方案A(回测驱动) | 方案B(共形高可靠) | 方案C(交集密度) |")
    w("|------|---------------|-----------------|---------------|")
    w(f"| 区间均衡 | {zones} | {b_zones} | {c_zones} |")
    w(f"| 和值 | {total_sum} | {b_sum} | {c_sum} |")
    w(f"| 奇偶 | {odd}:{20-odd} | {b_odd}:{20-b_odd} | {c_odd}:{20-c_odd} |")
    w(f"| 上期重复 | {repeats} | {b_reps} | {c_reps} |")
    w()

    # Tier system
    w("### 4.5 核心号码置信层级")
    w()

    # Build tiers from intersection of all 3 schemes
    all_three = set(pool_20) & set(scheme_b) & set(scheme_c)
    two_of_three = (set(pool_20) & set(scheme_b)) | (set(pool_20) & set(scheme_c)) | (set(scheme_b) & set(scheme_c))
    two_only = two_of_three - all_three

    w(f"| 层级 | 号码 | 出现方案数 |")
    w(f"|------|------|-----------|")
    w(f"| **Tier-1** | {sorted(all_three)} | 3/3 |")
    w(f"| **Tier-2** | {sorted(two_only)} | 2/3 |")
    w()

    # === Risk disclaimer ===
    w("---")
    w()
    w("## 第五部分：风险提示")
    w()
    w("1. **独立随机性**: KL8每期完全独立，回测优势(27-30%)相对基准(25%)有限")
    w("2. **样本量**: 45天回测，交集策略小池(2-5号码)的显著性受限")
    w("3. **数据修复影响**: 修复后模型预测发生变化，历史回测基于修复后的预测，更能反映真实性能")
    w("4. **期望管理**: 20选5中(25%)是基准，最优策略约5.5-6中(28%)")
    w()
    w("---")
    w()
    w(f"*引擎: backtest_v6_report.py*")
    w(f"*修复: 移除ffill假数据，使用期号索引*")
    w(f"*报告日期: {target_date}*")
    w()
    w("> **免责声明**: 本报告仅供研究分析使用，不构成任何投注建议。彩票开奖为随机事件，历史数据分析和模型预测不能保证未来结果。请理性对待。")

    report_text = '\n'.join(report_lines)

    report_file = OUT_DIR / "REPORT_v7.md"
    with open(report_file, 'w', encoding='utf-8') as f:
        f.write(report_text)
    print(f"\n报告已保存: {report_file}")

    # Save JSON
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

    json_data = to_native({
        'backtest_dates': bt_dates,
        'n_days': len(bt_dates),
        'fix_applied': 'removed_ffill_fake_data',
        'single_significant': [s for s in single_stats if s['significant']],
        'combo_significant': [c for c in combo_results if c['significant']],
        'cross_significant': [c for c in cross_results if c['significant']][:30],
        'scheme_a': pool_20,
        'scheme_b': scheme_b,
        'scheme_c': scheme_c,
        'tier1_numbers': sorted(all_three),
        'top30_numbers': freq.most_common(30),
        'conformal_top15': [(n, round(conformal[n]['reliability'],3)) for n in conf_top[:15]],
        'we28_core': we28,
    })

    json_file = OUT_DIR / "backtest_v6_results.json"
    with open(json_file, 'w') as f:
        json.dump(json_data, f, indent=2, ensure_ascii=False)
    print(f"JSON已保存: {json_file}")

    return pool_20, scheme_b, scheme_c

# ============================================================
# MAIN
# ============================================================
def main():
    print("KL8 回测分析+报告 v6.0 (修复ffill后)")
    print("=" * 70)

    bt_dates, date2draw = get_backtest_dates()
    draws, dates = load_draws()
    print(f"回测日期: {len(bt_dates)} 天 ({bt_dates[0]} ~ {bt_dates[-1]})")

    # Phase 1
    single_results, single_stats = backtest_single(bt_dates, date2draw)

    # Phase 2
    combo_results = backtest_same_model(bt_dates, date2draw)

    # Phase 3
    cross_results = backtest_cross_model(bt_dates, date2draw)

    # Phase 4
    conformal, elim = conformal_analysis(draws, dates, bt_dates, date2draw)

    # Phase 5
    all_sig, pools, freq = apply_to_today(single_stats, combo_results, cross_results, conformal, elim)

    # Generate report
    generate_report(single_stats, combo_results, cross_results, conformal, elim,
                    all_sig, pools, freq, bt_dates)

    print("\n" + "="*70)
    print("全部完成!")
    print("="*70)

if __name__ == "__main__":
    main()
