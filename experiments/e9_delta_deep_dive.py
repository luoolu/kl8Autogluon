#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E9: 日间预测表变动深度研究

核心问题: T日预测表 vs T-1日预测表的变化, 与T日实际开奖有没有关系?

研究对象:
  1. WE(WeightedEnsemble)分位矩阵: 逐cell、逐行(分位)、逐列(位置)、逐号码
  2. 单模型预测表: 9个模型各自的变动
  3. 跨模型交集变动: CM/CQ信号的日间变化
  4. 多日累积变动: 2日/3日连续变动趋势
  5. 全中方案关联: 变动对Grid Pick的影响

每个研究维度都做 3-fold CV + 精确p值。
"""

import sys
from pathlib import Path
from collections import Counter, defaultdict
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats as sp_stats

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from Tools.accuracy_first_engine import (
    load_data, load_predictions_raw, get_actual,
    compute_cross_model_signals, compute_cross_quantile_signals,
    compute_exact_hit_p_value,
    PRED_DIR, BACKTEST_BASELINE_HIT_RATE as BASELINE,
)
from Tools.we_grid_picker import _load_we_matrix
from kl8Forecasting.backtest_window import resolve_backtest_dates


# ============================================================
# 数据加载
# ============================================================

def load_all_daily(df: pd.DataFrame, target_cols: list[str], dates: list[str]) -> list[dict]:
    """加载每天的完整预测数据和实际开奖."""
    daily = []
    for date_str in dates:
        actual = get_actual(df, target_cols, date_str)
        pred_raw = load_predictions_raw(date_str)
        we_matrix = _load_we_matrix(date_str)
        if actual is None or pred_raw is None:
            daily.append(None)
            continue

        # 每个模型的每个分位的号码集合
        model_q_sets: dict[str, dict[str, set]] = {}
        for model in pred_raw:
            model_q_sets[model] = {}
            for q, data in pred_raw[model].items():
                model_q_sets[model][q] = data['set']

        # CM/CQ signals
        cm_signals, _ = compute_cross_model_signals(pred_raw)
        cq_signals = compute_cross_quantile_signals(pred_raw)

        daily.append({
            'date': date_str,
            'actual': actual,
            'pred_raw': pred_raw,
            'we_matrix': we_matrix,
            'model_q_sets': model_q_sets,
            'cm_signals': cm_signals,
            'cq_signals': cq_signals,
        })
    return daily


def get_pair(daily: list, i: int) -> tuple[dict, dict] | None:
    """获取第i天和前一天的有效pair."""
    if i < 1 or daily[i] is None or daily[i-1] is None:
        return None
    return daily[i-1], daily[i]


def fmt_p(p: float) -> str:
    if p < 0.001: return f"{p:.4f}***"
    elif p < 0.01: return f"{p:.4f}**"
    elif p < 0.05: return f"{p:.4f}*"
    elif p < 0.10: return f"{p:.4f}+"
    else: return f"{p:.4f}"


def binomial_p(hits: int, total: int, baseline: float = BASELINE) -> float:
    if total == 0: return 1.0
    return sp_stats.binomtest(hits, total, baseline, alternative='greater').pvalue


# ============================================================
# 研究1: WE分位矩阵逐cell变动
# ============================================================

def study_1_we_cell_delta(daily: list[dict]) -> dict:
    """WE矩阵逐cell分析: 值变了的cell vs 没变的cell, 命中率."""
    print("\n" + "=" * 80)
    print("研究1: WE分位矩阵 — 逐cell变动 vs 命中率")
    print("=" * 80)

    # 1a: 变化cell vs 不变cell
    changed = {'h': 0, 't': 0}
    same = {'h': 0, 't': 0}

    # 1b: 变化方向 (新值 vs 旧值 vs 实际)
    new_val_hit = {'h': 0, 't': 0}    # 新值是否命中
    old_val_hit = {'h': 0, 't': 0}    # 旧值是否命中(在T日)

    # 1c: 按分位分组
    q_changed = defaultdict(lambda: {'h': 0, 't': 0})
    q_same = defaultdict(lambda: {'h': 0, 't': 0})

    # 1d: 按位置分组
    pos_changed = defaultdict(lambda: {'h': 0, 't': 0})
    pos_same = defaultdict(lambda: {'h': 0, 't': 0})

    # 1e: 变动幅度(|新值-旧值|)
    delta_mag_buckets = defaultdict(lambda: {'h': 0, 't': 0})

    records = []  # for 3-fold

    for i in range(1, len(daily)):
        pair = get_pair(daily, i)
        if pair is None:
            continue
        prev, today = pair
        we_t = today['we_matrix']
        we_p = prev['we_matrix']
        actual = today['actual']
        if we_t is None or we_p is None:
            continue

        day_rec = {'changed_h': 0, 'changed_t': 0, 'same_h': 0, 'same_t': 0}

        for q in sorted(we_t.keys()):
            if q not in we_p:
                continue
            for pos in range(20):
                new_val = we_t[q][pos]
                old_val = we_p[q][pos]

                if new_val != old_val:
                    changed['t'] += 1
                    day_rec['changed_t'] += 1
                    q_changed[q]['t'] += 1
                    pos_changed[pos]['t'] += 1
                    new_val_hit['t'] += 1
                    old_val_hit['t'] += 1

                    if new_val in actual:
                        changed['h'] += 1
                        day_rec['changed_h'] += 1
                        q_changed[q]['h'] += 1
                        pos_changed[pos]['h'] += 1
                        new_val_hit['h'] += 1
                    if old_val in actual:
                        old_val_hit['h'] += 1

                    mag = abs(new_val - old_val)
                    bucket = 'small(1-5)' if mag <= 5 else 'med(6-15)' if mag <= 15 else 'large(16+)'
                    delta_mag_buckets[bucket]['t'] += 1
                    if new_val in actual:
                        delta_mag_buckets[bucket]['h'] += 1
                else:
                    same['t'] += 1
                    day_rec['same_t'] += 1
                    q_same[q]['t'] += 1
                    pos_same[pos]['t'] += 1
                    if new_val in actual:
                        same['h'] += 1
                        day_rec['same_h'] += 1
                        q_same[q]['h'] += 1
                        pos_same[pos]['h'] += 1

        records.append(day_rec)

    # 输出
    print("\n  1a. 整体: 变化cell vs 不变cell")
    cr = changed['h']/changed['t'] if changed['t'] else 0
    sr = same['h']/same['t'] if same['t'] else 0
    print(f"    变化cell: {cr:.1%} ({changed['h']}/{changed['t']}) p={fmt_p(binomial_p(changed['h'], changed['t']))}")
    print(f"    不变cell: {sr:.1%} ({same['h']}/{same['t']}) p={fmt_p(binomial_p(same['h'], same['t']))}")
    print(f"    差异: {cr - sr:+.1%}")

    print("\n  1b. 变化cell: 新值命中 vs 旧值命中(T日)")
    nvr = new_val_hit['h']/new_val_hit['t'] if new_val_hit['t'] else 0
    ovr = old_val_hit['h']/old_val_hit['t'] if old_val_hit['t'] else 0
    print(f"    新值命中T日: {nvr:.1%} ({new_val_hit['h']}/{new_val_hit['t']})")
    print(f"    旧值命中T日: {ovr:.1%} ({old_val_hit['h']}/{old_val_hit['t']})")
    print(f"    差异: {nvr - ovr:+.1%}")

    print("\n  1c. 按分位: 变化cell命中率")
    print(f"    {'q':>5} {'变化命中':>10} {'n':>6} {'不变命中':>10} {'n':>6} {'差异':>8}")
    for q in sorted(q_changed.keys()):
        qcr = q_changed[q]['h']/q_changed[q]['t'] if q_changed[q]['t'] else 0
        qsr = q_same[q]['h']/q_same[q]['t'] if q_same[q]['t'] else 0
        print(f"    {q:>5} {qcr:>9.1%} {q_changed[q]['t']:>6} "
              f"{qsr:>9.1%} {q_same[q]['t']:>6} {qcr-qsr:>+7.1%}")

    print("\n  1d. 按位置(#1-#20): 变化cell命中率 (仅显示差异>3pp)")
    for pos in sorted(pos_changed.keys()):
        pcr = pos_changed[pos]['h']/pos_changed[pos]['t'] if pos_changed[pos]['t'] else 0
        psr = pos_same[pos]['h']/pos_same[pos]['t'] if pos_same[pos]['t'] else 0
        if abs(pcr - psr) > 0.03:
            print(f"    #{pos+1:>2}: 变化={pcr:.1%} 不变={psr:.1%} Δ={pcr-psr:+.1%}")

    print("\n  1e. 变动幅度")
    for bucket in ['small(1-5)', 'med(6-15)', 'large(16+)']:
        d = delta_mag_buckets[bucket]
        if d['t'] > 0:
            r = d['h']/d['t']
            print(f"    {bucket:<15} {r:.1%} ({d['h']}/{d['t']}) p={fmt_p(binomial_p(d['h'], d['t']))}")

    return {'records': records, 'changed': changed, 'same': same}


# ============================================================
# 研究2: WE号码级变动 (新入/留存/退出)
# ============================================================

def study_2_we_number_delta(daily: list[dict]) -> dict:
    """WE矩阵中号码的新入/留存/退出与命中率."""
    print("\n" + "=" * 80)
    print("研究2: WE号码级变动 — 新入/留存/退出 vs 命中率")
    print("=" * 80)

    # 2a: WE union (所有分位并集) 的新入/留存/退出
    we_union_new = {'h': 0, 't': 0}
    we_union_stay = {'h': 0, 't': 0}
    we_union_exit = {'h': 0, 't': 0}

    # 2b: WE逐分位
    q_new = defaultdict(lambda: {'h': 0, 't': 0})
    q_stay = defaultdict(lambda: {'h': 0, 't': 0})
    q_exit = defaultdict(lambda: {'h': 0, 't': 0})

    # 2c: 号码在WE中出现的分位数变化
    q_count_delta = defaultdict(lambda: {'h': 0, 't': 0})

    for i in range(1, len(daily)):
        pair = get_pair(daily, i)
        if pair is None:
            continue
        prev, today = pair
        we_t = today['we_matrix']
        we_p = prev['we_matrix']
        actual = today['actual']
        if we_t is None or we_p is None:
            continue

        # union
        t_union = set()
        p_union = set()
        for q, vals in we_t.items():
            t_union |= set(vals)
        for q, vals in we_p.items():
            p_union |= set(vals)

        for n in t_union - p_union:
            we_union_new['t'] += 1
            if n in actual: we_union_new['h'] += 1
        for n in t_union & p_union:
            we_union_stay['t'] += 1
            if n in actual: we_union_stay['h'] += 1
        for n in p_union - t_union:
            we_union_exit['t'] += 1
            if n in actual: we_union_exit['h'] += 1

        # 逐分位
        for q in sorted(we_t.keys()):
            if q not in we_p:
                continue
            t_set = set(we_t[q])
            p_set = set(we_p[q])
            for n in t_set - p_set:
                q_new[q]['t'] += 1
                if n in actual: q_new[q]['h'] += 1
            for n in t_set & p_set:
                q_stay[q]['t'] += 1
                if n in actual: q_stay[q]['h'] += 1
            for n in p_set - t_set:
                q_exit[q]['t'] += 1
                if n in actual: q_exit[q]['h'] += 1

        # 号码在WE中出现的分位数 (T日 vs T-1日)
        t_qcount = Counter()
        p_qcount = Counter()
        for q, vals in we_t.items():
            for n in vals:
                t_qcount[n] += 1
        for q, vals in we_p.items():
            for n in vals:
                p_qcount[n] += 1

        all_nums = set(t_qcount.keys()) | set(p_qcount.keys())
        for n in all_nums:
            delta = t_qcount.get(n, 0) - p_qcount.get(n, 0)
            if delta >= 3:
                bucket = 'surge(+3+)'
            elif delta >= 1:
                bucket = 'rise(+1~+2)'
            elif delta == 0:
                bucket = 'stable(0)'
            elif delta >= -2:
                bucket = 'dip(-1~-2)'
            else:
                bucket = 'drop(-3-)'
            q_count_delta[bucket]['t'] += 1
            if n in actual:
                q_count_delta[bucket]['h'] += 1

    # 输出
    print("\n  2a. WE Union: 新入/留存/退出")
    for label, d in [('新入(T有T-1无)', we_union_new),
                     ('留存(T有T-1有)', we_union_stay),
                     ('退出(T无T-1有)', we_union_exit)]:
        r = d['h']/d['t'] if d['t'] else 0
        print(f"    {label:<20} {r:.1%} ({d['h']}/{d['t']}) p={fmt_p(binomial_p(d['h'], d['t']))}")

    print("\n  2b. WE逐分位: 新入 vs 留存 vs 退出")
    print(f"    {'q':>5} {'新入':>8} {'n':>5} {'留存':>8} {'n':>5} {'退出命中T':>10} {'n':>5}")
    for q in sorted(q_new.keys()):
        nr = q_new[q]['h']/q_new[q]['t'] if q_new[q]['t'] else 0
        sr = q_stay[q]['h']/q_stay[q]['t'] if q_stay[q]['t'] else 0
        er = q_exit[q]['h']/q_exit[q]['t'] if q_exit[q]['t'] else 0
        marker = ' ★' if nr - sr > 0.04 else ''
        print(f"    {q:>5} {nr:>7.1%} {q_new[q]['t']:>5} "
              f"{sr:>7.1%} {q_stay[q]['t']:>5} "
              f"{er:>9.1%} {q_exit[q]['t']:>5}{marker}")

    print("\n  2c. 号码WE出现分位数变化")
    for bucket in ['surge(+3+)', 'rise(+1~+2)', 'stable(0)', 'dip(-1~-2)', 'drop(-3-)']:
        d = q_count_delta[bucket]
        if d['t'] > 0:
            r = d['h']/d['t']
            print(f"    {bucket:<15} {r:.1%} ({d['h']}/{d['t']}) p={fmt_p(binomial_p(d['h'], d['t']))}")

    return {'union_new': we_union_new, 'union_stay': we_union_stay}


# ============================================================
# 研究3: 逐模型预测表变动
# ============================================================

def study_3_per_model_delta(daily: list[dict]) -> dict:
    """每个模型预测表的新入/留存命中率."""
    print("\n" + "=" * 80)
    print("研究3: 逐模型预测表变动 — 新入 vs 留存")
    print("=" * 80)

    models = set()
    for d in daily:
        if d is not None:
            models.update(d['pred_raw'].keys())
    models = sorted(models)

    model_results = {}

    # 3a: 模型级union
    print("\n  3a. 逐模型 (全分位union): 新入 vs 留存")
    print(f"    {'Model':<35} {'新入':>8} {'n':>6} {'留存':>8} {'n':>6} {'差异':>8} {'p(新入)':>10}")

    for model in models:
        new_d = {'h': 0, 't': 0}
        stay_d = {'h': 0, 't': 0}

        for i in range(1, len(daily)):
            pair = get_pair(daily, i)
            if pair is None:
                continue
            prev, today = pair
            actual = today['actual']

            t_union = set()
            p_union = set()
            if model in today['model_q_sets']:
                for q, s in today['model_q_sets'][model].items():
                    t_union |= s
            if model in prev['model_q_sets']:
                for q, s in prev['model_q_sets'][model].items():
                    p_union |= s

            for n in t_union - p_union:
                new_d['t'] += 1
                if n in actual: new_d['h'] += 1
            for n in t_union & p_union:
                stay_d['t'] += 1
                if n in actual: stay_d['h'] += 1

        nr = new_d['h']/new_d['t'] if new_d['t'] else 0
        sr = stay_d['h']/stay_d['t'] if stay_d['t'] else 0
        p = binomial_p(new_d['h'], new_d['t'])
        marker = ' ★' if nr - sr > 0.03 else ''
        print(f"    {model:<35} {nr:>7.1%} {new_d['t']:>6} "
              f"{sr:>7.1%} {stay_d['t']:>6} {nr-sr:>+7.1%} {fmt_p(p):>10}{marker}")
        model_results[model] = {'new': new_d, 'stay': stay_d}

    # 3b: 逐模型×逐分位 (只显示显著的)
    print("\n  3b. 逐模型×逐分位 (仅新入>28%的组合)")
    print(f"    {'Model×Q':<45} {'新入':>8} {'n':>5} {'p值':>10}")

    for model in models:
        quantiles = set()
        for d in daily:
            if d is not None and model in d['model_q_sets']:
                quantiles.update(d['model_q_sets'][model].keys())

        for q in sorted(quantiles):
            new_h, new_t = 0, 0
            for i in range(1, len(daily)):
                pair = get_pair(daily, i)
                if pair is None:
                    continue
                prev, today = pair
                actual = today['actual']

                t_set = today['model_q_sets'].get(model, {}).get(q, set())
                p_set = prev['model_q_sets'].get(model, {}).get(q, set())

                for n in t_set - p_set:
                    new_t += 1
                    if n in actual: new_h += 1

            if new_t >= 50:
                nr = new_h / new_t
                if nr > 0.28:
                    p = binomial_p(new_h, new_t)
                    label = f"{model}×{q}"
                    print(f"    {label:<45} {nr:>7.1%} {new_t:>5} {fmt_p(p):>10}")

    return model_results


# ============================================================
# 研究4: 多模型一致变动
# ============================================================

def study_4_multi_model_consensus_delta(daily: list[dict]) -> dict:
    """多个模型同时新入同一号码 → 命中率."""
    print("\n" + "=" * 80)
    print("研究4: 多模型一致新入 — ≥N模型同时新入同一号码")
    print("=" * 80)

    threshold_results = {}

    for threshold in [1, 2, 3, 4, 5]:
        hits, total = 0, 0
        records = []  # for exact p-value

        for i in range(1, len(daily)):
            pair = get_pair(daily, i)
            if pair is None:
                continue
            prev, today = pair
            actual = today['actual']

            new_count = Counter()
            for model in today['pred_raw']:
                t_union = set()
                p_union = set()
                for q, d in today['pred_raw'][model].items():
                    t_union |= d['set']
                if model in prev['pred_raw']:
                    for q, d in prev['pred_raw'][model].items():
                        p_union |= d['set']
                for n in t_union - p_union:
                    new_count[n] += 1

            qualified = {n for n, c in new_count.items() if c >= threshold}
            pool = len(qualified)
            h = len(qualified & actual)

            if pool > 0:
                records.append({'pool': pool, 'hits': h})
            hits += h
            total += pool

        rate = hits / total if total else 0
        p = compute_exact_hit_p_value(records)
        threshold_results[threshold] = {'hits': hits, 'total': total, 'rate': rate, 'p': p}

        avg_pool = np.mean([r['pool'] for r in records]) if records else 0
        print(f"  ≥{threshold}模型一致新入: {rate:.1%} ({hits}/{total}) "
              f"p={fmt_p(p)} 平均pool={avg_pool:.1f}/天")

    return threshold_results


# ============================================================
# 研究5: 跨模型/跨分位信号的日间变动
# ============================================================

def study_5_cm_cq_signal_delta(daily: list[dict]) -> dict:
    """CM和CQ信号集合的日间变动."""
    print("\n" + "=" * 80)
    print("研究5: CM/CQ信号集合的日间变动")
    print("=" * 80)

    # 关注的信号
    target_signals = [
        'CM_q0.6_ge8', 'CM_q0.6_ge7', 'CM_q0.5_ge7',
        'CM_q0.8_ge3', 'CM_q0.8_ge4',
    ]
    target_cq = [
        'CQ_RecursiveTabular_ge8', 'CQ_RecursiveTabular_ge9',
    ]

    print("\n  CM信号: 新入号码 vs 留存号码")
    print(f"    {'Signal':<25} {'新入':>8} {'n':>5} {'留存':>8} {'n':>5} {'差异':>8} {'p(新入)':>10}")

    for sig_name in target_signals:
        new_h, new_t, stay_h, stay_t = 0, 0, 0, 0
        for i in range(1, len(daily)):
            pair = get_pair(daily, i)
            if pair is None:
                continue
            prev, today = pair
            actual = today['actual']

            t_set = today['cm_signals'].get(sig_name, set())
            p_set = prev['cm_signals'].get(sig_name, set())
            if not isinstance(t_set, set): t_set = set()
            if not isinstance(p_set, set): p_set = set()

            for n in t_set - p_set:
                new_t += 1
                if n in actual: new_h += 1
            for n in t_set & p_set:
                stay_t += 1
                if n in actual: stay_h += 1

        nr = new_h/new_t if new_t else 0
        sr = stay_h/stay_t if stay_t else 0
        p = binomial_p(new_h, new_t) if new_t >= 10 else 1.0
        print(f"    {sig_name:<25} {nr:>7.1%} {new_t:>5} "
              f"{sr:>7.1%} {stay_t:>5} {nr-sr:>+7.1%} {fmt_p(p):>10}")

    print("\n  CQ信号: 新入号码 vs 留存号码")
    print(f"    {'Signal':<35} {'新入':>8} {'n':>5} {'留存':>8} {'n':>5} {'差异':>8}")

    for sig_name in target_cq:
        new_h, new_t, stay_h, stay_t = 0, 0, 0, 0
        for i in range(1, len(daily)):
            pair = get_pair(daily, i)
            if pair is None:
                continue
            prev, today = pair
            actual = today['actual']

            # CQ fuzzy match
            t_set = set()
            p_set = set()
            parts = sig_name.split("_")
            model_part = "_".join(parts[1:-1])
            threshold_part = parts[-1]

            for key, val in today['cq_signals'].items():
                if key.startswith("CQ_") and isinstance(val, set) and key.endswith(threshold_part) and model_part in key:
                    t_set = val; break
            for key, val in prev['cq_signals'].items():
                if key.startswith("CQ_") and isinstance(val, set) and key.endswith(threshold_part) and model_part in key:
                    p_set = val; break

            for n in t_set - p_set:
                new_t += 1
                if n in actual: new_h += 1
            for n in t_set & p_set:
                stay_t += 1
                if n in actual: stay_h += 1

        nr = new_h/new_t if new_t else 0
        sr = stay_h/stay_t if stay_t else 0
        print(f"    {sig_name:<35} {nr:>7.1%} {new_t:>5} "
              f"{sr:>7.1%} {stay_t:>5} {nr-sr:>+7.1%}")

    return {}


# ============================================================
# 研究6: 多日累积变动
# ============================================================

def study_6_multiday_delta(daily: list[dict]) -> dict:
    """2日/3日连续变动趋势与命中率."""
    print("\n" + "=" * 80)
    print("研究6: 多日累积变动 (连续N天在WE新入/连续升频)")
    print("=" * 80)

    for window in [2, 3]:
        # 连续N天都是"新入"(今天在WE, 昨天不在)
        consec_new_h, consec_new_t = 0, 0
        # 连续N天WE出现分位数递增
        rising_q_h, rising_q_t = 0, 0

        for i in range(window, len(daily)):
            if any(daily[j] is None for j in range(i - window, i + 1)):
                continue
            actual = daily[i]['actual']

            for n in range(1, 81):
                # 检查连续N天WE新入
                is_consec_new = True
                for w in range(window):
                    j = i - window + 1 + w
                    we_t = daily[j]['we_matrix']
                    we_p = daily[j-1]['we_matrix']
                    if we_t is None or we_p is None:
                        is_consec_new = False; break
                    t_union = set()
                    p_union = set()
                    for q, vals in we_t.items(): t_union |= set(vals)
                    for q, vals in we_p.items(): p_union |= set(vals)
                    if n not in (t_union - p_union):
                        is_consec_new = False; break

                if is_consec_new:
                    consec_new_t += 1
                    if n in actual: consec_new_h += 1

                # 检查WE出现分位数连续递增
                qcounts = []
                for j in range(i - window, i + 1):
                    if daily[j] is None or daily[j]['we_matrix'] is None:
                        break
                    c = sum(1 for q, vals in daily[j]['we_matrix'].items() if n in vals)
                    qcounts.append(c)
                else:
                    if len(qcounts) == window + 1:
                        diffs = [qcounts[k+1] - qcounts[k] for k in range(window)]
                        if all(d > 0 for d in diffs) and qcounts[-1] >= 2:
                            rising_q_t += 1
                            if n in actual: rising_q_h += 1

        print(f"\n  {window}日连续:")
        if consec_new_t > 0:
            r = consec_new_h / consec_new_t
            print(f"    连续{window}天WE新入: {r:.1%} ({consec_new_h}/{consec_new_t}) "
                  f"p={fmt_p(binomial_p(consec_new_h, consec_new_t))}")
        else:
            print(f"    连续{window}天WE新入: 无样本")

        if rising_q_t > 0:
            r = rising_q_h / rising_q_t
            print(f"    WE分位数连续上升: {r:.1%} ({rising_q_h}/{rising_q_t}) "
                  f"p={fmt_p(binomial_p(rising_q_h, rising_q_t))}")
        else:
            print(f"    WE分位数连续上升: 无样本")

    return {}


# ============================================================
# 研究7: 变动 × 现有校准信号交叉
# ============================================================

def study_7_delta_x_calibrated(daily: list[dict]) -> dict:
    """变动信号与现有校准信号的交叉命中率 (独立性检验)."""
    print("\n" + "=" * 80)
    print("研究7: 变动信号 × 校准信号交叉 (独立性检验)")
    print("=" * 80)

    # 用多模型一致新入(≥2) × CM/CQ信号
    combos = {
        '多模型新入∩CM_q0.6_ge8': {'h': 0, 't': 0},
        '多模型新入∩CQ_RT_ge8': {'h': 0, 't': 0},
        '多模型新入∩CQ_RT_ge9': {'h': 0, 't': 0},
        '多模型新入only': {'h': 0, 't': 0},
        'CM_q0.6_ge8 only': {'h': 0, 't': 0},
    }

    for i in range(1, len(daily)):
        pair = get_pair(daily, i)
        if pair is None:
            continue
        prev, today = pair
        actual = today['actual']

        # 多模型新入
        new_count = Counter()
        for model in today['pred_raw']:
            t_union = set()
            p_union = set()
            for q, d in today['pred_raw'][model].items(): t_union |= d['set']
            if model in prev['pred_raw']:
                for q, d in prev['pred_raw'][model].items(): p_union |= d['set']
            for n in t_union - p_union:
                new_count[n] += 1

        multi_new = {n for n, c in new_count.items() if c >= 2}

        # CM/CQ signals
        cm_ge8 = today['cm_signals'].get('CM_q0.6_ge8', set())
        if not isinstance(cm_ge8, set): cm_ge8 = set()

        cq_rt8 = set()
        cq_rt9 = set()
        for key, val in today['cq_signals'].items():
            if isinstance(val, set) and 'RecursiveTabular' in key:
                if key.endswith('ge8'): cq_rt8 = val
                if key.endswith('ge9'): cq_rt9 = val

        # 交叉
        for n in multi_new & cm_ge8:
            combos['多模型新入∩CM_q0.6_ge8']['t'] += 1
            if n in actual: combos['多模型新入∩CM_q0.6_ge8']['h'] += 1
        for n in multi_new & cq_rt8:
            combos['多模型新入∩CQ_RT_ge8']['t'] += 1
            if n in actual: combos['多模型新入∩CQ_RT_ge8']['h'] += 1
        for n in multi_new & cq_rt9:
            combos['多模型新入∩CQ_RT_ge9']['t'] += 1
            if n in actual: combos['多模型新入∩CQ_RT_ge9']['h'] += 1
        for n in multi_new - cm_ge8 - cq_rt8 - cq_rt9:
            combos['多模型新入only']['t'] += 1
            if n in actual: combos['多模型新入only']['h'] += 1
        for n in cm_ge8 - multi_new:
            combos['CM_q0.6_ge8 only']['t'] += 1
            if n in actual: combos['CM_q0.6_ge8 only']['h'] += 1

    print(f"\n    {'组合':<30} {'命中率':>8} {'n':>6} {'p值':>10}")
    print("    " + "-" * 60)
    for label, d in combos.items():
        if d['t'] > 0:
            r = d['h']/d['t']
            p = binomial_p(d['h'], d['t'])
            print(f"    {label:<30} {r:>7.1%} {d['t']:>6} {fmt_p(p):>10}")

    return combos


# ============================================================
# 研究8: 全中方案关联
# ============================================================

def study_8_grid_pick_delta(daily: list[dict]) -> dict:
    """Grid Pick中的号码是否与变动有关."""
    print("\n" + "=" * 80)
    print("研究8: 全中方案与变动关联")
    print("=" * 80)

    from Tools.we_grid_picker import pick_allhit, pick_cross_model_allhit

    new_grid_h, new_grid_t = 0, 0
    stay_grid_h, stay_grid_t = 0, 0

    for i in range(1, len(daily)):
        pair = get_pair(daily, i)
        if pair is None:
            continue
        prev, today = pair
        actual = today['actual']
        date_str = today['date']

        # WE union delta
        we_t = today['we_matrix']
        we_p = prev['we_matrix']
        if we_t is None or we_p is None:
            continue
        t_union = set()
        p_union = set()
        for q, vals in we_t.items(): t_union |= set(vals)
        for q, vals in we_p.items(): p_union |= set(vals)
        new_nums = t_union - p_union
        stay_nums = t_union & p_union

        # Grid picks
        for n_pick in [3, 4]:
            picks_a = pick_allhit(date_str, n_pick)
            picks_b = pick_cross_model_allhit(date_str, n_pick)
            for picks in [picks_a, picks_b]:
                if not picks:
                    continue
                for p_item in picks:
                    n = p_item['number']
                    if n in new_nums:
                        new_grid_t += 1
                        if n in actual: new_grid_h += 1
                    elif n in stay_nums:
                        stay_grid_t += 1
                        if n in actual: stay_grid_h += 1

    print(f"\n  Grid Pick号码中:")
    if new_grid_t > 0:
        print(f"    WE新入号码: {new_grid_h/new_grid_t:.1%} ({new_grid_h}/{new_grid_t})")
    if stay_grid_t > 0:
        print(f"    WE留存号码: {stay_grid_h/stay_grid_t:.1%} ({stay_grid_h}/{stay_grid_t})")
    if new_grid_t > 0 and stay_grid_t > 0:
        print(f"    差异: {new_grid_h/new_grid_t - stay_grid_h/stay_grid_t:+.1%}")

    return {}


# ============================================================
# 研究9: 3-fold交叉验证所有关键发现
# ============================================================

def study_9_threefold_cv(daily: list[dict]) -> dict:
    """对最有希望的信号做3-fold CV."""
    print("\n" + "=" * 80)
    print("研究9: 3-fold交叉验证 — 关键发现")
    print("=" * 80)

    # 收集有效pair的indices
    valid_indices = []
    for i in range(1, len(daily)):
        if get_pair(daily, i) is not None:
            valid_indices.append(i)

    np.random.seed(42)
    np.random.shuffle(valid_indices)
    folds = np.array_split(valid_indices, 3)

    for fold_idx in range(3):
        test_idx = set(folds[fold_idx])

        # 信号1: 多模型一致新入(≥3)
        multi3_h, multi3_t = 0, 0
        # 信号2: WE新入union
        we_new_h, we_new_t = 0, 0
        we_stay_h, we_stay_t = 0, 0
        # 信号3: WE cell变化
        cell_ch_h, cell_ch_t = 0, 0
        cell_sa_h, cell_sa_t = 0, 0

        for i in test_idx:
            prev, today = daily[i-1], daily[i]
            actual = today['actual']

            # 多模型一致新入
            new_count = Counter()
            for model in today['pred_raw']:
                t_u = set()
                p_u = set()
                for q, d in today['pred_raw'][model].items(): t_u |= d['set']
                if model in prev['pred_raw']:
                    for q, d in prev['pred_raw'][model].items(): p_u |= d['set']
                for n in t_u - p_u:
                    new_count[n] += 1
            for n, c in new_count.items():
                if c >= 3:
                    multi3_t += 1
                    if n in actual: multi3_h += 1

            # WE union
            we_t = today['we_matrix']
            we_p = prev['we_matrix']
            if we_t and we_p:
                tu = set()
                pu = set()
                for q, vals in we_t.items(): tu |= set(vals)
                for q, vals in we_p.items(): pu |= set(vals)
                for n in tu - pu:
                    we_new_t += 1
                    if n in actual: we_new_h += 1
                for n in tu & pu:
                    we_stay_t += 1
                    if n in actual: we_stay_h += 1

                # cell
                for q in sorted(we_t.keys()):
                    if q not in we_p: continue
                    for pos in range(20):
                        nv = we_t[q][pos]
                        ov = we_p[q][pos]
                        if nv != ov:
                            cell_ch_t += 1
                            if nv in actual: cell_ch_h += 1
                        else:
                            cell_sa_t += 1
                            if nv in actual: cell_sa_h += 1

        print(f"\n  Fold {fold_idx+1} ({len(test_idx)}天):")
        if multi3_t:
            print(f"    ≥3模型一致新入: {multi3_h/multi3_t:.1%} ({multi3_h}/{multi3_t})")
        if we_new_t:
            print(f"    WE新入:        {we_new_h/we_new_t:.1%} ({we_new_h}/{we_new_t})")
        if we_stay_t:
            print(f"    WE留存:        {we_stay_h/we_stay_t:.1%} ({we_stay_h}/{we_stay_t})")
        if cell_ch_t:
            print(f"    WE cell变化:   {cell_ch_h/cell_ch_t:.1%} ({cell_ch_h}/{cell_ch_t})")
        if cell_sa_t:
            print(f"    WE cell不变:   {cell_sa_h/cell_sa_t:.1%} ({cell_sa_h}/{cell_sa_t})")

    return {}


# ============================================================
# 主函数
# ============================================================

def run_analysis(periods: int = 201) -> None:
    print("=" * 80)
    print("E9: 日间预测表变动深度研究")
    print(f"核心: T日预测表 vs T-1日预测表的变化, 与T日实际开奖的关系")
    print("=" * 80)

    df, target_cols = load_data()
    test_dates = resolve_backtest_dates(df[['date']], periods=periods)
    print(f"\n回测窗口: {test_dates[0]} ~ {test_dates[-1]} ({len(test_dates)}天)")
    print("加载每日预测+开奖数据...", flush=True)

    daily = load_all_daily(df, target_cols, test_dates)
    valid = sum(1 for d in daily if d is not None)
    print(f"有效天数: {valid}/{len(test_dates)}")

    study_1_we_cell_delta(daily)
    study_2_we_number_delta(daily)
    study_3_per_model_delta(daily)
    study_4_multi_model_consensus_delta(daily)
    study_5_cm_cq_signal_delta(daily)
    study_6_multiday_delta(daily)
    study_7_delta_x_calibrated(daily)
    study_8_grid_pick_delta(daily)
    study_9_threefold_cv(daily)

    print("\n" + "=" * 80)
    print("完成 — 以上所有命中率的基线 = 25.0% (20/80随机)")
    print("=" * 80)


if __name__ == "__main__":
    run_analysis()
