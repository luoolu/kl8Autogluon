#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
信号重新校准 — 用nvw=1 predictions重新推导所有信号权重
================================================================
Phase 1: 扫描所有CM/CQ信号的命中率
Phase 2: 推导新权重(基于lift和显著性)
Phase 3: 重建评分系统 + 完整回测
Phase 4: Walk-Forward验证
"""

import os, sys, json
import pandas as pd
import numpy as np
from pathlib import Path
from collections import Counter, defaultdict
from scipy import stats as sp_stats

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

DATA_FILE = PROJECT_ROOT / 'Data' / 'kl8_data.csv'
NEW_PRED_DIR = Path(__file__).resolve().parent / 'predictions'

from Tools.accuracy_first_engine import (
    load_data, get_actual, get_model_weight,
    compute_exact_hit_p_value, BACKTEST_BASELINE_HIT_RATE,
    normalize_rank_scores,
)


def load_predictions_from_dir(date_str, pred_dir):
    """加载predictions"""
    pf = pred_dir / date_str / "predictions.csv"
    if not pf.exists():
        return None
    preds = pd.read_csv(pf)
    result = {}
    for _, row in preds.iterrows():
        model = row['model']
        q = str(row['quantile'])
        positions = []
        for i in range(1, 21):
            v = row[f'number_{i}']
            if pd.notna(v):
                positions.append(int(round(max(1, min(80, v)))))
            else:
                positions.append(None)
        nums = set(v for v in positions if v is not None and 1 <= v <= 80)
        if model not in result:
            result[model] = {}
        result[model][q] = {'positions': positions, 'set': nums}
    return result


# ============================================================
# Phase 1: 全量信号扫描
# ============================================================

def scan_all_signals(df, target_cols, pred_dir, dates):
    """
    扫描所有CM/CQ信号, 统计每个信号的:
    - 触发天数, 平均池大小, 总命中, 命中率, p值
    """
    # 收集所有信号的记录
    signal_records = defaultdict(list)  # signal_name -> [{'date','pool','hits','prec'}]

    for date_str in dates:
        actual = get_actual(df, target_cols, date_str)
        if actual is None:
            continue
        pred_raw = load_predictions_from_dir(date_str, pred_dir)
        if pred_raw is None:
            continue

        # --- CM信号 (跨模型) ---
        quantiles = set()
        for m in pred_raw:
            quantiles.update(pred_raw[m].keys())

        for q in sorted(quantiles):
            num_counter = Counter()
            n_models = 0
            for m in pred_raw:
                if q in pred_raw[m]:
                    for n in pred_raw[m][q]['set']:
                        num_counter[n] += 1
                    n_models += 1

            for threshold in range(3, n_models + 1):
                key = f"CM_q{q}_ge{threshold}"
                signal_nums = {n for n, c in num_counter.items() if c >= threshold}
                if signal_nums:
                    hits = len(actual & signal_nums)
                    signal_records[key].append({
                        'date': date_str, 'pool': len(signal_nums),
                        'hits': hits, 'prec': hits / len(signal_nums)
                    })

        # --- CQ信号 (跨分位) ---
        for model in pred_raw:
            num_counter = Counter()
            n_q = len(pred_raw[model])
            for q_str, data in pred_raw[model].items():
                for n in data['set']:
                    num_counter[n] += 1

            for threshold in range(3, n_q + 1):
                key = f"CQ_{model}_ge{threshold}"
                signal_nums = {n for n, c in num_counter.items() if c >= threshold}
                if signal_nums:
                    hits = len(actual & signal_nums)
                    signal_records[key].append({
                        'date': date_str, 'pool': len(signal_nums),
                        'hits': hits, 'prec': hits / len(signal_nums)
                    })

    return signal_records


def analyze_signals(signal_records, min_days=20):
    """分析每个信号的统计显著性"""
    results = []
    for sig_name, records in signal_records.items():
        if len(records) < min_days:
            continue

        total_pool = sum(r['pool'] for r in records)
        total_hits = sum(r['hits'] for r in records)
        if total_pool == 0:
            continue

        prec = total_hits / total_pool
        avg_pool = total_pool / len(records)
        lift = (prec - 0.25) / 0.25 * 100
        p_value = compute_exact_hit_p_value(records)

        # Walk-Forward
        mid = len(records) // 2
        first = records[:mid]
        second = records[mid:]
        p1 = sum(r['hits'] for r in first) / sum(r['pool'] for r in first) if first else 0
        p2 = sum(r['hits'] for r in second) / sum(r['pool'] for r in second) if second else 0

        results.append({
            'signal': sig_name,
            'days': len(records),
            'avg_pool': avg_pool,
            'total_pool': total_pool,
            'total_hits': total_hits,
            'precision': prec,
            'lift': lift,
            'p_value': p_value,
            'wf_first': p1,
            'wf_second': p2,
            'wf_stable': abs(p1 - p2) < 0.05,
        })

    return sorted(results, key=lambda x: x['p_value'])


# ============================================================
# Phase 2: 推导新权重
# ============================================================

def derive_weights(analyzed_signals, p_threshold=0.05):
    """从显著信号推导权重"""
    positive = []
    negative = []

    for sig in analyzed_signals:
        if sig['p_value'] >= p_threshold:
            continue
        if not sig['wf_stable']:
            continue

        # 权重 = lift * log10(1/p_value), 缩放到合理范围
        raw_weight = sig['lift'] * np.log10(1 / max(sig['p_value'], 1e-10))

        if sig['precision'] > 0.25:
            positive.append((sig['signal'], raw_weight, sig))
        else:
            negative.append((sig['signal'], -abs(raw_weight), sig))

    # 归一化: 最强正信号=+10, 线性缩放
    if positive:
        max_w = max(w for _, w, _ in positive)
        if max_w > 0:
            positive = [(s, w / max_w * 10, info) for s, w, info in positive]

    if negative:
        min_w = min(abs(w) for _, w, _ in negative)
        max_neg_w = max(abs(w) for _, w, _ in negative)
        if max_neg_w > 0:
            negative = [(s, -abs(w) / max_neg_w * 8, info) for s, w, info in negative]

    return positive, negative


# ============================================================
# Phase 3: 用新权重做回测
# ============================================================

def backtest_with_new_weights(df, target_cols, pred_dir, dates,
                               new_calibrated_signals, model_quality):
    """用新权重做完整回测"""
    results = defaultdict(list)
    eligible_days = 0

    for date_str in dates:
        actual = get_actual(df, target_cols, date_str)
        if actual is None:
            continue
        pred_raw = load_predictions_from_dir(date_str, pred_dir)
        if pred_raw is None:
            continue
        train_df = df[df['date'] < pd.Timestamp(date_str)]
        if len(train_df) < 100:
            continue
        eligible_days += 1

        # --- 计算信号 ---
        # CM signals
        cm_signals = {}
        weighted_consensus = {}
        quantiles = set()
        for m in pred_raw:
            quantiles.update(pred_raw[m].keys())
        for q in sorted(quantiles):
            num_counter = Counter()
            weighted_counter = defaultdict(float)
            n_models = 0
            for m in pred_raw:
                if q in pred_raw[m]:
                    weight = model_quality.get(m, 1.0)
                    for n in pred_raw[m][q]['set']:
                        num_counter[n] += 1
                        weighted_counter[n] += weight
                    n_models += 1
            for threshold in range(3, n_models + 1):
                key = f"CM_q{q}_ge{threshold}"
                cm_signals[key] = {n for n, c in num_counter.items() if c >= threshold}
            weighted_consensus[q] = weighted_counter

        # CQ signals
        cq_signals = {}
        for model in pred_raw:
            num_counter = Counter()
            n_q = len(pred_raw[model])
            for q_str, data in pred_raw[model].items():
                for n in data['set']:
                    num_counter[n] += 1
            for threshold in range(3, n_q + 1):
                key = f"CQ_{model}_ge{threshold}"
                cq_signals[key] = {n for n, c in num_counter.items() if c >= threshold}

        all_signals = {}
        all_signals.update(cm_signals)
        all_signals.update(cq_signals)

        # Overdue/Hot from stat layer
        from Tools.accuracy_first_engine import compute_enhanced_stat_signals
        stat_scores, stat_details, stat_raw = compute_enhanced_stat_signals(
            train_df, target_cols, date_str)
        overdue = stat_raw.get('overdue', {})
        all_signals['OVERDUE_ge8'] = {n for n, g in overdue.items() if g >= 8}
        freq = stat_raw.get('freq', {})
        hot_10 = freq.get(10, Counter())
        all_signals['HOT_ge4'] = {n for n, c in hot_10.items() if c >= 4}

        # --- 校准评分 ---
        calibrated_scores = defaultdict(float)
        signal_hits = defaultdict(list)

        for sig_key, weight in new_calibrated_signals.items():
            # Fuzzy match for CQ signals
            matched = sig_key
            if sig_key in all_signals and isinstance(all_signals[sig_key], set):
                pass
            elif sig_key.startswith("CQ_"):
                sig_suffix = sig_key.split("_")[-1]
                sig_model = "_".join(sig_key.split("_")[1:-1])
                matched = None
                for k in all_signals:
                    if not k.startswith("CQ_") or not isinstance(all_signals.get(k), set):
                        continue
                    k_suffix = k.split("_")[-1]
                    k_model = "_".join(k.split("_")[1:-1])
                    if sig_suffix == k_suffix and (sig_model in k_model or k_model in sig_model):
                        matched = k
                        break
                if matched is None:
                    continue
            else:
                if sig_key not in all_signals:
                    continue

            nums = all_signals.get(matched, set())
            if isinstance(nums, set):
                for n in nums:
                    calibrated_scores[n] += weight
                    signal_hits[n].append((sig_key, weight))

        # --- 加权共识 ---
        weighted_scores = defaultdict(float)
        for q in ['0.8', 'mean', '0.5']:
            if q in weighted_consensus:
                for n, w in weighted_consensus[q].items():
                    weighted_scores[n] += w

        # --- 收敛度 ---
        convergence = Counter()
        for model, q_data in pred_raw.items():
            w = model_quality.get(model, 1.0)
            numeric_qs = {}
            for q_str, data in q_data.items():
                if q_str == 'mean':
                    continue
                try:
                    numeric_qs[float(q_str)] = data['positions']
                except ValueError:
                    continue
            if len(numeric_qs) < 5:
                continue
            sorted_q = sorted(numeric_qs.keys())
            for pos in range(20):
                vals = [numeric_qs[ql][pos] for ql in sorted_q
                        if numeric_qs[ql][pos] is not None and 1 <= numeric_qs[ql][pos] <= 80]
                if len(vals) >= 5:
                    iqr = np.percentile(vals, 75) - np.percentile(vals, 25)
                    med = int(round(np.median(vals)))
                    if 1 <= med <= 80:
                        if iqr <= 3:
                            convergence[med] += w * 2.0
                        elif iqr <= 5:
                            convergence[med] += w * 1.0

        # --- Delta ---
        from Tools.accuracy_first_engine import compute_day_delta_signals
        # Override PRED_DIR temporarily
        import Tools.accuracy_first_engine as engine_mod
        orig_pred_dir = engine_mod.PRED_DIR
        engine_mod.PRED_DIR = pred_dir
        delta_scores, delta_prev = compute_day_delta_signals(date_str)
        engine_mod.PRED_DIR = orig_pred_dir
        delta_map = delta_scores if delta_scores else {}

        # --- 融合 ---
        cal_norm = normalize_rank_scores(dict(calibrated_scores))
        wt_norm = normalize_rank_scores(dict(weighted_scores))
        conv_norm = normalize_rank_scores(dict(convergence))
        stat_norm = normalize_rank_scores(stat_scores)
        delta_norm = normalize_rank_scores(delta_map)

        final_scores = {}
        for n in range(1, 81):
            final_scores[n] = (
                cal_norm[n] * 40 +
                wt_norm[n] * 17 +
                conv_norm[n] * 10 +
                stat_norm[n] * 18 +
                delta_norm[n] * 15
            )

        # --- 负信号惩罚 ---
        neg_nums = set()
        for sig_key, weight in new_calibrated_signals.items():
            if weight < -3.0:
                matched = sig_key if sig_key in all_signals else None
                if matched and isinstance(all_signals.get(matched), set):
                    neg_nums.update(all_signals[matched])

        for n in neg_nums:
            cal_score = calibrated_scores.get(n, 0)
            if cal_score < 8:
                penalty = 0.6 + 0.4 * min(1.0, max(0, cal_score) / 8.0)
                final_scores[n] *= penalty
            else:
                final_scores[n] *= 0.9

        # --- 多维确认 ---
        sorted_cal = sorted(calibrated_scores.items(), key=lambda x: -x[1])
        top20_cal = set(n for n, _ in sorted_cal[:20])
        top20_wt = set(n for n, _ in sorted(weighted_scores.items(), key=lambda x: -x[1])[:20])
        top20_stat = set(n for n, _ in sorted(stat_scores.items(), key=lambda x: -x[1])[:20])
        top20_delta = set(n for n, _ in sorted(delta_map.items(), key=lambda x: -x[1])[:20]) if delta_map else set()

        confirmations = {}
        for n in range(1, 81):
            dims = sum([n in top20_cal, n in top20_wt, n in top20_delta, n in top20_stat])
            confirmations[n] = dims

        # --- 分位斜率 ---
        q_slopes = {}
        for n in range(1, 81):
            q_votes = defaultdict(int)
            for m in pred_raw:
                for q_str, data in pred_raw[m].items():
                    if q_str == 'mean':
                        continue
                    if n in data['set']:
                        q_votes[q_str] += 1
            q_slopes[n] = q_votes.get('0.8', 0) - q_votes.get('0.1', 0)

        # --- 预测稳定度 ---
        pred_stab = {}
        for n in range(1, 81):
            count = 0
            for model in pred_raw:
                for q_str in pred_raw[model]:
                    if n in pred_raw[model][q_str]['set']:
                        count += 1
            pred_stab[n] = count

        # --- 选号 (S★+逻辑) ---
        sorted_final = sorted(final_scores.items(), key=lambda x: -x[1])

        # S级
        tier_s = []
        for n, score in sorted_final:
            if cal_score_of(calibrated_scores, n) >= 12 and confirmations[n] >= 2 and n not in neg_nums:
                tier_s.append(n)

        # S★ (Ultra-S)
        all_conv = [convergence.get(n, 0) for n in range(1, 81)]
        conv_q40 = np.percentile(all_conv, 40) if all_conv else 0
        overdue_map = stat_raw.get('overdue', {})
        s_star = []
        for n in tier_s:
            n_conv = convergence.get(n, 0)
            n_slope = q_slopes.get(n, 0)
            if (n_conv <= conv_q40 or n_slope < 0) and overdue_map.get(n, 0) < 8:
                s_star.append(n)

        # 三层过滤
        cal_arr = np.array([calibrated_scores.get(n, 0) for n in range(1, 81)])
        conv_arr = np.array([convergence.get(n, 0) for n in range(1, 81)])
        delta_arr = np.array([delta_map.get(n, 0) for n in range(1, 81)])
        cal_thr = np.percentile(cal_arr, 75)
        conv_thr = np.percentile(conv_arr, 40)
        delta_thr = np.percentile(delta_arr, 70)
        triple = set()
        for idx, n in enumerate(range(1, 81)):
            if cal_arr[idx] >= cal_thr and conv_arr[idx] <= conv_thr and delta_arr[idx] >= delta_thr:
                triple.add(n)

        top5_set = set(n for n, _ in sorted_final[:5])
        s_star_set = set(s_star)
        s_star_plus = s_star_set | ((triple & top5_set) - neg_nums)

        # 策略记录
        if s_star_plus:
            h = len(actual & s_star_plus)
            results['S*+'].append({'date': date_str, 'pool': len(s_star_plus),
                                    'hits': h, 'prec': h / len(s_star_plus)})
        if len(s_star_plus) >= 2:
            h = len(actual & s_star_plus)
            results['S*+p2'].append({'date': date_str, 'pool': len(s_star_plus),
                                      'hits': h, 'prec': h / len(s_star_plus)})

        # S★+sweet
        sweet = set(n for n in s_star_plus if 20 <= pred_stab.get(n, 0) <= 29)
        if sweet:
            h = len(actual & sweet)
            results['S*+sweet'].append({'date': date_str, 'pool': len(sweet),
                                         'hits': h, 'prec': h / len(sweet)})

        # S★+HV
        hv = set(n for n in s_star_plus if pred_stab.get(n, 0) >= 25)
        if hv:
            h = len(actual & hv)
            results['S*+HV'].append({'date': date_str, 'pool': len(hv),
                                      'hits': h, 'prec': h / len(hv)})

        # Top-K
        for k in [5, 10, 15, 20]:
            nums = set(n for n, _ in sorted_final[:k])
            h = len(actual & nums)
            results[f'Top-{k}'].append({'date': date_str, 'pool': k,
                                         'hits': h, 'prec': h / k})

        # AVOID
        all_cal_sorted = sorted(calibrated_scores.get(n, 0) for n in range(1, 81))
        cal_p10 = np.percentile(all_cal_sorted, 10)
        avoid = set(n for n in range(1, 81) if calibrated_scores.get(n, 0) <= cal_p10)
        if avoid:
            h = len(actual & avoid)
            results['AVOID'].append({'date': date_str, 'pool': len(avoid),
                                      'hits': h, 'prec': h / len(avoid)})

    results['_meta'] = {'eligible_days': eligible_days}
    return results


def cal_score_of(calibrated_scores, n):
    return calibrated_scores.get(n, 0)


def print_results(results, label=""):
    """Print backtest results"""
    meta = results.get('_meta', {})
    elig = meta.get('eligible_days', 0)
    strategies = ['S*+', 'S*+p2', 'S*+sweet', 'S*+HV', 'Top-5', 'Top-10', 'Top-15', 'Top-20', 'AVOID']

    print(f"\n{'Strategy':<12} {'Days':>5} {'AvgPool':>8} {'Prec':>7} {'Lift':>7} {'p-value':>10} {'Sig':>5} {'WF1':>6} {'WF2':>6}")
    print("-" * 85)

    from Tools.accuracy_first_engine import summarize_strategy_results
    for strat in strategies:
        data = results.get(strat, [])
        if not data:
            print(f"  {strat:<10} {'N/A':>5}")
            continue
        s = summarize_strategy_results(data, elig)
        p = s['p_value_exact']
        sig = '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else ''
        mid = len(data) // 2
        wf1 = sum(r['hits'] for r in data[:mid]) / sum(r['pool'] for r in data[:mid]) if data[:mid] else 0
        wf2 = sum(r['hits'] for r in data[mid:]) / sum(r['pool'] for r in data[mid:]) if data[mid:] else 0
        print(f"  {strat:<10} {s['days']:>5} {s['avg_pool']:>8.1f} {s['selection_precision']:>6.1%} "
              f"{s['lift']:>+6.1f}% {p:>10.6f} {sig:>5} {wf1:>5.1%} {wf2:>5.1%}")


# ============================================================
# Main
# ============================================================

def main():
    print("=" * 80)
    print("信号重新校准 — nvw=1 predictions")
    print("=" * 80)

    df, target_cols = load_data()
    dates = sorted(d.name for d in NEW_PRED_DIR.iterdir()
                   if d.is_dir() and (d / 'predictions.csv').exists())
    print(f"新predictions: {len(dates)} 天 ({dates[0]} ~ {dates[-1]})")

    # ============================================================
    # Phase 1: 全量信号扫描
    # ============================================================
    print(f"\n{'='*80}")
    print("Phase 1: 全量CM/CQ信号扫描")
    print(f"{'='*80}")

    signal_records = scan_all_signals(df, target_cols, NEW_PRED_DIR, dates)
    analyzed = analyze_signals(signal_records, min_days=20)

    # 分类: 正/负/无效
    sig_pos = [s for s in analyzed if s['precision'] > 0.25 and s['p_value'] < 0.05 and s['wf_stable']]
    sig_neg = [s for s in analyzed if s['precision'] < 0.25 and s['p_value'] < 0.05 and s['wf_stable']]
    sig_marginal = [s for s in analyzed if s['p_value'] < 0.05 and not s['wf_stable']]

    print(f"\n总信号数: {len(analyzed)}")
    print(f"显著正信号 (p<0.05, WF稳定): {len(sig_pos)}")
    print(f"显著负信号 (p<0.05, WF稳定): {len(sig_neg)}")
    print(f"边缘信号 (p<0.05, WF不稳定): {len(sig_marginal)}")

    # 打印Top正信号
    print(f"\n--- Top正信号 (p<0.05, WF稳定) ---")
    print(f"{'Signal':<30} {'Days':>5} {'AvgPool':>8} {'Prec':>7} {'Lift':>7} {'p-value':>10} {'WF1':>6} {'WF2':>6}")
    print("-" * 90)
    for s in sig_pos[:30]:
        print(f"  {s['signal']:<28} {s['days']:>5} {s['avg_pool']:>8.1f} {s['precision']:>6.1%} "
              f"{s['lift']:>+6.1f}% {s['p_value']:>10.6f} {s['wf_first']:>5.1%} {s['wf_second']:>5.1%}")

    # 打印Top负信号
    print(f"\n--- Top负信号 (p<0.05, WF稳定) ---")
    for s in sig_neg[:15]:
        print(f"  {s['signal']:<28} {s['days']:>5} {s['avg_pool']:>8.1f} {s['precision']:>6.1%} "
              f"{s['lift']:>+6.1f}% {s['p_value']:>10.6f} {s['wf_first']:>5.1%} {s['wf_second']:>5.1%}")

    # 打印边缘信号
    if sig_marginal:
        print(f"\n--- 边缘信号 (p<0.05, WF不稳定) ---")
        for s in sig_marginal[:10]:
            print(f"  {s['signal']:<28} {s['days']:>5} {s['avg_pool']:>8.1f} {s['precision']:>6.1%} "
                  f"{s['lift']:>+6.1f}% {s['p_value']:>10.6f} {s['wf_first']:>5.1%} {s['wf_second']:>5.1%}")

    # ============================================================
    # Phase 2: 推导新权重
    # ============================================================
    print(f"\n{'='*80}")
    print("Phase 2: 推导新权重")
    print(f"{'='*80}")

    positive, negative = derive_weights(analyzed)

    new_calibrated = {}
    print(f"\n新正信号权重 ({len(positive)}):")
    for sig, w, info in sorted(positive, key=lambda x: -x[1]):
        print(f"  '{sig}': +{w:.1f},  # prec={info['precision']:.1%} p={info['p_value']:.6f}")
        new_calibrated[sig] = round(w, 1)

    print(f"\n新负信号权重 ({len(negative)}):")
    for sig, w, info in sorted(negative, key=lambda x: x[1]):
        print(f"  '{sig}': {w:.1f},  # prec={info['precision']:.1%} p={info['p_value']:.6f}")
        new_calibrated[sig] = round(w, 1)

    # ============================================================
    # Phase 3: 回测
    # ============================================================
    print(f"\n{'='*80}")
    print("Phase 3: 新权重回测")
    print(f"{'='*80}")

    # Model quality (re-derive from leaderboard)
    from Tools.accuracy_first_engine import MODEL_QUALITY
    new_model_quality = {}
    all_scores = {}
    for date_str in dates:
        lb_file = NEW_PRED_DIR / date_str / 'leaderboard.csv'
        if lb_file.exists():
            lb = pd.read_csv(lb_file)
            for _, row in lb.iterrows():
                m = row['model']
                if m not in all_scores:
                    all_scores[m] = []
                all_scores[m].append(row['score_val'])

    if all_scores:
        sorted_models = sorted(all_scores.items(), key=lambda x: -np.mean(x[1]))
        n = len(sorted_models)
        for rank, (model, scores) in enumerate(sorted_models):
            # Scale from 0.6 (worst) to 1.3 (best)
            new_model_quality[model] = round(1.3 - 0.7 * rank / max(n - 1, 1), 2)
        print(f"\n新模型质量权重:")
        for m, w in new_model_quality.items():
            print(f"  {m}: {w}")

    # Backtest with new weights
    bt_results = backtest_with_new_weights(
        df, target_cols, NEW_PRED_DIR, dates,
        new_calibrated, new_model_quality
    )
    print_results(bt_results, "新权重")

    # ============================================================
    # Phase 4: Walk-Forward
    # ============================================================
    print(f"\n{'='*80}")
    print("Phase 4: Walk-Forward验证")
    print(f"{'='*80}")

    mid = len(dates) // 2
    first_dates = dates[:mid]
    second_dates = dates[mid:]

    print(f"\n前半 ({len(first_dates)} 天: {first_dates[0]}~{first_dates[-1]}):")
    bt_first = backtest_with_new_weights(df, target_cols, NEW_PRED_DIR, first_dates,
                                          new_calibrated, new_model_quality)
    print_results(bt_first)

    print(f"\n后半 ({len(second_dates)} 天: {second_dates[0]}~{second_dates[-1]}):")
    bt_second = backtest_with_new_weights(df, target_cols, NEW_PRED_DIR, second_dates,
                                           new_calibrated, new_model_quality)
    print_results(bt_second)

    # ============================================================
    # 输出新配置
    # ============================================================
    print(f"\n{'='*80}")
    print("新 CALIBRATED_SIGNALS (可直接复制到引擎)")
    print(f"{'='*80}")
    print("\nCALIBRATED_SIGNALS = {")
    for sig, w in sorted(new_calibrated.items(), key=lambda x: -x[1]):
        if w > 0:
            print(f"    '{sig}': +{w},")
    for sig, w in sorted(new_calibrated.items(), key=lambda x: x[1]):
        if w < 0:
            print(f"    '{sig}': {w},")
    print("}")

    if new_model_quality:
        print("\nMODEL_QUALITY = {")
        for m, w in sorted(new_model_quality.items(), key=lambda x: -x[1]):
            print(f"    '{m}': {w},")
        print("}")

    # Save results
    output = {
        'calibrated_signals': new_calibrated,
        'model_quality': new_model_quality,
        'signal_scan': {
            'total_scanned': len(analyzed),
            'positive_significant': len(sig_pos),
            'negative_significant': len(sig_neg),
        },
    }
    output_file = Path(__file__).resolve().parent / 'recalibration_results.json'
    with open(output_file, 'w') as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    print(f"\n结果已保存到: {output_file}")


if __name__ == '__main__':
    main()
