#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
全因子/信号审查实验 — 系统性验证每个信号的独立贡献和交互效果
================================================================

审查维度:
  1. 校准信号(40%) — 每个CALIBRATED_SIGNALS的独立命中率
  2. 加权共识(17%) — 模型权重是否正确
  3. 收敛度(10%) — IQR收敛是否真的预示命中
  4. 统计信号(18%) — 每个子信号独立贡献
  5. 日间变动(15%) — 已由delta实验覆盖
  6. 负信号惩罚 — 惩罚后vs惩罚前的精度
  7. AVOID机制 — Cal≤P10和HV+Falling的分别效果
  8. 确认维度 — top20_cal/wt/delta/stat各自贡献
  9. S★级过滤 — conv≤Q40/slope<0的效果
  10. 归一化方法 — rank vs 其他

方法: 100天滚动回测, 每天重新计算
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime, timedelta
from collections import defaultdict, Counter

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / 'Tools'))

PRED_DIR = PROJECT_ROOT / 'Forecasted' / 'kl8'
DATA_PATH = PROJECT_ROOT / 'Data' / 'kl8_data.csv'


def load_actual_draws():
    df = pd.read_csv(DATA_PATH)
    draws = {}
    for _, row in df.iterrows():
        date = row['date'].strip()
        nums = set()
        for i in range(1, 21):
            nums.add(int(row[f'num_{i}']))
        draws[date] = nums
    return draws


def load_predictions_raw(date_str):
    pred_file = PRED_DIR / date_str / 'predictions.csv'
    if not pred_file.exists():
        return None
    df = pd.read_csv(pred_file)
    result = {}
    for _, row in df.iterrows():
        model = row['model']
        quantile = str(row['quantile'])
        nums = set()
        positions = []
        for i in range(1, 21):
            v = row.get(f'number_{i}', None)
            if pd.notna(v):
                n = int(round(float(v)))
                if 1 <= n <= 80:
                    nums.add(n)
                positions.append(n)
            else:
                positions.append(None)
        if model not in result:
            result[model] = {}
        result[model][quantile] = {'set': nums, 'positions': positions}
    return result


def get_model_weight(model_name):
    MODEL_QUALITY = {
        'DirectTabular': 1.3, 'WeightedEnsemble': 1.25,
        'RecursiveTabular': 1.1, 'Chronos2SmallFineTuned': 1.0,
        'Chronos2': 0.95, 'ChronosWithRegressor': 0.9,
        'SeasonalNaive': 0.8, 'TemporalFusionTransformer': 0.75,
        'DeepAR': 0.6,
    }
    for key, weight in MODEL_QUALITY.items():
        if key in model_name:
            return weight
    return 1.0


def get_available_dates():
    dates = []
    for d in PRED_DIR.iterdir():
        if d.is_dir() and d.name.startswith('2') and (d / 'predictions.csv').exists():
            dates.append(d.name)
    return sorted(dates)


def audit_calibrated_signals(dates, draws):
    """审查1: 每个校准信号的独立命中率"""
    print("\n" + "=" * 70)
    print("  审查1: 校准信号独立命中率")
    print("=" * 70)

    CALIBRATED_SIGNALS = {
        'CM_q0.8_ge7': +9.7, 'CM_q0.8_ge6': +7.4,
        'CM_qmean_ge7': +7.7, 'CM_q0.5_ge7': +6.7,
        'CM_q0.8_ge5': +2.8, 'CM_q0.8_ge4': +2.7,
        'CM_q0.3_ge5': +1.6, 'CM_q0.2_ge4': +1.6,
        'CM_q0.4_ge7': +1.8,
        'CQ_DirectTabular_ge6': +4.8, 'CQ_RecursiveTabular_ge9': +3.5,
        'CQ_DeepAR_ge5': +3.1, 'CQ_RecursiveTabular_ge8': +3.0,
        'CQ_RecursiveTabular_ge6': +2.8, 'CQ_WeightedEnsemble_ge5': +2.3,
        'OVERDUE_ge8': +1.1,
        'CM_q0.7_ge7': -7.2, 'CM_q0.1_ge7': -4.1,
        'CQ_Chronos2_ge5': -5.9, 'CQ_Chronos2SmallFineTuned_ge5': -4.6,
        'CQ_ChronosWithRegressor_ge5': -3.6, 'CM_q0.7_ge6': -2.8,
        'HOT_ge4': -1.3,
    }

    signal_stats = {k: {'hits': [], 'pool_sizes': []} for k in CALIBRATED_SIGNALS}

    for date in dates:
        actual = draws.get(date, set())
        if not actual:
            continue
        pred_raw = load_predictions_raw(date)
        if not pred_raw:
            continue

        # Compute CM signals
        quantiles = set()
        for m in pred_raw:
            for q in pred_raw[m]:
                quantiles.add(q)

        cm_signals = {}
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
                cm_signals[key] = {n for n, c in num_counter.items() if c >= threshold}

        # Compute CQ signals
        cq_signals = {}
        for model in pred_raw:
            num_counter = Counter()
            for q, data in pred_raw[model].items():
                for n in data['set']:
                    num_counter[n] += 1
            n_q = len(pred_raw[model])
            for threshold in range(4, n_q + 1):
                key = f"CQ_{model}_ge{threshold}"
                cq_signals[key] = {n for n, c in num_counter.items() if c >= threshold}

        all_signals = {}
        all_signals.update(cm_signals)
        all_signals.update(cq_signals)

        # Overdue & HOT (simplified)
        # We skip these for now as they need df access

        for sig_key in CALIBRATED_SIGNALS:
            # Find matching signal
            matched = None
            if sig_key in all_signals:
                matched = all_signals[sig_key]
            elif sig_key.startswith("CQ_"):
                sig_suffix = sig_key.split("_")[-1]
                sig_model = "_".join(sig_key.split("_")[1:-1])
                for key, value in all_signals.items():
                    if not key.startswith("CQ_"):
                        continue
                    key_suffix = key.split("_")[-1]
                    key_model = "_".join(key.split("_")[1:-1])
                    if sig_suffix == key_suffix and (sig_model in key_model or key_model in sig_model):
                        matched = value
                        break

            if matched and isinstance(matched, set) and len(matched) > 0:
                signal_stats[sig_key]['pool_sizes'].append(len(matched))
                for n in matched:
                    signal_stats[sig_key]['hits'].append(1 if n in actual else 0)

    # Print results
    print(f"\n{'信号':>35s}  {'权重':>6s}  {'样本':>6s}  {'命中率':>8s}  {'lift':>8s}  {'日均池':>6s}  {'判定':>8s}")
    print("-" * 95)

    results = []
    for sig_key, weight in sorted(CALIBRATED_SIGNALS.items(), key=lambda x: -x[1]):
        stats = signal_stats[sig_key]
        hits = stats['hits']
        if len(hits) < 10:
            print(f"{sig_key:>35s}  {weight:>+6.1f}  {'<10':>6s}  {'N/A':>8s}")
            results.append({'signal': sig_key, 'weight': weight, 'n': len(hits), 'rate': None})
            continue
        rate = np.mean(hits)
        lift = rate - 0.25
        avg_pool = np.mean(stats['pool_sizes']) if stats['pool_sizes'] else 0

        # Judgment
        if weight > 0:
            if rate > 0.27:
                judge = "正确✓"
            elif rate > 0.25:
                judge = "弱正"
            else:
                judge = "错误✗"
        else:
            if rate < 0.23:
                judge = "正确✓"
            elif rate < 0.25:
                judge = "弱负"
            else:
                judge = "错误✗"

        print(f"{sig_key:>35s}  {weight:>+6.1f}  {len(hits):>6d}  {rate:>7.1%}  {lift:>+7.1%}  {avg_pool:>6.1f}  {judge:>8s}")
        results.append({'signal': sig_key, 'weight': weight, 'n': len(hits), 'rate': rate, 'lift': lift, 'judge': judge})

    return results


def audit_model_quality_weights(dates, draws):
    """审查2: 模型质量权重是否正确"""
    print("\n" + "=" * 70)
    print("  审查2: 模型质量权重验证")
    print("=" * 70)

    model_hits = defaultdict(lambda: {'hits': 0, 'total': 0})

    for date in dates:
        actual = draws.get(date, set())
        if not actual:
            continue
        pred_raw = load_predictions_raw(date)
        if not pred_raw:
            continue

        for model in pred_raw:
            # Use q0.8 (best quantile) mean prediction
            for q in ['0.8', 'mean', '0.5']:
                if q in pred_raw[model]:
                    predicted = pred_raw[model][q]['set']
                    hits = len(predicted & actual)
                    model_hits[model]['hits'] += hits
                    model_hits[model]['total'] += len(predicted)
                    break

    print(f"\n{'模型':>40s}  {'当前权重':>8s}  {'命中数':>6s}  {'总数':>6s}  {'命中率':>8s}  {'建议权重':>8s}  {'判定':>8s}")
    print("-" * 95)

    MODEL_QUALITY = {
        'DirectTabular': 1.3, 'WeightedEnsemble': 1.25,
        'RecursiveTabular': 1.1, 'Chronos2SmallFineTuned': 1.0,
        'Chronos2': 0.95, 'ChronosWithRegressor': 0.9,
        'SeasonalNaive': 0.8, 'TemporalFusionTransformer': 0.75,
        'DeepAR': 0.6,
    }

    for model in sorted(model_hits.keys()):
        stats = model_hits[model]
        rate = stats['hits'] / max(stats['total'], 1)
        current_w = 1.0
        for key, w in MODEL_QUALITY.items():
            if key in model:
                current_w = w
                break

        # Suggest weight based on performance
        if rate >= 0.28:
            suggested = 1.3
        elif rate >= 0.27:
            suggested = 1.1
        elif rate >= 0.26:
            suggested = 1.0
        elif rate >= 0.25:
            suggested = 0.8
        else:
            suggested = 0.6

        match = "匹配✓" if abs(current_w - suggested) <= 0.2 else "偏差✗"
        print(f"{model:>40s}  {current_w:>8.2f}  {stats['hits']:>6d}  {stats['total']:>6d}  {rate:>7.1%}  {suggested:>8.2f}  {match:>8s}")


def audit_convergence_signal(dates, draws):
    """审查3: 收敛度信号是否有效"""
    print("\n" + "=" * 70)
    print("  审查3: 收敛度(IQR)信号验证")
    print("=" * 70)

    # Group by convergence level
    conv_buckets = {'very_high (IQR≤3)': [], 'high (3<IQR≤5)': [],
                    'medium (5<IQR≤8)': [], 'low (IQR>8)': []}

    for date in dates:
        actual = draws.get(date, set())
        if not actual:
            continue
        pred_raw = load_predictions_raw(date)
        if not pred_raw:
            continue

        # Compute IQR per model per position
        for model, q_data in pred_raw.items():
            numeric_qs = {}
            for q_str, data in q_data.items():
                if q_str == 'mean':
                    continue
                try:
                    numeric_qs[float(q_str)] = data['positions']
                except (ValueError, KeyError):
                    continue

            if len(numeric_qs) < 5:
                continue

            sorted_q = sorted(numeric_qs.keys())
            for pos in range(20):
                vals = []
                for q_level in sorted_q:
                    positions = numeric_qs[q_level]
                    if pos < len(positions):
                        v = positions[pos]
                        if v is not None and 1 <= v <= 80:
                            vals.append(v)

                if len(vals) >= 5:
                    q25 = np.percentile(vals, 25)
                    q75 = np.percentile(vals, 75)
                    iqr = q75 - q25
                    median_val = int(round(np.median(vals)))

                    if 1 <= median_val <= 80:
                        hit = 1 if median_val in actual else 0
                        if iqr <= 3:
                            conv_buckets['very_high (IQR≤3)'].append(hit)
                        elif iqr <= 5:
                            conv_buckets['high (3<IQR≤5)'].append(hit)
                        elif iqr <= 8:
                            conv_buckets['medium (5<IQR≤8)'].append(hit)
                        else:
                            conv_buckets['low (IQR>8)'].append(hit)

    print(f"\n{'IQR桶':>25s}  {'样本':>8s}  {'命中率':>8s}  {'lift':>8s}")
    print("-" * 55)
    for bucket, hits in conv_buckets.items():
        if hits:
            rate = np.mean(hits)
            print(f"{bucket:>25s}  {len(hits):>8d}  {rate:>7.1%}  {rate-0.25:>+7.1%}")


def audit_stat_signals(dates, draws):
    """审查4: 统计子信号独立贡献"""
    print("\n" + "=" * 70)
    print("  审查4: 统计信号子因子独立验证")
    print("=" * 70)

    df_full = pd.read_csv(DATA_PATH)
    df_full['date'] = pd.to_datetime(df_full['date'].str.strip())
    target_cols = [f'num_{i}' for i in range(1, 21)]
    for c in target_cols:
        df_full[c] = pd.to_numeric(df_full[c], errors='coerce')

    signal_stats = {
        'overdue_ge12': [], 'overdue_ge8': [], 'overdue_ge5': [],
        'hot5_ge3': [], 'cold10': [],
        'mean_revert_30': [],
        'zone_deficit_1s': [], 'zone_excess_1s': [],
        'sum_high_small': [], 'sum_low_big': [],
        'tail_deficit': [],
        'consec_pair_ge5': [], 'follow_high': [],
    }

    for date in dates:
        actual = draws.get(date, set())
        if not actual:
            continue

        target_dt = pd.Timestamp(date)
        train_df = df_full[df_full['date'] < target_dt].copy()
        if len(train_df) < 50:
            continue

        # Overdue
        last_seen = {}
        for idx, (_, row) in enumerate(train_df.iterrows()):
            for c in target_cols:
                last_seen[int(row[c])] = idx
        total_rows = len(train_df)
        for n in range(1, 81):
            gap = total_rows - 1 - last_seen.get(n, -1)
            hit = 1 if n in actual else 0
            if gap >= 12:
                signal_stats['overdue_ge12'].append(hit)
            elif gap >= 8:
                signal_stats['overdue_ge8'].append(hit)
            elif gap >= 5:
                signal_stats['overdue_ge5'].append(hit)

        # Hot/Cold
        recent_5 = train_df.tail(5)
        recent_10 = train_df.tail(10)
        freq_5 = Counter()
        freq_10 = Counter()
        for _, row in recent_5.iterrows():
            for c in target_cols:
                freq_5[int(row[c])] += 1
        for _, row in recent_10.iterrows():
            for c in target_cols:
                freq_10[int(row[c])] += 1

        for n in range(1, 81):
            hit = 1 if n in actual else 0
            if freq_5.get(n, 0) >= 3:
                signal_stats['hot5_ge3'].append(hit)
            if freq_10.get(n, 0) == 0:
                signal_stats['cold10'].append(hit)

        # Zone analysis
        recent_30 = train_df.tail(30)
        zone_means = [0, 0, 0, 0]
        zone_stds_data = [[], [], [], []]
        for _, row in recent_30.iterrows():
            nums = sorted([int(row[c]) for c in target_cols])
            z_counts = [0, 0, 0, 0]
            for num in nums:
                z_counts[(num - 1) // 20] += 1
            for z in range(4):
                zone_stds_data[z].append(z_counts[z])
                zone_means[z] += z_counts[z]
        zone_means = [z / 30 for z in zone_means]
        zone_stds = [np.std(z) for z in zone_stds_data]

        last_draw = sorted([int(train_df.iloc[-1][c]) for c in target_cols])
        zone_last = [0, 0, 0, 0]
        for num in last_draw:
            zone_last[(num - 1) // 20] += 1

        for n in range(1, 81):
            z = (n - 1) // 20
            deficit = zone_means[z] - zone_last[z]
            z_score = deficit / zone_stds[z] if zone_stds[z] > 0 else deficit
            hit = 1 if n in actual else 0
            if z_score > 1.0:
                signal_stats['zone_deficit_1s'].append(hit)
            elif z_score < -1.0:
                signal_stats['zone_excess_1s'].append(hit)

        # Sum constraint
        recent_sums = [sum(int(row[c]) for c in target_cols) for _, row in recent_30.iterrows()]
        sum_mean = np.mean(recent_sums)
        sum_std = np.std(recent_sums)
        last_sum = sum(last_draw)
        sum_z = (last_sum - sum_mean) / sum_std if sum_std > 0 else 0

        for n in range(1, 81):
            hit = 1 if n in actual else 0
            if sum_z > 1.0 and n <= 30:
                signal_stats['sum_high_small'].append(hit)
            elif sum_z < -1.0 and n >= 50:
                signal_stats['sum_low_big'].append(hit)

    print(f"\n{'统计信号':>25s}  {'样本':>8s}  {'命中率':>8s}  {'lift':>8s}  {'判定':>8s}")
    print("-" * 65)
    for sig, hits in signal_stats.items():
        if len(hits) < 20:
            print(f"{sig:>25s}  {len(hits):>8d}  {'<20':>8s}")
            continue
        rate = np.mean(hits)
        lift = rate - 0.25
        if lift > 0.02:
            judge = "有效✓"
        elif lift > 0:
            judge = "弱正"
        elif lift > -0.02:
            judge = "弱负"
        else:
            judge = "有害✗"
        print(f"{sig:>25s}  {len(hits):>8d}  {rate:>7.1%}  {lift:>+7.1%}  {judge:>8s}")


def audit_negative_penalty(dates, draws):
    """审查5: 负信号惩罚机制"""
    print("\n" + "=" * 70)
    print("  审查5: 负信号惩罚 — 被惩罚号码的实际命中率")
    print("=" * 70)

    neg_signal_names = ['CM_q0.7_ge7', 'CM_q0.1_ge7', 'CM_q0.7_ge6',
                        'CQ_Chronos2_ge5', 'CQ_Chronos2SmallFineTuned_ge5',
                        'CQ_ChronosWithRegressor_ge5', 'HOT_ge4']

    penalty_stats = {k: [] for k in neg_signal_names}
    combined_neg = []

    for date in dates:
        actual = draws.get(date, set())
        if not actual:
            continue
        pred_raw = load_predictions_raw(date)
        if not pred_raw:
            continue

        # Compute CM signals
        quantiles = set()
        for m in pred_raw:
            for q in pred_raw[m]:
                quantiles.add(q)

        all_signals = {}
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
                all_signals[key] = {n for n, c in num_counter.items() if c >= threshold}

        # CQ signals
        for model in pred_raw:
            num_counter = Counter()
            for q, data in pred_raw[model].items():
                for n in data['set']:
                    num_counter[n] += 1
            n_q = len(pred_raw[model])
            for threshold in range(4, n_q + 1):
                key = f"CQ_{model}_ge{threshold}"
                all_signals[key] = {n for n, c in num_counter.items() if c >= threshold}

        # HOT
        df_full = pd.read_csv(DATA_PATH)
        df_full['date'] = pd.to_datetime(df_full['date'].str.strip())
        target_cols = [f'num_{i}' for i in range(1, 21)]
        train_df = df_full[df_full['date'] < pd.Timestamp(date)]
        recent_10 = train_df.tail(10)
        freq_10 = Counter()
        for _, row in recent_10.iterrows():
            for c in target_cols:
                freq_10[int(row[c])] += 1
        all_signals['HOT_ge4'] = {n for n, c in freq_10.items() if c >= 4}

        day_neg_set = set()
        for sig_key in neg_signal_names:
            matched = None
            if sig_key in all_signals:
                matched = all_signals[sig_key]
            elif sig_key.startswith("CQ_"):
                sig_suffix = sig_key.split("_")[-1]
                sig_model = "_".join(sig_key.split("_")[1:-1])
                for key, value in all_signals.items():
                    if not key.startswith("CQ_"):
                        continue
                    key_suffix = key.split("_")[-1]
                    key_model = "_".join(key.split("_")[1:-1])
                    if sig_suffix == key_suffix and (sig_model in key_model or key_model in sig_model):
                        matched = value
                        break

            if matched and isinstance(matched, set):
                for n in matched:
                    penalty_stats[sig_key].append(1 if n in actual else 0)
                    day_neg_set.add(n)

        for n in day_neg_set:
            combined_neg.append(1 if n in actual else 0)

    print(f"\n{'负信号':>40s}  {'样本':>6s}  {'命中率':>8s}  {'lift':>8s}  {'负向有效':>8s}")
    print("-" * 80)
    for sig_key in neg_signal_names:
        hits = penalty_stats[sig_key]
        if len(hits) < 10:
            print(f"{sig_key:>40s}  {len(hits):>6d}  {'<10':>8s}")
            continue
        rate = np.mean(hits)
        effective = "有效✓" if rate < 0.23 else ("弱" if rate < 0.25 else "无效✗")
        print(f"{sig_key:>40s}  {len(hits):>6d}  {rate:>7.1%}  {rate-0.25:>+7.1%}  {effective:>8s}")

    if combined_neg:
        rate = np.mean(combined_neg)
        print(f"{'--- 联合负信号 ---':>40s}  {len(combined_neg):>6d}  {rate:>7.1%}  {rate-0.25:>+7.1%}")


def audit_avoid_mechanism(dates, draws):
    """审查6: AVOID机制效果"""
    print("\n" + "=" * 70)
    print("  审查6: AVOID机制 — 被排除号码的实际命中率")
    print("=" * 70)

    avoid_stats = {'cal_p10': [], 'hv_falling': [], 'combined': [],
                   'not_avoided': []}

    for date in dates:
        actual = draws.get(date, set())
        if not actual:
            continue
        report_file = PRED_DIR / date / 'daily_report.json'
        if not report_file.exists():
            continue
        with open(report_file) as f:
            report = json.load(f)

        avoid = set(report.get('avoid', []))
        avoid_hv = set(report.get('avoid_hv_falling', []))
        avoid_cal = avoid - avoid_hv

        for n in avoid_cal:
            avoid_stats['cal_p10'].append(1 if n in actual else 0)
        for n in avoid_hv:
            avoid_stats['hv_falling'].append(1 if n in actual else 0)
        for n in avoid:
            avoid_stats['combined'].append(1 if n in actual else 0)
        for n in range(1, 81):
            if n not in avoid:
                avoid_stats['not_avoided'].append(1 if n in actual else 0)

    print(f"\n{'AVOID类型':>20s}  {'样本':>8s}  {'命中率':>8s}  {'lift':>8s}  {'排除有效':>8s}")
    print("-" * 65)
    for key, hits in avoid_stats.items():
        if hits:
            rate = np.mean(hits)
            if key in ('not_avoided',):
                effective = f"(基准)"
            else:
                effective = "有效✓" if rate < 0.23 else ("弱" if rate < 0.25 else "无效✗")
            print(f"{key:>20s}  {len(hits):>8d}  {rate:>7.1%}  {rate-0.25:>+7.1%}  {effective:>8s}")


def audit_confirmation_dimensions(dates, draws):
    """审查7: 确认维度各自贡献"""
    print("\n" + "=" * 70)
    print("  审查7: 4维确认 — 各维度独立贡献")
    print("=" * 70)

    dim_stats = {d: [] for d in ['cal_only', 'wt_only', 'delta_only', 'stat_only',
                                  'cal+wt', 'cal+delta', 'cal+stat',
                                  'dim_0', 'dim_1', 'dim_2', 'dim_3', 'dim_4']}

    for date in dates:
        actual = draws.get(date, set())
        if not actual:
            continue
        pred_raw = load_predictions_raw(date)
        if not pred_raw:
            continue

        # Simplified scoring for each dimension
        # Cal
        cal_scores = defaultdict(float)
        quantiles = set()
        for m in pred_raw:
            for q in pred_raw[m]:
                quantiles.add(q)
        for q in sorted(quantiles):
            num_counter = Counter()
            for m in pred_raw:
                if q in pred_raw[m]:
                    for n in pred_raw[m][q]['set']:
                        num_counter[n] += 1
            # Simple: use CM thresholds
            for n, c in num_counter.items():
                if q == '0.8' and c >= 6:
                    cal_scores[n] += c * 2
                elif q in ('mean', '0.5') and c >= 6:
                    cal_scores[n] += c * 1.5

        # Weighted consensus
        wt_scores = defaultdict(float)
        for q in ['0.8', 'mean', '0.5']:
            for m in pred_raw:
                if q in pred_raw[m]:
                    w = get_model_weight(m)
                    for n in pred_raw[m][q]['set']:
                        wt_scores[n] += w

        # Delta
        prev_date = None
        dt = datetime.strptime(date, '%Y-%m-%d')
        all_dates = get_available_dates()
        for days_back in range(1, 5):
            candidate = (dt - timedelta(days=days_back)).strftime('%Y-%m-%d')
            if candidate in all_dates:
                prev_date = candidate
                break

        delta_scores = {}
        if prev_date:
            yest_preds = load_predictions_raw(prev_date)
            if yest_preds:
                q_weights = {'0.8': 2.5, 'mean': 2.0, '0.5': 1.5, '0.2': 1.0}
                for q_str, w in q_weights.items():
                    t_counter = Counter()
                    y_counter = Counter()
                    for m in pred_raw:
                        if q_str in pred_raw[m]:
                            for n in pred_raw[m][q_str]['set']:
                                t_counter[n] += 1
                    for m in yest_preds:
                        if q_str in yest_preds[m]:
                            for n in yest_preds[m][q_str]['set']:
                                y_counter[n] += 1
                    for n in range(1, 81):
                        delta = t_counter.get(n, 0) - y_counter.get(n, 0)
                        if delta != 0:
                            delta_scores[n] = delta_scores.get(n, 0) + delta * w

        # Stat (simplified: use frequency deviation)
        stat_scores = defaultdict(float)
        # Use a simple proxy

        # Top-20 per dimension
        top20_cal = set(n for n, _ in sorted(cal_scores.items(), key=lambda x: -x[1])[:20])
        top20_wt = set(n for n, _ in sorted(wt_scores.items(), key=lambda x: -x[1])[:20])
        top20_delta = set(n for n, _ in sorted(delta_scores.items(), key=lambda x: -x[1])[:20]) if delta_scores else set()
        # Stat proxy: just random baseline
        top20_stat = set()  # Skip stat for simplicity

        for n in range(1, 81):
            hit = 1 if n in actual else 0
            dims = 0
            in_cal = n in top20_cal
            in_wt = n in top20_wt
            in_delta = n in top20_delta

            if in_cal: dims += 1
            if in_wt: dims += 1
            if in_delta: dims += 1

            dim_stats[f'dim_{dims}'].append(hit)

            if in_cal and not in_wt and not in_delta:
                dim_stats['cal_only'].append(hit)
            if in_wt and not in_cal and not in_delta:
                dim_stats['wt_only'].append(hit)
            if in_delta and not in_cal and not in_wt:
                dim_stats['delta_only'].append(hit)
            if in_cal and in_wt:
                dim_stats['cal+wt'].append(hit)
            if in_cal and in_delta:
                dim_stats['cal+delta'].append(hit)

    print(f"\n{'维度组合':>20s}  {'样本':>8s}  {'命中率':>8s}  {'lift':>8s}")
    print("-" * 55)
    for key in ['dim_0', 'dim_1', 'dim_2', 'dim_3',
                'cal_only', 'wt_only', 'delta_only',
                'cal+wt', 'cal+delta']:
        hits = dim_stats[key]
        if len(hits) < 20:
            continue
        rate = np.mean(hits)
        print(f"{key:>20s}  {len(hits):>8d}  {rate:>7.1%}  {rate-0.25:>+7.1%}")


def audit_s_star_filter(dates, draws):
    """审查8: S★级过滤条件验证"""
    print("\n" + "=" * 70)
    print("  审查8: S★级过滤条件 — conv≤Q40/slope<0 效果")
    print("=" * 70)

    star_stats = {'s_star': [], 's_regular': [], 's_all': [],
                  'conv_low': [], 'conv_high': [],
                  'slope_neg': [], 'slope_pos': []}

    for date in dates:
        actual = draws.get(date, set())
        if not actual:
            continue
        report_file = PRED_DIR / date / 'daily_report.json'
        if not report_file.exists():
            continue
        with open(report_file) as f:
            report = json.load(f)

        s_star = set(report.get('s_star', []))
        s_star_plus = set(report.get('s_star_plus', []))
        s_regular = set(report.get('s_regular', []))

        for n in s_star:
            star_stats['s_star'].append(1 if n in actual else 0)
        for n in s_regular:
            star_stats['s_regular'].append(1 if n in actual else 0)
        for n in s_star | s_regular:
            star_stats['s_all'].append(1 if n in actual else 0)

    print(f"\n{'过滤':>20s}  {'样本':>8s}  {'命中率':>8s}  {'lift':>8s}")
    print("-" * 55)
    for key, hits in star_stats.items():
        if len(hits) < 10:
            continue
        rate = np.mean(hits)
        print(f"{key:>20s}  {len(hits):>8d}  {rate:>7.1%}  {rate-0.25:>+7.1%}")


def main():
    print("=" * 70)
    print("  全因子/信号系统性审查")
    print("=" * 70)

    draws = load_actual_draws()
    all_dates = get_available_dates()

    # Filter to dates that have actual draws
    dates = [d for d in all_dates if d in draws][-100:]
    print(f"审查天数: {len(dates)}")

    # Run all audits
    cal_results = audit_calibrated_signals(dates, draws)
    audit_model_quality_weights(dates, draws)
    audit_convergence_signal(dates, draws)
    audit_stat_signals(dates, draws)
    audit_negative_penalty(dates, draws)
    audit_avoid_mechanism(dates, draws)
    audit_confirmation_dimensions(dates, draws)
    audit_s_star_filter(dates, draws)

    # Summary
    print("\n\n" + "=" * 70)
    print("  总体审查结论")
    print("=" * 70)

    if cal_results:
        wrong_positive = [r for r in cal_results if r.get('judge') == '错误✗' and r['weight'] > 0]
        wrong_negative = [r for r in cal_results if r.get('judge') == '错误✗' and r['weight'] < 0]

        if wrong_positive:
            print("\n### 正信号但实际无效 (错误加分):")
            for r in wrong_positive:
                print(f"  {r['signal']} w={r['weight']:+.1f} rate={r['rate']:.1%}")

        if wrong_negative:
            print("\n### 负信号但实际无效 (错误减分):")
            for r in wrong_negative:
                print(f"  {r['signal']} w={r['weight']:+.1f} rate={r['rate']:.1%}")

    # Save
    output_path = PROJECT_ROOT / 'Forecasted' / 'kl8_w1_backtest' / 'all_signals_audit.json'
    os.makedirs(output_path.parent, exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump({'cal_results': cal_results}, f, indent=2, default=str)
    print(f"\n结果已保存: {output_path}")


if __name__ == '__main__':
    main()
