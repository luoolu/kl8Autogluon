#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
KL8 精准选号引擎 v2.0 — Calibrated Precision Selector

核心发现（历史滚动回测校准）：
  - CM_q0.8_ge7 (q0.8分位 ≥7模型共识): 34.7% 命中率 (+9.7pp)
  - CM_q0.8_ge6: 32.4% (+7.4pp)
  - CM_qmean_ge7: 32.7% (+7.7pp)
  - CQ_DirectTabular_ge6: 29.8% (+4.8pp)
  - CQ_RecursiveTab_ge9: 28.5% (+3.5pp)
  - OVERDUE_ge8: 27.2% (+2.2pp)
  - HOT_ge4: 23.7% (负信号!)
  - CM_q0.7_ge7: 17.8% (负信号!)

策略：用校准后的信号权重，加权评分每个号码 1-80
"""

import os
import sys
import json
import pandas as pd
import numpy as np
from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime, timedelta

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from kl8Forecasting.backtest_window import (
    DEFAULT_BACKTEST_PERIODS,
    describe_backtest_window,
    resolve_backtest_dates,
)

DATA_FILE = PROJECT_ROOT / "Data" / "kl8_data.csv"
PRED_DIR = PROJECT_ROOT / "Forecasted" / "kl8"
BACKTEST_WINDOW_PERIODS = DEFAULT_BACKTEST_PERIODS


def load_data():
    """Load KL8 history. Time-axis = ``issue`` (gap-free across 春节/国庆 holidays)."""
    df = pd.read_csv(DATA_FILE)
    df['date'] = pd.to_datetime(df['date'])
    df = (
        df.sort_values('issue')
          .drop_duplicates(subset='issue', keep='last')
          .reset_index(drop=True)
    )
    target_cols = [f'num_{i}' for i in range(1, 21)]
    return df, target_cols


def load_predictions(date_str):
    pf = PRED_DIR / date_str / "predictions.csv"
    if not pf.exists():
        return None
    preds = pd.read_csv(pf)
    result = {}
    for _, row in preds.iterrows():
        model = row['model']
        quantile = str(row['quantile'])
        nums = set()
        for i in range(1, 21):
            v = row[f'number_{i}']
            if pd.notna(v):
                nums.add(int(max(1, min(80, v))))
        if model not in result:
            result[model] = {}
        result[model][quantile] = nums
    return result


def get_actual(df, target_cols, date_str):
    row = df[df['date'] == date_str]
    if len(row) == 0:
        return None
    return set(int(row.iloc[0][c]) for c in target_cols)


# ============================================================
# 校准后的信号 - 基于 84 日回测的实际命中率
# ============================================================

# 权重 = (实际命中率 - 25%) * 100, 正信号加分, 负信号减分
CALIBRATED_SIGNALS = {
    # 跨模型交集信号 (正信号)
    'CM_q0.8_ge7': +9.7,
    'CM_q0.8_ge6': +7.4,
    'CM_qmean_ge7': +7.7,
    'CM_q0.5_ge7': +6.7,
    'CM_q0.8_ge5': +2.8,
    'CM_q0.8_ge4': +2.7,
    'CM_q0.3_ge5': +1.6,
    'CM_q0.2_ge4': +1.6,
    'CM_q0.4_ge7': +1.8,
    # 跨分位数信号 (正信号)
    'CQ_DirectTabular_ge6': +4.8,
    'CQ_RecursiveTabular_ge9': +3.5,
    'CQ_DeepAR_ge5': +3.1,
    'CQ_RecursiveTabular_ge8': +3.0,
    'CQ_RecursiveTabular_ge6': +2.8,
    'CQ_WeightedEnsemble_ge5': +2.3,
    # 统计信号
    'OVERDUE_ge8': +2.2,
    # 负信号 (减分)
    'CM_q0.7_ge7': -7.2,
    'CM_q0.1_ge7': -4.1,
    'CQ_Chronos2_ge5': -5.9,
    'CQ_Chronos2SmallFineTuned_ge5': -4.6,
    'CQ_ChronosWithRegressor_ge5': -3.6,
    'CM_q0.7_ge6': -2.8,
    'HOT_ge4': -1.3,
}


def compute_cross_model_signals(pred_dict):
    """跨模型交集：同一分位数下，≥N个模型都预测的号码"""
    signals = {}
    quantiles = set()
    for m in pred_dict:
        quantiles.update(pred_dict[m].keys())

    for q in sorted(quantiles):
        num_counter = Counter()
        n_models = 0
        for m in pred_dict:
            if q in pred_dict[m]:
                for n in pred_dict[m][q]:
                    num_counter[n] += 1
                n_models += 1

        for threshold in range(3, n_models + 1):
            key = f"CM_q{q}_ge{threshold}"
            signals[key] = {n for n, c in num_counter.items() if c >= threshold}

    return signals


def compute_cross_quantile_signals(pred_dict):
    """跨分位数交集：同一模型下，≥N个分位数都预测的号码"""
    signals = {}
    for model in pred_dict:
        num_counter = Counter()
        n_q = len(pred_dict[model])
        for q, nums in pred_dict[model].items():
            for n in nums:
                num_counter[n] += 1

        for threshold in range(5, n_q + 1):
            # Use short model name for matching
            short = model[:20]
            key = f"CQ_{short}_ge{threshold}"
            signals[key] = {n for n, c in num_counter.items() if c >= threshold}

    return signals


def compute_stat_signals(df, target_cols, target_date):
    """统计信号：遗漏、动量、周期"""
    train_df = df[df['date'] < target_date]
    signals = {}

    # 遗漏 ≥ 8
    last_seen = {}
    for idx, (_, row) in enumerate(train_df.iterrows()):
        for c in target_cols:
            last_seen[int(row[c])] = idx
    total_rows = len(train_df)
    overdue = {}
    for n in range(1, 81):
        gap = total_rows - 1 - last_seen.get(n, 0)
        overdue[n] = gap
    signals['OVERDUE_ge8'] = {n for n, g in overdue.items() if g >= 8}
    signals['_overdue'] = overdue

    # 动量 (近10期 ≥ 4次出现)
    if len(train_df) >= 10:
        recent = train_df.tail(10)
        hot_counter = Counter()
        for _, row in recent.iterrows():
            for c in target_cols:
                hot_counter[int(row[c])] += 1
        signals['HOT_ge4'] = {n for n, c in hot_counter.items() if c >= 4}
        signals['_hot_counter'] = hot_counter

    # 周期 (同星期几高频)
    dow = pd.Timestamp(target_date).dayofweek
    same_dow = train_df[train_df['date'].dt.dayofweek == dow]
    dow_counter = Counter()
    for _, row in same_dow.iterrows():
        for c in target_cols:
            dow_counter[int(row[c])] += 1
    signals['_weekday_counter'] = dow_counter
    signals['_weekday_top25'] = {n for n, _ in dow_counter.most_common(25)}

    # 连号趋势 (近30期)
    if len(train_df) >= 30:
        recent30 = train_df.tail(30)
        consec_counter = Counter()
        for _, row in recent30.iterrows():
            nums = sorted([int(row[c]) for c in target_cols])
            for i in range(len(nums)-1):
                if nums[i+1] - nums[i] == 1:
                    consec_counter[(nums[i], nums[i+1])] += 1
        signals['_consec_pairs'] = consec_counter

    return signals


def precision_score_v2(pred_dict, df, target_cols, target_date):
    """
    校准后的精准评分引擎 v2
    基于 84 日回测校准的信号权重
    """
    scores = defaultdict(float)
    signal_details = defaultdict(list)

    # 计算所有信号
    cm_signals = compute_cross_model_signals(pred_dict)
    cq_signals = compute_cross_quantile_signals(pred_dict)
    stat_signals = compute_stat_signals(df, target_cols, target_date)

    all_signals = {}
    all_signals.update(cm_signals)
    all_signals.update(cq_signals)
    all_signals.update(stat_signals)

    # 用校准权重评分
    for signal_key, weight in CALIBRATED_SIGNALS.items():
        # 模糊匹配信号名（处理模型名长度差异）
        matched_key = None
        for k in all_signals:
            if isinstance(all_signals[k], set):
                # 尝试精确匹配
                if k == signal_key:
                    matched_key = k
                    break
                # 模糊匹配：CQ_ 信号的模型名可能不完全一致
                if signal_key.startswith('CQ_') and k.startswith('CQ_'):
                    sig_parts = signal_key.split('_')
                    k_parts = k.split('_')
                    if sig_parts[-1] == k_parts[-1]:  # ge threshold matches
                        sig_model = '_'.join(sig_parts[1:-1])
                        k_model = '_'.join(k_parts[1:-1])
                        if sig_model in k_model or k_model in sig_model:
                            matched_key = k
                            break

        if matched_key and matched_key in all_signals:
            nums = all_signals[matched_key]
            if isinstance(nums, set):
                for n in nums:
                    scores[n] += weight
                    # 简短信号标签
                    label = signal_key.replace('CM_', '').replace('CQ_', '')
                    if weight > 0:
                        signal_details[n].append(f"+{label}")
                    else:
                        signal_details[n].append(f"-{label}")

    # 额外信号：遗漏值加细粒度权重
    if '_overdue' in all_signals:
        for n, gap in all_signals['_overdue'].items():
            if gap >= 12:
                scores[n] += 3.0
                signal_details[n].append(f"OD({gap})")
            elif gap >= 8:
                scores[n] += 1.5
                signal_details[n].append(f"OD({gap})")

    # 额外信号：周期
    if '_weekday_top25' in all_signals:
        for n in all_signals['_weekday_top25']:
            scores[n] += 1.0
            signal_details[n].append("WD")

    # 额外信号：连号对
    if '_consec_pairs' in all_signals:
        for (a, b), cnt in all_signals['_consec_pairs'].items():
            if cnt >= 4:
                scores[a] += 1.5
                scores[b] += 1.5
                signal_details[a].append(f"Cons({a}-{b})")
                signal_details[b].append(f"Cons({a}-{b})")

    return scores, signal_details, all_signals


def backtest_v2(df, target_cols, start_date=None, periods=BACKTEST_WINDOW_PERIODS):
    """回验精准引擎 v2 的历史精度"""
    test_dates = resolve_backtest_dates(df[['date']], start_date=start_date, periods=periods)
    tier_results = defaultdict(list)

    for date_str in test_dates:
        actual = get_actual(df, target_cols, date_str)
        if actual is None:
            continue
        pred_dict = load_predictions(date_str)
        if pred_dict is None:
            continue
        train_df = df[df['date'] < pd.Timestamp(date_str)]
        if len(train_df) < 100:
            continue

        scores, _, _ = precision_score_v2(pred_dict, train_df, target_cols, date_str)
        sorted_nums = sorted(scores.items(), key=lambda x: -x[1])

        for tier_size in [5, 8, 10, 12, 15, 20]:
            tier_nums = set(n for n, _ in sorted_nums[:tier_size])
            hits = len(actual & tier_nums)
            tier_results[tier_size].append({
                'date': date_str,
                'hits': hits,
                'precision': hits / tier_size,
                'numbers': sorted(tier_nums),
                'hit_numbers': sorted(actual & tier_nums)
            })

    return tier_results


def run_pipeline(target_date=None):
    if target_date is None:
        latest = load_data()[0]['date'].max()
        target_date = (latest + timedelta(days=1)).strftime('%Y-%m-%d')

    df, target_cols = load_data()
    train_df = df[df['date'] < target_date]

    print(f"{'='*70}")
    print(f"KL8 精准选号引擎 v2.0 (校准版) — {target_date}")
    print(f"{'='*70}")
    print(f"历史数据: {len(train_df)} 期, 最新: {train_df.iloc[-1]['date'].strftime('%Y-%m-%d')}")
    print()

    # ---- 加载预测 ----
    pred_dict = load_predictions(target_date)
    if pred_dict is None:
        print(f"ERROR: No predictions for {target_date}")
        print("请先运行模型训练.")
        return

    models = list(pred_dict.keys())
    print(f"模型: {len(models)} — {models}")
    print()

    # ---- 信号详情 ----
    cm_signals = compute_cross_model_signals(pred_dict)
    cq_signals = compute_cross_quantile_signals(pred_dict)
    stat_signals = compute_stat_signals(df, target_cols, target_date)

    print("=" * 70)
    print("TOP POSITIVE SIGNALS (校准命中率 > 28%)")
    print("=" * 70)

    top_positive = [
        ('CM_q0.8_ge7', 34.7), ('CM_q0.8_ge6', 32.4), ('CM_qmean_ge7', 32.7),
        ('CM_q0.5_ge7', 31.7),
    ]
    for sig_name, cal_rate in top_positive:
        nums = cm_signals.get(sig_name, set())
        if nums:
            print(f"  {sig_name:25s} cal={cal_rate:.1f}%  nums={sorted(nums)}")
        else:
            print(f"  {sig_name:25s} cal={cal_rate:.1f}%  (empty)")

    # CQ signals
    for sig_name in sorted(cq_signals.keys()):
        nums = cq_signals[sig_name]
        if not isinstance(nums, set) or len(nums) == 0:
            continue
        # Check if this matches a calibrated positive signal
        for cal_key, cal_weight in CALIBRATED_SIGNALS.items():
            if cal_weight > 2.5:
                if cal_key.startswith('CQ_'):
                    cal_model = '_'.join(cal_key.split('_')[1:-1])
                    sig_model = '_'.join(sig_name.split('_')[1:-1])
                    cal_ge = cal_key.split('_')[-1]
                    sig_ge = sig_name.split('_')[-1]
                    if (cal_model in sig_model or sig_model in cal_model) and cal_ge == sig_ge:
                        print(f"  {sig_name:45s} cal={25+cal_weight:.1f}%  nums={sorted(nums)}")

    print()

    print("=" * 70)
    print("NEGATIVE SIGNALS (校准命中率 < 22%)")
    print("=" * 70)
    neg_signals = [
        ('CM_q0.7_ge7', 17.8), ('CM_q0.1_ge7', 20.9),
    ]
    for sig_name, cal_rate in neg_signals:
        nums = cm_signals.get(sig_name, set())
        if nums:
            print(f"  {sig_name:25s} cal={cal_rate:.1f}%  AVOID: {sorted(nums)}")

    print()

    # ---- 综合评分 ----
    scores, signal_details, all_signals = precision_score_v2(
        pred_dict, train_df, target_cols, target_date
    )
    sorted_nums = sorted(scores.items(), key=lambda x: -x[1])

    print("=" * 70)
    print("PRECISION RANKING — 按校准信号加权评分")
    print("=" * 70)

    print()
    print("--- Tier-1: Top-5 (最高确信, 校准精度 ~30%+) ---")
    for n, s in sorted_nums[:5]:
        sigs = ', '.join(signal_details[n][:8])
        print(f"  #{n:2d}  score={s:+.1f}  [{sigs}]")

    print()
    print("--- Tier-2: Top 6-10 (高确信) ---")
    for n, s in sorted_nums[5:10]:
        sigs = ', '.join(signal_details[n][:6])
        print(f"  #{n:2d}  score={s:+.1f}  [{sigs}]")

    print()
    print("--- Tier-3: Top 11-15 (中确信) ---")
    for n, s in sorted_nums[10:15]:
        sigs = ', '.join(signal_details[n][:5])
        print(f"  #{n:2d}  score={s:+.1f}  [{sigs}]")

    print()
    print("--- Tier-4: Top 16-20 ---")
    for n, s in sorted_nums[15:20]:
        sigs = ', '.join(signal_details[n][:4])
        print(f"  #{n:2d}  score={s:+.1f}  [{sigs}]")

    # Summary
    tier1 = sorted([n for n, _ in sorted_nums[:5]])
    tier2 = sorted([n for n, _ in sorted_nums[5:10]])
    tier3 = sorted([n for n, _ in sorted_nums[10:15]])
    tier4 = sorted([n for n, _ in sorted_nums[15:20]])
    all10 = sorted([n for n, _ in sorted_nums[:10]])
    all15 = sorted([n for n, _ in sorted_nums[:15]])
    all20 = sorted([n for n, _ in sorted_nums[:20]])

    print()
    print("=" * 70)
    print("SELECTION SUMMARY")
    print("=" * 70)
    print(f"  Tier-1 (5号):  {tier1}")
    print(f"  Tier-2 (10号): {all10}")
    print(f"  Tier-3 (15号): {all15}")
    print(f"  Full (20号):   {all20}")

    # 底部排名（应该避免的号码）
    worst = sorted_nums[-10:]
    print(f"  AVOID (底10): {sorted([n for n,_ in worst])}")

    # ---- 回验 ----
    print()
    print("=" * 70)
    print("BACKTEST: v2 校准引擎 历史精度")
    print("=" * 70)
    window = describe_backtest_window(df[['date']], periods=BACKTEST_WINDOW_PERIODS)
    print(f"窗口: 最近{window['periods']}期 ({window['start_date']} ~ {window['end_date']})")
    tier_results = backtest_v2(df, target_cols, periods=BACKTEST_WINDOW_PERIODS)

    from scipy import stats
    print(f"{'Tier':>6} {'Pool':>5} {'AvgHits':>8} {'Expect':>7} {'Precision':>10} {'HitRate':>8} {'Lift':>7} {'p-val':>8}")
    print("-" * 70)
    for pool_size in [5, 8, 10, 12, 15, 20]:
        if pool_size not in tier_results:
            continue
        results = tier_results[pool_size]
        hits = [r['hits'] for r in results]
        expected = 20 * pool_size / 80
        avg_hits = np.mean(hits)
        avg_prec = np.mean([r['precision'] for r in results])
        hit_rate = avg_hits / 20 * 100
        lift = (avg_hits - expected) / expected * 100
        t, p = stats.ttest_1samp(hits, expected)
        tier_name = {5:'T1', 8:'T1+', 10:'T2', 12:'T2+', 15:'T3', 20:'Full'}
        sig = '**' if p < 0.01 else '*' if p < 0.05 else ''
        print(f"{tier_name.get(pool_size,''):>6} {pool_size:>5} {avg_hits:>8.2f} {expected:>7.2f} {avg_prec:>10.1%} {hit_rate:>7.1f}% {lift:>+6.1f}% {p:>7.4f}{sig}")

    # 逐日精度分布
    if 10 in tier_results:
        hits_10 = [r['hits'] for r in tier_results[10]]
        print(f"\n  Tier-2(10号) 分布: min={min(hits_10)}, max={max(hits_10)}, "
              f"≥3hits:{sum(1 for h in hits_10 if h>=3)}/{len(hits_10)} ({sum(1 for h in hits_10 if h>=3)/len(hits_10)*100:.0f}%), "
              f"≥4hits:{sum(1 for h in hits_10 if h>=4)}/{len(hits_10)} ({sum(1 for h in hits_10 if h>=4)/len(hits_10)*100:.0f}%)")

    n_dates = len(tier_results.get(5, []))
    print(f"\n  回验: {n_dates} dates, {target_date}")

    # ---- Save ----
    output = {
        'date': target_date,
        'engine': 'precision_v2_calibrated',
        'tier1': tier1,
        'tier2': all10,
        'tier3': all15,
        'full20': all20,
        'avoid': sorted([n for n, _ in worst]),
        'scores': {str(n): round(s, 2) for n, s in sorted_nums[:30]},
    }
    out_path = PRED_DIR / target_date / "precision_selection.json"
    os.makedirs(PRED_DIR / target_date, exist_ok=True)
    with open(out_path, 'w') as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    print(f"\nSaved: {out_path}")

    return output


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--date', type=str, default=None)
    args = parser.parse_args()
    target_date = args.date
    if target_date is None:
        df, _ = load_data()
        latest = df['date'].max()
        target_date = (latest + timedelta(days=1)).strftime('%Y-%m-%d')
    run_pipeline(target_date)
