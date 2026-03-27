#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
KL8 日间变动与多日动态研究

研究问题:
  1. 预测稳定性: Top-K集合日间变化量与命中率的关系
  2. 号码动量: 连续N天出现在Top-K的号码命中率是否更高?
  3. 新进者vs老兵: 新入Top-K的号码 vs 连续在位的号码，谁更准?
  4. 多日趋势: 校准信号分数的3/5/7日趋势是否有预测力?
  5. 模型共识漂移: 跨模型共识度的日间变化方向是否有信息?
"""

import sys
from pathlib import Path
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
from scipy import stats as sp_stats

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from Tools.accuracy_first_engine import (
    load_data, load_predictions_raw, get_actual,
    hybrid_scoring, select_accuracy_first,
    compute_cross_model_signals, compute_cross_quantile_signals,
    compute_exact_hit_p_value, normalize_rank_scores,
    CALIBRATED_SIGNALS, PRED_DIR, BACKTEST_BASELINE_HIT_RATE,
)
from kl8Forecasting.backtest_window import resolve_backtest_dates


BASELINE = BACKTEST_BASELINE_HIT_RATE  # 0.25


def load_daily_rankings(
    df: pd.DataFrame,
    target_cols: list[str],
    dates: list[str],
) -> tuple[list[dict], list[str]]:
    """加载每天的评分排名和实际结果。"""
    daily = []
    valid_dates = []

    for date_str in dates:
        actual = get_actual(df, target_cols, date_str)
        if actual is None:
            continue
        pred_raw = load_predictions_raw(date_str)
        if pred_raw is None:
            continue
        train_df = df[df['date'] < pd.Timestamp(date_str)]
        if len(train_df) < 100:
            continue

        sr = hybrid_scoring(pred_raw, train_df, target_cols, date_str)
        sel = select_accuracy_first(sr)
        sorted_final = sel['all_sorted']

        # 校准信号分数
        cal_scores = dict(sr['calibrated'])

        # Top-K集合
        top5 = set(n for n, _ in sorted_final[:5])
        top10 = set(n for n, _ in sorted_final[:10])
        top20 = set(n for n, _ in sorted_final[:20])

        # CM信号集合
        cm_signals, _ = compute_cross_model_signals(pred_raw)

        daily.append({
            'date': date_str,
            'actual': actual,
            'top5': top5,
            'top10': top10,
            'top20': top20,
            'sorted_final': sorted_final,
            'cal_scores': cal_scores,
            'cm_signals': cm_signals,
        })
        valid_dates.append(date_str)

    return daily, valid_dates


# ============================================================
# 研究1: 日间Top-K变化量 vs 命中率
# ============================================================

def study_topk_turnover(daily: list[dict]) -> None:
    """Top-K集合的日间换手率与命中率的关系。"""
    print("\n" + "=" * 70)
    print("研究1: Top-K日间换手率 vs 命中率")
    print("=" * 70)
    print("假设: 预测稳定(低换手)的天可能更准")

    for k in [5, 10, 20]:
        key = f'top{k}'
        turnovers = []
        hits_by_bucket = defaultdict(list)

        for i in range(1, len(daily)):
            prev_set = daily[i - 1][key]
            curr_set = daily[i][key]
            actual = daily[i]['actual']

            turnover = len(curr_set - prev_set) / k  # 换手比例
            hits = len(actual & curr_set)
            prec = hits / k

            turnovers.append(turnover)

            # 分桶
            if turnover <= 0.2:
                bucket = 'low(≤20%)'
            elif turnover <= 0.5:
                bucket = 'mid(20-50%)'
            else:
                bucket = 'high(>50%)'
            hits_by_bucket[bucket].append(prec)

        print(f"\n  Top-{k} (n={len(turnovers)}, 平均换手={np.mean(turnovers):.1%}):")
        print(f"  {'Bucket':<15} {'Days':>5} {'Prec':>8} {'vs Base':>9} {'Sig':>6}")
        print("  " + "-" * 50)

        for bucket in ['low(≤20%)', 'mid(20-50%)', 'high(>50%)']:
            precs = hits_by_bucket.get(bucket, [])
            if not precs:
                continue
            mean_prec = np.mean(precs)
            # 简单z检验
            se = np.sqrt(BASELINE * (1 - BASELINE) / (k * len(precs)))
            z = (mean_prec - BASELINE) / se if se > 0 else 0
            sig = '*' if abs(z) > 1.96 else ''
            print(f"  {bucket:<15} {len(precs):>5} {mean_prec:>7.1%} "
                  f"{mean_prec - BASELINE:>+8.1%} {sig:>6}")


# ============================================================
# 研究2: 号码连续在位天数 vs 命中率
# ============================================================

def study_tenure_effect(daily: list[dict]) -> None:
    """号码连续在Top-K的天数(tenure)与命中率。"""
    print("\n" + "=" * 70)
    print("研究2: 号码连续在位天数 vs 命中率")
    print("=" * 70)
    print("假设: 连续多天在Top-K的号码(老兵)可能更准")

    for k in [5, 10, 20]:
        key = f'top{k}'
        # 追踪每个号码的连续在位天数
        tenure = {n: 0 for n in range(1, 81)}

        hits_by_tenure = defaultdict(lambda: {'hit': 0, 'total': 0})

        for i in range(len(daily)):
            curr_set = daily[i][key]
            actual = daily[i]['actual']

            for n in range(1, 81):
                if n in curr_set:
                    tenure[n] += 1
                    t = min(tenure[n], 7)  # cap at 7+
                    t_label = f'{t}' if t < 7 else '7+'
                    hits_by_tenure[t_label]['total'] += 1
                    if n in actual:
                        hits_by_tenure[t_label]['hit'] += 1
                else:
                    tenure[n] = 0

        print(f"\n  Top-{k}:")
        print(f"  {'Tenure':>8} {'Total':>8} {'Hits':>8} {'Prec':>8} {'vs Base':>9}")
        print("  " + "-" * 50)

        for t in ['1', '2', '3', '4', '5', '6', '7+']:
            d = hits_by_tenure.get(t, {'hit': 0, 'total': 0})
            if d['total'] == 0:
                continue
            prec = d['hit'] / d['total']
            print(f"  {t:>8} {d['total']:>8} {d['hit']:>8} {prec:>7.1%} "
                  f"{prec - BASELINE:>+8.1%}")


# ============================================================
# 研究3: 新进者 vs 老兵 命中率对比
# ============================================================

def study_newcomer_vs_veteran(daily: list[dict]) -> None:
    """新进入Top-K的号码 vs 连续在位的号码。"""
    print("\n" + "=" * 70)
    print("研究3: 新进者 vs 老兵")
    print("=" * 70)

    for k in [5, 10]:
        key = f'top{k}'
        newcomer_hits = {'hit': 0, 'total': 0}
        veteran_hits = {'hit': 0, 'total': 0}

        for i in range(1, len(daily)):
            prev_set = daily[i - 1][key]
            curr_set = daily[i][key]
            actual = daily[i]['actual']

            newcomers = curr_set - prev_set
            veterans = curr_set & prev_set

            for n in newcomers:
                newcomer_hits['total'] += 1
                if n in actual:
                    newcomer_hits['hit'] += 1

            for n in veterans:
                veteran_hits['total'] += 1
                if n in actual:
                    veteran_hits['hit'] += 1

        nc_prec = newcomer_hits['hit'] / newcomer_hits['total'] if newcomer_hits['total'] else 0
        vt_prec = veteran_hits['hit'] / veteran_hits['total'] if veteran_hits['total'] else 0

        print(f"\n  Top-{k}:")
        print(f"    新进者: {nc_prec:.1%} ({newcomer_hits['hit']}/{newcomer_hits['total']})")
        print(f"    老兵:   {vt_prec:.1%} ({veteran_hits['hit']}/{veteran_hits['total']})")
        print(f"    差异:   {vt_prec - nc_prec:+.1%} ({'老兵更优' if vt_prec > nc_prec else '新进者更优' if nc_prec > vt_prec else '无差异'})")


# ============================================================
# 研究4: 校准分多日趋势 vs 命中率
# ============================================================

def study_cal_score_trend(daily: list[dict]) -> None:
    """号码的校准分数多日趋势与命中率。"""
    print("\n" + "=" * 70)
    print("研究4: 校准分数多日趋势 vs 命中率")
    print("=" * 70)
    print("假设: 校准分连续上升的号码可能更准(动量效应)")

    for window in [3, 5]:
        rising_hits = {'hit': 0, 'total': 0}
        falling_hits = {'hit': 0, 'total': 0}
        stable_hits = {'hit': 0, 'total': 0}

        for i in range(window, len(daily)):
            actual = daily[i]['actual']
            top10 = daily[i]['top10']

            for n in top10:
                # 过去window天的校准分
                scores = []
                for j in range(i - window, i + 1):
                    scores.append(daily[j]['cal_scores'].get(n, 0))

                if len(scores) < window + 1:
                    continue

                # 简单趋势: 最后一天 vs 第一天
                trend = scores[-1] - scores[0]

                if trend > 0.5:
                    rising_hits['total'] += 1
                    if n in actual:
                        rising_hits['hit'] += 1
                elif trend < -0.5:
                    falling_hits['total'] += 1
                    if n in actual:
                        falling_hits['hit'] += 1
                else:
                    stable_hits['total'] += 1
                    if n in actual:
                        stable_hits['hit'] += 1

        print(f"\n  {window}日趋势 (Top-10号码):")
        for label, data in [('上升', rising_hits), ('稳定', stable_hits), ('下降', falling_hits)]:
            if data['total'] == 0:
                continue
            prec = data['hit'] / data['total']
            print(f"    {label}: {prec:.1%} ({data['hit']}/{data['total']}) "
                  f"vs基线 {prec - BASELINE:+.1%}")


# ============================================================
# 研究5: 模型共识度变化方向 vs 命中率
# ============================================================

def study_consensus_momentum(daily: list[dict]) -> None:
    """某号码的跨模型共识度(投票数)日间变化方向是否有预测力。"""
    print("\n" + "=" * 70)
    print("研究5: 模型共识度日间变化(动量) vs 命中率")
    print("=" * 70)
    print("假设: 投票数上升(更多模型同意)=好信号; 下降=坏信号")

    # 用CM信号中的投票计数作为共识度
    consensus_up_hits = {'hit': 0, 'total': 0}
    consensus_down_hits = {'hit': 0, 'total': 0}
    consensus_flat_hits = {'hit': 0, 'total': 0}

    for i in range(1, len(daily)):
        actual = daily[i]['actual']
        top10 = daily[i]['top10']

        for n in top10:
            # 今日和昨日在各分位各模型中出现的次数
            count_today = 0
            count_prev = 0

            for sig_name, sig_set in daily[i]['cm_signals'].items():
                if n in sig_set:
                    count_today += 1
            for sig_name, sig_set in daily[i - 1]['cm_signals'].items():
                if n in sig_set:
                    count_prev += 1

            delta = count_today - count_prev

            if delta >= 2:
                consensus_up_hits['total'] += 1
                if n in actual:
                    consensus_up_hits['hit'] += 1
            elif delta <= -2:
                consensus_down_hits['total'] += 1
                if n in actual:
                    consensus_down_hits['hit'] += 1
            else:
                consensus_flat_hits['total'] += 1
                if n in actual:
                    consensus_flat_hits['hit'] += 1

    print(f"\n  Top-10号码的共识变化 (Δ≥2 / Δ≤-2 / 平稳):")
    for label, data in [('共识上升(Δ≥+2)', consensus_up_hits),
                        ('共识稳定', consensus_flat_hits),
                        ('共识下降(Δ≤-2)', consensus_down_hits)]:
        if data['total'] == 0:
            continue
        prec = data['hit'] / data['total']
        print(f"    {label}: {prec:.1%} ({data['hit']}/{data['total']}) "
              f"vs基线 {prec - BASELINE:+.1%}")


# ============================================================
# 研究6: 日间排名跳变分析
# ============================================================

def study_rank_jump(daily: list[dict]) -> None:
    """大幅排名跳变(从Top-20外跳入Top-5)的号码命中率。"""
    print("\n" + "=" * 70)
    print("研究6: 排名跳变分析 (从圈外到Top-5)")
    print("=" * 70)

    jump_in_hits = {'hit': 0, 'total': 0}
    gradual_hits = {'hit': 0, 'total': 0}

    for i in range(1, len(daily)):
        actual = daily[i]['actual']
        curr_top5 = daily[i]['top5']
        prev_top20 = daily[i - 1]['top20']

        for n in curr_top5:
            if n not in prev_top20:
                # 从圈外(>Top-20)跳入Top-5 = 大跳变
                jump_in_hits['total'] += 1
                if n in actual:
                    jump_in_hits['hit'] += 1
            else:
                # 昨天已在Top-20内
                gradual_hits['total'] += 1
                if n in actual:
                    gradual_hits['hit'] += 1

    ji_prec = jump_in_hits['hit'] / jump_in_hits['total'] if jump_in_hits['total'] else 0
    gr_prec = gradual_hits['hit'] / gradual_hits['total'] if gradual_hits['total'] else 0

    print(f"\n  大跳变(>20→Top5): {ji_prec:.1%} ({jump_in_hits['hit']}/{jump_in_hits['total']}) "
          f"vs基线 {ji_prec - BASELINE:+.1%}")
    print(f"  渐进者(≤20→Top5): {gr_prec:.1%} ({gradual_hits['hit']}/{gradual_hits['total']}) "
          f"vs基线 {gr_prec - BASELINE:+.1%}")
    print(f"  差异: {gr_prec - ji_prec:+.1%}")


# ============================================================
# 研究7: 预测集合稳定窗口长度 vs 命中率
# ============================================================

def study_stability_window(daily: list[dict]) -> None:
    """Top-K在连续W天内的重叠度(Jaccard)与当天命中率。"""
    print("\n" + "=" * 70)
    print("研究7: 多日稳定窗口 (W天内Top-K Jaccard) vs 命中率")
    print("=" * 70)

    for k in [5, 10]:
        key = f'top{k}'
        for w in [3, 5, 7]:
            if w >= len(daily):
                continue

            high_stable_hits = []
            low_stable_hits = []

            for i in range(w, len(daily)):
                # W天窗口内Top-K的交集/并集
                intersection = daily[i][key]
                union_set = set(daily[i][key])
                for j in range(i - w, i):
                    intersection = intersection & daily[j][key]
                    union_set = union_set | daily[j][key]

                jaccard = len(intersection) / len(union_set) if union_set else 0
                actual = daily[i]['actual']
                hits = len(actual & daily[i][key])
                prec = hits / k

                if jaccard >= 0.3:
                    high_stable_hits.append(prec)
                else:
                    low_stable_hits.append(prec)

            high_mean = np.mean(high_stable_hits) if high_stable_hits else 0
            low_mean = np.mean(low_stable_hits) if low_stable_hits else 0
            print(f"\n  Top-{k}, W={w}天:")
            print(f"    高稳定(J≥0.3): {high_mean:.1%} ({len(high_stable_hits)}天)")
            print(f"    低稳定(J<0.3): {low_mean:.1%} ({len(low_stable_hits)}天)")
            print(f"    差异: {high_mean - low_mean:+.1%}")


# ============================================================
# 主入口
# ============================================================

def run_analysis(periods: int = 201) -> None:
    print("=" * 70)
    print("KL8 日间变动与多日动态研究")
    print("=" * 70)

    df, target_cols = load_data()
    test_dates = resolve_backtest_dates(df[['date']], periods=periods)
    print(f"\n回测窗口: {test_dates[0]} ~ {test_dates[-1]} ({len(test_dates)}天)")
    print("加载每日排名和评分...", flush=True)

    daily, valid_dates = load_daily_rankings(df, target_cols, test_dates)
    print(f"有效天数: {len(daily)}")

    study_topk_turnover(daily)
    study_tenure_effect(daily)
    study_newcomer_vs_veteran(daily)
    study_cal_score_trend(daily)
    study_consensus_momentum(daily)
    study_rank_jump(daily)
    study_stability_window(daily)

    # 总结
    print("\n" + "=" * 70)
    print("总结")
    print("=" * 70)
    print("  基线命中率: 25.0%")
    print("  以上所有研究中, >25%且差异>2pp的发现值得关注")
    print("  <25%的发现是负信号(反向指标)")
    print()


if __name__ == "__main__":
    run_analysis()
