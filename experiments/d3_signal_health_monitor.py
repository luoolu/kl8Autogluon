#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
方向3: 信号健康度自动监控

问题：CM_q0.8_ge3从p=0.005退化到p=0.111，是手动发现的。
方案：每日自动计算所有活跃信号的滚动窗口p值和精度。

输出：
  1. 信号健康度仪表板 (每个信号的30/60/90/全量窗口精度和p值)
  2. 退化预警 (p值从<0.05上升到>0.10)
  3. 新兴信号发现 (之前不显著但近期变显著的信号)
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
    load_data,
    load_predictions_raw,
    get_actual,
    compute_cross_model_signals,
    compute_cross_quantile_signals,
    compute_exact_hit_p_value,
    CALIBRATED_SIGNALS,
    PRED_DIR,
    BACKTEST_BASELINE_HIT_RATE,
)
from kl8Forecasting.backtest_window import resolve_backtest_dates


# ============================================================
# 信号提取
# ============================================================

# 要监控的信号列表 (包括当前活跃的和最近退化的)
MONITORED_SIGNALS = [
    # 当前活跃 (v5.7.0)
    'CM_q0.6_ge8',
    'CQ_RecursiveTabular_ge9',
    'CQ_RecursiveTabular_ge8',
    'OVERDUE_ge8',
    # 最近退化/移除的
    'CM_q0.8_ge3',
    'CM_q0.8_ge4',
    'CM_q0.8_ge5',
    'HOT_ge4',
    # 候选信号 (用于新兴信号发现)
    'CM_q0.6_ge7',
    'CM_q0.6_ge6',
    'CM_q0.7_ge7',
    'CM_q0.7_ge8',
    'CM_q0.5_ge7',
    'CM_q0.5_ge8',
    'CQ_RecursiveTabular_ge7',
    'CQ_DirectTabular_ge8',
    'CQ_DirectTabular_ge9',
    'CQ_WeightedEnsemble_ge8',
    'CQ_WeightedEnsemble_ge9',
]


def extract_daily_signals(
    date_str: str,
    df: pd.DataFrame,
    target_cols: list[str],
) -> dict[str, dict] | None:
    """提取单天所有信号的命中情况。

    Returns:
        {signal_name: {'nums': set, 'hits': int, 'pool': int, 'prec': float}}
    """
    actual = get_actual(df, target_cols, date_str)
    if actual is None:
        return None

    pred_raw = load_predictions_raw(date_str)
    if pred_raw is None:
        return None

    cm_signals, _ = compute_cross_model_signals(pred_raw)
    cq_signals = compute_cross_quantile_signals(pred_raw)

    all_signals = {}
    all_signals.update(cm_signals)
    all_signals.update(cq_signals)

    # OVERDUE/HOT需要从历史数据计算
    train_df = df[df['date'] < pd.Timestamp(date_str)]
    if len(train_df) >= 50:
        last_seen = {}
        for idx, (_, row) in enumerate(train_df.iterrows()):
            for c in target_cols:
                last_seen[int(row[c])] = idx
        total_rows = len(train_df)
        overdue = {n: total_rows - 1 - last_seen.get(n, -1) for n in range(1, 81)}
        all_signals['OVERDUE_ge8'] = {n for n, gap in overdue.items() if gap >= 8}

        freq_10 = Counter()
        for _, row in train_df.tail(10).iterrows():
            for c in target_cols:
                freq_10[int(row[c])] += 1
        all_signals['HOT_ge4'] = {n for n, c in freq_10.items() if c >= 4}

    results = {}
    for signal_name in MONITORED_SIGNALS:
        # 精确匹配
        nums = set()
        if signal_name in all_signals and isinstance(all_signals[signal_name], set):
            nums = all_signals[signal_name]
        else:
            # CQ模糊匹配
            if signal_name.startswith("CQ_"):
                parts = signal_name.split("_")
                model_part = "_".join(parts[1:-1])
                threshold_part = parts[-1]
                for key, val in all_signals.items():
                    if (key.startswith("CQ_") and isinstance(val, set)
                            and key.endswith(threshold_part)
                            and model_part in key):
                        nums = val
                        break

        pool = len(nums)
        hits = len(actual & nums) if nums else 0
        prec = hits / pool if pool > 0 else 0.0

        results[signal_name] = {
            'nums': nums,
            'hits': hits,
            'pool': pool,
            'prec': prec,
        }

    return results


# ============================================================
# 滚动窗口分析
# ============================================================

def compute_rolling_health(
    daily_data: list[dict],
    dates: list[str],
    windows: tuple[int, ...] = (30, 60, 90),
) -> dict[str, dict]:
    """计算每个信号在不同窗口下的健康度指标。"""
    n = len(daily_data)
    results = {}

    for signal_name in MONITORED_SIGNALS:
        signal_results = {'full': {}, 'windows': {}}

        # 全量
        full_records = []
        for d in daily_data:
            if d[signal_name]['pool'] > 0:
                full_records.append(d[signal_name])

        if full_records:
            total_hits = sum(r['hits'] for r in full_records)
            total_pool = sum(r['pool'] for r in full_records)
            prec = total_hits / total_pool if total_pool else 0
            p_val = compute_exact_hit_p_value(full_records)

            signal_results['full'] = {
                'prec': prec,
                'p': p_val,
                'active_days': len(full_records),
                'total_days': n,
                'total_hits': total_hits,
                'total_pool': total_pool,
                'avg_pool_per_day': total_pool / len(full_records) if full_records else 0,
            }

        # 滚动窗口
        for w in windows:
            if n < w:
                continue
            window_data = daily_data[-w:]
            w_records = []
            for d in window_data:
                if d[signal_name]['pool'] > 0:
                    w_records.append(d[signal_name])

            if w_records:
                total_hits = sum(r['hits'] for r in w_records)
                total_pool = sum(r['pool'] for r in w_records)
                prec = total_hits / total_pool if total_pool else 0
                p_val = compute_exact_hit_p_value(w_records)

                signal_results['windows'][w] = {
                    'prec': prec,
                    'p': p_val,
                    'active_days': len(w_records),
                    'total_hits': total_hits,
                    'total_pool': total_pool,
                }

        results[signal_name] = signal_results

    return results


# ============================================================
# 健康度报告
# ============================================================

def classify_health(full_p: float, recent_p: float, full_prec: float) -> tuple[str, str]:
    """分类信号健康状态。"""
    baseline = BACKTEST_BASELINE_HIT_RATE

    if full_prec <= baseline:
        return "DEAD", "精度≤基线, 无效信号"

    if full_p < 0.01 and recent_p < 0.05:
        return "HEALTHY", "全量和近期均显著"
    elif full_p < 0.05 and recent_p < 0.10:
        return "OK", "全量显著, 近期边缘"
    elif full_p < 0.05 and recent_p >= 0.10:
        return "DEGRADING", "全量显著但近期退化"
    elif full_p >= 0.05 and recent_p < 0.05:
        return "EMERGING", "全量不显著但近期有改善"
    elif full_p >= 0.10:
        return "INACTIVE", "全量不显著"
    else:
        return "MARGINAL", "边缘信号"


def print_health_report(health: dict[str, dict]) -> None:
    """打印健康度仪表板。"""
    print(f"\n  {'Signal':<30} {'Status':<12} {'Full':>6} {'p_full':>9} "
          f"{'Last30':>7} {'p_30':>9} {'Last60':>7} {'p_60':>9} "
          f"{'Last90':>7} {'p_90':>9} {'Act':>4}")
    print("  " + "-" * 135)

    # 分组打印: 活跃 → 退化 → 新兴 → 死亡
    groups = defaultdict(list)
    for signal_name, data in health.items():
        full = data.get('full', {})
        windows = data.get('windows', {})

        full_prec = full.get('prec', 0)
        full_p = full.get('p', 1.0)
        recent_p = windows.get(60, windows.get(90, full)).get('p', 1.0) if windows else 1.0

        status, _ = classify_health(full_p, recent_p, full_prec)
        groups[status].append((signal_name, data, status))

    order = ['HEALTHY', 'OK', 'EMERGING', 'MARGINAL', 'DEGRADING', 'INACTIVE', 'DEAD']
    for status_group in order:
        for signal_name, data, status in groups.get(status_group, []):
            full = data.get('full', {})
            windows = data.get('windows', {})

            full_prec = full.get('prec', 0)
            full_p = full.get('p', 1.0)
            active = full.get('active_days', 0)

            w30 = windows.get(30, {})
            w60 = windows.get(60, {})
            w90 = windows.get(90, {})

            def fmt_p(p):
                if p < 0.001:
                    return f"{p:.4f}***"
                elif p < 0.01:
                    return f"{p:.4f}** "
                elif p < 0.05:
                    return f"{p:.4f}*  "
                else:
                    return f"{p:.4f}   "

            print(f"  {signal_name:<30} {status:<12} "
                  f"{full_prec:>5.1%} {fmt_p(full_p):>9} "
                  f"{w30.get('prec', 0):>6.1%} {fmt_p(w30.get('p', 1)):>9} "
                  f"{w60.get('prec', 0):>6.1%} {fmt_p(w60.get('p', 1)):>9} "
                  f"{w90.get('prec', 0):>6.1%} {fmt_p(w90.get('p', 1)):>9} "
                  f"{active:>4}")


def print_alerts(health: dict[str, dict]) -> None:
    """打印预警。"""
    alerts = []
    for signal_name, data in health.items():
        full = data.get('full', {})
        windows = data.get('windows', {})
        full_p = full.get('p', 1.0)
        full_prec = full.get('prec', 0)

        # 是否在CALIBRATED_SIGNALS中
        is_active = signal_name in CALIBRATED_SIGNALS

        for w_size in [30, 60, 90]:
            w = windows.get(w_size, {})
            w_prec = w.get('prec', 0)
            w_p = w.get('p', 1.0)

            # 退化预警: 当前活跃信号 + 全量显著 + 近期不显著
            if is_active and full_p < 0.05 and w_p > 0.15:
                alerts.append(('DEGRADE', signal_name, w_size,
                               f"全量p={full_p:.4f}→近{w_size}天p={w_p:.4f}, 精度{full_prec:.1%}→{w_prec:.1%}"))

            # 新兴信号: 非活跃 + 近期显著
            if not is_active and w_p < 0.05 and w_prec > BACKTEST_BASELINE_HIT_RATE + 0.03:
                alerts.append(('EMERGING', signal_name, w_size,
                               f"近{w_size}天: 精度={w_prec:.1%}, p={w_p:.4f}"))

    if alerts:
        print(f"\n  ⚠ 预警 ({len(alerts)}):")
        for alert_type, name, w, msg in alerts:
            tag = "退化" if alert_type == 'DEGRADE' else "新兴"
            print(f"    [{tag}] {name} (w={w}): {msg}")
    else:
        print(f"\n  无预警 — 所有活跃信号健康")


# ============================================================
# 主分析
# ============================================================

def run_analysis(periods: int = 201) -> None:
    print("=" * 90)
    print("方向3: 信号健康度自动监控")
    print("=" * 90)

    df, target_cols = load_data()
    test_dates = resolve_backtest_dates(df[['date']], periods=periods)
    print(f"\n回测窗口: {test_dates[0]} ~ {test_dates[-1]} ({len(test_dates)}天)")

    # 提取所有天的信号数据
    print("\n  提取每日信号数据...", flush=True)
    daily_data = []
    valid_dates = []
    for i, date_str in enumerate(test_dates):
        signals = extract_daily_signals(date_str, df, target_cols)
        if signals is not None:
            daily_data.append(signals)
            valid_dates.append(date_str)
        if (i + 1) % 50 == 0:
            print(f"    {i + 1}/{len(test_dates)} done", flush=True)

    print(f"  有效天数: {len(daily_data)}/{len(test_dates)}")

    # 计算健康度
    print("\n" + "─" * 90)
    print("信号健康度仪表板")
    print("─" * 90)
    health = compute_rolling_health(daily_data, valid_dates)
    print_health_report(health)

    # 预警
    print("\n" + "─" * 90)
    print("预警系统")
    print("─" * 90)
    print_alerts(health)

    # 趋势分析: 半量对比
    print("\n" + "─" * 90)
    print("半量趋势分析 (前半 vs 后半)")
    print("─" * 90)

    mid = len(daily_data) // 2
    first_half = daily_data[:mid]
    second_half = daily_data[mid:]

    print(f"\n  前半: {valid_dates[0]}~{valid_dates[mid-1]} ({mid}天)")
    print(f"  后半: {valid_dates[mid]}~{valid_dates[-1]} ({len(daily_data)-mid}天)")

    print(f"\n  {'Signal':<30} {'H1 prec':>8} {'H1 p':>9} {'H2 prec':>8} {'H2 p':>9} {'趋势':>6}")
    print("  " + "-" * 75)

    for signal_name in MONITORED_SIGNALS:
        h1_recs = [d[signal_name] for d in first_half if d[signal_name]['pool'] > 0]
        h2_recs = [d[signal_name] for d in second_half if d[signal_name]['pool'] > 0]

        if not h1_recs and not h2_recs:
            continue

        h1_hits = sum(r['hits'] for r in h1_recs)
        h1_pool = sum(r['pool'] for r in h1_recs)
        h1_prec = h1_hits / h1_pool if h1_pool else 0
        h1_p = compute_exact_hit_p_value(h1_recs) if h1_recs else 1.0

        h2_hits = sum(r['hits'] for r in h2_recs)
        h2_pool = sum(r['pool'] for r in h2_recs)
        h2_prec = h2_hits / h2_pool if h2_pool else 0
        h2_p = compute_exact_hit_p_value(h2_recs) if h2_recs else 1.0

        diff = h2_prec - h1_prec
        if diff > 0.05:
            trend = "↑↑"
        elif diff > 0.02:
            trend = "↑"
        elif diff < -0.05:
            trend = "↓↓"
        elif diff < -0.02:
            trend = "↓"
        else:
            trend = "→"

        is_active = "●" if signal_name in CALIBRATED_SIGNALS else " "
        print(f"  {is_active}{signal_name:<29} {h1_prec:>7.1%} {h1_p:>8.4f} "
              f"{h2_prec:>7.1%} {h2_p:>8.4f} {trend:>6}")

    print()


if __name__ == "__main__":
    run_analysis()
