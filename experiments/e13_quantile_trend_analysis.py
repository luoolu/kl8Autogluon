#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E13补充: WE各分位命中趋势深度分析

核心问题: WE模型9个分位的命中率是完全随机的, 还是有趋势/周期/自相关?

分析维度:
  1. 每分位逐日命中率 + 30天滚动均值
  2. 线性趋势检验 (Mann-Kendall + 线性回归斜率)
  3. 自相关函数 ACF (lag 1-20)
  4. Runs Test (游程检验: 命中/未命中序列是否随机)
  5. 月度分解: 每月每分位命中率
  6. 分位排名稳定性: 哪个分位连续N天最强?
  7. 结构突变检测 (CUSUM)
"""

import sys
from pathlib import Path
from collections import Counter

import numpy as np
from scipy import stats as sp_stats

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from experiments.e13_shared import (
    load_all_grid_data,
    cell_hit_series,
    BASELINE,
    GridDay,
)
from Tools.we_grid_picker import QUANTILES


def quantile_daily_hits(data: list[GridDay], qi: int) -> np.ndarray:
    """分位qi每天的命中数 (0-20)."""
    return np.array([d.hit_matrix[qi, :].sum() for d in data])


def rolling_mean(arr: np.ndarray, window: int = 30) -> np.ndarray:
    """滚动均值."""
    kernel = np.ones(window) / window
    return np.convolve(arr, kernel, mode='valid')


def mann_kendall_test(x: np.ndarray) -> tuple[float, float]:
    """Mann-Kendall趋势检验. 返回 (tau, p_value)."""
    n = len(x)
    s = 0
    for i in range(n - 1):
        for j in range(i + 1, n):
            s += np.sign(x[j] - x[i])
    # Variance
    unique, counts = np.unique(x, return_counts=True)
    var_s = n * (n - 1) * (2 * n + 5)
    for c in counts:
        if c > 1:
            var_s -= c * (c - 1) * (2 * c + 5)
    var_s /= 18.0
    if var_s == 0:
        return 0.0, 1.0
    if s > 0:
        z = (s - 1) / np.sqrt(var_s)
    elif s < 0:
        z = (s + 1) / np.sqrt(var_s)
    else:
        z = 0.0
    p = 2 * sp_stats.norm.sf(abs(z))
    tau = s / (n * (n - 1) / 2)
    return float(tau), float(p)


def acf(x: np.ndarray, max_lag: int = 20) -> np.ndarray:
    """自相关函数."""
    n = len(x)
    mean = x.mean()
    var = ((x - mean) ** 2).sum()
    if var == 0:
        return np.zeros(max_lag)
    result = []
    for lag in range(1, max_lag + 1):
        c = ((x[:n - lag] - mean) * (x[lag:] - mean)).sum()
        result.append(c / var)
    return np.array(result)


def runs_test(x: np.ndarray) -> tuple[float, float]:
    """游程检验: 二值序列是否随机."""
    median = np.median(x)
    binary = (x > median).astype(int)
    n1 = binary.sum()
    n0 = len(binary) - n1
    if n1 == 0 or n0 == 0:
        return 0.0, 1.0
    runs = 1
    for i in range(1, len(binary)):
        if binary[i] != binary[i - 1]:
            runs += 1
    expected = 1 + 2 * n0 * n1 / (n0 + n1)
    var = 2 * n0 * n1 * (2 * n0 * n1 - n0 - n1) / ((n0 + n1) ** 2 * (n0 + n1 - 1))
    if var <= 0:
        return 0.0, 1.0
    z = (runs - expected) / np.sqrt(var)
    p = 2 * sp_stats.norm.sf(abs(z))
    return float(z), float(p)


def cusum_test(x: np.ndarray) -> tuple[int, float]:
    """CUSUM结构突变检测. 返回 (突变点index, 最大偏移)."""
    mean = x.mean()
    cusum = np.cumsum(x - mean)
    max_idx = np.argmax(np.abs(cusum))
    return int(max_idx), float(cusum[max_idx])


def main() -> None:
    print("=" * 100)
    print("E13补充: WE各分位命中趋势深度分析")
    print("=" * 100)

    data = load_all_grid_data()
    n_days = len(data)
    dates = [d.date for d in data]
    print(f"\n  {n_days}天, {dates[0]} ~ {dates[-1]}")

    # ============================================================
    # 1. 每分位全局统计 + 30天滚动
    # ============================================================
    print("\n" + "=" * 80)
    print("1. 每分位全局命中率 + 趋势")
    print("=" * 80)

    print(f"\n  {'分位':>6} {'均值':>7} {'std':>6} {'min30':>7} {'max30':>7} {'趋势tau':>8} {'趋势p':>8} {'判定':>8}")
    print("  " + "-" * 70)

    q_daily = {}
    for qi in range(9):
        hits = quantile_daily_hits(data, qi)
        rate = hits / 20.0
        q_daily[qi] = rate

        rm = rolling_mean(rate, 30)
        tau, mk_p = mann_kendall_test(rate)

        trend = "↑上升" if (tau > 0 and mk_p < 0.05) else "↓下降" if (tau < 0 and mk_p < 0.05) else "→随机"

        print(f"  q{QUANTILES[qi]:>4} {rate.mean()*100:>6.2f}% {rate.std()*100:>5.2f} "
              f"{rm.min()*100:>6.1f}% {rm.max()*100:>6.1f}% {tau:>+7.3f} {mk_p:>7.4f} {trend:>8}")

    # ============================================================
    # 2. 自相关分析 (ACF)
    # ============================================================
    print("\n" + "=" * 80)
    print("2. 自相关分析 (ACF, lag 1-10)")
    print("=" * 80)

    significance_bound = 1.96 / np.sqrt(n_days)
    print(f"\n  95%显著性边界: ±{significance_bound:.3f}")
    print(f"\n  {'分位':>6}", end='')
    for lag in range(1, 11):
        print(f" {'lag'+str(lag):>7}", end='')
    print(f" {'显著lag数':>8}")
    print("  " + "-" * 90)

    for qi in range(9):
        acf_vals = acf(q_daily[qi], max_lag=10)
        sig_count = sum(1 for v in acf_vals if abs(v) > significance_bound)
        print(f"  q{QUANTILES[qi]:>4}", end='')
        for v in acf_vals:
            marker = "*" if abs(v) > significance_bound else " "
            print(f" {v:>+6.3f}{marker}", end='')
        print(f" {sig_count:>8}")

    # ============================================================
    # 3. 游程检验 (Runs Test)
    # ============================================================
    print("\n" + "=" * 80)
    print("3. 游程检验 (命中序列随机性)")
    print("=" * 80)

    print(f"\n  {'分位':>6} {'Z':>7} {'p值':>8} {'判定':>10}")
    print("  " + "-" * 40)

    for qi in range(9):
        z, p = runs_test(q_daily[qi])
        verdict = "非随机!" if p < 0.05 else "随机"
        print(f"  q{QUANTILES[qi]:>4} {z:>+6.3f} {p:>7.4f} {verdict:>10}")

    # ============================================================
    # 4. CUSUM结构突变检测
    # ============================================================
    print("\n" + "=" * 80)
    print("4. CUSUM结构突变检测")
    print("=" * 80)

    print(f"\n  {'分位':>6} {'突变点':>10} {'日期':>12} {'偏移量':>8} {'前半均值':>8} {'后半均值':>8} {'差异':>7}")
    print("  " + "-" * 70)

    for qi in range(9):
        bp, offset = cusum_test(q_daily[qi])
        mean_before = q_daily[qi][:bp].mean() if bp > 0 else 0
        mean_after = q_daily[qi][bp:].mean() if bp < n_days else 0
        diff = (mean_after - mean_before) * 100
        print(f"  q{QUANTILES[qi]:>4} {bp:>10} {dates[bp]:>12} {offset:>+7.2f} "
              f"{mean_before*100:>7.2f}% {mean_after*100:>7.2f}% {diff:>+6.2f}pp")

    # ============================================================
    # 5. 月度分解
    # ============================================================
    print("\n" + "=" * 80)
    print("5. 月度命中率 (每月每分位)")
    print("=" * 80)

    # 按月分组
    monthly = {}
    for i, d in enumerate(data):
        month = d.date[:7]
        if month not in monthly:
            monthly[month] = {qi: [] for qi in range(9)}
        for qi in range(9):
            monthly[month][qi].append(q_daily[qi][i])

    months = sorted(monthly.keys())
    print(f"\n  {'月份':>8}", end='')
    for qi in range(9):
        print(f" q{QUANTILES[qi]:>4}", end='')
    print(f" {'最强':>6} {'最弱':>6}")
    print("  " + "-" * 80)

    for month in months:
        print(f"  {month:>8}", end='')
        month_rates = {}
        for qi in range(9):
            vals = monthly[month][qi]
            rate = np.mean(vals) * 100
            month_rates[qi] = rate
            marker = "★" if rate >= 27 else "▼" if rate < 23 else " "
            print(f" {rate:>5.1f}{marker}", end='')
        best_qi = max(month_rates, key=month_rates.get)
        worst_qi = min(month_rates, key=month_rates.get)
        print(f" q{QUANTILES[best_qi]:>4} q{QUANTILES[worst_qi]:>4}")

    # ============================================================
    # 6. 分位排名稳定性
    # ============================================================
    print("\n" + "=" * 80)
    print("6. 分位排名稳定性 (谁连续多少天最强?)")
    print("=" * 80)

    # 每天的最强分位
    daily_best = []
    for i in range(n_days):
        rates = [(qi, q_daily[qi][i]) for qi in range(9)]
        best = max(rates, key=lambda x: x[1])
        daily_best.append(best[0])

    # 每个分位当"最强"的天数
    best_counts = Counter(daily_best)
    print(f"\n  各分位称霸天数:")
    for qi in sorted(range(9), key=lambda x: -best_counts.get(x, 0)):
        count = best_counts.get(qi, 0)
        bar = "█" * int(count / n_days * 80)
        print(f"    q{QUANTILES[qi]}: {count:>4}天 ({count/n_days*100:.1f}%) {bar}")

    # 最长连续称霸
    print(f"\n  最长连续称霸:")
    for qi in range(9):
        max_streak = 0
        current = 0
        for b in daily_best:
            if b == qi:
                current += 1
                max_streak = max(max_streak, current)
            else:
                current = 0
        if max_streak >= 3:
            print(f"    q{QUANTILES[qi]}: {max_streak}天连续最强")

    # 理论: 如果随机, 每分位称霸≈n/9天, 最长连续≈log(n)/log(9)≈2.4天
    expected_per_q = n_days / 9
    print(f"\n  随机期望: 每分位{expected_per_q:.0f}天 (均匀分布)")

    # Chi-square test
    expected_arr = np.full(9, expected_per_q)
    observed = np.array([best_counts.get(qi, 0) for qi in range(9)])
    chi2, chi2_p = sp_stats.chisquare(observed, expected_arr)
    print(f"  卡方检验(称霸天数均匀性): χ²={chi2:.2f}, p={chi2_p:.4f}")
    if chi2_p < 0.05:
        print(f"  → ⚠ 不均匀! 某些分位系统性更强")
    else:
        print(f"  → 均匀分布, 无显著差异")

    # ============================================================
    # 7. 综合结论
    # ============================================================
    print("\n" + "=" * 80)
    print("7. 综合结论")
    print("=" * 80)

    # 汇总统计
    trend_sig = sum(1 for qi in range(9) if mann_kendall_test(q_daily[qi])[1] < 0.05)
    acf_any_sig = sum(1 for qi in range(9)
                      if any(abs(v) > significance_bound for v in acf(q_daily[qi], 10)))
    runs_sig = sum(1 for qi in range(9) if runs_test(q_daily[qi])[1] < 0.05)

    print(f"""
  检验汇总 (9个分位):
  ┌─────────────────────┬───────────┬──────────┐
  │ 检验                │ 显著分位数 │ 结论     │
  ├─────────────────────┼───────────┼──────────┤
  │ Mann-Kendall趋势    │ {trend_sig}/9        │ {'有趋势!' if trend_sig > 0 else '无趋势'} │
  │ ACF自相关(任意lag)   │ {acf_any_sig}/9        │ {'有自相关!' if acf_any_sig > 1 else '基本随机'} │
  │ 游程检验(序列随机性) │ {runs_sig}/9        │ {'非随机!' if runs_sig > 0 else '随机'}     │
  │ 称霸均匀性(卡方)     │ {'不均匀' if chi2_p < 0.05 else '均匀':>9} │ {'偏向性!' if chi2_p < 0.05 else '公平'}     │
  └─────────────────────┴───────────┴──────────┘

  核心判定:""")

    if trend_sig == 0 and runs_sig == 0 and acf_any_sig <= 1:
        print("  ✓ WE各分位命中趋势 = 完全随机")
        print("  ✓ 没有可利用的时间趋势、自相关或周期")
        print("  ✓ 分位间的相对强弱每月随机轮换")
    elif trend_sig > 0:
        print(f"  ⚠ {trend_sig}个分位有显著趋势 — 需关注模型漂移")
    if chi2_p < 0.05:
        print(f"  ⚠ 分位称霸分布不均匀 — 某些分位系统性更强(q0.4?)")
    print()


if __name__ == "__main__":
    main()
