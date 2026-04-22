#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E14: WE Grid Cell Trajectory Tracking & Density Prediction
===========================================================

核心假设: 格子命中序列不是白噪声, 存在短期auto-correlation可被捕捉。
目标: 不追求每天命中, 追求一旦命中密度极高 (20选18这样的爆发)。

5个子实验:
  2a. Cell Markov: 3-day history → P(hit_D), 对比25%基线
  2b. Streak Reversal: 连冷N天 → 下一天命中率曲线
  2c. Density Day Detector: 前3天命中格子数 → 今日密度相关性
  2d. Dynamic Selector: 基于Markov概率选格子 vs 固定格子
  2e. Burst Strategy: 只在触发条件满足时出手, 追求爆发密度

依赖: e13_shared.py (数据加载 + 统计工具)
输出: experiments/e14_results/
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

import numpy as np
from scipy import stats as sp_stats

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from experiments.e13_shared import (
    BASELINE,
    GridDay,
    load_all_grid_data,
    cell_hit_series,
    compute_pool_stats,
    walk_forward_validate,
    temporal_cv_3fold,
    binomial_p_value,
)

RESULTS_DIR = Path(__file__).resolve().parent / "e14_results"
RESULTS_DIR.mkdir(exist_ok=True)

N_QUANTILES = 9
N_COLS = 20
QUANTILE_LABELS = ["0.1", "0.2", "0.3", "0.4", "0.5", "0.6", "0.7", "0.8", "0.9"]


# ── Phase 1: Trajectory Builder ──────────────────────────────────────


def build_trajectory_matrix(data: list[GridDay]) -> np.ndarray:
    """
    构建轨迹矩阵: shape (n_days, 9, 20), dtype=bool
    trajectory[d][qi][ci] = 格子(qi,ci)在第d天是否命中
    """
    n = len(data)
    traj = np.zeros((n, N_QUANTILES, N_COLS), dtype=bool)
    for d, gd in enumerate(data):
        traj[d] = gd.hit_matrix
    return traj


# ── Experiment 2a: Cell Markov Analysis ──────────────────────────────


def exp_2a_cell_markov(data: list[GridDay], history_len: int = 3) -> dict:
    """
    对每个格子, 用history_len天历史构建Markov转移概率。
    State = (hit_D-3, hit_D-2, hit_D-1) → P(hit_D)
    """
    print("\n=== E14-2a: Cell Markov Analysis ===")
    traj = build_trajectory_matrix(data)
    n_days = len(data)

    # 全局state统计 (所有格子合并)
    n_states = 2 ** history_len  # 8 states for 3-day history
    global_state_hits = np.zeros(n_states, dtype=int)
    global_state_total = np.zeros(n_states, dtype=int)

    # 逐格子state统计
    cell_markov = {}  # (qi,ci) → {state_idx: (hits, total, rate)}

    for qi in range(N_QUANTILES):
        for ci in range(N_COLS):
            state_hits = np.zeros(n_states, dtype=int)
            state_total = np.zeros(n_states, dtype=int)

            for d in range(history_len, n_days):
                # Build state from history
                state_idx = 0
                for h in range(history_len):
                    if traj[d - history_len + h, qi, ci]:
                        state_idx |= (1 << h)
                state_total[state_idx] += 1
                if traj[d, qi, ci]:
                    state_hits[state_idx] += 1

            global_state_hits += state_hits
            global_state_total += state_total

            cell_states = {}
            for s in range(n_states):
                if state_total[s] > 0:
                    rate = state_hits[s] / state_total[s]
                    cell_states[s] = {
                        "hits": int(state_hits[s]),
                        "total": int(state_total[s]),
                        "rate": round(rate, 4),
                    }
            cell_markov[(qi, ci)] = cell_states

    # 全局state转移概率
    global_rates = {}
    state_labels = []
    for s in range(n_states):
        bits = format(s, f'0{history_len}b')
        label = ''.join('H' if b == '1' else 'M' for b in bits)
        state_labels.append(label)
        if global_state_total[s] > 0:
            rate = global_state_hits[s] / global_state_total[s]
            p_val = binomial_p_value(
                int(global_state_hits[s]), int(global_state_total[s]), BASELINE
            )
            global_rates[label] = {
                "hits": int(global_state_hits[s]),
                "total": int(global_state_total[s]),
                "rate": round(rate, 4),
                "p_value": round(p_val, 6),
                "lift_pct": round((rate - BASELINE) / BASELINE * 100, 1),
            }

    # 找异常格子: 某state下rate显著偏离25%
    anomalous_cells = []
    for (qi, ci), states in cell_markov.items():
        for s, info in states.items():
            if info["total"] >= 15 and abs(info["rate"] - BASELINE) > 0.10:
                p = binomial_p_value(info["hits"], info["total"], BASELINE)
                if info["rate"] > BASELINE:
                    anomalous_cells.append({
                        "cell": f"q{QUANTILE_LABELS[qi]}×#{ci+1}",
                        "qi": qi, "ci": ci,
                        "state": state_labels[s],
                        "rate": info["rate"],
                        "total": info["total"],
                        "p_value": round(p, 6),
                    })

    anomalous_cells.sort(key=lambda x: x["rate"], reverse=True)

    # 自相关检验: 每格子ACF(1)
    acf1_values = []
    for qi in range(N_QUANTILES):
        for ci in range(N_COLS):
            series = traj[:, qi, ci].astype(float)
            if len(series) > 10:
                mean = series.mean()
                centered = series - mean
                var = np.sum(centered ** 2)
                if var > 0:
                    acf1 = np.sum(centered[:-1] * centered[1:]) / var
                    acf1_values.append(acf1)

    acf1_arr = np.array(acf1_values)
    n_significant_acf = np.sum(np.abs(acf1_arr) > 2 / np.sqrt(n_days))

    print(f"  总天数: {n_days}, 有效天数 (扣除history): {n_days - history_len}")
    print(f"  全局8状态转移概率:")
    for label, info in sorted(global_rates.items()):
        sig = "***" if info["p_value"] < 0.001 else "**" if info["p_value"] < 0.01 else "*" if info["p_value"] < 0.05 else ""
        print(f"    {label}: {info['rate']*100:.1f}% (n={info['total']}, p={info['p_value']:.4f}) {sig}")

    print(f"\n  ACF(1) 统计: mean={acf1_arr.mean():.4f}, std={acf1_arr.std():.4f}")
    print(f"  显著ACF(1)格子: {n_significant_acf}/180 ({n_significant_acf/180*100:.1f}%)")
    print(f"  异常格子 (|rate-25%|>10%, n≥15): {len(anomalous_cells)}")
    for c in anomalous_cells[:10]:
        print(f"    {c['cell']} state={c['state']}: {c['rate']*100:.1f}% (n={c['total']}, p={c['p_value']:.4f})")

    result = {
        "global_markov": global_rates,
        "acf1_mean": round(float(acf1_arr.mean()), 6),
        "acf1_std": round(float(acf1_arr.std()), 6),
        "n_significant_acf": int(n_significant_acf),
        "anomalous_cells_top20": anomalous_cells[:20],
        "n_days": n_days,
        "history_len": history_len,
    }
    return result


# ── Experiment 2b: Streak Reversal ────────────────────────────────────


def exp_2b_streak_reversal(data: list[GridDay]) -> dict:
    """
    连冷/连热N天后的下一天命中率。
    如果存在"均值回归", 连冷后命中率应 > 25%。
    """
    print("\n=== E14-2b: Streak Reversal Analysis ===")
    traj = build_trajectory_matrix(data)
    n_days = len(data)

    # 统计: 连冷streak_len天后 → 下一天命中率
    max_streak = 15
    cold_streak_hits = defaultdict(int)    # streak_len → hit count
    cold_streak_total = defaultdict(int)   # streak_len → total count
    hot_streak_hits = defaultdict(int)
    hot_streak_total = defaultdict(int)

    for qi in range(N_QUANTILES):
        for ci in range(N_COLS):
            streak = 0
            is_cold = True
            for d in range(n_days):
                hit = traj[d, qi, ci]
                if d == 0:
                    streak = 0
                    is_cold = not hit
                    continue

                if is_cold and not hit:
                    streak += 1
                elif not is_cold and hit:
                    streak += 1
                else:
                    # Streak ended, record
                    if streak >= 1 and d < n_days:
                        if is_cold:
                            cold_streak_total[streak] += 1
                            if hit:
                                cold_streak_hits[streak] += 1
                        else:
                            hot_streak_total[streak] += 1
                            if not hit:
                                hot_streak_hits[streak] += 1
                    streak = 1 if (hit if not is_cold else not hit) else 0
                    is_cold = not hit
                    if not is_cold and hit:
                        streak = 1
                    elif is_cold and not hit:
                        streak = 1
                    else:
                        streak = 0

    # Simpler approach: for each cell, at each day, compute current cold/hot streak length
    cold_streak_hits2 = defaultdict(int)
    cold_streak_total2 = defaultdict(int)
    hot_streak_hits2 = defaultdict(int)
    hot_streak_total2 = defaultdict(int)

    for qi in range(N_QUANTILES):
        for ci in range(N_COLS):
            for d in range(1, n_days):
                # Look back: how many consecutive misses/hits before day d?
                cold_len = 0
                for k in range(d - 1, -1, -1):
                    if not traj[k, qi, ci]:
                        cold_len += 1
                    else:
                        break

                hot_len = 0
                for k in range(d - 1, -1, -1):
                    if traj[k, qi, ci]:
                        hot_len += 1
                    else:
                        break

                if cold_len >= 1:
                    cl = min(cold_len, max_streak)
                    cold_streak_total2[cl] += 1
                    if traj[d, qi, ci]:
                        cold_streak_hits2[cl] += 1

                if hot_len >= 1:
                    hl = min(hot_len, max_streak)
                    hot_streak_total2[hl] += 1
                    if traj[d, qi, ci]:
                        hot_streak_hits2[hl] += 1

    cold_results = {}
    for s in range(1, max_streak + 1):
        if cold_streak_total2[s] >= 20:
            rate = cold_streak_hits2[s] / cold_streak_total2[s]
            p = binomial_p_value(cold_streak_hits2[s], cold_streak_total2[s], BASELINE)
            cold_results[s] = {
                "rate": round(rate, 4),
                "total": int(cold_streak_total2[s]),
                "hits": int(cold_streak_hits2[s]),
                "p_value": round(p, 6),
                "lift_pct": round((rate - BASELINE) / BASELINE * 100, 1),
            }

    hot_results = {}
    for s in range(1, max_streak + 1):
        if hot_streak_total2[s] >= 20:
            rate = hot_streak_hits2[s] / hot_streak_total2[s]
            p = binomial_p_value(hot_streak_hits2[s], hot_streak_total2[s], BASELINE)
            hot_results[s] = {
                "rate": round(rate, 4),
                "total": int(hot_streak_total2[s]),
                "hits": int(hot_streak_hits2[s]),
                "p_value": round(p, 6),
                "lift_pct": round((rate - BASELINE) / BASELINE * 100, 1),
            }

    print(f"  连冷N天后命中率 (均值回归检验):")
    for s in sorted(cold_results.keys()):
        r = cold_results[s]
        sig = "*" if r["p_value"] < 0.05 else ""
        print(f"    冷{s}天: {r['rate']*100:.1f}% (n={r['total']}, lift={r['lift_pct']:+.1f}%) {sig}")

    print(f"\n  连热N天后继续命中率 (热手检验):")
    for s in sorted(hot_results.keys()):
        r = hot_results[s]
        print(f"    热{s}天: {r['rate']*100:.1f}% (n={r['total']}, lift={r['lift_pct']:+.1f}%)")

    return {
        "cold_streak_reversal": cold_results,
        "hot_streak_continuation": hot_results,
    }


# ── Experiment 2c: Density Day Detector ──────────────────────────────


def exp_2c_density_day_detector(data: list[GridDay]) -> dict:
    """
    前N天的格子命中总数 → 能否预测今日密度?
    密度 = 某策略命中数 / 选号数
    """
    print("\n=== E14-2c: Density Day Detector ===")
    traj = build_trajectory_matrix(data)
    n_days = len(data)

    # 每天的整体命中格子数
    daily_cell_hits = np.array([traj[d].sum() for d in range(n_days)])
    mean_hits = daily_cell_hits.mean()
    std_hits = daily_cell_hits.std()

    print(f"  每日命中格子数: mean={mean_hits:.1f}, std={std_hits:.1f}, "
          f"min={daily_cell_hits.min()}, max={daily_cell_hits.max()}")

    # 前N天平均命中数 → 今日命中数的相关性
    lookbacks = [1, 2, 3, 5, 7]
    correlations = {}
    for lb in lookbacks:
        x = []  # 前lb天平均
        y = []  # 今日
        for d in range(lb, n_days):
            x.append(daily_cell_hits[d - lb:d].mean())
            y.append(daily_cell_hits[d])
        r, p = sp_stats.pearsonr(x, y)
        correlations[lb] = {
            "pearson_r": round(r, 4),
            "p_value": round(p, 6),
            "n": len(x),
        }
        sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
        print(f"  前{lb}天平均 → 今日: r={r:.4f}, p={p:.4f} {sig}")

    # 高密度日特征: 命中 ≥ mean+1σ 的日子, 前3天有什么特征?
    high_density_threshold = mean_hits + std_hits
    high_days = [d for d in range(3, n_days) if daily_cell_hits[d] >= high_density_threshold]
    normal_days = [d for d in range(3, n_days) if daily_cell_hits[d] < high_density_threshold]

    # 前3天平均命中数
    high_prev3 = [daily_cell_hits[d - 3:d].mean() for d in high_days]
    normal_prev3 = [daily_cell_hits[d - 3:d].mean() for d in normal_days]

    if high_prev3 and normal_prev3:
        t_stat, t_p = sp_stats.ttest_ind(high_prev3, normal_prev3)
        print(f"\n  高密度日 (≥{high_density_threshold:.0f}格子): {len(high_days)}天")
        print(f"  高密度日前3天均值: {np.mean(high_prev3):.1f} vs 普通日: {np.mean(normal_prev3):.1f}")
        print(f"  t-test: t={t_stat:.3f}, p={t_p:.4f}")
    else:
        t_stat, t_p = 0.0, 1.0

    # 逐行(quantile)密度: 某分位前3天命中多 → 今天该分位也命中多?
    row_correlations = {}
    for qi in range(N_QUANTILES):
        row_hits = np.array([traj[d, qi, :].sum() for d in range(n_days)])
        x = [row_hits[d - 3:d].mean() for d in range(3, n_days)]
        y = [row_hits[d] for d in range(3, n_days)]
        r, p = sp_stats.pearsonr(x, y)
        row_correlations[QUANTILE_LABELS[qi]] = {
            "pearson_r": round(r, 4),
            "p_value": round(p, 6),
        }

    print(f"\n  逐分位行 前3天→今日相关性:")
    for q, info in row_correlations.items():
        sig = "*" if info["p_value"] < 0.05 else ""
        print(f"    q{q}: r={info['pearson_r']:.4f}, p={info['p_value']:.4f} {sig}")

    # 逐列(position)密度
    col_correlations = {}
    for ci in range(N_COLS):
        col_hits = np.array([traj[d, :, ci].sum() for d in range(n_days)])
        x = [col_hits[d - 3:d].mean() for d in range(3, n_days)]
        y = [col_hits[d] for d in range(3, n_days)]
        r, p = sp_stats.pearsonr(x, y)
        col_correlations[ci + 1] = {
            "pearson_r": round(r, 4),
            "p_value": round(p, 6),
        }

    return {
        "daily_cell_hits_stats": {
            "mean": round(float(mean_hits), 2),
            "std": round(float(std_hits), 2),
            "min": int(daily_cell_hits.min()),
            "max": int(daily_cell_hits.max()),
        },
        "lookback_correlations": correlations,
        "high_density_analysis": {
            "threshold": round(float(high_density_threshold), 1),
            "n_high_days": len(high_days),
            "n_normal_days": len(normal_days),
            "high_prev3_mean": round(float(np.mean(high_prev3)), 2) if high_prev3 else 0,
            "normal_prev3_mean": round(float(np.mean(normal_prev3)), 2) if normal_prev3 else 0,
            "t_stat": round(float(t_stat), 4),
            "t_p": round(float(t_p), 6),
        },
        "row_correlations": row_correlations,
        "col_correlations": {str(k): v for k, v in col_correlations.items()},
    }


# ── Experiment 2d: Dynamic Cell Selector ─────────────────────────────


def exp_2d_dynamic_selector(data: list[GridDay]) -> dict:
    """
    基于前3天轨迹, 动态选择"即将命中"的格子, 对比固定格子。

    策略:
    A) 固定18格子 (baseline, WE_FIXED_10_CELLS)
    B) Markov高概率格子: 选P(hit|recent_state)>30%的格子
    C) 冷转热格子: 连冷3天的格子
    D) 热延续格子: 连热2天的格子
    E) 组合: C∪D
    """
    print("\n=== E14-2d: Dynamic Cell Selector ===")
    traj = build_trajectory_matrix(data)
    n_days = len(data)

    # 固定格子baseline (from we_grid_picker.py WE_FIXED_10_CELLS top-18)
    from Tools.we_grid_picker import WE_FIXED_10_CELLS
    fixed_cells = set((qi, ci) for qi, ci in WE_FIXED_10_CELLS)

    # Walk-forward: 训练60% 学习 Markov, 测试40%
    split = int(n_days * 0.6)

    # 训练阶段: 学习每格子的Markov转移
    train_markov = {}  # (qi, ci) → {state: rate}
    for qi in range(N_QUANTILES):
        for ci in range(N_COLS):
            state_hits = defaultdict(int)
            state_total = defaultdict(int)
            for d in range(3, split):
                state = (traj[d-3, qi, ci], traj[d-2, qi, ci], traj[d-1, qi, ci])
                state_total[state] += 1
                if traj[d, qi, ci]:
                    state_hits[state] += 1
            rates = {}
            for s, total in state_total.items():
                if total >= 5:
                    rates[s] = state_hits[s] / total
            train_markov[(qi, ci)] = rates

    # 测试阶段: 5种策略逐日选号
    strategies = {
        "A_fixed18": [],        # 固定18格子
        "B_markov_gt30": [],    # Markov P>30%
        "B_markov_gt35": [],    # Markov P>35%
        "C_cold3": [],          # 连冷3天
        "D_hot2": [],           # 连热2天
        "E_cold3_or_hot2": [],  # C∪D
        "F_markov_top20": [],   # Markov前20格子
        "G_cold3_and_markov": [],  # C∩B
    }

    for d in range(max(3, split), n_days):
        actual = data[d].actual
        grid = data[d].grid

        # Strategy A: 固定格子
        a_nums = set()
        for qi, ci in fixed_cells:
            v = grid[qi, ci]
            if 1 <= v <= 80:
                a_nums.add(v)
        strategies["A_fixed18"].append((a_nums, actual))

        # 计算每格子当前state & Markov概率
        cell_probs = {}
        for qi in range(N_QUANTILES):
            for ci in range(N_COLS):
                state = (traj[d-3, qi, ci], traj[d-2, qi, ci], traj[d-1, qi, ci])
                rates = train_markov.get((qi, ci), {})
                prob = rates.get(state, BASELINE)
                cell_probs[(qi, ci)] = prob

        # Strategy B: Markov P>30%
        b30_nums = set()
        b35_nums = set()
        for (qi, ci), prob in cell_probs.items():
            v = grid[qi, ci]
            if 1 <= v <= 80:
                if prob > 0.30:
                    b30_nums.add(v)
                if prob > 0.35:
                    b35_nums.add(v)
        strategies["B_markov_gt30"].append((b30_nums, actual))
        strategies["B_markov_gt35"].append((b35_nums, actual))

        # Strategy C: 连冷3天
        c_nums = set()
        for qi in range(N_QUANTILES):
            for ci in range(N_COLS):
                if not traj[d-1, qi, ci] and not traj[d-2, qi, ci] and not traj[d-3, qi, ci]:
                    v = grid[qi, ci]
                    if 1 <= v <= 80:
                        c_nums.add(v)
        strategies["C_cold3"].append((c_nums, actual))

        # Strategy D: 连热2天
        d_nums = set()
        for qi in range(N_QUANTILES):
            for ci in range(N_COLS):
                if traj[d-1, qi, ci] and traj[d-2, qi, ci]:
                    v = grid[qi, ci]
                    if 1 <= v <= 80:
                        d_nums.add(v)
        strategies["D_hot2"].append((d_nums, actual))

        # Strategy E: C∪D
        e_nums = c_nums | d_nums
        strategies["E_cold3_or_hot2"].append((e_nums, actual))

        # Strategy F: Markov top-20 cells by probability
        sorted_cells = sorted(cell_probs.items(), key=lambda x: -x[1])[:20]
        f_nums = set()
        for (qi, ci), _ in sorted_cells:
            v = grid[qi, ci]
            if 1 <= v <= 80:
                f_nums.add(v)
        strategies["F_markov_top20"].append((f_nums, actual))

        # Strategy G: cold3 AND markov>30%
        g_nums = set()
        for qi in range(N_QUANTILES):
            for ci in range(N_COLS):
                if (not traj[d-1, qi, ci] and not traj[d-2, qi, ci]
                        and not traj[d-3, qi, ci] and cell_probs.get((qi, ci), 0) > 0.30):
                    v = grid[qi, ci]
                    if 1 <= v <= 80:
                        g_nums.add(v)
        strategies["G_cold3_and_markov"].append((g_nums, actual))

    # 评估每个策略
    results = {}
    for name, daily in strategies.items():
        pools = [nums for nums, _ in daily]
        actuals = [act for _, act in daily]

        pool_sizes = [len(p) for p in pools]
        active_days = sum(1 for p in pools if len(p) > 0)

        if active_days == 0:
            results[name] = {"active_days": 0, "hit_rate": 0.0}
            continue

        # 命中统计
        total_hits = sum(len(p & a) for p, a in daily if len(p) > 0)
        total_pool = sum(len(p) for p in pools if len(p) > 0)
        hit_rate = total_hits / total_pool if total_pool else 0.0

        # 密度分布: 每天的 hits/pool
        daily_density = []
        for p, a in daily:
            if len(p) > 0:
                daily_density.append(len(p & a) / len(p))

        # 高密度日 (≥50% hit rate)
        high_density_days = sum(1 for d in daily_density if d >= 0.50)

        # p-value
        records = [{"pool": len(p), "hits": len(p & a), "prec": len(p & a) / len(p) if len(p) > 0 else 0}
                   for p, a in daily if len(p) > 0]
        p_value = compute_pool_stats(
            [p for p, _ in daily if len(p) > 0],
            [a for _, a in daily if len(next(iter([p for p, _ in daily if len(p) > 0]), set())) >= 0],
        )["p_value"] if active_days > 0 else 1.0

        results[name] = {
            "active_days": active_days,
            "total_days": len(daily),
            "coverage": round(active_days / len(daily), 3),
            "avg_pool": round(np.mean([s for s in pool_sizes if s > 0]), 1) if active_days else 0,
            "hit_rate": round(hit_rate, 4),
            "lift_pct": round((hit_rate - BASELINE) / BASELINE * 100, 1),
            "high_density_days_50pct": high_density_days,
            "density_mean": round(float(np.mean(daily_density)), 4) if daily_density else 0,
            "density_std": round(float(np.std(daily_density)), 4) if daily_density else 0,
            "density_max": round(float(np.max(daily_density)), 4) if daily_density else 0,
        }

    print(f"\n  测试窗口: {n_days - split}天 (day {split} ~ {n_days-1})")
    print(f"\n  {'Strategy':<25} {'Active':>6} {'Pool':>6} {'HitRate':>8} {'Lift':>7} {'≥50%密度':>8} {'DensMax':>8}")
    print(f"  {'-'*70}")
    for name, r in results.items():
        if r["active_days"] > 0:
            print(f"  {name:<25} {r['active_days']:>6} {r.get('avg_pool', 0):>6.1f} "
                  f"{r['hit_rate']*100:>7.1f}% {r['lift_pct']:>+6.1f}% "
                  f"{r['high_density_days_50pct']:>8} {r['density_max']*100:>7.1f}%")
        else:
            print(f"  {name:<25} {'(inactive)':>50}")

    return results


# ── Experiment 2e: Burst Strategy ─────────────────────────────────────


def exp_2e_burst_strategy(data: list[GridDay]) -> dict:
    """
    爆发策略: 只在触发条件满足时出手。
    追求的不是日均命中率, 而是出手日的密度 (e.g., 选20中18)。

    触发条件候选:
    T1: 前3天平均格子命中数 > mean+0.5σ (高基线日)
    T2: 前3天有≥2个"高密度行" (某quantile行命中≥7/20)
    T3: Markov高概率格子数 ≥ 25 (>30%概率的格子特别多)
    T4: 前1天格子命中数 ≥ mean+1σ (单日爆发后)
    T5: 连续2天命中格子数递增
    """
    print("\n=== E14-2e: Burst Strategy ===")
    traj = build_trajectory_matrix(data)
    n_days = len(data)

    daily_cell_hits = np.array([traj[d].sum() for d in range(n_days)])
    mean_hits = daily_cell_hits.mean()
    std_hits = daily_cell_hits.std()

    # Walk-forward split
    split = int(n_days * 0.6)

    # 训练阶段: 学Markov (same as 2d)
    train_markov = {}
    for qi in range(N_QUANTILES):
        for ci in range(N_COLS):
            state_hits = defaultdict(int)
            state_total = defaultdict(int)
            for d in range(3, split):
                state = (traj[d-3, qi, ci], traj[d-2, qi, ci], traj[d-1, qi, ci])
                state_total[state] += 1
                if traj[d, qi, ci]:
                    state_hits[state] += 1
            rates = {}
            for s, total in state_total.items():
                if total >= 5:
                    rates[s] = state_hits[s] / total
            train_markov[(qi, ci)] = rates

    # 测试阶段
    trigger_results = {
        "T1_high_baseline": [],
        "T2_high_density_rows": [],
        "T3_many_markov_cells": [],
        "T4_yesterday_burst": [],
        "T5_increasing_2days": [],
        "T_combined_T1_T3": [],
        "baseline_all_days": [],
    }

    for d in range(max(3, split), n_days):
        actual = data[d].actual
        grid = data[d].grid

        # 今日实际命中 (用于评估)
        today_hits = traj[d].sum()

        # 选号策略: Markov top-20 cells的号码
        cell_probs = {}
        for qi in range(N_QUANTILES):
            for ci in range(N_COLS):
                state = (traj[d-3, qi, ci], traj[d-2, qi, ci], traj[d-1, qi, ci])
                rates = train_markov.get((qi, ci), {})
                cell_probs[(qi, ci)] = rates.get(state, BASELINE)

        sorted_cells = sorted(cell_probs.items(), key=lambda x: -x[1])[:30]
        selection_nums = set()
        for (qi, ci), _ in sorted_cells:
            v = grid[qi, ci]
            if 1 <= v <= 80:
                selection_nums.add(v)
            if len(selection_nums) >= 20:
                break

        hits = len(selection_nums & actual)
        pool = len(selection_nums)
        density = hits / pool if pool > 0 else 0

        info = {
            "hits": hits,
            "pool": pool,
            "density": density,
            "today_cell_hits": int(today_hits),
        }

        # Baseline: 每天都出手
        trigger_results["baseline_all_days"].append(info)

        # T1: 前3天平均 > mean+0.5σ
        prev3_mean = daily_cell_hits[d - 3:d].mean()
        if prev3_mean > mean_hits + 0.5 * std_hits:
            trigger_results["T1_high_baseline"].append(info)

        # T2: 前3天有≥2个"高密度行"
        high_row_days = 0
        for k in range(d - 3, d):
            high_rows = sum(1 for qi in range(N_QUANTILES) if traj[k, qi, :].sum() >= 7)
            if high_rows >= 2:
                high_row_days += 1
        if high_row_days >= 2:
            trigger_results["T2_high_density_rows"].append(info)

        # T3: Markov高概率格子 ≥ 25
        high_prob_cells = sum(1 for p in cell_probs.values() if p > 0.30)
        if high_prob_cells >= 25:
            trigger_results["T3_many_markov_cells"].append(info)

        # T4: 前1天 ≥ mean+1σ
        if daily_cell_hits[d - 1] >= mean_hits + std_hits:
            trigger_results["T4_yesterday_burst"].append(info)

        # T5: 连续2天递增
        if daily_cell_hits[d - 1] > daily_cell_hits[d - 2] > daily_cell_hits[d - 3]:
            trigger_results["T5_increasing_2days"].append(info)

        # Combined T1 & T3
        if prev3_mean > mean_hits + 0.5 * std_hits and high_prob_cells >= 25:
            trigger_results["T_combined_T1_T3"].append(info)

    print(f"  测试窗口: {n_days - max(3, split)}天")
    print(f"  选号策略: Markov top-30 cells → ≤20个号码")
    print(f"\n  {'Trigger':<25} {'Fire':>5} {'Coverage':>8} {'AvgPool':>8} {'HitRate':>8} "
          f"{'AvgDens':>8} {'MaxDens':>8} {'≥50%':>5} {'≥60%':>5} {'≥70%':>5}")
    print(f"  {'-'*95}")

    summary = {}
    for name, records in trigger_results.items():
        if not records:
            print(f"  {name:<25} {'(never fired)':>70}")
            summary[name] = {"fired": 0}
            continue

        n_fire = len(records)
        total_days = len(trigger_results["baseline_all_days"])
        avg_pool = np.mean([r["pool"] for r in records])
        total_hits = sum(r["hits"] for r in records)
        total_pool = sum(r["pool"] for r in records)
        hit_rate = total_hits / total_pool if total_pool else 0
        densities = [r["density"] for r in records]
        avg_dens = np.mean(densities)
        max_dens = np.max(densities)
        ge50 = sum(1 for d in densities if d >= 0.50)
        ge60 = sum(1 for d in densities if d >= 0.60)
        ge70 = sum(1 for d in densities if d >= 0.70)

        print(f"  {name:<25} {n_fire:>5} {n_fire/total_days*100:>7.1f}% {avg_pool:>7.1f} "
              f"{hit_rate*100:>7.1f}% {avg_dens*100:>7.1f}% {max_dens*100:>7.1f}% "
              f"{ge50:>5} {ge60:>5} {ge70:>5}")

        summary[name] = {
            "fired": n_fire,
            "coverage_pct": round(n_fire / total_days * 100, 1),
            "avg_pool": round(float(avg_pool), 1),
            "hit_rate": round(hit_rate, 4),
            "lift_pct": round((hit_rate - BASELINE) / BASELINE * 100, 1),
            "avg_density": round(float(avg_dens), 4),
            "max_density": round(float(max_dens), 4),
            "ge50_days": ge50,
            "ge60_days": ge60,
            "ge70_days": ge70,
        }

    return summary


# ── Experiment 2f: Value-Level Trajectory (号码层轨迹) ─────────────────


def exp_2f_value_trajectory(data: list[GridDay]) -> dict:
    """
    区分格子位置记忆 vs 格子值记忆。
    格子值=号码, 号码有D-3回收期 (E13已验证)。

    分析: 格子(qi,ci)今天的值n, 如果n在前3天的actual中:
      → 格子命中率是否低于baseline? (号码已"用过", 回收期未到)
    格子值n如果在前3天NOT in actual:
      → 命中率是否高于baseline? (号码"新鲜")
    """
    print("\n=== E14-2f: Value-Level Trajectory (号码新鲜度 at 格子层) ===")
    n_days = len(data)

    fresh_hits = 0   # 号码在前3天未开出, 今天格子命中
    fresh_total = 0
    stale_hits = 0   # 号码在前3天已开出, 今天格子命中
    stale_total = 0

    for d in range(3, n_days):
        actual = data[d].actual
        grid = data[d].grid

        # 前3天的所有开奖号码
        recent_actuals = set()
        for k in range(1, 4):
            recent_actuals |= data[d - k].actual

        for qi in range(N_QUANTILES):
            for ci in range(N_COLS):
                v = grid[qi, ci]
                if v < 1 or v > 80:
                    continue
                is_hit = v in actual
                is_stale = v in recent_actuals

                if is_stale:
                    stale_total += 1
                    if is_hit:
                        stale_hits += 1
                else:
                    fresh_total += 1
                    if is_hit:
                        fresh_hits += 1

    fresh_rate = fresh_hits / fresh_total if fresh_total else 0
    stale_rate = stale_hits / stale_total if stale_total else 0

    # 统计检验
    fresh_p = binomial_p_value(fresh_hits, fresh_total, BASELINE)
    stale_p = 1.0 - binomial_p_value(stale_hits, stale_total, BASELINE) if stale_total else 1.0

    # 逐D-N细分
    dn_results = {}
    for lookback in [1, 2, 3, 5, 7]:
        f_h, f_t, s_h, s_t = 0, 0, 0, 0
        for d in range(lookback, n_days):
            actual = data[d].actual
            grid = data[d].grid
            recent = set()
            for k in range(1, lookback + 1):
                if d - k >= 0:
                    recent |= data[d - k].actual

            for qi in range(N_QUANTILES):
                for ci in range(N_COLS):
                    v = grid[qi, ci]
                    if v < 1 or v > 80:
                        continue
                    if v in recent:
                        s_t += 1
                        if v in actual:
                            s_h += 1
                    else:
                        f_t += 1
                        if v in actual:
                            f_h += 1

        fr = f_h / f_t if f_t else 0
        sr = s_h / s_t if s_t else 0
        dn_results[lookback] = {
            "fresh_rate": round(fr, 4),
            "fresh_n": f_t,
            "stale_rate": round(sr, 4),
            "stale_n": s_t,
            "delta": round(fr - sr, 4),
            "fresh_p": round(binomial_p_value(f_h, f_t, BASELINE), 6),
        }

    print(f"  D-3基准: fresh={fresh_rate*100:.2f}% (n={fresh_total}), stale={stale_rate*100:.2f}% (n={stale_total})")
    print(f"  Delta: {(fresh_rate-stale_rate)*100:+.2f}pp")
    print(f"\n  逐D-N细分:")
    for lb, r in sorted(dn_results.items()):
        print(f"    D-{lb}: fresh={r['fresh_rate']*100:.2f}% stale={r['stale_rate']*100:.2f}% "
              f"Δ={r['delta']*100:+.2f}pp (fresh_p={r['fresh_p']:.4f})")

    return {
        "fresh_rate": round(fresh_rate, 4),
        "stale_rate": round(stale_rate, 4),
        "fresh_n": fresh_total,
        "stale_n": stale_total,
        "delta_pp": round((fresh_rate - stale_rate) * 100, 2),
        "dn_breakdown": dn_results,
    }


# ── Main ──────────────────────────────────────────────────────────────


def main():
    print("=" * 70)
    print("E14: WE Grid Cell Trajectory Tracking & Density Prediction")
    print("=" * 70)

    print("\nLoading data...")
    data = load_all_grid_data()
    print(f"  Loaded {len(data)} grid days ({data[0].date} ~ {data[-1].date})")
    print(f"  Grid shape: {data[0].grid.shape}")

    results = {}

    # 2a: Markov
    results["2a_markov"] = exp_2a_cell_markov(data)

    # 2b: Streak reversal
    results["2b_streak"] = exp_2b_streak_reversal(data)

    # 2c: Density day detector
    results["2c_density"] = exp_2c_density_day_detector(data)

    # 2d: Dynamic selector
    results["2d_dynamic"] = exp_2d_dynamic_selector(data)

    # 2e: Burst strategy
    results["2e_burst"] = exp_2e_burst_strategy(data)

    # 2f: Value trajectory
    results["2f_value_traj"] = exp_2f_value_trajectory(data)

    # Save results
    output_path = RESULTS_DIR / "e14_full_results.json"

    def make_serializable(obj):
        if isinstance(obj, dict):
            return {str(k): make_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, (list, tuple)):
            return [make_serializable(x) for x in obj]
        elif isinstance(obj, (np.integer, np.int64)):
            return int(obj)
        elif isinstance(obj, (np.floating, np.float64)):
            return float(obj)
        elif isinstance(obj, np.bool_):
            return bool(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        return obj

    with open(output_path, "w") as f:
        json.dump(make_serializable(results), f, indent=2, ensure_ascii=False)

    print(f"\n{'='*70}")
    print(f"结果已保存: {output_path}")
    print(f"{'='*70}")

    # Executive summary
    print("\n" + "=" * 70)
    print("E14 EXECUTIVE SUMMARY")
    print("=" * 70)

    # 2a summary
    m = results["2a_markov"]
    print(f"\n2a Markov: ACF(1)均值={m['acf1_mean']:.4f}, "
          f"显著ACF格子={m['n_significant_acf']}/180")
    best_state = max(m["global_markov"].items(), key=lambda x: x[1]["rate"])
    worst_state = min(m["global_markov"].items(), key=lambda x: x[1]["rate"])
    print(f"    最高state: {best_state[0]} → {best_state[1]['rate']*100:.1f}%")
    print(f"    最低state: {worst_state[0]} → {worst_state[1]['rate']*100:.1f}%")

    # 2f summary (most important for mechanism)
    vt = results["2f_value_traj"]
    print(f"\n2f 号码新鲜度: fresh={vt['fresh_rate']*100:.2f}% vs stale={vt['stale_rate']*100:.2f}%")
    print(f"    Δ={vt['delta_pp']:+.2f}pp → {'号码层有信号!' if abs(vt['delta_pp']) > 0.5 else '无显著差异'}")

    return results


if __name__ == "__main__":
    main()
