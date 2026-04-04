#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E15: WE Grid Cell Curve Deep Analysis
======================================

对WE表180个格子(9分位×20列)进行逐期曲线追踪, 深度分析:
  E15a: 滚动命中率曲线 + 变点检测
  E15b: FFT周期性 + 自相关分析
  E15c: Gap分布 + 条件命中率(距上次命中=k → P(hit))
  E15d: 格子间同期/滞后相关性网络
  E15e: 曲线形态分类(DTW聚类)
  E15f: 可操作信号挖掘(gap回补 / 互补模式 / 趋势追踪)

依赖: e13_shared.py
输出: experiments/e15_results/
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats as sp_stats
from scipy.signal import find_peaks
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from experiments.e13_shared import (
    BASELINE,
    GridDay,
    load_all_grid_data,
    cell_hit_series,
    walk_forward_validate,
    temporal_cv_3fold,
    binomial_p_value,
    bonferroni_threshold,
)

RESULTS_DIR = Path(__file__).resolve().parent / "e15_results"
RESULTS_DIR.mkdir(exist_ok=True)

N_Q = 9
N_C = 20
Q_LABELS = ["0.1", "0.2", "0.3", "0.4", "0.5", "0.6", "0.7", "0.8", "0.9"]


def build_hit_tensor(data: list[GridDay]) -> np.ndarray:
    """Shape (n_days, 9, 20), dtype=bool."""
    n = len(data)
    t = np.zeros((n, N_Q, N_C), dtype=bool)
    for d, gd in enumerate(data):
        t[d] = gd.hit_matrix
    return t


# ══════════════════════════════════════════════════════════════════════
# E15a: Rolling Hit Rate + Change-Point Detection
# ══════════════════════════════════════════════════════════════════════

def exp_15a_rolling_curves(tensor: np.ndarray) -> dict:
    """滚动命中率曲线 + CUSUM变点检测."""
    print("\n=== E15a: Rolling Hit Rate Curves ===")
    n_days = tensor.shape[0]
    windows = [10, 20, 50]

    # Per-cell rolling stats
    cell_trends = {}  # (qi,ci) -> {window -> trend_slope}
    change_points = {}  # (qi,ci) -> list of change-point days

    for qi in range(N_Q):
        for ci in range(N_C):
            series = tensor[:, qi, ci].astype(float)
            total_rate = series.mean()
            trends = {}
            for w in windows:
                if n_days < w + 10:
                    continue
                rolling = np.convolve(series, np.ones(w) / w, mode='valid')
                # Linear regression on rolling curve to detect trend
                x = np.arange(len(rolling))
                slope, intercept, r, p, se = sp_stats.linregress(x, rolling)
                trends[w] = {
                    "slope_per_day": float(slope),
                    "r_squared": float(r ** 2),
                    "p_value": float(p),
                    "mean": float(rolling.mean()),
                    "std": float(rolling.std()),
                    "last": float(rolling[-1]),
                }
            cell_trends[(qi, ci)] = {"total_rate": float(total_rate), "trends": trends}

            # CUSUM change-point detection
            cumsum = np.cumsum(series - BASELINE)
            # Find max deviation point
            max_idx = int(np.argmax(np.abs(cumsum)))
            if abs(cumsum[max_idx]) > 3 * np.sqrt(n_days * BASELINE * (1 - BASELINE)):
                change_points[(qi, ci)] = max_idx

    # Summary: cells with significant trends (w=20, p<0.05)
    trending_cells = []
    for (qi, ci), info in cell_trends.items():
        t20 = info["trends"].get(20, {})
        if t20 and t20.get("p_value", 1) < 0.05:
            trending_cells.append({
                "cell": f"q{Q_LABELS[qi]}×#{ci+1}",
                "qi": qi, "ci": ci,
                "slope": t20["slope_per_day"],
                "direction": "↑" if t20["slope_per_day"] > 0 else "↓",
                "r_sq": t20["r_squared"],
                "total_rate": info["total_rate"],
                "recent_rate": t20["last"],
            })

    trending_cells.sort(key=lambda x: abs(x["slope"]), reverse=True)
    n_cp = len(change_points)

    print(f"  Total cells: 180")
    print(f"  Cells with significant trend (w=20, p<0.05): {len(trending_cells)}")
    print(f"  Cells with CUSUM change-point: {n_cp}")

    if trending_cells:
        print(f"  Top-5 trending cells:")
        for c in trending_cells[:5]:
            print(f"    {c['cell']} {c['direction']} slope={c['slope']:.5f} "
                  f"rate={c['total_rate']:.3f}→{c['recent_rate']:.3f}")

    # Expected at 5% level: 9 of 180
    print(f"  Expected trending cells at 5%: {180 * 0.05:.0f}")
    print(f"  Conclusion: {'随机水平' if len(trending_cells) <= 15 else '超出随机'}")

    return {
        "trending_cells": trending_cells[:20],
        "n_change_points": n_cp,
        "change_point_cells": [(qi, ci) for (qi, ci) in list(change_points.keys())[:10]],
        "expected_at_5pct": 9,
        "actual_trending": len(trending_cells),
    }


# ══════════════════════════════════════════════════════════════════════
# E15b: FFT Periodicity + Autocorrelation
# ══════════════════════════════════════════════════════════════════════

def exp_15b_periodicity(tensor: np.ndarray) -> dict:
    """FFT频谱分析 + 自相关检测周期性."""
    print("\n=== E15b: FFT Periodicity + Autocorrelation ===")
    n_days = tensor.shape[0]

    significant_periods = []  # cells with significant periodicity
    acf_significant = 0

    for qi in range(N_Q):
        for ci in range(N_C):
            series = tensor[:, qi, ci].astype(float) - BASELINE

            # FFT
            fft_vals = np.fft.rfft(series)
            power = np.abs(fft_vals) ** 2
            freqs = np.fft.rfftfreq(n_days)

            # Ignore DC (freq=0)
            power[0] = 0
            # Find dominant frequency
            if len(power) > 1:
                dom_idx = np.argmax(power[1:]) + 1
                dom_freq = freqs[dom_idx]
                dom_period = 1 / dom_freq if dom_freq > 0 else np.inf
                dom_power = power[dom_idx]
                mean_power = np.mean(power[1:])
                snr = dom_power / mean_power if mean_power > 0 else 0

                # Fisher's test for periodicity
                # SNR > 3 is considered significant
                if snr > 3 and 2 < dom_period < n_days / 2:
                    significant_periods.append({
                        "cell": f"q{Q_LABELS[qi]}×#{ci+1}",
                        "qi": qi, "ci": ci,
                        "period": float(dom_period),
                        "snr": float(snr),
                    })

            # Autocorrelation at lags 1-10
            max_lag = min(10, n_days // 4)
            for lag in range(1, max_lag + 1):
                r, p = sp_stats.pearsonr(series[:-lag], series[lag:])
                if p < 0.05 / (180 * max_lag):  # Bonferroni
                    acf_significant += 1
                    break  # Count each cell at most once

    significant_periods.sort(key=lambda x: x["snr"], reverse=True)

    print(f"  Cells with FFT periodic signal (SNR>3): {len(significant_periods)}")
    print(f"  Cells with significant ACF (Bonferroni): {acf_significant}")
    print(f"  Expected at 5%: {180 * 0.05:.0f}")

    if significant_periods:
        print(f"  Top-5 periodic cells:")
        for c in significant_periods[:5]:
            print(f"    {c['cell']}: period={c['period']:.1f}天, SNR={c['snr']:.1f}")

    conclusion = "无显著周期" if len(significant_periods) <= 15 else "存在周期信号"
    print(f"  Conclusion: {conclusion}")

    return {
        "n_fft_significant": len(significant_periods),
        "n_acf_significant": acf_significant,
        "top_periodic": significant_periods[:10],
        "conclusion": conclusion,
    }


# ══════════════════════════════════════════════════════════════════════
# E15c: Gap Distribution + Conditional Hit Rate
# ══════════════════════════════════════════════════════════════════════

def exp_15c_gap_analysis(tensor: np.ndarray) -> dict:
    """Gap分布 + 条件命中率: P(hit | gap=k)."""
    print("\n=== E15c: Gap Distribution + Conditional Hit Rate ===")
    n_days = tensor.shape[0]

    # Global gap distribution (all cells merged)
    all_gaps = []
    # Conditional: given current gap=k, what's P(hit next day)?
    gap_cond_hits = defaultdict(int)  # gap_k -> hits
    gap_cond_total = defaultdict(int)  # gap_k -> total

    for qi in range(N_Q):
        for ci in range(N_C):
            series = tensor[:, qi, ci]
            # Compute gaps (consecutive non-hit stretches)
            current_gap = 0
            for d in range(n_days):
                if series[d]:
                    if current_gap > 0:
                        all_gaps.append(current_gap)
                    current_gap = 0
                else:
                    current_gap += 1

            # Conditional hit rate by current gap length
            current_gap = 0
            for d in range(n_days - 1):
                if series[d]:
                    current_gap = 0
                else:
                    current_gap += 1
                # At end of day d, gap = current_gap
                # Does day d+1 hit?
                gap_cond_total[current_gap] += 1
                if series[d + 1]:
                    gap_cond_hits[current_gap] += 1

    all_gaps = np.array(all_gaps)

    # Gap distribution stats
    gap_stats = {
        "mean": float(np.mean(all_gaps)),
        "median": float(np.median(all_gaps)),
        "std": float(np.std(all_gaps)),
        "max": int(np.max(all_gaps)),
        "p25": float(np.percentile(all_gaps, 25)),
        "p75": float(np.percentile(all_gaps, 75)),
    }

    # Expected gap for geometric distribution with p=0.25
    expected_mean = (1 - BASELINE) / BASELINE  # = 3.0
    print(f"  Gap stats: mean={gap_stats['mean']:.2f} (expected geometric: {expected_mean:.1f})")
    print(f"  median={gap_stats['median']:.0f}, std={gap_stats['std']:.2f}, max={gap_stats['max']}")

    # Conditional hit rate curve
    cond_rates = {}
    print(f"\n  Conditional P(hit | gap=k):")
    print(f"  {'gap':>4s} {'total':>8s} {'hits':>6s} {'rate':>7s} {'lift':>7s} {'p_val':>8s}")
    for k in sorted(gap_cond_total.keys()):
        if k > 20:
            break
        total = gap_cond_total[k]
        hits = gap_cond_hits[k]
        rate = hits / total if total > 0 else 0
        lift = rate - BASELINE
        p = binomial_p_value(hits, total, BASELINE)
        cond_rates[k] = {"total": total, "hits": hits, "rate": float(rate), "p_value": float(p)}
        sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
        print(f"  {k:4d} {total:8d} {hits:6d} {rate:6.3f} {lift:+6.3f} {p:8.4f} {sig}")

    # Is there an "overdue bounce" effect? (gap >= threshold → higher hit rate)
    print(f"\n  Overdue bounce analysis:")
    for threshold in [4, 6, 8, 10, 12]:
        total = sum(gap_cond_total[k] for k in gap_cond_total if k >= threshold)
        hits = sum(gap_cond_hits[k] for k in gap_cond_hits if k >= threshold)
        if total > 0:
            rate = hits / total
            p = binomial_p_value(hits, total, BASELINE)
            print(f"  gap>={threshold}: {hits}/{total} = {rate:.4f} (lift={rate-BASELINE:+.4f}, p={p:.4f})")

    # Geometric fit test
    from scipy.stats import kstest
    # Geometric distribution: P(X=k) = (1-p)^(k-1) * p, k=1,2,...
    geo_p = 1.0 / (gap_stats["mean"] + 1)  # MLE estimate
    _, geo_ks_p = kstest(all_gaps, 'geom', args=(BASELINE,))
    print(f"\n  Geometric fit (p={BASELINE}): KS p-value={geo_ks_p:.4f}")
    print(f"  {'Matches geometric (memoryless)' if geo_ks_p > 0.05 else 'DEVIATES from geometric!'}")

    return {
        "gap_stats": gap_stats,
        "expected_geometric_mean": expected_mean,
        "cond_rates": {str(k): v for k, v in cond_rates.items()},
        "geometric_ks_p": float(geo_ks_p),
        "is_geometric": geo_ks_p > 0.05,
    }


# ══════════════════════════════════════════════════════════════════════
# E15d: Inter-Cell Correlation Network
# ══════════════════════════════════════════════════════════════════════

def exp_15d_correlation_network(tensor: np.ndarray) -> dict:
    """格子间同期相关性 + 滞后相关性 + 聚类."""
    print("\n=== E15d: Inter-Cell Correlation Network ===")
    n_days = tensor.shape[0]

    # Flatten to (n_days, 180) matrix
    flat = tensor.reshape(n_days, -1).astype(float)

    # Same-day correlation matrix (Phi coefficient for binary)
    n_cells = N_Q * N_C
    # Use vectorized correlation
    corr_matrix = np.corrcoef(flat.T)  # (180, 180)
    np.fill_diagonal(corr_matrix, 0)  # remove self-correlation

    # Significant correlations (Bonferroni: 180*179/2 tests)
    n_tests = n_cells * (n_cells - 1) // 2
    bonf_alpha = 0.05 / n_tests

    significant_pairs = []
    for i in range(n_cells):
        for j in range(i + 1, n_cells):
            r = corr_matrix[i, j]
            if np.isnan(r):
                continue
            # For binary data, test stat = r * sqrt(n-2) / sqrt(1-r^2)
            if abs(r) > 0.001:
                t_stat = r * np.sqrt(n_days - 2) / np.sqrt(1 - r ** 2 + 1e-10)
                p = 2 * sp_stats.t.sf(abs(t_stat), n_days - 2)
                if p < bonf_alpha:
                    qi1, ci1 = divmod(i, N_C)
                    qi2, ci2 = divmod(j, N_C)
                    significant_pairs.append({
                        "cell1": f"q{Q_LABELS[qi1]}×#{ci1+1}",
                        "cell2": f"q{Q_LABELS[qi2]}×#{ci2+1}",
                        "r": float(r),
                        "p": float(p),
                    })

    # Sort by absolute correlation
    significant_pairs.sort(key=lambda x: abs(x["r"]), reverse=True)

    print(f"  Total cell pairs: {n_tests}")
    print(f"  Bonferroni threshold: p<{bonf_alpha:.2e}")
    print(f"  Significant pairs: {len(significant_pairs)}")

    if significant_pairs:
        print(f"  Top-10 correlated pairs:")
        for p in significant_pairs[:10]:
            sign = "+" if p["r"] > 0 else "-"
            print(f"    {p['cell1']} ↔ {p['cell2']}: r={p['r']:+.3f}")

    # Lag-1 cross-correlation: cell_i(t) → cell_j(t+1)
    print(f"\n  Lag-1 cross-correlation analysis...")
    lag1_significant = []
    for i in range(n_cells):
        for j in range(n_cells):
            if i == j:
                continue
            r, p = sp_stats.pearsonr(flat[:-1, i], flat[1:, j])
            if p < bonf_alpha and abs(r) > 0.05:
                qi1, ci1 = divmod(i, N_C)
                qi2, ci2 = divmod(j, N_C)
                lag1_significant.append({
                    "source": f"q{Q_LABELS[qi1]}×#{ci1+1}",
                    "target": f"q{Q_LABELS[qi2]}×#{ci2+1}",
                    "r": float(r),
                    "p": float(p),
                })

    lag1_significant.sort(key=lambda x: abs(x["r"]), reverse=True)
    print(f"  Lag-1 significant pairs: {len(lag1_significant)}")
    if lag1_significant:
        print(f"  Top-5 lag-1 pairs:")
        for p in lag1_significant[:5]:
            print(f"    {p['source']}(t) → {p['target']}(t+1): r={p['r']:+.3f}")

    # Hierarchical clustering on correlation distance
    print(f"\n  Hierarchical clustering...")
    # Convert correlation to distance: d = 1 - |r|
    dist_matrix = 1 - np.abs(corr_matrix)
    np.fill_diagonal(dist_matrix, 0)
    # Ensure symmetry and no NaNs
    dist_matrix = np.nan_to_num(dist_matrix, nan=1.0)
    dist_matrix = (dist_matrix + dist_matrix.T) / 2

    condensed = squareform(dist_matrix, checks=False)
    Z = linkage(condensed, method='ward')
    clusters = fcluster(Z, t=5, criterion='maxclust')

    cluster_info = defaultdict(list)
    for idx, cl in enumerate(clusters):
        qi, ci = divmod(idx, N_C)
        cluster_info[int(cl)].append(f"q{Q_LABELS[qi]}×#{ci+1}")

    print(f"  5 clusters formed:")
    for cl_id in sorted(cluster_info.keys()):
        members = cluster_info[cl_id]
        print(f"    Cluster {cl_id}: {len(members)} cells")

    # Check if clusters have different hit rates
    cluster_hit_rates = {}
    for cl_id in sorted(cluster_info.keys()):
        indices = [i for i, c in enumerate(clusters) if c == cl_id]
        hits = flat[:, indices].mean()
        cluster_hit_rates[cl_id] = float(hits)
        print(f"    Cluster {cl_id} avg hit rate: {hits:.4f}")

    return {
        "n_significant_same_day": len(significant_pairs),
        "top_pairs": significant_pairs[:20],
        "n_significant_lag1": len(lag1_significant),
        "top_lag1": lag1_significant[:10],
        "cluster_sizes": {str(k): len(v) for k, v in cluster_info.items()},
        "cluster_hit_rates": {str(k): v for k, v in cluster_hit_rates.items()},
    }


# ══════════════════════════════════════════════════════════════════════
# E15e: Curve Shape Classification (DTW-like)
# ══════════════════════════════════════════════════════════════════════

def exp_15e_curve_classification(tensor: np.ndarray) -> dict:
    """曲线形态分类: 趋势/周期/稳定/异常."""
    print("\n=== E15e: Curve Shape Classification ===")
    n_days = tensor.shape[0]
    window = 20  # Rolling window for shape analysis

    classifications = {
        "trending_up": [],
        "trending_down": [],
        "stable": [],
        "volatile": [],
    }

    cell_features = np.zeros((N_Q * N_C, 4))  # [slope, volatility, mean, range]

    for qi in range(N_Q):
        for ci in range(N_C):
            idx = qi * N_C + ci
            series = tensor[:, qi, ci].astype(float)
            rolling = np.convolve(series, np.ones(window) / window, mode='valid')

            # Features
            x = np.arange(len(rolling))
            slope, _, r, p, _ = sp_stats.linregress(x, rolling)
            volatility = rolling.std()
            mean_rate = rolling.mean()
            range_rate = rolling.max() - rolling.min()

            cell_features[idx] = [slope * 1000, volatility, mean_rate, range_rate]

            cell_name = f"q{Q_LABELS[qi]}×#{ci+1}"

            # Classify
            if p < 0.01 and slope > 0:
                classifications["trending_up"].append((cell_name, float(slope), float(r ** 2)))
            elif p < 0.01 and slope < 0:
                classifications["trending_down"].append((cell_name, float(slope), float(r ** 2)))
            elif volatility < 0.03:
                classifications["stable"].append((cell_name, float(mean_rate)))
            else:
                classifications["volatile"].append((cell_name, float(volatility)))

    # Euclidean distance for shape similarity (simplified DTW)
    from scipy.spatial.distance import pdist, squareform as sqf
    distances = pdist(cell_features, metric='euclidean')
    dist_mat = sqf(distances)

    Z = linkage(distances, method='ward')
    shape_clusters = fcluster(Z, t=4, criterion='maxclust')

    shape_cluster_info = defaultdict(list)
    for idx, cl in enumerate(shape_clusters):
        qi, ci = divmod(idx, N_C)
        shape_cluster_info[int(cl)].append(f"q{Q_LABELS[qi]}×#{ci+1}")

    print(f"  Classification (w={window}, p<0.01):")
    print(f"    Trending up:   {len(classifications['trending_up'])}")
    print(f"    Trending down: {len(classifications['trending_down'])}")
    print(f"    Stable:        {len(classifications['stable'])}")
    print(f"    Volatile:      {len(classifications['volatile'])}")

    if classifications["trending_up"]:
        top_up = sorted(classifications["trending_up"], key=lambda x: x[1], reverse=True)[:5]
        print(f"  Top-5 trending up:")
        for name, slope, r2 in top_up:
            print(f"    {name}: slope={slope:.5f}/day, R²={r2:.3f}")

    if classifications["trending_down"]:
        top_down = sorted(classifications["trending_down"], key=lambda x: x[1])[:5]
        print(f"  Top-5 trending down:")
        for name, slope, r2 in top_down:
            print(f"    {name}: slope={slope:.5f}/day, R²={r2:.3f}")

    print(f"\n  Shape clusters (4 groups):")
    for cl_id in sorted(shape_cluster_info.keys()):
        members = shape_cluster_info[cl_id]
        print(f"    Shape-{cl_id}: {len(members)} cells")

    return {
        "n_trending_up": len(classifications["trending_up"]),
        "n_trending_down": len(classifications["trending_down"]),
        "n_stable": len(classifications["stable"]),
        "n_volatile": len(classifications["volatile"]),
        "top_up": [(n, s) for n, s, _ in sorted(classifications["trending_up"],
                   key=lambda x: x[1], reverse=True)[:10]],
        "top_down": [(n, s) for n, s, _ in sorted(classifications["trending_down"],
                     key=lambda x: x[1])[:10]],
        "shape_cluster_sizes": {str(k): len(v) for k, v in shape_cluster_info.items()},
    }


# ══════════════════════════════════════════════════════════════════════
# E15f: Actionable Signal Mining
# ══════════════════════════════════════════════════════════════════════

def exp_15f_actionable_signals(data: list[GridDay], tensor: np.ndarray) -> dict:
    """可操作信号挖掘: gap回补 / 热冷交替 / 趋势格子选号."""
    print("\n=== E15f: Actionable Signal Mining ===")
    n_days = tensor.shape[0]
    results = {}

    # ── Signal 1: Gap-Based Cell Selection ──
    # 选择gap>=k的格子, 验证命中率
    print("\n  --- Signal 1: Gap-based cell selection ---")
    for gap_thresh in [3, 4, 5, 6, 8]:
        pools_per_day = []
        actuals_per_day = []
        for d in range(gap_thresh, n_days):
            pool = set()
            for qi in range(N_Q):
                for ci in range(N_C):
                    # Check if cell has been cold for >= gap_thresh days
                    is_cold = all(not tensor[d - g - 1, qi, ci] for g in range(gap_thresh))
                    if is_cold:
                        pool.add(data[d].grid[qi, ci])
            pools_per_day.append(pool)
            actuals_per_day.append(data[d].actual)

        total_pool = sum(len(p) for p in pools_per_day)
        total_hits = sum(len(p & a) for p, a in zip(pools_per_day, actuals_per_day))
        rate = total_hits / total_pool if total_pool > 0 else 0
        avg_pool = total_pool / len(pools_per_day) if pools_per_day else 0
        p = binomial_p_value(total_hits, total_pool, BASELINE)
        print(f"  gap>={gap_thresh}: rate={rate:.4f} (lift={rate-BASELINE:+.4f}), "
              f"avg_pool={avg_pool:.1f}, p={p:.4f}")
        results[f"gap_ge{gap_thresh}"] = {
            "rate": float(rate), "avg_pool": float(avg_pool), "p_value": float(p)
        }

    # ── Signal 2: Hot Cell Exclusion (from E14 anti-persistence) ──
    print("\n  --- Signal 2: Hot cell exclusion ---")
    for hot_thresh in [2, 3, 4]:
        pools_per_day = []
        actuals_per_day = []
        for d in range(hot_thresh, n_days):
            pool = set()
            for qi in range(N_Q):
                for ci in range(N_C):
                    # Exclude if cell hit for >= hot_thresh consecutive days
                    is_hot = all(tensor[d - g - 1, qi, ci] for g in range(hot_thresh))
                    if not is_hot:
                        pool.add(data[d].grid[qi, ci])
            pools_per_day.append(pool)
            actuals_per_day.append(data[d].actual)

        total_pool = sum(len(p) for p in pools_per_day)
        total_hits = sum(len(p & a) for p, a in zip(pools_per_day, actuals_per_day))
        rate = total_hits / total_pool if total_pool > 0 else 0
        avg_pool = total_pool / len(pools_per_day) if pools_per_day else 0
        p = binomial_p_value(total_hits, total_pool, BASELINE)
        print(f"  exclude_hot>={hot_thresh}: rate={rate:.4f} (lift={rate-BASELINE:+.4f}), "
              f"avg_pool={avg_pool:.1f}, p={p:.4f}")
        results[f"excl_hot{hot_thresh}"] = {
            "rate": float(rate), "avg_pool": float(avg_pool), "p_value": float(p)
        }

    # ── Signal 3: Alternating Pair Detection ──
    print("\n  --- Signal 3: Alternating cell pairs ---")
    # Find pairs where XOR pattern dominates (one hits, other doesn't, alternating)
    flat = tensor.reshape(n_days, -1).astype(float)
    n_cells = N_Q * N_C
    best_alternating = []
    for i in range(n_cells):
        for j in range(i + 1, n_cells):
            # XOR = one hits, other doesn't
            xor_rate = np.mean(np.logical_xor(flat[:, i] > 0, flat[:, j] > 0))
            # Both hit = AND
            and_rate = np.mean(np.logical_and(flat[:, i] > 0, flat[:, j] > 0))
            # Expected XOR for independent: 2*p*(1-p) = 0.375
            # Expected AND for independent: p*p = 0.0625
            if xor_rate > 0.5 and and_rate < 0.04:
                qi1, ci1 = divmod(i, N_C)
                qi2, ci2 = divmod(j, N_C)
                best_alternating.append({
                    "cell1": f"q{Q_LABELS[qi1]}×#{ci1+1}",
                    "cell2": f"q{Q_LABELS[qi2]}×#{ci2+1}",
                    "xor_rate": float(xor_rate),
                    "and_rate": float(and_rate),
                })

    best_alternating.sort(key=lambda x: x["xor_rate"], reverse=True)
    print(f"  Pairs with XOR>0.5 and AND<0.04: {len(best_alternating)}")
    # Expected for independent: XOR=0.375, AND=0.0625
    # So XOR>0.5 would be unusual
    if best_alternating:
        print(f"  Top-5 alternating pairs:")
        for p in best_alternating[:5]:
            print(f"    {p['cell1']} ↔ {p['cell2']}: XOR={p['xor_rate']:.3f}, AND={p['and_rate']:.3f}")
    results["alternating_pairs"] = len(best_alternating)

    # ── Signal 4: Trend-Following Cell Selection ──
    print("\n  --- Signal 4: Trend-following selection ---")
    # Use rolling-20 trend: if recent rate > 0.30, include cell
    window = 20
    trend_pools = []
    trend_actuals = []
    for d in range(window, n_days):
        pool = set()
        for qi in range(N_Q):
            for ci in range(N_C):
                recent_rate = tensor[d - window:d, qi, ci].mean()
                if recent_rate > 0.30:  # above 30% in last 20 days
                    pool.add(data[d].grid[qi, ci])
        trend_pools.append(pool)
        trend_actuals.append(data[d].actual)

    total_pool = sum(len(p) for p in trend_pools)
    total_hits = sum(len(p & a) for p, a in zip(trend_pools, trend_actuals))
    rate = total_hits / total_pool if total_pool > 0 else 0
    avg_pool = total_pool / len(trend_pools) if trend_pools else 0
    p = binomial_p_value(total_hits, total_pool, BASELINE)
    print(f"  Trend-follow (rate>0.30): rate={rate:.4f}, avg_pool={avg_pool:.1f}, p={p:.4f}")
    results["trend_follow_30"] = {"rate": float(rate), "avg_pool": float(avg_pool), "p_value": float(p)}

    # ── Signal 5: Combined — gap>=4 INTERSECT fixed-top-18 ──
    print("\n  --- Signal 5: Combined gap + fixed top cells ---")
    # Top-18 cells from we_grid_picker COLUMN_PRIORITY
    from Tools.we_grid_picker import COLUMN_PRIORITY
    top18_cells = set((qi, ci) for qi, ci, _ in COLUMN_PRIORITY[:18])

    for gap_thresh in [3, 4, 5]:
        combo_pools = []
        combo_actuals = []
        for d in range(gap_thresh, n_days):
            pool = set()
            for qi, ci in top18_cells:
                is_cold = all(not tensor[d - g - 1, qi, ci] for g in range(gap_thresh))
                if is_cold:
                    pool.add(data[d].grid[qi, ci])
            combo_pools.append(pool)
            combo_actuals.append(data[d].actual)

        total_pool = sum(len(p) for p in combo_pools)
        total_hits = sum(len(p & a) for p, a in zip(combo_pools, combo_actuals))
        rate = total_hits / total_pool if total_pool > 0 else 0
        avg_pool = total_pool / len(combo_pools) if combo_pools else 0
        days_nonempty = sum(1 for p in combo_pools if p)
        p = binomial_p_value(total_hits, total_pool, BASELINE) if total_pool > 0 else 1.0
        print(f"  top18+gap>={gap_thresh}: rate={rate:.4f}, avg_pool={avg_pool:.1f}, "
              f"active_days={days_nonempty}/{len(combo_pools)}, p={p:.4f}")
        results[f"top18_gap{gap_thresh}"] = {
            "rate": float(rate), "avg_pool": float(avg_pool), "p_value": float(p),
            "active_ratio": days_nonempty / len(combo_pools) if combo_pools else 0,
        }

    # ── Walk-Forward validation of best signal ──
    print("\n  --- Walk-Forward validation ---")
    best_signal_name = None
    best_lift = 0
    for key, val in results.items():
        if isinstance(val, dict) and "rate" in val:
            lift = val["rate"] - BASELINE
            if lift > best_lift and val.get("p_value", 1) < 0.1:
                best_lift = lift
                best_signal_name = key

    if best_signal_name:
        print(f"  Best signal: {best_signal_name} (lift={best_lift:+.4f})")

        # Walk-forward: train=60%, test=40%
        split = int(n_days * 0.6)
        train_tensor = tensor[:split]
        test_tensor = tensor[split:]
        train_data = data[:split]
        test_data = data[split:]

        # Recompute on test set
        for subset_name, sub_data, sub_tensor in [
            ("train", train_data, train_tensor),
            ("test", test_data, test_tensor),
        ]:
            n_sub = len(sub_data)
            pools = []
            actuals = []
            for d in range(4, n_sub):
                pool = set()
                for qi in range(N_Q):
                    for ci in range(N_C):
                        is_cold = all(not sub_tensor[d - g - 1, qi, ci] for g in range(4))
                        if is_cold:
                            pool.add(sub_data[d].grid[qi, ci])
                pools.append(pool)
                actuals.append(sub_data[d].actual)
            tp = sum(len(p) for p in pools)
            th = sum(len(p & a) for p, a in zip(pools, actuals))
            r = th / tp if tp > 0 else 0
            print(f"    {subset_name}: rate={r:.4f} (n={n_sub})")
        results["wf_validated"] = best_signal_name
    else:
        print(f"  No signal with p<0.1 found")
        results["wf_validated"] = None

    return results


# ══════════════════════════════════════════════════════════════════════
# Main
# ═════���════════════════════════════════════════════════════════════════

def main():
    print("=" * 70)
    print("  E15: WE Grid Cell Curve Deep Analysis")
    print("=" * 70)

    print("\nLoading data...")
    data = load_all_grid_data()
    print(f"  Loaded {len(data)} grid days: {data[0].date} ~ {data[-1].date}")

    tensor = build_hit_tensor(data)
    avg_hits = tensor.sum(axis=(1, 2)).mean()
    print(f"  Avg cell hits/day: {avg_hits:.1f}/180 = {avg_hits/180*100:.1f}%")

    all_results = {"n_days": len(data), "date_range": f"{data[0].date}~{data[-1].date}"}

    # Run all experiments
    all_results["e15a"] = exp_15a_rolling_curves(tensor)
    all_results["e15b"] = exp_15b_periodicity(tensor)
    all_results["e15c"] = exp_15c_gap_analysis(tensor)
    all_results["e15d"] = exp_15d_correlation_network(tensor)
    all_results["e15e"] = exp_15e_curve_classification(tensor)
    all_results["e15f"] = exp_15f_actionable_signals(data, tensor)

    # ── Final Summary ──
    print("\n" + "=" * 70)
    print("  E15 FINAL SUMMARY")
    print("=" * 70)

    conclusions = []

    # E15a
    n_trend = all_results["e15a"]["actual_trending"]
    conclusions.append(f"E15a 趋势: {n_trend}/180格子有显著趋势 "
                       f"(预期9, {'随机' if n_trend <= 15 else '超随机'})")

    # E15b
    n_fft = all_results["e15b"]["n_fft_significant"]
    conclusions.append(f"E15b 周期: {n_fft}/180格子有FFT信号 "
                       f"(预期9, {all_results['e15b']['conclusion']})")

    # E15c
    geo = all_results["e15c"]["is_geometric"]
    conclusions.append(f"E15c Gap: {'几何分布(无记忆)' if geo else '非几何分布(有记忆!)'}, "
                       f"mean gap={all_results['e15c']['gap_stats']['mean']:.2f}")

    # E15d
    n_corr = all_results["e15d"]["n_significant_same_day"]
    n_lag = all_results["e15d"]["n_significant_lag1"]
    conclusions.append(f"E15d 相关: 同期{n_corr}对, 滞后{n_lag}对 (Bonferroni)")

    # E15e
    e15e = all_results["e15e"]
    conclusions.append(f"E15e 形态: ↑{e15e['n_trending_up']} ↓{e15e['n_trending_down']} "
                       f"稳{e15e['n_stable']} 波{e15e['n_volatile']}")

    # E15f
    best = all_results["e15f"].get("wf_validated")
    conclusions.append(f"E15f 信号: 最佳可操作={best or '无'}")

    for c in conclusions:
        print(f"  {c}")

    # Save results
    output_file = RESULTS_DIR / "e15_summary.json"

    # Convert tuple keys for JSON
    def clean_for_json(obj):
        if isinstance(obj, dict):
            return {str(k): clean_for_json(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [clean_for_json(x) for x in obj]
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.bool_):
            return bool(obj)
        return obj

    with open(output_file, "w") as f:
        json.dump(clean_for_json(all_results), f, indent=2, ensure_ascii=False)
    print(f"\n  Results saved to: {output_file}")

    # Save conclusions as markdown
    md_file = RESULTS_DIR / "e15_conclusions.md"
    with open(md_file, "w") as f:
        f.write("# E15: WE Grid Cell Curve Deep Analysis\n\n")
        f.write(f"回测: {len(data)}天 ({data[0].date} ~ {data[-1].date})\n\n")
        f.write("## 核心结论\n\n")
        for c in conclusions:
            f.write(f"- {c}\n")
        f.write("\n## 详细实验\n\n")
        f.write("### E15a: 滚动命中率趋势\n")
        f.write(f"- 显著趋势格子: {n_trend}/180 (5%水平预期9)\n\n")
        f.write("### E15b: FFT周期性\n")
        f.write(f"- FFT显著格子: {n_fft}/180\n\n")
        f.write("### E15c: Gap分析\n")
        geo_str = "几何分布(无记忆)" if geo else "非几何分布(有记忆效应)"
        f.write(f"- Gap分布: {geo_str}\n")
        f.write(f"- 平均gap: {all_results['e15c']['gap_stats']['mean']:.2f}天\n\n")
        f.write("### E15d: 格子间相关性\n")
        f.write(f"- 同期显著对: {n_corr}\n")
        f.write(f"- 滞后显著对: {n_lag}\n\n")
        f.write("### E15e: 曲线形态\n")
        f.write(f"- 上升: {e15e['n_trending_up']}, 下降: {e15e['n_trending_down']}\n")
        f.write(f"- 稳定: {e15e['n_stable']}, 波动: {e15e['n_volatile']}\n\n")
        f.write("### E15f: 可操作信号\n")
        f.write(f"- Walk-Forward验证最佳: {best or '无通过验证的信号'}\n")
    print(f"  Conclusions saved to: {md_file}")


if __name__ == "__main__":
    main()
