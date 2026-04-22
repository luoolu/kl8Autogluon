#!/usr/bin/env python3
"""
E46: WE去重格子命中动态研究
============================
Phase A: 重建历史去重格子命中bitmap (T×180)
Phase B: 期对期Jaccard重叠度 + 零重叠距离统计
Phase C: 每格子gap分布 vs Geometric(0.25) KS检验
Phase D: 连续冷K期 → next-period命中率(3-fold CV)
Phase E: 排除冷格子的号码池精度回测(仅D显著时)

用法:
    python experiments/e46_dedup_cell_overlap.py
    python experiments/e46_dedup_cell_overlap.py --phase A
    python experiments/e46_dedup_cell_overlap.py --phase B
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from Tools.accuracy_first_engine import load_data, get_actual
from Tools.we_grid_picker import _load_we_matrix, QUANTILES
from kl8Forecasting.backtest_window import resolve_backtest_dates

PRED_DIR = PROJECT_ROOT / "Forecasted" / "kl8"
RESULT_DIR = PROJECT_ROOT / "experiments" / "e46_results"
BACKTEST_START = "2025-08-16"


def rebuild_cell_series(
    df: pd.DataFrame,
    target_cols: list[str],
    dates: list[str],
    freshness_days: int = 1,
) -> dict:
    """Phase A: 对每日重建去重WE矩阵 → bitmap hit[date, qi, ci] ∈ {0,1}.

    Returns dict with:
        dates: list of valid date strings
        bitmap: np.ndarray shape (T, 9, 20) — 1=hit, 0=miss, -1=dedup-removed
        pool_sizes: list of int (unique numbers after dedup+D-K per day)
        hit_counts: list of int (how many hit per day)
        cell_numbers: dict[date_str] -> np.ndarray (9,20) of actual number in cell
    """
    bitmap_list = []
    valid_dates = []
    pool_sizes = []
    hit_counts = []
    cell_numbers_dict = {}

    for i, date_str in enumerate(dates):
        actual = get_actual(df, target_cols, date_str)
        we = _load_we_matrix(date_str)
        if actual is None or we is None:
            continue

        grid = np.zeros((9, 20), dtype=int)
        for qi, q in enumerate(QUANTILES):
            if q in we:
                for ci in range(20):
                    grid[qi, ci] = we[q][ci]

        prev = [d for d in dates[:i] if d < date_str]
        exclude = set()
        if freshness_days > 0:
            for pd_ in prev[-freshness_days:]:
                ya = get_actual(df, target_cols, pd_)
                if ya:
                    exclude |= set(ya)

        actual_set = set(actual)
        seen: set[int] = set()
        bm = np.full((9, 20), -1, dtype=np.int8)

        for r in range(9):
            for c in range(20):
                v = int(grid[r, c])
                if v < 1 or v > 80 or v in seen:
                    continue
                seen.add(v)
                if v in exclude:
                    continue
                bm[r, c] = 1 if v in actual_set else 0

        bitmap_list.append(bm)
        valid_dates.append(date_str)
        pool_size = int(np.sum(bm >= 0))
        pool_sizes.append(pool_size)
        hit_counts.append(int(np.sum(bm == 1)))
        cell_numbers_dict[date_str] = grid

    bitmap = np.stack(bitmap_list, axis=0)  # (T, 9, 20)
    return {
        "dates": valid_dates,
        "bitmap": bitmap,
        "pool_sizes": pool_sizes,
        "hit_counts": hit_counts,
        "cell_numbers": cell_numbers_dict,
    }


def phase_a(df, target_cols, dates):
    """Phase A: rebuild and save."""
    print("=" * 70)
    print("  Phase A: 重建去重格子命中bitmap")
    print("=" * 70)

    data = rebuild_cell_series(df, target_cols, dates, freshness_days=1)
    bm = data["bitmap"]
    T = len(data["dates"])

    print(f"有效天数: {T}")
    print(f"Bitmap shape: {bm.shape}")

    active_per_day = [int(np.sum(bm[t] >= 0)) for t in range(T)]
    hit_per_day = data["hit_counts"]
    hit_rates = [h / a if a > 0 else 0 for h, a in zip(hit_per_day, active_per_day)]

    print(f"每日活跃格子: mean={np.mean(active_per_day):.1f}, "
          f"std={np.std(active_per_day):.1f}")
    print(f"每日命中格子: mean={np.mean(hit_per_day):.1f}, "
          f"std={np.std(hit_per_day):.1f}")
    print(f"每日命中率: mean={np.mean(hit_rates)*100:.2f}%, "
          f"std={np.std(hit_rates)*100:.2f}%")

    np.save(RESULT_DIR / "bitmap.npy", bm)
    with open(RESULT_DIR / "phase_a.json", "w") as f:
        json.dump({
            "dates": data["dates"],
            "pool_sizes": data["pool_sizes"],
            "hit_counts": data["hit_counts"],
            "mean_active": float(np.mean(active_per_day)),
            "mean_hit": float(np.mean(hit_per_day)),
            "mean_hit_rate": float(np.mean(hit_rates)),
        }, f, indent=2)

    print(f"\n[Phase A] 保存: {RESULT_DIR / 'bitmap.npy'}")
    return data


def phase_b(data: dict):
    """Phase B: 期对期Jaccard重叠度 + 零重叠距离统计."""
    print("\n" + "=" * 70)
    print("  Phase B: 期对期命中格子重叠度分析")
    print("=" * 70)

    bm = data["bitmap"]
    T = bm.shape[0]

    jaccards = []
    intersections = []
    union_sizes = []
    zero_overlap_gaps = []
    last_nonzero_t = -1

    for t in range(1, T):
        hit_prev = set(zip(*np.where(bm[t-1] == 1)))
        hit_curr = set(zip(*np.where(bm[t] == 1)))

        if not hit_prev or not hit_curr:
            continue

        inter = len(hit_prev & hit_curr)
        union = len(hit_prev | hit_curr)
        jacc = inter / union if union > 0 else 0

        jaccards.append(jacc)
        intersections.append(inter)
        union_sizes.append(union)

        if inter == 0:
            if last_nonzero_t >= 0:
                zero_overlap_gaps.append(t - last_nonzero_t)
        else:
            last_nonzero_t = t

    jaccards = np.array(jaccards)
    intersections = np.array(intersections)

    n_hit_prev = np.array([int(np.sum(bm[t-1] == 1)) for t in range(1, T)])
    n_hit_curr = np.array([int(np.sum(bm[t] == 1)) for t in range(1, T)])
    n_active_prev = np.array([int(np.sum(bm[t-1] >= 0)) for t in range(1, T)])
    n_active_curr = np.array([int(np.sum(bm[t] >= 0)) for t in range(1, T)])

    n_total_cells = 9 * 20
    expected_jacc_list = []
    for i in range(len(n_hit_prev)):
        hp, hc = n_hit_prev[i], n_hit_curr[i]
        ap, ac = n_active_prev[i], n_active_curr[i]
        p_cell_hit_prev = hp / n_total_cells if n_total_cells > 0 else 0.25
        p_cell_hit_curr = hc / n_total_cells if n_total_cells > 0 else 0.25
        e_inter = n_total_cells * p_cell_hit_prev * p_cell_hit_curr
        e_union = hp + hc - e_inter
        expected_jacc_list.append(e_inter / e_union if e_union > 0 else 0)
    expected_jacc = np.array(expected_jacc_list)

    n_zero = np.sum(intersections == 0)
    print(f"\n连续两期命中格子重叠统计 (N={len(jaccards)} pairs):")
    print(f"  Jaccard: mean={np.mean(jaccards):.4f}, std={np.std(jaccards):.4f}")
    print(f"  Expected Jaccard (independent): mean={np.mean(expected_jacc):.4f}")
    print(f"  |Intersection|: mean={np.mean(intersections):.2f}, "
          f"std={np.std(intersections):.2f}")
    print(f"  零重叠 (|inter|=0) 次数: {n_zero}/{len(intersections)} "
          f"({n_zero/len(intersections)*100:.1f}%)")

    if len(jaccards) > 10:
        t_stat, p_val = stats.ttest_1samp(jaccards - expected_jacc, 0)
        print(f"  Jaccard vs Expected t-test: t={t_stat:.3f}, p={p_val:.4f}")

    inter_dist = Counter(intersections.tolist())
    print(f"\n  |Intersection| 分布:")
    for k in sorted(inter_dist.keys()):
        bar = "#" * int(inter_dist[k] / len(intersections) * 100)
        print(f"    {k:2d}: {inter_dist[k]:3d} ({inter_dist[k]/len(intersections)*100:5.1f}%) {bar}")

    # Number-level overlap (not cell-level)
    num_overlaps = []
    for t in range(1, T):
        prev_nums = set()
        curr_nums = set()
        for r in range(9):
            for c in range(20):
                if bm[t-1, r, c] == 1:
                    prev_nums.add(data["cell_numbers"][data["dates"][t-1]][r, c])
                if bm[t, r, c] == 1:
                    curr_nums.add(data["cell_numbers"][data["dates"][t]][r, c])
        if prev_nums and curr_nums:
            num_overlaps.append(len(prev_nums & curr_nums))

    if num_overlaps:
        num_overlaps = np.array(num_overlaps)
        print(f"\n  号码级重叠 (命中号码∩前期命中号码):")
        print(f"    mean={np.mean(num_overlaps):.2f}, "
              f"std={np.std(num_overlaps):.2f}")
        n_hit_mean = np.mean(data["hit_counts"])
        expected_num_overlap = n_hit_mean * n_hit_mean / 80
        print(f"    Expected (independent): {expected_num_overlap:.2f}")

    results = {
        "n_pairs": len(jaccards),
        "jaccard_mean": float(np.mean(jaccards)),
        "jaccard_std": float(np.std(jaccards)),
        "expected_jaccard_mean": float(np.mean(expected_jacc)),
        "intersection_mean": float(np.mean(intersections)),
        "intersection_std": float(np.std(intersections)),
        "n_zero_overlap": int(n_zero),
        "zero_overlap_pct": float(n_zero / len(intersections)),
        "inter_distribution": {str(k): int(v) for k, v in sorted(inter_dist.items())},
    }

    if len(jaccards) > 10:
        results["ttest_t"] = float(t_stat)
        results["ttest_p"] = float(p_val)

    with open(RESULT_DIR / "phase_b.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[Phase B] 保存: {RESULT_DIR / 'phase_b.json'}")
    return results


def phase_c(data: dict):
    """Phase C: 每格子gap分布 vs Geometric(0.25) KS检验."""
    print("\n" + "=" * 70)
    print("  Phase C: 格子命中间隔(gap)分布分析")
    print("=" * 70)

    bm = data["bitmap"]
    T, nq, nc = bm.shape

    all_gaps = []
    cell_stats = {}

    for qi in range(nq):
        for ci in range(nc):
            hits = []
            active = []
            for t in range(T):
                if bm[t, qi, ci] >= 0:
                    active.append(t)
                    if bm[t, qi, ci] == 1:
                        hits.append(t)

            if len(hits) < 2:
                continue

            n_active = len(active)
            n_hit = len(hits)
            hit_rate = n_hit / n_active if n_active > 0 else 0

            gaps = []
            for i in range(1, len(hits)):
                gaps.append(hits[i] - hits[i-1])
            all_gaps.extend(gaps)

            cell_stats[f"q{QUANTILES[qi]}×#{ci+1}"] = {
                "n_active": n_active,
                "n_hit": n_hit,
                "hit_rate": round(hit_rate, 4),
                "mean_gap": round(np.mean(gaps), 2) if gaps else None,
                "std_gap": round(np.std(gaps), 2) if gaps else None,
                "max_gap": int(np.max(gaps)) if gaps else None,
            }

    all_gaps = np.array(all_gaps)
    n_active_cells = len(cell_stats)

    print(f"活跃格子数 (≥2次命中): {n_active_cells}")
    print(f"Gap样本数: {len(all_gaps)}")

    if len(all_gaps) > 0:
        mean_gap = np.mean(all_gaps)
        std_gap = np.std(all_gaps)
        median_gap = np.median(all_gaps)

        overall_hit_rate = np.mean([s["hit_rate"] for s in cell_stats.values()])
        p_geom = overall_hit_rate
        expected_gap_geom = 1 / p_geom if p_geom > 0 else float("inf")

        print(f"\nGap统计:")
        print(f"  Mean={mean_gap:.2f}, Std={std_gap:.2f}, Median={median_gap:.1f}")
        print(f"  平均cell命中率: {overall_hit_rate:.4f}")
        print(f"  Geometric({p_geom:.4f}) 期望gap: {expected_gap_geom:.2f}")

        ks_stat, ks_p = stats.kstest(
            all_gaps, "geom", args=(p_geom,)
        )
        print(f"  KS test vs Geometric: stat={ks_stat:.4f}, p={ks_p:.6f}")

        gap_dist = Counter(all_gaps.tolist())
        print(f"\n  Gap分布 (top-15):")
        for g in sorted(gap_dist.keys())[:15]:
            pct = gap_dist[g] / len(all_gaps) * 100
            geom_pct = (1 - p_geom) ** (g - 1) * p_geom * 100
            bar = "#" * int(pct * 2)
            print(f"    gap={int(g):2d}: {gap_dist[g]:4d} ({pct:5.1f}%) "
                  f"vs Geom({geom_pct:5.1f}%) {bar}")

        # P(hit | gap=k) — does gap predict next hit?
        print(f"\n  P(hit | gap=k) 条件命中率:")
        gap_k_hit = {}
        for qi in range(nq):
            for ci in range(nc):
                last_hit = None
                for t in range(T):
                    if bm[t, qi, ci] < 0:
                        continue
                    if last_hit is not None:
                        gap = t - last_hit
                        k = min(gap, 10)
                        if k not in gap_k_hit:
                            gap_k_hit[k] = [0, 0]
                        gap_k_hit[k][1] += 1
                        if bm[t, qi, ci] == 1:
                            gap_k_hit[k][0] += 1
                    if bm[t, qi, ci] == 1:
                        last_hit = t

        for k in sorted(gap_k_hit.keys()):
            h, t = gap_k_hit[k]
            rate = h / t if t > 0 else 0
            label = f"{k}+" if k == 10 else str(k)
            sig = " *" if t >= 30 and abs(rate - 0.25) > 0.03 else ""
            print(f"    gap={label:3s}: {rate*100:5.1f}% (n={t}){sig}")

    results = {
        "n_active_cells": n_active_cells,
        "n_gaps": len(all_gaps),
        "mean_gap": float(np.mean(all_gaps)) if len(all_gaps) > 0 else None,
        "std_gap": float(np.std(all_gaps)) if len(all_gaps) > 0 else None,
        "ks_stat": float(ks_stat) if len(all_gaps) > 0 else None,
        "ks_p": float(ks_p) if len(all_gaps) > 0 else None,
        "gap_k_hit": {
            str(k): {"hit": v[0], "total": v[1], "rate": round(v[0]/v[1], 4) if v[1] > 0 else 0}
            for k, v in sorted(gap_k_hit.items())
        } if len(all_gaps) > 0 else {},
    }
    with open(RESULT_DIR / "phase_c.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[Phase C] 保存: {RESULT_DIR / 'phase_c.json'}")
    return results


def phase_d(data: dict):
    """Phase D: 连续冷K期 → next-period命中率(3-fold CV)."""
    print("\n" + "=" * 70)
    print("  Phase D: 反持续性分析 — 连续冷K期后命中率")
    print("=" * 70)

    bm = data["bitmap"]
    T, nq, nc = bm.shape

    # Collect (cold_streak, next_hit) samples per cell
    samples = []  # (cold_k, hit_01, t_index)
    for qi in range(nq):
        for ci in range(nc):
            cold_run = 0
            for t in range(T):
                if bm[t, qi, ci] < 0:
                    continue
                if bm[t, qi, ci] == 0:
                    cold_run += 1
                elif bm[t, qi, ci] == 1:
                    if cold_run > 0:
                        samples.append((cold_run, 1, t))
                    cold_run = 0
                # Also record miss after cold run
                if bm[t, qi, ci] == 0 and cold_run >= 2:
                    pass  # handled by next iteration

    # Alternative: for each active cell observation, record how many consecutive
    # misses preceded it
    samples2 = []  # (preceding_cold_k, hit_01, t_index)
    for qi in range(nq):
        for ci in range(nc):
            cold_run = 0
            for t in range(T):
                if bm[t, qi, ci] < 0:
                    continue
                if cold_run > 0:
                    samples2.append((cold_run, int(bm[t, qi, ci] == 1), t))
                if bm[t, qi, ci] == 0:
                    cold_run += 1
                else:
                    cold_run = 0

    samples2 = np.array(samples2)  # (N, 3)
    print(f"样本数: {len(samples2)} (cell×day observations with cold_run≥1)")

    # Full-sample analysis
    baseline = np.mean(samples2[:, 1])
    print(f"全局命中率 (cold≥1 subset): {baseline*100:.2f}%")

    print(f"\nP(hit | preceding_cold=K):")
    print(f"  {'K':>3s} | {'hit_rate':>8s} | {'n':>6s} | {'lift':>6s} | {'p_val':>8s}")
    print(f"  {'-'*3}-+-{'-'*8}-+-{'-'*6}-+-{'-'*6}-+-{'-'*8}")

    k_results = {}
    for k in range(1, 12):
        if k < 11:
            mask = samples2[:, 0] == k
        else:
            mask = samples2[:, 0] >= k
        subset = samples2[mask]
        if len(subset) < 20:
            continue
        rate = np.mean(subset[:, 1])
        lift = rate / baseline if baseline > 0 else 0
        # Binomial test
        n_hit = int(np.sum(subset[:, 1]))
        n_total = len(subset)
        p_val = stats.binomtest(n_hit, n_total, baseline).pvalue if n_total > 0 else 1.0
        label = f"{k}+" if k == 11 else str(k)
        sig = "**" if p_val < 0.01 else "*" if p_val < 0.05 else ""
        print(f"  {label:>3s} | {rate*100:7.2f}% | {n_total:6d} | {lift:6.3f} | {p_val:8.4f} {sig}")
        k_results[label] = {
            "hit_rate": round(float(rate), 4),
            "n": n_total,
            "lift": round(float(lift), 3),
            "p_val": round(float(p_val), 4),
        }

    # Hot streak analysis (consecutive hits)
    print(f"\nP(hit | preceding_hot=K):")
    hot_samples = []
    for qi in range(nq):
        for ci in range(nc):
            hot_run = 0
            for t in range(T):
                if bm[t, qi, ci] < 0:
                    continue
                if hot_run > 0:
                    hot_samples.append((hot_run, int(bm[t, qi, ci] == 1), t))
                if bm[t, qi, ci] == 1:
                    hot_run += 1
                else:
                    hot_run = 0

    hot_samples = np.array(hot_samples) if hot_samples else np.empty((0, 3))

    hot_results = {}
    if len(hot_samples) > 0:
        hot_baseline = np.mean(hot_samples[:, 1])
        print(f"  {'K':>3s} | {'hit_rate':>8s} | {'n':>6s} | {'lift':>6s} | {'p_val':>8s}")
        print(f"  {'-'*3}-+-{'-'*8}-+-{'-'*6}-+-{'-'*6}-+-{'-'*8}")

        for k in range(1, 8):
            if k < 7:
                mask = hot_samples[:, 0] == k
            else:
                mask = hot_samples[:, 0] >= k
            subset = hot_samples[mask]
            if len(subset) < 10:
                continue
            rate = np.mean(subset[:, 1])
            lift = rate / hot_baseline if hot_baseline > 0 else 0
            n_hit = int(np.sum(subset[:, 1]))
            n_total = len(subset)
            p_val = stats.binomtest(n_hit, n_total, hot_baseline).pvalue if n_total > 0 else 1.0
            label = f"{k}+" if k == 7 else str(k)
            sig = "**" if p_val < 0.01 else "*" if p_val < 0.05 else ""
            print(f"  {label:>3s} | {rate*100:7.2f}% | {n_total:6d} | {lift:6.3f} | {p_val:8.4f} {sig}")
            hot_results[label] = {
                "hit_rate": round(float(rate), 4),
                "n": n_total,
                "lift": round(float(lift), 3),
                "p_val": round(float(p_val), 4),
            }

    # 3-fold time-series CV for significant signals
    print(f"\n3-fold 时序CV:")
    fold_size = T // 3
    folds = [
        (0, fold_size),
        (fold_size, 2 * fold_size),
        (2 * fold_size, T),
    ]

    for k in [2, 3, 4, 5]:
        fold_rates = []
        for f_start, f_end in folds:
            fold_mask = (samples2[:, 2] >= f_start) & (samples2[:, 2] < f_end) & (samples2[:, 0] >= k)
            fold_sub = samples2[fold_mask]
            if len(fold_sub) >= 10:
                fold_rates.append(float(np.mean(fold_sub[:, 1])))
            else:
                fold_rates.append(None)
        rates_str = " / ".join(
            f"{r*100:.1f}%" if r is not None else "n/a"
            for r in fold_rates
        )
        cv_std = np.std([r for r in fold_rates if r is not None]) if sum(1 for r in fold_rates if r is not None) >= 2 else float("nan")
        print(f"  cold≥{k}: folds=[{rates_str}], CV_std={cv_std*100:.2f}%")

    results = {
        "n_samples": len(samples2),
        "baseline": round(float(baseline), 4),
        "cold_k_results": k_results,
        "hot_k_results": hot_results,
    }
    with open(RESULT_DIR / "phase_d.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[Phase D] 保存: {RESULT_DIR / 'phase_d.json'}")
    return results


def phase_e(data: dict, exclude_cold_k: int = 3):
    """Phase E: 排除冷K期格子的号码池精度回测."""
    print("\n" + "=" * 70)
    print(f"  Phase E: 排除冷≥{exclude_cold_k}期格子 → 号码池精度回测")
    print("=" * 70)

    bm = data["bitmap"]
    T, nq, nc = bm.shape
    dates = data["dates"]

    baseline_hits = []
    excluded_hits = []
    baseline_pools = []
    excluded_pools = []

    for t in range(exclude_cold_k, T):
        # Count cold streak for each cell up to t-1
        cold_streaks = np.zeros((nq, nc), dtype=int)
        for qi in range(nq):
            for ci in range(nc):
                streak = 0
                for prev_t in range(t - 1, max(t - exclude_cold_k - 5, -1), -1):
                    if bm[prev_t, qi, ci] < 0:
                        break
                    if bm[prev_t, qi, ci] == 0:
                        streak += 1
                    else:
                        break
                cold_streaks[qi, ci] = streak

        # Baseline: all active cells
        active_mask = bm[t] >= 0
        hit_mask = bm[t] == 1
        base_pool = int(np.sum(active_mask))
        base_hit = int(np.sum(hit_mask))

        # Excluded: remove cells with cold_streak >= exclude_cold_k
        exclude_mask = cold_streaks >= exclude_cold_k
        kept_mask = active_mask & ~exclude_mask
        excl_pool = int(np.sum(kept_mask))
        excl_hit = int(np.sum(kept_mask & hit_mask))

        if base_pool > 0 and excl_pool > 0:
            baseline_hits.append(base_hit / base_pool)
            excluded_hits.append(excl_hit / excl_pool)
            baseline_pools.append(base_pool)
            excluded_pools.append(excl_pool)

    n_days = len(baseline_hits)
    if n_days == 0:
        print("数据不足")
        return {}

    base_rate = np.mean(baseline_hits)
    excl_rate = np.mean(excluded_hits)
    lift = excl_rate / base_rate if base_rate > 0 else 0

    print(f"回测天数: {n_days}")
    print(f"Baseline池: mean={np.mean(baseline_pools):.1f}, "
          f"命中率: {base_rate*100:.2f}%")
    print(f"排除冷≥{exclude_cold_k}池: mean={np.mean(excluded_pools):.1f} "
          f"(-{np.mean(baseline_pools)-np.mean(excluded_pools):.1f}), "
          f"命中率: {excl_rate*100:.2f}%")
    print(f"Lift: {lift:.4f} ({(excl_rate-base_rate)*100:+.2f}pp)")

    t_stat, p_val = stats.ttest_rel(excluded_hits, baseline_hits)
    print(f"Paired t-test: t={t_stat:.3f}, p={p_val:.4f}")

    # 3-fold CV
    fold_size = n_days // 3
    fold_lifts = []
    for i in range(3):
        s = i * fold_size
        e = s + fold_size if i < 2 else n_days
        fb = np.mean(baseline_hits[s:e])
        fe = np.mean(excluded_hits[s:e])
        fl = (fe - fb) * 100
        fold_lifts.append(fl)
        print(f"  Fold {i+1}: baseline={fb*100:.2f}%, excluded={fe*100:.2f}%, "
              f"lift={fl:+.2f}pp")

    results = {
        "exclude_cold_k": exclude_cold_k,
        "n_days": n_days,
        "baseline_rate": round(float(base_rate), 4),
        "excluded_rate": round(float(excl_rate), 4),
        "lift": round(float(lift), 4),
        "lift_pp": round(float((excl_rate - base_rate) * 100), 2),
        "ttest_t": float(t_stat),
        "ttest_p": float(p_val),
        "fold_lifts_pp": [round(x, 2) for x in fold_lifts],
    }
    with open(RESULT_DIR / "phase_e.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[Phase E] 保存: {RESULT_DIR / 'phase_e.json'}")
    return results


def main():
    parser = argparse.ArgumentParser(description="E46: WE去重格子命中动态研究")
    parser.add_argument("--phase", type=str, default="all",
                        help="Phase to run: A/B/C/D/E/all (default: all)")
    args = parser.parse_args()

    df, target_cols = load_data()
    dates = resolve_backtest_dates(df, start_date=BACKTEST_START)

    print(f"E46: WE去重格子命中动态研究")
    print(f"回测范围: {dates[0]} ~ {dates[-1]} ({len(dates)}天)")
    print()

    phase = args.phase.upper()

    if phase in ("A", "ALL"):
        data = phase_a(df, target_cols, dates)
    else:
        bm = np.load(RESULT_DIR / "bitmap.npy")
        with open(RESULT_DIR / "phase_a.json") as f:
            pa = json.load(f)
        data = {"dates": pa["dates"], "bitmap": bm,
                "pool_sizes": pa["pool_sizes"], "hit_counts": pa["hit_counts"]}
        # Rebuild cell_numbers if needed for Phase B
        if phase == "B":
            data["cell_numbers"] = {}
            for date_str in pa["dates"]:
                we = _load_we_matrix(date_str)
                if we:
                    grid = np.zeros((9, 20), dtype=int)
                    for qi, q in enumerate(QUANTILES):
                        if q in we:
                            for ci in range(20):
                                grid[qi, ci] = we[q][ci]
                    data["cell_numbers"][date_str] = grid

    if phase in ("B", "ALL"):
        phase_b(data)

    if phase in ("C", "ALL"):
        phase_c(data)

    if phase in ("D", "ALL"):
        d_results = phase_d(data)

        # Decide whether to proceed to Phase E
        significant = False
        for k, v in d_results.get("cold_k_results", {}).items():
            if v["p_val"] < 0.01 and abs(v["lift"] - 1.0) > 0.08:
                significant = True
                break

        if phase == "ALL":
            if significant:
                print("\n[Phase D → E] 检测到显著冷信号, 进入Phase E排除回测")
                for cold_k in [3, 4, 5]:
                    phase_e(data, exclude_cold_k=cold_k)
            else:
                print("\n[Phase D → E] 无显著冷信号 (p≥0.01 or |lift-1|<0.08), "
                      "仍运行Phase E作为参考")
                for cold_k in [3, 4, 5]:
                    phase_e(data, exclude_cold_k=cold_k)

    if phase == "E":
        for cold_k in [3, 4, 5]:
            phase_e(data, exclude_cold_k=cold_k)

    print("\n" + "=" * 70)
    print("  E46 完成")
    print("=" * 70)


if __name__ == "__main__":
    main()
