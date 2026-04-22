#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
WE 分组选号生成器
=================

从去重WE表(9分位×20列)中按历史命中率提取号码，生成多组选号方案。

算法:
1. 回测近60天计算每行(分位)和每列的命中率
2. 加载当天WE矩阵 → 去重 → D-1排除 → 每个号码评分 = row_rate + col_rate
3. Group1: 按评分降序取top-N
4. Group2+: 随机采样+多样性打分，最大化组间差异

用法:
    python Tools/we_group_generator.py --date 2026-04-13
    python Tools/we_group_generator.py --date 2026-04-13 --n-per-group 8 --n-groups 5
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from Tools.accuracy_first_engine import load_data, get_actual
from Tools.we_grid_picker import _load_we_matrix, QUANTILES

PRED_DIR = PROJECT_ROOT / "Forecasted" / "kl8"
BACKTEST_START = "2025-08-16"
Q_LABELS = ["0.1", "0.2", "0.3", "0.4", "0.5", "0.6", "0.7", "0.8", "0.9"]


class ScoredNumber(NamedTuple):
    number: int
    score: float
    row: int   # quantile index 0-8
    col: int   # position index 0-19


def _compute_per_number_rates(
    df: pd.DataFrame = None,
    target_cols: list[str] = None,
    n_days: int = 60,
    freshness_days: int = 1,
) -> dict[int, float]:
    """E34: 每号码的个体历史命中率(去重+D-K池中)."""
    from collections import Counter as _C
    from kl8Forecasting.backtest_window import resolve_backtest_dates

    if df is None or target_cols is None:
        df, target_cols = load_data()

    dates = resolve_backtest_dates(df, start_date=BACKTEST_START)
    dates = dates[-n_days:]

    num_h = _C()
    num_t = _C()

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
        for pd_ in prev[-freshness_days:] if freshness_days > 0 else []:
            ya = get_actual(df, target_cols, pd_)
            if ya:
                exclude |= set(ya)

        seen = set()
        actual_set = set(actual)
        for r in range(9):
            for c in range(20):
                v = int(grid[r, c])
                if v < 1 or v > 80 or v in seen or v in exclude:
                    continue
                seen.add(v)
                num_t[v] += 1
                if v in actual_set:
                    num_h[v] += 1

    return {v: num_h[v] / num_t[v] for v in num_t if num_t[v] >= 3}


def compute_hit_rates(
    df: pd.DataFrame,
    target_cols: list[str],
    n_days: int = 60,
) -> tuple[dict[int, float], dict[int, float]]:
    """
    回测近n_days天，计算去重+D-1后每行(分位)和每列的命中率。

    Returns:
        (row_rates, col_rates) — {index: hit_rate}
    """
    from kl8Forecasting.backtest_window import resolve_backtest_dates

    dates = resolve_backtest_dates(df, start_date=BACKTEST_START)
    dates = dates[-n_days:]

    row_h = [0] * 9
    row_t = [0] * 9
    col_h = [0] * 20
    col_t = [0] * 20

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

        # Yesterday's actual for D-1 exclusion
        prev_dates = [d for d in dates[:i] if d < date_str]
        yest_actual: set[int] = set()
        if prev_dates:
            ya = get_actual(df, target_cols, prev_dates[-1])
            if ya:
                yest_actual = set(ya)

        actual_set = set(actual)
        seen: set[int] = set()
        for r in range(9):
            for c in range(20):
                v = int(grid[r, c])
                if v < 1 or v > 80 or v in seen:
                    continue
                seen.add(v)
                if v in yest_actual:
                    continue  # D-1 exclusion
                row_t[r] += 1
                col_t[c] += 1
                if v in actual_set:
                    row_h[r] += 1
                    col_h[c] += 1

    row_rates = {r: (row_h[r] / row_t[r] if row_t[r] > 0 else 0.25) for r in range(9)}
    col_rates = {c: (col_h[c] / col_t[c] if col_t[c] > 0 else 0.25) for c in range(20)}
    return row_rates, col_rates


def build_scored_pool(
    date_str: str,
    row_rates: dict[int, float],
    col_rates: dict[int, float],
    df: pd.DataFrame,
    target_cols: list[str],
    min_rate: float = 0.26,
    freshness_days: int = 1,
) -> list[ScoredNumber]:
    """
    加载当天WE矩阵 → 去重 → D-K排除 → 过滤低命中率行/列 → 评分。

    Args:
        freshness_days: 排除最近K天开奖号码 (0=不排除, 1=D-1, 2=D-2, 3=D-3)
        min_rate: 行列最低命中率过滤 (0=无过滤)

    Returns:
        Sorted list of ScoredNumber (descending by score).
    """
    we = _load_we_matrix(date_str)
    if we is None:
        return []

    grid = np.zeros((9, 20), dtype=int)
    for qi, q in enumerate(QUANTILES):
        if q in we:
            for ci in range(20):
                grid[qi, ci] = we[q][ci]

    # Filter: only rows and cols with hit rate >= min_rate
    good_rows = {r for r, rate in row_rates.items() if rate >= min_rate}
    good_cols = {c for c, rate in col_rates.items() if rate >= min_rate}

    # D-K freshness exclusion
    exclude_nums: set[int] = set()
    if freshness_days > 0:
        pred_dates = sorted(
            d.name for d in PRED_DIR.iterdir()
            if d.is_dir() and d.name.startswith("2") and d.name < date_str
            and (d / "predictions.csv").exists()
        )
        for prev_date in pred_dates[-freshness_days:]:
            ya = get_actual(df, target_cols, prev_date)
            if ya:
                exclude_nums |= set(ya)

    seen: set[int] = set()
    pool: list[ScoredNumber] = []
    for r in range(9):
        for c in range(20):
            v = int(grid[r, c])
            if v < 1 or v > 80 or v in seen:
                continue
            seen.add(v)
            if v in exclude_nums:
                continue
            if min_rate > 0 and (r not in good_rows and c not in good_cols):
                continue
            score = row_rates.get(r, 0.25) + col_rates.get(c, 0.25)
            pool.append(ScoredNumber(number=v, score=score, row=r, col=c))

    pool.sort(key=lambda x: -x.score)
    return pool


def _odd_count_ok(numbers: list[int] | set[int], min_odd: int = 3, max_odd: int = 7) -> bool:
    """DISABLED by E41/E42 audit (2026-04-15).

    E27 claim (+0.67pp) was排序偏差伪效应 not filter判别力.
    Triple-criterion audit (220d × 500w + 3000r samples):
        N=10: p_win=0.912, lift=0.994  → lift<1 实际削真实中奖更多
        N=9:  p_win=0.910, lift=1.015, p_win<0.995
    Filter has NO discriminative power; kept as no-op to preserve call sites.
    """
    return True


_PRIMES = frozenset({2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79})


def _column_cluster_ok(scored: list, max_per_col: int = 4, max_per_2cols: int = 6) -> bool:
    """单列最多4个号, 任意2邻接列最多6个号 (WE表列=模型预测位置, 物理意义较弱但保留防极端)."""
    col_counts = [0] * 20
    for sn in scored:
        col_counts[sn.col] += 1
    if max(col_counts) > max_per_col:
        return False
    for i in range(19):
        if col_counts[i] + col_counts[i+1] > max_per_2cols:
            return False
    return True


# NOTE: 行簇规则已删除 - WE表行=分位, 对实际开奖无物理意义 (E33验证).


def _max_in_window(numbers: list[int], window: int) -> int:
    s = sorted(numbers)
    mx = 0
    for i in range(len(s)):
        cnt = 1
        for j in range(i+1, len(s)):
            if s[j] - s[i] < window:
                cnt += 1
            else:
                break
        if cnt > mx: mx = cnt
    return mx


def _distribution_ok(numbers: list[int] | set[int], n_per_group: int = 10) -> bool:
    """DISABLED by E42 audit (2026-04-15).

    All 16 distribution rules (span / max / min / windows / decades / tails /
    path / max_gap / AC) failed triple criterion (p_win≥0.995 ∧ lift≥1.05 ∧
    pool_red≥0.02) at their exact production thresholds.

    REMOVE_HARMFUL (lift<1.0 → cuts winners MORE than randoms):
        P01 span_ge42, P02 high_ge1, P06 max_ge53, P07 win5_le3,
        P12 same_tail_le4, P13 distinct_tails_ge5
    REMOVE_UNSAFE (p_win<0.995, risk/reward inverted):
        P03 very_low_le5, P05 min_le28, P09 win20_le6, P15 max_gap_le37
    NO_OP (pool_red<0.02, nearly never triggers):
        P04 small_le7, P08 win10_le5, P10 max_decade_le5, P11 nonzero_decades_ge4,
        P14 path_zero_le1, P16 ac_ge17

    E32/E33 had used single p_win thresholds without lift check; E42 proved
    that apparent +0.67pp gains were ranking-head bias, not filter discrimination.
    Structural filters (WE column cluster, set-cover diversity, E35b HOT/STREAK
    number-level exclusions) are retained elsewhere — those have physical
    meaning beyond subset shape.

    Kept as no-op to preserve existing call sites; see
    experiments/e42_production_filter_audit.py + memory/project_e42_*.md.
    """
    return True
    # --- legacy body retained for archival; never reached ---
    # noqa: unreachable
    nums = sorted(numbers)
    n = len(nums)
    span = nums[-1] - nums[0]
    high = sum(1 for v in nums if v > 50)
    very_low = sum(1 for v in nums if v <= 20)
    small = sum(1 for v in nums if v <= 27)

    # 尾号
    from collections import Counter as _C
    tails = _C(v % 10 for v in nums)
    max_same_tail = max(tails.values()) if tails else 0
    distinct_tails = len(tails)

    # 012 路
    path = [sum(1 for v in nums if v % 3 == i) for i in range(3)]
    path_zero = sum(1 for c in path if c == 0)

    # 最大间隔
    max_gap = max((nums[i+1] - nums[i] for i in range(n-1)), default=0)

    # AC值
    diffs = set()
    for i in range(n):
        for j in range(i+1, n):
            diffs.add(nums[j] - nums[i])
    ac = len(diffs) - (n - 1)

    # 10-decade分布
    decades = [sum(1 for v in nums if 10*i+1 <= v <= 10*i+10) for i in range(8)]
    nonzero_decades = sum(1 for c in decades if c > 0)
    max_decade = max(decades) if decades else 0

    if n_per_group >= 10:
        # 基本分布
        if span < 42: return False
        if high < 1: return False
        if very_low > 5: return False
        if small > 7: return False
        if nums[0] > 28: return False
        if nums[-1] < 53: return False
        # 数字段簇
        if _max_in_window(nums, 5) > 3: return False
        if _max_in_window(nums, 10) > 5: return False
        if _max_in_window(nums, 20) > 6: return False
        if max_decade > 5: return False
        if nonzero_decades < 4: return False
        # 尾号
        if max_same_tail > 4: return False
        if distinct_tails < 5: return False
        # 012路
        if path_zero > 1: return False
        # 其他
        if max_gap > 37: return False
        if ac < 17: return False
    else:  # 9号
        if span < 38: return False
        if high < 1: return False
        if very_low > 5: return False
        if small > 6: return False
        if nums[0] > 31: return False
        if nums[-1] < 50: return False
        if _max_in_window(nums, 5) > 3: return False
        if _max_in_window(nums, 10) > 4: return False
        if _max_in_window(nums, 20) > 6: return False
        if max_decade > 4: return False
        if nonzero_decades < 4: return False
        if max_same_tail > 4: return False
        if distinct_tails < 4: return False
        if path_zero > 1: return False
        if max_gap > 40: return False
        if ac < 14: return False
    return True


def _all_filters_ok(scored: list, n_per_group: int = 10) -> bool:
    """组合过滤: 列簇 + 物理特征分布 (E33深度校准)."""
    nums = [sn.number for sn in scored]
    return (_column_cluster_ok(scored)
            and _distribution_ok(nums, n_per_group))


def _zone_balanced(numbers: list[int] | set[int], n_per_group: int) -> bool:
    """
    4区间严格均衡: 1-20, 21-40, 41-60, 61-80.
    N=10: 每区[2,3] (总和=8-12, 但需精确10).
    N=9:  每区[1,3] (总和=4-12).
    解决评分bias导致的1-20偏多问题.
    """
    nums = list(numbers)
    z = [0, 0, 0, 0]
    for n in nums:
        if n <= 20: z[0] += 1
        elif n <= 40: z[1] += 1
        elif n <= 60: z[2] += 1
        else: z[3] += 1

    if n_per_group == 10:
        # 10 = 2+2+3+3 or 3+3+2+2 etc, each zone in [2,3]
        return all(2 <= c <= 3 for c in z)
    elif n_per_group == 9:
        # 9 = 2+2+2+3, each zone in [1,3]
        return all(1 <= c <= 3 for c in z) and sum(z) == 9
    else:
        target = n_per_group / 4
        lo = max(1, int(target) - 1)
        hi = int(target) + 2
        return all(lo <= c <= hi for c in z)


def _has_consecutive(numbers: list[int] | set[int], max_run: int = 4) -> bool:
    """DISABLED by E42 audit (2026-04-15).

    P18_no_4_consec: N=10 p_win=0.990, lift=0.932 → removes real winners
    with 4+ consecutive at slightly HIGHER rate than random subsets.
    N=9: p_win=0.994, lift=0.966. No discriminative power, kept as no-op.

    Real KL8 winners include 4+ consecutive runs at the same structural rate
    as uniform random subsets (≈1% of C(80,10) subsets). Filtering was pure
    anchoring bias (human aesthetic, not statistical signal).
    """
    return False


def generate_groups_elite(
    pool: list[ScoredNumber],
    n_per_group: int = 10,
    n_groups: int = 30,
    top_m: int = 25,
    num_rates: dict[int, float] | None = None,
) -> list[list[ScoredNumber]]:
    """E34 精英枚举 + E42 锚号配额.

    取 top-M (默认 25 以扩大多样性) 精英号, 枚举所有 C(M,K) 组合, 按期望
    命中排序. E42 审计移除了分布形状过滤器 (lift<1 或 p_win<0.995),
    原先附带的多样性约束由显式锚号配额 (每号出现 ≤60% 组) 替代.
    """
    from itertools import combinations as _combs

    if len(pool) < n_per_group:
        return []

    # Rerank by individual rate if available, else use score
    if num_rates:
        ranked = sorted(pool, key=lambda sn: -(num_rates.get(sn.number, 0.25)))
    else:
        ranked = list(pool)  # pool is already score-sorted

    elite = ranked[:min(top_m, len(ranked))]

    candidates = []
    for combo in _combs(elite, n_per_group):
        if not _column_cluster_ok(list(combo)):
            continue
        if num_rates:
            score = sum(num_rates.get(sn.number, 0.25) for sn in combo)
        else:
            score = sum(sn.score for sn in combo)
        candidates.append((score, list(combo)))

    candidates.sort(key=lambda x: -x[0])

    # E42 replacement for distribution filters: explicit anchor-frequency cap.
    # Pure score-maximization over C(top_m, n) trivially fixes the top-scored
    # numbers across every group. Cap any single number's appearance at
    # max_anchor_frac of n_groups to preserve diversity without relying on
    # statistically-useless shape filters.
    max_anchor_frac = 0.60
    anchor_cap = max(1, int(max_anchor_frac * n_groups))
    from collections import Counter as _AC
    usage: _AC[int] = _AC()
    chosen: list[list] = []
    for _score, combo in candidates:
        if len(chosen) >= n_groups:
            break
        nums = [sn.number for sn in combo]
        if any(usage[v] >= anchor_cap for v in nums):
            continue
        chosen.append(combo)
        for v in nums:
            usage[v] += 1
    # Fallback: if too few groups (extreme pool concentration), fill from
    # the rest ignoring the cap.
    if len(chosen) < n_groups:
        seen = {frozenset(sn.number for sn in g) for g in chosen}
        for _score, combo in candidates:
            key = frozenset(sn.number for sn in combo)
            if key in seen:
                continue
            chosen.append(combo)
            seen.add(key)
            if len(chosen) >= n_groups:
                break
    return chosen


def generate_groups(
    pool: list[ScoredNumber],
    n_per_group: int = 10,
    n_groups: int = 10,
    seed: int = 2026,
    candidates: int = 500,
) -> list[list[ScoredNumber]]:
    """
    生成多组选号方案。

    Group1: 按评分降序取top-N。
    Group2+: 随机采样+多样性打分，最大化组间差异。

    Args:
        pool: scored number pool, sorted by score descending
        n_per_group: numbers per group
        n_groups: total groups to generate
        seed: random seed for reproducibility
        candidates: random candidates per group for diversity search

    Returns:
        List of groups, each group is a list of ScoredNumber.
    """
    if not pool or n_per_group <= 0 or n_groups <= 0:
        return []

    rng = random.Random(seed)
    n = min(n_per_group, len(pool))

    groups: list[list[ScoredNumber]] = []
    prev_sets: list[set[int]] = []
    seen_keys: set[frozenset[int]] = set()

    max_possible = math.comb(len(pool), n) if len(pool) >= n else 0

    for g in range(n_groups):
        if len(seen_keys) >= max_possible:
            break

        if g == 0:
            # Group 1: top-N by score with all filters
            group = list(pool[:n])
            if (_has_consecutive([s.number for s in group])
                or not _all_filters_ok(group, n)):
                # Greedy rebuild respecting filters
                group = []
                for sn in pool:
                    trial = group + [sn]
                    trial_n = [s.number for s in trial]
                    if _has_consecutive(trial_n):
                        continue
                    if not _column_cluster_ok(trial):
                        continue
                    if _max_in_window(trial_n, 5) > 3:
                        continue
                    if _max_in_window(trial_n, 10) > (5 if n >= 10 else 4):
                        continue
                    group.append(sn)
                    if len(group) >= n:
                        break
                # Final check + force high if missing
                final_n = [s.number for s in group]
                if final_n and not _distribution_ok(final_n, n):
                    # try swap last element with high candidate
                    if sum(1 for v in final_n if v > 50) < 1:
                        for sn in pool:
                            if sn.number > 50 and sn not in group:
                                group[-1] = sn
                                break
            key = frozenset(sn.number for sn in group)
            groups.append(group)
            prev_sets.append(set(sn.number for sn in group))
            seen_keys.add(key)
            continue

        # Group 2+: density-first sampling
        # Restrict to TOP portion of pool (top 1.5*n numbers) for high quality
        # Score weight >> diversity weight to prioritize hit density
        progress = g / max(n_groups - 1, 1)
        w_score = 5.0  # high weight on row/col probability
        w_div = 1.0 * (1.0 - progress) + 0.2  # low diversity weight

        # Sample from top portion: increase as g grows for diversity
        # Early groups: top 3*n; later groups: full pool
        top_factor = 3.0 + 2.0 * progress  # 3.0 → 5.0
        top_size = min(int(n * top_factor), len(pool))
        top_pool = pool[:top_size]

        best_cand = None
        best_val = -1.0

        m = max(200, int(candidates * (1.0 - 0.5 * progress)))
        for _ in range(m):
            if len(top_pool) < n:
                break
            cand = rng.sample(top_pool, n)
            cand_key = frozenset(sn.number for sn in cand)
            if cand_key in seen_keys:
                continue
            cand_num_list = [sn.number for sn in cand]
            if _has_consecutive(cand_num_list):
                continue
            if not _odd_count_ok(cand_num_list):
                continue
            if not _all_filters_ok(cand, n):
                continue

            cand_nums = set(cand_num_list)
            avg_score = sum(sn.score for sn in cand) / n

            dists = [len(cand_nums.symmetric_difference(ps)) for ps in prev_sets]
            min_dist = min(dists) if dists else 2 * n
            avg_dist = sum(dists) / len(dists) if dists else 2 * n

            val = w_score * avg_score + w_div * (min_dist + 0.3 * avg_dist)
            if val > best_val:
                best_val = val
                best_cand = (cand, cand_key)

        # Fallback: retry if all candidates were duplicates or had consecutive
        if best_cand is None:
            for _ in range(5000):
                cand = rng.sample(pool, n)
                cand_key = frozenset(sn.number for sn in cand)
                if cand_key in seen_keys:
                    continue
                nums_l = [sn.number for sn in cand]
                if _has_consecutive(nums_l):
                    continue
                if not _odd_count_ok(nums_l):
                    continue
                if not _all_filters_ok(cand, n):
                    continue
                best_cand = (cand, cand_key)
                break

        if best_cand is None:
            break

        cand, cand_key = best_cand
        cand_sorted = sorted(cand, key=lambda sn: -sn.score)
        groups.append(cand_sorted)
        prev_sets.append(set(sn.number for sn in cand_sorted))
        seen_keys.add(cand_key)

    # Sort final groups by avg_score descending → g1 = highest probability
    groups.sort(key=lambda g: -sum(sn.score for sn in g) / max(len(g), 1))
    return groups


def run_single_day(
    date_str: str,
    n_per_group: int = 10,
    n_groups: int = 10,
    freshness_days: int = 1,
) -> dict | None:
    """
    为单日生成分组选号，保存CSV和JSON到日期文件夹。

    Returns:
        Summary dict or None on failure.
    """
    df, target_cols = load_data()

    print(f"[WE分组] 计算命中率 (近60天回测), D-{freshness_days}新鲜度...")
    row_rates, col_rates = compute_hit_rates(df, target_cols, n_days=60)

    # Show which rows/cols pass the 27% threshold
    good_rows = {r: rate for r, rate in row_rates.items() if rate >= 0.26}
    good_cols = {c: rate for c, rate in col_rates.items() if rate >= 0.26}
    row_labels = [f"q{Q_LABELS[r]}({rate*100:.1f}%)" for r, rate in sorted(good_rows.items())]
    col_labels = [f"#{c+1}({rate*100:.1f}%)" for c, rate in sorted(good_cols.items())]
    print(f"[WE分组] ≥26%行: {', '.join(row_labels)} ({len(good_rows)}/9)")
    print(f"[WE分组] ≥26%列: {', '.join(col_labels)} ({len(good_cols)}/20)")

    print(f"[WE分组] 构建评分池: {date_str}")
    pool = build_scored_pool(date_str, row_rates, col_rates, df, target_cols,
                             freshness_days=freshness_days)
    if not pool:
        print(f"[WE分组] 无可用号码池: {date_str}")
        return None

    # E34: 计算每个号码的历史个体命中率(近60天去重+D-1池)
    num_rates = _compute_per_number_rates(df, target_cols, n_days=60,
                                          freshness_days=freshness_days)

    print(f"[WE分组] 号码池大小: {len(pool)}, 生成 {n_groups} 组 × {n_per_group} 号 (精英枚举 top-25 + 锚号 60% 配额)")
    groups = generate_groups_elite(pool, n_per_group, n_groups,
                                    top_m=25, num_rates=num_rates)
    # Fallback if elite enumeration yielded too few groups (due to strict filters)
    if len(groups) < min(n_groups, 5):
        print(f"[WE分组] 精英池过滤太严({len(groups)}组), 回退到混合模式")
        groups_extra = generate_groups(pool, n_per_group, n_groups, seed=2026)
        # Merge, dedup
        seen_keys = {frozenset(sn.number for sn in g) for g in groups}
        for g in groups_extra:
            k = frozenset(sn.number for sn in g)
            if k not in seen_keys:
                groups.append(g)
                seen_keys.add(k)
                if len(groups) >= n_groups:
                    break

    # Build output
    out_dir = PRED_DIR / date_str
    out_dir.mkdir(parents=True, exist_ok=True)

    # CSV output — horizontal: groups,num_1,...,num_N
    # File naming: we_groups_{n_per_group}.csv (e.g. we_groups_10.csv, we_groups_9.csv)
    # Default we_groups.csv points to the 10-num version (backward compat)
    csv_path = out_dir / f"we_groups_{n_per_group}.csv"
    num_cols = [f"num_{i+1}" for i in range(n_per_group)]
    csv_rows = []
    for gi, group in enumerate(groups):
        numbers = sorted(sn.number for sn in group)
        row = {"groups": f"g{gi+1}"}
        for ci, col in enumerate(num_cols):
            row[col] = numbers[ci] if ci < len(numbers) else ""
        csv_rows.append(row)
    pd.DataFrame(csv_rows).to_csv(csv_path, index=False)

    # Compute pairwise distances
    group_sets = [set(sn.number for sn in g) for g in groups]
    pairwise_dists = []
    for i in range(len(group_sets)):
        for j in range(i + 1, len(group_sets)):
            pairwise_dists.append(len(group_sets[i].symmetric_difference(group_sets[j])))

    # JSON summary
    summary = {
        "date": date_str,
        "config": {
            "n_per_group": n_per_group,
            "n_groups": n_groups,
        },
        "row_rates": {Q_LABELS[r]: round(v, 4) for r, v in row_rates.items()},
        "col_rates": {str(c + 1): round(v, 4) for c, v in col_rates.items()},
        "pool_size": len(pool),
        "groups": [],
        "pairwise_distance": {
            "avg": round(sum(pairwise_dists) / len(pairwise_dists), 1) if pairwise_dists else 0,
            "min": min(pairwise_dists) if pairwise_dists else 0,
            "max": max(pairwise_dists) if pairwise_dists else 0,
        },
    }

    for gi, group in enumerate(groups):
        numbers = sorted(sn.number for sn in group)
        sources = [f"q{Q_LABELS[sn.row]}×#{sn.col+1}" for sn in group]
        avg_score = sum(sn.score for sn in group) / len(group) if group else 0
        summary["groups"].append({
            "id": gi + 1,
            "numbers": numbers,
            "avg_score": round(avg_score, 4),
            "sources": sources,
        })

    json_path = out_dir / f"we_groups_{n_per_group}_summary.json"
    json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))

    # For n=10, also maintain legacy we_groups.csv / we_groups_summary.json for compat
    if n_per_group == 10:
        (out_dir / "we_groups.csv").write_text(csv_path.read_text())
        (out_dir / "we_groups_summary.json").write_text(json_path.read_text())

    # Also append to daily_report.json if it exists
    report_path = out_dir / "daily_report.json"
    if report_path.exists():
        try:
            report = json.loads(report_path.read_text())
        except Exception:
            report = {}
    else:
        report = {}

    report["we_groups"] = {
        "pool_size": len(pool),
        "n_per_group": n_per_group,
        "n_groups": len(groups),
        "groups": [sorted(sn.number for sn in g) for g in groups],
        "pairwise_distance": summary["pairwise_distance"],
    }
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False))

    # Print copy-friendly CSV: groups,num_1,...,num_N
    print(f"\n[WE分组] 生成 {len(groups)} 组 (池={len(pool)}, ≥26%行列过滤):")
    header = "groups," + ",".join(f"num_{i+1}" for i in range(n_per_group))
    print(header)
    for gi, group in enumerate(groups):
        numbers = sorted(sn.number for sn in group)
        row = f"g{gi+1}," + ",".join(str(n) for n in numbers)
        print(row)
    print()

    if pairwise_dists:
        print(f"[WE分组] 组间距离: avg={summary['pairwise_distance']['avg']:.1f}, "
              f"min={summary['pairwise_distance']['min']}, "
              f"max={summary['pairwise_distance']['max']}")

    print(f"[WE分组] 保存: {csv_path}")
    print(f"[WE分组] 保存: {json_path}")

    return summary


def run_backtest(
    n_per_group: int = 10,
    group_counts: tuple[int, ...] = (10, 30, 50),
    n_days: int = 60,
    min_rate: float = 0.26,
    compare_freshness: bool = False,
) -> None:
    """
    回测: 对历史每天生成分组, 统计10中K命中分布。

    Args:
        compare_freshness: True时对比5种模式 (去重/去重-昨开/去重+D1/D2/D3)
    """
    from collections import Counter
    from kl8Forecasting.backtest_window import resolve_backtest_dates

    df, target_cols = load_data()
    dates = resolve_backtest_dates(df, start_date=BACKTEST_START)
    dates = dates[-n_days:]

    if compare_freshness:
        modes = [
            ("仅去重", 0, 0),          # freshness=0, min_rate=0
            ("去重-昨开", -1, 0),       # special: exclude yesterday's drawn numbers from pool
            ("去重+D-1", 1, 0),         # freshness=1, min_rate=0
            ("去重+D-2", 2, 0),         # freshness=2
            ("去重+D-3", 3, 0),         # freshness=3
        ]
    else:
        modes = [("default", 1 if min_rate == 0 else 1, min_rate)]

    gc_list = [10, 30, 50]  # compare across group counts

    print(f"\n{'='*78}")
    print(f"  WE分组回测对比: {n_days}天, 每组{n_per_group}号, 禁4+连号")
    print(f"{'='*78}")

    # Pre-compute rates once
    row_rates, col_rates = compute_hit_rates(df, target_cols, n_days=60)
    max_gc = max(gc_list)

    # Collect all results: mode -> gc -> hit_dist, daily_ge8
    all_results: dict[str, dict] = {}

    for mode_name, fresh_days, mrate in modes:
        # Per gc -> {k: count}
        hit_dists = {gc: {k: 0 for k in range(11)} for gc in gc_list}
        daily_ge8 = {gc: [] for gc in gc_list}
        pool_sizes: list[int] = []
        total_days = 0

        for i, date_str in enumerate(dates):
            actual = get_actual(df, target_cols, date_str)
            we = _load_we_matrix(date_str)
            if actual is None or we is None:
                continue

            if fresh_days == -1:
                pool = build_scored_pool(
                    date_str, row_rates, col_rates, df, target_cols,
                    min_rate=mrate, freshness_days=0,
                )
                prev_dates = sorted(
                    d.name for d in PRED_DIR.iterdir()
                    if d.is_dir() and d.name.startswith("2") and d.name < date_str
                    and (d / "predictions.csv").exists()
                )
                yest_actual: set[int] = set()
                if prev_dates:
                    ya = get_actual(df, target_cols, prev_dates[-1])
                    if ya:
                        yest_actual = set(ya)
                pool = [sn for sn in pool if sn.number not in yest_actual]
            else:
                pool = build_scored_pool(
                    date_str, row_rates, col_rates, df, target_cols,
                    min_rate=mrate, freshness_days=fresh_days,
                )

            if len(pool) < n_per_group:
                continue

            groups = generate_groups(pool, n_per_group, max_gc, seed=2026)
            actual_set = set(actual)
            total_days += 1
            pool_sizes.append(len(pool))

            group_hits = []
            for group in groups:
                nums = set(sn.number for sn in group)
                group_hits.append(len(nums & actual_set))

            for gc in gc_list:
                subset = group_hits[:gc]
                for h in subset:
                    hit_dists[gc][h] += 1
                daily_ge8[gc].append(sum(1 for h in subset if h >= 8))

        avg_pool = sum(pool_sizes) / len(pool_sizes) if pool_sizes else 0
        all_results[mode_name] = {
            "hit_dists": hit_dists, "daily_ge8": daily_ge8,
            "total_days": total_days, "avg_pool": avg_pool,
        }

    # Print comparison table for each group count
    for gc in gc_list:
        print(f"\n--- {gc}组/天 ---")
        print(f"| 模式 | 池 | 10中7 | 10中8 | 10中9 | 10中10 | ≥8组占比 | ≥8天数 | 均命中 |")
        print(f"|------|-----|-------|-------|-------|--------|---------|--------|--------|")

        for mode_name, _, _ in modes:
            r = all_results[mode_name]
            hd = r["hit_dists"][gc]
            total_groups = sum(hd.values())
            if total_groups == 0:
                continue

            avg_hits = sum(k * v for k, v in hd.items()) / total_groups
            ge8_total = sum(hd[k] for k in range(8, 11))
            ge8_days = sum(1 for n in r["daily_ge8"][gc] if n > 0)
            td = r["total_days"]

            def _fmt(cnt: int) -> str:
                return f"{cnt}({cnt/total_groups*100:.2f}%)" if cnt > 0 else "0"

            ge8_s = f"{ge8_total}({ge8_total/total_groups*100:.2f}%)" if ge8_total > 0 else "0"

            print(f"| {mode_name:<8} | ~{r['avg_pool']:.0f} | {_fmt(hd[7])} | {_fmt(hd[8])} "
                  f"| {_fmt(hd[9])} | {_fmt(hd[10])} | {ge8_s} | {ge8_days}/{td} "
                  f"| {avg_hits:.2f} |")

    print(f"\n> 基线: 随机10/80选10, 期望命中 = 10×20/80 = 2.50/10")
    print(f"> 回测{n_days}天, 5种去重/新鲜度模式 × 3种组数(10/30/50)")


def main() -> None:
    parser = argparse.ArgumentParser(description="WE分组选号生成器")
    parser.add_argument("--date", type=str, default=None, help="目标日期 (YYYY-MM-DD)")
    parser.add_argument("--n-per-group", type=int, default=10, help="每组号码数 (默认10)")
    parser.add_argument("--n-groups", type=int, default=10, help="组数 (默认10)")
    parser.add_argument("--backtest", action="store_true", help="运行回测模式")
    parser.add_argument("--backtest-days", type=int, default=60, help="回测天数 (默认60)")
    parser.add_argument("--min-rate", type=float, default=0.26, help="行列最低命中率过滤 (默认0.26, 0=无过滤)")
    parser.add_argument("--freshness", type=int, default=1, help="D-K新鲜度排除天数 (默认1=D-1)")
    parser.add_argument("--compare-freshness", action="store_true", help="对比去重/D1/D2/D3/去重-昨开")
    args = parser.parse_args()

    if args.compare_freshness:
        run_backtest(args.n_per_group, (10, 30, 50), args.backtest_days, compare_freshness=True)
    elif args.backtest:
        run_backtest(args.n_per_group, (10, 30, 50), args.backtest_days, args.min_rate)
    else:
        if not args.date:
            parser.error("--date is required (or use --backtest)")
        result = run_single_day(args.date, args.n_per_group, args.n_groups,
                               freshness_days=args.freshness)
        if result is None:
            sys.exit(1)


if __name__ == "__main__":
    main()
