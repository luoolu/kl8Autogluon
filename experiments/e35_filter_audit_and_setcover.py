#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E35: WE Group Generator - 淘汰因子全面审计 + 稀有事件集合覆盖选组器
====================================================================

## 目标
1. 对 Tools/we_group_generator.py 当前使用的所有淘汰因子 (F1..F22) 做实证审计:
   - 真组命中存活率 p_win_survive (应 ≥ 0.995, 否则危险)
   - 随机组存活率 p_rand_survive
   - 提升比 lift = p_win_survive / p_rand_survive (判别能力)
   - 池缩减率 1 - p_rand_survive
2. 挖掘行维度 + 历史不可能性的候选新因子.
3. 重新设计选组目标: 密度优先 → 稀有事件覆盖 (最少组数拿下 N/N 或 (N-1)/N).
4. 生成 2026-04-14 的 we_groups_10.csv + we_groups_9.csv.

## 用法
  python experiments/e35_filter_audit_and_setcover.py --audit           # 仅审计
  python experiments/e35_filter_audit_and_setcover.py --mine            # 仅挖掘新因子
  python experiments/e35_filter_audit_and_setcover.py --generate DATE   # 生成CSV
  python experiments/e35_filter_audit_and_setcover.py --all DATE        # 全部

## 默认参数
  p_win_survive_min = 0.995
  backtest_audit_window = 200
  backtest_setcover_window = 100
  n_groups = 30
  allhit_weight = 10.0  (10/10 权重)
  nearhit_weight = 1.0  (10/9 权重)
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from Tools.accuracy_first_engine import load_data, get_actual
from Tools.we_grid_picker import _load_we_matrix, QUANTILES
from Tools.we_group_generator import (
    compute_hit_rates,
    build_scored_pool,
    _compute_per_number_rates,
    _column_cluster_ok,
    _max_in_window,
    _distribution_ok,
    _odd_count_ok,
    _has_consecutive,
    _zone_balanced,
    ScoredNumber,
    BACKTEST_START,
    Q_LABELS,
)
from kl8Forecasting.backtest_window import resolve_backtest_dates

PRED_DIR = PROJECT_ROOT / "Forecasted" / "kl8"
RESULTS_DIR = PROJECT_ROOT / "experiments" / "e35_results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

RNG_SEED = 2026
N_SAMPLES_PER_DAY = 500
BACKTEST_AUDIT = 200
BACKTEST_SETCOVER = 120
P_WIN_SURVIVE_MIN = 0.995


# ============================================================================
# Filter registry
# ============================================================================

@dataclass
class FilterSpec:
    name: str
    desc: str
    fn: Callable[[list[int], int], bool]
    category: str = "distribution"


def _f_odd_ok(nums: list[int], n: int) -> bool:
    return _odd_count_ok(nums)


def _f_no_consec4(nums: list[int], n: int) -> bool:
    return not _has_consecutive(nums, max_run=4)


def _f_span_min(nums: list[int], n: int) -> bool:
    s = sorted(nums)
    return (s[-1] - s[0]) >= (42 if n >= 10 else 38)


def _f_high_gte1(nums: list[int], n: int) -> bool:
    return sum(1 for v in nums if v > 50) >= 1


def _f_very_low_le5(nums: list[int], n: int) -> bool:
    return sum(1 for v in nums if v <= 20) <= 5


def _f_small_cap(nums: list[int], n: int) -> bool:
    return sum(1 for v in nums if v <= 27) <= (7 if n >= 10 else 6)


def _f_min_boundary(nums: list[int], n: int) -> bool:
    return min(nums) <= (28 if n >= 10 else 31)


def _f_max_boundary(nums: list[int], n: int) -> bool:
    return max(nums) >= (53 if n >= 10 else 50)


def _f_window5(nums: list[int], n: int) -> bool:
    return _max_in_window(nums, 5) <= 3


def _f_window10(nums: list[int], n: int) -> bool:
    return _max_in_window(nums, 10) <= (5 if n >= 10 else 4)


def _f_window20(nums: list[int], n: int) -> bool:
    return _max_in_window(nums, 20) <= 6


def _f_max_decade(nums: list[int], n: int) -> bool:
    decades = [sum(1 for v in nums if 10 * i + 1 <= v <= 10 * i + 10) for i in range(8)]
    return max(decades) <= (5 if n >= 10 else 4)


def _f_nonzero_decades(nums: list[int], n: int) -> bool:
    decades = [sum(1 for v in nums if 10 * i + 1 <= v <= 10 * i + 10) for i in range(8)]
    return sum(1 for c in decades if c > 0) >= 4


def _f_same_tail(nums: list[int], n: int) -> bool:
    tails = Counter(v % 10 for v in nums)
    return max(tails.values()) <= 4


def _f_distinct_tails(nums: list[int], n: int) -> bool:
    tails = Counter(v % 10 for v in nums)
    return len(tails) >= (5 if n >= 10 else 4)


def _f_path012(nums: list[int], n: int) -> bool:
    path = [sum(1 for v in nums if v % 3 == i) for i in range(3)]
    return sum(1 for c in path if c == 0) <= 1


def _f_max_gap(nums: list[int], n: int) -> bool:
    s = sorted(nums)
    mg = max(s[i + 1] - s[i] for i in range(len(s) - 1))
    return mg <= (37 if n >= 10 else 40)


def _f_ac(nums: list[int], n: int) -> bool:
    diffs = set()
    for i in range(len(nums)):
        for j in range(i + 1, len(nums)):
            diffs.add(nums[j] - nums[i])
    return (len(diffs) - (len(nums) - 1)) >= (17 if n >= 10 else 14)


# Candidate new filters
def _f_zone_balanced(nums: list[int], n: int) -> bool:
    return _zone_balanced(nums, n)


def _f_sum_bucket(nums: list[int], n: int) -> bool:
    """Sum must lie within P1–P99 of historical winner draws."""
    s = sum(nums)
    if n >= 10:
        return 250 <= s <= 560
    return 220 <= s <= 510


def _f_prime_cap(nums: list[int], n: int) -> bool:
    primes = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79}
    pc = sum(1 for v in nums if v in primes)
    if n >= 10:
        return 1 <= pc <= 6
    return 1 <= pc <= 6


def _f_div5_cap(nums: list[int], n: int) -> bool:
    d5 = sum(1 for v in nums if v % 5 == 0)
    if n >= 10:
        return d5 <= 5
    return d5 <= 5


def _f_median_band(nums: list[int], n: int) -> bool:
    med = sorted(nums)[len(nums) // 2]
    if n >= 10:
        return 20 <= med <= 62
    return 18 <= med <= 64


def _f_long_odd_run(nums: list[int], n: int) -> bool:
    s = sorted(nums)
    run = 1
    mx = 1
    for i in range(1, len(s)):
        if (s[i] - s[i - 1]) == 2 and (s[i] % 2) == (s[i - 1] % 2):
            run += 1
            mx = max(mx, run)
        else:
            run = 1
    return mx <= 4


BASE_FILTERS: list[FilterSpec] = [
    FilterSpec("F4_odd", "奇数个数∈[3,7]", _f_odd_ok, "parity"),
    FilterSpec("F6_no_consec4", "禁止≥4连号", _f_no_consec4, "sequence"),
    FilterSpec("F7_span", "跨度≥42/38", _f_span_min, "spread"),
    FilterSpec("F8_high_gte1", "大数(>50)≥1", _f_high_gte1, "zone"),
    FilterSpec("F9_vlow_le5", "极低(≤20)≤5", _f_very_low_le5, "zone"),
    FilterSpec("F10_small_cap", "小数(≤27)≤7/6", _f_small_cap, "zone"),
    FilterSpec("F11a_min_bound", "min≤28/31", _f_min_boundary, "extremes"),
    FilterSpec("F11b_max_bound", "max≥53/50", _f_max_boundary, "extremes"),
    FilterSpec("F12_win5", "5窗口密度≤3", _f_window5, "cluster"),
    FilterSpec("F13_win10", "10窗口密度≤5/4", _f_window10, "cluster"),
    FilterSpec("F14_win20", "20窗口密度≤6", _f_window20, "cluster"),
    FilterSpec("F15_max_decade", "max-decade≤5/4", _f_max_decade, "zone"),
    FilterSpec("F16_nz_decades", "非零decade≥4", _f_nonzero_decades, "coverage"),
    FilterSpec("F17_same_tail", "同尾≤4", _f_same_tail, "tail"),
    FilterSpec("F18_distinct_tails", "不同尾≥5/4", _f_distinct_tails, "tail"),
    FilterSpec("F19_path012", "012空路≤1", _f_path012, "mod"),
    FilterSpec("F20_max_gap", "最大间隔≤37/40", _f_max_gap, "gap"),
    FilterSpec("F21_ac", "AC复杂度≥17/14", _f_ac, "complexity"),
]

CANDIDATE_FILTERS: list[FilterSpec] = [
    FilterSpec("NF_zone_bal", "4区严格均衡", _f_zone_balanced, "zone"),
    FilterSpec("NF_sum_bucket", "和值P1-P99", _f_sum_bucket, "aggregate"),
    FilterSpec("NF_prime_cap", "质数1-6", _f_prime_cap, "numtype"),
    FilterSpec("NF_div5_cap", "5倍数≤5", _f_div5_cap, "numtype"),
    FilterSpec("NF_median_band", "中位数∈[20,62]", _f_median_band, "aggregate"),
    FilterSpec("NF_long_odd_run", "奇/偶等差链≤4", _f_long_odd_run, "sequence"),
]


# ============================================================================
# Backtest: sample winner / random subsets and measure survival
# ============================================================================

def _load_backtest_actuals(n_days: int) -> list[list[int]]:
    df, target_cols = load_data()
    dates = resolve_backtest_dates(df, start_date=BACKTEST_START)
    dates = dates[-n_days:]
    out = []
    for d in dates:
        a = get_actual(df, target_cols, d)
        if a:
            out.append(sorted(a))
    return out


def audit_filters(n: int, days: int = BACKTEST_AUDIT, n_samples: int = N_SAMPLES_PER_DAY) -> pd.DataFrame:
    actuals = _load_backtest_actuals(days)
    rng = random.Random(RNG_SEED)

    all_filters = BASE_FILTERS + CANDIDATE_FILTERS

    # Precompute winner / random subsets
    winner_subs: list[list[int]] = []
    for a in actuals:
        for _ in range(n_samples):
            winner_subs.append(rng.sample(a, n))
    random_subs: list[list[int]] = []
    for _ in range(len(winner_subs)):
        random_subs.append(rng.sample(range(1, 81), n))

    rows = []
    for f in all_filters:
        w_ok = sum(1 for s in winner_subs if f.fn(s, n))
        r_ok = sum(1 for s in random_subs if f.fn(s, n))
        p_win = w_ok / len(winner_subs)
        p_rand = r_ok / len(random_subs)
        lift = p_win / p_rand if p_rand > 0 else float("inf")
        rows.append({
            "filter": f.name,
            "desc": f.desc,
            "category": f.category,
            "p_win_survive": round(p_win, 4),
            "p_rand_survive": round(p_rand, 4),
            "lift": round(lift, 3),
            "pool_reduction": round(1 - p_rand, 4),
            "safe": p_win >= P_WIN_SURVIVE_MIN,
            "candidate": f in CANDIDATE_FILTERS,
        })
    return pd.DataFrame(rows)


# ============================================================================
# Combined filter chain (all approved) + row-dim scoring
# ============================================================================

def approved_filters(audit_df: pd.DataFrame) -> list[FilterSpec]:
    all_filters = BASE_FILTERS + CANDIDATE_FILTERS
    approved_names = set(audit_df[audit_df["safe"]]["filter"].tolist())
    return [f for f in all_filters if f.name in approved_names]


def pass_all_filters(nums: list[int], n: int, filters: list[FilterSpec]) -> bool:
    return all(f.fn(nums, n) for f in filters)


# ============================================================================
# Set-cover selector for rare-event coverage
# ============================================================================

@dataclass
class CoverEvent:
    """A (draw, target_k) pair - one unit of rare-event coverage."""
    draw_idx: int
    target_k: int  # N or N-1
    actual: frozenset[int]
    weight: float


def build_candidate_pool(
    pool: list[ScoredNumber],
    n: int,
    filters: list[FilterSpec],
    num_rates: dict[int, float],
    row_rates: dict[int, float],
    col_rates: dict[int, float],
    max_candidates: int = 20000,
    seed: int = RNG_SEED,
) -> list[tuple[frozenset[int], float, list[ScoredNumber]]]:
    """Generate a large validated pool of candidate groups (elite + random sampling).

    Returns list of (numbers_frozen, probability_score, ScoredNumber list).
    """
    from itertools import combinations as _combs

    rng = random.Random(seed)
    candidates: dict[frozenset[int], tuple[float, list[ScoredNumber]]] = {}

    # Part A: sampled elite enumeration (avoid lexicographic anchor bias)
    ELITE_CAP = 3000
    elite_pool = pool[:min(25, len(pool))]
    if len(elite_pool) >= n:
        all_combos = list(_combs(elite_pool, n))
        rng.shuffle(all_combos)
        for combo in all_combos:
            nums = sorted(sn.number for sn in combo)
            if not pass_all_filters(nums, n, filters):
                continue
            if not _column_cluster_ok(list(combo)):
                continue
            score = sum(
                0.6 * num_rates.get(sn.number, 0.25)
                + 0.2 * row_rates.get(sn.row, 0.25)
                + 0.2 * col_rates.get(sn.col, 0.25)
                for sn in combo
            )
            key = frozenset(nums)
            if key not in candidates or score > candidates[key][0]:
                candidates[key] = (score, list(combo))
            if len(candidates) >= ELITE_CAP:
                break

    # Part B: random sampling over full pool (deeper diversity)
    if len(pool) >= n:
        attempts = 0
        target = max_candidates
        while len(candidates) < target and attempts < target * 20:
            attempts += 1
            combo = rng.sample(pool, n)
            nums = sorted(sn.number for sn in combo)
            if not pass_all_filters(nums, n, filters):
                continue
            if not _column_cluster_ok(list(combo)):
                continue
            key = frozenset(nums)
            if key in candidates:
                continue
            score = sum(
                0.6 * num_rates.get(sn.number, 0.25)
                + 0.2 * row_rates.get(sn.row, 0.25)
                + 0.2 * col_rates.get(sn.col, 0.25)
                for sn in combo
            )
            candidates[key] = (score, list(combo))

    return [(k, v[0], v[1]) for k, v in candidates.items()]


def select_setcover(
    candidates: list[tuple[frozenset[int], float, list[ScoredNumber]]],
    events: list[CoverEvent],
    n_groups: int,
    n: int,
    diversity_min: int = 6,
    max_anchor_frac: float = 0.67,
) -> list[list[ScoredNumber]]:
    """Greedy weighted set cover with diversity constraint.

    Objective: maximize sum(event.weight) over events covered by at least one group,
               subject to pairwise symmetric_difference ≥ diversity_min.
    Fallback: when all events covered or too few candidates, pick by probability + diversity.
    """
    # Precompute coverage: cand_idx -> set of event_idx it covers
    covers: list[set[int]] = []
    for _, _, combo in candidates:
        cnums = frozenset(sn.number for sn in combo)
        cov = set()
        for ei, ev in enumerate(events):
            inter = len(cnums & ev.actual)
            if inter >= ev.target_k:
                cov.add(ei)
        covers.append(cov)

    # Greedy with anchor-spread
    selected_idx: list[int] = []
    selected_keys: list[frozenset[int]] = []
    covered_events: set[int] = set()
    event_weights = {i: e.weight for i, e in enumerate(events)}
    number_counts: Counter[int] = Counter()
    max_anchor = int(n_groups * max_anchor_frac)  # e.g. 20 of 30

    # First: seed with highest probability combo
    probs = [c[1] for c in candidates]
    seed_idx = max(range(len(candidates)), key=lambda i: probs[i])
    selected_idx.append(seed_idx)
    selected_keys.append(candidates[seed_idx][0])
    covered_events |= covers[seed_idx]
    for num in candidates[seed_idx][0]:
        number_counts[num] += 1

    while len(selected_idx) < n_groups:
        best_score = -1.0
        best = -1
        for i in range(len(candidates)):
            if i in selected_idx:
                continue
            key = candidates[i][0]
            # Diversity constraint
            ok = True
            for sk in selected_keys:
                if len(key.symmetric_difference(sk)) < diversity_min:
                    ok = False
                    break
            if not ok:
                continue
            # Anchor-spread: reject if adding this combo would push any number over max_anchor
            bad = False
            for num in key:
                if number_counts[num] + 1 > max_anchor:
                    bad = True
                    break
            if bad:
                continue
            new_cov = covers[i] - covered_events
            marginal = sum(event_weights[e] for e in new_cov)
            # Strong anti-anchor bonus: prefer combos using less-seen numbers
            anchor_bonus = -0.5 * sum(number_counts[num] for num in key) / max(len(selected_idx), 1)
            score = marginal * 100.0 + candidates[i][1] + anchor_bonus
            if score > best_score:
                best_score = score
                best = i
        if best < 0:
            # Loosen diversity only. Anchor cap is HARD.
            if diversity_min > 2:
                diversity_min -= 1
                continue
            break
        selected_idx.append(best)
        selected_keys.append(candidates[best][0])
        covered_events |= covers[best]
        for num in candidates[best][0]:
            number_counts[num] += 1

    return [candidates[i][2] for i in selected_idx]


def build_cover_events(days: int, n: int, allhit_weight: float, nearhit_weight: float) -> list[CoverEvent]:
    actuals = _load_backtest_actuals(days)
    events = []
    for i, a in enumerate(actuals):
        events.append(CoverEvent(i, n, frozenset(a), allhit_weight))
        events.append(CoverEvent(i, n - 1, frozenset(a), nearhit_weight))
    return events


# ============================================================================
# Generation pipeline
# ============================================================================

def _compute_hot_exclusions(date_str: str) -> set[int]:
    """E35b audit: exclude HOT_10d_ge5 + STREAK_ge4 numbers."""
    df, target_cols = load_data()
    dates = resolve_backtest_dates(df, start_date=BACKTEST_START)
    dates = [d for d in dates if d < date_str][-20:]
    prior = []
    for d in dates:
        a = get_actual(df, target_cols, d)
        if a:
            prior.append(sorted(a))
    excl: set[int] = set()
    # HOT_10d_ge5
    if len(prior) >= 10:
        c = Counter()
        for a in prior[-10:]:
            for n in a:
                c[n] += 1
        excl |= {n for n, v in c.items() if v >= 5}
    # STREAK_ge4
    for n in range(1, 81):
        s = 0
        for a in reversed(prior):
            if n in a:
                s += 1
            else:
                break
        if s >= 4:
            excl.add(n)
    return excl


def generate_for_date(
    date_str: str,
    n: int,
    n_groups: int = 75,
    diversity_min: int = 6,
    audit_df: pd.DataFrame | None = None,
    use_hot_exclusions: bool = True,
) -> tuple[list[list[ScoredNumber]], dict]:
    df, target_cols = load_data()
    if audit_df is None:
        audit_df = audit_filters(n)
    filters = approved_filters(audit_df)

    row_rates, col_rates = compute_hit_rates(df, target_cols, n_days=60)
    num_rates = _compute_per_number_rates(df, target_cols, n_days=60, freshness_days=1)
    pool = build_scored_pool(
        date_str, row_rates, col_rates, df, target_cols,
        min_rate=0.26, freshness_days=1,
    )
    if not pool or len(pool) < n:
        # Relax row/col threshold if pool too small
        pool = build_scored_pool(
            date_str, row_rates, col_rates, df, target_cols,
            min_rate=0.0, freshness_days=1,
        )
    if not pool or len(pool) < n:
        raise RuntimeError(f"Pool too small for {date_str}: {len(pool)}")

    # E35b: exclude over-hot and long-streak numbers
    hot_excl: set[int] = set()
    if use_hot_exclusions:
        hot_excl = _compute_hot_exclusions(date_str)
        pool_before = len(pool)
        pool = [sn for sn in pool if sn.number not in hot_excl]
        print(f"[E35] HOT exclusions: {sorted(hot_excl)} → pool {pool_before} → {len(pool)}")
        if len(pool) < n:
            print("[E35] WARN: pool too small after HOT exclusions, reverting")
            pool = build_scored_pool(
                date_str, row_rates, col_rates, df, target_cols,
                min_rate=0.26, freshness_days=1,
            )
            hot_excl = set()

    print(f"[E35] Pool={len(pool)}, filters approved={len(filters)}/{len(BASE_FILTERS)+len(CANDIDATE_FILTERS)}")

    # Scale candidate pool with n_groups
    max_c = max(10000, int(n_groups * 400))
    candidates = build_candidate_pool(
        pool, n, filters, num_rates, row_rates, col_rates,
        max_candidates=max_c,
    )
    print(f"[E35] Candidate pool: {len(candidates)} valid combos")

    if not candidates:
        raise RuntimeError(f"No valid candidates for {date_str}")

    events = build_cover_events(BACKTEST_SETCOVER, n, allhit_weight=10.0, nearhit_weight=1.0)
    groups = select_setcover(candidates, events, n_groups, n, diversity_min=diversity_min)

    # Sort groups by probability score descending (first = highest individual confidence)
    groups_with_score = []
    for g in groups:
        key = frozenset(sn.number for sn in g)
        for (k, s, _) in candidates:
            if k == key:
                groups_with_score.append((s, g))
                break
    groups_with_score.sort(key=lambda x: -x[0])
    groups_sorted = [g for _, g in groups_with_score]

    # Compute pairwise distances
    sets = [frozenset(sn.number for sn in g) for g in groups_sorted]
    pairwise = []
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            pairwise.append(len(sets[i].symmetric_difference(sets[j])))

    # Simulated coverage metrics on training window
    cov_n = 0
    cov_nm1 = 0
    actuals = _load_backtest_actuals(BACKTEST_SETCOVER)
    for a in actuals:
        aset = set(a)
        hits = [len(s & aset) for s in sets]
        if max(hits) >= n:
            cov_n += 1
        if max(hits) >= n - 1:
            cov_nm1 += 1
    # First-hit index among groups (lower = better)
    first_hit_ranks_n = []
    first_hit_ranks_nm1 = []
    for a in actuals:
        aset = set(a)
        hit_idx_n = next((i for i, s in enumerate(sets) if len(s & aset) >= n), None)
        hit_idx_nm1 = next((i for i, s in enumerate(sets) if len(s & aset) >= n - 1), None)
        if hit_idx_n is not None:
            first_hit_ranks_n.append(hit_idx_n + 1)
        if hit_idx_nm1 is not None:
            first_hit_ranks_nm1.append(hit_idx_nm1 + 1)

    summary = {
        "date": date_str,
        "n_per_group": n,
        "n_groups": len(groups_sorted),
        "pool_size": len(pool),
        "candidate_pool": len(candidates),
        "diversity_min": diversity_min,
        "backtest_days": BACKTEST_SETCOVER,
        "filters_approved": [f.name for f in filters],
        "filters_rejected": audit_df[~audit_df["safe"]]["filter"].tolist(),
        "pairwise_distance": {
            "avg": round(sum(pairwise) / len(pairwise), 2) if pairwise else 0,
            "min": min(pairwise) if pairwise else 0,
            "max": max(pairwise) if pairwise else 0,
        },
        "training_coverage": {
            f"{n}_of_{n}_days": cov_n,
            f"{n-1}_of_{n}_days": cov_nm1,
            "total_days": len(actuals),
            f"mean_first_hit_rank_{n}_of_{n}": round(np.mean(first_hit_ranks_n), 2) if first_hit_ranks_n else None,
            f"mean_first_hit_rank_{n-1}_of_{n}": round(np.mean(first_hit_ranks_nm1), 2) if first_hit_ranks_nm1 else None,
        },
    }
    return groups_sorted, summary


def write_csv(groups: list[list[ScoredNumber]], date_str: str, n: int, summary: dict) -> Path:
    out_dir = PRED_DIR / date_str
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"we_groups_{n}.csv"
    num_cols = [f"num_{i+1}" for i in range(n)]
    rows = []
    for gi, group in enumerate(groups):
        nums = sorted(sn.number for sn in group)
        row = {"groups": f"g{gi+1}"}
        for ci, col in enumerate(num_cols):
            row[col] = nums[ci] if ci < len(nums) else ""
        rows.append(row)
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    # Summary JSON
    sum_path = out_dir / f"we_groups_{n}_summary.json"
    out = dict(summary)
    out["groups"] = []
    for gi, group in enumerate(groups):
        nums = sorted(sn.number for sn in group)
        out["groups"].append({
            "id": gi + 1,
            "numbers": nums,
            "sources": [f"q{Q_LABELS[sn.row]}×#{sn.col+1}" for sn in group],
        })
    sum_path.write_text(json.dumps(out, indent=2, ensure_ascii=False))

    # Legacy we_groups.csv for N=10 back-compat
    if n == 10:
        (out_dir / "we_groups.csv").write_text(csv_path.read_text())
        (out_dir / "we_groups_summary.json").write_text(sum_path.read_text())

    return csv_path


# ============================================================================
# Main
# ============================================================================

def main() -> None:
    ap = argparse.ArgumentParser(description="E35 filter audit + set-cover generator")
    ap.add_argument("--audit", action="store_true")
    ap.add_argument("--generate", type=str, help="Date to generate CSVs for (YYYY-MM-DD)")
    ap.add_argument("--n", type=int, default=10, help="N per group (10 or 9). Use --both for both.")
    ap.add_argument("--both", action="store_true", help="Generate both N=10 and N=9")
    ap.add_argument("--diversity", type=int, default=6, help="Min symmetric-diff between groups")
    ap.add_argument("--n-groups", type=int, default=75)
    ap.add_argument("--no-hot-exclusion", action="store_true",
                    help="禁用HOT_10d_ge5+STREAK_ge4号码排除")
    args = ap.parse_args()

    if args.audit or not args.generate:
        print(f"\n{'='*78}\n  E35 FILTER AUDIT (N=10)\n{'='*78}")
        df10 = audit_filters(10)
        print(df10.to_string(index=False))
        df10.to_csv(RESULTS_DIR / "audit_n10.csv", index=False)

        print(f"\n{'='*78}\n  E35 FILTER AUDIT (N=9)\n{'='*78}")
        df9 = audit_filters(9)
        print(df9.to_string(index=False))
        df9.to_csv(RESULTS_DIR / "audit_n9.csv", index=False)

        if not args.generate:
            return

    if args.generate:
        date_str = args.generate
        if args.both:
            ns = [10, 9]
        else:
            ns = [args.n]
        for n in ns:
            print(f"\n{'='*78}\n  GENERATING {date_str} N={n}\n{'='*78}")
            audit_df = audit_filters(n)
            groups, summary = generate_for_date(
                date_str, n,
                n_groups=args.n_groups,
                diversity_min=args.diversity,
                audit_df=audit_df,
                use_hot_exclusions=not args.no_hot_exclusion,
            )
            csv_path = write_csv(groups, date_str, n, summary)
            print(f"[E35] Wrote {csv_path}")
            print(f"[E35] Coverage: {summary['training_coverage']}")
            print(f"[E35] Pairwise dist: {summary['pairwise_distance']}")
            print(f"\nGroups:")
            print("groups," + ",".join(f"num_{i+1}" for i in range(n)))
            for gi, g in enumerate(groups):
                nums = sorted(sn.number for sn in g)
                print(f"g{gi+1}," + ",".join(str(x) for x in nums))


if __name__ == "__main__":
    main()
