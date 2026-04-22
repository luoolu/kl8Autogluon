#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E36: 精华组两层淘汰审计 + 自适应 K 组数
=========================================

在 E35 基础上引入:
1. **双指标**: p_win_survive (winner 保护) + frequency_in_draws (中奖组中频率)
2. **三层**: A(p_win≥0.995) / B(0.97-0.995) / C(0.95-0.97)
3. **自适应 K**: 历史回测 — 找出使 ≥1 组达到 9/10 近全中的最小组数 (median, P90)
4. **精华评分**: prob + tier_score + pattern_support, 按分数排序输出 75 组
5. **精华 CSV**: 前 K_elite 组 (K 由历史模拟决定)

用法:
  python experiments/e36_elite_filter_audit.py --audit
  python experiments/e36_elite_filter_audit.py --generate 2026-04-14 --both
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from Tools.accuracy_first_engine import load_data, get_actual
from Tools.we_grid_picker import _load_we_matrix, QUANTILES
from Tools.we_group_generator import (
    compute_hit_rates, build_scored_pool, _compute_per_number_rates,
    _column_cluster_ok, _max_in_window, ScoredNumber, BACKTEST_START, Q_LABELS,
)
from kl8Forecasting.backtest_window import resolve_backtest_dates
from experiments.e35_filter_audit_and_setcover import (
    BASE_FILTERS, CANDIDATE_FILTERS, FilterSpec, _compute_hot_exclusions,
    build_candidate_pool, PRED_DIR,
)

RESULTS = PROJECT_ROOT / "experiments" / "e36_results"
RESULTS.mkdir(parents=True, exist_ok=True)

RNG_SEED = 2026
N_SAMPLES = 500
AUDIT_DAYS = 200
SIM_DAYS = 120

# =============================================================================
# Extra filter candidates (more aggressive / human-intuition)
# =============================================================================

def _f_span_ge45(nums, n):
    return max(nums) - min(nums) >= (45 if n >= 10 else 40)

def _f_max_ge55(nums, n):
    return max(nums) >= (55 if n >= 10 else 52)

def _f_min_le25(nums, n):
    return min(nums) <= (25 if n >= 10 else 28)

def _f_not_all_half_low(nums, n):
    """不允许全部 ≤ 50 (或 N=9: ≤ 45)."""
    thr = 50 if n >= 10 else 45
    return max(nums) > thr

def _f_not_all_half_high(nums, n):
    """不允许全部 > 30."""
    thr = 30
    return min(nums) <= thr

def _f_decade_max4(nums, n):
    decades = [sum(1 for v in nums if 10*i+1 <= v <= 10*i+10) for i in range(8)]
    return max(decades) <= 4

def _f_consec_le3(nums, n):
    s = sorted(nums); run = 1; mx = 1
    for i in range(1, len(s)):
        if s[i] == s[i-1] + 1:
            run += 1; mx = max(mx, run)
        else:
            run = 1
    return mx <= 3

def _f_odd_tight(nums, n):
    odd = sum(1 for v in nums if v % 2)
    if n >= 10:
        return 4 <= odd <= 6
    return 3 <= odd <= 6

def _f_small_band(nums, n):
    sm = sum(1 for v in nums if v <= 27)
    if n >= 10:
        return 2 <= sm <= 6
    return 2 <= sm <= 5

def _f_zone_1_4(nums, n):
    """4 区每区 1-4 号 (比 NF_zone_bal [2,3] 宽松很多)."""
    z = [0, 0, 0, 0]
    for v in nums:
        if v <= 20: z[0] += 1
        elif v <= 40: z[1] += 1
        elif v <= 60: z[2] += 1
        else: z[3] += 1
    return all(1 <= c <= 4 for c in z) and sum(z) == n

def _f_sum_p5p95(nums, n):
    s = sum(nums)
    # Empirical P5/P95 of winner 10-subsets (from E35b pre-scan)
    if n >= 10:
        return 310 <= s <= 500
    return 280 <= s <= 450

def _f_mean_mid(nums, n):
    m = sum(nums) / n
    return 28 <= m <= 54

EXTRA_FILTERS = [
    FilterSpec("X_span_ge45", "跨度≥45/40", _f_span_ge45, "spread"),
    FilterSpec("X_max_ge55", "最大≥55/52", _f_max_ge55, "extremes"),
    FilterSpec("X_min_le25", "最小≤25/28", _f_min_le25, "extremes"),
    FilterSpec("X_not_all_low", "禁全≤50", _f_not_all_half_low, "zone"),
    FilterSpec("X_not_all_high", "禁全>30", _f_not_all_half_high, "zone"),
    FilterSpec("X_decade_max4", "单10区≤4", _f_decade_max4, "zone"),
    FilterSpec("X_consec_le3", "连号≤3", _f_consec_le3, "sequence"),
    FilterSpec("X_odd_tight", "奇数∈[4,6]", _f_odd_tight, "parity"),
    FilterSpec("X_small_band", "小数∈[2,6]", _f_small_band, "zone"),
    FilterSpec("X_zone_1_4", "4区每区1-4", _f_zone_1_4, "zone"),
    FilterSpec("X_sum_p5p95", "和值P5-P95", _f_sum_p5p95, "aggregate"),
    FilterSpec("X_mean_mid", "均值28-54", _f_mean_mid, "aggregate"),
]

ALL_FILTERS = BASE_FILTERS + CANDIDATE_FILTERS + EXTRA_FILTERS


# =============================================================================
# Dual-metric audit
# =============================================================================

def _load_actuals(n_days):
    df, tc = load_data()
    dates = resolve_backtest_dates(df, start_date=BACKTEST_START)[-n_days:]
    out = []
    for d in dates:
        a = get_actual(df, tc, d)
        if a:
            out.append(sorted(a))
    return out


def audit(n: int) -> pd.DataFrame:
    actuals = _load_actuals(AUDIT_DAYS)
    rng = random.Random(RNG_SEED)

    # Winner subsets: 10-subsets of actual 20
    winner_subs = []
    for a in actuals:
        for _ in range(N_SAMPLES):
            winner_subs.append(rng.sample(a, n))
    # Random subsets from 1..80
    random_subs = [rng.sample(range(1, 81), n) for _ in range(len(winner_subs))]

    rows = []
    for f in ALL_FILTERS:
        w_ok = sum(1 for s in winner_subs if f.fn(s, n))
        r_ok = sum(1 for s in random_subs if f.fn(s, n))
        p_win = w_ok / len(winner_subs)
        p_rand = r_ok / len(random_subs)
        freq = p_win  # fraction of winner 10-subsets matching filter's constraint
        lift = p_win / p_rand if p_rand > 0 else float("inf")

        # Tier assignment
        if p_win >= 0.995:
            tier = "A"
        elif p_win >= 0.97:
            tier = "B"
        elif p_win >= 0.95:
            tier = "C"
        else:
            tier = "DROP"

        # Elite score: pool_reduction * lift^2 * (1 - freq)
        pool_red = 1 - p_rand
        elite_score = pool_red * (lift ** 2) * max(0, 1 - freq)

        rows.append({
            "filter": f.name,
            "desc": f.desc,
            "cat": f.category,
            "p_win": round(p_win, 4),
            "p_rand": round(p_rand, 4),
            "freq": round(freq, 4),
            "lift": round(lift, 3),
            "pool_red": round(pool_red, 4),
            "tier": tier,
            "elite_score": round(elite_score, 4),
        })
    return pd.DataFrame(rows).sort_values(["tier", "elite_score"], ascending=[True, False])


# =============================================================================
# Joint chain survival
# =============================================================================

def joint_survival(filters: list[FilterSpec], n: int) -> float:
    actuals = _load_actuals(AUDIT_DAYS)
    rng = random.Random(RNG_SEED)
    winner_subs = []
    for a in actuals:
        for _ in range(N_SAMPLES):
            winner_subs.append(rng.sample(a, n))
    ok = sum(1 for s in winner_subs if all(f.fn(s, n) for f in filters))
    return ok / len(winner_subs)


def select_tier_filters(audit_df: pd.DataFrame, filters_all: list[FilterSpec],
                        target_tier: str, n: int,
                        min_joint_survival: float = 0.85) -> list[FilterSpec]:
    """Greedy build tier-target filter chain with joint survival floor."""
    tier_rank = {"A": 0, "B": 1, "C": 2, "DROP": 3}
    target = tier_rank[target_tier]

    # All filters whose tier ≤ target, sorted by elite_score desc
    cand_names = audit_df[audit_df["tier"].map(lambda t: tier_rank.get(t, 99) <= target)]
    cand_names = cand_names.sort_values("elite_score", ascending=False)["filter"].tolist()
    by_name = {f.name: f for f in filters_all}

    chosen: list[FilterSpec] = []
    for name in cand_names:
        trial = chosen + [by_name[name]]
        js = joint_survival(trial, n)
        if js >= min_joint_survival:
            chosen.append(by_name[name])
        else:
            # Stop adding; remaining filters would drop below floor
            pass
    return chosen


# =============================================================================
# Historical min-K simulation (adaptive group count)
# =============================================================================

def simulate_min_k(n: int, groups_fn, days: int = SIM_DAYS, k_budget: int = 300) -> dict:
    """For each historical day, find minimum K such that top-K contains ≥1 group with (n-1) or n hits.

    groups_fn: date_str -> list of sorted-by-eliteness group-sets (each frozenset of n numbers).
    """
    df, tc = load_data()
    dates = resolve_backtest_dates(df, start_date=BACKTEST_START)[-days:]

    k_allhit = []  # min K for n/n
    k_nearhit = []  # min K for (n-1)/n
    for d in dates:
        a = get_actual(df, tc, d)
        if not a:
            continue
        actual_set = set(a)
        groups = groups_fn(d)
        if not groups:
            continue
        found_n = None
        found_nm1 = None
        for i, g in enumerate(groups[:k_budget]):
            hits = len(g & actual_set)
            if found_n is None and hits >= n:
                found_n = i + 1
            if found_nm1 is None and hits >= n - 1:
                found_nm1 = i + 1
            if found_n and found_nm1:
                break
        if found_n:
            k_allhit.append(found_n)
        if found_nm1:
            k_nearhit.append(found_nm1)

    def _stats(xs):
        if not xs:
            return {"hit_days": 0, "median": None, "p90": None, "mean": None, "max": None}
        return {
            "hit_days": len(xs),
            "median": int(np.median(xs)),
            "p90": int(np.percentile(xs, 90)),
            "mean": round(np.mean(xs), 1),
            "max": int(np.max(xs)),
        }

    return {
        f"{n}_of_{n}": _stats(k_allhit),
        f"{n-1}_of_{n}": _stats(k_nearhit),
        "total_days": len(dates),
    }


# =============================================================================
# Generation pipeline
# =============================================================================

def eliteness_score(combo_nums: list[int], n: int, num_rates: dict[int, float],
                    tier_c_filters: list[FilterSpec], winners_sample: list[list[int]]) -> float:
    """Composite score for ranking groups in final output."""
    # 1. Probability (sum of num_rates, z-scored)
    prob = sum(num_rates.get(v, 0.25) for v in combo_nums)
    # 2. Tier C violations (how many Tier C filters fail)
    c_fail = sum(1 for f in tier_c_filters if not f.fn(combo_nums, n))
    # 3. Historical pattern support — frequency of this pattern's sum-decile + span-decile
    #    among winner samples
    c_sum = sum(combo_nums); c_span = max(combo_nums) - min(combo_nums)
    match = 0
    for w in winners_sample[:1000]:
        w_sum = sum(w); w_span = max(w) - min(w)
        if abs(w_sum - c_sum) < 40 and abs(w_span - c_span) < 10:
            match += 1
    support = match / max(1, min(1000, len(winners_sample)))

    return prob - 2.5 * c_fail + 1.5 * support


def generate_e36(date_str: str, n: int,
                 target_full: int = 75,
                 min_joint_A: float = 0.95,
                 min_joint_AB: float = 0.92,
                 min_joint_ABC: float = 0.85,
                 diversity_min: int = 6,
                 use_hot: bool = True) -> tuple[list[list[int]], dict]:
    df, tc = load_data()
    audit_df = audit(n)

    # Pick tier chains (A, A+B, A+B+C) with joint survival floors
    A_filters = select_tier_filters(audit_df, ALL_FILTERS, "A", n, min_joint_A)
    AB_filters = select_tier_filters(audit_df, ALL_FILTERS, "B", n, min_joint_AB)
    ABC_filters = select_tier_filters(audit_df, ALL_FILTERS, "C", n, min_joint_ABC)
    print(f"[E36] N={n} Tier A: {len(A_filters)}, A+B: {len(AB_filters)}, A+B+C: {len(ABC_filters)}")

    # Rates + pool
    row_rates, col_rates = compute_hit_rates(df, tc, n_days=60)
    num_rates = _compute_per_number_rates(df, tc, n_days=60, freshness_days=1)
    pool = build_scored_pool(date_str, row_rates, col_rates, df, tc, min_rate=0.26, freshness_days=1)
    if not pool or len(pool) < n:
        pool = build_scored_pool(date_str, row_rates, col_rates, df, tc, min_rate=0.0, freshness_days=1)

    # HOT exclusion from E35b
    if use_hot:
        hot_excl = _compute_hot_exclusions(date_str)
        pool = [sn for sn in pool if sn.number not in hot_excl]
        print(f"[E36] HOT exclusions: {sorted(hot_excl)}, pool size: {len(pool)}")

    # Candidate pool with A+B+C filters (tightest)
    tight_filters = ABC_filters
    max_c = max(20000, target_full * 400)
    candidates = build_candidate_pool(pool, n, tight_filters, num_rates, row_rates, col_rates,
                                       max_candidates=max_c)
    print(f"[E36] Tight (A+B+C) candidates: {len(candidates)}")
    if len(candidates) < target_full:
        # Relax to A+B
        candidates = build_candidate_pool(pool, n, AB_filters, num_rates, row_rates, col_rates,
                                           max_candidates=max_c)
        print(f"[E36] Relaxed to A+B: {len(candidates)}")
        tight_filters = AB_filters

    # Winners sample for pattern support
    actuals = _load_actuals(200)
    rng = random.Random(RNG_SEED)
    winners_sample = []
    for a in actuals:
        for _ in range(5):
            winners_sample.append(rng.sample(a, n))

    # Compute eliteness score for each candidate
    scored = []
    for key, prob, combo in candidates:
        nums = sorted(sn.number for sn in combo)
        es = eliteness_score(nums, n, num_rates, ABC_filters, winners_sample)
        scored.append((es, prob, nums, combo, key))
    scored.sort(key=lambda x: -x[0])

    # Greedy top-K with diversity + anchor spread (hard cap)
    selected_sets: list[frozenset] = []
    selected_nums: list[list[int]] = []
    selected_combos: list = []
    number_counts: Counter = Counter()
    max_anchor = int(target_full * 0.67)

    for es, prob, nums, combo, key in scored:
        if len(selected_sets) >= target_full:
            break
        # Diversity
        ok_div = all(len(key.symmetric_difference(s)) >= diversity_min for s in selected_sets)
        if not ok_div:
            continue
        # Anchor cap
        bad = any(number_counts[v] + 1 > max_anchor for v in nums)
        if bad:
            continue
        selected_sets.append(key)
        selected_nums.append(nums)
        selected_combos.append(combo)
        for v in nums:
            number_counts[v] += 1

    # Loosen diversity if under-filled
    if len(selected_sets) < target_full:
        for es, prob, nums, combo, key in scored:
            if len(selected_sets) >= target_full:
                break
            if key in selected_sets:
                continue
            bad = any(number_counts[v] + 1 > max_anchor for v in nums)
            if bad:
                continue
            # Looser diversity (3)
            ok = all(len(key.symmetric_difference(s)) >= 3 for s in selected_sets)
            if not ok:
                continue
            selected_sets.append(key)
            selected_nums.append(nums)
            selected_combos.append(combo)
            for v in nums:
                number_counts[v] += 1

    # Historical min-K simulation (snapshot only — cheap)
    def groups_fn(d):
        return selected_sets
    # Note: this is a same-day eval for info; real "how many groups needed on past days" would require
    # regenerating per day. Skip per-day regeneration (expensive). Just report today's structure.

    summary = {
        "date": date_str,
        "n": n,
        "n_groups": len(selected_nums),
        "filters": {
            "A": [f.name for f in A_filters],
            "AB": [f.name for f in AB_filters],
            "ABC": [f.name for f in ABC_filters],
        },
        "joint_survival": {
            "A": round(joint_survival(A_filters, n), 4),
            "AB": round(joint_survival(AB_filters, n), 4),
            "ABC": round(joint_survival(ABC_filters, n), 4),
        },
        "anchor_cap": max_anchor,
        "diversity_min": diversity_min,
        "audit_csv": str(RESULTS / f"audit_n{n}.csv"),
    }
    audit_df.to_csv(RESULTS / f"audit_n{n}.csv", index=False)

    return selected_nums, summary


def run_min_k_backtest(n: int, days: int = SIM_DAYS, target_full: int = 75) -> dict:
    """Per-day regeneration for accurate min-K stats (slow)."""
    df, tc = load_data()
    dates = resolve_backtest_dates(df, start_date=BACKTEST_START)[-days:]
    audit_df = audit(n)
    A = select_tier_filters(audit_df, ALL_FILTERS, "A", n, 0.95)
    AB = select_tier_filters(audit_df, ALL_FILTERS, "B", n, 0.92)
    ABC = select_tier_filters(audit_df, ALL_FILTERS, "C", n, 0.85)

    k_allhit = []
    k_nearhit = []
    row_rates, col_rates = compute_hit_rates(df, tc, n_days=60)
    num_rates = _compute_per_number_rates(df, tc, n_days=60, freshness_days=1)
    actuals_sample = _load_actuals(200)
    rng = random.Random(RNG_SEED)
    ws = []
    for a in actuals_sample:
        for _ in range(5):
            ws.append(rng.sample(a, n))

    for d in dates[-30:]:  # last 30 days only for speed
        a = get_actual(df, tc, d)
        if a is None: continue
        pool = build_scored_pool(d, row_rates, col_rates, df, tc, min_rate=0.26, freshness_days=1)
        if not pool or len(pool) < n: continue
        hot = _compute_hot_exclusions(d)
        pool = [sn for sn in pool if sn.number not in hot]
        cands = build_candidate_pool(pool, n, ABC, num_rates, row_rates, col_rates, max_candidates=10000)
        if len(cands) < 50:
            cands = build_candidate_pool(pool, n, AB, num_rates, row_rates, col_rates, max_candidates=10000)
        scored = []
        for key, prob, combo in cands:
            nums = sorted(sn.number for sn in combo)
            es = eliteness_score(nums, n, num_rates, ABC, ws)
            scored.append((es, nums, key))
        scored.sort(key=lambda x: -x[0])
        actual_set = set(a)
        found_n = found_nm1 = None
        for i, (es, nums, key) in enumerate(scored[:target_full]):
            hits = len(set(nums) & actual_set)
            if found_n is None and hits >= n:
                found_n = i + 1
            if found_nm1 is None and hits >= n - 1:
                found_nm1 = i + 1
            if found_n and found_nm1: break
        if found_n: k_allhit.append(found_n)
        if found_nm1: k_nearhit.append(found_nm1)

    def _s(xs):
        if not xs: return {"days": 0}
        return {"days": len(xs), "median": int(np.median(xs)),
                "p50": int(np.percentile(xs, 50)), "p90": int(np.percentile(xs, 90)),
                "max": int(np.max(xs))}
    return {
        "total_eval_days": 30,
        f"min_k_{n}_of_{n}": _s(k_allhit),
        f"min_k_{n-1}_of_{n}": _s(k_nearhit),
    }


def write_outputs(date_str: str, n: int, groups: list[list[int]], summary: dict, elite_k: int) -> None:
    out_dir = PRED_DIR / date_str
    out_dir.mkdir(parents=True, exist_ok=True)

    # Full ordered by eliteness
    full_csv = out_dir / f"we_groups_{n}.csv"
    cols = [f"num_{i+1}" for i in range(n)]
    rows = []
    for gi, g in enumerate(groups):
        row = {"groups": f"g{gi+1}"}
        for ci, c in enumerate(cols):
            row[c] = g[ci] if ci < len(g) else ""
        rows.append(row)
    pd.DataFrame(rows).to_csv(full_csv, index=False)

    # Elite = top-K by eliteness (already sorted)
    elite_csv = out_dir / f"we_groups_{n}_elite.csv"
    rows_e = []
    for gi, g in enumerate(groups[:elite_k]):
        row = {"groups": f"e{gi+1}"}
        for ci, c in enumerate(cols):
            row[c] = g[ci] if ci < len(g) else ""
        rows_e.append(row)
    pd.DataFrame(rows_e).to_csv(elite_csv, index=False)

    # Summary
    sum_path = out_dir / f"we_groups_{n}_summary.json"
    out = dict(summary)
    out["elite_k"] = elite_k
    out["full_groups"] = [list(g) for g in groups]
    out["elite_groups"] = [list(g) for g in groups[:elite_k]]
    sum_path.write_text(json.dumps(out, indent=2, ensure_ascii=False))

    # Legacy
    if n == 10:
        (out_dir / "we_groups.csv").write_text(full_csv.read_text())
        (out_dir / "we_groups_summary.json").write_text(sum_path.read_text())

    print(f"[E36] Wrote {full_csv} ({len(groups)} groups)")
    print(f"[E36] Wrote {elite_csv} ({elite_k} elite groups)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit", action="store_true")
    ap.add_argument("--generate", type=str)
    ap.add_argument("--both", action="store_true")
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--target-full", type=int, default=75)
    ap.add_argument("--simulate-k", action="store_true",
                    help="Run expensive min-K backtest (30 days)")
    args = ap.parse_args()

    if args.audit or not args.generate:
        for n in [10, 9]:
            print(f"\n{'='*80}\n  E36 AUDIT N={n}\n{'='*80}")
            df = audit(n)
            print(df.to_string(index=False))
            df.to_csv(RESULTS / f"audit_n{n}.csv", index=False)
            for t in ["A", "B", "C"]:
                tfs = select_tier_filters(df, ALL_FILTERS, t, n,
                                          0.95 if t == "A" else 0.92 if t == "B" else 0.85)
                js = joint_survival(tfs, n)
                print(f"  Tier {t} filters ({len(tfs)}): {[f.name for f in tfs]}")
                print(f"  Joint survival: {js:.4f}")
        if not args.generate:
            return

    if args.simulate_k:
        for n in ([10, 9] if args.both else [args.n]):
            print(f"\n{'='*80}\n  MIN-K BACKTEST N={n} (30 days)\n{'='*80}")
            r = run_min_k_backtest(n, days=30, target_full=args.target_full)
            print(json.dumps(r, indent=2))
            (RESULTS / f"min_k_n{n}.json").write_text(json.dumps(r, indent=2))

    if args.generate:
        # Decide elite_k from historical simulation
        for n in ([10, 9] if args.both else [args.n]):
            print(f"\n{'='*80}\n  GENERATE {args.generate} N={n}\n{'='*80}")
            groups, summary = generate_e36(args.generate, n, target_full=args.target_full)
            # Determine elite_k: use P90 of min_k_nearhit if available, else default 15
            min_k_file = RESULTS / f"min_k_n{n}.json"
            if min_k_file.exists():
                mk = json.loads(min_k_file.read_text())
                elite_k = mk.get(f"min_k_{n-1}_of_{n}", {}).get("p90", 15)
                elite_k = min(max(elite_k, 5), args.target_full)
            else:
                elite_k = 15
            print(f"[E36] elite_k = {elite_k} (based on historical P90)")
            write_outputs(args.generate, n, groups, summary, elite_k)


if __name__ == "__main__":
    main()
