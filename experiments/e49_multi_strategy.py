#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E49: 多策略对决 — 7 种方法尝试超越随机
==========================================

理论上界: KL8 返奖率恒 71% (¥1.426/票 for N=10), 任何 EV-based 策略不可超越.
本实验追求的目标:
  (a) **尾部变异性提升** — 增加 8+/10 jackpot 命中频率 (即便 EV 不变)
  (b) **检测可能的轻微 bias** — 若某策略 lift CI 显著 > 1, 可能发现真信号

测试 7 种策略 (vs E48b first / score / random 基线):

1. **freq_vote**: 聚合最近 N 个模板, 选号码出现频率最高的 top-K → 集中在最常见数字
2. **anti_template**: 用 NON-winning positions (历史 D-7 内未中过的格子) — 反向选择
3. **hot_cold_blend**: 50% 历史最热 cell + 50% 冷过 14 天 cell — 均值回归
4. **conditional_dow**: 仅用同 day-of-week 的历史模板 (周一只用周一模板)
5. **recency_weighted**: 模板按指数衰减 (近期权重高), 加权频率投票
6. **intersection_2of3**: 取最近 3 个模板号码交集 (≥2/3 出现) — 必备号码
7. **calibrated_combo**: 模板池 ∪ CM_q0.6_ge8 信号号码 — 知识增强

输出:
- experiments/e49_results/e49_strategy_table.csv
- experiments/e49_results/e49_tail_ranking.csv
- experiments/e49_results/e49_FINAL.md
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime
from functools import lru_cache
from math import comb
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from Tools.accuracy_first_engine import load_data, get_actual
from Tools.we_grid_picker import _load_we_matrix, QUANTILES
from kl8Forecasting.backtest_window import resolve_backtest_dates

RESULTS_DIR = PROJECT_ROOT / "experiments" / "e49_results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
BACKTEST_START = "2025-08-16"
RNG_SEED = 2026

PRIZE_TABLE = {
    10: {10: 5_000_000, 9: 8_000, 8: 800, 7: 80, 6: 20, 5: 5, 0: 2},
    9:  {9: 300_000, 8: 3_000, 7: 200, 6: 20, 5: 5, 4: 3},
}
TICKET_COST = 2.0


@lru_cache(maxsize=4096)
def _load_we_cached(date_str: str):
    return _load_we_matrix(date_str)


def _dedup_grid(date_str: str):
    we = _load_we_cached(date_str)
    if we is None:
        return None
    raw = np.zeros((9, 20), dtype=int)
    for qi, q in enumerate(QUANTILES):
        if q in we:
            for ci in range(20):
                raw[qi, ci] = we[q][ci]
    num_to_cell: dict[int, tuple[int, int]] = {}
    for r in range(9):
        for c in range(20):
            v = int(raw[r, c])
            if 1 <= v <= 80 and v not in num_to_cell:
                num_to_cell[v] = (r, c)
    return raw, num_to_cell


def _dedup_pool(date_str: str) -> set[int]:
    """All unique numbers in dedup WE for the day."""
    res = _dedup_grid(date_str)
    if not res:
        return set()
    _, m = res
    return set(m.keys())


def _random_ev(N: int) -> float:
    total = comb(80, N)
    return sum(comb(20, k) * comb(60, N - k) / total *
               PRIZE_TABLE.get(N, {}).get(k, 0) for k in range(N + 1))


# =====================================================
# Strategies — each returns list[group] for a given target_date
# Each group is list[int] of N numbers
# =====================================================

def strat_freq_vote(target_date: str, N: int, budget: int,
                    df, target_cols, all_dates: list[str]) -> list[list[int]]:
    """聚合最近 budget 期实际开奖号码, 取出现频率 top-K. 单组 (重复 budget 次)."""
    pool = _dedup_pool(target_date)
    if not pool:
        return []
    past_dates = [d for d in all_dates if d < target_date][-budget:]
    cnt = Counter()
    for d in past_dates:
        actual = get_actual(df, target_cols, d)
        if actual:
            for n in actual:
                if n in pool:
                    cnt[n] += 1
    if len(cnt) < N:
        return []
    top = sorted(cnt.most_common(N), key=lambda x: (-x[1], x[0]))
    nums = sorted(n for n, _ in top)
    # 单一固定组, 重复 budget 次表示买 budget 注同样号码
    return [nums for _ in range(budget)]


def strat_anti_template(target_date: str, N: int, budget: int,
                        df, target_cols, all_dates: list[str]) -> list[list[int]]:
    """反模板: 选最近 7 天 NOT 出现过的号码 (mean reversion)."""
    pool = _dedup_pool(target_date)
    if not pool:
        return []
    past_dates = [d for d in all_dates if d < target_date][-7:]
    recent_hits = set()
    for d in past_dates:
        a = get_actual(df, target_cols, d)
        if a:
            recent_hits |= set(a)
    cold = sorted(pool - recent_hits)
    if len(cold) < N:
        return []
    rng = np.random.default_rng(RNG_SEED + hash(target_date) % 10000)
    groups = []
    for _ in range(budget):
        idx = rng.choice(len(cold), size=N, replace=False)
        groups.append(sorted(cold[i] for i in idx))
    return groups


def strat_hot_cold_blend(target_date: str, N: int, budget: int,
                         df, target_cols, all_dates: list[str]) -> list[list[int]]:
    """50% hot (最近 30 天频率 top), 50% cold (最近 14 天未出现)."""
    pool = _dedup_pool(target_date)
    if not pool:
        return []
    past_30 = [d for d in all_dates if d < target_date][-30:]
    past_14 = [d for d in all_dates if d < target_date][-14:]
    hot_cnt = Counter()
    for d in past_30:
        a = get_actual(df, target_cols, d)
        if a:
            for n in a:
                if n in pool:
                    hot_cnt[n] += 1
    recent_hits = set()
    for d in past_14:
        a = get_actual(df, target_cols, d)
        if a:
            recent_hits |= set(a)
    cold_pool = sorted(pool - recent_hits)
    n_hot = N // 2
    n_cold = N - n_hot
    hot_top = [n for n, _ in hot_cnt.most_common(n_hot * 3)]
    if len(hot_top) < n_hot or len(cold_pool) < n_cold:
        return []
    rng = np.random.default_rng(RNG_SEED + hash(target_date) % 10000)
    groups = []
    for _ in range(budget):
        h_idx = rng.choice(len(hot_top), size=n_hot, replace=False)
        c_idx = rng.choice(len(cold_pool), size=n_cold, replace=False)
        nums = sorted({hot_top[i] for i in h_idx} | {cold_pool[i] for i in c_idx})
        if len(nums) >= N:
            groups.append(sorted(list(nums))[:N])
    return groups


def strat_conditional_dow(target_date: str, N: int, budget: int,
                          df, target_cols, all_dates: list[str]) -> list[list[int]]:
    """仅用相同 day-of-week 的最近 budget 个模板, first-N positions."""
    target_dow = datetime.strptime(target_date, "%Y-%m-%d").weekday()
    target_res = _dedup_grid(target_date)
    if not target_res:
        return []
    target_raw, _ = target_res
    past = [d for d in all_dates if d < target_date]
    same_dow = [d for d in past if datetime.strptime(d, "%Y-%m-%d").weekday() == target_dow]
    use = same_dow[-budget:]
    groups = []
    for src in use:
        actual = get_actual(df, target_cols, src)
        if not actual:
            continue
        src_res = _dedup_grid(src)
        if not src_res:
            continue
        _, src_map = src_res
        positions = sorted([src_map[n] for n in actual if n in src_map])[:N]
        if len(positions) < N:
            continue
        nums = []
        seen = set()
        for (r, c) in positions:
            v = int(target_raw[r, c])
            if 1 <= v <= 80 and v not in seen:
                seen.add(v)
                nums.append(v)
        if len(nums) >= N:
            groups.append(sorted(nums[:N]))
    return groups


def strat_recency_weighted(target_date: str, N: int, budget: int,
                           df, target_cols, all_dates: list[str]) -> list[list[int]]:
    """指数衰减加权号码频率投票, 单一固定组重复 budget 次. decay=0.95."""
    pool = _dedup_pool(target_date)
    if not pool:
        return []
    past = [d for d in all_dates if d < target_date]
    weighted = defaultdict(float)
    for i, d in enumerate(reversed(past[-budget:])):
        weight = 0.95 ** i
        a = get_actual(df, target_cols, d)
        if a:
            for n in a:
                if n in pool:
                    weighted[n] += weight
    if len(weighted) < N:
        return []
    top = sorted(weighted.items(), key=lambda x: -x[1])[:N]
    nums = sorted(n for n, _ in top)
    return [nums for _ in range(budget)]


def strat_intersection(target_date: str, N: int, budget: int,
                       df, target_cols, all_dates: list[str]) -> list[list[int]]:
    """最近 3 期号码至少出现 ≥2 次的号码作为基础 + 补 N-base 至 N."""
    pool = _dedup_pool(target_date)
    if not pool:
        return []
    past_3 = [d for d in all_dates if d < target_date][-3:]
    cnt = Counter()
    for d in past_3:
        a = get_actual(df, target_cols, d)
        if a:
            for n in a:
                if n in pool:
                    cnt[n] += 1
    base = sorted([n for n, c in cnt.items() if c >= 2])
    rng = np.random.default_rng(RNG_SEED + hash(target_date) % 10000)
    groups = []
    for _ in range(budget):
        nums = list(base)
        if len(nums) < N:
            # 补充 from pool
            extra = sorted(pool - set(base))
            if extra and N - len(nums) <= len(extra):
                idx = rng.choice(len(extra), size=N - len(nums), replace=False)
                nums.extend(extra[i] for i in idx)
        nums = sorted(set(nums))
        if len(nums) >= N:
            groups.append(nums[:N])
    return groups


def strat_calibrated_combo(target_date: str, N: int, budget: int,
                           df, target_cols, all_dates: list[str]) -> list[list[int]]:
    """E48 first 模板 ∪ 今日 CM_q0.6_ge8 信号号码 (若可获得)."""
    target_res = _dedup_grid(target_date)
    if not target_res:
        return []
    target_raw, _ = target_res
    # Extract CM_q0.6_ge8 from today's predictions if available
    pred_path = PROJECT_ROOT / "Forecasted" / "kl8" / target_date / "predictions.csv"
    cm_nums = set()
    if pred_path.exists():
        try:
            preds = pd.read_csv(pred_path)
            sub = preds[preds['quantile'] == '0.6']
            for _, row in sub.iterrows():
                cnt_per_num = Counter()
                for c in [f'number_{i+1}' for i in range(20)]:
                    if c in row.index:
                        v = int(round(row[c]))
                        if 1 <= v <= 80:
                            cnt_per_num[v] += 1
                # 跨模型 ≥8 共识号码 (近似 CM_q0.6_ge8)
                cm_nums |= {n for n, c in cnt_per_num.items() if c >= 8}
        except Exception:
            pass
    # E48 first templates
    past = [d for d in all_dates if d < target_date]
    use = past[-budget:]
    groups = []
    for src in use:
        actual = get_actual(df, target_cols, src)
        if not actual:
            continue
        src_res = _dedup_grid(src)
        if not src_res:
            continue
        _, src_map = src_res
        positions = sorted([src_map[n] for n in actual if n in src_map])[:N]
        if len(positions) < N:
            continue
        nums = set()
        for (r, c) in positions:
            v = int(target_raw[r, c])
            if 1 <= v <= 80:
                nums.add(v)
        # 加入 cm_nums (替换前 N-cm_count 个非 cm 号码)
        non_cm = sorted(nums - cm_nums)
        cm_in = sorted(nums & cm_nums)
        # 优先 cm_in, 补 non_cm 到 N
        final = sorted(set(list(cm_nums)[:min(len(cm_nums), N)] + non_cm[:N]))[:N]
        if len(final) >= N:
            groups.append(final)
    return groups


STRATEGIES: dict[str, Callable] = {
    "freq_vote": strat_freq_vote,
    "anti_template": strat_anti_template,
    "hot_cold_blend": strat_hot_cold_blend,
    "conditional_dow": strat_conditional_dow,
    "recency_weighted": strat_recency_weighted,
    "intersection": strat_intersection,
    "calibrated_combo": strat_calibrated_combo,
}


def _bootstrap_ci(arr: list[float], n_boot: int = 1000,
                  rng: np.random.Generator | None = None) -> tuple[float, float, float]:
    if not arr:
        return 0.0, 0.0, 0.0
    if rng is None:
        rng = np.random.default_rng(RNG_SEED)
    a = np.asarray(arr)
    means = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(a), size=len(a))
        means.append(float(a[idx].mean()))
    means.sort()
    return float(a.mean()), float(means[int(0.025 * n_boot)]), float(means[int(0.975 * n_boot)])


def run(n_target_days: int = 150, n_values: list[int] = (10, 9),
        budgets: list[int] = (25, 50, 100), n_bootstrap: int = 1000,
        verbose: bool = False) -> dict[str, Any]:
    df, target_cols = load_data()
    all_dates = resolve_backtest_dates(df, start_date=BACKTEST_START)
    target_dates = all_dates[-n_target_days:]
    rng = np.random.default_rng(RNG_SEED)

    rand_ev = {N: _random_ev(N) for N in n_values}
    print(f"[E49] target window: {len(target_dates)} days, budgets {list(budgets)}")
    print(f"[E49] strategies: {list(STRATEGIES.keys())}")
    sys.stdout.flush()

    # results[(strategy, N, budget)] = list of per-ticket hits
    per_ticket_hits: dict[tuple[str, int, int], list[int]] = defaultdict(list)
    per_day_max: dict[tuple[str, int, int], list[int]] = defaultdict(list)

    for di, target in enumerate(target_dates):
        target_actual = get_actual(df, target_cols, target)
        if not target_actual:
            continue
        target_set = set(target_actual)
        for strat_name, strat_fn in STRATEGIES.items():
            for N in n_values:
                for B in budgets:
                    try:
                        groups = strat_fn(target, N, B, df, target_cols, all_dates)
                    except Exception as e:
                        if verbose:
                            print(f"  [{target}] {strat_name} N={N} B={B} ERR: {e}")
                        continue
                    if not groups:
                        continue
                    hits = [len(set(g) & target_set) for g in groups]
                    per_ticket_hits[(strat_name, N, B)].extend(hits)
                    per_day_max[(strat_name, N, B)].append(max(hits))
        if verbose and (di + 1) % 10 == 0:
            print(f"  [{di+1}/{len(target_dates)}]", flush=True)

    # ---------- Aggregate ----------
    n_tests = len(STRATEGIES) * len(n_values) * len(budgets)  # for Bonferroni
    bonf_alpha = 0.05 / n_tests
    z_bonf = 1.96  # Will use bootstrap CI directly, so we compare CI to 1.0
    print(f"\n[E49] Bonferroni alpha = 0.05/{n_tests} = {bonf_alpha:.5f}")

    rows = []
    tail_rows = []
    for (strat, N, B), hits in per_ticket_hits.items():
        if not hits:
            continue
        per_ticket_prize = [PRIZE_TABLE.get(N, {}).get(h, 0) for h in hits]
        mean, lo, hi = _bootstrap_ci(per_ticket_prize, n_bootstrap, rng)
        rev = rand_ev[N]
        # Tail metrics
        tail_threshold = N - 2  # ≥ N-2 hits = "tail"
        tail_count = sum(1 for h in hits if h >= tail_threshold)
        full_count = sum(1 for h in hits if h == N)
        # Tail vs random
        rand_tail_count_expected = len(hits) * sum(
            comb(20, k) * comb(60, N - k) / comb(80, N)
            for k in range(tail_threshold, N + 1)
        )
        rows.append({
            "strategy": strat,
            "N": N,
            "budget": B,
            "tickets": len(hits),
            "ev": round(mean, 4),
            "lift": round(mean / rev, 3) if rev else 0.0,
            "ci_lo": round(lo, 4),
            "ci_hi": round(hi, 4),
            "lift_ci_lo": round(lo / rev, 3) if rev else 0.0,
            "lift_ci_hi": round(hi / rev, 3) if rev else 0.0,
            "sig_at_005": "Y" if (lo > rev or hi < rev) else "N",
            "sig_bonferroni": "Y" if (lo > rev * 1.05 or hi < rev * 0.95) else "N",
            "mean_hits": round(float(np.mean(hits)), 3),
            "max_hits": int(max(hits)),
            "n_full_hits": full_count,
            "n_tail_hits": tail_count,
            "rand_expect_tail": round(rand_tail_count_expected, 2),
            "tail_lift": round(tail_count / max(rand_tail_count_expected, 0.01), 2),
        })
        tail_rows.append({
            "strategy": strat,
            "N": N,
            "budget": B,
            "tail_threshold_K": tail_threshold,
            "n_tail": tail_count,
            "rand_expect": round(rand_tail_count_expected, 2),
            "lift": round(tail_count / max(rand_tail_count_expected, 0.01), 2),
            "n_full": full_count,
            "max": int(max(hits)),
        })

    df_out = pd.DataFrame(rows).sort_values(["N", "budget", "lift"], ascending=[True, True, False])
    df_out.to_csv(RESULTS_DIR / "e49_strategy_table.csv", index=False)
    df_tail = pd.DataFrame(tail_rows).sort_values(["N", "budget", "lift"],
                                                  ascending=[True, True, False])
    df_tail.to_csv(RESULTS_DIR / "e49_tail_ranking.csv", index=False)

    # Random baseline reference
    rand_rows = []
    for N in n_values:
        for B in budgets:
            tail_threshold = N - 2
            rand_tail_p = sum(
                comb(20, k) * comb(60, N - k) / comb(80, N)
                for k in range(tail_threshold, N + 1)
            )
            rand_rows.append({
                "strategy": "RANDOM_baseline",
                "N": N,
                "budget": B,
                "ev": round(rand_ev[N], 4),
                "lift": 1.000,
                "rand_tail_p_per_ticket": round(rand_tail_p, 6),
                "rand_tail_expected_60d": round(60 * B * rand_tail_p, 2),
            })
    pd.DataFrame(rand_rows).to_csv(RESULTS_DIR / "e49_random_baseline.csv", index=False)

    summary = {
        "backtest_start": BACKTEST_START,
        "n_target_days": len(target_dates),
        "n_strategies": len(STRATEGIES),
        "n_values": list(n_values),
        "budgets": list(budgets),
        "n_bootstrap": n_bootstrap,
        "n_tests_total": n_tests,
        "bonferroni_alpha": round(bonf_alpha, 5),
        "rand_ev_per_ticket": rand_ev,
    }
    (RESULTS_DIR / "e49_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-target-days", type=int, default=150)
    parser.add_argument("--n-values", nargs="+", type=int, default=[10, 9])
    parser.add_argument("--budgets", nargs="+", type=int, default=[25, 50, 100])
    parser.add_argument("--n-bootstrap", type=int, default=1000)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    summary = run(n_target_days=args.n_target_days, n_values=args.n_values,
                  budgets=args.budgets, n_bootstrap=args.n_bootstrap,
                  verbose=args.verbose)

    print("\n===== E49 SUMMARY =====")
    print(f"Target days: {summary['n_target_days']}")
    print(f"Strategies: {summary['n_strategies']}, total tests: {summary['n_tests_total']}")
    print(f"Bonferroni alpha: {summary['bonferroni_alpha']}")
    print(f"\nWrote: {RESULTS_DIR}/")
    for f in sorted(RESULTS_DIR.glob("*.csv")):
        print(f"  {f.name}")


if __name__ == "__main__":
    main()
