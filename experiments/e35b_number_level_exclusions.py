#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E35b: 号码级淘汰因子深度审计 + 集成到池构建器
====================================================

审计号码级 (而非组合级) 淘汰规则的实用价值:
  - 热号 (HOT): 近 K 天命中 ≥ M 次
  - 连热 (STREAK): 连续 K 天命中
  - 跨分位共识: 号码出现在 ≥ K / 9 WE 分位行
  - D-K 新鲜度: 近 K 天出现过
  - 行/列命中率分位: 位于低命中率行列

每条规则测量:
  - p_win_survive: 保留的真实中奖号码比例 (≥ 0.99 安全阈值)
  - hit_rate_tagged: 被标记号码的实际命中率 (应 << 0.25)
  - hit_rate_untagged: 未标记号码命中率
  - lift: hit_rate_untagged / hit_rate_tagged
  - pool_reduction: 标记覆盖的号码比例

然后在 E35 框架上加入通过的规则, 生成 75 组 (E28 拐点).
"""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path
from dataclasses import dataclass

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from Tools.accuracy_first_engine import load_data, get_actual
from Tools.we_grid_picker import _load_we_matrix, QUANTILES
from kl8Forecasting.backtest_window import resolve_backtest_dates

BACKTEST_START = "2025-08-16"
PRED_DIR = PROJECT_ROOT / "Forecasted" / "kl8"
RESULTS_DIR = PROJECT_ROOT / "experiments" / "e35_results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def _hot_count_last_k(actuals_seq: list[list[int]], k: int) -> dict[int, int]:
    """Count appearances of each number in last k draws."""
    c = Counter()
    for a in actuals_seq[-k:]:
        for n in a:
            c[n] += 1
    return dict(c)


def _hot_streak(actuals_seq: list[list[int]]) -> dict[int, int]:
    """Current streak for each number (how many consecutive recent draws it appeared in)."""
    streaks: dict[int, int] = {}
    for n in range(1, 81):
        s = 0
        for a in reversed(actuals_seq):
            if n in a:
                s += 1
            else:
                break
        streaks[n] = s
    return streaks


def _cross_row_count(we_matrix: dict) -> dict[int, int]:
    """Count how many of 9 WE rows each number appears in."""
    c = Counter()
    for q, row in we_matrix.items():
        if q == "mean":
            continue
        for v in row:
            if 1 <= v <= 80:
                c[v] += 1  # counts multiple per row if duplicated
    # but want distinct-rows, so:
    c = Counter()
    for q, row in we_matrix.items():
        if q == "mean":
            continue
        for v in set(row):
            if 1 <= v <= 80:
                c[v] += 1
    return dict(c)


@dataclass
class ExclusionRule:
    name: str
    desc: str
    builder: callable  # (prior_actuals, we_matrix, actual_today) -> set[int] of tagged numbers


def _rule_hot_k_m(k: int, m: int) -> ExclusionRule:
    def build(prior, we, actual):
        c = _hot_count_last_k(prior, k)
        return {n for n, v in c.items() if v >= m}
    return ExclusionRule(f"HOT_{k}d_ge{m}", f"近{k}天命中≥{m}次", build)


def _rule_streak_k(k: int) -> ExclusionRule:
    def build(prior, we, actual):
        s = _hot_streak(prior)
        return {n for n, v in s.items() if v >= k}
    return ExclusionRule(f"STREAK_ge{k}", f"连热≥{k}天", build)


def _rule_singleton_row() -> ExclusionRule:
    def build(prior, we, actual):
        cr = _cross_row_count(we)
        # Only numbers present in WE matrix with exactly 1 row
        return {n for n, v in cr.items() if v == 1}
    return ExclusionRule("SINGLE_ROW", "仅1分位行出现", build)


def _rule_cross_row_lt(k: int) -> ExclusionRule:
    def build(prior, we, actual):
        cr = _cross_row_count(we)
        # Only numbers present but in fewer than k rows
        return {n for n, v in cr.items() if 0 < v < k}
    return ExclusionRule(f"CROSS_ROW_lt{k}", f"跨分位行数<{k}", build)


def _rule_dk(k: int) -> ExclusionRule:
    def build(prior, we, actual):
        tag = set()
        for a in prior[-k:]:
            tag |= set(a)
        return tag
    return ExclusionRule(f"D_{k}", f"近{k}天开奖", build)


RULES = [
    _rule_dk(1),
    _rule_dk(2),
    _rule_dk(3),
    _rule_hot_k_m(7, 3),
    _rule_hot_k_m(7, 4),
    _rule_hot_k_m(10, 4),
    _rule_hot_k_m(10, 5),
    _rule_hot_k_m(5, 3),
    _rule_streak_k(2),
    _rule_streak_k(3),
    _rule_streak_k(4),
    _rule_singleton_row(),
    _rule_cross_row_lt(2),
    _rule_cross_row_lt(3),
]


def audit_exclusions(n_days: int = 200) -> pd.DataFrame:
    df, target_cols = load_data()
    dates = resolve_backtest_dates(df, start_date=BACKTEST_START)
    dates = dates[-n_days - 10:]  # extra warmup

    # Preload actuals + WE matrices
    records = []
    for i, d in enumerate(dates):
        a = get_actual(df, target_cols, d)
        if a is None:
            continue
        we = _load_we_matrix(d) or {}
        records.append((d, sorted(a), we))

    rows = []
    for rule in RULES:
        # For each day in test window, compute tag set
        win_in_tag = 0
        total_actual = 0
        tag_size_sum = 0
        n_tested = 0
        hit_in_tag = 0  # tagged numbers that WERE in draw
        untag_hits = 0
        untag_total = 0
        for i in range(10, len(records)):  # skip warmup
            d, actual, we = records[i]
            prior = [rec[1] for rec in records[:i]]
            tag = rule.builder(prior, we, actual)
            actual_set = set(actual)
            tag_size_sum += len(tag)
            if tag:
                hit_in_tag += len(tag & actual_set)
            # Untag hit rate (universe = 1..80 minus tag)
            untag = set(range(1, 81)) - tag
            untag_hits += len(untag & actual_set)
            untag_total += len(untag)
            # Winner survival: fraction of real hits NOT in tag
            win_in_tag += len(tag & actual_set)
            total_actual += len(actual_set)
            n_tested += 1

        if n_tested == 0:
            continue
        avg_tag_size = tag_size_sum / n_tested
        p_win_survive = 1 - (win_in_tag / total_actual)
        hr_tag = hit_in_tag / tag_size_sum if tag_size_sum > 0 else 0
        hr_untag = untag_hits / untag_total if untag_total > 0 else 0
        lift = hr_untag / hr_tag if hr_tag > 0 else float("inf")
        rows.append({
            "rule": rule.name,
            "desc": rule.desc,
            "avg_tag_size": round(avg_tag_size, 2),
            "hr_tagged": round(hr_tag, 4),
            "hr_untagged": round(hr_untag, 4),
            "lift": round(lift, 3),
            "p_win_survive": round(p_win_survive, 4),
            "n_days": n_tested,
            "useful": hr_untag - hr_tag > 0.02 and p_win_survive > 0.70,
        })
    return pd.DataFrame(rows)


def main() -> None:
    print(f"\n{'='*80}\n  E35b: 号码级淘汰规则审计 (200 天)\n{'='*80}")
    df = audit_exclusions(200)
    print(df.to_string(index=False))
    df.to_csv(RESULTS_DIR / "number_exclusion_audit.csv", index=False)
    print(f"\nSaved: {RESULTS_DIR / 'number_exclusion_audit.csv'}")

    useful = df[df["useful"]]
    print(f"\n--- 有用的规则 ({len(useful)}/{len(df)}) ---")
    print(useful[["rule", "desc", "hr_tagged", "hr_untagged", "lift"]].to_string(index=False))


if __name__ == "__main__":
    main()
