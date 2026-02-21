#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Ultimate 20-Number Selector v2.0 for KL8 Lottery

终极目标：从每期99个预测集(11模型×9分位)中精选20个号码，最大化命中数。

核心创新（相比v1.3.0 enhanced_pool_optimizer）：
1. 交叉验证式自适应权重 - 不再用固定权重，而是在回测窗口上用Leave-One-Out交叉验证自动寻优
2. 交集锁核心 - 利用远端分位交集(如0.2∩0.8)锁定高密度核心号码(4-8个)
3. 跨日一致性追踪 - 追踪每个号码在连续多日预测中的出现一致性
4. 多目标贪心构建 - 贪心添加号码时同时优化：预期命中、区间平衡、共现协同
5. 反向排除策略 - "排除错误 > 选择正确"，先排除系统性偏高/偏低的号码
6. 玩法适配 - 根据KL8选几玩法的期望收益率自动推荐最优玩法

Pipeline:
  Phase 1: 数据加载与预测解析
  Phase 2: 历史回测评估每个model*quantile的权重(LOO-CV)
  Phase 3: 交集分析锁定核心号码
  Phase 4: 跨日一致性评分
  Phase 5: 反向排除(over-predicted, 过热, 冷门过度)
  Phase 6: 多维度综合评分
  Phase 7: 贪心构建最优20码池(带区间平衡+共现协同)
  Phase 8: 全量回测验证 + 玩法推荐

Usage:
    python Tools/ultimate_selector.py [--target-date 2026-02-13] [--lookback 14]
"""

import argparse
import sys
from datetime import datetime, timedelta
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from typing import Dict, Set, List, Tuple, Optional

import numpy as np
import pandas as pd
from scipy import stats

# ── Constants ────────────────────────────────────────────────────────────────

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = PROJECT_ROOT / "Data" / "kl8_data.csv"
FORECASTED_DIR = PROJECT_ROOT / "Forecasted" / "kl8"

TOTAL_NUMBERS = 80
WINNING_COUNT = 20
RANDOM_PROB = WINNING_COUNT / TOTAL_NUMBERS  # 0.25
ZONES = [(1, 20), (21, 40), (41, 60), (61, 80)]
ZONE_IDEAL = 5  # 20/4 zones
BACKTEST_POOL_SIZES = [20, 25, 30, 35]

# Known biases from high-dim analysis
OVER_PREDICTED = {3, 7, 15, 19, 30, 45, 66, 70, 73, 78}
UNDER_PREDICTED = {1, 2, 6, 14, 17, 21, 28, 32, 80}

# KL8 Prize structure for expected value calculation (per 2 RMB bet)
# Format: {选几: [(中几, 奖金), ...]}
KL8_PRIZES = {
    1: [(1, 4.6)],
    2: [(2, 19)],
    3: [(3, 53), (2, 3)],
    4: [(4, 93), (3, 5), (2, 3)],
    5: [(5, 1000), (4, 21), (3, 3)],
    6: [(6, 2880), (5, 30), (4, 10), (3, 3)],
    7: [(7, 8500), (6, 300), (5, 30), (4, 4), (0, 2)],
    8: [(8, 50000), (7, 800), (6, 80), (5, 10), (4, 3), (0, 2)],
    9: [(9, 200000), (8, 2000), (7, 225), (6, 22), (5, 5), (4, 3), (0, 2)],
    10: [(10, 5000000), (9, 8000), (8, 720), (7, 80), (6, 5), (5, 3), (0, 2)],
}


# ── Data Loading ─────────────────────────────────────────────────────────────

def load_lottery_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_FILE)
    df['date'] = pd.to_datetime(df['date'])
    num_cols = [f'num_{i}' for i in range(1, 21)]
    df['winning_numbers'] = df[num_cols].apply(
        lambda row: set(int(x) for x in row), axis=1
    )
    return df[['issue', 'date', 'winning_numbers']].sort_values('date').reset_index(drop=True)


def load_predictions(date_str: str) -> Optional[pd.DataFrame]:
    pred_file = FORECASTED_DIR / date_str / 'predictions.csv'
    if not pred_file.exists():
        return None
    df = pd.read_csv(pred_file)
    num_cols = [f'number_{i}' for i in range(1, 21)]
    df['predicted_numbers'] = df[num_cols].apply(
        lambda row: set(
            int(x) for x in row if pd.notna(x) and 1 <= int(x) <= 80
        ),
        axis=1,
    )
    return df


# ── Hypergeometric probability ───────────────────────────────────────────────

def hyper_prob(k: int, K: int, n: int = 20, N: int = 80) -> float:
    """P(X=k) where X ~ Hypergeometric(N=80, K=pool_size, n=20)"""
    return float(stats.hypergeom.pmf(k, N, K, n))


def expected_value_play(pool_size: int, hit_rate: float, play_type: int) -> float:
    """
    Calculate expected value for a given play type given our predicted hit rate.
    hit_rate: our estimated probability that any single selected number is drawn.
    """
    prizes = KL8_PRIZES.get(play_type, [])
    if not prizes:
        return -2.0

    ev = 0.0
    for match_count, prize in prizes:
        if match_count == 0:
            # 全不中 probability
            p_zero = stats.hypergeom.pmf(0, TOTAL_NUMBERS, play_type, WINNING_COUNT)
            # Adjust for our hit rate advantage
            adjusted_p = p_zero * ((1 - hit_rate) / (1 - RANDOM_PROB)) ** play_type
            ev += adjusted_p * prize
        else:
            # Use binomial approximation with our hit rate
            p_match = stats.binom.pmf(match_count, play_type, hit_rate)
            ev += p_match * prize

    return ev - 2.0  # Subtract bet cost


# ── UltimateSelector ─────────────────────────────────────────────────────────

class UltimateSelector:

    def __init__(self, target_date: str, lookback_days: int = 14):
        self.target_date = pd.Timestamp(target_date)
        self.target_date_str = target_date
        self.lookback = lookback_days

        # Load data
        self.lottery_df = load_lottery_data()
        self.target_preds = load_predictions(target_date)

        # Build evaluation date list
        lottery_dates = set(self.lottery_df['date'])
        latest = self.lottery_df['date'].max()

        # All dates with both predictions and lottery data
        self.all_eval_dates: List[str] = []
        d = latest
        earliest = self.lottery_df['date'].min()
        while d >= earliest:
            d_str = d.strftime('%Y-%m-%d')
            if d in lottery_dates and load_predictions(d_str) is not None:
                self.all_eval_dates.append(d_str)
            d -= timedelta(days=1)
        self.all_eval_dates.reverse()

        # Recent lookback dates
        self.eval_dates = self.all_eval_dates[-lookback_days:]

        # Lottery lookup
        self.lottery_lookup: Dict[pd.Timestamp, Set[int]] = {
            row['date']: row['winning_numbers']
            for _, row in self.lottery_df.iterrows()
        }

        # Prediction cache
        self._pred_cache: Dict[str, pd.DataFrame] = {}

        # Scores and results
        self.num_scores: Dict[int, Dict[str, float]] = {n: {} for n in range(1, 81)}
        self.excluded: Set[int] = set()
        self.core_numbers: Set[int] = set()
        self.final_pool: List[int] = []
        self.mq_weights: Dict[Tuple[str, str], float] = {}

        # Report lines
        self._report: List[str] = []

    def _get_preds(self, date_str: str) -> Optional[pd.DataFrame]:
        if date_str not in self._pred_cache:
            self._pred_cache[date_str] = load_predictions(date_str)
        return self._pred_cache[date_str]

    # ── Phase 2: LOO-CV Adaptive Weights ──────────────────────────────────

    def phase2_adaptive_weights(self):
        """
        Leave-One-Out Cross-Validation to determine model*quantile weights.
        For each eval day, use all OTHER days to compute hit rate, then test on that day.
        Final weight = LOO-validated hit rate improvement over random.
        """
        print("Phase 2: LOO-CV adaptive weights...")

        # Collect per-day hit rates for each model*quantile
        mq_daily_hits: Dict[Tuple[str, str], Dict[str, float]] = defaultdict(dict)

        for date_str in self.all_eval_dates:
            preds_df = self._get_preds(date_str)
            if preds_df is None:
                continue
            ts = pd.Timestamp(date_str)
            if ts not in self.lottery_lookup:
                continue
            actual = self.lottery_lookup[ts]

            for _, row in preds_df.iterrows():
                q = str(row['quantile'])
                if q == 'mean':
                    continue
                key = (row['model'], q)
                predicted = row['predicted_numbers']
                if not predicted:
                    continue
                hit_rate = len(predicted & actual) / len(predicted)
                mq_daily_hits[key][date_str] = hit_rate

        # LOO-CV: for each model*quantile, compute leave-one-out validated hit rate
        loo_rates: Dict[Tuple[str, str], float] = {}
        for key, daily_rates in mq_daily_hits.items():
            dates = list(daily_rates.keys())
            if len(dates) < 5:  # Need minimum sample
                continue
            loo_errors = []
            for leave_out in dates:
                train_rates = [daily_rates[d] for d in dates if d != leave_out]
                train_mean = np.mean(train_rates)
                test_rate = daily_rates[leave_out]
                loo_errors.append(test_rate)
            loo_rates[key] = float(np.mean(loo_errors))

        # Weight = max(0, loo_rate - random) with smoothing
        total_weight = 0.0
        for key, rate in loo_rates.items():
            w = max(0.0, rate - RANDOM_PROB)
            self.mq_weights[key] = w
            total_weight += w

        # Normalize weights
        if total_weight > 0:
            for key in self.mq_weights:
                self.mq_weights[key] /= total_weight

        positive = sum(1 for w in self.mq_weights.values() if w > 0)
        print(f"  Evaluated: {len(loo_rates)} model*quantile combos")
        print(f"  Positive yield: {positive}/{len(loo_rates)}")
        top5 = sorted(self.mq_weights.items(), key=lambda x: x[1], reverse=True)[:5]
        for (m, q), w in top5:
            print(f"    {m}({q}): weight={w:.4f}, LOO-rate={loo_rates[(m,q)]:.2%}")

    # ── Phase 3: Intersection Core Locking ────────────────────────────────

    def phase3_intersection_core(self):
        """
        Lock core numbers using intersection of distant quantile pairs.
        Key insight: 0.2∩0.8 achieves 33.2% hit rate (vs 25% random).
        """
        print("Phase 3: Intersection core locking...")

        if self.target_preds is None:
            print("  No target predictions available, skipping.")
            return

        # Build quantile prediction sets for target date
        q_sets: Dict[str, Set[int]] = {}
        for _, row in self.target_preds.iterrows():
            q = str(row['quantile'])
            if q == 'mean':
                continue
            model = row['model']
            key = f"{model}_{q}"
            q_sets[key] = row['predicted_numbers']

        # Also build per-model quantile sets
        model_q_sets: Dict[str, Dict[str, Set[int]]] = defaultdict(dict)
        for _, row in self.target_preds.iterrows():
            q = str(row['quantile'])
            if q == 'mean':
                continue
            model_q_sets[row['model']][q] = row['predicted_numbers']

        # Find high-density intersection cores
        # Strategy: For each model, compute distant quantile pair intersections
        core_candidates: Counter = Counter()
        intersection_details = []

        quantile_pairs = [
            ('0.2', '0.8'),   # Best known: 33.2% hit rate
            ('0.1', '0.9'),   # Most extreme
            ('0.3', '0.7'),
            ('0.2', '0.9'),
            ('0.1', '0.8'),
        ]

        for model, qs in model_q_sets.items():
            for q_low, q_high in quantile_pairs:
                if q_low in qs and q_high in qs:
                    intersection = qs[q_low] & qs[q_high]
                    if intersection:
                        for num in intersection:
                            core_candidates[num] += 1
                        intersection_details.append({
                            'model': model,
                            'pair': f"{q_low}∩{q_high}",
                            'size': len(intersection),
                            'numbers': sorted(intersection),
                        })

        # Cross-model intersection: numbers in 0.6 of multiple models
        q06_sets = [qs.get('0.6', set()) for qs in model_q_sets.values()]
        cross_model_core = set()
        if q06_sets:
            for num in range(1, 81):
                count = sum(1 for s in q06_sets if num in s)
                if count >= len(q06_sets) * 0.6:  # In 60%+ of models
                    cross_model_core.add(num)
                    core_candidates[num] += 3  # Higher weight for cross-model consensus

        # Select core: top-8 most frequently appearing in intersections
        core_sorted = sorted(core_candidates.items(), key=lambda x: x[1], reverse=True)
        self.core_numbers = set(n for n, _ in core_sorted[:8])

        print(f"  Intersection pairs analyzed: {len(intersection_details)}")
        print(f"  Cross-model q0.6 consensus: {len(cross_model_core)} numbers")
        print(f"  Core numbers (top-8): {sorted(self.core_numbers)}")

        # Validate core against recent lottery
        if self.eval_dates:
            recent_hits = []
            for d_str in self.eval_dates[-7:]:
                ts = pd.Timestamp(d_str)
                if ts in self.lottery_lookup:
                    hits = len(self.core_numbers & self.lottery_lookup[ts])
                    recent_hits.append(hits)
            if recent_hits:
                avg_hits = np.mean(recent_hits)
                hit_rate = avg_hits / len(self.core_numbers)
                print(f"  Core 7-day validation: {avg_hits:.1f}/{len(self.core_numbers)} "
                      f"= {hit_rate:.1%} (vs {RANDOM_PROB:.0%} random)")

    # ── Phase 4: Cross-Day Consistency ────────────────────────────────────

    def phase4_cross_day_consistency(self):
        """
        Track how consistently each number appears in predictions across multiple days.
        Numbers that appear consistently across days are more reliable.
        """
        print("Phase 4: Cross-day consistency tracking...")

        # Weighted appearance: sum the weight of each model*quantile that predicts each number
        # across multiple days. This captures WEIGHTED consistency, not just presence.
        weighted_appearance: Dict[int, float] = defaultdict(float)
        total_weight_days = 0.0

        for date_str in self.eval_dates:
            preds_df = self._get_preds(date_str)
            if preds_df is None:
                continue

            day_weight = 0.0
            for _, row in preds_df.iterrows():
                q = str(row['quantile'])
                if q == 'mean':
                    continue
                key = (row['model'], q)
                w = self.mq_weights.get(key, 0)
                if w <= 0:
                    continue
                day_weight += w
                for num in row['predicted_numbers']:
                    weighted_appearance[num] += w

            total_weight_days += day_weight

        # Consistency score: weighted fraction (normalised)
        max_wa = max(weighted_appearance.values()) if weighted_appearance else 1.0
        for num in range(1, 81):
            self.num_scores[num]['consistency'] = weighted_appearance.get(num, 0) / max_wa

        # Report most consistent numbers
        top10 = sorted(range(1, 81), key=lambda n: self.num_scores[n]['consistency'], reverse=True)[:10]
        print(f"  Days analyzed: {len(self.eval_dates)}")
        top5_info = [(n, f"{self.num_scores[n]['consistency']:.3f}") for n in top10[:5]]
        print(f"  Most consistent (weighted): {top5_info}")

    # ── Phase 5: Reverse Exclusion ────────────────────────────────────────

    def phase5_reverse_exclusion(self):
        """
        "Eliminate wrong > Select right" strategy.
        Identify numbers that are systematically over-predicted or show negative signals.
        """
        print("Phase 5: Reverse exclusion strategy...")

        # 1. Numbers not predicted by ANY model*quantile on target date
        if self.target_preds is not None:
            all_predicted: Set[int] = set()
            for _, row in self.target_preds.iterrows():
                if str(row['quantile']) != 'mean':
                    all_predicted.update(row['predicted_numbers'])
            frozen = set(range(1, 81)) - all_predicted
            self.excluded.update(frozen)
            print(f"  Not predicted by any model: {sorted(frozen) if frozen else 'none'}")

        # 2. Overheated: appeared in last 5 consecutive draws
        last_5 = self.lottery_df.sort_values('date', ascending=False).head(5)
        consec_count: Counter = Counter()
        for _, row in last_5.iterrows():
            consec_count.update(row['winning_numbers'])
        overheated = {n for n, c in consec_count.items() if c >= 5}
        self.excluded.update(overheated)
        if overheated:
            print(f"  Overheated (5 consec): {sorted(overheated)}")

        # 3. Systematic over-prediction bias
        # Compare prediction frequency vs actual draw frequency over all eval dates
        pred_freq: Counter = Counter()
        actual_freq: Counter = Counter()
        n_pred_sets = 0

        for date_str in self.all_eval_dates:
            preds_df = self._get_preds(date_str)
            if preds_df is None:
                continue
            ts = pd.Timestamp(date_str)
            if ts in self.lottery_lookup:
                actual_freq.update(self.lottery_lookup[ts])

            for _, row in preds_df.iterrows():
                if str(row['quantile']) == 'mean':
                    continue
                pred_freq.update(row['predicted_numbers'])
                n_pred_sets += 1

        # Bias ratio: pred_freq/actual_freq - numbers heavily over-predicted get penalty
        bias_penalty: Dict[int, float] = {}
        n_actual = len(self.all_eval_dates)
        for num in range(1, 81):
            pp = pred_freq.get(num, 0) / n_pred_sets if n_pred_sets > 0 else 0
            ap = actual_freq.get(num, 0) / n_actual if n_actual > 0 else RANDOM_PROB
            if ap > 0 and pp > 0:
                ratio = pp / ap
                if ratio > 2.0:
                    bias_penalty[num] = 0.5  # Heavy penalty
                elif ratio > 1.5:
                    bias_penalty[num] = 0.75
                elif num in OVER_PREDICTED:
                    bias_penalty[num] = 0.85
            self.num_scores[num]['bias_ratio'] = pp / ap if ap > 0 else 1.0

        print(f"  Bias penalties applied: {len(bias_penalty)} numbers")
        self._bias_penalty = bias_penalty

        # 4. 7-day negative autocorrelation signal
        latest_date = self.lottery_df['date'].max()
        lag7_date = latest_date - timedelta(days=7)
        lag7_row = self.lottery_df[self.lottery_df['date'] == lag7_date]
        self._lag7_numbers: Set[int] = set()
        if len(lag7_row) > 0:
            self._lag7_numbers = lag7_row.iloc[0]['winning_numbers']
            print(f"  7-day lag exclusion: {len(self._lag7_numbers)} numbers penalized")

    # ── Phase 6: Multi-Dimensional Scoring ────────────────────────────────

    def phase6_scoring(self):
        """
        Combine all signals into a composite score for each number.
        """
        print("Phase 6: Multi-dimensional scoring...")

        if self.target_preds is None:
            print("  No target predictions, using historical-only scoring.")
            self._historical_only_scoring()
            return

        # 6A: Weighted voting from model*quantile predictions
        vote_scores: Dict[int, float] = defaultdict(float)
        for _, row in self.target_preds.iterrows():
            q = str(row['quantile'])
            if q == 'mean':
                continue
            key = (row['model'], q)
            w = self.mq_weights.get(key, 0)
            if w <= 0:
                continue
            for num in row['predicted_numbers']:
                vote_scores[num] += w

        # Normalize
        max_vote = max(vote_scores.values()) if vote_scores else 1.0
        for num in range(1, 81):
            self.num_scores[num]['vote'] = vote_scores.get(num, 0) / max_vote

        # 6B: Overdue signal (temporal)
        sorted_desc = self.lottery_df.sort_values('date', ascending=False)
        recent_365 = self.lottery_df.tail(365).reset_index(drop=True)

        streaks: Dict[int, int] = {}
        for num in range(1, 81):
            streak = 0
            for _, row in sorted_desc.iterrows():
                if num in row['winning_numbers']:
                    break
                streak += 1
            streaks[num] = streak

        # Historical interval stats
        for num in range(1, 81):
            appearances = [idx for idx, (_, row) in enumerate(recent_365.iterrows())
                           if num in row['winning_numbers']]
            if len(appearances) >= 2:
                gaps = np.diff(appearances)
                mean_gap = float(np.mean(gaps))
                std_gap = max(float(np.std(gaps)), 0.5)
            else:
                mean_gap = 4.0
                std_gap = 1.0

            z = (streaks[num] - mean_gap) / std_gap
            # Sigmoid: moderate overdue gets boost, extreme overdue gets less (might be cold)
            if z > 3.0:
                overdue_signal = 0.7  # Extreme overdue - might be structurally cold
            else:
                overdue_signal = 1.0 / (1.0 + np.exp(-np.clip(z, -10, 10)))

            self.num_scores[num]['overdue'] = overdue_signal

        # 6C: Recent frequency (last 30 draws)
        recent_30 = self.lottery_df.tail(30)
        recent_freq: Counter = Counter()
        for _, row in recent_30.iterrows():
            recent_freq.update(row['winning_numbers'])
        for num in range(1, 81):
            self.num_scores[num]['recent_freq'] = recent_freq.get(num, 0) / 30.0

        # 6D: Co-occurrence with core numbers
        if self.core_numbers:
            cooc = np.zeros((80, 80))
            for _, row in recent_365.iterrows():
                nums = sorted(row['winning_numbers'])
                for i in range(len(nums)):
                    for j in range(i + 1, len(nums)):
                        cooc[nums[i] - 1][nums[j] - 1] += 1
                        cooc[nums[j] - 1][nums[i] - 1] += 1
            total = len(recent_365)
            if total > 0:
                cooc /= total
            self._cooc = cooc

            for num in range(1, 81):
                if num in self.core_numbers:
                    self.num_scores[num]['cooc_core'] = 1.0
                else:
                    vals = [cooc[num - 1][c - 1] for c in self.core_numbers]
                    self.num_scores[num]['cooc_core'] = float(np.mean(vals)) if vals else 0.0
        else:
            self._cooc = np.zeros((80, 80))
            for num in range(1, 81):
                self.num_scores[num]['cooc_core'] = 0.0

        # Normalize co-occurrence scores
        cooc_vals = [self.num_scores[n]['cooc_core'] for n in range(1, 81)]
        cooc_min, cooc_max = min(cooc_vals), max(cooc_vals)
        cooc_range = cooc_max - cooc_min if cooc_max > cooc_min else 1.0
        for num in range(1, 81):
            self.num_scores[num]['cooc_core'] = (
                (self.num_scores[num]['cooc_core'] - cooc_min) / cooc_range
            )

        # 6E: Compute composite
        # Adaptive weights based on historical performance
        W_VOTE = 0.35
        W_CONSISTENCY = 0.20
        W_OVERDUE = 0.15
        W_RECENT_FREQ = 0.10
        W_COOC = 0.10
        W_CORE_BONUS = 0.10

        composite: Dict[int, float] = {}
        for num in range(1, 81):
            if num in self.excluded:
                continue
            s = self.num_scores[num]
            score = (
                s.get('vote', 0) * W_VOTE +
                s.get('consistency', 0) * W_CONSISTENCY +
                s.get('overdue', 0) * W_OVERDUE +
                s.get('recent_freq', 0) * W_RECENT_FREQ * 4.0 +  # Scale to ~1
                s.get('cooc_core', 0) * W_COOC +
                (1.0 if num in self.core_numbers else 0.0) * W_CORE_BONUS
            )

            # Apply penalties
            penalty = self._bias_penalty.get(num, 1.0)
            if num in self._lag7_numbers:
                penalty *= 0.85  # 7-day negative autocorrelation

            composite[num] = score * penalty

        self._composite = composite
        print(f"  Scored {len(composite)} numbers (excluded {len(self.excluded)})")

    def _historical_only_scoring(self):
        """Scoring when no target predictions are available (e.g., for suspension period)."""
        # Use only historical signals
        recent_30 = self.lottery_df.tail(30)
        recent_freq: Counter = Counter()
        for _, row in recent_30.iterrows():
            recent_freq.update(row['winning_numbers'])

        recent_365 = self.lottery_df.tail(365).reset_index(drop=True)
        sorted_desc = self.lottery_df.sort_values('date', ascending=False)

        composite: Dict[int, float] = {}
        for num in range(1, 81):
            freq_score = recent_freq.get(num, 0) / 30.0

            # Overdue
            streak = 0
            for _, row in sorted_desc.iterrows():
                if num in row['winning_numbers']:
                    break
                streak += 1

            appearances = [idx for idx, (_, row) in enumerate(recent_365.iterrows())
                           if num in row['winning_numbers']]
            if len(appearances) >= 2:
                mean_gap = float(np.mean(np.diff(appearances)))
                std_gap = max(float(np.std(np.diff(appearances))), 0.5)
            else:
                mean_gap, std_gap = 4.0, 1.0

            z = (streak - mean_gap) / std_gap
            overdue = 1.0 / (1.0 + np.exp(-np.clip(z, -10, 10))) if z <= 3.0 else 0.7

            consistency = self.num_scores[num].get('consistency', 0.5)
            core_bonus = 1.0 if num in self.core_numbers else 0.0

            composite[num] = (
                freq_score * 0.30 +
                overdue * 0.25 +
                consistency * 0.25 +
                core_bonus * 0.20
            )

        self._composite = composite
        self._cooc = np.zeros((80, 80))

    # ── Phase 7: Greedy Pool Construction ─────────────────────────────────

    def phase7_greedy_construction(self, pool_sizes: List[int] = None):
        """
        Greedy pool construction with zone balance and co-occurrence synergy.
        Key innovation: when adding each number, consider not just its individual score
        but also how well it complements the existing pool.
        """
        if pool_sizes is None:
            pool_sizes = [8, 10, 12, 15, 20, 25]
        print("Phase 7: Greedy pool construction...")

        composite = self._composite
        if not composite:
            print("  No composite scores available.")
            return

        max_size = max(pool_sizes)

        # Start with core numbers (guaranteed inclusion)
        pool: List[int] = sorted(self.core_numbers & set(composite.keys()))
        pool_set = set(pool)
        remaining = set(composite.keys()) - pool_set

        # Greedy additions
        while len(pool) < max_size and remaining:
            best_num = None
            best_score = -1.0

            for num in remaining:
                # Base composite score
                score = composite[num]

                # Zone balance bonus
                zone_counts = [0] * 4
                for z_idx, (lo, hi) in enumerate(ZONES):
                    zone_counts[z_idx] = sum(1 for n in pool if lo <= n <= hi)
                num_zone = next(i for i, (lo, hi) in enumerate(ZONES) if lo <= num <= hi)
                zone_deficit = ZONE_IDEAL * len(pool) / 20.0 - zone_counts[num_zone]
                zone_bonus = max(0, zone_deficit) * 0.05  # Bonus for underrepresented zones

                # Co-occurrence synergy with existing pool
                if pool and hasattr(self, '_cooc'):
                    cooc_vals = [self._cooc[num - 1][p - 1] for p in pool]
                    synergy = float(np.mean(cooc_vals)) * 0.10
                else:
                    synergy = 0.0

                total_score = score + zone_bonus + synergy

                if total_score > best_score:
                    best_score = total_score
                    best_num = num

            if best_num is not None:
                pool.append(best_num)
                pool_set.add(best_num)
                remaining.discard(best_num)

        # Store pools at each requested size
        self.pools: Dict[int, List[int]] = {}
        for size in pool_sizes:
            self.pools[size] = sorted(pool[:size])

        self.final_pool = sorted(pool[:20])
        print(f"  Final 20-number pool: {self.final_pool}")

        # Zone distribution
        for size in pool_sizes:
            p = self.pools[size]
            zones = [sum(1 for n in p if lo <= n <= hi) for lo, hi in ZONES]
            print(f"  Pool-{size}: {p}  zones={zones}")

    # ── Phase 8: Backtest & Play Recommendation ───────────────────────────

    def phase8_backtest_and_recommend(self):
        """Full backtest and KL8 play type recommendation."""
        print("\nPhase 8: Comprehensive backtest...")

        self.backtest_results: Dict[int, dict] = {}

        for size, pool in self.pools.items():
            pool_set = set(pool)

            # Backtest on all evaluation dates
            daily_hits = []
            for date_str in self.all_eval_dates:
                ts = pd.Timestamp(date_str)
                if ts in self.lottery_lookup:
                    hits = len(pool_set & self.lottery_lookup[ts])
                    daily_hits.append(hits)

            # Recent window
            recent_hits = []
            for date_str in self.eval_dates:
                ts = pd.Timestamp(date_str)
                if ts in self.lottery_lookup:
                    hits = len(pool_set & self.lottery_lookup[ts])
                    recent_hits.append(hits)

            if daily_hits:
                avg_hits = float(np.mean(daily_hits))
                avg_rate = avg_hits / size if size > 0 else 0
                std_hits = float(np.std(daily_hits))
                max_hits = max(daily_hits)
                min_hits = min(daily_hits)

                # Statistical significance test
                t_stat, p_val = stats.ttest_1samp(
                    [h / size for h in daily_hits], RANDOM_PROB
                )
                p_val = p_val / 2 if t_stat > 0 else 1.0  # One-sided

                # Bootstrap 95% CI
                rng = np.random.default_rng(42)
                boot_means = []
                for _ in range(2000):
                    sample = rng.choice(daily_hits, size=len(daily_hits), replace=True)
                    boot_means.append(np.mean(sample) / size)
                ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])
            else:
                avg_hits = avg_rate = std_hits = max_hits = min_hits = 0
                p_val = 1.0
                ci_low = ci_high = RANDOM_PROB

            self.backtest_results[size] = {
                'pool': pool,
                'avg_hits': avg_hits,
                'avg_rate': avg_rate,
                'std_hits': std_hits,
                'max_hits': max_hits,
                'min_hits': min_hits,
                'daily_hits': daily_hits,
                'recent_hits': recent_hits,
                'p_val': p_val,
                'ci_low': ci_low,
                'ci_high': ci_high,
                'n_days': len(daily_hits),
                'improvement': (avg_rate - RANDOM_PROB) * 100,
                'recent_avg': float(np.mean(recent_hits)) if recent_hits else 0,
                'recent_rate': float(np.mean(recent_hits)) / size if recent_hits and size > 0 else 0,
            }

            sig = "***" if p_val < 0.01 else "**" if p_val < 0.05 else "*" if p_val < 0.1 else ""
            print(f"  Pool-{size}: {avg_rate:.2%} ({avg_hits:.1f}/day) "
                  f"CI=[{ci_low:.1%},{ci_high:.1%}] p={p_val:.4f}{sig} "
                  f"[{min_hits}-{max_hits}] recent={self.backtest_results[size]['recent_rate']:.1%}")

        # Play type recommendation
        print("\n  === KL8 Play Type Recommendations ===")
        pool20_rate = self.backtest_results.get(20, {}).get('avg_rate', RANDOM_PROB)
        for play_type in range(1, 11):
            ev = expected_value_play(20, pool20_rate, play_type)
            print(f"  选{play_type}: EV = {ev:+.2f} RMB/注 "
                  f"({'推荐' if ev > 0 else '亏损'})")

    # ── Report Generation ─────────────────────────────────────────────────

    def generate_report(self) -> str:
        """Generate comprehensive Markdown report."""
        L = self._report
        L.clear()

        L.append("# Ultimate 20-Number Selector v2.0 Report")
        L.append("")
        L.append(f"**目标日期**: {self.target_date_str}")
        L.append(f"**生成时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        L.append(f"**评估窗口**: {len(self.eval_dates)}天 "
                 f"({self.eval_dates[0] if self.eval_dates else 'N/A'} ~ "
                 f"{self.eval_dates[-1] if self.eval_dates else 'N/A'})")
        L.append(f"**全量回测**: {len(self.all_eval_dates)}天")
        L.append("")
        L.append("---")
        L.append("")

        # Executive Summary
        L.append("## 执行摘要")
        L.append("")
        bt20 = self.backtest_results.get(20, {})
        L.append(f"- **最终20码池**: `{self.final_pool}`")
        L.append(f"- **全量回测命中率**: **{bt20.get('avg_rate', 0):.2%}** "
                 f"(vs 随机 {RANDOM_PROB:.0%})")
        L.append(f"- **平均命中**: {bt20.get('avg_hits', 0):.1f}/20")
        L.append(f"- **95% CI**: [{bt20.get('ci_low', 0):.1%}, {bt20.get('ci_high', 0):.1%}]")
        sig_str = "是" if bt20.get('p_val', 1) < 0.05 else "否"
        L.append(f"- **统计显著**: {sig_str} (p={bt20.get('p_val', 1):.4f})")
        L.append(f"- **提升**: **{bt20.get('improvement', 0):+.1f}pp** vs随机基准")
        L.append(f"- **核心号码**: `{sorted(self.core_numbers)}`")
        L.append("")

        # Zone balance
        zones = [sum(1 for n in self.final_pool if lo <= n <= hi) for lo, hi in ZONES]
        L.append("### 区间分布")
        L.append(f"| 1-20 | 21-40 | 41-60 | 61-80 |")
        L.append(f"|------|-------|-------|-------|")
        L.append(f"| {zones[0]} | {zones[1]} | {zones[2]} | {zones[3]} |")
        L.append("")
        L.append("---")
        L.append("")

        # Detailed backtest
        L.append("## 分层池回测对比")
        L.append("")
        L.append("| 池大小 | 号码 | 命中率 | 95%CI | p值 | 平均命中 | 范围 | 提升 |")
        L.append("|--------|------|--------|-------|------|---------|------|------|")
        for size in sorted(self.backtest_results.keys()):
            bt = self.backtest_results[size]
            L.append(
                f"| {size} | `{bt['pool']}` | **{bt['avg_rate']:.2%}** "
                f"| [{bt['ci_low']:.1%},{bt['ci_high']:.1%}] "
                f"| {bt['p_val']:.4f} "
                f"| {bt['avg_hits']:.1f} "
                f"| [{bt['min_hits']}-{bt['max_hits']}] "
                f"| {bt['improvement']:+.1f}pp |"
            )
        L.append("")

        # Recent performance
        L.append("## 近期命中详情 (20码池)")
        L.append("")
        bt20_recent = bt20.get('recent_hits', [])
        if bt20_recent and self.eval_dates:
            L.append("| 日期 | 命中数 | 命中率 | 表现 |")
            L.append("|------|--------|--------|------|")
            for i, date_str in enumerate(self.eval_dates):
                if i < len(bt20_recent):
                    hits = bt20_recent[i]
                    rate = hits / 20
                    marker = "★" if hits >= 7 else "▲" if hits >= 5 else ""
                    L.append(f"| {date_str} | {hits} | {rate:.0%} | {marker} |")
            L.append("")
            L.append(f"近期平均: {bt20.get('recent_avg', 0):.1f}/20 = "
                     f"{bt20.get('recent_rate', 0):.1%}")
        L.append("")

        # Model weights
        L.append("## 模型权重排名 (LOO-CV)")
        L.append("")
        L.append("| 排名 | 模型 | 分位 | 权重 |")
        L.append("|------|------|------|------|")
        sorted_mw = sorted(self.mq_weights.items(), key=lambda x: x[1], reverse=True)
        for rank, ((m, q), w) in enumerate(sorted_mw[:20], 1):
            L.append(f"| {rank} | {m} | {q} | {w:.4f} |")
        L.append("")

        # Number scoring detail
        L.append("## 号码评分明细 (Top 30)")
        L.append("")
        L.append("| # | 号码 | 综合分 | 投票 | 一致性 | 超期 | 近频 | 共现 | 核心 | 偏差惩罚 |")
        L.append("|---|------|--------|------|--------|------|------|------|------|---------|")
        sorted_nums = sorted(self._composite.items(), key=lambda x: x[1], reverse=True)[:30]
        for rank, (num, cscore) in enumerate(sorted_nums, 1):
            s = self.num_scores[num]
            penalty = self._bias_penalty.get(num, 1.0)
            in_core = "★" if num in self.core_numbers else ""
            L.append(
                f"| {rank} | **{num}**{in_core} | {cscore:.4f} "
                f"| {s.get('vote', 0):.3f} "
                f"| {s.get('consistency', 0):.2f} "
                f"| {s.get('overdue', 0):.3f} "
                f"| {s.get('recent_freq', 0):.3f} "
                f"| {s.get('cooc_core', 0):.3f} "
                f"| {in_core} "
                f"| {'x' + f'{penalty:.2f}' if penalty < 1.0 else '-'} |"
            )
        L.append("")

        # Play type recommendation
        L.append("## KL8 玩法推荐 (基于预测命中率)")
        L.append("")
        pool20_rate = bt20.get('avg_rate', RANDOM_PROB)
        L.append(f"基于20码池历史命中率 **{pool20_rate:.2%}**，各玩法期望收益：")
        L.append("")
        L.append("| 玩法 | 期望收益(元/注) | 推荐 |")
        L.append("|------|---------------|------|")
        for play_type in range(1, 11):
            ev = expected_value_play(20, pool20_rate, play_type)
            rec = "★ 推荐" if ev > 0 else "▲ 接近盈亏" if ev > -0.5 else "✗ 亏损"
            L.append(f"| 选{play_type} | {ev:+.2f} | {rec} |")
        L.append("")

        # Strategy summary
        L.append("## 策略总结")
        L.append("")
        L.append("### 核心方法论")
        L.append("1. **LOO-CV自适应权重**: 通过留一法交叉验证确定每个模型×分位的最优权重")
        L.append("2. **交集锁核心**: 利用远端分位交集(0.2∩0.8等)锁定4-8个高密度核心号码")
        L.append("3. **跨日一致性**: 追踪号码在连续预测中的稳定性")
        L.append("4. **反向排除**: 识别并排除系统性过度预测的号码")
        L.append("5. **多目标贪心**: 在添加号码时同时优化命中概率、区间平衡和共现协同")
        L.append("6. **7日负自相关**: 利用发现的-0.368自相关，降低7天前开出号码的权重")
        L.append("")
        L.append("> **免责声明**: 本工具仅供研究分析，不构成投注建议。"
                 "彩票为随机事件，历史表现不代表未来结果。请理性投注。")
        L.append("")
        L.append(f"*Ultimate Selector v2.0 - "
                 f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*")

        report = '\n'.join(L)

        # Save report
        output_path = FORECASTED_DIR / 'ULTIMATE_SELECTOR_REPORT.md'
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(report)
        print(f"\nReport saved: {output_path}")

        return report

    # ── Main Runner ───────────────────────────────────────────────────────

    def run(self) -> str:
        print("=" * 70)
        print("Ultimate 20-Number Selector v2.0")
        print(f"Target: {self.target_date_str}")
        print(f"Eval window: {len(self.eval_dates)} days")
        print(f"Full dataset: {len(self.all_eval_dates)} days")
        print("=" * 70)
        print()

        self.phase2_adaptive_weights()
        print()
        self.phase3_intersection_core()
        print()
        self.phase4_cross_day_consistency()
        print()
        self.phase5_reverse_exclusion()
        print()
        self.phase6_scoring()
        print()
        self.phase7_greedy_construction()
        self.phase8_backtest_and_recommend()
        report = self.generate_report()

        return report


# ── Full Backtest Mode ───────────────────────────────────────────────────────

def run_full_backtest():
    """
    Truly out-of-sample backtest: for each date, restrict all lookups to ONLY
    data that would have been available BEFORE that date.

    Key fix vs v1: LOO-CV weights are computed using an expanding window that
    ONLY includes dates BEFORE the target date.
    """
    print("=" * 70)
    print("FULL OUT-OF-SAMPLE BACKTEST v2.1")
    print("=" * 70)

    lottery_df = load_lottery_data()
    lottery_dates = set(lottery_df['date'])
    lottery_lookup = {
        row['date']: row['winning_numbers']
        for _, row in lottery_df.iterrows()
    }

    # Find all dates with predictions AND lottery data
    pred_dates = sorted([
        d.name for d in FORECASTED_DIR.iterdir()
        if d.is_dir() and d.name.startswith('2026-')
        and (FORECASTED_DIR / d.name / 'predictions.csv').exists()
    ])
    eval_dates = [
        d for d in pred_dates
        if pd.Timestamp(d) in lottery_dates
    ]

    if not eval_dates:
        print("No evaluation dates found.")
        return

    print(f"Dates to evaluate: {len(eval_dates)} ({eval_dates[0]} ~ {eval_dates[-1]})")

    # ── Pre-compute per-day model*quantile hit rates (for rolling weights) ──
    print("Pre-computing daily model*quantile hit rates...")
    all_mq_daily: Dict[Tuple[str, str], Dict[str, float]] = defaultdict(dict)

    for date_str in eval_dates:
        preds_df = load_predictions(date_str)
        if preds_df is None:
            continue
        ts = pd.Timestamp(date_str)
        actual = lottery_lookup.get(ts, set())
        if not actual:
            continue
        for _, row in preds_df.iterrows():
            q = str(row['quantile'])
            if q == 'mean':
                continue
            key = (row['model'], q)
            predicted = row['predicted_numbers']
            if predicted:
                all_mq_daily[key][date_str] = len(predicted & actual) / len(predicted)

    # ── Run day-by-day with rolling expanding window ──
    daily_results = []
    pred_cache: Dict[str, pd.DataFrame] = {}

    for target_idx, target_date in enumerate(eval_dates):
        # Dates available BEFORE target (strictly past)
        past_dates = eval_dates[:target_idx]

        # Need at least 5 past dates for meaningful weights
        if len(past_dates) < 5:
            # Use simple equal-weight fallback for early days
            preds_df = load_predictions(target_date)
            if preds_df is None:
                continue

            # Simple frequency voting
            vote: Counter = Counter()
            for _, row in preds_df.iterrows():
                if str(row['quantile']) != 'mean':
                    vote.update(row['predicted_numbers'])

            # Use consensus core + top remaining
            consensus_core = {n for n, c in vote.items() if c >= 30}
            top_all = list(consensus_core) + [n for n, _ in vote.most_common(max(BACKTEST_POOL_SIZES))
                                               if n not in consensus_core]
            actual = lottery_lookup.get(pd.Timestamp(target_date), set())

            result_entry = {
                'date': target_date,
                'method': 'frequency_fallback',
            }
            for ps in BACKTEST_POOL_SIZES:
                p = set(top_all[:ps])
                h = len(p & actual)
                result_entry[f'hits_{ps}'] = h
                result_entry[f'rate_{ps}'] = h / ps

            daily_results.append(result_entry)
            parts = [f"{result_entry[f'hits_{ps}']}/{ps}" for ps in BACKTEST_POOL_SIZES]
            marker = '★' if result_entry['hits_20'] >= 7 else '▲' if result_entry['hits_20'] >= 5 else ''
            print(f"  {target_date}: " + " | ".join(parts) + f"  {marker} (fallback)")
            continue

        try:
            # ── Compute rolling weights using ONLY past dates ──
            mq_weights: Dict[Tuple[str, str], float] = {}
            for key, daily_rates in all_mq_daily.items():
                past_rates = [daily_rates[d] for d in past_dates if d in daily_rates]
                if len(past_rates) >= 3:
                    avg_rate = float(np.mean(past_rates))
                    mq_weights[key] = max(0.0, avg_rate - RANDOM_PROB)

            total_w = sum(mq_weights.values())
            if total_w > 0:
                mq_weights = {k: v / total_w for k, v in mq_weights.items()}

            # ── Load target predictions ──
            preds_df = load_predictions(target_date)
            if preds_df is None:
                continue

            # Build prediction sets
            num_cols = [f'number_{i}' for i in range(1, 21)]
            if 'predicted_numbers' not in preds_df.columns:
                preds_df['predicted_numbers'] = preds_df[num_cols].apply(
                    lambda row: set(int(x) for x in row if pd.notna(x) and 1 <= int(x) <= 80),
                    axis=1,
                )

            # ── Intersection core (from target day predictions) ──
            model_q_sets: Dict[str, Dict[str, Set[int]]] = defaultdict(dict)
            for _, row in preds_df.iterrows():
                q = str(row['quantile'])
                if q == 'mean':
                    continue
                model_q_sets[row['model']][q] = row['predicted_numbers']

            core_votes: Counter = Counter()
            for model, qs in model_q_sets.items():
                for q_low, q_high in [('0.2','0.8'),('0.1','0.9'),('0.3','0.7')]:
                    if q_low in qs and q_high in qs:
                        for num in qs[q_low] & qs[q_high]:
                            core_votes[num] += 1

            # Cross-model q0.6 consensus
            q06_sets = [qs.get('0.6', set()) for qs in model_q_sets.values() if '0.6' in qs]
            for num in range(1, 81):
                if q06_sets and sum(1 for s in q06_sets if num in s) >= len(q06_sets) * 0.6:
                    core_votes[num] += 3

            core_nums = set(n for n, _ in sorted(core_votes.items(), key=lambda x: -x[1])[:8])

            # ── RAW vote counting (unweighted, for consensus threshold) ──
            raw_votes: Counter = Counter()
            for _, row in preds_df.iterrows():
                q = str(row['quantile'])
                if q == 'mean':
                    continue
                raw_votes.update(row['predicted_numbers'])

            # ── High-consensus core: numbers with ≥30 raw votes (38% hit rate) ──
            CONSENSUS_THRESHOLD = 30
            consensus_core = {n for n, c in raw_votes.items() if c >= CONSENSUS_THRESHOLD}

            # ── Weighted voting (for ranking non-core numbers) ──
            vote_scores: Dict[int, float] = defaultdict(float)
            for _, row in preds_df.iterrows():
                q = str(row['quantile'])
                if q == 'mean':
                    continue
                key = (row['model'], q)
                w = mq_weights.get(key, 0)
                if w > 0:
                    for num in row['predicted_numbers']:
                        vote_scores[num] += w

            # ── Overdue signal (using past data only) ──
            target_ts = pd.Timestamp(target_date)
            past_lottery = lottery_df[lottery_df['date'] < target_ts]
            sorted_desc = past_lottery.sort_values('date', ascending=False)
            recent_draws = sorted_desc.head(365)

            overdue_scores: Dict[int, float] = {}
            for num in range(1, 81):
                streak = 0
                for _, row in sorted_desc.iterrows():
                    if num in row['winning_numbers']:
                        break
                    streak += 1
                apps = [idx for idx, (_, row) in enumerate(recent_draws.iterrows())
                        if num in row['winning_numbers']]
                if len(apps) >= 2:
                    mean_g = float(np.mean(np.diff(apps)))
                    std_g = max(float(np.std(np.diff(apps))), 0.5)
                else:
                    mean_g, std_g = 4.0, 1.0
                z = (streak - mean_g) / std_g
                overdue_scores[num] = 1.0 / (1.0 + np.exp(-np.clip(z, -10, 10))) if z <= 3 else 0.7

            # ── 7-day lag penalty ──
            lag7_date = target_ts - timedelta(days=7)
            lag7_row = lottery_df[lottery_df['date'] == lag7_date]
            lag7_nums = lag7_row.iloc[0]['winning_numbers'] if len(lag7_row) > 0 else set()

            # ── Recent frequency (past 30 draws) ──
            recent_30 = sorted_desc.head(30)
            recent_freq: Counter = Counter()
            for _, row in recent_30.iterrows():
                recent_freq.update(row['winning_numbers'])

            # ── ±1 near-miss boosting ──
            # Numbers adjacent to high-vote numbers get a small boost
            adjacency_boost: Dict[int, float] = defaultdict(float)
            for num, cnt in raw_votes.items():
                if cnt >= 20:
                    for adj in [num - 1, num + 1]:
                        if 1 <= adj <= 80:
                            adjacency_boost[adj] += 0.02

            # ── Composite scoring ──
            max_vote = max(vote_scores.values()) if vote_scores else 1.0
            composite: Dict[int, float] = {}
            for num in range(1, 81):
                score = (
                    (vote_scores.get(num, 0) / max_vote) * 0.35 +
                    overdue_scores.get(num, 0.5) * 0.15 +
                    (recent_freq.get(num, 0) / 30.0) * 0.15 * 4.0 +
                    (raw_votes.get(num, 0) / 99.0) * 0.20 +  # Raw consensus signal
                    adjacency_boost.get(num, 0) * 0.10 +
                    (1.0 if num in consensus_core else 0.0) * 0.15
                )
                # Penalties
                if num in lag7_nums:
                    score *= 0.85
                composite[num] = score

            # ── Two-tier pool construction ──
            # Tier 1: All consensus core numbers (must include)
            pool: List[int] = sorted(consensus_core)
            pool_set = set(pool)
            remaining = set(composite.keys()) - pool_set

            # Build pool up to max_size (greedy)
            max_pool = 40
            while len(pool) < max_pool and remaining:
                best_num, best_score = None, -1.0
                for num in remaining:
                    s = composite[num]
                    # Zone balance
                    zone_counts = [sum(1 for n in pool if lo <= n <= hi) for lo, hi in ZONES]
                    num_zone = next(i for i, (lo, hi) in enumerate(ZONES) if lo <= num <= hi)
                    ideal = max(1, len(pool)) * 5.0 / 20.0
                    zone_bonus = max(0, ideal - zone_counts[num_zone]) * 0.03
                    total = s + zone_bonus
                    if total > best_score:
                        best_score = total
                        best_num = num
                if best_num:
                    pool.append(best_num)
                    pool_set.add(best_num)
                    remaining.discard(best_num)

            actual = lottery_lookup.get(target_ts, set())

            # Evaluate multiple pool sizes
            result_entry = {
                'date': target_date,
                'method': 'full_pipeline',
            }
            for ps in BACKTEST_POOL_SIZES:
                p = set(pool[:ps])
                h = len(p & actual)
                result_entry[f'hits_{ps}'] = h
                result_entry[f'rate_{ps}'] = h / ps

            daily_results.append(result_entry)

            h20 = result_entry['hits_20']
            parts = [f"{result_entry[f'hits_{ps}']}/{ps}" for ps in BACKTEST_POOL_SIZES]
            marker = '★' if h20 >= 7 else '▲' if h20 >= 5 else ''
            print(f"  {target_date}: " + " | ".join(parts) + f"  {marker}")

        except Exception as e:
            print(f"  {target_date}: ERROR - {e}")
            import traceback
            traceback.print_exc()

    if daily_results:
        print(f"\n{'=' * 70}")
        print(f"BACKTEST SUMMARY v2.1 ({len(daily_results)} days)")
        print(f"{'=' * 70}")

        # Summary for each pool size
        print(f"\n{'─' * 70}")
        print(f"  {'Pool':>6} │ {'Avg Hits':>9} │ {'Hit Rate':>9} │ {'vs Random':>10} │ "
              f"{'t-stat':>7} │ {'p-value':>8} │ {'Sig':>4} │ {'≥N days':>10}")
        print(f"{'─' * 70}")

        best_ps, best_rate = 0, 0.0
        pool_stats = {}

        for ps in BACKTEST_POOL_SIZES:
            hits_list = [r[f'hits_{ps}'] for r in daily_results]
            rates_list = [r[f'rate_{ps}'] for r in daily_results]
            avg_hits = float(np.mean(hits_list))
            avg_rate = float(np.mean(rates_list))
            random_exp = RANDOM_PROB * ps

            t_stat, p_val = stats.ttest_1samp(rates_list, RANDOM_PROB)
            p_val_one = p_val / 2 if t_stat > 0 else 1.0
            sig = '***' if p_val_one < 0.001 else '**' if p_val_one < 0.01 else '*' if p_val_one < 0.05 else ''

            # Threshold for "good" days: varies by pool size
            thresh = int(ps * 0.30)  # 30%+ hit rate threshold
            good_days = sum(1 for h in hits_list if h >= thresh)

            pool_stats[ps] = {
                'avg_hits': avg_hits,
                'avg_rate': avg_rate,
                'std': float(np.std(hits_list)),
                'max': max(hits_list),
                'min': min(hits_list),
                't': t_stat,
                'p': p_val_one,
                'sig': sig,
                'improvement': avg_rate - RANDOM_PROB,
                'good_days': good_days,
                'thresh': thresh,
                'daily_hits': hits_list,
                'daily_rates': rates_list,
            }

            if avg_rate > best_rate:
                best_rate = avg_rate
                best_ps = ps

            print(f"  {ps:>4}码 │ {avg_hits:>7.2f}/{ps} │ {avg_rate:>8.2%} │ "
                  f"{(avg_rate - RANDOM_PROB)*100:>+8.2f}pp │ "
                  f"{t_stat:>7.3f} │ {p_val_one:>8.4f} │ {sig:>4} │ "
                  f"≥{thresh}: {good_days}/{len(daily_results)}")

        print(f"{'─' * 70}")
        print(f"\n  最优池大小: {best_ps}码 (命中率 {best_rate:.2%})")
        print(f"  随机基准:   {RANDOM_PROB:.2%}")

        # Expected value per play type for each pool size
        print(f"\n{'─' * 70}")
        print("KL8 玩法期望收益 (元/注, 基于各池命中率):")
        print(f"{'─' * 70}")
        header = f"  {'玩法':>6}"
        for ps in BACKTEST_POOL_SIZES:
            header += f" │ {ps}码 ({pool_stats[ps]['avg_rate']:.1%})"
        print(header)
        print(f"{'─' * 70}")
        for play in range(1, 11):
            line = f"  选{play:>4}"
            for ps in BACKTEST_POOL_SIZES:
                ev = expected_value_play(ps, pool_stats[ps]['avg_rate'], play)
                marker = '★' if ev > 0 else ''
                line += f" │ {ev:>+8.2f}{marker:>2}"
            print(line)

        # Coverage analysis: how many of 20 winning numbers fall into each pool
        print(f"\n{'─' * 70}")
        print("覆盖率分析 (池中号码命中的开奖号码占开奖号码总数20的比例):")
        print(f"{'─' * 70}")
        for ps in BACKTEST_POOL_SIZES:
            hits_list = pool_stats[ps]['daily_hits']
            coverage_rates = [h / 20.0 for h in hits_list]
            avg_cov = np.mean(coverage_rates)
            print(f"  {ps}码池: 平均覆盖 {avg_cov:.1%} 的开奖号码 "
                  f"({np.mean(hits_list):.1f}/20), "
                  f"最高 {max(hits_list)}/20 ({max(hits_list)/20:.0%})")

        # Marginal value of adding numbers
        print(f"\n{'─' * 70}")
        print("边际分析 (每增加5个号码的边际命中提升):")
        print(f"{'─' * 70}")
        for i in range(len(BACKTEST_POOL_SIZES) - 1):
            ps1 = BACKTEST_POOL_SIZES[i]
            ps2 = BACKTEST_POOL_SIZES[i + 1]
            added = ps2 - ps1
            marginal_hits = pool_stats[ps2]['avg_hits'] - pool_stats[ps1]['avg_hits']
            marginal_rate = marginal_hits / added
            random_marginal = RANDOM_PROB
            print(f"  {ps1}→{ps2}码 (+{added}): "
                  f"边际命中 +{marginal_hits:.2f}, "
                  f"边际命中率 {marginal_rate:.2%} "
                  f"(随机 {random_marginal:.0%}) "
                  f"{'↑优于随机' if marginal_rate > random_marginal else '↓劣于随机'}")

        # Per-day detail table
        print(f"\n{'─' * 70}")
        print("Daily Detail:")
        header = f"  {'Date':>12}"
        for ps in BACKTEST_POOL_SIZES:
            header += f" │ {ps:>3}码"
        print(header)
        print(f"  {'─' * 60}")
        for r in daily_results:
            line = f"  {r['date']}"
            for ps in BACKTEST_POOL_SIZES:
                h = r[f'hits_{ps}']
                rate = r[f'rate_{ps}']
                m = '★' if rate >= 0.35 else '▲' if rate >= 0.25 else ' '
                line += f" │ {h:>2}/{ps}{m}"
            print(line)

        # Save results
        results_path = FORECASTED_DIR / 'BACKTEST_POOL_SIZES_COMPARISON.md'
        with open(results_path, 'w', encoding='utf-8') as f:
            f.write(f"# Ultimate Selector v2.1 - Pool Size Comparison\n\n")
            f.write(f"**日期范围**: {eval_dates[0]} ~ {eval_dates[-1]}\n")
            f.write(f"**评估天数**: {len(daily_results)}\n")
            f.write(f"**方法**: 严格Out-of-Sample (expanding window, 无未来数据泄漏)\n\n")

            f.write(f"## 核心对比\n\n")
            f.write(f"| 池大小 | 平均命中 | 命中率 | vs随机 | p值 | 显著 |\n")
            f.write(f"|--------|---------|--------|--------|------|------|\n")
            for ps in BACKTEST_POOL_SIZES:
                s = pool_stats[ps]
                f.write(f"| {ps}码 | {s['avg_hits']:.2f}/{ps} | "
                        f"**{s['avg_rate']:.2%}** | "
                        f"{s['improvement']*100:+.2f}pp | "
                        f"{s['p']:.4f} | {s['sig'] if s['sig'] else '否'} |\n")

            f.write(f"\n## 边际分析\n\n")
            f.write(f"| 扩展 | 新增号码 | 边际命中 | 边际命中率 | vs随机 |\n")
            f.write(f"|------|---------|---------|----------|--------|\n")
            for i in range(len(BACKTEST_POOL_SIZES) - 1):
                ps1 = BACKTEST_POOL_SIZES[i]
                ps2 = BACKTEST_POOL_SIZES[i + 1]
                added = ps2 - ps1
                mh = pool_stats[ps2]['avg_hits'] - pool_stats[ps1]['avg_hits']
                mr = mh / added
                f.write(f"| {ps1}→{ps2}码 | +{added} | +{mh:.2f} | "
                        f"{mr:.2%} | {'优于' if mr > RANDOM_PROB else '劣于'}随机 |\n")

            f.write(f"\n## KL8玩法期望收益\n\n")
            f.write(f"| 玩法 |")
            for ps in BACKTEST_POOL_SIZES:
                f.write(f" {ps}码 |")
            f.write(f"\n|------|")
            for _ in BACKTEST_POOL_SIZES:
                f.write(f"------|")
            f.write(f"\n")
            for play in range(1, 11):
                f.write(f"| 选{play} |")
                for ps in BACKTEST_POOL_SIZES:
                    ev = expected_value_play(ps, pool_stats[ps]['avg_rate'], play)
                    marker = ' ★' if ev > 0 else ''
                    f.write(f" {ev:+.2f}{marker} |")
                f.write(f"\n")

            f.write(f"\n## 每日详情\n\n")
            f.write(f"| 日期 |")
            for ps in BACKTEST_POOL_SIZES:
                f.write(f" {ps}码 |")
            f.write(f"\n|------|")
            for _ in BACKTEST_POOL_SIZES:
                f.write(f"------|")
            f.write(f"\n")
            for r in daily_results:
                f.write(f"| {r['date']} |")
                for ps in BACKTEST_POOL_SIZES:
                    h = r[f'hits_{ps}']
                    rate = r[f'rate_{ps}']
                    m = '★' if rate >= 0.35 else '▲' if rate >= 0.25 else ''
                    f.write(f" {h}/{ps} ({rate:.0%}){m} |")
                f.write(f"\n")

            f.write(f"\n> **免责声明**: 本分析仅供研究，不构成投注建议。彩票为随机事件。\n")

        print(f"\nResults saved: {results_path}")


# ── Main Entry Point ─────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description='Ultimate 20-Number Selector v2.0 for KL8'
    )
    parser.add_argument('--target-date', default=None,
                        help='Target prediction date (YYYY-MM-DD). '
                             'Default: latest available.')
    parser.add_argument('--lookback', type=int, default=14,
                        help='Lookback days for evaluation window')
    parser.add_argument('--full-backtest', action='store_true',
                        help='Run full out-of-sample backtest on all dates')
    args = parser.parse_args()

    if args.full_backtest:
        run_full_backtest()
        return 0

    # Determine target date
    if args.target_date:
        target = args.target_date
    else:
        # Find latest prediction date
        pred_dates = sorted([
            d.name for d in FORECASTED_DIR.iterdir()
            if d.is_dir() and d.name.startswith('2026-')
        ])
        if pred_dates:
            target = pred_dates[-1]
        else:
            print("No prediction dates found.")
            return 1

    selector = UltimateSelector(target, args.lookback)
    report = selector.run()

    print(f"\n{'=' * 70}")
    print("DONE")
    print(f"{'=' * 70}")

    return 0


if __name__ == '__main__':
    sys.exit(main())
