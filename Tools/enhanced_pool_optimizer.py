#!/usr/bin/env python3
"""
Enhanced Multi-Dimensional Pool Optimizer v1.3.0
综合多维度号码池优化器

7阶段评分管线对1-80每个号码计算综合分，贪心构建最优池。

Phases:
  1. Performance-weighted model voting (0.30)
  2. Historical bias calibration (0.20)
  3. Temporal & overdue signals (0.25)
  4. Date feature analysis (0.10)
  5. Exclusion filters (binary)
  6. Co-occurrence network enhancement (0.10)
  7. Greedy pool construction + multi-strategy ensemble

Usage:
    python Tools/enhanced_pool_optimizer.py --target-date 2026-02-11
"""

import argparse
import calendar
import sys
from datetime import datetime, timedelta
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Set, List, Tuple, Optional

import numpy as np
import pandas as pd

# ── Constants ────────────────────────────────────────────────────────────────

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = PROJECT_ROOT / "Data" / "kl8_data.csv"
FORECASTED_DIR = PROJECT_ROOT / "Forecasted" / "kl8"

TOTAL_NUMBERS = 80
WINNING_COUNT = 20
RANDOM_PROB = WINNING_COUNT / TOTAL_NUMBERS  # 0.25

# Phase weights (sum = 0.95; Phase 5 is binary exclusion)
W = {
    'performance':  0.30,
    'bias':         0.20,
    'temporal':     0.25,
    'date':         0.10,
    'cooccurrence': 0.10,
}

# Known biases from high-dim analysis (2026-02-08)
OVER_PREDICTED = {3, 7, 15, 19, 30, 45, 66, 70, 73, 78}
UNDER_PREDICTED = {1, 2, 6, 14, 17, 21, 28, 32, 80}

# R2 regime breakpoint
R2_BREAKPOINT = pd.Timestamp('2026-01-28')

POOL_SIZES = [10, 15, 20, 25]


# ── Data Loading (cached) ───────────────────────────────────────────────────

class DataCache:
    """Lazy-load and cache lottery data and predictions."""

    def __init__(self):
        self._lottery_df = None
        self._predictions: Dict[str, Optional[pd.DataFrame]] = {}

    @property
    def lottery_df(self) -> pd.DataFrame:
        if self._lottery_df is None:
            self._lottery_df = self._load_lottery()
        return self._lottery_df

    def _load_lottery(self) -> pd.DataFrame:
        df = pd.read_csv(DATA_FILE)
        df['date'] = pd.to_datetime(df['date'])
        num_cols = [f'num_{i}' for i in range(1, 21)]
        df['winning_numbers'] = df[num_cols].apply(
            lambda row: set(int(x) for x in row), axis=1
        )
        return df[['date', 'winning_numbers']].sort_values('date').reset_index(drop=True)

    def get_predictions(self, date_str: str) -> Optional[pd.DataFrame]:
        if date_str not in self._predictions:
            self._predictions[date_str] = self._load_predictions(date_str)
        return self._predictions[date_str]

    def _load_predictions(self, date_str: str) -> Optional[pd.DataFrame]:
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


# ── Normalisation helpers ────────────────────────────────────────────────────

def _normalise_scores(scores: Dict[int, float]) -> Dict[int, float]:
    """Min-max normalise to [0, 1]."""
    if not scores:
        return scores
    vals = list(scores.values())
    mn, mx = min(vals), max(vals)
    rng = mx - mn if mx > mn else 1.0
    return {k: (v - mn) / rng for k, v in scores.items()}


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20, 20)))


# ── EnhancedPoolOptimizer ───────────────────────────────────────────────────

class EnhancedPoolOptimizer:

    def __init__(self, target_date: str, lookback_days: int = 14):
        self.target_date = pd.Timestamp(target_date)
        self.target_date_str = target_date
        self.lookback_days = lookback_days
        self.cache = DataCache()

        self.lottery_df = self.cache.lottery_df
        self.target_preds = self.cache.get_predictions(target_date)
        if self.target_preds is None:
            raise FileNotFoundError(f"No predictions found for {target_date}")

        # Filter to quantile predictions only (exclude 'mean')
        self.target_q_preds = self.target_preds[
            self.target_preds['quantile'].astype(str) != 'mean'
        ].copy()

        # Build evaluation dates: recent days with BOTH predictions and lottery
        latest_lottery = self.lottery_df['date'].max()
        lottery_dates_set = set(self.lottery_df['date'])
        self.eval_dates: List[str] = []
        d = latest_lottery
        earliest = self.lottery_df['date'].min()
        while len(self.eval_dates) < lookback_days and d >= earliest:
            d_str = d.strftime('%Y-%m-%d')
            if d in lottery_dates_set and self.cache.get_predictions(d_str) is not None:
                self.eval_dates.append(d_str)
            d -= timedelta(days=1)
        self.eval_dates.reverse()

        # Also collect ALL evaluation dates (full period) for broad backtest
        self.all_eval_dates: List[str] = []
        d = latest_lottery
        while d >= earliest:
            d_str = d.strftime('%Y-%m-%d')
            if d in lottery_dates_set and self.cache.get_predictions(d_str) is not None:
                self.all_eval_dates.append(d_str)
            d -= timedelta(days=1)
        self.all_eval_dates.reverse()

        # Per-number score storage
        self.num_scores: Dict[int, Dict[str, float]] = {n: {} for n in range(1, 81)}
        self.excluded: Set[int] = set()
        self.soft_penalties: Dict[int, float] = {}

        # Results
        self.model_weights: Dict[Tuple[str, str], dict] = {}
        self.duplicates: Set[Tuple[str, str]] = set()
        self.positive_combos = 0
        self.total_combos = 0
        self.pools: Dict[int, List[int]] = {}
        self.strategy_pools: Dict[str, List[int]] = {}
        self.backtest_results: Dict[int, dict] = {}
        self.strategy_backtest: Dict[str, dict] = {}
        self.dow_name = ""
        self.dow_top: List[int] = []
        self.cooc_matrix: Optional[np.ndarray] = None

    # ── Phase 1: Performance-Weighted Model Voting ───────────────────────

    def phase1_performance_voting(self):
        """Weight = max(0, hit_rate - 0.25). Only positive-yield combos vote."""
        print("Phase 1: Performance-weighted model voting...")

        # Detect duplicate prediction sets across models on target date
        target_hashes: Dict[Tuple[str, str], frozenset] = {}
        for _, row in self.target_q_preds.iterrows():
            key = (row['model'], str(row['quantile']))
            h = frozenset(row['predicted_numbers'])
            for other_key, other_h in target_hashes.items():
                if h == other_h:
                    self.duplicates.add(key)
                    break
            target_hashes[key] = h

        if self.duplicates:
            dup_models = {k[0] for k in self.duplicates}
            print(f"  Deduped {len(self.duplicates)} duplicate combos from {dup_models}")

        # Compute hit rates for each model*quantile over evaluation period
        mq_hit_rates: Dict[Tuple[str, str], List[float]] = defaultdict(list)

        for date_str in self.eval_dates:
            preds_df = self.cache.get_predictions(date_str)
            if preds_df is None:
                continue
            lottery_row = self.lottery_df[self.lottery_df['date'] == pd.Timestamp(date_str)]
            if len(lottery_row) == 0:
                continue
            actual = lottery_row.iloc[0]['winning_numbers']

            for _, row in preds_df.iterrows():
                q = str(row['quantile'])
                if q == 'mean':
                    continue
                key = (row['model'], q)
                if key in self.duplicates:
                    continue
                predicted = row['predicted_numbers']
                if not predicted:
                    continue
                hit_rate = len(predicted & actual) / len(predicted)
                mq_hit_rates[key].append(hit_rate)

        # Compute weights
        for key, rates in mq_hit_rates.items():
            avg_rate = float(np.mean(rates))
            weight = max(0.0, avg_rate - RANDOM_PROB)
            self.model_weights[key] = {
                'avg_hit_rate': avg_rate,
                'weight': weight,
                'n_days': len(rates),
            }

        self.positive_combos = sum(1 for v in self.model_weights.values() if v['weight'] > 0)
        self.total_combos = len(self.model_weights)

        # Vote on target date predictions
        raw_scores: Dict[int, float] = defaultdict(float)
        total_weight = sum(v['weight'] for v in self.model_weights.values())

        for _, row in self.target_q_preds.iterrows():
            key = (row['model'], str(row['quantile']))
            if key in self.duplicates:
                continue
            w = self.model_weights.get(key, {}).get('weight', 0.0)
            if w <= 0:
                continue
            for num in row['predicted_numbers']:
                raw_scores[num] += w

        # Normalise to [0, 1]
        normed = _normalise_scores(dict(raw_scores))
        for num in range(1, 81):
            self.num_scores[num]['performance'] = normed.get(num, 0.0)

        print(f"  Positive-yield combos: {self.positive_combos}/{self.total_combos}")
        print(f"  Total weight: {total_weight:.4f}")

    # ── Phase 2: Historical Bias Calibration ─────────────────────────────

    def phase2_bias_calibration(self):
        """Compare model prediction frequency vs historical draw frequency."""
        print("Phase 2: Historical bias calibration...")

        # Historical draw frequency in R2 regime
        r2_draws = self.lottery_df[self.lottery_df['date'] >= R2_BREAKPOINT]
        hist_freq: Counter = Counter()
        for _, row in r2_draws.iterrows():
            hist_freq.update(row['winning_numbers'])
        total_r2 = len(r2_draws)
        hist_prob = {n: hist_freq.get(n, 0) / total_r2 if total_r2 > 0 else RANDOM_PROB
                     for n in range(1, 81)}

        # Model prediction frequency across eval period
        pred_freq: Counter = Counter()
        n_pred_sets = 0
        for date_str in self.eval_dates:
            preds_df = self.cache.get_predictions(date_str)
            if preds_df is None:
                continue
            for _, row in preds_df.iterrows():
                if str(row['quantile']) == 'mean':
                    continue
                pred_freq.update(row['predicted_numbers'])
                n_pred_sets += 1

        pred_prob = {n: pred_freq.get(n, 0) / n_pred_sets if n_pred_sets > 0 else RANDOM_PROB
                     for n in range(1, 81)}

        # Bias ratio: hist/pred > 1 = under-predicted (positive signal)
        raw_scores: Dict[int, float] = {}
        for num in range(1, 81):
            hp = hist_prob.get(num, 0)
            pp = pred_prob.get(num, 0)
            if pp > 0:
                ratio = hp / pp
            else:
                ratio = 2.0 if hp > 0 else 1.0
            # Map ratio to [0, 1]: ratio 0.5->0, 1.0->0.33, 1.5->0.67, 2.0->1.0
            raw_scores[num] = min(max((ratio - 0.5) / 1.5, 0.0), 1.0)

        for num in range(1, 81):
            self.num_scores[num]['bias'] = raw_scores[num]

        print(f"  R2 regime draws: {total_r2}")
        print(f"  Prediction sets analysed: {n_pred_sets}")

    # ── Phase 3: Temporal & Overdue Signals ──────────────────────────────

    def phase3_temporal_signals(self):
        """Absence Z-score + Sigmoid, R2 frequency, 7-day negative autocorrelation."""
        print("Phase 3: Temporal & overdue signals...")

        latest_date = self.lottery_df['date'].max()

        # Current absence streak for each number
        sorted_desc = self.lottery_df.sort_values('date', ascending=False)
        streaks: Dict[int, int] = {}
        for num in range(1, 81):
            streak = 0
            for _, row in sorted_desc.iterrows():
                if num in row['winning_numbers']:
                    break
                streak += 1
            streaks[num] = streak

        # Historical interval statistics (last 365 draws)
        recent_365 = self.lottery_df.tail(365).reset_index(drop=True)
        intervals: Dict[int, dict] = {}
        for num in range(1, 81):
            appearances = [idx for idx, (_, row) in enumerate(recent_365.iterrows())
                           if num in row['winning_numbers']]
            if len(appearances) >= 2:
                gaps = np.diff(appearances)
                intervals[num] = {'mean': float(np.mean(gaps)),
                                  'std': max(float(np.std(gaps)), 0.5)}
            else:
                intervals[num] = {'mean': 4.0, 'std': 1.0}

        # R2 regime frequency
        r2_draws = self.lottery_df[self.lottery_df['date'] >= R2_BREAKPOINT]
        r2_freq: Counter = Counter()
        for _, row in r2_draws.iterrows():
            r2_freq.update(row['winning_numbers'])
        r2_total = len(r2_draws)

        # 7-day lag: numbers drawn 7 days ago (negative autocorrelation -0.368)
        lag7_date = latest_date - timedelta(days=7)
        lag7_row = self.lottery_df[self.lottery_df['date'] == lag7_date]
        lag7_numbers: Set[int] = set()
        if len(lag7_row) > 0:
            lag7_numbers = lag7_row.iloc[0]['winning_numbers']

        raw: Dict[int, float] = {}
        for num in range(1, 81):
            z = (streaks[num] - intervals[num]['mean']) / intervals[num]['std']
            overdue_signal = _sigmoid(z)  # Higher Z = more overdue = higher score
            r2_signal = r2_freq.get(num, 0) / r2_total if r2_total > 0 else RANDOM_PROB
            lag_factor = 0.80 if num in lag7_numbers else 1.0

            raw[num] = (overdue_signal * 0.60 + r2_signal * 4.0 * 0.30) * lag_factor

        normed = _normalise_scores(raw)
        for num in range(1, 81):
            self.num_scores[num]['temporal'] = normed.get(num, 0.0)

        overdue_7 = sum(1 for s in streaks.values() if s >= 7)
        print(f"  Numbers overdue >=7 days: {overdue_7}")
        print(f"  R2 regime draws: {r2_total}")
        self._streaks = streaks

    # ── Phase 4: Date Feature Analysis ───────────────────────────────────

    def phase4_date_features(self):
        """Weekday, month-period, and holiday-proximity conditional frequencies."""
        print("Phase 4: Date feature analysis...")

        target_dow = self.target_date.weekday()  # 0=Mon
        dow_names = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
        self.dow_name = dow_names[target_dow]
        is_weekend = target_dow >= 5
        dom = self.target_date.day
        last_day = calendar.monthrange(self.target_date.year, self.target_date.month)[1]
        days_to_month_end = last_day - dom

        print(f"  Target: {self.target_date_str} ({self.dow_name}), weekend={is_weekend}")
        print(f"  Day of month: {dom}, days to month end: {days_to_month_end}")

        # Chinese New Year 2026: Feb 17 (approximate Spring Festival period Feb 14-20)
        spring_festival = pd.Timestamp('2026-02-17')
        days_to_holiday = abs((self.target_date - spring_festival).days)
        near_holiday = days_to_holiday <= 7
        if near_holiday:
            print(f"  Near Spring Festival ({spring_festival.date()}): {days_to_holiday} days away")

        # Per-number frequency on target weekday
        dow_draws = self.lottery_df[self.lottery_df['date'].dt.weekday == target_dow]
        dow_total = len(dow_draws)
        dow_freq: Counter = Counter()
        for _, row in dow_draws.iterrows():
            dow_freq.update(row['winning_numbers'])

        # Overall frequency
        all_total = len(self.lottery_df)
        all_freq: Counter = Counter()
        for _, row in self.lottery_df.iterrows():
            all_freq.update(row['winning_numbers'])

        # Month-period effect: first week / mid-month / last week
        is_month_end_period = days_to_month_end <= 5
        is_month_start_period = dom <= 5
        if is_month_end_period:
            period_draws = self.lottery_df[
                self.lottery_df['date'].apply(
                    lambda d: (calendar.monthrange(d.year, d.month)[1] - d.day) <= 5
                )
            ]
            period_label = "month_end"
        elif is_month_start_period:
            period_draws = self.lottery_df[self.lottery_df['date'].dt.day <= 5]
            period_label = "month_start"
        else:
            period_draws = self.lottery_df[
                (self.lottery_df['date'].dt.day > 5) &
                self.lottery_df['date'].apply(
                    lambda d: (calendar.monthrange(d.year, d.month)[1] - d.day) > 5
                )
            ]
            period_label = "mid_month"

        period_total = len(period_draws)
        period_freq: Counter = Counter()
        for _, row in period_draws.iterrows():
            period_freq.update(row['winning_numbers'])

        # Score: DOW relative advantage (70%) + period advantage (30%)
        raw: Dict[int, float] = {}
        for num in range(1, 81):
            dow_rate = dow_freq.get(num, 0) / dow_total if dow_total > 0 else RANDOM_PROB
            all_rate = all_freq.get(num, 0) / all_total if all_total > 0 else RANDOM_PROB
            per_rate = period_freq.get(num, 0) / period_total if period_total > 0 else RANDOM_PROB

            dow_adv = (dow_rate - all_rate) / all_rate if all_rate > 0 else 0
            per_adv = (per_rate - all_rate) / all_rate if all_rate > 0 else 0
            raw[num] = dow_adv * 0.70 + per_adv * 0.30

        normed = _normalise_scores(raw)
        for num in range(1, 81):
            self.num_scores[num]['date'] = normed.get(num, 0.0)

        # Store top weekday numbers for report
        self.dow_top = sorted(
            range(1, 81),
            key=lambda n: dow_freq.get(n, 0) / dow_total if dow_total > 0 else 0,
            reverse=True,
        )[:20]
        self._dow_total = dow_total
        self._period_label = period_label
        self._period_total = period_total

        print(f"  {self.dow_name} historical draws: {dow_total}")
        print(f"  Period ({period_label}): {period_total} draws")

    # ── Phase 5: Exclusion Filters ───────────────────────────────────────

    def phase5_exclusion_filters(self):
        """Hard exclusion + soft penalty."""
        print("Phase 5: Exclusion filters...")

        # Hard exclude: numbers not predicted by ANY model*quantile
        all_predicted: Set[int] = set()
        for _, row in self.target_q_preds.iterrows():
            all_predicted.update(row['predicted_numbers'])
        frozen = set(range(1, 81)) - all_predicted
        self.excluded.update(frozen)

        # Hard exclude: overheated (appeared in last 5 consecutive draws)
        last_5 = self.lottery_df.sort_values('date', ascending=False).head(5)
        consec_count: Counter = Counter()
        for _, row in last_5.iterrows():
            consec_count.update(row['winning_numbers'])
        overheated = {n for n, c in consec_count.items() if c >= 5}
        self.excluded.update(overheated)

        # Soft penalty: over-predicted numbers
        r2_draws = self.lottery_df[self.lottery_df['date'] >= R2_BREAKPOINT]
        r2_total = len(r2_draws)
        r2_freq: Counter = Counter()
        for _, row in r2_draws.iterrows():
            r2_freq.update(row['winning_numbers'])

        pred_freq: Counter = Counter()
        n_sets = 0
        for _, row in self.target_q_preds.iterrows():
            pred_freq.update(row['predicted_numbers'])
            n_sets += 1

        for num in range(1, 81):
            hp = r2_freq.get(num, 0) / r2_total if r2_total > 0 else RANDOM_PROB
            pp = pred_freq.get(num, 0) / n_sets if n_sets > 0 else RANDOM_PROB
            if pp > 3 * hp and hp > 0:
                self.soft_penalties[num] = 0.5  # 50% penalty
            elif num in OVER_PREDICTED:
                self.soft_penalties[num] = 0.85  # 15% penalty

        print(f"  Frozen (not predicted): {sorted(frozen) if frozen else 'none'}")
        print(f"  Overheated (5 consec): {sorted(overheated) if overheated else 'none'}")
        print(f"  Soft penalties: {len(self.soft_penalties)} numbers")

    # ── Phase 6: Co-occurrence Network Enhancement ───────────────────────

    def phase6_cooccurrence(self):
        """Co-occurrence enhancement for candidate numbers."""
        print("Phase 6: Co-occurrence network...")

        recent = self.lottery_df.tail(365)
        cooc = np.zeros((80, 80))
        for _, row in recent.iterrows():
            nums = sorted(row['winning_numbers'])
            for i in range(len(nums)):
                for j in range(i + 1, len(nums)):
                    cooc[nums[i] - 1][nums[j] - 1] += 1
                    cooc[nums[j] - 1][nums[i] - 1] += 1
        total = len(recent)
        if total > 0:
            cooc /= total
        self.cooc_matrix = cooc

        # Pre-compute composite before this phase for candidate selection
        composite_pre: Dict[int, float] = {}
        for num in range(1, 81):
            if num in self.excluded:
                continue
            s = self.num_scores[num]
            composite_pre[num] = (
                s.get('performance', 0) * W['performance'] +
                s.get('bias', 0) * W['bias'] +
                s.get('temporal', 0) * W['temporal'] +
                s.get('date', 0) * W['date']
            )

        top30 = sorted(composite_pre.keys(),
                        key=lambda n: composite_pre[n], reverse=True)[:30]
        top30_set = set(top30)

        raw: Dict[int, float] = {}
        for num in range(1, 81):
            if num in self.excluded:
                self.num_scores[num]['cooccurrence'] = 0.0
                continue
            cooc_vals = [cooc[num - 1][o - 1] for o in top30_set if o != num]
            raw[num] = float(np.mean(cooc_vals)) if cooc_vals else 0.0

        normed = _normalise_scores(raw)
        for num in range(1, 81):
            if num not in self.excluded:
                self.num_scores[num]['cooccurrence'] = normed.get(num, 0.0)

        print(f"  Co-occurrence matrix: {total} draws analysed")

    # ── Composite Score ──────────────────────────────────────────────────

    def compute_composite(self) -> Dict[int, float]:
        """Compute weighted composite score for all non-excluded numbers."""
        composite: Dict[int, float] = {}
        for num in range(1, 81):
            if num in self.excluded:
                continue
            s = self.num_scores[num]
            score = sum(s.get(k, 0.0) * w for k, w in W.items())
            penalty = self.soft_penalties.get(num, 1.0)
            composite[num] = score * penalty
        return composite

    # ── Phase 7: Pool Construction + Multi-Strategy Ensemble ─────────────

    def phase7_pool_construction(self):
        """Build pools using 4 strategies + ensemble voting."""
        print("Phase 7: Pool construction...")

        composite = self.compute_composite()

        # Strategy 1: Composite ranking (uses all phases)
        ranked_composite = sorted(composite.keys(),
                                   key=lambda n: composite[n], reverse=True)

        # Strategy 2: Performance-only ranking (Phase 1 only)
        perf_only = {n: self.num_scores[n].get('performance', 0.0)
                     for n in range(1, 81) if n not in self.excluded}
        ranked_perf = sorted(perf_only.keys(),
                              key=lambda n: perf_only[n], reverse=True)

        # Strategy 3: Bayesian posterior from recent draws
        bayes_scores = self._bayesian_strategy()
        ranked_bayes = sorted(bayes_scores.keys(),
                               key=lambda n: bayes_scores[n], reverse=True)

        # Strategy 4: Entropy-weighted (prediction consistency)
        entropy_scores = self._entropy_strategy()
        ranked_entropy = sorted(entropy_scores.keys(),
                                 key=lambda n: entropy_scores[n], reverse=True)

        # Build pools at each size
        for size in POOL_SIZES:
            s1 = set(ranked_composite[:size])
            s2 = set(ranked_perf[:size])
            s3 = set(ranked_bayes[:size])
            s4 = set(ranked_entropy[:size])

            self.strategy_pools[f'composite_{size}'] = sorted(s1)
            self.strategy_pools[f'performance_{size}'] = sorted(s2)
            self.strategy_pools[f'bayesian_{size}'] = sorted(s3)
            self.strategy_pools[f'entropy_{size}'] = sorted(s4)

            # Ensemble: numbers selected by >= 2 of 4 strategies
            vote_count: Counter = Counter()
            for s in [s1, s2, s3, s4]:
                vote_count.update(s)
            ensemble = {n for n, c in vote_count.items() if c >= 2}

            # Fill if too small
            if len(ensemble) < size:
                for n in ranked_composite:
                    if len(ensemble) >= size:
                        break
                    ensemble.add(n)
            # Trim if too large (keep highest composite scores)
            if len(ensemble) > size:
                ensemble = set(
                    sorted(ensemble, key=lambda n: composite.get(n, 0), reverse=True)[:size]
                )

            self.pools[size] = sorted(ensemble)

        for size in POOL_SIZES:
            print(f"  Pool-{size}: {self.pools[size]}")

    def _bayesian_strategy(self) -> Dict[int, float]:
        """Beta-Bernoulli posterior with exponential decay."""
        prior = {n: (1.0, 1.0) for n in range(1, 81)}
        decay = 0.95

        recent = self.lottery_df.tail(30)
        for _, row in recent.iterrows():
            actual = row['winning_numbers']
            new_prior = {}
            for num in range(1, 81):
                a, b = prior[num]
                a *= decay
                b *= decay
                if num in actual:
                    a += 1.0
                else:
                    b += 1.0
                new_prior[num] = (a, b)
            prior = new_prior

        scores = {}
        for num in range(1, 81):
            if num in self.excluded:
                continue
            a, b = prior[num]
            scores[num] = a / (a + b) if (a + b) > 0 else RANDOM_PROB
        return scores

    def _entropy_strategy(self) -> Dict[int, float]:
        """Prediction consistency: numbers predicted by many models score higher,
        weighted by cross-model and cross-quantile consistency."""
        models = self.target_q_preds['model'].unique()
        quantiles = [str(q) for q in self.target_q_preds['quantile'].unique()
                     if str(q) != 'mean']

        # Pre-build lookup: (model, quantile) -> set of numbers
        mq_nums: Dict[Tuple[str, str], Set[int]] = {}
        for _, row in self.target_q_preds.iterrows():
            key = (row['model'], str(row['quantile']))
            mq_nums[key] = row['predicted_numbers']

        n_combos = len(self.target_q_preds)
        scores: Dict[int, float] = {}

        for num in range(1, 81):
            if num in self.excluded:
                continue

            # Model consistency: fraction of each model's quantiles predicting num
            model_fracs = []
            for model in models:
                model_qs = [q for q in quantiles if (model, q) in mq_nums]
                if not model_qs:
                    continue
                count = sum(1 for q in model_qs if num in mq_nums.get((model, q), set()))
                model_fracs.append(count / len(model_qs))

            # Quantile consistency: fraction of models predicting num at each quantile
            q_fracs = []
            for q in quantiles:
                q_models = [m for m in models if (m, q) in mq_nums]
                if not q_models:
                    continue
                count = sum(1 for m in q_models if num in mq_nums.get((m, q), set()))
                q_fracs.append(count / len(q_models))

            # Overall frequency
            total_count = sum(1 for k, nums in mq_nums.items() if num in nums)
            freq_score = total_count / n_combos if n_combos > 0 else 0

            # Consistency = low variance across models/quantiles
            m_consistency = 1.0 - float(np.std(model_fracs)) if model_fracs else 0.0
            q_consistency = 1.0 - float(np.std(q_fracs)) if q_fracs else 0.0

            scores[num] = freq_score * 0.40 + m_consistency * 0.30 + q_consistency * 0.30

        return scores

    # ── Backtesting ──────────────────────────────────────────────────────

    def backtest(self):
        """Backtest pools against historical lottery data."""
        print("\nBacktesting...")

        lottery_lookup = {row['date']: row['winning_numbers']
                          for _, row in self.lottery_df.iterrows()}

        for size, pool in self.pools.items():
            pool_set = set(pool)

            # Recent window (eval_dates)
            daily_hits = []
            for date_str in self.eval_dates:
                ts = pd.Timestamp(date_str)
                if ts in lottery_lookup:
                    hits = len(pool_set & lottery_lookup[ts])
                    daily_hits.append(hits)

            avg_hits = float(np.mean(daily_hits)) if daily_hits else 0.0
            avg_rate = avg_hits / size if size > 0 else 0.0

            # R2 regime
            r2_hits = []
            for date_str in self.eval_dates:
                ts = pd.Timestamp(date_str)
                if ts >= R2_BREAKPOINT and ts in lottery_lookup:
                    hits = len(pool_set & lottery_lookup[ts])
                    r2_hits.append(hits)
            r2_avg = float(np.mean(r2_hits)) / size if r2_hits and size > 0 else 0.0

            # Full period
            full_hits = []
            for date_str in self.all_eval_dates:
                ts = pd.Timestamp(date_str)
                if ts in lottery_lookup:
                    hits = len(pool_set & lottery_lookup[ts])
                    full_hits.append(hits)
            full_avg = float(np.mean(full_hits)) / size if full_hits and size > 0 else 0.0

            self.backtest_results[size] = {
                'pool': pool,
                'avg_hits': avg_hits,
                'avg_rate': avg_rate,
                'r2_avg_rate': r2_avg,
                'full_avg_rate': full_avg,
                'daily_hits': daily_hits,
                'n_days': len(daily_hits),
                'r2_n_days': len(r2_hits),
                'full_n_days': len(full_hits),
                'improvement_pp': (avg_rate - RANDOM_PROB) * 100,
                'max_daily': max(daily_hits) if daily_hits else 0,
                'min_daily': min(daily_hits) if daily_hits else 0,
            }

            print(f"  Pool-{size}: {avg_rate:.1%} ({avg_hits:.1f}/day) "
                  f"R2={r2_avg:.1%} Full={full_avg:.1%} "
                  f"[{self.backtest_results[size]['min_daily']}-"
                  f"{self.backtest_results[size]['max_daily']}]")

        # Per-strategy backtest
        for key, pool in self.strategy_pools.items():
            pool_set = set(pool)
            size = int(key.rsplit('_', 1)[1])
            hits_list = []
            for date_str in self.eval_dates:
                ts = pd.Timestamp(date_str)
                if ts in lottery_lookup:
                    hits_list.append(len(pool_set & lottery_lookup[ts]))
            avg_rate = float(np.mean([h / size for h in hits_list])) if hits_list else 0.0
            self.strategy_backtest[key] = {
                'avg_rate': avg_rate,
                'avg_hits': float(np.mean(hits_list)) if hits_list else 0.0,
            }

    # ── Report Generation ────────────────────────────────────────────────

    def generate_report(self) -> str:
        """Generate Markdown report section."""
        print("\nGenerating report...")

        L = []
        L.append("\n---\n")
        L.append("## 14. Enhanced Multi-Dimensional Pool Optimizer v1.3.0")
        L.append("")
        L.append(f"*生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*")
        L.append(f"*目标日期: {self.target_date_str} ({self.dow_name})*")
        L.append(f"*回测窗口: {len(self.eval_dates)}天 "
                 f"({self.eval_dates[0]} ~ {self.eval_dates[-1]})*")
        L.append(f"*全量评估: {len(self.all_eval_dates)}天*")
        L.append("")

        # ── 14A: Model Performance Weight Table ──
        L.append("### 14A. 模型性能权重表")
        L.append("")
        L.append(f"正收益组合: **{self.positive_combos}/{self.total_combos}** "
                 f"({self.positive_combos / self.total_combos * 100:.0f}%)" if self.total_combos > 0 else "")
        L.append("")
        L.append("| 模型 | 分位 | 命中率 | 权重 | vs基准 | 评估天数 |")
        L.append("|------|------|--------|------|--------|---------|")

        sorted_mw = sorted(self.model_weights.items(),
                           key=lambda x: x[1]['weight'], reverse=True)
        for (model, quantile), info in sorted_mw[:25]:
            rate = info['avg_hit_rate']
            weight = info['weight']
            delta = (rate - RANDOM_PROB) * 100
            marker = "+" if delta > 0 else ""
            L.append(f"| {model} | {quantile} | {rate:.2%} | {weight:.4f} "
                     f"| {marker}{delta:.2f}pp | {info['n_days']} |")

        if self.duplicates:
            L.append("")
            L.append(f"*去重: {len(self.duplicates)} 个重复model*quantile组合已排除*")
        L.append("")

        # ── 14B: Top-30 Number Scores ──
        L.append("### 14B. 号码综合评分 Top-30")
        L.append("")
        composite = self.compute_composite()
        top30 = sorted(composite.keys(),
                        key=lambda n: composite[n], reverse=True)[:30]

        L.append("| # | 号码 | 综合分 | 性能 | 偏差 | 时序 | 日期 | 共现 | 惩罚 |")
        L.append("|---|------|--------|------|------|------|------|------|------|")
        for rank, num in enumerate(top30, 1):
            s = self.num_scores[num]
            penalty = self.soft_penalties.get(num, 1.0)
            L.append(
                f"| {rank} | **{num}** | {composite[num]:.4f} "
                f"| {s.get('performance', 0):.3f} "
                f"| {s.get('bias', 0):.3f} "
                f"| {s.get('temporal', 0):.3f} "
                f"| {s.get('date', 0):.3f} "
                f"| {s.get('cooccurrence', 0):.3f} "
                f"| {'x' + str(penalty) if penalty < 1.0 else '-'} |"
            )
        L.append("")

        # ── 14C: Date Feature Analysis ──
        L.append("### 14C. 日期特征分析")
        L.append("")
        L.append(f"- **目标日期**: {self.target_date_str} ({self.dow_name})")
        L.append(f"- **历史{self.dow_name}开奖**: {self._dow_total}期")
        is_weekend = self.target_date.weekday() >= 5
        L.append(f"- **工作日/周末**: {'周末' if is_weekend else '工作日'} "
                 f"(工作日平均高+2.7pp)")
        L.append(f"- **月份周期**: {self._period_label} ({self._period_total}期)")

        # Spring Festival proximity
        spring_festival = pd.Timestamp('2026-02-17')
        days_to_sf = abs((self.target_date - spring_festival).days)
        if days_to_sf <= 10:
            L.append(f"- **春节临近**: 距春节 {days_to_sf} 天 "
                     f"(可能影响开奖模式)")

        L.append(f"- **历史{self.dow_name}偏好号码 Top-20**: `{self.dow_top}`")
        L.append("")

        # ── 14D: Optimized Pools + Backtest ──
        L.append("### 14D. 优化号码池 & 回测表现")
        L.append("")
        L.append("| 池大小 | 平均命中 | 命中率 | R2命中率 | 全量命中率 | vs随机 | 提升 | 范围 |")
        L.append("|--------|---------|--------|---------|----------|-------|------|------|")
        for size in POOL_SIZES:
            bt = self.backtest_results[size]
            L.append(
                f"| {size} | {bt['avg_hits']:.1f}/{size} "
                f"| **{bt['avg_rate']:.2%}** "
                f"| {bt['r2_avg_rate']:.2%} "
                f"| {bt['full_avg_rate']:.2%} "
                f"| {RANDOM_PROB:.0%} "
                f"| **{bt['improvement_pp']:+.1f}pp** "
                f"| [{bt['min_daily']}-{bt['max_daily']}] |"
            )
        L.append("")

        # Full pool listing
        for size in POOL_SIZES:
            L.append(f"**Pool-{size}**: `{self.pools[size]}`")
        L.append("")

        # ── 14E: Multi-Strategy Comparison ──
        L.append("### 14E. 多策略集成对比")
        L.append("")
        L.append("| 策略 | 池大小 | 命中率 | 平均命中 |")
        L.append("|------|--------|--------|---------|")
        for size in POOL_SIZES:
            for strategy in ['composite', 'performance', 'bayesian', 'entropy']:
                key = f'{strategy}_{size}'
                bt = self.strategy_backtest.get(key, {})
                rate = bt.get('avg_rate', 0)
                hits = bt.get('avg_hits', 0)
                L.append(f"| {strategy} | {size} | {rate:.2%} | {hits:.1f} |")
            # Also show ensemble
            ebt = self.backtest_results.get(size, {})
            L.append(f"| **ensemble** | **{size}** | **{ebt.get('avg_rate', 0):.2%}** "
                     f"| **{ebt.get('avg_hits', 0):.1f}** |")
            L.append("|---|---|---|---|")
        L.append("")

        # Strategy agreement matrix for recommended pools
        L.append("**策略投票矩阵 (Pool-20)**:")
        L.append("")
        L.append("| 号码 | 综合 | 性能 | 贝叶斯 | 熵 | 票数 |")
        L.append("|------|------|------|--------|-----|------|")
        pool20 = set(self.pools.get(20, []))
        for num in sorted(pool20):
            in_comp = 'Y' if num in set(self.strategy_pools.get('composite_20', [])) else '-'
            in_perf = 'Y' if num in set(self.strategy_pools.get('performance_20', [])) else '-'
            in_bayes = 'Y' if num in set(self.strategy_pools.get('bayesian_20', [])) else '-'
            in_ent = 'Y' if num in set(self.strategy_pools.get('entropy_20', [])) else '-'
            votes = sum(1 for x in [in_comp, in_perf, in_bayes, in_ent] if x == 'Y')
            L.append(f"| {num} | {in_comp} | {in_perf} | {in_bayes} | {in_ent} | {votes}/4 |")
        L.append("")

        # ── 14F: Final Recommendation ──
        L.append(f"### 14F. {self.target_date_str} 最终推荐号码")
        L.append("")

        # Find pool with best hit rate
        best_size = max(self.backtest_results.keys(),
                        key=lambda s: self.backtest_results[s]['avg_rate'])
        best_bt = self.backtest_results[best_size]

        L.append(f"**最优密度池 (Pool-{best_size})**: `{self.pools[best_size]}`")
        L.append(f"- 回测命中率: **{best_bt['avg_rate']:.2%}** "
                 f"(vs 随机 {RANDOM_PROB:.0%})")
        L.append(f"- R2体制命中率: {best_bt['r2_avg_rate']:.2%}")
        L.append(f"- 全量回测: {best_bt['full_avg_rate']:.2%} "
                 f"({best_bt['full_n_days']}天)")
        L.append(f"- 提升: **{best_bt['improvement_pp']:+.1f}pp**")
        L.append("")

        L.append("#### 分层推荐")
        L.append("")
        L.append("| 层级 | 池大小 | 号码 | 命中率 | 用途 |")
        L.append("|------|--------|------|--------|------|")
        layer_labels = {10: ('核心', '高密度精选'),
                        15: ('扩展', '平衡选择'),
                        20: ('覆盖', '标准覆盖'),
                        25: ('宽覆盖', '宽网策略')}
        for size in POOL_SIZES:
            label, usage = layer_labels[size]
            bt = self.backtest_results[size]
            L.append(f"| {label} | {size} | `{self.pools[size]}` "
                     f"| {bt['avg_rate']:.2%} | {usage} |")
        L.append("")

        L.append("> **方法论**: 7阶段评分管线 (性能加权30% + 偏差校准20% + "
                 "时序信号25% + 日期特征10% + 共现网络10%) "
                 "-> 4策略集成 (综合/性能/贝叶斯/熵) -> >=2/4投票 -> 最终池")
        L.append("")
        L.append("> **免责声明**: 本工具仅供研究分析，不构成投注建议。"
                 "彩票为随机事件，历史表现不代表未来结果。")
        L.append("")
        L.append(f"*Enhanced Pool Optimizer v1.3.0 - "
                 f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*")

        report = '\n'.join(L)

        # Save standalone section
        output_path = FORECASTED_DIR / 'ENHANCED_POOL_SECTION.md'
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(report)
        print(f"  Report saved: {output_path}")

        return report

    # ── Main Run ─────────────────────────────────────────────────────────

    def run(self) -> str:
        """Execute all phases and generate results."""
        print("=" * 60)
        print("Enhanced Multi-Dimensional Pool Optimizer v1.3.0")
        print(f"Target: {self.target_date_str}")
        print(f"Eval: {len(self.eval_dates)} days "
              f"({self.eval_dates[0]} ~ {self.eval_dates[-1]})")
        print(f"Full: {len(self.all_eval_dates)} days")
        print("=" * 60)
        print()

        self.phase1_performance_voting()
        print()
        self.phase2_bias_calibration()
        print()
        self.phase3_temporal_signals()
        print()
        self.phase4_date_features()
        print()
        self.phase5_exclusion_filters()
        print()
        self.phase6_cooccurrence()
        print()
        self.phase7_pool_construction()
        self.backtest()
        report = self.generate_report()

        return report


# ── Main Entry Point ─────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description='Enhanced Multi-Dimensional Pool Optimizer v1.3.0'
    )
    parser.add_argument('--target-date', default='2026-02-11',
                        help='Target prediction date (YYYY-MM-DD)')
    parser.add_argument('--lookback', type=int, default=14,
                        help='Lookback days for performance evaluation')
    args = parser.parse_args()

    optimizer = EnhancedPoolOptimizer(args.target_date, args.lookback)
    report = optimizer.run()

    # Append to V3 report
    v3_path = FORECASTED_DIR / 'PREDICTION_ANALYSIS_REPORT_V3_ENHANCED.md'
    if v3_path.exists():
        with open(v3_path, 'a', encoding='utf-8') as f:
            f.write('\n' + report)
        print(f"\nAppended to V3 report: {v3_path}")

    print("\nDone!")
    return 0


if __name__ == '__main__':
    sys.exit(main())
