#!/usr/bin/env python3
"""
E1: 200天信号重校准实验
========================
用202天同质high_quality数据(9模型)重新校准所有CM/CQ信号。

步骤:
1. 扫描所有可能的CM_q{q}_ge{N}和CQ_{model}_ge{N}信号
2. 计算每个信号的命中率、p值、触发频率
3. 3-fold交叉验证筛选稳定信号
4. 权重网格搜索优化
5. 对比v5.0.0基线

用法:
  python experiments/e1_signal_recalibration.py
  python experiments/e1_signal_recalibration.py --min-models 9  # 仅用9模型日期
"""

import os
import sys
import json
import argparse
import pandas as pd
import numpy as np
from pathlib import Path
from collections import Counter, defaultdict
from itertools import combinations
from dataclasses import dataclass, field
from typing import Dict, List, Set, Tuple, Optional
from scipy import stats as sp_stats

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

DATA_FILE = PROJECT_ROOT / "Data" / "kl8_data.csv"
PRED_DIR = PROJECT_ROOT / "Forecasted" / "kl8"
OUTPUT_DIR = PROJECT_ROOT / "experiments" / "e1_signal_recalibration_results"

# Current v5.0.0 baseline signals for comparison
CURRENT_SIGNALS = {
    'CM_q0.6_ge8': +10.0,
    'CQ_RecursiveTabular_ge9': +2.8,
    'CM_q0.8_ge3': +0.4,
    'OVERDUE_ge8': +1.1,
    'HOT_ge4': -1.3,
}

MODEL_QUALITY = {
    'WeightedEnsemble': 1.3,
    'TemporalFusionTransformer': 1.21,
    'DeepAR': 1.12,
    'Chronos2SmallFineTuned': 1.04,
    'Chronos2': 0.95,
    'DirectTabular': 0.86,
    'ChronosWithRegressor': 0.78,
    'RecursiveTabular': 0.69,
    'SeasonalNaive': 0.6,
}


# ============================================================
# Data loading
# ============================================================

def load_draw_data() -> Tuple[pd.DataFrame, List[str]]:
    """Load actual draw data."""
    df = pd.read_csv(DATA_FILE)
    df['date'] = pd.to_datetime(df['date'])
    df = df.sort_values('date').reset_index(drop=True)
    target_cols = [f'num_{i}' for i in range(1, 21)]
    return df, target_cols


def get_actual_set(df: pd.DataFrame, target_cols: List[str], date_str: str) -> Optional[Set[int]]:
    """Get actual drawn numbers for a date."""
    row = df[df['date'] == date_str]
    if len(row) == 0:
        return None
    return set(int(row.iloc[0][c]) for c in target_cols)


def load_predictions(date_str: str) -> Optional[Dict]:
    """Load prediction data for a date."""
    pf = PRED_DIR / date_str / "predictions.csv"
    if not pf.exists():
        return None
    preds = pd.read_csv(pf)
    result = {}
    for _, row in preds.iterrows():
        model = row['model']
        q = str(row['quantile'])
        nums = set()
        for i in range(1, 21):
            v = row[f'number_{i}']
            if pd.notna(v):
                val = int(round(max(1, min(80, v))))
                if 1 <= val <= 80:
                    nums.add(val)
        if model not in result:
            result[model] = {}
        result[model][q] = nums
    return result


def count_models(date_str: str) -> int:
    """Count models in a prediction file."""
    pf = PRED_DIR / date_str / "predictions.csv"
    if not pf.exists():
        return 0
    preds = pd.read_csv(pf)
    return preds['model'].nunique()


def get_valid_dates(min_models: int = 9) -> List[str]:
    """Get all dates with predictions and actual data, sorted."""
    df, target_cols = load_draw_data()
    dates = []
    for d in sorted(PRED_DIR.iterdir()):
        if not d.is_dir() or not (d / 'predictions.csv').exists():
            continue
        date_str = d.name
        try:
            pd.Timestamp(date_str)
        except Exception:
            continue
        actual = get_actual_set(df, target_cols, date_str)
        if actual is None:
            continue
        n_models = count_models(date_str)
        if n_models >= min_models:
            dates.append(date_str)
    return sorted(dates)


# ============================================================
# Signal computation
# ============================================================

def compute_all_cm_signals(pred: Dict) -> Dict[str, Set[int]]:
    """Compute ALL cross-model signals: CM_q{q}_ge{N}."""
    signals = {}
    quantiles = set()
    for m in pred:
        quantiles.update(pred[m].keys())

    for q in sorted(quantiles):
        num_counter = Counter()
        n_models = 0
        for m in pred:
            if q in pred[m]:
                for n in pred[m][q]:
                    num_counter[n] += 1
                n_models += 1
        for threshold in range(2, n_models + 1):
            key = f"CM_q{q}_ge{threshold}"
            matched = frozenset(n for n, c in num_counter.items() if c >= threshold)
            if matched:
                signals[key] = set(matched)
    return signals


def compute_all_cq_signals(pred: Dict) -> Dict[str, Set[int]]:
    """Compute ALL cross-quantile signals: CQ_{model}_ge{N}."""
    signals = {}
    for model in pred:
        num_counter = Counter()
        n_q = len(pred[model])
        for q, nums in pred[model].items():
            for n in nums:
                num_counter[n] += 1
        for threshold in range(3, n_q + 1):
            key = f"CQ_{model}_ge{threshold}"
            matched = frozenset(n for n, c in num_counter.items() if c >= threshold)
            if matched:
                signals[key] = set(matched)
    return signals


def compute_stat_signals(df: pd.DataFrame, target_cols: List[str],
                         date_str: str) -> Dict[str, Set[int]]:
    """Compute statistical signals: OVERDUE_ge{N}, HOT_ge{N}, COLD_ge{N}."""
    train_df = df[df['date'] < pd.Timestamp(date_str)]
    if len(train_df) < 50:
        return {}

    signals = {}

    # Overdue (gap since last appearance)
    last_seen = {}
    for idx, (_, row) in enumerate(train_df.iterrows()):
        for c in target_cols:
            last_seen[int(row[c])] = idx
    total = len(train_df)

    for threshold in [5, 6, 7, 8, 10, 12, 15]:
        key = f"OVERDUE_ge{threshold}"
        matched = set()
        for n in range(1, 81):
            gap = total - 1 - last_seen.get(n, -1)
            if gap >= threshold:
                matched.add(n)
        if matched:
            signals[key] = matched

    # Hot (frequency in last 10 draws)
    recent_10 = train_df.tail(10)
    hot_counter = Counter()
    for _, row in recent_10.iterrows():
        for c in target_cols:
            hot_counter[int(row[c])] += 1

    for threshold in [3, 4, 5]:
        key = f"HOT_ge{threshold}"
        matched = {n for n, c in hot_counter.items() if c >= threshold}
        if matched:
            signals[key] = matched

    # Cold (0 appearances in last N draws)
    for window in [5, 10, 15]:
        recent = train_df.tail(window)
        seen_in_window = set()
        for _, row in recent.iterrows():
            for c in target_cols:
                seen_in_window.add(int(row[c]))
        cold = set(range(1, 81)) - seen_in_window
        if cold:
            signals[f"COLD{window}_not_seen"] = cold

    return signals


# ============================================================
# Signal evaluation
# ============================================================

@dataclass
class SignalRecord:
    """One day's record for a signal."""
    date: str
    pool_size: int
    hits: int
    precision: float


@dataclass
class SignalStats:
    """Aggregate stats for a signal."""
    name: str
    total_days: int
    active_days: int
    coverage: float
    avg_pool: float
    total_pool: int
    total_hits: int
    precision: float
    p_value: float
    lift_pp: float  # percentage points above 25%
    records: List[SignalRecord] = field(default_factory=list)


def compute_exact_p_value(records: List[SignalRecord]) -> float:
    """Exact upper-tail p-value via hypergeometric convolution."""
    active = [r for r in records if r.pool_size > 0]
    if not active:
        return 1.0

    total_hits = sum(r.hits for r in active)
    dist = np.array([1.0])
    for r in active:
        pool = int(r.pool_size)
        support = np.arange(0, pool + 1)
        pmf = sp_stats.hypergeom.pmf(support, 80, 20, pool)
        pmf = pmf / pmf.sum()
        dist = np.convolve(dist, pmf)

    return float(np.clip(dist[int(total_hits):].sum(), 0.0, 1.0))


def evaluate_signal(signal_name: str,
                    daily_data: List[Tuple[str, Optional[Set[int]], Optional[Set[int]]]],
                    total_eligible: int) -> Optional[SignalStats]:
    """Evaluate a signal across all days.

    daily_data: list of (date, actual_set, signal_set_or_None)
    """
    records = []
    for date_str, actual, signal_nums in daily_data:
        if actual is None or signal_nums is None or len(signal_nums) == 0:
            continue
        hits = len(actual & signal_nums)
        records.append(SignalRecord(
            date=date_str,
            pool_size=len(signal_nums),
            hits=hits,
            precision=hits / len(signal_nums),
        ))

    if len(records) < 10:  # minimum 10 active days
        return None

    total_pool = sum(r.pool_size for r in records)
    total_hits = sum(r.hits for r in records)
    precision = total_hits / total_pool if total_pool else 0.0
    p_value = compute_exact_p_value(records)

    return SignalStats(
        name=signal_name,
        total_days=total_eligible,
        active_days=len(records),
        coverage=len(records) / total_eligible if total_eligible else 0.0,
        avg_pool=total_pool / len(records) if records else 0.0,
        total_pool=total_pool,
        total_hits=total_hits,
        precision=precision,
        p_value=p_value,
        lift_pp=(precision - 0.25) * 100,
        records=records,
    )


# ============================================================
# Phase 1: Full signal scan
# ============================================================

def phase1_scan(dates: List[str], df: pd.DataFrame, target_cols: List[str]) -> Dict:
    """Scan ALL signals across all dates, return per-signal daily data."""
    print(f"\n{'='*60}")
    print(f"Phase 1: 全量信号扫描 ({len(dates)}天)")
    print(f"{'='*60}")

    # Collect all signal names first pass
    all_signal_daily = defaultdict(list)  # signal_name -> [(date, actual, signal_set)]
    signal_type_counts = Counter()

    for di, date_str in enumerate(dates):
        if di % 20 == 0:
            print(f"  [{di+1}/{len(dates)}] {date_str}...")

        actual = get_actual_set(df, target_cols, date_str)
        pred = load_predictions(date_str)
        if actual is None or pred is None:
            continue

        # CM signals
        cm_signals = compute_all_cm_signals(pred)
        for sig_name, sig_nums in cm_signals.items():
            all_signal_daily[sig_name].append((date_str, actual, sig_nums))
            signal_type_counts['CM'] += 1

        # CQ signals
        cq_signals = compute_all_cq_signals(pred)
        for sig_name, sig_nums in cq_signals.items():
            all_signal_daily[sig_name].append((date_str, actual, sig_nums))
            signal_type_counts['CQ'] += 1

        # Stat signals
        stat_signals = compute_stat_signals(df, target_cols, date_str)
        for sig_name, sig_nums in stat_signals.items():
            all_signal_daily[sig_name].append((date_str, actual, sig_nums))
            signal_type_counts['STAT'] += 1

    print(f"\n  信号种类: {len(all_signal_daily)}")
    print(f"  CM: {signal_type_counts['CM']}条记录, "
          f"CQ: {signal_type_counts['CQ']}条, "
          f"STAT: {signal_type_counts['STAT']}条")

    # Evaluate each signal
    results = {}
    for sig_name, daily_data in all_signal_daily.items():
        stats = evaluate_signal(sig_name, daily_data, len(dates))
        if stats is not None:
            results[sig_name] = stats

    # Sort by p-value
    sorted_results = sorted(results.values(), key=lambda s: s.p_value)

    print(f"\n  有效信号(≥10天触发): {len(results)}")
    print(f"\n  --- Top 30 信号 (按p值排序) ---")
    print(f"  {'信号名':<35} {'命中率':>7} {'lift':>7} {'p值':>10} {'天数':>5} {'均池':>6}")
    print(f"  {'-'*35} {'-'*7} {'-'*7} {'-'*10} {'-'*5} {'-'*6}")
    for s in sorted_results[:30]:
        sig = "***" if s.p_value < 0.001 else "**" if s.p_value < 0.01 else "*" if s.p_value < 0.05 else ""
        print(f"  {s.name:<35} {s.precision:>6.1%} {s.lift_pp:>+6.1f}pp "
              f"{s.p_value:>9.6f}{sig} {s.active_days:>5} {s.avg_pool:>5.1f}")

    return {
        'all_signal_daily': all_signal_daily,
        'results': results,
        'sorted': sorted_results,
    }


# ============================================================
# Phase 2: 3-fold cross-validation
# ============================================================

def phase2_crossval(dates: List[str], df: pd.DataFrame, target_cols: List[str],
                    candidates: List[SignalStats],
                    p_threshold: float = 0.05) -> List[Dict]:
    """3-fold cross-validation for candidate signals."""
    print(f"\n{'='*60}")
    print(f"Phase 2: 3-fold交叉验证 (候选信号: {len(candidates)})")
    print(f"{'='*60}")

    n = len(dates)
    fold_size = n // 3
    folds = [
        dates[:fold_size],
        dates[fold_size:2*fold_size],
        dates[2*fold_size:],
    ]
    print(f"  Fold sizes: {[len(f) for f in folds]}")
    print(f"  Fold ranges: {[f'{f[0]}~{f[-1]}' for f in folds]}")

    validated = []

    for si, candidate in enumerate(candidates):
        sig_name = candidate.name
        if si % 10 == 0:
            print(f"  [{si+1}/{len(candidates)}] {sig_name}...")

        fold_stats = []
        for fi, fold_dates in enumerate(folds):
            fold_set = set(fold_dates)
            # Re-collect signal data for this fold
            fold_daily = []
            for date_str in fold_dates:
                actual = get_actual_set(df, target_cols, date_str)
                pred = load_predictions(date_str)
                if actual is None or pred is None:
                    continue

                # Regenerate the specific signal for this date
                sig_nums = _regenerate_signal(sig_name, pred, df, target_cols, date_str)
                if sig_nums:
                    fold_daily.append((date_str, actual, sig_nums))

            fold_stat = evaluate_signal(sig_name, fold_daily, len(fold_dates))
            if fold_stat is not None:
                fold_stats.append({
                    'fold': fi,
                    'precision': fold_stat.precision,
                    'p_value': fold_stat.p_value,
                    'active_days': fold_stat.active_days,
                    'avg_pool': fold_stat.avg_pool,
                    'lift_pp': fold_stat.lift_pp,
                })

        if len(fold_stats) < 2:
            continue

        # Stability check: all folds > 25% AND at least 2 folds p < 0.1
        precisions = [f['precision'] for f in fold_stats]
        p_values = [f['p_value'] for f in fold_stats]
        min_prec = min(precisions)
        max_prec = max(precisions)
        mean_prec = np.mean(precisions)
        std_prec = np.std(precisions)
        folds_significant = sum(1 for p in p_values if p < 0.1)

        is_stable = (
            min_prec > 0.25  # all folds above baseline
            and folds_significant >= 2  # at least 2 folds marginally significant
            and std_prec < 0.08  # not too variable
        )

        entry = {
            'name': sig_name,
            'overall_precision': candidate.precision,
            'overall_p': candidate.p_value,
            'overall_lift': candidate.lift_pp,
            'active_days': candidate.active_days,
            'avg_pool': candidate.avg_pool,
            'fold_precisions': precisions,
            'fold_p_values': p_values,
            'mean_prec': mean_prec,
            'std_prec': std_prec,
            'min_prec': min_prec,
            'max_prec': max_prec,
            'folds_significant': folds_significant,
            'is_stable': is_stable,
            'fold_details': fold_stats,
        }
        validated.append(entry)

    # Sort by stability + mean precision
    validated.sort(key=lambda x: (-int(x['is_stable']), -x['mean_prec']))

    stable = [v for v in validated if v['is_stable']]
    print(f"\n  验证通过(稳定): {len(stable)}/{len(validated)}")
    print(f"\n  --- 稳定信号 (3-fold全>25%, ≥2-fold p<0.1, std<8%) ---")
    print(f"  {'信号名':<35} {'均值':>6} {'std':>5} {'min':>6} {'max':>6} "
          f"{'总p':>10} {'显著折':>5}")
    print(f"  {'-'*35} {'-'*6} {'-'*5} {'-'*6} {'-'*6} {'-'*10} {'-'*5}")
    for v in stable[:30]:
        sig = "***" if v['overall_p'] < 0.001 else "**" if v['overall_p'] < 0.01 else "*"
        print(f"  {v['name']:<35} {v['mean_prec']:>5.1%} {v['std_prec']:>4.1%} "
              f"{v['min_prec']:>5.1%} {v['max_prec']:>5.1%} "
              f"{v['overall_p']:>9.6f}{sig} {v['folds_significant']:>5}/3")

    return validated


def _regenerate_signal(sig_name: str, pred: Dict, df: pd.DataFrame,
                       target_cols: List[str], date_str: str) -> Optional[Set[int]]:
    """Regenerate a specific signal for a given date."""
    if sig_name.startswith("CM_"):
        cm_signals = compute_all_cm_signals(pred)
        return cm_signals.get(sig_name)
    elif sig_name.startswith("CQ_"):
        cq_signals = compute_all_cq_signals(pred)
        return cq_signals.get(sig_name)
    else:
        stat_signals = compute_stat_signals(df, target_cols, date_str)
        return stat_signals.get(sig_name)


# ============================================================
# Phase 3: Weight grid search
# ============================================================

def phase3_weight_search(dates: List[str], df: pd.DataFrame, target_cols: List[str],
                         stable_signals: List[Dict]) -> Dict:
    """Grid search for optimal signal weight combination.

    Uses the top stable signals to find the best weighting for the
    calibration layer of the hybrid scoring engine.
    """
    print(f"\n{'='*60}")
    print(f"Phase 3: 权重网格搜索 (信号数: {len(stable_signals)})")
    print(f"{'='*60}")

    if not stable_signals:
        print("  无稳定信号, 跳过")
        return {}

    # Limit to top 8 stable signals to keep search manageable
    top_signals = stable_signals[:8]
    print(f"  使用Top-{len(top_signals)}稳定信号:")
    for s in top_signals:
        print(f"    {s['name']}: {s['mean_prec']:.1%} (p={s['overall_p']:.6f})")

    # Pre-compute per-day signal memberships
    print(f"\n  预计算每日信号集合...")
    daily_signal_data = []  # list of (date, actual, {sig_name: set_of_nums})

    for di, date_str in enumerate(dates):
        actual = get_actual_set(df, target_cols, date_str)
        pred = load_predictions(date_str)
        if actual is None or pred is None:
            continue

        day_signals = {}
        for s in top_signals:
            sig_nums = _regenerate_signal(s['name'], pred, df, target_cols, date_str)
            if sig_nums:
                day_signals[s['name']] = sig_nums
        daily_signal_data.append((date_str, actual, day_signals))

    print(f"  有效天数: {len(daily_signal_data)}")

    # Grid search: try different weight combinations
    # For each signal, try weights: 0, 0.5, 1.0, 2.0, 5.0, 10.0
    weight_options = [0.0, 0.5, 1.0, 2.0, 5.0, 10.0]

    # With 8 signals × 6 weights = too many combos. Use greedy forward selection.
    print(f"\n  贪心前向搜索...")

    best_config = {}
    best_precision = 0.25

    for round_num in range(len(top_signals)):
        best_addition = None
        best_round_prec = best_precision

        for s in top_signals:
            if s['name'] in best_config:
                continue
            for w in [0.5, 1.0, 2.0, 5.0, 10.0]:
                trial = dict(best_config)
                trial[s['name']] = w

                # Evaluate this configuration
                prec = _evaluate_weight_config(trial, daily_signal_data)
                if prec > best_round_prec:
                    best_round_prec = prec
                    best_addition = (s['name'], w)

        if best_addition is None:
            break
        best_config[best_addition[0]] = best_addition[1]
        best_precision = best_round_prec
        print(f"  Round {round_num+1}: +{best_addition[0]}={best_addition[1]} "
              f"→ Top-5={best_precision:.1%}")

    # Fine-tune weights for the selected signals
    print(f"\n  微调权重...")
    fine_weights = [0.1, 0.3, 0.5, 0.8, 1.0, 1.5, 2.0, 3.0, 5.0, 8.0, 10.0, 15.0]
    best_fine_prec = best_precision

    for sig_name in list(best_config.keys()):
        for w in fine_weights:
            trial = dict(best_config)
            trial[sig_name] = w
            prec = _evaluate_weight_config(trial, daily_signal_data)
            if prec > best_fine_prec:
                best_fine_prec = prec
                best_config[sig_name] = w

    print(f"\n  最终配置 (Top-5精度={best_fine_prec:.1%}):")
    for sig, w in sorted(best_config.items(), key=lambda x: -x[1]):
        print(f"    {sig}: {w}")

    # Cross-validate the final config
    print(f"\n  交叉验证最终配置...")
    n = len(daily_signal_data)
    fold_size = n // 3
    cv_precs = []
    for fi in range(3):
        start = fi * fold_size
        end = start + fold_size if fi < 2 else n
        fold_data = daily_signal_data[start:end]
        fold_prec = _evaluate_weight_config(best_config, fold_data)
        cv_precs.append(fold_prec)
        print(f"    Fold {fi+1}: Top-5={fold_prec:.1%}")

    print(f"    Mean: {np.mean(cv_precs):.1%} ± {np.std(cv_precs):.1%}")

    return {
        'config': best_config,
        'overall_precision': best_fine_prec,
        'cv_precisions': cv_precs,
        'cv_mean': float(np.mean(cv_precs)),
        'cv_std': float(np.std(cv_precs)),
    }


def _evaluate_weight_config(config: Dict[str, float],
                            daily_data: List[Tuple]) -> float:
    """Evaluate a weight config by computing Top-5 precision."""
    total_pool = 0
    total_hits = 0

    for date_str, actual, day_signals in daily_data:
        # Score each number
        scores = defaultdict(float)
        for sig_name, weight in config.items():
            sig_nums = day_signals.get(sig_name, set())
            for n in sig_nums:
                scores[n] += weight

        if not scores:
            continue

        # Top-5 by score
        top5 = sorted(scores.items(), key=lambda x: -x[1])[:5]
        top5_nums = set(n for n, _ in top5)

        total_pool += len(top5_nums)
        total_hits += len(actual & top5_nums)

    return total_hits / total_pool if total_pool else 0.0


# ============================================================
# Phase 4: Comparison with v5.0.0 baseline
# ============================================================

def phase4_compare(dates: List[str], df: pd.DataFrame, target_cols: List[str],
                   new_config: Dict, scan_results: Dict) -> Dict:
    """Compare new signal config with v5.0.0 baseline."""
    print(f"\n{'='*60}")
    print(f"Phase 4: 对比v5.0.0基线")
    print(f"{'='*60}")

    # Evaluate current signals
    print(f"\n  当前v5.0.0信号:")
    for sig, w in CURRENT_SIGNALS.items():
        stats = scan_results['results'].get(sig)
        if stats:
            print(f"    {sig}: {stats.precision:.1%} (p={stats.p_value:.6f}), "
                  f"活跃{stats.active_days}天, 均池{stats.avg_pool:.1f}")
        else:
            print(f"    {sig}: 未在扫描中找到")

    # New signals
    print(f"\n  新配置信号:")
    new_signals = new_config.get('config', {})
    for sig, w in sorted(new_signals.items(), key=lambda x: -x[1]):
        stats = scan_results['results'].get(sig)
        if stats:
            print(f"    {sig}={w}: {stats.precision:.1%} (p={stats.p_value:.6f}), "
                  f"活跃{stats.active_days}天, 均池{stats.avg_pool:.1f}")

    comparison = {
        'v500_signals': dict(CURRENT_SIGNALS),
        'new_signals': new_signals,
        'new_cv_mean': new_config.get('cv_mean', 0),
        'new_cv_std': new_config.get('cv_std', 0),
    }

    return comparison


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser(description='E1: 信号重校准实验')
    parser.add_argument('--min-models', type=int, default=9,
                        help='最小模型数(默认9)')
    parser.add_argument('--p-threshold', type=float, default=0.05,
                        help='Phase 1 p值阈值(默认0.05)')
    args = parser.parse_args()

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Load data
    df, target_cols = load_draw_data()
    dates = get_valid_dates(min_models=args.min_models)
    print(f"数据概览:")
    print(f"  总开奖数据: {len(df)}期")
    print(f"  有效预测日: {len(dates)} ({dates[0]} ~ {dates[-1]})")
    print(f"  最小模型数: {args.min_models}")

    # Phase 1: Full scan
    scan = phase1_scan(dates, df, target_cols)

    # Filter candidates for Phase 2: p < threshold
    candidates = [s for s in scan['sorted'] if s.p_value < args.p_threshold]
    print(f"\n  Phase 2候选 (p<{args.p_threshold}): {len(candidates)}")

    # Phase 2: Cross-validation
    validated = phase2_crossval(dates, df, target_cols, candidates, args.p_threshold)
    stable = [v for v in validated if v['is_stable']]

    # Phase 3: Weight search
    weight_result = phase3_weight_search(dates, df, target_cols, stable)

    # Phase 4: Compare
    comparison = phase4_compare(dates, df, target_cols, weight_result, scan)

    # Save results
    output = {
        'meta': {
            'dates': len(dates),
            'date_range': f"{dates[0]} ~ {dates[-1]}",
            'min_models': args.min_models,
            'p_threshold': args.p_threshold,
        },
        'phase1_top30': [
            {
                'name': s.name,
                'precision': round(s.precision, 4),
                'p_value': round(s.p_value, 6),
                'lift_pp': round(s.lift_pp, 2),
                'active_days': s.active_days,
                'avg_pool': round(s.avg_pool, 1),
            }
            for s in scan['sorted'][:30]
        ],
        'phase2_stable': [
            {
                'name': v['name'],
                'mean_prec': round(v['mean_prec'], 4),
                'std_prec': round(v['std_prec'], 4),
                'min_prec': round(v['min_prec'], 4),
                'max_prec': round(v['max_prec'], 4),
                'overall_p': round(v['overall_p'], 6),
                'folds_significant': v['folds_significant'],
                'fold_precisions': [round(p, 4) for p in v['fold_precisions']],
                'fold_p_values': [round(p, 6) for p in v['fold_p_values']],
            }
            for v in stable
        ],
        'phase3_config': weight_result,
        'phase4_comparison': comparison,
    }

    output_file = OUTPUT_DIR / "recalibration_results.json"
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(output, f, ensure_ascii=False, indent=2, default=str)
    print(f"\n结果已保存: {output_file}")

    # Also save human-readable summary
    summary_file = OUTPUT_DIR / "RESULTS.md"
    _write_summary(summary_file, output, scan, stable, weight_result, comparison)
    print(f"摘要已保存: {summary_file}")


def _write_summary(path: Path, output: Dict, scan: Dict,
                   stable: List[Dict], weight_result: Dict, comparison: Dict):
    """Write human-readable markdown summary."""
    lines = [
        "# E1: 200天信号重校准结果",
        "",
        f"日期: {pd.Timestamp.now().strftime('%Y-%m-%d')}",
        f"数据: {output['meta']['dates']}天 ({output['meta']['date_range']})",
        "",
        "## Phase 1: 全量扫描 Top 30",
        "",
        "| 信号名 | 命中率 | lift | p值 | 天数 | 均池 |",
        "|--------|--------|------|-----|------|------|",
    ]
    for s in output['phase1_top30']:
        sig = "***" if s['p_value'] < 0.001 else "**" if s['p_value'] < 0.01 else "*"
        lines.append(f"| {s['name']} | {s['precision']:.1%} | {s['lift_pp']:+.1f}pp | "
                     f"{s['p_value']:.6f}{sig} | {s['active_days']} | {s['avg_pool']:.1f} |")

    lines += [
        "",
        "## Phase 2: 3-fold交叉验证 (稳定信号)",
        "",
        "| 信号名 | 均值 | std | min | max | 总p | 显著折 |",
        "|--------|------|-----|-----|-----|-----|--------|",
    ]
    for v in output['phase2_stable']:
        lines.append(f"| {v['name']} | {v['mean_prec']:.1%} | {v['std_prec']:.1%} | "
                     f"{v['min_prec']:.1%} | {v['max_prec']:.1%} | "
                     f"{v['overall_p']:.6f} | {v['folds_significant']}/3 |")

    if weight_result:
        config = weight_result.get('config', {})
        lines += [
            "",
            "## Phase 3: 最优权重配置",
            "",
        ]
        for sig, w in sorted(config.items(), key=lambda x: -x[1]):
            lines.append(f"- `{sig}`: {w}")
        cv_mean = weight_result.get('cv_mean', 0)
        cv_std = weight_result.get('cv_std', 0)
        lines.append(f"\n3-fold CV: {cv_mean:.1%} ± {cv_std:.1%}")

    lines += [
        "",
        "## Phase 4: 对比v5.0.0",
        "",
        "### 当前配置 (v5.0.0)",
        "",
    ]
    for sig, w in CURRENT_SIGNALS.items():
        lines.append(f"- `{sig}`: {w}")

    lines += [
        "",
        "### 新配置",
        "",
    ]
    new_sigs = comparison.get('new_signals', {})
    for sig, w in sorted(new_sigs.items(), key=lambda x: -x[1]):
        lines.append(f"- `{sig}`: {w}")

    lines.append("")

    with open(path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))


if __name__ == '__main__':
    main()
