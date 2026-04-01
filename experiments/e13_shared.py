#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E13 共享基础设施 — 数据加载 + 统计工具包

提供:
  - load_all_grid_data(): 加载所有回测日期的WE 9×20矩阵 + 实际开奖
  - load_multi_model_grid_data(): 加载所有9模型的分位矩阵
  - cell_hit_series(): 单cell命中序列
  - compute_pool_stats(): 池子级统计 (命中率/p值/高命中日)
  - temporal_cv_3fold(): 3-fold 时间CV
  - walk_forward_validate(): Walk-Forward验证 (60/40)
  - bonferroni_threshold(): Bonferroni校正
"""

import sys
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
from scipy import stats as sp_stats

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from Tools.accuracy_first_engine import (
    load_data,
    get_actual,
    compute_exact_hit_p_value,
    PRED_DIR,
    BACKTEST_BASELINE_HIT_RATE as BASELINE,
)
from Tools.we_grid_picker import QUANTILES, _load_we_matrix
from kl8Forecasting.backtest_window import resolve_backtest_dates

# 使用全量回测窗口 (2025-08-16起, 9模型同质数据)
BACKTEST_START = "2025-08-16"

MODELS = [
    'WeightedEnsemble', 'TemporalFusionTransformer', 'DeepAR',
    'Chronos2SmallFineTuned', 'Chronos2', 'DirectTabular',
    'ChronosWithRegressor', 'RecursiveTabular', 'SeasonalNaive',
]


class GridDay(NamedTuple):
    date: str
    grid: np.ndarray     # shape (9, 20), int values 1-80
    actual: frozenset     # set of 20 drawn numbers
    hit_matrix: np.ndarray  # shape (9, 20), bool


class MultiModelGridDay(NamedTuple):
    date: str
    grids: dict           # {model_name: np.ndarray shape (9, 20)}
    actual: frozenset
    hit_matrices: dict    # {model_name: np.ndarray shape (9, 20) bool}


def _load_model_matrix(date_str: str, model_prefix: str) -> np.ndarray | None:
    """加载指定模型的9×20分位矩阵."""
    pf = PRED_DIR / date_str / "predictions.csv"
    if not pf.exists():
        return None

    preds = pd.read_csv(pf)
    model_rows = preds[preds['model'].str.contains(model_prefix)]
    if model_rows.empty:
        return None

    grid = np.zeros((9, 20), dtype=int)
    for _, row in model_rows.iterrows():
        q = str(row['quantile'])
        if q == 'mean' or q not in QUANTILES:
            continue
        qi = QUANTILES.index(q)
        for ci in range(20):
            v = row[f'number_{ci + 1}']
            if pd.notna(v):
                grid[qi, ci] = int(round(max(1, min(80, v))))
    return grid


def load_all_grid_data(dates: list[str] | None = None) -> list[GridDay]:
    """加载所有回测日期的WE 9×20矩阵 + 实际开奖."""
    df, target_cols = load_data()
    if dates is None:
        dates = resolve_backtest_dates(df, start_date=BACKTEST_START)

    results = []
    for date_str in dates:
        actual = get_actual(df, target_cols, date_str)
        we = _load_we_matrix(date_str)
        if actual is None or we is None:
            continue

        grid = np.zeros((9, 20), dtype=int)
        for qi, q in enumerate(QUANTILES):
            if q in we:
                for ci in range(20):
                    grid[qi, ci] = we[q][ci]

        hit_matrix = np.array(
            [[grid[qi, ci] in actual for ci in range(20)] for qi in range(9)],
            dtype=bool,
        )
        results.append(GridDay(
            date=date_str,
            grid=grid,
            actual=frozenset(actual),
            hit_matrix=hit_matrix,
        ))
    return results


def load_multi_model_grid_data(
    dates: list[str] | None = None,
) -> list[MultiModelGridDay]:
    """加载所有9模型的分位矩阵."""
    df, target_cols = load_data()
    if dates is None:
        dates = resolve_backtest_dates(df, start_date=BACKTEST_START)

    results = []
    for date_str in dates:
        actual = get_actual(df, target_cols, date_str)
        if actual is None:
            continue

        grids = {}
        hit_matrices = {}
        for model in MODELS:
            mat = _load_model_matrix(date_str, model)
            if mat is not None:
                grids[model] = mat
                hit_matrices[model] = np.array(
                    [[mat[qi, ci] in actual for ci in range(20)] for qi in range(9)],
                    dtype=bool,
                )

        if 'WeightedEnsemble' not in grids:
            continue

        results.append(MultiModelGridDay(
            date=date_str,
            grids=grids,
            actual=frozenset(actual),
            hit_matrices=hit_matrices,
        ))
    return results


def cell_hit_series(
    data: list[GridDay], qi: int, ci: int
) -> np.ndarray:
    """返回单cell的布尔命中序列."""
    return np.array([d.hit_matrix[qi, ci] for d in data], dtype=bool)


def compute_pool_stats(
    pool_per_day: list[set[int]],
    actual_per_day: list[frozenset],
) -> dict:
    """计算池子级统计: 命中率/p值/高命中日频率."""
    records = []
    high_hit_counts = {7: 0, 8: 0, 9: 0, 10: 0}
    for pool, actual in zip(pool_per_day, actual_per_day):
        if not pool:
            continue
        hits = len(pool & actual)
        prec = hits / len(pool) if pool else 0.0
        records.append({"pool": len(pool), "hits": hits, "prec": prec})
        for threshold in high_hit_counts:
            if hits >= threshold:
                high_hit_counts[threshold] += 1

    if not records:
        return {"hit_rate": 0.0, "p_value": 1.0, "n_days": 0}

    total_pool = sum(r["pool"] for r in records)
    total_hits = sum(r["hits"] for r in records)
    hit_rate = total_hits / total_pool if total_pool else 0.0
    avg_pool = np.mean([r["pool"] for r in records])
    avg_hits = np.mean([r["hits"] for r in records])
    p_value = compute_exact_hit_p_value(records)

    return {
        "hit_rate": hit_rate,
        "p_value": p_value,
        "n_days": len(records),
        "avg_pool": float(avg_pool),
        "avg_hits": float(avg_hits),
        "total_pool": total_pool,
        "total_hits": total_hits,
        "high_hit_days": high_hit_counts,
    }


def temporal_cv_3fold(
    data: list[GridDay],
    metric_fn,
) -> dict:
    """3-fold时间CV. metric_fn(data_subset) -> float (hit_rate)."""
    n = len(data)
    fold_size = n // 3
    folds = [
        data[:fold_size],
        data[fold_size:2 * fold_size],
        data[2 * fold_size:],
    ]

    fold_results = []
    for fold in folds:
        if len(fold) < 10:
            continue
        fold_results.append(metric_fn(fold))

    if not fold_results:
        return {"mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0, "folds": []}

    return {
        "mean": float(np.mean(fold_results)),
        "std": float(np.std(fold_results)),
        "min": float(np.min(fold_results)),
        "max": float(np.max(fold_results)),
        "folds": [float(x) for x in fold_results],
    }


def walk_forward_validate(
    data: list[GridDay],
    metric_fn,
    train_ratio: float = 0.6,
) -> dict:
    """Walk-Forward验证: 训练前60%, 测试后40%."""
    n = len(data)
    split = int(n * train_ratio)
    train_data = data[:split]
    test_data = data[split:]

    if len(train_data) < 10 or len(test_data) < 10:
        return {"train": 0.0, "test": 0.0, "drop": 0.0}

    train_metric = metric_fn(train_data)
    test_metric = metric_fn(test_data)

    return {
        "train": float(train_metric),
        "test": float(test_metric),
        "drop": float(train_metric - test_metric),
        "train_n": len(train_data),
        "test_n": len(test_data),
    }


def bonferroni_threshold(n_tests: int, alpha: float = 0.05) -> float:
    """Bonferroni校正后的显著性阈值."""
    return alpha / n_tests


def cell_hit_rate(data: list[GridDay], qi: int, ci: int) -> float:
    """单cell命中率."""
    series = cell_hit_series(data, qi, ci)
    return float(series.mean()) if len(series) > 0 else 0.0


def binomial_p_value(hits: int, trials: int, p0: float = 0.25) -> float:
    """二项检验上尾p值."""
    if trials == 0:
        return 1.0
    result = sp_stats.binomtest(hits, trials, p0, alternative='greater')
    return float(result.pvalue)


if __name__ == "__main__":
    print("E13 Shared Infrastructure — Loading data...")
    data = load_all_grid_data()
    print(f"  Loaded {len(data)} grid days")
    print(f"  Date range: {data[0].date} ~ {data[-1].date}")
    print(f"  Grid shape: {data[0].grid.shape}")
    avg_hits = np.mean([d.hit_matrix.sum() for d in data])
    print(f"  Avg cell hits per day: {avg_hits:.1f} / 180 = {avg_hits/180*100:.1f}%")
    print("  Infrastructure OK.")
