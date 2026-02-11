#!/usr/bin/env python
# -*- coding: utf-8 -*-
# @Time    : 2026-02-01
# @Author  : AI Assistant
# @File    : kl8_dynamic_backtest_report.py
# @Description: 15天滚动回测 + 量化分位组合评估 + proper scoring + 校准分析

from __future__ import annotations

import argparse
import os
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

try:
    from kl8Forecasting.method_metrics import build_we_baseline_pool, full_hit_flag
except ModuleNotFoundError:
    from method_metrics import build_we_baseline_pool, full_hit_flag

try:
    from kl8Forecasting.k2_optimizer import (
        cold_gap_penalty,
        filter_union_pool,
        over_hot_penalty,
        streak_penalty,
    )
except ModuleNotFoundError:
    from k2_optimizer import cold_gap_penalty, filter_union_pool, over_hot_penalty, streak_penalty

try:
    from kl8Forecasting.pareto_utils import pareto_front
except ModuleNotFoundError:
    from pareto_utils import pareto_front

try:
    from kl8Forecasting.audit_utils import chi_square_pvalue, lag1_autocorr, runs_test_pvalue
except ModuleNotFoundError:
    from audit_utils import chi_square_pvalue, lag1_autocorr, runs_test_pvalue

try:
    from kl8Forecasting.dynamic_prob import update_beta_probs
except ModuleNotFoundError:
    from dynamic_prob import update_beta_probs


NUMBER_COLS = [f"number_{i}" for i in range(1, 21)]
ACTUAL_COLS = [f"num_{i}" for i in range(1, 21)]


def _parse_date(value: str) -> datetime:
    return datetime.strptime(value, "%Y-%m-%d")


def _normalize_quantile(label: Any) -> str:
    if isinstance(label, str):
        label = label.strip()
        if label == "":
            return ""
        if label.lower() == "mean":
            return "mean"
    try:
        val = float(label)
    except (TypeError, ValueError):
        return str(label)
    if val.is_integer():
        return str(int(val))
    return str(val).rstrip("0").rstrip(".")


def _quantile_value(label: str) -> float | None:
    if label == "mean":
        return 0.5
    try:
        return float(label)
    except (TypeError, ValueError):
        return None


def _pinball_loss(y: float, y_hat: float, q: float) -> float:
    diff = y - y_hat
    return max(q * diff, (q - 1) * diff)


def _row_numbers(row: pd.Series) -> list[int]:
    nums = []
    for col in NUMBER_COLS:
        val = row.get(col)
        if pd.isna(val):
            continue
        try:
            num = int(round(float(val)))
        except (TypeError, ValueError):
            continue
        if 1 <= num <= 80:
            nums.append(num)
    return nums


def _load_actuals(data_path: Path) -> tuple[pd.DataFrame, dict[datetime.date, set[int]], dict[datetime.date, list[int]]]:
    df = pd.read_csv(data_path)
    df["date"] = pd.to_datetime(df["date"]).dt.date
    for col in ACTUAL_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    actual_sets: dict[datetime.date, set[int]] = {}
    actual_values: dict[datetime.date, list[int]] = {}
    for _, row in df.iterrows():
        date = row["date"]
        vals = [int(row[col]) for col in ACTUAL_COLS if pd.notna(row[col])]
        actual_sets[date] = set(vals)
        actual_values[date] = vals
    return df, actual_sets, actual_values


def _collect_prediction_dates(pred_base: Path) -> dict[datetime.date, Path]:
    date_map: dict[datetime.date, Path] = {}
    if not pred_base.exists():
        return date_map
    for item in pred_base.iterdir():
        if not item.is_dir():
            continue
        try:
            date_val = datetime.strptime(item.name, "%Y-%m-%d").date()
        except ValueError:
            continue
        pred_file = item / "predictions.csv"
        if pred_file.exists():
            date_map[date_val] = pred_file
    return date_map


def _load_predictions(pred_path: Path) -> pd.DataFrame:
    df = pd.read_csv(pred_path)
    df["quantile"] = df["quantile"].apply(_normalize_quantile)
    return df


def _compute_quantile_metrics(rows: list[tuple[datetime.date, pd.Series]], actual_sets: dict, actual_values: dict) -> dict[str, dict[str, float]]:
    stats: dict[str, dict[str, float]] = defaultdict(lambda: {
        "hits_sum": 0.0,
        "hits_count": 0,
        "pinball_sum": 0.0,
        "pinball_count": 0,
        "calib_hits": 0,
        "calib_total": 0,
    })

    for date, row in rows:
        q_label = _normalize_quantile(row["quantile"])
        q_val = _quantile_value(q_label)
        if date not in actual_sets:
            continue
        actual_set = actual_sets[date]
        actual_vals = actual_values[date]
        if len(actual_vals) < len(ACTUAL_COLS):
            continue

        pred_vals = [row.get(col) for col in NUMBER_COLS]
        pred_nums = _row_numbers(row)
        hits = len(set(pred_nums) & actual_set)

        stats[q_label]["hits_sum"] += hits
        stats[q_label]["hits_count"] += 1

        if q_val is not None:
            losses = []
            calib_hits = 0
            for idx, col in enumerate(NUMBER_COLS):
                if idx >= len(actual_vals):
                    continue
                y_true = float(actual_vals[idx])
                y_pred = row.get(col)
                if pd.isna(y_pred):
                    continue
                y_pred = float(y_pred)
                losses.append(_pinball_loss(y_true, y_pred, q_val))
                calib_hits += int(y_true <= y_pred)
            if losses:
                stats[q_label]["pinball_sum"] += float(np.mean(losses))
                stats[q_label]["pinball_count"] += 1
                stats[q_label]["calib_hits"] += calib_hits
                stats[q_label]["calib_total"] += len(losses)

    metrics: dict[str, dict[str, float]] = {}
    for q_label, data in stats.items():
        hits_avg = data["hits_sum"] / data["hits_count"] if data["hits_count"] else 0.0
        pinball_avg = data["pinball_sum"] / data["pinball_count"] if data["pinball_count"] else 0.0
        calib_rate = data["calib_hits"] / data["calib_total"] if data["calib_total"] else 0.0
        q_val = _quantile_value(q_label)
        calib_error = abs(calib_rate - q_val) if q_val is not None else 0.0
        metrics[q_label] = {
            "avg_hits": hits_avg,
            "avg_pinball": pinball_avg,
            "calib_rate": calib_rate,
            "calib_error": calib_error,
        }
    return metrics


def _normalize_scores(values: dict[str, float], reverse: bool = False) -> dict[str, float]:
    if not values:
        return {}
    vals = list(values.values())
    v_min, v_max = min(vals), max(vals)
    if v_max == v_min:
        return {k: 1.0 for k in values}
    normalized = {k: (v - v_min) / (v_max - v_min) for k, v in values.items()}
    if reverse:
        return {k: 1.0 - v for k, v in normalized.items()}
    return normalized


def _normalize_simple(values: dict[int, float]) -> dict[int, float]:
    if not values:
        return {}
    vals = list(values.values())
    v_min, v_max = min(vals), max(vals)
    if v_max == v_min:
        return {k: 1.0 for k in values}
    return {k: (v - v_min) / (v_max - v_min) for k, v in values.items()}


def _count_numbers(df: pd.DataFrame) -> Counter:
    values = df[ACTUAL_COLS].values.ravel()
    nums = []
    for v in values:
        if pd.isna(v):
            continue
        try:
            num = int(v)
        except (TypeError, ValueError):
            continue
        if 1 <= num <= 80:
            nums.append(num)
    return Counter(nums)


def _recent_frequency(history_df: pd.DataFrame, window: int) -> tuple[Counter, int]:
    if history_df.empty:
        return Counter(), 0
    if window <= 0:
        window = len(history_df)
    window = min(window, len(history_df))
    recent_df = history_df.tail(window)
    return _count_numbers(recent_df), window


def _cooccurrence_scores(history_df: pd.DataFrame, window: int) -> Counter:
    if history_df.empty:
        return Counter()
    if window <= 0:
        window = len(history_df)
    window = min(window, len(history_df))
    recent_df = history_df.tail(window)
    pair_counter = Counter()
    for _, row in recent_df.iterrows():
        nums = sorted({int(row[col]) for col in ACTUAL_COLS if pd.notna(row[col])})
        for i in range(len(nums)):
            for j in range(i + 1, len(nums)):
                pair_counter[(nums[i], nums[j])] += 1
    return pair_counter


def _last_hit_gap(history_df: pd.DataFrame) -> dict[int, int]:
    gaps = {num: len(history_df) + 1 for num in range(1, 81)}
    if history_df.empty:
        return gaps
    for idx, (_, row) in enumerate(history_df.iloc[::-1].iterrows(), start=1):
        nums = {int(row[col]) for col in ACTUAL_COLS if pd.notna(row[col])}
        for num in nums:
            if gaps[num] == len(history_df) + 1:
                gaps[num] = idx
    return gaps


def _max_streaks(history_df: pd.DataFrame, window: int) -> dict[int, int]:
    if history_df.empty:
        return {num: 0 for num in range(1, 81)}
    if window <= 0:
        window = len(history_df)
    window = min(window, len(history_df))
    recent_df = history_df.tail(window)
    current = {num: 0 for num in range(1, 81)}
    max_streak = {num: 0 for num in range(1, 81)}
    for _, row in recent_df.iterrows():
        nums = {int(row[col]) for col in ACTUAL_COLS if pd.notna(row[col])}
        for num in range(1, 81):
            if num in nums:
                current[num] += 1
                if current[num] > max_streak[num]:
                    max_streak[num] = current[num]
            else:
                current[num] = 0
    return max_streak


def _parse_int_list(value: str) -> list[int]:
    return [int(x.strip()) for x in value.split(",") if x.strip()]


def _parse_float_list(value: str) -> list[float]:
    return [float(x.strip()) for x in value.split(",") if x.strip()]


def _build_filtered_set(
    union_set: set[int],
    core_set: set[int],
    support_norm: dict[int, float],
    support_count: dict[int, int],
    momentum_norm: dict[int, float],
    momentum_raw: dict[int, float],
    cooccur_norm: dict[int, float],
    cooccur_raw: dict[int, float],
    support_weight: float,
    momentum_weight: float,
    cooccur_weight: float,
    filtered_size: int,
    support_min: int,
    momentum_min: float,
    cooccur_min: float,
    strict: bool = False,
    include_core: bool = True,
) -> set[int]:
    if filtered_size <= 0 or not union_set:
        return set()

    scores = {}
    for num in union_set:
        scores[num] = (
            support_weight * support_norm.get(num, 0.0)
            + momentum_weight * momentum_norm.get(num, 0.0)
            + cooccur_weight * cooccur_norm.get(num, 0.0)
        )

    ordered = sorted(scores.items(), key=lambda x: -x[1])
    result: list[int] = []
    seen: set[int] = set()

    if core_set and include_core:
        for num, _ in ordered:
            if num in core_set:
                result.append(num)
                seen.add(num)
                if len(result) >= filtered_size:
                    return set(result)

    filtered_candidates = []
    for num, _ in ordered:
        if num in seen:
            continue
        if support_min > 0 and support_count.get(num, 0) < support_min:
            continue
        if momentum_min > -1 and momentum_raw.get(num, 0.0) < momentum_min:
            continue
        if cooccur_min > -1 and cooccur_raw.get(num, 0.0) < cooccur_min:
            continue
        filtered_candidates.append(num)
        if len(result) + len(filtered_candidates) >= filtered_size:
            break

    for num in filtered_candidates:
        if len(result) >= filtered_size:
            break
        result.append(num)
        seen.add(num)

    if strict:
        return set(result)

    if len(result) < filtered_size:
        for num, _ in ordered:
            if num in seen:
                continue
            result.append(num)
            seen.add(num)
            if len(result) >= filtered_size:
                break

    return set(result)


def _compute_quantile_weights(metrics: dict[str, dict[str, float]], bias: float = 0.05) -> tuple[dict[str, float], pd.DataFrame]:
    hits = {k: v["avg_hits"] / 20.0 for k, v in metrics.items()}
    pinball = {k: v["avg_pinball"] for k, v in metrics.items()}
    calib = {k: v["calib_error"] for k, v in metrics.items()}

    hits_norm = _normalize_scores(hits, reverse=False)
    pinball_norm = _normalize_scores(pinball, reverse=True)
    calib_norm = _normalize_scores(calib, reverse=True)

    scores: dict[str, float] = {}
    for q_label in metrics:
        score = 0.5 * hits_norm.get(q_label, 0.0) + 0.3 * pinball_norm.get(q_label, 0.0) + 0.2 * calib_norm.get(q_label, 0.0)
        if q_label in {"0.2", "0.8"}:
            score *= (1.0 + bias)
        scores[q_label] = score

    total = sum(scores.values())
    if total <= 0:
        weights = {k: 1.0 / len(scores) for k in scores}
    else:
        weights = {k: v / total for k, v in scores.items()}

    rows = []
    for q_label, metric in metrics.items():
        rows.append({
            "quantile": q_label,
            "avg_hits": metric["avg_hits"],
            "avg_pinball": metric["avg_pinball"],
            "calib_rate": metric["calib_rate"],
            "calib_error": metric["calib_error"],
            "score": scores.get(q_label, 0.0),
            "weight": weights.get(q_label, 0.0),
        })
    weights_df = pd.DataFrame(rows).sort_values("weight", ascending=False)
    return weights, weights_df


def _build_method_pools(we_rows_by_q: dict[str, pd.Series], quantile_weights: dict[str, float], top_k: int = 4, consensus_min: int = 3) -> dict[str, set[int]]:
    score_counter = Counter()
    quantile_sorted = sorted(quantile_weights.items(), key=lambda x: x[1], reverse=True)
    for q_label, weight in quantile_sorted:
        row = we_rows_by_q.get(q_label)
        if row is None:
            continue
        for num in _row_numbers(row):
            score_counter[num] += weight

    method_top20 = [num for num, _ in score_counter.most_common(20)]
    method_top10 = [num for num, _ in score_counter.most_common(10)]

    top_quantiles = [q for q, _ in quantile_sorted[:top_k] if q in we_rows_by_q]
    consensus_counts = Counter()
    for q_label in top_quantiles:
        nums = set(_row_numbers(we_rows_by_q[q_label]))
        consensus_counts.update(nums)
    dynamic_consensus = {num for num, cnt in consensus_counts.items() if cnt >= consensus_min}

    q02_set = set(_row_numbers(we_rows_by_q.get("0.2", pd.Series())))
    q08_set = set(_row_numbers(we_rows_by_q.get("0.8", pd.Series())))
    q02_q08_intersection = q02_set & q08_set

    robust_union = dynamic_consensus | q02_q08_intersection

    return {
        "method_top20": set(method_top20),
        "method_top10": set(method_top10),
        "dynamic_consensus": dynamic_consensus,
        "q02_q08_intersection": q02_q08_intersection,
        "robust_union": robust_union,
    }


def _format_pct(value: float) -> str:
    return f"{value * 100:.2f}%"


def _top_k_from_scores(scores: dict[int, float], k: int) -> list[int]:
    if not scores or k <= 0:
        return []
    sorted_items = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
    return [num for num, _ in sorted_items[:k]]


def _quantile_score(
    we_rows_by_q: dict[str, pd.Series],
    q_boost: float,
    rank_decay: float,
    restrict: set[int] | None = None,
) -> dict[int, float]:
    scores: dict[int, float] = {}
    for q_label, row in we_rows_by_q.items():
        if row is None:
            continue
        weight = q_boost if q_label in {"0.2", "0.8"} else 1.0
        nums = _row_numbers(row)
        for idx, num in enumerate(nums, start=1):
            if restrict is not None and num not in restrict:
                continue
            rank_bonus = (21 - idx) / 20.0
            scores[num] = scores.get(num, 0.0) + weight * (1.0 + rank_decay * rank_bonus)
    return scores


def main():
    parser = argparse.ArgumentParser(description="KL8 量化分位回测报告")
    parser.add_argument("--analysis-date", type=_parse_date, default=None, help="报告日期 YYYY-MM-DD (默认: 今天)")
    parser.add_argument("--backtest-days", type=int, default=15, help="回测天数")
    parser.add_argument("--lookback-days", type=int, default=7, help="动态权重的历史窗口天数")
    parser.add_argument("--filtered-size", type=int, default=10, help="0.2/0.8并集过滤后保留的数量")
    parser.add_argument("--support-weight", type=float, default=0.5, help="矩阵支持度权重")
    parser.add_argument("--momentum-weight", type=float, default=0.3, help="动量权重")
    parser.add_argument("--cooccur-weight", type=float, default=0.2, help="共现权重")
    parser.add_argument("--momentum-short", type=int, default=7, help="短期动量窗口")
    parser.add_argument("--momentum-long", type=int, default=30, help="长期动量窗口")
    parser.add_argument("--cooccur-window", type=int, default=30, help="共现统计窗口")
    parser.add_argument("--support-min", type=int, default=0, help="过滤阈值: support_count >= support_min")
    parser.add_argument("--momentum-min", type=float, default=-1.0, help="过滤阈值: momentum_raw >= momentum_min")
    parser.add_argument("--cooccur-min", type=float, default=-1.0, help="过滤阈值: cooccur_raw >= cooccur_min")
    parser.add_argument("--grid-search", action="store_true", help="执行过滤参数网格搜索")
    parser.add_argument("--grid-filtered-sizes", type=_parse_int_list, default=_parse_int_list("8,10,12,15"), help="grid: filtered_size 列表")
    parser.add_argument("--grid-support-weights", type=_parse_float_list, default=_parse_float_list("0.4,0.5,0.6"), help="grid: support 权重")
    parser.add_argument("--grid-momentum-weights", type=_parse_float_list, default=_parse_float_list("0.2,0.3"), help="grid: momentum 权重")
    parser.add_argument("--grid-momentum-short", type=_parse_int_list, default=_parse_int_list("5,7,10"), help="grid: 短期动量窗口")
    parser.add_argument("--grid-momentum-long", type=_parse_int_list, default=_parse_int_list("20,30,45"), help="grid: 长期动量窗口")
    parser.add_argument("--grid-cooccur-window", type=_parse_int_list, default=_parse_int_list("20,30,45"), help="grid: 共现窗口")
    parser.add_argument("--grid-support-min", type=_parse_int_list, default=_parse_int_list("0,1,2"), help="grid: support_min 列表")
    parser.add_argument("--grid-momentum-min", type=_parse_float_list, default=_parse_float_list("-0.005,0,0.005"), help="grid: momentum_min 列表")
    parser.add_argument("--grid-cooccur-min", type=_parse_float_list, default=_parse_float_list("0,0.5"), help="grid: cooccur_min 列表")
    parser.add_argument("--k2-grid-search", action="store_true", help="执行 k=2 优化网格搜索")
    parser.add_argument("--k2-qboosts", type=_parse_float_list, default=_parse_float_list("1.0,1.5,2.0"), help="grid: k=2 q0.2/q0.8 权重倍率")
    parser.add_argument("--k2-rank-decays", type=_parse_float_list, default=_parse_float_list("0,0.25"), help="grid: k=2 排名衰减系数")
    parser.add_argument("--pareto-search", action="store_true", help="执行 k=1..10 Pareto 搜索")
    parser.add_argument("--pareto-support-weights", type=_parse_float_list, default=_parse_float_list("0.4,0.5"), help="pareto: support 权重")
    parser.add_argument("--pareto-momentum-weights", type=_parse_float_list, default=_parse_float_list("0.2,0.3"), help="pareto: momentum 权重")
    parser.add_argument("--pareto-momentum-short", type=_parse_int_list, default=_parse_int_list("5,7"), help="pareto: 短期动量窗口")
    parser.add_argument("--pareto-momentum-long", type=_parse_int_list, default=_parse_int_list("20,30"), help="pareto: 长期动量窗口")
    parser.add_argument("--pareto-cooccur-window", type=_parse_int_list, default=_parse_int_list("20,30"), help="pareto: 共现窗口")
    parser.add_argument("--pareto-support-min", type=_parse_int_list, default=_parse_int_list("1,2"), help="pareto: support_min 列表")
    parser.add_argument("--pareto-momentum-min", type=_parse_float_list, default=_parse_float_list("0,0.005"), help="pareto: momentum_min 列表")
    parser.add_argument("--pareto-cooccur-min", type=_parse_float_list, default=_parse_float_list("0,0.5"), help="pareto: cooccur_min 列表")
    parser.add_argument("--cold-thresholds", type=_parse_int_list, default=_parse_int_list("12,18"), help="pareto: 冷号阈值")
    parser.add_argument("--hot-thresholds", type=_parse_float_list, default=_parse_float_list("0.02,0.04"), help="pareto: 过热阈值")
    parser.add_argument("--streak-thresholds", type=_parse_int_list, default=_parse_int_list("2,3"), help="pareto: 连续命中阈值")
    parser.add_argument("--risk-weights", type=_parse_float_list, default=_parse_float_list("0.1,0.2"), help="pareto: 风险惩罚权重")
    parser.add_argument("--streak-window", type=int, default=30, help="pareto: 连续命中统计窗口")
    parser.add_argument("--audit-window", type=int, default=30, help="audit: 随机性检验窗口")
    parser.add_argument("--chi-p", type=float, default=0.05, help="audit: 卡方p阈值")
    parser.add_argument("--runs-p", type=float, default=0.05, help="audit: runs test p阈值")
    parser.add_argument("--lag1-threshold", type=float, default=0.05, help="audit: lag1相关阈值")
    parser.add_argument("--gate-mode", type=str, default="both", choices=["both", "either"], help="audit: 门控规则")
    parser.add_argument("--dyn-decay", type=float, default=0.95, help="dynamic: Beta衰减")
    parser.add_argument("--dyn-alpha", type=float, default=1.0, help="dynamic: 先验alpha")
    parser.add_argument("--dyn-beta", type=float, default=1.0, help="dynamic: 先验beta")
    parser.add_argument("--dyn-weight", type=float, default=0.2, help="dynamic: 权重")
    parser.add_argument("--audit-gate", action="store_true", help="执行随机性审计与动态概率")
    parser.add_argument("--core-hard-support-min", type=int, default=2, help="core_filtered 硬过滤: support_count >= 值")
    parser.add_argument("--core-hard-momentum-min", type=float, default=1e-6, help="core_filtered 硬过滤: momentum_raw > 值")
    parser.add_argument("--core-hard-cooccur-min", type=float, default=0.0, help="core_filtered 硬过滤: cooccur_raw >= 值")
    parser.add_argument("--no-core-hard-strict", dest="core_hard_strict", action="store_false", help="core_filtered 关闭硬过滤严格模式")
    parser.add_argument("--output-dir", type=str, default=None, help="输出目录（默认: Forecasted/kl8/<analysis-date>）")
    parser.set_defaults(core_hard_strict=True)
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[1]
    data_path = project_root / "Data" / "kl8_data.csv"
    pred_base = project_root / "Forecasted" / "kl8"

    actual_df, actual_sets, actual_values = _load_actuals(data_path)
    max_actual_date = actual_df["date"].max()

    analysis_date = args.analysis_date.date() if args.analysis_date else datetime.now().date()
    backtest_end = min(max_actual_date, analysis_date - timedelta(days=1))
    backtest_start = backtest_end - timedelta(days=args.backtest_days - 1)

    pred_date_map = _collect_prediction_dates(pred_base)
    backtest_dates = [d for d in sorted(pred_date_map) if backtest_start <= d <= backtest_end]

    if not backtest_dates:
        raise SystemExit("未找到可用的回测预测数据")

    output_dir = Path(args.output_dir) if args.output_dir else (pred_base / analysis_date.strftime("%Y-%m-%d"))
    output_dir.mkdir(parents=True, exist_ok=True)
    analysis_dir = output_dir / "analysis_dynamic"
    analysis_dir.mkdir(parents=True, exist_ok=True)

    # Load all predictions once
    predictions_by_date: dict[datetime.date, pd.DataFrame] = {}
    we_rows_by_date: dict[datetime.date, list[pd.Series]] = {}
    for date in backtest_dates:
        df = _load_predictions(pred_date_map[date])
        predictions_by_date[date] = df
        we_rows_by_date[date] = [row for _, row in df[df["model"] == "WeightedEnsemble"].iterrows()]

    # Precompute date-level info for grid search
    date_infos: dict[datetime.date, dict[str, Any]] = {}
    matrix_quantiles = [f"{q/10:.1f}" for q in range(1, 10)]
    grid_short = sorted(set(args.grid_momentum_short))
    grid_long = sorted(set(args.grid_momentum_long))
    grid_cooccur = sorted(set(args.grid_cooccur_window))

    for date in backtest_dates:
        we_rows_by_q = {row["quantile"]: row for row in we_rows_by_date[date]}
        q02_row = we_rows_by_q.get("0.2")
        q08_row = we_rows_by_q.get("0.8")
        q02_list = _row_numbers(q02_row) if q02_row is not None else []
        q08_list = _row_numbers(q08_row) if q08_row is not None else []
        q02_set = set(q02_list)
        q08_set = set(q08_list)
        union_set = q02_set | q08_set
        core_set = q02_set & q08_set

        matrix_counter = Counter()
        for q_label in matrix_quantiles:
            row = we_rows_by_q.get(q_label)
            if row is None:
                continue
            for num in _row_numbers(row):
                matrix_counter[num] += 1
        support_count = {num: matrix_counter.get(num, 0) for num in range(1, 81)}
        support_norm = _normalize_simple(support_count)

        history_df = actual_df[actual_df["date"] < date]
        freq_by_window: dict[int, tuple[Counter, int]] = {}
        for window in sorted(set(grid_short + grid_long)):
            freq_by_window[window] = _recent_frequency(history_df, window)
        rate_by_window: dict[int, dict[int, float]] = {}
        for window, (counter, length) in freq_by_window.items():
            if length <= 0:
                rate_by_window[window] = {}
                continue
            rate_by_window[window] = {num: counter.get(num, 0) / length for num in range(1, 81)}

        momentum_norms: dict[tuple[int, int], dict[int, float]] = {}
        momentum_raws: dict[tuple[int, int], dict[int, float]] = {}
        for short_w in grid_short:
            for long_w in grid_long:
                if short_w >= long_w:
                    continue
                freq_short, short_len = freq_by_window[short_w]
                freq_long, long_len = freq_by_window[long_w]
                momentum_raw = {}
                for num in range(1, 81):
                    short_rate = freq_short.get(num, 0) / max(1, short_len)
                    long_rate = freq_long.get(num, 0) / max(1, long_len)
                    momentum_raw[num] = short_rate - long_rate
                momentum_raws[(short_w, long_w)] = momentum_raw
                momentum_norms[(short_w, long_w)] = _normalize_simple(momentum_raw)

        cooccur_norms: dict[int, dict[int, float]] = {}
        cooccur_raws: dict[int, dict[int, float]] = {}
        for window in grid_cooccur:
            pair_counter = _cooccurrence_scores(history_df, window)
            cooccur_raw: dict[int, float] = {}
            for num in range(1, 81):
                if not union_set:
                    cooccur_raw[num] = 0.0
                    continue
                total = 0.0
                count = 0
                for other in union_set:
                    if other == num:
                        continue
                    pair = (num, other) if num < other else (other, num)
                    total += pair_counter.get(pair, 0)
                    count += 1
                cooccur_raw[num] = total / max(1, count)
                cooccur_raws[window] = cooccur_raw
                cooccur_norms[window] = _normalize_simple(cooccur_raw)

        cold_gaps = _last_hit_gap(history_df)
        streaks = _max_streaks(history_df, args.streak_window)

        actual_set = actual_sets.get(date, set())
        q02_rate = len(q02_set & actual_set) / 20.0 if actual_set else 0.0
        q08_rate = len(q08_set & actual_set) / 20.0 if actual_set else 0.0

        date_infos[date] = {
            "union_set": union_set,
            "core_set": core_set,
            "q02_list": q02_list,
            "q08_list": q08_list,
            "support_norm": support_norm,
            "support_count": support_count,
            "momentum_norms": momentum_norms,
            "momentum_raws": momentum_raws,
            "rate_by_window": rate_by_window,
            "cooccur_norms": cooccur_norms,
            "cooccur_raws": cooccur_raws,
            "cold_gaps": cold_gaps,
            "streaks": streaks,
            "actual_set": actual_set,
            "q02_rate": q02_rate,
            "q08_rate": q08_rate,
        }

    # Quantile performance across backtest window (WE)
    we_rows_all = [(date, row) for date, rows in we_rows_by_date.items() for row in rows]
    we_quantile_metrics = _compute_quantile_metrics(we_rows_all, actual_sets, actual_values)

    # All-model quantile performance
    all_rows = [(date, row) for date, df in predictions_by_date.items() for _, row in df.iterrows()]
    all_quantile_metrics = _compute_quantile_metrics(all_rows, actual_sets, actual_values)

    # Best model-quantile combos
    combo_hits: dict[tuple[str, str], list[int]] = defaultdict(list)
    for date, df in predictions_by_date.items():
        actual_set = actual_sets.get(date)
        if not actual_set:
            continue
        for _, row in df.iterrows():
            model = row["model"]
            quantile = _normalize_quantile(row["quantile"])
            hits = len(set(_row_numbers(row)) & actual_set)
            combo_hits[(model, quantile)].append(hits)

    combo_rows = []
    for (model, quantile), hits_list in combo_hits.items():
        combo_rows.append({
            "model": model,
            "quantile": quantile,
            "mean_hits": float(np.mean(hits_list)),
        })
    combo_df = pd.DataFrame(combo_rows).sort_values("mean_hits", ascending=False)

    # Daily evaluation with rolling weights
    daily_records = []
    full_hit_records = []
    we_daily_hits = []

    for idx, date in enumerate(backtest_dates):
        lookback_dates = backtest_dates[max(0, idx - args.lookback_days): idx]
        if lookback_dates:
            lookback_rows = [(d, row) for d in lookback_dates for row in we_rows_by_date[d]]
            lookback_metrics = _compute_quantile_metrics(lookback_rows, actual_sets, actual_values)
            quantile_weights, _ = _compute_quantile_weights(lookback_metrics)
        else:
            # uniform weights with slight bias to 0.2/0.8
            quantiles = {row["quantile"] for row in we_rows_by_date[date]}
            quantile_weights = {q: 1.0 for q in quantiles}
            for q in quantile_weights:
                if q in {"0.2", "0.8"}:
                    quantile_weights[q] *= 1.05
            total = sum(quantile_weights.values())
            quantile_weights = {k: v / total for k, v in quantile_weights.items()}

        we_rows_by_q = {row["quantile"]: row for row in we_rows_by_date[date]}
        pools = _build_method_pools(we_rows_by_q, quantile_weights)

        actual_set = actual_sets.get(date, set())
        history_df = actual_df[actual_df["date"] < date]

        q02_row = we_rows_by_q.get("0.2")
        q08_row = we_rows_by_q.get("0.8")
        q02_hits = len(set(_row_numbers(q02_row)) & actual_set) if q02_row is not None else 0
        q08_hits = len(set(_row_numbers(q08_row)) & actual_set) if q08_row is not None else 0

        # 0.2/0.8 并集 + 过滤
        q02_set = set(_row_numbers(q02_row)) if q02_row is not None else set()
        q08_set = set(_row_numbers(q08_row)) if q08_row is not None else set()
        q02q08_union = q02_set | q08_set
        q02q08_intersection = q02_set & q08_set

        matrix_quantiles = [f"{q/10:.1f}" for q in range(1, 10)]
        matrix_counter = Counter()
        for q_label in matrix_quantiles:
            row = we_rows_by_q.get(q_label)
            if row is None:
                continue
            for num in _row_numbers(row):
                matrix_counter[num] += 1
        support_count = {num: matrix_counter.get(num, 0) for num in range(1, 81)}
        support_norm = _normalize_simple(support_count)

        freq_short, short_len = _recent_frequency(history_df, args.momentum_short)
        freq_long, long_len = _recent_frequency(history_df, args.momentum_long)
        momentum_raw = {}
        for num in range(1, 81):
            short_rate = freq_short.get(num, 0) / max(1, short_len)
            long_rate = freq_long.get(num, 0) / max(1, long_len)
            momentum_raw[num] = short_rate - long_rate
        momentum_norm = _normalize_simple(momentum_raw)

        pair_counter = _cooccurrence_scores(history_df, args.cooccur_window)
        cooccur_raw: dict[int, float] = {}
        for num in range(1, 81):
            if not q02q08_union:
                cooccur_raw[num] = 0.0
                continue
            total = 0.0
            count = 0
            for other in q02q08_union:
                if other == num:
                    continue
                pair = (num, other) if num < other else (other, num)
                total += pair_counter.get(pair, 0)
                count += 1
            cooccur_raw[num] = total / max(1, count)
        cooccur_norm = _normalize_simple(cooccur_raw)

        filtered_union = _build_filtered_set(
            q02q08_union,
            set(),
            support_norm,
            support_count,
            momentum_norm,
            momentum_raw,
            cooccur_norm,
            cooccur_raw,
            args.support_weight,
            args.momentum_weight,
            args.cooccur_weight,
            args.filtered_size,
            args.support_min,
            args.momentum_min,
            args.cooccur_min,
        )

        core_filtered = _build_filtered_set(
            q02q08_union,
            q02q08_intersection,
            support_norm,
            support_count,
            momentum_norm,
            momentum_raw,
            cooccur_norm,
            cooccur_raw,
            args.support_weight,
            args.momentum_weight,
            args.cooccur_weight,
            args.filtered_size,
            args.core_hard_support_min,
            args.core_hard_momentum_min,
            args.core_hard_cooccur_min,
            strict=args.core_hard_strict,
        )

        daily_records.append({
            "date": date.strftime("%Y-%m-%d"),
            "we_q02_hits": q02_hits,
            "we_q02_rate": q02_hits / 20.0,
            "we_q08_hits": q08_hits,
            "we_q08_rate": q08_hits / 20.0,
            "q02q08_union_size": len(q02q08_union),
            "q02q08_union_hits": len(q02q08_union & actual_set),
            "q02q08_union_rate": (len(q02q08_union & actual_set) / len(q02q08_union)) if q02q08_union else 0.0,
            "filtered_union_size": len(filtered_union),
            "filtered_union_hits": len(filtered_union & actual_set),
            "filtered_union_rate": (len(filtered_union & actual_set) / len(filtered_union)) if filtered_union else 0.0,
            "core_filtered_size": len(core_filtered),
            "core_filtered_hits": len(core_filtered & actual_set),
            "core_filtered_rate": (len(core_filtered & actual_set) / len(core_filtered)) if core_filtered else 0.0,
            "top20_size": len(pools["method_top20"]),
            "top20_hits": len(pools["method_top20"] & actual_set),
            "top20_rate": (len(pools["method_top20"] & actual_set) / len(pools["method_top20"])) if pools["method_top20"] else 0.0,
            "consensus_size": len(pools["dynamic_consensus"]),
            "consensus_hits": len(pools["dynamic_consensus"] & actual_set),
            "consensus_rate": (len(pools["dynamic_consensus"] & actual_set) / len(pools["dynamic_consensus"])) if pools["dynamic_consensus"] else 0.0,
            "q02q08_size": len(pools["q02_q08_intersection"]),
            "q02q08_hits": len(pools["q02_q08_intersection"] & actual_set),
            "q02q08_rate": (len(pools["q02_q08_intersection"] & actual_set) / len(pools["q02_q08_intersection"])) if pools["q02_q08_intersection"] else 0.0,
            "robust_size": len(pools["robust_union"]),
            "robust_hits": len(pools["robust_union"] & actual_set),
            "robust_rate": (len(pools["robust_union"] & actual_set) / len(pools["robust_union"])) if pools["robust_union"] else 0.0,
        })

        we_daily_hits.append({
            "date": date.strftime("%Y-%m-%d"),
            "q02_hits": q02_hits,
            "q08_hits": q08_hits,
        })

        we_baseline_10 = build_we_baseline_pool(
            _row_numbers(q02_row) if q02_row is not None else [],
            _row_numbers(q08_row) if q08_row is not None else [],
            size=10,
        )

        full_hit_records.append({
            "date": date.strftime("%Y-%m-%d"),
            "method_top10_full": int(full_hit_flag(pools["method_top10"], actual_set, expected_size=10, require_equal=False)),
            "filtered_union10_full": int(full_hit_flag(filtered_union, actual_set, expected_size=args.filtered_size, require_equal=False)) if args.filtered_size == 10 else 0,
            "core_filtered10_full": int(full_hit_flag(core_filtered, actual_set, expected_size=args.filtered_size, require_equal=False)) if args.filtered_size == 10 else 0,
            "method_top20_full": int(full_hit_flag(pools["method_top20"], actual_set, expected_size=20, require_equal=True)),
            "we_baseline10_full": int(full_hit_flag(set(we_baseline_10), actual_set, expected_size=10, require_equal=False)),
            "we_q02_full": int(full_hit_flag(set(_row_numbers(q02_row)) if q02_row is not None else set(), actual_set, expected_size=20, require_equal=True)),
            "we_q08_full": int(full_hit_flag(set(_row_numbers(q08_row)) if q08_row is not None else set(), actual_set, expected_size=20, require_equal=True)),
        })

    daily_df = pd.DataFrame(daily_records)
    daily_df.to_csv(analysis_dir / "method_pool_hit_rates.csv", index=False)

    hit_summary_rows = []
    if not daily_df.empty:
        q02_avg = daily_df["we_q02_rate"].mean()
        q08_avg = daily_df["we_q08_rate"].mean()
        for pool_name, rate_col, size_col in [
            ("method_top20", "top20_rate", "top20_size"),
            ("dynamic_consensus", "consensus_rate", "consensus_size"),
            ("q02_q08_intersection", "q02q08_rate", "q02q08_size"),
            ("q02_q08_union", "q02q08_union_rate", "q02q08_union_size"),
            ("filtered_union", "filtered_union_rate", "filtered_union_size"),
            ("core_filtered", "core_filtered_rate", "core_filtered_size"),
            ("robust_union", "robust_rate", "robust_size"),
        ]:
            avg_rate = daily_df[rate_col].mean()
            hit_summary_rows.append({
                "pool": pool_name,
                "avg_rate": avg_rate,
                "avg_size": daily_df[size_col].mean(),
                "delta_vs_q02": avg_rate - q02_avg,
                "delta_vs_q08": avg_rate - q08_avg,
            })

    hit_summary_df = pd.DataFrame(hit_summary_rows)
    hit_summary_df.to_csv(analysis_dir / "method_pool_hit_rate_summary.csv", index=False)

    full_hit_df = pd.DataFrame(full_hit_records)
    full_hit_df.to_csv(analysis_dir / "full_hit_rate_daily.csv", index=False)

    full_hit_summary = {
        "target": ["10/10", "20/20"],
        "method_full_rate": [full_hit_df["method_top10_full"].mean(), full_hit_df["method_top20_full"].mean()],
        "filtered_union_full_rate": [full_hit_df["filtered_union10_full"].mean(), 0.0],
        "core_filtered_full_rate": [full_hit_df["core_filtered10_full"].mean(), 0.0],
        "we_full_rate": [full_hit_df["we_baseline10_full"].mean(), 0.5 * (full_hit_df["we_q02_full"].mean() + full_hit_df["we_q08_full"].mean())],
        "we_q02_full_rate": [full_hit_df["we_baseline10_full"].mean(), full_hit_df["we_q02_full"].mean()],
        "we_q08_full_rate": [full_hit_df["we_baseline10_full"].mean(), full_hit_df["we_q08_full"].mean()],
    }
    full_hit_summary_df = pd.DataFrame(full_hit_summary)
    full_hit_summary_df.to_csv(analysis_dir / "full_hit_rate_summary.csv", index=False)

    # Quantile performance outputs
    we_quantile_rows = []
    for q_label, metric in we_quantile_metrics.items():
        hits_list = [
            len(set(_row_numbers(row)) & actual_sets.get(date, set()))
            for date, row in we_rows_all if _normalize_quantile(row["quantile"]) == q_label
        ]
        we_quantile_rows.append({
            "quantile": q_label,
            "mean_hits": metric["avg_hits"],
            "max_hits": max(hits_list) if hits_list else 0,
            "avg_pinball": metric["avg_pinball"],
            "calib_rate": metric["calib_rate"],
            "calib_error": metric["calib_error"],
        })
    we_quantile_df = pd.DataFrame(we_quantile_rows).sort_values("mean_hits", ascending=False)
    we_quantile_df.to_csv(analysis_dir / "quantile_perf_weighted_ensemble.csv", index=False)

    all_quantile_rows = []
    for q_label, metric in all_quantile_metrics.items():
        all_quantile_rows.append({
            "quantile": q_label,
            "mean_hits": metric["avg_hits"],
            "avg_pinball": metric["avg_pinball"],
            "calib_rate": metric["calib_rate"],
            "calib_error": metric["calib_error"],
        })
    all_quantile_df = pd.DataFrame(all_quantile_rows).sort_values("mean_hits", ascending=False)
    all_quantile_df.to_csv(analysis_dir / "quantile_perf_all_models.csv", index=False)

    combo_df.to_csv(analysis_dir / "best_model_quantile_combos.csv", index=False)

    # Today weights
    lookback_dates = backtest_dates[-args.lookback_days:]
    lookback_rows = [(d, row) for d in lookback_dates for row in we_rows_by_date[d]]
    lookback_metrics = _compute_quantile_metrics(lookback_rows, actual_sets, actual_values)
    quantile_weights, weights_df = _compute_quantile_weights(lookback_metrics)
    weights_df.to_csv(analysis_dir / "dynamic_weights_today.csv", index=False)

    grid_df = pd.DataFrame()
    core_grid_df = pd.DataFrame()
    k2_a_df = pd.DataFrame()
    k2_b_df = pd.DataFrame()
    k2_c_df = pd.DataFrame()
    k2_baseline_rate = 0.0
    k2_q02_rate = 0.0
    k2_q08_rate = 0.0
    pareto_grid_df = pd.DataFrame()
    pareto_front_df = pd.DataFrame()
    pareto_summary_df = pd.DataFrame()
    audit_df = pd.DataFrame()
    dynamic_probs_df = pd.DataFrame()
    gate_summary_df = pd.DataFrame()
    if args.grid_search:
        grid_rows = []
        core_rows = []
        q02_avg = float(np.mean([date_infos[d]["q02_rate"] for d in backtest_dates]))
        q08_avg = float(np.mean([date_infos[d]["q08_rate"] for d in backtest_dates]))
        for filtered_size in args.grid_filtered_sizes:
            for support_w in args.grid_support_weights:
                for momentum_w in args.grid_momentum_weights:
                    cooccur_w = 1.0 - support_w - momentum_w
                    if cooccur_w <= 0:
                        continue
                    for short_w in args.grid_momentum_short:
                        for long_w in args.grid_momentum_long:
                            if short_w >= long_w:
                                continue
                            for co_window in args.grid_cooccur_window:
                                for support_min in args.grid_support_min:
                                    for momentum_min in args.grid_momentum_min:
                                        for cooccur_min in args.grid_cooccur_min:
                                            rates = []
                                            hits_list = []
                                            size_list = []
                                            win_vs_q02 = 0
                                            win_vs_q08 = 0
                                            full10 = 0

                                            days = 0
                                            for date in backtest_dates:
                                                info = date_infos[date]
                                                union_set = info["union_set"]
                                                if not union_set:
                                                    continue
                                                support_norm = info["support_norm"]
                                                support_count = info["support_count"]
                                                momentum_norm = info["momentum_norms"].get((short_w, long_w), {})
                                                momentum_raw = info["momentum_raws"].get((short_w, long_w), {})
                                                cooccur_norm = info["cooccur_norms"].get(co_window, {})
                                                cooccur_raw = info["cooccur_raws"].get(co_window, {})

                                                filtered_set = _build_filtered_set(
                                                    union_set,
                                                    set(),
                                                    support_norm,
                                                    support_count,
                                                    momentum_norm,
                                                    momentum_raw,
                                                    cooccur_norm,
                                                    cooccur_raw,
                                                    support_w,
                                                    momentum_w,
                                                    cooccur_w,
                                                    filtered_size,
                                                    support_min,
                                                    momentum_min,
                                                    cooccur_min,
                                                )
                                                actual_set = info["actual_set"]
                                                hits = len(filtered_set & actual_set)
                                                rate = hits / len(filtered_set) if filtered_set else 0.0
                                                rates.append(rate)
                                                hits_list.append(hits)
                                                size_list.append(len(filtered_set))
                                                if rate > info["q02_rate"]:
                                                    win_vs_q02 += 1
                                                if rate > info["q08_rate"]:
                                                    win_vs_q08 += 1
                                                if filtered_size == 10 and filtered_set and full_hit_flag(filtered_set, actual_set, expected_size=10, require_equal=False):
                                                    full10 += 1

                                                days += 1

                                            if not rates:
                                                continue

                                            avg_rate = float(np.mean(rates))
                                            avg_hits = float(np.mean(hits_list))
                                            avg_size = float(np.mean(size_list)) if size_list else 0.0
                                            grid_rows.append({
                                                "filtered_size": filtered_size,
                                                "avg_size": avg_size,
                                                "support_weight": support_w,
                                                "momentum_weight": momentum_w,
                                                "cooccur_weight": cooccur_w,
                                                "momentum_short": short_w,
                                                "momentum_long": long_w,
                                                "cooccur_window": co_window,
                                                "support_min": support_min,
                                                "momentum_min": momentum_min,
                                                "cooccur_min": cooccur_min,
                                                "avg_rate": avg_rate,
                                                "avg_hits": avg_hits,
                                                "delta_vs_q02": avg_rate - q02_avg,
                                                "delta_vs_q08": avg_rate - q08_avg,
                                                "win_days_vs_q02": win_vs_q02,
                                                "win_days_vs_q08": win_vs_q08,
                                                "full10_rate": full10 / max(1, days),
                                            })

        # core_filtered grid search with hard filters
        for filtered_size in args.grid_filtered_sizes:
            for support_w in args.grid_support_weights:
                for momentum_w in args.grid_momentum_weights:
                    cooccur_w = 1.0 - support_w - momentum_w
                    if cooccur_w <= 0:
                        continue
                    for short_w in args.grid_momentum_short:
                        for long_w in args.grid_momentum_long:
                            if short_w >= long_w:
                                continue
                            for co_window in args.grid_cooccur_window:
                                core_rates = []
                                core_hits_list = []
                                core_size_list = []
                                core_win_q02 = 0
                                core_win_q08 = 0
                                core_full10 = 0
                                days = 0

                                for date in backtest_dates:
                                    info = date_infos[date]
                                    union_set = info["union_set"]
                                    if not union_set:
                                        continue
                                    support_norm = info["support_norm"]
                                    support_count = info["support_count"]
                                    momentum_norm = info["momentum_norms"].get((short_w, long_w), {})
                                    momentum_raw = info["momentum_raws"].get((short_w, long_w), {})
                                    cooccur_norm = info["cooccur_norms"].get(co_window, {})
                                    cooccur_raw = info["cooccur_raws"].get(co_window, {})

                                    core_set = _build_filtered_set(
                                        union_set,
                                        info.get("core_set", set()),
                                        support_norm,
                                        support_count,
                                        momentum_norm,
                                        momentum_raw,
                                        cooccur_norm,
                                        cooccur_raw,
                                        support_w,
                                        momentum_w,
                                        cooccur_w,
                                        filtered_size,
                                        args.core_hard_support_min,
                                        args.core_hard_momentum_min,
                                        args.core_hard_cooccur_min,
                                        strict=args.core_hard_strict,
                                    )
                                    actual_set = info["actual_set"]
                                    core_hits = len(core_set & actual_set)
                                    core_rate = core_hits / len(core_set) if core_set else 0.0
                                    core_rates.append(core_rate)
                                    core_hits_list.append(core_hits)
                                    core_size_list.append(len(core_set))
                                    if core_rate > info["q02_rate"]:
                                        core_win_q02 += 1
                                    if core_rate > info["q08_rate"]:
                                        core_win_q08 += 1
                                    if filtered_size == 10 and core_set and full_hit_flag(core_set, actual_set, expected_size=10, require_equal=False):
                                        core_full10 += 1
                                    days += 1

                                if not core_rates:
                                    continue

                                core_avg_rate = float(np.mean(core_rates))
                                core_avg_hits = float(np.mean(core_hits_list))
                                core_avg_size = float(np.mean(core_size_list)) if core_size_list else 0.0
                                core_rows.append({
                                    "filtered_size": filtered_size,
                                    "avg_size": core_avg_size,
                                    "support_weight": support_w,
                                    "momentum_weight": momentum_w,
                                    "cooccur_weight": cooccur_w,
                                    "momentum_short": short_w,
                                    "momentum_long": long_w,
                                    "cooccur_window": co_window,
                                    "support_min": args.core_hard_support_min,
                                    "momentum_min": args.core_hard_momentum_min,
                                    "cooccur_min": args.core_hard_cooccur_min,
                                    "avg_rate": core_avg_rate,
                                    "avg_hits": core_avg_hits,
                                    "delta_vs_q02": core_avg_rate - q02_avg,
                                    "delta_vs_q08": core_avg_rate - q08_avg,
                                    "win_days_vs_q02": core_win_q02,
                                    "win_days_vs_q08": core_win_q08,
                                    "full10_rate": core_full10 / max(1, days),
                                })

        grid_df = pd.DataFrame(grid_rows)
        if not grid_df.empty:
            grid_df = grid_df.sort_values(
                ["avg_rate", "full10_rate", "delta_vs_q02"],
                ascending=[False, False, False],
            )
            grid_df.to_csv(analysis_dir / "filtered_union_grid_search.csv", index=False)

        core_grid_df = pd.DataFrame(core_rows)
        if not core_grid_df.empty:
            core_grid_df = core_grid_df.sort_values(
                ["avg_rate", "full10_rate", "delta_vs_q02"],
                ascending=[False, False, False],
            )
            core_grid_df.to_csv(analysis_dir / "core_filtered_grid_search.csv", index=False)

    if args.k2_grid_search:
        valid_dates = [
            d for d in backtest_dates if date_infos[d]["actual_set"] and date_infos[d]["union_set"]
        ]

        baseline_flags = []
        q02_head_flags = []
        q08_head_flags = []
        for date in valid_dates:
            info = date_infos[date]
            q02_list = info.get("q02_list", [])
            q08_list = info.get("q08_list", [])
            baseline = build_we_baseline_pool(q02_list, q08_list, size=2)
            baseline_flags.append(
                full_hit_flag(set(baseline), info["actual_set"], expected_size=2, require_equal=False)
            )
            q02_head = q02_list[:2]
            q08_head = q08_list[:2]
            q02_head_flags.append(
                full_hit_flag(set(q02_head), info["actual_set"], expected_size=2, require_equal=False)
            )
            q08_head_flags.append(
                full_hit_flag(set(q08_head), info["actual_set"], expected_size=2, require_equal=False)
            )

        if valid_dates:
            k2_baseline_rate = float(np.mean(baseline_flags))
            k2_q02_rate = float(np.mean(q02_head_flags))
            k2_q08_rate = float(np.mean(q08_head_flags))

        k2_a_rows = []
        for support_w in args.grid_support_weights:
            for momentum_w in args.grid_momentum_weights:
                cooccur_w = 1.0 - support_w - momentum_w
                if cooccur_w <= 0:
                    continue
                for short_w in args.grid_momentum_short:
                    for long_w in args.grid_momentum_long:
                        if short_w >= long_w:
                            continue
                        for co_window in args.grid_cooccur_window:
                            for support_min in args.grid_support_min:
                                for momentum_min in args.grid_momentum_min:
                                    for cooccur_min in args.grid_cooccur_min:
                                        full_hits = []
                                        pool_sizes = []
                                        for date in valid_dates:
                                            info = date_infos[date]
                                            support_norm = info["support_norm"]
                                            support_count = info["support_count"]
                                            momentum_norm = info["momentum_norms"].get((short_w, long_w), {})
                                            momentum_raw = info["momentum_raws"].get((short_w, long_w), {})
                                            cooccur_norm = info["cooccur_norms"].get(co_window, {})
                                            cooccur_raw = info["cooccur_raws"].get(co_window, {})

                                            pool = filter_union_pool(
                                                info.get("q02_list", []),
                                                info.get("q08_list", []),
                                                support_count,
                                                momentum_raw,
                                                cooccur_raw,
                                                support_min=support_min,
                                                momentum_min=momentum_min,
                                                cooccur_min=cooccur_min,
                                                strict=True,
                                            )
                                            pool_sizes.append(len(pool))
                                            scores = {
                                                num: support_w * support_norm.get(num, 0.0)
                                                + momentum_w * momentum_norm.get(num, 0.0)
                                                + cooccur_w * cooccur_norm.get(num, 0.0)
                                                for num in pool
                                            }
                                            top2 = _top_k_from_scores(scores, 2)
                                            full_hits.append(
                                                full_hit_flag(set(top2), info["actual_set"], expected_size=2, require_equal=False)
                                            )

                                        if not full_hits:
                                            continue

                                        k2_a_rows.append(
                                            {
                                                "support_weight": support_w,
                                                "momentum_weight": momentum_w,
                                                "cooccur_weight": cooccur_w,
                                                "momentum_short": short_w,
                                                "momentum_long": long_w,
                                                "cooccur_window": co_window,
                                                "support_min": support_min,
                                                "momentum_min": momentum_min,
                                                "cooccur_min": cooccur_min,
                                                "avg_pool_size": float(np.mean(pool_sizes)) if pool_sizes else 0.0,
                                                "full2_rate": float(np.mean(full_hits)),
                                                "delta_vs_baseline": float(np.mean(full_hits)) - k2_baseline_rate,
                                            }
                                        )

        k2_a_df = pd.DataFrame(k2_a_rows)
        if not k2_a_df.empty:
            k2_a_df = k2_a_df.sort_values(["full2_rate", "avg_pool_size"], ascending=[False, True])
            k2_a_df.to_csv(analysis_dir / "kk2_grid_search_A.csv", index=False)

        k2_b_rows = []
        for q_boost in args.k2_qboosts:
            for rank_decay in args.k2_rank_decays:
                full_hits = []
                for date in valid_dates:
                    info = date_infos[date]
                    we_rows_by_q = {row["quantile"]: row for row in we_rows_by_date[date]}
                    scores = _quantile_score(we_rows_by_q, q_boost=q_boost, rank_decay=rank_decay)
                    top2 = _top_k_from_scores(scores, 2)
                    full_hits.append(
                        full_hit_flag(set(top2), info["actual_set"], expected_size=2, require_equal=False)
                    )
                if not full_hits:
                    continue
                full2_rate = float(np.mean(full_hits))
                k2_b_rows.append(
                    {
                        "q_boost": q_boost,
                        "rank_decay": rank_decay,
                        "full2_rate": full2_rate,
                        "delta_vs_baseline": full2_rate - k2_baseline_rate,
                    }
                )

        k2_b_df = pd.DataFrame(k2_b_rows)
        if not k2_b_df.empty:
            k2_b_df = k2_b_df.sort_values(["full2_rate"], ascending=[False])
            k2_b_df.to_csv(analysis_dir / "kk2_grid_search_B.csv", index=False)

        k2_c_rows = []
        top_a_rows = []
        if not k2_a_df.empty:
            top_a_rows = k2_a_df.head(10).to_dict("records")
        for row in top_a_rows:
            for q_boost in args.k2_qboosts:
                for rank_decay in args.k2_rank_decays:
                    full_hits = []
                    pool_sizes = []
                    for date in valid_dates:
                        info = date_infos[date]
                        support_count = info["support_count"]
                        momentum_raw = info["momentum_raws"].get((row["momentum_short"], row["momentum_long"]), {})
                        cooccur_raw = info["cooccur_raws"].get(row["cooccur_window"], {})

                        pool = filter_union_pool(
                            info.get("q02_list", []),
                            info.get("q08_list", []),
                            support_count,
                            momentum_raw,
                            cooccur_raw,
                            support_min=row["support_min"],
                            momentum_min=row["momentum_min"],
                            cooccur_min=row["cooccur_min"],
                            strict=True,
                        )
                        pool_sizes.append(len(pool))
                        we_rows_by_q = {r["quantile"]: r for r in we_rows_by_date[date]}
                        scores = _quantile_score(
                            we_rows_by_q,
                            q_boost=q_boost,
                            rank_decay=rank_decay,
                            restrict=set(pool),
                        )
                        top2 = _top_k_from_scores(scores, 2)
                        full_hits.append(
                            full_hit_flag(set(top2), info["actual_set"], expected_size=2, require_equal=False)
                        )
                    if not full_hits:
                        continue
                    full2_rate = float(np.mean(full_hits))
                    k2_c_rows.append(
                        {
                            **row,
                            "q_boost": q_boost,
                            "rank_decay": rank_decay,
                            "avg_pool_size": float(np.mean(pool_sizes)) if pool_sizes else 0.0,
                            "full2_rate": full2_rate,
                            "delta_vs_baseline": full2_rate - k2_baseline_rate,
                        }
                    )

        k2_c_df = pd.DataFrame(k2_c_rows)
        if not k2_c_df.empty:
            k2_c_df = k2_c_df.sort_values(["full2_rate", "avg_pool_size"], ascending=[False, True])
            k2_c_df.to_csv(analysis_dir / "kk2_grid_search_C.csv", index=False)

    if args.pareto_search:
        pareto_dates = [
            d for d in backtest_dates if date_infos[d]["actual_set"] and date_infos[d]["union_set"]
        ]
        pareto_rows = []
        for support_w in args.pareto_support_weights:
            for momentum_w in args.pareto_momentum_weights:
                cooccur_w = 1.0 - support_w - momentum_w
                if cooccur_w <= 0:
                    continue
                for short_w in args.pareto_momentum_short:
                    for long_w in args.pareto_momentum_long:
                        if short_w >= long_w:
                            continue
                        for co_window in args.pareto_cooccur_window:
                            for support_min in args.pareto_support_min:
                                for momentum_min in args.pareto_momentum_min:
                                    for cooccur_min in args.pareto_cooccur_min:
                                        for cold_th in args.cold_thresholds:
                                            for hot_th in args.hot_thresholds:
                                                for streak_th in args.streak_thresholds:
                                                    for w_cold in args.risk_weights:
                                                        for w_hot in args.risk_weights:
                                                            for w_streak in args.risk_weights:
                                                                full_hits = {k: 0 for k in range(1, 11)}
                                                                pool_sizes = []
                                                                days = 0
                                                                for date in pareto_dates:
                                                                    info = date_infos[date]
                                                                    union_set = info["union_set"]
                                                                    if not union_set:
                                                                        continue
                                                                    support_norm = info["support_norm"]
                                                                    support_count = info["support_count"]
                                                                    momentum_norm = info["momentum_norms"].get((short_w, long_w), {})
                                                                    momentum_raw = info["momentum_raws"].get((short_w, long_w), {})
                                                                    cooccur_norm = info["cooccur_norms"].get(co_window, {})
                                                                    cooccur_raw = info["cooccur_raws"].get(co_window, {})

                                                                    pool = filter_union_pool(
                                                                        info.get("q02_list", []),
                                                                        info.get("q08_list", []),
                                                                        support_count,
                                                                        momentum_raw,
                                                                        cooccur_raw,
                                                                        support_min=support_min,
                                                                        momentum_min=momentum_min,
                                                                        cooccur_min=cooccur_min,
                                                                        strict=True,
                                                                    )
                                                                    pool_sizes.append(len(pool))
                                                                    if not pool:
                                                                        days += 1
                                                                        continue

                                                                    base_scores = {
                                                                        num: support_w * support_norm.get(num, 0.0)
                                                                        + momentum_w * momentum_norm.get(num, 0.0)
                                                                        + cooccur_w * cooccur_norm.get(num, 0.0)
                                                                        for num in pool
                                                                    }

                                                                    cold_penalty = cold_gap_penalty(info["cold_gaps"], cold_th)
                                                                    short_rates = info["rate_by_window"].get(short_w, {})
                                                                    long_rates = info["rate_by_window"].get(long_w, {})
                                                                    hot_penalty = over_hot_penalty(short_rates, long_rates, hot_th)
                                                                    streak_pen = streak_penalty(info["streaks"], streak_th)

                                                                    scores = {
                                                                        num: base_scores.get(num, 0.0)
                                                                        - w_cold * cold_penalty.get(num, 0.0)
                                                                        - w_hot * hot_penalty.get(num, 0.0)
                                                                        - w_streak * streak_pen.get(num, 0.0)
                                                                        for num in pool
                                                                    }

                                                                    ranked = _top_k_from_scores(scores, len(scores))
                                                                    actual_set = info["actual_set"]
                                                                    for k in range(1, 11):
                                                                        topk = set(ranked[:k])
                                                                        if full_hit_flag(topk, actual_set, expected_size=k, require_equal=False):
                                                                            full_hits[k] += 1
                                                                    days += 1

                                                                if days == 0:
                                                                    continue

                                                                row = {
                                                                    "support_weight": support_w,
                                                                    "momentum_weight": momentum_w,
                                                                    "cooccur_weight": cooccur_w,
                                                                    "momentum_short": short_w,
                                                                    "momentum_long": long_w,
                                                                    "cooccur_window": co_window,
                                                                    "support_min": support_min,
                                                                    "momentum_min": momentum_min,
                                                                    "cooccur_min": cooccur_min,
                                                                    "cold_threshold": cold_th,
                                                                    "hot_threshold": hot_th,
                                                                    "streak_threshold": streak_th,
                                                                    "w_cold": w_cold,
                                                                    "w_hot": w_hot,
                                                                    "w_streak": w_streak,
                                                                    "avg_pool_size": float(np.mean(pool_sizes)) if pool_sizes else 0.0,
                                                                }
                                                                for k in range(1, 11):
                                                                    row[f"k{k}_rate"] = full_hits[k] / days
                                                                pareto_rows.append(row)

        pareto_grid_df = pd.DataFrame(pareto_rows)
        if not pareto_grid_df.empty:
            pareto_grid_df.to_csv(analysis_dir / "kk_reverse_filter_grid.csv", index=False)
            objectives = [f"k{k}_rate" for k in range(1, 11)]
            pareto_items = pareto_front(
                pareto_grid_df.to_dict("records"),
                maximize=objectives,
                minimize=["avg_pool_size"],
            )
            pareto_front_df = pd.DataFrame(pareto_items)
            if not pareto_front_df.empty:
                pareto_front_df = pareto_front_df.sort_values(
                    ["k2_rate", "avg_pool_size"],
                    ascending=[False, True],
                )
                pareto_front_df.to_csv(analysis_dir / "kk_pareto_front.csv", index=False)

                summary_rows = []
                for k in range(1, 11):
                    col = f"k{k}_rate"
                    best = pareto_front_df.sort_values([col, "avg_pool_size"], ascending=[False, True]).iloc[0]
                    summary_rows.append({
                        "label": f"best_k{k}",
                        "avg_pool_size": best["avg_pool_size"],
                        **{f"k{kk}_rate": best[f"k{kk}_rate"] for kk in range(1, 11)},
                    })
                smallest = pareto_front_df.sort_values(
                    ["avg_pool_size", "k2_rate"],
                    ascending=[True, False],
                ).iloc[0]
                summary_rows.append({
                    "label": "min_pool",
                    "avg_pool_size": smallest["avg_pool_size"],
                    **{f"k{kk}_rate": smallest[f"k{kk}_rate"] for kk in range(1, 11)},
                })
        pareto_summary_df = pd.DataFrame(summary_rows)
        pareto_summary_df.to_csv(analysis_dir / "kk_pareto_summary.csv", index=False)

    if args.audit_gate:
        audit_rows = []
        gate_hits = {"on": 0, "off": 0}
        gate_days = {"on": 0, "off": 0}
        dyn_prior = {num: (args.dyn_alpha, args.dyn_beta) for num in range(1, 81)}
        dyn_prob_rows = []

        for date in backtest_dates:
            history_df = actual_df[actual_df["date"] < date]
            audit_hist = history_df.tail(args.audit_window)
            counts = _count_numbers(audit_hist)
            chi_p = chi_square_pvalue({num: counts.get(num, 0) for num in range(1, 81)})

            runs_vals = []
            lag_vals = []
            for num in range(1, 81):
                seq = [1 if int(row[col]) == num else 0 for _, row in audit_hist.iterrows() for col in ACTUAL_COLS if pd.notna(row[col])]
                if not seq:
                    continue
                runs_vals.append(runs_test_pvalue(seq))
                lag_vals.append(abs(lag1_autocorr(seq)))

            runs_p = float(np.mean(runs_vals)) if runs_vals else 1.0
            lag1_mean = float(np.mean(lag_vals)) if lag_vals else 0.0

            freq_sig = chi_p < args.chi_p
            seq_sig = (runs_p < args.runs_p) or (lag1_mean > args.lag1_threshold)
            gate_on = (freq_sig and seq_sig) if args.gate_mode == "both" else (freq_sig or seq_sig)

            audit_rows.append({
                "date": date.strftime("%Y-%m-%d"),
                "chi_p": chi_p,
                "runs_p": runs_p,
                "lag1_mean": lag1_mean,
                "gate_on": int(gate_on),
            })

            actual_set = actual_sets.get(date, set())
            if actual_set:
                dyn_probs, dyn_prior = update_beta_probs(dyn_prior, actual_set, decay=args.dyn_decay)
                dyn_prob_rows.append({
                    "date": date.strftime("%Y-%m-%d"),
                    **{f"num_{num}": prob for num, prob in dyn_probs.items()},
                })

            we_rows_by_q = {row["quantile"]: row for row in we_rows_by_date[date]}
            q02_row = we_rows_by_q.get("0.2")
            q08_row = we_rows_by_q.get("0.8")
            q02_list = _row_numbers(q02_row) if q02_row is not None else []
            q08_list = _row_numbers(q08_row) if q08_row is not None else []

            union_set = set(q02_list) | set(q08_list)
            if not union_set or not actual_set:
                continue

            info = date_infos[date]
            base_scores = {
                num: args.support_weight * info["support_norm"].get(num, 0.0)
                + args.momentum_weight * info["momentum_norms"].get((args.momentum_short, args.momentum_long), {}).get(num, 0.0)
                + args.cooccur_weight * info["cooccur_norms"].get(args.cooccur_window, {}).get(num, 0.0)
                for num in union_set
            }

            if gate_on and dyn_prob_rows:
                dyn_probs = {num: dyn_prob_rows[-1].get(f"num_{num}", 0.0) for num in union_set}
                mean_p = float(np.mean(list(dyn_probs.values()))) if dyn_probs else 0.0
                std_p = float(np.std(list(dyn_probs.values()))) if dyn_probs else 1.0
                dyn_scores = {
                    num: (dyn_probs[num] - mean_p) / std_p if std_p > 0 else 0.0
                    for num in union_set
                }
                scores = {num: base_scores[num] + args.dyn_weight * dyn_scores[num] for num in union_set}
            else:
                scores = base_scores

            top2 = _top_k_from_scores(scores, 2)
            full2 = full_hit_flag(set(top2), actual_set, expected_size=2, require_equal=False)
            key = "on" if gate_on else "off"
            gate_days[key] += 1
            gate_hits[key] += int(full2)

        audit_df = pd.DataFrame(audit_rows)
        audit_df.to_csv(analysis_dir / "audit_metrics.csv", index=False)

        dynamic_probs_df = pd.DataFrame(dyn_prob_rows)
        if not dynamic_probs_df.empty:
            dynamic_probs_df.to_csv(analysis_dir / "dynamic_probs.csv", index=False)

        gate_summary_df = pd.DataFrame([
            {
                "gate": key,
                "days": gate_days[key],
                "full2_rate": gate_hits[key] / gate_days[key] if gate_days[key] else 0.0,
            }
            for key in ["on", "off"]
        ])
        gate_summary_df.to_csv(analysis_dir / "gate_effect_summary.csv", index=False)

    # Dynamic scores for analysis_date (optional)
    today_pred_path = pred_base / analysis_date.strftime("%Y-%m-%d") / "predictions.csv"
    if today_pred_path.exists():
        today_df = _load_predictions(today_pred_path)
        we_today_rows = {row["quantile"]: row for _, row in today_df[today_df["model"] == "WeightedEnsemble"].iterrows()}
        score_counter = Counter()
        for q_label, weight in quantile_weights.items():
            row = we_today_rows.get(q_label)
            if row is None:
                continue
            for num in _row_numbers(row):
                score_counter[num] += weight
        dynamic_scores_df = pd.DataFrame(
            [(num, score) for num, score in score_counter.most_common()],
            columns=["number", "score"],
        )
        dynamic_scores_df.to_csv(analysis_dir / "dynamic_scores.csv", index=False)

    # Build report
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    report_path = output_dir / f"FINAL_ANALYSIS_{analysis_date.strftime('%Y-%m-%d')}.md"

    # Trend & distribution summary (no number list)
    recent_window = 30
    recent_df = actual_df.tail(recent_window)
    sums = recent_df[ACTUAL_COLS].sum(axis=1)
    sum_mean = sums.mean()
    sum_std = sums.std(ddof=0)
    odd_counts = recent_df[ACTUAL_COLS].apply(lambda r: sum(int(v) % 2 for v in r), axis=1)
    zone_counts = {}
    zones = [(1, 20), (21, 40), (41, 60), (61, 80)]
    for start, end in zones:
        zone_counts[f"{start}-{end}"] = recent_df[ACTUAL_COLS].apply(lambda r: sum(start <= int(v) <= end for v in r), axis=1).mean()

    # Daily tables for last 7 days (from backtest end)
    last7_df = daily_df.tail(7)

    with open(report_path, "w", encoding="utf-8") as f:
        f.write(f"# KL8模型评估报告 ({analysis_date.strftime('%Y-%m-%d')})\n\n")
        f.write(f"**生成时间**: {now_str}\n")
        f.write(f"**回测窗口**: {backtest_start.strftime('%Y-%m-%d')} ~ {backtest_end.strftime('%Y-%m-%d')} (共{len(backtest_dates)}天)\n")
        f.write(f"**动态权重窗口**: 近{args.lookback_days}天\n\n")

        f.write("## 说明与口径\n\n")
        f.write("- **分位命中率** = 每行20个号码命中数 / 20\n")
        f.write("- **方法命中率** = 号码池命中数 / 号码池大小 (池大小可变)\n")
        f.write("- **core_filtered** 启用硬过滤严格模式时，实际池大小可能小于设定 size\n")
        f.write("- 本报告用于模型评估与统计分析，不构成任何投注建议。\n\n")

        f.write("## 1. 方法命中率对比 (vs WE Q0.2 / Q0.8)\n\n")
        if not hit_summary_df.empty:
            f.write("| 池子 | 平均命中率 | 平均池大小 | 比WE Q0.2高 | 比WE Q0.8高 |\n")
            f.write("|------|-----------|-----------|------------|------------|\n")
            for _, row in hit_summary_df.iterrows():
                f.write(
                    f"| {row['pool']} | {_format_pct(row['avg_rate'])} | {row['avg_size']:.1f} | {_format_pct(row['delta_vs_q02'])} | {_format_pct(row['delta_vs_q08'])} |\n"
                )
            f.write("\n")

        if not grid_df.empty:
            f.write("## 1.1 filtered_union 网格搜索 Top 10\n\n")
            f.write("| 排名 | size | avg_size | w_support | w_momentum | w_cooccur | s_min | m_min | c_min | m_short | m_long | c_win | 平均命中率 | 比Q0.2高 | 比Q0.8高 | 10/10全中率 |\n")
            f.write("|------|------|---------|-----------|-----------|----------|-------|-------|-------|---------|--------|-------|-----------|----------|----------|------------|\n")
            top_grid = grid_df.head(10)
            for idx, row in enumerate(top_grid.itertuples(index=False), 1):
                f.write(
                    f"| {idx} | {row.filtered_size} | {row.avg_size:.2f} | {row.support_weight:.2f} | {row.momentum_weight:.2f} | {row.cooccur_weight:.2f} | "
                    f"{row.support_min} | {row.momentum_min:.3f} | {row.cooccur_min:.2f} | {row.momentum_short} | {row.momentum_long} | {row.cooccur_window} | {_format_pct(row.avg_rate)} | "
                    f"{_format_pct(row.delta_vs_q02)} | {_format_pct(row.delta_vs_q08)} | {_format_pct(row.full10_rate)} |\n"
                )
            f.write("\n")

        if "core_grid_df" in locals() and not core_grid_df.empty:
            f.write("## 1.2 core_filtered 网格搜索 Top 10\n\n")
            f.write("| 排名 | size | avg_size | w_support | w_momentum | w_cooccur | s_min | m_min | c_min | m_short | m_long | c_win | 平均命中率 | 比Q0.2高 | 比Q0.8高 | 10/10全中率 |\n")
            f.write("|------|------|---------|-----------|-----------|----------|-------|-------|-------|---------|--------|-------|-----------|----------|----------|------------|\n")
            top_grid = core_grid_df.head(10)
            for idx, row in enumerate(top_grid.itertuples(index=False), 1):
                f.write(
                    f"| {idx} | {row.filtered_size} | {row.avg_size:.2f} | {row.support_weight:.2f} | {row.momentum_weight:.2f} | {row.cooccur_weight:.2f} | "
                    f"{row.support_min} | {row.momentum_min:.3f} | {row.cooccur_min:.2f} | {row.momentum_short} | {row.momentum_long} | {row.cooccur_window} | {_format_pct(row.avg_rate)} | "
                    f"{_format_pct(row.delta_vs_q02)} | {_format_pct(row.delta_vs_q08)} | {_format_pct(row.full10_rate)} |\n"
                )
            f.write("\n")

        f.write("### 逐日对比 (method_top20 vs WE Q0.2/Q0.8)\n\n")
        if not daily_df.empty:
            f.write("| 日期 | 方法Top20命中率 | WE Q0.2命中率 | WE Q0.8命中率 | 比Q0.2高 | 比Q0.8高 |\n")
            f.write("|------|----------------|---------------|---------------|-----------|-----------|\n")
            for _, row in daily_df.iterrows():
                f.write(
                    f"| {row['date']} | {_format_pct(row['top20_rate'])} | {_format_pct(row['we_q02_rate'])} | {_format_pct(row['we_q08_rate'])} | {_format_pct(row['top20_rate']-row['we_q02_rate'])} | {_format_pct(row['top20_rate']-row['we_q08_rate'])} |\n"
                )
            f.write("\n")

            f.write("### 逐日对比 (filtered_union vs WE Q0.2/Q0.8)\n\n")
            f.write("| 日期 | filtered_union命中率 | WE Q0.2命中率 | WE Q0.8命中率 | 比Q0.2高 | 比Q0.8高 |\n")
            f.write("|------|---------------------|---------------|---------------|-----------|-----------|\n")
            for _, row in daily_df.iterrows():
                f.write(
                    f"| {row['date']} | {_format_pct(row['filtered_union_rate'])} | {_format_pct(row['we_q02_rate'])} | {_format_pct(row['we_q08_rate'])} | {_format_pct(row['filtered_union_rate']-row['we_q02_rate'])} | {_format_pct(row['filtered_union_rate']-row['we_q08_rate'])} |\n"
                )
            f.write("\n")

            f.write("### 逐日对比 (core_filtered vs WE Q0.2/Q0.8)\n\n")
            f.write("| 日期 | core_filtered命中率 | WE Q0.2命中率 | WE Q0.8命中率 | 比Q0.2高 | 比Q0.8高 |\n")
            f.write("|------|--------------------|---------------|---------------|-----------|-----------|\n")
            for _, row in daily_df.iterrows():
                f.write(
                    f"| {row['date']} | {_format_pct(row['core_filtered_rate'])} | {_format_pct(row['we_q02_rate'])} | {_format_pct(row['we_q08_rate'])} | {_format_pct(row['core_filtered_rate']-row['we_q02_rate'])} | {_format_pct(row['core_filtered_rate']-row['we_q08_rate'])} |\n"
                )
            f.write("\n")

        f.write("## 2. WeightedEnsemble 分位数命中与校准\n\n")
        if not we_quantile_df.empty:
            f.write("| 分位数 | 平均命中 | 最大命中 | 平均Pinball | 校准误差 |\n")
            f.write("|--------|---------|---------|------------|----------|\n")
            for _, row in we_quantile_df.iterrows():
                f.write(
                    f"| {row['quantile']} | {row['mean_hits']:.2f} | {row['max_hits']:.0f} | {row['avg_pinball']:.3f} | {row['calib_error']:.3f} |\n"
                )
            f.write("\n")

        f.write("## 3. 动态分位权重 (近7天)\n\n")
        if not weights_df.empty:
            f.write("| 分位数 | 权重 | 平均命中 | 平均Pinball | 校准误差 |\n")
            f.write("|--------|------|---------|------------|----------|\n")
            for _, row in weights_df.iterrows():
                f.write(
                    f"| {row['quantile']} | {row['weight']:.3f} | {row['avg_hits']:.2f} | {row['avg_pinball']:.3f} | {row['calib_error']:.3f} |\n"
                )
            f.write("\n")

        f.write("## 4. 过去1-7天 WE 命中表现\n\n")
        if not last7_df.empty:
            f.write("| 日期 | Q0.2命中 | Q0.8命中 |\n")
            f.write("|------|---------|---------|\n")
            for _, row in last7_df.iterrows():
                f.write(f"| {row['date']} | {int(row['we_q02_hits'])} | {int(row['we_q08_hits'])} |\n")
            f.write("\n")

            f.write("### 累计均值命中 (过去N天)\n\n")
            f.write("| N天 | Q0.2均值 | Q0.8均值 |\n")
            f.write("|-----|---------|---------|\n")
            tail_dates = list(last7_df["date"])
            for n in range(1, min(7, len(tail_dates)) + 1):
                subset = last7_df.tail(n)
                f.write(
                    f"| {n} | {subset['we_q02_hits'].mean():.2f} | {subset['we_q08_hits'].mean():.2f} |\n"
                )
            f.write("\n")

        f.write("## 5. 全中率目标 (10/10 为主, 20/20 为辅)\n\n")
        if not full_hit_summary_df.empty:
            f.write("| 目标 | 方法全中率 | filtered_union全中率 | core_filtered全中率 | WE基线/分位全中率 |\n")
            f.write("|------|------------|--------------------|--------------------|------------------|\n")
            for _, row in full_hit_summary_df.iterrows():
                if row["target"] == "10/10":
                    we_text = _format_pct(row["we_full_rate"])
                    filtered_text = _format_pct(row["filtered_union_full_rate"])
                    core_text = _format_pct(row["core_filtered_full_rate"])
                else:
                    we_text = f"Q0.2 {_format_pct(row['we_q02_full_rate'])} / Q0.8 {_format_pct(row['we_q08_full_rate'])}"
                    filtered_text = "-"
                    core_text = "-"
                f.write(
                    f"| {row['target']} | {_format_pct(row['method_full_rate'])} | {filtered_text} | {core_text} | {we_text} |\n"
                )
            f.write("\n")

        f.write("### 逐日全中 (1=全中, 0=未全中)\n\n")
        if not full_hit_df.empty:
            f.write("| 日期 | 方法10/10 | filtered_union10/10 | core_filtered10/10 | WE基线10/10 | 方法20/20 | WE Q0.2 20/20 | WE Q0.8 20/20 |\n")
            f.write("|------|----------|--------------------|--------------------|------------|-----------|--------------|--------------|\n")
            for _, row in full_hit_df.iterrows():
                f.write(
                    f"| {row['date']} | {int(row['method_top10_full'])} | {int(row['filtered_union10_full'])} | {int(row['core_filtered10_full'])} | {int(row['we_baseline10_full'])} | {int(row['method_top20_full'])} | {int(row['we_q02_full'])} | {int(row['we_q08_full'])} |\n"
                )
            f.write("\n")

        if args.k2_grid_search:
            f.write("## 5.1 k=2 优化实验 (30天)\n\n")
            f.write(
                f"- 基线(we_baseline2)全中率: {_format_pct(k2_baseline_rate)} | "
                f"Q0.2前2: {_format_pct(k2_q02_rate)} | Q0.8前2: {_format_pct(k2_q08_rate)}\n\n"
            )

            if not k2_a_df.empty:
                f.write("### 方法A：q0.2∪q0.8 过滤 + 评分 Top 5\n\n")
                f.write("| 排名 | w_support | w_momentum | w_cooccur | s_min | m_min | c_min | m_short | m_long | c_win | avg_pool | 2/2全中率 | Δ基线 |\n")
                f.write("|------|-----------|-----------|----------|-------|-------|-------|---------|--------|-------|---------|-----------|--------|\n")
                for idx, row in enumerate(k2_a_df.head(5).itertuples(index=False), 1):
                    f.write(
                        f"| {idx} | {row.support_weight:.2f} | {row.momentum_weight:.2f} | {row.cooccur_weight:.2f} | "
                        f"{row.support_min} | {row.momentum_min:.3f} | {row.cooccur_min:.2f} | {row.momentum_short} | "
                        f"{row.momentum_long} | {row.cooccur_window} | {row.avg_pool_size:.2f} | {_format_pct(row.full2_rate)} | "
                        f"{_format_pct(row.delta_vs_baseline)} |\n"
                    )
                f.write("\n")

            if not k2_b_df.empty:
                f.write("### 方法B：九分位矩阵投票 Top 5\n\n")
                f.write("| 排名 | q_boost | rank_decay | 2/2全中率 | Δ基线 |\n")
                f.write("|------|---------|-----------|-----------|--------|\n")
                for idx, row in enumerate(k2_b_df.head(5).itertuples(index=False), 1):
                    f.write(
                        f"| {idx} | {row.q_boost:.2f} | {row.rank_decay:.2f} | {_format_pct(row.full2_rate)} | {_format_pct(row.delta_vs_baseline)} |\n"
                    )
                f.write("\n")

            if not k2_c_df.empty:
                f.write("### 方法C：A过滤 + B评分 Top 5\n\n")
                f.write("| 排名 | w_support | w_momentum | w_cooccur | s_min | m_min | c_min | m_short | m_long | c_win | q_boost | rank_decay | avg_pool | 2/2全中率 | Δ基线 |\n")
                f.write("|------|-----------|-----------|----------|-------|-------|-------|---------|--------|-------|---------|-----------|---------|-----------|--------|\n")
                for idx, row in enumerate(k2_c_df.head(5).itertuples(index=False), 1):
                    f.write(
                        f"| {idx} | {row.support_weight:.2f} | {row.momentum_weight:.2f} | {row.cooccur_weight:.2f} | "
                        f"{row.support_min} | {row.momentum_min:.3f} | {row.cooccur_min:.2f} | {row.momentum_short} | "
                        f"{row.momentum_long} | {row.cooccur_window} | {row.q_boost:.2f} | {row.rank_decay:.2f} | "
                        f"{row.avg_pool_size:.2f} | {_format_pct(row.full2_rate)} | {_format_pct(row.delta_vs_baseline)} |\n"
                    )
                f.write("\n")

        if args.pareto_search:
            f.write("## 5.2 k=1..10 Pareto 最优配置\n\n")
            if not pareto_front_df.empty:
                f.write("| 排名 | avg_pool | k1 | k2 | k3 | k4 | k5 | k6 | k7 | k8 | k9 | k10 |\n")
                f.write("|------|---------|----|----|----|----|----|----|----|----|----|-----|\n")
                for idx, row in enumerate(pareto_front_df.head(10).itertuples(index=False), 1):
                    f.write(
                        f"| {idx} | {row.avg_pool_size:.2f} | {_format_pct(row.k1_rate)} | {_format_pct(row.k2_rate)} | "
                        f"{_format_pct(row.k3_rate)} | {_format_pct(row.k4_rate)} | {_format_pct(row.k5_rate)} | "
                        f"{_format_pct(row.k6_rate)} | {_format_pct(row.k7_rate)} | {_format_pct(row.k8_rate)} | "
                        f"{_format_pct(row.k9_rate)} | {_format_pct(row.k10_rate)} |\n"
                    )
                f.write("\n")

            if not pareto_summary_df.empty:
                f.write("### Pareto 摘要 (各k最佳 + 最小池)\n\n")
                f.write("| 标签 | avg_pool | k1 | k2 | k3 | k4 | k5 | k6 | k7 | k8 | k9 | k10 |\n")
                f.write("|------|---------|----|----|----|----|----|----|----|----|----|-----|\n")
                for _, row in pareto_summary_df.iterrows():
                    f.write(
                        f"| {row['label']} | {row['avg_pool_size']:.2f} | {_format_pct(row['k1_rate'])} | "
                        f"{_format_pct(row['k2_rate'])} | {_format_pct(row['k3_rate'])} | {_format_pct(row['k4_rate'])} | "
                        f"{_format_pct(row['k5_rate'])} | {_format_pct(row['k6_rate'])} | {_format_pct(row['k7_rate'])} | "
                        f"{_format_pct(row['k8_rate'])} | {_format_pct(row['k9_rate'])} | {_format_pct(row['k10_rate'])} |\n"
                    )
                f.write("\n")

        if args.audit_gate:
            f.write("## 5.3 随机性审计与门控效果\n\n")
            if not audit_df.empty:
                on_ratio = audit_df["gate_on"].mean()
                f.write(f"- gate=ON 比例: {_format_pct(on_ratio)}\n")
                f.write(f"- chi-square p均值: {audit_df['chi_p'].mean():.4f}\n")
                f.write(f"- runs p均值: {audit_df['runs_p'].mean():.4f}\n")
                f.write(f"- lag1 平均: {audit_df['lag1_mean'].mean():.4f}\n\n")

            if not gate_summary_df.empty:
                f.write("| gate | 天数 | 2/2全中率 |\n")
                f.write("|------|------|-----------|\n")
                for _, row in gate_summary_df.iterrows():
                    f.write(f"| {row['gate']} | {int(row['days'])} | {_format_pct(row['full2_rate'])} |\n")
                f.write("\n")

        f.write("## 6. 概率分布与宏观统计 (最近30期)\n\n")
        f.write(f"- 和值均值/标准差: {sum_mean:.1f} / {sum_std:.1f} (≈ {sum_mean - sum_std:.0f} ~ {sum_mean + sum_std:.0f})\n")
        f.write(f"- 奇数个数均值: {odd_counts.mean():.2f}\n")
        f.write("- 区间均衡均值: " + ", ".join([f"{k}: {v:.2f}" for k, v in zone_counts.items()]) + "\n\n")

        f.write("## 7. 说明与限制\n\n")
        f.write("- 抽号机制近似随机，短期趋势与动量信号存在较大噪声。\n")
        f.write("- Pinball/校准用于衡量分位预测质量，未必与命中率直接一致。\n")
        f.write("- 不同日期预测可能来自不同训练时长/模型集，跨日对比需谨慎。\n")
        f.write("- 报告不输出具体号码列表，仅用于模型评估与统计复盘。\n")

    print(f"报告已生成: {report_path}")


if __name__ == "__main__":
    main()
