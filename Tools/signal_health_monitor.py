#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
信号健康度监控模块 — 从 experiments/d3_signal_health_monitor.py 提取的轻量级日常版本。

功能:
  1. 单信号60天滚动p值计算 (用于CQ_RT_ge9自适应降权)
  2. 全信号健康度仪表板 (HEALTHY/OK/DEGRADING/EMERGING/MARGINAL/INACTIVE/DEAD)
  3. 增量缓存 (_signal_health_tracker.json), 每日只算1天

用法:
  from Tools.signal_health_monitor import (
      compute_signal_rolling_p,
      compute_all_signal_health,
      format_health_dashboard,
      format_health_json,
  )
"""

import json
import tempfile
from pathlib import Path
from collections import Counter, defaultdict
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats as sp_stats


# 要监控的信号列表 (当前活跃 + 退化/候选)
MONITORED_SIGNALS: list[str] = [
    # 当前活跃 (v5.7.0 CALIBRATED_SIGNALS)
    'CM_q0.6_ge8',
    'CQ_RecursiveTabular_ge9',
    'CQ_RecursiveTabular_ge8',
    'OVERDUE_ge8',
    # v6.4.0 加权共识 (此前未纳入追踪, v6.7.0 补齐)
    'WC_q0.6_ge7',
    'WC_q0.6_ge6',
    'WC_q0.6_ge8',
    # 退化/移除
    'CM_q0.8_ge3',
    'HOT_ge4',
    # 候选
    'CM_q0.6_ge7',
    'CM_q0.7_ge7',
    'CM_q0.7_ge8',
    'CQ_DirectTabular_ge8',
    'CQ_DirectTabular_ge9',
    'CQ_WeightedEnsemble_ge8',
    'CQ_WeightedEnsemble_ge9',
]

BASELINE_HIT_RATE: float = 0.25
TRACKER_MAX_DAYS: int = 120


def _compute_exact_hit_p_value(records: list[dict]) -> float:
    """Exact upper-tail p-value under hypergeometric null (copied from engine)."""
    active = [r for r in records if r.get("pool", 0) > 0]
    if not active:
        return 1.0

    total_hits = sum(r["hits"] for r in active)
    dist = np.array([1.0])
    for r in active:
        pool_size = int(r["pool"])
        support = np.arange(0, pool_size + 1)
        pmf = sp_stats.hypergeom.pmf(support, 80, 20, pool_size)
        pmf = pmf / pmf.sum()
        dist = np.convolve(dist, pmf)

    return float(np.clip(dist[int(total_hits):].sum(), 0.0, 1.0))


def classify_health(
    full_p: float, recent_p: float, full_prec: float
) -> tuple[str, str]:
    """分类信号健康状态 (与d3一致)."""
    if full_prec <= BASELINE_HIT_RATE:
        return "DEAD", "精度≤基线, 无效信号"
    if full_p < 0.01 and recent_p < 0.05:
        return "HEALTHY", "全量和近期均显著"
    elif full_p < 0.05 and recent_p < 0.10:
        return "OK", "全量显著, 近期边缘"
    elif full_p < 0.05 and recent_p >= 0.10:
        return "DEGRADING", "全量显著但近期退化"
    elif full_p >= 0.05 and recent_p < 0.05:
        return "EMERGING", "全量不显著但近期有改善"
    elif full_p >= 0.10:
        return "INACTIVE", "全量不显著"
    else:
        return "MARGINAL", "边缘信号"


def _extract_daily_signals(
    date_str: str,
    df: pd.DataFrame,
    target_cols: list[str],
    pred_dir: Path,
) -> dict[str, dict] | None:
    """提取单天所有监控信号的命中情况 (轻量版, 不依赖engine全局)."""
    # Lazy import to avoid circular dependency
    from Tools.accuracy_first_engine import (
        get_actual,
        load_predictions_raw,
        compute_cross_model_signals,
        compute_cross_quantile_signals,
    )

    actual = get_actual(df, target_cols, date_str)
    if actual is None:
        return None

    pred_raw = load_predictions_raw(date_str)
    if pred_raw is None:
        return None

    cm_signals, weighted_consensus = compute_cross_model_signals(pred_raw)
    cq_signals = compute_cross_quantile_signals(pred_raw)

    all_signals: dict = {}
    all_signals.update(cm_signals)
    all_signals.update(cq_signals)

    # v6.7.0: Weighted Consensus 信号 (与引擎主评分路径一致)
    for q, wc in weighted_consensus.items():
        for thresh in (6, 7, 8):
            key = f"WC_q{q}_ge{thresh}"
            all_signals[key] = {n for n, w in wc.items() if w >= thresh}

    # OVERDUE/HOT from history
    train_df = df[df['date'] < pd.Timestamp(date_str)]
    if len(train_df) >= 50:
        last_seen: dict[int, int] = {}
        for idx, (_, row) in enumerate(train_df.iterrows()):
            for c in target_cols:
                last_seen[int(row[c])] = idx
        total_rows = len(train_df)
        overdue = {n: total_rows - 1 - last_seen.get(n, -1) for n in range(1, 81)}
        all_signals['OVERDUE_ge8'] = {n for n, gap in overdue.items() if gap >= 8}

        freq_10 = Counter()
        for _, row in train_df.tail(10).iterrows():
            for c in target_cols:
                freq_10[int(row[c])] += 1
        all_signals['HOT_ge4'] = {n for n, c in freq_10.items() if c >= 4}

    results: dict[str, dict] = {}
    for signal_name in MONITORED_SIGNALS:
        nums: set = set()
        if signal_name in all_signals and isinstance(all_signals[signal_name], set):
            nums = all_signals[signal_name]
        elif signal_name.startswith("CQ_"):
            parts = signal_name.split("_")
            model_part = "_".join(parts[1:-1])
            threshold_part = parts[-1]
            for key, val in all_signals.items():
                if (key.startswith("CQ_") and isinstance(val, set)
                        and key.endswith(threshold_part)
                        and model_part in key):
                    nums = val
                    break

        pool = len(nums)
        hits = len(actual & nums) if nums else 0
        prec = hits / pool if pool > 0 else 0.0

        results[signal_name] = {
            'hits': hits,
            'pool': pool,
            'prec': round(prec, 4),
        }

    return results


# ============================================================
# 增量缓存管理
# ============================================================

def _load_tracker(tracker_path: Path) -> dict:
    """Load tracker JSON, return empty structure on error."""
    if not tracker_path.exists():
        return {"version": 1, "last_updated": None, "daily_signals": {}, "latest_health": {}}
    try:
        with open(tracker_path) as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return {"version": 1, "last_updated": None, "daily_signals": {}, "latest_health": {}}


def _save_tracker(tracker_path: Path, data: dict) -> None:
    """Atomic write: write to temp then rename."""
    tmp_fd, tmp_path = tempfile.mkstemp(
        dir=str(tracker_path.parent), suffix=".tmp"
    )
    try:
        import os
        with os.fdopen(tmp_fd, 'w') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        Path(tmp_path).rename(tracker_path)
    except Exception:
        Path(tmp_path).unlink(missing_ok=True)
        raise


def _prune_tracker(tracker: dict, max_days: int = TRACKER_MAX_DAYS) -> dict:
    """Prune entries older than max_days, return new tracker."""
    daily = tracker.get("daily_signals", {})
    if len(daily) <= max_days:
        return tracker
    sorted_dates = sorted(daily.keys())
    keep_dates = sorted_dates[-max_days:]
    pruned_daily = {d: daily[d] for d in keep_dates}
    return {**tracker, "daily_signals": pruned_daily}


# ============================================================
# 核心API: 单信号滚动p值
# ============================================================

def compute_signal_rolling_p(
    signal_name: str,
    tracker_path: Path,
    window: int = 60,
) -> dict[str, Any]:
    """从缓存计算单个信号的滚动窗口p值。

    Returns:
        {'prec': float, 'p_value': float, 'active_days': int, 'status': str, 'reason': str}
    """
    tracker = _load_tracker(tracker_path)
    daily = tracker.get("daily_signals", {})

    sorted_dates = sorted(daily.keys())
    window_dates = sorted_dates[-window:] if len(sorted_dates) >= window else sorted_dates

    records = []
    for d in window_dates:
        sig_data = daily[d].get(signal_name, {})
        if sig_data.get("pool", 0) > 0:
            records.append(sig_data)

    if not records:
        return {"prec": 0.0, "p_value": 1.0, "active_days": 0, "status": "INACTIVE", "reason": "无数据"}

    total_hits = sum(r["hits"] for r in records)
    total_pool = sum(r["pool"] for r in records)
    prec = total_hits / total_pool if total_pool > 0 else 0.0
    p_value = _compute_exact_hit_p_value(records)

    # Also get full-period stats for classification
    all_records = []
    for d in sorted_dates:
        sig_data = daily[d].get(signal_name, {})
        if sig_data.get("pool", 0) > 0:
            all_records.append(sig_data)

    full_hits = sum(r["hits"] for r in all_records)
    full_pool = sum(r["pool"] for r in all_records)
    full_prec = full_hits / full_pool if full_pool > 0 else 0.0
    full_p = _compute_exact_hit_p_value(all_records)

    status, reason = classify_health(full_p, p_value, full_prec)

    return {
        "prec": round(prec, 4),
        "p_value": round(p_value, 6),
        "active_days": len(records),
        "window_days": len(window_dates),
        "status": status,
        "reason": reason,
    }


# ============================================================
# 核心API: 全信号健康度
# ============================================================

def compute_all_signal_health(
    tracker_path: Path,
    window: int = 60,
) -> dict[str, dict]:
    """计算所有监控信号的健康度。

    Returns:
        {signal_name: {'full_prec', 'full_p', 'window_prec', 'window_p',
                       'active_days', 'status', 'reason', 'trend'}}
    """
    tracker = _load_tracker(tracker_path)
    daily = tracker.get("daily_signals", {})
    sorted_dates = sorted(daily.keys())

    results: dict[str, dict] = {}
    for signal_name in MONITORED_SIGNALS:
        # Full period
        full_records = []
        for d in sorted_dates:
            sig_data = daily[d].get(signal_name, {})
            if sig_data.get("pool", 0) > 0:
                full_records.append(sig_data)

        if not full_records:
            results[signal_name] = {
                "full_prec": 0.0, "full_p": 1.0,
                "window_prec": 0.0, "window_p": 1.0,
                "active_days": 0, "status": "INACTIVE", "reason": "无数据",
                "trend": "→",
            }
            continue

        full_hits = sum(r["hits"] for r in full_records)
        full_pool = sum(r["pool"] for r in full_records)
        full_prec = full_hits / full_pool if full_pool > 0 else 0.0
        full_p = _compute_exact_hit_p_value(full_records)

        # Window period
        window_dates = sorted_dates[-window:] if len(sorted_dates) >= window else sorted_dates
        w_records = []
        for d in window_dates:
            sig_data = daily[d].get(signal_name, {})
            if sig_data.get("pool", 0) > 0:
                w_records.append(sig_data)

        w_hits = sum(r["hits"] for r in w_records)
        w_pool = sum(r["pool"] for r in w_records)
        w_prec = w_hits / w_pool if w_pool > 0 else 0.0
        w_p = _compute_exact_hit_p_value(w_records) if w_records else 1.0

        status, reason = classify_health(full_p, w_p, full_prec)

        # Trend: compare first-half vs second-half of window
        mid = len(w_records) // 2
        if mid > 0:
            h1_hits = sum(r["hits"] for r in w_records[:mid])
            h1_pool = sum(r["pool"] for r in w_records[:mid])
            h2_hits = sum(r["hits"] for r in w_records[mid:])
            h2_pool = sum(r["pool"] for r in w_records[mid:])
            h1_prec = h1_hits / h1_pool if h1_pool > 0 else 0.0
            h2_prec = h2_hits / h2_pool if h2_pool > 0 else 0.0
            diff = h2_prec - h1_prec
            if diff > 0.05:
                trend = "↑↑"
            elif diff > 0.02:
                trend = "↑"
            elif diff < -0.05:
                trend = "↓↓"
            elif diff < -0.02:
                trend = "↓"
            else:
                trend = "→"
        else:
            trend = "→"

        results[signal_name] = {
            "full_prec": round(full_prec, 4),
            "full_p": round(full_p, 6),
            "window_prec": round(w_prec, 4),
            "window_p": round(w_p, 6),
            "active_days": len(full_records),
            "status": status,
            "reason": reason,
            "trend": trend,
        }

    return results


def update_tracker(
    target_date: str,
    df: pd.DataFrame,
    target_cols: list[str],
    tracker_path: Path,
    pred_dir: Path,
) -> dict[str, dict] | None:
    """提取今日信号并更新增量缓存, 返回今日信号数据."""
    tracker = _load_tracker(tracker_path)

    # 如果已有今日数据, 直接返回
    if target_date in tracker.get("daily_signals", {}):
        return tracker["daily_signals"][target_date]

    signals = _extract_daily_signals(target_date, df, target_cols, pred_dir)
    if signals is None:
        return None

    # 存储时去掉set类型 (JSON不支持)
    storable = {}
    for sig_name, sig_data in signals.items():
        storable[sig_name] = {
            "hits": sig_data["hits"],
            "pool": sig_data["pool"],
            "prec": sig_data["prec"],
        }

    tracker["daily_signals"][target_date] = storable
    tracker["last_updated"] = target_date

    # 剪枝 + 保存
    tracker = _prune_tracker(tracker)
    _save_tracker(tracker_path, tracker)

    return storable


def backfill_tracker(
    df: pd.DataFrame,
    target_cols: list[str],
    tracker_path: Path,
    pred_dir: Path,
    periods: int = 90,
) -> int:
    """回填缓存: 从最近N天补全缺失数据. 返回新增天数."""
    from kl8Forecasting.backtest_window import resolve_backtest_dates

    tracker = _load_tracker(tracker_path)
    existing_dates = set(tracker.get("daily_signals", {}).keys())

    test_dates = resolve_backtest_dates(df[['date']], periods=periods)
    added = 0
    for date_str in test_dates:
        if date_str in existing_dates:
            continue
        signals = _extract_daily_signals(date_str, df, target_cols, pred_dir)
        if signals is not None:
            storable = {
                sig_name: {"hits": s["hits"], "pool": s["pool"], "prec": s["prec"]}
                for sig_name, s in signals.items()
            }
            tracker.setdefault("daily_signals", {})[date_str] = storable
            added += 1

    if added > 0:
        tracker["last_updated"] = max(tracker.get("daily_signals", {}).keys())
        tracker = _prune_tracker(tracker)
        _save_tracker(tracker_path, tracker)

    return added


# ============================================================
# 格式化输出
# ============================================================

def format_health_dashboard(health: dict[str, dict]) -> list[str]:
    """生成markdown格式的健康度仪表板."""
    lines = [
        "| 信号 | 状态 | 60天精度 | 60天p值 | 全量精度 | 全量p值 | 趋势 |",
        "|------|------|---------|--------|---------|--------|------|",
    ]

    # 按状态优先级排序
    order = {'HEALTHY': 0, 'OK': 1, 'EMERGING': 2, 'MARGINAL': 3,
             'DEGRADING': 4, 'INACTIVE': 5, 'DEAD': 6}

    sorted_signals = sorted(
        health.items(),
        key=lambda x: (order.get(x[1].get('status', 'INACTIVE'), 9), x[0])
    )

    from Tools.accuracy_first_engine import CALIBRATED_SIGNALS

    for sig_name, data in sorted_signals:
        status = data.get("status", "INACTIVE")
        w_prec = data.get("window_prec", 0)
        w_p = data.get("window_p", 1.0)
        f_prec = data.get("full_prec", 0)
        f_p = data.get("full_p", 1.0)
        trend = data.get("trend", "→")
        active_marker = "●" if sig_name in CALIBRATED_SIGNALS else " "

        def _fmt_p(p: float) -> str:
            if p < 0.001:
                return f"{p:.4f}***"
            elif p < 0.01:
                return f"{p:.4f}**"
            elif p < 0.05:
                return f"{p:.4f}*"
            return f"{p:.4f}"

        lines.append(
            f"| {active_marker}{sig_name} | {status} | {w_prec:.1%} | {_fmt_p(w_p)} "
            f"| {f_prec:.1%} | {_fmt_p(f_p)} | {trend} |"
        )

    return lines


def format_health_json(health: dict[str, dict]) -> dict[str, Any]:
    """返回JSON-serializable的健康数据."""
    return {
        sig_name: {
            "status": data.get("status", "INACTIVE"),
            "window_prec": data.get("window_prec", 0),
            "window_p": data.get("window_p", 1.0),
            "full_prec": data.get("full_prec", 0),
            "full_p": data.get("full_p", 1.0),
            "active_days": data.get("active_days", 0),
            "trend": data.get("trend", "→"),
        }
        for sig_name, data in health.items()
    }


def format_health_summary(health: dict[str, dict]) -> str:
    """返回1行摘要用于pipeline日志."""
    from Tools.accuracy_first_engine import CALIBRATED_SIGNALS

    parts = []
    for sig_name in CALIBRATED_SIGNALS:
        data = health.get(sig_name, {})
        status = data.get("status", "?")
        parts.append(f"{sig_name.split('_')[-1]}={status}")
    return "信号健康: " + ", ".join(parts)
