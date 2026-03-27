#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Tests for Tools/signal_health_monitor.py"""

import json
import tempfile
from pathlib import Path

import pytest

from Tools.signal_health_monitor import (
    classify_health,
    _compute_exact_hit_p_value,
    _load_tracker,
    _save_tracker,
    _prune_tracker,
    compute_signal_rolling_p,
    compute_all_signal_health,
    format_health_dashboard,
    format_health_json,
    format_health_summary,
    MONITORED_SIGNALS,
    TRACKER_MAX_DAYS,
)


class TestClassifyHealth:
    def test_healthy(self) -> None:
        status, _ = classify_health(0.001, 0.03, 0.40)
        assert status == "HEALTHY"

    def test_ok(self) -> None:
        status, _ = classify_health(0.03, 0.08, 0.30)
        assert status == "OK"

    def test_degrading(self) -> None:
        status, _ = classify_health(0.02, 0.15, 0.30)
        assert status == "DEGRADING"

    def test_emerging(self) -> None:
        status, _ = classify_health(0.08, 0.03, 0.30)
        assert status == "EMERGING"

    def test_inactive(self) -> None:
        status, _ = classify_health(0.50, 0.80, 0.30)
        assert status == "INACTIVE"

    def test_dead_below_baseline(self) -> None:
        status, _ = classify_health(0.001, 0.001, 0.24)
        assert status == "DEAD"

    def test_dead_at_baseline(self) -> None:
        status, _ = classify_health(0.001, 0.001, 0.25)
        assert status == "DEAD"

    def test_marginal(self) -> None:
        status, _ = classify_health(0.06, 0.08, 0.30)
        assert status == "MARGINAL"


class TestExactHitPValue:
    def test_empty(self) -> None:
        assert _compute_exact_hit_p_value([]) == 1.0

    def test_all_zero_pool(self) -> None:
        assert _compute_exact_hit_p_value([{"pool": 0, "hits": 0}]) == 1.0

    def test_perfect_hits(self) -> None:
        # 1 number hitting 1/20 — p should be 0.25 (20/80)
        records = [{"pool": 1, "hits": 1}]
        p = _compute_exact_hit_p_value(records)
        assert 0.0 < p <= 0.25

    def test_many_hits_low_p(self) -> None:
        # Multiple days with good hit rates should give low p
        records = [{"pool": 5, "hits": 3}] * 10
        p = _compute_exact_hit_p_value(records)
        assert p < 0.01


class TestTrackerIO:
    def test_load_missing_file(self, tmp_path: Path) -> None:
        tracker = _load_tracker(tmp_path / "missing.json")
        assert tracker["version"] == 1
        assert tracker["daily_signals"] == {}

    def test_save_and_load(self, tmp_path: Path) -> None:
        path = tmp_path / "tracker.json"
        data = {
            "version": 1,
            "last_updated": "2026-03-27",
            "daily_signals": {"2026-03-27": {"CM_q0.6_ge8": {"hits": 1, "pool": 2, "prec": 0.5}}},
            "latest_health": {},
        }
        _save_tracker(path, data)
        loaded = _load_tracker(path)
        assert loaded["last_updated"] == "2026-03-27"
        assert "2026-03-27" in loaded["daily_signals"]

    def test_load_corrupted(self, tmp_path: Path) -> None:
        path = tmp_path / "bad.json"
        path.write_text("not json{{{")
        tracker = _load_tracker(path)
        assert tracker["version"] == 1

    def test_prune_within_limit(self) -> None:
        tracker = {
            "daily_signals": {f"2026-01-{d:02d}": {} for d in range(1, 11)},
        }
        result = _prune_tracker(tracker, max_days=20)
        assert len(result["daily_signals"]) == 10

    def test_prune_over_limit(self) -> None:
        tracker = {
            "daily_signals": {f"2026-01-{d:02d}": {} for d in range(1, 31)},
        }
        result = _prune_tracker(tracker, max_days=10)
        assert len(result["daily_signals"]) == 10
        # Should keep the latest dates
        assert "2026-01-30" in result["daily_signals"]
        assert "2026-01-01" not in result["daily_signals"]


class TestComputeSignalRollingP:
    def _make_tracker(self, tmp_path: Path, days: int = 60) -> Path:
        """Create a tracker with synthetic data."""
        path = tmp_path / "tracker.json"
        daily = {}
        for i in range(days):
            date = f"2026-01-{(i % 28) + 1:02d}" if i < 28 else f"2026-02-{(i - 28) + 1:02d}"
            daily[f"2026-{1 + i // 28:02d}-{(i % 28) + 1:02d}"] = {
                "CQ_RecursiveTabular_ge9": {"hits": 2, "pool": 5, "prec": 0.4},
                "CM_q0.6_ge8": {"hits": 1, "pool": 2, "prec": 0.5},
            }
        _save_tracker(path, {"version": 1, "daily_signals": daily, "latest_health": {}})
        return path

    def test_signal_with_data(self, tmp_path: Path) -> None:
        path = self._make_tracker(tmp_path)
        result = compute_signal_rolling_p("CQ_RecursiveTabular_ge9", path, window=60)
        assert "prec" in result
        assert "p_value" in result
        assert "status" in result
        assert result["active_days"] > 0

    def test_signal_no_data(self, tmp_path: Path) -> None:
        path = self._make_tracker(tmp_path)
        result = compute_signal_rolling_p("HOT_ge4", path, window=60)
        assert result["status"] == "INACTIVE"
        assert result["active_days"] == 0


class TestFormatting:
    def test_format_health_dashboard(self) -> None:
        health = {
            "CM_q0.6_ge8": {
                "status": "HEALTHY", "window_prec": 0.55, "window_p": 0.01,
                "full_prec": 0.50, "full_p": 0.001, "trend": "↑",
            },
        }
        lines = format_health_dashboard(health)
        assert len(lines) >= 3  # header + separator + 1 row
        assert "HEALTHY" in lines[2]

    def test_format_health_json(self) -> None:
        health = {
            "CM_q0.6_ge8": {
                "status": "HEALTHY", "window_prec": 0.55, "window_p": 0.01,
                "full_prec": 0.50, "full_p": 0.001, "active_days": 40, "trend": "↑",
            },
        }
        result = format_health_json(health)
        assert result["CM_q0.6_ge8"]["status"] == "HEALTHY"
        # Verify it's JSON-serializable
        json.dumps(result)

    def test_format_health_summary(self) -> None:
        health = {
            "CM_q0.6_ge8": {"status": "HEALTHY"},
            "CQ_RecursiveTabular_ge9": {"status": "DEGRADING"},
        }
        summary = format_health_summary(health)
        assert "信号健康" in summary
