#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Tests for compute_hit_streak in accuracy_first_engine.py"""

import json
import tempfile
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest

from Tools.accuracy_first_engine import compute_hit_streak, PRED_DIR


@pytest.fixture
def sample_df() -> pd.DataFrame:
    """Create a minimal DataFrame with date and num_1..num_20 columns."""
    dates = [f"2026-03-{d:02d}" for d in range(20, 28)]
    rows = []
    for date in dates:
        row = {"date": pd.Timestamp(date)}
        for i in range(1, 21):
            row[f"num_{i}"] = i + (int(date[-2:]) % 3)  # varying numbers
        rows.append(row)
    return pd.DataFrame(rows)


@pytest.fixture
def target_cols() -> list[str]:
    return [f"num_{i}" for i in range(1, 21)]


class TestComputeHitStreak:
    def test_no_history_returns_zero(
        self, sample_df: pd.DataFrame, target_cols: list[str], tmp_path: Path
    ) -> None:
        """No previous report JSONs → streak=0."""
        with patch("Tools.accuracy_first_engine.PRED_DIR", tmp_path):
            streak = compute_hit_streak("2026-03-27", sample_df, target_cols)
        assert streak == 0

    def test_streak_with_hits(
        self, sample_df: pd.DataFrame, target_cols: list[str], tmp_path: Path
    ) -> None:
        """Simulate 3 days of above-baseline hits → streak=3."""
        # Get actual numbers for each day
        for d in ["2026-03-24", "2026-03-25", "2026-03-26"]:
            day_dir = tmp_path / d
            day_dir.mkdir(parents=True)
            row = sample_df[sample_df["date"] == pd.Timestamp(d)]
            if len(row) > 0:
                actual = [int(row.iloc[0][f"num_{i}"]) for i in range(1, 21)]
                # top5 = first 5 actual numbers → 100% hit rate
                report = {"top5": actual[:5]}
                with open(day_dir / "daily_report.json", "w") as f:
                    json.dump(report, f)

        with patch("Tools.accuracy_first_engine.PRED_DIR", tmp_path):
            streak = compute_hit_streak("2026-03-27", sample_df, target_cols)
        assert streak == 3

    def test_streak_breaks_on_miss(
        self, sample_df: pd.DataFrame, target_cols: list[str], tmp_path: Path
    ) -> None:
        """Day with bad predictions breaks the streak."""
        # Day 26: good hit
        d26 = tmp_path / "2026-03-26"
        d26.mkdir(parents=True)
        row = sample_df[sample_df["date"] == pd.Timestamp("2026-03-26")]
        if len(row) > 0:
            actual = [int(row.iloc[0][f"num_{i}"]) for i in range(1, 21)]
            report = {"top5": actual[:5]}
            with open(d26 / "daily_report.json", "w") as f:
                json.dump(report, f)

        # Day 25: bad predictions (numbers that don't exist in actual)
        d25 = tmp_path / "2026-03-25"
        d25.mkdir(parents=True)
        report_bad = {"top5": [75, 76, 77, 78, 79]}  # unlikely to hit
        with open(d25 / "daily_report.json", "w") as f:
            json.dump(report_bad, f)

        with patch("Tools.accuracy_first_engine.PRED_DIR", tmp_path):
            streak = compute_hit_streak("2026-03-27", sample_df, target_cols)
        # Day 26 hits, day 25 misses → streak=1
        assert streak == 1

    def test_missing_report_skipped(
        self, sample_df: pd.DataFrame, target_cols: list[str], tmp_path: Path
    ) -> None:
        """Days without report files are skipped (gap handling)."""
        # Only day 24 has a report (25, 26 missing)
        d24 = tmp_path / "2026-03-24"
        d24.mkdir(parents=True)
        row = sample_df[sample_df["date"] == pd.Timestamp("2026-03-24")]
        if len(row) > 0:
            actual = [int(row.iloc[0][f"num_{i}"]) for i in range(1, 21)]
            report = {"top5": actual[:5]}
            with open(d24 / "daily_report.json", "w") as f:
                json.dump(report, f)

        with patch("Tools.accuracy_first_engine.PRED_DIR", tmp_path):
            streak = compute_hit_streak("2026-03-27", sample_df, target_cols)
        # Day 24 hits but 25/26 have no reports (skipped, not breaks)
        assert streak >= 1
