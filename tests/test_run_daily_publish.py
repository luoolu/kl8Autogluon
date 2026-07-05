"""Tests for run_daily.py auto-publish helpers (kl8 daily reports → GitHub).

These lock the *scoping* contract — the daily auto-commit must only ever stage
the day's reports + refreshed data, never unrelated code edits.  They are
strictly side-effect-free: ``publish_reports`` runs real ``git add``/``commit``
against the working tree, so it is intentionally NOT executed here.

Run: .venv/bin/pytest tests/test_run_daily_publish.py -q
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "Tools"))

import run_daily as R  # noqa: E402


def test_publish_pathspecs_are_scoped_to_reports_and_data():
    specs = R._publish_pathspecs("kl8", "2026-06-05")
    assert specs == ["Forecasted/kl8/2026-06-05", "Data/kl8_data.csv"]
    assert all(s.startswith("Forecasted/kl8/") or s.startswith("Data/") for s in specs)


def test_publish_pathspecs_never_include_code_paths():
    """Regression guard: code dirs must never be in the auto-commit scope, so an
    in-progress refactor is never published by the daily pipeline."""
    blob = " ".join(R._publish_pathspecs("kl8", "2026-06-05"))
    for forbidden in ("Tools", "tests", "experiments", "kl8Forecasting", ".py"):
        assert forbidden not in blob


def test_publish_pathspecs_per_lottery():
    assert R._publish_pathspecs("dlt", "2026-01-02") == [
        "Forecasted/dlt/2026-01-02",
        "Data/dlt_data.csv",
    ]


def test_publish_reports_is_callable_and_defensive():
    # signature contract only — do NOT invoke (it commits against the real repo)
    import inspect

    sig = inspect.signature(R.publish_reports)
    assert list(sig.parameters) == ["lottery", "date", "push"]
    assert sig.parameters["push"].default is True


def test_no_publish_flag_is_wired():
    src = (R.__file__ or "").rstrip("c")  # .pyc -> .py guard
    with open(src, encoding="utf-8") as fh:
        text = fh.read()
    assert "--no-publish" in text  # users / cron can opt out
    assert "args.no_publish" in text  # and it actually gates the publish call


def test_kl8_daily_pipeline_runs_multi_50_tracker():
    src = (R.__file__ or "").rstrip("c")  # .pyc -> .py guard
    with open(src, encoding="utf-8") as fh:
        text = fh.read()

    trend_pos = text.index("method_trend_picker.py")
    multi50_pos = text.index("multi_50_tracker.py")
    optimal_pos = text.index("optimal_picker.py")
    assert trend_pos < multi50_pos < optimal_pos
    assert "MULTI_50_TRACKER.md" in text
