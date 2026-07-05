"""Tests for run_daily.py fetch resilience helpers (2026-06-20 fix).

``_run_with_retry`` makes the fetch step survive transient morning network blips;
``_data_advanced`` powers the stale-data guard that warns loudly when a
"successful" fetch did not actually bring in a new draw.  Both are pure /
dependency-injected so they run with no subprocess, network, or disk I/O.

Run: .venv/bin/pytest tests/test_run_daily_fetch_guard.py -q
"""

from __future__ import annotations

import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "Tools"))

import run_daily as R  # noqa: E402


# ── _data_advanced ────────────────────────────────────────────────────────


def test_data_advanced_true_when_date_newer():
    assert R._data_advanced("2026-06-18", "2026-06-19") is True


def test_data_advanced_false_when_same_date():
    # The exact bug: fetch "succeeded" but latest draw did not move.
    assert R._data_advanced("2026-06-18", "2026-06-18") is False


def test_data_advanced_false_when_after_missing():
    assert R._data_advanced("2026-06-18", None) is False


def test_data_advanced_true_on_first_ever_fetch():
    assert R._data_advanced(None, "2026-06-19") is True


# ── freshness target ──────────────────────────────────────────────────────


def test_data_date_is_fresh_when_it_forecasts_today():
    assert R._data_fresh_for_target("2026-06-30", None, today="2026-07-01") is True


def test_data_date_is_stale_when_it_only_forecasts_yesterday():
    # Today's cron failure left KL8 at 2026-06-29, which only supports the
    # 2026-06-30 forecast. On 2026-07-01 the fetch step must keep retrying.
    assert R._data_fresh_for_target("2026-06-29", None, today="2026-07-01") is False


def test_run_pipeline_uses_configured_fetch_retry_options(tmp_path, monkeypatch):
    data_dir = tmp_path / "Data"
    pred_base = tmp_path / "Forecasted" / "dlt"
    data_dir.mkdir(parents=True)
    data_file = data_dir / "dlt_data.csv"
    data_file.write_text("issue,date,front_1\n2026170,2026-06-30,1\n", encoding="utf-8")
    pred_dir = pred_base / "2026-07-01"
    pred_dir.mkdir(parents=True)
    (pred_dir / "predictions.csv").write_text("x\n", encoding="utf-8")

    monkeypatch.setitem(
        R.LOTTERY_CONFIGS,
        "dlt",
        {
            "name": "大乐透",
            "data_file": data_file,
            "pred_base": pred_base,
            "forecast_script": tmp_path / "forecast.py",
            "engine_script": tmp_path / "engine.py",
            "comparison_script": None,
            "draw_days": None,
        },
    )

    observed = {}

    def fake_retry(description, cmd, attempts=3, delay=60, run_fn=None, sleep_fn=None):
        observed["attempts"] = attempts
        observed["delay"] = delay
        return True

    monkeypatch.setattr(R, "_run_with_retry", fake_retry)
    monkeypatch.setattr(R, "run_step", lambda *a, **k: True)
    monkeypatch.setattr(R, "get_latest_data_date", lambda _p: "2026-06-30")
    monkeypatch.setattr(
        R.subprocess,
        "run",
        lambda *a, **k: SimpleNamespace(returncode=0, stdout="", stderr=""),
    )

    args = SimpleNamespace(
        report_only=False,
        skip_fetch=False,
        skip_train=True,
        date="2026-07-01",
        fetch_attempts=24,
        fetch_delay=900,
    )

    assert R.run_pipeline("dlt", args) is True
    assert observed == {"attempts": 24, "delay": 900}


# ── _run_with_retry ───────────────────────────────────────────────────────


def _recorder(outcomes):
    """Build a fake run_fn returning each outcome in turn; records call count."""
    calls = {"n": 0}

    def run_fn(_desc, _cmd):
        i = calls["n"]
        calls["n"] += 1
        return outcomes[i]

    return run_fn, calls


def test_retry_succeeds_first_try_no_sleep():
    run_fn, calls = _recorder([True])
    sleeps: list[int] = []
    ok = R._run_with_retry(
        "fetch", ["c"], attempts=3, delay=5, run_fn=run_fn, sleep_fn=sleeps.append
    )
    assert ok is True
    assert calls["n"] == 1
    assert sleeps == []  # never sleeps on first-try success


def test_retry_recovers_after_transient_failures():
    run_fn, calls = _recorder([False, False, True])
    sleeps: list[int] = []
    ok = R._run_with_retry(
        "fetch", ["c"], attempts=3, delay=5, run_fn=run_fn, sleep_fn=sleeps.append
    )
    assert ok is True
    assert calls["n"] == 3
    assert sleeps == [5, 5]  # slept between the two failures, not after success


def test_retry_gives_up_after_all_attempts():
    run_fn, calls = _recorder([False, False, False])
    sleeps: list[int] = []
    ok = R._run_with_retry(
        "fetch", ["c"], attempts=3, delay=5, run_fn=run_fn, sleep_fn=sleeps.append
    )
    assert ok is False
    assert calls["n"] == 3
    assert sleeps == [5, 5]  # no sleep after the final failed attempt
