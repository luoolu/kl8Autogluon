"""Tests for fetch_lottery_data.py failure propagation.

Root-cause regression guard (2026-06-20): a transient network failure made
``fetch_data`` return ``None`` and ``fetch_lottery`` return ``False``, but the old
``main()`` always exited 0 — so ``run_daily.py`` believed the fetch succeeded,
ran with stale data, and silently regenerated the *previous* day's report.

These lock the contract that a failed fetch surfaces as a non-zero exit code.
No network or disk I/O: ``fetch_data`` / ``fetch_lottery`` are monkeypatched.

Run: .venv/bin/pytest tests/test_fetch_lottery_exit_code.py -q
"""

from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "Tools"))

import fetch_lottery_data as F  # noqa: E402


def test_fetch_lottery_returns_false_when_download_fails(monkeypatch):
    """A None download (network failure) must not be mistaken for success."""
    monkeypatch.setattr(F, "fetch_data", lambda url: None)
    assert F.fetch_lottery("kl8") is False


def test_main_exits_nonzero_when_fetch_fails(monkeypatch):
    monkeypatch.setattr(F, "fetch_lottery", lambda lt: False)
    monkeypatch.setattr(sys, "argv", ["fetch_lottery_data.py", "--lottery", "kl8"])
    with pytest.raises(SystemExit) as exc:
        F.main()
    assert exc.value.code == 1


def test_main_exits_nonzero_when_any_of_all_fails(monkeypatch):
    # 'all' fans out to kl8/dlt/ssq; one failure must fail the whole run.
    results = {"kl8": True, "dlt": False, "ssq": True}
    monkeypatch.setattr(F, "fetch_lottery", lambda lt: results[lt])
    monkeypatch.setattr(sys, "argv", ["fetch_lottery_data.py", "--lottery", "all"])
    with pytest.raises(SystemExit) as exc:
        F.main()
    assert exc.value.code == 1


def test_main_succeeds_silently_when_fetch_ok(monkeypatch):
    """On success main() returns normally (no SystemExit) → exit code 0."""
    monkeypatch.setattr(F, "fetch_lottery", lambda lt: True)
    monkeypatch.setattr(sys, "argv", ["fetch_lottery_data.py", "--lottery", "kl8"])
    F.main()  # must not raise
