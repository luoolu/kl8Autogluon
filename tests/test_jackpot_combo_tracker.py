"""Jackpot combo block: the random baseline must be for the tickets actually compared.

The block used to compare the 150-ticket combined pool with a 75-ticket baseline
("显著>随机 13%") and quoted a CI frozen on a 48-day sample. 150 random tickets
reach >=7 on about 23.1% of draws, inside that interval.
"""

from __future__ import annotations

import json
import sys
from math import comb
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Tools"))

import jackpot_combo_tracker as jc  # noqa: E402


def _single_ticket_tail(k: int) -> float:
    """P(Hypergeom(80, 20, 10) >= k), written out independently of the module."""
    return sum(comb(10, i) * comb(70, 20 - i) for i in range(k, 11)) / comb(80, 20)


def test_baseline_is_one_minus_miss_power_n_on_the_exact_single_ticket_tail():
    p7 = _single_ticket_tail(7)
    assert p7 == pytest.approx(0.0017528, rel=1e-4)
    assert jc.random_any_ge(1, 7) == pytest.approx(p7, abs=1e-15)
    for n in (75, 150, 300):
        assert jc.random_any_ge(n, 7) == pytest.approx(1 - (1 - p7) ** n, abs=1e-12)
    assert jc.random_any_ge(0, 7) == 0.0


def test_baseline_depends_on_the_number_of_tickets():
    # the old text held 150 tickets against the 75-ticket figure (13%)
    assert jc.random_any_ge(75, 7) == pytest.approx(0.1233, abs=5e-4)
    assert jc.random_any_ge(150, 7) == pytest.approx(0.2314, abs=5e-4)
    assert jc.random_any_ge(150, 6) == pytest.approx(0.8644, abs=5e-4)
    assert jc.random_any_ge(150, 8) == pytest.approx(0.0210, abs=5e-4)


def _render(tmp_path, monkeypatch) -> str:
    tracker = tmp_path / "_jackpot_combo_tracker.json"
    days = {
        f"2026-03-{d:02d}": {
            "cell10_max": 6,
            "jack10_max": 5,
            "combined_max": 7 if d % 3 == 0 else 6,
            "actual_known": True,
        }
        for d in range(1, 11)
    }
    tracker.write_text(json.dumps({"days": days}), encoding="utf-8")
    monkeypatch.setattr(jc, "PRED_BASE", tmp_path)
    monkeypatch.setattr(jc, "TRACKER_PATH", tracker)
    monkeypatch.setattr(jc, "DATA_FILE", tmp_path / "missing.csv")
    return jc.render_markdown("2026-11-10")


def test_markdown_gives_each_row_the_baseline_for_its_own_ticket_count(
    tmp_path, monkeypatch
):
    md = _render(tmp_path, monkeypatch)
    assert "历史 tail (N=10 天, 2026-03-01 ~ 2026-03-10)" in md
    baseline = next(line for line in md.splitlines() if line.startswith("> 随机基线"))
    assert "独立近似" in baseline
    assert "单策略 75 组 P(≥6)=63.2%, P(≥7)=12.3%, P(≥8)=1.1%" in baseline
    assert "组合 150 组 P(≥6)=86.4%, P(≥7)=23.1%, P(≥8)=2.1%" in baseline


def test_markdown_has_no_frozen_ci_or_significance_claim(tmp_path, monkeypatch):
    md = _render(tmp_path, monkeypatch)
    for stale in (
        "显著>随机",
        "bootstrap 95%CI",
        "[22.9%, 47.9%]",
        "per-group lift",
        "48 天",
        "35% ± 12pp",
    ):
        assert stale not in md
    assert "57.5% 返奖率" in md  # the EV ceiling stays
