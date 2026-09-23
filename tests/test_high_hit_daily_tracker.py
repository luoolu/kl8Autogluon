"""The daily ledger preserves choices and grades only their exact draw issue."""

from copy import deepcopy
from datetime import datetime
from zoneinfo import ZoneInfo

import pytest

from Tools import high_hit_daily_tracker as tracker


def analysis():
    return {
        "target_date": "2026-09-23",
        "target_issue": 2026256,
        "latest_draw": {"issue": 2026255, "date": "2026-09-22"},
        "baseline": {"p40": 0.07088585, "p45": 0.02102405},
        "candidates": {
            "shrink40_14": {"method": "A", "numbers": list(range(1, 21))},
            "freq45_14": {"method": "B", "numbers": list(range(11, 31))},
        },
        "shortlist40": [],
        "shortlist45": [],
        "intersections": {
            "primary": {"numbers": list(range(11, 21)), "size": 10},
            "combined": {"numbers": [], "size": 0},
        },
        "source_audit": {},
    }


def now(value="2026-09-23T16:00:00"):
    return datetime.fromisoformat(value).replace(tzinfo=ZoneInfo("Asia/Shanghai"))


def draw(issue=2026256, day="2026-09-23"):
    return {
        "issue": issue,
        "date": day,
        "numbers": list(range(1, 9)) + list(range(31, 43)),
    }


def test_rerun_freezes_original_choices_and_timestamp():
    first = tracker.update_history(None, analysis(), [], now())
    changed = analysis()
    changed["candidates"]["shrink40_14"]["numbers"] = list(range(41, 61))
    second = tracker.update_history(first, changed, [], now("2026-09-23T17:00:00"))
    assert second == first
    assert second["entries"][0]["record_kind"] == "local_pre_draw"


def test_matching_issue_settles_frozen_pools_and_intersection_once():
    original = tracker.update_history(None, analysis(), [], now())
    result = tracker.update_history(
        original, analysis(), [draw()], now("2026-09-24T09:00:00")
    )
    entry = result["entries"][0]
    settled = entry["settlement"]
    assert settled["candidates"]["shrink40_14"]["hits"] == 8
    assert settled["candidates"]["shrink40_14"]["ge40"] is True
    assert settled["candidates"]["shrink40_14"]["ge45"] is False
    assert settled["intersections"]["primary"]["hits"] == 0
    assert settled["intersections"]["combined"]["rate"] is None
    assert settled["intersections"]["combined"]["ge40"] is None
    assert original["entries"][0]["settlement"] is None
    assert (
        tracker.update_history(result, analysis(), [draw()], now("2026-09-25T09:00:00"))
        == result
    )


def test_missing_draw_is_pending_and_wrong_date_is_not_scored():
    ledger = tracker.update_history(
        None, analysis(), [draw(2026257, "2026-09-24")], now()
    )
    assert ledger["entries"][0]["settlement"] is None
    resolved = tracker.update_history(
        ledger, analysis(), [draw(day="2026-09-24")], now()
    )
    entry = resolved["entries"][0]
    assert entry["settlement"] is None
    assert entry["target_resolution"]["status"] == "invalid_target_date"


def test_market_closure_does_not_block_correctly_dated_forecast(tmp_path):
    first = analysis()
    closed = tracker.update_history(None, first, [], now())
    reopened = analysis()
    reopened["target_date"] = "2026-09-24"
    resumed = tracker.update_history(closed, reopened, [], now("2026-09-24T16:00:00"))
    settled = tracker.update_history(
        resumed, reopened, [draw(day="2026-09-24")], now("2026-09-25T08:00:00")
    )
    assert len(settled["entries"]) == 2
    assert settled["entries"][0]["settlement"] is None
    assert (
        settled["entries"][0]["analysis_sha256"]
        == closed["entries"][0]["analysis_sha256"]
    )
    assert settled["entries"][0]["target_resolution"]["status"] == "invalid_target_date"
    assert settled["entries"][1]["settlement"]["candidates"]["shrink40_14"]["hits"] == 8
    assert "无对应开奖" in tracker.render_history(settled)
    tracker.write_reports(tmp_path, settled, 2026256, "2026-09-24")
    assert "无对应开奖" in (tmp_path / "2026-09-23" / "HIGH_HIT_40_45.md").read_text()
    assert "8/20" in (tmp_path / "2026-09-24" / "HIGH_HIT_40_45.md").read_text()


def test_refreshed_data_cannot_replace_first_forecast_for_same_date():
    first = analysis()
    first["target_issue"] = 2026254
    ledger = tracker.update_history(None, first, [], now())
    new = analysis()
    new["candidates"]["shrink40_14"]["numbers"] = list(range(41, 61))
    result = tracker.update_history(ledger, new, [draw()], now("2026-09-24T08:00:00"))
    assert len(result["entries"]) == 1
    assert result["entries"][0]["analysis"] == first
    assert result["entries"][0]["settlement"] is None
    assert result["entries"][0]["target_resolution"]["status"] == "invalid_target_date"


def test_next_day_write_refreshes_yesterdays_settled_artifacts(tmp_path):
    initial = tracker.update_history(None, analysis(), [], now())
    tracker.write_reports(tmp_path, initial, 2026256)
    next_day = analysis()
    next_day["target_date"] = "2026-09-24"
    next_day["target_issue"] = 2026257
    updated = tracker.update_history(
        initial, next_day, [draw()], now("2026-09-24T09:00:00")
    )
    tracker.write_reports(tmp_path, updated, 2026257)
    yesterday = (tmp_path / "2026-09-23" / "HIGH_HIT_40_45.md").read_text()
    assert "8/20" in yesterday
    assert "状态：待对应期开奖" not in yesterday
    assert (
        "状态：待对应期开奖"
        in (tmp_path / "2026-09-24" / "HIGH_HIT_40_45.md").read_text()
    )


@pytest.mark.parametrize(
    "stamp", ["2026-09-23T21:30:00", "2026-09-24T08:00:00", "2026-09-22T08:00:00"]
)
def test_backfill_or_off_date_is_separate_from_local_pre_draw(stamp):
    ledger = tracker.update_history(None, analysis(), [], now(stamp))
    assert ledger["entries"][0]["record_kind"] == "retrospective_or_off_date"


def test_known_outcome_cannot_be_registered_as_pre_draw():
    ledger = tracker.update_history(None, analysis(), [draw()], now())
    assert ledger["entries"][0]["record_kind"] == "retrospective_or_off_date"


def test_corrupt_frozen_analysis_and_corrected_outcome_fail_loudly():
    ledger = tracker.update_history(None, analysis(), [draw()], now())
    corrupt = deepcopy(ledger)
    corrupt["entries"][0]["analysis"]["candidates"]["shrink40_14"]["numbers"][0] = 80
    with pytest.raises(ValueError, match="hash"):
        tracker.update_history(corrupt, analysis(), [], now())
    corrected = draw()
    corrected["numbers"][-1] = 80
    with pytest.raises(ValueError, match="outcome"):
        tracker.update_history(ledger, analysis(), [corrected], now())


def test_unknown_ledger_schema_is_not_overwritten():
    with pytest.raises(ValueError, match="schema"):
        tracker.update_history(
            {"schema_version": 99, "entries": []}, analysis(), [], now()
        )


def test_write_daily_artifacts_keeps_history_bytes_on_rerun(tmp_path):
    ledger = tracker.update_history(None, analysis(), [], now())
    tracker.write_reports(tmp_path, ledger, 2026256)
    saved = (tmp_path / "high_hit_40_45_history.json").read_bytes()
    tracker.write_reports(tmp_path, ledger, 2026256)
    assert (tmp_path / "high_hit_40_45_history.json").read_bytes() == saved
    daily = (tmp_path / "2026-09-23" / "HIGH_HIT_40_45.md").read_text()
    assert "2026256" in daily
    assert "01 02 03" in daily
    assert "11 12 13" in daily
    assert (tmp_path / "HIGH_HIT_40_45_TRACKER.md").exists()


def test_shortlists_compare_with_same_count_from_frozen_eligible_universe():
    report = analysis()
    report["control_universe"] = [
        {"method": "A", "numbers": list(range(1, 21))},
        {"method": "B", "numbers": list(range(11, 31))},
        {"method": "C", "numbers": list(range(41, 61))},
    ]
    report["shortlist45"] = report["control_universe"][:2]
    ledger = tracker.update_history(None, report, [], now())
    ledger = tracker.update_history(
        ledger, report, [draw()], now("2026-09-24T08:00:00")
    )
    comparison = ledger["entries"][0]["settlement"]["selection_comparison"][
        "shortlist45"
    ]
    assert comparison["k"] == 2
    assert comparison["universe_size"] == 3
    assert comparison["selected_any40"] is True
    assert comparison["selected_any45"] is False
    assert comparison["random_any40"] == pytest.approx(2 / 3)
    assert comparison["random_any45"] == 0
    assert comparison["selected_density"] == pytest.approx(8 / 40)
    assert comparison["random_density"] == pytest.approx(10 / 60)
    assert (
        ledger["entries"][0]["settlement"]["selection_comparison"]["shortlist40"]
        is None
    )
    markdown = tracker.render_history(ledger)
    assert "66.67%" in markdown
    assert "100.00%" in markdown
