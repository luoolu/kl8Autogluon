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


def with_shortlists():
    report = analysis()
    report["control_universe"] = [
        {"method": "A", "numbers": list(range(1, 21))},
        {"method": "B", "numbers": list(range(11, 31))},
        {"method": "C", "numbers": list(range(41, 61))},
    ]
    report["shortlist40"] = [report["control_universe"][0]]
    report["shortlist45"] = report["control_universe"][1:]
    return report


def test_new_entry_freezes_pairwise_disjoint_tickets_from_frozen_shortlists():
    ledger = tracker.update_history(None, with_shortlists(), [], now())
    entry = ledger["entries"][0]
    frozen = entry["disjoint_tickets"]
    assert frozen["recorded_at"] == entry["recorded_at"]
    assert frozen["record_kind"] == "local_pre_draw"
    payload = frozen["payload"]
    tickets = payload["tickets"]
    # Interleaved sources: shrink40 top pool, then freq45 top, then next ones.
    assert [t["source_method"] for t in tickets] == ["A", "B", "C"]
    numbers = [n for t in tickets for n in t["numbers"]]
    assert len(numbers) == len(set(numbers)) == 60
    assert payload["exact_p_any40"] == pytest.approx(0.21102, abs=1e-5)
    assert payload["exact_p_any45"] == pytest.approx(0.06305, abs=1e-5)
    assert payload["reference"]["shortlist40_exact_p_any40"] == pytest.approx(
        0.070886, abs=1e-5
    )
    assert frozen["record_sha256"] == tracker._addendum_hash(frozen)
    rerun = tracker.update_history(
        ledger, with_shortlists(), [], now("2026-09-23T18:00:00")
    )
    assert rerun == ledger


def test_older_entry_gets_disjoint_addendum_once_without_touching_analysis():
    ledger = tracker.update_history(None, with_shortlists(), [], now())
    del ledger["entries"][0]["disjoint_tickets"]
    sha = ledger["entries"][0]["analysis_sha256"]
    later = tracker.update_history(
        ledger, with_shortlists(), [], now("2026-09-23T17:00:00")
    )
    entry = later["entries"][0]
    assert entry["analysis_sha256"] == sha
    assert entry["recorded_at"] != entry["disjoint_tickets"]["recorded_at"]
    assert entry["disjoint_tickets"]["record_kind"] == "local_pre_draw"
    # After the draw is known nothing may be added retroactively.
    known = tracker.update_history(
        ledger, with_shortlists(), [draw()], now("2026-09-23T17:00:00")
    )
    assert "disjoint_tickets" not in known["entries"][0]


def test_disjoint_tickets_settle_and_render_with_exact_expectation(tmp_path):
    ledger = tracker.update_history(None, with_shortlists(), [], now())
    ledger = tracker.update_history(
        ledger, with_shortlists(), [draw()], now("2026-09-24T08:00:00")
    )
    settled = ledger["entries"][0]["settlement"]["disjoint_tickets"]
    # C keeps 51-60 and pads with the unvoted 31-40, which the draw contains.
    assert [t["hits"] for t in settled["tickets"]] == [8, 2, 10]
    assert settled["any40"] is True and settled["any45"] is True
    assert settled["density"] == pytest.approx(20 / 60)
    corrupt = deepcopy(ledger)
    corrupt["entries"][0]["disjoint_tickets"]["payload"]["tickets"][0]["numbers"][0] = (
        80
    )
    with pytest.raises(ValueError, match="hash"):
        tracker.update_history(corrupt, with_shortlists(), [], now())
    tracker.write_reports(tmp_path, ledger, 2026256)
    daily = (tmp_path / "2026-09-23" / "HIGH_HIT_40_45.md").read_text()
    assert "互不重号" in daily and "21.10%" in daily
    history = (tmp_path / "HIGH_HIT_40_45_TRACKER.md").read_text()
    assert "互不重号" in history
    # Intersection rows use their human-readable labels, not raw keys.
    assert "|shortlist40|" not in history.split("## 事前选前三池")[0]


def test_history_shows_size_matched_random_expectation_per_row():
    ledger = tracker.update_history(None, analysis(), [], now())
    ledger = tracker.update_history(
        ledger, analysis(), [draw()], now("2026-09-24T08:00:00")
    )
    markdown = tracker.render_history(ledger)
    # 20-number pool: P(>=8)=7.09%, P(>=9)=2.10%; 10-number intersection: P(>=4)
    assert "|40% 收缩频率|1|8.000|40.00%|1/1（随机0.07）|0/1（随机0.02）|" in markdown
    p40 = sum(
        tracker.comb(20, h) * tracker.comb(60, 10 - h) for h in range(4, 11)
    ) / tracker.comb(80, 10)
    assert f"（随机{p40:.2f}）" in markdown
    assert tracker.null_tail_for_size(20, 40) == pytest.approx(0.0708858, abs=1e-6)
    # 4 numbers: both tiers need 2 hits; 7 numbers: 40% needs 3, 45% needs 4.
    assert tracker.null_tail_for_size(4, 45) == tracker.null_tail_for_size(4, 40)
    assert tracker.null_tail_for_size(7, 45) < tracker.null_tail_for_size(7, 40)


def test_no_addendum_when_target_date_already_drawn_under_other_issue():
    ledger = tracker.update_history(None, with_shortlists(), [], now())
    del ledger["entries"][0]["disjoint_tickets"]
    other_issue = draw(issue=2026299, day="2026-09-23")
    later = tracker.update_history(
        ledger, with_shortlists(), [other_issue], now("2026-09-23T22:00:00")
    )
    assert "disjoint_tickets" not in later["entries"][0]


def test_addendum_hash_covers_timing_and_malformed_addendum_fails():
    ledger = tracker.update_history(None, with_shortlists(), [], now())
    relabelled = deepcopy(ledger)
    relabelled["entries"][0]["disjoint_tickets"]["record_kind"] = "x"
    with pytest.raises(ValueError, match="hash"):
        tracker.update_history(relabelled, with_shortlists(), [], now())
    empty = deepcopy(ledger)
    empty["entries"][0]["disjoint_tickets"] = {}
    with pytest.raises(ValueError, match="disjoint"):
        tracker.update_history(empty, with_shortlists(), [], now())


def test_daily_report_shows_pipeline_health_banner(tmp_path):
    ledger = tracker.update_history(None, analysis(), [], now())
    folder = tmp_path / "2026-09-23"
    folder.mkdir()
    (folder / "pipeline_health.json").write_text(
        '{"status": "degraded", "issues": [{"category": "AutoGluon", "today": 64,'
        ' "baseline": 104, "kind": "dropped"}]}'
    )
    tracker.write_reports(tmp_path, ledger, 2026256)
    daily = (folder / "HIGH_HIT_40_45.md").read_text()
    assert "流水线健康检查未通过" in daily and "AutoGluon 64/104" in daily
    (folder / "pipeline_health.json").write_text('{"status": "ok", "issues": []}')
    tracker.write_reports(tmp_path, ledger, 2026256)
    daily = (folder / "HIGH_HIT_40_45.md").read_text()
    assert "流水线健康检查未通过" not in daily and "流水线健康：正常" in daily


@pytest.mark.parametrize(
    "payload",
    [
        '{"status": "degraded", "issues": null}',
        '{"status": "degraded", "issues": [{"category": "AG"}]}',
        '{"status": "degraded", "issues": [{"category": "AG", "today": 1, "baseline": "104"}]}',
        '{"status": "degraded", "issues": [{"category": "AG", "today": 1, "baseline": null}]}',
        '{"status": "degraded", "issues": ["junk"]}',
        '{"status": 5}',
        "[1, 2]",
    ],
)
def test_malformed_health_file_never_breaks_rendering(tmp_path, payload):
    ledger = tracker.update_history(None, analysis(), [], now())
    folder = tmp_path / "2026-09-23"
    folder.mkdir()
    (folder / "pipeline_health.json").write_text(payload)
    tracker.write_reports(tmp_path, ledger, 2026256)
    daily = (folder / "HIGH_HIT_40_45.md").read_text()
    assert "2026256" in daily


def test_check_failed_health_has_its_own_banner(tmp_path):
    ledger = tracker.update_history(None, analysis(), [], now())
    folder = tmp_path / "2026-09-23"
    folder.mkdir()
    (folder / "pipeline_health.json").write_text(
        '{"status": "check_failed", "issues": []}'
    )
    tracker.write_reports(tmp_path, ledger, 2026256)
    assert "健康检查自身出错" in (folder / "HIGH_HIT_40_45.md").read_text()
