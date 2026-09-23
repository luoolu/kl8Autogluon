"""Daily high-hit analysis: no outcome leakage and honest denominators."""

import csv
import importlib.util
import json
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture(scope="module")
def analysis():
    path = Path(__file__).resolve().parents[1] / "Tools/high_hit_daily_analysis.py"
    if not path.exists():
        return SimpleNamespace()
    spec = importlib.util.spec_from_file_location("high_hit_daily_analysis", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_data(path, draws):
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["issue", "date"] + [f"num_{i}" for i in range(1, 21)])
        for draw in draws:
            writer.writerow([draw["issue"], draw["date"], *draw["numbers"]])


def write_snapshot(root, day, previous, rows):
    folder = root / day
    folder.mkdir(exist_ok=True)
    (folder / "ALL_METHODS_PREDICTIONS.json").write_text(
        json.dumps({"date": day, "predictions": rows})
    )
    (folder / "daily_report.json").write_text(
        json.dumps(
            {"date": day, "data_date": previous, "generated_at": day + "T06:00:00"}
        )
    )
    (folder / "predictions.csv").write_text("timestamp\n" + day + " 06:00:00\n")
    return folder


def pool(method, hits):
    return {
        "method": method,
        "size": 20,
        "numbers": list(range(1, hits + 1)) + list(range(21, 41 - hits)),
    }


@pytest.fixture
def archive(tmp_path):
    root = tmp_path / "forecasts"
    root.mkdir()
    # Calendar gaps cannot change the 7/14/30-issue windows.
    dates = [(date(2026, 8, 1) + timedelta(days=i * 2)).isoformat() for i in range(34)]
    draws = [
        {"issue": 2026001 + i, "date": day, "numbers": list(range(1, 21))}
        for i, day in enumerate(dates[:33])
    ]
    for i in range(1, 33):
        recent = i >= 26
        rows = [pool("alpha", 4 if recent else 8), pool("beta", 9 if recent else 5)]
        rows.append({**rows[0], "method": "z_alpha_alias"})
        rows.append(pool("gamma", 3))
        write_snapshot(root, dates[i], dates[i - 1], rows)
    today_rows = [
        {
            "method": "alpha",
            "size": 20,
            "numbers": list(range(1, 11)) + list(range(21, 31)),
        },
        {
            "method": "beta",
            "size": 20,
            "numbers": list(range(6, 16)) + list(range(41, 51)),
        },
        {"method": "gamma", "size": 20, "numbers": list(range(6, 26))},
    ]
    write_snapshot(root, dates[33], dates[32], today_rows)
    md = root / dates[33] / "YESTERDAY_HITS.md"
    md.write_text(f"# 昨日日报命中回顾 — {dates[32]}\n\n仅展示高命中方法。\n")
    data = tmp_path / "draws.csv"
    write_data(data, draws)
    return SimpleNamespace(root=root, data=data, dates=dates, draws=draws, md=md)


def test_statistics_use_issue_windows_and_observed_denominators(analysis):
    rows = [{"issue": 1, "hits": 20}, {"issue": 9, "hits": 8}, {"issue": 10, "hits": 9}]
    stats = analysis.method_statistics(rows, list(range(1, 15)))
    assert stats["recent7"]["n_observations"] == 2
    assert stats["recent7"]["n_ge8"] == 2
    assert stats["recent7"]["p_ge9"] == 0.5
    assert stats["previous7"]["n_observations"] == 1
    assert stats["trend"]["mean_hits_delta"] == -11.5
    zero = analysis.method_statistics([], list(range(1, 15)))
    assert zero["recent7"]["p_ge8"] is None
    assert zero["recent7"]["p_ge8_ci95"] is None
    no_success = analysis.method_statistics(
        [{"issue": 14, "hits": 4}], list(range(1, 15))
    )
    assert no_success["recent7"]["p_ge8"] == 0
    assert no_success["recent7"]["p_ge8_ci95"][1] > 0


def test_builder_selects_current_numbers_and_never_uses_target_outcome(
    analysis, archive
):
    before = analysis.build_analysis(archive.data, archive.root, archive.dates[-1])
    assert before["target_issue"] == 2026034
    assert before["candidates"]["shrink40_14"]["method"] == "alpha"
    assert before["candidates"]["freq45_14"]["method"] == "beta"
    assert before["intersection"]["numbers"] == [6, 7, 8, 9, 10]
    stats = before["candidates"]["shrink40_14"]["statistics"]
    assert stats["recent7"]["mean_hits"] == 4
    assert stats["previous7"]["mean_hits"] == 8
    assert stats["recent14"]["n_observations"] == 14
    assert stats["recent14"]["p_ge8"] == 0.5
    assert before["baseline"]["p40"] == pytest.approx(0.070885852, abs=1e-8)
    assert len(before["shortlist40"]) == 3
    assert before["intersections"]["combined"]["distinct_pool_count"] == 3
    assert before["intersections"]["combined"]["numbers"] == [6, 7, 8, 9, 10]
    write_data(
        archive.data,
        archive.draws
        + [
            {
                "issue": 2026034,
                "date": archive.dates[-1],
                "numbers": list(range(41, 61)),
            }
        ],
    )
    after = analysis.build_analysis(archive.data, archive.root, archive.dates[-1])
    assert after["candidates"] == before["candidates"]
    assert after["replay"] == before["replay"]
    assert after["latest_draw"]["issue"] == 2026033
    json.dumps(after, allow_nan=False)


def test_censored_markdown_is_provenance_not_probability_denominator(analysis, archive):
    result = analysis.build_analysis(archive.data, archive.root, archive.dates[-1])
    reports = result["source_audit"]["yesterday_reports"]
    assert reports["n_reports"] == 1
    latest = reports["latest"]
    assert latest["draw_date"] == archive.dates[-2]
    assert latest["report_folder_date"] == archive.dates[-1]
    assert len(latest["sha256"]) == 64
    assert latest["reconstructed"]["n_valid_methods"] == 4
    assert latest["reconstructed"]["n_distinct_pools"] == 3
    assert latest["reconstructed"]["n40"] == 1
    assert latest["reconstructed"]["methods45"] == ["beta"]
    # A censored report cannot change the authoritative all-method history.
    archive.md.write_text(archive.md.read_text() + "| invented_winner | 20/20 |\n")
    refreshed = analysis.build_analysis(archive.data, archive.root, archive.dates[-1])
    assert refreshed["candidates"] == result["candidates"]
    assert (
        refreshed["source_audit"]["yesterday_reports"]["latest"]["sha256"]
        != latest["sha256"]
    )


def test_missing_history_consumes_issues_and_never_fills_observations(
    analysis, archive
):
    for day in archive.dates[25:33]:
        (archive.root / day / "daily_report.json").unlink()
    result = analysis.build_analysis(archive.data, archive.root, archive.dates[-1])
    assert result["candidates"]["shrink40_14"] is None
    assert result["candidates"]["freq45_14"] is None
    assert result["intersection"]["valid"] is False
    assert result["intersection"]["null_p40"] is None
    assert len(result["source_audit"]["excluded_snapshots"]) == 9


def test_today_snapshot_requires_strict_metadata(analysis, archive):
    path = archive.root / archive.dates[-1] / "daily_report.json"
    report = json.loads(path.read_text())
    report["generated_at"] = archive.dates[-1] + "T22:00:00"
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="generated_at"):
        analysis.build_analysis(archive.data, archive.root, archive.dates[-1])


def test_intersection_deduplicates_pools_and_empty_is_not_success(analysis):
    a = {"method": "a", "numbers": list(range(1, 21))}
    duplicate = {"method": "alias", "numbers": list(range(1, 21))}
    summary = analysis.intersection_summary([a, duplicate])
    assert summary["size"] == 20
    assert summary["distinct_pool_count"] == 1
    assert summary["method_count"] == 2
    assert summary["degenerate_same_pool"] is True
    assert summary["null_p40"] == pytest.approx(0.070885852, abs=1e-8)
    disjoint = analysis.intersection_summary(
        [a, {"method": "b", "numbers": list(range(21, 41))}]
    )
    assert disjoint["size"] == 0
    assert disjoint["null_p40"] is None
    assert disjoint["null_p45"] is None


def test_replay_controls_use_exact_same_valid_draws_as_each_rule(analysis, archive):
    result = analysis.build_analysis(archive.data, archive.root, archive.dates[-1])
    replay = result["replay"]["recent30"]["shrink40_14"]
    assert replay["n_draws"] == 25
    assert replay["controls"]["fixed20"]["n_draws"] == 25
    assert replay["controls"]["random20"]["n_draws"] == 25
    assert replay["controls"]["fixed20"]["mean_hits"] == 20
    assert result["replay"]["strict_prospective_verified"] is False


def test_target_inside_missing_draw_history_is_rejected(analysis, archive):
    with pytest.raises(ValueError, match="absent inside"):
        analysis.build_analysis(archive.data, archive.root, "2026-08-02")


def test_control_universe_deduplicates_today_and_requires_recent_history(
    analysis, archive
):
    path = archive.root / archive.dates[-1] / "ALL_METHODS_PREDICTIONS.json"
    snapshot = json.loads(path.read_text())
    snapshot["predictions"].append({**snapshot["predictions"][0], "method": "zz_alias"})
    snapshot["predictions"].append(pool("new_without_history", 2))
    path.write_text(json.dumps(snapshot))
    result = analysis.build_analysis(archive.data, archive.root, archive.dates[-1])
    assert [pool["method"] for pool in result["control_universe"]] == [
        "alpha",
        "beta",
        "gamma",
    ]
    assert result["control_universe"][0]["numbers"] == list(range(1, 11)) + list(
        range(21, 31)
    )
    for day in archive.dates[25:33]:
        (archive.root / day / "daily_report.json").unlink()
    sparse = analysis.build_analysis(archive.data, archive.root, archive.dates[-1])
    assert sparse["control_universe"] == []


def test_markdown_audit_includes_archive_older_than_snapshot_window(analysis, tmp_path):
    root = tmp_path / "forecasts"
    root.mkdir()
    dates = [(date(2026, 1, 1) + timedelta(days=i)).isoformat() for i in range(107)]
    draws = [
        {"issue": 2026001 + i, "date": day, "numbers": list(range(1, 21))}
        for i, day in enumerate(dates[:-1])
    ]
    data = tmp_path / "draws.csv"
    write_data(data, draws)
    write_snapshot(root, dates[-1], dates[-2], [pool("alpha", 8)])
    oldest = root / dates[1]
    oldest.mkdir()
    (oldest / "YESTERDAY_HITS.md").write_text(f"# 昨日日报命中回顾 — {dates[0]}\n")
    result = analysis.build_analysis(data, root, dates[-1])
    reports = result["source_audit"]["yesterday_reports"]
    assert reports["n_reports"] == 1
    assert reports["reports"][0]["draw_date"] == "2026-01-01"
    assert reports["reports"][0]["heading_matches_previous_draw"] is True
    assert reports["reports"][0]["reconstructed"] is None


def test_markdown_heading_mismatch_is_explicitly_audited(analysis, archive):
    archive.md.write_text(f"# 昨日日报命中回顾 — {archive.dates[-3]}\n")
    result = analysis.build_analysis(archive.data, archive.root, archive.dates[-1])
    latest = result["source_audit"]["yesterday_reports"]["latest"]
    assert latest["heading_matches_previous_draw"] is False
    assert latest["draw_date"] == archive.dates[-3]
