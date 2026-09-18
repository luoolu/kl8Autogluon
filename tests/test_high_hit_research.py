"""E146 contracts: valid equal-size pools and selection before each outcome."""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture(scope="module")
def research():
    path = Path(__file__).resolve().parents[1] / "Tools/high_hit_research.py"
    if not path.exists():
        return SimpleNamespace()
    spec = importlib.util.spec_from_file_location("high_hit_research", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def pool(method, numbers=None, size=20):
    return {
        "method": method,
        "category": "test",
        "numbers": list(range(1, 21)) if numbers is None else numbers,
        "size": size,
    }


def test_invalid_pools_are_rejected_without_padding_and_aliases_deduped(research):
    rows = [
        pool("z_alias"),
        pool("a_canonical"),
        pool("short", list(range(1, 20))),
        pool("repeated", [1] * 20),
        pool("outside", list(range(62, 82))),
        pool("empty", []),
        pool("wrong_size", size=19),
    ]
    pools, audit = research.validate_pools(rows)
    assert len(pools) == 1
    assert pools[0]["method"] == "a_canonical"
    assert pools[0]["aliases"] == ["a_canonical", "z_alias"]
    assert pools[0]["numbers"] == list(range(1, 21))
    assert audit["valid_rows"] == 2
    assert audit["duplicate_rows"] == 1
    assert audit["rejected_rows"] == 5


def test_pool_selection_ignores_current_and_future_outcomes(research):
    pools, _ = research.validate_pools([pool("a"), pool("b", list(range(21, 41)))])
    history = {
        "a": [{"issue": i, "hits": 8} for i in range(1, 8)],
        "b": [{"issue": i, "hits": 4} for i in range(1, 8)],
    }
    before = research.select_pool("freq40_14", pools, history, list(range(1, 8)), 8)
    history["b"] += [{"issue": i, "hits": 20} for i in range(8, 40)]
    after = research.select_pool("freq40_14", pools, history, list(range(1, 8)), 8)
    assert before["method"] == after["method"] == "a"


def test_window_counts_issues_including_absent_method_not_calendar_days(research):
    pools, _ = research.validate_pools([pool("a")])
    history = {"a": [{"issue": i, "hits": 12} for i in range(1, 8)]}
    # Those seven observations are stale: the latest 14 draw issues are 8..21.
    assert (
        research.select_pool("freq40_14", pools, history, list(range(1, 22)), 22)
        is None
    )


def test_last_winner_requires_previous_issue_and_never_reuses_old_pool(research):
    pools, _ = research.validate_pools(
        [pool("a", list(range(41, 61))), pool("b", list(range(61, 81)))]
    )
    history = {
        "a": [{"issue": 3, "hits": 10}],
        "b": [{"issue": 2, "hits": 20}, {"issue": 3, "hits": 6}],
    }
    chosen = research.select_pool("yesterday_best", pools, history, [1, 2, 3], 4)
    assert chosen["method"] == "a"
    assert chosen["numbers"] == list(range(41, 61))


def test_walk_forward_selects_before_scoring_and_retains_issue_order(research):
    draws = [
        {"issue": 3, "date": "2026-02-26", "numbers": list(range(21, 41))},
        {"issue": 1, "date": "2026-02-14", "numbers": list(range(1, 21))},
        {"issue": 2, "date": "2026-02-25", "numbers": list(range(1, 21))},
    ]
    pools, _ = research.validate_pools([pool("a"), pool("b", list(range(21, 41)))])
    snapshots = {i: {"pools": pools} for i in (1, 2, 3)}
    rows = research.walk_forward(draws, snapshots, first_issue=2)
    picked = [r for r in rows if r["rule"] == "yesterday_best"]
    assert [r["issue"] for r in picked] == [2, 3]
    assert [r["method"] for r in picked] == ["a", "a"]
    assert [r["hits"] for r in picked] == [20, 0]


def test_null_tail_and_bh_match_independent_values(research):
    assert research.null_tail(8) == pytest.approx(0.070885852, abs=1e-8)
    assert research.null_tail(10) == pytest.approx(0.004742650, abs=1e-8)
    assert research.bh_qvalues([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.04, 0.04])


def test_summary_uses_draw_level_denominators_and_bootstrap_is_reproducible(research):
    rows = [{"issue": i, "hits": h} for i, h in enumerate([4, 8, 9, 10], 1)]
    a = research.summarize(rows, n_boot=1000)
    b = research.summarize(rows, n_boot=1000)
    assert a == b
    assert a["n_draws"] == 4
    assert a["mean_hits"] == 7.75
    assert a["p_ge8"] == 0.75
    assert a["p_ge9"] == 0.5
    assert a["p_ge10"] == 0.25
    assert a["mean_ci95"][0] <= 7.75 <= a["mean_ci95"][1]


def test_snapshot_gate_rejects_postdraw_report_and_exposes_provenance_limits(
    research, tmp_path
):
    folder = tmp_path / "2026-09-18"
    folder.mkdir()
    draws = [{"date": "2026-09-17", "issue": 2026250, "numbers": list(range(1, 21))}]
    (folder / "ALL_METHODS_PREDICTIONS.json").write_text(
        json.dumps({"date": folder.name, "predictions": [pool("a")]})
    )
    report = {
        "date": folder.name,
        "generated_at": "2026-09-18T05:00:00",
        "data_date": "2026-09-17",
    }
    path = folder / "daily_report.json"
    path.write_text(json.dumps(report))
    (folder / "predictions.csv").write_text("timestamp\n2026-09-18 05:00:00\n")
    loaded = research.load_snapshot(folder, draws)
    assert loaded["audit"]["metadata_checks_passed"] is True
    assert loaded["audit"]["strict_prospective_verified"] is False
    assert loaded["audit"]["cutoff_issue"] == 2026250
    report["generated_at"] = "2026-09-18T22:00:00"
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="generated_at"):
        research.load_snapshot(folder, draws)


def test_zero_tail_events_still_have_positive_exact_upper_bound(research):
    rows = [{"issue": i, "hits": 5} for i in range(39)]
    summary = research.summarize(rows)
    assert summary["p_ge10"] == 0
    assert summary["p_ge10_ci95"][0] == 0
    assert summary["p_ge10_ci95"][1] == pytest.approx(0.0902511, abs=1e-6)


def test_shrinkage_penalizes_shorter_histories_when_frequencies_are_noisy(research):
    pools, _ = research.validate_pools([pool("a"), pool("b", list(range(21, 41)))])
    history = {
        "a": [{"issue": i, "hits": 8 if i <= 3 else 4} for i in range(1, 8)],
        "b": [{"issue": i, "hits": 8 if i <= 5 else 4} for i in range(1, 15)],
    }
    assert (
        research.select_pool("freq40_14", pools, history, list(range(1, 15)), 15)[
            "method"
        ]
        == "a"
    )
    assert (
        research.select_pool("shrink40_14", pools, history, list(range(1, 15)), 15)[
            "method"
        ]
        == "b"
    )


def test_different_predicted_pools_with_equal_outcomes_are_distinct_hypotheses(
    research,
):
    pools, _ = research.validate_pools(
        [
            pool("a", list(range(6, 26))),
            pool("b", list(range(1, 16)) + list(range(26, 31))),
        ]
    )
    draws = [{"issue": i, "numbers": list(range(1, 21))} for i in range(1, 8)]
    table = research._method_table(draws, {i: {"pools": pools} for i in range(1, 8)}, 1)
    assert table["n_unique_histories"] == 2


@pytest.mark.parametrize("target_issue", [2026249, 2026250, 2026252])
def test_wrong_future_target_issue_is_rejected_before_filtering_history(
    research, target_issue
):
    draws = [{"issue": 2026250, "date": "2026-09-17"}]
    with pytest.raises(ValueError, match="target issue"):
        research.validate_target(draws, "2026-09-18", target_issue)


def test_historical_target_issue_must_match_its_date(research):
    draws = [
        {"issue": 2026249, "date": "2026-09-16"},
        {"issue": 2026250, "date": "2026-09-17"},
    ]
    with pytest.raises(ValueError, match="target issue"):
        research.validate_target(draws, "2026-09-17", 2026251)
    assert research.validate_target(draws, "2026-09-17", 2026250) == draws[:1]


def test_malformed_prediction_rows_are_counted_without_aborting_valid_rows(research):
    pools, audit = research.validate_pools([None, "bad row", {}, pool("valid")])
    assert [p["method"] for p in pools] == ["valid"]
    assert audit["rejected_rows"] == 3
    with pytest.raises(ValueError, match="predictions.*list"):
        research.validate_pools({"valid": pool("valid")})


def test_pareto_comparison_uses_matched_draws_and_all_four_promotion_metrics(research):
    rows = [{"issue": 1, "hits": 8}, {"issue": 2, "hits": 9}]
    control = [
        {"issue": 1, "hits": 7},
        {"issue": 2, "hits": 10},
        {"issue": 3, "hits": 0},
    ]
    comparison = research._paired_difference(rows, control)
    assert comparison["n_paired_draws"] == 2
    assert comparison["mean_hits_difference"] == 0
    assert comparison["p_ge7_difference"] == 0
    assert comparison["p_ge8_difference"] == 0.5
    assert comparison["p_ge10_difference"] == -0.5
    assert comparison["point_estimate_pareto_dominates"] is False
