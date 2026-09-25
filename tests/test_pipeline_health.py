"""Pipeline health: silent per-category model losses must be flagged loudly."""

import json

import pytest

from Tools import pipeline_health as ph


def healthy_entries():
    """AG-like quantile models (10 x 10 + 1 x 4 = 104) plus single-entry models."""
    entries = {}
    for model in range(11):
        for q in range(10 if model < 10 else 4):
            entries[f"AG_M{model}_q0.{q}"] = "AutoGluon"
    entries.update({f"NF_{i}": "NeuralForecast" for i in range(2)})
    entries.update({f"FM_{i}": "FoundationTS" for i in range(4)})
    entries.update({f"LSTM_{i}": "LSTM" for i in range(48)})
    return entries


def snap(entries):
    rows = [{"category": c} for c in entries.values()]
    return {"counts": ph.category_counts(rows), "methods": dict(entries)}


def history_of(entries, n=14, start=1):
    return [(f"2027-01-{d:02d}", snap(entries)) for d in range(start, start + n)]


def without(entries, prefix):
    return {k: v for k, v in entries.items() if not k.startswith(prefix)}


def write_snapshot(root, day, entries):
    folder = root / day
    folder.mkdir(parents=True, exist_ok=True)
    rows = [{"method": m, "category": c, "numbers": []} for m, c in entries.items()]
    (folder / ph.SNAPSHOT).write_text(json.dumps({"date": day, "predictions": rows}))


def run(root, day):
    return ph.main(["--date", day, "--forecast-dir", str(root)])


def test_category_counts_are_robust():
    rows = [{"category": "A"}, {"category": "A"}, "junk", {}, {"category": ["x"]}]
    assert ph.category_counts(rows) == {"A": 2, "unknown": 2}


def test_model_key_strips_quantile_suffixes_only():
    assert (
        ph.model_key("AG_TemporalFusionTransformer_q0.1")
        == "AG_TemporalFusionTransformer"
    )
    assert (
        ph.model_key("AG_TemporalFusionTransformer_qmean")
        == "AG_TemporalFusionTransformer"
    )
    assert ph.model_key("LSTM_cov_h192_w20") == "LSTM_cov_h192_w20"


def test_partial_quantile_gap_is_not_an_alarm():
    # 2026-09-23 pattern: two quantile entries of one model missing for a day.
    healthy = healthy_entries()
    today = {k: v for k, v in healthy.items() if k not in ("AG_M3_q0.5", "AG_M3_q0.6")}
    assert ph.assess(snap(today), history_of(healthy))["status"] == "ok"


@pytest.mark.parametrize(
    ("drop", "category", "kind"),
    [
        (("NF_",), "NeuralForecast", "missing"),
        (("AG_M0_", "AG_M1_", "AG_M2_", "AG_M3_"), "AutoGluon", "dropped"),
        (("FM_0", "FM_1"), "FoundationTS", "dropped"),
    ],
)
def test_real_incident_patterns_are_flagged(drop, category, kind):
    today = healthy_entries()
    for prefix in drop:
        today = without(today, prefix)
    result = ph.assess(snap(today), history_of(healthy_entries()))
    assert result["status"] == "degraded"
    assert [(i["category"], i["kind"]) for i in result["issues"]] == [(category, kind)]
    assert result["issues"][0]["models_gone"]


def test_single_whole_model_loss_is_flagged_even_above_count_threshold():
    today = without(healthy_entries(), "AG_M5_")  # 104 -> 94 (> 90% of 104)
    result = ph.assess(snap(today), history_of(healthy_entries()))
    assert result["status"] == "degraded"
    issue = result["issues"][0]
    assert issue["kind"] == "models_gone" and issue["models_gone"] == ["AG_M5"]
    assert issue["entries_gone"] == 10


def test_new_category_is_reported_but_not_an_issue():
    today = {**healthy_entries(), "NEW_1": "Brand_New"}
    result = ph.assess(snap(today), history_of(healthy_entries()))
    assert result["status"] == "ok" and result["new_categories"] == ["Brand_New"]


def test_short_history_and_missing_snapshot():
    assert (
        ph.assess(snap(healthy_entries()), history_of(healthy_entries(), n=2))["status"]
        == "insufficient_history"
    )
    assert (
        ph.assess(None, history_of(healthy_entries()))["status"] == "missing_snapshot"
    )


def test_acknowledged_reset_rebuilds_the_baseline():
    history = history_of(healthy_entries(), n=7)
    history += history_of(without(healthy_entries(), "NF_"), n=4, start=8)
    today = snap(without(healthy_entries(), "NF_"))
    assert ph.assess(today, history)["status"] == "degraded"
    reset = ph.assess(today, history, resets={"NeuralForecast": "2027-01-08"})
    assert reset["status"] == "ok"


def test_main_writes_reports_and_never_leaks_later_snapshots(tmp_path):
    for day in range(10, 20):
        write_snapshot(tmp_path, f"2026-09-{day}", healthy_entries())
    (tmp_path / "2026-09-15" / ph.SNAPSHOT).write_text("not json")  # skipped
    degraded = without(without(healthy_entries(), "NF_"), "AG_M0_")
    write_snapshot(tmp_path, "2026-09-20", degraded)
    assert run(tmp_path, "2026-09-20") == 1
    saved = json.loads((tmp_path / "2026-09-20" / "pipeline_health.json").read_text())
    assert saved["status"] == "degraded" and saved["n_history"] == 9
    assert "2026-09-15" not in saved["history_dates"]
    md = (tmp_path / "2026-09-20" / "PIPELINE_HEALTH.md").read_text()
    assert "NeuralForecast" in md and "AG_M0" in md and "异常" in md
    write_snapshot(tmp_path, "2026-09-21", healthy_entries())
    assert run(tmp_path, "2026-09-21") == 0
    assert run(tmp_path, "2026-09-20") == 1


def test_persistent_loss_stays_flagged_until_recovery(tmp_path):
    # Degraded days store a failing status and are left out of later baselines,
    # so a multi-week outage never becomes the new normal.
    for day in range(1, 15):
        write_snapshot(tmp_path, f"2026-09-{day:02d}", healthy_entries())
        assert run(tmp_path, f"2026-09-{day:02d}") in (0, 0)
    for day in range(15, 29):
        write_snapshot(
            tmp_path, f"2026-09-{day:02d}", without(healthy_entries(), "NF_")
        )
        assert run(tmp_path, f"2026-09-{day:02d}") == 1, day
    saved = json.loads((tmp_path / "2026-09-28" / "pipeline_health.json").read_text())
    assert saved["issues"][0]["category"] == "NeuralForecast"
    assert saved["history_dates"][-1] == "2026-09-14"
    write_snapshot(tmp_path, "2026-09-29", healthy_entries())
    assert run(tmp_path, "2026-09-29") == 0


def test_check_failure_is_recorded_not_left_stale(tmp_path, monkeypatch):
    for day in range(10, 15):
        write_snapshot(tmp_path, f"2026-09-{day}", healthy_entries())
    folder = tmp_path / "2026-09-14"
    (folder / "pipeline_health.json").write_text('{"status": "ok", "issues": []}')

    def boom(_folder):
        raise RuntimeError("disk")

    monkeypatch.setattr(ph, "load_snapshot", boom)
    assert run(tmp_path, "2026-09-14") == 1
    saved = json.loads((folder / "pipeline_health.json").read_text())
    assert saved["status"] == "check_failed" and "disk" in saved["error"]
    assert "出错" in (folder / "PIPELINE_HEALTH.md").read_text()


def test_short_history_render_does_not_call_every_category_new():
    result = ph.assess(snap(healthy_entries()), [])
    md = ph.render("2026-09-20", {**result, "history_dates": []})
    assert "新增" not in md and "基线不足" in md


def test_reset_also_rebases_the_stable_model_set():
    # An upgrade retires AG_M10. Days after the change store a failing status,
    # so history holds only the older healthy days and the loss alarms until a
    # reset date acknowledges it; the baseline then rebuilds from new days.
    old = history_of(healthy_entries(), n=7)
    upgraded = without(healthy_entries(), "AG_M10_")
    flagged = ph.assess(snap(upgraded), old, resets={})
    assert flagged["issues"][0]["models_gone"] == ["AG_M10"]
    reset = {"AutoGluon": "2027-01-08"}
    assert ph.assess(snap(upgraded), old, resets=reset)["status"] == "ok"
    rebuilt = old + history_of(upgraded, n=3, start=8)
    result = ph.assess(snap(upgraded), rebuilt, resets=reset)
    assert result["status"] == "ok" and result["baseline"]["AutoGluon"] == 100
    later_loss = ph.assess(snap(without(upgraded, "AG_M4_")), rebuilt, resets=reset)
    assert later_loss["issues"][0]["models_gone"] == ["AG_M4"]


def test_reset_never_applies_to_dates_before_it():
    # 2025-11 losses must still alarm in a replay although AG was reset in 2026-08.
    old = history_of(healthy_entries(), n=7)
    today = snap(without(healthy_entries(), "AG_M5_"))
    reset = {"AutoGluon": "2027-02-01"}
    assert (
        ph.assess(today, old, resets=reset, date="2027-01-20")["status"] == "degraded"
    )
    assert ph.assess(today, old, resets=reset, date="2027-02-02")["status"] == "ok"
