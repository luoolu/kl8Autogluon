"""Exercise the daily runner's high-hit tracker at its subprocess boundary."""

from __future__ import annotations

import sys
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Tools"))

import run_daily as R  # noqa: E402


@pytest.fixture
def pipeline_env(tmp_path, monkeypatch):
    """Keep real pipeline/date/publication logic; avoid training and Git writes."""
    data_file = tmp_path / "custom_draws.csv"
    data_file.write_text("issue,date,num1\n2026255,2026-09-22,1\n", encoding="utf-8")
    pred_base = tmp_path / "custom_forecasts"
    pred_dir = pred_base / "2026-09-23"
    pred_dir.mkdir(parents=True)
    (pred_dir / "predictions.csv").write_text("num1\n1\n", encoding="utf-8")
    for lottery in ("kl8", "dlt", "ssq"):
        monkeypatch.setitem(
            R.LOTTERY_CONFIGS,
            lottery,
            {
                **R.LOTTERY_CONFIGS[lottery],
                "data_file": data_file,
                "pred_base": pred_base,
            },
        )

    calls = []
    failing_scripts = set()

    def subprocess_run(cmd, **kwargs):
        calls.append(list(cmd))
        if cmd[0] == "tail":
            return R.subprocess.CompletedProcess(cmd, 0, "2026255,2026-09-22,1\n", "")
        if len(cmd) > 1 and Path(cmd[1]).name in failing_scripts:
            if kwargs.get("check"):
                raise R.subprocess.CalledProcessError(2, cmd)
            return R.subprocess.CompletedProcess(cmd, 2, "", "invalid tracker input")
        return R.subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(R.subprocess, "run", subprocess_run)
    return SimpleNamespace(
        calls=calls,
        failing_scripts=failing_scripts,
        data_file=data_file,
        pred_base=pred_base,
        args=SimpleNamespace(
            report_only=True,
            skip_fetch=True,
            skip_train=True,
            skip_timesfm3=True,
            date="2026-09-23",
        ),
    )


@pytest.mark.parametrize("explicit_date", [True, False])
def test_tracker_receives_resolved_target_and_config_paths_before_publish(
    pipeline_env, monkeypatch, explicit_date
):
    # A missing/misordered tracker or hard-coded input path must break this test.
    argv = ["run_daily.py", "--lottery", "kl8", "--report-only", "--skip-timesfm3"]
    if explicit_date:
        argv.extend(["--date", "2026-09-23"])
    monkeypatch.setattr(sys, "argv", argv)
    R.main()

    commands = pipeline_env.calls
    scripts = [Path(cmd[1]).name if len(cmd) > 1 else "" for cmd in commands]
    summary = scripts.index("generate_all_methods_summary.py")
    method_stats = scripts.index("method_hit_tracker.py")
    tracker = scripts.index("high_hit_daily_tracker.py")
    trends = scripts.index("method_trend_picker.py")
    publish = next(i for i, cmd in enumerate(commands) if "rev-parse" in cmd)
    assert summary < method_stats < tracker < trends < publish
    assert scripts.count("high_hit_daily_tracker.py") == 1
    assert commands[tracker] == [
        sys.executable,
        str(R.TOOLS_DIR / "high_hit_daily_tracker.py"),
        "--date",
        "2026-09-23",
        "--data",
        str(pipeline_env.data_file),
        "--forecast-dir",
        str(pipeline_env.pred_base),
    ]


@pytest.mark.parametrize("lottery", ["dlt", "ssq"])
def test_high_hit_tracker_is_kl8_only(pipeline_env, lottery):
    assert R.run_pipeline(lottery, pipeline_env.args) is True
    assert all(
        "high_hit_daily_tracker.py" not in " ".join(cmd) for cmd in pipeline_env.calls
    )
    # The method summary it audits is KL8-only; elsewhere it would always alarm.
    assert all("pipeline_health.py" not in " ".join(cmd) for cmd in pipeline_env.calls)


def test_tracker_failure_warns_and_continues_other_reports(pipeline_env, capsys):
    pipeline_env.failing_scripts.add("high_hit_daily_tracker.py")

    assert R.run_pipeline("kl8", pipeline_env.args) is True

    stdout = capsys.readouterr().out
    assert "[WARN]" in stdout
    assert "40%+/45%+" in stdout
    assert "high_hit_daily_tracker.py" in stdout
    assert "HIGH_HIT_40_45.md" not in stdout
    assert any("e101_honest_headline.py" in " ".join(cmd) for cmd in pipeline_env.calls)


@pytest.mark.parametrize(
    "tracker_names",
    [
        ("HIGH_HIT_40_45_TRACKER.md", "high_hit_40_45_history.json"),
        ("HIGH_HIT_40_45_TRACKER.md",),
        (
            "HIGH_HIT_40_45_TRACKER.md",
            "high_hit_40_45_history.json",
            "FIXED_TICKETS_TRACKER.md",
            "fixed_tickets_history.json",
        ),
        ("FIXED_TICKETS_TRACKER.md",),
        (),
    ],
)
def test_publish_adds_new_allowlisted_trackers_without_unrelated_edits(
    tmp_path, monkeypatch, tracker_names
):
    # Use real Git: git add -u alone misses a tracker's first generated files.
    def git(*args):
        return subprocess.run(
            ["git", *args], cwd=tmp_path, text=True, capture_output=True, check=True
        ).stdout.strip()

    git("init")
    git("config", "user.email", "pipeline-test@example.invalid")
    git("config", "user.name", "Pipeline test")
    git("config", "commit.gpgsign", "false")
    git("config", "core.hooksPath", str(tmp_path / "no-hooks"))
    unrelated_code = tmp_path / "Tools" / "unrelated.py"
    unrelated_code.parent.mkdir()
    unrelated_code.write_text("original = True\n", encoding="utf-8")
    git("add", "Tools/unrelated.py")
    git("commit", "-m", "initial")
    unrelated_code.write_text("original = False\n", encoding="utf-8")

    expected_paths = {
        "Data/kl8_data.csv",
        "Forecasted/kl8/2026-09-23/HIGH_HIT_40_45.md",
        "Forecasted/kl8/2026-09-23/high_hit_40_45.json",
        *(f"Forecasted/kl8/{name}" for name in tracker_names),
    }
    for relative in expected_paths:
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("report\n", encoding="utf-8")
    (tmp_path / "Forecasted/kl8/unrelated_private.json").write_text(
        "private\n", encoding="utf-8"
    )
    monkeypatch.setattr(R, "PROJECT_ROOT", tmp_path)

    assert R.publish_reports("kl8", "2026-09-23", push=False) is True

    assert (
        set(git("diff", "--name-only", "HEAD^", "HEAD").splitlines()) == expected_paths
    )
    assert git("show", "HEAD:Tools/unrelated.py") == "original = True"
    assert (
        "Forecasted/kl8/unrelated_private.json"
        not in git("ls-tree", "-r", "--name-only", "HEAD").splitlines()
    )


def test_high_prob_report_exists_before_e97_p5_reads_it(pipeline_env, monkeypatch):
    # E97 P5 falls back silently when high_prob_report.json is absent, which
    # made the AG-Bonferroni ticket unreachable in every daily run.
    argv = ["run_daily.py", "--lottery", "kl8", "--report-only", "--skip-timesfm3"]
    monkeypatch.setattr(sys, "argv", argv + ["--date", "2026-09-23"])
    R.main()
    scripts = [Path(cmd[1]).name if len(cmd) > 1 else "" for cmd in pipeline_env.calls]
    assert scripts.index("high_prob_picker.py") < scripts.index(
        "e97_p5_multi_ticket.py"
    )
    assert scripts.count("high_prob_picker.py") == 1


def test_pipeline_health_runs_after_summary_and_before_high_hit(
    pipeline_env, monkeypatch
):
    # A silent model loss must be checked on the day's complete method summary,
    # and before the tracker renders so its banner can warn the reader.
    argv = ["run_daily.py", "--lottery", "kl8", "--report-only", "--skip-timesfm3"]
    monkeypatch.setattr(sys, "argv", argv + ["--date", "2026-09-23"])
    R.main()
    commands = pipeline_env.calls
    scripts = [Path(cmd[1]).name if len(cmd) > 1 else "" for cmd in commands]
    health = scripts.index("pipeline_health.py")
    assert scripts.index("generate_all_methods_summary.py") < health
    assert health < scripts.index("high_hit_daily_tracker.py")
    assert commands[health][2:] == [
        "--date",
        "2026-09-23",
        "--forecast-dir",
        str(pipeline_env.pred_base),
    ]


def test_health_failure_logs_error_and_pipeline_continues(
    pipeline_env, monkeypatch, capsys
):
    pipeline_env.failing_scripts.add("pipeline_health.py")
    argv = ["run_daily.py", "--lottery", "kl8", "--report-only", "--skip-timesfm3"]
    monkeypatch.setattr(sys, "argv", argv + ["--date", "2026-09-23"])
    R.main()
    scripts = [Path(cmd[1]).name if len(cmd) > 1 else "" for cmd in pipeline_env.calls]
    assert "high_hit_daily_tracker.py" in scripts
    assert "[ERROR] 流水线健康检查未通过或出错" in capsys.readouterr().out


def test_fixed_ticket_tracker_runs_after_high_hit_and_before_publish(
    pipeline_env, monkeypatch
):
    # It reads the E148 ledger that the high-hit tracker has just settled.
    argv = ["run_daily.py", "--lottery", "kl8", "--report-only", "--skip-timesfm3"]
    monkeypatch.setattr(sys, "argv", argv + ["--date", "2026-09-23"])
    R.main()
    commands = pipeline_env.calls
    scripts = [Path(cmd[1]).name if len(cmd) > 1 else "" for cmd in commands]
    fixed = scripts.index("fixed_ticket_tracker.py")
    publish = next(i for i, cmd in enumerate(commands) if "rev-parse" in cmd)
    assert scripts.index("high_hit_daily_tracker.py") < fixed < publish
    assert scripts.count("fixed_ticket_tracker.py") == 1
    assert commands[fixed] == [
        sys.executable,
        str(R.TOOLS_DIR / "fixed_ticket_tracker.py"),
        "--date",
        "2026-09-23",
        "--data",
        str(pipeline_env.data_file),
        "--forecast-dir",
        str(pipeline_env.pred_base),
    ]


@pytest.mark.parametrize("lottery", ["dlt", "ssq"])
def test_fixed_ticket_tracker_is_kl8_only(pipeline_env, lottery):
    assert R.run_pipeline(lottery, pipeline_env.args) is True
    assert all(
        "fixed_ticket_tracker.py" not in " ".join(cmd) for cmd in pipeline_env.calls
    )


def test_fixed_ticket_failure_logs_error_and_continues(pipeline_env, capsys):
    pipeline_env.failing_scripts.add("fixed_ticket_tracker.py")

    assert R.run_pipeline("kl8", pipeline_env.args) is True

    stdout = capsys.readouterr().out
    assert "[ERROR]" in stdout and "固定票跟踪失败" in stdout
    assert "固定票跟踪:" not in stdout  # the success line
    assert any("e101_honest_headline.py" in " ".join(cmd) for cmd in pipeline_env.calls)


def test_publish_adds_refreshed_past_fixed_ticket_pages_only(tmp_path, monkeypatch):
    # The fixed-ticket tracker rewrites every dated page, including a day the
    # pipeline skipped; that page is new to Git, its neighbours are not ours.
    def git(*args):
        return subprocess.run(
            ["git", *args], cwd=tmp_path, text=True, capture_output=True, check=True
        ).stdout.strip()

    git("init")
    git("config", "user.email", "pipeline-test@example.invalid")
    git("config", "user.name", "Pipeline test")
    git("config", "commit.gpgsign", "false")
    git("config", "core.hooksPath", str(tmp_path / "no-hooks"))
    (tmp_path / "README").write_text("x\n", encoding="utf-8")
    git("add", "README")
    git("commit", "-m", "initial")
    expected = {
        "Forecasted/kl8/2026-09-23/FIXED_TICKETS.md",
        "Forecasted/kl8/2026-09-20/FIXED_TICKETS.md",
        "Forecasted/kl8/FIXED_TICKETS_TRACKER.md",
    }
    for relative in expected | {"Forecasted/kl8/2026-09-20/other_private.md"}:
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("report\n", encoding="utf-8")
    monkeypatch.setattr(R, "PROJECT_ROOT", tmp_path)

    assert R.publish_reports("kl8", "2026-09-23", push=False) is True

    assert set(git("diff", "--name-only", "HEAD^", "HEAD").splitlines()) == expected
