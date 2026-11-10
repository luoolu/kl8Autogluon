"""Report-text regression tests for the LSTM report generators.

The generators used to print literals that their own recomputed tables
contradict: window-specific "SOTA" numbers, a 24-day betting-advice table, a
best-of-N daily maximum labelled as a probability, and "LSTM max 0" on days
whose real maximum was 7. These tests pin the reports to what is computed.
None of them trains a model or needs a GPU.
"""

from __future__ import annotations

import csv
import importlib
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _load_tool(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "Tools" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def density():
    return _load_tool("lstm_density_optimizer")


@pytest.fixture(scope="module")
def tracker():
    return _load_tool("lstm_family_tracker")


# ---------------------------------------------------------------------------
# lstm_predictor.py — LSTM_PREDICTIONS.md
# ---------------------------------------------------------------------------
def test_lstm_predictions_markdown_keeps_only_the_computed_consensus(
    monkeypatch, tmp_path
) -> None:
    module = importlib.import_module("Tools.lstm_predictor")
    monkeypatch.setattr(module, "HIDDEN_SIZES", [64])
    monkeypatch.setattr(module, "WINDOWS", [5, 10])
    monkeypatch.setattr(module, "PRED_BASE", tmp_path)
    monkeypatch.setattr(module, "DEVICE", module.torch.device("cpu"))
    monkeypatch.setattr(
        module,
        "load_kl8_numbers",
        lambda cutoff_date=None: (np.zeros((30, 20)), np.array(["2026-01-01"] * 30)),
    )
    # Training is replaced: two fixed pools sharing exactly the numbers 11..20.
    pools = {"h64_w5": list(range(1, 21)), "h64_w10": list(range(11, 31))}
    monkeypatch.setattr(
        module, "train_and_predict", lambda *_args, label="", **_kw: pools[label]
    )

    module.run_predictions(target_date="2026-01-31")

    text = (tmp_path / "2026-01-31" / "LSTM_PREDICTIONS.md").read_text(encoding="utf-8")
    assert "### 日级共识诊断" in text
    assert "- 2 配置**完全共识**号码: **10** 个\n" in text
    assert "- ≥1/2 **高共识**号码: **30** 个\n" in text
    assert "- 配置**两两重叠均值**: **10.0/20**\n" in text
    for stale in (
        "今日押注推荐",
        "历史显著配置",
        "组合策略",
        "铁律",
        "今日分级",
        "聚集日",
        "低共识日",
        "历史中位数",
        "40 配置",
        "24 天",
        "h512_w50",
        "p=0.014",
        "反预测",
    ):
        assert stale not in text, stale


# ---------------------------------------------------------------------------
# lstm_family_tracker.py — LSTM_XLSTM_TRACKER.md / HIGH_HIT_CANDIDATES.md
# ---------------------------------------------------------------------------
def test_tracker_table_is_a_best_of_n_frequency_with_the_single_pool_baseline(
    tracker,
) -> None:
    dates = [f"2026-09-{day:02d}" for day in range(1, 5)]
    history = {
        d: [
            ("h256_w10", set(range(1, 21)), 8 if i == 0 else 4),
            ("h64_w5", set(range(21, 41)), 5),
        ]
        for i, d in enumerate(dates)
    }
    day_summary = {
        d: {
            "date": d,
            "lstm": [{"config": lab, "hits": h} for lab, _, h in recs],
            "has_xlstm": False,
            "lstm_ge8_count": sum(1 for _, _, h in recs if h >= 8),
            "lstm_ge9_count": sum(1 for _, _, h in recs if h >= 9),
            "lstm_ge10_count": sum(1 for _, _, h in recs if h >= 10),
        }
        for d, recs in history.items()
    }

    md = tracker.build_tracker_md(
        "2026-09-05", tracker.config_stats(history), {}, day_summary, []
    )

    assert "## 任一配置 ≥k 的日频率 (多配置取最大, 非单池概率)" in md
    assert "| LSTM (历史累计 2 个配置标签) | 4 | 25.0% | 0.0% | 0.0% |" in md
    # Exact Hypergeometric(80, 20, 20) tails of one 20-number pool.
    assert "≥8=7.09%、≥9=2.10%、≥10=0.47%" in md
    assert "概率 (任意 config)" not in md
    assert "P(≥8)" not in md
    assert "(2 configs)" not in md


def test_candidate_xlstm_note_follows_the_actual_history_length(tracker) -> None:
    lstm_history = {
        f"2026-09-{day:02d}": [("h256_w10", set(range(1, 21)), 4)]
        for day in range(1, 9)
    }
    xlstm_history = {
        f"2026-09-{day:02d}": [("h64_w5", set(range(21, 41)), 5)] for day in range(1, 8)
    }
    wf = {k: tracker.walk_forward_union_topk(lstm_history, k) for k in (3, 5, 7, 10)}

    md = tracker.build_candidate_md(
        "2026-09-09",
        tracker.config_stats(lstm_history),
        tracker.config_stats(xlstm_history),
        [("h256_w10", set(range(1, 21)))],
        [("h64_w5", set(range(21, 41)))],
        wf,
    )

    assert "## 🔀 xLSTM 诊断\n" in md
    assert "xLSTM 配置历史最长 7 天" in md
    for stale in ("仅 1-2 天", "<5 天", "互补加权"):
        assert stale not in md, stale


# ---------------------------------------------------------------------------
# lstm_density_optimizer.py — LSTM_DENSITY_OPTIMIZER.md
# ---------------------------------------------------------------------------
def test_daily_ge8_winners_reports_the_true_day_maximum(density) -> None:
    day_summary = {
        "2026-01-01": {
            "lstm": [
                {"config": "h64_w5", "hits": 7},
                {"config": "h256_w50", "hits": 5},
            ],
            "xlstm": [],
        },
        "2026-01-02": {
            "lstm": [
                {"config": "h64_w5", "hits": 9},
                {"config": "h256_w50", "hits": 8},
            ],
            "xlstm": [],
        },
    }

    rows = density.daily_ge8_winners(day_summary, key="lstm")

    # No config reached 8, yet the day's maximum is 7 — not 0.
    assert rows[0] == {"date": "2026-01-01", "max": 7, "count_ge8": 0, "top": []}
    assert rows[1]["max"] == 9
    assert rows[1]["top"] == [("h64_w5", 9), ("h256_w50", 8)]
    # A family with no config that day has no maximum at all.
    assert density.daily_ge8_winners(day_summary, key="xlstm")[0]["max"] is None


def test_rollup_table_does_not_rank_families_with_too_few_days(density) -> None:
    floor = density.MIN_DAYS_FOR_RANKING

    def family(value: int, n_days: int, ge8_days: int):
        return density.FamilyRollup(
            family_value=value,
            n_days=n_days,
            mean_max=6.0,
            ge8_days=ge8_days,
            ge8_rate=ge8_days / n_days,
            ge10_days=0,
            max_hit=8,
            daily_max_hits=[],
        )

    lines = density._render_rollup_table(
        "## t", [family(512, 1, 1), family(256, floor, 3), family(64, floor - 1, 0)]
    )

    ranked = [line.split("|")[1].strip() for line in lines if line.startswith("| ")]
    assert ranked == ["value", "256"]  # header + the only family with enough days
    note = next(line for line in lines if line.startswith(">"))
    assert "`512` (1 天)" in note
    assert f"`64` ({floor - 1} 天)" in note
    assert "100.0%" not in "\n".join(lines)  # the one-day family is not ranked first


def _write_density_history(root: Path, draws_csv: Path, n_days: int = 8) -> str:
    """Two fixed LSTM configs scoring 7 and 5 hits every day; returns today's date.

    xLSTM has a prediction for today only, so the xLSTM-dependent candidate rows
    are rendered while the xLSTM history stays empty.
    """
    pools = {
        "h64_w5": list(range(1, 8)) + list(range(21, 34)),
        "h256_w50": list(range(1, 6)) + list(range(41, 56)),
    }
    header = [f"num_{k}" for k in range(1, 21)]
    dates = [f"2026-01-{day:02d}" for day in range(1, n_days + 2)]
    for d in dates:
        (root / d).mkdir(parents=True)
        with (root / d / "lstm_predictions.csv").open("w", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(["window", *header])
            for label, pool in pools.items():
                writer.writerow([label, *pool])
    with (root / dates[-1] / "xlstm_predictions.csv").open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["window", *header])
        writer.writerow(["h64_w10", *range(31, 51)])
    with draws_csv.open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["issue", "date", *header])
        for i, d in enumerate(dates[:-1]):  # today's draw is not known yet
            writer.writerow([2026001 + i, d, *range(1, 21)])
    return dates[-1]


def test_density_report_has_no_dated_sota_claims(
    density, monkeypatch, tmp_path
) -> None:
    root = tmp_path / "Forecasted"
    draws_csv = tmp_path / "kl8_data.csv"
    today = _write_density_history(root, draws_csv)
    monkeypatch.setattr(density, "FORECAST_ROOT", root)
    monkeypatch.setattr(density, "DRAWS_PATH", draws_csv)

    report, _payload = density.build_analysis(today)

    assert "## 12. 落地结论" in report
    # Every candidate row is rendered, including the two that need xLSTM today.
    assert "| `lstm_sel_xl25` (E75 xLSTM差异selectivity, 无回测) | 25 |" in report
    assert "| `lstm_sel27_overdue5_32` (E77 size=32) | 32 |" in report
    for stale in (
        "Pareto-dominate",
        "新SOTA",
        "SOTA",
        "★",
        "mean=",
        "P≥8=",
        "首破",
        "低于随机",
        "更稳",
        "最值得保留",
        "主结论以",
    ):
        assert stale not in report, stale
    # Section 8: the real maximum (7), not 0, on days without a >=8 config;
    # xLSTM has no scored day, so that column has nothing to report.
    assert "| 2026-01-01 | 7 | 0 | - | - | - |" in report
    # Sections 2/3: eight days of history are listed, not ranked.
    assert "> 历史不足 30 天, 不参与排名: `64` (8 天), `256` (8 天)" in report
