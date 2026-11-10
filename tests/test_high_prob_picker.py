"""high_prob_report.md: vote-concentration tiers, not significance levels.

The Monte Carlo null draws every predictor's pool independently, while the ~190
predictors are strongly correlated, so its p-values only measure how concentrated
the votes are. An earlier rename left "严格高置信池 (p < 0.01)" and
"显著性 | ★★★ Bonferroni" behind.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Tools"))

import high_prob_picker as hp  # noqa: E402

STALE = (
    "Bonferroni",
    "严格高置信池",
    "中置信池",
    "| 显著性 |",
    "p-value",
    "★★ strict",
    "★ moderate",
    "信号弱",
    "**置信度**",
)


def _result(**overrides) -> hp.PickResult:
    fields = {
        "date": "2026-11-10",
        "num_predictors": 196,
        "ag_predictors": 108,
        "lstm_predictors": 48,
        "xlstm_predictors": 40,
        "alpha_strict": 0.01,
        "alpha_moderate": 0.05,
        "alpha_bonferroni": 0.01 / 80,
        "n_iter": 25000,
        "lookback": 28,
        "used_calibration": False,
        "strict": [2, 7, 9],
        "strict_bonferroni": [2, 7],
        "moderate": [2, 5, 7, 9],
        "top20_fallback": list(range(1, 21)),
        "confidence_tag": "hyper_confident_prefer_bonferroni",
        "score_table": [
            {"number": 2, "score": 101.26, "p_value": 0.0},
            {"number": 9, "score": 70.0, "p_value": 0.005},
            {"number": 5, "score": 60.3, "p_value": 0.04},
            {"number": 35, "score": 59.7, "p_value": 0.0565},
        ],
        "calibration_summary": {"disabled": True},
    }
    fields.update(overrides)
    return hp.PickResult(**fields)


def test_tiers_are_named_vote_concentration_with_nominal_p():
    md = hp.render_markdown(_result())
    assert "### 🔒 高票集中号 (名义 p < 0.00013, 非显著性): 2 个号码" in md
    assert "### 🎯 高票集中池 (名义 p < 0.01, 非显著性): 3 个号码" in md
    assert "### 📊 中票集中池 (名义 p < 0.05, 非显著性): 4 个号码" in md
    assert "不是显著性" in md and "每号 25% 的命中概率" in md
    for stale in STALE:
        assert stale not in md


def test_pools_are_kept_unchanged():
    md = hp.render_markdown(_result())
    assert "`02, 07`" in md
    assert "`02, 07, 09`" in md
    assert "`02, 05, 07, 09`" in md
    assert "`" + ", ".join(f"{n:02d}" for n in range(1, 21)) + "`" in md


def test_score_table_labels_the_column_and_the_stars_as_nominal():
    md = hp.render_markdown(_result())
    assert "| 排名 | 号码 | Score | 名义 p | 票数集中度 |" in md
    assert "| 1 | 02 | 101.26 | 0.00000 | ★★★ 名义 p<0.00013 |" in md
    assert "| 2 | 09 | 70.00 | 0.00500 | ★★ 名义 p<0.01 |" in md
    assert "| 3 | 05 | 60.30 | 0.04000 | ★ 名义 p<0.05 |" in md
    assert "| 4 | 35 | 59.70 | 0.05650 | — |" in md


def test_empty_tiers_do_not_fall_back_to_the_old_wording():
    md = hp.render_markdown(_result(strict=[], strict_bonferroni=[], moderate=[]))
    assert "_(空 — 今日无号码达到该名义阈值)_" in md
    assert "_(空 — 今日票数不集中)_" in md
    for stale in STALE:
        assert stale not in md


def test_json_keys_and_tag_values_are_unchanged():
    payload = hp._to_dict(_result())
    assert {
        "strict",
        "strict_bonferroni",
        "moderate",
        "top20_fallback",
        "confidence_tag",
        "alpha_strict",
        "alpha_moderate",
        "alpha_bonferroni",
        "score_table",
    } <= set(payload)
    assert payload["confidence_tag"] == "hyper_confident_prefer_bonferroni"
    assert payload["strict_bonferroni"] == [2, 7]


def test_elite_markdown_fallback_still_reads_the_renamed_tiers(tmp_path, monkeypatch):
    """elite_strategy_headline._parse_e54_md falls back to these headings when
    high_prob_report.json is missing; the rename must not break that contract."""
    import elite_strategy_headline as elite

    day = tmp_path / "2026-11-10"
    day.mkdir()
    (day / "high_prob_report.md").write_text(
        hp.render_markdown(_result()), encoding="utf-8"
    )
    monkeypatch.setattr(elite, "FORECAST_ROOT", tmp_path)
    _bonferroni, strict, top20 = elite._parse_e54_md("2026-11-10")
    assert strict == [2, 7, 9]
    assert top20 == list(range(1, 21))
