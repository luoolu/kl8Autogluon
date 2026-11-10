"""WE viewer + V2 daily section: number pools only.

The section and the viewer's research tab used to print in-sample figures from a
208-day backtest ("26.01% (p=0.034 显著)", "28.59% 最强信号", "反向 20.17%",
"≥9命中 每2.5天"). They were post-hoc comparisons across many quantile pairs
without multiple-testing correction; every number hits with probability 25%.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Tools"))

import update_we_viewer as uv  # noqa: E402

STALE = (
    "26.01",
    "p=0.034",
    "显著",
    "最强信号",
    "反向",
    "28.59",
    "20.17",
    "21.73",
    "每2.5天",
    "每5天",
    "回测命中率",
    "回测性能",
    "信号类型",
    "最优选号公式",
)
DAYS = ("2026-01-01", "2026-01-02", "2026-01-03")
DRAWS = {"2026-01-01": set(range(1, 21)), "2026-01-02": set(range(11, 31))}


def _write_predictions(day_dir: Path, shift: int) -> None:
    """One WeightedEnsemble row per quantile, each a run of 20 numbers."""
    day_dir.mkdir(parents=True)
    rows = []
    for i, q in enumerate(uv.Q_ORDER):
        nums = [((shift + 3 * i + j) % 80) + 1 for j in range(20)]
        rows.append(
            {"model": "WeightedEnsemble", "quantile": q, **dict(zip(uv.NUM_COLS, nums))}
        )
    pd.DataFrame(rows).to_csv(day_dir / "predictions.csv", index=False)


@pytest.fixture()
def pred_base(tmp_path, monkeypatch):
    for k, day in enumerate(DAYS):
        _write_predictions(tmp_path / day, shift=5 * k)
    history = pd.DataFrame({"date": pd.to_datetime(sorted(DRAWS))})
    monkeypatch.setattr(uv, "PRED_BASE", tmp_path)
    monkeypatch.setattr(uv, "OUTPUT_HTML", tmp_path / "we_table_viewer.html")
    monkeypatch.setattr(uv, "load_data", lambda: (history, []))
    monkeypatch.setattr(uv, "get_actual", lambda df, cols, day: DRAWS.get(day))
    return tmp_path


def _report(pred_base: Path, text: str = "# report\n") -> Path:
    path = pred_base / DAYS[-1] / "PRECISION_REPORT.md"
    path.write_text(text, encoding="utf-8")
    return path


def test_v2_section_keeps_the_pools_and_drops_rates_and_p_values(pred_base):
    report = _report(pred_base)
    uv.generate_v2_report(DAYS[-1])
    md = report.read_text(encoding="utf-8")
    assert "## 12. 选号公式 V2 (描述性分组)" in md
    assert "每号命中概率恒为 25% (均匀开奖)" in md
    for stale in STALE:
        assert stale not in md
    quantiles = uv.load_we_quantiles(DAYS[-1])
    pairs = [("0.4", "0.6"), ("0.6", "0.7"), ("0.7", "0.8"), *uv.KEY_PAIRS]
    for qi, qj in pairs:
        common = sorted(quantiles[qi] & quantiles[qj])
        assert f"| q{qi}∩q{qj} | {common} | {len(common)} |" in md
    assert "### 12.1 近7天各分位命中曲线" in md  # the descriptive replay stays
    assert "| 2026-01-02 |" in md


def test_v2_json_keeps_its_keys_without_the_frozen_backtest_literal(pred_base):
    _report(pred_base)
    uv.generate_v2_report(DAYS[-1])
    report = json.loads((pred_base / DAYS[-1] / "daily_report.json").read_text())
    block = report["formula_v2"]
    assert {
        "formula",
        "backtest",
        "excluded",
        "kept",
        "kept_union",
        "removed",
        "multi_quantile",
        "last_7_days",
        "yesterday",
        "key_pairs",
    } <= set(block)
    assert block["backtest"] == uv.V2_NOTE
    assert "26.01" not in block["backtest"] and "p=" not in block["backtest"]
    assert list(block["key_pairs"]) == [f"q{a}_q{b}" for a, b in uv.KEY_PAIRS]
    assert len(block["key_pairs"]) == 7


@pytest.mark.parametrize(
    "heading",
    [
        "## 12. 选号公式 V2 (描述性分组)",
        "## 12. 最优选号公式 V2 (208天回测: 26.01%, p=0.034)",  # written before the fix
    ],
)
def test_v2_section_is_never_appended_twice(pred_base, heading):
    original = f"# report\n\n{heading}\n"
    report = _report(pred_base, original)
    uv.generate_v2_report(DAYS[-1])
    assert report.read_text(encoding="utf-8") == original


def _markup(html: str) -> str:
    return html.split("<script>")[0]


VIEWER_STALE = (
    "26.01%",
    "28.59%",
    "20.17%",
    "p=0.0",
    "显著",
    "最强信号",
    "反向信号",
    "每2.5天",
    "每5天",
    "(负)",
)


def test_viewer_template_markup_has_no_frozen_rates_or_significance_tags():
    html = uv.TEMPLATE_PATH.read_text(encoding="utf-8")
    assert html.count("%%DATA_PLACEHOLDER%%") == 1
    markup = _markup(html)
    assert 'id="viewV3"' in markup and 'data-view="v3"' in markup
    formula = "(q0.4 ∪ q0.6 ∪ q0.7 ∪ q0.8) − (q0.2∩q0.5) − (q0.4∩q0.5) − (≥3分位共识)"
    assert formula in markup  # the pool definition stays
    assert "每号命中概率恒为 25% (均匀开奖)" in markup
    for stale in VIEWER_STALE:
        assert stale not in markup


def test_generate_html_embeds_the_data_into_the_template(pred_base):
    uv.generate_html()
    html = uv.OUTPUT_HTML.read_text(encoding="utf-8")
    assert "%%DATA_PLACEHOLDER%%" not in html
    assert '{"d":"2026-01-03","a":null,' in html  # today's frame, draw not known yet
    assert '{"d":"2026-01-01","a":[1,2,3,' in html
    for stale in VIEWER_STALE:
        assert stale not in _markup(html)
