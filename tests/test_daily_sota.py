"""Tests for Tools/daily_sota_recommender.py."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest


def _load() -> object:
    path = Path(__file__).resolve().parents[1] / "Tools" / "daily_sota_recommender.py"
    spec = importlib.util.spec_from_file_location("daily_sota_recommender", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _item(**kw) -> dict:
    base = {
        "source": "E60",
        "name": "x",
        "size": 30,
        "n_days": 22,
        "mean": 7.0,
        "p_ge7": 0.5,
        "p_ge8": 0.4,
        "p_ge9": 0.3,
        "p_ge10": 0.2,
        "p_ge11": 0.1,
        "today_pool": [1, 2, 3],
        "is_baseline": False,
    }
    base.update(kw)
    return base


# ----------------------------------------------------------------------
# pick_sota
# ----------------------------------------------------------------------
def test_pick_sota_chooses_max_per_metric() -> None:
    mod = _load()
    items = [
        _item(name="A", mean=8.0, p_ge8=0.5, p_ge10=0.2),
        _item(name="B", mean=7.5, p_ge8=0.7, p_ge10=0.3),
        _item(name="C", mean=7.0, p_ge8=0.4, p_ge10=0.4),
    ]
    sota = mod.pick_sota(items, target_size=30)
    assert sota["mean"]["name"] == "A"
    assert sota["p_ge8"]["name"] == "B"
    assert sota["p_ge10"]["name"] == "C"
    # combined = p_ge8 + p_ge10 → A=0.7, B=1.0, C=0.8 → B wins
    assert sota["combined"]["name"] == "B"


def test_pick_sota_filters_by_size() -> None:
    mod = _load()
    items = [
        _item(name="size30", size=30, mean=8.0),
        _item(name="size35", size=35, mean=9.0),
    ]
    sota = mod.pick_sota(items, target_size=30)
    assert sota["mean"]["name"] == "size30"


def test_pick_sota_skips_baselines() -> None:
    mod = _load()
    items = [
        _item(name="strategy", mean=7.5, p_ge8=0.4, is_baseline=False),
        _item(name="baseline_X", mean=9.0, p_ge8=0.9, is_baseline=True),
    ]
    sota = mod.pick_sota(items, target_size=30)
    assert sota["mean"]["name"] == "strategy"
    assert sota["p_ge8"]["name"] == "strategy"


def test_pick_sota_filters_density_at_or_below_30_percent() -> None:
    mod = _load()
    items = [
        _item(name="too_low", size=20, mean=6.0, p_ge8=0.9, p_ge10=0.9),
        _item(name="winner", size=20, mean=6.1, p_ge8=0.4, p_ge10=0.2),
    ]
    sota = mod.pick_sota(items, size=20)
    assert sota["mean"]["name"] == "winner"
    assert sota["p_ge8"]["name"] == "winner"
    assert sota["p_ge10"]["name"] == "winner"


def test_pick_sota_empty_items_returns_empty_dict() -> None:
    mod = _load()
    assert mod.pick_sota([], target_size=30) == {}


def test_pick_sota_breaks_ties_pareto_aware() -> None:
    """E66: when P(≥10) ties, prefer the candidate with better mean / P(≥8).

    Real-world scenario: ``freq_top_30__8m`` (volatile, mean=7.57) and
    ``weighted_top_30__4c+6o`` (mean=8.00) both score P(≥10)=0.357. The
    weighted variant strictly Pareto-dominates the freq one — picking either
    by raw `max` is order-dependent. The picker must choose the dominant one.
    """
    mod = _load()
    dominated = _item(name="dominated", mean=7.5, p_ge8=0.4, p_ge10=0.357)
    dominant = _item(name="dominant", mean=8.0, p_ge8=0.68, p_ge10=0.357)
    # Order matters for naive max(); place dominated first to surface the bug.
    sota = mod.pick_sota([dominated, dominant], target_size=30)
    assert sota["p_ge10"]["name"] == "dominant"
    assert sota["mean"]["name"] == "dominant"
    assert sota["p_ge8"]["name"] == "dominant"
    assert sota["combined"]["name"] == "dominant"


# ----------------------------------------------------------------------
# Descriptive list: admission by history length, not by hit rate
# ----------------------------------------------------------------------
def test_pick_sota_min_days_admits_on_history_length_not_hit_rate() -> None:
    """Every strategy sits near 25%, so a >30% gate can only admit short-history
    flukes. The descriptive list admits on sample size instead."""
    mod = _load()
    items = [
        _item(name="fluke", size=20, mean=9.0, p_ge8=0.8, p_ge10=0.4, n_days=5),
        _item(name="almost", size=20, mean=5.3, p_ge8=0.2, p_ge10=0.1, n_days=59),
        _item(name="long", size=20, mean=5.1, p_ge8=0.07, p_ge10=0.0, n_days=60),
    ]
    assert mod.MIN_HISTORY_DAYS == 60
    sota = mod.pick_sota(items, size=20, min_days=mod.MIN_HISTORY_DAYS)
    assert {s["name"] for s in sota.values()} == {"long"}
    # The hit-rate gate (still the default for the other tables) keeps only the fluke.
    assert mod.pick_sota(items, size=20)["mean"]["name"] == "fluke"


def test_pick_sota_min_days_leaves_slots_empty_when_history_is_short() -> None:
    mod = _load()
    items = [_item(name="short", size=20, mean=9.0, n_days=59)]
    assert mod.pick_sota(items, size=20, min_days=60) == {
        "mean": None,
        "p_ge8": None,
        "p_ge10": None,
    }


def test_hypergeom_tail_is_the_exact_uniform_draw_null() -> None:
    mod = _load()
    assert mod.hypergeom_tail_ge(20, 8) == pytest.approx(0.0709, abs=5e-5)
    assert mod.hypergeom_tail_ge(20, 9) == pytest.approx(0.0210, abs=5e-5)
    assert mod.hypergeom_tail_ge(20, 10) == pytest.approx(0.0047, abs=5e-5)
    assert mod.hypergeom_tail_ge(35, 10) == pytest.approx(0.347, abs=5e-4)
    assert mod.hypergeom_tail_ge(20, 0) == pytest.approx(1.0)
    # E[hits] = sum_t P(hits >= t) = 0.25 * size, whatever the pool.
    for size in (10, 20, 35):
        mean = sum(mod.hypergeom_tail_ge(size, t) for t in range(1, size + 1))
        assert mean == pytest.approx(0.25 * size)


# ----------------------------------------------------------------------
# pareto_frontier
# ----------------------------------------------------------------------
def test_pareto_frontier_returns_dominating_strategies() -> None:
    mod = _load()
    items = [
        _item(name="A", p_ge8=0.7, p_ge10=0.2),  # high P(>=8)
        _item(name="B", p_ge8=0.5, p_ge10=0.4),  # high P(>=10)
        _item(name="C", p_ge8=0.6, p_ge10=0.3),  # dominated by both
        _item(name="D", p_ge8=0.4, p_ge10=0.5),  # also high P(>=10)
    ]
    front = mod.pareto_frontier(items, target_size=30)
    names = {f["name"] for f in front}
    # Front should include A, B, D (C is dominated by A on both metrics? No — A dominates C: 0.7>0.6, 0.2<0.3.
    # Actually C is NOT Pareto-dominated by A. Let's compute:
    # A: (0.7, 0.2), B: (0.5, 0.4), C: (0.6, 0.3), D: (0.4, 0.5)
    # Pareto: A dominates C? A=(0.7,0.2) vs C=(0.6,0.3) — A better on x, C better on y. Not dominant.
    # → All 4 are non-dominated.
    assert "A" in names
    assert "B" in names or "D" in names


def test_pareto_frontier_handles_empty() -> None:
    mod = _load()
    assert mod.pareto_frontier([], target_size=30) == []


# ----------------------------------------------------------------------
# render
# ----------------------------------------------------------------------
def test_render_includes_sota_card_with_pool() -> None:
    mod = _load()
    items = [
        _item(name="winner", mean=8.5, p_ge8=0.6, p_ge10=0.3, today_pool=[5, 10, 15])
    ]
    sota = mod.pick_sota(items, target_size=30)
    pareto = mod.pareto_frontier(items, target_size=30)
    md = mod.render("2026-04-24", items, sota, pareto, {"days": {}}, target_size=30)
    assert "今日 SOTA 推荐" in md
    assert "winner" in md
    assert "05, 10, 15" in md  # numbers formatted


def test_render_includes_autogluon_non_expanding_audit(tmp_path) -> None:
    mod = _load()
    old_root = mod.FORECAST_ROOT
    mod.FORECAST_ROOT = tmp_path
    date_dir = tmp_path / "2026-04-24"
    date_dir.mkdir()
    header = ["model", "preset", "timestamp", "quantile"] + [
        f"number_{i}" for i in range(1, 21)
    ]
    row = ["WeightedEnsemble", "test", "2026-04-24 00:00:00", "mean"] + [
        str(i) for i in range(1, 21)
    ]
    (date_dir / "predictions.csv").write_text(
        ",".join(header) + "\n" + ",".join(row) + "\n",
        encoding="utf-8",
    )
    try:
        items = [
            _item(
                name="A", size=20, mean=6.2, p_ge8=0.2, today_pool=list(range(1, 21))
            ),
            _item(
                name="B", size=20, mean=6.1, p_ge8=0.3, today_pool=list(range(21, 41))
            ),
        ]
        md = mod.render("2026-04-24", items, {"days": {}})
    finally:
        mod.FORECAST_ROOT = old_root
    assert "AutoGluon 不扩池复核" in md
    assert "`A` | 31.0% | 20.0% | 20 | 20 |" in md
    assert "`B` | 30.5% | 30.0% | 0 | 0 |" in md


def test_render_includes_named_file_cross_model_synthesis(tmp_path) -> None:
    mod = _load()
    old_root = mod.FORECAST_ROOT
    mod.FORECAST_ROOT = tmp_path
    date_dir = tmp_path / "2026-05-04"
    date_dir.mkdir()
    header_ag = ["model", "preset", "timestamp", "quantile"] + [
        f"number_{i}" for i in range(1, 21)
    ]
    row_ag = ["WeightedEnsemble", "test", "2026-05-04 00:00:00", "mean"] + [
        str(i) for i in range(1, 21)
    ]
    (date_dir / "predictions.csv").write_text(
        ",".join(header_ag) + "\n" + ",".join(row_ag) + "\n",
        encoding="utf-8",
    )
    sparse_header = ["model"] + [f"num_{i:03d}" for i in range(1, 81)]
    sparse_row = ["NPTS"] + ["1" if i <= 20 else "0" for i in range(1, 81)]
    (date_dir / "sparse_scores.csv").write_text(
        ",".join(sparse_header) + "\n" + ",".join(sparse_row) + "\n",
        encoding="utf-8",
    )
    header_model = ["window"] + [f"num_{i}" for i in range(1, 21)]
    model_row = ["m1"] + [str(i) for i in range(1, 21)]
    (date_dir / "nf_predictions.csv").write_text(
        ",".join(header_model) + "\n" + ",".join(model_row) + "\n",
        encoding="utf-8",
    )
    (date_dir / "lstm_predictions.csv").write_text(
        ",".join(header_model) + "\n" + ",".join(model_row) + "\n",
        encoding="utf-8",
    )
    (date_dir / "YESTERDAY_HITS.md").write_text(
        "**昨日实际开奖** (20号): "
        + ", ".join(f"{i:02d}" for i in range(1, 21))
        + "\n",
        encoding="utf-8",
    )
    try:
        items = [
            _item(
                name="winner",
                size=20,
                mean=6.4,
                p_ge8=0.3,
                today_pool=list(range(1, 21)),
            ),
        ]
        md = mod.render("2026-05-04", items, {"days": {}})
    finally:
        mod.FORECAST_ROOT = old_root
    assert "## 多模型合议与反直觉洞见" in md
    assert "`predictions.csv`" in md
    assert "`sparse_scores.csv`" in md
    assert "`nf_predictions.csv`" in md
    assert "`lstm_predictions.csv`" in md
    assert "`YESTERDAY_HITS.md`" in md
    assert "20中20" in md


def test_render_keeps_expanded_pools_diagnostic_under_20_number_cap() -> None:
    mod = _load()
    items = [
        _item(
            name="zone20",
            size=20,
            mean=6.4,
            p_ge8=0.30,
            p_ge10=0.08,
            today_pool=list(range(1, 21)),
            n_days=20,
        ),
        _item(
            name="multi_majority_K5_cap20",
            size=20,
            mean=6.2,
            p_ge8=0.25,
            p_ge10=0.10,
            today_pool=list(range(1, 21)),
            n_days=20,
        ),
        _item(
            name="multi_majority_K5_of_M7",
            size=22,
            mean=6.6,
            p_ge8=0.32,
            p_ge10=0.16,
            today_pool=list(range(1, 23)),
            n_days=20,
        ),
        _item(
            name="blend_blk3_lstm_only_20",
            size=20,
            mean=6.1,
            p_ge8=0.25,
            p_ge10=0.04,
            today_pool=list(range(1, 21)),
            n_days=20,
        ),
        _item(
            name="blend_blk3_lstm_only_22",
            size=22,
            mean=6.5,
            p_ge8=0.32,
            p_ge10=0.16,
            today_pool=list(range(1, 23)),
            n_days=20,
        ),
        _item(
            name="size35_reference",
            size=35,
            mean=10.6,
            p_ge8=0.8,
            p_ge10=0.5,
            today_pool=list(range(1, 36)),
            n_days=20,
        ),
    ]
    md = mod.render("2026-05-04", items, {"days": {}})
    assert "扩池只保留为诊断" in md
    assert "**[size=22 多池聚合" not in md
    assert "**[size=22 分数融合" not in md
    assert "**[size=35 参考]" not in md


def _primary_section(md: str) -> str:
    return md.split("## 历史命中率靠前 (描述性)")[1].split("\n## ")[0]


def test_render_primary_list_is_descriptive_and_ignores_short_history(tmp_path) -> None:
    mod = _load()
    old_root = mod.FORECAST_ROOT
    mod.FORECAST_ROOT = tmp_path  # no signal files: keep the render self-contained
    try:
        items = [
            _item(
                name="fluke_20",
                size=20,
                mean=9.0,
                p_ge8=0.8,
                p_ge10=0.4,
                n_days=5,
                today_pool=list(range(41, 61)),
            ),
            _item(
                name="long_20",
                size=20,
                mean=5.2,
                p_ge8=0.1,
                p_ge10=0.02,
                n_days=160,
                today_pool=list(range(1, 21)),
            ),
        ]
        md = mod.render("2026-11-10", items, {"days": {}})
    finally:
        mod.FORECAST_ROOT = old_root
    assert "主推" not in md
    assert "历史样本 ≥ 60 天" in md
    primary = _primary_section(md)
    assert "`long_20`" in primary
    assert "fluke_20" not in primary
    assert "不代表优势" in primary
    # exact null printed next to the selected maxima
    assert "| 随机基线 (超几何精确值) | — | — | 5.00 | 25.0% | 7.1% | 0.5% |" in primary
    assert "+1.0 hits" not in md  # the zone table must not bring its old claim back


def test_render_drops_stale_literal_claims_from_subtracks(tmp_path) -> None:
    mod = _load()
    old_root = mod.FORECAST_ROOT
    mod.FORECAST_ROOT = tmp_path
    try:
        pool = list(range(1, 21))
        items = [
            _item(
                name=name,
                size=20,
                mean=5.0,
                p_ge8=0.07,
                p_ge10=0.0,
                n_days=160,
                today_pool=pool,
            )
            for name in (
                "multi_majority_K5_cap20",
                "blend_blk3_lstm_only_20",
                "ag_lstm_core16_ag2_ov2_20",
            )
        ]
        md = mod.render("2026-11-10", items, {"days": {}})
    finally:
        mod.FORECAST_ROOT = old_root
    for heading in ("## E94 ", "## E92 ", "## E82 "):
        assert heading in md
    assert "E152 复核" in md  # the audited sentence stays
    for stale in (
        "59.5%",
        "关键发现",
        "16.7%",
        "6.40 vs 6.49",
        "真正胜点",
        "uncorrelated",
        "携带显著",
    ):
        assert stale not in md


def test_run_writes_history_length_rule_and_keeps_old_json_key(tmp_path) -> None:
    mod = _load()
    old_root, old_hist = mod.FORECAST_ROOT, mod.SOTA_HISTORY_PATH
    mod.FORECAST_ROOT = tmp_path
    mod.SOTA_HISTORY_PATH = tmp_path / "_sota_history.json"
    day = tmp_path / "2026-11-10"
    day.mkdir()

    def backtest(name: str, n: int, mean: float) -> dict:
        return {
            "name": name,
            "n": n,
            "mean": mean,
            "avg_pool_size": 20.0,
            "p_ge7": 0.2,
            "p_ge8": 0.07,
            "p_ge9": 0.02,
            "p_ge10": 0.0,
            "days": [],
        }

    (day / "lstm_density_optimizer.json").write_text(
        json.dumps(
            {
                "pool_backtests": [
                    backtest("fluke_20", 5, 9.0),
                    backtest("long_20", 160, 5.1),
                ],
                "today_candidates": {
                    "fluke_20": {"pool": list(range(41, 61))},
                    "long_20": {"pool": list(range(1, 21))},
                },
            }
        ),
        encoding="utf-8",
    )
    try:
        mod.run("2026-11-10", write=True)
    finally:
        mod.FORECAST_ROOT, mod.SOTA_HISTORY_PATH = old_root, old_hist
    out = json.loads((day / "daily_sota.json").read_text(encoding="utf-8"))
    assert out["min_history_days"] == 60
    assert out["min_tracked_hit_rate"] == 0.30  # key kept for older readers
    assert {v["name"] for v in out["sota_20"].values()} == {"long_20"}
    history = json.loads((tmp_path / "_sota_history.json").read_text(encoding="utf-8"))
    assert history["days"]["2026-11-10"]["mean"]["name"] == "long_20"


# ----------------------------------------------------------------------
# E63: bootstrap CI
# ----------------------------------------------------------------------
def test_bootstrap_ci_returns_lower_le_upper() -> None:
    mod = _load()
    hits = [5, 6, 7, 8, 9, 10, 11, 8, 7, 9]
    lo, hi = mod.bootstrap_ci(hits, metric="mean", n_boot=200)
    assert lo <= hi
    # CI should bracket the sample mean (8.0).
    assert lo <= 8.0 <= hi


def test_bootstrap_ci_handles_p_ge_metric() -> None:
    mod = _load()
    hits = [10] * 5 + [3] * 5  # 50% >= 8
    lo, hi = mod.bootstrap_ci(hits, metric="p_ge8", n_boot=500)
    assert 0.0 <= lo <= 0.5 <= hi <= 1.0


def test_bootstrap_ci_empty_hits_returns_zeros() -> None:
    mod = _load()
    assert mod.bootstrap_ci([], metric="mean") == (0.0, 0.0)


def test_add_ci_to_items_attaches_lo_hi_for_metrics() -> None:
    mod = _load()
    items = [_item(name="A", hits=[5, 7, 9, 8, 10, 11, 6, 8, 9, 10])]
    mod.add_ci_to_items(items, n_boot=200)
    it = items[0]
    for metric in ("mean", "p_ge8", "p_ge10"):
        assert f"ci_{metric}_lo" in it
        assert f"ci_{metric}_hi" in it
        assert it[f"ci_{metric}_lo"] <= it[f"ci_{metric}_hi"]


def test_pick_robust_sota_ranks_by_ci_lower_bound() -> None:
    mod = _load()
    # Two strategies, A has higher point P(>=8) but wider CI; B has tighter CI.
    items = [
        _item(name="A_widevariance", p_ge8=0.7, hits=[10] * 3 + [3] * 7),
        _item(name="B_tight", p_ge8=0.6, hits=[8] * 6 + [9] * 4),
    ]
    mod.add_ci_to_items(items, n_boot=500)
    robust = mod.pick_robust_sota(items, target_size=30)
    # B should win on robust P(>=8) since A's lower bound dips lower.
    assert robust["p_ge8"]["name"] == "B_tight"


def test_pick_robust_sota_skips_items_without_hits() -> None:
    mod = _load()
    items = [_item(name="no_hits", hits=[])]
    assert mod.pick_robust_sota(items, target_size=30) == {}
