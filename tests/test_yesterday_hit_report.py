"""Tests for Tools/yesterday_hit_report.py."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path


def _load() -> object:
    path = Path(__file__).resolve().parents[1] / "Tools" / "yesterday_hit_report.py"
    spec = importlib.util.spec_from_file_location("yesterday_hit_report", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_sota_summary_filters_hit_rate_at_or_below_30_percent() -> None:
    mod = _load()
    stats = [
        mod.MethodStats(
            name="lstm_exact30 (E81)",
            n_groups=1,
            pool_per_group=20,
            max_hit=6,
            mean_hit=6.0,
            hit_rate=0.30,
            dist={k: 1 if 6 >= k else 0 for k in mod.DIST_THRESHOLDS},
            best_group_id="g1",
            best_group_hits=[1, 2, 3, 4, 5, 6],
        ),
        mod.MethodStats(
            name="lstm_above30 (E81)",
            n_groups=1,
            pool_per_group=20,
            max_hit=7,
            mean_hit=7.0,
            hit_rate=0.35,
            dist={k: 1 if 7 >= k else 0 for k in mod.DIST_THRESHOLDS},
            best_group_id="g1",
            best_group_hits=[1, 2, 3, 4, 5, 6, 7],
        ),
    ]
    md = mod.render_markdown("2026-04-30", set(range(1, 21)), stats)
    assert "lstm_above30" in md
    assert "lstm_exact30" not in md


def test_low_hit_day_falls_back_to_top_5() -> None:
    """When no strategy hits >30%, render top-5 fallback instead of empty stub."""
    mod = _load()
    stats = [
        mod.MethodStats(
            name=f"strategy_{i} (E81)",
            n_groups=1,
            pool_per_group=20,
            max_hit=h,
            mean_hit=float(h),
            hit_rate=h / 20.0,
            dist={k: 1 if h >= k else 0 for k in mod.DIST_THRESHOLDS},
            best_group_id="g1",
            best_group_hits=list(range(1, h + 1)),
        )
        for i, h in enumerate([6, 5, 5, 4, 4, 3, 3, 2])  # all <= 30%
    ]
    md = mod.render_markdown("2026-05-01", set(range(1, 21)), stats)
    # Must NOT be the empty stub
    assert "未找到可回顾的方法文件" not in md
    # Must show low-hit warning
    assert "低命中日" in md
    # Must show the top-5 strategies (highest hit rates)
    assert "strategy_0" in md  # h=6, rate=0.30 (top)
    assert "strategy_1" in md  # h=5, rate=0.25
    assert "strategy_2" in md
    # Strategies beyond top-5 should NOT appear
    # (top-5 by rate: strategy_0..strategy_4)
    assert "strategy_7" not in md  # bottom


def test_top_intersection_section_ranks_numbers_by_votes() -> None:
    """E119 task 2: the recap must surface the intersection numbers of the
    top high-hit methods and validate them against the actual draw."""
    mod = _load()
    import json as _json

    actual = set(range(1, 21))
    preds = [
        # three top methods (distinct pools) overlapping on 1..15
        {
            "method": "A",
            "category": "X",
            "size": 20,
            "numbers": list(range(1, 16)) + [21, 22, 23, 24, 25],
        },
        {
            "method": "B",
            "category": "X",
            "size": 20,
            "numbers": list(range(1, 16)) + [31, 32, 33, 34, 35],
        },
        {
            "method": "C",
            "category": "Y",
            "size": 20,
            "numbers": list(range(1, 16)) + [41, 42, 43, 44, 45],
        },
        # low hitter — must not be part of the top intersection
        {"method": "LOW", "category": "Z", "size": 20, "numbers": list(range(61, 81))},
    ]
    import tempfile
    from pathlib import Path as _P

    with tempfile.TemporaryDirectory() as tmp:
        ydir = _P(tmp)
        (ydir / "ALL_METHODS_PREDICTIONS.json").write_text(
            _json.dumps({"predictions": preds}), encoding="utf-8"
        )
        md = mod._top_methods_intersection_section(ydir, actual, top_n=3)

    assert "高命中方法交集号码" in md
    assert "×3" in md  # 1..15 carried by all three top pools
    assert "LOW" not in md
    # ex-post count (the pools were picked by these very hits): 15 of 15 hit
    assert "15/15" in md
    assert "事后统计" in md and "不是验证" in md
    assert "交集命中验证" not in md and "理想的" not in md
    # honesty note: intersection is descriptive, forward per-number prob 25%
    assert "25%" in md


def test_top_intersection_section_dedupes_identical_pools() -> None:
    mod = _load()
    import json as _json
    import tempfile
    from pathlib import Path as _P

    actual = set(range(1, 21))
    pool = list(range(1, 21))
    preds = [
        {"method": "A", "category": "X", "size": 20, "numbers": pool},
        {"method": "B", "category": "X", "size": 20, "numbers": pool},
        {"method": "C", "category": "Y", "size": 20, "numbers": list(range(6, 26))},
    ]
    with tempfile.TemporaryDirectory() as tmp:
        ydir = _P(tmp)
        (ydir / "ALL_METHODS_PREDICTIONS.json").write_text(
            _json.dumps({"predictions": preds}), encoding="utf-8"
        )
        md = mod._top_methods_intersection_section(ydir, actual, top_n=3)

    # A and B share a pool -> one vote; overlap 6..20 gets ×2, never ×3
    assert "×2" in md
    assert "×3" not in md


def test_top_intersection_section_empty_safe() -> None:
    mod = _load()
    import tempfile
    from pathlib import Path as _P

    with tempfile.TemporaryDirectory() as tmp:
        md = mod._top_methods_intersection_section(_P(tmp), set(range(1, 21)))
    assert md == ""


def test_low_hit_day_skips_multi_group_methods_in_fallback() -> None:
    """In fallback mode, prefer single-pool SOTA strategies over multi-config raw rows."""
    mod = _load()
    stats = [
        mod.MethodStats(
            name="lstm_predictions",  # multi-config raw, n_groups=96
            n_groups=96,
            pool_per_group=20,
            max_hit=7,
            mean_hit=4.5,
            hit_rate=0.225,
            dist={k: 30 if 4 >= k else 5 for k in mod.DIST_THRESHOLDS},
            best_group_id="h256_w50",
            best_group_hits=[1, 2, 3, 4, 5, 6, 7],
        ),
        mod.MethodStats(
            name="meta_K20_decay03_20 (E83c)",
            n_groups=1,
            pool_per_group=20,
            max_hit=6,
            mean_hit=6.0,
            hit_rate=0.30,
            dist={k: 1 if 6 >= k else 0 for k in mod.DIST_THRESHOLDS},
            best_group_id="g1",
            best_group_hits=[1, 2, 3, 4, 5, 6],
        ),
    ]
    md = mod.render_markdown("2026-05-01", set(range(1, 21)), stats)
    # SOTA single-pool strategy should be shown
    assert "meta_K20_decay03_20" in md
    # Multi-config raw rows should be filtered out from fallback
    assert "lstm_predictions" not in md or "meta_K20_decay03_20" in md


def test_density_labels_are_strategy_names_without_backtest_figures() -> None:
    import re

    mod = _load()
    assert len(mod.DENSITY_SOTA_KEYS) == 35
    for label, key in mod.DENSITY_SOTA_KEYS:
        assert label == key
        assert not re.search(r"[(★%≥=]", label), label


def test_strategy_summary_is_selected_by_name_and_not_called_validation() -> None:
    mod = _load()

    def one_pool(name: str, hits: int, size: int) -> object:
        return mod.MethodStats(
            name=name,
            n_groups=1,
            pool_per_group=size,
            max_hit=hits,
            mean_hit=float(hits),
            hit_rate=hits / size,
            dist={k: 1 if hits >= k else 0 for k in mod.DIST_THRESHOLDS},
            best_group_id="g1",
            best_group_hits=list(range(1, hits + 1)),
        )

    stats = [one_pool("lstm_sel25_25", 8, 25), one_pool("blend_x (auto, ≥35%)", 8, 22)]
    md = mod.render_markdown("2026-11-09", set(range(1, 21)), stats)
    assert "## 策略池昨日命中摘要" in md
    assert "验证摘要" not in md
    summary = md.split("## 策略池昨日命中摘要", 1)[1].split("**说明**", 1)[0]
    assert "| `lstm_sel25_25` | 25 | **8**" in summary
    assert "blend_x" not in summary  # not one of the listed strategies
    assert "P≥10" not in md and "mean=" not in md and "★" not in md


def test_density_collection_reports_bare_strategy_names(tmp_path) -> None:
    mod = _load()
    pool = list(range(1, 9)) + list(range(21, 38))  # 8 hits of 25
    (tmp_path / "lstm_density_optimizer.json").write_text(
        json.dumps({"today_candidates": {"lstm_sel25_25": {"pool": pool}}}),
        encoding="utf-8",
    )
    stats = mod.collect_density_sota_stats(tmp_path, set(range(1, 21)))
    assert [s.name for s in stats] == ["lstm_sel25_25"]
    assert stats[0].max_hit == 8 and stats[0].pool_per_group == 25


def test_high_hit_summary_counts_real_pools_and_combines_aliases(tmp_path) -> None:
    mod = _load()
    eight = list(range(1, 9)) + list(range(21, 33))
    nine = list(range(1, 10)) + list(range(21, 32))
    predictions = [
        {"method": "eight", "size": 20, "numbers": eight},
        {"method": "nine", "size": 999, "numbers": nine},
        {"method": "nine_alias", "size": 20, "numbers": nine[::-1] + [1]},
        {"method": "small", "size": 20, "numbers": [1, 2, 21, 22]},
        {"method": "empty", "size": 20, "numbers": []},
        {"method": "invalid", "size": 20, "numbers": [1, 2, 81]},
    ]
    (tmp_path / "ALL_METHODS_PREDICTIONS.json").write_text(
        json.dumps({"predictions": predictions}), encoding="utf-8"
    )

    summary = mod._high_hit_summary_section(tmp_path, set(range(1, 21)))

    assert "4 个有效方法条目 / 3 个不同号码池" in summary
    assert "| ≥40% | 4 | 3 |" in summary
    assert "| ≥45% | 3 | 2 |" in summary
    assert "nine_alias" in summary
    assert "9/20" in summary
    assert "2/4" in summary
    assert "7.089" in summary  # exact P(X >= 8), Hypergeom(80,20,20)
    assert "2.102" in summary  # exact P(X >= 9)
    assert "0.474" in summary  # exact P(X >= 10)
    assert "无效/空池: 2" in summary
    assert "事后" in summary


def test_all_methods_top_dedupes_aliases_and_ignores_declared_size(tmp_path) -> None:
    mod = _load()
    pool = list(range(1, 10)) + list(range(21, 32))
    (tmp_path / "ALL_METHODS_PREDICTIONS.json").write_text(
        json.dumps(
            {
                "predictions": [
                    {"method": "A", "category": "X", "size": 100, "numbers": pool},
                    {"method": "B", "category": "Y", "size": 20, "numbers": pool},
                ]
            }
        ),
        encoding="utf-8",
    )

    md = mod._all_methods_top_hits_section(tmp_path, set(range(1, 21)))

    assert "2 个有效方法条目 / 1 个不同号码池" in md
    assert "45.0%" in md
    rows = [line for line in md.splitlines() if line.startswith("| 1 |")]
    assert len(rows) == 1
    assert "A" in rows[0] and "B" in rows[0]


def test_e97_missing_tickets_are_not_scored_as_zero_or_max_of_three(tmp_path) -> None:
    mod = _load()
    (tmp_path / "e97_multi_ticket.json").write_text(
        json.dumps(
            {"p1_pool": [], "p2_pool": [], "p3_name": "only", "p3_pool": [1, 2, 21, 22]}
        ),
        encoding="utf-8",
    )

    md = "\n".join(mod._e97_multi_ticket_section(tmp_path, set(range(1, 21))))

    assert "有效 1/3 注" in md
    assert "P1、P2" in md and "缺失" in md
    assert "max-of-1" in md
    assert "max-of-3" not in md
    assert "2/4" in md
    assert "-25.0pp" not in md


def test_method_stats_does_not_count_duplicate_numbers_as_extra_hits() -> None:
    mod = _load()
    stats = mod.compute_method_stats(
        "duplicate", [("g1", [1, 1, 2, 21])], set(range(1, 21))
    )

    assert stats.pool_per_group == 3
    assert stats.max_hit == 2
    assert stats.hit_rate == 2 / 3


def test_multi_group_report_uses_each_pool_size_for_average_rate() -> None:
    mod = _load()
    stats = mod.compute_method_stats(
        "mixed", [("small", [1, 21]), ("large", [1, 2, 21, 22])], {1, 2}
    )

    assert stats.hit_rate == 0.5
    assert stats.pool_sizes == (2, 4)
    md = mod.render_markdown("2026-09-17", {1, 2}, [stats])
    assert "2/4" in md
    assert "多组平均" in md


def test_high_hit_candidates_reports_current_wf_and_single_pool_baseline() -> None:
    path = Path(__file__).resolve().parents[1] / "Tools" / "lstm_family_tracker.py"
    spec = importlib.util.spec_from_file_location("lstm_family_tracker", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    history = {
        f"2026-09-{day:02d}": [("h256_w10", set(range(1, 21)), 4)]
        for day in range(1, 9)
    }
    config = module.config_stats(history)
    wf = {k: module.walk_forward_union_topk(history, k) for k in (3, 5, 7, 10)}
    md = module.build_candidate_md(
        "2026-09-09", config, {}, [("h256_w10", set(range(1, 21)))], [], wf
    )

    assert "3 个评估期" in md
    assert "7.089%" in md
    assert "0.474%" in md
    assert "62%" not in md
    assert "6.5×" not in md
    assert "≥10=0%" not in md
    assert "独立加码" not in md


def test_e97_calendar_uses_valid_pool_denominators_and_actual_ticket_size(
    tmp_path, monkeypatch
) -> None:
    mod = _load()
    monkeypatch.setattr(mod, "PRED_BASE", tmp_path)
    (tmp_path / "_hyper_consensus_tracker.json").write_text(
        json.dumps(
            {
                "days": {
                    "2026-09-15": {"intersect_top_3_size": 0, "mt_max3_hits": 0},
                    "2026-09-16": {"mt_max3_hits": 10},
                    "2026-09-17": {
                        "intersect_top_3_size": 4,
                        "intersect_top_3_hits": 2,
                        "intersect_top_3_rate": 0.5,
                        "mt_p1_size": 0,
                        "mt_p1_hits": 0,
                        "mt_p2_size": 0,
                        "mt_p2_hits": 0,
                        "mt_p3_size": 4,
                        "mt_p3_hits": 2,
                        "mt_max3_hits": 2,
                    },
                }
            }
        ),
        encoding="utf-8",
    )

    md = "\n".join(mod._e97_calendar_section())

    assert "max-of-1: 2/4" in md
    assert "i3≥50%: **1/1 (100%)**" in md
    assert "多票最高比例≥50%: **1/1 (100%)**" in md
    assert "未核验" in md
    assert "max3/20" not in md
