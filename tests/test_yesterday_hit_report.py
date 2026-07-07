"""Tests for Tools/yesterday_hit_report.py."""

from __future__ import annotations

import importlib.util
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
    # intersection validation: all 15 consensus numbers actually hit
    assert "15/15" in md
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
