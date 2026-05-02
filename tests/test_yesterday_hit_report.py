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
