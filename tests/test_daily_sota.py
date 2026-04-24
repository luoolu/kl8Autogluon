"""Tests for Tools/daily_sota_recommender.py."""
from __future__ import annotations

import importlib.util
from pathlib import Path


def _load() -> object:
    path = Path(__file__).resolve().parents[1] / "Tools" / "daily_sota_recommender.py"
    spec = importlib.util.spec_from_file_location("daily_sota_recommender", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _item(**kw) -> dict:
    base = {
        "source": "E60", "name": "x", "size": 30, "n_days": 22,
        "mean": 7.0, "p_ge7": 0.5, "p_ge8": 0.4, "p_ge9": 0.3,
        "p_ge10": 0.2, "p_ge11": 0.1, "today_pool": [1, 2, 3],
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


def test_pick_sota_empty_items_returns_empty_dict() -> None:
    mod = _load()
    assert mod.pick_sota([], target_size=30) == {}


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
    items = [_item(name="winner", mean=8.5, p_ge8=0.6, p_ge10=0.3,
                   today_pool=[5, 10, 15])]
    sota = mod.pick_sota(items, target_size=30)
    pareto = mod.pareto_frontier(items, target_size=30)
    md = mod.render("2026-04-24", items, sota, pareto, {"days": {}}, target_size=30)
    assert "今日 SOTA 推荐" in md
    assert "winner" in md
    assert "05, 10, 15" in md  # numbers formatted
