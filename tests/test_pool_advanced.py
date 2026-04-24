"""Tests for Tools/lstm_xlstm_pool_advanced.py.

Covers the four new primitives:
1. Frequency-threshold pools (numbers picked by ≥T·N configs).
2. Greedy complementarity pools (config-by-config marginal-coverage growth).
3. Today's regime classifier (cluster / normal / fragmented).
4. Anchor + supplement structure (5-num bedrock + supplements).

Tests use synthetic in-memory data — no file IO, no model training.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path


def _load() -> object:
    path = Path(__file__).resolve().parents[1] / "Tools" / "lstm_xlstm_pool_advanced.py"
    spec = importlib.util.spec_from_file_location("lstm_xlstm_pool_advanced", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ----------------------------------------------------------------------
# Frequency-threshold pools
# ----------------------------------------------------------------------
def test_frequency_threshold_pool_picks_numbers_above_threshold() -> None:
    mod = _load()
    preds = {
        "c1": {1, 2, 3, 4},
        "c2": {1, 2, 3, 5},
        "c3": {1, 2, 6, 7},
        "c4": {1, 8, 9, 10},
    }
    # Number 1 in 4/4 = 100%, number 2 in 3/4 = 75%, number 3 in 2/4 = 50%, others 25%.
    assert mod.frequency_threshold_pool(preds, threshold=1.0) == {1}
    assert mod.frequency_threshold_pool(preds, threshold=0.75) == {1, 2}
    assert mod.frequency_threshold_pool(preds, threshold=0.5) == {1, 2, 3}


def test_frequency_threshold_pool_handles_empty_input() -> None:
    mod = _load()
    assert mod.frequency_threshold_pool({}, threshold=0.5) == set()


def test_frequency_pool_size_target_uses_descending_threshold() -> None:
    """Pool target size: pick smallest pool whose size >= target by descending freq."""
    mod = _load()
    preds = {f"c{i}": {1, 2, 3, 4, 5} | {10 + i} for i in range(10)}
    # 1-5 in 10/10, 10-19 each in 1/10.
    pool = mod.frequency_pool_at_size(preds, target_size=8)
    assert {1, 2, 3, 4, 5}.issubset(pool)
    assert len(pool) >= 8


# ----------------------------------------------------------------------
# Greedy complementarity pool
# ----------------------------------------------------------------------
def test_greedy_pool_picks_diverse_numbers() -> None:
    """Number-level greedy spreads picks across configs.

    With c3's pool disjoint from c1/c2, a diverse 5-num pool should include at
    least one number from c3 (rather than 5 from c1+c2 alone).
    """
    mod = _load()
    preds = {
        "c1": {1, 2, 3, 4, 5},
        "c2": {1, 2, 3, 4, 6},
        "c3": {7, 8, 9, 10, 11},
    }
    pool = mod.greedy_complementarity_pool(preds, target_size=5)
    assert len(pool) == 5
    # Diversity: at least one of c3's unique nums in pool.
    assert pool & {7, 8, 9, 10, 11}


def test_greedy_pool_respects_target_for_single_config() -> None:
    mod = _load()
    preds = {"c1": {1, 2, 3, 4, 5, 6, 7, 8, 9, 10}}
    pool = mod.greedy_complementarity_pool(preds, target_size=5)
    assert len(pool) == 5
    assert pool.issubset({1, 2, 3, 4, 5, 6, 7, 8, 9, 10})


def test_greedy_pool_exact_target_size() -> None:
    mod = _load()
    # 4 configs, each adds 5 unique numbers (no overlap).
    preds = {
        "c1": set(range(1, 6)),
        "c2": set(range(6, 11)),
        "c3": set(range(11, 16)),
        "c4": set(range(16, 21)),
    }
    pool = mod.greedy_complementarity_pool(preds, target_size=12)
    assert len(pool) == 12
    # Should pick from all 4 configs (since they're disjoint and equal-weight).
    coverage = sum(1 for cfg_nums in preds.values() if cfg_nums & pool)
    assert coverage == 4


# ----------------------------------------------------------------------
# Regime classifier
# ----------------------------------------------------------------------
def test_regime_cluster_when_high_jaccard_and_peak_ratio() -> None:
    mod = _load()
    regime = mod.classify_regime(avg_jac=0.6, peak_ratio=0.95, post_ge10_yesterday=False)
    assert regime["label"] == "cluster"
    assert "G2" in regime["recommended_plan"]


def test_regime_fragmented_when_low_jaccard() -> None:
    mod = _load()
    regime = mod.classify_regime(avg_jac=0.18, peak_ratio=0.5, post_ge10_yesterday=False)
    assert regime["label"] == "fragmented"


def test_regime_amplifier_after_ge10_yesterday() -> None:
    mod = _load()
    base = mod.classify_regime(avg_jac=0.3, peak_ratio=0.7, post_ge10_yesterday=False)
    boost = mod.classify_regime(avg_jac=0.3, peak_ratio=0.7, post_ge10_yesterday=True)
    assert "post-≥10" in boost["amplifier"].lower() or "≥10" in boost["amplifier"]
    assert boost["confidence"] >= base["confidence"]


# ----------------------------------------------------------------------
# Anchor + supplement
# ----------------------------------------------------------------------
def test_anchor_supplement_returns_core_plus_growth() -> None:
    mod = _load()
    anchor = {1, 2, 3, 4, 5}
    full_pool = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15}
    out = mod.anchor_with_supplement(anchor, full_pool, supplement_size=10)
    assert anchor.issubset(out["pool_15"])
    assert len(out["pool_15"]) == 15
    # Anchor must always be the first 5 in display order
    assert out["anchor"] == anchor


def test_anchor_supplement_handles_anchor_already_in_pool() -> None:
    mod = _load()
    anchor = {1, 2}
    full_pool = {1, 2, 3, 4, 5}
    out = mod.anchor_with_supplement(anchor, full_pool, supplement_size=3)
    assert out["pool_5"] == {1, 2, 3, 4, 5}


# ----------------------------------------------------------------------
# Walk-forward backtest harness
# ----------------------------------------------------------------------
def test_walk_forward_backtest_skips_min_history_and_aggregates() -> None:
    mod = _load()
    # Build 5 days of synthetic preds (dict[date -> dict[label -> set[int]]])
    history = {
        f"2026-04-{d:02d}": {f"c{c}": {c, c + 1, c + 2, c + 3} for c in range(1, 4)}
        for d in range(1, 6)
    }
    actuals = {
        "2026-04-01": {1, 2, 5, 6},
        "2026-04-02": {1, 2, 5, 6},
        "2026-04-03": {3, 4, 5, 6},
        "2026-04-04": {1, 2, 3, 4},
        "2026-04-05": {2, 3, 4, 5},
    }

    def builder(preds: dict[str, set[int]]) -> set[int]:
        # Always pick the first config's pool.
        return preds["c1"]

    res = mod.walk_forward_backtest(history, actuals, builder=builder, min_history=2)
    # Days evaluated: 2026-04-03, 04, 05 (3 days)
    assert res["n"] == 3
    assert "p_ge2" in res or "mean" in res
