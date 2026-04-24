"""Tests for Tools/hot_cold_overdue.py — hot/cold/overdue feature analysis.

Covers:
- Per-number feature computation (hot_K, cold_K, current_gap, mean_gap, etc.)
- Top-K selectors (hot, cold, overdue, mid-temp)
- Pool augmentation strategies (replace, append, conditional)
- Walk-forward backtest harness with synthetic draws

Synthetic data only — no file IO.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path


def _load() -> object:
    path = Path(__file__).resolve().parents[1] / "Tools" / "hot_cold_overdue.py"
    spec = importlib.util.spec_from_file_location("hot_cold_overdue", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# Helper: build a sequence of synthetic draws.
def _draws(*draw_lists: list[int]) -> list[set[int]]:
    return [set(d) for d in draw_lists]


# ----------------------------------------------------------------------
# Feature computation
# ----------------------------------------------------------------------
def test_compute_features_hot_count_in_window() -> None:
    mod = _load()
    # 5 draws, number 1 appears in 3 of them.
    draws = _draws(
        [1, 2], [1, 3], [1, 4], [5, 6], [7, 8]
    )
    feats = mod.compute_features(draws, n_universe=10, window_sizes=(3, 5))
    assert feats[1]["hot_5"] == 3
    # Last 3 draws: [1,4], [5,6], [7,8] → number 1 appears in 1 of them.
    assert feats[1]["hot_3"] == 1
    assert feats[2]["hot_5"] == 1
    assert feats[8]["hot_5"] == 1


def test_compute_features_current_gap() -> None:
    mod = _load()
    # Draws 1..5, number 1 last appeared at index 2 (3rd draw); current gap = 2 (after draws 4 and 5).
    draws = _draws([1], [2], [1], [2], [2])
    feats = mod.compute_features(draws, n_universe=5, window_sizes=(5,))
    # index of last appearance of 1 = 2 (0-indexed); after draw 4 (index 4), gap = 4 - 2 = 2.
    assert feats[1]["current_gap"] == 2
    # Number 3 never appeared: gap = len(draws) (treated as max).
    assert feats[3]["current_gap"] == len(draws)


def test_compute_features_mean_gap_for_recurring_number() -> None:
    mod = _load()
    # Number 1 appears at indices 0, 2, 4 → gaps = [2, 2], mean = 2.
    draws = _draws([1], [2], [1], [2], [1])
    feats = mod.compute_features(draws, n_universe=3, window_sizes=(5,))
    assert feats[1]["mean_gap"] == 2.0


def test_compute_features_handles_empty_draws() -> None:
    mod = _load()
    feats = mod.compute_features([], n_universe=5, window_sizes=(5,))
    # Each number returns zero-stats; gap = 0 (no history).
    assert feats[1]["hot_5"] == 0
    assert feats[1]["current_gap"] == 0


# ----------------------------------------------------------------------
# Top-K selectors
# ----------------------------------------------------------------------
def test_top_k_overdue_picks_largest_gaps() -> None:
    mod = _load()
    feats = {
        1: {"current_gap": 10},
        2: {"current_gap": 2},
        3: {"current_gap": 50},
        4: {"current_gap": 5},
    }
    assert mod.top_k_overdue(feats, k=2) == {1, 3}


def test_top_k_hot_picks_highest_recent_hits() -> None:
    mod = _load()
    feats = {
        1: {"hot_30": 10},
        2: {"hot_30": 5},
        3: {"hot_30": 12},
        4: {"hot_30": 7},
    }
    assert mod.top_k_hot(feats, k=2, window=30) == {1, 3}


def test_top_k_cold_picks_lowest_recent_hits() -> None:
    mod = _load()
    feats = {
        1: {"hot_30": 10},
        2: {"hot_30": 0},
        3: {"hot_30": 12},
        4: {"hot_30": 1},
    }
    assert mod.top_k_cold(feats, k=2, window=30) == {2, 4}


def test_mid_temp_pool_excludes_extremes() -> None:
    """Pick numbers in [Q1, Q3] of recent-hit distribution."""
    mod = _load()
    # Hot scores: 0, 1, 2, 3, 4, 5, 6, 7, 8, 9 → Q1=2.25, Q3=6.75 → keep 3..6
    feats = {n: {"hot_30": n - 1} for n in range(1, 11)}
    pool = mod.mid_temp_pool(feats, window=30, q_low=0.25, q_high=0.75)
    # Numbers with hot_30 in [Q1, Q3] = 3..7 inclusive (5 numbers).
    assert pool == {4, 5, 6, 7}


# ----------------------------------------------------------------------
# Pool augmentation
# ----------------------------------------------------------------------
def test_augment_replace_swaps_lowest_for_overdue() -> None:
    mod = _load()
    base_pool = {1, 2, 3, 4, 5}  # ranked by their position
    base_scores = {1: 0.9, 2: 0.8, 3: 0.7, 4: 0.6, 5: 0.5}
    feats = {n: {"current_gap": (10 - n)} for n in range(1, 11)}
    # Overdue order: 6 (gap=4), 7 (3), 8 (2)... actually all in pool have gaps too.
    feats[6] = {"current_gap": 50}  # most overdue, not in base pool
    feats[7] = {"current_gap": 40}
    pool = mod.augment_replace(base_pool, base_scores, feats, n_replace=2, source="overdue")
    # Two lowest-scored in base (4, 5) replaced by top-2 overdue not already in pool.
    assert 6 in pool
    assert 7 in pool
    assert 4 not in pool or 5 not in pool


def test_augment_append_adds_without_removing() -> None:
    mod = _load()
    base_pool = {1, 2, 3}
    feats = {1: {"current_gap": 0}, 4: {"current_gap": 50}, 5: {"current_gap": 40}}
    pool = mod.augment_append(base_pool, feats, n_add=2, source="overdue")
    assert pool == {1, 2, 3, 4, 5}


# ----------------------------------------------------------------------
# Walk-forward backtest
# ----------------------------------------------------------------------
def test_walk_forward_backtest_skips_history_and_evaluates() -> None:
    mod = _load()
    draws = _draws(
        [1, 2, 3], [1, 2, 4], [1, 3, 4],  # history
        [2, 3, 4], [1, 4, 5]  # evaluation
    )

    def strategy(history: list[set[int]], n_universe: int) -> set[int]:
        # Always pick number 1 + 2.
        return {1, 2}

    res = mod.walk_forward_backtest(
        draws, strategy=strategy, n_universe=5, min_history=3
    )
    # Days 4 & 5 evaluated. Day4 actual={2,3,4}, pool={1,2}: hits=1.
    # Day5 actual={1,4,5}, pool={1,2}: hits=1.
    assert res["n"] == 2
    assert res["mean"] == 1.0
