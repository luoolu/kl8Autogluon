"""Tests for Tools/strategy_ensemble.py — ensemble combine functions."""
from __future__ import annotations

import importlib.util
from pathlib import Path


def _load() -> object:
    path = Path(__file__).resolve().parents[1] / "Tools" / "strategy_ensemble.py"
    spec = importlib.util.spec_from_file_location("strategy_ensemble", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ----------------------------------------------------------------------
# union_truncate
# ----------------------------------------------------------------------
def test_union_truncate_returns_target_size() -> None:
    mod = _load()
    pools = [
        {1, 2, 3, 4, 5},
        {3, 4, 5, 6, 7},
        {5, 6, 7, 8, 9},
    ]
    out = mod.ensemble_union_truncate(pools, target_size=6)
    assert len(out) == 6
    # Highest-voted: 5 (in 3), 3,4,6,7 (in 2), then anything else.
    assert {5, 3, 4, 6, 7}.issubset(out)


def test_union_truncate_handles_empty_pools_list() -> None:
    mod = _load()
    assert mod.ensemble_union_truncate([], target_size=5) == set()


# ----------------------------------------------------------------------
# intersection_pad
# ----------------------------------------------------------------------
def test_intersection_pad_uses_strict_intersection_when_big_enough() -> None:
    mod = _load()
    pools = [
        {1, 2, 3, 4, 5},
        {1, 2, 3, 4, 6},
        {1, 2, 3, 7, 8},
    ]
    out = mod.ensemble_intersection_pad(pools, target_size=3)
    # Strict intersection = {1, 2, 3}, exactly 3.
    assert out == {1, 2, 3}


def test_intersection_pad_pads_from_union_when_too_small() -> None:
    mod = _load()
    pools = [
        {1, 2},
        {1, 3},
        {1, 4},
    ]
    # Strict intersection = {1}; need 3 → pad with 2/3/4 ranked by votes.
    out = mod.ensemble_intersection_pad(pools, target_size=3)
    assert 1 in out
    assert len(out) == 3


# ----------------------------------------------------------------------
# majority_vote
# ----------------------------------------------------------------------
def test_majority_vote_default_threshold_is_majority() -> None:
    mod = _load()
    pools = [
        {1, 2, 3},
        {1, 2, 4},
        {1, 5, 6},
    ]
    # Default threshold = ⌈3/2⌉ = 2 → numbers with ≥2 votes: {1, 2}
    out = mod.ensemble_majority_vote(pools, target_size=2)
    assert out == {1, 2}


def test_majority_vote_pads_when_not_enough_majority_picks() -> None:
    mod = _load()
    pools = [
        {1, 2, 3},
        {4, 5, 6},
        {7, 8, 9},  # no overlap
    ]
    # Threshold = 2; no number has ≥2 votes. All votes = 1. Pad to size=4.
    out = mod.ensemble_majority_vote(pools, target_size=4)
    assert len(out) == 4


def test_majority_vote_handles_explicit_min_votes() -> None:
    mod = _load()
    pools = [
        {1, 2, 3},
        {1, 2, 4},
        {1, 5, 6},
    ]
    # min_votes=3 → only {1}, pad to size=2 with next-highest (2 votes = {2}).
    out = mod.ensemble_majority_vote(pools, target_size=2, min_votes=3)
    assert out == {1, 2}


# ----------------------------------------------------------------------
# make_strategy_builder + spec dispatch
# ----------------------------------------------------------------------
def test_make_strategy_builder_returns_callable() -> None:
    mod = _load()
    b = mod.make_strategy_builder("freq_top_30", {"cold": 5})
    assert callable(b)
