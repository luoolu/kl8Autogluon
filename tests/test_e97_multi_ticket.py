"""Tests for Tools/e97_multi_ticket.py — anti-correlated 3-pool max-of-K strategy."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


def _load() -> object:
    name = "e97_multi_ticket"
    if name in sys.modules:
        return sys.modules[name]
    path = Path(__file__).resolve().parents[1] / "Tools" / "e97_multi_ticket.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # required for dataclass forward-ref resolution
    spec.loader.exec_module(module)
    return module


# ----------------------------------------------------------------------
# Jaccard distance
# ----------------------------------------------------------------------
def test_jaccard_identical_pools() -> None:
    mod = _load()
    a = {1, 2, 3, 4, 5}
    assert mod.jaccard(a, a) == 1.0


def test_jaccard_disjoint_pools() -> None:
    mod = _load()
    a = {1, 2, 3}
    b = {4, 5, 6}
    assert mod.jaccard(a, b) == 0.0


def test_jaccard_partial_overlap() -> None:
    mod = _load()
    a = {1, 2, 3, 4}
    b = {3, 4, 5, 6}
    assert mod.jaccard(a, b) == 2 / 6  # 2 intersect / 6 union


# ----------------------------------------------------------------------
# Anti-correlated triplet selection
# ----------------------------------------------------------------------
def test_select_anti_correlated_triplet_picks_lowest_jaccard() -> None:
    mod = _load()
    pools = [
        ("p1", {1, 2, 3, 4, 5, 6, 7, 8, 9, 10}),
        ("p2", {1, 2, 3, 4, 5, 6, 7, 8, 9, 10}),  # identical to p1
        ("p3", {20, 21, 22, 23, 24, 25, 26, 27, 28, 29}),  # disjoint
        ("p4", {40, 41, 42, 43, 44, 45, 46, 47, 48, 49}),  # disjoint
    ]
    selected = mod.select_anti_correlated_triplet(pools)
    names = {s[0] for s in selected}
    # Should not pick both p1 and p2 (identical)
    assert not (names == {"p1", "p2", "p3"} or names == {"p1", "p2", "p4"})


def test_select_anti_correlated_triplet_returns_3() -> None:
    mod = _load()
    pools = [(f"p{i}", set(range(i, i + 20))) for i in range(1, 10)]
    selected = mod.select_anti_correlated_triplet(pools)
    assert len(selected) == 3


def test_select_anti_correlated_triplet_too_few_pools() -> None:
    mod = _load()
    pools = [("p1", {1, 2, 3}), ("p2", {4, 5, 6})]
    selected = mod.select_anti_correlated_triplet(pools)
    assert len(selected) == 2  # returns all if K<3


# ----------------------------------------------------------------------
# Statistical pool generation (P3 — pure non-LSTM)
# ----------------------------------------------------------------------
def test_statistical_pool_returns_size_20() -> None:
    mod = _load()
    history = [list(range(1, 21))] * 30
    pool = mod.statistical_pool(history, target_size=20)
    assert len(pool) == 20
    assert all(1 <= n <= 80 for n in pool)


def test_statistical_pool_excludes_recently_hottest() -> None:
    mod = _load()
    # nums 1..20 are heated (in every draw), 21..80 are cold/never seen
    history = [list(range(1, 21))] * 30
    pool = mod.statistical_pool(history, target_size=20)
    # Statistical pool should pick almost exclusively from 21..80 (cold/overdue)
    cold_count = sum(1 for n in pool if n >= 21)
    assert cold_count >= 18  # at most 2 heated numbers should slip in


# ----------------------------------------------------------------------
# Max-of-K pool simulation
# ----------------------------------------------------------------------
def test_max_of_k_hits_returns_best() -> None:
    mod = _load()
    pools = [
        ("p1", {1, 2, 3, 30, 31}),  # 1 hit (3)
        ("p2", {3, 4, 5, 6, 7}),  # 3 hits (3, 4, 5)
        ("p3", {10, 11, 12, 13, 14}),  # 0 hits
    ]
    draw = {3, 4, 5, 20, 21}
    max_hit, max_pool_name = mod.max_of_k_hits(pools, draw)
    assert max_hit == 3
    assert max_pool_name == "p2"


def test_max_of_k_hits_empty_pools_returns_zero() -> None:
    mod = _load()
    pools = []
    max_hit, _ = mod.max_of_k_hits(pools, {1, 2, 3})
    assert max_hit == 0


# ----------------------------------------------------------------------
# Anti-staple penalty (E80 reuse)
# ----------------------------------------------------------------------
def test_anti_staple_penalty_lowers_score_of_overused_numbers() -> None:
    mod = _load()
    # number 4 appears in 8/10 historical SOTA pools (over-staple).
    # The anti_staple_score formula (max_count − count) gives staples a LOW
    # score so a downstream selection step penalises them.
    historical_pools = [[4, 15, 27, 50, 54, 58, 73, 77] for _ in range(8)]
    historical_pools += [[10, 20, 30, 40, 50, 60, 70, 80]] * 2
    scores = mod.anti_staple_score(historical_pools)
    # 4 is in 8/10 → highest count → lowest anti-staple score (most penalised)
    # 10 is in 2/10 → lower count → higher anti-staple score
    assert scores[10] > scores[4]
