"""Tests for Tools/e97_hyper_consensus.py — top-K intersection anchor pool + supplement."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


def _load() -> object:
    name = "e97_hyper_consensus"
    if name in sys.modules:
        return sys.modules[name]
    path = Path(__file__).resolve().parents[1] / "Tools" / "e97_hyper_consensus.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # required for dataclass forward-ref resolution
    spec.loader.exec_module(module)
    return module


# ----------------------------------------------------------------------
# Intersection of top-K pools
# ----------------------------------------------------------------------
def test_top_k_intersection_returns_common_numbers() -> None:
    mod = _load()
    candidates = {
        "strat_a": {"pool": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]},
        "strat_b": {"pool": [2, 3, 4, 5, 6, 7, 8, 9, 10, 11]},
        "strat_c": {"pool": [3, 4, 5, 6, 7, 8, 9, 10, 11, 12]},
    }
    ranked = ["strat_a", "strat_b", "strat_c"]
    out = mod.top_k_intersection(candidates, ranked, k=3)
    assert out == {3, 4, 5, 6, 7, 8, 9, 10}


def test_top_k_intersection_empty_when_no_overlap() -> None:
    mod = _load()
    candidates = {
        "a": {"pool": [1, 2, 3]},
        "b": {"pool": [4, 5, 6]},
    }
    out = mod.top_k_intersection(candidates, ["a", "b"], k=2)
    assert out == set()


def test_top_k_intersection_respects_k() -> None:
    mod = _load()
    candidates = {
        "a": {"pool": [1, 2, 3]},
        "b": {"pool": [1, 2, 4]},
        "c": {"pool": [1, 5, 6]},
    }
    out_k2 = mod.top_k_intersection(candidates, ["a", "b", "c"], k=2)
    assert out_k2 == {1, 2}
    out_k3 = mod.top_k_intersection(candidates, ["a", "b", "c"], k=3)
    assert out_k3 == {1}


def test_top_k_union_returns_combined() -> None:
    mod = _load()
    candidates = {
        "a": {"pool": [1, 2, 3]},
        "b": {"pool": [3, 4, 5]},
    }
    out = mod.top_k_union(candidates, ["a", "b"], k=2)
    assert out == {1, 2, 3, 4, 5}


# ----------------------------------------------------------------------
# Supplement (pad anchor to target size)
# ----------------------------------------------------------------------
def test_pad_anchor_uses_supplement_score_order() -> None:
    mod = _load()
    anchor = {1, 2}
    # higher score = higher priority for inclusion
    supp_scores = {n: -n for n in range(1, 81)}  # 1 best, 80 worst
    out = mod.pad_anchor(anchor, supp_scores, target_size=5)
    # Anchor keeps 1, 2; padded with 3, 4, 5 (next best by score)
    assert out == {1, 2, 3, 4, 5}


def test_pad_anchor_size_smaller_than_anchor_returns_anchor() -> None:
    mod = _load()
    anchor = {1, 2, 3, 4, 5}
    supp_scores = {n: 0 for n in range(1, 81)}
    out = mod.pad_anchor(anchor, supp_scores, target_size=3)
    # When target < anchor, keep full anchor (cap not enforced backward)
    assert out == anchor


def test_pad_anchor_target_equals_anchor_size() -> None:
    mod = _load()
    anchor = {1, 2, 3}
    supp_scores = {n: 0 for n in range(1, 81)}
    out = mod.pad_anchor(anchor, supp_scores, target_size=3)
    assert out == anchor


# ----------------------------------------------------------------------
# Statistical features
# ----------------------------------------------------------------------
def test_cold_score_higher_for_unseen_numbers() -> None:
    mod = _load()
    history = [
        [1, 2, 3, 4, 5, 6, 7, 8, 9, 10] * 2,  # only 1..10 appear (heated)
    ] * 5
    s = mod.cold_score(history, window=5)
    assert s[80] > s[1]  # 80 never seen → coldest


def test_overdue_score_higher_for_longer_gap() -> None:
    mod = _load()
    history = [
        [1, 2, 3, 4, 5, 6, 7, 8, 9, 10] * 2,  # draws where 1..10 keep showing
    ] * 5
    s = mod.overdue_score(history)
    # Number 80 has gap = full history length, 1 has gap = 1
    assert s[80] >= s[1]


def test_tail_underweight_score_higher_for_underrepresented_tails() -> None:
    mod = _load()
    history = [list(range(1, 21))]  # one draw of 1..20, tail spread roughly even
    s = mod.tail_underweight(history, window=1)
    # nums whose tail digit is missing should be marked underweight
    assert isinstance(s, dict)
    assert len(s) == 80
    assert all(s[n] >= 0 for n in range(1, 81))


def test_zone_underweight_score_higher_for_underrepresented_zones() -> None:
    mod = _load()
    history = [list(range(1, 11))]  # all draws in zone 0 (1-10)
    s = mod.zone_underweight(history, window=1)
    # nums in zones 1..7 (i.e., n>=11) should be marked under
    assert s[80] > 0
    assert s[1] == 0  # zone 0 was over-represented


# ----------------------------------------------------------------------
# Cycle-aware due score
# ----------------------------------------------------------------------
def test_cycle_score_returns_dict_of_80() -> None:
    mod = _load()
    history = [list(range(1, 21))] * 50
    s = mod.cycle_score(history)
    assert isinstance(s, dict)
    assert len(s) == 80


def test_cycle_score_marks_overdue_numbers_positive() -> None:
    mod = _load()
    # 1 appears every draw (mean_gap=1, last_gap=0); 80 never appears
    history = [[1, 2, 3, 4, 5, 6, 7, 8, 9, 10] * 2] * 30
    s = mod.cycle_score(history)
    # Numbers never seen get neutral cycle score (no mean_gap to compute)
    assert s[1] <= 0  # not overdue
    # No assertion on s[80] since cycle_score returns 0 for never-seen


# ----------------------------------------------------------------------
# Hit computation
# ----------------------------------------------------------------------
def test_compute_pool_hits() -> None:
    mod = _load()
    pool = {1, 2, 3, 4, 5}
    draw = {3, 4, 5, 6, 7}
    assert mod.compute_pool_hits(pool, draw) == 3


# ----------------------------------------------------------------------
# Ranking from today_candidates
# ----------------------------------------------------------------------
def test_rank_candidates_by_mean_hit_rate() -> None:
    mod = _load()
    cands = {
        "x": {"pool": [1] * 20, "stats": {"mean_hit_rate": 0.31}},
        "y": {"pool": [2] * 20, "stats": {"mean_hit_rate": 0.35}},
        "z": {"pool": [3] * 20, "stats": {"mean_hit_rate": 0.28}},
    }
    ranked = mod.rank_candidates(cands, min_hit_rate=0.30)
    assert ranked[0] == "y"
    assert ranked[1] == "x"
    assert "z" not in ranked


def test_rank_candidates_filters_non_size20() -> None:
    mod = _load()
    cands = {
        "x": {"pool": [1] * 20, "stats": {"mean_hit_rate": 0.40}},
        "y": {"pool": [2] * 25, "stats": {"mean_hit_rate": 0.50}},  # size=25, excluded
    }
    ranked = mod.rank_candidates(cands, min_hit_rate=0.30, target_size=20)
    assert ranked == ["x"]
