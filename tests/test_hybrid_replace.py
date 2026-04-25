"""Tests for Tools/hybrid_replace_explorer.py — hybrid recipes + multi-base.

Covers:
- augment_replace_hybrid produces correct counts per source
- recipe_name canonical formatting
- standard_recipes returns sane combinations
- base_resolver dispatches correctly
"""
from __future__ import annotations

import importlib.util
from pathlib import Path


def _load() -> object:
    path = Path(__file__).resolve().parents[1] / "Tools" / "hybrid_replace_explorer.py"
    spec = importlib.util.spec_from_file_location("hybrid_replace_explorer", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ----------------------------------------------------------------------
# augment_replace_hybrid
# ----------------------------------------------------------------------
def test_hybrid_replace_takes_correct_counts_per_source() -> None:
    mod = _load()
    base = {1, 2, 3, 4, 5}
    base_scores = {1: 0.9, 2: 0.8, 3: 0.7, 4: 0.6, 5: 0.5}
    feats = {
        n: {"hot_30": 100 - n, "current_gap": n, "momentum": 0}
        for n in range(1, 21)
    }
    # cold (hot_30 ascending) → ranking starts from 20, 19, 18 ...
    # overdue (current_gap descending) → ranking starts from 20, 19, 18 ...
    # So 20 will be cold #1 AND overdue #1 — second source skips it.
    pool = mod.augment_replace_hybrid(
        base, base_scores, feats, recipe={"cold": 2, "overdue": 1}
    )
    # Total 3 replaced. Drop {3, 4, 5} (lowest scores).
    assert {1, 2}.issubset(pool)
    # 3 added from cold (20, 19) and overdue (next available, e.g. 18).
    added = pool - {1, 2}
    assert len(added) == 3


def test_hybrid_replace_handles_zero_recipe() -> None:
    mod = _load()
    base = {1, 2, 3}
    pool = mod.augment_replace_hybrid(base, {1: 0.5, 2: 0.5, 3: 0.5}, {}, recipe={})
    assert pool == base


def test_hybrid_replace_no_double_counting() -> None:
    """A number that is top in two sources is added only once."""
    mod = _load()
    base = {10, 11, 12}
    base_scores = {10: 0.9, 11: 0.8, 12: 0.7}
    feats = {1: {"hot_30": 0, "current_gap": 99, "momentum": 99}}
    # All three sources rank number 1 first; total recipe = 3 but only 1 unique.
    pool = mod.augment_replace_hybrid(
        base, base_scores, feats, recipe={"cold": 1, "overdue": 1, "momentum": 1}
    )
    # 3 dropped from base; only 1 distinct addition (number 1).
    assert 1 in pool
    # Pool size should be 3 - 3 + 1 = 1 (only number 1 added).
    assert len(pool) == 1


def test_hybrid_replace_unknown_source_raises() -> None:
    mod = _load()
    base = {1, 2}
    feats = {1: {}}
    try:
        mod.augment_replace_hybrid(base, {1: 1, 2: 1}, feats, recipe={"bogus": 1})
        assert False, "should have raised"
    except ValueError:
        pass


# ----------------------------------------------------------------------
# recipe_name
# ----------------------------------------------------------------------
def test_recipe_name_omits_zero_counts_and_sorts() -> None:
    mod = _load()
    assert mod.recipe_name({"cold": 3, "overdue": 2}) == "3c+2o"
    assert mod.recipe_name({"cold": 5}) == "5c"
    assert mod.recipe_name({"momentum": 2, "cold": 3, "overdue": 0}) == "3c+2m"


def test_recipe_name_empty() -> None:
    mod = _load()
    assert mod.recipe_name({}) == ""


# ----------------------------------------------------------------------
# standard_recipes
# ----------------------------------------------------------------------
def test_standard_recipes_includes_pure_cold5_and_3c2o() -> None:
    mod = _load()
    recipes = mod.standard_recipes()
    names = {mod.recipe_name(r) for r in recipes}
    assert "5c" in names
    assert "3c+2o" in names


def test_standard_recipes_all_positive_counts() -> None:
    mod = _load()
    for r in mod.standard_recipes():
        assert all(v > 0 for v in r.values())
        assert sum(r.values()) >= 3


def test_standard_recipes_includes_e66_extended_n() -> None:
    """E66: wider N (8..10) on weighted_top_30 base discovered SOTA at 4c+6o."""
    mod = _load()
    names = {mod.recipe_name(r) for r in mod.standard_recipes()}
    # Pure overdue extended to N=8/9/10 — 8o is on the Pareto frontier.
    assert "8o" in names
    assert "9o" in names
    assert "10o" in names
    # Pure cold extended to N=8/9/10 — 9c had highest mean among pure-cold.
    assert "8c" in names
    assert "9c" in names
    assert "10c" in names
    # Cold+overdue mixes at N=10 — 4c+6o Pareto-dominate previous SOTA.
    assert "4c+6o" in names
    assert "3c+6o" in names
    assert "5c+4o" in names
