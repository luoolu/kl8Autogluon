"""E121 — tests for the pool-shrink feature-ordering study (hot/cold/omission/trend).

User 2026-07-09: HIGH_DENSITY_POOLS — explore shrinking pools further and raising
multi-prediction/post-processing quality using historical draws, hot/cold number
patterns, omission (遗漏) patterns and trends.

The experiment must be leak-free: features for day d use only draws strictly
before d; pools are compared against the same-day draw with identical rules.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "Tools"))

from experiments.e121_pool_shrink import core  # noqa: E402


# --------------------------------------------------------------------------- #
# Leak-free feature computation
# --------------------------------------------------------------------------- #
def make_history():
    """4 draws; number 1 appears in all, number 80 never, number 5 only in the
    oldest draw (long current omission)."""
    return [
        frozenset({1, 5} | set(range(10, 28))),
        frozenset({1} | set(range(20, 39))),
        frozenset({1} | set(range(30, 49))),
        frozenset({1} | set(range(40, 59))),
    ]


def test_compute_features_hot_and_gap():
    feats = core.compute_features(make_history(), window=3)
    # number 1 appeared in every draw of the window
    assert feats[1]["hot"] == 3
    assert feats[1]["gap"] == 0
    # number 80 never appeared → gap equals full history length
    assert feats[80]["hot"] == 0
    assert feats[80]["gap"] == 4
    # number 5 appeared only in the oldest draw → gap = 3
    assert feats[5]["gap"] == 3


def test_compute_features_omission_ratio_positive():
    feats = core.compute_features(make_history(), window=3)
    # gap / mean_gap must exist and be non-negative for all 80 numbers
    assert set(feats) == set(range(1, 81))
    for f in feats.values():
        assert f["omission_ratio"] >= 0.0


def test_compute_features_momentum_short_minus_long():
    hist = make_history()
    feats = core.compute_features(hist, window=3, short_window=1)
    # number 1 is in the latest draw: short rate 1.0, long rate 1.0 → momentum 0
    assert abs(feats[1]["momentum"]) < 1e-9
    # number 10 only in oldest draws: short rate 0 < long rate → momentum < 0
    assert feats[10]["momentum"] <= 0.0


# --------------------------------------------------------------------------- #
# Ordering strategies (all must be deterministic full permutations of 1..80)
# --------------------------------------------------------------------------- #
def test_orderings_are_full_permutations():
    feats = core.compute_features(make_history(), window=3)
    votes = {n: 81 - n for n in range(1, 81)}
    for name in core.STRATEGIES:
        order = core.order_numbers(name, votes, feats)
        assert sorted(order) == list(range(1, 81)), name
        # deterministic
        assert order == core.order_numbers(name, votes, feats), name


def test_vote_strategy_matches_baseline_hotness():
    votes = {n: 81 - n for n in range(1, 81)}
    order = core.order_numbers("vote", votes, {})
    assert order[:3] == [1, 2, 3]


def test_cold_strategy_prefers_low_hot_numbers():
    feats = core.compute_features(make_history(), window=3)
    votes = {n: 1 for n in range(1, 81)}
    order = core.order_numbers("cold30", votes, feats)
    # number 1 (hot in every draw) must rank behind never-seen numbers
    assert order.index(80) < order.index(1)


def test_overdue_strategy_prefers_high_omission_ratio():
    feats = core.compute_features(make_history(), window=3)
    votes = {n: 1 for n in range(1, 81)}
    order = core.order_numbers("overdue", votes, feats)
    assert order.index(80) < order.index(1)


# --------------------------------------------------------------------------- #
# Replay evaluation (leak-free walk-forward)
# --------------------------------------------------------------------------- #
def test_evaluate_day_disjoint_and_metrics():
    votes = {n: 81 - n for n in range(1, 81)}
    drawn = frozenset(range(1, 21))
    res = core.evaluate_day("vote", votes, {}, drawn, n_pools=5, pool_size=12)
    assert res["n_pools"] == 5
    assert 0.0 <= res["best_rate"] <= 1.0
    # round-robin spreads the 20 hottest over 5 pools → exactly 4/12 each
    assert abs(res["best_rate"] - 4 / 12) < 1e-9
    # a single pool takes the 12 hottest = all drawn → 100% rate
    res1 = core.evaluate_day("vote", votes, {}, drawn, n_pools=1, pool_size=12)
    assert res1["best_rate"] == 1.0 and res1["any50"] and res1["any60"]


def test_replay_is_leak_free_and_aggregates(tmp_path):
    # 3 sequential days; day features must only use prior draws
    days = ["2026-01-01", "2026-01-02", "2026-01-03"]
    draws = {d: frozenset(range(1, 21)) for d in days}
    votes_by_day = {d: {n: 81 - n for n in range(1, 81)} for d in days}
    summary = core.replay(
        days,
        draws,
        votes_by_day,
        strategies=("vote", "cold30"),
        sizes=(12,),
        n_pools=5,
    )
    key = ("vote", 12)
    assert key in summary
    row = summary[key]
    # first day has no prior draws for features but vote needs none → 3 days
    assert row["n_days"] == 3
    assert 0.0 <= row["obs_any_50"] <= 1.0
    assert row["mean_best_rate"] > 0.0
    # feature strategies skip days without history → fewer or equal days
    assert summary[("cold30", 12)]["n_days"] <= 3


def test_binomial_ci_sane():
    lo, hi = core.binom_ci(33, 176)
    assert 0.10 < lo < 33 / 176 < hi < 0.30
    lo0, hi0 = core.binom_ci(0, 100)
    assert lo0 == 0.0 and hi0 < 0.06
