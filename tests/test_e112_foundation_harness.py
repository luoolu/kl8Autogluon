"""Tests for the E112 foundation-model no-leakage harness."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "experiments" / "e112_foundation_models"),
)

import harness as H  # noqa: E402


class TestOnehotMatrix:
    def test_shape_and_values(self):
        draws = [[1, 2, 80], [3, 4]]
        mat = H.build_onehot_matrix(draws)
        assert mat.shape == (2, 80)
        assert mat[0, 0] == 1.0 and mat[0, 1] == 1.0 and mat[0, 79] == 1.0
        assert mat[0, 2] == 0.0
        assert mat[1, 2] == 1.0 and mat[1, 3] == 1.0

    def test_out_of_range_ignored(self):
        mat = H.build_onehot_matrix([[0, 81, 5]])
        assert mat.sum() == 1.0 and mat[0, 4] == 1.0


class TestTopK:
    def test_picks_highest(self):
        scores = np.zeros(80)
        scores[[9, 19, 29]] = [3.0, 2.0, 1.0]
        pool = H.top_k_from_scores(scores, k=3)
        assert pool == {10, 20, 30}

    def test_deterministic_tiebreak_low_index(self):
        # all-equal scores → collapse to {1..k} (signature of a no-signal model)
        assert H.top_k_from_scores(np.zeros(80), k=20) == set(range(1, 21))

    def test_wrong_length_raises(self):
        with pytest.raises(ValueError):
            H.top_k_from_scores(np.zeros(79), k=20)


class TestWalkForwardNoLeakage:
    def _draws(self, T):
        return [[(i + j) % 80 + 1 for j in range(20)] for i in range(T)]

    def test_context_end_equals_pos(self):
        # the core leakage invariant: a target may use draws[:pos] only
        plan = H.walk_forward_plan(self._draws(200), n_targets=30, min_context=50)
        assert len(plan) == 30
        for tgt in plan:
            assert tgt.context_end == tgt.pos  # exclusive — target row never seen

    def test_respects_min_context(self):
        plan = H.walk_forward_plan(self._draws(60), n_targets=100, min_context=50)
        assert plan[0].context_end >= 50
        assert all(t.context_end == t.pos for t in plan)

    def test_actual_matches_draw(self):
        draws = self._draws(120)
        plan = H.walk_forward_plan(draws, n_targets=10, min_context=50)
        for tgt in plan:
            assert tgt.actual == frozenset(draws[tgt.pos])

    def test_empty_when_no_targets(self):
        assert H.walk_forward_plan(self._draws(100), n_targets=0, min_context=10) == []


class TestVerdict:
    def test_random_does_not_beat_baseline(self):
        # i.i.d. 0.25 rates → CI brackets 0.25, ci_lo must NOT exceed it
        rng = np.random.default_rng(0)
        rates = (rng.binomial(20, 0.25, size=200) / 20).tolist()
        v = H.honest_verdict(rates)
        assert not v["beats_baseline"]
        assert v["ci_lo"] <= 0.25 <= v["ci_hi"]

    def test_strong_signal_beats_baseline(self):
        v = H.honest_verdict([0.45] * 80)
        assert v["beats_baseline"] and v["ci_lo"] > 0.25

    def test_deterministic(self):
        rates = [0.2, 0.3, 0.25, 0.35, 0.15, 0.4, 0.25]
        assert H.honest_verdict(rates) == H.honest_verdict(rates)

    def test_mean_hits_consistent(self):
        v = H.honest_verdict([0.25] * 50)
        assert v["mean_hits"] == pytest.approx(5.0)


class TestEvaluateScores:
    def test_missing_scores_skipped(self):
        draws = [[(i + j) % 80 + 1 for j in range(20)] for i in range(120)]
        plan = H.walk_forward_plan(draws, n_targets=5, min_context=50)
        scores = {plan[0].pos: np.arange(80, dtype=float)}  # only first target scored
        rates, per = H.evaluate_scores(scores, plan)
        assert len(rates) == 1
        assert sum(1 for p in per if p.get("status") == "missing") == 4

    def test_perfect_scores_hit_20(self):
        draws = [list(range(1, 21))] + [
            [(i + j) % 80 + 1 for j in range(20)] for i in range(120)
        ]
        plan = H.walk_forward_plan(draws, n_targets=1, min_context=1)
        tgt = plan[0]
        s = np.zeros(80)
        for n in tgt.actual:
            s[n - 1] = 1.0  # score the true numbers highest
        rates, _ = H.evaluate_scores({tgt.pos: s}, plan)
        assert rates == [1.0]
