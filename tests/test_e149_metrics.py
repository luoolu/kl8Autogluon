"""E149 analysis helpers: honest metrics for per-number occupancy forecasts."""

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import hypergeom

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.e149_pwc_sota import metrics as m  # noqa: E402


def test_top20_breaks_ties_by_smaller_number_so_constant_is_fixed_ticket():
    scores = np.full((3, 80), 0.25)
    assert m.top_k(scores).tolist() == [list(range(20))] * 3
    scores[1, 79] = 0.9
    assert 79 in m.top_k(scores)[1]


def test_hits_count_top20_against_draws():
    y = np.zeros((2, 80), dtype=int)
    y[0, :20] = 1
    y[1, 40:60] = 1
    scores = np.tile(np.arange(80, 0, -1, dtype=float), (2, 1))  # prefers 0..19
    assert m.hits(scores, y).tolist() == [20, 0]


def test_exact_null_for_mean_hits_matches_hypergeometric():
    p = m.mean_hits_pvalue(5.0, 1)
    assert p == pytest.approx(hypergeom.sf(4, 80, 20, 20), abs=1e-12)
    # Mean over 150 draws: one-sided p for exactly 5.0 is just under 0.5.
    assert 0.45 < m.mean_hits_pvalue(5.0, 150) < 0.52
    assert m.mean_hits_pvalue(5.6, 150) < 0.001


def test_brier_and_logloss_of_constant_match_closed_form():
    rng = np.random.default_rng(0)
    y = np.zeros((500, 80), dtype=int)
    for row in y:
        row[rng.choice(80, 20, replace=False)] = 1
    const = np.full(y.shape, 0.25)
    assert m.brier(const, y).mean() == pytest.approx(0.1875)
    assert m.logloss(const, y).mean() == pytest.approx(
        -(0.25 * np.log(0.25) + 0.75 * np.log(0.75))
    )


def test_shrinkage_weight_uses_only_earlier_draws():
    rng = np.random.default_rng(1)
    y = np.zeros((40, 80), dtype=int)
    for row in y:
        row[rng.choice(80, 20, replace=False)] = 1
    noisy = np.clip(0.25 + rng.normal(0, 0.2, y.shape), 0, 1)
    shrunk, lambdas = m.walk_forward_shrink(noisy, y, min_history=5)
    assert np.isnan(lambdas[:5]).all() and np.allclose(shrunk[:5], 0.25)
    # Pure noise: the fitted weight should collapse toward the constant.
    assert np.nanmean(lambdas[20:]) < 0.2
    # Changing a later outcome must not change an earlier shrinkage weight.
    y2 = y.copy()
    y2[30] = 1 - y2[30]
    _, lambdas2 = m.walk_forward_shrink(noisy, y2, min_history=5)
    assert np.allclose(lambdas[:31], lambdas2[:31], equal_nan=True)


def test_rank_mean_ensemble_is_order_invariant_and_scale_free():
    a = np.tile(np.arange(80, dtype=float), (2, 1))
    b = a * 1000 + 7
    assert np.array_equal(m.rank_mean([a, b]), m.rank_mean([b, a]))
    assert np.array_equal(m.top_k(m.rank_mean([a, b])), m.top_k(a))


def test_bh_matches_known_example():
    q = m.bh_qvalues([0.01, 0.04, 0.03, 0.5])
    assert q == pytest.approx([0.04, 0.04 * 4 / 3, 0.04 * 4 / 3, 0.5])
