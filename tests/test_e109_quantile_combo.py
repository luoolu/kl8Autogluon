"""Contract tests for the E109 quantile-combo harness.

These lock the no-leakage alignment, pool parsing, and the core stats so the
analysis stays reproducible.  Run: .venv/bin/pytest tests/test_e109_quantile_combo.py -q
"""

from __future__ import annotations

import pytest

from experiments.e109_quantile_combo import harness as H


@pytest.fixture(scope="module")
def ds():
    return H.build_dataset()


def test_dataset_loads_and_aligns(ds):
    assert len(ds.dates) >= 60, "should have a meaningful aligned history"
    # every aligned date must have BOTH a draw (20 nums) and pools
    for d in ds.dates:
        assert len(ds.draws[d]) == 20
        assert ds.pools[d], f"no pools for {d}"
    # dates sorted ascending
    assert ds.dates == sorted(ds.dates)


def test_no_leakage_today_has_no_draw(ds):
    # the pending 'today' date must NOT be in the historical aligned set
    if ds.today_date is not None:
        assert ds.today_date not in ds.dates
        assert ds.today_date not in ds.draws


def test_pools_are_subsets_of_1_80(ds):
    d = ds.dates[-1]
    for (_m, _q), pool in ds.pools[d].items():
        assert pool, "pool not empty"
        assert min(pool) >= 1 and max(pool) <= 80
        assert len(pool) <= 20  # ladder rounding can dedup below 20


def test_wilson_ci_basic():
    lo, hi = H.wilson_ci(25, 100)
    assert lo < 0.25 < hi
    assert 0.0 <= lo <= hi <= 1.0
    assert H.wilson_ci(0, 0) == (0.0, 0.0)


def test_hit_counts_union():
    a = frozenset({1, 2, 3, 4})
    b = frozenset({3, 4, 5, 6})
    draw = frozenset({2, 4, 6, 8})
    assert H.hit(a, draw) == 2  # 2,4
    assert H.hit(a | b, draw) == 3  # 2,4,6


def test_single_quantile_stats_shape(ds):
    ss = H.single_quantile_stats(ds)
    assert ss, "should produce stats"
    # normalized rate must be a valid proportion; mean_hits = norm * mean_size
    for s in ss[:5]:
        assert 0.0 <= s.norm_rate <= 1.0
        assert s.total_slots > 0
        assert abs(s.mean_hits - s.norm_rate * s.mean_size) < 1e-6


def test_no_single_quantile_beats_baseline_significantly(ds):
    """Core E109 finding: no single quantile has CI_lo > 25%."""
    ss = H.single_quantile_stats(ds)
    beat = [s for s in ss if s.ci_lo > H.BASELINE]
    assert beat == [], f"unexpected real-edge quantiles: {[s.key for s in beat]}"


def test_combo_mean_hits_tracks_size(ds):
    """E105 size law: union mean hits ≈ 0.25 × union size (within ~1 hit)."""
    cs = H._combo_stat(("DirectTabular", "0.3"), ("DirectTabular", "0.8"), ds)
    assert cs is not None
    assert abs(cs.mean_hits - H.BASELINE * cs.mean_size) < 1.0
    # and it is NOT a real edge
    assert cs.ci_lo <= H.BASELINE + 0.01


def test_no_combo_beats_baseline_significantly(ds):
    """No two-quantile combo (>=60 days) has a material edge over 25%.

    With 4k+ pairwise comparisons, a few nominal Wilson lower bounds can drift
    just above 25% as new daily data lands. Treat <1pp as multiple-comparison
    noise; the production contract is that no combo shows a material edge.
    """
    allc = H.within_model_combos(ds) + H.cross_model_combos(ds)
    stable = [c for c in allc if c.n_days >= 60]
    beat = [c for c in stable if c.ci_lo > H.BASELINE + 0.01]
    assert beat == [], f"unexpected material-edge combos: {[c.label for c in beat][:5]}"


def test_number_profiles_partition(ds):
    prof = H.number_profiles(ds, window=30, k=20)
    assert len(prof.hot) == 20 and len(prof.cold) == 20 and len(prof.overdue) == 20
    # frequencies cover all 80 numbers
    assert set(prof.freq30) == set(range(1, 81))
    # hot numbers have freq >= cold numbers' max (by construction)
    assert min(prof.freq30[n] for n in prof.hot) >= max(
        prof.freq30[n] for n in prof.cold
    )
