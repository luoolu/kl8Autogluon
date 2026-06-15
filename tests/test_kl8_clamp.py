"""Tests for KL8 prediction value clamping (E100)."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kl8Forecasting.kl8_forecasting import _clamp_kl8, _dedupe_kl8_sequence  # noqa: E402


class TestClampKL8:
    def test_in_range_unchanged(self):
        assert _clamp_kl8(40) == 40
        assert _clamp_kl8(1) == 1
        assert _clamp_kl8(80) == 80

    def test_below_one_clamped(self):
        assert _clamp_kl8(0) == 1
        assert _clamp_kl8(-3) == 1

    def test_above_eighty_clamped(self):
        assert _clamp_kl8(81) == 80
        assert _clamp_kl8(123) == 80

    def test_rounds_floats(self):
        assert _clamp_kl8(40.4) == 40
        assert _clamp_kl8(40.6) == 41
        assert _clamp_kl8(0.4) == 1  # rounds to 0 then clamps to 1

    def test_nan_passthrough(self):
        assert np.isnan(_clamp_kl8(np.nan))
        assert np.isnan(_clamp_kl8(np.inf))
        assert np.isnan(_clamp_kl8(None))

    def test_returns_int(self):
        assert isinstance(_clamp_kl8(40.0), int)


class TestDedupeKL8Sequence:
    def test_replaces_duplicate_high_boundary_with_nearest_missing(self):
        raw = list(range(1, 19)) + [80, 80]
        fixed = _dedupe_kl8_sequence(raw)
        assert len(fixed) == 20
        assert len(set(fixed)) == 20
        assert fixed[-2:] == [79, 80]

    def test_returns_twenty_unique_valid_numbers_with_nan_and_out_of_range(self):
        raw = [np.nan, -3, 81] + list(range(10, 27))
        fixed = _dedupe_kl8_sequence(raw)
        assert len(fixed) == 20
        assert len(set(fixed)) == 20
        assert min(fixed) >= 1
        assert max(fixed) <= 80
        assert fixed == sorted(fixed)
