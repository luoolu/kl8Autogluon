"""Tests for ALL_METHODS duplicate-pool diagnostics."""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "Tools"))

import generate_all_methods_summary as S  # noqa: E402


def test_duplicate_pool_groups_collapses_exact_aliases():
    results = [
        {"method": "AG_TemporalFusionTransformer_q0.5", "numbers": [1, 2, 3]},
        {"method": "AG_TemporalFusionTransformer_qmean", "numbers": [3, 2, 1]},
        {"method": "other", "numbers": [4, 5, 6]},
    ]

    groups = S.duplicate_pool_groups(results)

    assert groups == [
        {
            "size": 3,
            "numbers": [1, 2, 3],
            "methods": [
                "AG_TemporalFusionTransformer_q0.5",
                "AG_TemporalFusionTransformer_qmean",
            ],
        }
    ]


def test_duplicate_pool_groups_ignores_unique_pools():
    assert S.duplicate_pool_groups(
        [
            {"method": "a", "numbers": [1, 2]},
            {"method": "b", "numbers": [2, 3]},
        ]
    ) == []
