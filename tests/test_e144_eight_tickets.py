"""Exact probability and chronology contracts for the E144 research artifact."""

import math

import numpy as np
import pandas as pd

from experiments.e144_eight_tickets.analyze import (
    CATEGORIES,
    build_tickets,
    exact_jackpot_probability,
    partition_tail_probability,
)


def test_jackpot_union_accounts_for_identical_and_disjoint_tickets():
    ticket = list(range(1, 11))
    p = math.comb(20, 10) / math.comb(80, 10)
    assert exact_jackpot_probability([ticket] * 8) == p
    partition = [list(range(i * 10 + 1, i * 10 + 11)) for i in range(8)]
    expected = 8 * p - math.comb(8, 2) / math.comb(80, 20)
    assert math.isclose(exact_jackpot_probability(partition), expected, rel_tol=1e-13)


def test_partition_tail_dp_agrees_with_jackpot_union_and_pigeonhole():
    partition = [list(range(i * 10 + 1, i * 10 + 11)) for i in range(8)]
    assert math.isclose(
        partition_tail_probability(10),
        exact_jackpot_probability(partition),
        rel_tol=1e-13,
    )
    assert partition_tail_probability(3) == 1.0
    assert partition_tail_probability(11) == 0.0


def test_partition_is_deterministic_and_cannot_read_future_rows():
    rows = [{"category": c, "numbers": list(range(1, 21))} for c in CATEGORIES]
    snapshot = {"predictions": rows}
    nums = np.tile(np.arange(1, 21), (35, 1))
    frame = pd.DataFrame(nums, columns=[f"num_{i}" for i in range(1, 21)])
    frame["issue"] = np.arange(2026001, 2026036)
    first, _ = build_tickets(snapshot, frame, cutoff_issue=2026030)
    altered = frame.copy()
    altered.loc[altered.issue > 2026030, "num_1":"num_20"] = np.arange(61, 81)
    second, _ = build_tickets(snapshot, altered, cutoff_issue=2026030)
    assert first == second
    assert all(len(t) == len(set(t)) == 10 for t in first)
    assert sorted(n for ticket in first for n in ticket) == list(range(1, 81))


def test_duplicate_prediction_pools_cannot_gain_extra_votes():
    rows = [{"category": c, "numbers": list(range(1, 21))} for c in CATEGORIES]
    frame = pd.DataFrame(
        [list(range(1, 21))], columns=[f"num_{i}" for i in range(1, 21)]
    )
    frame["issue"] = 2026001
    a, _ = build_tickets({"predictions": rows}, frame, cutoff_issue=2026001)
    b, _ = build_tickets(
        {"predictions": rows + [rows[0]] * 100}, frame, cutoff_issue=2026001
    )
    assert a == b
