"""E152: exact net probabilities and integrity of the frozen eight tickets."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from fractions import Fraction
from itertools import combinations
from math import comb
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments" / "e152_audit_net"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"e152_{name}", EXP / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def exact():
    return _load("exact")


@pytest.fixture(scope="module")
def frozen():
    return json.loads((EXP / "tickets_frozen.json").read_text())


# ---------------------------------------------------------------- theorem


def test_partitions_are_the_only_optimum_in_a_small_analogue():
    """Exhaustive: 8 numbers, 4 drawn, four 2-number tickets.

    Every set of four distinct tickets is tried; the best coverage is reached
    by exactly the partitions of 1..8 into pairs (105 of them).
    """
    universe, drawn = range(8), 4
    draws = [frozenset(d) for d in combinations(universe, drawn)]
    pairs = [frozenset(p) for p in combinations(universe, 2)]
    best, winners = -1, []
    for tickets in combinations(pairs, 4):
        covered = sum(any(t <= d for t in tickets) for d in draws)
        if covered > best:
            best, winners = covered, [tickets]
        elif covered == best:
            winners.append(tickets)
    assert all(len(frozenset().union(*w)) == 8 for w in winners)
    assert len(winners) == 105  # 8! / (2!^4 * 4!)


def test_partition_excess_argument(exact):
    info = exact.partition_is_optimal()
    assert info["excess_partition"] == 28
    assert info["min_excess_if_any_overlap"] == 61
    assert info["p_draw_partition"] == exact.p_union_disjoint(10)


def test_headline_odds(exact):
    assert 1 / exact.p_all_k_drawn(10) == Fraction(151499090, 17)  # 8,911,711.2
    assert round(float(1 / exact.p_union_disjoint(10))) == 1_113_964
    assert round(1 / exact.p_at_least_once(exact.p_union_disjoint(10))) == 37_133


def test_nominal_return_rate(exact):
    rate = float(exact.expected_return_per_ticket()) / exact.TICKET_PRICE
    assert rate == pytest.approx(0.56984, abs=1e-5)


def test_max_hits_law_is_a_distribution_and_matches_simulation(exact):
    pmf = exact.max_hits_distribution()
    assert sum(pmf.values()) == 1
    assert pmf[0] == pmf[1] == pmf[2] == 0  # 20 hits over 8 tickets: max >= 3
    rng = np.random.default_rng(152)
    n = 200_000
    keys = (
        rng.random((n, 80)).argsort(axis=1)[:, :20] // 10
    )  # ticket of each drawn number
    maxima = np.array([np.bincount(row, minlength=8).max() for row in keys])
    for m in (4, 5, 6, 7):
        sim = (maxima >= m).mean()
        exact_tail = float(sum(v for k, v in pmf.items() if k >= m))
        assert sim == pytest.approx(exact_tail, abs=4 * np.sqrt(exact_tail / n) + 1e-4)


def test_net_prize_law_matches_linearity(exact):
    law = exact.net_prize_distribution()
    assert sum(law.values()) == 1
    ev = sum(k * v for k, v in law.items())
    assert ev == exact.N_TICKETS * exact.expected_return_per_ticket()


# ---------------------------------------------------------------- frozen tickets


def test_frozen_tickets_partition_1_to_80(frozen):
    nums = sorted(v for t in frozen["tickets"] for v in t["pick10"])
    assert nums == list(range(1, 81))
    assert frozen["target_issues"] == [2026296, 2026325]


def test_frozen_tickets_respect_crowding_constraints(frozen):
    for t in frozen["tickets"]:
        nums = t["pick10"]
        assert all(b - a > 1 for a, b in zip(nums, nums[1:])), t["group"]
        assert max(np.bincount([(v - 1) // 10 for v in nums], minlength=8)) <= 3
        assert max(np.bincount([v % 10 for v in nums], minlength=10)) <= 3


def test_frozen_nested_picks_are_nested(frozen):
    for t in frozen["tickets"]:
        assert set(t["pick7"]) < set(t["pick8"]) < set(t["pick9"]) < set(t["pick10"])
        assert [len(t[f"pick{k}"]) for k in (10, 9, 8, 7)] == [10, 9, 8, 7]


def test_frozen_payload_hash(frozen):
    body = {k: v for k, v in frozen.items() if k != "sha256"}
    digest = hashlib.sha256(
        json.dumps(body, ensure_ascii=False, sort_keys=True).encode()
    ).hexdigest()
    assert (
        digest
        == frozen["sha256"]
        == ("b82f047b8437e78475d0ddcb6fd9e061e027f745acae43a24d3e0376ac1a0e68")
    )


def test_exact_odds_in_payload(frozen, exact):
    for k in (10, 9, 8, 7):
        pu = exact.p_union_disjoint(k)
        assert frozen["exact_odds"][str(k)]["any_of_8_in_30_draws"] == pytest.approx(
            exact.p_at_least_once(pu)
        )
    assert comb(80, 20) == exact.TOTAL_DRAWS
