"""Ticket overlap: exact any-ticket tails and disjoint ticket construction."""

import itertools

import numpy as np
import pytest
from scipy.stats import hypergeom

from Tools.ticket_overlap import any_hit_probability, disjoint_tickets


def block(i):
    return list(range(20 * i + 1, 20 * i + 21))


@pytest.mark.parametrize("threshold", [5, 8, 9, 10])
def test_single_ticket_matches_hypergeometric_tail(threshold):
    expected = hypergeom.sf(threshold - 1, 80, 20, 20)
    assert any_hit_probability([block(0)], threshold) == pytest.approx(
        expected, rel=1e-12
    )


def test_identical_tickets_add_nothing_and_empty_is_zero():
    single = any_hit_probability([block(0)], 8)
    assert any_hit_probability([block(0), block(0), block(0)], 8) == pytest.approx(
        single
    )
    assert any_hit_probability([], 8) == 0.0


def test_disjoint_tickets_match_independent_enumeration():
    # Direct multivariate hypergeometric enumeration over three blocks + rest.
    from math import comb

    total = 0
    for a, b, c in itertools.product(range(21), repeat=3):
        rest = 20 - a - b - c
        if rest < 0 or max(a, b, c) < 8:
            continue
        total += comb(20, a) * comb(20, b) * comb(20, c) * comb(20, rest)
    expected = total / comb(80, 20)
    got = any_hit_probability([block(0), block(1), block(2)], 8)
    assert got == pytest.approx(expected, rel=1e-12)
    assert got == pytest.approx(0.21102, abs=1e-5)


def test_partial_overlap_matches_simulation_and_sits_between_extremes():
    tickets = [block(0), list(range(11, 31)), list(range(25, 45))]
    exact = any_hit_probability(tickets, 8)
    rng = np.random.default_rng(1)
    draws = np.argsort(rng.random((200_000, 80)), axis=1)[:, :20] + 1
    member = np.zeros((3, 81), dtype=bool)
    for i, t in enumerate(tickets):
        member[i, t] = True
    hits = member[:, draws].sum(axis=2)
    simulated = (hits.max(axis=0) >= 8).mean()
    assert exact == pytest.approx(simulated, abs=0.003)
    assert (
        any_hit_probability([block(0)], 8)
        < exact
        < any_hit_probability([block(0), block(1), block(2)], 8)
    )


def test_disjoint_tickets_follow_sources_then_vote_padding():
    sources = [
        {"method": "A", "numbers": block(0)},
        {"method": "B", "numbers": list(range(11, 31))},
    ]
    votes = [
        {"numbers": list(range(61, 81))},
        {"numbers": list(range(61, 71)) + list(range(41, 51))},
    ]
    tickets = disjoint_tickets(sources, votes, 3)
    assert [t["source_method"] for t in tickets] == ["A", "B", None]
    assert tickets[0]["numbers"] == block(0)
    assert tickets[0]["n_from_source"] == 20
    # B keeps its ten unused numbers and is padded by the highest-vote rest.
    assert tickets[1]["n_from_source"] == 10
    assert set(range(21, 31)) <= set(tickets[1]["numbers"])
    assert set(range(61, 71)) <= set(tickets[1]["numbers"])
    everything = [n for t in tickets for n in t["numbers"]]
    assert len(everything) == len(set(everything)) == 60
    assert all(t["numbers"] == sorted(t["numbers"]) for t in tickets)
    assert disjoint_tickets(sources, votes, 3) == tickets


def test_disjoint_tickets_skip_duplicate_sources_and_validate_k():
    same = {"method": "A", "numbers": block(0)}
    alias = {"method": "Z", "numbers": list(reversed(block(0)))}
    tickets = disjoint_tickets([same, alias], [], 2)
    assert [t["source_method"] for t in tickets] == ["A", None]
    assert tickets[1]["numbers"] == block(1)  # no votes: ascending fill
    with pytest.raises(ValueError):
        disjoint_tickets([], [], 5)
    with pytest.raises(ValueError):
        disjoint_tickets([], [], 0)
