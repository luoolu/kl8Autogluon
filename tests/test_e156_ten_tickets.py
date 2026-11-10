"""E156: the optimal ten pick-10 tickets, their extension to sixteen, the theorem."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from collections import Counter
from fractions import Fraction
from itertools import combinations
from math import comb
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments" / "e156_ten_tickets"
FROZEN_SHA = "77ae2c3b884ae44e277efbd703169aaacb849b573f4fce4b991e65cc0a14cb64"


@pytest.fixture(scope="module")
def ten():
    spec = importlib.util.spec_from_file_location("e156_ten", EXP / "ten.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def frozen():
    return json.loads((EXP / "tickets_frozen.json").read_text())


@pytest.fixture(scope="module")
def base(frozen):
    return list(frozen["tickets"].values())


@pytest.fixture(scope="module")
def extra(frozen):
    return list(frozen["extension"].values())


# ───────────────────────────── the theorem ─────────────────────────────


def test_pair_costs(ten):
    # two tickets sharing o numbers lie together in C(60+o, o) draws
    assert [ten.pair_cost(o) for o in range(4)] == [1, 61, 1891, 39711]
    assert ten.pair_cost(10) == comb(70, 10)  # the same ticket twice


def test_optimal_excess_formula(ten):
    assert ten.optimal_excess(8) == 28  # E152: a partition
    assert ten.optimal_excess(10) == 45 + 60 * 20 == 1245
    assert ten.optimal_excess(16) == 120 + 60 * 80 == 4920
    # the proof needs the optimum to stay below the cost of one 3-number overlap
    assert all(ten.optimal_excess(m) < ten.pair_cost(3) for m in range(9, 17))
    with pytest.raises(ValueError):
        ten.optimal_excess(17)


def test_covered_draws_matches_hand_counts(ten):
    one = [list(range(1, 11))]
    assert ten.covered_draws(one) == comb(70, 10)
    disjoint = one + [list(range(11, 21))]
    assert ten.covered_draws(disjoint) == 2 * comb(70, 10) - 1
    share_one = one + [list(range(10, 20))]
    assert ten.covered_draws(share_one) == 2 * comb(70, 10) - 61
    # three tickets inside one 12-number set: all subsets of the union count
    triple = [list(range(1, 11)), list(range(2, 12)), list(range(3, 13))]
    s1 = 3 * comb(70, 10)
    s2 = 2 * comb(69, 9) + comb(68, 8)
    s3 = comb(68, 8)
    assert ten.covered_draws(triple) == s1 - s2 + s3


def test_duplicates_and_sets_too_big_for_a_draw(ten):
    a, b, c = list(range(1, 11)), list(range(11, 21)), list(range(21, 31))
    # a ticket played twice covers nothing new
    assert ten.covered_draws([a, a, b]) == ten.covered_draws([a, b])
    # three disjoint tickets: each pair shares one draw, all three never fit
    assert ten.covered_draws([a, b, c]) == 3 * comb(70, 10) - 3
    assert ten.excess([a, b, c]) == 3 == ten.optimal_excess(3)


def test_the_bound_is_attained_at_nine_tickets(ten):
    nine = ten.nine_tickets()
    assert len(nine) == 9 and all(len(set(t)) == 10 for t in nine)
    assert ten.meets_optimality_conditions(nine)
    assert ten.excess(nine) == ten.optimal_excess(9) == 636


def test_dropping_one_of_the_ten_is_not_an_optimal_nine(ten, base):
    # the numbers only that ticket held go unused, so more is wasted
    assert ten.excess(base[:9]) > ten.optimal_excess(9)
    assert not ten.meets_optimality_conditions(base[:9])


def test_exhaustive_small_model_agrees_with_the_theorem(ten):
    """12 numbers, 8 drawn, 4-number tickets, 4 tickets (a partition holds 3):
    every one of the ~20 million sets is tried."""
    res = ten.analogue_exhaustive()
    assert res["sets_tried"] == comb(494, 3)
    assert res["best_coverage"] == res["predicted_coverage"] == 258
    assert res["all_optimal_sets_meet_conditions"]


def test_search_attack_never_beats_the_minimum(ten):
    """Run the attack for real (three descents from random tickets), then
    check the recorded 40-run result says the same."""
    import sys

    sys.path.insert(0, str(EXP))
    try:
        spec = importlib.util.spec_from_file_location("e156_attack", EXP / "attack.py")
        attack = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(attack)
    finally:
        sys.path.remove(str(EXP))
    rng = np.random.default_rng(7)
    for _ in range(3):
        cost, meets = attack.descend(rng, steps=40_000)
        assert cost >= ten.optimal_excess(10)
        assert meets == (cost == ten.optimal_excess(10))
    res = json.loads((EXP / "results" / "attack.json").read_text())
    assert res["lowest_found"] == res["theorem_minimum"] == 1245
    assert res["runs_below_minimum"] == 0
    assert res["minimum_runs_all_meet_conditions"]


# ───────────────────────────── the frozen tickets ─────────────────────────────


def test_frozen_payload_hash(frozen):
    body = {k: v for k, v in frozen.items() if k != "sha256"}
    digest = hashlib.sha256(
        json.dumps(body, ensure_ascii=False, sort_keys=True).encode()
    ).hexdigest()
    assert digest == frozen["sha256"] == FROZEN_SHA
    assert frozen["target_issues"] == [2026300, 2026329]
    assert list(frozen["tickets"]) == [f"A{i}" for i in range(1, 6)] + [
        f"B{i}" for i in range(1, 6)
    ]


def test_search_reproduces_the_frozen_tickets(ten, frozen, base, extra):
    """Depends on numpy's Generator stream. If a numpy upgrade ever changes it,
    update this test — the frozen file is the source of truth and never changes."""
    assert ten.seed_from_e155() == frozen["seed"]
    got_base, got_extra = ten.tickets_from_slots(ten.search_slots(frozen["seed"]))
    assert got_base == base and got_extra == extra


def test_ten_tickets_use_all_80_numbers_with_20_on_two_tickets(frozen, base):
    usage = Counter(v for t in base for v in t)
    assert sorted(usage) == list(range(1, 81))
    assert Counter(usage.values()) == {1: 60, 2: 20}
    assert (
        sorted(n for n, c in usage.items() if c == 2)
        == frozen["numbers_on_two_tickets"]
    )
    assert all(len(t) == 10 == len(set(t)) for t in base)


def test_overlap_pattern_is_two_rows_of_five(base):
    a, b = base[:5], base[5:]
    for x, y in combinations(a, 2):
        assert not set(x) & set(y)
    for x, y in combinations(b, 2):
        assert not set(x) & set(y)
    for i in range(5):
        for j in range(5):
            assert len(set(a[i]) & set(b[j])) == (0 if i == j else 1)


def test_ten_tickets_reach_the_theorem_minimum(ten, base):
    assert ten.meets_optimality_conditions(base)
    assert ten.excess(base) == ten.optimal_excess(10) == 1245
    assert ten.covered_draws(base) == 10 * comb(70, 10) - 1245
    # no three of them fit in one draw
    assert all(len(set(x) | set(y) | set(z)) > 20 for x, y, z in combinations(base, 3))


def test_extension_keeps_every_prefix_optimal(ten, base, extra):
    for q in range(1, 7):
        tickets = base + extra[:q]
        assert ten.meets_optimality_conditions(tickets)
        assert ten.excess(tickets) == ten.optimal_excess(10 + q)
    for c in extra:
        assert [len(set(c) & set(t)) for t in base] == [1] * 10
    for x, y in combinations(extra, 2):
        assert not set(x) & set(y)
    # with all sixteen, every number is on exactly two tickets
    assert set(Counter(v for t in base + extra for v in t).values()) == {2}


def test_prize_sharing_constraints_hold_for_all_sixteen(base, extra):
    for t in base + extra:
        assert t == sorted(t)
        assert all(y - x > 1 for x, y in zip(t, t[1:]))
        assert max(np.bincount([(v - 1) // 10 for v in t], minlength=8)) <= 3
        assert max(np.bincount([v % 10 for v in t], minlength=10)) <= 3


# ───────────────────────────── odds and comparisons ─────────────────────────────


def test_headline_odds(ten, frozen):
    p = ten.p_draw(10)
    assert p == Fraction(10 * comb(70, 10) - 1245, comb(80, 20))
    assert round(float(1 / p)) == 891_171
    assert round(1 / ten.p_within(p, 30)) == 29_706
    bound = Fraction(10 * comb(70, 10), comb(80, 20))  # no ten tickets can beat it
    assert p < bound and 1 - p / bound < 4e-10
    odds = frozen["exact_odds"]["10"]
    assert odds["excess_draws"] == 1245
    assert odds["any_10_of_10_per_draw"] == pytest.approx(float(p))
    assert round(float(1 / ten.p_draw(16))) == 556_982


def test_a_partition_plus_two_is_not_optimal(ten):
    """The best ten are not the best eight plus two: a ninth ticket must put two
    numbers on one ticket of a partition."""
    net = json.loads(
        (ROOT / "experiments" / "e155_ceiling_net" / "layers_frozen.json").read_text()
    )
    tickets = net["layers"][0] + net["layers"][1][:2]
    assert ten.excess(tickets) == 28 + 2 * (2 * 1891 + 6 * 61) + 1 == 8325
    assert not ten.meets_optimality_conditions(tickets)
    # the difference is real but tiny: about two parts in a billion
    gap = (8325 - 1245) / (10 * comb(70, 10))
    assert 1e-9 < gap < 3e-9


def test_an_11_number_system_bet_is_worse_than_these_ten(ten):
    # 复式 11 码 = 11 tickets (22 yuan): wins iff at least 10 of the 11 are drawn
    hit = comb(11, 10) * comb(69, 10) + comb(69, 9)
    assert Fraction(hit, comb(80, 20)) < ten.p_draw(10)
    assert round(comb(80, 20) / hit) == 931_074
