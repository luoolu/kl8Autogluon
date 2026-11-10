"""E155: layered pick-10 net (exact odds, frozen tickets) and the selection ceiling."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
from collections import Counter
from fractions import Fraction
from itertools import combinations
from math import comb
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments" / "e155_ceiling_net"
FROZEN_SHA = "3ba51a265d0e56442a00a3129e3463ded3050930b6cc9b8e11a8ffecb57ff650"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"e155_{name}", EXP / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def layers():
    return _load("layers")


@pytest.fixture(scope="module")
def ceiling():
    return _load("ceiling")


@pytest.fixture(scope="module")
def frozen():
    return json.loads((EXP / "layers_frozen.json").read_text())


# ───────────────────────────── GF(8) and the net ─────────────────────────────


def test_gf8_is_a_field(layers):
    mul = layers.gf8_mul
    els = range(8)
    assert all(mul(a, b) == mul(b, a) for a in els for b in els)
    assert all(
        mul(mul(a, b), c) == mul(a, mul(b, c)) for a in els for b in els for c in els
    )
    assert all(
        mul(a, b ^ c) == mul(a, b) ^ mul(a, c) for a in els for b in els for c in els
    )
    assert all(mul(1, a) == a and mul(0, a) == 0 for a in els)
    # every non-zero element is invertible: its row is a permutation
    assert all(sorted(mul(a, b) for b in els) == list(els) for a in range(1, 8))


def test_each_slope_used_at_most_twice(layers):
    assert max(Counter(layers.SLOPES).values()) == 2
    assert len(layers.SLOPES) == 10


def test_every_layer_partitions_1_to_80(frozen):
    assert len(frozen["layers"]) == 8
    for layer in frozen["layers"]:
        assert len(layer) == 8 and all(len(t) == 10 for t in layer)
        assert sorted(v for t in layer for v in t) == list(range(1, 81))


def test_tickets_of_different_layers_share_2_2_1_1_1_1_1_1(frozen):
    ls = frozen["layers"]
    for a, b in combinations(range(8), 2):
        for t in ls[a]:
            shared = sorted((len(set(t) & set(u)) for u in ls[b]), reverse=True)
            assert shared == [2, 2, 1, 1, 1, 1, 1, 1]


def test_overlap_profile_cannot_be_improved():
    """Ten numbers over the 8 blocks of another partition: the per-ticket loss
    sum_o C(60+o, o) is smallest for (2,2,1,1,1,1,1,1)."""

    def loss(profile):
        return sum(comb(60 + o, o) for o in profile)

    def profiles(total, parts, cap):
        if parts == 0:
            if total == 0:
                yield ()
            return
        for o in range(min(cap, total), -1, -1):
            for rest in profiles(total - o, parts - 1, o):
                yield (o, *rest)

    best = min(profiles(10, 8, 10), key=loss)
    assert best == (2, 2, 1, 1, 1, 1, 1, 1)


def test_frozen_layers_follow_the_grid_rule(frozen, layers):
    grid = np.array(frozen["grid"])
    assert layers.all_layers(grid) == frozen["layers"]
    assert tuple(frozen["slopes"]) == layers.SLOPES


def test_grid_columns_hold_their_number_blocks(frozen, layers):
    grid = np.array(frozen["grid"])
    for slope in range(8):
        cols = [c for c in range(10) if layers.SLOPES[c] == slope]
        got = sorted(int(v) for c in cols for v in grid[:, c])
        assert got == list(layers.COLUMN_BLOCK[cols[0]])


def test_search_is_deterministic_and_reproduces_the_frozen_grid(frozen, layers):
    assert layers.seed_from_e152() == frozen["seed"]
    assert layers.search_grid(frozen["seed"]).tolist() == frozen["grid"]


# ───────────────────────────── prize-sharing constraints ─────────────────────────────


def test_decade_and_last_digit_limits_hold_for_all_64_tickets(frozen):
    for layer in frozen["layers"]:
        for t in layer:
            assert max(np.bincount([(v - 1) // 10 for v in t], minlength=8)) <= 3
            assert max(np.bincount([v % 10 for v in t], minlength=10)) <= 3


def test_first_four_layers_have_no_consecutive_numbers(frozen):
    for layer in frozen["layers"][:4]:
        for t in layer:
            assert all(b - a > 1 for a, b in zip(t, t[1:]))


def test_the_only_consecutive_pairs_are_the_seven_class_boundaries(frozen, layers):
    found = []
    for a, layer in enumerate(frozen["layers"]):
        for t in layer:
            pairs = [(x, y) for x, y in zip(t, t[1:]) if y - x == 1]
            assert len(pairs) <= 1
            found += pairs
            assert frozen["consecutive_pairs"][a][layer.index(t)] == len(pairs)
    assert sorted(found) == sorted(layers.BOUNDARY_PAIRS)


def test_frozen_payload_hash(frozen):
    body = {k: v for k, v in frozen.items() if k != "sha256"}
    digest = hashlib.sha256(
        json.dumps(body, ensure_ascii=False, sort_keys=True).encode()
    ).hexdigest()
    assert digest == frozen["sha256"] == FROZEN_SHA
    assert frozen["target_issues"] == [2026300, 2026329]


# ───────────────────────────── exact odds ─────────────────────────────


def test_closed_form_matches_inclusion_exclusion_on_the_frozen_tickets(frozen, layers):
    for k in (1, 2, 5, 8):
        tickets = [t for layer in frozen["layers"][:k] for t in layer]
        s1, s2, s3 = layers.covered_draws_bruteforce(tickets)
        assert s3 == 0  # three tickets never fit in one draw
        assert s1 - s2 == layers.covered_draws_formula(k)
        assert frozen["exact_odds"][str(k)]["covered_draws"] == s1 - s2


def test_one_layer_is_the_e152_optimum(layers):
    # 8*C(70,10) - 28 draws, i.e. 1 in 1,113,964 per draw and 1 in 37,133 in 30
    assert layers.covered_draws_formula(1) == 8 * comb(70, 10) - 28
    assert round(float(1 / layers.p_draw(1))) == 1_113_964
    assert round(1 / layers.p_within(layers.p_draw(1), 30)) == 37_133


def test_layers_scale_the_chance_almost_linearly(layers):
    single = Fraction(comb(70, 10), comb(80, 20))
    for k in range(1, 9):
        p = layers.p_draw(k)
        bound = 8 * k * single  # no set of 8k tickets can beat the union bound
        assert p < bound
        assert 1 - p / bound < 4e-8
    assert round(float(1 / layers.p_draw(8))) == 139_245
    assert round(1 / layers.p_within(layers.p_draw(8), 30)) == 4_642


def test_same_budget_in_fewer_draws_keeps_the_chance(layers):
    rows = layers.same_budget_rows(240)
    assert [(r["tickets_per_draw"], r["draws"]) for r in rows] == [
        (8, 30),
        (16, 15),
        (24, 10),
        (40, 6),
        (48, 5),
    ]
    assert all(r["cost"] == 480 for r in rows)
    for r in rows:
        assert r["one_in"] == pytest.approx(37_133, abs=1)


def test_system_bets_waste_part_of_the_chance(layers):
    assert layers.system_bet_efficiency(10) == (1, 1.0)
    tickets, eff = layers.system_bet_efficiency(11)
    assert tickets == 11
    # P(at least 10 of 11 drawn) / (11 * single) = (11 + 1/6) / (11 + 11/6)
    assert eff == pytest.approx((11 + 1 / 6) / (11 + 11 / 6))
    assert layers.system_bet_efficiency(12)[1] < eff


# ───────────────────────────── selection ceiling ─────────────────────────────


def test_esp_matches_direct_enumeration(ceiling):
    w = np.array([0.5, 1.0, 1.5, 2.0, 3.0])
    e = ceiling.esp(w, 3)
    for k in range(4):
        direct = sum(math.prod(c) for c in combinations(w, k))
        assert e[k] == pytest.approx(direct)


def test_uniform_weights_give_the_textbook_jackpot_probability(ceiling):
    p = ceiling.ticket_probability(np.ones(80), np.arange(10))
    assert p == pytest.approx(comb(70, 10) / comb(80, 20), rel=1e-12)
    assert 1 / ceiling.P_JACKPOT == pytest.approx(8_911_711.18, abs=0.01)


def test_ticket_probability_against_brute_force_on_22_numbers(ceiling):
    """P(D) ∝ prod of weights over the 20 drawn of 22: enumerate all 231 draws."""
    rng = np.random.default_rng(155)
    w = np.exp(rng.normal(0, 0.3, 22))
    draws = list(combinations(range(22), 20))
    mass = np.array([math.prod(w[list(d)]) for d in draws])
    ticket = np.array([0, 3, 7, 11, 20])
    inside = np.array([set(ticket) <= set(d) for d in draws])
    assert ceiling.ticket_probability(w, ticket) == pytest.approx(
        mass[inside].sum() / mass.sum()
    )
    incl = ceiling.inclusion_probabilities(w)
    assert incl.sum() == pytest.approx(20)
    assert incl[5] == pytest.approx(mass[[5 in d for d in draws]].sum() / mass.sum())


def test_net_multiplier_is_one_without_bias_and_random_nets_stay_neutral(ceiling):
    rng = np.random.default_rng(1)
    part = ceiling.sorted_partition(rng.permutation(80))
    assert ceiling.net_multiplier(np.ones(80), part) == pytest.approx(1.0)
    # with bias, the average over every ticket is still exactly the uniform
    # value, so a partition unrelated to the bias gains nothing on average
    w = ceiling.weights_with_sd(0.02, rng)
    vals = [
        ceiling.net_multiplier(w, ceiling.sorted_partition(rng.permutation(80)))
        for _ in range(300)
    ]
    assert np.mean(vals) == pytest.approx(1.0, abs=0.003)
    oracle = ceiling.net_multiplier(w, ceiling.sorted_partition(np.argsort(-w)))
    assert oracle > 1.01


def test_weights_with_sd_hits_the_requested_spread(ceiling):
    w = ceiling.weights_with_sd(0.02, np.random.default_rng(2))
    eps = ceiling.inclusion_probabilities(w) / 0.25 - 1
    assert eps.std() == pytest.approx(0.02, rel=1e-3)
    assert (ceiling.weights_with_sd(0.0, np.random.default_rng(2)) == 1).all()


def test_sampled_histories_are_valid_draws(ceiling):
    rng = np.random.default_rng(3)
    h = ceiling.sample_history(ceiling.weights_with_sd(0.03, rng), 500, rng)
    assert h.shape == (500, 80) and (h.sum(axis=1) == 20).all()
    assert (ceiling.uniform_history(50, rng).sum(axis=1) == 20).all()


def test_interactions_ignore_how_often_each_number_is_drawn(ceiling):
    rng = np.random.default_rng(4)
    r = ceiling.interaction_matrix(ceiling.uniform_history(400, rng))
    assert np.allclose(r, r.T) and np.allclose(np.diag(r), 0)
    assert np.allclose(r.sum(axis=1), 0, atol=1e-9)  # main effects removed
    j = ceiling.centred_couplings(0.02, rng)
    assert np.allclose(j.sum(axis=1), 0, atol=1e-12)
    assert j[ceiling.IU].std() == pytest.approx(0.02)


def test_local_searches_return_what_they_report(ceiling):
    rng = np.random.default_rng(5)
    dev = ceiling.interaction_matrix(ceiling.uniform_history(300, rng))
    val, ticket = ceiling.best_ticket_by_pairs(dev, rng, restarts=3)
    assert len(set(ticket)) == 10
    assert val == pytest.approx(dev[np.ix_(ticket, ticket)].sum() / 2)
    wval, labels = ceiling.best_partition_by_pairs(dev, rng, restarts=1)
    assert sorted(np.bincount(labels)) == [10] * 8
    direct = sum(dev[np.ix_(labels == k, labels == k)].sum() / 2 for k in range(8))
    assert wval == pytest.approx(direct)
    assert wval > 0  # better than a random partition, whose expectation is 0


def test_first_order_constants(ceiling):
    assert ceiling.TICKET_PER_WITHIN == pytest.approx(1 - 2 / 7 + 90 / 4830)
    assert ceiling.ETA_PER_COUPLING == pytest.approx(1 - 36 / 78 + 306 / 6006)
    assert ceiling.upper_bound_sd(1.0, 1.0, 5.0) == 0.0
    assert ceiling.upper_bound_sd(1.2, 1.0, 5.0) == pytest.approx(0.2)


def test_recorded_ceiling_results_are_null(ceiling):
    """The committed results: no dispersion, no persistence, and the bounds."""
    res = json.loads((EXP / "results" / "ceiling.json").read_text())
    m, p = res["tests"]["marginal"], res["tests"]["pairs"]
    assert m["p_upper_mc"] > 0.05 and p["p_upper_mc"] > 0.05
    assert m["split_half_p_mc"] > 0.05 and p["split_half_p_mc"] > 0.05
    assert m["sd_eps_mom"] == 0.0
    assert 0.015 < m["sd_eps_ub95"] < 0.03 and 0.01 < p["sd_eta_ub95"] < 0.025
    null_world = res["propensity_ceiling"][0]
    assert null_world["sd_eps"] == 0 and null_world["ticket_hot10"] == pytest.approx(1)
