"""Regression tests for E151 (45%+ methods, leaderboard models, 8 pick-10 tickets).

These pin the exact probability identities and the structural invariants the
E151 deliverable rests on. They must never be relaxed to accommodate a claimed
edge: under uniform drawing every fixed pick-k set has the same full-hit
probability, and 8 disjoint pick-10 tickets always total exactly 20 hits.
"""

from __future__ import annotations

import csv
import importlib.util
import json
import math
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import hypergeom

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments" / "e151_jackpot_45plus"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"e151_{name}", EXP / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def common():
    return _load("common")


@pytest.fixture(scope="module")
def archive():
    return _load("archive")


@pytest.fixture(scope="module")
def analysis():
    return _load("analysis_45")


@pytest.fixture(scope="module")
def fm_runner():
    return _load("fm_runner")


@pytest.fixture(scope="module")
def fm_analyze():
    return _load("fm_analyze")


@pytest.fixture(scope="module")
def audit():
    return _load("audit")


@pytest.fixture(scope="module")
def tickets():
    return _load("tickets")


# --------------------------------------------------------------------------
# common.py — exact combinatorics
# --------------------------------------------------------------------------
def test_full_hit_probability_matches_both_identities(common):
    for k in range(1, 11):
        p = common.p_full_hit(k)
        assert p == Fraction(math.comb(20, k), math.comb(80, k))
        assert p == Fraction(math.comb(80 - k, 20 - k), math.comb(80, 20))
    assert round(1 / float(common.p_full_hit(10))) == 8_911_711
    assert round(1 / float(common.p_full_hit(9))) == 1_380_688  # 1/1,380,687.6
    assert round(1 / float(common.p_full_hit(8))) == 230_115
    assert round(1 / float(common.p_full_hit(7))) == 40_979


def test_full_hit_probability_is_independent_of_which_numbers(common):
    p = float(common.p_full_hit(10))
    for ticket in (
        list(range(1, 11)),
        [7, 16, 23, 31, 39, 45, 54, 56, 64, 70],
        list(range(71, 81)),
    ):
        assert math.isclose(common.p_full_hit_ticket(ticket), p, rel_tol=0, abs_tol=0)


def test_union_full_hit_for_disjoint_pick10_matches_closed_form(common):
    eight = [list(range(10 * g + 1, 10 * g + 11)) for g in range(8)]
    p_single = float(common.p_full_hit(10))
    # Two disjoint pick-10 both fully drawn <=> the draw is exactly their union.
    closed = 8 * p_single - math.comb(8, 2) / math.comb(80, 20)
    assert math.isclose(common.p_union_full_hit(eight, 10), closed, rel_tol=1e-9)
    thirty = common.p_at_least_once(common.p_union_full_hit(eight, 10), 30)
    assert math.isclose(thirty, 2.69305043e-5, rel_tol=1e-6)  # E144's exact value


def test_union_full_hit_of_identical_tickets_is_the_single_probability(common):
    same = [list(range(1, 11))] * 3
    assert math.isclose(
        common.p_union_full_hit(same, 10), float(common.p_full_hit(10)), rel_tol=1e-12
    )


def test_sum_pmf_and_exact_mean_pvalue(common):
    pmf = common.hits_sum_pmf(n_draws=3, size=20)
    assert math.isclose(pmf.sum(), 1.0, abs_tol=1e-12)
    assert math.isclose((np.arange(len(pmf)) * pmf).sum(), 15.0, abs_tol=1e-9)
    assert common.mean_hits_pvalue(total_hits=0, n_draws=3, size=20) == 1.0
    one_draw = common.mean_hits_pvalue(total_hits=9, n_draws=1, size=20)
    assert math.isclose(one_draw, hypergeom.sf(8, 80, 20, 20), rel_tol=1e-12)


def test_conditional_pick10_jackpot_inside_a_hindsight_pool(common):
    # Even a 50% pool (10 hits) only contains ONE winning pick-10 among C(20,10).
    assert common.conditional_pick10_jackpot(10) == Fraction(1, math.comb(20, 10))
    assert common.conditional_pick10_jackpot(12) == Fraction(
        math.comb(12, 10), math.comb(20, 10)
    )
    assert common.conditional_pick10_jackpot(9) == 0
    dist = {9: 0.5, 10: 0.5}
    expected = 0.5 * float(common.conditional_pick10_jackpot(10))
    assert math.isclose(common.hindsight_bound(dist), expected, rel_tol=1e-12)


def test_nested_picks_are_nested_and_sized(common):
    ticket = [5, 7, 9, 12, 27, 34, 50, 53, 64, 71]
    score = np.zeros(80)
    score[np.array(ticket) - 1] = np.arange(10, 0, -1)  # 5 is best, 71 is worst
    nested = common.nested_picks(ticket, score, ks=(10, 9, 8, 7))
    assert nested[10] == sorted(ticket)
    for small, large in ((7, 8), (8, 9), (9, 10)):
        assert set(nested[small]) <= set(nested[large])
        assert len(nested[small]) == small
    assert 71 not in nested[9]


def test_max_run(common):
    assert common.max_run([1, 2, 3, 10]) == 3
    assert common.max_run([2, 4, 6]) == 1
    assert common.max_run([80, 79]) == 2


# --------------------------------------------------------------------------
# archive.py — strict gate and draw-replacement null
# --------------------------------------------------------------------------
def _write_snapshot(folder: Path, day: str, prev_day: str, generated: str, pools):
    folder.mkdir(parents=True)
    rows = [
        {"method": m, "category": "T", "size": 20, "numbers": list(p)} for m, p in pools
    ]
    (folder / "ALL_METHODS_PREDICTIONS.json").write_text(
        json.dumps({"date": day, "predictions": rows})
    )
    (folder / "daily_report.json").write_text(
        json.dumps({"date": day, "generated_at": generated, "data_date": prev_day})
    )
    with (folder / "predictions.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["timestamp", "x"])
        writer.writeheader()
        writer.writerow({"timestamp": f"{day}T05:00:00", "x": 1})


def _draws():
    base = list(range(1, 21))
    return [
        {"issue": 2026100, "date": "2026-05-01", "numbers": base},
        {"issue": 2026101, "date": "2026-05-02", "numbers": base},
        {"issue": 2026102, "date": "2026-05-03", "numbers": list(range(61, 81))},
    ]


def test_load_panel_accepts_only_same_day_pre_draw_snapshots(archive, tmp_path):
    root = tmp_path / "kl8"
    pool_a = list(range(1, 21))
    pool_b = list(range(21, 41))
    _write_snapshot(
        root / "2026-05-02",
        "2026-05-02",
        "2026-05-01",
        "2026-05-02T05:10:00",
        [("A", pool_a), ("B", pool_b), ("A_alias", pool_a)],
    )
    # Generated after the 21:30 draw -> must be excluded.
    _write_snapshot(
        root / "2026-05-03",
        "2026-05-03",
        "2026-05-02",
        "2026-05-03T22:00:00",
        [("A", pool_a)],
    )
    panel = archive.load_panel(root, _draws(), "2026-05-01", "2026-05-03")
    assert [d["date"] for d in panel.days] == ["2026-05-02"]
    assert panel.days[0]["issue"] == 2026101
    assert panel.excluded["2026-05-03"].startswith("generated_at")
    pools = panel.days[0]["pools"]
    assert len(pools) == 2  # alias merged into one distinct pool
    assert sorted(pools[0]["aliases"]) == ["A", "A_alias"]


def test_draw_replacement_null_keeps_pool_structure(archive):
    pool_a = list(range(1, 21))
    days = [
        {
            "date": "2026-05-02",
            "issue": 2026101,
            "numbers": list(range(1, 21)),
            "pools": [
                {"method": "A", "numbers": pool_a, "aliases": ["A", "A2"]},
                {"method": "B", "numbers": list(range(21, 41)), "aliases": ["B"]},
            ],
        }
    ]
    rng = np.random.default_rng(0)
    methods, observed, null = archive.hits_and_null(days, rng, n_null=4000)
    assert methods == ["A", "A2", "B"]
    assert observed.tolist() == [[20, 20, 0]]
    assert null.shape == (4000, 1, 3)
    assert (null[:, 0, 0] == null[:, 0, 1]).all()  # aliases share one pool
    assert abs(null[:, 0, 0].mean() - 5.0) < 0.15
    assert abs(null[:, 0, 2].mean() - 5.0) < 0.15


# --------------------------------------------------------------------------
# analysis_45.py — causal selection, consensus, hindsight bound
# --------------------------------------------------------------------------
def _toy_panel():
    issues = list(range(2026001, 2026041))
    methods = ["m0", "m1", "m2", "m3"]
    observed = np.full((40, 4), 5, dtype=np.int8)
    observed[:20, 0] = 9  # m0: 45%+ on every one of the first 20 days
    observed[20:, 1] = 9  # m1: 45%+ only in the second half
    observed[:, 3] = -1  # m3 never observed
    return issues, methods, observed


def test_select_methods_is_causal_and_window_bounded(analysis):
    issues, methods, observed = _toy_panel()
    at_day_30 = analysis.select_methods(
        30, issues, observed, methods, window=10, k=1, scoring="count45"
    )
    assert methods[at_day_30[0]] == "m1"  # only the trailing 10 issues count
    at_day_15 = analysis.select_methods(
        15, issues, observed, methods, window=10, k=1, scoring="count45"
    )
    assert methods[at_day_15[0]] == "m0"
    # Future days must not matter: corrupt them and the choice is unchanged.
    tampered = observed.copy()
    tampered[16:, :] = 9
    again = analysis.select_methods(
        15, issues, tampered, methods, window=10, k=1, scoring="count45"
    )
    assert again == at_day_15
    # Unobserved methods are never selected; k larger than observed is clipped.
    many = analysis.select_methods(
        30, issues, observed, methods, window=10, k=10, scoring="count45"
    )
    assert 3 not in many and len(many) == 3


def test_consensus_top_k_is_nested_and_deterministic(analysis):
    pools = [
        {"numbers": list(range(1, 21)), "aliases": ["a"]},
        {"numbers": list(range(11, 31)), "aliases": ["b"]},
        {"numbers": list(range(21, 41)), "aliases": ["c"]},
    ]
    picks = analysis.consensus_picks(pools, ks=(10, 9, 8, 7))
    assert len(picks[10]) == 10 and set(picks[7]) <= set(picks[8]) <= set(picks[9])
    assert set(range(11, 21)) <= set(picks[10])  # the doubly-voted numbers lead
    assert picks == analysis.consensus_picks(list(reversed(pools)), ks=(10, 9, 8, 7))


def test_hindsight_bound_uses_best_pool_distribution(analysis, common):
    best = np.array([8, 9, 10, 10, 12])
    bound = analysis.hindsight_bound_from_best(best)
    expected = (
        2 * float(common.conditional_pick10_jackpot(10))
        + float(common.conditional_pick10_jackpot(12))
    ) / 5
    assert math.isclose(bound, expected, rel_tol=1e-12)


# --------------------------------------------------------------------------
# fm_runner.py / fm_analyze.py — leakage-free plan and metric sanity
# --------------------------------------------------------------------------
def test_walk_forward_plan_never_sees_the_target(fm_runner):
    plan = fm_runner.walk_forward_plan(n_draws=2089, n_targets=150)
    assert len(plan) == 150
    assert plan[0].pos == 2089 - 150 and plan[-1].pos == 2088
    assert all(t.context_end == t.pos for t in plan)


def test_onehot_matrix(fm_runner):
    draws = [
        {"numbers": list(range(1, 21))},
        {"numbers": list(range(61, 81))},
    ]
    mat = fm_runner.onehot_matrix(draws)
    assert mat.shape == (2, 80) and mat.sum(axis=1).tolist() == [20, 20]
    assert mat[1, 60] == 1 and mat[1, 0] == 0


def test_fm_metrics_perfect_and_constant(fm_analyze):
    rng = np.random.default_rng(1)
    y = np.zeros((6, 80), dtype=int)
    for row in y:
        row[rng.choice(80, 20, replace=False)] = 1
    perfect = fm_analyze.evaluate(y.astype(float), y)
    assert perfect["top20_mean_hits"] == 20.0 and perfect["brier"] == 0.0
    assert perfect["top10_mean_hits"] == 10.0
    constant = fm_analyze.evaluate(np.full((6, 80), 0.25), y)
    assert math.isclose(constant["brier"], 0.1875, abs_tol=1e-12)


# --------------------------------------------------------------------------
# audit.py — forward audit arithmetic
# --------------------------------------------------------------------------
def test_ticket_audit_counts_full_hits_and_exact_p(audit):
    ticket = list(range(1, 11))
    draws = [
        {"issue": 2026236, "numbers": list(range(1, 21))},
        {"issue": 2026237, "numbers": list(range(1, 21))},
        {"issue": 2026238, "numbers": list(range(21, 41))},
        {"issue": 2026239, "numbers": list(range(21, 41))},  # outside horizon
    ]
    result = audit.ticket_audit([ticket], draws, first_issue=2026236, horizon=3)
    assert result["n_settled"] == 3 and result["horizon"] == 3
    assert result["per_draw_hits"] == [[10], [10], [0]]
    assert result["full_hits"] == [2]
    assert math.isclose(result["mean_hits"][0], 20 / 3)
    assert 0 < result["mean_hits_p"][0] < 1e-6


# --------------------------------------------------------------------------
# tickets.py — eight-way partition, crowding repair, nesting
# --------------------------------------------------------------------------
def test_cluster_streams_merges_most_correlated_first(tickets):
    corr = np.eye(10)
    corr[0, 1] = corr[1, 0] = 0.9
    corr[2, 3] = corr[3, 2] = 0.8
    groups = tickets.cluster_streams(corr, n_groups=8)
    assert sorted(map(sorted, groups)) == sorted(
        [[0, 1], [2, 3], [4], [5], [6], [7], [8], [9]]
    )


def test_partition_tickets_cover_all_numbers_and_repair_runs(tickets, common):
    rng = np.random.default_rng(3)
    scores = rng.random((8, 80))
    built, info = tickets.build_partition(scores, seed=20261010)
    assert len(built) == 8 and all(len(t) == 10 for t in built)
    assert sorted(n for t in built for n in t) == list(range(1, 81))
    assert all(common.max_run(t) <= 2 for t in built)
    assert info["preference_value_after"] >= info["preference_value_before"] * 0.98
    again, _ = tickets.build_partition(scores, seed=20261010)
    assert again == built


def test_partition_total_hits_is_always_twenty(tickets):
    rng = np.random.default_rng(4)
    built, _ = tickets.build_partition(rng.random((8, 80)), seed=1)
    for _ in range(50):
        draw = set(rng.choice(np.arange(1, 81), 20, replace=False).tolist())
        assert sum(len(draw & set(t)) for t in built) == 20


# --------------------------------------------------------------------------
# reviewer-driven additions
# --------------------------------------------------------------------------
def test_select_pools_returns_distinct_pools_not_aliases(analysis, archive):
    pool_a = list(range(1, 21))
    pool_b = list(range(21, 41))
    days = []
    for i in range(12):
        days.append(
            {
                "date": f"2026-06-{i + 1:02d}",
                "issue": 2026150 + i,
                "pos": 100 + i,
                "numbers": pool_a
                if i < 11
                else pool_b,  # A is a 45%+ pool on days 0..10
                "pools": [
                    {"method": "A", "numbers": pool_a, "aliases": ["A", "A2", "A3"]},
                    {"method": "B", "numbers": pool_b, "aliases": ["B"]},
                ],
            }
        )
    sim = archive.simulate(days, np.random.default_rng(0), n_null=50)
    ordinals = [d["pos"] for d in days]
    pools = analysis.select_pools(
        11, ordinals, sim, days, window=10, k=3, scoring="count45"
    )
    assert pools == [0, 1]  # three aliases of A collapse to one pool, then B
    methods = analysis.select_methods(
        11, ordinals, sim.observed, sim.methods, window=10, k=3, scoring="count45"
    )
    assert [sim.methods[m] for m in methods] == ["A", "A2", "A3"]


def test_load_panel_accounts_for_draws_without_snapshots(archive, tmp_path):
    root = tmp_path / "kl8"
    root.mkdir()
    panel = archive.load_panel(root, _draws(), "2026-05-01", "2026-05-03")
    assert panel.days == [] and panel.draws_in_range == 3
    assert set(panel.excluded.values()) == {"no snapshot folder"}


def test_recentred_brier_removes_level_only(fm_analyze):
    rng = np.random.default_rng(2)
    y = np.zeros((5, 80), dtype=int)
    for row in y:
        row[rng.choice(80, 20, replace=False)] = 1
    low = fm_analyze.evaluate(np.full((5, 80), 0.02), y)  # badly off level, no ranking
    assert low["brier"] > 0.19 and math.isclose(
        low["brier_recentred"], 0.1875, abs_tol=1e-12
    )
    perfect = fm_analyze.evaluate(y.astype(float), y)
    assert perfect["brier_recentred"] == 0.0 and perfect["score_sum_per_draw"] == 20.0


def test_e143_audit_has_custody_verified_window(audit):
    draws = [{"issue": 2026236 + i, "numbers": list(range(1, 21))} for i in range(31)]
    out = audit.audit_all(draws)
    assert out["E143"]["n_settled"] == 30
    assert out["E143"]["verified_custody"]["first_issue"] == 2026237
    assert out["E143"]["verified_custody"]["horizon"] == 29
    assert out["E150"]["mean_hits_p"] is None
    assert out["_family"]["n_tests"] == 13


def test_union_full_hit_matches_venn_dp_for_small_cases(common):
    sys.path.insert(0, str(ROOT))
    from Tools.ticket_overlap import any_hit_probability

    tickets = [list(range(1, 11)), list(range(6, 16)), list(range(71, 81))]
    assert math.isclose(
        common.p_union_full_hit(tickets, 10),
        any_hit_probability(tickets, 10),
        rel_tol=1e-9,
    )
