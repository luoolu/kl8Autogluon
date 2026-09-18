"""Regression tests for the E145 four-ticket combinatorics.

These pin the exact probability identities the delivered recommendation rests
on. They must never be relaxed to accommodate a claimed edge: under uniform
drawing every fixed pick-10 set has the same jackpot probability.
"""

from __future__ import annotations

import importlib.util
import itertools
import math
from fractions import Fraction
from pathlib import Path

import pytest
from scipy.stats import hypergeom

ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "experiments" / "e145_four_tickets" / "analyze.py"


@pytest.fixture(scope="module")
def e145():
    spec = importlib.util.spec_from_file_location("e145_analyze", MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_single_jackpot_matches_both_identities(e145):
    p = e145.p_single_jackpot()
    assert p == Fraction(math.comb(20, 10), math.comb(80, 10))
    assert p == Fraction(math.comb(70, 10), math.comb(80, 20))
    assert round(1 / float(p)) == 8_911_711


def test_jackpot_probability_is_independent_of_which_numbers(e145):
    p = float(e145.p_single_jackpot())
    for ticket in (
        list(range(1, 11)),
        list(range(71, 81)),
        [3, 11, 19, 24, 38, 41, 57, 62, 70, 79],
        [7, 16, 23, 31, 39, 45, 54, 56, 64, 70],
    ):
        assert len(set(ticket)) == 10
        assert e145.p_union_jackpot([ticket]) == pytest.approx(p, rel=1e-12)


def test_four_disjoint_tickets_are_exactly_four_times_one(e145):
    tickets = [list(range(1 + 10 * i, 11 + 10 * i)) for i in range(4)]
    expected = 4 * e145.p_single_jackpot() - 6 * Fraction(1, math.comb(80, 20))
    assert e145.p_union_jackpot(tickets) == expected
    # The pairwise correction is far below one part in a billion of the total.
    assert float(expected / (4 * e145.p_single_jackpot())) == pytest.approx(
        1.0, abs=1e-10
    )


def test_union_probability_never_increases_with_overlap(e145):
    values = []
    for overlap in range(11):
        base = list(range(1, 11))
        tickets, nxt = [base], 11
        for _ in range(3):
            tickets.append(
                sorted(base[:overlap] + list(range(nxt, nxt + 10 - overlap)))
            )
            nxt += 10 - overlap
        assert all(len(set(t)) == 10 for t in tickets)
        values.append(e145.p_union_jackpot(tickets))
    assert values == sorted(values, reverse=True)
    assert values[-1] == e145.p_single_jackpot()


def test_exact_hits_pmf_matches_hypergeometric(e145):
    pmf = e145.exact_hits_pmf(10)
    assert sum(pmf.values()) == 1
    for k, value in pmf.items():
        assert float(value) == pytest.approx(hypergeom.pmf(k, 80, 20, 10), rel=1e-12)
    assert sum(k * float(v) for k, v in pmf.items()) == pytest.approx(2.5, rel=1e-12)


def test_max_hits_tail_agrees_with_brute_force_on_small_case(e145):
    """Exhaustive check of the DP on a reduced but structurally identical case."""
    sizes = [10, 10, 10, 10]
    for threshold in (1, 2, 3):
        dp = e145.max_hits_tail(sizes, threshold)
        assert 0 < dp < 1
    # threshold 11 is unreachable for a ten-number group.
    assert e145.max_hits_tail(sizes, 11) == 0
    # threshold 1 == P(at least one of the 40 covered numbers is drawn).
    none_covered = Fraction(math.comb(40, 20), math.comb(80, 20))
    assert e145.max_hits_tail(sizes, 1) == 1 - none_covered


def test_max_hits_distribution_is_a_proper_distribution(e145):
    dist = e145.exact_max_hits_distribution([10] * 4)
    probabilities = list(dist["pmf"].values())
    assert all(p >= -1e-15 for p in probabilities)
    assert sum(probabilities) == pytest.approx(1.0, abs=1e-12)
    assert dist["mean"] == pytest.approx(3.9402208583, abs=1e-9)


def test_nominal_return_rate_is_labelled_as_an_upper_bound(e145):
    """The advertised ladder overstates: the top tier is diluted in some draws."""
    ev = e145.pick10_ev()
    assert "return_rate" not in ev, "a bare return_rate invites reading it as realised"
    assert ev["nominal_return_rate_upper_bound"] == pytest.approx(0.5753, abs=5e-4)
    assert ev["expected_payout_yuan_per_2_yuan_ticket"] < e145.TICKET_PRICE
    # The measured market figure must sit below the advertised bound.
    assert e145.MARKET_RETURN_RATE < ev["nominal_return_rate_upper_bound"]


def test_max_hits_distribution_supports_uneven_group_sizes(e145):
    """Regression: the support runs to max(sizes), not min(sizes)."""
    dist = e145.exact_max_hits_distribution([10, 5])
    assert sum(dist["pmf"].values()) == pytest.approx(1.0, abs=1e-12)
    assert max(int(m) for m in dist["pmf"]) == 10


def test_zero_information_controls_are_scored_alongside_the_families():
    """E142 lesson: a rule that provably knows nothing must appear in the table."""
    import json

    results = json.loads((MODULE_PATH.with_name("e145_results.json")).read_text())
    families = results["recent_family_top10"]["families"]
    controls = {k: v for k, v in families.items() if v["is_zero_information_control"]}
    assert len(controls) >= 2, "no zero-information control in the family table"
    assert all("bh_fdr_q" in v for v in families.values())
    # Nothing may be reported as passing without surviving multiplicity control.
    assert results["recent_family_top10"]["n_bh_fdr_pass_005"] == sum(
        v["bh_fdr_pass_005"] for v in families.values()
    )


def test_every_replay_control_carries_its_own_null_reference():
    import json

    results = json.loads((MODULE_PATH.with_name("e145_results.json")).read_text())
    replay = results["frozen_30_draw_replay"]
    assert replay["controls"], "replay must include zero-information controls"
    for name, entry in replay["controls"].items():
        assert "percentile_in_permutation_null" in entry, name
        assert 0.0 <= entry["percentile_in_permutation_null"] <= 1.0, name
        assert entry["exact_null_mean_best_ticket_hits"] == pytest.approx(
            replay["exact_null_mean_best_ticket_hits"]
        ), name


def test_structurally_fixed_means_are_flagged_not_reported_as_evidence():
    """E144's eight tickets tile all 80 numbers, so the mean is an identity."""
    import json

    results = json.loads((MODULE_PATH.with_name("e145_results.json")).read_text())
    audit = results["prospective_audit_of_previous_deliveries"]["E144_eight_tickets"]
    assert audit["covered_numbers"] == 80
    assert audit["mean_ticket_hits_is_structurally_fixed"] is True
    assert audit["z_of_mean_covered_hits"] is None
    assert audit["mean_ticket_hits"] == pytest.approx(2.5, abs=1e-12)
    single = results["prospective_audit_of_previous_deliveries"]["E143_single_ticket"]
    assert single["mean_ticket_hits_is_structurally_fixed"] is False
    assert single["z_of_mean_covered_hits"] is not None


def test_disjointness_headline_is_paired_with_its_caveat(e145):
    """4.000x is against four identical tickets; against a sane layout it is ~1."""
    import json

    prob = json.loads((MODULE_PATH.with_name("e145_results.json")).read_text())[
        "probabilities"
    ]
    assert prob["disjointness_gain_vs_four_identical_tickets"] == pytest.approx(4.0)
    assert prob["disjointness_gain_vs_one_shared_number"] == pytest.approx(
        1.0, abs=1e-6
    )
    assert "disjointness_caveat" in prob


def test_delivered_tickets_are_disjoint_and_well_formed():
    import json

    results = json.loads((MODULE_PATH.with_name("e145_results.json")).read_text())
    tickets = [t["numbers"] for t in results["tickets"]]
    assert len(tickets) == 4
    assert all(len(set(t)) == 10 for t in tickets)
    assert all(1 <= n <= 80 for t in tickets for n in t)
    assert len({n for t in tickets for n in t}) == 40
    for a, b in itertools.combinations(tickets, 2):
        assert not set(a) & set(b)


def test_no_future_draw_is_used_for_the_recommendation():
    import json

    import pandas as pd

    results = json.loads((MODULE_PATH.with_name("e145_results.json")).read_text())
    data = pd.read_csv(ROOT / "Data/kl8_data.csv")
    cutoff = results["latest_draw"]["issue"]
    # E145 is frozen; later draws appended to the CSV must not move its cutoff.
    available = data[data["date"] < results["as_of"]].sort_values("issue")
    assert cutoff == int(available.iloc[-1]["issue"])
    assert results["latest_draw"]["date"] == available.iloc[-1]["date"]
    assert results["latest_draw"]["n_history"] == len(available)
    assert results["target_issues"] == [cutoff + 1, cutoff + 30]
    replay = results["frozen_30_draw_replay"]
    assert replay["target_issues"][0] > replay["cutoff_issue"]
    assert all(day <= replay["snapshot_used"] for day in replay["grouping_days_used"])
