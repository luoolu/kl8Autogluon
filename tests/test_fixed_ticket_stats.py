"""E150 exact statistics: summed hits, Holm, summaries and confirmatory families."""

from math import comb

import numpy as np
import pytest
from scipy.stats import hypergeom

from e150_helpers import FROZEN, checked, high_hit_entry, random_records, series
from Tools import fixed_ticket_stats as S
from Tools.fixed_ticket_pairs import head_to_head
from Tools.fixed_ticket_tracker import score_draw
from Tools.fixed_tickets import CONFIRMATORY_N


@pytest.mark.parametrize("hits", [[5], [9], [2, 3], [5, 7, 8, 6]])
def test_mean_hits_pvalue_matches_direct_enumeration(hits):
    pmf = hypergeom.pmf(np.arange(21), 80, 20, 20)
    total = np.ones(1)
    for _ in hits:
        total = np.convolve(total, pmf)
    s = sum(hits)
    expected = min(1.0, 2 * min(total[: s + 1].sum(), total[s:].sum()))
    assert S.mean_hits_pvalue(hits) == pytest.approx(expected, rel=1e-12)
    assert S._sum_pmf(len(hits)).sum() == pytest.approx(1.0, abs=1e-12)


def test_sum_distribution_has_hypergeometric_moments():
    pmf = S._sum_pmf(30)
    support = np.arange(len(pmf))
    mean = (support * pmf).sum()
    variance = ((support - mean) ** 2 * pmf).sum()
    assert mean == pytest.approx(150, abs=1e-9)
    assert variance == pytest.approx(30 * 20 * 0.25 * 0.75 * 60 / 79, rel=1e-9)


def test_holm_step_down():
    assert S.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert S.holm([0.5, 0.9]) == pytest.approx([1.0, 1.0])


def test_summarize_expected_counts_and_pick10_accounting():
    rows = [[8, 4, 4, 4], [5, 5, 5, 5], [3, 9, 4, 4]]
    records = [score_draw(FROZEN, draw) for draw in series(rows)]
    summary = S.summarize(records, FROZEN)
    first = summary["tickets"][0]
    assert first["mean_hits"] == pytest.approx(16 / 3)
    assert first["ge8"]["count"] == 1
    assert first["ge8"]["expected"] == pytest.approx(3 * hypergeom.sf(7, 80, 20, 20))
    assert summary["any_of_first"]["3"]["ge8"]["count"] == 2
    assert summary["any_of_first"]["3"]["ge9"]["count"] == 1
    pick10 = summary["pick10"]
    assert pick10["bets"] == 24 and pick10["cost"] == 48
    assert pick10["prize"] == sum(b["prize"] for r in records for b in r["pick10"])
    assert pick10["tiers"]["0"]["expected"] == pytest.approx(
        24 * comb(60, 10) / comb(80, 10)
    )
    assert pick10["nominal_without_top"] == pytest.approx(0.289310, abs=1e-6)


def test_compare_counts_discordant_pairs():
    pairs = [
        {
            "fixed_any40": f40,
            "daily_any40": d40,
            "fixed_any45": False,
            "daily_any45": False,
            "fixed_hits": fh,
            "daily_hits": dh,
        }
        for f40, d40, fh, dh in [(True, False, 16, 15), (False, True, 14, 17)]
    ]
    result = S.compare(pairs)
    assert (result["any40"]["fixed_only"], result["any40"]["daily_only"]) == (1, 1)
    assert result["any40"]["p"] == pytest.approx(1.0)
    assert result["any45"]["p"] == 1.0
    assert result["hits"]["fixed_mean"] == 15 and result["hits"]["daily_mean"] == 16
    assert S.compare([]) == {"n": 0}


def test_confirmatory_primary_needs_100_pushed_pairs_inside_the_window():
    records = random_records(CONFIRMATORY_N + 5)
    assert S.confirmatory(records[:149], FROZEN, []) is None
    result = S.confirmatory(records, FROZEN, [])
    assert result["primary"] is None and len(result["secondary"]) == 10
    assert result["issues"][0] == 2026259 and len(result["issues"]) == CONFIRMATORY_N
    assert all(t["p_holm"] >= t["p"] for t in result["secondary"])
    # 95 pairs inside the window plus 5 after it: still fewer than 100 counted.
    entries = [
        high_hit_entry(r["issue"], r["date"], r["numbers"]) for r in records[55:]
    ]
    pairs = head_to_head(records, {"entries": entries}, checked(entries))
    result = S.confirmatory(records, FROZEN, pairs)
    assert result["n_pairs"] == 95 and result["primary"] is None
    entries = [high_hit_entry(r["issue"], r["date"], r["numbers"]) for r in records]
    pairs = head_to_head(records, {"entries": entries}, checked(entries))
    result = S.confirmatory(records, FROZEN, pairs)
    assert result["n_pairs"] == CONFIRMATORY_N and len(result["primary"]) == 3
    assert all(0 <= t["p"] <= t["p_holm"] <= 1 for t in result["primary"])
    assert not any(t["untestable"] for t in result["primary"])
