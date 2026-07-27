"""E137 — tests for the method-bank diversity audit.

User 2026-07-27: "方法之间注意融合、优缺点互补等".

The premise this module defends: recommending N method pools does NOT give you N
independent shots at a high-density day. E137 measured mean pairwise Jaccard
0.478 *within* the LSTM family — eight LSTM configs are worth roughly 1.5
independent pools, while eight architecturally diverse configs are worth ~3.6.
Reporting "8 methods" without that correction overstates portfolio breadth by
more than 2x.

Nothing here claims predictive edge. Expected hits stay pinned at 0.25 * size
(E105); the audit only measures how much *coverage* a set of pools actually buys.
"""

from __future__ import annotations

import os
import sys
from math import ceil, comb

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "Tools"))

import method_diversity_audit as mda  # noqa: E402


# --------------------------------------------------------------------------- #
# Jaccard primitive
# --------------------------------------------------------------------------- #
def test_jaccard_identical_is_one():
    a = {1, 2, 3}
    assert mda.jaccard(a, set(a)) == 1.0


def test_jaccard_disjoint_is_zero():
    assert mda.jaccard({1, 2, 3}, {4, 5, 6}) == 0.0


def test_jaccard_half_overlap():
    # |∩| = 2, |∪| = 6 -> 1/3
    assert abs(mda.jaccard({1, 2, 3, 4}, {3, 4, 5, 6}) - 2 / 6) < 1e-12


def test_jaccard_empty_sets_is_zero_not_nan():
    assert mda.jaccard(set(), set()) == 0.0


# --------------------------------------------------------------------------- #
# Mean pairwise Jaccard
# --------------------------------------------------------------------------- #
def test_mean_pairwise_jaccard_all_disjoint():
    pools = [{1, 2}, {3, 4}, {5, 6}]
    assert mda.mean_pairwise_jaccard(pools) == 0.0


def test_mean_pairwise_jaccard_all_identical():
    pools = [{1, 2, 3}] * 4
    assert mda.mean_pairwise_jaccard(pools) == 1.0


def test_mean_pairwise_jaccard_single_pool_is_zero():
    assert mda.mean_pairwise_jaccard([{1, 2, 3}]) == 0.0


# --------------------------------------------------------------------------- #
# Effective pool count (the headline correction)
# --------------------------------------------------------------------------- #
def test_k_eff_equals_k_when_disjoint():
    pools = [{1, 2}, {3, 4}, {5, 6}, {7, 8}]
    assert abs(mda.effective_pool_count(pools) - 4.0) < 1e-12


def test_k_eff_collapses_to_one_when_identical():
    pools = [{1, 2, 3}] * 5
    assert abs(mda.effective_pool_count(pools) - 1.0) < 1e-12


def test_k_eff_between_one_and_k_for_partial_overlap():
    pools = [{1, 2, 3, 4}, {3, 4, 5, 6}, {5, 6, 7, 8}]
    k_eff = mda.effective_pool_count(pools)
    assert 1.0 < k_eff < 3.0


def test_k_eff_monotone_in_redundancy():
    """More overlap must never yield a larger effective count."""
    disjoint = [{1, 2}, {3, 4}, {5, 6}]
    overlapping = [{1, 2}, {2, 3}, {3, 4}]
    assert mda.effective_pool_count(disjoint) > mda.effective_pool_count(overlapping)


def test_k_eff_single_pool():
    assert mda.effective_pool_count([{1, 2, 3}]) == 1.0


def test_k_eff_empty():
    assert mda.effective_pool_count([]) == 0.0


# --------------------------------------------------------------------------- #
# Union coverage — the size law must hold exactly
# --------------------------------------------------------------------------- #
def test_union_coverage_counts_distinct_numbers():
    cov = mda.union_coverage([{1, 2, 3}, {3, 4}, {4, 5}])
    assert cov["union_size"] == 5
    assert cov["numbers_bought"] == 5


def test_union_coverage_expected_hits_follows_size_law():
    """E105: expected hits of ANY leak-free pool == 0.25 * size, no exceptions."""
    cov = mda.union_coverage([set(range(1, 21)), set(range(21, 41))])
    assert cov["union_size"] == 40
    assert abs(cov["expected_hits"] - 10.0) < 1e-12


def test_union_coverage_redundancy_efficiency():
    # Two identical size-20 pools cover 20 numbers out of a nominal 40.
    cov = mda.union_coverage([set(range(1, 21)), set(range(1, 21))])
    assert abs(cov["coverage_efficiency"] - 0.5) < 1e-12


def test_union_coverage_empty():
    cov = mda.union_coverage([])
    assert cov["union_size"] == 0
    assert cov["expected_hits"] == 0.0


# --------------------------------------------------------------------------- #
# Portfolio tail probability
# --------------------------------------------------------------------------- #
def brute_p_rate_ge(n: int, rate: float) -> float:
    """Exact P(hit-rate ≥ rate) for one fixed size-n pool (hypergeometric)."""
    need = ceil(rate * n)
    denom = comb(80, n)
    return (
        sum(comb(20, h) * comb(60, n - h) for h in range(need, min(n, 20) + 1)) / denom
    )


def test_p_single_pool_matches_bruteforce():
    for size in (8, 10, 12, 20):
        for rate in (0.5, 0.6):
            assert abs(mda.p_rate_ge(size, rate) - brute_p_rate_ge(size, rate)) < 1e-12


def test_portfolio_tail_uses_effective_not_nominal_count():
    """Five identical pools must be scored as ONE shot, not five."""
    identical = [set(range(1, 13))] * 5
    res = mda.portfolio_tail(identical, rate=0.5)
    assert abs(res["k_eff"] - 1.0) < 1e-9
    assert abs(res["p_any"] - res["p_single_pool"]) < 1e-9


def test_portfolio_tail_disjoint_matches_independent_formula():
    pools = [set(range(1 + 12 * i, 13 + 12 * i)) for i in range(5)]
    res = mda.portfolio_tail(pools, rate=0.5)
    p1 = brute_p_rate_ge(12, 0.5)
    assert abs(res["p_any"] - (1 - (1 - p1) ** 5)) < 1e-9


def test_portfolio_tail_naive_count_overstates():
    """The audit's whole point: nominal K overstates the real tail."""
    redundant = [set(range(1, 13)), set(range(1, 13)), set(range(5, 17))]
    res = mda.portfolio_tail(redundant, rate=0.5)
    assert res["p_any_naive"] > res["p_any"]


def test_portfolio_tail_empty():
    res = mda.portfolio_tail([], rate=0.5)
    assert res["p_any"] == 0.0


# --------------------------------------------------------------------------- #
# Greedy diversity selection
# --------------------------------------------------------------------------- #
def test_greedy_select_prefers_disjoint_over_duplicate():
    pools = {
        "a": {1, 2, 3, 4},
        "a_copy": {1, 2, 3, 4},
        "far": {5, 6, 7, 8},
    }
    chosen = mda.greedy_diverse_select(pools, n_select=2)
    assert set(chosen) == {"a", "far"}


def test_greedy_select_is_deterministic():
    pools = {f"m{i}": {i, i + 1, i + 2} for i in range(10)}
    assert mda.greedy_diverse_select(pools, 4) == mda.greedy_diverse_select(pools, 4)


def test_greedy_select_returns_all_when_fewer_than_requested():
    pools = {"a": {1}, "b": {2}}
    assert sorted(mda.greedy_diverse_select(pools, 5)) == ["a", "b"]


def test_greedy_select_beats_naive_on_effective_count():
    """Diversity-first selection must give >= effective pools than taking the
    first N alphabetically when the bank contains near-duplicates."""
    pools = {f"dup{i}": {1, 2, 3, 4, 5} for i in range(5)}
    pools.update({f"uniq{i}": {10 * i + 1, 10 * i + 2, 10 * i + 3} for i in range(5)})
    greedy = mda.greedy_diverse_select(pools, 4)
    naive = sorted(pools)[:4]
    k_greedy = mda.effective_pool_count([pools[t] for t in greedy])
    k_naive = mda.effective_pool_count([pools[t] for t in naive])
    assert k_greedy > k_naive


# --------------------------------------------------------------------------- #
# Report assembly / rendering
# --------------------------------------------------------------------------- #
def _bank():
    return {
        "LSTM_a": {"pool": set(range(1, 21)), "group": "lstm"},
        "LSTM_b": {"pool": set(range(2, 22)), "group": "lstm"},
        "xLSTM_a": {"pool": set(range(30, 50)), "group": "xlstm"},
        "SSM_a": {"pool": set(range(55, 75)), "group": "sota2026"},
    }


def test_build_audit_has_expected_sections():
    rep = mda.build_diversity_audit(_bank())
    for key in ("n_methods", "k_eff", "mean_jaccard", "groups", "union", "tails"):
        assert key in rep


def test_build_audit_flags_redundant_pairs():
    rep = mda.build_diversity_audit(_bank())
    pairs = {tuple(sorted((p["a"], p["b"]))) for p in rep["redundant_pairs"]}
    assert ("LSTM_a", "LSTM_b") in pairs


def test_build_audit_group_stats_cover_all_groups():
    rep = mda.build_diversity_audit(_bank())
    assert set(rep["groups"]) == {"lstm", "xlstm", "sota2026"}


def test_build_audit_empty_bank_is_safe():
    rep = mda.build_diversity_audit({})
    assert rep["n_methods"] == 0
    assert rep["k_eff"] == 0.0


def test_render_markdown_is_deterministic_and_mentions_k_eff():
    rep = mda.build_diversity_audit(_bank())
    md1 = mda.render_diversity_audit_md(rep, target_date="2026-07-27")
    md2 = mda.render_diversity_audit_md(rep, target_date="2026-07-27")
    assert md1 == md2
    assert "有效独立池" in md1
    assert "2026-07-27" in md1


def test_render_markdown_never_claims_edge():
    """Guard against a future edit reintroducing an EV claim (E105 / rate floor)."""
    rep = mda.build_diversity_audit(_bank())
    md = mda.render_diversity_audit_md(rep, target_date="2026-07-27")
    lowered = md.lower()
    for banned in ("edge", "beat the odds", "guaranteed", "稳赚", "必中"):
        assert banned not in lowered


def test_render_markdown_empty_bank():
    md = mda.render_diversity_audit_md(mda.build_diversity_audit({}), "2026-07-27")
    assert isinstance(md, str) and md.strip()


def test_load_bank_from_predictions_real_format(tmp_path):
    """ALL_METHODS_PREDICTIONS.json ships {"predictions": [...]} with a
    per-method ``category`` — that category must become the audit group."""
    import json

    p = tmp_path / "ALL_METHODS_PREDICTIONS.json"
    p.write_text(
        json.dumps(
            {
                "date": "2026-07-27",
                "total_methods": 2,
                "predictions": [
                    {
                        "method": "AG_WeightedEnsemble_qmean",
                        "category": "AutoGluon",
                        "size": 3,
                        "numbers": [3, 7, 11],
                    },
                    {
                        "method": "LSTM_h256_w50",
                        "category": "LSTM",
                        "size": 3,
                        "numbers": [3, 7, 12],
                    },
                ],
            }
        )
    )
    bank = mda.load_bank_from_predictions(p)
    assert set(bank) == {"AG_WeightedEnsemble_qmean", "LSTM_h256_w50"}
    assert bank["AG_WeightedEnsemble_qmean"]["group"] == "AutoGluon"
    assert bank["LSTM_h256_w50"]["pool"] == {3, 7, 12}


def test_load_bank_respects_max_methods(tmp_path):
    import json

    p = tmp_path / "preds.json"
    p.write_text(
        json.dumps(
            {
                "predictions": [
                    {"method": f"m{i}", "category": "c", "numbers": [i + 1, i + 2]}
                    for i in range(10)
                ]
            }
        )
    )
    assert len(mda.load_bank_from_predictions(p, max_methods=4)) == 4
    assert len(mda.load_bank_from_predictions(p, max_methods=0)) == 10


def test_load_bank_missing_file_is_empty(tmp_path):
    assert mda.load_bank_from_predictions(tmp_path / "nope.json") == {}


def test_load_bank_filters_out_of_range_numbers(tmp_path):
    import json

    p = tmp_path / "preds.json"
    p.write_text(
        json.dumps(
            {
                "predictions": [
                    {"method": "m", "category": "c", "numbers": [0, 5, 81, 80]}
                ]
            }
        )
    )
    assert mda.load_bank_from_predictions(p)["m"]["pool"] == {5, 80}


# --------------------------------------------------------------------------- #
# Diversity-optimal subset (the actionable recommendation)
# --------------------------------------------------------------------------- #
def _redundant_bank():
    """A bank shaped like the real one: one big near-duplicate family plus a
    few genuinely distinct methods."""
    bank = {
        f"LSTM_h{h}_w10": {"pool": set(range(1, 19)) | {h, h + 1}, "group": "LSTM"}
        for h in (20, 22, 24, 26, 28)
    }
    bank["xLSTM_a"] = {"pool": set(range(30, 50)), "group": "xLSTM"}
    bank["AG_b"] = {"pool": set(range(50, 70)), "group": "AutoGluon"}
    bank["SSM_c"] = {"pool": set(range(61, 81)), "group": "sota2026"}
    return bank


def test_audit_includes_optimal_subset():
    rep = mda.build_diversity_audit(_redundant_bank(), n_select=3)
    assert "optimal_subset" in rep
    sub = rep["optimal_subset"]
    for key in ("tags", "k_eff", "union_size", "tails", "naive_k_eff"):
        assert key in sub


def test_optimal_subset_has_requested_size():
    rep = mda.build_diversity_audit(_redundant_bank(), n_select=3)
    assert len(rep["optimal_subset"]["tags"]) == 3


def test_optimal_subset_beats_naive_same_size_subset():
    """Greedy diversity selection must buy more effective pools than taking the
    same number of methods from the single most crowded family."""
    rep = mda.build_diversity_audit(_redundant_bank(), n_select=3)
    sub = rep["optimal_subset"]
    assert sub["k_eff"] > sub["naive_k_eff"]


def test_optimal_subset_avoids_duplicate_family_pileup():
    rep = mda.build_diversity_audit(_redundant_bank(), n_select=3)
    groups = {
        mda_group
        for mda_group in (
            _redundant_bank()[t]["group"] for t in rep["optimal_subset"]["tags"]
        )
    }
    # Three picks from a bank with 4 distinct groups should not all be LSTM.
    assert groups != {"LSTM"}


def test_optimal_subset_absent_for_empty_bank():
    rep = mda.build_diversity_audit({})
    assert rep["optimal_subset"]["tags"] == []


def test_optimal_subset_rendered_in_markdown():
    rep = mda.build_diversity_audit(_redundant_bank(), n_select=3)
    md = mda.render_diversity_audit_md(rep, target_date="2026-07-27")
    assert "互补优选" in md
    for tag in rep["optimal_subset"]["tags"]:
        assert tag in md


def test_n_select_larger_than_bank_is_safe():
    rep = mda.build_diversity_audit({"a": {"pool": {1, 2}, "group": "g"}}, n_select=9)
    assert len(rep["optimal_subset"]["tags"]) == 1


# --------------------------------------------------------------------------- #
# Reconciliation: dropped entries must be reported, never silently swallowed
# --------------------------------------------------------------------------- #
def test_load_bank_reports_skipped_empty_pools(tmp_path):
    """A real ALL_METHODS_PREDICTIONS.json contains entries with an empty
    ``numbers`` list (e.g. E97_ranked_seeds size=0). Dropping them is correct —
    an empty pool buys no coverage — but the count must surface so the
    report's method total reconciles with the source file."""
    import json

    p = tmp_path / "preds.json"
    p.write_text(
        json.dumps(
            {
                "predictions": [
                    {"method": "good", "category": "c", "numbers": [1, 2, 3]},
                    {"method": "empty", "category": "c", "numbers": []},
                    {"method": "all_bad", "category": "c", "numbers": [0, 99]},
                ]
            }
        )
    )
    bank, stats = mda.load_bank_with_stats(p)
    assert set(bank) == {"good"}
    assert stats["n_entries"] == 3
    assert stats["n_skipped_empty"] == 2


def test_audit_carries_skipped_count_into_report():
    bank = {"a": {"pool": {1, 2}, "group": "g"}}
    rep = mda.build_diversity_audit(bank, skipped_empty=7)
    assert rep["n_skipped_empty"] == 7


def test_skipped_count_rendered_when_nonzero():
    bank = {"a": {"pool": {1, 2}, "group": "g"}, "b": {"pool": {3, 4}, "group": "g"}}
    md = mda.render_diversity_audit_md(
        mda.build_diversity_audit(bank, skipped_empty=3), "2026-07-27"
    )
    assert "3" in md and "空池" in md


def test_skipped_count_absent_from_render_when_zero():
    bank = {"a": {"pool": {1, 2}, "group": "g"}, "b": {"pool": {3, 4}, "group": "g"}}
    md = mda.render_diversity_audit_md(
        mda.build_diversity_audit(bank, skipped_empty=0), "2026-07-27"
    )
    assert "空池" not in md
