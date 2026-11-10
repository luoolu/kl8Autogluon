"""E132: guaranteed_pick_planner (长周期全中组时间-预算-概率与全包覆盖) 测试."""

from __future__ import annotations

import json
import sys
from itertools import combinations
from math import comb
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "Tools"))

import guaranteed_pick_planner as gp  # noqa: E402
import pick_k_planner as pk  # noqa: E402
from ticket_overlap import any_hit_probability  # noqa: E402


def _rel(expected: float, tol: float = 1e-12):
    """Relative-only comparison: pytest.approx keeps abs=1e-12 by default, which
    would accept a 2e-6 relative error on probabilities around 5e-7."""
    return pytest.approx(expected, rel=tol, abs=0.0)


def _all_drawn(u: int) -> float:
    """P(u given numbers are all among the 20 drawn) = C(80-u, 20-u)/C(80, 20)."""
    return comb(80 - u, 20 - u) / comb(80, 20) if u <= 20 else 0.0


def _disjoint(k: int, g: int) -> list[list[int]]:
    return [list(range(i * k + 1, (i + 1) * k + 1)) for i in range(g)]


def _sliding(k: int, g: int) -> list[list[int]]:
    return [list(range(i + 1, i + k + 1)) for i in range(g)]


class TestGroupFullHitProb:
    def test_g1_equals_p_single_all_k(self) -> None:
        for k in gp.K_TARGETS:
            assert gp.group_full_hit_prob(k, 1) == _rel(pk.p_single_all_k(k))

    def test_monotone_increasing_in_g(self) -> None:
        for k in gp.K_TARGETS:
            probs = [gp.group_full_hit_prob(k, g) for g in range(1, gp.MAX_GROUPS + 1)]
            assert all(b > a for a, b in zip(probs, probs[1:]))

    def test_in_unit_interval(self) -> None:
        for k in gp.K_TARGETS:
            for g in range(1, gp.MAX_GROUPS + 1):
                p = gp.group_full_hit_prob(k, g)
                assert 0.0 <= p <= 1.0


class TestGroupsFullHitProb:
    """Exact P(at least one group fully hit), from the actual groups."""

    def test_disjoint_groups_equal_the_k_g_value(self) -> None:
        for k in gp.K_TARGETS:
            for g in range(1, gp.MAX_GROUPS + 1):
                exact = gp.groups_full_hit_prob(_disjoint(k, g))
                assert exact == _rel(gp.group_full_hit_prob(k, g), 1e-12)

    def test_disjoint_value_brackets_the_independence_formula(self) -> None:
        # 1-(1-p)^g is only an approximation even for disjoint groups (they are
        # negatively correlated): it is a lower bound, off by 2e-7 (pick-10)
        # to 9e-6 (pick-8) at g=5; the union bound g*p is the upper bound.
        for k in gp.K_TARGETS:
            p1 = pk.p_single_all_k(k)
            for g in range(1, gp.MAX_GROUPS + 1):
                exact = gp.group_full_hit_prob(k, g)
                independent = 1.0 - (1.0 - p1) ** g
                assert exact == _rel(independent, 1e-5)
                assert independent * (1 - 1e-8) <= exact <= g * p1 * (1 + 1e-12)
        # pick-10: two disjoint groups can only both hit when all 20 drawn
        # numbers are theirs, so the exact value is g*p1 - C(g,2)/C(80,20)
        expected = 5 * _all_drawn(10) - 10 * _all_drawn(20)
        assert gp.group_full_hit_prob(10, 5) == _rel(expected, 1e-12)

    def test_five_sliding_windows_for_pick10_give_4_97e_07(self) -> None:
        # Window i (numbers i+1..i+10) is the first fully-hit window iff it is
        # hit and number i is not drawn, so P = f(10) + 4*(f(10) - f(11)).
        expected = 5 * _all_drawn(10) - 4 * _all_drawn(11)
        got = gp.groups_full_hit_prob(_sliding(10, 5))
        assert got == _rel(expected, 1e-12)
        assert f"{got:.2e}" == "4.97e-07"
        # treating them as five separate chances printed 5.61e-07: 12.9% too high
        assert f"{gp.group_full_hit_prob(10, 5):.2e}" == "5.61e-07"
        assert gp.group_full_hit_prob(10, 5) / got == pytest.approx(1.129, abs=1e-3)

    def test_matches_the_exact_venn_region_dp(self) -> None:
        for k in gp.K_TARGETS:
            for groups in (_sliding(k, 5), _disjoint(k, 3), _sliding(k, 2)):
                assert gp.groups_full_hit_prob(groups) == _rel(
                    any_hit_probability(groups, k), 1e-6
                )

    def test_inclusion_exclusion_over_unions(self) -> None:
        groups = [[1, 2, 3, 4, 5, 6, 7, 8], [5, 6, 7, 8, 9, 10, 11, 12], [1, 2, 13, 14]]
        expected = 0.0
        for r in range(1, len(groups) + 1):
            for subset in combinations(groups, r):
                expected += (-1) ** (r + 1) * _all_drawn(len(set().union(*subset)))
        assert gp.groups_full_hit_prob(groups) == _rel(expected, 1e-12)

    def test_edge_cases(self) -> None:
        assert gp.groups_full_hit_prob([]) == 0.0
        one = list(range(1, 11))
        assert gp.groups_full_hit_prob([one]) == _rel(pk.p_single_all_k(10))
        # a repeated group adds nothing
        assert gp.groups_full_hit_prob([one, one[::-1]]) == _rel(
            pk.p_single_all_k(10), 1e-12
        )
        with pytest.raises(ValueError):
            gp.groups_full_hit_prob([[0, 1, 2]])
        with pytest.raises(ValueError):
            gp.group_full_hit_prob(
                10, 9
            )  # nine disjoint pick-10 groups need 90 numbers


class TestTimeToHitTable:
    def test_cumulative_formula(self) -> None:
        tbl = gp.time_to_hit_table(8, 3)
        p = tbl["p_period"]
        for label, t in gp.HORIZONS:
            expected = 1.0 - (1.0 - p) ** t
            assert tbl["horizons"][label]["cum_prob"] == pytest.approx(expected)

    def test_horizons_monotone(self) -> None:
        tbl = gp.time_to_hit_table(9, 2)
        vals = [tbl["horizons"][label]["cum_prob"] for label, _ in gp.HORIZONS]
        assert all(b >= a for a, b in zip(vals, vals[1:]))

    def test_expected_wait_is_reciprocal(self) -> None:
        tbl = gp.time_to_hit_table(10, 1)
        assert tbl["exp_periods"] == pytest.approx(1.0 / tbl["p_period"])

    def test_expected_return_is_71_percent_of_cost(self) -> None:
        tbl = gp.time_to_hit_table(8, 4)
        assert tbl["exp_return"] == pytest.approx(
            tbl["exp_cost_to_hit"] * gp.RETURN_RATE
        )

    def test_cost_per_period_scales_with_g(self) -> None:
        t1 = gp.time_to_hit_table(8, 1)
        t3 = gp.time_to_hit_table(8, 3)
        assert t3["cost_per_period"] == 3 * t1["cost_per_period"]


class TestCoveringDesign:
    def test_matches_p_pool_at_least(self) -> None:
        for k in gp.K_TARGETS:
            for row in gp.covering_design(k):
                assert row["p_pool_ge_k"] == pytest.approx(
                    pk.p_pool_at_least(k, row["m"])
                )

    def test_tickets_are_binomial(self) -> None:
        from math import comb

        for k in gp.K_TARGETS:
            for row in gp.covering_design(k):
                assert row["tickets"] == comb(row["m"], k)
                assert row["cost"] == row["tickets"] * pk.TICKET_PRICE

    def test_m_never_exceeds_20(self) -> None:
        for k in gp.K_TARGETS:
            assert all(row["m"] <= 20 for row in gp.covering_design(k))

    def test_p_pool_monotone_in_m(self) -> None:
        for k in gp.K_TARGETS:
            probs = [row["p_pool_ge_k"] for row in gp.covering_design(k)]
            assert all(b >= a for a, b in zip(probs, probs[1:]))


class TestFixedGroups:
    def test_missing_snapshot_is_empty(self, tmp_path: Path) -> None:
        fg = gp.fixed_groups("2999-01-01", forecast_dir=tmp_path)
        assert all(fg[k] == [] for k in gp.K_TARGETS)

    @staticmethod
    def _snapshot(tmp_path: Path, numbers: list[int]) -> None:
        d = tmp_path / "2026-01-01"
        d.mkdir(parents=True)
        (d / "confidence_core.json").write_text(
            json.dumps({"core": numbers}), encoding="utf-8"
        )

    def test_groups_have_correct_size(self, tmp_path: Path) -> None:
        self._snapshot(tmp_path, list(range(1, 21)))
        fg = gp.fixed_groups("2026-01-01", forecast_dir=tmp_path)
        for k in gp.K_TARGETS:
            assert len(fg[k]) == 20 // k  # 20 candidates hold two disjoint groups
            for grp in fg[k]:
                assert len(grp) == k
                assert grp == sorted(grp)
            assert not set(fg[k][0]) & set(fg[k][1])

    def test_groups_are_disjoint_slices_when_candidates_suffice(
        self, tmp_path: Path
    ) -> None:
        candidates = [((7 * i) % 80) + 1 for i in range(60)]  # 60 distinct numbers
        assert len(set(candidates)) == 60
        self._snapshot(tmp_path, candidates)
        fg = gp.fixed_groups("2026-01-01", forecast_dir=tmp_path)
        for k in gp.K_TARGETS:
            groups = fg[k]
            assert len(groups) == gp.MAX_GROUPS
            assert groups == [
                sorted(candidates[i * k : (i + 1) * k]) for i in range(gp.MAX_GROUPS)
            ]
            for a, b in combinations(groups, 2):
                assert not set(a) & set(b)
            assert gp.groups_full_hit_prob(groups) == _rel(
                gp.group_full_hit_prob(k, gp.MAX_GROUPS), 1e-12
            )

    def test_only_whole_disjoint_groups_are_built(self, tmp_path: Path) -> None:
        self._snapshot(tmp_path, list(range(1, 38)))  # 37 candidates
        fg = gp.fixed_groups("2026-01-01", forecast_dir=tmp_path)
        assert [len(fg[k]) for k in (10, 9, 8)] == [3, 4, 4]
        for k in gp.K_TARGETS:
            for a, b in combinations(fg[k], 2):
                assert not set(a) & set(b)

    def test_fallback_shares_as_few_numbers_as_possible(self, tmp_path: Path) -> None:
        # 15 candidates: two disjoint groups would need 2k >= 16 numbers, so build
        # two groups sharing 2k - 15 numbers (the minimum for two k-subsets of 15)
        self._snapshot(tmp_path, list(range(1, 16)))
        fg = gp.fixed_groups("2026-01-01", forecast_dir=tmp_path)
        for k in gp.K_TARGETS:
            assert len(fg[k]) == 2
            assert len(set(fg[k][0]) & set(fg[k][1])) == 2 * k - 15
            assert gp.groups_full_hit_prob(fg[k]) < gp.group_full_hit_prob(k, 2)
        # exactly k candidates: a single group
        (tmp_path / "2026-01-01" / "confidence_core.json").write_text(
            json.dumps({"core": list(range(1, 11))}), encoding="utf-8"
        )
        fg = gp.fixed_groups("2026-01-01", forecast_dir=tmp_path)
        assert fg[10] == [list(range(1, 11))]


class TestRendering:
    def test_render_contains_honesty_keywords(self, tmp_path: Path) -> None:
        block = gp.build("2999-01-01", forecast_dir=tmp_path)
        md = gp.render_md(block)
        assert md.strip()
        assert "25%" in md or "0.25" in md or "Bernoulli(0.25)" in md
        assert "57.5%" in md and "71%" not in md  # E139 measured return rate
        for k in gp.K_TARGETS:
            assert f"选{k}" in md

    def test_build_has_all_k(self, tmp_path: Path) -> None:
        block = gp.build("2999-01-01", forecast_dir=tmp_path)
        for k in gp.K_TARGETS:
            assert str(k) in block["plans"]
            assert len(block["plans"][str(k)]["group_plans"]) == gp.MAX_GROUPS

    def test_plan_reports_the_probability_of_the_actual_groups(
        self, tmp_path: Path
    ) -> None:
        d = tmp_path / "2026-01-01"
        d.mkdir(parents=True)
        (d / "confidence_core.json").write_text(
            json.dumps({"core": list(range(1, 61))}), encoding="utf-8"
        )
        block = gp.build("2026-01-01", forecast_dir=tmp_path)
        for k in gp.K_TARGETS:
            plan = block["plans"][str(k)]
            assert plan["fixed_groups_disjoint"] is True
            assert plan["fixed_groups_p_period"] == _rel(
                gp.groups_full_hit_prob(plan["fixed_groups"]), 1e-12
            )
            # the table row for g groups is the same exact number
            assert plan["group_plans"][-1]["p_period"] == _rel(
                plan["fixed_groups_p_period"], 1e-12
            )
        md = gp.render_md(block)
        assert "互不重号" in md
        assert "浪费" in md  # why: overlapping groups waste part of the chance
        assert "5.61e-07" in md and "4.97e-07" in md  # pick-10: disjoint vs sliding

    def test_overlapping_fallback_is_stated_with_its_exact_probability(
        self, tmp_path: Path
    ) -> None:
        d = tmp_path / "2026-01-01"
        d.mkdir(parents=True)
        (d / "confidence_core.json").write_text(
            json.dumps({"core": list(range(1, 16))}), encoding="utf-8"
        )
        block = gp.build("2026-01-01", forecast_dir=tmp_path)
        plan = block["plans"]["10"]
        assert plan["fixed_groups_disjoint"] is False
        assert plan["fixed_groups_p_period"] < gp.group_full_hit_prob(10, 2)
        md = gp.render_md(block)
        assert "共用" in md
        assert f"{plan['fixed_groups_p_period']:.2e}" in md
