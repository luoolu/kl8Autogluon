"""E132: guaranteed_pick_planner (长周期全中组时间-预算-概率与全包覆盖) 测试."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "Tools"))

import guaranteed_pick_planner as gp  # noqa: E402
import pick_k_planner as pk  # noqa: E402


class TestGroupFullHitProb:
    def test_g1_equals_p_single_all_k(self) -> None:
        for k in gp.K_TARGETS:
            assert gp.group_full_hit_prob(k, 1) == pytest.approx(pk.p_single_all_k(k))

    def test_monotone_increasing_in_g(self) -> None:
        for k in gp.K_TARGETS:
            probs = [gp.group_full_hit_prob(k, g) for g in range(1, gp.MAX_GROUPS + 1)]
            assert all(b > a for a, b in zip(probs, probs[1:]))

    def test_in_unit_interval(self) -> None:
        for k in gp.K_TARGETS:
            for g in range(1, gp.MAX_GROUPS + 1):
                p = gp.group_full_hit_prob(k, g)
                assert 0.0 <= p <= 1.0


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

    def test_groups_have_correct_size(self, tmp_path: Path) -> None:
        import json

        d = tmp_path / "2026-01-01"
        d.mkdir(parents=True)
        (d / "confidence_core.json").write_text(
            json.dumps({"core": list(range(1, 21))}), encoding="utf-8"
        )
        fg = gp.fixed_groups("2026-01-01", forecast_dir=tmp_path)
        for k in gp.K_TARGETS:
            assert len(fg[k]) == gp.MAX_GROUPS
            for grp in fg[k]:
                assert len(grp) == k
                assert grp == sorted(grp)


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
