"""E118: pick_k_planner (选5..10 全中方案与高密度方案) 测试."""

from __future__ import annotations

import json
import sys
from collections import Counter
from math import comb
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "Tools"))

import pick_k_planner as pk  # noqa: E402


class TestHonestMath:
    def test_p_single_all_k_values(self) -> None:
        assert abs(pk.p_single_all_k(10) - 1.1222e-07) < 1e-10
        assert abs(pk.p_single_all_k(5) - comb(20, 5) / comb(80, 5)) < 1e-15

    def test_hypergeom_pmf_sums_to_one(self) -> None:
        for m in (5, 12, 20):
            total = sum(pk.hypergeom_pmf(x, m) for x in range(0, min(m, 20) + 1))
            assert abs(total - 1.0) < 1e-12

    def test_pool_probability_monotone_in_m(self) -> None:
        for k in pk.K_RANGE:
            probs = [pk.p_pool_at_least(k, m) for m in range(k, 21)]
            assert all(b > a for a, b in zip(probs, probs[1:]))

    def test_pool_equals_single_when_m_is_k(self) -> None:
        for k in pk.K_RANGE:
            assert abs(pk.p_pool_at_least(k, k) - pk.p_single_all_k(k)) < 1e-15

    def test_full_pool_certain(self) -> None:
        # m=80 全包必然全中 (任意 k ≤ 20)
        assert abs(pk.p_pool_at_least(5, 80) - 1.0) < 1e-9


class TestBacktestZ:
    """Every backtest row carries its z against the exact hypergeometric null."""

    def test_formula_on_the_audited_row(self) -> None:
        # pick-8 over 293 days: mean 2.181 against 2.0 "理论" was shown bare
        var = 8 * 0.25 * 0.75 * (80 - 8) / 79
        z = pk.null_mean_hits_z(8, 2.1809, 293)
        assert z == pytest.approx((2.1809 - 2.0) / (var / 293) ** 0.5)
        assert 2.6 < z < 2.7
        assert pk.null_mean_hits_z(10, 2.5, 293) == 0.0
        assert pk.null_mean_hits_z(5, 1.25, 0) == 0.0

    def test_variance_is_the_exact_hypergeometric_one(self) -> None:
        for k in pk.K_RANGE:
            mean = sum(x * pk.hypergeom_pmf(x, k) for x in range(k + 1))
            var = sum((x - mean) ** 2 * pk.hypergeom_pmf(x, k) for x in range(k + 1))
            assert mean == pytest.approx(0.25 * k)
            # one sd above the mean on a single draw is z = 1
            assert pk.null_mean_hits_z(k, mean + var**0.5, 1) == pytest.approx(1.0)

    def test_backtest_rows_and_report_state_one_nested_test(
        self, tmp_path: Path
    ) -> None:
        days = ["2026-01-01", "2026-01-02", "2026-01-03"]
        draws = {day: frozenset(range(1, 21)) for day in days}
        for day in days:
            (tmp_path / day).mkdir()
            (tmp_path / day / "ALL_METHODS_PREDICTIONS.json").write_text(
                json.dumps(
                    {"predictions": [{"method": "a", "numbers": list(range(1, 21))}]}
                )
            )
        bt = pk.backtest(draws, tmp_path, since=None)
        for k in pk.K_RANGE:
            # day 1 picks 1..k (all hit); later days drop yesterday's 1..20 (0 hits)
            assert bt[k]["hist"][str(k)] == 1 and bt[k]["hist"]["0"] == 2
            assert bt[k]["z_vs_null"] == pytest.approx(
                pk.null_mean_hits_z(k, k / 3, 3), abs=0.005
            )
        block = {
            "date": "2026-01-04",
            "plans": {
                k: {
                    "single": list(range(1, k + 1)),
                    "p_single_full": pk.p_single_all_k(k),
                    "prize_full": pk.PRIZE[k],
                    "pools": [],
                    "backtest": bt[k],
                }
                for k in pk.K_RANGE
            },
        }
        md = pk.render_md(block)
        assert "无泄漏" not in md
        assert md.count("快照回放") == len(pk.K_RANGE)
        assert "同一次检验" in md and "嵌套" in md
        for k in pk.K_RANGE:
            assert f"(z={bt[k]['z_vs_null']:+.2f})" in md
        # blocks written before the z column existed still render
        legacy = {key: value for key, value in bt[5].items() if key != "z_vs_null"}
        assert pk._backtest_z(5, legacy) == pytest.approx(bt[5]["z_vs_null"], abs=0.01)


class TestForwardOnlyReplay:
    """The rule was chosen on the history up to 2026-07-07; only later draws count."""

    def _snapshots(self, tmp_path: Path, days: list[str]) -> dict[str, frozenset[int]]:
        for day in days:
            (tmp_path / day).mkdir()
            (tmp_path / day / "ALL_METHODS_PREDICTIONS.json").write_text(
                json.dumps(
                    {"predictions": [{"method": "a", "numbers": list(range(1, 21))}]}
                )
            )
        return {day: frozenset(range(41, 61)) for day in days}

    def test_default_replay_skips_the_days_the_rule_was_chosen_on(
        self, tmp_path: Path
    ) -> None:
        assert pk.RULE_CHOSEN == "2026-07-07"
        days = ["2026-07-06", "2026-07-07", "2026-07-08", "2026-07-09"]
        draws = self._snapshots(tmp_path, days)
        forward = pk.backtest(draws, tmp_path)
        everything = pk.backtest(draws, tmp_path, since=None)
        for k in pk.K_RANGE:
            assert forward[k]["n_days"] == 2 and everything[k]["n_days"] == 4
            assert forward[k]["since"] == "2026-07-07"

    def test_report_says_which_days_are_counted(self, tmp_path: Path) -> None:
        days = ["2026-07-08", "2026-07-09"]
        bt = pk.backtest(self._snapshots(tmp_path, days), tmp_path)
        block = {
            "date": "2026-07-10",
            "plans": {
                k: {
                    "single": list(range(1, k + 1)),
                    "p_single_full": pk.p_single_all_k(k),
                    "prize_full": pk.PRIZE[k],
                    "pools": [],
                    "backtest": bt[k],
                }
                for k in pk.K_RANGE
            },
        }
        md = pk.render_md(block)
        assert md.count("规则选定于 2026-07-07 之后") == len(pk.K_RANGE)
        assert "历史回测" not in md


class TestTopK:
    def test_top_k_excludes_yesterday(self) -> None:
        votes = Counter({n: 100 - n for n in range(1, 81)})
        exclude = frozenset(range(1, 11))
        pick = pk.top_k(votes, 10, exclude)
        assert len(pick) == 10
        assert not set(pick) & exclude
        assert pick == list(range(11, 21))

    def test_top_k_deterministic_ties(self) -> None:
        votes = Counter({n: 1 for n in range(1, 81)})
        assert pk.top_k(votes, 5, frozenset()) == [1, 2, 3, 4, 5]


@pytest.mark.skipif(
    not (pk.FORECAST_DIR / "2026-07-07" / "ALL_METHODS_PREDICTIONS.json").exists(),
    reason="需要 2026-07-07 预测数据",
)
class TestGenerate:
    def test_generate_outputs(self, tmp_path: Path) -> None:
        block = pk.build("2026-07-07")
        assert block is not None
        plans = block["plans"]
        assert sorted(int(k) for k in plans) == [5, 6, 7, 8, 9, 10]
        for k, plan in plans.items():
            k = int(k)
            assert len(plan["single"]) == k
            assert len(set(plan["single"])) == k
            assert plan["backtest"]["n_days"] > 100
            # 回测平均命中不应显著超过理论 (i.i.d. 下无 edge)
            assert plan["backtest"]["mean_hits"] < 0.25 * k + 0.5
        md = pk.render_md(block)
        assert "诚实声明" in md
        assert "EV 不变" in md

    def test_written_json_is_valid(self) -> None:
        f = pk.FORECAST_DIR / "2026-07-07" / "pick_k_planner.json"
        if f.exists():
            data = json.load(open(f))
            assert data["date"] == "2026-07-07"
