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
