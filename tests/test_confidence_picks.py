"""E133: confidence_picks (每日最高置信选1..10) 测试."""

from __future__ import annotations

import sys
from collections import Counter
from math import comb
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "Tools"))

import confidence_picks as cp  # noqa: E402


def _hotcold(hot: set[int] | None = None) -> Counter:
    """近30期计数: ``hot`` 中的号 25 次 (热带), 其余 0 次 (未出)."""
    return Counter({n: 25 for n in (hot or set())})


class TestRankedCandidates:
    def test_weight_dominates_ranking(self) -> None:
        # 两个不同池: 高分池的独有号应排在低分池独有号之前
        pools = {"A": {1, 2, 3}, "B": {3, 4, 5}}
        rates = {"A": 0.6, "B": 0.3}
        rows = cp.ranked_candidates(rates, pools, Counter(), {})
        by_n = {r["number"]: r for r in rows}
        assert by_n[3]["weight"] == 0.9  # 两池都有
        assert by_n[1]["weight"] == 0.6
        assert by_n[4]["weight"] == 0.3
        assert rows[0]["number"] == 3

    def test_bonus_only_breaks_near_ties(self) -> None:
        # 同权重时热号加分应排前; 但加分 (≤0.25) 不应翻越更大权重差
        pools = {"A": {1, 2}, "B": {3, 4}}
        rates = {"A": 0.5, "B": 0.5}
        rows = cp.ranked_candidates(rates, pools, _hotcold(hot={2}), {})
        assert rows[0]["number"] == 2  # 热号 2 在同权重内领先
        # 权重差 0.5 > 最大加分 0.25 → 不可翻越
        pools2 = {"A": {1}, "B": {2}}
        rates2 = {"A": 1.0, "B": 0.5}
        rows2 = cp.ranked_candidates(rates2, pools2, _hotcold(hot={2}), {2: 100})
        assert rows2[0]["number"] == 1

    def test_overdue_bonus_requires_threshold(self) -> None:
        pools = {"A": {1}, "B": {2}}
        rates = {"A": 0.5, "B": 0.5}
        gaps = {1: cp.OVERDUE_GAP - 1, 2: cp.OVERDUE_GAP}
        rows = cp.ranked_candidates(rates, pools, Counter(), gaps)
        assert rows[0]["number"] == 2  # 只有 2 达到遗漏加分线

    def test_deterministic_tie_by_number(self) -> None:
        pools = {"A": {7, 3, 5}}
        rows = cp.ranked_candidates({}, pools, Counter(), {})
        assert [r["number"] for r in rows] == [3, 5, 7]


class TestPicks:
    def test_nested_prefixes(self) -> None:
        rows = [{"number": n} for n in range(1, 21)]
        picks = cp.picks_from_ranking(rows)
        assert len(picks) == cp.K_MAX
        for k in range(1, cp.K_MAX + 1):
            assert picks[k] == list(range(1, k + 1))
            if k > 1:
                assert picks[k][: k - 1] == picks[k - 1]


class TestBacktest:
    def _panel(self) -> tuple[dict, list[str], dict]:
        """3 个可评分日; 每日两个池, A 池前 10 号, B 池 21..40."""
        dates = ["2026-01-01", "2026-01-02", "2026-01-03"]
        pool_a = set(range(1, 21))
        pool_b = set(range(21, 41))
        per_day = {d: {"A": (pool_a, 10, 20), "B": (pool_b, 4, 20)} for d in dates}
        # 开奖: 1..20 恒开 → A 池号全命中
        draws = {d: frozenset(range(1, 21)) for d in dates}
        # 回放需要 hot_cold/overdue 的开奖史键早于任意日
        draws["2025-12-31"] = frozenset(range(1, 21))
        return per_day, dates, draws

    def test_full_hits_counted(self) -> None:
        per_day, dates, draws = self._panel()
        bt = cp.backtest(per_day, dates, draws)
        # 排序主分: A 池 (率 0.5) 号权重高 → top-10 全在 1..20 → 全中
        for k in range(1, cp.K_MAX + 1):
            st = bt["per_k"][k]
            assert st["n_days"] == 2  # dates[1:] 且有前一日
            assert st["full_hits"] == 2
            assert st["full_freq"] == 1.0
            assert st["mean_hits"] == float(k)
            assert st["last_full_date"] == "2026-01-03"

    def test_hits_monotone_in_k(self) -> None:
        per_day, dates, draws = self._panel()
        bt = cp.backtest(per_day, dates, draws)
        for row in bt["days"]:
            hits = row["hits"]
            assert all(b >= a for a, b in zip(hits, hits[1:]))
            assert all(0 <= h <= k for k, h in enumerate(hits, 1))

    def test_recent_window_size(self) -> None:
        per_day, dates, draws = self._panel()
        bt = cp.backtest(per_day, dates, draws, recent_n=1)
        assert len(bt["per_k"][1]["recent"]) == 1

    def test_theory_p_matches_combinatorics(self) -> None:
        per_day, dates, draws = self._panel()
        bt = cp.backtest(per_day, dates, draws)
        for k in range(1, cp.K_MAX + 1):
            assert abs(bt["per_k"][k]["theory_p"] - comb(20, k) / comb(80, k)) < 1e-15


class TestRender:
    def _block(self) -> dict:
        rows = [
            {
                "number": n,
                "weight": 1.0,
                "score": 1.0,
                "temp": "温",
                "recent_count": 5,
                "gap": 1,
            }
            for n in range(1, 11)
        ]
        per_k = {
            str(k): {
                "n_days": 4,
                "full_hits": 1 if k == 1 else 0,
                "full_freq": 0.25 if k == 1 else 0.0,
                "theory_p": cp.p_single_all_k(k),
                "expected_full": 1.0,
                "mean_hits": 0.25 * k,
                "expected_hits": 0.25 * k,
                "last_full_date": "2026-01-02" if k == 1 else None,
                "recent": [
                    {"date": "2026-01-02", "hits": 1 if k == 1 else 0, "full": k == 1}
                ],
            }
            for k in range(1, cp.K_MAX + 1)
        }
        return {
            "date": "2026-01-03",
            "prev_date": "2026-01-02",
            "n_pools": 30,
            "ranked_top": rows,
            "picks": {str(k): list(range(1, k + 1)) for k in range(1, cp.K_MAX + 1)},
            "backtest_per_k": per_k,
        }

    def test_render_contains_honesty_and_all_k(self) -> None:
        md = cp.render_md(self._block())
        assert "诚实声明" in md
        assert "25%" in md
        for k in range(1, cp.K_MAX + 1):
            assert f"选{k}" in md

    def test_render_marks_full_hit(self) -> None:
        md = cp.render_md(self._block())
        assert "✅" in md
        assert "2026-01-02" in md
