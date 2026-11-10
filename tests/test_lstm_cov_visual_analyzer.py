"""E134: lstm_cov_visual_analyzer (lstm_cov 每日变化 × 可视化分析) 测试."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "Tools"))

import lstm_cov_visual_analyzer as va  # noqa: E402


def _pools(*sets: set[int]) -> dict[str, frozenset[int]]:
    return {f"cfg{i}": frozenset(s) for i, s in enumerate(sets)}


class TestConsensus:
    def test_threshold(self) -> None:
        # 3 池, frac=0.85 → 需要 ≥2.55 票, 即 3 票全票
        pools = _pools({1, 2, 3}, {1, 2, 4}, {1, 5, 6})
        assert va.consensus_set(pools, frac=0.85) == {1}
        assert va.consensus_set(pools, frac=0.5) == {1, 2}

    def test_empty(self) -> None:
        assert va.consensus_set({}) == set()

    def test_vote_counts(self) -> None:
        pools = _pools({1, 2}, {2, 3})
        cnt = va.vote_counts(pools)
        assert cnt[2] == 2 and cnt[1] == 1 and cnt[3] == 1


class TestStability:
    def test_jaccard(self) -> None:
        assert va.jaccard({1, 2}, {1, 2}) == 1.0
        assert va.jaccard({1, 2}, {3, 4}) == 0.0
        assert va.jaccard(set(), set()) == 0.0

    def test_config_stability_sorted_ascending(self) -> None:
        today = {"a": frozenset({1, 2}), "b": frozenset({1, 2})}
        prev = {"a": frozenset({1, 2}), "b": frozenset({3, 4})}
        rows = va.config_stability(today, prev)
        assert rows[0]["config"] == "b"  # 换血最大在前
        assert rows[0]["changed"] == [1, 2]
        assert rows[1]["jaccard"] == 1.0


class TestStreaksAndCold:
    def test_streak_resets_on_dropout(self) -> None:
        days = ["d1", "d2", "d3"]
        panel = {
            "d1": _pools({1}, {1}),  # 共识 {1}
            "d2": _pools({2}, {2}),  # 共识 {2} → 1 归零
            "d3": _pools({2}, {2}),
        }
        s = va.consensus_streaks(days, panel, "d3")
        assert s.get(1, 0) == 0
        assert s[2] == 2

    def test_recent_unseen(self) -> None:
        draws = {
            "2026-01-01": frozenset(range(1, 21)),
            "2026-01-02": frozenset(range(21, 41)),
        }
        cold = va.recent_unseen(draws, "2026-01-03", win=2)
        assert cold == set(range(41, 81))
        # 只看最近 1 期 → 1..20 也算冷
        cold1 = va.recent_unseen(draws, "2026-01-03", win=1)
        assert set(range(1, 21)) <= cold1


class TestPositionCurves:
    def test_position_consensus_median(self) -> None:
        a = frozenset(range(1, 21))  # 排序位置 k 值 = k
        b = frozenset(range(3, 23))  # 位置 k 值 = k+2
        c = frozenset(range(5, 25))  # 位置 k 值 = k+4
        med = va.position_consensus({"a": a, "b": b, "c": c})
        assert med == [k + 2 for k in range(1, 21)]  # 中位 = b

    def test_position_rows_skips_nonstandard(self) -> None:
        pools = {"ok": frozenset(range(1, 21)), "bad": frozenset({1, 2, 3})}
        assert len(va.position_rows(pools)) == 1

    def test_position_bands_spread(self) -> None:
        a = frozenset(range(1, 21))
        b = frozenset(range(11, 31))
        bands = va.position_bands({"a": a, "b": b})
        assert len(bands) == 20
        assert bands[0]["min"] == 1 and bands[0]["max"] == 11
        assert bands[0]["spread"] == 10

    def test_historical_position_stats_no_leakage(self) -> None:
        draws = {
            "2026-01-01": frozenset(range(1, 21)),
            "2026-01-05": frozenset(range(61, 81)),  # 晚于 target, 必须被忽略
        }
        st = va.historical_position_stats(draws, "2026-01-02")
        assert st[0]["mean"] == 1.0 and st[0]["std"] == 0.0
        assert st[19]["mean"] == 20.0


class TestSignalsBacktest:
    def _fixture(self):
        days = ["2026-01-01", "2026-01-02", "2026-01-03"]
        pool = frozenset(range(1, 21))
        panel = {d: {"a": pool, "b": pool} for d in days}
        draws = {d: frozenset(range(1, 21)) for d in days}
        draws["2025-12-01"] = frozenset(range(61, 81))
        return days, panel, draws

    def test_signal_sets_no_future_keys(self) -> None:
        days, panel, draws = self._fixture()
        sig = va.signal_sets(days, panel, draws, 0)
        assert "2日交集" not in sig  # 首日无昨日
        sig2 = va.signal_sets(days, panel, draws, 2)
        assert sig2["3日交集"] == set(range(1, 21))
        assert sig2["位置中位池(20曲线接线)"] == set(range(1, 21))

    def test_backtest_full_hit(self) -> None:
        days, panel, draws = self._fixture()
        bt = va.backtest_signals(days, panel, draws)
        st = bt["满共识(≥85%)"]
        assert st["rate"] == 1.0 and st["n"] == 60  # 3 天 × 20 号全中
        assert st["p_value"] < 1e-10
        assert bt["3日交集"]["n"] == 20  # 仅第 3 天可评

    def test_binom_p_edge(self) -> None:
        assert va.binom_p_ge(0, 0) == 1.0
        assert abs(va.binom_p_ge(1, 1) - 0.25) < 1e-12
        assert va.binom_p_ge(10, 0) == 1.0


class TestCandidatesAndRender:
    def _fixture(self):
        days = ["2026-01-01", "2026-01-02"]
        pool = frozenset(range(1, 21))
        panel = {d: {"a": pool, "b": pool} for d in days}
        draws = {"2026-01-01": frozenset(range(1, 21))}
        draws["2025-12-01"] = frozenset(range(21, 41))
        return days, panel, draws

    def test_candidates_sorted_and_tagged(self) -> None:
        days, panel, draws = self._fixture()
        rows = va.today_candidates(days, panel, draws, "2026-01-02")
        assert rows[0]["votes"] == 2
        assert "共识" in rows[0]["tags"]
        assert all(
            rows[i]["votes"] >= rows[i + 1]["votes"] for i in range(len(rows) - 1)
        )

    def test_render_md_sections(self) -> None:
        days, panel, draws = self._fixture()
        idx = days.index("2026-01-02")
        block = {
            "date": "2026-01-02",
            "prev_date": "2026-01-01",
            "n_configs": 2,
            "n_days_panel": 2,
            "config_stability": va.config_stability(
                panel["2026-01-02"], panel["2026-01-01"]
            ),
            "signals_today": {
                k: sorted(v) for k, v in va.signal_sets(days, panel, draws, idx).items()
            },
            "signal_backtest": va.backtest_signals(days, panel, draws),
            "candidates": va.today_candidates(days, panel, draws, "2026-01-02"),
            "position_bands": va.position_bands(panel["2026-01-02"]),
            "position_hist": va.historical_position_stats(draws, "2026-01-02"),
            "position_median": va.position_consensus(panel["2026-01-02"]),
        }
        md = va.render_md(block, "heat.png", "curves.png")
        assert "诚实声明" in md
        assert "20 条位置曲线接线" in md
        assert "位置中位池" in md
        assert "heat.png" in md and "curves.png" in md
        for key in va.SIGNAL_ORDER:
            assert key in md

    def test_render_md_json_serializable_block(self) -> None:
        import json

        days, panel, draws = self._fixture()
        block = {
            "signal_backtest": va.backtest_signals(days, panel, draws),
            "position_bands": va.position_bands(panel["2026-01-02"]),
            "position_hist": va.historical_position_stats(draws, "2026-01-02"),
            "position_median": va.position_consensus(panel["2026-01-02"]),
        }
        json.dumps(block)  # 不应抛异常


class TestMultipleComparisons:
    """The signal table compares 8 rows on the history they were chosen on."""

    def _block(self) -> dict:
        days = ["2026-01-01", "2026-01-02"]
        pool = frozenset(range(1, 21))
        panel = {d: {"a": pool, "b": pool} for d in days}
        # 1..20 不在最近的开奖里 → 今日每个共识号都是「共识∩冷7」交点
        draws = {
            "2025-12-01": frozenset(range(41, 61)),
            "2026-01-01": frozenset(range(21, 41)),
        }
        idx = days.index("2026-01-02")
        return {
            "date": "2026-01-02",
            "prev_date": "2026-01-01",
            "n_configs": 2,
            "n_days_panel": 2,
            "config_stability": va.config_stability(
                panel["2026-01-02"], panel["2026-01-01"]
            ),
            "signals_today": {
                k: sorted(v) for k, v in va.signal_sets(days, panel, draws, idx).items()
            },
            "signal_backtest": va.backtest_signals(days[:idx], panel, draws),
            "candidates": va.today_candidates(days, panel, draws, "2026-01-02"),
            "position_bands": va.position_bands(panel["2026-01-02"]),
            "position_hist": va.historical_position_stats(draws, "2026-01-02"),
            "position_median": va.position_consensus(panel["2026-01-02"]),
        }

    @staticmethod
    def _cells(md: str, signal: str) -> list[str]:
        row = next(line for line in md.splitlines() if line.startswith(f"| {signal}"))
        return [cell.strip() for cell in row.strip("|").split("|")]

    def test_bh_q_values(self) -> None:
        q = va.bh_q_values([0.01, 0.04, 0.03])
        assert all(abs(a - b) < 1e-12 for a, b in zip(q, [0.03, 0.04, 0.04]))
        assert va.bh_q_values([]) == []
        assert va.bh_q_values([0.6, 1.0]) == [1.0, 1.0]  # 上限 1

    def test_signal_table_prints_bh_q_next_to_the_raw_p(self) -> None:
        block = self._block()
        p_values = [0.129, 0.196, 0.161, 0.126, 0.139, 0.028, 0.318, 0.229]
        block["signal_backtest"] = {
            key: {"hits": 30, "n": 100, "rate": 0.3, "p_value": p}
            for key, p in zip(va.SIGNAL_ORDER, p_values)
        }
        md = va.render_md(block, None)
        assert "| 二项 p | BH q | 基线 |" in md
        # 8 行里最小的原始 p=0.028 → q = 0.028 × 8 = 0.224, 远不到 0.05
        assert self._cells(md, "共识∩冷7")[-3:] == ["0.028", "0.224", "25%"]
        assert "8 行同时比较" in md
        assert "未做多重比较校正" in md
        assert "规则选择在样本内" in md

    def test_render_md_drops_the_star_and_brightest_wording(self) -> None:
        block = self._block()
        # JSON 里的标签保持原样 (下游契约), 报告正文不再加星
        assert any("★冷7交点" in r["tags"] for r in block["candidates"])
        md = va.render_md(block, "heat.png", "curves.png")
        assert "冷7交点" in md
        assert "★" not in md
        assert "最亮" not in md
        # 首日没有「2日交集」样本: 没有 p 值, q 列同样留空
        assert self._cells(md, "2日交集")[-3:] == ["—", "—", "25%"]
