"""E117: 出球顺序数据与结论的回归测试."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

BASE = Path(__file__).parent.parent / "experiments" / "e117_draw_order"
CSV = BASE / "draw_order.csv"
BAD_ISSUES = [2023179, 2024295, 2025037]

pytestmark = pytest.mark.skipif(not CSV.exists(), reason="draw_order.csv 未抓取")


@pytest.fixture(scope="module")
def df() -> pd.DataFrame:
    d = pd.read_csv(CSV).sort_values("issue").reset_index(drop=True)
    return d[~d["issue"].isin(BAD_ISSUES)].reset_index(drop=True)


@pytest.fixture(scope="module")
def arr(df: pd.DataFrame) -> np.ndarray:
    return df[[f"pos_{i}" for i in range(1, 21)]].values


class TestDataIntegrity:
    def test_row_count(self, df: pd.DataFrame) -> None:
        assert len(df) >= 1900

    def test_each_draw_has_20_unique_numbers(self, arr: np.ndarray) -> None:
        for row in arr:
            assert len(set(row)) == 20
            assert row.min() >= 1 and row.max() <= 80

    def test_issues_unique_and_sorted(self, df: pd.DataFrame) -> None:
        issues = df["issue"].values
        assert len(np.unique(issues)) == len(issues)
        assert (np.diff(issues) > 0).all()

    def test_matches_local_data(self, df: pd.DataFrame) -> None:
        local = pd.read_csv(Path(__file__).parent.parent / "Data" / "kl8_data.csv")
        merged = df.merge(
            local[["issue"] + [f"num_{i}" for i in range(1, 21)]], on="issue"
        )
        pos_cols = [f"pos_{i}" for i in range(1, 21)]
        num_cols = [f"num_{i}" for i in range(1, 21)]
        order_sets = merged[pos_cols].apply(lambda r: frozenset(r), axis=1)
        local_sets = merged[num_cols].apply(lambda r: frozenset(r), axis=1)
        assert (order_sets == local_sets).all()


class TestNoSignalConclusions:
    """E117 核心结论: 出球顺序无可利用信号."""

    def test_next_day_overlap_matches_hypergeometric(self, arr: np.ndarray) -> None:
        overlaps = [len(set(arr[t]) & set(arr[t + 1])) for t in range(len(arr) - 1)]
        assert abs(np.mean(overlaps) - 20 * 20 / 80) < 0.15

    def test_first_five_balls_hit_rate_near_baseline(self, arr: np.ndarray) -> None:
        hits = total = 0
        for t in range(len(arr) - 1):
            nxt = set(arr[t + 1])
            for num in arr[t][:5]:
                total += 1
                hits += num in nxt
        rate = hits / total
        assert abs(rate - 0.25) < 0.01, f"先出球桶命中率 {rate:.4f} 偏离基线"

    def test_position_has_no_predictive_correlation(self, arr: np.ndarray) -> None:
        from scipy import stats

        xs, ys = [], []
        for t in range(len(arr) - 1):
            nxt = set(arr[t + 1])
            for j, num in enumerate(arr[t]):
                xs.append(j + 1)
                ys.append(1 if num in nxt else 0)
        r, p = stats.pointbiserialr(ys, xs)
        assert abs(r) < 0.02

    def test_pick10_all_hit_probability(self) -> None:
        p = math.comb(20, 10) / math.comb(80, 10)
        assert abs(p - 1.1222e-07) < 1e-10


class TestFindingsDocument:
    def test_findings_exists_with_honest_conclusion(self) -> None:
        findings = BASE / "E117_FINDINGS.md"
        assert findings.exists()
        text = findings.read_text(encoding="utf-8")
        assert "1/891 万" in text
        assert "不接入生产报表" in text
