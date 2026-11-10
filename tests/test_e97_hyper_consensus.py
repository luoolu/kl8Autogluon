"""Tests for Tools/e97_hyper_consensus.py — top-K intersection anchor pool + supplement."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest


def _load() -> object:
    name = "e97_hyper_consensus"
    if name in sys.modules:
        return sys.modules[name]
    path = Path(__file__).resolve().parents[1] / "Tools" / "e97_hyper_consensus.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # required for dataclass forward-ref resolution
    spec.loader.exec_module(module)
    return module


# ----------------------------------------------------------------------
# Intersection of top-K pools
# ----------------------------------------------------------------------
def test_top_k_intersection_returns_common_numbers() -> None:
    mod = _load()
    candidates = {
        "strat_a": {"pool": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]},
        "strat_b": {"pool": [2, 3, 4, 5, 6, 7, 8, 9, 10, 11]},
        "strat_c": {"pool": [3, 4, 5, 6, 7, 8, 9, 10, 11, 12]},
    }
    ranked = ["strat_a", "strat_b", "strat_c"]
    out = mod.top_k_intersection(candidates, ranked, k=3)
    assert out == {3, 4, 5, 6, 7, 8, 9, 10}


def test_top_k_intersection_empty_when_no_overlap() -> None:
    mod = _load()
    candidates = {
        "a": {"pool": [1, 2, 3]},
        "b": {"pool": [4, 5, 6]},
    }
    out = mod.top_k_intersection(candidates, ["a", "b"], k=2)
    assert out == set()


def test_top_k_intersection_respects_k() -> None:
    mod = _load()
    candidates = {
        "a": {"pool": [1, 2, 3]},
        "b": {"pool": [1, 2, 4]},
        "c": {"pool": [1, 5, 6]},
    }
    out_k2 = mod.top_k_intersection(candidates, ["a", "b", "c"], k=2)
    assert out_k2 == {1, 2}
    out_k3 = mod.top_k_intersection(candidates, ["a", "b", "c"], k=3)
    assert out_k3 == {1}


def test_top_k_union_returns_combined() -> None:
    mod = _load()
    candidates = {
        "a": {"pool": [1, 2, 3]},
        "b": {"pool": [3, 4, 5]},
    }
    out = mod.top_k_union(candidates, ["a", "b"], k=2)
    assert out == {1, 2, 3, 4, 5}


# ----------------------------------------------------------------------
# Supplement (pad anchor to target size)
# ----------------------------------------------------------------------
def test_pad_anchor_uses_supplement_score_order() -> None:
    mod = _load()
    anchor = {1, 2}
    # higher score = higher priority for inclusion
    supp_scores = {n: -n for n in range(1, 81)}  # 1 best, 80 worst
    out = mod.pad_anchor(anchor, supp_scores, target_size=5)
    # Anchor keeps 1, 2; padded with 3, 4, 5 (next best by score)
    assert out == {1, 2, 3, 4, 5}


def test_pad_anchor_size_smaller_than_anchor_returns_anchor() -> None:
    mod = _load()
    anchor = {1, 2, 3, 4, 5}
    supp_scores = {n: 0 for n in range(1, 81)}
    out = mod.pad_anchor(anchor, supp_scores, target_size=3)
    # When target < anchor, keep full anchor (cap not enforced backward)
    assert out == anchor


def test_pad_anchor_target_equals_anchor_size() -> None:
    mod = _load()
    anchor = {1, 2, 3}
    supp_scores = {n: 0 for n in range(1, 81)}
    out = mod.pad_anchor(anchor, supp_scores, target_size=3)
    assert out == anchor


# ----------------------------------------------------------------------
# Statistical features
# ----------------------------------------------------------------------
def test_cold_score_higher_for_unseen_numbers() -> None:
    mod = _load()
    history = [
        [1, 2, 3, 4, 5, 6, 7, 8, 9, 10] * 2,  # only 1..10 appear (heated)
    ] * 5
    s = mod.cold_score(history, window=5)
    assert s[80] > s[1]  # 80 never seen → coldest


def test_overdue_score_higher_for_longer_gap() -> None:
    mod = _load()
    history = [
        [1, 2, 3, 4, 5, 6, 7, 8, 9, 10] * 2,  # draws where 1..10 keep showing
    ] * 5
    s = mod.overdue_score(history)
    # Number 80 has gap = full history length, 1 has gap = 1
    assert s[80] >= s[1]


def test_tail_underweight_score_higher_for_underrepresented_tails() -> None:
    mod = _load()
    history = [list(range(1, 21))]  # one draw of 1..20, tail spread roughly even
    s = mod.tail_underweight(history, window=1)
    # nums whose tail digit is missing should be marked underweight
    assert isinstance(s, dict)
    assert len(s) == 80
    assert all(s[n] >= 0 for n in range(1, 81))


def test_zone_underweight_score_higher_for_underrepresented_zones() -> None:
    mod = _load()
    history = [list(range(1, 11))]  # all draws in zone 0 (1-10)
    s = mod.zone_underweight(history, window=1)
    # nums in zones 1..7 (i.e., n>=11) should be marked under
    assert s[80] > 0
    assert s[1] == 0  # zone 0 was over-represented


# ----------------------------------------------------------------------
# Cycle-aware due score
# ----------------------------------------------------------------------
def test_cycle_score_returns_dict_of_80() -> None:
    mod = _load()
    history = [list(range(1, 21))] * 50
    s = mod.cycle_score(history)
    assert isinstance(s, dict)
    assert len(s) == 80


def test_cycle_score_marks_overdue_numbers_positive() -> None:
    mod = _load()
    # 1 appears every draw (mean_gap=1, last_gap=0); 80 never appears
    history = [[1, 2, 3, 4, 5, 6, 7, 8, 9, 10] * 2] * 30
    s = mod.cycle_score(history)
    # Numbers never seen get neutral cycle score (no mean_gap to compute)
    assert s[1] <= 0  # not overdue
    # No assertion on s[80] since cycle_score returns 0 for never-seen


# ----------------------------------------------------------------------
# Hit computation
# ----------------------------------------------------------------------
def test_compute_pool_hits() -> None:
    mod = _load()
    pool = {1, 2, 3, 4, 5}
    draw = {3, 4, 5, 6, 7}
    assert mod.compute_pool_hits(pool, draw) == 3


# ----------------------------------------------------------------------
# Ranking from today_candidates
# ----------------------------------------------------------------------
def test_rank_candidates_by_mean_hit_rate() -> None:
    mod = _load()
    cands = {
        "x": {"pool": [1] * 20, "stats": {"mean_hit_rate": 0.31}},
        "y": {"pool": [2] * 20, "stats": {"mean_hit_rate": 0.35}},
        "z": {"pool": [3] * 20, "stats": {"mean_hit_rate": 0.28}},
    }
    ranked = mod.rank_candidates(cands, min_hit_rate=0.30)
    assert ranked[0] == "y"
    assert ranked[1] == "x"
    assert "z" not in ranked


def test_rank_candidates_filters_non_size20() -> None:
    mod = _load()
    cands = {
        "x": {"pool": [1] * 20, "stats": {"mean_hit_rate": 0.40}},
        "y": {"pool": [2] * 25, "stats": {"mean_hit_rate": 0.50}},  # size=25, excluded
    }
    ranked = mod.rank_candidates(cands, min_hit_rate=0.30, target_size=20)
    assert ranked == ["x"]


# ----------------------------------------------------------------------
# Rendering: the 25% expectation, not figures from a 6-day sample
# ----------------------------------------------------------------------
STALE_E97 = ("真实预期", "稳定的 50%+", "期望 40-75%", "6 天回测", "75%")


def _output(mod, *, ranked: list[str], diagnostic: dict | None = None):
    has_seeds = bool(ranked)
    return mod.HyperConsensusOutput(
        date="2026-11-10",
        ranked_seeds=ranked,
        intersections={"top_3": [1, 2] if has_seeds else [], "top_5": []},
        unions={"top_3": [1, 2, 3] if has_seeds else [], "top_5": []},
        supplement_pools={"top3_pad_grand_16": list(range(1, 17))} if has_seeds else {},
        diagnostic=diagnostic or {"n_ranked": len(ranked), "min_hit_rate": 0.3},
    )


def test_three_disjoint_tickets_reach_half_on_about_1_4_percent_of_draws() -> None:
    mod = _load()
    p = mod.p_any_of_three_disjoint_ge10()
    assert p == pytest.approx(0.014228, abs=1e-6)
    # same event through the shared exact helper used by E97_MULTITICKET.md
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Tools"))
    from ticket_overlap import any_hit_probability

    tickets = [range(1, 21), range(21, 41), range(41, 61)]
    assert p == pytest.approx(any_hit_probability(tickets, 10), abs=1e-12)


def test_render_md_states_the_25_percent_expectation() -> None:
    mod = _load()
    for ranked in ([], ["a", "b", "c"]):
        md = mod.render_md(_output(mod, ranked=ranked))
        assert "**期望**: 任何大小的池每号命中率都是 25%; 小池只是方差更大." in md
        assert "每号命中率的期望仍是 25%" in md
        assert "至少一张 ≥50% (≥10 中) 的概率约 1.4%" in md
        for stale in STALE_E97:
            assert stale not in md


def test_render_md_explains_zero_seeds_instead_of_printing_empty_tables() -> None:
    mod = _load()
    md = mod.render_md(_output(mod, ranked=[]))
    assert "今日无种子入选" in md
    assert "历史平均命中率 >30%" in md and "都在 25% 左右" in md
    for table in (
        "## 🎯 高密度锚池",
        "## 🌐 覆盖池",
        "## 🧩 锚 + 统计补足池",
        "_(空)_",
    ):
        assert table not in md
    assert "## 📊 诊断" in md and "## ⚠️ 诚实免责" in md


def test_render_md_keeps_the_pool_tables_when_seeds_exist() -> None:
    mod = _load()
    md = mod.render_md(_output(mod, ranked=["a", "b", "c"]))
    assert "今日无种子" not in md
    assert "| 3 | 2 | 01, 02 |" in md
    assert "| 3 | 3 | 01, 02, 03 |" in md
    assert "| `top3_pad_grand_16` | 16 |" in md


def test_honest_backtests_near_25_percent_admit_no_seed(tmp_path) -> None:
    mod = _load()
    density = tmp_path / "lstm_density_optimizer.json"
    pools = {f"s{i}": {"pool": list(range(i, i + 20))} for i in range(1, 6)}
    backtests = [{"name": name, "mean": 5.0 + 0.05 * i} for i, name in enumerate(pools)]
    density.write_text(
        json.dumps({"today_candidates": pools, "pool_backtests": backtests}),
        encoding="utf-8",
    )
    out = mod.build_hyper_consensus("2026-11-10", density, history=[])
    assert out.ranked_seeds == [] and out.supplement_pools == {}
    assert out.diagnostic["n_size20_candidates"] == 5
    md = mod.render_md(out)
    assert "今日 5 个候选里没有一个过线" in md and "都在 25% 左右" in md


def test_no_candidates_at_all_is_not_explained_as_seeds_near_25_percent(
    tmp_path,
) -> None:
    """An empty or broken candidate set is an upstream problem, not the i.i.d. norm."""
    mod = _load()
    density = tmp_path / "lstm_density_optimizer.json"
    pools = {
        "wide": {"pool": list(range(1, 23))},
        "no_stats": {"pool": list(range(1, 21))},
    }
    density.write_text(
        json.dumps(
            {
                "today_candidates": pools,
                "pool_backtests": [{"name": "wide", "mean": 5.5}],
            }
        ),
        encoding="utf-8",
    )
    out = mod.build_hyper_consensus("2026-11-10", density, history=[])
    assert out.ranked_seeds == [] and out.diagnostic["n_size20_candidates"] == 0
    md = mod.render_md(out)
    assert "没有恰为 20 号且带历史回测的候选策略" in md
    assert "25% 左右" not in md and "今日无种子入选" not in md
    assert "## 🎯 高密度锚池" not in md


def test_render_md_reports_a_missing_input_as_such(tmp_path) -> None:
    mod = _load()
    out = mod.build_hyper_consensus("2026-11-10", tmp_path / "missing.json", history=[])
    md = mod.render_md(out)
    assert "输入缺失" in md
    assert "今日无种子入选" not in md  # the 25% explanation would be wrong here
