from __future__ import annotations

import importlib.util
from pathlib import Path


def _load_module():
    module_path = Path(__file__).resolve().parents[1] / "Tools" / "lstm_density_optimizer.py"
    spec = importlib.util.spec_from_file_location("lstm_density_optimizer", module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _day(entries: list[tuple[str, int]]) -> dict:
    return {
        "lstm": [{"config": cfg, "hits": hits} for cfg, hits in entries],
        "xlstm": [],
        "has_xlstm": False,
    }


def test_parse_cfg_accepts_family_prefix_and_whitespace() -> None:
    mod = _load_module()

    cfg = mod.parse_cfg("  L::h256_w50 ")

    assert cfg.family == "L"
    assert cfg.label == "h256_w50"
    assert cfg.hidden == 256
    assert cfg.window == 50


def test_family_rollup_uses_day_level_max_per_hidden() -> None:
    mod = _load_module()
    day_summary = {
        "2026-04-01": _day([("h128_w5", 4), ("h128_w10", 8), ("h256_w5", 6)]),
        "2026-04-02": _day([("h128_w5", 7), ("h256_w5", 9), ("h256_w10", 5)]),
    }

    rows = mod.family_rollup(day_summary, key="lstm", dimension="hidden")

    by_hidden = {row.family_value: row for row in rows}
    assert by_hidden[128].daily_max_hits == [8, 7]
    assert by_hidden[128].ge8_days == 1
    assert by_hidden[256].daily_max_hits == [6, 9]
    assert by_hidden[256].ge8_rate == 0.5


def test_walk_forward_topk_vote_pool_uses_past_only_and_keeps_20_numbers() -> None:
    mod = _load_module()
    history = {
        "2026-04-01": {
            "h128_w5": set(range(1, 21)),
            "h256_w5": set(range(21, 41)),
        },
        "2026-04-02": {
            "h128_w5": set(range(1, 21)),
            "h256_w5": set(range(21, 41)),
        },
        "2026-04-03": {
            "h128_w5": set(range(1, 21)),
            "h256_w5": set(range(21, 41)),
        },
        "2026-04-04": {
            "h128_w5": set(range(41, 61)),
            "h256_w5": set(range(21, 41)),
        },
    }
    actuals = {
        "2026-04-01": set(range(1, 9)) | set(range(61, 73)),
        "2026-04-02": set(range(1, 9)) | set(range(61, 73)),
        "2026-04-03": set(range(1, 9)) | set(range(61, 73)),
        # h128_w5 has zero hits today, but it must still be selected from past-only history.
        "2026-04-04": set(range(21, 29)) | set(range(61, 73)),
    }

    result = mod.walk_forward_topk_vote_pool(
        history,
        actuals,
        top_k=1,
        pool_size=20,
        min_history_days=3,
    )

    assert result.n == 1
    assert result.days[0].picked_labels == ["h128_w5"]
    assert len(result.days[0].pool) == 20
    assert result.days[0].hits == 0


def test_prediction_persistence_uses_prior_config_rows_only() -> None:
    mod = _load_module()
    history = {
        "2026-04-01": {
            "h256_w10": {1, 2},
            "h64_w3": {1},
        },
        "2026-04-02": {
            "h256_w10": {2},
            "h64_w3": {3},
        },
    }

    first_day = mod._compute_prediction_persistence(history, before_date="2026-04-01")
    second_day = mod._compute_prediction_persistence(history, before_date="2026-04-02")

    assert first_day[1] == 0.25
    assert second_day[1] == 1.0
    assert second_day[2] == 0.5
    assert second_day[3] == 0.0


def test_staple_penalized_selectivity_demotes_cross_day_staple_tie() -> None:
    mod = _load_module()
    history = {
        "2026-04-01": {
            "h256_w10": {1},
            "h512_w10": {1},
            "h64_w3": {1},
            "h64_w5": {1},
        },
        "2026-04-02": {
            "h256_w10": {1, 2},
            "h64_w3": {80},
            "h64_w5": {79},
        },
    }
    actuals = {
        "2026-04-01": {1},
        "2026-04-02": {2},
    }

    result = mod.walk_forward_staple_penalized_selectivity_pool(
        history,
        actuals,
        predicate=lambda cfg: cfg.hidden == 256 and cfg.window == 10,
        pool_size=1,
        persistence_penalty=1.0,
        name="test_staple_penalty",
    )

    assert result.days[-1].date == "2026-04-02"
    assert result.days[-1].pool == {2}
    assert result.days[-1].hits == 1


def test_negative_edge_score_isolates_stale_underperformers() -> None:
    mod = _load_module()
    history = {
        "2026-04-01": {"h256_w10": {1, 2}, "h64_w3": {1, 2}},
        "2026-04-02": {"h256_w10": {1, 3}, "h64_w3": {1, 3}},
        "2026-04-03": {"h256_w10": {1, 4}, "h64_w3": {1, 4}},
    }
    actuals = {
        "2026-04-01": {2},
        "2026-04-02": {3},
        "2026-04-03": {4},
    }

    score = mod._compute_negative_edge_score(
        history, actuals,
        before_date="2026-04-04",
        lookback_draws=10,
        baseline_rate=0.25,
    )

    # 1 is predicted every day (persistence = 1.0) but never drawn (hit_rate = 0):
    # score = 1.0 * max(0, 0.25 - 0) = 0.25 (highest possible).
    assert score[1] == 0.25
    # 2/3/4 each drawn once across 3 draws → hit_rate = 1/3 > baseline → score = 0.
    assert score[2] == 0.0
    assert score[3] == 0.0
    assert score[4] == 0.0


def test_blacklist_selectivity_excludes_negative_edge_staple() -> None:
    mod = _load_module()
    history = {
        "2026-04-01": {"h256_w10": {1, 2}, "h64_w3": {1, 2}},
        "2026-04-02": {"h256_w10": {1, 3}, "h64_w3": {1, 3}},
        "2026-04-03": {"h256_w10": {1, 4, 5}, "h64_w3": {1, 4, 5}},
    }
    actuals = {
        "2026-04-01": {2},
        "2026-04-02": {3},
        "2026-04-03": {4, 5},
    }

    result = mod.walk_forward_blacklist_selectivity_pool(
        history, actuals,
        predicate=lambda cfg: cfg.hidden == 256 and cfg.window == 10,
        pool_size=1,
        n_overdue=0,
        n_cold=0,
        blacklist_size=1,
        persistence_penalty=0.0,
        edge_lookback=10,
        name="test_blacklist",
    )

    # Day 1: no prior data → blacklist empty → top selectivity for {1, 2}
    # Day 2: 1 is the worst negative-edge staple (predicted both days, never hit)
    # → blacklisted; pool fills with the next-best selectivity number.
    final_day = result.days[-1]
    assert 1 not in final_day.pool, "negative-edge staple #1 must be blacklisted"


def test_blacklist_selectivity_keeps_positive_edge_staple() -> None:
    mod = _load_module()
    # 7 = SOTA-only staple (high selectivity) AND drawn every day (positive edge).
    # 22 = full-pool staple (low selectivity) AND never drawn (negative edge).
    # The blacklist should reject 22 — not 7 — when selectivity ties or pool size is tight.
    history = {
        f"2026-04-0{i}": {"h256_w10": {7, 30 + i}, "h64_w3": {22, 40 + i}}
        for i in range(1, 5)
    }
    actuals = {f"2026-04-0{i}": {7, i} for i in range(1, 5)}

    score = mod._compute_negative_edge_score(
        history, actuals,
        before_date="2026-04-05",
        lookback_draws=10,
        baseline_rate=0.25,
    )

    # 7 hit on all 4 prior draws → hit_rate = 1.0 ≫ baseline → score 0.
    assert score[7] == 0.0
    # 22 predicted every prior day, never drawn → max negative-edge score.
    assert score[22] > 0.0
    assert score[22] >= score[7]


def test_blacklist_selectivity_respects_pool_size() -> None:
    mod = _load_module()
    history = {
        f"2026-04-0{i}": {"h256_w10": set(range(1, 11)), "h64_w3": set(range(1, 11))}
        for i in range(1, 6)
    }
    actuals = {f"2026-04-0{i}": {i} for i in range(1, 6)}

    result = mod.walk_forward_blacklist_selectivity_pool(
        history, actuals,
        predicate=lambda cfg: cfg.hidden == 256 and cfg.window == 10,
        pool_size=5,
        n_overdue=2,
        n_cold=1,
        blacklist_size=3,
        persistence_penalty=0.5,
        edge_lookback=10,
        name="test_blacklist_size",
    )

    for day in result.days:
        assert len(day.pool) <= 5
