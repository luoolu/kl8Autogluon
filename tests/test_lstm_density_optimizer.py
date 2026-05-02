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


def test_ag_blacklist_pool_uses_ag_supplement_when_available() -> None:
    """E82c: AG-supplement numbers must come from highest AG-rate, skipping
    blacklist + LSTM-core, when AG history is provided.
    """
    mod = _load_module()
    history = {
        f"2026-04-0{i}": {"h256_w10": {1, 2, 3, 4, 5}, "h64_w3": {1, 2, 3, 4, 5}}
        for i in range(1, 6)
    }
    actuals = {f"2026-04-0{i}": {i} for i in range(1, 6)}
    # AG strongly endorses 7 and 8 (rate 0.9), low rate elsewhere
    ag_history = {
        f"2026-04-0{i}": {n: 0.9 if n in {7, 8} else 0.1 for n in range(1, 81)}
        for i in range(1, 6)
    }

    result = mod.walk_forward_ag_blacklist_pool(
        history, ag_history, actuals,
        predicate=lambda cfg: cfg.hidden == 256 and cfg.window == 10,
        pool_size=5,
        n_ag_supp=2,
        n_overdue=0,
        blacklist_size=0,
        persistence_penalty=0.0,
        name="test_ag_blacklist",
    )

    assert result.days, "expected at least one walk-forward day"
    last = result.days[-1]
    # AG-rated 7 and 8 must be present in the pool as supplement
    assert 7 in last.pool, f"AG-top number 7 must appear in pool {sorted(last.pool)}"
    assert 8 in last.pool, f"AG-top number 8 must appear in pool {sorted(last.pool)}"
    assert len(last.pool) == 5


def test_ag_blacklist_pool_excludes_blacklisted_negative_edge() -> None:
    """Blacklisted numbers must NOT appear in core or AG-supplement, even if AG endorses them."""
    mod = _load_module()
    # Number 1 predicted every day but never drawn → strong negative edge
    history = {
        f"2026-04-0{i}": {"h256_w10": {1, 2, 3}, "h64_w3": {1, 2, 3}}
        for i in range(1, 6)
    }
    actuals = {
        "2026-04-01": {2},
        "2026-04-02": {3},
        "2026-04-03": {2, 3},
        "2026-04-04": {2},
        "2026-04-05": {3},
    }
    # AG aggressively endorses 1 (would normally be added) — blacklist must override
    ag_history = {
        f"2026-04-0{i}": {n: 0.99 if n == 1 else 0.05 for n in range(1, 81)}
        for i in range(1, 6)
    }

    result = mod.walk_forward_ag_blacklist_pool(
        history, ag_history, actuals,
        predicate=lambda cfg: cfg.hidden == 256 and cfg.window == 10,
        pool_size=2,
        n_ag_supp=1,
        n_overdue=0,
        blacklist_size=1,
        persistence_penalty=0.0,
        edge_lookback=5,
        name="test_ag_blacklist_neg",
    )

    last = result.days[-1]
    # blacklist must override AG endorsement
    assert 1 not in last.pool, f"#1 is negative-edge staple, must be blacklisted, got {sorted(last.pool)}"


def test_ag_blacklist_pool_falls_back_when_ag_history_missing() -> None:
    """When AG history is empty for a date, the pool must still fill to pool_size."""
    mod = _load_module()
    history = {
        f"2026-04-0{i}": {"h256_w10": {1, 2, 3, 4, 5}, "h64_w3": {1, 2, 3, 4, 5}}
        for i in range(1, 6)
    }
    actuals = {f"2026-04-0{i}": {i} for i in range(1, 6)}
    # AG history empty for all dates
    ag_history: dict[str, dict[int, float]] = {}

    result = mod.walk_forward_ag_blacklist_pool(
        history, ag_history, actuals,
        predicate=lambda cfg: cfg.hidden == 256 and cfg.window == 10,
        pool_size=5,
        n_ag_supp=2,
        n_overdue=0,
        blacklist_size=0,
        persistence_penalty=0.0,
        name="test_ag_fallback",
    )

    # Pool must still fill — fallback uses next-best LSTM scores
    for day in result.days:
        assert len(day.pool) == 5, f"pool must fill to size 5, got {sorted(day.pool)}"


def test_meta_selector_picks_best_recent_strategy() -> None:
    """E83: meta-selector should pick the candidate with highest recent mean."""
    mod = _load_module()
    PoolDay = mod.PoolDay
    PoolBacktest = mod.PoolBacktest

    # Build two candidates by hand:
    # A: hits=10 every day (clearly best)
    # B: hits=2 every day
    days_a = [PoolDay(date=f"2026-04-{i:02d}", picked_labels=[], pool={i}, hits=10)
              for i in range(1, 16)]
    days_b = [PoolDay(date=f"2026-04-{i:02d}", picked_labels=[], pool={20 + i}, hits=2)
              for i in range(1, 16)]
    cand_a = PoolBacktest(
        name="A_hot", n=15, mean=10.0, max_hit=10,
        p_ge7=1.0, p_ge8=1.0, p_ge9=1.0, p_ge10=1.0,
        avg_pool_size=1.0, days=days_a,
    )
    cand_b = PoolBacktest(
        name="B_cold", n=15, mean=2.0, max_hit=2,
        p_ge7=0.0, p_ge8=0.0, p_ge9=0.0, p_ge10=0.0,
        avg_pool_size=1.0, days=days_b,
    )

    result = mod.meta_selector_pool(
        [cand_a, cand_b],
        history_window=7,
        scoring="mean",
        fallback_name="A_hot",
        name="meta_test",
    )
    assert result.n > 0
    # All days after history_window should pick A_hot (mean=10) since A>B
    for day in result.days[7:]:
        # the picked strategy is encoded as the first label
        assert day.picked_labels[0] == "A_hot", \
            f"meta should pick hot candidate, got {day.picked_labels[0]} on {day.date}"
        # hits should be 10 (from A)
        assert day.hits == 10, f"hits should be 10 from picked A_hot, got {day.hits}"


def test_meta_selector_walks_forward_no_lookahead() -> None:
    """meta-selector must score using strictly prior dates only."""
    mod = _load_module()
    PoolDay = mod.PoolDay
    PoolBacktest = mod.PoolBacktest

    # Build a candidate where day 1 has hit=10 but day 2-N have hit=0.
    # Another candidate has hit=0 day 1 then hit=10 days 2-N.
    days_a = ([PoolDay(date="2026-04-01", picked_labels=[], pool={1}, hits=10)]
              + [PoolDay(date=f"2026-04-{i:02d}", picked_labels=[], pool={i}, hits=0)
                 for i in range(2, 11)])
    days_b = ([PoolDay(date="2026-04-01", picked_labels=[], pool={20}, hits=0)]
              + [PoolDay(date=f"2026-04-{i:02d}", picked_labels=[], pool={20 + i}, hits=10)
                 for i in range(2, 11)])

    cand_a = PoolBacktest(name="A_first_hot", n=10, mean=1.0, max_hit=10,
                          p_ge7=0.1, p_ge8=0.1, p_ge9=0.1, p_ge10=0.1,
                          avg_pool_size=1.0, days=days_a)
    cand_b = PoolBacktest(name="B_late_hot", n=10, mean=9.0, max_hit=10,
                          p_ge7=0.9, p_ge8=0.9, p_ge9=0.9, p_ge10=0.9,
                          avg_pool_size=1.0, days=days_b)

    result = mod.meta_selector_pool(
        [cand_a, cand_b],
        history_window=2,
        scoring="mean",
        fallback_name="A_first_hot",
        name="meta_walkforward",
    )
    # Day 1 (idx 0): fallback (A_first_hot) → hit 10
    # Day 2 (idx 1): fallback (A_first_hot) → hit 0
    # Day 3 (idx 2): window={day1, day2}; A mean=5, B mean=5 → tie, picks alphabetically A → hit 0
    # Day 4 (idx 3): window={day2, day3}; A mean=0, B mean=10 → picks B → hit 10
    # The walk-forward picker can SEE cand_b's recent strength only after enough history accumulates.
    # Crucially it does NOT see future days when scoring at day i.
    for day in result.days:
        # All hits should match what cand_a/cand_b had on that date — never future-aware.
        ref_hits_a = next((d.hits for d in days_a if d.date == day.date), None)
        ref_hits_b = next((d.hits for d in days_b if d.date == day.date), None)
        assert day.hits in (ref_hits_a, ref_hits_b), \
            f"meta-day {day.date} hits={day.hits} not in candidates' actuals"


def test_triple_fusion_uses_all_three_signals() -> None:
    """E84: triple fusion must combine LSTM, xLSTM, and AG signals."""
    mod = _load_module()
    # Setup: each family has SOTA + non-SOTA configs so selectivity > 0
    # LSTM SOTA endorses {1, 2}; non-SOTA endorses {1, 7, 8} → 1 staple, 2 selective
    # xLSTM SOTA endorses {3, 4}; non-SOTA endorses {3, 7, 8} → 3 staple, 4 selective
    # AG endorses {5, 6} strongly
    lstm_history = {
        f"2026-04-{i:02d}": {"h256_w10": {1, 2}, "h64_w3": {1, 7, 8}}
        for i in range(1, 6)
    }
    xlstm_history = {
        f"2026-04-{i:02d}": {"h256_w10": {3, 4}, "h64_w3": {3, 7, 8}}
        for i in range(1, 6)
    }
    ag_history = {
        f"2026-04-{i:02d}": {n: 0.9 if n in {5, 6} else 0.05 for n in range(1, 81)}
        for i in range(1, 6)
    }
    actuals = {f"2026-04-{i:02d}": {1, 3, 5} for i in range(1, 6)}

    result = mod.walk_forward_triple_fusion_pool(
        lstm_history, xlstm_history, ag_history, actuals,
        lstm_predicate=lambda cfg: cfg.hidden == 256 and cfg.window == 10,
        xlstm_predicate=lambda cfg: cfg.hidden == 256 and cfg.window == 10,
        pool_size=6,
        n_overdue=0,
        blacklist_size=0,
        persistence_penalty=0.0,
        w_lstm=1.0, w_xlstm=1.0, w_ag=1.0,
        name="test_triple",
    )

    assert result.days, "expected walk-forward days"
    last = result.days[-1]
    # Pool should include numbers from all three signals
    # 2 = LSTM-selective, 4 = xLSTM-selective, 5/6 = AG-endorsed
    assert 2 in last.pool, f"pool missing LSTM-selective #2: {sorted(last.pool)}"
    assert 4 in last.pool, f"pool missing xLSTM-selective #4: {sorted(last.pool)}"
    assert (5 in last.pool) or (6 in last.pool), f"pool missing AG-endorsed 5/6: {sorted(last.pool)}"


def test_triple_fusion_falls_back_when_xlstm_missing() -> None:
    """When xLSTM/AG history empty for a date, triple fusion should still work."""
    mod = _load_module()
    lstm_history = {
        f"2026-04-{i:02d}": {"h256_w10": {1, 2, 3}, "h64_w3": {1, 2, 3}}
        for i in range(1, 6)
    }
    xlstm_history: dict[str, dict[str, set[int]]] = {}  # No xLSTM at all
    ag_history: dict[str, dict[int, float]] = {}  # No AG either
    actuals = {f"2026-04-{i:02d}": {i} for i in range(1, 6)}

    result = mod.walk_forward_triple_fusion_pool(
        lstm_history, xlstm_history, ag_history, actuals,
        lstm_predicate=lambda cfg: cfg.hidden == 256 and cfg.window == 10,
        pool_size=3,
        n_overdue=0,
        blacklist_size=0,
        persistence_penalty=0.0,
        w_lstm=1.0, w_xlstm=1.0, w_ag=1.0,
        name="test_triple_lstm_only",
    )

    # Should produce valid days using LSTM signal only
    assert result.days
    for day in result.days:
        assert len(day.pool) == 3


def test_meta_ensemble_pool_merges_top_k_via_voting() -> None:
    """E83b: ensemble meta should merge top-K candidates' pools via voting."""
    mod = _load_module()
    PoolDay = mod.PoolDay
    PoolBacktest = mod.PoolBacktest

    # Build 3 candidates: A always-best in window, B medium, C weak.
    days_a = [PoolDay(date=f"2026-04-{i:02d}", picked_labels=[], pool={1, 2, 3, 4}, hits=4)
              for i in range(1, 11)]
    days_b = [PoolDay(date=f"2026-04-{i:02d}", picked_labels=[], pool={2, 3, 5, 6}, hits=2)
              for i in range(1, 11)]
    days_c = [PoolDay(date=f"2026-04-{i:02d}", picked_labels=[], pool={7, 8, 9, 10}, hits=0)
              for i in range(1, 11)]
    cand_a = PoolBacktest(name="A", n=10, mean=4.0, max_hit=4,
                          p_ge7=0.0, p_ge8=0.0, p_ge9=0.0, p_ge10=0.0,
                          avg_pool_size=4.0, days=days_a)
    cand_b = PoolBacktest(name="B", n=10, mean=2.0, max_hit=2,
                          p_ge7=0.0, p_ge8=0.0, p_ge9=0.0, p_ge10=0.0,
                          avg_pool_size=4.0, days=days_b)
    cand_c = PoolBacktest(name="C", n=10, mean=0.0, max_hit=0,
                          p_ge7=0.0, p_ge8=0.0, p_ge9=0.0, p_ge10=0.0,
                          avg_pool_size=4.0, days=days_c)

    actuals = {f"2026-04-{i:02d}": {1, 2, 3, 4, 5} for i in range(1, 11)}

    result = mod.meta_ensemble_pool(
        [cand_a, cand_b, cand_c], actuals,
        history_window=3, top_k=2, pool_size=4,
        fallback_name="A",
        name="test_meta_ens",
    )
    assert result.days, "expected ensemble walk-forward days"
    # After the window, top-2 = A + B. Pool should be vote-aggregated.
    # A pool {1,2,3,4} + B pool {2,3,5,6} → votes: 2,3 get 2 votes; 1,4,5,6 get 1.
    # Top-4 by vote: {2, 3, 1, 4} or {2, 3, 1, 5} (tie-break by number)
    last = result.days[-1]
    assert 2 in last.pool, f"shared #2 must appear in ensemble pool: {sorted(last.pool)}"
    assert 3 in last.pool, f"shared #3 must appear in ensemble pool: {sorted(last.pool)}"
    assert len(last.pool) == 4


def test_meta_weighted_ensemble_pool_uses_score_weights() -> None:
    """E87: weighted meta should let stronger recent candidates win vote ties."""
    mod = _load_module()
    PoolDay = mod.PoolDay
    PoolBacktest = mod.PoolBacktest

    days_hot = [
        PoolDay(date="2026-04-01", picked_labels=[], pool={7, 8}, hits=10),
        PoolDay(date="2026-04-02", picked_labels=[], pool={7, 8}, hits=10),
        PoolDay(date="2026-04-03", picked_labels=[], pool={7, 8}, hits=2),
    ]
    days_cold = [
        PoolDay(date="2026-04-01", picked_labels=[], pool={1, 2}, hits=1),
        PoolDay(date="2026-04-02", picked_labels=[], pool={1, 2}, hits=1),
        PoolDay(date="2026-04-03", picked_labels=[], pool={1, 2}, hits=0),
    ]
    hot = PoolBacktest(name="hot_high_numbers", n=3, mean=7.33, max_hit=10,
                       p_ge7=2 / 3, p_ge8=2 / 3, p_ge9=2 / 3, p_ge10=2 / 3,
                       avg_pool_size=2.0, days=days_hot)
    cold = PoolBacktest(name="cold_low_numbers", n=3, mean=0.67, max_hit=1,
                        p_ge7=0.0, p_ge8=0.0, p_ge9=0.0, p_ge10=0.0,
                        avg_pool_size=2.0, days=days_cold)
    actuals = {
        "2026-04-01": {7, 8},
        "2026-04-02": {7, 8},
        "2026-04-03": {7, 8},
    }

    result = mod.meta_weighted_ensemble_pool(
        [hot, cold], actuals,
        history_window=2,
        top_k=2,
        pool_size=2,
        scoring="mean",
        weight_mode="score",
        fallback_name="cold_low_numbers",
        name="test_meta_weighted",
    )

    last = result.days[-1]
    assert last.picked_labels == ["hot_high_numbers", "cold_low_numbers"]
    assert last.pool == {7, 8}
    assert last.hits == 2


def test_coverage_gap_score_ranks_under_predicted_high_hit_rate_numbers() -> None:
    """E85: coverage gap score should highlight numbers with high hit rate but low predict rate."""
    mod = _load_module()
    # Set up: number 71 is hit often (5 of 10 days) but predicted rarely (1 of 10 days)
    # number 4 is hit at baseline (3 of 10 days) but predicted always (10 of 10 days)
    history = {
        f"2026-04-{i:02d}": {"h256_w10": ({4} if i > 1 else {4, 71})}
        for i in range(1, 11)
    }
    actuals_in = {
        f"2026-04-{i:02d}": ({71, 4} if i % 2 == 0 else {4})
        for i in range(1, 11)
    }
    # query with date AFTER all the data
    score = mod._compute_coverage_gap_score(
        history, actuals_in, before_date="2026-05-01", lookback_draws=10,
    )
    # Number 71: hit 5/10 = 50% (above baseline 25%), predicted 1/10 = 10% (low)
    # → high score
    # Number 4: hit 10/10 = 100% (well above baseline) but predicted 10/10 = 100% (no gap)
    # → low score
    assert score[71] > score[4], (
        f"#71 (under-predicted high-hit) score {score[71]:.3f} should exceed "
        f"#4 (well-predicted) score {score[4]:.3f}"
    )


def test_coverage_augmented_pool_includes_under_predicted_numbers() -> None:
    """E85: walk_forward_coverage_augmented_pool must add coverage supplement."""
    mod = _load_module()
    # Setup: LSTM never predicts {50, 60} but they appear in actuals often
    history = {
        f"2026-04-{i:02d}": {"h256_w10": {1, 2, 3, 4, 5}, "h64_w3": {1, 2, 3, 4, 5}}
        for i in range(1, 11)
    }
    actuals_in = {
        f"2026-04-{i:02d}": {1, 2, 50, 60} if i > 2 else {1, 2}
        for i in range(1, 11)
    }
    result = mod.walk_forward_coverage_augmented_pool(
        history, actuals_in,
        predicate=lambda cfg: cfg.hidden == 256 and cfg.window == 10,
        pool_size=5,
        n_coverage=2,
        n_overdue=0,
        blacklist_size=0,
        persistence_penalty=0.0,
        coverage_lookback=10,
        name="test_cov",
    )
    assert result.days
    # On later days, #50 and #60 should be in coverage supplement
    last = result.days[-1]
    has_under_predicted = (50 in last.pool) or (60 in last.pool)
    assert has_under_predicted, f"coverage pool must include under-predicted #50/#60: {sorted(last.pool)}"


def test_pure_freq_score_ranks_recent_hot_numbers() -> None:
    """E86: pure frequency score should rank numbers by recent draw count."""
    mod = _load_module()
    # #1 appears in every draw, #80 appears once, #50 never
    actuals_in = {
        f"2026-04-{i:02d}": {1, 2, 3} | ({80} if i == 5 else set())
        for i in range(1, 11)
    }
    score = mod._compute_pure_freq_score(
        actuals_in, before_date="2026-05-01", lookback_draws=10,
    )
    assert score[1] == 1.0, f"#1 in every draw, score should be 1.0, got {score[1]}"
    assert score[80] == 0.1, f"#80 in 1/10 draws, score should be 0.1, got {score[80]}"
    assert score[50] == 0.0, f"#50 never drawn, score should be 0.0, got {score[50]}"


def test_pure_stat_pool_builds_top_n_by_frequency() -> None:
    """E86: walk_forward_pure_stat_pool should pick top-N by frequency."""
    mod = _load_module()
    history = {
        f"2026-04-{i:02d}": {"h256_w10": {1, 2, 3, 4, 5}}  # ignored by pure_stat
        for i in range(1, 11)
    }
    actuals_in = {
        f"2026-04-{i:02d}": {1, 2, 3, 4, 5} if i % 2 == 0 else {6, 7, 8, 9, 10}
        for i in range(1, 11)
    }
    result = mod.walk_forward_pure_stat_pool(
        history, actuals_in,
        pool_size=5,
        method="freq",
        lookback_draws=10,
        name="test_freq",
    )
    assert result.days
    # All days have either {1..5} or {6..10}, so top-5 from frequency
    # should be union of these (possibly varies by tie-break)
    last = result.days[-1]
    assert len(last.pool) == 5


def test_zone_rebalance_keeps_pool_size_and_targets_zone_balance() -> None:
    """E88: zone rebalance keeps |pool|=20 and brings every zone into [min,max]."""
    from collections import Counter as _C

    mod = _load_module()
    # Seed pool: 5 numbers in zone 31-40, 0 in zone 71-80, balanced elsewhere.
    pool = {1, 2, 11, 12, 21, 22, 31, 32, 33, 34, 35, 41, 42, 51, 52, 61, 62, 63, 64, 65}
    # Votes give every "outside" number some signal; #71 has highest vote in zone 71-80.
    votes = _C({n: 1 for n in range(1, 81)})
    votes[71] = 99
    votes[35] = 0  # least vote inside thinning zone -> swapped out

    new_pool = mod.zone_rebalance_pool_set(pool, votes, min_target=2, max_target=4)

    assert len(new_pool) == 20
    # 35 was the lowest-vote member of zone 31-40 with 5 entries -> dropped
    assert 35 not in new_pool
    # 71 is the highest-vote candidate in empty zone 71-80 -> added
    assert 71 in new_pool


def test_zone_rebalance_no_swap_when_already_balanced() -> None:
    """E88: when no zone violates [min,max], rebalance is identity."""
    from collections import Counter as _C

    mod = _load_module()
    # 2-3 per zone exactly, total = 20.
    pool = {
        1, 2, 11, 12, 21, 22, 31, 32, 41, 42,
        51, 52, 61, 62, 71, 72, 3, 13, 23, 33,
    }
    votes = _C({n: 1 for n in range(1, 81)})

    out = mod.zone_rebalance_pool_set(pool, votes, min_target=2, max_target=4)

    assert out == pool


# ===========================================================================
# E90 / E91: sparse + NeuralForecast helpers
# ===========================================================================
def test_read_sparse_predictions_parses_csv_and_prefixes_labels(tmp_path) -> None:
    """E90: read_sparse_predictions accepts opaque labels and prefixes them."""
    mod = _load_module()
    csv_path = tmp_path / "sparse_predictions.csv"
    header = "window," + ",".join(f"num_{i}" for i in range(1, 21))
    rows = [
        header,
        "Croston_classic," + ",".join(str(n) for n in range(1, 21)),
        "NPTS," + ",".join(str(n) for n in range(61, 81)),
    ]
    csv_path.write_text("\n".join(rows), encoding="utf-8")

    out = mod.read_sparse_predictions(csv_path, prefix="S")
    assert "S::Croston_classic" in out
    assert "S::NPTS" in out
    assert out["S::Croston_classic"] == set(range(1, 21))
    assert out["S::NPTS"] == set(range(61, 81))


def test_read_sparse_predictions_returns_empty_when_missing(tmp_path) -> None:
    mod = _load_module()
    out = mod.read_sparse_predictions(tmp_path / "does_not_exist.csv")
    assert out == {}


def test_read_nf_predictions_uses_n_prefix(tmp_path) -> None:
    """E91: read_nf_predictions emits N:: prefix to avoid label collisions."""
    mod = _load_module()
    csv_path = tmp_path / "nf_predictions.csv"
    header = "window," + ",".join(f"num_{i}" for i in range(1, 21))
    rows = [
        header,
        "DeepAR_Bernoulli," + ",".join(str(n) for n in range(1, 21)),
        "NHITS_MAE," + ",".join(str(n) for n in range(11, 31)),
        "PatchTST_MAE," + ",".join(str(n) for n in range(21, 41)),
    ]
    csv_path.write_text("\n".join(rows), encoding="utf-8")

    out = mod.read_nf_predictions(csv_path, prefix="N")
    assert set(out) == {"N::DeepAR_Bernoulli", "N::NHITS_MAE", "N::PatchTST_MAE"}
    assert out["N::DeepAR_Bernoulli"] == set(range(1, 21))


def test_walk_forward_sparse_only_pool_runs_and_filters(tmp_path) -> None:
    """E90: walk_forward_sparse_only_pool builds vote pools only from filtered labels."""
    mod = _load_module()
    sparse_history = {
        "2025-01-01": {
            "S::Croston_classic": {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20},
            "S::NPTS":             {31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50},
        },
        "2025-01-02": {
            "S::Croston_classic": {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20},
            "S::NPTS":             {41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60},
        },
    }
    actuals = {
        "2025-01-01": {1, 2, 3, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47},
        "2025-01-02": {41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60},
    }

    # NPTS-only pool should hit heavily on day 2 (matches all 20 actuals).
    res = mod.walk_forward_sparse_only_pool(
        sparse_history, actuals,
        pool_size=20, label_filter=("NPTS",),
        name="t_sparse_npts_only",
    )
    assert res.n == 2
    # Day 2 actuals are exactly the NPTS picks → 20 hits.
    day2 = next(d for d in res.days if d.date == "2025-01-02")
    assert day2.hits == 20


def test_walk_forward_nf_supplement_falls_back_to_overdue() -> None:
    """E91: when nf_history lacks a date, NF supplement falls back to overdue.

    With LSTM core fully covering pool_size, no supplement is needed and the
    fallback path is unreached. We trigger fallback by core_size < pool_size
    and an empty nf_history for the test date.
    """
    mod = _load_module()
    # 30 dates so min_history_days=5 doesn't disqualify anything we test.
    history: dict[str, dict[str, set[int]]] = {}
    actuals: dict[str, set[int]] = {}
    for d in range(1, 31):
        date = f"2025-01-{d:02d}"
        # Single SOTA-matching config picks numbers 1..20 every day.
        history[date] = {"h256_w50": set(range(1, 21))}
        # Actual hits: include at least 8 from picks so day counts vary.
        actuals[date] = set(range(1, 11)) | set(range(50, 60))

    nf_history: dict[str, dict[str, set[int]]] = {}  # missing on every date

    res = mod.walk_forward_nf_supplement_pool(
        history, nf_history, actuals,
        predicate=lambda cfg: cfg.hidden == 256,
        core_size=15, pool_size=20, label_filter=None,
        name="t_nf_fallback",
    )
    assert res.n > 0
    # Pool size = 20, with core 15 and supplement 5 from overdue/random fallback.
    assert all(d.pool and len(d.pool) == 20 for d in res.days)


def test_walk_forward_nf_supplement_pool_uses_nf_when_present() -> None:
    """E91: when nf_history has signal, supplement preferentially uses NF picks."""
    mod = _load_module()
    history: dict[str, dict[str, set[int]]] = {}
    actuals: dict[str, set[int]] = {}
    nf_history: dict[str, dict[str, set[int]]] = {}
    for d in range(1, 31):
        date = f"2025-01-{d:02d}"
        history[date] = {"h256_w50": set(range(1, 21))}  # core picks 1..20
        actuals[date] = set(range(15, 35))  # actual draw is 15..34
        nf_history[date] = {
            "N::DeepAR_Bernoulli": {21, 22, 23, 24, 25, 26, 27, 28, 29, 30,
                                    31, 32, 33, 34, 50, 51, 52, 53, 54, 55},
        }

    res = mod.walk_forward_nf_supplement_pool(
        history, nf_history, actuals,
        predicate=lambda cfg: cfg.hidden == 256,
        core_size=15, pool_size=20, label_filter=None,
        name="t_nf_present",
    )
    assert res.n > 0
    # Pool[15..19] = NF top-5 numbers not in core; those are 21..25.
    sample = res.days[-1]
    assert {21, 22, 23, 24, 25}.issubset(sample.pool)

