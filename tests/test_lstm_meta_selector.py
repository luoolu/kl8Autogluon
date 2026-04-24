from __future__ import annotations

import importlib.util
from pathlib import Path


def _load_module():
    module_path = Path(__file__).resolve().parents[1] / "Tools" / "lstm_meta_selector.py"
    spec = importlib.util.spec_from_file_location("lstm_meta_selector", module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _day(entries: list[tuple[str, int]]) -> dict:
    return {
        "lstm": [{"config": cfg, "hits": hits} for cfg, hits in entries],
        "xlstm": [],
        "has_xlstm": False,
    }


def test_parse_config_accepts_whitespace() -> None:
    mod = _load_module()

    parsed = mod.parse_lstm_config("  h256_w50 ")

    assert parsed.hidden == 256
    assert parsed.window == 50
    assert parsed.label == "h256_w50"


def test_family_walk_forward_selects_from_past_only() -> None:
    mod = _load_module()
    day_summary = {
        "2026-04-01": _day([("h128_w5", 4), ("h256_w5", 8), ("h512_w5", 5)]),
        "2026-04-02": _day([("h128_w5", 5), ("h256_w5", 9), ("h512_w5", 4)]),
        "2026-04-03": _day([("h128_w5", 4), ("h256_w5", 8), ("h512_w5", 5)]),
        # Evaluation starts here. The selector must choose h=256 using only the
        # first three days, then score today's h=256 hit.
        "2026-04-04": _day([("h128_w5", 10), ("h256_w5", 7), ("h512_w5", 5)]),
        "2026-04-05": _day([("h128_w5", 10), ("h256_w5", 6), ("h512_w5", 4)]),
    }

    result = mod.evaluate_family_selector(
        day_summary,
        dimension="hidden",
        top_k=1,
        min_history_days=3,
    )

    assert result.n == 2
    assert [d.picked for d in result.days] == [[256], [256]]
    assert [d.max_hits for d in result.days] == [7, 6]
    assert result.p_ge8 == 0.0


def test_select_top_configs_requires_today_prediction_and_min_history() -> None:
    mod = _load_module()
    config_stats = {
        "h128_w5": {"n": 12, "ge8_rate": 0.25, "mean": 5.4},
        "h256_w5": {"n": 12, "ge8_rate": 0.25, "mean": 5.9},
        "h512_w5": {"n": 2, "ge8_rate": 1.0, "mean": 8.0},
        "h1024_w5": {"n": 12, "ge8_rate": 0.10, "mean": 6.5},
    }
    today_preds = [
        ("h128_w5", {1, 2, 3}),
        ("h256_w5", {4, 5, 6}),
        ("h512_w5", {7, 8, 9}),
    ]

    selected = mod.select_top_configs(config_stats, today_preds, k=2, min_history=3)

    assert [s.label for s in selected] == ["h256_w5", "h128_w5"]


def test_fused_number_pool_prioritizes_cross_family_agreement() -> None:
    mod = _load_module()
    today_lstm = [
        ("h256_w50", {1, 2, 3, 4, 5}),
        ("h512_w15", {1, 2, 6, 7, 8}),
        ("h1024_w5", {1, 9, 10, 11, 12}),
    ]
    today_xlstm = [
        ("h128_w30", {1, 2, 30, 31, 32}),
        ("h1024_w30", {1, 33, 34, 35, 36}),
    ]
    high_prob_scores = {1: 99.0, 2: 60.0, 20: 98.0}

    ranked = mod.rank_number_pool(
        today_lstm=today_lstm,
        top_config_labels=["h256_w50", "h512_w15"],
        short_window_labels=["h1024_w5"],
        today_xlstm=today_xlstm,
        high_prob_scores=high_prob_scores,
    )

    assert ranked[0].number == 1
    assert ranked[0].lstm_top_votes == 2
    assert ranked[0].short_votes == 1
    assert ranked[0].xlstm_votes == 2
    assert 20 not in [r.number for r in ranked[:3]]


def test_pool_slices_are_sorted_numbers() -> None:
    mod = _load_module()
    ranked = [
        mod.NumberRank(number=7, score=5.0),
        mod.NumberRank(number=3, score=4.0),
        mod.NumberRank(number=11, score=3.0),
    ]

    assert mod.pool_slice(ranked, 2) == [3, 7]


def test_parse_config_accepts_e57_expanded_grid() -> None:
    """E57 (2026-04-24) expansion adds hidden {192, 384, 768} and windows {3, 7, 8, 12}.

    Tracker labels for the new configs must parse identically to legacy labels so
    meta-selector, lstm_family_tracker, and number pools all accept them without
    code changes.
    """
    mod = _load_module()

    for label, hidden, window in (
        ("h192_w3", 192, 3),
        ("h384_w7", 384, 7),
        ("h768_w8", 768, 8),
        ("h256_w12", 256, 12),
        ("h1024_w3", 1024, 3),
    ):
        parsed = mod.parse_lstm_config(label)
        assert parsed.hidden == hidden, label
        assert parsed.window == window, label
        assert parsed.label == label


def test_window_filter_picks_new_short_windows() -> None:
    """E57 short-window tail pool must include {3, 7, 8} as w<=10."""
    mod = _load_module()
    today_preds = [
        ("h256_w3", {1}),
        ("h256_w7", {2}),
        ("h256_w8", {3}),
        ("h256_w12", {4}),   # above w<=10 cutoff
        ("h256_w50", {5}),
    ]

    labels = mod.labels_with_window_at_most(today_preds, 10)

    assert "h256_w3" in labels
    assert "h256_w7" in labels
    assert "h256_w8" in labels
    assert "h256_w12" not in labels
    assert "h256_w50" not in labels


def test_select_top_configs_respects_min_history_for_new_configs() -> None:
    """New E57 configs (n<15 days tracked) must be filterable via min_history gate."""
    mod = _load_module()
    config_stats = {
        "h256_w50": {"n": 20, "ge8_rate": 0.15, "mean": 5.5},
        "h192_w7":  {"n": 3,  "ge8_rate": 0.67, "mean": 7.5},   # new & tiny-n — suspicious
        "h768_w12": {"n": 14, "ge8_rate": 0.29, "mean": 6.0},   # new & below gate
    }
    today_preds = [
        ("h256_w50", {1, 2}),
        ("h192_w7", {3, 4}),
        ("h768_w12", {5, 6}),
    ]

    selected_gated = mod.select_top_configs(config_stats, today_preds, k=5, min_history=15)
    selected_ungated = mod.select_top_configs(config_stats, today_preds, k=5, min_history=3)

    assert [s.label for s in selected_gated] == ["h256_w50"]
    assert [s.label for s in selected_ungated] == ["h192_w7", "h768_w12", "h256_w50"]
