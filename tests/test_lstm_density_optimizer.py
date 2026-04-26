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
