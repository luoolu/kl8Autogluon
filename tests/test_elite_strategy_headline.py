from __future__ import annotations

import importlib.util
import json
from math import comb
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = REPO_ROOT / "Tools" / "elite_strategy_headline.py"


def _load_module():
    spec = importlib.util.spec_from_file_location(
        "elite_strategy_headline", MODULE_PATH
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _write_density(path: Path, candidates: dict[str, list[int]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"today_candidates": {k: {"pool": v} for k, v in candidates.items()}}
    path.write_text(json.dumps(payload), encoding="utf-8")


def _write_elite_json(path: Path, pool: list[int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"v23": {"pool_a_main": pool}}), encoding="utf-8")


def _install_fixture_tree(tmp_path: Path, monkeypatch, mod):
    root = tmp_path / "repo"
    forecast_root = root / "Forecasted" / "kl8"
    data_dir = root / "Data"
    data_dir.mkdir(parents=True)
    rows = ["issue,date," + ",".join(f"num_{i}" for i in range(1, 21))]
    for day in range(1, 10):
        nums = range(day, day + 20)
        rows.append(
            f"20260{day:02d},2026-05-{day:02d}," + ",".join(str(n) for n in nums)
        )
    (data_dir / "kl8_data.csv").write_text(
        "\n".join(rows) + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(mod, "PROJECT_ROOT", root)
    monkeypatch.setattr(mod, "FORECAST_ROOT", forecast_root)
    return forecast_root


def _v24_candidates(mod, *, top5: list[int] | None = None) -> dict[str, list[int]]:
    pools: dict[str, list[int]] = {}
    for key in mod.V24_LSTM_KEYS:
        pools[key] = list(range(1, 21))
    pools["top5_vote20"] = top5 or list(range(11, 31))
    return pools


def test_build_v24_pools_uses_lstm_consensus_and_top5_pool(
    tmp_path, monkeypatch
) -> None:
    mod = _load_module()
    forecast_root = _install_fixture_tree(tmp_path, monkeypatch, mod)

    for day in range(1, 10):
        _write_density(
            forecast_root / f"2026-05-{day:02d}" / "lstm_density_optimizer.json",
            _v24_candidates(mod, top5=list(range(11, 31))),
        )
    _write_elite_json(
        forecast_root / "2026-05-08" / "elite_headline.json",
        list(range(61, 81)),
    )
    _write_elite_json(
        forecast_root / "2026-05-09" / "elite_headline.json",
        list(range(61, 81)),
    )
    _write_density(
        forecast_root / "2026-05-20" / "lstm_density_optimizer.json",
        _v24_candidates(mod, top5=list(range(11, 31))),
    )

    pools = mod.build_v24_pools("2026-05-20")

    assert pools is not None
    assert pools["pool_a_main"] == list(range(1, 21))
    assert pools["pool_b_hedge"] == list(range(11, 31))
    assert pools["pool_c_consensus"] == list(range(11, 21))
    assert pools["union_size"] == 30
    assert pools["pool_a_votes"][11] == len(mod.V24_LSTM_KEYS)
    assert pools["n_eval_days"] == 2
    assert pools["backtest"]["A_consensus"]["n"] == 2
    assert pools["backtest"]["v23_anti_overfit"]["n"] == 2
    assert pools["backtest"]["v23_anti_overfit"]["hits"] == [0, 0]


def test_default_recommendation_renders_v24_headline(tmp_path, monkeypatch) -> None:
    mod = _load_module()
    forecast_root = _install_fixture_tree(tmp_path, monkeypatch, mod)
    today_pools = _v24_candidates(mod, top5=list(range(11, 31)))
    _write_density(
        forecast_root / "2026-05-20" / "lstm_density_optimizer.json",
        today_pools,
    )
    elite = {"top5_vote20": {"weight": 2.0, "max_rate": 50.0}}

    rec = mod.build_recommendation("2026-05-20", elite, today_pools)
    md = mod.render_headline_md(rec)

    assert rec["version"] == "2.4"
    assert rec["mode_requested"] == "v2.4"
    assert "KL8 v2.4 头版推荐" in md
    assert "v2.3 anti-overfit 不再作为默认" in md
    assert "Elite Strategy Consensus (v2.3 anti-overfit 过滤)" not in md


def _render_v24_with_backtest_mean(tmp_path, monkeypatch, mean: float) -> str:
    mod = _load_module()
    forecast_root = _install_fixture_tree(tmp_path, monkeypatch, mod)
    today_pools = _v24_candidates(mod, top5=list(range(11, 31)))
    _write_density(
        forecast_root / "2026-05-20" / "lstm_density_optimizer.json",
        today_pools,
    )
    elite = {"top5_vote20": {"weight": 2.0, "max_rate": 50.0}}
    rec = mod.build_recommendation("2026-05-20", elite, today_pools)
    assert rec["version"] == "2.4"
    rec["layered"]["backtest"] = {
        "A_consensus": {
            "n": 159,
            "mean": mean,
            "ge8": 10,
            "ge9": 6,
            "ge10": 1,
            "max": 10,
        }
    }
    return mod.render_headline_md(rec)


def test_p_ge12_note_is_the_exact_hypergeometric_whatever_the_backtest_mean(
    tmp_path, monkeypatch
) -> None:
    """The note used Binomial(20, backtest mean / 20): a 5.14 mean printed
    "实证单号命中率约 25.7% ... 0.122% ... 823 天". The draw takes exactly 20 of
    80, so the value is hypergeometric and the same for every 20-number pool."""
    exact = sum(comb(20, k) * comb(60, 20 - k) for k in range(12, 21)) / comb(80, 20)
    assert exact == pytest.approx(1.0021e-4, rel=1e-3)
    assert round(1 / exact) == 9979

    notes = set()
    for mean in (5.14, 6.0):
        md = _render_v24_with_backtest_mean(tmp_path / str(mean), monkeypatch, mean)
        note = next(
            line for line in md.splitlines() if line.startswith("- **P(≥12) 精确值**")
        )
        notes.add(note)
        assert "P(≥12) = 0.0100% (超几何)" in note
        assert "平均约 9979 期 1 次" in note
        for stale in ("实证单号命中率", "25.7%", "0.122%", "823"):
            assert stale not in md
    assert len(notes) == 1  # independent of the backtest mean


def test_single_day_50pct_table_is_labelled_as_a_post_hoc_filter(
    tmp_path, monkeypatch
) -> None:
    md = _render_v24_with_backtest_mean(tmp_path, monkeypatch, 5.14)
    assert "## 📜 历史单日曾 ≥50% 的策略 (事后筛选, 不代表稳定性)" in md
    assert "Elite 策略 (历史曾" not in md
    assert "支撑信号层" not in md
    table = md.split("## 📜 历史单日曾 ≥50% 的策略")[1].split("\n## ")[0]
    assert "`top5_vote20` | 50.0% |" in table
    for word in ("可靠", "稳健", "reliable"):
        assert word not in table
