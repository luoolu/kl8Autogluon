"""E152: regressions found by the audit of the downstream report scripts."""

from __future__ import annotations

import json
import sys
from math import comb
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Tools"))

import elite_strategy_headline as elite  # noqa: E402
import fallback_aliases  # noqa: E402
import guaranteed_pick_planner as gp  # noqa: E402
import high_density_pools as hdp  # noqa: E402
import method_diversity_audit as mda  # noqa: E402
import method_hit_tracker as mht  # noqa: E402
import pick_k_planner as pk  # noqa: E402
import pipeline_health as health  # noqa: E402
from ticket_overlap import any_hit_probability  # noqa: E402


def test_fallback_copy_window_is_exact():
    # The window opens before the names first appear (2026-05-20): until 2026-08-09
    # both names repeated the previous draw, then they copied SeasonalNaive.
    assert fallback_aliases.is_fallback_copy("AG_AutoETS_q0.2", "2026-05-20")
    assert fallback_aliases.is_fallback_copy("AG_AutoETS_q0.2", "2026-08-09")
    assert fallback_aliases.is_fallback_copy("AG_AutoETS_q0.2", "2026-08-10")
    assert fallback_aliases.is_fallback_copy(
        "AG_DynamicOptimizedTheta_q0.2", "2026-11-06"
    )
    assert not fallback_aliases.is_fallback_copy("AG_AutoETS_q0.2", "2026-11-07")
    assert not fallback_aliases.is_fallback_copy("AG_SeasonalNaive_q0.2", "2026-09-01")


def _stat(t, n, label="reliable+", hist=(1,)):
    return {"t": t, "n_days": n, "reliability": label, "_history_key": hist}


def test_fdr_gate_downgrades_a_chance_maximum():
    stats = {f"m{i}": _stat(0.0, 100, "neutral", (i,)) for i in range(99)}
    stats["lucky"] = _stat(2.0, 100, "reliable+", (999,))  # p ~ .024, q ~ 1
    out = mht.apply_fdr_gate(stats)
    assert out["lucky"]["reliability"] == "tentative+"
    assert out["lucky"]["fdr_q"] > 0.05
    assert "_history_key" not in out["lucky"]


def test_fdr_gate_keeps_a_real_signal_and_counts_aliases_once():
    stats = {f"m{i}": _stat(0.0, 100, "neutral", (i,)) for i in range(50)}
    stats["real"] = _stat(8.0, 100, "reliable+", (999,))
    stats["alias"] = _stat(8.0, 100, "reliable+", (999,))
    out = mht.apply_fdr_gate(stats)
    assert out["real"]["reliability"] == "reliable+"
    assert out["real"]["fdr_q"] == out["alias"]["fdr_q"] < 0.05


def test_optimal_picker_does_not_prove_what_fdr_rejects():
    import optimal_picker as op

    m = {"n_days": 150, "ci_lo": 0.255, "fdr_q": 0.8, "reliability": "tentative+"}
    assert op.proven_optimal([m], min_n=30)["proven"] is False


def test_optimal_picker_prepend_keeps_the_report(tmp_path):
    import optimal_picker as op

    source = Path(op.__file__).read_text()
    assert 'open(rp, "w").write(prepend_block(open(rp).read()' not in source
    assert op.prepend_block("BODY", "BANNER").count("BODY") == 1


def test_hypergeometric_tail_replaces_binomial_at_the_null():
    assert elite._binom_tail_ge(0.25, 12) == pytest.approx(1.0021e-4, rel=1e-3)
    row = elite._random_baseline_row(155)
    for cell in ("10.99", "3.26", "0.74", "0.12", "0.016"):
        assert cell in row


def test_diversity_p_any_uses_the_actual_pools():
    pools = [set(range(i * 12 + 1, i * 12 + 13)) for i in range(5)]
    assert mda.p_any_monte_carlo(pools, 0.5, n_draws=40_000) == pytest.approx(
        0.1972, abs=0.006
    )
    assert mda.p_any_monte_carlo([pools[0]] * 5, 0.5, n_draws=40_000) == pytest.approx(
        mda.p_rate_ge(12, 0.5), abs=0.004
    )


@pytest.mark.parametrize(
    ("size", "n", "rate"), [(12, 5, 0.5), (8, 5, 0.5), (10, 8, 0.5), (12, 5, 0.6)]
)
def test_disjoint_any_pool_probability_is_exact(size, n, rate):
    from math import ceil

    pools = [set(range(i * size + 1, i * size + size + 1)) for i in range(n)]
    assert hdp.p_any_disjoint(size, n, rate) == pytest.approx(
        any_hit_probability(pools, ceil(rate * size)), abs=1e-12
    )


def test_return_rate_is_the_measured_one():
    assert gp.RETURN_RATE == pytest.approx(0.575)
    src = "".join(
        p.read_text()
        for p in (ROOT / "Tools").glob("*.py")
        if p.name != "lstm_density_optimizer.py"
    )
    assert "返奖率 ~71%" not in src
    assert "返奖率 ≈ 71%" not in src


def test_pick_k_votes_count_identical_pools_once(tmp_path):
    day = tmp_path / "2026-01-01"
    day.mkdir()
    rows = [
        {"method": "a", "numbers": [1, 2]},
        {"method": "alias", "numbers": [2, 1]},
        {"method": "b", "numbers": [2, 3]},
    ]
    (day / "ALL_METHODS_PREDICTIONS.json").write_text(json.dumps({"predictions": rows}))
    assert pk.load_votes("2026-01-01", tmp_path) == {1: 1, 2: 2, 3: 1}


def test_health_flags_a_missing_previous_draw_snapshot(tmp_path):
    csv = tmp_path / "draws.csv"
    csv.write_text("issue,date\n1,2026-11-04\n2,2026-11-05\n")
    (tmp_path / "2026-11-04").mkdir()
    (tmp_path / "2026-11-04" / health.SNAPSHOT_FILE).write_text("{}")
    assert (
        health.missing_previous_draw_snapshot(tmp_path, "2026-11-06", csv)
        == "2026-11-05"
    )
    assert health.missing_previous_draw_snapshot(tmp_path, "2026-11-05", csv) is None


def test_binomial_comb_sanity():
    assert comb(80, 20) > 0 and np.isfinite(hdp.p_any_disjoint(20, 4, 0.5))
