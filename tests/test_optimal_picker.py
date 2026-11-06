"""Tests for Tools/optimal_picker determination logic."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "Tools"))

from optimal_picker import (  # noqa: E402
    _merge_methods,
    banner,
    best_available_short,
    build_optimal_md,
    determine,
    prepend_block,
    proven_optimal,
)

_TOP = [
    # long-horizon AG: CI_lo > 0.25 -> proven
    {
        "method": "AG_Chronos2_q0.4",
        "category": "AG",
        "n_days": 136,
        "hit_rate": 0.265,
        "ci_lo": 0.2515,
        "fdr_q": 0.01,
        "ci_hi": 0.2794,
        "dead": False,
    },
    {
        "method": "AG_Chronos2_q0.6",
        "category": "AG",
        "n_days": 136,
        "hit_rate": 0.264,
        "ci_lo": 0.2507,
        "fdr_q": 0.01,
        "ci_hi": 0.2776,
        "dead": False,
    },
    # long-horizon but below bar
    {
        "method": "AG_DeepAR_q0.1",
        "category": "AG",
        "n_days": 135,
        "hit_rate": 0.261,
        "ci_lo": 0.2496,
        "ci_hi": 0.2733,
        "dead": False,
    },
    # short-horizon density: high point, CI includes random -> unproven
    {
        "method": "lstm_h256w50_core15_cold5",
        "category": "DensityOpt",
        "n_days": 10,
        "hit_rate": 0.30,
        "ci_lo": 0.245,
        "ci_hi": 0.35,
        "dead": False,
    },
    {
        "method": "lstm_core17_cold5_22",
        "category": "DensityOpt",
        "n_days": 9,
        "hit_rate": 0.30,
        "ci_lo": 0.2727,
        "ci_hi": 0.3636,
        "dead": False,
    },
    # a dead method that would otherwise top short-horizon
    {
        "method": "Sparse_Theta_s10",
        "category": "Sparse",
        "n_days": 20,
        "hit_rate": 0.31,
        "ci_lo": 0.30,
        "ci_hi": 0.33,
        "dead": True,
        "dead_reason": "mechanism collapse",
    },
]


def test_proven_optimal_picks_highest_ci_lo_long_and_flags_proven():
    p = proven_optimal(_TOP)
    assert p["method"] == "AG_Chronos2_q0.4"
    assert p["proven"] is True


def test_proven_optimal_marks_unproven_when_below_bar():
    sub = [m for m in _TOP if m["method"] in ("AG_DeepAR_q0.1",)]
    p = proven_optimal(sub)
    assert p["method"] == "AG_DeepAR_q0.1"
    assert p["proven"] is False


def test_proven_optimal_excludes_short_and_dead():
    # only short + dead present -> none qualify as long-horizon
    sub = [m for m in _TOP if m["n_days"] < 30]
    assert proven_optimal(sub) is None


def test_best_available_short_skips_dead_and_picks_highest_ci_lo():
    s = best_available_short(_TOP)
    # core17_cold5_22 has ci_lo 0.2727 > h256 0.245; Sparse is dead+n=20 (in-range) but excluded
    assert s["method"] == "lstm_core17_cold5_22"
    assert s["method"] != "Sparse_Theta_s10"


def test_determine_assembles_all_fields():
    det = determine(
        {
            "date": "2026-05-30",
            "eval_days": 137,
            "total_methods": 503,
            "top_methods": _TOP,
            "multi_ticket": {"labels": ["AG", "NF", "LSTM"], "union": [1, 2, 3]},
        }
    )
    assert det["hit_rate_optimal"]["method"] == "AG_Chronos2_q0.4"
    assert det["short_horizon_best"]["method"] == "lstm_core17_cold5_22"
    assert det["n_proven"] == 2  # two AG_Chronos2 above bar
    assert det["multi_ticket"]["union"] == [1, 2, 3]


def test_build_optimal_md_has_markers_and_honest_labels():
    det = determine(
        {
            "date": "2026-05-30",
            "eval_days": 137,
            "total_methods": 503,
            "top_methods": _TOP,
            "multi_ticket": {"labels": ["AG", "NF", "LSTM"], "union": [1, 2, 3]},
        }
    )
    md = build_optimal_md(det)
    assert "OPTIMAL-PICKER-BEGIN" in md and "OPTIMAL-PICKER-END" in md
    assert "AG_Chronos2_q0.4" in md
    assert "通过多重校正" in md  # proven branch (E152: FDR-gated wording)
    assert "57.5%" in md and "71%" not in md


def test_banner_is_compact_and_marked():
    det = determine(
        {
            "date": "2026-05-30",
            "eval_days": 137,
            "total_methods": 503,
            "top_methods": _TOP,
        }
    )
    b = banner(det)
    assert b.startswith("<!-- OPTIMAL-PICKER-BEGIN -->")
    assert b.rstrip().endswith("<!-- OPTIMAL-PICKER-END -->")
    assert "最优选号器" in b


def test_prepend_block_idempotent():
    base = "# Report\n\nbody"
    b1 = banner(determine({"date": "d1", "top_methods": _TOP}))
    once = prepend_block(base, b1)
    twice = prepend_block(once, banner(determine({"date": "d2", "top_methods": _TOP})))
    assert twice.count("OPTIMAL-PICKER-BEGIN") == 1
    assert "d2" in twice and "d1" not in twice
    assert "body" in twice


# ── real method_stats.json layout: AG proven cluster lives in reliable_methods,
#    top_methods is the short-horizon (n≈12) display family only. ──────────────
_REAL_TOP = [
    {
        "method": "xLSTM_h256_w10",
        "n_days": 12,
        "hit_rate": 0.296,
        "ci_lo": 0.2542,
        "ci_hi": 0.3375,
        "dead": False,
    },
    {
        "method": "DensityOpt_lstm_blk10_sel28_overdue7_35",
        "n_days": 12,
        "hit_rate": 0.274,
        "ci_lo": 0.2595,
        "ci_hi": 0.2882,
        "dead": False,
    },
]
_REAL_RELIABLE = [
    # overlap with top_methods — identical stats, must dedup losslessly
    {
        "method": "xLSTM_h256_w10",
        "n_days": 12,
        "hit_rate": 0.296,
        "ci_lo": 0.2542,
        "ci_hi": 0.3375,
        "dead": False,
    },
    {
        "method": "DensityOpt_lstm_blk10_sel28_overdue7_35",
        "n_days": 12,
        "hit_rate": 0.274,
        "ci_lo": 0.2595,
        "ci_hi": 0.2882,
        "dead": False,
    },
    # the only long-horizon proven cluster — lives ONLY here, not in top_methods
    {
        "method": "AG_Chronos2_q0.4",
        "n_days": 139,
        "hit_rate": 0.266,
        "ci_lo": 0.2521,
        "fdr_q": 0.02,
        "ci_hi": 0.2806,
        "dead": False,
    },
    {
        "method": "AG_Chronos2_q0.8",
        "n_days": 139,
        "hit_rate": 0.266,
        "ci_lo": 0.2514,
        "fdr_q": 0.02,
        "ci_hi": 0.2802,
        "dead": False,
    },
]


def test_determine_surfaces_ag_proven_from_reliable_methods():
    """Regression: AG_Chronos2 (n=139, CI_lo>0.25) is in reliable_methods only.

    Before the top∪reliable merge, determine() read top_methods alone (all n≈12)
    and returned hit_rate_optimal=None, silently dropping the sole proven edge.
    """
    det = determine(
        {
            "date": "2026-06-01",
            "eval_days": 139,
            "total_methods": 87,
            "top_methods": _REAL_TOP,
            "reliable_methods": _REAL_RELIABLE,
        }
    )
    hr = det["hit_rate_optimal"]
    assert hr is not None, "proven AG cluster must surface from reliable_methods"
    assert hr["method"] == "AG_Chronos2_q0.4"  # highest CI_lo among long-horizon
    assert hr["proven"] is True
    assert det["n_proven"] == 2  # both AG_Chronos2 quantiles clear 0.25
    # short-horizon best still comes from the density family
    assert (
        det["short_horizon_best"]["method"] == "DensityOpt_lstm_blk10_sel28_overdue7_35"
    )


def test_merge_methods_dedups_overlap_and_appends_long_horizon():
    merged = _merge_methods(_REAL_TOP, _REAL_RELIABLE)
    names = [m["method"] for m in merged]
    # 2 shared (deduped) + 2 AG-only = 4 unique
    assert len(merged) == 4
    assert names.count("xLSTM_h256_w10") == 1
    assert "AG_Chronos2_q0.4" in names and "AG_Chronos2_q0.8" in names
    # first-wins keeps the top_methods copy for overlaps (identical stats here)
    xl = next(m for m in merged if m["method"] == "xLSTM_h256_w10")
    assert xl["n_days"] == 12


def test_build_optimal_md_renders_real_multi_ticket_schema():
    det = determine(
        {
            "date": "2026-06-01",
            "top_methods": _REAL_TOP,
            "reliable_methods": _REAL_RELIABLE,
            "multi_ticket": {
                "tickets": [
                    {"method": "xLSTM_h256_w10", "numbers": [4, 7, 12]},
                    {
                        "method": "DensityOpt_lstm_h256w50_core15_cold5",
                        "numbers": [4, 13],
                    },
                    {"method": "LSTM_cov_h128_w30", "numbers": [4, 7, 11]},
                ],
                "union": [4, 7, 11, 12, 13],
                "union_size": 33,
                "backtest": "best-of-3≈6.9/20",
            },
        }
    )
    md = build_optimal_md(det)
    # method names rendered (not raw ticket dicts), with union_size + backtest
    assert (
        "xLSTM_h256_w10 + DensityOpt_lstm_h256w50_core15_cold5 + LSTM_cov_h128_w30"
        in md
    )
    assert "并集池 (33 号)" in md
    assert "best-of-3≈6.9/20" in md
    assert "'numbers'" not in md  # no raw dict dumped
