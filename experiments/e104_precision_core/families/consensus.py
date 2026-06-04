#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E104 family: cross-model 共识 (consensus) — honest re-test of precision_selector.

``Tools/precision_selector.py`` historically claimed ``CM_q0.8_ge7 = 34.7%``
precision, but that figure was computed IN-SAMPLE (the same days used to tune the
threshold).  E100/E101 warn that such per-config leads regress to ~0.25 on clean
walk-forward.  Here we re-test the consensus signal with the leakage-free harness:
how many of the 10 non-WE models place each number in a given quantile row?

We sweep quantiles {mean, 0.5, 0.8} x thresholds {4,5,6,7}, weighted vs
unweighted (model quality weight), at most 8 configs.  ``cross_model_count``
already excludes WeightedEnsemble.

Pool-size note: a raw ge>=7 consensus can yield tiny/empty pools on some days.
Days with empty pools are naturally skipped by the harness (0/0).  We report
active_days + avg_pool so low-power configs are visible.

Honest expectation (KL8 ~ i.i.d. Bernoulli(0.25)): the 34.7% in-sample claim
should NOT reproduce; we expect ci_lo <= 0.25.
"""

from __future__ import annotations

from experiments.e104_precision_core.harness import DayContext, cross_model_count


def _consensus(quantile: str, ge: int, weighted: bool):
    def sel(ctx: DayContext):
        c = cross_model_count(ctx.pred_raw, quantile, weighted=weighted)
        return [n for n, v in c.items() if v >= ge]

    return sel


def get_configs():
    # 8 configs total (multiple-comparison budget). Two families:
    #  (A) unweighted consensus on mean/0.5/0.8 at the claimed-style threshold 7
    #      plus a relaxed threshold to recover pool size — directly re-tests the
    #      precision_selector CM_q0.8_ge7 claim and its neighbours.
    #  (B) weighted variants of the two most policy-relevant rows.
    cfgs = [
        # --- the headline claim and its direct neighbours (unweighted) ---
        ("consensus_q0.8_ge7_uw", _consensus("0.8", 7, False)),  # == CM_q0.8_ge7
        ("consensus_q0.8_ge6_uw", _consensus("0.8", 6, False)),
        ("consensus_q0.8_ge5_uw", _consensus("0.8", 5, False)),
        # --- central rows (unweighted) ---
        ("consensus_mean_ge6_uw", _consensus("mean", 6, False)),
        ("consensus_mean_ge4_uw", _consensus("mean", 4, False)),
        ("consensus_q0.5_ge7_uw", _consensus("0.5", 7, False)),
        # --- quality-weighted variants of the two most relevant rows ---
        ("consensus_q0.8_ge7_w", _consensus("0.8", 7, True)),
        ("consensus_mean_ge6_w", _consensus("mean", 6, True)),
    ]
    return cfgs
