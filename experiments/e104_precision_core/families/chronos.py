#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E104 family ``chronos`` — Chronos edge probe.

Baseline fact: ``chronos2_we_agree`` = 0.203 precision (significantly
ANTI-predictive); the legendary "Chronos2 0.265" from project memory does NOT
reproduce on this clean per-number precision metric.

This family decisively tests whether ANY Chronos framing beats 0.25:

  1. Chronos2SmallFineTuned own-certainty core (quality weight ~1.04) — the
     model with the highest AutoGluon quality weight. Its quantile_table
     q_count is the per-number certainty signal. We take the high-q_count
     numbers restricted to the WE candidate union.
  2. Chronos2 central-quantile bands — pick numbers appearing in the central
     {0.4,0.5,0.6} quantile rows (where a real edge, if any, would concentrate).
  3. Chronos ∩ cross-model consensus — Chronos pick AND >=K other models agree.
  4. Chronos2 vs Chronos2SmallFineTuned mutual agreement (the two Chronos
     variants intersect).

Honest expectation: KL8 is i.i.d. Bernoulli(0.25); Chronos baselines already
showed ANTI-predictive behaviour. We expect ~0.25 or below.
"""

from __future__ import annotations

from experiments.e104_precision_core.families.all_baseline import (
    _top_k_in_union,
    _we_union,
)
from experiments.e104_precision_core.harness import DayContext, cross_model_count

CHRONOS_SMFT = "Chronos2SmallFineTuned"
CHRONOS2 = "Chronos2"
CENTRAL_Q = ("0.4", "0.5", "0.6")


# ---- 1. Chronos2SmallFineTuned own-certainty core (top-q_count in WE union) ----
def _smft_certainty_core(k: int):
    def sel(ctx: DayContext):
        tbl = ctx.model_table(CHRONOS_SMFT)
        scores = {n: tbl[n]["q_count"] for n in range(1, 81)}
        return _top_k_in_union(scores, _we_union(ctx), k, reverse=True)

    return sel


# ---- 2. Chronos2 central-quantile band (numbers in central rows, in WE union) ----
def _c2_central_band(min_central_rows: int):
    """Numbers that appear in >= min_central_rows of Chronos2's {0.4,0.5,0.6}
    quantile sets AND are within the WE candidate union."""

    def sel(ctx: DayContext):
        block = ctx.pred_raw.get(CHRONOS2, {})
        from collections import Counter

        cnt: Counter = Counter()
        for q in CENTRAL_Q:
            for n in block.get(q, {}).get("set", set()):
                cnt[n] += 1
        union = _we_union(ctx)
        return [n for n, c in cnt.items() if c >= min_central_rows and n in union]

    return sel


# ---- 3. Chronos ∩ cross-model consensus ----
def _chronos_consensus(model: str, quantile: str, ge: int):
    """Chronos `model` picks the number in its `quantile` row AND >= ge OTHER
    models (excl. WE) place it in their `quantile` row."""

    def sel(ctx: DayContext):
        cset = ctx.pred_raw.get(model, {}).get(quantile, {}).get("set", set())
        cm = cross_model_count(ctx.pred_raw, quantile, weighted=False)
        # cross_model_count includes `model` itself; require ge OTHERS agreeing
        return [n for n in cset if (cm.get(n, 0) - 1) >= ge]

    return sel


# ---- 4. Chronos2 ∩ Chronos2SmallFineTuned mutual agreement (mean row) ----
def _two_chronos_agree(quantile: str):
    def sel(ctx: DayContext):
        a = ctx.pred_raw.get(CHRONOS2, {}).get(quantile, {}).get("set", set())
        b = ctx.pred_raw.get(CHRONOS_SMFT, {}).get(quantile, {}).get("set", set())
        return list(a & b)

    return sel


def get_configs():
    return [
        # 1. SmallFineTuned own-certainty cores (highest-quality Chronos model)
        ("chronos_smft_qcount_k8", _smft_certainty_core(8)),
        ("chronos_smft_qcount_k12", _smft_certainty_core(12)),
        # 2. Chronos2 central-quantile bands
        ("chronos_c2_central_ge2", _c2_central_band(2)),
        ("chronos_c2_central_ge3", _c2_central_band(3)),
        # 3. Chronos ∩ cross-model consensus (>=3 other models agree on mean row)
        ("chronos_c2_consensus_mean_ge3", _chronos_consensus(CHRONOS2, "mean", 3)),
        (
            "chronos_smft_consensus_mean_ge3",
            _chronos_consensus(CHRONOS_SMFT, "mean", 3),
        ),
        # 4. Two-Chronos mutual agreement
        ("chronos_pair_agree_mean", _two_chronos_agree("mean")),
        ("chronos_pair_agree_0.5", _two_chronos_agree("0.5")),
    ]
