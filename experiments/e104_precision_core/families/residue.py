#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E104 residue-class family (除k 余数类) — STRESS TEST of the baseline lead
``residue_mod7_hot=0.269`` (p .044, ci_lo .247 nominal).

The baseline 29-config sweep flagged ``residue_mod7_hot_k10`` as a nominal lead
(precision 0.269, p .044), but NOTHING survived BH-FDR(q=0.05).  This family asks
the honest question: is mod7 a real edge, or 1-of-8 multiple-testing noise?

Strategy: keep ONLY numbers inside the WE candidate band-union (so we are
genuinely picking from the WE quantiles), then rank by the residue-class
"hotness" of each number (recent appearance rate of its residue class mod k,
observed/expected from features.residue_class_freq).

Configs (8 total — capped to avoid inflating multiple comparisons):
  1. residue_mod7_hot_w20_k8    — short window, tighter pool (replicate-ish)
  2. residue_mod7_hot_w30_k10   — exact baseline replication
  3. residue_mod7_hot_w50_k10   — long window (is the "edge" window-robust?)
  4. residue_mod7_hot_w30_k6    — smallest pool (does the edge concentrate?)
  5. residue_mod7_hot_w30_k12   — wider pool (does the edge dilute toward 0.25?)
  6. residue_mod7_cold_w30_k10  — COLD direction (sign check; should be <=0.25)
  7. residue_mod7and9_hot_k8    — pairwise: hot in BOTH mod7 AND mod9 classes
  8. residue_mod5and7_hot_k8    — pairwise: hot in BOTH mod5 AND mod7 classes

If mod7 were a genuine signal it should (a) survive across windows {20,30,50},
(b) strengthen as the pool tightens (k6 > k10 > k12), and (c) its cold mirror
should fall below 0.25.  A 1-of-8 fluke will fail all three.
"""

from __future__ import annotations

from experiments.e104_precision_core import features as F
from experiments.e104_precision_core.harness import DayContext
from experiments.e104_precision_core.families.all_baseline import (
    _we_union,
    _top_k_in_union,
)


def _residue_hot(k_mod: int, k: int, window: int, cold: bool = False):
    """Rank WE-union numbers by residue-class hotness (mod k_mod) over `window`."""

    def sel(ctx: DayContext):
        scores = F.residue_class_freq(ctx.hist_sets, k_mod, window)
        return _top_k_in_union(scores, _we_union(ctx), k, reverse=not cold)

    return sel


def _residue_pair_hot(mod_a: int, mod_b: int, k: int, window: int = 30):
    """Pairwise residue combo: score = product of two residue-class hotness
    signals (a number is picked only if BOTH its mod_a and mod_b classes are
    running hot).  Still restricted to the WE candidate union."""

    def sel(ctx: DayContext):
        sa = F.residue_class_freq(ctx.hist_sets, mod_a, window)
        sb = F.residue_class_freq(ctx.hist_sets, mod_b, window)
        scores = {n: sa.get(n, 0.0) * sb.get(n, 0.0) for n in range(1, 81)}
        return _top_k_in_union(scores, _we_union(ctx), k, reverse=True)

    return sel


def get_configs():
    return [
        ("residue_mod7_hot_w20_k8", _residue_hot(7, 8, 20)),
        ("residue_mod7_hot_w30_k10", _residue_hot(7, 10, 30)),
        ("residue_mod7_hot_w50_k10", _residue_hot(7, 10, 50)),
        ("residue_mod7_hot_w30_k6", _residue_hot(7, 6, 30)),
        ("residue_mod7_hot_w30_k12", _residue_hot(7, 12, 30)),
        ("residue_mod7_cold_w30_k10", _residue_hot(7, 10, 30, cold=True)),
        ("residue_mod7and9_hot_k8", _residue_pair_hot(7, 9, 8)),
        ("residue_mod5and7_hot_k8", _residue_pair_hot(5, 7, 8)),
    ]
