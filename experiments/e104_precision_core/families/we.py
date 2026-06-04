#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E104 reference family: WeightedEnsemble quantile certainty.

This is the *candidate generator* the user asked about — picking high-certainty
numbers from the WE 9 quantiles.  A number is "certain" if it appears in many of
the 9 quantile rows (q_count high) and/or sits in a tight band (small q_span).

NOTE (E103): the WE quantiles are quantiles of the *order statistics*, so a high
q_count is largely a geometric artifact of where a number sits on the ladder.
We expect precision ≈ 0.25; this family is the honest baseline every other
family must beat.
"""

from __future__ import annotations

from experiments.e104_precision_core.harness import DayContext


def _we_q_ge(threshold: int):
    def sel(ctx: DayContext):
        return [n for n, info in ctx.we.items() if info["q_count"] >= threshold]

    return sel


def _we_mean_only(ctx: DayContext):
    return [n for n, info in ctx.we.items() if info["in_mean"]]


def _we_tight_band(min_count: int, max_span: float):
    def sel(ctx: DayContext):
        out = []
        for n, info in ctx.we.items():
            if info["q_count"] >= min_count and info["q_span"] is not None:
                if info["q_span"] <= max_span:
                    out.append(n)
        return out

    return sel


def get_configs():
    return [
        ("we_mean_only(ladder)", _we_mean_only),
        ("we_q_ge6", _we_q_ge(6)),
        ("we_q_ge7", _we_q_ge(7)),
        ("we_q_ge8", _we_q_ge(8)),
        ("we_q_ge9", _we_q_ge(9)),
        ("we_tight_c7_span0.3", _we_tight_band(7, 0.3)),
        ("we_tight_c8_span0.2", _we_tight_band(8, 0.2)),
    ]
