#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Dynamic probability updates using simple Beta-Bernoulli decay."""

from __future__ import annotations


def update_beta_probs(
    prior: dict[int, tuple[float, float]],
    actual_set: set[int],
    decay: float = 0.95,
) -> tuple[dict[int, float], dict[int, tuple[float, float]]]:
    """Update per-number Beta priors with exponential decay.

    Returns a dict of posterior means and the updated priors.
    """
    probs: dict[int, float] = {}
    new_prior: dict[int, tuple[float, float]] = {}
    for num, (alpha, beta) in prior.items():
        alpha = float(alpha) * decay
        beta = float(beta) * decay
        if num in actual_set:
            alpha += 1.0
        else:
            beta += 1.0
        total = alpha + beta
        probs[num] = alpha / total if total > 0 else 0.0
        new_prior[num] = (alpha, beta)
    return probs, new_prior
