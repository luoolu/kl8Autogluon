#!/usr/bin/env python3
"""Method validity / reliability gate (E100).

Centralizes the decision of which prediction methods are *invalid* and should be
excluded from rankings and daily recommendations. A method is dead if either:

1. **Mechanism-degenerate** — it is built on a signal that collapses to a
   degenerate distribution on KL8's near-i.i.d. Bernoulli(0.25) targets, so it
   cannot carry an edge regardless of any single backtest window:
     - ``E97_ranked_seeds``            (empirically 0% — broken pool)
     - ``Sparse_*``                    (Croston/Theta/ETS/NPTS collapse, E90)
     - ``NF_DeepAR_Bernoulli``         (DeepAR std≈0.001 degenerate, E92)
     - ``DensityOpt_*sparse_npts_only*`` / ``*nf_deepar_only*``  (built on above)
     - ``DensityOpt_*recency_d*_pure*`` / ``DensityOpt_*freq_sel*`` (pure-stat < random, E86)

2. **Statistically dead** — with a *long* history (``n_days >= MIN_LONG_DAYS``)
   its bootstrap 95% CI upper bound on hit-rate is still below the 0.25 random
   baseline. This is a data-driven, future-proof rule (no frozen list): a method
   that reliably underperforms random over months is removed.

Short-history methods (``n_days < MIN_LONG_DAYS``) are never killed by statistics
alone — a few unlucky days are not evidence — only by mechanism.
"""

from __future__ import annotations

import re

BASELINE = 0.25
MIN_LONG_DAYS = 30  # history depth required before statistics can declare death

# Exact method names known to be broken/degenerate.
_MECHANISM_EXACT = frozenset(
    {
        "E97_ranked_seeds",
        "NF_DeepAR_Bernoulli",
    }
)

# Regex patterns for degenerate *families*.
_MECHANISM_PATTERNS = (
    re.compile(r"^Sparse_"),  # collapsed intermittent-demand (E90)
    re.compile(r"sparse_npts_only"),  # density pool on degenerate NPTS
    re.compile(r"nf_deepar_only"),  # density pool on degenerate DeepAR
    re.compile(r"recency_d\d+_pure"),  # pure recency-decay stat < random (E86)
    re.compile(r"_freq_sel\d+_a\d+"),  # pure freq-blend stat < random (E86)
)


def is_mechanism_dead(method: str) -> bool:
    """True if the method belongs to a known-degenerate family/name."""
    if method in _MECHANISM_EXACT:
        return True
    return any(p.search(method) for p in _MECHANISM_PATTERNS)


def is_dead(
    method: str,
    n_days: int = 0,
    ci_hi: float | None = None,
    baseline: float = BASELINE,
    min_long_days: int = MIN_LONG_DAYS,
) -> tuple[bool, str]:
    """Return ``(dead, reason)``.

    ``ci_hi`` is the bootstrap 95% upper bound on the method's hit-rate over its
    available history (pass ``None`` to skip the statistical test).
    """
    if is_mechanism_dead(method):
        return True, "mechanism-degenerate"
    if ci_hi is not None and n_days >= min_long_days and ci_hi < baseline:
        return True, f"statistically-dead (n={n_days}, CI_hi={ci_hi:.3f}<{baseline})"
    return False, ""
