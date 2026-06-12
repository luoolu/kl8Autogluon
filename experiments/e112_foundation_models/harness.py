#!/usr/bin/env python3
"""E112 — no-leakage walk-forward harness for time-series *foundation models*.

User (2026-06-12): research & experiment with the latest SOTA forecasters
(TiRex / TimesFM 2.0 / Moirai-MoE) and test whether any improves KL8 prediction
quality over the i.i.d. Bernoulli(0.25) floor confirmed by E100-E111.

This module is **pure / model-agnostic / no GPU deps** so it can be unit-tested
in the production venv.  Foundation-model inference runs in an *isolated* venv
(adapters under this dir) and writes per-target score vectors; this harness then
scores them with a strict no-leakage contract and a pre-registered honest
verdict (bootstrap 95% CI lower bound must clear 0.25 — never a soft "edge").

Design contract (leakage is structurally impossible):
  * Numbers are 1..80; each draw picks DRAW_SIZE=20 of them.
  * For a target at position ``t`` (0-based into the oldest-first draw list), the
    only data a model may see is ``draws[:t]`` — :func:`walk_forward_plan` hands
    each adapter exactly that exclusive context end, so a target's own row can
    never enter its context.
  * A model emits 80 scores; the size-20 pool is the top-20 (deterministic
    index tie-break); hits = |pool ∩ actual|; per-target rate = hits / 20.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

N_NUMBERS = 80
DRAW_SIZE = 20
BASELINE = DRAW_SIZE / N_NUMBERS  # 0.25 — exact marginal P(number drawn)
_BOOT_SEED = 20260612  # deterministic bootstrap (reproducibility, cf. E58)


def build_onehot_matrix(draws: list) -> np.ndarray:
    """``(T, 80)`` float32 one-hot matrix; row ``t`` has 1.0 at each drawn number.

    ``draws`` is oldest-first; each element is any iterable of ints in 1..80.
    """
    T = len(draws)
    mat = np.zeros((T, N_NUMBERS), dtype=np.float32)
    for t, drawn in enumerate(draws):
        for n in drawn:
            if 1 <= n <= N_NUMBERS:
                mat[t, n - 1] = 1.0
    return mat


def top_k_from_scores(scores, k: int = DRAW_SIZE) -> set[int]:
    """Return the 1-based numbers with the ``k`` highest scores.

    Deterministic: ties break toward the lower number index, so a constant or
    degenerate score vector collapses to ``{1..k}`` reproducibly (this is how we
    detect a model that carries no signal).
    """
    arr = np.asarray(scores, dtype=np.float64)
    if arr.shape[0] != N_NUMBERS:
        raise ValueError(f"expected {N_NUMBERS} scores, got {arr.shape[0]}")
    order = np.lexsort((np.arange(N_NUMBERS), -arr))  # primary: score desc
    return set((order[:k] + 1).tolist())


def hits(pool, actual) -> int:
    """Size of the intersection of a predicted pool and the actual drawn set."""
    return len(set(pool) & set(actual))


@dataclass(frozen=True)
class Target:
    """One walk-forward evaluation point."""

    pos: int  # index into the oldest-first draw list
    context_end: int  # exclusive: model may use draws[:context_end] only
    actual: frozenset  # the realized draw (used ONLY for scoring, never context)


def walk_forward_plan(draws: list, n_targets: int, min_context: int) -> list[Target]:
    """Build the eval plan: the last ``n_targets`` draws, each with an *exclusive*
    context ending exactly at that draw's position (``context_end == pos``).

    Guarantees ``context_end >= min_context`` so every model gets a fair history.
    The structural invariant ``context_end == pos`` is what makes target leakage
    impossible — verified in tests.
    """
    T = len(draws)
    if n_targets <= 0:
        return []
    first = max(min_context, T - n_targets)
    plan = []
    for pos in range(first, T):
        plan.append(Target(pos=pos, context_end=pos, actual=frozenset(draws[pos])))
    return plan


def bootstrap_ci(rates, n_boot: int = 2000, seed: int = _BOOT_SEED):
    """Seeded bootstrap 95% CI on the mean per-target hit-rate. Pure/reproducible."""
    arr = np.asarray(rates, dtype=np.float64)
    if arr.size == 0:
        return 0.0, 0.0
    if arr.size == 1:
        return float(arr[0]), float(arr[0])
    rng = np.random.default_rng(seed)
    means = arr[rng.integers(0, arr.size, size=(n_boot, arr.size))].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def honest_verdict(rates, baseline: float = BASELINE, seed: int = _BOOT_SEED) -> dict:
    """Pre-registered verdict: a model only "beats" random if its bootstrap 95%
    CI *lower bound* clears the baseline.  Point estimates above 0.25 are not
    enough — that is how E100-E111 avoided false edges.
    """
    arr = np.asarray(rates, dtype=np.float64)
    n = int(arr.size)
    mean = float(arr.mean()) if n else 0.0
    lo, hi = bootstrap_ci(arr, seed=seed)
    return {
        "n_targets": n,
        "mean_rate": round(mean, 4),
        "mean_hits": round(mean * DRAW_SIZE, 3),
        "ci_lo": round(lo, 4),
        "ci_hi": round(hi, 4),
        "baseline": baseline,
        "beats_baseline": bool(lo > baseline),
    }


def evaluate_scores(scores_by_pos: dict, plan: list[Target], k: int = DRAW_SIZE):
    """Score a model's per-target output.

    ``scores_by_pos`` maps ``Target.pos`` -> length-80 score vector.  Returns
    ``(rates, per_target)`` where rates is a list of hit-rates aligned to ``plan``.
    A target with no score vector is skipped (model failed to emit) and recorded.
    """
    rates, per_target = [], []
    for tgt in plan:
        scores = scores_by_pos.get(tgt.pos)
        if scores is None:
            per_target.append({"pos": tgt.pos, "status": "missing"})
            continue
        pool = top_k_from_scores(scores, k=k)
        h = hits(pool, tgt.actual)
        rates.append(h / k)
        per_target.append({"pos": tgt.pos, "hits": h, "rate": h / k})
    return rates, per_target
