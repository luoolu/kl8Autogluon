#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E105 density/tail harness — fixed-size pool evaluation against the size-matched
hypergeometric null.

THEOREM (the reason this exists): on i.i.d. uniform KL8 draws, for ANY pool P of
size S chosen from pre-draw information, |P ∩ draw| ~ Hypergeometric(80, 20, S)
exactly — the draw is independent of P.  Therefore:
  * E[hits] = 0.25 * S for EVERY non-leaking strategy (mean is pinned),
  * the whole hit distribution (incl. the P(>=10) tail) equals the null.
So a real density/tail SOTA can only come from leakage, in-sample selection, or
genuine non-i.i.d. structure.  This module measures any ranked-pool strategy on
the clean 139-day walk-forward against that null, with an exact jackpot p-value,
split-half, and bootstrap CIs.

A *ranked selector* is Callable[[DayContext], Iterable[int]] returning numbers in
priority order; the top ``target_size`` (deduped, padded if short) form the pool.
"""

from __future__ import annotations

from typing import Callable, Iterable, Sequence

import numpy as np
from scipy import stats as sp_stats

from experiments.e104_precision_core.harness import (
    ALL_NUMBERS,
    available_pred_dates,
    build_context,
    get_actual,
    load_data,
)


def hypergeom_tail(size: int, k: int) -> float:
    """Null P(hits >= k) for a size-S pool: P[X>=k], X~Hypergeom(80,20,S)."""
    return float(sp_stats.hypergeom.sf(k - 1, 80, 20, size))


def _materialize_pool(ranked: Sequence[int], size: int) -> list[int]:
    """Top-``size`` distinct numbers from a ranked list; pad deterministically."""
    seen: set[int] = set()
    pool: list[int] = []
    for n in ranked:
        n = int(n)
        if 1 <= n <= 80 and n not in seen:
            seen.add(n)
            pool.append(n)
        if len(pool) >= size:
            return pool
    for n in ALL_NUMBERS:  # deterministic pad (rare)
        if n not in seen:
            pool.append(n)
            if len(pool) >= size:
                break
    return pool


def density_evaluate(
    ranked_selector: Callable[[object], Iterable[int]],
    target_size: int,
    *,
    name: str = "",
    dates: Sequence[str] | None = None,
    df=None,
    target_cols=None,
    min_history: int = 200,
    date_slice: tuple[int, int] | None = None,
    n_boot: int = 1000,
    seed: int = 105,
) -> dict:
    if df is None or target_cols is None:
        df, target_cols = load_data()
    if dates is None:
        dates = available_pred_dates()

    hits: list[int] = []
    for date in dates:
        ctx = build_context(date, df, target_cols)
        if ctx is None or len(ctx.hist_sets) < min_history:
            continue
        actual = get_actual(df, target_cols, date)
        if actual is None:
            continue
        try:
            ranked = list(ranked_selector(ctx))
        except Exception:
            continue
        pool = _materialize_pool(ranked, target_size)
        hits.append(len(set(pool) & actual))

    if date_slice is not None:
        hits = hits[date_slice[0] : date_slice[1]]
    h = np.asarray(hits, dtype=float)
    n = len(h)
    null_mean = 0.25 * target_size

    def emp_tail(k: int) -> float:
        return float((h >= k).mean()) if n else 0.0

    null_p10 = hypergeom_tail(target_size, 10)
    obs_jackpot = int((h >= 10).sum())
    exp_jackpot = n * null_p10
    # Exact upper-tail p-value for "this many >=10-hit days" under the null
    # (each day is Bernoulli(null_p10) -> count ~ Binomial(n, null_p10)).
    jackpot_p = float(sp_stats.binom.sf(obs_jackpot - 1, n, null_p10)) if n else 1.0

    # mean-hits z vs null (should be ~0 for any non-leaking strategy)
    mean_hits = float(h.mean()) if n else 0.0
    sd = float(h.std(ddof=1)) if n > 1 else 0.0
    mean_z = (mean_hits - null_mean) / (sd / np.sqrt(n)) if (n > 1 and sd > 0) else 0.0

    if n:
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, n, size=(n_boot, n))
        boot = h[idx]
        mean_ci = (
            float(np.percentile(boot.mean(axis=1), 2.5)),
            float(np.percentile(boot.mean(axis=1), 97.5)),
        )
        p10_boot = (boot >= 10).mean(axis=1)
        p10_ci = (
            float(np.percentile(p10_boot, 2.5)),
            float(np.percentile(p10_boot, 97.5)),
        )
    else:
        mean_ci = p10_ci = (0.0, 0.0)

    return {
        "name": name,
        "size": target_size,
        "days": n,
        "mean_hits": mean_hits,
        "null_mean": null_mean,
        "mean_ci": mean_ci,
        "mean_z": mean_z,
        "max_hits": int(h.max()) if n else 0,
        "p7": emp_tail(7),
        "p8": emp_tail(8),
        "p10": emp_tail(10),
        "null_p7": hypergeom_tail(target_size, 7),
        "null_p8": hypergeom_tail(target_size, 8),
        "null_p10": null_p10,
        "p10_ci": p10_ci,
        "obs_jackpot_days": obs_jackpot,
        "exp_jackpot_days": exp_jackpot,
        "jackpot_p_exact": jackpot_p,
        # A strategy "beats null on tail" only if the jackpot p-value is small
        # AND the P(>=10) CI lower bound clears the null.
        "beats_null_tail": (jackpot_p < 0.05) and (p10_ci[0] > null_p10),
    }


def density_line(s: dict) -> str:
    flag = (
        "🎯" if s["beats_null_tail"] else ("•" if s["jackpot_p_exact"] < 0.05 else "✗")
    )
    return (
        f"{flag} {s['name']:<30} S={s['size']:<3} mean={s['mean_hits']:.2f}"
        f"(null {s['null_mean']:.2f},z={s['mean_z']:+.2f}) "
        f"P10={s['p10']:.3f}(null {s['null_p10']:.3f}) "
        f"jp={s['obs_jackpot_days']}/{s['exp_jackpot_days']:.1f} p={s['jackpot_p_exact']:.3f} "
        f"max={s['max_hits']} days={s['days']}"
    )
