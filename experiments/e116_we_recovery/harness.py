"""E116 — Can the day's 10 drawn numbers be recovered from WeightedEnsemble?

User (2026-07-07), Part 4: "从 predictions.csv 中的 WeightedEnsemble 中找出
当天的 10 个开奖号码是不可能的吗？深度探索研究"

Framing (E103/E104/E109): each ``(model, quantile)`` row in predictions.csv is
an **order-statistic ladder** — the 20 SORTED positions' q-quantile, e.g. WE
q0.5 = 4,8,12,...,77 is a near-uniform ladder — NOT a per-number probability.
So "finding the 10 drawn numbers" is a COVERAGE question, not a ranking one:
each 20-number quantile pool covers 25% of the universe, so on average it
already contains 0.25*20 = 5 of the 20 drawn numbers by pure size.

This module quantifies, walk-forward (no leakage — dir DATE 05:xx predicts the
draw the same evening), three concrete readings of the user's question:

1. **Coverage** — for each WE quantile pool (size 20) and for the 9-quantile
   UNION (size ~40), how many of the 20 drawn numbers are inside, and how often
   are ALL 20 (or a target 10) inside? This bounds "can the winners even be in
   the WE output".
2. **Recovery of a specific 10** — if we try to *pick* exactly 10 numbers from
   WE (e.g. the 10 numbers that appear in the MOST quantile pools = the WE
   "consensus core"), how many of those 10 are actually drawn? Compared to a
   size-matched random null (hypergeometric E = 0.25*10 = 2.5).
3. **Exact-10 lock** — how often do those 10 picks contain ≥K of the drawn
   numbers, and is P(all 10 drawn) ever non-trivial vs the combinatorial null
   C(20,10)/C(80,10) ≈ 1.1e-5.

Import-only pure functions; see analyze.py for the report and
tests/test_e116_we_recovery.py for the contract.
"""

from __future__ import annotations

import csv
import glob
import math
import os
from collections import Counter
from dataclasses import dataclass, field

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
PRED_GLOB = os.path.join(REPO, "Forecasted", "kl8", "2026-*", "predictions.csv")
DRAW_CSV = os.path.join(REPO, "Data", "kl8_data.csv")

N_UNIVERSE = 80
N_DRAWN = 20
BASELINE = 0.25  # random per-number hit rate (20 of 80)
QUANTILES = ["0.1", "0.2", "0.3", "0.4", "0.5", "0.6", "0.7", "0.8", "0.9", "mean"]
WE_MODEL = "WeightedEnsemble"


# ----------------------------------------------------------------------------
# Loading (no leakage: dir DATE <-> draw row where date == DATE)
# ----------------------------------------------------------------------------
def load_draws(path: str = DRAW_CSV) -> dict[str, frozenset[int]]:
    """date('YYYY-MM-DD') -> frozenset of the 20 drawn numbers."""
    out: dict[str, frozenset[int]] = {}
    with open(path) as fh:
        for r in csv.DictReader(fh):
            date = r["date"].strip()
            nums = frozenset(int(r[f"num_{i}"]) for i in range(1, 21))
            if len(nums) == 20:
                out[date] = nums
    return out


def _pool_from_row(row: dict) -> frozenset[int]:
    """Parse a size-20 quantile row, clamping to the valid universe [1, 80].

    Raw quantile ladders are order-statistic extrapolations and can emit 0 or
    81+ at the extreme q0.1/q0.9 positions; the production ``_parse_pool``
    clamps identically, so out-of-range slots never widen the drawable universe.
    """
    vals: list[int] = []
    for i in range(1, 21):
        v = row.get(f"number_{i}", "")
        if v not in ("", None):
            try:
                n = int(float(v))
            except (ValueError, TypeError):
                continue
            n = min(N_UNIVERSE, max(1, n))
            vals.append(n)
    return frozenset(vals)


def load_we_quantile_pools(
    glob_pat: str = PRED_GLOB, model: str = WE_MODEL
) -> dict[str, dict[str, frozenset[int]]]:
    """date -> {quantile: frozenset(numbers)} for a single model (WE by default)."""
    out: dict[str, dict[str, frozenset[int]]] = {}
    for f in sorted(glob.glob(glob_pat)):
        date = os.path.basename(os.path.dirname(f))
        pools: dict[str, frozenset[int]] = {}
        with open(f) as fh:
            for r in csv.DictReader(fh):
                if r["model"].strip() != model:
                    continue
                pools[r["quantile"].strip()] = _pool_from_row(r)
        if pools:
            out[date] = pools
    return out


@dataclass
class Dataset:
    dates: list[str]  # dates with BOTH WE pools and a draw, sorted ascending
    draws: dict[str, frozenset[int]]
    we: dict[str, dict[str, frozenset[int]]]
    today_date: str | None = None
    today_we: dict[str, frozenset[int]] = field(default_factory=dict)


def build_dataset(model: str = WE_MODEL) -> Dataset:
    draws = load_draws()
    we = load_we_quantile_pools(model=model)
    aligned = sorted(d for d in we if d in draws)
    pending = sorted(d for d in we if d not in draws)
    today = pending[-1] if pending else None
    return Dataset(
        dates=aligned,
        draws=draws,
        we={d: we[d] for d in aligned},
        today_date=today,
        today_we=we.get(today, {}) if today else {},
    )


# ----------------------------------------------------------------------------
# Exact combinatorics (integer, no scipy)
# ----------------------------------------------------------------------------
def hypergeom_pmf(k: int, size: int) -> float:
    """P(exactly k of a fixed size-``size`` pool are among the 20 drawn)."""
    lo = max(0, size - (N_UNIVERSE - N_DRAWN))
    hi = min(size, N_DRAWN)
    if k < lo or k > hi:
        return 0.0
    return (
        math.comb(N_DRAWN, k)
        * math.comb(N_UNIVERSE - N_DRAWN, size - k)
        / math.comb(N_UNIVERSE, size)
    )


def hypergeom_sf_ge(k: int, size: int) -> float:
    """P(at least k of a fixed size-``size`` pool are among the 20 drawn)."""
    hi = min(size, N_DRAWN)
    return sum(hypergeom_pmf(h, size) for h in range(k, hi + 1))


def expected_overlap(size: int) -> float:
    """E[# drawn inside a size-``size`` pool] = size * 20/80 = 0.25*size."""
    return size * N_DRAWN / N_UNIVERSE


def p_all_target_drawn(target: int) -> float:
    """P(a fixed set of ``target`` numbers are ALL drawn) = C(80-t,20-t)/C(80,20)
    = C(20,t)/C(80,t) (choosing which drawn slots) — the 'lock all 10' null."""
    return math.comb(N_DRAWN, target) / math.comb(N_UNIVERSE, target)


def wilson_ci(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = successes / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - half) / d, (c + half) / d)


# ----------------------------------------------------------------------------
# WE picks
# ----------------------------------------------------------------------------
def we_union(day_pools: dict[str, frozenset[int]]) -> frozenset[int]:
    """Union of all quantile pools for a day (coverage set)."""
    out: set[int] = set()
    for p in day_pools.values():
        out |= p
    return frozenset(out)


def we_vote_counts(day_pools: dict[str, frozenset[int]]) -> Counter:
    """How many quantile pools each number appears in (0..#quantiles)."""
    c: Counter = Counter()
    for p in day_pools.values():
        for n in p:
            c[n] += 1
    return c


def we_top_consensus(day_pools: dict[str, frozenset[int]], k: int) -> frozenset[int]:
    """The ``k`` numbers appearing in the MOST quantile pools (ties: low number).

    This is the most natural "confident core" one can extract from WE — the
    numbers that survive across quantile levels. Deterministic & reproducible."""
    votes = we_vote_counts(day_pools)
    ordered = sorted(range(1, N_UNIVERSE + 1), key=lambda n: (-votes.get(n, 0), n))
    return frozenset(ordered[:k])


def overlap(pool: frozenset[int], draw: frozenset[int]) -> int:
    return len(pool & draw)


# ----------------------------------------------------------------------------
# Walk-forward evaluations
# ----------------------------------------------------------------------------
def per_quantile_coverage(ds: Dataset) -> dict[str, dict]:
    """For each WE quantile pool: mean overlap with the 20 drawn, and how often
    it contains a target of ``t`` drawn numbers (t in {10, 15, 20})."""
    stats: dict[str, dict] = {}
    for q in QUANTILES:
        overlaps: list[int] = []
        for d in ds.dates:
            pool = ds.we[d].get(q)
            if pool is None:
                continue
            overlaps.append(overlap(pool, ds.draws[d]))
        if not overlaps:
            continue
        n = len(overlaps)
        mean = sum(overlaps) / n
        size = 20
        stats[q] = {
            "n": n,
            "mean_overlap": round(mean, 3),
            "mean_rate": round(mean / size, 4),
            "expected_overlap": round(expected_overlap(size), 3),
            "max_overlap": max(overlaps),
            "p_ge10_obs": round(sum(o >= 10 for o in overlaps) / n, 4),
            "p_ge10_null": round(hypergeom_sf_ge(10, size), 6),
            "p_ge15_obs": round(sum(o >= 15 for o in overlaps) / n, 4),
        }
    return stats


def union_coverage(ds: Dataset) -> dict:
    """The 9/10-quantile UNION each day: size, overlap with the 20 drawn, and how
    often ALL 20 (or ≥15, ≥10) drawn are inside the union."""
    sizes: list[int] = []
    overlaps: list[int] = []
    contain_all20 = 0
    contain_ge15 = 0
    for d in ds.dates:
        u = we_union(ds.we[d])
        sizes.append(len(u))
        o = overlap(u, ds.draws[d])
        overlaps.append(o)
        if o >= 20:
            contain_all20 += 1
        if o >= 15:
            contain_ge15 += 1
    n = len(overlaps)
    if n == 0:
        return {}
    mean_size = sum(sizes) / n
    mean_overlap = sum(overlaps) / n
    return {
        "n": n,
        "mean_union_size": round(mean_size, 2),
        "mean_overlap": round(mean_overlap, 3),
        "mean_rate": round(mean_overlap / mean_size, 4),
        "expected_overlap_at_mean_size": round(expected_overlap(mean_size), 3),
        "p_contain_all20": round(contain_all20 / n, 4),
        "p_contain_ge15": round(contain_ge15 / n, 4),
        "max_overlap": max(overlaps),
    }


def consensus_pick_recovery(ds: Dataset, k: int = 10) -> dict:
    """Pick the WE top-``k`` consensus numbers each day and grade vs the draw.

    This is the honest test of "can we FIND (lock) the 10 winners from WE":
    mean hits out of k, vs the size-matched hypergeometric null (0.25*k), plus
    P(all k drawn) observed vs the C(20,k)/C(80,k) null."""
    hits: list[int] = []
    all_k = 0
    for d in ds.dates:
        pick = we_top_consensus(ds.we[d], k)
        h = overlap(pick, ds.draws[d])
        hits.append(h)
        if h >= k:
            all_k += 1
    n = len(hits)
    if n == 0:
        return {}
    mean = sum(hits) / n
    lo, hi = wilson_ci(sum(hits), n * k)
    return {
        "k": k,
        "n": n,
        "mean_hits": round(mean, 3),
        "mean_rate": round(mean / k, 4),
        "rate_ci95": [round(lo, 4), round(hi, 4)],
        "expected_hits_null": round(expected_overlap(k), 3),
        "max_hits": max(hits),
        "p_all_k_obs": round(all_k / n, 6),
        "p_all_k_null": round(p_all_target_drawn(k), 8),
        "expected_all_k_days": round(n * p_all_target_drawn(k), 4),
    }
