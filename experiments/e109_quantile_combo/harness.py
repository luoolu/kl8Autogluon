"""E109 — AutoGluon predictions.csv quantile-combo hit analysis.

Goal (user 2026-06-03): deeply mine per-model single-quantile hit trends,
two-quantile combo hit trends (within-model), and cross-model two-quantile
combo trends. Separate the *coverage/size* effect from any *real per-number
edge*, walk-forward. Produce today's two-quantile recommendation + expected
hit count + cold/hot/overdue filter hints.

No-leakage convention (verified): predictions.csv in dir DATE carries
timestamp `DATE 05:xx` and predicts the draw drawn on DATE that evening.
So dir DATE  <->  draw row where date == DATE.

This module is import-only (pure functions); see analyze.py for the report
and tests/test_e109_quantile_combo.py for the contract.
"""

from __future__ import annotations

import csv
import glob
import math
import os
from collections import defaultdict
from dataclasses import dataclass, field

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
PRED_GLOB = os.path.join(REPO, "Forecasted", "kl8", "2026-*", "predictions.csv")
DRAW_CSV = os.path.join(REPO, "Data", "kl8_data.csv")

BASELINE = 0.25  # random per-number hit rate (20 drawn of 80)
QUANTILES = ["0.1", "0.2", "0.3", "0.4", "0.5", "0.6", "0.7", "0.8", "0.9", "mean"]


# ----------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------
def load_draws(path: str = DRAW_CSV) -> dict[str, frozenset[int]]:
    """date(str 'YYYY-MM-DD') -> frozenset of 20 drawn numbers."""
    out: dict[str, frozenset[int]] = {}
    with open(path) as fh:
        for r in csv.DictReader(fh):
            date = r["date"].strip()
            nums = frozenset(int(r[f"num_{i}"]) for i in range(1, 21))
            if len(nums) == 20:
                out[date] = nums
    return out


def _pool_from_row(row: dict) -> frozenset[int]:
    vals = []
    for i in range(1, 21):
        v = row.get(f"number_{i}", "")
        if v not in ("", None):
            try:
                vals.append(int(float(v)))
            except (ValueError, TypeError):
                pass
    return frozenset(vals)


def load_predictions(
    glob_pat: str = PRED_GLOB,
) -> dict[str, dict[tuple[str, str], frozenset[int]]]:
    """date -> {(model, quantile): frozenset(numbers)}."""
    out: dict[str, dict[tuple[str, str], frozenset[int]]] = {}
    for f in sorted(glob.glob(glob_pat)):
        date = os.path.basename(os.path.dirname(f))
        pools: dict[tuple[str, str], frozenset[int]] = {}
        with open(f) as fh:
            for r in csv.DictReader(fh):
                key = (r["model"].strip(), r["quantile"].strip())
                pools[key] = _pool_from_row(r)
        if pools:
            out[date] = pools
    return out


@dataclass
class Dataset:
    """Aligned historical record + the pending 'today' pools (no draw yet)."""

    dates: list[str]  # historical dates (have BOTH pools and a draw), sorted
    draws: dict[str, frozenset[int]]
    pools: dict[str, dict[tuple[str, str], frozenset[int]]]
    today_date: str | None = None  # latest pred date with no draw yet
    today_pools: dict[tuple[str, str], frozenset[int]] = field(default_factory=dict)
    models: list[str] = field(default_factory=list)


def build_dataset() -> Dataset:
    draws = load_draws()
    preds = load_predictions()
    aligned = sorted(d for d in preds if d in draws)
    pending = sorted(d for d in preds if d not in draws)
    today_date = pending[-1] if pending else None
    today_pools = preds.get(today_date, {}) if today_date else {}
    # model order as they appear
    models: list[str] = []
    if aligned:
        for m, _q in preds[aligned[-1]]:
            if m not in models:
                models.append(m)
    return Dataset(
        dates=aligned,
        draws=draws,
        pools={d: preds[d] for d in aligned},
        today_date=today_date,
        today_pools=today_pools,
        models=models,
    )


# ----------------------------------------------------------------------------
# Stats helpers
# ----------------------------------------------------------------------------
def wilson_ci(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion (pooled per-number)."""
    if n == 0:
        return (0.0, 0.0)
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = (z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def hit(pool: frozenset[int], draw: frozenset[int]) -> int:
    return len(pool & draw)


# ----------------------------------------------------------------------------
# Single-quantile analysis
# ----------------------------------------------------------------------------
@dataclass
class PoolStat:
    key: str
    n_days: int
    mean_hits: float
    mean_size: float
    total_hits: int
    total_slots: int
    norm_rate: float  # total_hits / total_slots  (pooled per-number hit rate)
    ci_lo: float
    ci_hi: float
    recent_mean_hits: float  # last 14 days
    recent_norm: float

    @property
    def edge_pp(self) -> float:
        return (self.norm_rate - BASELINE) * 100


def single_quantile_stats(ds: Dataset, recent: int = 14) -> list[PoolStat]:
    """One PoolStat per (model, quantile) across all aligned days."""
    by_key: dict[tuple[str, str], list[tuple[int, int]]] = defaultdict(
        list
    )  # (hits,size)
    for d in ds.dates:
        draw = ds.draws[d]
        for key, pool in ds.pools[d].items():
            by_key[key].append((hit(pool, draw), len(pool)))
    out: list[PoolStat] = []
    for (m, q), seq in by_key.items():
        n = len(seq)
        th = sum(h for h, _ in seq)
        ts = sum(s for _, s in seq)
        lo, hi = wilson_ci(th, ts)
        rec = seq[-recent:]
        rth = sum(h for h, _ in rec)
        rts = sum(s for _, s in rec)
        out.append(
            PoolStat(
                key=f"{m}_q{q}",
                n_days=n,
                mean_hits=th / n,
                mean_size=ts / n,
                total_hits=th,
                total_slots=ts,
                norm_rate=th / ts if ts else 0.0,
                ci_lo=lo,
                ci_hi=hi,
                recent_mean_hits=(rth / len(rec)) if rec else 0.0,
                recent_norm=(rth / rts) if rts else 0.0,
            )
        )
    out.sort(key=lambda s: s.norm_rate, reverse=True)
    return out


# ----------------------------------------------------------------------------
# Two-quantile combo analysis
# ----------------------------------------------------------------------------
@dataclass
class ComboStat:
    a: tuple[str, str]
    b: tuple[str, str]
    n_days: int
    mean_hits: float  # mean union hits  (size-driven)
    mean_size: float  # mean union size
    norm_rate: float  # pooled union hits / union slots
    ci_lo: float
    ci_hi: float
    mean_overlap: float

    @property
    def label(self) -> str:
        return f"{self.a[0]}_q{self.a[1]} + {self.b[0]}_q{self.b[1]}"

    @property
    def edge_pp(self) -> float:
        return (self.norm_rate - BASELINE) * 100


def _combo_stat(a, b, ds: Dataset) -> ComboStat | None:
    th = ts = 0
    n = 0
    overlap = 0
    hits_seq = []
    sizes_seq = []
    for d in ds.dates:
        pa = ds.pools[d].get(a)
        pb = ds.pools[d].get(b)
        if pa is None or pb is None:
            continue
        u = pa | pb
        h = hit(u, ds.draws[d])
        th += h
        ts += len(u)
        overlap += len(pa & pb)
        hits_seq.append(h)
        sizes_seq.append(len(u))
        n += 1
    if n == 0:
        return None
    lo, hi = wilson_ci(th, ts)
    return ComboStat(
        a=a,
        b=b,
        n_days=n,
        mean_hits=th / n,
        mean_size=ts / n,
        norm_rate=th / ts if ts else 0.0,
        ci_lo=lo,
        ci_hi=hi,
        mean_overlap=overlap / n,
    )


def within_model_combos(ds: Dataset) -> list[ComboStat]:
    out: list[ComboStat] = []
    for m in ds.models:
        for i in range(len(QUANTILES)):
            for j in range(i + 1, len(QUANTILES)):
                cs = _combo_stat((m, QUANTILES[i]), (m, QUANTILES[j]), ds)
                if cs:
                    out.append(cs)
    return out


def cross_model_combos(
    ds: Dataset, keys: list[tuple[str, str]] | None = None
) -> list[ComboStat]:
    """All unordered pairs across the given (model,quantile) keys.

    If keys is None, uses every key present on the latest aligned day.
    """
    if keys is None:
        keys = sorted(ds.pools[ds.dates[-1]].keys())
    out: list[ComboStat] = []
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            cs = _combo_stat(keys[i], keys[j], ds)
            if cs:
                out.append(cs)
    return out


# ----------------------------------------------------------------------------
# Cold / hot / overdue from recent draws
# ----------------------------------------------------------------------------
@dataclass
class NumberProfile:
    freq30: dict[int, int]  # appearances in last 30 draws
    last_seen_gap: dict[int, int]  # draws since last appearance (0 = last draw)
    hot: list[int]  # most frequent in window
    cold: list[int]  # least frequent in window
    overdue: list[int]  # largest gap


def number_profiles(ds: Dataset, window: int = 30, k: int = 20) -> NumberProfile:
    """Cold/hot/overdue computed from the most recent `window` draws
    strictly *before* today (uses ds.dates, which all have draws)."""
    recent_dates = ds.dates[-window:]
    freq = {n: 0 for n in range(1, 81)}
    for d in recent_dates:
        for n in ds.draws[d]:
            freq[n] += 1
    # gap: scan from most recent backward
    gap = {n: len(ds.dates) for n in range(1, 81)}
    for offset, d in enumerate(reversed(ds.dates)):
        for n in ds.draws[d]:
            if gap[n] == len(ds.dates):
                gap[n] = offset
    hot = sorted(range(1, 81), key=lambda n: (-freq[n], n))[:k]
    cold = sorted(range(1, 81), key=lambda n: (freq[n], n))[:k]
    overdue = sorted(range(1, 81), key=lambda n: (-gap[n], n))[:k]
    return NumberProfile(
        freq30=freq, last_seen_gap=gap, hot=hot, cold=cold, overdue=overdue
    )
