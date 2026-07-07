"""E116 Part 2 — "highest-confidence numbers" via lottery regularities.

User (2026-07-07), Part 2: from each day's ALL_METHODS_PREDICTIONS, extract the
highest-confidence numbers (claim: 70%+ hit rate) using lottery regularities:
- today's draw won't equal yesterday's,
- winners are neither all-hot nor all-cold,
- the 20-number "curve" differs from yesterday's,
- some numbers pair up / some never show,
- the draw won't repeat a previous full draw, etc.

This module tests each regularity **as a no-leakage filter** over the all-method
vote consensus, and measures the resulting per-number hit rate against the 25%
i.i.d. baseline. It is honest by construction: it reports whether any regularity
buys a real forward edge, and quantifies the (structural) ceiling.

No leakage: for target date D we use ONLY draws strictly before D (hot/cold,
yesterday, history) and D's morning ALL_METHODS_PREDICTIONS (written pre-draw).
"""

from __future__ import annotations

import glob
import json
import os
from collections import Counter
from dataclasses import dataclass

from experiments.e116_we_recovery.harness import (
    BASELINE,
    N_UNIVERSE,
    load_draws,
    wilson_ci,
)

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
FORECAST_DIR = os.path.join(REPO, "Forecasted", "kl8")


# ----------------------------------------------------------------------------
# Loading all-method vote counts per day (pre-draw, no leakage)
# ----------------------------------------------------------------------------
def load_all_method_votes(forecast_dir: str = FORECAST_DIR) -> dict[str, Counter]:
    """date -> Counter{number: how many methods predicted it} (size-clamped)."""
    out: dict[str, Counter] = {}
    for f in sorted(
        glob.glob(os.path.join(forecast_dir, "20*-*", "ALL_METHODS_PREDICTIONS.json"))
    ):
        date = os.path.basename(os.path.dirname(f))
        votes: Counter = Counter()
        try:
            data = json.load(open(f))
        except (json.JSONDecodeError, OSError):
            continue
        for p in data.get("predictions", []):
            for x in p.get("numbers", []):
                try:
                    v = int(round(float(x)))
                except (ValueError, TypeError):
                    continue
                if 1 <= v <= N_UNIVERSE:
                    votes[v] += 1
        if votes:
            out[date] = votes
    return out


@dataclass
class RegDataset:
    dates: list[str]  # scorable dates (votes + draw), ascending
    votes: dict[str, Counter]
    draws: dict[str, frozenset[int]]
    ordered_draw_dates: list[str]  # all draw dates ascending (for hot/cold history)


def build_reg_dataset() -> RegDataset:
    votes = load_all_method_votes()
    draws = load_draws()
    ordered = sorted(draws)
    dates = sorted(d for d in votes if d in draws)
    return RegDataset(dates=dates, votes=votes, draws=draws, ordered_draw_dates=ordered)


# ----------------------------------------------------------------------------
# History helpers (strictly-before context — no leakage)
# ----------------------------------------------------------------------------
def prior_draw_dates(ds: RegDataset, target: str) -> list[str]:
    return [d for d in ds.ordered_draw_dates if d < target]


def yesterday_draw(ds: RegDataset, target: str) -> frozenset[int]:
    prior = prior_draw_dates(ds, target)
    return ds.draws[prior[-1]] if prior else frozenset()


def hot_cold_counts(ds: RegDataset, target: str, lookback: int = 30) -> Counter:
    """Per-number appearance count over the last ``lookback`` prior draws."""
    prior = prior_draw_dates(ds, target)[-lookback:]
    c: Counter = Counter()
    for d in prior:
        for n in ds.draws[d]:
            c[n] += 1
    return c


# ----------------------------------------------------------------------------
# Base ranking + regularity filters (all no-leakage)
# ----------------------------------------------------------------------------
def vote_rank(votes: Counter) -> list[int]:
    """Numbers ranked by all-method vote count desc (ties: low number)."""
    return sorted(range(1, N_UNIVERSE + 1), key=lambda n: (-votes.get(n, 0), n))


def pick_topk_plain(ds: RegDataset, target: str, k: int) -> frozenset[int]:
    return frozenset(vote_rank(ds.votes[target])[:k])


def pick_topk_drop_yesterday(ds: RegDataset, target: str, k: int) -> frozenset[int]:
    """Regularity: 'today won't repeat yesterday' — drop yesterday's numbers,
    then take the top-k by vote from the survivors."""
    y = yesterday_draw(ds, target)
    ranked = [n for n in vote_rank(ds.votes[target]) if n not in y]
    return frozenset(ranked[:k])


def pick_topk_warm(
    ds: RegDataset, target: str, k: int, lookback: int = 30
) -> frozenset[int]:
    """Regularity: 'neither all-hot nor all-cold' — drop the very hottest and
    the fully-absent numbers, keep 'warm' middle by vote."""
    hc = hot_cold_counts(ds, target, lookback)
    if not hc:
        return pick_topk_plain(ds, target, k)
    counts = sorted(hc.values())
    hi = counts[int(len(counts) * 0.85)] if counts else 10**9
    ranked = [
        n
        for n in vote_rank(ds.votes[target])
        if 0 < hc.get(n, 0) < hi  # exclude fully-cold (0) and hottest tail
    ]
    if len(ranked) < k:  # fall back to plain if too aggressive
        ranked = vote_rank(ds.votes[target])
    return frozenset(ranked[:k])


FILTERS = {
    "plain_vote": pick_topk_plain,
    "drop_yesterday": pick_topk_drop_yesterday,
    "warm_band": pick_topk_warm,
}


def evaluate_filter(ds: RegDataset, name: str, k: int) -> dict:
    """Walk-forward per-number hit rate of a regularity filter's top-k pick."""
    fn = FILTERS[name]
    hits_total = 0
    picks_total = 0
    per_day_hits: list[int] = []
    for d in ds.dates:
        pick = fn(ds, d, k)
        h = len(pick & ds.draws[d])
        hits_total += h
        picks_total += len(pick)
        per_day_hits.append(h)
    if picks_total == 0:
        return {}
    rate = hits_total / picks_total
    lo, hi = wilson_ci(hits_total, picks_total)
    n = len(per_day_hits)
    return {
        "filter": name,
        "k": k,
        "n_days": n,
        "picks_total": picks_total,
        "mean_hits_per_day": round(hits_total / n, 3),
        "hit_rate": round(rate, 4),
        "hit_rate_ci95": [round(lo, 4), round(hi, 4)],
        "baseline": BASELINE,
        "edge_pp": round(100 * (rate - BASELINE), 2),
        "beats_baseline": lo > BASELINE,
        "max_hits_day": max(per_day_hits),
    }


def evaluate_all(ds: RegDataset, ks: tuple[int, ...] = (5, 8, 10)) -> list[dict]:
    rows: list[dict] = []
    for k in ks:
        for name in FILTERS:
            rows.append(evaluate_filter(ds, name, k))
    return rows
