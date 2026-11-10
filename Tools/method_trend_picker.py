#!/usr/bin/env python3
"""E110 — Trend-focused daily recommender over ALL_METHODS_PREDICTIONS.

Goal (user 2026-06-03): stop ranking by *mean hits*; instead **capture the hit
trend** of every method in ALL_METHODS_PREDICTIONS, surface the day's
high-hitting methods (40%+), and combine them to chase 10+ hits while keeping a
40%+ rate.

What the full 141-day panel said when this was written (E110, 2026-06-03;
verified, no leakage — see ``experiments/e110_hit_trend_picker``). The report
itself prints the current panel length and pooled rate, not these figures:

  1. Pooled hit-rate over 18k (method,day) cells = 0.2488 ≈ 0.25 → KL8 numbers
     are ~i.i.d. Bernoulli(0.25).  (10th confirmation; E104-E109.)
  2. Selecting the *trailing-hot* method does NOT predict tomorrow: next-day
     mean ≈ 0.24-0.25, indistinguishable from a random method.  "Hot today"
     regresses to 0.25 the next draw.
  3. "10+ hits AND 40%+ rate" can occur, but is a tail event under random draws.
       A size-20 pool can hit 10 (50% density); its exact probability of 10+
       is about 0.474%. A size-25 pool hits both targets at 10+ (about 3.7%).
       Larger pools increase expected raw hits while expected density stays 25%.
  4. Combining the *hottest* de-correlated pools ≈ combining *random* de-corr
     pools (union density 0.2465 vs 0.2483): the combination buys raw hit COUNT
     via size (E105 size law), nothing from trend/skill.

So this module is **honest, not magic**.  It (a) captures each method's
multi-window trend as a descriptive dashboard, (b) builds the only plays the
math actually supports — a size-tuned de-correlated union whose *expected* hits
follow 0.25×size — and (c) labels every number with the truthful probability,
plus hot/cold/overdue tie-break hints.  Recent form is used only as a (harmless)
tie-break for *which* de-correlated pools to union, because it is what the user
asked for and is no worse than any other ordering.

Usage:
    python Tools/method_trend_picker.py [--date 2026-06-03]

Output:
    Forecasted/kl8/{date}/TREND_RECOMMENDATION.md    — human-readable
    Forecasted/kl8/{date}/trend_recommendation.json  — structured
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import date
from math import ceil, comb
from pathlib import Path

import numpy as np
import pandas as pd

from fallback_aliases import is_fallback_copy

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_CSV = PROJECT_ROOT / "Data" / "kl8_data.csv"
FORECAST_DIR = PROJECT_ROOT / "Forecasted" / "kl8"

BASELINE = 0.25  # i.i.d. Bernoulli per-number probability (20 drawn / 80)
N_UNIVERSE = 80
N_DRAWN = 20
POOL_SIZE = 20  # canonical method pool size (rate apples-to-apples)
TREND_WINDOWS = (5, 10, 20)  # multi-window rolling hit-rate horizons
DEFAULT_K = 10  # trailing window used to rank "hot" methods today


# ---------------------------------------------------------------------------
# Probability primitives (exact, integer combinatorics — no scipy dependency)
# ---------------------------------------------------------------------------
def hyper_tail(x: int, n: int, n_universe: int = N_UNIVERSE, k: int = N_DRAWN) -> float:
    """P(hits ≥ x) for a fixed pool of ``n`` numbers vs ``k`` winners drawn from
    ``n_universe``.  Hypergeometric — exact for ANY fixed selection, so this is
    the honest size-matched probability of a pool reaching ``x`` hits."""
    if n <= 0 or x > n or x > k:
        return 0.0
    x = max(x, 0)
    denom = comb(n_universe, n)
    lo = max(0, n - (n_universe - k))
    return (
        sum(
            comb(k, h) * comb(n_universe - k, n - h)
            for h in range(max(x, lo), min(n, k) + 1)
        )
        / denom
    )


def expected_hits(n: int, baseline: float = BASELINE) -> float:
    """Expected hits for a size-``n`` pool = baseline × n (size law, E105)."""
    return baseline * n


def p_ge_rate(size: int, rate: float) -> float:
    """P(hit-rate ≥ ``rate``) for a fixed size-``size`` pool = P(hits ≥ ⌈rate·size⌉).

    Because the per-number probability is pinned at 0.25 (i.i.d.), the *expected*
    rate never moves — but a smaller pool has higher relative variance, so this
    tail RISES as the pool shrinks.  Pool size is therefore the only honest lever
    toward a rate goal; composition is not.  Exact (integer combinatorics)."""
    if size <= 0:
        return 0.0
    return hyper_tail(ceil(rate * size), size)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def load_draws(data_csv: Path = DATA_CSV) -> dict[str, frozenset[int]]:
    """date -> frozenset of the 20 drawn numbers (issue-axis dedup, E95)."""
    df = pd.read_csv(data_csv).sort_values("issue").drop_duplicates("issue")
    cols = [f"num_{i}" for i in range(1, 21)]
    return {
        str(r["date"]): frozenset(int(r[c]) for c in cols) for _, r in df.iterrows()
    }


def _parse_pool(raw: list) -> set[int]:
    target_size = min(len(raw), N_UNIVERSE)
    pool: list[int] = []
    seen: set[int] = set()
    holes: list[int | None] = []
    for x in raw:
        try:
            v = int(round(float(x)))
        except (ValueError, TypeError):
            holes.append(None)
            continue
        v = min(N_UNIVERSE, max(1, v))
        if v in seen:
            holes.append(v)
            continue
        pool.append(v)
        seen.add(v)

    missing = [n for n in range(1, N_UNIVERSE + 1) if n not in seen]
    for hint in holes:
        if len(pool) >= target_size or not missing:
            break
        if hint is None:
            fill = missing[0]
        else:
            fill = min(missing, key=lambda n: (abs(n - hint), n))
        pool.append(fill)
        seen.add(fill)
        missing.remove(fill)
    return set(pool[:target_size])


def load_panel(
    forecast_dir: Path = FORECAST_DIR, data_csv: Path = DATA_CSV
) -> tuple[
    list[str],
    dict[str, dict[str, tuple[set[int], int, int]]],
    dict[str, frozenset[int]],
]:
    """Return (scorable_dates, per_day, draws).

    ``per_day[date][method] = (pool, hits, size)`` for every date that has BOTH
    an ALL_METHODS_PREDICTIONS.json AND an actual draw (so it is scorable).
    Dates are sorted ascending.  No leakage: an undrawn 'today' is excluded.
    Entries flagged by ``fallback_aliases.is_fallback_copy`` are dropped, so a
    name is never scored on days when it carried another model's output.
    """
    draws = load_draws(data_csv)
    per_day: dict[str, dict[str, tuple[set[int], int, int]]] = {}
    for d in sorted(glob.glob(os.path.join(str(forecast_dir), "20*-*"))):
        d_name = os.path.basename(d)
        f = os.path.join(d, "ALL_METHODS_PREDICTIONS.json")
        if not os.path.exists(f) or d_name not in draws:
            continue
        draw = draws[d_name]
        day: dict[str, tuple[set[int], int, int]] = {}
        for p in json.load(open(f)).get("predictions", []):
            pool = _parse_pool(p.get("numbers", []))
            if len(pool) < 3:
                continue
            if is_fallback_copy(p["method"], d_name):
                continue  # not that model's own fit on this day
            day[p["method"]] = (pool, len(draw & frozenset(pool)), len(pool))
        if day:
            per_day[d_name] = day
    return sorted(per_day), per_day, draws


def load_today_pools(
    target_date: str, forecast_dir: Path = FORECAST_DIR
) -> dict[str, set[int]]:
    """method -> size-20 pool from ``target_date``'s ALL_METHODS_PREDICTIONS.json.

    Safe to use even when ``target_date`` is undrawn: the pools are produced in
    the morning, before the draw (no leakage)."""
    f = os.path.join(str(forecast_dir), target_date, "ALL_METHODS_PREDICTIONS.json")
    if not os.path.exists(f):
        return {}
    out: dict[str, set[int]] = {}
    for p in json.load(open(f)).get("predictions", []):
        pool = _parse_pool(p.get("numbers", []))
        if len(pool) == POOL_SIZE:
            out[p["method"]] = pool
    return out


# ---------------------------------------------------------------------------
# Feedback loop — score the PRIOR day's saved plays vs its actual draw
# ---------------------------------------------------------------------------
COUNT_GOAL = 10  # the count-chaser track's bar: hits ≥ 10
RATE_GOAL = 0.35  # the rate track's bar: hit-rate ≥ 35% (user directive 2026-06-05)


def find_prior_recommendation_date(
    target_date: str,
    draws: dict[str, frozenset[int]],
    forecast_dir: Path = FORECAST_DIR,
) -> str | None:
    """Most recent date strictly before ``target_date`` that has BOTH a saved
    ``trend_recommendation.json`` AND an actual draw, so its plays are scorable.

    No leakage: the prior recommendation was written in its own morning, before
    its own draw; we only grade it now that the draw is on record."""
    cands: list[str] = []
    for d in glob.glob(os.path.join(str(forecast_dir), "20*-*")):
        name = os.path.basename(d)
        if name >= target_date or name not in draws:
            continue
        if os.path.exists(os.path.join(d, "trend_recommendation.json")):
            cands.append(name)
    return max(cands) if cands else None


def score_prior_plays(
    target_date: str,
    forecast_dir: Path = FORECAST_DIR,
    data_csv: Path = DATA_CSV,
) -> dict | None:
    """Close the feedback loop for ``target_date``: grade the most recent prior
    day's saved plays against that day's ACTUAL draw.

    Returns ``{prev_date, draw, plays:[{name, goal, size, expected_hits, hits,
    rate, count_goal_met, rate_goal_met, hit_nums}]}`` or ``None`` when there is
    no scorable prior recommendation.  Every play is graded against BOTH bars
    (count ≥ 10, rate ≥ 35%) so the report stays honest about which track did
    what — never name-coupled magic."""
    draws = load_draws(data_csv)
    prev = find_prior_recommendation_date(target_date, draws, forecast_dir)
    if prev is None:
        return None
    rec_path = os.path.join(str(forecast_dir), prev, "trend_recommendation.json")
    try:
        prior = json.load(open(rec_path))
    except (OSError, ValueError):
        return None
    draw = draws[prev]
    scored: list[dict] = []
    for p in prior.get("plays", []):
        pool = _parse_pool(p.get("pool", []))
        if not pool:
            continue
        size = len(pool)
        hit_nums = sorted(pool & set(draw))
        hits = len(hit_nums)
        rate = hits / size if size else 0.0
        scored.append(
            {
                "name": p.get("name", "?"),
                "goal": p.get("goal", ""),
                "size": size,
                "expected_hits": round(expected_hits(size), 2),
                "hits": hits,
                "rate": round(rate, 4),
                "count_goal_met": hits >= COUNT_GOAL,
                "rate_goal_met": rate >= RATE_GOAL,
                "hit_nums": hit_nums,
            }
        )
    if not scored:
        return None
    return {"prev_date": prev, "draw": sorted(draw), "plays": scored}


# ---------------------------------------------------------------------------
# Trend capture (descriptive)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class MethodTrend:
    """Multi-window hit-trend snapshot for one method (history strictly before
    the target date — no leakage)."""

    method: str
    category: str
    n_days: int
    window_rates: dict[int, float]  # K -> trailing-K mean hit-rate
    slope: float  # per-day linear trend over last max(TREND_WINDOWS) days
    streak_25: int  # consecutive trailing draws with rate ≥ 0.25
    streak_40: int  # consecutive trailing draws with rate ≥ 0.40
    last_hits: list[int]  # raw hits, most recent last
    arrow: str  # 📈 / → / 📉 from slope


def _category_of(method: str) -> str:
    if method.startswith("DensityOpt_"):
        return "DensityOpt"
    return method.split("_")[0]


def trailing_rates(
    per_day: dict[str, dict[str, tuple[set[int], int, int]]],
    window_dates: list[str],
) -> dict[str, list[tuple[int, float]]]:
    """method -> [(day_offset, rate)] over ``window_dates`` (size-20 cells only)."""
    hist: dict[str, list[tuple[int, float]]] = defaultdict(list)
    for j, dd in enumerate(window_dates):
        for m, (_pool, h, s) in per_day[dd].items():
            if s == POOL_SIZE:
                hist[m].append((j, h / s))
    return hist


def compute_trends(
    per_day: dict[str, dict[str, tuple[set[int], int, int]]],
    history_dates: list[str],
    methods: list[str] | None = None,
    windows: tuple[int, ...] = TREND_WINDOWS,
) -> dict[str, MethodTrend]:
    """Capture each method's multi-window trend from ``history_dates`` (assumed
    strictly before the target date).  ``methods`` restricts the universe (e.g.
    to today's available methods); None = all seen in the window."""
    max_w = max(windows)
    big_window = history_dates[-max_w:]
    hist = trailing_rates(per_day, big_window)
    out: dict[str, MethodTrend] = {}
    universe = methods if methods is not None else list(hist.keys())
    for m in universe:
        seq = hist.get(m, [])
        if not seq:
            continue
        rates = np.array([r for _, r in seq], dtype=float)
        n = len(rates)
        window_rates = {k: float(rates[-k:].mean()) if n else 0.0 for k in windows}
        if n >= 3:
            xs = np.arange(n, dtype=float)
            slope = float(np.polyfit(xs, rates, 1)[0])
        else:
            slope = 0.0
        streak_25 = streak_40 = 0
        for r in rates[::-1]:
            if r >= 0.25:
                streak_25 += 1
            else:
                break
        for r in rates[::-1]:
            if r >= 0.40:
                streak_40 += 1
            else:
                break
        arrow = "📈" if slope > 0.005 else "📉" if slope < -0.005 else "→"
        out[m] = MethodTrend(
            method=m,
            category=_category_of(m),
            n_days=n,
            window_rates=window_rates,
            slope=round(slope, 4),
            streak_25=streak_25,
            streak_40=streak_40,
            last_hits=[int(round(r * POOL_SIZE)) for _, r in seq[-6:]],
            arrow=arrow,
        )
    return out


def rank_hot(trends: dict[str, MethodTrend], k: int = DEFAULT_K) -> list[MethodTrend]:
    """Rank methods by trailing-``k`` hit-rate (desc), slope as tiebreak."""
    key = lambda t: (-t.window_rates.get(k, 0.0), -t.slope, t.method)  # noqa: E731
    return sorted(trends.values(), key=key)


def _short_method(method: str, width: int = 34) -> str:
    """Compact a long method label while keeping the distinguishing suffix."""
    if len(method) <= width:
        return method
    if width <= 3:
        return method[:width]
    tail = min(10, max(4, width // 3))
    head = width - tail - 3
    return f"{method[:head]}...{method[-tail:]}"


# ---------------------------------------------------------------------------
# Honest combination plays
# ---------------------------------------------------------------------------
def jaccard(a: set[int], b: set[int]) -> float:
    return len(a & b) / max(1, len(a | b))


def decorrelated_union(
    ranked_methods: list[str],
    pools: dict[str, set[int]],
    target_size: int,
    max_jaccard: float = 0.6,
) -> tuple[list[int], list[str]]:
    """Greedily union ``ranked_methods``' pools (best-form first), skipping any
    pool too similar (Jaccard > ``max_jaccard``) to one already taken, until the
    union reaches ``target_size``.  Then trim to exactly ``target_size`` by vote
    count (most methods agreeing first; number asc as final tiebreak).

    De-correlation maximises distinct coverage per slot; the vote-trim keeps the
    most broadly supported numbers when capping.  Returns (pool, methods_used).
    """
    chosen_pools: list[set[int]] = []
    used: list[str] = []
    union: set[int] = set()
    for m in ranked_methods:
        p = pools.get(m)
        if not p:
            continue
        if any(jaccard(p, q) > max_jaccard for q in chosen_pools):
            continue
        chosen_pools.append(p)
        used.append(m)
        union |= p
        if len(union) >= target_size:
            break
    if not chosen_pools:
        return [], []
    votes: Counter[int] = Counter()
    for p in chosen_pools:
        votes.update(p)
    ordered = sorted(votes.items(), key=lambda kv: (-kv[1], kv[0]))
    pool = sorted(n for n, _ in ordered[:target_size])
    return pool, used


def consensus_core(
    ranked_methods: list[str],
    pools: dict[str, set[int]],
    size: int,
    top_m: int = 15,
) -> tuple[list[int], list[str]]:
    """Build a tight ``size``-number CONSENSUS pool: vote across the top ``top_m``
    ranked methods' pools and keep the ``size`` most broadly-agreed numbers (vote
    desc, number asc tiebreak).

    Used for the rate-goal plays: a small consensus core is the natural "the hot
    methods' shared best picks" pool.  It does NOT change the expected rate (still
    0.25) — only the pool *size* moves P(rate ≥ goal).  Deterministic.
    Returns (pool, methods_used)."""
    chosen = [(m, pools[m]) for m in ranked_methods[:top_m] if pools.get(m)]
    if not chosen:
        return [], []
    votes: Counter[int] = Counter()
    for _m, p in chosen:
        votes.update(p)
    ordered = sorted(votes.items(), key=lambda kv: (-kv[1], kv[0]))
    pool = sorted(n for n, _ in ordered[:size])
    return pool, [m for m, _ in chosen]


# ---------------------------------------------------------------------------
# Hot / cold / overdue tie-break hints (history strictly before target)
# ---------------------------------------------------------------------------
def hot_cold_overdue(
    target_date: str, lookback: int = 30, data_csv: Path = DATA_CSV
) -> dict[str, list[int]]:
    """Numbers ranked by recent frequency (hot), least-recent (cold) and
    draws-since-last-seen (overdue), using only draws strictly before
    ``target_date`` (issue-axis, E95).  Descriptive tie-break hints only."""
    if not data_csv.exists():
        return {"hot": [], "cold": [], "overdue": []}
    df = pd.read_csv(data_csv).sort_values("issue").drop_duplicates("issue")
    df = df[df["date"] < target_date]
    if df.empty:
        return {"hot": [], "cold": [], "overdue": []}
    cols = [f"num_{i}" for i in range(1, 21)]
    last_seen: dict[int, int] = {}
    freq: dict[int, int] = defaultdict(int)
    for idx, (_, r) in enumerate(df.iterrows()):
        for c in cols:
            last_seen[int(r[c])] = idx
    for _, r in df.tail(lookback).iterrows():
        for c in cols:
            freq[int(r[c])] += 1
    n = len(df)
    hot = sorted(range(1, 81), key=lambda v: (-freq[v], v))
    cold = sorted(range(1, 81), key=lambda v: (freq[v], v))
    overdue = sorted(range(1, 81), key=lambda v: (-(n - last_seen.get(v, -1)), v))
    return {"hot": hot, "cold": cold, "overdue": overdue}


# ---------------------------------------------------------------------------
# Achievable ceiling — what an IN-ADVANCE strategy can actually reach
# ---------------------------------------------------------------------------
def _trailing_mean_rate(
    per_day: dict[str, dict[str, tuple[set[int], int, int]]],
    window_dates: list[str],
) -> dict[str, float]:
    """method -> trailing mean hit-rate over ``window_dates`` (size-20 cells)."""
    acc: dict[str, list[float]] = defaultdict(list)
    for dd in window_dates:
        for m, (_pool, h, s) in per_day[dd].items():
            if s == POOL_SIZE:
                acc[m].append(h / s)
    return {m: float(np.mean(v)) for m, v in acc.items()}


def _vote_top(pools: list[set[int]], size: int) -> set[int]:
    """Most-voted ``size`` numbers across ``pools`` (count desc, number asc)."""
    votes: Counter[int] = Counter()
    for p in pools:
        votes.update(p)
    ordered = sorted(votes.items(), key=lambda kv: (-kv[1], kv[0]))
    return {n for n, _ in ordered[:size]}


def achievable_ceiling(
    per_day: dict[str, dict[str, tuple[set[int], int, int]]],
    dates: list[str],
    draws: dict[str, frozenset[int]],
    k: int = DEFAULT_K,
    min_history: int = 15,
    seed: int = 20260604,
) -> list[dict]:
    """Strict walk-forward comparison answering the recurring question
    *"why didn't we pick the 40%+/50%+ method?"*.

    For every scorable day (using only history strictly before it to pick), it
    scores the size-20 strategies you can actually choose in advance — the
    single hottest method, the hot-consensus vote, the all-method consensus vote
    — against (a) a random-20 baseline and (b) the **post-hoc** ``headline_max``
    (the max over all ~350 methods, i.e. the ``命中率`` column that looks like
    50%).  The headline towers over every in-advance strategy; the in-advance
    ones all sit at ~25%.  That gap *is* the answer: the headline is a selection
    artifact, unknowable before the draw.  Deterministic (seeded RNG)."""
    rng = np.random.default_rng(seed)
    rows: dict[str, list[float]] = {
        "headline_max": [],  # post-hoc max over all methods (the 命中率 column)
        "hot_top1": [],  # single hottest method by trailing-k form
        "hot_consensus20": [],  # trailing-hot top-15 pools, vote -> top 20
        "global_vote20": [],  # all-method consensus vote -> top 20
        "random20": [],  # i.i.d. baseline
    }
    for ti in range(min_history, len(dates)):
        t = dates[ti]
        today = per_day[t]
        draw = draws[t]
        size20 = {m: pool for m, (pool, _h, s) in today.items() if s == POOL_SIZE}
        if not size20:
            continue
        rows["headline_max"].append(
            max(h for (_p, h, s) in today.values() if s == POOL_SIZE) / POOL_SIZE
        )
        tm = _trailing_mean_rate(per_day, dates[max(0, ti - k) : ti])
        ranked = sorted((m for m in size20 if m in tm), key=lambda m: -tm[m])
        if ranked:
            rows["hot_top1"].append(
                len(draw & frozenset(size20[ranked[0]])) / POOL_SIZE
            )
            top = _vote_top([size20[m] for m in ranked[:15]], POOL_SIZE)
            rows["hot_consensus20"].append(len(draw & frozenset(top)) / POOL_SIZE)
        gv = _vote_top(list(size20.values()), POOL_SIZE)
        rows["global_vote20"].append(len(draw & frozenset(gv)) / POOL_SIZE)
        rnd = set(rng.choice(np.arange(1, N_UNIVERSE + 1), POOL_SIZE, replace=False))
        rows["random20"].append(len(draw & frozenset(rnd)) / POOL_SIZE)

    kinds = {
        "headline_max": "post-hoc (事后, 无法事前选中)",
        "hot_top1": "事前可选 (单一最热方法)",
        "hot_consensus20": "事前可选 (热门共识投票)",
        "global_vote20": "事前可选 (全方法共识投票)",
        "random20": "随机基线",
    }
    out: list[dict] = []
    for name, vals in rows.items():
        a = np.array(vals, dtype=float)
        if a.size == 0:
            continue
        out.append(
            {
                "strategy": name,
                "kind": kinds[name],
                "mean_rate": round(float(a.mean()), 4),
                "days_ge40": round(float(np.mean(a >= 0.40)), 4),
                "days_ge50": round(float(np.mean(a >= 0.50)), 4),
                "n_days": int(a.size),
            }
        )
    return out


# ---------------------------------------------------------------------------
# Build recommendation
# ---------------------------------------------------------------------------
@dataclass
class Play:
    name: str
    goal: str
    pool: list[int]
    size: int
    expected_hits: float
    p_ge10: float
    p_ge35: float  # P(hit-rate ≥ 35%) — the user's rate bar
    p_40pct: float  # P(hits ≥ 40% of size)
    methods_used: list[str] = field(default_factory=list)


def _build_tldr(
    plays: list[Play],
    complementary: dict,
    persistence: dict,
) -> list[str]:
    """Plain-language one-liners tying the analytics together for the friendly
    速读 (TL;DR) header.  Pure formatting — no new computation, no edge claim."""
    pooled = persistence.get("pooled", {})
    comp = complementary.get("complementary") or []
    lines: list[str] = []
    if comp:
        top = comp[0]
        lines.append(
            f"- 🤝 **最互补的两个方法**: `{_short_method(top['method_a'], 30)}` + "
            f"`{_short_method(top['method_b'], 30)}` "
            f"(重叠仅 {top['overlap']} 号, 并集 {top['union_size']} 号) — 想宽网冲命中**数**就并它俩."
        )
    if pooled:
        lines.append(
            f"- 🔁 **没有“持续高命中”的方法**: 热连击平均只 **{pooled.get('run_mean', 0):.1f} 天** "
            f"(=随机的 {pooled.get('iid_run_mean', 0):.1f} 天), 高命中次日回落到 "
            f"**{pooled.get('day_after_high_rate', 0):.0%}** ≈ 25%. 追昨日热 = 追随机."
        )
    bs = next((p for p in plays if p.name.startswith("rate_best_shot_")), None)
    if bs:
        lines.append(
            f"- 🎯 **想博高命中率**: 主推小池 `{bs.name}` (选 {bs.size}, "
            f"P(命中率≥35%)=**{bs.p_ge35:.0%}**; 期望命中率仍 25%, ≥35% 是幸运日)."
        )
    cc = next((p for p in plays if p.name.startswith("count_chaser")), None)
    if cc:
        lines.append(
            f"- 🎫 **想多中几个号**: 副轨 `{cc.name}` (选 {cc.size}, "
            f"期望命中 **{cc.expected_hits:.0f}**, P(≥10)=**{cc.p_ge10:.0%}**; 命中率仍 ≈25%)."
        )
    return lines


def build_recommendation(
    target_date: str,
    forecast_dir: Path = FORECAST_DIR,
    data_csv: Path = DATA_CSV,
    k: int = DEFAULT_K,
) -> dict:
    """Assemble the honest trend-focused recommendation for ``target_date``.

    Uses only scorable history strictly before ``target_date`` to rank form, and
    ``target_date``'s own (pre-draw) pools to build the plays."""
    dates, per_day, draws = load_panel(forecast_dir, data_csv)
    history = [d for d in dates if d < target_date]
    today_pools_raw = load_today_pools(target_date, forecast_dir)
    trends_raw = compute_trends(per_day, history, methods=list(today_pools_raw.keys()))
    raw_hot = rank_hot(trends_raw, k=k)
    raw_hot_methods = [t.method for t in raw_hot]

    # E113: many model rows are exact aliases of the same top-20 pool
    # (notably q0.5 == qmean). Collapse them before ranking and building pairs
    # so duplicate labels cannot masquerade as independent signals.
    import method_high_hit_trend as hht
    import method_trend_analytics as analytics

    today_pools, duplicate_pool_groups = analytics.collapse_duplicate_pools(
        today_pools_raw, raw_hot_methods
    )
    trends = {m: trends_raw[m] for m in today_pools if m in trends_raw}
    hot = rank_hot(trends, k=k)
    hot_methods = [t.method for t in hot]
    aliases_by_method = {
        g["canonical"]: g["aliases"] for g in duplicate_pool_groups if g.get("aliases")
    }

    # --- ≥35% reality check (honors the user directive "don't recommend <35%") --
    # No method trends ≥35% and no pool *expects* ≥35% (i.i.d. 0.25); the only
    # honest lever toward a rate goal is pool SIZE (smaller ⇒ higher variance ⇒
    # higher P(rate ≥ 35%)).  Best-shot size = argmax P(≥35%) over a sensible
    # small range (≥8 = KL8 选八; below that the rate is too coarse to be a play).
    def _max_window(t: MethodTrend) -> float:
        return max(t.window_rates.values()) if t.window_rates else 0.0

    n_ge35 = sum(1 for t in trends.values() if _max_window(t) >= RATE_GOAL)
    best_recent = max((_max_window(t) for t in trends.values()), default=0.0)
    best_size = max(
        range(8, POOL_SIZE + 1), key=lambda n: (p_ge_rate(n, RATE_GOAL), -n)
    )

    # Plays — PRIMARY is the best-shot small consensus pool (max P(≥35%)); the
    # count-chaser is DEMOTED to a raw-hit-count side track (rate stays ≈25%).
    core_pool, core_used = consensus_core(hot_methods, today_pools, best_size)
    std_pool, std_used = consensus_core(hot_methods, today_pools, POOL_SIZE)
    cc_pool, cc_used = decorrelated_union(hot_methods, today_pools, 40, max_jaccard=0.6)
    specs = [
        (
            f"rate_best_shot_{best_size}",
            f"主推: 最大化 P(命中率≥35%) 的小池 (选{best_size}; 期望仍25%, ≥35%=幸运日)",
            core_pool,
            core_used,
        ),
        (
            "tight_20",
            "标准 size-20 单注 (P(≥35%)≈18%; 期望命中率仍25%)",
            std_pool,
            std_used,
        ),
        (
            "count_chaser_40",
            "副轨: 冲命中数 (P(≥10)≈60%; 命中率≈25% <35%, 不满足你的下限)",
            cc_pool,
            cc_used,
        ),
    ]
    plays: list[Play] = []
    for name, goal, pool, used in specs:
        if not pool:
            continue
        s = len(pool)
        plays.append(
            Play(
                name=name,
                goal=goal,
                pool=pool,
                size=s,
                expected_hits=round(expected_hits(s), 2),
                p_ge10=round(hyper_tail(10, s), 4),
                p_ge35=round(p_ge_rate(s, 0.35), 4),
                p_40pct=round(p_ge_rate(s, 0.40), 4),
                methods_used=used,
            )
        )

    rate_floor = {
        "threshold": RATE_GOAL,
        "n_methods_today": len(today_pools_raw),
        "n_unique_pools_today": len(today_pools),
        "n_methods_ge35": n_ge35,
        "best_recent_rate": round(best_recent, 4),
        "best_shot_size": best_size,
        "best_shot_p35": round(p_ge_rate(best_size, 0.35), 4),
    }
    prior_realization = score_prior_plays(target_date, forecast_dir, data_csv)

    hco = hot_cold_overdue(target_date, data_csv=data_csv)

    # Achievable-ceiling backtest (in-advance strategies vs post-hoc headline),
    # using only history strictly before the target date (no leakage).
    ceiling = achievable_ceiling(per_day, history, draws, k=k)

    today_method_set = set(today_pools)
    persistence = analytics.persistence_profile(
        per_day, history, methods=today_method_set
    )
    complementary = analytics.complementary_pairs(today_pools_raw, raw_hot_methods)
    cohit = analytics.cohit_pairs(per_day, history, methods=today_method_set)
    tldr = _build_tldr(plays, complementary, persistence)

    # E114: 45+ windowed-frequency tracker (week/2-week/month most-frequent) and
    # the AG per-quantile high-hit tracker (WE/TFT/DirectTabular). Both descriptive
    # — built from history strictly before the target date, restricted to methods
    # available today so the picks are actionable. today_pools_raw keeps every
    # quantile (incl. q0.5/qmean aliases) with its own pool for the quantile block.
    high_hit_window = hht.build_high_hit_window_tracking(
        per_day,
        history,
        today_methods=today_method_set,
        draw_dates=[d for d in draws if d < target_date],
    )
    quantile_tracking = hht.build_quantile_tracking(
        per_day,
        history,
        today_pools_raw,
        draw_dates=[d for d in draws if d < target_date],
    )

    # Top trend dashboard rows (descriptive)
    dashboard = [
        {
            "method": t.method,
            "category": t.category,
            "n_days": t.n_days,
            "rate_5": round(t.window_rates.get(5, 0.0), 3),
            "rate_10": round(t.window_rates.get(10, 0.0), 3),
            "rate_20": round(t.window_rates.get(20, 0.0), 3),
            "slope": t.slope,
            "arrow": t.arrow,
            "streak_40": t.streak_40,
            "last_hits": t.last_hits,
            "aliases": aliases_by_method.get(t.method, [t.method]),
            "alias_count": len(aliases_by_method.get(t.method, [t.method])),
        }
        for t in hot[:25]
    ]

    # Pooled per-number hit-rate over every (method, day) cell of the history.
    cells = [cell for d in history for cell in per_day[d].values()]
    pooled_numbers = sum(size for _pool, _hits, size in cells)
    pooled_rate = (
        round(sum(hits for _pool, hits, _size in cells) / pooled_numbers, 4)
        if pooled_numbers
        else None
    )

    return {
        "date": target_date,
        "history_days": len(history),
        "n_methods_today": len(today_pools_raw),
        "n_unique_pools_today": len(today_pools),
        "trend_window_k": k,
        "iid_baseline": BASELINE,
        "honesty": {
            "pooled_rate": pooled_rate,
            "forward_hot_next_day": "≈0.25 (hot does not predict tomorrow)",
            "conflict": "10+ hits and 40%+ density can coincide as tail events: "
            "P(>=10/20)≈0.474%, P(>=10/25)≈3.7% under the random baseline. "
            "Larger pools raise expected hit count, while expected density remains 25%.",
            "combination_value": "size effect only (E105); hot-union ≈ random-union density.",
        },
        "trend_dashboard": dashboard,
        "tldr": tldr,
        "persistence": persistence,
        "complementary_pairs": complementary,
        "cohit_pairs": cohit,
        "high_hit_window": high_hit_window,
        "quantile_tracking": quantile_tracking,
        "duplicate_pool_groups": duplicate_pool_groups,
        "rate_floor": rate_floor,
        "plays": [vars(p) for p in plays],
        "prior_realization": prior_realization,
        "achievable_ceiling": ceiling,
        "hot_cold_overdue": {
            "hot_top12": hco["hot"][:12],
            "cold_top12": hco["cold"][:12],
            "overdue_top12": hco["overdue"][:12],
        },
    }


# ---------------------------------------------------------------------------
# Render
# ---------------------------------------------------------------------------
def render_md(rec: dict) -> str:
    import method_high_hit_trend as hht
    import method_trend_analytics as analytics

    d = rec["date"]
    md: list[str] = [
        f"# 命中趋势推荐 (E110) — {d}\n",
        f"**历史评估**: {rec['history_days']} 个可计分日 | "
        f"**今日方法数**: {rec['n_methods_today']} "
        f"(唯一信号池 {rec.get('n_unique_pools_today', rec['n_methods_today'])}) | "
        f"**趋势窗口**: 近 {rec['trend_window_k']} 期 | **基线**: 25%\n",
    ]

    # Friendly 速读 (TL;DR) — names today's most-complementary pair, the
    # persistence headline, and the two tracks, in plain language.
    tldr = rec.get("tldr") or []
    if tldr:
        md.append("## 📌 今日速读 (一眼看懂)\n")
        md.extend(tldr)
        md.append("")

    pooled_rate = (rec.get("honesty") or {}).get("pooled_rate")
    pooled_txt = f"池化命中率 {pooled_rate:.4f}. " if pooled_rate is not None else ""
    md.append(
        f"> ⚠️ **诚实声明 ({rec['history_days']}天全panel, 只用目标日之前的历史)**: "
        f"KL8 每号≈i.i.d. Bernoulli(0.25), {pooled_txt}"
        "**“近期热”不预测明天** (次日≈0.25). "
        "**“10+命中”与“40%+命中率”可以同时发生，但属于低频尾部事件**: "
        "20号池命中≥10的随机概率约0.474%（此时密度≥50%）；25号池命中≥10约3.7%。"
        "扩大池提高期望命中个数，但随机期望密度仍为25%。组合的价值=**扩池提升命中数** (E105 size 定律), "
        "**非提升命中率** (热门并集密度≈随机并集). 下面用‘近期热’只是挑选并集成员的中性 tie-break.\n"
    )
    md.append("---\n")

    # ≥35% hard-floor banner (user directive 2026-06-05: don't recommend <35%).
    rf = rec.get("rate_floor") or {}
    if rf:
        md.append(
            "> 🎯 **关于‘命中率≥35%’ (用户硬约束)**: 今日 "
            f"{rf['n_methods_today']} 个方法"
            f"(唯一信号池 {rf.get('n_unique_pools_today', rf['n_methods_today'])}) 中 "
            f"**{rf['n_methods_ge35']} 个** 近期命中率≥35% "
            f"(最热也只 {rf['best_recent_rate']:.0%}); 任何可事前选的池**期望命中率=25%** "
            "(i.i.d., E104–E110 十次确认). ‘≥35%’ 只能作为**幸运日**概率出现, 随池缩小而升 — "
            f"今日 best-shot = **选{rf['best_shot_size']} (size-{rf['best_shot_size']})**, "
            f"P(命中率≥35%)=**{rf['best_shot_p35']:.1%}**. 主推即此池, **不虚报 edge**.\n"
        )
        md.append("---\n")

    # Plays
    md.append("## 🎯 今日组合方案 (主推 ≥35% best-shot; 附诚实概率)\n")
    md.append("| 方案 | 目标 | 池大小 | 期望命中 | P(命中率≥35%) | P(≥10 命中数) |")
    md.append("|------|------|--------|----------|--------------|---------------|")
    for p in rec["plays"]:
        md.append(
            f"| `{p['name']}` | {p['goal']} | {p['size']} | "
            f"{p['expected_hits']:.2f} | {p.get('p_ge35', 0.0):.1%} | {p['p_ge10']:.1%} |"
        )
    md.append("")
    for p in rec["plays"]:
        nums = ", ".join(str(n) for n in p["pool"])
        md.append(f"**`{p['name']}`** ({p['size']}号) — {p['goal']}")
        md.append(f"- `{nums}`")
        if p["methods_used"]:
            md.append(
                "- 成员方法: "
                + ", ".join(_short_method(m, 34) for m in p["methods_used"][:6])
            )
        md.append("")
    md.append(
        "> 解读: **主推 `rate_best_shot`** 是今日把‘命中率≥35%’的**概率**做到最大的池 "
        "(池越小方差越大⇒越可能单日冲到 35%+), 但**期望命中率仍是 25%**, ≥35% 是幸运日不是 edge. "
        "想要**更多命中数**用副轨 `count_chaser_40` (期望≈10, P(≥10)≈60%, 命中率≈25%). "
        "**没有任何池能让‘期望’命中率≥35%** — 这是 i.i.d. 的硬约束, 不是工具保守.\n"
    )

    # 🤝 Complementary pairs — widest-coverage pairs from today's pre-draw pools
    # (supports the count-chaser: union size, not rate).
    comp = rec.get("complementary_pairs")
    if comp:
        md.extend(analytics.render_complementary(comp))

    # Feedback loop — grade the prior day's saved plays against its actual draw.
    pr = rec.get("prior_realization")
    if pr and pr.get("plays"):
        draw_str = ", ".join(f"{n:02d}" for n in pr["draw"])
        md.append(f"## ✅ 昨日方案兑现回顾 — {pr['prev_date']} 开奖核对 (无泄漏)\n")
        md.append(f"> 昨日实际开奖 (20号): {draw_str}\n")
        md.append(
            "| 昨日方案 | 池大小 | 期望命中 | 实际命中 | 命中率 | 命中数≥10 | 命中率≥35% | 命中号码 |"
        )
        md.append(
            "|------|------|----------|----------|--------|-----------|-----------|---------|"
        )
        for p in pr["plays"]:
            nums = ", ".join(str(n) for n in p["hit_nums"]) or "—"
            md.append(
                f"| `{p['name']}` | {p['size']} | {p['expected_hits']:.2f} | "
                f"**{p['hits']}** | {p['rate']:.1%} | "
                f"{'✅' if p['count_goal_met'] else '—'} | "
                f"{'✅' if p['rate_goal_met'] else '—'} | {nums} |"
            )
        chaser = max(pr["plays"], key=lambda x: x["size"])
        best_rate = max(pr["plays"], key=lambda x: x["rate"])
        md.append(
            f"\n> 兑现: 冲命中数轨 `{chaser['name']}` 实际命中 **{chaser['hits']}** "
            f"(目标≥10: {'达成 ✅' if chaser['count_goal_met'] else '未达成'}); "
            f"当日最高命中率 **{best_rate['rate']:.1%}** (`{best_rate['name']}`, ≥35%: "
            f"{'达成 ✅' if best_rate['rate_goal_met'] else '未达成 — 回落 i.i.d. 区'}). "
            "印证: **大池靠 size 稳定逼近期望命中数; 小池命中率仍取决于运气** (与 25% 基线一致).\n"
        )

    # Achievable-ceiling panel — answers "why didn't we pick the 50% method?"
    ceiling = rec.get("achievable_ceiling") or []
    if ceiling:
        labels = {
            "headline_max": "🏆 头条 max (事后取全方法最大)",
            "hot_top1": "单一最热方法",
            "hot_consensus20": "热门共识投票-20",
            "global_vote20": "全方法共识投票-20",
            "random20": "随机-20 基线",
        }
        by = {r["strategy"]: r for r in ceiling}
        n = next((r["n_days"] for r in ceiling), 0)
        md.append(
            f"## 📉 可达上限对照 — 事前策略 vs 头条 ({n} 天无泄漏 walk-forward)\n"
        )
        md.append(
            "> **这就是“为什么昨天没推出那个 50% 方法”的答案.** 报表里 40%/50% 的‘命中率’"
            "是**事后**在 ~350 个方法里取的 max (`头条 max` 行) — 开奖后才知道是哪个. "
            "你**事前能选**的任何策略 (下面其余行) 长期都钉在 ≈25%, 没有一个能逼近头条.\n"
        )
        md.append("| 策略 | 类型 | 平均命中率 | ≥40%天占比 | ≥50%天占比 |")
        md.append("|------|------|-----------:|-----------:|-----------:|")
        order = [
            "headline_max",
            "hot_top1",
            "hot_consensus20",
            "global_vote20",
            "random20",
        ]
        for name in order:
            r = by.get(name)
            if not r:
                continue
            md.append(
                f"| {labels.get(name, name)} | {r['kind']} | "
                f"{r['mean_rate']:.1%} | {r['days_ge40']:.0%} | {r['days_ge50']:.0%} |"
            )
        hl = by.get("headline_max", {}).get("mean_rate", 0.0)
        best_adv = max(
            (
                by[m]["mean_rate"]
                for m in ("hot_top1", "hot_consensus20", "global_vote20")
                if m in by
            ),
            default=0.0,
        )
        md.append(
            f"\n> 头条均值 **{hl:.1%}** vs 最佳事前策略 **{best_adv:.1%}** — 差距 "
            f"**{hl - best_adv:.0%}** 全部来自**事后选择**, 非技能, 事前不可得. "
            "那些单日 40–50% 的‘头条方法’在开奖前按近况通常排在 100+ 名 (次日回落 ≈25%), "
            "无法被任何趋势规则提前选中 — 昨日方案的真实兑现见上面‘兑现回顾’一节.\n"
        )

    # Trend dashboard
    md.append(
        f"## 📈 命中趋势看板 — 近期最热 Top-25 (按近{rec['trend_window_k']}期命中率)\n"
    )
    if rf:
        md.append(
            f"> ⚠️ 兑现你的‘≥35%’要求: 今日 **{rf['n_methods_ge35']}/{rf['n_methods_today']}** "
            f"个方法近期命中率≥35% (最热也只 {rf['best_recent_rate']:.0%}). 下表是 **全部 <35% 的"
            "描述性最热**, 不构成推荐 — 它恰好回答‘为什么没有≥35%可推’: 事前根本不存在.\n"
        )
    md.append(
        "| # | 方法 | 类别 | 近5期 | 近10期 | 近20期 | 趋势 | 40%连击 | 近期命中 |"
    )
    md.append(
        "|---|------|------|-------|--------|--------|------|---------|----------|"
    )
    for i, r in enumerate(rec["trend_dashboard"], 1):
        last = "/".join(str(x) for x in r["last_hits"])
        method_label = _short_method(r["method"], 34)
        if r.get("alias_count", 1) > 1:
            method_label = f"{method_label} (+{r['alias_count'] - 1})"
        md.append(
            f"| {i} | {method_label} | {r['category']} | {r['rate_5']:.0%} | "
            f"{r['rate_10']:.0%} | {r['rate_20']:.0%} | {r['arrow']} | "
            f"{r['streak_40']} | {last} |"
        )
    dashboard = rec["trend_dashboard"]
    top_txt = (
        f"榜首方法近10期命中率为 {dashboard[0]['rate_10']:.0%}; " if dashboard else ""
    )
    md.append(
        f"\n> 看板是**描述性**的 (它们最近打得好), 不是预测. {top_txt}"
        f"单日 40%+ 的‘头条方法’是 {rec['n_methods_today']} 个方法里"
        "取 max 的选择假象, 次日回落到 25%.\n"
    )

    # E114: 45+ windowed-frequency tracker (week/2-week/month most-frequent) and
    # the AG per-quantile high-hit tracker (WE/TFT/DirectTabular) + daily picks.
    hhw = rec.get("high_hit_window")
    if hhw:
        md.extend(hht.render_high_hit_window_md(hhw))
    qt = rec.get("quantile_tracking")
    if qt:
        md.extend(hht.render_quantile_tracking_md(qt))

    # 🔁 Persistence/cycle — answers "how many days does a method stay hot?"
    persistence = rec.get("persistence")
    if persistence:
        md.extend(analytics.render_persistence(persistence))

    # 👥 Co-hit pairs — the truth behind "method A & B always hit 10/20 together".
    cohit = rec.get("cohit_pairs")
    if cohit:
        md.extend(analytics.render_cohit(cohit))

    # hot/cold/overdue
    h = rec["hot_cold_overdue"]
    md.append("## 🔥 冷热/遗漏 筛选提示 (并集内取舍参考)\n")
    md.append(f"- **热号 (近30期最多)**: {', '.join(str(n) for n in h['hot_top12'])}")
    md.append(f"- **冷号 (近30期最少)**: {', '.join(str(n) for n in h['cold_top12'])}")
    md.append(
        f"- **遗漏号 (最久未出)**: {', '.join(str(n) for n in h['overdue_top12'])}"
    )
    md.append(
        "\n> 冷热/遗漏在历次回测里**无方向性预测力** (E104/E109), 仅供在并集内需要删减时做"
        "口味取舍 (例如想偏热则优先保热号). 不改变期望命中.\n"
    )
    return "\n".join(md)


def generate(target_date: str, forecast_dir: Path = FORECAST_DIR) -> dict:
    rec = build_recommendation(target_date, forecast_dir=forecast_dir)
    out_dir = forecast_dir / target_date
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "trend_recommendation.json").write_text(
        json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "TREND_RECOMMENDATION.md").write_text(render_md(rec), encoding="utf-8")
    return rec


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", default=str(date.today()))
    parser.add_argument("--k", type=int, default=DEFAULT_K, help="trailing window")
    args = parser.parse_args()
    rec = build_recommendation(args.date, k=args.k)
    out_dir = FORECAST_DIR / args.date
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "trend_recommendation.json").write_text(
        json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "TREND_RECOMMENDATION.md").write_text(render_md(rec), encoding="utf-8")
    print(
        f"[{args.date}] history={rec['history_days']}d methods={rec['n_methods_today']}"
    )
    for p in rec["plays"]:
        print(
            f"  {p['name']:18s} size={p['size']:2d} E[hits]={p['expected_hits']:.1f} "
            f"P(>=10)={p['p_ge10']:.1%} P(>=40%)={p['p_40pct']:.1%}"
        )
    print(f"  -> {out_dir / 'TREND_RECOMMENDATION.md'}")


if __name__ == "__main__":
    main()
