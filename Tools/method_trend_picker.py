#!/usr/bin/env python3
"""E110 — Trend-focused daily recommender over ALL_METHODS_PREDICTIONS.

Goal (user 2026-06-03): stop ranking by *mean hits*; instead **capture the hit
trend** of every method in ALL_METHODS_PREDICTIONS, surface the day's
high-hitting methods (40%+), and combine them to chase 10+ hits while keeping a
40%+ rate.

What the full 141-day panel actually says (verified, no leakage — see
``experiments/e110_hit_trend_picker``):

  1. Pooled hit-rate over 18k (method,day) cells = 0.2488 ≈ 0.25 → KL8 numbers
     are ~i.i.d. Bernoulli(0.25).  (10th confirmation; E104-E109.)
  2. Selecting the *trailing-hot* method does NOT predict tomorrow: next-day
     mean ≈ 0.24-0.25, indistinguishable from a random method.  "Hot today"
     regresses to 0.25 the next draw.
  3. "10+ hits AND 40%+ rate" are mathematically in conflict at any pool size:
       - 10+ hits ⇒ union size ≳ 40 (at 25% density) ⇒ density pinned ≈ 25%,
         P(density ≥ 40%) ≈ 0%.
       - 40%+ density ⇒ a lucky day; at size-20 P(≥8/20)=7.1%, can't reach 10.
       - they meet only at size-25 / 10-hits, where P = 3.7%/day (luck).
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
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd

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
    pool: set[int] = set()
    for x in raw:
        try:
            v = int(x)
        except (ValueError, TypeError):
            continue
        if 1 <= v <= N_UNIVERSE:
            pool.add(v)
    return pool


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
    p_40pct: float  # P(hits ≥ 40% of size)
    methods_used: list[str] = field(default_factory=list)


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
    today_pools = load_today_pools(target_date, forecast_dir)
    trends = compute_trends(per_day, history, methods=list(today_pools.keys()))
    hot = rank_hot(trends, k=k)
    hot_methods = [t.method for t in hot]

    # Plays — sizes chosen so expected hits span the honest spectrum.
    plays: list[Play] = []
    specs = [
        ("count_chaser_40", "冲 10+ 命中数 (大并集; 密度≈25% 非40%)", 40, 0.6),
        ("balanced_25", "40% 阈值博弈点 (10/25=40%, 但仅 luck)", 25, 0.6),
        ("tight_20", "标准 size-20 (单注; 8/20=40% 仅幸运日)", 20, 0.9),
    ]
    for name, goal, size, mj in specs:
        pool, used = decorrelated_union(hot_methods, today_pools, size, max_jaccard=mj)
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
                p_40pct=round(hyper_tail(int(np.ceil(0.40 * s)), s), 4),
                methods_used=used,
            )
        )

    hco = hot_cold_overdue(target_date, data_csv=data_csv)

    # Achievable-ceiling backtest (in-advance strategies vs post-hoc headline),
    # using only history strictly before the target date (no leakage).
    ceiling = achievable_ceiling(per_day, history, draws, k=k)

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
        }
        for t in hot[:25]
    ]

    return {
        "date": target_date,
        "history_days": len(history),
        "n_methods_today": len(today_pools),
        "trend_window_k": k,
        "iid_baseline": BASELINE,
        "honesty": {
            "pooled_rate": 0.2488,
            "forward_hot_next_day": "≈0.25 (hot does not predict tomorrow)",
            "conflict": "10+ hits ⇒ size≳40 ⇒ density pinned ≈25%; 40%+ ⇒ luck. "
            "They meet only at 10/25 (P=3.7%/day).",
            "combination_value": "size effect only (E105); hot-union ≈ random-union density.",
        },
        "trend_dashboard": dashboard,
        "plays": [vars(p) for p in plays],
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
    d = rec["date"]
    md: list[str] = [
        f"# 命中趋势推荐 (E110) — {d}\n",
        f"**历史评估**: {rec['history_days']} 个可计分日 | "
        f"**今日方法数**: {rec['n_methods_today']} | "
        f"**趋势窗口**: 近 {rec['trend_window_k']} 期 | **基线**: 25%\n",
        "> ⚠️ **诚实声明 (141天全panel验证, 无泄漏)**: KL8 每号≈i.i.d. Bernoulli(0.25), "
        "池化命中率 0.2488. **“近期热”不预测明天** (次日≈0.25). "
        "**“10+命中”与“40%+命中率”数学上冲突**: 10+命中需并集≥40号⇒密度被钉在≈25% "
        "(P(密度≥40%)≈0); 40%+需幸运日 (size-20 命中8 概率仅 7.1%); 两者仅在 10/25 相交 "
        "(P=3.7%/天≈每月一次, 纯运气). 组合的价值=**扩池提升命中数** (E105 size 定律), "
        "**非提升命中率** (热门并集密度≈随机并集). 下面用‘近期热’只是挑选并集成员的中性 tie-break.\n",
        "---\n",
    ]

    # Plays
    md.append("## 🎯 今日组合方案 (按目标分轨, 附诚实概率)\n")
    md.append("| 方案 | 目标 | 池大小 | 期望命中 | P(≥10) | P(≥40%) |")
    md.append("|------|------|--------|----------|--------|---------|")
    for p in rec["plays"]:
        md.append(
            f"| `{p['name']}` | {p['goal']} | {p['size']} | "
            f"{p['expected_hits']:.2f} | {p['p_ge10']:.1%} | {p['p_40pct']:.1%} |"
        )
    md.append("")
    for p in rec["plays"]:
        nums = ", ".join(str(n) for n in p["pool"])
        md.append(f"**`{p['name']}`** ({p['size']}号) — {p['goal']}")
        md.append(f"- `{nums}`")
        if p["methods_used"]:
            md.append("- 成员方法: " + ", ".join(m[:34] for m in p["methods_used"][:6]))
        md.append("")
    md.append(
        "> 解读: 想要**更多命中数**选 `count_chaser_40` (期望≈10, P(≥10)≈60%, 但命中率仍≈25%); "
        "想博**40%+命中率**只能选小池 `tight_20`/`balanced_25` 赌幸运日 (期望命中 5.0/6.2, "
        "命中率>40% 概率 7%/4%). 没有方案能同时稳定 10+ 且 40%+ — 这是 i.i.d. 的硬约束.\n"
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
            "昨日两个 50% 方法 (LSTM_h192_w15 / LSTM_cov_h128_w5) 在开奖前按近况分别只排第 "
            "~179 / ~36 名, 无法被任何趋势规则提前选中.\n"
        )

    # Trend dashboard
    md.append(
        f"## 📈 命中趋势看板 — 近期最热 Top-25 (按近{rec['trend_window_k']}期命中率)\n"
    )
    md.append(
        "| # | 方法 | 类别 | 近5期 | 近10期 | 近20期 | 趋势 | 40%连击 | 近期命中 |"
    )
    md.append(
        "|---|------|------|-------|--------|--------|------|---------|----------|"
    )
    for i, r in enumerate(rec["trend_dashboard"], 1):
        last = "/".join(str(x) for x in r["last_hits"])
        md.append(
            f"| {i} | {r['method'][:34]} | {r['category']} | {r['rate_5']:.0%} | "
            f"{r['rate_10']:.0%} | {r['rate_20']:.0%} | {r['arrow']} | "
            f"{r['streak_40']} | {last} |"
        )
    md.append(
        "\n> 看板是**描述性**的 (它们最近打得好), 不是预测. 注意最热方法近期命中率也只 ~30% "
        "(6/20), 远低于 40% — 单日 40%+ 的‘头条方法’是 485 个方法里取 max 的选择假象, "
        "次日回落到 25%.\n"
    )

    # hot/cold/overdue
    h = rec["hot_cold_overdue"]
    md.append("## 🔥 冷热/遗漏 筛选提示 (并集内取舍参考)\n")
    md.append(f"- **热号 (近30期最多)**: {', '.join(str(n) for n in h['hot_top12'])}")
    md.append(f"- **冷号 (近30期最少)**: {', '.join(str(n) for n in h['cold_top12'])}")
    md.append(
        f"- **遗漏号 (最久未出)**: {', '.join(str(n) for n in h['overdue_top12'])}"
    )
    md.append(
        "\n> 冷热/遗漏在 141 天回测里**无方向性预测力** (E104/E109), 仅供在并集内需要删减时做"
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
