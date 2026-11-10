#!/usr/bin/env python3
"""E119 — daily top-method intersection recommender.

User spec (2026-07-07, task 3): when publishing the day's recommendation,
surface the **methods with the best recent high-hit record** and recommend the
**intersection numbers** of their *today* pools — the "ideal high-density
numbers": numbers that several independently high-performing methods all chose
for the coming draw.

Candidate sources (union):
- **昨日Top-K**: the K methods with the highest hit-rate on the most recent
  scored draw (yesterday's champions — the user's "当日最高命中的方法").
- **多次50+短周期雷达**: methods with ≥2 historical 50%+ days whose average
  50+ gap is short (≤ RADAR_MAX_GAP draws) — the MULTI_50_TRACKER's
  short-cycle high-frequency methods (task 1's radar), so a 10+ day is caught
  even when yesterday was quiet for them.

Identical today-pools are collapsed to one vote (dedup, as in E114) and every
deduped pool votes once per number. "交集号码" = numbers carried by ≥2 pools,
ranked by vote count descending — the user's high-density intersection.

Honesty (E104-E112): per-number forward probability is pinned at 25% (i.i.d.);
the intersection is coverage overlap between independently built pools, NOT a
probability edge. Yesterday's champion carries no forward advantage (day-after
regression to ≈25%, E106/E108). The report states this explicitly.

Usage:
    python Tools/daily_top_intersection.py [--date 2026-07-07] [--top-k 8]

Output:
    Forecasted/kl8/{date}/TODAY_TOP_INTERSECTION.md      — human-readable
    Forecasted/kl8/{date}/today_top_intersection.json    — structured
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import date
from math import sqrt
from pathlib import Path

from method_high_hit_trend import (
    HIGH,
    HIGH_HITS,
    VERY_HIGH_HITS,
    high_hit_frequency,
    method_hit_history,
    next_period_high_prob,
    recent_trend,
)
from method_trend_picker import (
    FORECAST_DIR,
    N_UNIVERSE,
    POOL_SIZE,
    _category_of,
    load_panel,
    load_today_pools,
)

TOP_K = 8  # yesterday's top-K methods (post pool-dedup) feed the intersection
MIN_50 = 2  # radar bar: at least this many historical 50+ days
RADAR_MAX_GAP = 20  # radar bar: average 50+ gap ≤ this many draws (short cycle)
CORE_MIN_VOTES = 2  # a number is "intersection" when ≥2 deduped pools carry it
CORE_DISPLAY_MAX = 20  # keep the MD list scannable; full list stays in JSON

# E123 — persistent co-high groups ("总是一起高命中" 的方法组)
COHIGH_GROUP_HITS = (
    HIGH_HITS  # "高命中" = ≥9/20 (45%+), same tier as YESTERDAY_HITS top
)
COHIGH_GROUP_MIN = 2  # a pair is "persistent" after co-highing this many days
COHIGH_GROUP_MAX = 5  # show at most this many groups in the report
COHIGH_METHOD_MAX = 2  # diversity cap: one method appears in at most this many groups

# E124/E127 — tiered co-high blocks: 50%+ / 45%+ / 40%+ / 35%+ / 30%+ (hits out
# of 20), each tier mined with MULTI-method groups (not necessarily pairwise).
COHIGH_TIERS = ((10, 50), (9, 45), (8, 40), (7, 35), (6, 30))

# E127 — per-tier 交集号码 recent-hit trend windows (draws, most recent last)
TIER_STAT_SHORT = 7
TIER_STAT_LONG = 30
TIER_TREND_EPS = 0.02  # |rate7 - rate30| below this → flat arrow

# E125 — descriptive 1-5 ⭐ label for yesterday's champions (not a recommendation)
STRENGTH_MAX = 5
STRENGTH_45_ALPHA = 0.05  # one-sided binomial level for the "45+ frequency" star

# E126 — ex-ante forecast of the YESTERDAY_HITS "最佳命中号码" column: which
# numbers will land in TOMORROW's champion pool AND be drawn. The lift over a
# random number is a COVERAGE effect (high-vote numbers sit in more pools, so
# whichever pool ends up champion likely carries them) — per-number draw
# probability stays 25% (E104-E112).
BEST_HIT_TOP_N = 10  # predict this many numbers for tomorrow's best-hit column
BEST_HIT_MIN_DAYS = 5  # walk-forward replay needs at least this many days

# E128 — rate-weighted pool voting for the best-hit forecast: every deduped
# size-20 pool votes with its method's PREV-day hit-rate as the weight (pools
# without a prev score fall back to the 25% baseline). 181-day walk-forward:
# top-8 16.7%/day into the champion best-hit column vs 14.4% for the E126
# unweighted top-8 vote (top-10: 15.9% vs 13.9%) and 11.6% random baseline
# (lift 1.44, split-half stable 17.1%/16.2%). Still a pure COVERAGE effect —
# drawn rate stays ≈25%.
BEST_HIT_BASE_W = 0.25  # weight for pools whose method has no prev-day score

# E130 — intersection/union/frequency filter tracking. User (2026-07-15): 研究
# 每日所有 35+ 方法的关系 — 两两交集号码的命中率、多方法交并集/票数频率筛出的
# 号码的命中情况 — 把高命中的号码放到本报表跟踪。 experiments/
# e130_method_intersection 把整个交并集研究空间统一成 34 个筛选器的网格
# (候选方法集 × 票数阈值 × 权重; 两两交集的并 = ≥2 票, m 池全交集 = 全 m 票,
# 并集 = ≥1 票) 并做 182 天无泄漏 walk-forward: 领先者 topm_all5 (昨日 rate
# Top-5 池全交集) pooled 34.4%, topm_all4 30.4%, top8_ge6 29.4%, w_top5 27.7%
# — 但 max-of-34 Monte-Carlo 选择效应审计 p=0.067 未过 5% 显著线, 逐号事前命中
# 率仍视为 25% (第 24 次 i.i.d. 确认)。本块把领先筛选器的今日号码 + 回放统计
# 实体化为**描述性跟踪** (缩票参考, 不是概率加成)。
E130_FILTERS = (
    ("topm_all5", "topm_all", 5, "昨日rate Top-5 池全交集"),
    ("topm_all4", "topm_all", 4, "昨日rate Top-4 池全交集"),
    ("topm_all3", "topm_all", 3, "昨日rate Top-3 池全交集"),
    ("top8_ge6", "top8_ge", 6, "昨日Top-8 今日池 ≥6 票"),
    ("top8_ge5", "top8_ge", 5, "昨日Top-8 今日池 ≥5 票"),
    ("w_top5", "w_top", 5, "全池昨日命中率加权投票前 5 号"),
    ("w_top10", "w_top", 10, "全池昨日命中率加权投票前 10 号"),
)
E130_GRID_SIZE = 34  # the replayed experiment grid these leaders were picked from
E130_AUDIT_P = 0.067  # max-of-34 Monte-Carlo selection-effect p-value (not <0.05)
E130_TOP8 = 8  # the top8_ge filters vote among this many best prev-day pools


def _yesterday_scores(per_day: dict, dates: list[str]) -> tuple[str | None, dict]:
    """(yesterday, {method: (hits, size, rate)}) for the last scored draw."""
    if not dates:
        return None, {}
    yesterday = dates[-1]
    out: dict[str, tuple[int, int, float]] = {}
    for m, (_pool, h, s) in per_day.get(yesterday, {}).items():
        if s > 0:
            out[m] = (h, s, h / s)
    return yesterday, out


def _radar_methods(per_day: dict, dates: list[str]) -> dict[str, dict]:
    """Short-cycle multi-50+ methods: ≥MIN_50 historical 50+ days AND an
    average 50+ gap ≤ RADAR_MAX_GAP draws (the MULTI_50 tracker's hot cadence)."""
    hist = method_hit_history(per_day, dates)
    out: dict[str, dict] = {}
    for m, seq in hist.items():
        hits = [h for _, h in seq]
        n = len(hits)
        n50 = sum(1 for h in hits if h >= VERY_HIGH_HITS)
        if n50 < MIN_50:
            continue
        avg_gap = n / n50
        if avg_gap > RADAR_MAX_GAP:
            continue
        out[m] = {"n50": n50, "n_days": n, "avg_gap_days": round(avg_gap, 1)}
    return out


def cohigh_pair_counts(
    per_day: dict,
    dates: list[str],
    hi: int = COHIGH_GROUP_HITS,
) -> dict[tuple[str, str], dict]:
    """E123 — how often each method PAIR was high-hit on the SAME day.

    A day counts for a pair only when both methods cleared ``hi`` hits with
    DIFFERENT pools that day (identical pools are one signal, not two).
    Returns ``{(m1, m2): {"n_cohigh", "n_both"}}`` (names sorted) where
    ``n_both`` is the number of days both methods were scored — so callers can
    show the co-high ratio alongside the raw count."""
    cohigh: Counter[tuple[str, str]] = Counter()
    scored_days: dict[str, set[int]] = {}
    for di, d in enumerate(dates):
        day = per_day.get(d)
        if not day:
            continue
        pools = {
            m: frozenset(pool) for m, (pool, _h, s) in day.items() if s == POOL_SIZE
        }
        for m in pools:
            scored_days.setdefault(m, set()).add(di)
        high = sorted(m for m, (_p, h, s) in day.items() if s == POOL_SIZE and h >= hi)
        # pairs are counted only among the day's high methods — cheap even with
        # hundreds of tracked methods (only high×high pairs, not all×all)
        for i in range(len(high)):
            for j in range(i + 1, len(high)):
                m1, m2 = high[i], high[j]
                if pools[m1] == pools[m2]:
                    continue  # one pool under two labels is one signal, not two
                cohigh[(m1, m2)] += 1
    return {
        (m1, m2): {
            "n_cohigh": c,
            "n_both": len(scored_days[m1] & scored_days[m2]),
        }
        for (m1, m2), c in cohigh.items()
    }


def build_cohigh_groups(
    per_day: dict,
    dates: list[str],
    today_pools: dict[str, set[int]] | None = None,
    min_cohigh: int = COHIGH_GROUP_MIN,
    max_groups: int = COHIGH_GROUP_MAX,
    max_per_method: int = COHIGH_METHOD_MAX,
) -> list[dict]:
    """E123 — the "always co-high" method groups and their TODAY intersection.

    Ranks pairs by historical same-day 45%+ co-high count (then ratio), keeps
    only pairs where BOTH methods have a (distinct) today pool with a non-empty
    intersection — the numbers both persistently-co-high methods chose for the
    coming draw. ``max_per_method`` caps how many groups a single method can
    dominate (correlated families would otherwise crowd the list with
    near-identical intersections). Descriptive only: per-number forward
    probability stays 25%."""
    today_pools = today_pools or {}
    counts = cohigh_pair_counts(per_day, dates)
    ranked = sorted(
        ((k, v) for k, v in counts.items() if v["n_cohigh"] >= min_cohigh),
        key=lambda kv: (
            -kv[1]["n_cohigh"],
            -(kv[1]["n_cohigh"] / kv[1]["n_both"]),
            kv[0],
        ),
    )
    groups: list[dict] = []
    seen_inter: set[frozenset[int]] = set()
    method_uses: Counter[str] = Counter()
    for (m1, m2), v in ranked:
        if method_uses[m1] >= max_per_method or method_uses[m2] >= max_per_method:
            continue
        p1, p2 = today_pools.get(m1), today_pools.get(m2)
        if not p1 or not p2 or p1 == p2:
            continue
        inter = p1 & p2
        if not inter:
            continue
        key = frozenset(inter)
        if key in seen_inter:
            continue  # identical intersection adds no new numbers
        seen_inter.add(key)
        method_uses[m1] += 1
        method_uses[m2] += 1
        groups.append(
            {
                "m1": m1,
                "m2": m2,
                "n_cohigh": v["n_cohigh"],
                "n_both": v["n_both"],
                "cohigh_ratio": round(v["n_cohigh"] / v["n_both"], 4),
                "inter_size": len(inter),
                "inter": sorted(inter),
            }
        )
        if len(groups) >= max_groups:
            break
    return groups


# --------------------------------------------------------------------------- #
# E124 — tiered MULTI-method co-high groups (35+/40+/45+/50+)                  #
# --------------------------------------------------------------------------- #
def _tier_day_maps(per_day: dict, dates: list[str], hi: int) -> tuple[dict, dict, dict]:
    """Per-tier day maps: which methods were ≥``hi`` on which day (with pools).

    Returns ``(high_days, day_pools, scored_days)`` where ``high_days[m]`` is
    the set of day indices method ``m`` cleared ``hi`` hits, ``day_pools[di]``
    maps that day's high methods to their frozen pools, and ``scored_days[m]``
    is every day ``m`` was scored (for the co-high ratio denominator)."""
    high_days: dict[str, set[int]] = {}
    day_pools: dict[int, dict[str, frozenset[int]]] = {}
    scored_days: dict[str, set[int]] = {}
    for di, d in enumerate(dates):
        day = per_day.get(d)
        if not day:
            continue
        for m, (pool, h, s) in day.items():
            if s != POOL_SIZE:
                continue
            scored_days.setdefault(m, set()).add(di)
            if h >= hi:
                high_days.setdefault(m, set()).add(di)
                day_pools.setdefault(di, {})[m] = frozenset(pool)
    return high_days, day_pools, scored_days


def _group_cohigh_days(
    members: tuple[str, ...] | list[str],
    high_days: dict[str, set[int]],
    day_pools: dict[int, dict[str, frozenset[int]]],
) -> set[int]:
    """Days where ALL ``members`` were high with ≥2 distinct pools that day
    (one pool under several labels is one signal, not several — E119/E123)."""
    days = set.intersection(*(high_days[m] for m in members))
    return {di for di in days if len({day_pools[di][m] for m in members}) >= 2}


def build_cohigh_multi_groups(
    per_day: dict,
    dates: list[str],
    today_pools: dict[str, set[int]] | None = None,
    hi: int = COHIGH_GROUP_HITS,
    min_cohigh: int = COHIGH_GROUP_MIN,
    max_groups: int = COHIGH_GROUP_MAX,
    max_per_method: int = COHIGH_METHOD_MAX,
) -> list[dict]:
    """E124 — MULTI-method "always co-high" groups (not necessarily pairwise).

    Seeds with the pair that co-highed (both ≥``hi``/20 the same day, distinct
    pools) most often, then greedily grows the group with further methods while
    (a) the group's shared co-high days stay ≥``min_cohigh`` and (b) the TODAY
    pool intersection stays non-empty. Groups whose member set is contained in
    an already-emitted group are skipped, identical intersections dedupe, and
    ``max_per_method`` keeps correlated families from crowding the list.
    Descriptive only: per-number forward probability stays 25% (E122 null)."""
    today_pools = today_pools or {}
    high_days, day_pools, scored_days = _tier_day_maps(per_day, dates, hi)

    # -- seed pairs, counted per day among that day's high methods ----------
    pair_days: dict[tuple[str, str], set[int]] = {}
    for di, pools in day_pools.items():
        high = sorted(m for m in pools if today_pools.get(m))
        for i in range(len(high)):
            for j in range(i + 1, len(high)):
                m1, m2 = high[i], high[j]
                if pools[m1] == pools[m2]:
                    continue  # one pool under two labels is one signal
                pair_days.setdefault((m1, m2), set()).add(di)
    ranked = sorted(
        ((k, v) for k, v in pair_days.items() if len(v) >= min_cohigh),
        key=lambda kv: (
            -len(kv[1]),
            -(len(kv[1]) / len(scored_days[kv[0][0]] & scored_days[kv[0][1]])),
            kv[0],
        ),
    )
    candidates = sorted(m for m in high_days if today_pools.get(m))

    groups: list[dict] = []
    seen_members: list[set[str]] = []
    seen_inter: set[frozenset[int]] = set()
    method_uses: Counter[str] = Counter()
    for (m1, m2), seed_days in ranked:
        if method_uses[m1] >= max_per_method or method_uses[m2] >= max_per_method:
            continue
        if today_pools[m1] == today_pools[m2]:
            continue  # identical today pools — one signal, not a pair
        inter = today_pools[m1] & today_pools[m2]
        if not inter:
            continue
        members = [m1, m2]
        days = seed_days
        # -- greedy growth: keep the group co-high AND today-intersecting ----
        for c in sorted(
            (m for m in candidates if m not in members),
            key=lambda m: (-len(high_days[m] & days), m),
        ):
            if len(high_days[c] & days) < min_cohigh:
                break  # sorted by overlap — the rest can only be smaller
            new_inter = inter & today_pools[c]
            if not new_inter:
                continue
            new_days = _group_cohigh_days(members + [c], high_days, day_pools)
            if len(new_days) < min_cohigh:
                continue
            members.append(c)
            inter = new_inter
            days = new_days
        member_set = set(members)
        if any(member_set <= prev for prev in seen_members):
            continue  # already covered by a larger/equal emitted group
        key = frozenset(inter)
        if key in seen_inter:
            continue  # identical intersection adds no new numbers
        seen_members.append(member_set)
        seen_inter.add(key)
        for m in members:
            method_uses[m] += 1
        n_both = len(set.intersection(*(scored_days[m] for m in members)))
        groups.append(
            {
                "methods": sorted(members),
                "size": len(members),
                "n_cohigh": len(days),
                "n_both": n_both,
                "cohigh_ratio": round(len(days) / n_both, 4) if n_both else 0.0,
                "inter_size": len(inter),
                "inter": sorted(inter),
            }
        )
        if len(groups) >= max_groups:
            break
    return groups


def tier_number_hit_stats(
    numbers: list[int] | set[int],
    dates: list[str],
    draws: dict | None,
    short: int = TIER_STAT_SHORT,
    long: int = TIER_STAT_LONG,
) -> dict | None:
    """E127 — recent hit count & trend of a tier's numbers against past draws.

    Per drawn day the tier numbers score ``|numbers ∩ draw| / |numbers|``;
    reports yesterday's count plus the trailing 7/30-draw means and a 📈/📉/→
    arrow. DESCRIPTIVE only — each number still hits at 25% next draw
    (i.i.d., E104-E112); the expected rate of ANY fixed set is 25%."""
    nums = set(numbers)
    if not nums or not draws:
        return None
    scored = [d for d in dates if d in draws]
    if not scored:
        return None
    n = len(nums)
    rates = [len(nums & draws[d]) / n for d in scored]
    rate_s = sum(rates[-short:]) / len(rates[-short:])
    rate_l = sum(rates[-long:]) / len(rates[-long:])
    if rate_s > rate_l + TIER_TREND_EPS:
        arrow = "📈"
    elif rate_s < rate_l - TIER_TREND_EPS:
        arrow = "📉"
    else:
        arrow = "→"
    last_hits = len(nums & draws[scored[-1]])
    return {
        "n_numbers": n,
        "n_days": len(scored),
        "last_date": scored[-1],
        "last_hits": last_hits,
        "last_rate": round(last_hits / n, 4),
        "rate7": round(rate_s, 4),
        "rate30": round(rate_l, 4),
        "arrow": arrow,
    }


def build_cohigh_tiers(
    per_day: dict,
    dates: list[str],
    today_pools: dict[str, set[int]] | None = None,
    tiers: tuple = COHIGH_TIERS,
    draws: dict | None = None,
) -> list[dict]:
    """E124/E127 — the 50%+/…/30%+ co-high blocks, highest tier first.

    Each tier additionally carries (E127):
    - ``tier_inter``: numbers shared by EVERY group's intersection in the tier;
    - ``tier_union``: numbers appearing in ANY group's intersection;
    - ``hit_stats``: recent hit count & trend of the tier's 并集号码
      (``tier_union``) against past draws (None when the tier is empty or no
      draws given)."""
    out: list[dict] = []
    for hi, pct in tiers:
        groups = build_cohigh_multi_groups(per_day, dates, today_pools, hi=hi)
        inters = [set(g["inter"]) for g in groups]
        tier_inter = sorted(set.intersection(*inters)) if inters else []
        tier_union = sorted(set.union(*inters)) if inters else []
        out.append(
            {
                "min_hits": hi,
                "min_rate_pct": pct,
                "groups": groups,
                "tier_inter": tier_inter,
                "tier_union": tier_union,
                "hit_stats": tier_number_hit_stats(tier_union, dates, draws),
            }
        )
    return out


# --------------------------------------------------------------------------- #
# E125 — per-method trend profile & 1-5 ⭐ recommendation strength             #
# --------------------------------------------------------------------------- #
def method_trend_profile(seq: list[tuple], draw_dates: list[str] | None = None) -> dict:
    """E125 — one method's YESTERDAY_HITS trend digest over its history.

    Bundles recent form (7 vs 30 draw rates, 📈/📉/→), the historical 45+
    frequency/cadence and the 50+ count into a single dict the report can
    summarize per candidate. DESCRIPTIVE only — form does not predict."""
    freq = high_hit_frequency(seq, draw_dates=draw_dates)
    return {
        "trend": recent_trend(seq, draw_dates=draw_dates),
        "n45": freq["n45"],
        "n50": sum(1 for _, h in seq if h >= VERY_HIGH_HITS),
        "n_days": freq["n_days"],
        "base_rate": freq["base_rate"],
        "avg_gap_days": freq["avg_gap_days"],
        "draws_since_last": freq["draws_since_last"],
    }


def high_hit_excess_p(n45: int, n_days: int) -> float:
    """One-sided binomial p-value for "this method's 45+ days exceed the null".

    P(X ≥ ``n45``) for X ~ Binomial(``n_days``, p0), p0 = the exact size-20
    i.i.d. tail P(≥9/20) = 2.1024%. A rate merely above p0 is not evidence:
    5/166 (3.0%) and 8/285 (2.8%) both give p≈0.26. Unadjusted for the number
    of methods looked at."""
    if n45 <= 0 or n_days <= 0:
        return 1.0
    from scipy.stats import binom

    return float(binom.sf(n45 - 1, n_days, next_period_high_prob()))


def method_strength(entry: dict) -> tuple[int, list[str]]:
    """E125 — descriptive 1-5 ⭐ label for a candidate (with reasons).

    +1 base, +1 yesterday ≥45%, +1 recent form rising (📈), +1 historical 45+
    count above the size-20 i.i.d. tail (2.10%) at one-sided binomial
    p < ``STRENGTH_45_ALPHA`` (≥2 such days; unadjusted for multiple methods),
    +1 short-cycle multi-50+ radar. Counts potentially correlated
    descriptive signals, without a significance claim: every
    number in every pool still hits at 25% next draw (E106/E108/E122)."""
    stars = 1
    reasons: list[str] = []
    r = entry.get("yesterday_rate")
    if r is not None and r >= HIGH:
        stars += 1
        reasons.append("昨日≥45%")
    prof = entry.get("profile") or {}
    tr = prof.get("trend") or {}
    if tr.get("arrow") == "📈":
        stars += 1
        reasons.append("近7期走强")
    base = prof.get("base_rate") or 0.0
    n45 = prof.get("n45", 0)
    p45 = high_hit_excess_p(n45, prof.get("n_days", 0))
    if n45 >= 2 and p45 < STRENGTH_45_ALPHA:
        stars += 1
        reasons.append(f"45+频率{base:.0%}高于基线(单侧p={p45:.3f},未校正)")
    if entry.get("n50"):
        stars += 1
        reasons.append("多次50+短周期")
    return min(stars, STRENGTH_MAX), reasons


def day_champion(per_day: dict, d: str, draws: dict) -> dict | None:
    """E126 — the day's champion among CANONICAL size-20 pools (highest hits)
    and its ACTUAL hit numbers (pool ∩ draw) — the 最佳命中号码 target, ex-post.

    Scope note: restricted to size-20 pools so the target matches this report's
    own 🏆 champion definition (apples-to-apples with the vote pools);
    YESTERDAY_HITS' all-size Top-20 table may crown a different (e.g. size-40)
    method on ~45% of days — that wider column is NOT the target here."""
    day = per_day.get(d) or {}
    draw = draws.get(d)
    if not draw:
        return None
    scored = [(m, pool, h) for m, (pool, h, s) in day.items() if s == POOL_SIZE]
    if not scored:
        return None
    m, pool, h = min(scored, key=lambda t: (-t[2], t[0]))
    return {
        "method": m,
        "hits": h,
        "size": POOL_SIZE,
        "best_numbers": sorted(set(pool) & set(draw)),
    }


def _exante_votes_for_day(
    per_day: dict, prev_d: str, d: str, top_k: int = TOP_K
) -> Counter:
    """E126 — vote counts for day ``d`` using ONLY morning-of-``d`` knowledge:
    rank methods by their ``prev_d`` hit-rate, walk that ranking taking the
    first ``top_k`` DISTINCT day-``d`` pools (E119 dedup), one vote per pool.

    Mirrors the production 昨日Top-K vote (the dominant vote source; the radar
    membership drifts across history so the replay sticks to the top-K core)."""
    prev = per_day.get(prev_d) or {}
    day = per_day.get(d) or {}
    pools = {m: frozenset(p) for m, (p, _h, s) in day.items() if s == POOL_SIZE}
    ranked = sorted(
        (m for m in prev if prev[m][2] == POOL_SIZE and m in pools),
        key=lambda m: (-prev[m][1], m),
    )
    seen: set[frozenset[int]] = set()
    counts: Counter[int] = Counter()
    for m in ranked:
        if len(seen) >= top_k:
            break
        if pools[m] in seen:
            continue
        seen.add(pools[m])
        for n in pools[m]:
            counts[n] += 1
    return counts


def predict_best_hit_numbers(
    votes: list[dict], top_n: int = BEST_HIT_TOP_N
) -> list[int]:
    """E126 — ex-ante top-N candidates for tomorrow's 最佳命中号码 column:
    the highest-vote intersection numbers (most likely to sit inside whichever
    pool ends up champion — coverage effect, NOT a draw-probability edge)."""
    return [v["number"] for v in votes[:top_n]]


def weighted_pool_scores(
    prev_rates: dict[str, float], pools: dict[str, set[int] | frozenset[int]]
) -> list[dict]:
    """E128 — rate-weighted pool voting (the best replayed best-hit strategy).

    Every DISTINCT pool votes once with the highest prev-day hit-rate among
    the methods that produced it (``BEST_HIT_BASE_W`` when unscored); each
    number's score is the sum of its pools' weights. Returns
    ``[{"number", "weight"}, ...]`` sorted by weight desc, then number."""
    weights: dict[frozenset[int], float] = {}
    for m, p in pools.items():
        key = frozenset(p)
        w = prev_rates.get(m, BEST_HIT_BASE_W)
        weights[key] = max(weights.get(key, 0.0), w)
    scores: dict[int, float] = {}
    for pool, w in weights.items():
        for n in pool:
            scores[n] = scores.get(n, 0.0) + w
    return [
        {"number": n, "weight": round(s, 3)}
        for n, s in sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
    ]


def _exante_weighted_for_day(per_day: dict, prev_d: str, d: str) -> list[dict]:
    """E128 — weighted scores for day ``d`` using ONLY morning-of-``d``
    knowledge: prev-day hit-rates as weights over day-``d`` size-20 pools."""
    prev = per_day.get(prev_d) or {}
    day = per_day.get(d) or {}
    prev_rates = {
        m: h / s for m, (_p, h, s) in prev.items() if s == POOL_SIZE and s > 0
    }
    pools = {m: p for m, (p, _h, s) in day.items() if s == POOL_SIZE}
    return weighted_pool_scores(prev_rates, pools)


def backtest_best_hit_forecast(
    per_day: dict,
    dates: list[str],
    draws: dict,
    top_k: int = TOP_K,
    top_n: int = BEST_HIT_TOP_N,
) -> dict | None:
    """E126 — walk-forward (no leakage) replay of the best-hit forecast.

    For every consecutive (prev, d) pair: build day-``d`` votes from the
    prev-day top-K ranking, predict the top-``top_n`` numbers, then compare
    against day-``d``'s ACTUAL champion best-hit set. Reports
    - ``mean_best_hit_rate``: share of predicted numbers that landed in the
      champion best-hit column (the target the user wants pre-called);
    - ``mean_drawn_rate``: share of predicted numbers actually drawn — the
      honesty check, expected ≈25% (i.i.d.);
    - ``mean_champion_pool_rate``: share sitting in the champion's pool — the
      coverage channel that explains any lift over ``mean_random_baseline``
      (= |best set|/80, a random number's chance to enter the column).

    E128: the PRIMARY prediction is the rate-weighted pool vote
    (``weighted_pool_scores``); the unweighted E126 top-K vote is replayed
    alongside as ``mean_vote_best_hit_rate`` for comparison."""
    n_days = 0
    hit_sum = vote_sum = drawn_sum = pool_sum = base_sum = 0.0
    for prev_d, d in zip(dates, dates[1:]):
        champ = day_champion(per_day, d, draws)
        if not champ:
            continue
        weighted = _exante_weighted_for_day(per_day, prev_d, d)
        pred = [w["number"] for w in weighted[:top_n]]
        counts = _exante_votes_for_day(per_day, prev_d, d, top_k)
        vote_pred = [
            n for n, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:top_n]
        ]
        if not pred:
            continue
        best = set(champ["best_numbers"])
        draw = set(draws[d])
        pool = set(per_day[d][champ["method"]][0])
        n_days += 1
        hit_sum += len(best & set(pred)) / len(pred)
        if vote_pred:
            vote_sum += len(best & set(vote_pred)) / len(vote_pred)
        drawn_sum += len(draw & set(pred)) / len(pred)
        pool_sum += len(pool & set(pred)) / len(pred)
        base_sum += len(best) / N_UNIVERSE
    if not n_days:
        return None
    return {
        "n_days": n_days,
        "top_n": top_n,
        "mean_best_hit_rate": round(hit_sum / n_days, 4),
        "mean_vote_best_hit_rate": round(vote_sum / n_days, 4),
        "mean_drawn_rate": round(drawn_sum / n_days, 4),
        "mean_champion_pool_rate": round(pool_sum / n_days, 4),
        "mean_random_baseline": round(base_sum / n_days, 4),
    }


def build_best_hit_forecast(
    per_day: dict,
    dates: list[str],
    draws: dict,
    votes: list[dict],
    top_n: int = BEST_HIT_TOP_N,
    today_pools: dict[str, set[int]] | None = None,
) -> dict:
    """E126/E128 — assemble the 最佳命中号码提前预测 block: yesterday's ex-post
    champion record, today's ex-ante top-N prediction (E128 rate-weighted pool
    vote, falling back to the E126 unweighted vote order when no today pools)
    and the walk-forward replay stats that ground the recommendation honestly."""
    yesterday = dates[-1] if dates else None
    record = day_champion(per_day, yesterday, draws) if yesterday else None
    backtest = (
        backtest_best_hit_forecast(per_day, dates, draws, top_n=top_n)
        if len(dates) >= BEST_HIT_MIN_DAYS
        else None
    )
    prev_rates: dict[str, float] = {}
    if yesterday:
        for m, (_p, h, s) in (per_day.get(yesterday) or {}).items():
            if s == POOL_SIZE and s > 0:
                prev_rates[m] = h / s
    weighted = weighted_pool_scores(prev_rates, today_pools or {})
    predicted_weighted = weighted[:top_n]
    predicted = (
        [w["number"] for w in predicted_weighted]
        if predicted_weighted
        else predict_best_hit_numbers(votes, top_n)
    )
    return {
        "yesterday": yesterday,
        "yesterday_champion": record,
        "top_n": top_n,
        "predicted": predicted,
        "predicted_weighted": predicted_weighted,
        "predicted_with_votes": votes[:top_n],
        "backtest": backtest,
    }


# --------------------------------------------------------------------------- #
# E130 — intersection/union/frequency filter tracking                          #
# --------------------------------------------------------------------------- #
def e130_pool_rates(
    prev: dict, pools: dict[str, set[int] | frozenset[int]]
) -> list[tuple[frozenset[int], float | None]]:
    """Distinct size-20 today-pools with the best prev-day hit-rate among the
    methods that carry them (``None`` when no method has a prev score).

    ``prev`` maps method -> (hits, size, rate) as in ``_yesterday_scores``;
    identical pools collapse to ONE entry (one pool = one signal, E114)."""
    best: dict[frozenset[int], float | None] = {}
    for m, p in sorted(pools.items()):
        if len(p) != POOL_SIZE:
            continue
        key = frozenset(p)
        r = prev.get(m)
        rate = r[2] if r and r[1] == POOL_SIZE else None
        cur = best.get(key)
        if key not in best or (rate is not None and (cur is None or rate > cur)):
            best[key] = rate
    return sorted(best.items(), key=lambda kv: sorted(kv[0]))


def e130_select(
    kind: str, param: int, pool_rates: list[tuple[frozenset[int], float | None]]
) -> list[int]:
    """One E130 filter applied to today's pools (morning info only).

    - ``topm_all``: FULL intersection of the ``param`` best prev-day-rate
      pools (empty when fewer rated pools exist — no silent shrink);
    - ``top8_ge``: numbers with ≥ ``param`` votes among the top-8 rated pools;
    - ``w_top``: the E128 rate-weighted all-pool vote, top ``param`` numbers
      (unrated pools weigh the 25% baseline)."""
    if not pool_rates:
        return []
    if kind == "topm_all":
        rated = sorted(
            ((p, r) for p, r in pool_rates if r is not None), key=lambda t: -t[1]
        )
        if len(rated) < param:
            return []
        inter = set(rated[0][0])
        for p, _r in rated[1:param]:
            inter &= p
        return sorted(inter)
    if kind == "top8_ge":
        rated = sorted(
            ((p, r) for p, r in pool_rates if r is not None), key=lambda t: -t[1]
        )
        counts: Counter[int] = Counter()
        for p, _r in rated[:E130_TOP8]:
            counts.update(p)
        return sorted(n for n, c in counts.items() if c >= param)
    if kind == "w_top":
        weights: dict[int, float] = {}
        for p, r in pool_rates:
            w = r if r is not None else BEST_HIT_BASE_W
            for n in p:
                weights[n] = weights.get(n, 0.0) + w
        ranked = sorted(weights.items(), key=lambda kv: (-kv[1], kv[0]))
        return [n for n, _ in ranked[:param]]
    raise ValueError(f"unknown E130 filter kind: {kind}")


def backtest_e130(per_day: dict, dates: list[str], draws: dict) -> dict:
    """Walk-forward (no leakage) replay of every E130 filter over the panel.

    For each (prev, d) day pair the filter sees only prev-day scores and
    day-``d`` pools; hits are counted against day-``d``'s actual draw.
    Returns ``{name: {days, avg_size, n_sel, n_hits, hit_days, hit_day_rate,
    pooled_rate, ci_lo, ci_hi} | None}`` — 命中数量 (``n_hits``/``n_sel``) and
    命中频率 (``hit_days``/``days``, share of replay days with ≥1 hit) instead
    of a day-mean rate (Wilson 95% CI on the pooled per-number rate)."""
    acc: dict[str, list[tuple[int, int]]] = {name: [] for name, *_ in E130_FILTERS}
    for prev_d, d in zip(dates, dates[1:]):
        prev_raw = per_day.get(prev_d) or {}
        day = per_day.get(d) or {}
        draw = draws.get(d)
        if not prev_raw or not day or draw is None:
            continue
        prev = {m: (h, s, h / s) for m, (_p, h, s) in prev_raw.items() if s > 0}
        pools = {m: p for m, (p, _h, s) in day.items() if s == POOL_SIZE}
        pr = e130_pool_rates(prev, pools)
        if not pr:
            continue
        for name, kind, param, _label in E130_FILTERS:
            sel = e130_select(kind, param, pr)
            if sel:
                acc[name].append((len(sel), len(set(sel) & set(draw))))
    out: dict[str, dict | None] = {}
    for name, recs in acc.items():
        if not recs:
            out[name] = None
            continue
        n_sel = sum(n for n, _ in recs)
        n_hit = sum(h for _, h in recs)
        hit_days = sum(1 for _, h in recs if h > 0)
        lo, hi = _wilson_ci(n_hit, n_sel)
        out[name] = {
            "days": len(recs),
            "avg_size": round(n_sel / len(recs), 1),
            "n_sel": n_sel,
            "n_hits": n_hit,
            "hit_days": hit_days,
            "hit_day_rate": round(hit_days / len(recs), 4),
            "pooled_rate": round(n_hit / n_sel, 4),
            "ci_lo": round(lo, 4),
            "ci_hi": round(hi, 4),
        }
    return out


def _wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson 95% score interval for a binomial proportion."""
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (center - half, center + half)


def build_e130_tracking(
    per_day: dict,
    dates: list[str],
    draws: dict | None,
    today_pools: dict[str, set[int]] | None,
) -> dict | None:
    """E130 block: today's numbers for each leading filter + its own
    walk-forward record — the user's "把高命中的号码放到 TODAY_TOP_INTERSECTION
    进行跟踪". Descriptive only (audit p=0.067 → 25% stands)."""
    today_pools = today_pools or {}
    _yd, prev = _yesterday_scores(per_day, dates)
    pr_today = e130_pool_rates(prev, today_pools)
    stats = backtest_e130(per_day, dates, draws or {})
    rows: list[dict] = []
    for name, kind, param, label in E130_FILTERS:
        rows.append(
            {
                "name": name,
                "label": label,
                "today_numbers": e130_select(kind, param, pr_today),
                "backtest": stats.get(name),
            }
        )
    if not any(r["today_numbers"] for r in rows) and not any(stats.values()):
        return None
    return {
        "n_grid": E130_GRID_SIZE,
        "audit_p": E130_AUDIT_P,
        "filters": rows,
    }


def build_top_intersection(
    per_day: dict,
    dates: list[str],
    today_pools: dict[str, set[int]] | None = None,
    top_k: int = TOP_K,
    draws: dict | None = None,
    draw_dates: list[str] | None = None,
) -> dict:
    """Select yesterday's top-K + short-cycle multi-50+ radar methods (with a
    today pool), dedupe identical pools, and vote their intersection numbers."""
    today_pools = today_pools or {}
    draw_dates = dates if draw_dates is None else draw_dates
    yesterday, scores = _yesterday_scores(per_day, draw_dates)
    radar = _radar_methods(per_day, dates)
    hist = method_hit_history(per_day, dates)
    cohigh_groups = build_cohigh_groups(per_day, dates, today_pools)
    cohigh_tiers = build_cohigh_tiers(per_day, dates, today_pools, draws=draws)

    # -- yesterday's champions, ranked by rate then raw hits ----------------
    ranked = sorted(
        (m for m in scores if m in today_pools),
        key=lambda m: (-scores[m][2], -scores[m][0], m),
    )

    # -- assemble candidates: top-K by yesterday + radar methods ------------
    candidates: list[dict] = []
    chosen: set[str] = set()

    def _entry(m: str, source: str) -> dict:
        h, s, r = scores.get(m, (None, None, None))
        info = radar.get(m, {})
        e = {
            "method": m,
            "category": _category_of(m),
            "source": source,
            "yesterday_hits": h,
            "yesterday_size": s,
            "yesterday_rate": round(r, 4) if r is not None else None,
            "n50": info.get("n50"),
            "avg_gap_days": info.get("avg_gap_days"),
            "pool": sorted(today_pools[m]),
            "profile": method_trend_profile(hist.get(m, []), draw_dates=draw_dates),
        }
        stars, reasons = method_strength(e)
        e["strength"] = stars
        e["strength_reasons"] = reasons
        return e

    for m in ranked[:top_k]:
        src = "昨日Top"
        if m in radar:
            src += "+多次50+雷达"
        candidates.append(_entry(m, src))
        chosen.add(m)
    for m in sorted(radar, key=lambda m: (radar[m]["avg_gap_days"], m)):
        if m in chosen or m not in today_pools:
            continue
        candidates.append(_entry(m, "多次50+雷达"))
        chosen.add(m)

    # -- dedupe identical today pools (one vote per distinct pool) ----------
    deduped: list[dict] = []
    seen: dict[tuple[int, ...], dict] = {}
    for e in candidates:
        key = tuple(e["pool"])
        if key in seen:
            seen[key]["equivalent_methods"].append(e["method"])
            continue
        row = {**e, "equivalent_methods": []}
        seen[key] = row
        deduped.append(row)

    # -- intersection votes --------------------------------------------------
    counts: Counter[int] = Counter()
    for e in deduped:
        for n in e["pool"]:
            counts[n] += 1
    votes = [
        {"number": n, "votes": c}
        for n, c in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    ]
    core = [v for v in votes if v["votes"] >= CORE_MIN_VOTES]

    best = None
    if deduped:
        top = deduped[0]
        if top["yesterday_hits"] is not None:
            best = {
                "method": top["method"],
                "category": top["category"],
                "yesterday_hits": top["yesterday_hits"],
                "yesterday_size": top["yesterday_size"],
                "yesterday_rate": top["yesterday_rate"],
                "pool": top["pool"],
                "equivalent_methods": top["equivalent_methods"],
            }

    best_hit_forecast = (
        build_best_hit_forecast(per_day, dates, draws, votes, today_pools=today_pools)
        if draws is not None
        else None
    )

    e130_tracking = build_e130_tracking(per_day, dates, draws, today_pools)

    return {
        "yesterday": yesterday,
        "top_k": top_k,
        "radar_max_gap": RADAR_MAX_GAP,
        "core_min_votes": CORE_MIN_VOTES,
        "n_candidates": len(candidates),
        "n_pools": len(deduped),
        "methods": deduped,
        "best_method": best,
        "votes": votes,
        "core_numbers": core,
        "best_hit_forecast": best_hit_forecast,
        "e130_tracking": e130_tracking,
        "cohigh_groups": cohigh_groups,
        "cohigh_tiers": cohigh_tiers,
    }


# --------------------------------------------------------------------------- #
# Render                                                                       #
# --------------------------------------------------------------------------- #
def _rate_str(e: dict) -> str:
    r = e.get("yesterday_rate")
    if r is None:
        return "—"
    return f"{e['yesterday_hits']}/{e['yesterday_size']} = {r:.1%}"


def render_md(block: dict) -> str:
    """Render the standalone TODAY_TOP_INTERSECTION.md report."""
    yesterday = block.get("yesterday") or "—"
    md: list[str] = [
        "# 当日最高命中方法 × 交集号码推荐 (E119)\n",
        f"> 汇合**昨日({yesterday})命中率最高的 Top-{block.get('top_k', TOP_K)} 方法**与"
        f"**多次50+短周期雷达方法** (历史≥{MIN_50}次50+, 平均间隔≤"
        f"{block.get('radar_max_gap', RADAR_MAX_GAP)}期) 的**今日**号码池, 同池合并后"
        "逐号投票; **交集号码** = 被 ≥"
        f"{block.get('core_min_votes', CORE_MIN_VOTES)} 个不同池同时选中的号 "
        "(票数降序) — 即用户要的高密度交集号。\n",
        "> ⚠️ **诚实声明**: KL8 每号≈i.i.d. Bernoulli(0.25) — **逐号下期命中概率恒 "
        "25%**, 昨日冠军没有前瞻优势 (高命中次日回落≈25%, E106/E108); 交集只是"
        "**覆盖重叠**的描述, 用于把多个池裁剪成一张小票, 不是概率加成 (E104-E112)。\n",
    ]

    best = block.get("best_method")
    md.append("## 🏆 当日最高命中方法 (昨日冠军, 今日有池)\n")
    if best:
        eq = (
            f" (同池: {', '.join(best['equivalent_methods'])[:80]})"
            if best.get("equivalent_methods")
            else ""
        )
        pool_str = ", ".join(str(n) for n in best["pool"])
        md.append(
            f"**{best['method']}** ({best['category']}) — 昨日命中 "
            f"**{_rate_str(best)}**{eq}"
        )
        md.append(f"- 今日池: `{pool_str}`\n")
    else:
        md.append("(昨日无可评分方法或今日无池)\n")

    methods_all = block.get("methods") or []
    md.append("## 📈 YESTERDAY_HITS 候选方法趋势总结 × 描述标签 (E125)\n")
    if methods_all:
        md.append(
            "> 把每个候选方法的历史趋势归纳成 1-5⭐ **描述标签** (各项可能相关: "
            "昨日≥45% / 近7期走强📈 / 历史45+次数高于20号池 i.i.d. 基线 "
            f"{next_period_high_prob():.2%} 且单侧二项检验 p<{STRENGTH_45_ALPHA:g} "
            "(未校正多重比较) / 多次50+短周期雷达), ⭐越多 = 叠加的描述项越多。"
            "⚠️ 标签是**描述性归纳**, 不是概率优势, ⭐多的池并不更可能命中 — "
            "逐号下期随机基线仍25% (E106/E108)。\n"
        )
        ranked_strength = sorted(
            methods_all, key=lambda e: (-e.get("strength", 1), e["method"])
        )
        md.append(
            "| # | 方法 | 标签 | 近7期 | 近30期 | 趋势 | 历史45+ | 历史50+ | 标签构成 |"
        )
        md.append("|---|------|------|-----:|-----:|:--:|------:|------:|----------|")
        for i, e in enumerate(ranked_strength, 1):
            prof = e.get("profile") or {}
            tr = prof.get("trend") or {}
            stars = "⭐" * e.get("strength", 1)
            reasons = ", ".join(e.get("strength_reasons") or []) or "—"
            n45 = prof.get("n45", 0)
            nd = prof.get("n_days", 0)
            short_rate = tr.get("rate_short")
            long_rate = tr.get("rate_long")
            short_cell = f"{short_rate:.0%}" if short_rate is not None else "缺报"
            long_cell = f"{long_rate:.0%}" if long_rate is not None else "缺报"
            md.append(
                f"| {i} | {e['method'][:34]} | {stars} | "
                f"{short_cell} | {long_cell} | "
                f"{tr.get('arrow', '→')} | {n45}/{nd}天 | "
                f"{prof.get('n50', 0)}次 | {reasons} |"
            )
        md.append("")
    else:
        md.append("(无候选方法可归纳趋势)\n")

    core = block.get("core_numbers") or []
    md.append("## 🤝 今日交集号码 (高密度候选)\n")
    if core:
        top = core[:CORE_DISPLAY_MAX]
        cells = [f"**{c['number']}**×{c['votes']}" for c in top]
        more = (
            f" (仅显示前 {len(top)}/{len(core)} 个, 完整列表见 JSON)"
            if len(core) > len(top)
            else ""
        )
        md.append(f"- 交集号码 (号×池数, 票数降序){more}: " + ", ".join(cells))
        md.append(
            f"- 用法: 需要 N 个号就取票数最高的前 N 个 — 这是从 "
            f"{block.get('n_pools', 0)} 个高表现池缩成小票的**无害裁剪顺序** "
            "(每号仍 25%)。\n"
        )
    else:
        md.append("(今日各候选池无 ≥2 票重叠号码)\n")

    bhf = block.get("best_hit_forecast")
    md.append("## 🎯 最佳命中号码提前预测 (E126/E128)\n")
    if bhf:
        md.append(
            f"> 目标: 提前预测 **YESTERDAY_HITS 榜首方法的「最佳命中号码」列** — 即今晚开奖后, "
            f"命中率最高方法池内那些**真正开出**的号。预测 = **E128 权重投票**榜前 "
            f"{bhf.get('top_n', BEST_HIT_TOP_N)} 号 — 今日**全部** size-20 去重池投票, 每池权重 = 该方法"
            f"**昨日命中率** (无记录按 25% 基线) — 高权重号被更多高表现池携带, 无论哪个池成为冠军都"
            f"大概率包含它们 (进榜靠**覆盖效应**)。⚠️ 逐号开出概率仍 25% "
            "(E104-E112); 提升的只是「若开出则进最佳列」的条件覆盖, 不是开奖概率。\n"
        )
        champ = bhf.get("yesterday_champion")
        if champ:
            nums = ", ".join(f"{n:02d}" for n in champ["best_numbers"])
            md.append(
                f"- 昨日实录: 榜首 **{champ['method']}** 命中 "
                f"{champ['hits']}/{champ['size']}, 最佳命中号码 `{nums}`"
            )
        pw = bhf.get("predicted_weighted") or []
        if pw:
            cells = [f"**{w['number']:02d}**×{w['weight']:.2f}" for w in pw]
            md.append("- 今日提前预测 (E128 权重降序, 号×权重): " + ", ".join(cells))
        elif bhf.get("predicted"):
            cells = [
                f"**{v['number']:02d}**×{v['votes']}"
                for v in bhf.get("predicted_with_votes") or []
            ]
            md.append("- 今日提前预测 (票数降序, 号×票数): " + ", ".join(cells))
        else:
            md.append("- 今日无投票号可供预测")
        bt = bhf.get("backtest")
        if bt:
            vote_str = (
                f" (E126 无权票选对照 {bt['mean_vote_best_hit_rate']:.1%})"
                if bt.get("mean_vote_best_hit_rate") is not None
                else ""
            )
            md.append(
                f"- 无泄漏回放 ({bt['n_days']} 天, 前{bt['top_n']}号): E128 权重预测号落入最佳命中列 "
                f"**{bt['mean_best_hit_rate']:.1%}**/天{vote_str} (随机号基线 "
                f"{bt['mean_random_baseline']:.1%}) — 覆盖通道: 预测号处在冠军池内 "
                f"{bt['mean_champion_pool_rate']:.1%}, 而实际开出率 "
                f"{bt['mean_drawn_rate']:.1%} ≈ 25% 基线 (诚实验证)。\n"
            )
        else:
            md.append("- 历史天数不足, 暂无回放统计\n")
    else:
        md.append("(无开奖数据可用, 本段略过)\n")

    e130 = block.get("e130_tracking")
    md.append("## 🔬 交并集筛选器高命中号码跟踪 (E130)\n")
    if e130:
        md.append(
            f"> 把「方法间关系」的整个交并集研究空间统一成 **{e130.get('n_grid', E130_GRID_SIZE)} "
            "个筛选器的网格** (候选方法集 × 票数阈值 × 权重: 两两交集的并 = ≥2 票, "
            "m 池全交集 = 全 m 票, 并集 = ≥1 票), 182 天无泄漏回放选出的**领先筛选器**"
            "在此每日跟踪 — 今日号码 + 各自的历史逐号命中率。⚠️ **诚实声明**: 领先者"
            f"未过 max-of-{e130.get('n_grid', E130_GRID_SIZE)} Monte-Carlo 选择效应审计 "
            f"(p={e130.get('audit_p', E130_AUDIT_P)}), 逐号事前命中率仍视为 25% "
            "(E104-E112) — 本表是**描述性缩票参考**, 不是概率加成。\n"
        )
        md.append(
            "| # | 筛选器 | 构成 | 今日号码 | 回放天数 | 平均号数 | 命中数量 | 命中频率 | 逐号命中率 | CI95 |"
        )
        md.append(
            "|---|--------|------|----------|-------:|-------:|-------:|-------:|-------:|------|"
        )
        for i, r in enumerate(e130.get("filters") or [], 1):
            nums = " ".join(f"{n:02d}" for n in r["today_numbers"]) or "—"
            bt = r.get("backtest")
            if bt:
                stats_cells = (
                    f"{bt['days']} | {bt['avg_size']} | "
                    f"{bt['n_hits']}/{bt['n_sel']} | "
                    f"{bt['hit_days']}/{bt['days']} = {bt['hit_day_rate']:.0%} | "
                    f"{bt['pooled_rate']:.1%} | "
                    f"[{bt['ci_lo']:.1%},{bt['ci_hi']:.1%}]"
                )
            else:
                stats_cells = "— | — | — | — | — | —"
            md.append(
                f"| {i} | {r['name']} | {r['label']} | `{nums}` | {stats_cells} |"
            )
        md.append(
            "\n- 用法: 想要一张极小票就看全交集类 (topm_all5/4, 号数见上表「平均号数」, "
            "回放天数少、审计未过); 想要号数固定的小票就用 w_top5/w_top10 "
            "(每天固定 5/10 个号)。各筛选器的历史逐号命中率与 CI 以上表实算为准 — "
            "CI 含 25% 即与随机无差别。两两交集 = top8_ge 类的 ≥2 票特例。\n"
        )
    else:
        md.append("(无可跟踪的筛选器号码 — 今日池或历史面板不足)\n")

    md.append("## 🧲 总是一起高命中的方法组 × 今日池交集 (E123/E124/E127 分档)\n")
    md.append(
        "> 按当日命中率分五档 (50%+/45%+/40%+/35%+/30%+): 每档挖掘历史上**同一天**"
        "全体成员都过档 (不同池才算, 同池只是一票) 次数最多的**方法组** — 组可含"
        "**多个方法 (不一定双双)**, 在保持共高天数≥2 且今日交集非空的前提下贪心扩组; "
        "给出组内**今日**池的交集号; 每档末尾附**交集号码/并集号码** list 与其"
        "**最近命中趋势** (E127)。⚠️ 共高节奏为**事后描述**; E122 无泄漏回放已证"
        "事前交集逐号命中率 CI 含 25% (null), 交集只作缩票参考, 不是概率加成。\n"
    )
    for tier in block.get("cohigh_tiers") or []:
        pct, hi = tier["min_rate_pct"], tier["min_hits"]
        md.append(f"### {pct}%+ 档 (同日全组 ≥{hi}/20)\n")
        tgroups = tier.get("groups") or []
        if not tgroups:
            md.append("(本档暂无共高 ≥2 次且今日交集非空的方法组 — 每号仍 25%)\n")
            continue
        md.append(
            "| # | 方法组 | 组员数 | 历史共高 | 共高频率 | 交集大小 | 今日交集号 |"
        )
        md.append("|---|--------|-----:|-------:|------:|------:|------------|")
        for i, g in enumerate(tgroups, 1):
            members = g["methods"]
            if len(members) > 4:
                names = (
                    " × ".join(m[:24] for m in members[:4])
                    + f" … 等{len(members)}个方法"
                )
            else:
                names = " × ".join(m[:24] for m in members)
            nums = " ".join(f"{n:02d}" for n in g["inter"])
            md.append(
                f"| {i} | {names} | {g['size']} | "
                f"{g['n_cohigh']}×/{g['n_both']}天 | {g['cohigh_ratio']:.0%} | "
                f"{g['inter_size']} | `{nums}` |"
            )
        md.append("")
        # E127 — per-tier 交集/并集 lists + recent hit trend of the 并集号码
        inter_str = ",".join(f"{n:02d}" for n in tier.get("tier_inter") or [])
        union_str = ",".join(f"{n:02d}" for n in tier.get("tier_union") or [])
        md.append(f"- 本档交集号码 [{inter_str}] (各组交集号的共同部分)")
        md.append(f"- 本档并集号码 [{union_str}] (各组交集号的合并)")
        st = tier.get("hit_stats")
        if st:
            md.append(
                f"- 本档并集号码最近命中: 昨日({st['last_date']}) "
                f"{st['last_hits']}/{st['n_numbers']} = {st['last_rate']:.0%}, "
                f"近7期均 {st['rate7']:.0%}, 近30期均 {st['rate30']:.0%}, "
                f"趋势 {st['arrow']} — 描述性统计, 逐号下期仍 25%。\n"
            )
        else:
            md.append("- 本档并集号码最近命中: 无开奖历史可统计\n")

    methods = block.get("methods") or []
    md.append(f"## 📋 候选方法与今日池 (去重后 {len(methods)} 个池)\n")
    if methods:
        md.append("| # | 方法 | 类别 | 来源 | 标签 | 昨日命中 | 历史50+ | 今日池 |")
        md.append("|---|------|------|------|------|------|------|------|")
        for i, e in enumerate(methods, 1):
            n50 = (
                f"{e['n50']}次/约{e['avg_gap_days']:.0f}天一次" if e.get("n50") else "—"
            )
            pool_str = ", ".join(str(n) for n in e["pool"])
            stars = "⭐" * e.get("strength", 1)
            row = (
                f"| {i} | {e['method'][:40]} | {e['category']} | {e['source']} | "
                f"{stars} | {_rate_str(e)} | {n50} | `{pool_str}` |"
            )
            md.append(row)
            if e.get("equivalent_methods"):
                md.append(
                    f"|   | ↳ 同池合并: {', '.join(e['equivalent_methods'])[:70]} "
                    "|  |  |  |  |  |  |"
                )
        md.append("")
    else:
        md.append("(无候选方法)\n")

    md.append(
        "> 配套: **MULTI_50_TRACKER.md** (多次50+周期跟踪), **YESTERDAY_HITS.md** "
        "(昨日高命中方法交集事后统计), **CONFIDENCE_CORE.md** (全方法投票核)。\n"
    )
    return "\n".join(md)


# --------------------------------------------------------------------------- #
# IO                                                                           #
# --------------------------------------------------------------------------- #
def write_outputs(block: dict, target_date: str, forecast_dir: Path) -> str:
    """Write MD + JSON for ``target_date``; returns the MD path."""
    out_dir = Path(forecast_dir) / target_date
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {"date": target_date, **block}
    (out_dir / "today_top_intersection.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    md_path = out_dir / "TODAY_TOP_INTERSECTION.md"
    md_path.write_text(render_md(block), encoding="utf-8")
    return str(md_path)


def generate(
    target_date: str, forecast_dir: Path = FORECAST_DIR, top_k: int = TOP_K
) -> dict:
    """Build from the full panel (history strictly before ``target_date``)."""
    dates, per_day, draws = load_panel(forecast_dir)
    history = [d for d in dates if d < target_date]
    today_pools = load_today_pools(target_date, forecast_dir)
    block = build_top_intersection(
        per_day,
        history,
        today_pools,
        top_k=top_k,
        draws=draws,
        draw_dates=[d for d in draws if d < target_date],
    )
    write_outputs(block, target_date, forecast_dir)
    return block


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", default=str(date.today()))
    parser.add_argument("--top-k", type=int, default=TOP_K)
    args = parser.parse_args()
    block = generate(args.date, top_k=args.top_k)
    best = block.get("best_method")
    if best:
        print(
            f"[{args.date}] best={best['method']} "
            f"({best['yesterday_hits']}/{best['yesterday_size']})"
        )
    print(
        f"  pools={block['n_pools']} core_numbers={len(block['core_numbers'])} "
        f"-> {FORECAST_DIR / args.date / 'TODAY_TOP_INTERSECTION.md'}"
    )


if __name__ == "__main__":
    main()
