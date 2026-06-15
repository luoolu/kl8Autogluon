#!/usr/bin/env python3
"""E111 — Dynamic-tracking analytics for the daily trend report.

The user asked, in plain language, for three things on top of the E110 report:

  1. "哪些方法多少天(周期/频率)高命中, 紧接着就回落?"  → ``persistence_profile``
     measures how long a method stays hot before reverting (run length,
     lag-1 autocorrelation, day-after-high mean rate).
  2. "哪两个方法并集最互补且池子小命中率高?"  → ``complementary_pairs`` ranks
     today's pools by overlap (lowest Jaccard ⇒ widest combined coverage), and
     flags redundant near-identical pairs.
  3. "哪两个方法总是一天 20 中 10?"  → ``cohit_pairs`` counts same-day double
     highs (≥10/20) historically and reports the day-clustering that explains
     them.

**Honesty (E104-E110, 11× confirmed i.i.d. Bernoulli(0.25)):** every analytic
here is *descriptive*, never a forward edge.

  - Persistence: a method's hot-run length hugs the i.i.d. baseline 1/(1-p) and
    its day-to-day autocorrelation is ≈0, so "high for N days then falls back"
    is exactly what coin-flips produce — there is no cycle to chase.
  - Complementarity: a wider union buys more raw hit **count** (size law,
    E105: E[hits]=0.25×union), NOT a higher hit **rate** (union density ≈25%).
  - Co-hits: same-day double-highs cluster on a few "alignable" draws (shared
    staple numbers), an artifact of the *day*, not a skill of the *pair*; they
    do not recur the next day.

This module is a leaf: it imports the honest primitives from
``method_trend_picker`` (which imports this module lazily, at call time, to
avoid a circular import).  Pure functions + small markdown render helpers.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from itertools import combinations
from math import ceil

import numpy as np

from method_trend_picker import (
    BASELINE,
    POOL_SIZE,
    _category_of,
    hyper_tail,
    jaccard,
)

# Hit-rate sequences keyed by method over a chronological list of dates.
Panel = dict[str, dict[str, tuple[set[int], int, int]]]


def _pool_key(pool: set[int]) -> tuple[int, ...]:
    return tuple(sorted(int(n) for n in pool))


def _ordered_aliases(methods: list[str], canonical: str) -> list[str]:
    return [canonical] + sorted(m for m in methods if m != canonical)


def collapse_duplicate_pools(
    pools: dict[str, set[int]], ranked_methods: list[str] | None = None
) -> tuple[dict[str, set[int]], list[dict]]:
    """Collapse byte-identical pools into one canonical method signal.

    AutoGluon often emits identical central rows (for example ``q0.5`` and
    ``qmean``). They are useful aliases for provenance, but they must not count
    as independent methods in pair analytics.
    """
    rank = {m: i for i, m in enumerate(ranked_methods or [])}
    groups: dict[tuple[int, ...], list[str]] = defaultdict(list)
    for method, pool in pools.items():
        if not pool:
            continue
        groups[_pool_key(pool)].append(method)

    unique: dict[str, set[int]] = {}
    duplicate_groups: list[dict] = []
    for key, methods in groups.items():
        canonical = min(methods, key=lambda m: (rank.get(m, 10**9), m))
        unique[canonical] = set(key)
        if len(methods) > 1:
            duplicate_groups.append(
                {
                    "canonical": canonical,
                    "aliases": _ordered_aliases(methods, canonical),
                    "size": len(key),
                }
            )
    duplicate_groups.sort(key=lambda g: (g["canonical"], g["aliases"]))
    return unique, duplicate_groups


def _dedupe_day(
    day: dict[str, tuple[set[int], int, int]],
    methods: set[str] | None,
    pool_size: int,
) -> dict[str, tuple[set[int], int, int]]:
    pools: dict[str, set[int]] = {}
    payload: dict[str, tuple[set[int], int, int]] = {}
    for m, (pool, h, s) in day.items():
        if s != pool_size or (methods is not None and m not in methods):
            continue
        pools[m] = pool
        payload[m] = (pool, h, s)
    unique, _dups = collapse_duplicate_pools(pools, sorted(pools))
    return {m: payload[m] for m in unique}


# ---------------------------------------------------------------------------
# 1. Persistence / cycle — how long does a method stay hot before reverting?
# ---------------------------------------------------------------------------
def _method_rate_sequences(
    per_day: Panel,
    dates: list[str],
    methods: set[str] | None,
    pool_size: int,
) -> tuple[dict[str, list[float]], dict[str, str]]:
    """method -> chronological size-``pool_size`` hit-rate list, + categories."""
    seqs: dict[str, list[float]] = defaultdict(list)
    cats: dict[str, str] = {}
    for d in dates:
        for m, (_pool, h, s) in per_day[d].items():
            if s != pool_size or (methods is not None and m not in methods):
                continue
            seqs[m].append(h / s)
            cats.setdefault(m, _category_of(m))
    return seqs, cats


def _runs_above(rates: np.ndarray, threshold: float) -> tuple[list[int], int, int]:
    """Return (run_lengths, longest_run, trailing_current_streak) for the
    consecutive stretches where ``rates >= threshold``."""
    runs: list[int] = []
    cur = longest = 0
    for r in rates:
        if r >= threshold:
            cur += 1
            longest = max(longest, cur)
        elif cur:
            runs.append(cur)
            cur = 0
    if cur:
        runs.append(cur)
    current = 0
    for r in rates[::-1]:
        if r >= threshold:
            current += 1
        else:
            break
    return runs, longest, current


def persistence_profile(
    per_day: Panel,
    dates: list[str],
    methods: set[str] | None = None,
    hot_threshold: float = 0.30,
    high_rate: float = 0.40,
    min_history: int = 20,
    pool_size: int = POOL_SIZE,
    top_n: int = 12,
) -> dict:
    """Pooled + per-method persistence stats over ``dates`` (assumed strictly
    before the target date — no leakage).

    Pooled answers the user's "周期/频率" question with measured numbers and an
    i.i.d. yardstick; per-method lists the current streak / longest run for the
    hottest methods (descriptive).  Deterministic."""
    seqs, cats = _method_rate_sequences(per_day, dates, methods, pool_size)
    runs: list[int] = []
    autocorrs: list[float] = []
    after_high: list[float] = []
    after_any: list[float] = []
    per_method: list[dict] = []
    for m, seq in seqs.items():
        if len(seq) < min_history:
            continue
        arr = np.asarray(seq, dtype=float)
        method_runs, longest, current = _runs_above(arr, hot_threshold)
        runs.extend(method_runs)
        if arr.size >= 10 and arr.std() > 1e-9:
            autocorrs.append(float(np.corrcoef(arr[:-1], arr[1:])[0, 1]))
        for i in range(arr.size - 1):
            after_any.append(arr[i + 1])
            if arr[i] >= high_rate:
                after_high.append(arr[i + 1])
        per_method.append(
            {
                "method": m,
                "category": cats[m],
                "n_days": int(arr.size),
                "longest_run": longest,
                "current_streak": current,
                "mean_rate": round(float(arr.mean()), 4),
            }
        )
    per_method.sort(
        key=lambda r: (
            -r["current_streak"],
            -r["longest_run"],
            -r["mean_rate"],
            r["method"],
        )
    )

    runs_arr = np.asarray(runs, dtype=float)
    has = runs_arr.size > 0
    p_hot = hyper_tail(ceil(hot_threshold * pool_size), pool_size)
    iid_run_mean = round(1.0 / (1.0 - p_hot), 3) if 0.0 <= p_hot < 1.0 else 0.0
    pooled = {
        "n_methods": len(per_method),
        "n_runs": int(runs_arr.size),
        "run_mean": round(float(runs_arr.mean()), 3) if has else 0.0,
        "run_median": round(float(np.median(runs_arr)), 1) if has else 0.0,
        "run_max": int(runs_arr.max()) if has else 0,
        "p_run1": round(float((runs_arr == 1).mean()), 3) if has else 0.0,
        "p_run_ge3": round(float((runs_arr >= 3).mean()), 3) if has else 0.0,
        "p_run_ge5": round(float((runs_arr >= 5).mean()), 3) if has else 0.0,
        "lag1_autocorr": round(float(np.mean(autocorrs)), 4) if autocorrs else 0.0,
        "hot_day_prob": round(p_hot, 4),
        "iid_run_mean": iid_run_mean,
        "day_after_high_rate": round(float(np.mean(after_high)), 4)
        if after_high
        else 0.0,
        "day_after_high_n": len(after_high),
        "overall_next_rate": round(float(np.mean(after_any)), 4) if after_any else 0.0,
        "high_rate_threshold": high_rate,
    }
    return {
        "hot_threshold": hot_threshold,
        "pooled": pooled,
        "per_method": per_method[:top_n],
    }


# ---------------------------------------------------------------------------
# 2. Complementarity — which of today's pools cover the most distinct ground?
# ---------------------------------------------------------------------------
def complementary_pairs(
    today_pools: dict[str, set[int]],
    ranked_methods: list[str],
    top_n: int = 8,
    candidate_n: int = 40,
    redundant_jaccard: float = 0.85,
    baseline: float = BASELINE,
) -> dict:
    """Rank pairs of TODAY's pools by overlap (forward-looking, pre-draw, no
    leakage).  ``complementary`` = lowest Jaccard first (widest union ⇒ most raw
    coverage for a multi-number / multi-ticket play); ``redundant`` = pairs whose
    pools are near-identical (Jaccard ≥ ``redundant_jaccard``) so a second bet on
    both is wasted.  Each pair carries the honest size-law union expectation
    (0.25 × union_size).  Deterministic."""
    raw_cands = [m for m in ranked_methods if m in today_pools][:candidate_n]
    today_pools, duplicate_groups = collapse_duplicate_pools(
        {m: today_pools[m] for m in raw_cands}, raw_cands
    )
    cands = [m for m in raw_cands if m in today_pools]
    comp: list[dict] = []
    red: list[dict] = []
    for a, b in combinations(cands, 2):
        pa, pb = today_pools[a], today_pools[b]
        j = jaccard(pa, pb)
        rec = {
            "method_a": a,
            "method_b": b,
            "jaccard": round(j, 3),
            "overlap": len(pa & pb),
            "union_size": len(pa | pb),
            "expected_union_hits": round(baseline * len(pa | pb), 2),
        }
        comp.append(rec)
        if j >= redundant_jaccard:
            red.append(rec)
    comp.sort(
        key=lambda r: (r["jaccard"], -r["union_size"], r["method_a"], r["method_b"])
    )
    red.sort(key=lambda r: (-r["jaccard"], r["method_a"], r["method_b"]))
    return {
        "complementary": comp[:top_n],
        "redundant": red[:top_n],
        "candidate_n": len(cands),
        "duplicate_groups": duplicate_groups,
    }


# ---------------------------------------------------------------------------
# 3. Co-hits — which two methods both hit ≥threshold on the same day, and why?
# ---------------------------------------------------------------------------
def cohit_pairs(
    per_day: Panel,
    dates: list[str],
    methods: set[str] | None = None,
    threshold: int = 10,
    min_history: int = 40,
    top_n: int = 8,
    pool_size: int = POOL_SIZE,
) -> dict:
    """Count same-day double-highs (both methods hit ≥ ``threshold``/20) over
    ``dates`` (assumed history).  Efficient: only the (few) daily winners are
    paired, so cost is Σ C(winners_d, 2), not O(methods²).

    Returns the top pairs by co-hit count plus pooled clustering stats and the
    i.i.d. yardsticks (single-cell P and its square) that show the co-hits are a
    day-effect, not a per-pair skill.  Deterministic."""
    day_count: dict[str, int] = defaultdict(int)
    for d in dates:
        for m in _dedupe_day(per_day[d], methods, pool_size):
            day_count[m] += 1
    eligible = {m for m, c in day_count.items() if c >= min_history}

    co: Counter = Counter()
    hot_days: dict[str, int] = defaultdict(int)
    winners_per_day: list[int] = []
    total_cells = 0
    for d in dates:
        winners: list[str] = []
        for m, (_pool, h, _s) in _dedupe_day(per_day[d], methods, pool_size).items():
            if m not in eligible:
                continue
            total_cells += 1
            if h >= threshold:
                winners.append(m)
        if winners:
            winners.sort()
            winners_per_day.append(len(winners))
            for m in winners:
                hot_days[m] += 1
            for a, b in combinations(winners, 2):
                co[(a, b)] += 1

    n_days = len(dates)
    pairs = [
        {
            "method_a": a,
            "method_b": b,
            "co_days": c,
            "days_a": hot_days[a],
            "days_b": hot_days[b],
            "observed_co_rate": round(c / n_days, 4) if n_days else 0.0,
        }
        for (a, b), c in co.items()
    ]
    pairs.sort(
        key=lambda r: (
            -r["co_days"],
            -(r["days_a"] + r["days_b"]),
            r["method_a"],
            r["method_b"],
        )
    )

    p_single = hyper_tail(threshold, pool_size)
    total_ge = sum(winners_per_day)
    pooled = {
        "n_days": n_days,
        "n_methods": len(eligible),
        "days_any_ge": len(winners_per_day),
        "total_cells_ge": total_ge,
        "mean_winners_on_hit_days": round(float(np.mean(winners_per_day)), 2)
        if winners_per_day
        else 0.0,
        "max_winners_one_day": max(winners_per_day) if winners_per_day else 0,
        "per_cell_rate": round(total_ge / total_cells, 5) if total_cells else 0.0,
        "single_cell_rate": round(p_single, 4),
        "iid_cell_rate": p_single**2,
        "threshold": threshold,
    }
    return {
        "threshold": threshold,
        "pool_size": pool_size,
        "pairs": pairs[:top_n],
        "pooled": pooled,
    }


# ---------------------------------------------------------------------------
# Render helpers (each returns a list[str] of markdown lines)
# ---------------------------------------------------------------------------
def _short(method: str, width: int = 30) -> str:
    if len(method) <= width:
        return method
    if width <= 3:
        return method[:width]
    tail = min(10, max(4, width // 3))
    head = width - tail - 3
    return f"{method[:head]}...{method[-tail:]}"


def render_persistence(prof: dict) -> list[str]:
    p = prof["pooled"]
    md = [
        "## 🔁 高命中持续性与周期 — “高命中能撑几天?” (描述性)\n",
        f"> **数据直答**: 一个方法的连续高命中 (≥{prof['hot_threshold']:.0%}/天) 平均只持续 "
        f"**{p['run_mean']:.1f} 天** (中位 {p['run_median']:.0f}, 最长 {p['run_max']}); 而纯 i.i.d. "
        f"随机预测的期望恰是 **{p['iid_run_mean']:.1f} 天** — 几乎相等. **{p['p_run1']:.0%}** 的热连击只有 "
        f"1 天, 仅 **{p['p_run_ge5']:.0%}** 撑到 ≥5 天. 日间 lag-1 自相关 ≈ **{p['lag1_autocorr']:+.3f}** "
        f"(白噪声). 高命中 (≥{p['high_rate_threshold']:.0%}) 的**次日**平均命中率 "
        f"**{p['day_after_high_rate']:.1%}** (n={p['day_after_high_n']}) ≈ 25% — 高命中**不延续**, "
        "次日立刻回落. **结论: 不存在可利用的“高命中周期/频率”, 追昨日热=追随机.**\n",
    ]
    pm = prof.get("per_method") or []
    if pm:
        md.append("| # | 方法 | 类别 | 历史天数 | 当前连热 | 最长连热 | 历史均率 |")
        md.append("|---|------|------|---------:|---------:|---------:|--------:|")
        for i, r in enumerate(pm, 1):
            md.append(
                f"| {i} | {_short(r['method'])} | {r['category']} | {r['n_days']} | "
                f"{r['current_streak']} | {r['longest_run']} | {r['mean_rate']:.1%} |"
            )
        md.append(
            "\n> “当前连热/最长连热” = 连续 ≥30%/天的天数, 纯历史描述. 即使当前连热=最长, "
            "次日命中率仍回落到 ≈25% (上面的次日均值), **不构成明日推荐**.\n"
        )
    return md


def render_complementary(comp: dict) -> list[str]:
    rows = comp.get("complementary") or []
    md = [
        "## 🤝 最互补方法对 — 并集覆盖最广 (今日 pre-draw 池)\n",
        "> 互补 = 两方法选号**重叠最少** ⇒ 并集覆盖号码最多. 对**宽网/多注 (冲命中数)** 最有用: "
        "并集越大命中**数**期望越高 (size 定律 E[命中]=0.25×并集). ⚠️ 它提升的是命中**数/覆盖**, "
        "**不是命中率** — 并集密度仍≈25%. 想要更高命中**率**仍只能靠缩小池 (见主推 best-shot).\n",
    ]
    if rows:
        md.append(
            "| 排名 | 方法 A | 方法 B | 重叠(Jaccard) | 并集号数 | 期望命中(并集) |"
        )
        md.append(
            "|-----:|--------|--------|--------------:|--------:|--------------:|"
        )
        for i, r in enumerate(rows, 1):
            md.append(
                f"| {i} | {_short(r['method_a'], 34)} | {_short(r['method_b'], 34)} | "
                f"{r['overlap']}号 / J={r['jaccard']:.2f} | {r['union_size']} | "
                f"{r['expected_union_hits']:.2f} |"
            )
    red = comp.get("redundant") or []
    if red:
        md.append(
            "\n> ♻️ **冗余对** (选号几乎相同, 别为两者各下一注 — 等于重复): "
            + "; ".join(
                f"{_short(r['method_a'], 28)} ≈ {_short(r['method_b'], 28)} (J={r['jaccard']:.2f})"
                for r in red[:4]
            )
        )
    dups = comp.get("duplicate_groups") or []
    if dups:
        md.append(
            "\n> 🧬 **完全重复池已合并**: "
            + "; ".join(
                f"{_short(g['canonical'], 28)} (+{len(g['aliases']) - 1} aliases)"
                for g in dups[:5]
            )
        )
    md.append("")
    return md


def render_cohit(co: dict) -> list[str]:
    p = co["pooled"]
    thr = co["threshold"]
    md = [
        f"## 👥 同日双高命中方法对 — “总是一天 20 中 {thr}+” 的真相 (描述性)\n",
        f"> 历史 {p['n_days']} 天里, 有 **{p['days_any_ge']} 天** 至少 1 个方法命中 ≥{thr}/20 "
        f"(=50%+); 这些天平均 **{p['mean_winners_on_hit_days']}** 个方法同时高命中, 最多一天 "
        f"**{p['max_winners_one_day']}** 个. 单方法单日 ≥{thr} 的概率仅 **{p['single_cell_rate']:.2%}** "
        f"(i.i.d.), 两方法**同日**双高的独立概率=平方 ≈ **{p['iid_cell_rate'] * 100:.3f}%**. 之所以仍能看到双高, "
        "是因为它们**扎堆在同几个“好对齐”的开奖日** (共享常客号), 是**当日效应, 非配对技能**. "
        "下面这些“双高对”是历史描述, **次日不会复现** — 不能据此追注.\n",
    ]
    rows = co.get("pairs") or []
    if rows:
        md.append(
            f"| # | 方法 A | 方法 B | 同日双高(≥{thr}) | A 高命中天 | B 高命中天 |"
        )
        md.append("|---|--------|--------|----------------:|----------:|----------:|")
        for i, r in enumerate(rows, 1):
            md.append(
                f"| {i} | {_short(r['method_a'], 34)} | {_short(r['method_b'], 34)} | "
                f"{r['co_days']} | {r['days_a']} | {r['days_b']} |"
            )
    else:
        md.append(
            f"> (历史上没有任意两个方法在同一天都命中 ≥{thr}/20 — 双高本就极罕见.)"
        )
    md.append("")
    return md
