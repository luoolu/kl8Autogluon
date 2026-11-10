#!/usr/bin/env python3
"""E114 — standalone tracker for methods that hit 50%+ MULTIPLE times.

User spec (2026-06-15): in a separate file, across **all** methods, track and
recommend the ones that have cleared **50%+ (≥10/20) more than once**, showing
their recent hit counts over **1-week / 2-week / 3-week / 1-month** windows and
the **next-period 50%+ probability**, with the highest-probability methods first.

Honesty (E104-E112, KL8 ≈ i.i.d. Bernoulli(0.25)): the next-draw probability of a
size-20 pool clearing 50% is a **constant 0.47%** (hypergeometric P(≥10/20)); it
does not differ between methods and does not rise with recent heat (the pooled
day-after-50+ rate collapses to ≈25%). So "highest probability first" is
implemented honestly as **highest empirical 50+ frequency first** (how often the
method has historically cleared 50%), with the constant i.i.d. forward base rate
shown in its own column and a sample-size caveat — a method showing 2×50+ over 26
days has a noisier "frequency" than 3×50+ over 153 days, and neither buys a
forward edge.

This is a leaf report built on the honest primitives in ``method_high_hit_trend``
and the panel loader in ``method_trend_picker``. Pure build/render + thin IO.

Usage:
    python Tools/multi_50_tracker.py [--date 2026-06-15] [--min-50 2]

Output:
    Forecasted/kl8/{date}/MULTI_50_TRACKER.md      — human-readable, ranked
    Forecasted/kl8/{date}/multi_50_tracker.json    — structured
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from datetime import date
from pathlib import Path

from method_high_hit_trend import (
    HIGH_HITS,
    VERY_HIGH_HITS,
    method_hit_history,
    next_period_high_prob,
    recent_trend,
    windowed_high_counts,
)
from method_trend_picker import (
    FORECAST_DIR,
    _category_of,
    load_panel,
    load_today_pools,
)

# 1-week / 2-week / 3-week / 1-month, as trailing draw counts (issue axis, E95).
WINDOWS_50 = (("一周内", 7), ("两周内", 14), ("三周内", 21), ("一个月内", 30))
MIN_50 = 2  # "多次" = cleared 50% at least this many times historically
# "周期到位" label = at least half the average 50+ gap has elapsed. Descriptive
# only: waiting times are memoryless, so it no longer gates the watch list.
CYCLE_DUE_RATIO = 0.5
MIN_RELIABLE_DAYS = 60  # below this, the 50+ frequency estimate is noise-dominated
CONSENSUS_MIN_COUNT = 2  # a number is "consensus" when >=2 cycle-due pools carry it
RADAR_MAX_GAP = 20  # E119 radar: avg 50+ gap ≤ this many draws = "short cycle"
RADAR_IMMINENT_SPAN = 2  # ±draws around the cycle threshold that count as ⚡ imminent
CONSENSUS_DISPLAY_MAX = 20  # keep the MD list scannable; full list stays in JSON
SINCE_SERIES_DISPLAY_MAX = 30
SHORT_CYCLE_HIT_TRACK_MAX = 60
COHIGH_RATE = 0.5  # E122: "共高" = 两方法当日命中率均 ≥ 50%
COHIGH_PAIRS_DISPLAY_MAX = 5
COHIGH_GROUPS_DISPLAY_MAX = 5  # E123: 历史总是一起高命中的方法组展示上限


def _fifty_frequency(hits_seq: list[tuple]) -> dict:
    """Full-history 50+ frequency: count, days, avg gap (days/count), recency."""
    hits = [h for _, h in hits_seq]
    n = len(hits)
    n50 = sum(1 for h in hits if h >= VERY_HIGH_HITS)
    n45 = sum(1 for h in hits if h >= HIGH_HITS)
    avg_gap = round(n / n50, 1) if n50 else None
    draws_since_last = None
    for i, h in enumerate(reversed(hits)):
        if h >= VERY_HIGH_HITS:
            draws_since_last = i
            break
    return {
        "n_days": n,
        "n50": n50,
        "n45": n45,
        "base_rate_50": round(n50 / n, 4) if n else 0.0,
        "avg_gap_days": avg_gap,
        "draws_since_last": draws_since_last,
    }


def _cycle_readiness(freq: dict, min_due_ratio: float = CYCLE_DUE_RATIO) -> dict:
    """Elapsed-time label derived from the method's own 50+ cadence.

    Descriptive only: P(≥10/20) is 0.47% for every pool on every draw and the
    wait for the next 50+ is memoryless, so "due" carries no forward
    information and is not used to filter the watch list."""
    since = freq.get("draws_since_last")
    avg_gap = freq.get("avg_gap_days")
    if since is None or not avg_gap:
        return {
            "cycle_due_score": 0.0,
            "cycle_due_threshold": None,
            "cycle_status": "周期未知",
            "is_cycle_due": False,
        }

    threshold = max(1, math.ceil(avg_gap * min_due_ratio))
    score = since / avg_gap
    if since == 0:
        status = "刚50+冷却"
        is_due = False
    elif since < threshold:
        status = "未到周期"
        is_due = False
    else:
        status = "周期到位"
        is_due = True

    return {
        "cycle_due_score": round(score, 4),
        "cycle_due_threshold": threshold,
        "cycle_status": status,
        "is_cycle_due": is_due,
    }


def _cycle_due_pool_summary(e: dict) -> dict:
    """Compact JSON row for methods whose current pool is cycle-due."""
    return {
        "method": e["method"],
        "equivalent_methods": e.get("equivalent_methods", []),
        "category": e["category"],
        "is_reliable": e.get("is_reliable", True),
        "n50": e["n50"],
        "base_rate_50": e["base_rate_50"],
        "avg_gap_days": e["avg_gap_days"],
        "draws_since_last": e["draws_since_last"],
        "cycle_due_score": e["cycle_due_score"],
        "cycle_due_threshold": e["cycle_due_threshold"],
        "cycle_status": e["cycle_status"],
        "is_cycle_due": e["is_cycle_due"],
        "has_today": e["has_today"],
        "pool": e["pool"],
    }


def _hit_series(seq: list[tuple]) -> list[dict]:
    """Full per-draw hit-count history for long-term daily tracking."""
    return [
        {
            "date": d,
            "hits": h,
            "rate": round(h / 20, 4),
            "is45": h >= HIGH_HITS,
            "is50": h >= VERY_HIGH_HITS,
        }
        for d, h in seq
    ]


def _since_series(seq: list[tuple], draws_since_last: int | None) -> list[dict]:
    """Per-period hit series for the N draws since the last 50+ (oldest→newest).

    ``N == draws_since_last`` (e.g. '距上次50+ 5期前' → the last 5 draws). Empty
    when the most recent draw was itself a 50+ (``draws_since_last == 0``) or no
    50+ ever occurred (``None``)."""
    if not draws_since_last:
        return []
    tail = seq[-draws_since_last:]
    return [
        {
            "date": d,
            "hits": h,
            "rate": round(h / 20, 4),
            "is45": h >= HIGH_HITS,
            "is50": h >= VERY_HIGH_HITS,
        }
        for d, h in tail
    ]


def _cycle_due_consensus(
    entries: list[dict], min_count: int = CONSENSUS_MIN_COUNT
) -> list[dict]:
    """Numbers shared by >=``min_count`` distinct cycle-due pools (deduped input).

    Pure coverage overlap — per-number forward probability stays 25% (i.i.d.);
    consensus only says "several independent-looking methods drew the same
    number today", which is useful for trimming a ticket, not an edge."""
    counts: Counter[int] = Counter()
    for e in entries:
        for n in set(e.get("pool") or []):
            counts[n] += 1
    return [
        {"number": n, "count": c}
        for n, c in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
        if c >= min_count
    ]


def _dedupe_by_current_pool(entries: list[dict]) -> list[dict]:
    """Collapse recommendation entries with identical current pools.

    The tracker still keeps each method in the full table; this only prevents
    duplicate recommendations/appendix rows when two method labels produce the
    exact same 20-number pool for the target date.
    """
    deduped: list[dict] = []
    seen: dict[tuple[int, ...], dict] = {}
    for entry in entries:
        key = tuple(entry.get("pool") or [])
        if key in seen:
            seen[key]["equivalent_methods"].append(entry["method"])
            continue
        row = {**entry, "equivalent_methods": []}
        seen[key] = row
        deduped.append(row)
    return deduped


def _radar_alert(e: dict, span: int = RADAR_IMMINENT_SPAN) -> str:
    """Timeliness alert for short-cycle multi-50+ methods (E119, task 1).

    🎯 = well past its average 50+ cycle (watch every draw); ⚡ = the cycle
    threshold is imminent / just reached (within ±``span`` draws); ❄️ = just
    hit or still early in the cycle. Descriptive cadence only — the forward
    i.i.d. probability stays 0.47% per draw."""
    since = e.get("draws_since_last")
    threshold = e.get("cycle_due_threshold")
    if since is None or threshold is None or since == 0:
        return "❄️"
    if since >= threshold + span:
        return "🎯"
    if since >= threshold - span:
        return "⚡"
    return "❄️"


def _short_cycle_radar(
    methods: list[dict], max_gap: float = RADAR_MAX_GAP
) -> list[dict]:
    """Short-cycle high-frequency subset, ranked by cycle progress descending.

    These are the methods that historically clear 50%+ every ≤``max_gap``
    draws — the ones whose NEXT 10+ day is most likely to fall inside a short
    watching window, so the user can catch it in time."""
    radar = [
        {**e, "radar_alert": _radar_alert(e)}
        for e in methods
        if e.get("avg_gap_days") is not None and e["avg_gap_days"] <= max_gap
    ]
    radar.sort(
        key=lambda e: (
            -e.get("cycle_due_score", 0.0),
            -e.get("base_rate_50", 0.0),
            e["method"],
        )
    )
    return radar


def build_cohigh_block(
    per_day: dict,
    dates: list[str],
    draws: dict,
    today_pools: dict[str, set[int]] | None = None,
    min_rate: float = COHIGH_RATE,
) -> dict:
    """E122 — 昨日共高方法对及其交集 (事后审计) + 今日事前交集.

    事后: 最近一个已计分日上命中率均 ≥``min_rate`` 的不同池方法对, 其交集号
    + 实际命中对照 — 即用户要的"两方法都命中 11 个, 交集就是那 11 个";
    只有开奖后才能圈出 (选择条件已含命中, 密度高是构造使然)。
    事前: 昨日 top-2 不同池方法的**今日**池交集 (早晨可执行) — E122 回放
    177 天: 逐号 26.37% CI[23.7,29.2] 含 25% → 无超额, 仅作缩票参考。
    E123 追加: ``persistent_groups`` — 历史上同一天一起高命中 (≥45%) 次数
    最多的方法组及其今日池交集, 便于每天选号。"""
    today_pools = today_pools or {}
    scored = [d for d in dates if d in per_day and d in draws]
    out: dict = {
        "yesterday": None,
        "pairs": [],
        "n_pairs": 0,
        "n_cohigh_methods": 0,
        "exante": None,
        "persistent_groups": _persistent_cohigh_groups(per_day, dates, today_pools),
    }
    if not scored:
        return out
    yd = scored[-1]
    drawn = draws[yd]
    out["yesterday"] = yd

    # -- 事后: 昨日共高对 (同池去重, 只留第一个标签) --------------------
    hi: list[tuple[str, frozenset[int]]] = []
    seen_pools: set[frozenset[int]] = set()
    for m in sorted(per_day[yd]):
        pool, h, s = per_day[yd][m]
        if s <= 0 or h / s < min_rate:
            continue
        key = frozenset(pool)
        if key in seen_pools:
            continue
        seen_pools.add(key)
        hi.append((m, key))
    out["n_cohigh_methods"] = len(hi)
    pairs: list[dict] = []
    for i in range(len(hi)):
        for j in range(i + 1, len(hi)):
            (m1, p1), (m2, p2) = hi[i], hi[j]
            inter = p1 & p2
            if not inter:
                continue
            hit = sorted(inter & drawn)
            pairs.append(
                {
                    "m1": m1,
                    "m2": m2,
                    "inter_size": len(inter),
                    "inter_hits": len(hit),
                    "inter_rate": round(len(hit) / len(inter), 4),
                    "hit_nums": hit,
                    "inter": sorted(inter),
                }
            )
    pairs.sort(key=lambda p: (-p["inter_rate"], -p["inter_hits"], p["m1"], p["m2"]))
    out["n_pairs"] = len(pairs)
    out["pairs"] = pairs[:COHIGH_PAIRS_DISPLAY_MAX]

    # -- 事前: 昨日 top-2 不同池方法的今日池交集 --------------------------
    ranked: list[str] = []
    seen2: set[frozenset[int]] = set()
    for m in sorted(
        (m for m, (_p, h, s) in per_day[yd].items() if s > 0),
        key=lambda m: (-per_day[yd][m][1] / per_day[yd][m][2], m),
    ):
        key = frozenset(per_day[yd][m][0])
        if key in seen2:
            continue
        seen2.add(key)
        if m in today_pools:
            ranked.append(m)
        if len(ranked) == 2:
            break
    if len(ranked) == 2:
        m1, m2 = ranked
        inter = today_pools[m1] & today_pools[m2]
        if inter:
            out["exante"] = {
                "m1": m1,
                "m2": m2,
                "r1": round(per_day[yd][m1][1] / per_day[yd][m1][2], 4),
                "r2": round(per_day[yd][m2][1] / per_day[yd][m2][2], 4),
                "inter": sorted(inter),
            }
    return out


def _persistent_cohigh_groups(
    per_day: dict,
    dates: list[str],
    today_pools: dict[str, set[int]],
    max_groups: int = COHIGH_GROUPS_DISPLAY_MAX,
) -> list[dict]:
    """E123 — 历史上总是一起高命中的方法组及其今日池交集.

    复用 daily_top_intersection.build_cohigh_groups (同一实现, 两边报表一致);
    懒导入避免循环依赖风险。无今日池时返回空列表 (空安全)。"""
    if not today_pools:
        return []
    from daily_top_intersection import build_cohigh_groups

    return build_cohigh_groups(per_day, dates, today_pools, max_groups=max_groups)


def build_multi_50_tracking(
    per_day: dict,
    dates: list[str],
    today_pools: dict[str, set[int]] | None = None,
    min_50: int = MIN_50,
    windows: tuple = WINDOWS_50,
    max_methods: int | None = None,
) -> dict:
    """Across all methods, collect those with ≥``min_50`` historical 50+ days.

    Ranked by empirical 50+ frequency descending (then raw count, then tightest
    average gap) — the honest reading of "highest 50%+ probability first". The
    forward i.i.d. probability is constant and attached to every entry."""
    today_pools = today_pools or {}
    hist = method_hit_history(per_day, dates)
    fwd = round(next_period_high_prob(hi=VERY_HIGH_HITS), 6)

    methods: list[dict] = []
    for m, seq in hist.items():
        freq = _fifty_frequency(seq)
        if freq["n50"] < min_50:
            continue
        pool = sorted(today_pools.get(m, set()))
        cycle = _cycle_readiness(freq)
        methods.append(
            {
                "method": m,
                "category": _category_of(m),
                "is_reliable": freq["n_days"] >= MIN_RELIABLE_DAYS,
                "n50": freq["n50"],
                "n45": freq["n45"],
                "n_days": freq["n_days"],
                "base_rate_50": freq["base_rate_50"],
                "avg_gap_days": freq["avg_gap_days"],
                "draws_since_last": freq["draws_since_last"],
                "hit_series": _hit_series(seq),
                "since_series": _since_series(seq, freq["draws_since_last"]),
                "windows": windowed_high_counts(seq, windows),
                "trend": recent_trend(seq),
                "next_period_50_prob": fwd,
                "has_today": m in today_pools,
                "pool": pool,
                **cycle,
            }
        )

    methods.sort(
        key=lambda e: (
            -e["base_rate_50"],
            -e["n50"],
            e["avg_gap_days"] if e["avg_gap_days"] is not None else 1e9,
            e["method"],
        )
    )

    # Reliable history first (>=MIN_RELIABLE_DAYS): a 2×50+ streak over 3 weeks
    # is far noisier than the same count over 5 months, so short-history
    # methods must not crowd out well-measured ones (E109 multiple-comparison
    # lesson: with ~100 tracked pools, a few short samples always look hot).
    def _current_entries(entries) -> list[dict]:
        return _dedupe_by_current_pool(
            sorted(
                entries,
                key=lambda e: (
                    not e["is_reliable"],
                    -e["cycle_due_score"],
                    -e["base_rate_50"],
                    -e["n50"],
                    e["avg_gap_days"] if e["avg_gap_days"] is not None else 1e9,
                    e["method"],
                ),
            )
        )

    cycle_due_current_entries = _current_entries(
        e for e in methods if e["has_today"] and e["is_cycle_due"]
    )
    # Watch list: every tracked method with a pool today, in the same order as
    # before. No "周期到位" gate — the per-draw probability is 0.47% regardless
    # of how long ago the last 50+ was.
    recommended = _current_entries(e for e in methods if e["has_today"])[:5]
    visible_methods = methods if max_methods is None else methods[:max_methods]
    return {
        "radar_max_gap": RADAR_MAX_GAP,
        "short_cycle_radar": _short_cycle_radar(methods),
        "windows": [{"label": label, "n": w} for label, w in windows],
        "min_50": min_50,
        "cycle_due_ratio": CYCLE_DUE_RATIO,
        "next_period_50_prob": fwd,
        "next_period_45_prob": round(next_period_high_prob(hi=HIGH_HITS), 6),
        "n_tracked": len(methods),
        "methods": visible_methods,
        "recommended": recommended,
        "cycle_due_current_pools": [
            _cycle_due_pool_summary(e) for e in cycle_due_current_entries
        ],
        "cycle_due_consensus": _cycle_due_consensus(cycle_due_current_entries),
    }


# --------------------------------------------------------------------------- #
# Render                                                                       #
# --------------------------------------------------------------------------- #
def _gap_str(e: dict) -> str:
    g = e.get("avg_gap_days")
    return f"约{g:.0f}天/次" if g else "—"


def _since_str(e: dict) -> str:
    """'距上次50+' for a recommendation title — draws since the method last cleared 50%.

    0 means the most recent draw was itself a 50+ (just hit); None means it has
    never cleared 50% in the tracked history."""
    since = e.get("draws_since_last")
    if since is None:
        return "距上次50+ —"
    if since == 0:
        return "距上次50+ 0期前(昨日刚中)"
    return f"距上次50+ {since}期前"


def _trend_cell(tr: dict) -> str:
    return f"{tr.get('arrow', '→')} {tr.get('rate_short', 0):.0%}"


def _cycle_str(e: dict) -> str:
    status = e.get("cycle_status", "周期未知")
    threshold = e.get("cycle_due_threshold")
    score = e.get("cycle_due_score", 0.0)
    if threshold is None:
        return status
    return f"{status} {score:.0%}/≥{threshold}期"


def _since_series_line(e: dict) -> str | None:
    """Render the per-period hit series since the last 50+, with a simple trend.

    e.g. '距上次50+ 5期每日命中: 3 → 7 → 4 → 6 → 2/20 (均6.4, 趋势📉)'. Pure
    description; the next-draw probability is unchanged (i.i.d., 0.47%)."""
    full_series = e.get("since_series") or []
    n_total = len(full_series)
    if n_total == 0:
        return None
    omitted = max(0, n_total - SINCE_SERIES_DISPLAY_MAX)
    series = full_series[-SINCE_SERIES_DISPLAY_MAX:]
    n = len(series)
    cells = []
    for s in series:
        mark = "🔥" if s.get("is50") else "▲" if s.get("is45") else ""
        cells.append(f"{s['hits']}{mark}")
    seq_str = " → ".join(cells)
    hits = [s["hits"] for s in series]
    mean = sum(hits) / n if n else 0.0
    # trend over the window: compare first vs second half (newest matters)
    if n >= 2:
        half = n // 2
        early = sum(hits[:half]) / half if half else hits[0]
        late = sum(hits[n - half :]) / half if half else hits[-1]
        arrow = "📈" if late - early >= 1 else "📉" if late - early <= -1 else "→"
    else:
        arrow = "→"
    scope = f"最近{n}期, 前{omitted}期略" if omitted else f"{n}期"
    return (
        f"- 距上次50+ {n_total}期每日命中({scope}, 个/20): **{seq_str}** "
        f"(均{mean:.1f}, 趋势{arrow}; 🔥=该期≥10/20, ▲=≥9/20)"
    )


def _hit_track_cell(e: dict) -> str:
    """Compact table cell for per-draw hit-count tracking."""
    full_series = e.get("hit_series") or []
    if not full_series:
        return "—"
    avg_gap = e.get("avg_gap_days")
    max_display = (
        SHORT_CYCLE_HIT_TRACK_MAX
        if avg_gap is not None and avg_gap <= 20
        else SINCE_SERIES_DISPLAY_MAX
    )
    omitted = max(0, len(full_series) - max_display)
    series = full_series[-max_display:]
    cells = []
    for s in series:
        if s.get("is50"):
            cells.append(f"{s['hits']}🔥")
        elif s.get("is45"):
            cells.append(f"{s['hits']}▲")
        else:
            cells.append(str(s["hits"]))
    scope = f"近{len(series)}/共{len(full_series)}期"
    if omitted:
        scope += f"(前{omitted}期略)"
    return f"{scope}: " + " → ".join(cells)


def _pool_cell(e: dict) -> str:
    pool = e.get("pool") or []
    if not pool:
        return "—"
    return "`" + ", ".join(str(n) for n in pool) + "`"


def _cycle_due_current_pool_rows(block: dict) -> list[dict]:
    rows = block.get("cycle_due_current_pools")
    if rows is not None:
        return rows
    return sorted(
        (
            e
            for e in block.get("methods", [])
            if e.get("has_today") and e.get("is_cycle_due")
        ),
        key=lambda e: (
            -e.get("cycle_due_score", 0.0),
            -e.get("base_rate_50", 0.0),
            -e.get("n50", 0),
            e.get("avg_gap_days") if e.get("avg_gap_days") is not None else 1e9,
            e.get("method", ""),
        ),
    )


def _tldr_lines(block: dict) -> list[str]:
    """📌 今日速读 — 把用户选号最需要的三件事摆在最顶部 (E116/E119 可选择性优化):

    1. 雷达预警灯汇总 (🎯/⚡ 方法名, 盯哪几个);
    2. 共识号速览 (周期到位多池重叠最高的号, 缩小票用);
    3. 观察名单第一行。
    全为描述性导航, 不改变任何概率。"""
    out: list[str] = ["## 📌 今日速读\n"]
    radar = block.get("short_cycle_radar") or []
    watch = [e for e in radar if e.get("radar_alert") in ("🎯", "⚡")]
    if watch:
        names = ", ".join(f"{e['radar_alert']}{e['method'][:30]}" for e in watch[:5])
        out.append(f"- **监控中的短周期方法** ({len(watch)} 个到位/临界): {names}")
    else:
        out.append("- 短周期雷达今日无 🎯/⚡ 预警 (均刚中过或周期尚早)。")
    consensus = block.get("cycle_due_consensus") or []
    if consensus:
        top = consensus[:10]
        nums = "  ".join(f"{c['number']:02d}×{c['count']}" for c in top)
        out.append(f"- **周期到位共识号 top{len(top)}** (号×池数, 缩票参考): `{nums}`")
    rec = block.get("recommended") or []
    if rec:
        e = rec[0]
        out.append(
            f"- **列表第一**: {e['method'][:40]} — {_since_str(e)}, 周期 {_cycle_str(e)}, "
            f"近况 {_trend_cell(e['trend'])}。"
        )
    out.append("- 提醒: 以上均为描述性导航, 逐号/每池前瞻概率不变 (25% / 0.47%)。\n")
    return out


def render_md(block: dict) -> str:
    """Render the standalone MULTI_50_TRACKER.md report."""
    p50 = block.get("next_period_50_prob", 0.0)
    min_50 = block.get("min_50", MIN_50)
    n_tracked = block.get("n_tracked", 0)
    windows = block.get("windows", [])
    cycle_due_ratio = block.get("cycle_due_ratio", CYCLE_DUE_RATIO)
    win_labels = [w["label"] for w in windows]

    md: list[str] = [
        "# 多次 50%+ 命中方法追踪 (E114) — 全方法\n",
        f"> 跟踪**所有方法**中历史上 **≥{min_50} 次** 清过 **50%+ (≥10/20)** 的方法, "
        "给出近 **1周/2周/3周/1月** 的 50+/45+ 命中次数、频率(平均多久一次 50+)、"
        "近况趋势, 以及**下期 50%+ 概率**。‘周期到位’只是标签 "
        f"(距上次 50+ 已达其历史平均 50+ 间隔的 {cycle_due_ratio:.0%}): "
        "等待时间无记忆, 到位与否都不改变下期概率, 观察名单不按它筛选。\n",
        f"> ⚠️ **诚实声明**: KL8 每号≈i.i.d. Bernoulli(0.25)。任意 size-20 池**下期**"
        f"清 50% 的概率 = **{p50:.2%}** (超几何 P(≥10/20)), 清 45% = "
        f"**{block.get('next_period_45_prob', 0):.2%}** — 这是**常数**, 对所有方法相同, "
        "**不因历史多次 50+ 或近期热而升高** (高命中次日回落≈25%, E106/E108)。"
        "因此‘概率最高排前面’按**历史 50+ 频率**(描述性)排序; 短历史方法的高频率样本更小、"
        "更易是运气, 请同时看‘历史天数’。**不构成 >25% 期望命中率的承诺** (E104-E112)。\n",
    ]

    md += _tldr_lines(block)

    rec = block.get("recommended", [])
    md.append(
        f"## 👀 观察名单 (描述性, 每期概率恒为 {p50:.2%}; 今日有号码池, "
        f"可靠历史(≥{MIN_RELIABLE_DAYS}天)优先, 再按距上次50+的间隔比+历史频率排序, "
        f"共 {len(rec)} 个)\n"
    )
    if rec:
        for i, e in enumerate(rec, 1):
            pool_str = (
                ", ".join(str(n) for n in e["pool"]) if e["pool"] else "(今日无池)"
            )
            reliab = "" if e.get("is_reliable", True) else " ⚠样本不足"
            md.append(
                f"**{i}. {e['method']}** ({e['category']}) — **{_since_str(e)}** — 历史 "
                f"**{e['n50']}×50+** / {e['n45']}×45+ over {e['n_days']}天{reliab} "
                f"(频率 {_gap_str(e)}), 周期 **{_cycle_str(e)}**, 近况 {_trend_cell(e['trend'])}"
            )
            if e.get("equivalent_methods"):
                md.append(f"- 同池合并: `{', '.join(e['equivalent_methods'])}`")
            since_line = _since_series_line(e)
            if since_line:
                md.append(since_line)
            md.append(f"- 池(20号): `{pool_str}`")
        md.append("")
    else:
        md.append("(今日无多次-50+ 方法有号码池)\n")

    radar = block.get("short_cycle_radar") or []
    radar_gap = block.get("radar_max_gap", RADAR_MAX_GAP)
    md.append(
        f"## 📡 短周期高频雷达 (平均 ≤{radar_gap}期 一次 50+, 按周期进度排序, "
        f"共 {len(radar)} 个)\n"
    )
    md.append(
        f"> 这些方法历史上平均每 ≤{radar_gap} 期清一次 50%+ (事后统计)。"
        "🎯=距上次 50+ 已明显超过其历史平均间隔 · ⚡=接近平均间隔 · "
        "❄️=刚中过或间隔尚短。等待时间无记忆: 标记只描述距上次的间隔, "
        f"不表示更可能再中; 节奏为**描述性**统计, 单期前瞻概率仍恒 {p50:.2%}。\n"
    )
    if radar:
        md.append(
            "| 预警 | 方法 | 类别 | 50+频率 | 距上次 | 周期 | 近况 | 当期号码池 |"
        )
        md.append("|:---:|------|------|------|------:|------|------|------|")
        for e in radar:
            since = e.get("draws_since_last")
            since_str = f"{since}期前" if since is not None else "—"
            md.append(
                f"| {e['radar_alert']} | {e['method'][:36]} | {e['category']} | "
                f"{e['n50']}×/{e['n_days']}天 ({_gap_str(e)}) | {since_str} | "
                f"{_cycle_str(e)} | {_trend_cell(e['trend'])} | {_pool_cell(e)} |"
            )
        md.append("")
    else:
        md.append(f"(暂无平均 ≤{radar_gap}期 一次 50+ 的短周期方法)\n")

    cohigh = block.get("cohigh") or {}
    if cohigh.get("yesterday"):
        md.append(
            f"## 🤝 昨日共高方法交集 (E122) — {cohigh['yesterday']} 实录 + 今日参考\n"
        )
        md.append(
            "> **事后实录**: 昨日命中率均 ≥50% 的不同池方法对及其交集号 (即用户要的"
            "‘两方法都命中 11 个 → 交集就是那 11 个’)。⚠️ 密度高是**套套逻辑**: "
            "选择条件已包含命中, 只有开奖后才能圈出, 无法事前下注。E122 无泄漏回放 "
            "177 天已证: 所有事前选择器 (昨日冠军对/历史共高对/周期到位对) 的交集号"
            "逐号命中率 CI 均含 25% — **共高交集无事前超额** (第 23 次 i.i.d. 确认)。\n"
        )
        if cohigh.get("pairs"):
            md.append(
                f"昨日共高方法 {cohigh['n_cohigh_methods']} 个 (不同池), "
                f"共高对 {cohigh['n_pairs']} 对, 展示交集密度最高的 "
                f"{len(cohigh['pairs'])} 对:\n"
            )
            md.append("| 方法对 | 交集大小 | 交集命中 | 密度 | 交集号 (✅=开出) |")
            md.append("|--------|-------:|-------:|-----:|------------------|")
            for p in cohigh["pairs"]:
                hit = set(p["hit_nums"])
                nums = " ".join(
                    f"**{n:02d}**✅" if n in hit else f"{n:02d}" for n in p["inter"]
                )
                md.append(
                    f"| {p['m1'][:24]} × {p['m2'][:24]} | {p['inter_size']} | "
                    f"{p['inter_hits']} | {p['inter_rate']:.0%} | {nums} |"
                )
            md.append("")
        else:
            md.append("昨日无共高方法对 (无两个不同池方法同日 ≥50%)。\n")
        ex = cohigh.get("exante")
        if ex:
            nums = " ".join(f"{n:02d}" for n in ex["inter"])
            md.append(
                f"**今日事前参考** (昨日命中率 top-2 不同池方法的今日池交集, "
                f"仅作缩票顺序): {ex['m1'][:28]} ({ex['r1']:.0%}) × "
                f"{ex['m2'][:28]} ({ex['r2']:.0%}) → `{nums}` "
                f"— 逐号前瞻概率仍 25% (E122: 26.37% CI 含 25%, null)。\n"
            )
        groups = cohigh.get("persistent_groups") or []
        if groups:
            md.append("### 🧲 总是一起高命中的方法组 × 今日池交集 (E123)\n")
            md.append(
                "> 历史上**同一天**双双 ≥45% (≥9/20) 次数最多的方法对 (同池不算两票), "
                "给出它们**今日**池的交集号, 便于每天选择。⚠️ 共高节奏为**事后描述**; "
                "事前交集逐号命中率仍 25% (E122 null), 只作缩票参考。\n"
            )
            md.append("| # | 方法对 | 历史共高 | 共高频率 | 交集大小 | 今日交集号 |")
            md.append("|---|--------|-------:|------:|------:|------------|")
            for i, g in enumerate(groups, 1):
                nums = " ".join(f"{n:02d}" for n in g["inter"])
                md.append(
                    f"| {i} | {g['m1'][:24]} × {g['m2'][:24]} | "
                    f"{g['n_cohigh']}×/{g['n_both']}天 | {g['cohigh_ratio']:.0%} | "
                    f"{g['inter_size']} | `{nums}` |"
                )
            md.append("")

    md.append(f"## 📋 全部多次 50%+ 方法 (共 {n_tracked} 个, 按历史 50+ 频率降序)\n")
    if not block.get("methods"):
        md.append(f"(暂无方法历史上 ≥{min_50} 次清过 50%)\n")
        return "\n".join(md)

    head = (
        "| # | 方法 | 类别 | 历史50+/天数 | 50+频率 | 频率(平均) | 距上次 | 周期状态 | "
    )
    head += " | ".join(f"{lab}50+" for lab in win_labels)
    head += " | 近况 | 下期50%概率 | 每期命中跟踪 | 当期号码池 |"
    sep = "|---|------|------|------|------:|------|------:|------|"
    sep += "|".join([":---:"] * len(win_labels))
    sep += "|------|------:|------|------|"
    md.append(head)
    md.append(sep)
    for i, e in enumerate(block["methods"], 1):
        since = e.get("draws_since_last")
        since_str = f"{since}期前" if since is not None else "—"
        win_cells = " | ".join(f"{e['windows'][lab]['n50']}" for lab in win_labels)
        md.append(
            f"| {i} | {e['method'][:36]} | {e['category']} | "
            f"{e['n50']}/{e['n_days']} | {e['base_rate_50']:.1%} | "
            f"{_gap_str(e)} | {since_str} | {_cycle_str(e)} | {win_cells} | "
            f"{_trend_cell(e['trend'])} | {e['next_period_50_prob']:.2%} | "
            f"{_hit_track_cell(e)} | {_pool_cell(e)} |"
        )
    md.append(
        f"\n> ‘50+频率’ = 历史 50+ 天数 ÷ 总天数 (描述性, 排序键)。‘下期50%概率’ 对所有方法"
        f"恒为 {p50:.2%} (i.i.d. 基线) — 这一列相同, 正说明多次 50+ 是**事后描述**, "
        "不能事前兑现为更高的中奖概率。想提高**单日命中率**的唯一诚实杠杆是缩小池 (方差更大), "
        "想提高**命中数**的唯一杠杆是扩大池 (size 定律) — 见 TREND_RECOMMENDATION.md。\n"
    )
    md.append("## 🔎 周期到位方法当期号码池\n")
    due_rows = _cycle_due_current_pool_rows(block)
    if due_rows:
        md.append(
            "> 仅列出当前期有号码池且周期到位的方法，便于观察；不是额外概率承诺。\n"
        )
        md.append("| # | 方法 | 类别 | 距上次 | 周期 | 当期号码池 |")
        md.append("|---|------|------|------:|------|------|")
        for i, e in enumerate(due_rows, 1):
            pool_str = (
                ", ".join(str(n) for n in e["pool"]) if e.get("pool") else "(今日无池)"
            )
            md.append(
                f"| {i} | {e['method'][:36]} | {e['category']} | {_since_str(e)} | "
                f"{_cycle_str(e)} | `{pool_str}` |"
            )
            if e.get("equivalent_methods"):
                md.append(
                    f"|   | ↳ 同池合并: {', '.join(e['equivalent_methods'])[:60]} |  |  |  |  |"
                )
        md.append("")
    else:
        md.append("(当前期暂无“今日有号码池 + 周期到位”的方法)\n")

    consensus = block.get("cycle_due_consensus") or []
    if consensus:
        md.append("## 🤝 周期到位方法共识号码\n")
        md.append(
            f"> 被 ≥{CONSENSUS_MIN_COUNT} 个**不同池**的周期到位方法同时选中的号码 "
            "(同池合并只计一次)。仅为**覆盖重叠**的描述: 每个号码下期命中概率仍是 25% "
            "(i.i.d.), 共识不加成; 若要从多个池缩成一张小票, 用共识数降序是无害的裁剪顺序。\n"
        )
        top = consensus[:CONSENSUS_DISPLAY_MAX]
        cells = [f"**{c['number']}**×{c['count']}" for c in top]
        more = (
            f" (仅显示前 {len(top)}/{len(consensus)} 个, 完整列表见 JSON)"
            if len(consensus) > len(top)
            else ""
        )
        md.append(f"- 共识号码 (号×池数, 池数降序){more}: " + ", ".join(cells) + "\n")

    md.append("## 🧭 选号参考导航 (配套报表)\n")
    md.append(
        "> 本表按**历史 50+ 频率**列出多次 50+ 的方法池 (描述性排序)。若要**主动提高观测到"
        "高命中率的机会**, 请配合看:\n"
        "> - **HIGH_DENSITY_POOLS.md** — 缩小池 (size 8-20) 的‘选择指南’表: 直接告诉你"
        "每种池大小/注数下 P(至少一池≥50%/60%) 与需买号数, 按偏好挑一行照做。\n"
        "> - **CONFIDENCE_CORE.md** — 当日全方法投票最高、且不与昨日重复的 top-10 置信核, "
        "便于缩成小票。\n"
        "> 三者共同的诚实底线: **逐号/每池期望命中率恒 25%**, 提升的只是 50+/60+ 的**观测"
        "频率** (方差杠杆), 不是 EV。\n"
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
    (out_dir / "multi_50_tracker.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    md_path = out_dir / "MULTI_50_TRACKER.md"
    md_path.write_text(render_md(block), encoding="utf-8")
    return str(md_path)


def generate(
    target_date: str, forecast_dir: Path = FORECAST_DIR, min_50: int = MIN_50
) -> dict:
    """Build from the full panel (history strictly before ``target_date``) and write."""
    dates, per_day, draws = load_panel(forecast_dir)
    history = [d for d in dates if d < target_date]
    today_pools = load_today_pools(target_date, forecast_dir)
    block = build_multi_50_tracking(
        per_day, history, today_pools=today_pools, min_50=min_50
    )
    block["cohigh"] = build_cohigh_block(
        per_day, history, draws, today_pools=today_pools
    )
    write_outputs(block, target_date, forecast_dir)
    return block


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", default=str(date.today()))
    parser.add_argument("--min-50", type=int, default=MIN_50)
    args = parser.parse_args()
    block = generate(args.date, min_50=args.min_50)
    print(
        f"[{args.date}] multi-50+ methods tracked={block['n_tracked']} "
        f"(min_50={args.min_50}); next-draw P(>=50%)={block['next_period_50_prob']:.2%}"
    )
    for e in block["methods"][:10]:
        print(
            f"  {e['method'][:40]:40s} {e['n50']}x50+/{e['n_days']}d "
            f"freq={e['base_rate_50']:.1%} {_gap_str(e)}"
        )
    print(f"  -> {FORECAST_DIR / args.date / 'MULTI_50_TRACKER.md'}")


if __name__ == "__main__":
    main()
