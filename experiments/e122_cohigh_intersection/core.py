"""E122 — 当日共高方法交集研究: 事后描述 vs 事前可兑现.

用户 2026-07-09 (follow-up): MULTI_50_TRACKER — 准确抓取当日高命中方法及其
交集 (如两方法今天都命中 11 个号, 交集就是那 11 个号), 获取超额收益.

诚实拆解:
- "两方法今天都命中 11 个" 只有开奖后才知道 → 共高交集本质是**事后描述**;
  交集号大多=当天开出的号, 事后密度高是套套逻辑 (选择条件里已含命中).
- 能否兑现"超额收益"取决于**事前** (早晨) 能否挑出今晚将共高的方法对.
  本实验对多种无泄漏事前选择器做 walk-forward: 逐号命中率 CI 下界 > 25%
  才算真信号 (E104/E106/E108/E110 的 bar: 昨日冠军次日回落 ≈25%).

选择器 (全部只用严格早于当日的数据):
- yesterday_top2: 昨日命中率 top-2 (不同池) 的今日池交集.
- cohist: 历史共高次数最多的方法对的今日池交集.
- cycle_due: 50+ 周期到位 (E114 雷达逻辑) 的 top-2 方法今日池交集.
"""

from __future__ import annotations

from itertools import combinations
from math import sqrt

VERY_HIGH_RATE = 0.5  # "高命中" = 当日命中率 ≥ 50% (10+/20)
SELECTORS = ("yesterday_top2", "cohist", "cycle_due")


# --------------------------------------------------------------------------- #
# 事后 (retrospective): 共高对 + 交集密度 — 描述性
# --------------------------------------------------------------------------- #
def cohigh_pairs(
    day_scores: dict[str, tuple[set[int], int, int]],
    min_rate: float = VERY_HIGH_RATE,
) -> list[dict]:
    """当日全部共高方法对 (两方法当日命中率均 ≥ min_rate, 池不相同).

    ``day_scores[m] = (pool, hits, size)``. 交集密度 = 交集中命中号占比 —
    注意这是**事后**统计: 选择条件已包含命中, 密度高是构造使然, 非 edge."""
    hi = [
        (m, pool, hits)
        for m, (pool, hits, size) in day_scores.items()
        if size > 0 and hits / size >= min_rate
    ]
    out: list[dict] = []
    for (m1, p1, h1), (m2, p2, h2) in combinations(sorted(hi), 2):
        if p1 == p2:
            continue  # 同池两标签不是独立确认
        inter = p1 & p2
        if not inter:
            continue
        # 命中号 = 池内命中数最多只能来自开奖 20 号; 需要真实开奖才能算,
        # 此处用两池各自的命中号交集近似 — 调用方传入含命中号集合时更精确.
        out.append(
            {
                "m1": m1,
                "m2": m2,
                "inter_size": len(inter),
                "inter": sorted(inter),
            }
        )
    return out


def cohigh_pairs_scored(
    day_scores: dict[str, tuple[set[int], int, int]],
    drawn: frozenset[int],
    min_rate: float = VERY_HIGH_RATE,
) -> list[dict]:
    """同 cohigh_pairs 但附带对照开奖的交集命中数/密度 (事后审计用)."""
    pairs = cohigh_pairs(day_scores, min_rate)
    for p in pairs:
        inter = set(p["inter"])
        p["inter_hits"] = len(inter & drawn)
        p["inter_rate"] = p["inter_hits"] / len(inter) if inter else 0.0
    return pairs


def retrospective_cohigh(
    per_day: dict,
    dates: list[str],
    min_rate: float = VERY_HIGH_RATE,
) -> dict:
    """全历史事后共高对统计: 多少天存在共高对, 交集密度多高 (描述性)."""
    n_days = n_days_with_pair = 0
    rate_sum = 0.0
    n_pairs = 0
    for d in dates:
        scores = per_day.get(d)
        if not scores:
            continue
        n_days += 1
        drawn = _drawn_from_scores(scores)
        pairs = cohigh_pairs_scored(scores, drawn, min_rate)
        if pairs:
            n_days_with_pair += 1
            for p in pairs:
                rate_sum += p["inter_rate"]
                n_pairs += 1
    return {
        "n_days": n_days,
        "n_days_with_pair": n_days_with_pair,
        "n_pairs": n_pairs,
        "mean_inter_rate": round(rate_sum / n_pairs, 4) if n_pairs else 0.0,
    }


def _drawn_from_scores(scores: dict[str, tuple[set[int], int, int]]) -> frozenset[int]:
    """从任一满命中池恢复开奖号的保守近似: 池∩命中数=池大小 ⇒ 池⊆开奖.

    面板数据不携带开奖号时的兜底; 真实驱动脚本直接传开奖号."""
    covered: set[int] = set()
    for pool, hits, size in scores.values():
        if size and hits == size:
            covered |= pool
    return frozenset(covered)


# --------------------------------------------------------------------------- #
# 事前 (ex-ante) 选择器 — 只用严格早于当日的数据
# --------------------------------------------------------------------------- #
def _dedup_ranked(
    scores: dict[str, tuple[set[int], int, int]],
    pools_today: dict[str, set[int]] | None = None,
) -> list[str]:
    """按昨日命中率降序, 同池只留第一个 (E114 dedup 惯例)."""
    ranked = sorted(
        (m for m in scores if scores[m][2] > 0),
        key=lambda m: (-scores[m][1] / scores[m][2], m),
    )
    out: list[str] = []
    seen: set[frozenset[int]] = set()
    for m in ranked:
        key = frozenset(scores[m][0])
        if key in seen:
            continue
        seen.add(key)
        out.append(m)
    return out


def select_pair_yesterday_top2(
    per_day: dict, dates: list[str], target: str
) -> tuple[str, str] | None:
    """昨日 (target 前最近一个已计分日) 命中率 top-2 不同池方法."""
    prior = [d for d in dates if d < target and d in per_day]
    if not prior:
        return None
    ranked = _dedup_ranked(per_day[prior[-1]])
    if len(ranked) < 2:
        return None
    return (ranked[0], ranked[1])


def select_pair_cohist(
    per_day: dict,
    dates: list[str],
    target: str,
    min_rate: float = VERY_HIGH_RATE,
) -> tuple[str, str] | None:
    """历史 (严格早于 target) 共高次数最多的方法对."""
    counts: dict[tuple[str, str], int] = {}
    for d in dates:
        if d >= target or d not in per_day:
            continue
        for p in cohigh_pairs(per_day[d], min_rate):
            key = (p["m1"], p["m2"])
            counts[key] = counts.get(key, 0) + 1
    if not counts:
        return None
    return min(counts, key=lambda k: (-counts[k], k))


def select_pair_cycle_due(
    per_day: dict,
    dates: list[str],
    target: str,
    min_rate: float = VERY_HIGH_RATE,
) -> tuple[str, str] | None:
    """50+ 周期进度最高的 top-2 方法 (E114 雷达逻辑, 无泄漏)."""
    prior = [d for d in dates if d < target and d in per_day]
    if not prior:
        return None
    progress: list[tuple[float, str]] = []
    methods = set().union(*(per_day[d].keys() for d in prior))
    for m in methods:
        hits = [
            per_day[d][m][1] / per_day[d][m][2]
            for d in prior
            if m in per_day[d] and per_day[d][m][2] > 0
        ]
        n50 = sum(1 for r in hits if r >= min_rate)
        if n50 < 2:
            continue
        avg_gap = len(hits) / n50
        since = next(
            (i for i, r in enumerate(reversed(hits)) if r >= min_rate), len(hits)
        )
        progress.append((since / avg_gap, m))
    progress.sort(key=lambda t: (-t[0], t[1]))
    if len(progress) < 2:
        return None
    return (progress[0][1], progress[1][1])


# --------------------------------------------------------------------------- #
# 无泄漏 walk-forward 评估
# --------------------------------------------------------------------------- #
def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 1.0)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def exante_replay(
    per_day: dict,
    dates: list[str],
    draws: dict[str, frozenset[int]],
    selector: str = "yesterday_top2",
    min_rate: float = VERY_HIGH_RATE,
) -> dict:
    """对每个历史日: 用事前选择器挑方法对 → 取其当日池交集 → 对照当晚开奖.

    汇总逐号命中率 (交集号命中数 / 交集号总数) + Wilson CI; i.i.d. 下应 ≈25%."""
    if selector == "yesterday_top2":
        pick = select_pair_yesterday_top2
    elif selector == "cohist":

        def pick(pd, ds, t):
            return select_pair_cohist(pd, ds, t, min_rate)
    elif selector == "cycle_due":

        def pick(pd, ds, t):
            return select_pair_cycle_due(pd, ds, t, min_rate)
    else:
        raise ValueError(f"unknown selector: {selector}")

    n_days = n_numbers = n_hits = 0
    day50 = 0  # 交集密度 ≥50% 的天数 (事前, 对照事后套套逻辑)
    for d in dates:
        if d not in per_day or d not in draws:
            continue
        pair = pick(per_day, dates, d)
        if not pair:
            continue
        m1, m2 = pair
        today = per_day[d]
        if m1 not in today or m2 not in today:
            continue
        inter = today[m1][0] & today[m2][0]
        if not inter:
            continue
        hits = len(inter & draws[d])
        n_days += 1
        n_numbers += len(inter)
        n_hits += hits
        if hits / len(inter) >= 0.5:
            day50 += 1
    rate = n_hits / n_numbers if n_numbers else 0.0
    return {
        "selector": selector,
        "n_days": n_days,
        "n_numbers": n_numbers,
        "n_hits": n_hits,
        "rate": round(rate, 4),
        "n_day50": day50,
        "ci95": tuple(round(x, 4) for x in wilson_ci(n_hits, n_numbers)),
    }
