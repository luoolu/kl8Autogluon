"""E130 — 每日 35+ 命中方法关系研究: 交集/并集/频率筛选号码的命中率 (walk-forward, no leakage).

用户任务 (2026-07-15): 从 YESTERDAY_HITS 看, 研究每日所有 35+ 方法之间的关系 —
如两两交集号码的命中率、多个方法的交并集/票数频率筛出的号码的命中情况 —
把高命中的号码放到 TODAY_TOP_INTERSECTION 进行跟踪。

结构性事实 (先说清楚):
  一组池的「两两交集的并」= 票数 ≥2 的号; 「m 方法全交集」= 全 m 票的号;
  「并集」= 票数 ≥1 的号 — 所以整个交并集研究空间可以统一成
  **候选方法集 × 票数阈值 × 权重** 的网格, 本实验按这个网格系统扫描。

筛选器 (全部只用 d 日早晨可得信息: 历史 ≤ d-1 日 + d 日各池, 无泄漏):
  all_ge{k}        d 日全部去重 size-20 池投票, 票数 ≥ k (k=2..12)
  all_top{n}       同上, 按票数取前 n 号 (n=5/10/15/20)
  w_top{n}         E128 权重投票 (池权重 = 方法昨日命中率) 前 n 号
  top8_ge{k}       昨日 rate top-8 (size-20 去重) 今日池票数 ≥ k
  ge35_ge{k}       昨日命中率 ≥35% 方法今日池票数 ≥ k
  hi45_pairs       昨日 ≥45% 方法今日池两两交集的并 (即 ≥2 票)
  topm_all{m}      昨日 rate top-m 池的全交集 (m=2/3/4/5)
  cold_ge{k}       昨日命中率 ≤15% 方法今日池票数 ≥ k (反向对照)

指标: 逐号命中率 (pooled + per-day mean), Wilson 95% CI, 平均每天筛出号数。
诚实基线: 任何事前号集的逐号命中率期望 = 20/80 = 25% (超几何, E104-E112)。

运行:  .venv/bin/python experiments/e130_method_intersection/analyze.py
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from math import sqrt
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Tools"))

from method_trend_picker import POOL_SIZE, load_panel  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent / "results"
BASELINE = 0.25
HI45 = 0.45
GE35 = 0.35
COLD15 = 0.15


# --------------------------------------------------------------------------- #
# Helpers                                                                      #
# --------------------------------------------------------------------------- #
def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (center - half, center + half)


def dedup_pools(day: dict) -> dict[frozenset[int], list[str]]:
    """distinct size-20 pool -> methods carrying it (one vote per pool)."""
    out: dict[frozenset[int], list[str]] = {}
    for m, (p, _h, s) in sorted(day.items()):
        if s == POOL_SIZE:
            out.setdefault(frozenset(p), []).append(m)
    return out


def votes_of(pools: list[frozenset[int]]) -> Counter[int]:
    c: Counter[int] = Counter()
    for p in pools:
        for n in p:
            c[n] += 1
    return c


def top_n(counts: Counter[int] | dict[int, float], n: int) -> set[int]:
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    return {num for num, _ in ranked[:n]}


def prev_rate_pools(
    prev: dict, day_pools: dict[frozenset[int], list[str]]
) -> list[tuple[frozenset[int], float]]:
    """distinct today-pool -> best prev-day rate among its methods (None-safe)."""
    out = []
    for pool, methods in day_pools.items():
        rates = [
            prev[m][1] / prev[m][2] for m in methods if m in prev and prev[m][2] > 0
        ]
        out.append((pool, max(rates) if rates else None))
    return out


# --------------------------------------------------------------------------- #
# Filters — each returns the selected number set for day ``d``                 #
# --------------------------------------------------------------------------- #
def build_filters() -> dict:
    filters: dict[str, callable] = {}

    def _all_ge(k):
        def f(prev, day_pools, **_):
            v = votes_of(list(day_pools))
            return {n for n, c in v.items() if c >= k}

        return f

    for k in (2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12):
        filters[f"all_ge{k}"] = _all_ge(k)

    def _all_top(n):
        def f(prev, day_pools, **_):
            return top_n(votes_of(list(day_pools)), n)

        return f

    for n in (5, 10, 15, 20):
        filters[f"all_top{n}"] = _all_top(n)

    def _w_top(n):
        def f(prev, day_pools, **_):
            weights: dict[int, float] = {}
            for pool, rate in prev_rate_pools(prev, day_pools):
                w = rate if rate is not None else BASELINE
                for num in pool:
                    weights[num] = weights.get(num, 0.0) + w
            return top_n(weights, n)

        return f

    for n in (5, 10, 15, 20):
        filters[f"w_top{n}"] = _w_top(n)

    def _top8_ge(k):
        def f(prev, day_pools, **_):
            scored = [
                (p, r) for p, r in prev_rate_pools(prev, day_pools) if r is not None
            ]
            scored.sort(key=lambda t: -t[1])
            v = votes_of([p for p, _ in scored[:8]])
            return {n for n, c in v.items() if c >= k}

        return f

    for k in (2, 3, 4, 5, 6):
        filters[f"top8_ge{k}"] = _top8_ge(k)

    def _rate_band_ge(lo_rate, k, name_hint=""):
        def f(prev, day_pools, **_):
            pools = [
                p
                for p, r in prev_rate_pools(prev, day_pools)
                if r is not None and r >= lo_rate
            ]
            v = votes_of(pools)
            return {n for n, c in v.items() if c >= k}

        return f

    for k in (2, 3, 4):
        filters[f"ge35_ge{k}"] = _rate_band_ge(GE35, k)
    filters["hi45_pairs"] = _rate_band_ge(HI45, 2)

    def _cold_ge(k):
        def f(prev, day_pools, **_):
            pools = [
                p
                for p, r in prev_rate_pools(prev, day_pools)
                if r is not None and r <= COLD15
            ]
            v = votes_of(pools)
            return {n for n, c in v.items() if c >= k}

        return f

    for k in (2, 3):
        filters[f"cold_ge{k}"] = _cold_ge(k)

    def _topm_all(m):
        def f(prev, day_pools, **_):
            scored = [
                (p, r) for p, r in prev_rate_pools(prev, day_pools) if r is not None
            ]
            scored.sort(key=lambda t: -t[1])
            picked = [p for p, _ in scored[:m]]
            if len(picked) < m:
                return set()
            inter = set(picked[0])
            for p in picked[1:]:
                inter &= p
            return inter

        return f

    for m in (2, 3, 4, 5):
        filters[f"topm_all{m}"] = _topm_all(m)

    return filters


# --------------------------------------------------------------------------- #
# Walk-forward replay                                                          #
# --------------------------------------------------------------------------- #
def replay() -> dict:
    dates, per_day, draws = load_panel()
    filters = build_filters()
    acc: dict[str, dict] = {
        name: {"sel": 0, "hit": 0, "days": 0, "day_rates": []} for name in filters
    }

    for i in range(1, len(dates)):
        prev_d, d = dates[i - 1], dates[i]
        prev = per_day.get(prev_d) or {}
        day = per_day.get(d) or {}
        draw = draws.get(d)
        if not prev or not day or draw is None:
            continue
        day_pools = dedup_pools(day)
        if not day_pools:
            continue
        for name, f in filters.items():
            sel = f(prev, day_pools)
            if not sel:
                continue
            hit = len(sel & draw)
            a = acc[name]
            a["sel"] += len(sel)
            a["hit"] += hit
            a["days"] += 1
            a["day_rates"].append(hit / len(sel))

    rows = []
    for name, a in acc.items():
        if a["days"] == 0:
            continue
        pooled = a["hit"] / a["sel"]
        lo, hi = wilson_ci(a["hit"], a["sel"])
        rows.append(
            {
                "filter": name,
                "days": a["days"],
                "avg_size": round(a["sel"] / a["days"], 1),
                "pooled_rate": round(pooled, 4),
                "day_mean_rate": round(sum(a["day_rates"]) / a["days"], 4),
                "ci_lo": round(lo, 4),
                "ci_hi": round(hi, 4),
                "excl_25": bool(lo > BASELINE or hi < BASELINE),
            }
        )
    rows.sort(key=lambda r: -r["pooled_rate"])
    return {"n_dates": len(dates), "rows": rows}


def main() -> None:
    res = replay()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "e130_results.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=2)
    )
    print(f"panel days: {res['n_dates']}")
    print(
        f"{'filter':<14} {'days':>4} {'avg#':>6} {'pooled':>7} {'daymean':>8} "
        f"{'CI95':>17} {'≠25%':>5}"
    )
    for r in res["rows"]:
        ci = f"[{r['ci_lo']:.1%},{r['ci_hi']:.1%}]"
        star = "  *" if r["excl_25"] else ""
        print(
            f"{r['filter']:<14} {r['days']:>4} {r['avg_size']:>6} "
            f"{r['pooled_rate']:>7.1%} {r['day_mean_rate']:>8.1%} {ci:>17}{star}"
        )


if __name__ == "__main__":
    main()
