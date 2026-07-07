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
from pathlib import Path

from method_high_hit_trend import VERY_HIGH_HITS, method_hit_history
from method_trend_picker import (
    FORECAST_DIR,
    _category_of,
    load_panel,
    load_today_pools,
)

TOP_K = 8  # yesterday's top-K methods (post pool-dedup) feed the intersection
MIN_50 = 2  # radar bar: at least this many historical 50+ days
RADAR_MAX_GAP = 20  # radar bar: average 50+ gap ≤ this many draws (short cycle)
CORE_MIN_VOTES = 2  # a number is "intersection" when ≥2 deduped pools carry it
CORE_DISPLAY_MAX = 20  # keep the MD list scannable; full list stays in JSON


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


def build_top_intersection(
    per_day: dict,
    dates: list[str],
    today_pools: dict[str, set[int]] | None = None,
    top_k: int = TOP_K,
) -> dict:
    """Select yesterday's top-K + short-cycle multi-50+ radar methods (with a
    today pool), dedupe identical pools, and vote their intersection numbers."""
    today_pools = today_pools or {}
    yesterday, scores = _yesterday_scores(per_day, dates)
    radar = _radar_methods(per_day, dates)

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
        return {
            "method": m,
            "category": _category_of(m),
            "source": source,
            "yesterday_hits": h,
            "yesterday_size": s,
            "yesterday_rate": round(r, 4) if r is not None else None,
            "n50": info.get("n50"),
            "avg_gap_days": info.get("avg_gap_days"),
            "pool": sorted(today_pools[m]),
        }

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

    methods = block.get("methods") or []
    md.append(f"## 📋 候选方法与今日池 (去重后 {len(methods)} 个池)\n")
    if methods:
        md.append("| # | 方法 | 类别 | 来源 | 昨日命中 | 历史50+ | 今日池 |")
        md.append("|---|------|------|------|------|------|------|")
        for i, e in enumerate(methods, 1):
            n50 = (
                f"{e['n50']}次/约{e['avg_gap_days']:.0f}天一次" if e.get("n50") else "—"
            )
            pool_str = ", ".join(str(n) for n in e["pool"])
            row = (
                f"| {i} | {e['method'][:40]} | {e['category']} | {e['source']} | "
                f"{_rate_str(e)} | {n50} | `{pool_str}` |"
            )
            md.append(row)
            if e.get("equivalent_methods"):
                md.append(
                    f"|   | ↳ 同池合并: {', '.join(e['equivalent_methods'])[:70]} "
                    "|  |  |  |  |  |"
                )
        md.append("")
    else:
        md.append("(无候选方法)\n")

    md.append(
        "> 配套: **MULTI_50_TRACKER.md** (多次50+周期跟踪), **YESTERDAY_HITS.md** "
        "(昨日高命中方法交集回验), **CONFIDENCE_CORE.md** (全方法投票核)。\n"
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
    dates, per_day, _draws = load_panel(forecast_dir)
    history = [d for d in dates if d < target_date]
    today_pools = load_today_pools(target_date, forecast_dir)
    block = build_top_intersection(per_day, history, today_pools, top_k=top_k)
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
