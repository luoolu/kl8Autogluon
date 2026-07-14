#!/usr/bin/env python3
"""E129 — 规律 × 周期 × 趋势 综合每日推荐 (短周期高命中导向).

User spec (2026-07-14): YESTERDAY_HITS 看, 总是有方法高命中 — 当日推荐应**综合**
之前各方法的**规律** (历史 45+/50+ 出现频率)、**周期** (距上次高命中 vs 自身平均
间隔的到位程度)、**趋势** (近 7 期 vs 近 30 期形态) 给出综合推荐; 不追求每天高
命中, 追求**短周期高命中** — 在一个短观察窗 (~1 周) 内出现 ≥45%/50% 的命中日。

设计: 每个今日有池的方法算三个 0-1 分量并加权合成 (规律 0.40 / 周期 0.35 /
趋势 0.25, 短历史再乘置信折减), 同池合并后按综合分取 Top-K 池做加权投票, 输出
一张 20 号综合推荐池 + 短周期观察名单。短周期目标用无泄漏 walk-forward 回放
检验: 每天按"史前"综合分选 1 个方法, 看未来 ``SHORT_WINDOW`` 期内是否出现
45+/50+ 日, 与 i.i.d. 窗口基率 (1-(1-p)^w) 对照。

Honesty (E104-E112): 综合分是**描述性导航**, 不是概率优势 — 逐号下期命中概率
恒 25%, 任意 size-20 池单期 P(≥9/20)=2.10% / P(≥10/20)=0.47%, 不因规律/周期/
趋势升高; 回放对照的意义正是把"短周期高命中"的观测频率钉在 i.i.d. 基率上。

Usage:
    python Tools/composite_recommender.py [--date 2026-07-14] [--top-k 8]

Output:
    Forecasted/kl8/{date}/COMPOSITE_RECOMMENDATION.md      — human-readable
    Forecasted/kl8/{date}/composite_recommendation.json    — structured
"""

from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path

from method_high_hit_trend import (
    HIGH_HITS,
    VERY_HIGH_HITS,
    method_hit_history,
    recent_trend,
)
from method_trend_picker import (
    FORECAST_DIR,
    POOL_SIZE,
    _category_of,
    hyper_tail,
    load_panel,
    load_today_pools,
)

TOP_K_DEFAULT = 8  # deduped pools feeding the weighted composite vote
POOL_OUT_SIZE = 20  # the recommended pool size (comparable to method pools)
MIN_CADENCE_EVENTS = 2  # a cadence needs at least this many high-hit days
SHORT_CYCLE_GAP = 20  # watchlist bar: avg high-hit gap ≤ this many draws
SHORT_WINDOW = 7  # "短周期" = a high-hit day within this many coming draws
BACKTEST_MIN_DAYS = 30  # walk-forward warmup before the first decision day

# Composite weights: 规律 (how often the method historically clears 45+/50+),
# 周期 (how far into its own average high-hit gap it currently sits), 趋势
# (recent 7 vs 30 draw form). Sum to 1 so the composite stays in [0, 1].
W_REGULARITY = 0.40
W_CYCLE = 0.35
W_TREND = 0.25

REG_CAP = 0.10  # 45+ base rate that saturates the regularity component
TREND_SPAN = 0.4  # rate delta that swings the trend component 0 → 1
CONF_DAYS = 60  # history length that earns full confidence (no damping)

DISPLAY_MAX = 15  # candidate rows shown in the MD table (full list in JSON)


# --------------------------------------------------------------------------- #
# feature extraction — 规律 / 周期 / 趋势 per method                           #
# --------------------------------------------------------------------------- #
def method_features(seq: list[tuple]) -> dict:
    """Digest one method's size-20 hit history into 规律/周期/趋势 features.

    ``cadence`` describes the method's own high-hit rhythm: the 50+ cadence
    when it cleared 50% at least ``MIN_CADENCE_EVENTS`` times, else the 45+
    cadence, else ``None`` (no rhythm to speak of). DESCRIPTIVE only."""
    hits = [h for _, h in seq]
    n = len(hits)
    n45 = sum(1 for h in hits if h >= HIGH_HITS)
    n50 = sum(1 for h in hits if h >= VERY_HIGH_HITS)

    cadence = None
    tier = None
    for label, bar, count in (("50+", VERY_HIGH_HITS, n50), ("45+", HIGH_HITS, n45)):
        if count < MIN_CADENCE_EVENTS:
            continue
        since = next(i for i, h in enumerate(reversed(hits)) if h >= bar)
        cadence = {
            "count": count,
            "since": since,
            "avg_gap": round(n / count, 1),
        }
        tier = label
        break

    return {
        "n_days": n,
        "n45": n45,
        "n50": n50,
        "base_rate_45": round(n45 / n, 4) if n else 0.0,
        "base_rate_50": round(n50 / n, 4) if n else 0.0,
        "cadence": cadence,
        "cadence_tier": tier,
        "trend": recent_trend(seq),
    }


# --------------------------------------------------------------------------- #
# component scores (each in [0, 1])                                            #
# --------------------------------------------------------------------------- #
def regularity_score(feat: dict) -> float:
    """规律: historical 45+ frequency, saturating at ``REG_CAP`` (10%/draw)."""
    return round(min(1.0, feat.get("base_rate_45", 0.0) / REG_CAP), 4)


def cycle_score(feat: dict) -> float:
    """周期: progress into the method's own average high-hit gap.

    0 when the method has no cadence or just hit (cooldown); ramps to 1 as
    ``draws_since_last`` reaches the average gap — "周期到位" gets full score."""
    cad = feat.get("cadence")
    if not cad or not cad.get("avg_gap") or not cad.get("since"):
        return 0.0
    return round(min(1.0, cad["since"] / cad["avg_gap"]), 4)


def trend_score(feat: dict) -> float:
    """趋势: recent 7-draw form vs 30-draw form, centred at 0.5 (flat)."""
    delta = (feat.get("trend") or {}).get("delta", 0.0)
    return round(max(0.0, min(1.0, 0.5 + delta / TREND_SPAN)), 4)


def composite_score(feat: dict) -> tuple[float, dict]:
    """Weighted 规律×周期×趋势 composite, damped by history-length confidence.

    Returns ``(score, parts)`` with the component breakdown so the report can
    show *why* a method ranks where it does. Score ∈ [0, 1]. DESCRIPTIVE."""
    reg = regularity_score(feat)
    cyc = cycle_score(feat)
    trd = trend_score(feat)
    conf = round(min(1.0, feat.get("n_days", 0) / CONF_DAYS), 4)
    score = conf * (W_REGULARITY * reg + W_CYCLE * cyc + W_TREND * trd)
    parts = {"regularity": reg, "cycle": cyc, "trend": trd, "confidence": conf}
    return round(score, 4), parts


# --------------------------------------------------------------------------- #
# build                                                                        #
# --------------------------------------------------------------------------- #
def _recommended_pool(entries: list[dict], top_k: int) -> dict:
    """Composite-weighted vote across the top-K deduped pools → one 20-num pool."""
    top = entries[:top_k]
    weights: dict[int, float] = {}
    for e in top:
        w = max(e["composite"], 0.01)  # zero-score pools still vote a little
        for n in e["pool"]:
            weights[n] = weights.get(n, 0.0) + w
    ordered = sorted(weights.items(), key=lambda kv: (-kv[1], kv[0]))
    return {
        "pool": sorted(n for n, _ in ordered[:POOL_OUT_SIZE]),
        "n_pools": len(top),
        "methods": [e["method"] for e in top],
    }


def build_composite(
    per_day: dict,
    dates: list[str],
    today_pools: dict[str, set[int]] | None = None,
    top_k: int = TOP_K_DEFAULT,
    draws: dict | None = None,
) -> dict:
    """Score every method with a today pool on 规律×周期×趋势 and assemble the
    composite recommendation block (ranked entries, weighted-vote pool,
    short-cycle watchlist, optional walk-forward replay)."""
    today_pools = today_pools or {}
    hist = method_hit_history(per_day, dates)

    candidates: list[dict] = []
    for m in sorted(today_pools):
        feat = method_features(hist.get(m, []))
        score, parts = composite_score(feat)
        candidates.append(
            {
                "method": m,
                "category": _category_of(m),
                "composite": score,
                "parts": parts,
                "features": feat,
                "pool": sorted(today_pools[m]),
            }
        )
    candidates.sort(key=lambda e: (-e["composite"], e["method"]))

    # dedupe identical today pools — the best-scored label keeps the vote
    entries: list[dict] = []
    seen: dict[tuple[int, ...], dict] = {}
    for e in candidates:
        key = tuple(e["pool"])
        if key in seen:
            seen[key]["equivalent_methods"].append(e["method"])
            continue
        row = {**e, "equivalent_methods": []}
        seen[key] = row
        entries.append(row)

    watchlist = [
        e
        for e in entries
        if (e["features"].get("cadence") or {}).get("avg_gap") is not None
        and e["features"]["cadence"]["avg_gap"] <= SHORT_CYCLE_GAP
    ]

    backtest = (
        backtest_short_cycle(per_day, dates, draws) if draws is not None else None
    )

    return {
        "top_k": top_k,
        "short_window": SHORT_WINDOW,
        "n_methods_today": len(candidates),
        "n_pools": len(entries),
        "entries": entries,
        "recommended": _recommended_pool(entries, top_k),
        "watchlist": watchlist,
        "backtest": backtest,
    }


# --------------------------------------------------------------------------- #
# walk-forward short-cycle replay (no leakage)                                 #
# --------------------------------------------------------------------------- #
def backtest_short_cycle(
    per_day: dict,
    dates: list[str],
    draws: dict,
    window: int = SHORT_WINDOW,
    min_days: int = BACKTEST_MIN_DAYS,
) -> dict | None:
    """Replay the composite top-1 pick against the 短周期高命中 objective.

    For every decision day (after a ``min_days`` warmup) rank methods by the
    composite computed on history STRICTLY BEFORE that day, pick the top-1, and
    check whether it clears 45%/50% at least once within the next ``window``
    draws (inclusive of the decision day). Reports the observed window rates
    next to the i.i.d. expectation ``1-(1-p)^window`` and the mean decision-day
    hit-rate (honesty check, expected ≈25%)."""
    scored = [d for d in dates if d in per_day and d in draws]
    if len(scored) < min_days + window:
        return None

    # per-method aligned hit arrays (index = position in ``scored``)
    idx_hits: dict[str, list[tuple[int, int]]] = {}
    for i, d in enumerate(scored):
        for m, (_pool, h, s) in per_day[d].items():
            if s == POOL_SIZE:
                idx_hits.setdefault(m, []).append((i, h))

    n_days = 0
    win45 = win50 = 0
    rate_sum = 0.0
    for i in range(min_days, len(scored) - window + 1):
        best_m, best_score = None, -1.0
        for m, pairs in idx_hits.items():
            day_hit = next((h for j, h in pairs if j == i), None)
            if day_hit is None:
                continue  # no scorable pool on the decision day
            seq = [(scored[j], h) for j, h in pairs if j < i]
            score, _ = composite_score(method_features(seq))
            if score > best_score or (score == best_score and m < (best_m or "")):
                best_m, best_score = m, score
        if best_m is None:
            continue
        future = [h for j, h in idx_hits[best_m] if i <= j < i + window]
        if not future:
            continue
        n_days += 1
        win45 += any(h >= HIGH_HITS for h in future)
        win50 += any(h >= VERY_HIGH_HITS for h in future)
        rate_sum += future[0] / POOL_SIZE

    if not n_days:
        return None
    p45, p50 = hyper_tail(HIGH_HITS, POOL_SIZE), hyper_tail(VERY_HIGH_HITS, POOL_SIZE)
    return {
        "n_days": n_days,
        "window": window,
        "win45_rate": round(win45 / n_days, 4),
        "win50_rate": round(win50 / n_days, 4),
        "iid_win45": round(1 - (1 - p45) ** window, 4),
        "iid_win50": round(1 - (1 - p50) ** window, 4),
        "mean_hit_rate": round(rate_sum / n_days, 4),
    }


# --------------------------------------------------------------------------- #
# render                                                                       #
# --------------------------------------------------------------------------- #
def _cadence_cell(feat: dict) -> str:
    cad = feat.get("cadence")
    if not cad:
        return "—"
    return (
        f"{feat['cadence_tier']} {cad['count']}次/约{cad['avg_gap']:.0f}期一次, "
        f"距上次 {cad['since']}期"
    )


def _trend_cell(feat: dict) -> str:
    tr = feat.get("trend") or {}
    return f"{tr.get('arrow', '→')} {tr.get('rate_short', 0.0):.0%}"


def render_md(block: dict) -> str:
    """Render the standalone COMPOSITE_RECOMMENDATION.md report."""
    md: list[str] = [
        "# 综合每日推荐 — 规律 × 周期 × 趋势 (E129)\n",
        "> YESTERDAY_HITS 每天总有方法高命中, 但冠军天天换 (次日回落≈25%)。本报表"
        "不追单日冠军, 而是**综合**每个方法的**规律** (历史 45+/50+ 频率)、**周期**"
        " (距上次高命中 vs 自身平均间隔) 与**趋势** (近7期 vs 近30期形态), 合成 0-1"
        " 综合分, 取 Top 池加权投票出一张综合推荐池 — 目标是**短周期高命中**: 在"
        f"未来 ~{block.get('short_window', SHORT_WINDOW)} 期的短观察窗内等到一次"
        " ≥45%/50% 的命中日, 而非苛求每天命中。\n",
        "> ⚠️ **诚实声明**: KL8 每号≈i.i.d. Bernoulli(0.25) — **逐号下期命中概率恒"
        " 25%**, 任意 size-20 池单期 P(≥9/20)=2.10% / P(≥10/20)=0.47%, 不因规律/"
        "周期/趋势升高 (E104-E112)。综合分是**描述性导航** (把观察集中在节奏最"
        "规律、周期到位、近况走强的方法上), 不是概率加成; 短周期命中频率由下方"
        "无泄漏回放钉在 i.i.d. 窗口基率上。\n",
    ]

    rec = block.get("recommended") or {}
    md.append("## 🎯 今日综合推荐池 (Top 池加权投票)\n")
    if rec.get("pool"):
        pool_str = ", ".join(str(n) for n in rec["pool"])
        md.append(f"**{len(rec['pool'])} 号**: `{pool_str}`\n")
        md.append(
            f"- 由综合分 Top-{rec['n_pools']} 去重池加权投票 (票权 = 综合分), "
            "取票数最高的号组成。"
        )
        md.append(f"- 贡献池: {', '.join(m[:40] for m in rec['methods'][:8])}\n")
    else:
        md.append("(今日无可用号码池)\n")

    entries = block.get("entries") or []
    md.append(
        f"## 📊 候选方法综合评分 (今日 {block.get('n_methods_today', 0)} 方法 / "
        f"去重后 {block.get('n_pools', 0)} 池, 显示前 {DISPLAY_MAX})\n"
    )
    if entries:
        md.append(
            "| # | 方法 | 类别 | 综合分 | 规律 | 周期 | 趋势 | 置信 | "
            "高命中节奏 | 近况 | 今日池 |"
        )
        md.append(
            "|---|------|------|------:|-----:|-----:|-----:|-----:|"
            "------------|------|--------|"
        )
        for i, e in enumerate(entries[:DISPLAY_MAX], 1):
            p = e["parts"]
            feat = e["features"]
            pool_str = ", ".join(str(n) for n in e["pool"])
            md.append(
                f"| {i} | {e['method'][:40]} | {e['category']} | "
                f"**{e['composite']:.2f}** | {p['regularity']:.2f} | "
                f"{p['cycle']:.2f} | {p['trend']:.2f} | {p['confidence']:.2f} | "
                f"{_cadence_cell(feat)} | {_trend_cell(feat)} | `{pool_str}` |"
            )
            if e.get("equivalent_methods"):
                md.append(
                    f"|   | ↳ 同池合并: {', '.join(e['equivalent_methods'])[:70]} "
                    "|  |  |  |  |  |  |  |  |  |"
                )
        md.append("")
    else:
        md.append("(无候选方法)\n")

    watch = block.get("watchlist") or []
    md.append(f"## 📡 短周期高命中观察名单 (平均高命中间隔 ≤{SHORT_CYCLE_GAP} 期)\n")
    if watch:
        md.append(
            "> 这些方法的历史高命中节奏最短 — 在一个短观察窗内再次出现 45+/50+ 的"
            "**观测频率**最高 (描述性节奏, 单期前瞻概率不变)。\n"
        )
        md.append("| 方法 | 类别 | 综合分 | 高命中节奏 | 近况 | 今日池 |")
        md.append("|------|------|------:|------------|------|--------|")
        for e in watch[:DISPLAY_MAX]:
            pool_str = ", ".join(str(n) for n in e["pool"])
            md.append(
                f"| {e['method'][:40]} | {e['category']} | {e['composite']:.2f} | "
                f"{_cadence_cell(e['features'])} | {_trend_cell(e['features'])} | "
                f"`{pool_str}` |"
            )
        md.append("")
    else:
        md.append("(暂无平均间隔达标的短周期方法)\n")

    bt = block.get("backtest")
    md.append("## 🔁 无泄漏回放 — 短周期高命中检验\n")
    if bt:
        md.append(
            f"每天按史前综合分选 1 个方法, 看未来 {bt['window']} 期内是否出现高命中日 "
            f"({bt['n_days']} 个决策日):\n"
        )
        md.append("| 指标 | 观测 | i.i.d. 基率 |")
        md.append("|------|-----:|-----:|")
        md.append(
            f"| 窗口内 ≥45% 出现率 | **{bt['win45_rate']:.1%}** | "
            f"{bt['iid_win45']:.1%} |"
        )
        md.append(
            f"| 窗口内 ≥50% 出现率 | **{bt['win50_rate']:.1%}** | "
            f"{bt['iid_win50']:.1%} |"
        )
        md.append(f"| 决策日池命中率 (诚实检查) | {bt['mean_hit_rate']:.1%} | 25.0% |")
        md.append(
            "\n观测 ≈ 基率 → 综合分只是把观察集中到节奏规律的方法上, 并未产生"
            "前瞻优势; 观测 > 基率也应先怀疑多重比较而非规律 (E104-E112)。\n"
        )
    else:
        md.append("(历史天数不足, 暂无回放)\n")

    md.append(
        "> 配套: **TODAY_TOP_INTERSECTION.md** (昨日冠军×交集), "
        "**MULTI_50_TRACKER.md** (多次50+周期跟踪), **YESTERDAY_HITS.md** "
        "(昨日命中回顾)。\n"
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
    (out_dir / "composite_recommendation.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    md_path = out_dir / "COMPOSITE_RECOMMENDATION.md"
    md_path.write_text(render_md(block), encoding="utf-8")
    return str(md_path)


def generate(
    target_date: str, forecast_dir: Path = FORECAST_DIR, top_k: int = TOP_K_DEFAULT
) -> dict:
    """Build from the full panel (history strictly before ``target_date``)."""
    dates, per_day, draws = load_panel(forecast_dir)
    history = [d for d in dates if d < target_date]
    today_pools = load_today_pools(target_date, forecast_dir)
    block = build_composite(per_day, history, today_pools, top_k=top_k, draws=draws)
    write_outputs(block, target_date, forecast_dir)
    return block


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", default=str(date.today()))
    parser.add_argument("--top-k", type=int, default=TOP_K_DEFAULT)
    args = parser.parse_args()
    block = generate(args.date, top_k=args.top_k)
    rec = block.get("recommended") or {}
    print(
        f"[{args.date}] pools={block['n_pools']} "
        f"recommended={len(rec.get('pool') or [])}号 "
        f"-> {FORECAST_DIR / args.date / 'COMPOSITE_RECOMMENDATION.md'}"
    )
    bt = block.get("backtest")
    if bt:
        print(
            f"  replay: win45 {bt['win45_rate']:.1%} vs iid {bt['iid_win45']:.1%}, "
            f"win50 {bt['win50_rate']:.1%} vs iid {bt['iid_win50']:.1%}, "
            f"day-rate {bt['mean_hit_rate']:.1%}"
        )


if __name__ == "__main__":
    main()
