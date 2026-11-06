#!/usr/bin/env python3
"""E133 — 每日最高置信选1..10 (kl8, 描述性诚实看板).

用户 (2026-07-17): 研究所有方法每天的命中关系、趋势, 结合冷热号/遗漏等, 给出
每天最高置信度的选1、2、3、...、10, 同时给出全中频率和最近命中情况和个数。

构建 (全部复用已验证组件, 无新概率主张):
  1. **命中关系×趋势**: E128 率加权池投票 — 今日全部去重 size-20 池, 每池以其
     方法**昨日命中率**为权重投票 (无记录回退 0.25), 逐号权重和 = 主排序分
     (181 天回放为最佳"最佳命中号"策略, 覆盖效应)。
  2. **冷热/遗漏融合**: E116 近30期冷热标签 + 距上次出现 (遗漏), 以温和加分
     (热 +0.15 / 遗漏≥30期 +0.10) 只做同分附近的次级排序, 不制造概率边。
  3. **选1..10 嵌套**: 排序前 k 号即"最高置信选k" — 各档一致、可复现。
  4. **全中频率**: 对全部历史预测日做无泄漏 walk-forward 回放, 输出各档
     实测全中次数/频率 vs 理论 C(20,k)/C(80,k), 平均命中 vs 0.25k, 以及
     最近 10 期逐日命中个数与最近一次全中日期。

诚实数学 (E104-E132, 20+ 次独立确认 i.i.d. Bernoulli(0.25)):
- 逐号事前命中率恒 25%, 与投票权重/冷热/遗漏无关; 选k单注全中概率固定为
  C(20,k)/C(80,k), 任何选号方法都不能提高它 (回放实测应落在理论附近);
- 本看板是**排序/缩票参考**: 高权重号更可能落在高命中池的覆盖里 (覆盖效应,
  E126/E128), 不是开奖概率优势; KL8 返奖率 ~57.5%, 任何暗示 EV>57.5% 的解读都错。

输出: Forecasted/kl8/<date>/CONFIDENCE_PICKS.md + confidence_picks.json
"""

from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path

from confidence_core import (
    _temp_label,
    hot_cold_counts,
    load_draws,
    overdue_gaps,
)
from daily_top_intersection import weighted_pool_scores
from method_trend_picker import (
    FORECAST_DIR,
    POOL_SIZE,
    load_panel,
    load_today_pools,
)
from pick_k_planner import p_single_all_k

# --------------------------------------------------------------------------- #
# tunables                                                                    #
# --------------------------------------------------------------------------- #
K_MAX = 10  # 选1..选K_MAX
RECENT_N = 10  # 最近 N 期逐日命中记录
HOT_BONUS = 0.15  # 热号温和加分 (仅次级排序, 不改变 25% 事前概率)
OVERDUE_BONUS = 0.10  # 遗漏号温和加分 (同上)
OVERDUE_GAP = 30  # 遗漏 ≥ 该期数才加分


# --------------------------------------------------------------------------- #
# ranking — E128 rate-weighted votes + gentle hot/overdue fusion              #
# --------------------------------------------------------------------------- #
def ranked_candidates(
    prev_rates: dict[str, float],
    pools: dict[str, set[int] | frozenset[int]],
    hotcold,
    gaps: dict[int, int | None],
) -> list[dict]:
    """今日全部去重池的率加权投票 + 冷热/遗漏温和加分后的置信排序.

    主分 = E128 weighted_pool_scores 的逐号权重和 (方法昨日命中率加权,
    覆盖效应); 加分 = 热 +HOT_BONUS / 遗漏≥OVERDUE_GAP +OVERDUE_BONUS —
    刻意远小于典型权重差, 只影响近似同分号的先后; 平分再按号码升序。
    返回 ``[{"number","weight","score","temp","recent_count","gap"}, ...]``。"""
    rows: list[dict] = []
    for s in weighted_pool_scores(prev_rates, pools):
        n = s["number"]
        temp = _temp_label(hotcold.get(n, 0), hotcold)
        gap = gaps.get(n)
        bonus = 0.0
        if temp == "热":
            bonus += HOT_BONUS
        if gap is not None and gap >= OVERDUE_GAP:
            bonus += OVERDUE_BONUS
        rows.append(
            {
                "number": n,
                "weight": s["weight"],
                "score": round(s["weight"] + bonus, 3),
                "temp": temp,
                "recent_count": hotcold.get(n, 0),
                "gap": gap,
            }
        )
    rows.sort(key=lambda r: (-r["score"], r["number"]))
    return rows


def picks_from_ranking(rows: list[dict], k_max: int = K_MAX) -> dict[int, list[int]]:
    """选k = 排序前 k 号 (嵌套前缀, 各档一致可复现)."""
    top = [r["number"] for r in rows[:k_max]]
    return {k: top[:k] for k in range(1, min(k_max, len(top)) + 1)}


# --------------------------------------------------------------------------- #
# walk-forward backtest — 全中频率 & 最近命中 (no leakage)                     #
# --------------------------------------------------------------------------- #
def _day_ranking(
    per_day: dict,
    draws: dict[str, frozenset[int]],
    prev_d: str,
    d: str,
) -> list[dict]:
    """日 ``d`` 的事前排序: 仅用 ``prev_d`` 命中率 + ``d`` 早晨的池 +
    严格早于 ``d`` 的开奖史 (冷热/遗漏), 无泄漏."""
    prev = per_day.get(prev_d) or {}
    prev_rates = {
        m: h / s for m, (_p, h, s) in prev.items() if s == POOL_SIZE and s > 0
    }
    pools = {m: p for m, (p, _h, s) in (per_day.get(d) or {}).items() if s == POOL_SIZE}
    if not pools:
        return []
    return ranked_candidates(
        prev_rates, pools, hot_cold_counts(draws, d), overdue_gaps(draws, d)
    )


def backtest(
    per_day: dict,
    dates: list[str],
    draws: dict[str, frozenset[int]],
    k_max: int = K_MAX,
    recent_n: int = RECENT_N,
) -> dict:
    """逐日 walk-forward 回放选1..k_max 的命中记录.

    返回 ``{"days": [...], "per_k": {k: {...}}}``:
    - days: 每个可评分日的 ``{"date", "hits": [选1命中,...,选k_max命中]}``;
    - per_k: 各档 n_days / full_hits(全中次数) / full_freq / theory_p /
      expected_full / mean_hits / last_full_date / recent(最近 recent_n 期
      ``[date, hits, full?]``)。"""
    day_rows: list[dict] = []
    for prev_d, d in zip(dates, dates[1:]):
        if d not in draws:
            continue
        ranked = _day_ranking(per_day, draws, prev_d, d)
        if len(ranked) < k_max:
            continue
        top = [r["number"] for r in ranked[:k_max]]
        actual = draws[d]
        hits = []
        acc = 0
        for k in range(1, k_max + 1):
            acc += 1 if top[k - 1] in actual else 0
            hits.append(acc)
        day_rows.append({"date": d, "hits": hits})

    per_k: dict[int, dict] = {}
    for k in range(1, k_max + 1):
        seq = [(row["date"], row["hits"][k - 1]) for row in day_rows]
        n = len(seq)
        full = [(d, h) for d, h in seq if h == k]
        mean_hits = round(sum(h for _, h in seq) / n, 3) if n else 0.0
        p = p_single_all_k(k)
        per_k[k] = {
            "n_days": n,
            "full_hits": len(full),
            "full_freq": round(len(full) / n, 4) if n else 0.0,
            "theory_p": p,
            "expected_full": round(n * p, 2),
            "mean_hits": mean_hits,
            "expected_hits": round(0.25 * k, 2),
            "last_full_date": full[-1][0] if full else None,
            "recent": [
                {"date": d, "hits": h, "full": h == k} for d, h in seq[-recent_n:]
            ],
        }
    return {"days": day_rows, "per_k": per_k}


# --------------------------------------------------------------------------- #
# build + render                                                              #
# --------------------------------------------------------------------------- #
def build(target_date: str, forecast_dir: Path = FORECAST_DIR) -> dict | None:
    dates, per_day, _panel_draws = load_panel(forecast_dir)
    draws = load_draws()
    pools = load_today_pools(target_date, forecast_dir)
    if not pools:
        print(f"[confidence_picks] no size-20 pools for {target_date}; skip")
        return None
    prior = [d for d in dates if d < target_date]
    if not prior:
        print(f"[confidence_picks] no scorable history before {target_date}; skip")
        return None
    prev_d = prior[-1]
    prev_rates = {
        m: h / s
        for m, (_p, h, s) in per_day.get(prev_d, {}).items()
        if s == POOL_SIZE and s > 0
    }
    ranked = ranked_candidates(
        prev_rates,
        pools,
        hot_cold_counts(draws, target_date),
        overdue_gaps(draws, target_date),
    )
    if len(ranked) < K_MAX:
        print(f"[confidence_picks] fewer than {K_MAX} candidates; skip")
        return None
    # E152: never score the target draw, even on a re-run after it is known.
    bt = backtest(per_day, prior, draws)
    return {
        "date": target_date,
        "prev_date": prev_d,
        "n_pools": len(pools),
        "ranked_top": ranked[:K_MAX],
        "picks": {str(k): v for k, v in picks_from_ranking(ranked).items()},
        "backtest_per_k": {str(k): v for k, v in bt["per_k"].items()},
    }


def _fmt_nums(nums: list[int]) -> str:
    return "  ".join(f"{n:02d}" for n in nums)


def render_md(block: dict) -> str:
    d = block["date"]
    per_k = block["backtest_per_k"]
    lines = [
        f"# 每日最高置信选1-10 (E133) — {d}",
        "",
        f"> 依据**全方法命中关系与趋势** (今日 {block['n_pools']} 个 size-20 池, "
        f"按 {block['prev_date']} 各方法命中率加权投票, E128 最佳回放策略), 融合"
        "**冷热号/遗漏** (热 +0.15 / 遗漏≥30期 +0.10, 仅次级排序), 给出选1..选10 "
        "的最高置信号 (嵌套前缀, 各档一致)。",
        ">",
        "> ⚠️ **诚实声明**: 逐号事前命中率恒 25% (i.i.d., E104-E132 20+ 次确认); "
        "选k单注全中概率固定 = C(20,k)/C(80,k), 任何选号方法都无法提高 — 下表回放"
        "实测全中频率应≈理论值, 高出部分是运气不是边。加权/冷热/遗漏只是**排序与"
        "缩票参考** (覆盖效应); KL8 返奖率 ~57.5%, 任何暗示 EV>57.5% 的解读都是错的。",
        "",
        "## 🎯 今日置信排序 Top-10 (选k = 前 k 号)",
        "",
        "| 排名 | 号码 | 加权票分 | 综合分 | 冷热 | 近30期 | 遗漏 |",
        "|---:|---:|---:|---:|:--:|---:|---:|",
    ]
    for i, r in enumerate(block["ranked_top"], 1):
        gap = r["gap"]
        lines.append(
            f"| {i} | **{r['number']:02d}** | {r['weight']:.3f} | {r['score']:.3f} "
            f"| {r['temp']} | {r['recent_count']} | "
            f"{f'{gap}期' if gap is not None else '从未'} |"
        )
    lines += [
        "",
        "## 📊 选1..选10 — 号码、全中频率与最近命中",
        "",
        "| 档 | 号码 | 历史全中 | 实测全中频率 | 理论 P(全中) | 理论期望次数 | "
        "平均命中/理论 | 最近一次全中 |",
        "|---:|---|---:|---:|---:|---:|---:|---|",
    ]
    for k in range(1, K_MAX + 1):
        pick = block["picks"][str(k)]
        st = per_k[str(k)]
        lines.append(
            f"| 选{k} | `{_fmt_nums(pick)}` | {st['full_hits']}/{st['n_days']} | "
            f"{st['full_freq']:.2%} | {st['theory_p']:.2e} | {st['expected_full']} | "
            f"{st['mean_hits']}/{st['expected_hits']} | {st['last_full_date'] or '—'} |"
        )
    recent_dates = [r["date"] for r in per_k[str(K_MAX)]["recent"]]
    lines += [
        "",
        f"## 🕑 最近 {len(recent_dates)} 期逐日命中个数 (回放, 无泄漏)",
        "",
        "| 日期 | " + " | ".join(f"选{k}" for k in range(1, K_MAX + 1)) + " |",
        "|---|" + "---:|" * K_MAX,
    ]
    for i, rd in enumerate(recent_dates):
        cells = []
        for k in range(1, K_MAX + 1):
            r = per_k[str(k)]["recent"][i]
            cells.append(f"**{r['hits']}✅**" if r["full"] else str(r["hits"]))
        lines.append(f"| {rd} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "- 全中 = 该档 k 个号全部开出 (✅ 加粗); 逐日个数即该档当日命中数。",
        "- 实测全中频率与理论 P 的偏差在小样本噪声内即为正常; 持续显著高于理论"
        "才值得怀疑 (至今 20+ 次审计从未发生)。",
        f"*generated by confidence_picks.py (E133) — {date.today().isoformat()}*",
    ]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- #
# IO                                                                          #
# --------------------------------------------------------------------------- #
def generate(target_date: str, forecast_dir: Path = FORECAST_DIR) -> Path | None:
    block = build(target_date, forecast_dir)
    if block is None:
        return None
    out_dir = forecast_dir / target_date
    out_dir.mkdir(parents=True, exist_ok=True)
    md = out_dir / "CONFIDENCE_PICKS.md"
    md.write_text(render_md(block), encoding="utf-8")
    json.dump(
        block,
        open(out_dir / "confidence_picks.json", "w"),
        ensure_ascii=False,
        indent=1,
    )
    print(f"[confidence_picks] picks 1..{K_MAX} -> {md}")
    return md


def main() -> None:
    ap = argparse.ArgumentParser(description="E133 每日最高置信选1..10")
    ap.add_argument("--date", default=date.today().isoformat())
    args = ap.parse_args()
    generate(args.date)


if __name__ == "__main__":
    main()
