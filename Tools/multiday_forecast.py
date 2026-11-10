#!/usr/bin/env python3
"""E131 — 多日前瞻高密度/交集号预测 (kl8).

用户 (2026-07-16, 任务 1): 综合所有 YESTERDAY_HITS 全方法命中情况与趋势, 结合
Data/kl8_data.csv 的冷号/热号/遗漏规律, 给出『今日 + 未来 N 期』的滚动交集号 /
高密度号预测 (现有 daily_top_intersection 只出今日一期)。

本模块在**已有单日交集号体系**之上补三块:
  1. **全方法趋势总表**: 复用 method_high_hit_trend 汇总每方法历史 45+/50+ 频率与
     近 7/30 期趋势箭头 (📈/📉/→); 历史 45%+ 频次最高的方法 (事后统计, 非预判)
     只用作交集候选源。
  2. **冷热/遗漏融合**: 复用 hot_cold_overdue.compute_features 把 hot/mid/cold 与
     current_gap (遗漏) 显式标注并温和加权进高密度号排序。
  3. **多日前瞻**: 以『历史 45%+ 频次最高的方法 ∪ 今日 Top-K 池』为源, 同池去重后
     逐号投票得 ≥2 票交集号, 叠加冷热/遗漏综合分排序; 未来 N 期没有新开奖可用,
     沿用同一组候选 (报表只打印一次)。

诚实数学 (E104-E130, 20+ 次独立确认 i.i.d. Bernoulli(0.25)):
- 逐号事前下期命中概率恒 25%, 与趋势/冷热/遗漏无关 (桶级 gap 无独立预测力);
- 交集是独立构建的池之间的**覆盖重叠**, 不是概率边 (E130 max-of-34 审计 p=0.067,
  未过 5% 显著线);
- 未来期 (offset ≥ 1) 没有真实开奖, N>1 的滚动候选是**覆盖性布置**而非概率增益;
  无泄漏回测只对今日 (offset=0) 做, N>1 明确标注为外推。
- KL8 返奖率 ~57.5%, 任何暗示 EV>57.5% 的方案都是错的。

输出: Forecasted/kl8/<date>/MULTIDAY_FORECAST.md + multiday_forecast.json
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import date
from pathlib import Path

from hot_cold_overdue import compute_features
from method_high_hit_trend import (
    VERY_HIGH_HITS,
    high_hit_frequency,
    method_hit_history,
    next_period_high_prob,
    recent_trend,
)
from method_trend_picker import (
    FORECAST_DIR,
    _category_of,
    load_panel,
    load_today_pools,
)
from pick_k_planner import load_draws

# --------------------------------------------------------------------------- #
# tunables                                                                    #
# --------------------------------------------------------------------------- #
DEFAULT_HORIZON = 5  # 今日 + 未来 4 期 (offset 0..4)
TOP_METHODS = 12  # 趋势总表展示前 N 个方法
TREND_TOP_K = 8  # 交集候选源: 历史 45+ 频率最高的 K 个方法 (事后统计, 非预判)
# 频率排名的最少历史期数: 1/3 = 33% 这种三期样本会直接排到榜首, 纯属噪声。
MIN_HISTORY_DAYS = 60
CORE_MIN_VOTES = 2  # 一个号被 ≥2 个去重池选中 → 交集号
HIGH_DENSITY_TOP = 20  # 高密度号展示前 N 个
POOL_SIZE = 20

# 冷热/遗漏温和加权: 主分永远是投票数, 冷热/遗漏只做次级 tie-break (诚实: 无独立
# 预测力, 仅作展示/排序偏好, 不改变逐号 25% 事前概率)。
HOT_WINDOW = 30
HOT_BONUS = 0.15  # 热号 (近窗高频) 轻微加分
OVERDUE_BONUS = 0.10  # 遗漏号 (current_gap 大) 轻微加分


# --------------------------------------------------------------------------- #
# context loading                                                             #
# --------------------------------------------------------------------------- #
def load_context(target_date: str, forecast_dir: Path = FORECAST_DIR) -> dict:
    """Load panel (history), today's pools, and the ordered draw sets.

    Returns ``{dates, per_day, draws, today_pools, draw_seq}`` where
    ``draw_seq`` is the chronological list of drawn-number sets used by the
    cold/hot/overdue feature computation. No leakage: an undrawn ``target_date``
    contributes only its (morning-produced) today pools, never to ``draw_seq``.
    """
    dates, per_day, draws = load_panel(forecast_dir)
    today_pools = load_today_pools(target_date, forecast_dir)
    all_draws = load_draws()
    # chronological draw sets strictly before target_date (no leakage)
    draw_seq = [set(all_draws[d]) for d in sorted(all_draws) if d < target_date]
    return {
        "dates": dates,
        "per_day": per_day,
        "draws": draws,
        "today_pools": today_pools,
        "draw_seq": draw_seq,
    }


# --------------------------------------------------------------------------- #
# FR2 — full-method trend table + next-period high-hit prediction set         #
# --------------------------------------------------------------------------- #
def build_method_trend_table(
    per_day: dict,
    dates: list[str],
    today_methods: set[str] | None = None,
    top_k: int = TREND_TOP_K,
    min_days: int = 0,
) -> dict:
    """Full-method 45+/50+ historical frequency + recent trend arrows.

    For every method with a size-20 history, compute overall 45+ frequency,
    50+ count and the recent-form arrow (📈/📉/→). Rank by 45+ base-rate to
    list the historical 45+ frequency leaders — the candidate source methods
    whose today pools feed the intersection (key ``predicted_methods`` kept for
    compatibility). An EX-POST statistic, not a prediction: the top row is the
    maximum over a few hundred methods and every size-20 pool clears 45% with
    the same 2.10% probability next draw (per-number stays 25%). Methods with
    fewer than ``min_days`` scored draws are left out of the ranking: a new
    name with one 45+ day in three would otherwise top it at 33%."""
    hist = method_hit_history(per_day, dates)
    rows: list[dict] = []
    for method, seq in hist.items():
        if today_methods is not None and method not in today_methods:
            continue
        if not seq or len(seq) < min_days:
            continue
        freq = high_hit_frequency(seq)
        n50 = sum(1 for _, h in seq if h >= VERY_HIGH_HITS)
        tr = recent_trend(seq)
        rows.append(
            {
                "method": method,
                "category": _category_of(method),
                "n_days": freq["n_days"],
                "n45": freq["n45"],
                "n50": n50,
                "freq_45": freq["base_rate"],
                "freq_50": round(n50 / freq["n_days"], 4) if freq["n_days"] else 0.0,
                "avg_gap_days": freq["avg_gap_days"],
                "draws_since_last": freq["draws_since_last"],
                "trend": tr["arrow"],
                "trend_delta": tr["delta"],
            }
        )
    # rank by historical 45+ base rate, then 50+ count, then shorter gap
    rows.sort(
        key=lambda r: (
            -r["freq_45"],
            -r["n50"],
            r["avg_gap_days"] if r["avg_gap_days"] is not None else 1e9,
            r["method"],
        )
    )
    # historical 45+ frequency leaders that ALSO have a today pool (not a prediction)
    predicted: list[str] = []
    if today_methods is not None:
        predicted = [r["method"] for r in rows if r["method"] in today_methods][:top_k]
    else:
        predicted = [r["method"] for r in rows][:top_k]
    return {"rows": rows, "predicted_methods": predicted}


# --------------------------------------------------------------------------- #
# FR3 — cold/hot/overdue fusion                                               #
# --------------------------------------------------------------------------- #
def fuse_cold_hot_overdue(
    draw_seq: list[set[int]], hot_window: int = HOT_WINDOW
) -> dict:
    """Per-number hot/mid/cold temperature + overdue (current_gap) labels.

    Reuses ``hot_cold_overdue.compute_features``. Temperature buckets split the
    ``hot_{window}`` count into hot (top tercile) / mid / cold (bottom tercile).
    Overdue = current draws-since-last. Returns ``{number: {temp, hot, gap}}``.
    Cold/hot is a *label*, not an edge — bucket gap has no forward signal."""
    n = len(draw_seq)
    if n == 0:
        return {num: {"temp": "mid", "hot": 0, "gap": 0} for num in range(1, 81)}
    feats = compute_features(draw_seq, window_sizes=(5, 10, hot_window, 60))
    hot_counts = {num: feats[num].get(f"hot_{hot_window}", 0) for num in range(1, 81)}
    ordered = sorted(hot_counts.values())
    lo = ordered[len(ordered) // 3]
    hi = ordered[2 * len(ordered) // 3]
    out: dict[int, dict] = {}
    for num in range(1, 81):
        hc = hot_counts[num]
        temp = "hot" if hc >= hi and hc > lo else "cold" if hc <= lo else "mid"
        out[num] = {
            "temp": temp,
            "hot": int(hc),
            "gap": int(feats[num].get("current_gap", 0)),
        }
    return out


# --------------------------------------------------------------------------- #
# FR1 — multi-period rolling intersection / high-density forecast             #
# --------------------------------------------------------------------------- #
def _vote_pools(pools: list[set[int]]) -> tuple[Counter, int]:
    """Dedupe identical pools (one vote each), vote per number. Returns (counts,
    n_deduped_pools) — same construction as daily_top_intersection so offset=0
    matches the existing single-day intersection."""
    seen: set[tuple[int, ...]] = set()
    deduped: list[set[int]] = []
    for p in pools:
        key = tuple(sorted(p))
        if key in seen:
            continue
        seen.add(key)
        deduped.append(p)
    counts: Counter = Counter()
    for p in deduped:
        for n in p:
            counts[n] += 1
    return counts, len(deduped)


def _score(votes: int, feat: dict) -> float:
    """High-density score = votes (primary) + gentle hot/overdue bonus.

    The bonus is deliberately < 1 so it can only break ties between equal-vote
    numbers; it NEVER manufactures a probability edge (per-number stays 25%)."""
    bonus = 0.0
    if feat["temp"] == "hot":
        bonus += HOT_BONUS
    if feat["gap"] >= HOT_WINDOW:
        bonus += OVERDUE_BONUS
    return votes + bonus


def forecast_horizon(
    today_pools: dict[str, set[int]],
    predicted_methods: list[str],
    features: dict[int, dict],
    n: int = DEFAULT_HORIZON,
) -> list[dict]:
    """Roll a coverage-oriented candidate forward for ``n`` periods.

    Source pools = predicted high-hit methods' today pools ∪ all today pools
    (so the intersection is anchored on the methods trending high). Offset 0 is
    the honest, backtestable today intersection; offsets ≥1 reuse the same
    candidate as a *coverage* placement (explicitly NOT a probability gain —
    there is no future draw to condition on)."""
    # candidate source = predicted-method pools first, fall back to all pools
    src_pools = [today_pools[m] for m in predicted_methods if m in today_pools]
    if not src_pools:
        src_pools = list(today_pools.values())
    counts, n_pools = _vote_pools(src_pools)

    intersection = sorted(
        (n_ for n_, c in counts.items() if c >= CORE_MIN_VOTES),
        key=lambda x: (-counts[x], x),
    )
    scored = sorted(
        (
            {
                "n": num,
                "votes": counts[num],
                "temp": features[num]["temp"],
                "overdue": features[num]["gap"],
                "score": round(_score(counts[num], features[num]), 3),
            }
            for num in counts
        ),
        key=lambda r: (-r["score"], -r["votes"], r["n"]),
    )
    high_density = scored[:HIGH_DENSITY_TOP]

    per_period: list[dict] = []
    for offset in range(n):
        if offset == 0:
            note = "今日 (offset=0): 与 daily_top_intersection 同源, 可无泄漏回测。"
        else:
            note = (
                f"未来第 {offset} 期: 沿用今日候选 (没有新开奖可用于更新), "
                "覆盖性外推, 逐号仍恒 25%, 非概率增益。"
            )
        per_period.append(
            {
                "offset": offset,
                "intersection": intersection,
                "high_density": high_density,
                "n_source_pools": n_pools,
                "note": note,
            }
        )
    return per_period


# --------------------------------------------------------------------------- #
# assemble                                                                     #
# --------------------------------------------------------------------------- #
def build(
    target_date: str, horizon: int = DEFAULT_HORIZON, forecast_dir: Path = FORECAST_DIR
) -> dict | None:
    ctx = load_context(target_date, forecast_dir)
    today_pools = ctx["today_pools"]
    if not today_pools:
        print(f"[multiday_forecast] no today pools for {target_date}; skip")
        return None
    today_methods = set(today_pools)
    # E152: strictly before the target, or a re-run after the draw leaks it.
    prior_dates = [d for d in ctx["dates"] if d < target_date]
    trend = build_method_trend_table(
        ctx["per_day"], prior_dates, today_methods, min_days=MIN_HISTORY_DAYS
    )
    features = fuse_cold_hot_overdue(ctx["draw_seq"])
    per_period = forecast_horizon(
        today_pools, trend["predicted_methods"], features, n=horizon
    )
    return {
        "date": target_date,
        "horizon": horizon,
        "method_trend_top": [
            {
                "method": r["method"],
                "category": r["category"],
                "n_days": r["n_days"],
                "freq_45": r["freq_45"],
                "freq_50": r["freq_50"],
                "n45": r["n45"],
                "n50": r["n50"],
                "avg_gap_days": r["avg_gap_days"],
                "trend": r["trend"],
            }
            for r in trend["rows"][:TOP_METHODS]
        ],
        "predicted_methods": trend["predicted_methods"],
        "n_methods_ranked": len(trend["rows"]),
        "min_history_days": MIN_HISTORY_DAYS,
        "null_freq_45": next_period_high_prob(),
        "per_period": per_period,
        "honesty": (
            "逐号事前恒 25% (i.i.d. Bernoulli(0.25)); 交集为覆盖重叠非概率边 "
            "(E130 审计 p=0.067); N>1 为覆盖性外推, 非概率增益; KL8 返奖率 ~57.5%。"
        ),
    }


# --------------------------------------------------------------------------- #
# rendering                                                                    #
# --------------------------------------------------------------------------- #
def _repeat_note(offsets: list[int]) -> list[str]:
    """One line for the offsets whose block equals the block printed just above."""
    if not offsets:
        return []
    span = f"{offsets[0]}–{offsets[-1]}" if len(offsets) > 1 else f"{offsets[0]}"
    return [
        f"### 未来第 {span} 期",
        "",
        "_与上面的候选完全相同: 未来期没有新的开奖可用于更新, 只是把同一组号沿用下去 "
        "(覆盖性外推, 逐号仍恒 25%, 非概率增益)。_",
        "",
    ]


def render_md(block: dict) -> str:
    d = block["date"]
    lines = [
        f"# 多日前瞻高密度/交集号预测 (E131) — {d}",
        "",
        "> **诚实声明**: 逐号事前下期命中概率恒 **25%** (i.i.d. Bernoulli(0.25), "
        "E104-E130 共 20+ 次独立确认)。交集号 = 多个独立构建的池的**覆盖重叠**, "
        "不是概率边 (E130 max-of-34 审计 p=0.067, 未过 5% 显著线)。冷热/遗漏仅作"
        "**标注与次级排序**, 桶级 gap 无独立预测力。未来期 (offset≥1) 无真实开奖, "
        "为**覆盖性外推**而非概率增益; 无泄漏回测只对今日 (offset=0)。KL8 返奖率 "
        "**~57.5%**, 任何暗示 EV>57.5% 的方案都是错的。",
        "",
        "---",
        "",
        "## 全方法历史 45%+ 频次 (事后统计, 非预判)",
        "",
        "| # | 方法 | 类别 | 天数 | 45+ | 随机期望45+ | 50+ | 45+频率 | 平均间隔 | 趋势 |",
        "|---|------|------|-----:|----:|----------:|----:|--------:|--------:|:----:|",
    ]
    p45 = block.get("null_freq_45", next_period_high_prob())
    for i, r in enumerate(block["method_trend_top"]):
        gap = r["avg_gap_days"] if r["avg_gap_days"] is not None else "—"
        lines.append(
            f"| {i + 1} | {r['method'][:38]} | {r['category']} | {r['n_days']} "
            f"| {r['n45']} | {r['n_days'] * p45:.1f} | {r['n50']} "
            f"| {r['freq_45']:.1%} | {gap} | {r['trend']} |"
        )
    n_ranked = block.get("n_methods_ranked")
    min_days = block.get("min_history_days")
    if not n_ranked:
        picked_from = "从全部方法里"
    elif min_days:
        picked_from = f"从历史≥{min_days}期的 {n_ranked} 个方法里"
    else:
        picked_from = f"从 {n_ranked} 个方法里"
    n_rows = len(block["method_trend_top"])
    selection_note = (
        f"上表是{picked_from}按历史 45%+ 频率挑出的前 {n_rows} 名 — "
        "纯随机下挑出来的最大值也会高于基线, 未做多重校正, 不是预判。"
        if n_rows
        else "当前没有历史足够长且今日有池的方法可排名。"
    )
    lines += [
        "",
        f"> 基线: 固定 20 号池每期命中 45%+ (≥9/20) 的随机概率恒为 **{p45:.2%}** "
        f"(超几何), ‘随机期望45+’ = 天数 × 该概率。{selection_note}",
        "",
        "**历史 45%+ 频次最高的方法** (事后统计, 今日有池; 只用作下方交集的候选源):",
        "",
        "- "
        + (
            ", ".join(m[:40] for m in block["predicted_methods"])
            or "(无历史足够长的方法; 交集改用今日全部方法池)"
        ),
        "",
        f"> ⚠️ 历史高频不预示下期: 每个 20 号池下期 45%+ 的概率都是 {p45:.2%}, "
        "逐号仍恒 25%。",
        "",
        "---",
        "",
        f"## 今日候选 + 未来 {block['horizon'] - 1} 期 (沿用同一组候选, 非滚动更新)",
        "",
    ]
    shown: dict | None = None
    repeated: list[int] = []
    for pp in block["per_period"]:
        if (
            shown is not None
            and pp["intersection"] == shown["intersection"]
            and pp["high_density"] == shown["high_density"]
        ):
            repeated.append(pp["offset"])  # identical block: print it only once
            continue
        lines += _repeat_note(repeated)  # closes the run that followed ``shown``
        repeated = []
        shown = pp
        title = "今日 (offset=0)" if pp["offset"] == 0 else f"未来第 {pp['offset']} 期"
        lines += [
            f"### {title}",
            "",
            f"_{pp['note']}_",
            "",
            f"- **交集号** (≥{CORE_MIN_VOTES} 池同选, {pp['n_source_pools']} 个去重源池): "
            + (
                "  ".join(f"{n:02d}" for n in pp["intersection"])
                if pp["intersection"]
                else "(无)"
            ),
            "",
            "- **高密度号** (票数为主, 冷热/遗漏次级加权):",
            "",
            "| 号码 | 票数 | 温度 | 遗漏 | 综合分 |",
            "|-----:|-----:|:----:|-----:|-------:|",
        ]
        for hd in pp["high_density"]:
            lines.append(
                f"| {hd['n']:02d} | {hd['votes']} | {hd['temp']} | {hd['overdue']} "
                f"| {hd['score']} |"
            )
        lines.append("")
    lines += _repeat_note(repeated)
    lines += [
        "---",
        f"*generated by multiday_forecast.py (E131) — {date.today().isoformat()}*",
    ]
    return "\n".join(lines) + "\n"


def write_outputs(block: dict, forecast_dir: Path = FORECAST_DIR) -> Path:
    out_dir = forecast_dir / block["date"]
    out_dir.mkdir(parents=True, exist_ok=True)
    md = out_dir / "MULTIDAY_FORECAST.md"
    md.write_text(render_md(block), encoding="utf-8")
    with open(out_dir / "multiday_forecast.json", "w") as f:
        json.dump(block, f, ensure_ascii=False, indent=1)
    return md


def generate(
    target_date: str, horizon: int = DEFAULT_HORIZON, forecast_dir: Path = FORECAST_DIR
) -> Path | None:
    block = build(target_date, horizon, forecast_dir)
    if block is None:
        return None
    md = write_outputs(block, forecast_dir)
    print(f"[multiday_forecast] horizon={horizon} -> {md}")
    return md


def main() -> None:
    ap = argparse.ArgumentParser(description="E131 多日前瞻交集/高密度号预测")
    ap.add_argument("--date", default=date.today().isoformat())
    ap.add_argument("--horizon", type=int, default=DEFAULT_HORIZON)
    args = ap.parse_args()
    generate(args.date, args.horizon)


if __name__ == "__main__":
    main()
