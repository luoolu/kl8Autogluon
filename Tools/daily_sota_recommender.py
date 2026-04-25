"""E62: Daily SOTA recommender — single source of truth for "what to play today".

Aggregates backtest results from all analysis modules emitted earlier in the
pipeline:

- ``advanced_pool_analysis.json`` (E59 — greedy, freq, anchor)
- ``hot_cold_overdue_analysis.json`` (E60 — cold/hot/overdue replace + append)
- ``hybrid_replace_analysis.json`` (E61 — hybrid recipes × multi-base)
- (optional) ``lstm_xlstm_deep_analysis.json`` for E58b strategy refs

Picks per-metric SOTA at fair pool size (default 30) and surfaces today's
recommended pool numbers prominently in ``DAILY_SOTA.md``.

Maintains ``_sota_history.json`` so SOTA churn over time is visible.

Usage::

    python Tools/daily_sota_recommender.py --date 2026-04-24 --write
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from statistics import mean
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
FORECAST_ROOT = ROOT / "Forecasted" / "kl8"
SOTA_HISTORY_PATH = FORECAST_ROOT / "_sota_history.json"

DEFAULT_TARGET_SIZE = 30


# ----------------------------------------------------------------------
# Data extraction helpers
# ----------------------------------------------------------------------
def _flatten_backtest_with_pools(data: dict, source: str) -> list[dict]:
    """Pull (name, backtest_result, today_pool, source) tuples from one JSON.

    Pool resolution is best-effort: tries flat ``today_pools``/``pools_today``/
    ``pools`` first, then merges any split sub-dicts (``freq_pools``,
    ``size_pools``, ``greedy_pools``, ``anchor_supplement_pools``).
    """
    out: list[dict] = []
    bt = data.get("backtest", {})
    today: dict = {}
    for key in ("today_pools", "pools_today", "pools"):
        v = data.get(key)
        if isinstance(v, dict):
            today.update(v)
    # Merge E59 split pool dicts
    for split_key in ("freq_pools", "size_pools", "greedy_pools",
                      "anchor_supplement_pools"):
        v = data.get(split_key)
        if isinstance(v, dict):
            today.update(v)
    for name, r in bt.items():
        if not r or not r.get("n"):
            continue
        # Skip baselines that just measure the base — keep them but tag.
        is_baseline = name.startswith("baseline_") or "__baseline" in name
        out.append(
            {
                "source": source,
                "name": name,
                "size": r.get("avg_pool_size", 0),
                "n_days": r["n"],
                "mean": r["mean"],
                "p_ge7": r.get("p_ge7", 0),
                "p_ge8": r.get("p_ge8", 0),
                "p_ge9": r.get("p_ge9", 0),
                "p_ge10": r.get("p_ge10", 0),
                "p_ge11": r.get("p_ge11", 0),
                "hits": r.get("hits", []),  # E63: per-day hit list (if present)
                "today_pool": sorted(today.get(name, [])) if today.get(name) else None,
                "is_baseline": is_baseline,
            }
        )
    return out


# ----------------------------------------------------------------------
# E63: Bootstrap CI for robust SOTA selection
# ----------------------------------------------------------------------
def bootstrap_ci(
    hits: list[int], *, metric: str, n_boot: int = 1000, alpha: float = 0.05,
    seed: int = 20260424,
) -> tuple[float, float]:
    """Return (lower, upper) of (1-alpha) CI for the metric over the hit list.

    ``metric`` is one of ``mean``, ``p_ge7``..``p_ge11``. Resamples ``hits``
    with replacement ``n_boot`` times and computes the metric per resample.
    """
    if not hits:
        return (0.0, 0.0)
    rng = random.Random(seed)
    n = len(hits)
    samples: list[float] = []
    threshold = None
    if metric.startswith("p_ge"):
        threshold = int(metric.split("p_ge")[1])
    for _ in range(n_boot):
        sample = [hits[rng.randrange(n)] for _ in range(n)]
        if metric == "mean":
            samples.append(sum(sample) / n)
        else:
            samples.append(sum(1 for h in sample if h >= threshold) / n)
    samples.sort()
    lo_idx = int(n_boot * (alpha / 2))
    hi_idx = min(n_boot - 1, int(n_boot * (1 - alpha / 2)))
    return (round(samples[lo_idx], 4), round(samples[hi_idx], 4))


def add_ci_to_items(items: list[dict], *, n_boot: int = 1000) -> None:
    """In-place: attach ``ci_*_lo`` / ``ci_*_hi`` to each item that has hits."""
    for it in items:
        hits = it.get("hits", [])
        if not hits:
            continue
        for metric in ("mean", "p_ge8", "p_ge10"):
            lo, hi = bootstrap_ci(hits, metric=metric, n_boot=n_boot)
            it[f"ci_{metric}_lo"] = lo
            it[f"ci_{metric}_hi"] = hi


def pick_robust_sota(
    items: list[dict], *, target_size: int = 30
) -> dict[str, dict]:
    """Same shape as pick_sota, but ranks by **CI lower bound** when available.

    A strategy that beats baseline by 10pp on point estimate but only 0.5pp on
    CI lower bound is statistically unreliable; this picker prefers strategies
    whose lift survives 95% CI.
    """
    pool = [
        it for it in items
        if it["size"] == target_size
        and not it["is_baseline"]
        and it.get("hits")  # require hits for CI
    ]
    if not pool:
        return {}
    return {
        "mean": max(
            pool,
            key=lambda x: (x.get("ci_mean_lo", x["mean"]), x["p_ge8"], x["p_ge10"]),
        ),
        "p_ge8": max(
            pool,
            key=lambda x: (x.get("ci_p_ge8_lo", x["p_ge8"]), x["mean"], x["p_ge10"]),
        ),
        "p_ge10": max(
            pool,
            key=lambda x: (x.get("ci_p_ge10_lo", x["p_ge10"]), x["p_ge8"], x["mean"]),
        ),
        "combined": max(
            pool,
            key=lambda x: (
                x.get("ci_p_ge8_lo", x["p_ge8"]) + x.get("ci_p_ge10_lo", x["p_ge10"]),
                x["mean"],
            ),
        ),
    }


def _load_json(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError:
        return {}


def gather_strategies(date: str) -> list[dict]:
    """Collect all backtested strategies for ``date`` across analysis tools."""
    date_dir = FORECAST_ROOT / date
    items: list[dict] = []
    items += _flatten_backtest_with_pools(
        _load_json(date_dir / "advanced_pool_analysis.json"), source="E59"
    )
    items += _flatten_backtest_with_pools(
        _load_json(date_dir / "hot_cold_overdue_analysis.json"), source="E60"
    )
    items += _flatten_backtest_with_pools(
        _load_json(date_dir / "hybrid_replace_analysis.json"), source="E61"
    )
    items += _flatten_backtest_with_pools(
        _load_json(date_dir / "ensemble_analysis.json"), source="E64"
    )
    # E58b deep analysis backtest entries (no today_pools — tied to LSTM-weighted)
    deep = _load_json(date_dir / "lstm_xlstm_deep_analysis.json")
    if deep:
        deep_today = deep.get("pools_today", {})
        for name, r in deep.get("backtest", {}).items():
            if not r or not r.get("n"):
                continue
            # avg_pool_size missing in old E58b JSONs — try to infer from name.
            size = r.get("avg_pool_size") or _infer_size_from_name(name)
            items.append(
                {
                    "source": "E58b",
                    "name": name,
                    "size": size,
                    "n_days": r["n"],
                    "mean": r["mean"],
                    "p_ge7": r.get("p_ge7", 0),
                    "p_ge8": r.get("p_ge8", 0),
                    "p_ge9": r.get("p_ge9", 0),
                    "p_ge10": r.get("p_ge10", 0),
                    "p_ge11": r.get("p_ge11", 0),
                    "today_pool": sorted(deep_today.get(name, []))
                                   if deep_today.get(name) else None,
                    "is_baseline": False,
                }
            )
    return items


def _infer_size_from_name(name: str) -> int:
    """Best-effort: pull a trailing integer from strategy name (e.g. 'lstm_top_30' → 30)."""
    import re
    m = re.search(r"(\d+)$", name)
    return int(m.group(1)) if m else 0


# ----------------------------------------------------------------------
# SOTA selection
# ----------------------------------------------------------------------
def pick_sota(
    items: list[dict], *, target_size: int = DEFAULT_TARGET_SIZE
) -> dict[str, dict]:
    """Per-metric SOTA at the given pool size, ignoring baselines.

    Tie-breaks favor Pareto-non-dominated picks: when the primary metric ties,
    prefer the candidate with the better other two metrics (lexicographically).
    Without this, a strategy with high tail variance but poor density can win
    P(≥10) over a strategy that dominates it on every metric except equal tail.
    """
    pool = [
        it for it in items
        if it["size"] == target_size and not it["is_baseline"]
    ]
    if not pool:
        return {}
    return {
        "mean": max(pool, key=lambda x: (x["mean"], x["p_ge8"], x["p_ge10"])),
        "p_ge8": max(pool, key=lambda x: (x["p_ge8"], x["mean"], x["p_ge10"])),
        "p_ge10": max(pool, key=lambda x: (x["p_ge10"], x["p_ge8"], x["mean"])),
        "combined": max(pool, key=lambda x: (x["p_ge8"] + x["p_ge10"], x["mean"])),
    }


def pareto_frontier(
    items: list[dict], *, target_size: int = DEFAULT_TARGET_SIZE,
    metrics: tuple[str, str] = ("p_ge8", "p_ge10"),
) -> list[dict]:
    """2-metric Pareto frontier at given size."""
    cands = [
        it for it in items
        if it["size"] == target_size and not it["is_baseline"]
    ]
    if not cands:
        return []
    # Sort by metric A desc, scan for best metric B
    cands.sort(key=lambda x: -x[metrics[0]])
    out: list[dict] = []
    best_b = -1.0
    for c in cands:
        if c[metrics[1]] > best_b:
            out.append(c)
            best_b = c[metrics[1]]
    return out


# ----------------------------------------------------------------------
# History tracking
# ----------------------------------------------------------------------
def update_history(date: str, sota: dict[str, dict]) -> dict:
    """Append today's SOTA picks to the rolling history file."""
    history = _load_json(SOTA_HISTORY_PATH) or {"days": {}}
    history["days"][date] = {
        metric: {"name": s["name"], "source": s["source"],
                 "mean": s["mean"], "p_ge8": s["p_ge8"], "p_ge10": s["p_ge10"]}
        for metric, s in sota.items()
    }
    SOTA_HISTORY_PATH.write_text(
        json.dumps(history, indent=2, ensure_ascii=False)
    )
    return history


# ----------------------------------------------------------------------
# Render
# ----------------------------------------------------------------------
def fmt_nums(nums) -> str:
    if not nums:
        return "(no pool — recompute on demand)"
    return ", ".join(f"{n:02d}" for n in sorted(nums))


def render(
    date: str,
    items: list[dict],
    sota: dict[str, dict],
    pareto: list[dict],
    history: dict,
    *,
    target_size: int,
    robust: dict[str, dict] | None = None,
) -> str:
    lines: list[str] = []
    lines.append(f"# 今日 SOTA 推荐 — {date}")
    lines.append("")
    lines.append(
        f"> 自动汇总 E58b/E59/E60/E61 全部回测 (size={target_size}), "
        "选出每个指标的当前最强策略 + 今日号码池."
    )
    lines.append("")

    # SOTA card
    if not sota:
        lines.append("(无 size=30 候选 — 请检查上游分析是否生成)")
        return "\n".join(lines) + "\n"

    lines.extend(
        [
            "## ★ 今日落地推荐 (size=30)",
            "",
            "| 用途 | 策略 | 来源 | mean | P(≥8) | P(≥10) | 池号码 |",
            "|---|---|---|---:|---:|---:|---|",
        ]
    )
    LABELS = {
        "combined": "**综合最佳** (P≥8 + P≥10)",
        "p_ge8": "冲 ≥8",
        "p_ge10": "冲 ≥10 (jackpot tail)",
        "mean": "最高 mean",
    }
    for metric in ("combined", "p_ge8", "p_ge10", "mean"):
        s = sota.get(metric)
        if not s:
            continue
        pool_txt = fmt_nums(s["today_pool"])
        lines.append(
            f"| {LABELS[metric]} | `{s['name']}` | {s['source']} | "
            f"{s['mean']:.2f} | {s['p_ge8']:.1%} | {s['p_ge10']:.1%} | {pool_txt} |"
        )
    lines.append("")
    if not any(s.get("today_pool") for s in sota.values()):
        lines.append(
            "> ⚠ 今日号码池字段缺失 — 上游分析 JSON 没有 `today_pools` 中对应该策略名. "
            "请重跑相应工具或参考其原始 MD."
        )
        lines.append("")

    # E63: Robust SOTA — ranks by 95% CI lower bound (multi-comparison safe)
    if robust:
        lines.extend(
            [
                f"## 🛡 Robust SOTA (95% CI 下界排名, n_boot=1000)",
                "",
                "| 用途 | 策略 | 来源 | mean (CI₉₅) | P(≥8) (CI₉₅) | P(≥10) (CI₉₅) |",
                "|---|---|---|---|---|---|",
            ]
        )
        for metric in ("combined", "p_ge8", "p_ge10", "mean"):
            s = robust.get(metric)
            if not s:
                continue
            mean_ci = (
                f"{s['mean']:.2f} [{s.get('ci_mean_lo', 0):.2f}, {s.get('ci_mean_hi', 0):.2f}]"
            )
            p8_ci = (
                f"{s['p_ge8']:.1%} [{s.get('ci_p_ge8_lo', 0):.1%}, {s.get('ci_p_ge8_hi', 0):.1%}]"
            )
            p10_ci = (
                f"{s['p_ge10']:.1%} [{s.get('ci_p_ge10_lo', 0):.1%}, {s.get('ci_p_ge10_hi', 0):.1%}]"
            )
            lines.append(
                f"| {LABELS[metric]} | `{s['name']}` | {s['source']} | "
                f"{mean_ci} | {p8_ci} | {p10_ci} |"
            )
        lines.append("")
        lines.append(
            "> Robust SOTA 按 **CI 下界** (悲观估计) 排名 — 即使运气不好, 也是这些策略最稳. "
            "若与上方 ★ 推荐一致 → 可靠; 若不同 → 上方点估计 SOTA 可能受多比较偏差影响, "
            "优先信 Robust 推荐."
        )
        lines.append("")

    # Pareto frontier
    lines.extend(
        [
            f"## Pareto 前沿 (P(≥8) × P(≥10), size={target_size})",
            "",
            "| # | 策略 | 来源 | mean | P(≥8) | P(≥10) |",
            "|---:|---|---|---:|---:|---:|",
        ]
    )
    for i, p in enumerate(pareto, 1):
        lines.append(
            f"| {i} | `{p['name']}` | {p['source']} | {p['mean']:.2f} | "
            f"{p['p_ge8']:.1%} | {p['p_ge10']:.1%} |"
        )
    lines.append("")

    # Top 15 overall by combined score
    cands = [it for it in items if it["size"] == target_size and not it["is_baseline"]]
    cands.sort(key=lambda x: -(x["p_ge8"] + x["p_ge10"]))
    lines.extend(
        [
            "## Top 15 综合排行 (P(≥8) + P(≥10))",
            "",
            "| # | 策略 | 来源 | n | mean | P(≥7) | P(≥8) | P(≥10) | combined |",
            "|---:|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for i, c in enumerate(cands[:15], 1):
        comb = c["p_ge8"] + c["p_ge10"]
        lines.append(
            f"| {i} | {c['name']} | {c['source']} | {c['n_days']} | {c['mean']:.2f} | "
            f"{c['p_ge7']:.1%} | {c['p_ge8']:.1%} | {c['p_ge10']:.1%} | {comb:.2f} |"
        )
    lines.append("")

    # SOTA history (last 7 days)
    days = sorted(history.get("days", {}))[-7:]
    if len(days) >= 2:
        lines.extend(
            [
                "## SOTA 历史 (最近 7 天)",
                "",
                "| 日期 | 综合 SOTA | P(≥8) SOTA | P(≥10) SOTA |",
                "|---|---|---|---|",
            ]
        )
        for d in days:
            entry = history["days"].get(d, {})
            comb = entry.get("combined", {}).get("name", "—")
            p8 = entry.get("p_ge8", {}).get("name", "—")
            p10 = entry.get("p_ge10", {}).get("name", "—")
            lines.append(f"| {d} | {comb} | {p8} | {p10} |")
        lines.append("")

    # Footnote
    lines.extend(
        [
            "## 说明",
            "",
            f"- 来源代号: E58b=深度挖掘, E59=高级池, E60=冷热遗漏, E61=hybrid replace",
            f"- 仅展示 size={target_size} 的策略; baseline 已剔除",
            f"- mean / P(≥k) 均来自 walk-forward 回测 (n_days 列)",
            f"- SOTA 选择按指标自动更新 — 任何上游工具的新策略只要进 JSON 即被纳入比较",
            f"- 池号码若为空, 表明上游 JSON 未记录该策略的今日 pool, 重跑对应工具即可",
            "",
        ]
    )

    return "\n".join(lines) + "\n"


def run(date: str, write: bool = False, target_size: int = DEFAULT_TARGET_SIZE,
        n_boot: int = 1000) -> str:
    items = gather_strategies(date)
    add_ci_to_items(items, n_boot=n_boot)
    sota = pick_sota(items, target_size=target_size)
    robust = pick_robust_sota(items, target_size=target_size)
    pareto = pareto_frontier(items, target_size=target_size)
    history = update_history(date, sota) if write else _load_json(SOTA_HISTORY_PATH) or {"days": {}}
    md = render(date, items, sota, pareto, history, target_size=target_size,
                robust=robust)

    if write:
        date_dir = FORECAST_ROOT / date
        out_md = date_dir / "DAILY_SOTA.md"
        out_md.write_text(md, encoding="utf-8")
        out_json = date_dir / "daily_sota.json"
        out_json.write_text(
            json.dumps(
                {
                    "date": date,
                    "target_size": target_size,
                    "sota": sota,
                    "pareto": pareto,
                    "n_strategies": len(items),
                },
                indent=2,
                ensure_ascii=False,
                default=list,
            ),
            encoding="utf-8",
        )
        print(f"Wrote: {out_md}")
        print(f"Wrote: {out_json}")
    return md


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--date", required=True)
    ap.add_argument("--target-size", type=int, default=DEFAULT_TARGET_SIZE)
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    out = run(args.date, write=args.write, target_size=args.target_size)
    if not args.write:
        print(out[:3000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
