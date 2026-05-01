"""E62 (v2): Daily SOTA recommender — single source of truth for "what to play today".

Reads ``lstm_density_optimizer.json`` produced by the density optimizer pipeline
(E67-E80) and surfaces per-metric SOTA pools in ``DAILY_SOTA.md``.

Three-track SOTA (pool size 25):
  - P(≥8) density track: highest probability of hitting ≥8 numbers
  - P(≥10) jackpot track: highest probability of hitting ≥10 numbers
  - Mean track: highest expected hits

Usage::

    python Tools/daily_sota_recommender.py --date 2026-04-30 --write
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent.parent
FORECAST_ROOT = ROOT / "Forecasted" / "kl8"
SOTA_HISTORY_PATH = FORECAST_ROOT / "_sota_history.json"

SIZE_GROUPS = (35, 32, 30, 28, 25, 22, 20)  # pool sizes to show, in order


def _load_json(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}


def gather_strategies(date: str) -> list[dict]:
    """Load pool_backtests from lstm_density_optimizer.json and attach today's pools."""
    date_dir = FORECAST_ROOT / date
    data = _load_json(date_dir / "lstm_density_optimizer.json")
    if not data:
        return []
    today_candidates: dict = data.get("today_candidates", {})
    items: list[dict] = []
    for r in data.get("pool_backtests", []):
        name = r.get("name", "")
        tc = today_candidates.get(name)
        today_pool = sorted(tc["pool"]) if tc and tc.get("pool") else None
        items.append(
            {
                "name": name,
                "size": int(round(r.get("avg_pool_size", 0))),
                "n_days": r.get("n", 0),
                "mean": r.get("mean", 0.0),
                "p_ge7": r.get("p_ge7", 0.0),
                "p_ge8": r.get("p_ge8", 0.0),
                "p_ge9": r.get("p_ge9", 0.0),
                "p_ge10": r.get("p_ge10", 0.0),
                "today_pool": today_pool,
            }
        )
    return items


def pick_sota(
    items: list[dict],
    *,
    size: int | None = None,
    target_size: int | None = None,
) -> dict[str, dict | None]:
    selected_size = size if size is not None else target_size
    if selected_size is None:
        raise TypeError("pick_sota requires size or target_size")
    pool = [
        it for it in items
        if it["size"] == selected_size and not (target_size is not None and it.get("is_baseline"))
    ]
    if not pool:
        return {} if target_size is not None else {"mean": None, "p_ge8": None, "p_ge10": None}
    pool_with = [it for it in pool if it.get("today_pool")]
    src = pool_with if pool_with else pool
    picked = {
        "mean":   max(src, key=lambda x: (x["mean"],   x["p_ge8"], x["p_ge10"])),
        "p_ge8":  max(src, key=lambda x: (x["p_ge8"],  x["mean"],  x["p_ge10"])),
        "p_ge10": max(src, key=lambda x: (x["p_ge10"], x["p_ge8"], x["mean"])),
    }
    if target_size is not None:
        picked["combined"] = max(pool, key=lambda x: (x["p_ge8"] + x["p_ge10"], x["mean"]))
    return picked


def pareto_frontier(items: list[dict], *, target_size: int) -> list[dict]:
    pool = [
        it for it in items
        if it["size"] == target_size and not it.get("is_baseline")
    ]
    front: list[dict] = []
    for item in pool:
        dominated = False
        for other in pool:
            if other is item:
                continue
            better_or_equal = (
                other.get("mean", 0.0) >= item.get("mean", 0.0)
                and other.get("p_ge8", 0.0) >= item.get("p_ge8", 0.0)
                and other.get("p_ge10", 0.0) >= item.get("p_ge10", 0.0)
            )
            strictly_better = (
                other.get("mean", 0.0) > item.get("mean", 0.0)
                or other.get("p_ge8", 0.0) > item.get("p_ge8", 0.0)
                or other.get("p_ge10", 0.0) > item.get("p_ge10", 0.0)
            )
            if better_or_equal and strictly_better:
                dominated = True
                break
        if not dominated:
            front.append(item)
    return front


def bootstrap_ci(hits: list[int], *, metric: str, n_boot: int = 1000) -> tuple[float, float]:
    if not hits:
        return 0.0, 0.0
    rng = random.Random(20260430)

    def score(sample: list[int]) -> float:
        if metric == "mean":
            return float(mean(sample))
        if metric.startswith("p_ge"):
            threshold = int(metric.removeprefix("p_ge"))
            return sum(1 for h in sample if h >= threshold) / len(sample)
        raise ValueError(f"Unsupported metric: {metric}")

    vals = [
        score([hits[rng.randrange(len(hits))] for _ in hits])
        for _ in range(n_boot)
    ]
    vals.sort()
    lo = vals[int(0.025 * (len(vals) - 1))]
    hi = vals[int(0.975 * (len(vals) - 1))]
    return lo, hi


def add_ci_to_items(items: list[dict], *, n_boot: int = 1000) -> None:
    for item in items:
        hits = list(item.get("hits") or [])
        for metric in ("mean", "p_ge8", "p_ge10"):
            lo, hi = bootstrap_ci(hits, metric=metric, n_boot=n_boot)
            item[f"ci_{metric}_lo"] = lo
            item[f"ci_{metric}_hi"] = hi


def pick_robust_sota(items: list[dict], *, target_size: int) -> dict[str, dict | None]:
    pool = [
        it for it in items
        if it["size"] == target_size and it.get("hits") and not it.get("is_baseline")
    ]
    if not pool:
        return {}
    for item in pool:
        if "ci_mean_lo" not in item:
            add_ci_to_items([item])
    return {
        "mean": max(pool, key=lambda x: (x["ci_mean_lo"], x["mean"])),
        "p_ge8": max(pool, key=lambda x: (x["ci_p_ge8_lo"], x["p_ge8"], x["mean"])),
        "p_ge10": max(pool, key=lambda x: (x["ci_p_ge10_lo"], x["p_ge10"], x["mean"])),
    }


def update_history(date: str, sota: dict[str, dict | None]) -> dict:
    history = _load_json(SOTA_HISTORY_PATH) or {"days": {}}
    history["days"][date] = {
        metric: {"name": s["name"], "mean": s["mean"],
                 "p_ge8": s["p_ge8"], "p_ge10": s["p_ge10"]}
        for metric, s in sota.items()
        if s
    }
    SOTA_HISTORY_PATH.write_text(
        json.dumps(history, indent=2, ensure_ascii=False)
    )
    return history


def fmt_pool(nums) -> str:
    if not nums:
        return "_(today pool missing — rerun density optimizer)_"
    return ", ".join(f"{n:02d}" for n in sorted(nums))


def render(date: str, items: list[dict], *args, **kwargs) -> str:
    if len(args) >= 3 or "target_size" in kwargs:
        sota = args[0] if args else pick_sota(items, target_size=kwargs.get("target_size", 30))
        lines = [f"# 今日 SOTA 推荐 — {date}", ""]
        for metric in ("mean", "p_ge8", "p_ge10", "combined"):
            item = sota.get(metric) if isinstance(sota, dict) else None
            if not item:
                continue
            lines.append(f"- {metric}: `{item['name']}` — {fmt_pool(item.get('today_pool'))}")
        lines.append("")
        return "\n".join(lines)

    history = args[0] if args else kwargs.get("history", {})
    lines: list[str] = []
    lines.append(f"# 今日 SOTA 推荐 — {date}")
    lines.append("")
    lines.append("> 来源: `lstm_density_optimizer.json` (E67-E80 walk-forward 回测, 主推 size=20 最高密度策略)")
    lines.append("")

    sota_35 = pick_sota(items, size=35)
    sota_32 = pick_sota(items, size=32)
    sota_30 = pick_sota(items, size=30)
    sota_28 = pick_sota(items, size=28)
    sota_25 = pick_sota(items, size=25)
    sota_22 = pick_sota(items, size=22)
    sota_20 = pick_sota(items, size=20)

    TRACK_LABELS = {
        "p_ge8":  "密度 P(≥8)",
        "p_ge10": "Jackpot P(≥10)",
        "mean":   "均值 mean",
    }

    # Primary SOTA — size=20 (highest density = 命中率最高)
    lines.append("## ★★★ 主推 SOTA (最高命中率 — size=20)")
    lines.append("")
    lines.append("> 号码池约束在20: E81发现sel17+ov3达到31.0%密度(mean=6.21/20 drawn), 突破30%门槛.")
    lines.append("")
    lines.append("| 池大小 | 用途 | 策略 | n | mean | 命中率 | P(≥8) | P(≥10) |")
    lines.append("|---:|---|---|---:|---:|---:|---:|---:|")
    for metric in ("p_ge8", "p_ge10", "mean"):
        s = sota_20.get(metric)
        if not s:
            continue
        density = s['mean'] / s['size'] if s['size'] else 0
        lines.append(
            f"| 20 | **{TRACK_LABELS[metric]}** | `{s['name']}` | {s['n_days']} | "
            f"{s['mean']:.2f} | {density:.1%} | {s['p_ge8']:.1%} | {s['p_ge10']:.1%} |"
        )
    lines.append("")

    # Today's pool for size=20
    lines.append("### 今日推荐号码池 (size=20)")
    lines.append("")
    shown: set[str] = set()
    s20_main = sota_20.get("mean") or sota_20.get("p_ge8")
    if s20_main:
        lines.append(f"**[size=20 主推 — 最高命中率]** `{s20_main['name']}` ({s20_main['size']}号):")
        lines.append(f"> {fmt_pool(s20_main['today_pool'])}")
        shown.add(s20_main["name"])
        lines.append("")
    for metric in ("p_ge8", "p_ge10"):
        s = sota_20.get(metric)
        if s and s["name"] not in shown:
            lines.append(f"**[size=20 {TRACK_LABELS[metric]}]** `{s['name']}` ({s['size']}号):")
            lines.append(f"> {fmt_pool(s['today_pool'])}")
            shown.add(s["name"])
            lines.append("")

    # size=32/35 追求更多绝对命中数
    lines.append("## 参考: 追求更多绝对命中数 size=32/35")
    lines.append("")
    lines.append("| 池大小 | 用途 | 策略 | n | mean | 命中率 | P(≥8) | P(≥10) |")
    lines.append("|---:|---|---|---:|---:|---:|---:|---:|")
    for sz, sota in ((32, sota_32), (35, sota_35)):
        s = sota.get("mean") or sota.get("p_ge8")
        if not s:
            continue
        density = s['mean'] / s['size'] if s['size'] else 0
        lines.append(
            f"| {sz} | {TRACK_LABELS['mean']} | `{s['name']}` | {s['n_days']} | "
            f"{s['mean']:.2f} | {density:.1%} | {s['p_ge8']:.1%} | {s['p_ge10']:.1%} |"
        )
    lines.append("")
    # Pools for size=32/35
    for sz, sota in ((32, sota_32), (35, sota_35)):
        s = sota.get("mean") or sota.get("p_ge8")
        if s and s["name"] not in shown:
            lines.append(f"**[size={sz} 参考]** `{s['name']}` ({s['size']}号):")
            lines.append(f"> {fmt_pool(s['today_pool'])}")
            shown.add(s["name"])
            lines.append("")

    # size=28/30 reference
    lines.append("## 参考: size=28/30 SOTA")
    lines.append("")
    lines.append("| 池大小 | 用途 | 策略 | n | mean | P(≥8) | P(≥10) |")
    lines.append("|---:|---|---|---:|---:|---:|---:|")
    for sz, sota in ((28, sota_28), (30, sota_30)):
        for metric in ("p_ge8", "p_ge10", "mean"):
            s = sota.get(metric)
            if not s:
                continue
            lines.append(
                f"| {sz} | {TRACK_LABELS[metric]} | `{s['name']}` | {s['n_days']} | "
                f"{s['mean']:.2f} | {s['p_ge8']:.1%} | {s['p_ge10']:.1%} |"
            )
    lines.append("")

    # size=25 reference (E75)
    lines.append("## 参考: size=25 SOTA (E75)")
    lines.append("")
    lines.append("| 用途 | 策略 | n | mean | P(≥8) | P(≥10) |")
    lines.append("|---|---|---:|---:|---:|---:|")
    for metric in ("p_ge8", "p_ge10", "mean"):
        s = sota_25.get(metric)
        if not s:
            continue
        lines.append(
            f"| {TRACK_LABELS[metric]} | `{s['name']}` | {s['n_days']} | "
            f"{s['mean']:.2f} | {s['p_ge8']:.1%} | {s['p_ge10']:.1%} |"
        )
    lines.append("")

    # Compact SOTA for size=22 (size=20 is primary above)
    lines.append("## 参考: size=22 SOTA")
    lines.append("")
    lines.append("| 用途 | 策略 | n | mean | 命中率 | P(≥8) | P(≥10) |")
    lines.append("|---|---|---:|---:|---:|---:|---:|")
    for metric in ("p_ge8", "p_ge10", "mean"):
        s = sota_22.get(metric)
        if not s:
            continue
        density = s['mean'] / s['size'] if s['size'] else 0
        lines.append(
            f"| {TRACK_LABELS[metric]} | `{s['name']}` | {s['n_days']} | "
            f"{s['mean']:.2f} | {density:.1%} | {s['p_ge8']:.1%} | {s['p_ge10']:.1%} |"
        )
    lines.append("")

    # E80 today's pools — show blacklist-filtered pools where the strategy is now a SOTA winner.
    blk_winners: list[tuple[int, str, dict]] = []
    seen_names: set[str] = set()
    for sz, sota in ((22, sota_22), (20, sota_20), (25, sota_25), (28, sota_28),
                     (30, sota_30), (32, sota_32), (35, sota_35)):
        for metric in ("p_ge10", "p_ge8", "mean"):
            s = sota.get(metric)
            if s and s["name"].startswith("lstm_blk") and s["name"] not in seen_names:
                blk_winners.append((sz, metric, s))
                seen_names.add(s["name"])
    if blk_winners:
        lines.append("### E80 今日号码池 (剔除负 edge 常客)")
        lines.append("")
        lines.append("> E80 在 E79 selectivity+staple_penalty 之上, 硬剔除 `persistence × max(0, baseline − hit_rate)` 排名最高的若干号码 — 即\"天天上榜但实测命中率低于 25% 随机基线\"的常客 (例: 19/22/23/47/70). 数据严格 walk-forward, 无前瞻.")
        lines.append("")
        for sz, metric, s in blk_winners:
            lines.append(f"**[size={sz} {TRACK_LABELS[metric]} — E80 hard blacklist]** `{s['name']}` ({s['size']}号):")
            lines.append(f"> {fmt_pool(s['today_pool'])}")
            lines.append("")

    # Full leaderboard per size
    for sz in SIZE_GROUPS:
        cands = sorted(
            (it for it in items if it["size"] == sz),
            key=lambda x: -(x["p_ge8"] + x["p_ge10"]),
        )
        if not cands:
            continue
        lines.append(f"## Top 10 排行 (size={sz})")
        lines.append("")
        lines.append("| # | 策略 | n | mean | P(≥7) | P(≥8) | P(≥9) | P(≥10) |")
        lines.append("|---:|---|---:|---:|---:|---:|---:|---:|")
        for i, c in enumerate(cands[:10], 1):
            lines.append(
                f"| {i} | `{c['name']}` | {c['n_days']} | {c['mean']:.2f} | "
                f"{c['p_ge7']:.1%} | {c['p_ge8']:.1%} | {c['p_ge9']:.1%} | {c['p_ge10']:.1%} |"
            )
        lines.append("")

    # History (last 7 days)
    days = sorted(history.get("days", {}))[-7:]
    if len(days) >= 2:
        lines.append("## SOTA 历史 (最近 7 天)")
        lines.append("")
        lines.append("| 日期 | 均值 SOTA | P(≥8) SOTA | P(≥10) SOTA |")
        lines.append("|---|---|---|---|")
        for d in days:
            entry = history["days"].get(d, {})
            mn = entry.get("mean", {}).get("name", "—")
            p8 = entry.get("p_ge8", {}).get("name", "—")
            p10 = entry.get("p_ge10", {}).get("name", "—")
            lines.append(f"| {d} | {mn} | {p8} | {p10} |")
        lines.append("")

    lines.append("## 说明")
    lines.append("")
    lines.append("- 数据来源: `lstm_density_optimizer.json` (E67-E80 walk-forward 回测, 无前瞻)")
    lines.append("- P(≥k) = 该策略历史命中数 ≥k 的天数比例")
    lines.append("- 三轨 SOTA 分别优化不同目标, 按实际需求选用")
    lines.append("")

    return "\n".join(lines) + "\n"


def run(date: str, write: bool = False) -> str:
    items = gather_strategies(date)
    sota_35 = pick_sota(items, size=35)
    history = (update_history(date, sota_35) if write
               else _load_json(SOTA_HISTORY_PATH) or {"days": {}})
    md = render(date, items, history)

    if write:
        date_dir = FORECAST_ROOT / date
        out_md = date_dir / "DAILY_SOTA.md"
        out_json = date_dir / "daily_sota.json"
        out_md.write_text(md, encoding="utf-8")
        out_json.write_text(
            json.dumps(
                {
                    "date": date,
                    "sota_35": {
                        metric: {"name": s["name"], "mean": s["mean"],
                                 "p_ge8": s["p_ge8"], "p_ge10": s["p_ge10"],
                                 "today_pool": s["today_pool"]}
                        for metric, s in sota_35.items() if s
                    },
                    "n_strategies": len(items),
                },
                indent=2, ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        print(f"Wrote: {out_md}")
        print(f"Wrote: {out_json}")
    return md


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--date", required=True)
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    out = run(args.date, write=args.write)
    if not args.write:
        print(out[:3000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
