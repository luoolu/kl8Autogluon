"""E62 (v2): Daily SOTA recommender — single source of truth for "what to play today".

Reads ``lstm_density_optimizer.json`` produced by the density optimizer pipeline
(E67-E75) and surfaces per-metric SOTA pools in ``DAILY_SOTA.md``.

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
from pathlib import Path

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


def pick_sota(items: list[dict], *, size: int) -> dict[str, dict | None]:
    pool = [it for it in items if it["size"] == size]
    if not pool:
        return {"mean": None, "p_ge8": None, "p_ge10": None}
    return {
        "mean":   max(pool, key=lambda x: (x["mean"],   x["p_ge8"], x["p_ge10"])),
        "p_ge8":  max(pool, key=lambda x: (x["p_ge8"],  x["mean"],  x["p_ge10"])),
        "p_ge10": max(pool, key=lambda x: (x["p_ge10"], x["p_ge8"], x["mean"])),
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


def render(date: str, items: list[dict], history: dict) -> str:
    lines: list[str] = []
    lines.append(f"# 今日 SOTA 推荐 — {date}")
    lines.append("")
    lines.append("> 来源: `lstm_density_optimizer.json` (E67-E76 walk-forward 回测)")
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

    # Primary SOTA table — size=32 and size=35 (E77 new tracks)
    lines.append("## ★★★ 主推 SOTA (E77 — size=32/35)")
    lines.append("")
    lines.append("> E77 发现: selectivity 排名 31-35 位的号码仍有正信号, size=35 mean=9.49★★★ P(≥8)=84.9% Pareto-dominate 所有更小池策略.")
    lines.append("")
    lines.append("| 池大小 | 用途 | 策略 | n | mean | P(≥8) | P(≥10) |")
    lines.append("|---:|---|---|---:|---:|---:|---:|")
    for sz, sota in ((32, sota_32), (35, sota_35)):
        for metric in ("p_ge8", "p_ge10", "mean"):
            s = sota.get(metric)
            if not s:
                continue
            lines.append(
                f"| {sz} | **{TRACK_LABELS[metric]}** | `{s['name']}` | {s['n_days']} | "
                f"{s['mean']:.2f} | {s['p_ge8']:.1%} | {s['p_ge10']:.1%} |"
            )
    lines.append("")

    # Today's pools — only for primary size=32 and size=35 SOTAs
    lines.append("### 今日推荐号码池")
    lines.append("")
    shown: set[str] = set()
    for sz, sota in ((32, sota_32), (35, sota_35)):
        s = sota.get("mean") or sota.get("p_ge8")
        if not s:
            continue
        if s["name"] not in shown:
            lines.append(f"**[size={sz} 主推]** `{s['name']}` ({s['size']}号):")
            lines.append(f"> {fmt_pool(s['today_pool'])}")
            shown.add(s["name"])
            lines.append("")
    # Also show if p_ge8/p_ge10 track differs from mean track
    for sz, sota in ((32, sota_32), (35, sota_35)):
        for metric in ("p_ge8", "p_ge10"):
            s = sota.get(metric)
            if s and s["name"] not in shown:
                lines.append(f"**[size={sz} {TRACK_LABELS[metric]}]** `{s['name']}` ({s['size']}号):")
                lines.append(f"> {fmt_pool(s['today_pool'])}")
                shown.add(s["name"])
                lines.append("")

    # size=28/30 reference (E76)
    lines.append("## 参考: E76 SOTA (size=28/30)")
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

    # Compact SOTA for size=22 and size=20
    lines.append("## SOTA — size 22 / 20")
    lines.append("")
    lines.append("| 池大小 | 用途 | 策略 | n | mean | P(≥8) | P(≥10) |")
    lines.append("|---:|---|---|---:|---:|---:|---:|")
    for sz, sota in ((22, sota_22), (20, sota_20)):
        for metric in ("p_ge8", "p_ge10", "mean"):
            s = sota.get(metric)
            if not s:
                continue
            lines.append(
                f"| {sz} | {TRACK_LABELS[metric]} | `{s['name']}` | {s['n_days']} | "
                f"{s['mean']:.2f} | {s['p_ge8']:.1%} | {s['p_ge10']:.1%} |"
            )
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
    lines.append("- 数据来源: `lstm_density_optimizer.json` (E67-E75 walk-forward 回测, 无前瞻)")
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
