"""E130 audit — 对首轮扫描的领先筛选器做严格审计 (多重比较 + 分半 + Monte-Carlo).

首轮 34 个筛选器扫描的领先者 (topm_all5 34.4% / topm_all4 30.4% / top8_ge6
29.4% / w_top10 27.0% CI 下沿 25.0%) 是否只是 34 选 1 的最大值幻觉?

审计三件套 (与 E121 的 fluke 审计同一标准):
  1. day-level 统计: 每天的命中率作为一个样本 (号间同日相关, pooled CI 偏窄),
     报告 day-mean ± SE 与 t 检验 p 值。
  2. Monte-Carlo max-of-34: 在 25% i.i.d. 超几何 null 下重放整个 34 筛选器
     网格 1000 次 (每次用真实的每日筛出号数, 只把「哪些号开出」换成随机 20/80),
     看真实最大 pooled 超越 null 最大 pooled 分布的分位 — 校正选择效应。
  3. split-half: 前半/后半面板各自的 pooled 命中率, 真信号应两半同向。

运行:  .venv/bin/python experiments/e130_method_intersection/audit.py
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Tools"))

from method_trend_picker import load_panel  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze import BASELINE, build_filters, dedup_pools  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent / "results"
N_MC = 1000
SEED = 20260715


def collect_day_records() -> dict[str, list[tuple[str, int, int]]]:
    """filter -> [(date, n_selected, n_hit)] walk-forward, no leakage."""
    dates, per_day, draws = load_panel()
    filters = build_filters()
    rec: dict[str, list[tuple[str, int, int]]] = {name: [] for name in filters}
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
            if sel:
                rec[name].append((d, len(sel), len(sel & draw)))
    return rec


def pooled(recs: list[tuple[str, int, int]]) -> float:
    s = sum(n for _, n, _ in recs)
    return sum(h for _, _, h in recs) / s if s else 0.0


def day_stats(recs: list[tuple[str, int, int]]) -> dict:
    rates = [h / n for _, n, h in recs]
    n = len(rates)
    mu = mean(rates)
    se = stdev(rates) / (n**0.5) if n > 1 else float("inf")
    t = (mu - BASELINE) / se if se > 0 else 0.0
    return {"day_mean": round(mu, 4), "se": round(se, 4), "t": round(t, 2)}


def split_half(recs: list[tuple[str, int, int]]) -> tuple[float, float]:
    half = len(recs) // 2
    return pooled(recs[:half]), pooled(recs[half:])


def mc_max_null(rec: dict[str, list[tuple[str, int, int]]], n_mc: int) -> list[float]:
    """Null 下 34 筛选器的最大 pooled 分布: 每天每个筛选器抽 n 个号,
    命中数 ~ Hypergeom(80,20,n) — 用逐号无放回抽样精确模拟."""
    rng = random.Random(SEED)
    maxima: list[float] = []
    sizes = {name: [n for _, n, _ in recs] for name, recs in rec.items()}
    for _ in range(n_mc):
        best = 0.0
        for name, ns in sizes.items():
            if not ns:
                continue
            tot_sel = sum(ns)
            tot_hit = 0
            for n in ns:
                # 抽 n 个号, 命中 = 落在 20 个开奖号里的个数 (80 选 n 无放回)
                hit = 0
                pool_left, hit_left = 80, 20
                for _k in range(n):
                    if rng.random() < hit_left / pool_left:
                        hit += 1
                        hit_left -= 1
                    pool_left -= 1
                tot_hit += hit
            best = max(best, tot_hit / tot_sel)
        maxima.append(best)
    return maxima


def main() -> None:
    rec = collect_day_records()
    ranked = sorted(rec.items(), key=lambda kv: -pooled(kv[1]))
    lead = [name for name, recs in ranked[:6] if recs]

    print("== day-level stats + split-half (top-6 leaders) ==")
    report: dict[str, dict] = {}
    for name in lead:
        recs = rec[name]
        ds = day_stats(recs)
        h1, h2 = split_half(recs)
        report[name] = {
            "pooled": round(pooled(recs), 4),
            **ds,
            "split_half": [round(h1, 4), round(h2, 4)],
            "days": len(recs),
        }
        print(
            f"{name:<12} pooled={pooled(recs):6.1%} day_mean={ds['day_mean']:6.1%}"
            f"±{ds['se']:.1%} t={ds['t']:>5} split=({h1:.1%},{h2:.1%})"
            f" days={len(recs)}"
        )

    print(f"\n== Monte-Carlo max-of-{len(rec)} null ({N_MC} reps) ==")
    maxima = mc_max_null(rec, N_MC)
    real_max = pooled(ranked[0][1])
    p = sum(1 for m in maxima if m >= real_max) / len(maxima)
    q95 = sorted(maxima)[int(0.95 * len(maxima))]
    print(
        f"real max pooled = {real_max:.1%} ({ranked[0][0]}); "
        f"null max 95% 分位 = {q95:.1%}; p(max_null ≥ real) = {p:.3f}"
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "e130_audit.json").write_text(
        json.dumps(
            {
                "leaders": report,
                "mc": {
                    "real_max": round(real_max, 4),
                    "real_max_filter": ranked[0][0],
                    "null_q95": round(q95, 4),
                    "p_value": round(p, 4),
                    "n_mc": N_MC,
                },
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
