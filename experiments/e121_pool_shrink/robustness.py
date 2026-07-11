"""E121 — vote_cold_blend size-12 疑似信号的稳健性审计.

replay 发现 vote_cold_blend@12 观测 28.81% (51/177) vs 理论 18.61%, 过了
Bonferroni CI. 但 i.i.d. 下**任意固定成分的不相交池分布完全相同** (可交换性),
所以任何成分策略的超越都必须先按 fluke 审判 (E41/E89/E112 的铁律).

三重审计:
1. 精确二项 p 值 + 有效检验数校正 (同日共享开奖 → 24 检验强相关).
2. 分半稳定性: 前半/后半窗口各自的观测频率必须同向且都高于理论.
3. Monte-Carlo 零分布: 每天用随机排列建池 (与策略池同构), 重复 N 次,
   得到 "177 天 any50 计数" 的真实零分布及 24 检验最大值分布 —
   若 51 落在 max 零分布尾部之外才算真信号.

用法: .venv/bin/python -m experiments.e121_pool_shrink.robustness
"""

from __future__ import annotations

import json
import random
import sys
from math import comb
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "Tools"))
sys.path.insert(0, str(PROJECT_ROOT))

import high_density_pools as hdp  # noqa: E402

from experiments.e121_pool_shrink import core  # noqa: E402
from experiments.e121_pool_shrink.run_replay import load_votes_by_day  # noqa: E402

RESULTS_DIR = Path(__file__).resolve().parent / "results"
SEED = 42
N_MC = 2000
TARGET = ("vote_cold_blend", 12)
N_POOLS = 5


def binom_sf(k: int, n: int, p: float) -> float:
    """P(X >= k), X ~ Bin(n, p) — 精确."""
    return sum(comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(k, n + 1))


def daily_any50(order: list[int], drawn: frozenset[int], size: int) -> bool:
    pools = core.build_disjoint_pools_from_order(order, N_POOLS, size)
    return max((len(p & drawn) / len(p) for p in pools), default=0.0) >= 0.5


def main() -> None:
    strat, size = TARGET
    draws = hdp.load_draws()
    votes_by_day = load_votes_by_day(hdp.FORECAST_DIR)
    days = sorted(set(draws) & set(votes_by_day))
    all_dates = sorted(draws)
    theo = hdp.p_any([hdp.p_rate_ge(size, 0.5)] * N_POOLS)

    # --- 逐日重放目标策略, 记录 per-day 结果 (供分半) ---
    day_hits: list[tuple[str, bool]] = []
    for d in days:
        history = [draws[x] for x in all_dates if x < d]
        feats = core.compute_features(history)
        if not feats:
            continue
        order = core.order_numbers(strat, votes_by_day[d], feats)
        day_hits.append((d, daily_any50(order, draws[d], size)))

    n = len(day_hits)
    k = sum(h for _, h in day_hits)
    p_exact = binom_sf(k, n, theo)

    # --- 分半稳定性 ---
    half = n // 2
    k1 = sum(h for _, h in day_hits[:half])
    k2 = sum(h for _, h in day_hits[half:])
    r1, r2 = k1 / half, k2 / (n - half)

    # --- Monte-Carlo 零分布 (同一批真实开奖, 随机排列建池) ---
    rng = random.Random(SEED)
    drawn_list = [draws[d] for d, _ in day_hits]
    mc_counts: list[int] = []
    for _ in range(N_MC):
        cnt = 0
        for drawn in drawn_list:
            order = list(range(1, 81))
            rng.shuffle(order)
            cnt += daily_any50(order, drawn, size)
        mc_counts.append(cnt)
    mc_counts.sort()
    mc_p = sum(1 for c in mc_counts if c >= k) / N_MC
    # 24 检验最大值近似: 每轮抽 24 个相关计数太贵, 用 24 独立轮的 max 保守近似
    mc_max = [max(rng.sample(mc_counts, 24)) for _ in range(N_MC)]
    mc_max.sort()
    mc_p_max = sum(1 for c in mc_max if c >= k) / N_MC

    out = {
        "target": f"{strat}@{size}",
        "n_days": n,
        "k_any50": k,
        "obs": round(k / n, 4),
        "theo": round(theo, 4),
        "p_exact_binom": p_exact,
        "split_half": {"first": round(r1, 4), "second": round(r2, 4)},
        "mc": {
            "n_mc": N_MC,
            "p_single": mc_p,
            "p_max_of_24": mc_p_max,
            "null_mean": sum(mc_counts) / N_MC,
            "null_p99": mc_counts[int(0.99 * N_MC)],
        },
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "robustness.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
