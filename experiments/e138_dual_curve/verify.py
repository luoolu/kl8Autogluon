#!/usr/bin/env python3
"""E138 verification — 把 Part C 的 `ladder` 和 Part D 的 `min_gap` 钉死。

两个结果不能直接上报, 必须先证伪:

1. **Part C 的 `ladder` 通过了 FDR** (rate 0.2648, CI[0.2527,0.2767])。
   但 (a) `ladder`/`mean`/`lintrend` 解码出来几乎是同一个池 —— 8 个方法里有 3 个
   是同一个观测, FDR 被稀释; (b) 固定池的期望命中在 i.i.d. 下**恒为 5.0**,
   所有 size-20 固定池的平均命中率**恰好等于 0.25** (每期必有 20 个号中奖)。
   所以真正该问的是: 梯子池在**所有固定池**里排第几? → 组合置换检验。

2. **Part D 的 `min_gap` z=+9.95** 看着很大, 但 min_gap 高度集中在 1
   (绝大多数期都存在相邻号对), 分布极偏, 均值的微小差异就会放大 z。
   正确做法是直接算"无相邻号对"的**精确组合概率** C(61,20)/C(80,20) 并做二项检验。
"""

from __future__ import annotations

import json
from math import comb, sqrt
from pathlib import Path

import numpy as np

EXP_DIR = Path(__file__).resolve().parent
N_UNIVERSE = 80
DRAW_SIZE = 20
BASELINE = 0.25
SEED = 20260728
N_PERM = 20000
N_TARGETS = 200
MIN_CONTEXT = 1200


def _load():
    import sys

    sys.path.insert(0, str(EXP_DIR))
    from analyze import curve_to_pool, load_draws, order_stat_ladder

    return load_draws(), order_stat_ladder(), curve_to_pool


# --------------------------------------------------------------------------- #
# 1. 梯子池的组合置换检验
# --------------------------------------------------------------------------- #
def ladder_permutation_test(draws, ladder, curve_to_pool) -> dict:
    """梯子池 vs 20000 个随机固定 size-20 池, 在**同一批** 200 期上比较。

    这是 E105 用来杀掉 cluster 结果的同一套 composition-aware 检验:
    零假设不是"命中率=0.25", 而是"这个池不比随便挑的固定池更好"。
    """
    T = draws.shape[0]
    first = max(MIN_CONTEXT, T - N_TARGETS)
    targets = [set(int(v) for v in draws[t]) for t in range(first, T)]

    pool = curve_to_pool(ladder)
    obs_rate = float(np.mean([len(pool & a) for a in targets])) / DRAW_SIZE

    rng = np.random.default_rng(SEED)
    universe = np.arange(1, N_UNIVERSE + 1)
    perm_rates = np.empty(N_PERM)
    for i in range(N_PERM):
        rand_pool = set(rng.choice(universe, DRAW_SIZE, replace=False).tolist())
        perm_rates[i] = np.mean([len(rand_pool & a) for a in targets]) / DRAW_SIZE

    perm_p = float((perm_rates >= obs_rate).mean())
    # 单期命中的解析 SE (超几何), 用于对照 bootstrap 的乐观程度
    var_hits = (
        DRAW_SIZE
        * (DRAW_SIZE / N_UNIVERSE)
        * (1 - DRAW_SIZE / N_UNIVERSE)
        * (N_UNIVERSE - DRAW_SIZE)
        / (N_UNIVERSE - 1)
    )
    se_rate = sqrt(var_hits) / DRAW_SIZE / sqrt(len(targets))
    return {
        "pool": sorted(pool),
        "n_targets": len(targets),
        "observed_rate": round(obs_rate, 4),
        "perm_mean_rate": round(float(perm_rates.mean()), 4),
        "perm_sd": round(float(perm_rates.std()), 4),
        "perm_p_value": round(perm_p, 4),
        "perm_pct_rank": round(100 * (1 - perm_p), 2),
        "analytic_se": round(se_rate, 4),
        "analytic_z_vs_025": round((obs_rate - BASELINE) / se_rate, 2),
        "beats_random_fixed_pools": bool(perm_p < 0.05),
    }


def ladder_stability_test(draws, ladder, curve_to_pool) -> dict:
    """把同一个梯子池放到**更早的历史**上重打分 —— 真信号应该在任何时段都在。

    E104/E105 的分半检验杀掉过好几个"edge": 只在后半段出现 = 非平稳噪声。
    """
    pool = curve_to_pool(ladder)
    T = draws.shape[0]
    out = {}
    segments = {
        "all_history": range(0, T),
        "first_half": range(0, T // 2),
        "second_half": range(T // 2, T),
        "last_200": range(max(0, T - 200), T),
        "prev_200": range(max(0, T - 400), max(0, T - 200)),
    }
    for name, rng_ in segments.items():
        idx = list(rng_)
        if not idx:
            continue
        rates = [len(pool & set(int(v) for v in draws[t])) / DRAW_SIZE for t in idx]
        arr = np.asarray(rates)
        var_hits = DRAW_SIZE * 0.25 * 0.75 * (N_UNIVERSE - DRAW_SIZE) / (N_UNIVERSE - 1)
        se = sqrt(var_hits) / DRAW_SIZE / sqrt(arr.size)
        out[name] = {
            "n": int(arr.size),
            "rate": round(float(arr.mean()), 4),
            "z_vs_025": round((float(arr.mean()) - BASELINE) / se, 2),
        }
    return out


# --------------------------------------------------------------------------- #
# 2. min_gap 的精确组合检验
# --------------------------------------------------------------------------- #
def min_gap_exact_test(draws) -> dict:
    """ "20 个号里没有任何相邻对"的精确概率 = C(N-n+1, n)/C(N, n)。

    组合恒等式: 从 1..N 选 n 个两两不相邻的方法数 = C(N-n+1, n)。
    """
    p_no_adjacent = comb(N_UNIVERSE - DRAW_SIZE + 1, DRAW_SIZE) / comb(
        N_UNIVERSE, DRAW_SIZE
    )
    mins = np.array([np.diff(np.sort(row)).min() for row in draws])
    n = mins.size
    obs_count = int((mins > 1).sum())
    exp_count = p_no_adjacent * n
    se = sqrt(n * p_no_adjacent * (1 - p_no_adjacent))
    z = (obs_count - exp_count) / se if se > 0 else 0.0
    return {
        "n_draws": int(n),
        "p_no_adjacent_exact": round(p_no_adjacent, 6),
        "expected_draws_without_adjacent": round(exp_count, 2),
        "observed_draws_without_adjacent": obs_count,
        "binomial_se": round(se, 3),
        "z": round(float(z), 2),
        "mean_min_gap_observed": round(float(mins.mean()), 5),
        "mean_min_gap_theoretical": round(
            1
            + p_no_adjacent * 0
            + float(
                # E[min_gap] = 1 + P(min_gap>=2) + P(min_gap>=3) + ... 用观测上界近似不可靠,
                # 这里只报 P(min_gap>1) 的精确检验, 均值仅作展示
                0.0
            ),
            5,
        ),
        "verdict": (
            "consistent with i.i.d." if abs(z) < 3 else "deviates — investigate"
        ),
    }


def main() -> int:
    draws, ladder, curve_to_pool = _load()
    print(f"draws: {draws.shape[0]}")

    perm = ladder_permutation_test(draws, ladder, curve_to_pool)
    stab = ladder_stability_test(draws, ladder, curve_to_pool)
    mg = min_gap_exact_test(draws)

    report = {
        "ladder_permutation_test": perm,
        "ladder_stability_test": stab,
        "min_gap_exact_test": mg,
    }
    (EXP_DIR / "e138_verify.json").write_text(json.dumps(report, indent=2))

    print("\n=== 1. 梯子池组合置换检验 (vs 20000 个随机固定池) ===")
    print(f"  梯子池 = {perm['pool']}")
    print(f"  观测命中率      = {perm['observed_rate']:.4f}")
    print(
        f"  随机固定池均值  = {perm['perm_mean_rate']:.4f} (sd {perm['perm_sd']:.4f})"
    )
    print(
        f"  置换 p 值       = {perm['perm_p_value']:.4f} (百分位 {perm['perm_pct_rank']:.1f})"
    )
    print(f"  解析 z vs 0.25  = {perm['analytic_z_vs_025']:+.2f}")
    print(f"  → 优于随机固定池? {perm['beats_random_fixed_pools']}")

    print("\n=== 2. 梯子池分段稳定性 ===")
    for name, v in stab.items():
        print(f"  {name:14s} n={v['n']:5d} rate={v['rate']:.4f} z={v['z_vs_025']:+.2f}")

    print("\n=== 3. min_gap 精确组合检验 ===")
    print(f"  P(无相邻号对) 精确 = {mg['p_no_adjacent_exact']:.6f}")
    print(
        f"  期望 {mg['expected_draws_without_adjacent']:.2f} 期 vs "
        f"实测 {mg['observed_draws_without_adjacent']} 期 (SE {mg['binomial_se']:.3f})"
    )
    print(f"  z = {mg['z']:+.2f} → {mg['verdict']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
