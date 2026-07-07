"""E117 附加: '首出球(pos1)号码次日再出 27.08%' 信号的严格复核.

主分析中 6 个桶只有 pos1 的 CI 勉强不含 25%（下界 25.18%），
这属于多重比较后的边缘结果, 必须用更严格的方法复核:

  T1 多重比较校正: 6 个桶的 Bonferroni / 最小 p 值置换检验。
  T2 组内置换零分布: 每天从当日 20 个出球号码中随机取 1 个位置,
     计算其次日命中率, 重复 10000 次 → pos1 实测值的置换 p 值。
  T3 时间稳定性: 前半期 vs 后半期分裂验证; 按年份分组。
  T4 如果信号真实: 折算成"选10中10"的提升幅度是多少。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

BASE = Path(__file__).parent
OUT = BASE / "e117_results" / "pos1_deep_dive.md"
RNG = np.random.default_rng(42)


def load() -> np.ndarray:
    df = (
        pd.read_csv(BASE / "draw_order.csv").sort_values("issue").reset_index(drop=True)
    )
    bad = [2023179, 2024295, 2025037]
    df = df[~df["issue"].isin(bad)].reset_index(drop=True)
    return df[[f"pos_{i}" for i in range(1, 21)]].values, df["issue"].values


def main() -> None:
    arr, issues = load()
    T = len(arr) - 1
    next_sets = [set(arr[t + 1]) for t in range(T)]
    hit_pos1 = np.array([arr[t][0] in next_sets[t] for t in range(T)])
    obs = hit_pos1.mean()
    lines = [
        "# E117 pos1 信号严格复核\n",
        f"- 实测: 首出球号码次日再出 {hit_pos1.sum()}/{T} = {obs:.4%}",
    ]

    # T1: binomial exact p (two-sided) + Bonferroni for 6 buckets
    p_binom = stats.binomtest(int(hit_pos1.sum()), T, 0.25).pvalue
    lines.append("\n### T1 精确二项检验 + 多重比较\n")
    lines.append(
        f"- 双侧二项 p = {p_binom:.4f}; Bonferroni×6 桶 → p_adj = {min(1.0, p_binom * 6):.4f}"
    )

    # T2: permutation null — random position instead of pos1, same days
    hits_all = np.array(
        [[arr[t][j] in next_sets[t] for j in range(20)] for t in range(T)]
    )
    n_perm = 10000
    perm_rates = np.empty(n_perm)
    for i in range(n_perm):
        cols = RNG.integers(0, 20, size=T)
        perm_rates[i] = hits_all[np.arange(T), cols].mean()
    p_perm = (perm_rates >= obs).mean()
    lines.append("\n### T2 组内置换检验（每天随机取 1 个出球位置, 10000 次）\n")
    lines.append(
        f"- 置换零分布: mean={perm_rates.mean():.4%}, sd={perm_rates.std():.4%}"
    )
    lines.append(f"- P(置换 ≥ 实测 {obs:.4%}) = {p_perm:.4f}")

    # T3: temporal stability
    lines.append("\n### T3 时间稳定性\n")
    half = T // 2
    for name, sl in [("前半期", slice(0, half)), ("后半期", slice(half, T))]:
        r = hit_pos1[sl].mean()
        n = len(hit_pos1[sl])
        pv = stats.binomtest(int(hit_pos1[sl].sum()), n, 0.25).pvalue
        lines.append(f"- {name}: {r:.4%} (n={n}, 二项 p={pv:.4f})")
    years = issues[:T] // 1000
    lines.append("- 按年份:")
    for y in np.unique(years):
        m = years == y
        r = hit_pos1[m].mean()
        lines.append(f"  - {y}: {r:.4%} (n={m.sum()})")

    # T4: even if real, impact on 选10中10
    lines.append("\n### T4 对『选10中10』的意义（即便信号为真）\n")
    lines.append(
        f"- pos1 只提供 1 个号码、命中率至多 ~27% (vs 25%)。选 10 中 10 需要 10 个号码全部命中,"
        f" 其余 9 个仍是 25% 基线 → P ≈ 0.27 × 0.25⁹ ≈ {0.27 * 0.25**9:.2e},"
        f" 与纯随机 0.25¹⁰ ≈ {0.25**10:.2e} 同数量级(仅 ×1.08)。"
    )
    lines.append("- 结论: 即使 pos1 边缘信号为真, 对『选10中10』的提升可忽略不计。")

    OUT.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
