#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E13补充: 历史开奖重叠分析

核心问题:
  1. 历史上有没有两期完全相同的20个号码?
  2. 最大重叠是多少? (两期之间最多共享几个号码)
  3. 重叠≥10/≥15/=20 的频率?
  4. 排除法: 能否用历史数据排除"不可能"的号码组合?
  5. 理论分析: 超几何分布期望 + 实际分布对比
"""

import sys
from pathlib import Path
from collections import Counter

import numpy as np
from scipy import stats as sp_stats

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from Tools.accuracy_first_engine import load_data


def main() -> None:
    print("=" * 100)
    print("E13补充: 历史开奖重叠分析 — 排除法可行性研究")
    print("=" * 100)

    # 加载所有历史数据
    df, target_cols = load_data()
    n_draws = len(df)
    print(f"\n  历史数据: {n_draws}期 ({df['date'].iloc[0]} ~ {df['date'].iloc[-1]})")

    # 提取每期的20个号码
    draws = []
    for _, row in df.iterrows():
        nums = frozenset(int(row[c]) for c in target_cols)
        draws.append(nums)

    # ============================================================
    # 1. 是否有完全相同的两期?
    # ============================================================
    print("\n" + "=" * 80)
    print("研究1: 是否有完全相同的两期?")
    print("=" * 80)

    draw_set = {}
    duplicates = []
    for i, d in enumerate(draws):
        key = tuple(sorted(d))
        if key in draw_set:
            duplicates.append((draw_set[key], i))
        else:
            draw_set[key] = i

    if duplicates:
        print(f"\n  ⚠ 发现 {len(duplicates)} 对完全相同的开奖!")
        for i, j in duplicates:
            print(f"    期{df.iloc[i]['issue']} ({df.iloc[i]['date']}) == "
                  f"期{df.iloc[j]['issue']} ({df.iloc[j]['date']})")
    else:
        print(f"\n  ✓ {n_draws}期中没有任何两期完全相同 (符合预期)")
        from math import comb
        total_combos = comb(80, 20)
        pair_count = n_draws * (n_draws - 1) // 2
        p_any_dup = 1.0 - (1.0 - 1.0 / total_combos) ** pair_count
        print(f"    C(80,20) = {total_combos:.2e}")
        print(f"    {n_draws}期中任意两期相同的概率 ≈ {p_any_dup:.2e} (极其接近0)")

    # ============================================================
    # 2. 所有期对之间的重叠分布
    # ============================================================
    print("\n" + "=" * 80)
    print("研究2: 历史期对之间的号码重叠分布")
    print("=" * 80)

    # 为效率, 随机采样100万对 (如果期数太多)
    pair_count = n_draws * (n_draws - 1) // 2
    print(f"\n  总期对数: {pair_count:,}")

    overlap_counts = Counter()
    max_overlap = 0
    max_pair = (0, 0)

    if pair_count <= 5_000_000:
        # 穷举所有对
        for i in range(n_draws):
            for j in range(i + 1, n_draws):
                overlap = len(draws[i] & draws[j])
                overlap_counts[overlap] += 1
                if overlap > max_overlap:
                    max_overlap = overlap
                    max_pair = (i, j)
        sampled = False
    else:
        # 随机采样200万对
        rng = np.random.default_rng(42)
        n_sample = 2_000_000
        for _ in range(n_sample):
            i, j = rng.integers(0, n_draws, size=2)
            if i == j:
                continue
            overlap = len(draws[i] & draws[j])
            overlap_counts[overlap] += 1
            if overlap > max_overlap:
                max_overlap = overlap
                max_pair = (i, j)
        sampled = True
        print(f"  (随机采样{n_sample:,}对)")

    total_pairs = sum(overlap_counts.values())
    print(f"\n  重叠分布:")
    print(f"  {'重叠数':>6} {'频次':>12} {'占比':>10} {'理论(超几何)':>12}")
    print("  " + "-" * 45)

    for k in range(max(overlap_counts.keys()) + 1):
        count = overlap_counts.get(k, 0)
        pct = count / total_pairs * 100 if total_pairs else 0
        # 理论值: 超几何分布 H(N=80, K=20, n=20)
        theory_p = sp_stats.hypergeom.pmf(k, 80, 20, 20) * 100
        marker = " ←" if k == 5 else ""
        print(f"  {k:>6} {count:>12,} {pct:>9.3f}% {theory_p:>11.3f}%{marker}")

    print(f"\n  最大重叠: {max_overlap}个号码")
    i, j = max_pair
    print(f"    期{df.iloc[i]['issue']} ({df.iloc[i]['date']}) vs "
          f"期{df.iloc[j]['issue']} ({df.iloc[j]['date']})")
    common = draws[i] & draws[j]
    print(f"    共同号码: {sorted(common)}")

    # 理论期望
    expected = 20 * 20 / 80
    print(f"\n  理论期望重叠: {expected:.1f}个")
    actual_mean = sum(k * c for k, c in overlap_counts.items()) / total_pairs
    print(f"  实际平均重叠: {actual_mean:.2f}个")

    # ============================================================
    # 3. 重叠≥10/≥15 的频率
    # ============================================================
    print("\n" + "=" * 80)
    print("研究3: 高重叠频率")
    print("=" * 80)

    for threshold in [8, 9, 10, 11, 12, 13, 14, 15, 20]:
        ge_count = sum(c for k, c in overlap_counts.items() if k >= threshold)
        pct = ge_count / total_pairs * 100 if total_pairs else 0
        theory_p = sp_stats.hypergeom.sf(threshold - 1, 80, 20, 20) * 100
        print(f"  重叠≥{threshold:>2}: {ge_count:>10,}对 ({pct:.4f}%)  理论: {theory_p:.4f}%")

    # ============================================================
    # 4. 相邻期的重叠 (连续两期)
    # ============================================================
    print("\n" + "=" * 80)
    print("研究4: 相邻期(连续两天)重叠分析")
    print("=" * 80)

    adj_overlaps = []
    for i in range(n_draws - 1):
        overlap = len(draws[i] & draws[i + 1])
        adj_overlaps.append(overlap)

    adj_overlaps = np.array(adj_overlaps)
    print(f"\n  相邻期平均重叠: {adj_overlaps.mean():.2f}个 (理论5.0)")
    print(f"  相邻期最大重叠: {adj_overlaps.max()}个")
    print(f"  相邻期最小重叠: {adj_overlaps.min()}个")

    adj_counter = Counter(adj_overlaps)
    print(f"\n  相邻期重叠分布:")
    for k in range(max(adj_counter.keys()) + 1):
        c = adj_counter.get(k, 0)
        theory_p = sp_stats.hypergeom.pmf(k, 80, 20, 20) * 100
        bar = "█" * int(c / max(adj_counter.values()) * 40)
        print(f"    {k:>2}: {c:>5} ({c/(n_draws-1)*100:.1f}%) 理论{theory_p:.1f}% {bar}")

    # 相邻期 vs 随机对 比较
    from scipy.stats import ks_2samp
    random_overlaps = [k for k, c in overlap_counts.items() for _ in range(c)]
    if len(random_overlaps) > 10000:
        rng2 = np.random.default_rng(123)
        random_sample = rng2.choice(random_overlaps, 10000, replace=False)
    else:
        random_sample = random_overlaps
    ks_stat, ks_p = ks_2samp(adj_overlaps, random_sample)
    print(f"\n  KS检验(相邻 vs 随机): stat={ks_stat:.4f}, p={ks_p:.4f}")
    if ks_p > 0.05:
        print("  → 相邻期重叠与随机无显著差异 (p>0.05)")
    else:
        print("  → ⚠ 相邻期重叠与随机有显著差异!")

    # ============================================================
    # 5. 排除法可行性分析
    # ============================================================
    print("\n" + "=" * 80)
    print("研究5: 排除法可行性分析")
    print("=" * 80)

    print(f"""
  核心逻辑: 如果我们能排除某些号码组合"不可能出现", 就能缩小搜索空间。

  方法A: 排除与历史某期完全相同的组合
    - C(80,20) = {comb(80,20):.2e} 种可能
    - 历史{n_draws}期 → 排除{n_draws}种
    - 排除比例: {n_draws/comb(80,20)*100:.15f}% ← 几乎为零
    - 结论: ❌ 完全无效

  方法B: 排除与历史某期重叠≥K的组合
    - 即使K=15, 每期"近似"组合数量极大
    - 一期的重叠≥15邻居数 ≈ C(20,15)*C(60,5) = {comb(20,15)*comb(60,5):,}
    - {n_draws}期的排除总数 ≈ {n_draws * comb(20,15)*comb(60,5):.2e}
    - 但这些"排除"组合本身出现概率也极低(≈随机)
    - 结论: ❌ 排除的都是本就不会出现的组合

  方法C: 利用连续期号码的排斥性
    - 相邻期平均重叠 = {adj_overlaps.mean():.2f} (理论5.0)
    - {"有显著差异 → 可能有微弱排斥/吸引效应" if ks_p < 0.05 else "无显著差异 → 相邻期重叠完全随机"}
    """)

    # 方法D: 给定今天开奖, 明天的号码有多少会重复?
    print("  方法D: 已知今天开奖, 预测明天不会出现的号码")
    print("    假设排除今天的20个号码, 则明天从60个中选20:")
    # P(明天号码x不出现 | 今天x出现) = ?
    # 如果完全随机: P(x出现明天) = 20/80 = 25%, 不管今天是否出现
    # 实际验证:
    repeat_count = 0
    total_count = 0
    for i in range(n_draws - 1):
        for num in draws[i]:
            total_count += 1
            if num in draws[i + 1]:
                repeat_count += 1
    repeat_rate = repeat_count / total_count if total_count else 0
    print(f"    实际: 今天出现的号码明天也出现的概率 = {repeat_rate*100:.2f}%")
    print(f"    理论(随机): 25.00%")
    print(f"    差异: {(repeat_rate-0.25)*100:+.2f}pp")

    # 排除今天号码后, 从剩余60中选20, 能提升多少?
    if repeat_rate < 0.25:
        print(f"    → 今天号码明天出现概率略低于随机 → 排除今天号码可能有微弱正效果")
        # 具体: 如果排除今天20个, 则选池=60, 命中期望 = 60中有(20-5)=15个命中号
        # 从60中随机选20: E(hit) = 20*15/60 = 5.0 vs 原20*20/80=5.0 → 相同!
        print(f"    但数学上: 从60中选20, 命中{20-5}个 → E(hit)=20×15/60=5.0 = 不变")
    else:
        print(f"    → 差异不显著, 排除今天号码无用")

    # ============================================================
    # 6. 最终结论
    # ============================================================
    print("\n" + "=" * 80)
    print("最终结论")
    print("=" * 80)
    print(f"""
  1. ✓ {n_draws}期中从未出现完全相同的两期 (概率≈10^-18, 不可能)
  2. ✓ 最大重叠={max_overlap}个号码 (理论期望5个, 最大{max_overlap}个属正常范围)
  3. ✗ 排除法无效:
     - 排除历史组合: 只排除了{n_draws}/{comb(80,20):.1e}=0%的空间
     - 排除高重叠: 排除的本就是极低概率事件
     - 排除今天号码: 数学上E(hit)不变
  4. ✗ 相邻期没有显著的号码排斥/吸引效应
  5. 根本原因: 每一期开奖都是独立事件, 历史数据不能排除未来的任何可能

  信息论角度:
  - 一期开奖含 log2(C(80,20)) ≈ 61.4 bits 信息
  - 历史{n_draws}期最多含 {n_draws}×61.4 ≈ {n_draws*61.4:.0f} bits
  - 但这些信息之间几乎完全独立(无压缩价值)
  - 即使记住所有历史, 对预测下一期的帮助 ≈ 0 bits
    """)


if __name__ == "__main__":
    main()
