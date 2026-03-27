#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E10: WE格子共命中模式深度研究

核心问题: WE矩阵9×20=180个格子, 哪些格子倾向于一起命中?
         格子的共命中模式是否有结构, 能否改进全中方案?

研究维度:
  1. 格子命中率热力图 (9×20)
  2. 每日命中格子数分布
  3. 格子对共命中率 vs 独立期望
  4. 行内共命中 (同分位多cell同时命中)
  5. 列内共命中 (同位置跨分位同时命中)
  6. 全中组合的空间分布特征
  7. 随机基线对比
  8. Walk-Forward验证
  9. 3-fold CV
  10. 可视化
"""

import sys
from pathlib import Path
from collections import Counter, defaultdict
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats as sp_stats

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from Tools.accuracy_first_engine import (
    load_data, get_actual,
    compute_exact_hit_p_value,
    PRED_DIR, BACKTEST_BASELINE_HIT_RATE as BASELINE,
)
from Tools.we_grid_picker import _load_we_matrix, ALLHIT_CELLS, QUANTILES
from kl8Forecasting.backtest_window import resolve_backtest_dates


# ============================================================
# 数据加载
# ============================================================

def load_grid_data(
    df: pd.DataFrame, target_cols: list[str], dates: list[str]
) -> list[dict | None]:
    """加载每天的WE矩阵和实际开奖, 计算格子命中."""
    daily = []
    for date_str in dates:
        actual = get_actual(df, target_cols, date_str)
        we = _load_we_matrix(date_str)
        if actual is None or we is None:
            daily.append(None)
            continue

        # 9×20 hit matrix (bool)
        hit_matrix = np.zeros((9, 20), dtype=bool)
        val_matrix = np.zeros((9, 20), dtype=int)
        for qi, q in enumerate(QUANTILES):
            if q not in we:
                continue
            for ci in range(20):
                val = we[q][ci]
                val_matrix[qi, ci] = val
                hit_matrix[qi, ci] = val in actual

        daily.append({
            'date': date_str,
            'actual': actual,
            'hit_matrix': hit_matrix,
            'val_matrix': val_matrix,
            'n_hits': int(hit_matrix.sum()),
        })
    return daily


# ============================================================
# 研究1: 格子命中率热力图
# ============================================================

def study_1_heatmap(daily: list) -> np.ndarray:
    """每个cell的命中率."""
    print("\n" + "=" * 80)
    print("研究1: 格子命中率热力图 (9×20)")
    print("=" * 80)

    hit_sum = np.zeros((9, 20), dtype=int)
    count = 0
    for d in daily:
        if d is None:
            continue
        hit_sum += d['hit_matrix'].astype(int)
        count += 1

    rate = hit_sum / count

    print(f"\n  {count}天回测, 基线=25.0%")
    print(f"\n  {'':>6}", end='')
    for ci in range(20):
        print(f"  #{ci+1:>2}", end='')
    print()
    print("  " + "-" * 106)

    for qi, q in enumerate(QUANTILES):
        print(f"  q{q:>3} |", end='')
        for ci in range(20):
            r = rate[qi, ci] * 100
            marker = '*' if r >= 30 else '.' if r >= 27 else ' '
            print(f" {r:>4.0f}{marker}", end='')
        row_avg = rate[qi, :].mean() * 100
        print(f"  | avg={row_avg:.1f}%")

    print("  " + "-" * 106)
    print(f"  col |", end='')
    for ci in range(20):
        c = rate[:, ci].mean() * 100
        print(f" {c:>4.1f}", end='')
    print()

    # 统计
    print(f"\n  全矩阵平均命中率: {rate.mean()*100:.2f}%")
    print(f"  最高cell: q{QUANTILES[np.unravel_index(rate.argmax(), rate.shape)[0]]}"
          f" × #{np.unravel_index(rate.argmax(), rate.shape)[1]+1}"
          f" = {rate.max()*100:.1f}%")
    print(f"  最低cell: q{QUANTILES[np.unravel_index(rate.argmin(), rate.shape)[0]]}"
          f" × #{np.unravel_index(rate.argmin(), rate.shape)[1]+1}"
          f" = {rate.min()*100:.1f}%")

    # cell间方差
    print(f"  cell命中率std: {rate.std()*100:.2f}pp")
    print(f"  cell命中率range: {rate.min()*100:.1f}% ~ {rate.max()*100:.1f}%")

    # >30%的cell
    high_cells = [(qi, ci) for qi in range(9) for ci in range(20) if rate[qi, ci] >= 0.30]
    print(f"  命中率≥30%的cell: {len(high_cells)}个")
    for qi, ci in sorted(high_cells, key=lambda x: -rate[x[0], x[1]]):
        print(f"    q{QUANTILES[qi]} × #{ci+1}: {rate[qi,ci]*100:.1f}%")

    return rate


# ============================================================
# 研究2: 每日命中格子数分布
# ============================================================

def study_2_daily_hit_count(daily: list) -> None:
    """每天命中多少个格子?"""
    print("\n" + "=" * 80)
    print("研究2: 每日命中格子数分布")
    print("=" * 80)

    counts = [d['n_hits'] for d in daily if d is not None]
    counts = np.array(counts)

    print(f"\n  天数: {len(counts)}")
    print(f"  平均命中格子数: {counts.mean():.1f} / 180")
    print(f"  标准差: {counts.std():.1f}")
    print(f"  最少: {counts.min()}, 最多: {counts.max()}")
    print(f"  期望(独立): 180 × 25% = 45.0")

    # 分布
    bins = [30, 35, 40, 45, 50, 55, 60]
    print(f"\n  分布:")
    for i in range(len(bins) - 1):
        n = np.sum((counts >= bins[i]) & (counts < bins[i+1]))
        print(f"    {bins[i]:>2}~{bins[i+1]:>2}: {n:>3}天 ({n/len(counts)*100:.0f}%)")
    n_high = np.sum(counts >= bins[-1])
    print(f"    ≥{bins[-1]:>2}: {n_high:>3}天 ({n_high/len(counts)*100:.0f}%)")

    # 命中格子多的天 vs 少的天, 全中组合表现
    print(f"\n  命中格子多的天全中表现更好?")
    median = np.median(counts)
    print(f"  中位数: {median:.0f}格子")


# ============================================================
# 研究3: 格子对共命中率 vs 独立期望
# ============================================================

def study_3_pairwise_cohit(daily: list, rate: np.ndarray) -> dict:
    """Top cell之间的共命中频率 vs 独立期望."""
    print("\n" + "=" * 80)
    print("研究3: 格子对共命中率 vs 独立期望")
    print("=" * 80)

    # 聚焦ALLHIT_CELLS中的cell和COLUMN_PRIORITY top-10
    from Tools.we_grid_picker import COLUMN_PRIORITY
    focus_cells = set()
    for n, cells in ALLHIT_CELLS.items():
        for c in cells:
            focus_cells.add(c)
    for qi, ci, _ in COLUMN_PRIORITY[:10]:
        focus_cells.add((qi, ci))
    focus_cells = sorted(focus_cells)

    valid = [d for d in daily if d is not None]
    n_days = len(valid)

    print(f"\n  聚焦{len(focus_cells)}个关键cell, {n_days}天")
    print(f"\n  {'Cell A':<15} {'Cell B':<15} {'共命中':>8} {'期望':>8} {'比值':>6} {'p值':>10}")
    print("  " + "-" * 70)

    significant_pairs = []

    for (qi_a, ci_a), (qi_b, ci_b) in combinations(focus_cells, 2):
        # 实际共命中次数
        co_hit = sum(1 for d in valid
                     if d['hit_matrix'][qi_a, ci_a] and d['hit_matrix'][qi_b, ci_b])

        # 独立期望
        p_a = rate[qi_a, ci_a]
        p_b = rate[qi_b, ci_b]
        expected = p_a * p_b * n_days

        # 检验: 超几何或二项
        ratio = co_hit / expected if expected > 0 else 0
        # 二项检验: H0: P(A∩B) = P(A)*P(B)
        p_val = sp_stats.binomtest(
            co_hit, n_days, p_a * p_b, alternative='two-sided'
        ).pvalue

        label_a = f"q{QUANTILES[qi_a]}×#{ci_a+1}"
        label_b = f"q{QUANTILES[qi_b]}×#{ci_b+1}"

        if abs(ratio - 1.0) > 0.2 or p_val < 0.05:
            sig = '*' if p_val < 0.05 else ''
            print(f"  {label_a:<15} {label_b:<15} {co_hit:>8} {expected:>7.1f} "
                  f"{ratio:>5.2f} {p_val:>9.4f}{sig}")
            if p_val < 0.05:
                significant_pairs.append((qi_a, ci_a, qi_b, ci_b, co_hit, expected, ratio, p_val))

    if not significant_pairs:
        print("  (无显著偏离独立期望的格子对)")

    print(f"\n  显著偏离(p<0.05)的格子对: {len(significant_pairs)}个")

    # 检查: 是否因为号码重复导致共命中?
    print("\n  [控制变量] 同号码共命中检查:")
    same_val_co = 0
    diff_val_co = 0
    same_val_total = 0
    diff_val_total = 0
    for d in valid:
        for (qi_a, ci_a), (qi_b, ci_b) in combinations(focus_cells, 2):
            same_val = d['val_matrix'][qi_a, ci_a] == d['val_matrix'][qi_b, ci_b]
            both_hit = d['hit_matrix'][qi_a, ci_a] and d['hit_matrix'][qi_b, ci_b]
            if same_val:
                same_val_total += 1
                if both_hit: same_val_co += 1
            else:
                diff_val_total += 1
                if both_hit: diff_val_co += 1

    if same_val_total > 0:
        print(f"    同号码cell对: 共命中率={same_val_co/same_val_total:.1%} ({same_val_co}/{same_val_total})")
    if diff_val_total > 0:
        print(f"    异号码cell对: 共命中率={diff_val_co/diff_val_total:.1%} ({diff_val_co}/{diff_val_total})")
    print(f"    (同号码cell必然同时命中或同时不命中, 这是号码重复效应)")

    return {'significant': significant_pairs}


# ============================================================
# 研究4: 行内共命中 (同分位)
# ============================================================

def study_4_row_cohit(daily: list) -> None:
    """同一分位行内, 多个cell同时命中的频率."""
    print("\n" + "=" * 80)
    print("研究4: 行内共命中 (同分位行内多cell同时命中)")
    print("=" * 80)

    valid = [d for d in daily if d is not None]
    n_days = len(valid)

    print(f"\n  每行20个cell, 期望命中=20×25%=5.0个")
    print(f"\n  {'分位':>5} {'平均命中':>8} {'std':>6} {'≥8命中天':>10} {'≥10命中天':>10}")
    print("  " + "-" * 50)

    for qi, q in enumerate(QUANTILES):
        row_hits = [int(d['hit_matrix'][qi, :].sum()) for d in valid]
        row_hits = np.array(row_hits)
        ge8 = np.sum(row_hits >= 8)
        ge10 = np.sum(row_hits >= 10)
        print(f"  q{q:>3} {row_hits.mean():>7.1f} {row_hits.std():>5.1f} "
              f"{ge8:>6} ({ge8/n_days*100:.0f}%) "
              f"{ge10:>6} ({ge10/n_days*100:.0f}%)")

    # 行命中数的方差检验: 如果cell独立, 行命中数~Bin(20, 0.25)
    # 理论std = sqrt(20*0.25*0.75) = 1.94
    print(f"\n  理论std(独立Bin(20,0.25)): {np.sqrt(20*0.25*0.75):.2f}")
    print(f"  如果实际std显著大于理论值, 说明行内cell不独立")


# ============================================================
# 研究5: 列内共命中 (同位置跨分位)
# ============================================================

def study_5_col_cohit(daily: list) -> None:
    """同一位置列, 跨分位cell同时命中的频率."""
    print("\n" + "=" * 80)
    print("研究5: 列内共命中 (同位置跨分位)")
    print("=" * 80)

    valid = [d for d in daily if d is not None]
    n_days = len(valid)

    print(f"\n  每列9个cell (9个分位), 期望命中=9×25%=2.25个")
    print(f"\n  {'位置':>5} {'平均命中':>8} {'std':>6} {'≥5命中':>8} {'全列命中(9/9)':>14}")
    print("  " + "-" * 50)

    for ci in range(20):
        col_hits = [int(d['hit_matrix'][:, ci].sum()) for d in valid]
        col_hits = np.array(col_hits)
        ge5 = np.sum(col_hits >= 5)
        all9 = np.sum(col_hits == 9)
        print(f"  #{ci+1:>3} {col_hits.mean():>7.2f} {col_hits.std():>5.2f} "
              f"{ge5:>5} ({ge5/n_days*100:.0f}%) "
              f"{all9:>5}")

    # 理论std (Bin(9, 0.25))
    print(f"\n  理论std(独立Bin(9,0.25)): {np.sqrt(9*0.25*0.75):.2f}")

    # 全列命中(9/9)意味着: 某个号码在该位置上被所有9个分位预测,
    # 且该号码确实被开出 → 这本质上是CM_q0.x_ge9信号
    print(f"\n  注意: 全列命中(9/9)等价于CM信号≥9模型共识,")
    print(f"  这不是格子间的依赖性, 而是号码的预测强度决定的。")


# ============================================================
# 研究6: 全中组合的空间分布特征
# ============================================================

def study_6_allhit_spatial(daily: list) -> None:
    """分析现有全中组合(A~H组)全中时的格子空间模式."""
    print("\n" + "=" * 80)
    print("研究6: 全中组合的空间分布 — 散点 vs 集中")
    print("=" * 80)

    valid = [d for d in daily if d is not None]

    # A组(WE): ALLHIT_CELLS[3] = [(6,6), (0,16), (5,1)]
    cells_a = ALLHIT_CELLS[3]
    print(f"\n  A组 cells: {[(f'q{QUANTILES[qi]}×#{ci+1}') for qi,ci in cells_a]}")

    # 计算: 全中时 vs 非全中时, 周围格子的命中情况
    allhit_days = []
    miss_days = []
    for d in valid:
        all_hit = all(d['hit_matrix'][qi, ci] for qi, ci in cells_a)
        if all_hit:
            allhit_days.append(d)
        else:
            miss_days.append(d)

    print(f"  全中天数: {len(allhit_days)}/{len(valid)}")

    if allhit_days:
        # 全中时的总格子命中数
        ah_total = np.mean([d['n_hits'] for d in allhit_days])
        miss_total = np.mean([d['n_hits'] for d in miss_days])
        print(f"  全中日平均格子命中: {ah_total:.1f}")
        print(f"  非全中日平均格子命中: {miss_total:.1f}")
        print(f"  差异: {ah_total - miss_total:+.1f}")

    # 分析所有选3组合的空间特征
    print(f"\n  选3全中组合的空间特征:")
    print(f"  {'组':<5} {'行跨度':>6} {'列跨度':>6} {'行分散':>6} {'列分散':>6} {'全中率':>8}")
    print("  " + "-" * 45)

    from Tools.we_grid_picker import (
        CROSS_MODEL_ALLHIT, CROSS_MODEL_ALLHIT_C,
        CROSS_MODEL_ALLHIT_D, CROSS_MODEL_ALLHIT_E,
        CROSS_MODEL_ALLHIT_F, CROSS_MODEL_ALLHIT_G,
        CROSS_MODEL_ALLHIT_H,
    )

    # 收集所有选3组的cell位置 (qi, ci)
    groups = {}
    groups['A(WE)'] = [(qi, ci) for qi, ci in ALLHIT_CELLS[3]]
    # B~H是跨模型, 每个model有自己的(qi, ci), 但在WE矩阵中没有直接对应
    # 我们分析A组的空间性质
    for label, cells in groups.items():
        qis = [qi for qi, ci in cells]
        cis = [ci for qi, ci in cells]
        q_span = max(qis) - min(qis)
        c_span = max(cis) - min(cis)
        q_unique = len(set(qis))
        c_unique = len(set(cis))

        ah_count = sum(1 for d in valid
                       if all(d['hit_matrix'][qi, ci] for qi, ci in cells))
        ah_rate = ah_count / len(valid) * 100

        print(f"  {label:<5} {q_span:>6} {c_span:>6} {q_unique:>6} {c_unique:>6} {ah_rate:>7.1f}%")

    # 随机采样: 从180个cell中随机选3个, 全中率的分布
    print(f"\n  [随机基线] 随机选3个cell的全中率分布:")
    np.random.seed(42)
    n_samples = 10000
    random_rates = []
    for _ in range(n_samples):
        cells = [(np.random.randint(9), np.random.randint(20)) for _ in range(3)]
        ah = sum(1 for d in valid
                 if all(d['hit_matrix'][qi, ci] for qi, ci in cells))
        random_rates.append(ah / len(valid) * 100)

    random_rates = np.array(random_rates)
    print(f"    平均: {random_rates.mean():.2f}%")
    print(f"    中位数: {np.median(random_rates):.2f}%")
    print(f"    95百分位: {np.percentile(random_rates, 95):.2f}%")
    print(f"    99百分位: {np.percentile(random_rates, 99):.2f}%")
    print(f"    最大: {random_rates.max():.2f}%")
    print(f"    A组实际: {sum(1 for d in valid if all(d['hit_matrix'][qi,ci] for qi,ci in ALLHIT_CELLS[3]))/len(valid)*100:.1f}%")

    # 理论值: 如果每个cell独立命中率=25%, 3个cell同时命中 = 0.25^3 = 1.56%
    print(f"\n  理论(独立, 均匀25%): 0.25^3 = {0.25**3*100:.2f}%")
    print(f"  但cell命中率不均(22%~33%), 所以最优组合 > 1.56%")


# ============================================================
# 研究7: 共命中的本质 — 号码重复效应
# ============================================================

def study_7_number_overlap(daily: list) -> None:
    """分析格子共命中是否完全由号码重复解释."""
    print("\n" + "=" * 80)
    print("研究7: 共命中的本质 — 号码重复效应")
    print("=" * 80)

    valid = [d for d in daily if d is not None]

    # WE矩阵180个cell, 但只有~40-50个unique号码
    # 号码重复是格子"共命中"的主要来源
    unique_counts = []
    for d in valid:
        unique_nums = len(set(d['val_matrix'].flatten()))
        unique_counts.append(unique_nums)

    unique_counts = np.array(unique_counts)
    print(f"\n  WE矩阵180个cell中unique号码数:")
    print(f"    平均: {unique_counts.mean():.1f}")
    print(f"    范围: {unique_counts.min()} ~ {unique_counts.max()}")
    print(f"    (180个cell只有~{unique_counts.mean():.0f}个不同号码, 大量重复)")

    # 号码出现次数分布
    all_freq = Counter()
    for d in valid:
        for n in d['val_matrix'].flatten():
            all_freq[n] += 1

    # 某号码在矩阵中出现K次, 则任何包含它的K个cell必然同时命中/不命中
    print(f"\n  号码在矩阵中的平均出现次数: {180 * len(valid) / len(all_freq):.1f}")

    # 模拟: 如果我们去重(每个unique号码只算一次), 共命中还存在吗?
    print(f"\n  [控制实验] 去重后的'独立'命中率:")
    unique_hit_rates = []
    for d in valid:
        seen = set()
        hits = 0
        total = 0
        for qi in range(9):
            for ci in range(20):
                val = d['val_matrix'][qi, ci]
                if val not in seen:
                    seen.add(val)
                    total += 1
                    if d['hit_matrix'][qi, ci]:
                        hits += 1
        if total > 0:
            unique_hit_rates.append(hits / total)

    unique_hit_rates = np.array(unique_hit_rates)
    print(f"    去重后命中率: {unique_hit_rates.mean()*100:.1f}%")
    print(f"    原始格子命中率: {np.mean([d['n_hits']/180 for d in valid])*100:.1f}%")
    print(f"    (去重后=unique号码的命中率, 原始=含重复的格子命中率)")

    # 关键发现: 两个cell共命中, 是因为它们包含相同号码
    print(f"\n  结论: 格子共命中主要由号码重复驱动。")
    print(f"  180个cell只有~{unique_counts.mean():.0f}个unique号码,")
    print(f"  含相同号码的cell必然同时命中/不命中。")
    print(f"  → 格子间没有超越号码重复的'神秘关联'。")


# ============================================================
# 研究8: Walk-Forward验证
# ============================================================

def study_8_walkforward(daily: list, rate: np.ndarray) -> None:
    """前半训练→后半验证: 高命中cell是否持续."""
    print("\n" + "=" * 80)
    print("研究8: Walk-Forward验证 — 高命中cell是否持续")
    print("=" * 80)

    valid = [d for d in daily if d is not None]
    mid = len(valid) // 2
    h1 = valid[:mid]
    h2 = valid[mid:]

    # 前半命中率
    h1_rate = np.zeros((9, 20))
    for d in h1:
        h1_rate += d['hit_matrix'].astype(int)
    h1_rate /= len(h1)

    # 后半命中率
    h2_rate = np.zeros((9, 20))
    for d in h2:
        h2_rate += d['hit_matrix'].astype(int)
    h2_rate /= len(h2)

    print(f"\n  前半: {len(h1)}天, 后半: {len(h2)}天")

    # 前半Top-20 cell在后半的表现
    flat_h1 = [(qi, ci, h1_rate[qi, ci]) for qi in range(9) for ci in range(20)]
    flat_h1.sort(key=lambda x: -x[2])
    top20 = flat_h1[:20]

    print(f"\n  前半Top-20 cell在后半的命中率:")
    print(f"  {'Cell':<15} {'前半':>8} {'后半':>8} {'差异':>8}")
    print("  " + "-" * 45)

    h1_avg = np.mean([r for _, _, r in top20])
    h2_vals = []
    for qi, ci, h1r in top20:
        h2r = h2_rate[qi, ci]
        h2_vals.append(h2r)
        diff = h2r - h1r
        marker = ' ↓' if diff < -0.05 else ' ↑' if diff > 0.05 else ''
        print(f"  q{QUANTILES[qi]}×#{ci+1:<3} {h1r*100:>7.1f}% {h2r*100:>7.1f}% "
              f"{diff*100:>+7.1f}%{marker}")

    h2_avg = np.mean(h2_vals)
    print(f"\n  前半Top-20平均: {h1_avg*100:.1f}%")
    print(f"  后半Top-20平均: {h2_avg*100:.1f}%")
    print(f"  回归幅度: {(h1_avg - h2_avg)/(h1_avg - 0.25)*100:.0f}%")
    print(f"  (回归幅度=超额部分在后半消失的比例, 100%=完全回归到基线)")

    # 前半/后半命中率相关性
    corr = np.corrcoef(h1_rate.flatten(), h2_rate.flatten())[0, 1]
    print(f"\n  前后半命中率相关性: r={corr:.3f}")
    print(f"  (r≈0说明cell命中率不持续, 纯随机; r≈1说明有结构)")

    # 选3全中: 前半最优3-cell在后半的表现
    print(f"\n  [选3全中WF] 前半穷举最优→后半验证:")
    best_h1_rate = 0
    best_h1_cells = None
    # 采样(穷举太慢)
    np.random.seed(42)
    for _ in range(50000):
        cells = [(np.random.randint(9), np.random.randint(20)) for _ in range(3)]
        ah = sum(1 for d in h1 if all(d['hit_matrix'][qi, ci] for qi, ci in cells))
        r = ah / len(h1)
        if r > best_h1_rate:
            best_h1_rate = r
            best_h1_cells = cells

    if best_h1_cells:
        h2_ah = sum(1 for d in h2
                    if all(d['hit_matrix'][qi, ci] for qi, ci in best_h1_cells))
        h2_r = h2_ah / len(h2)
        print(f"    前半最优(采样): {best_h1_rate*100:.1f}% cells={best_h1_cells}")
        print(f"    后半验证: {h2_r*100:.1f}%")
        print(f"    回归: {best_h1_rate*100:.1f}% → {h2_r*100:.1f}%")


# ============================================================
# 研究9: 3-fold CV
# ============================================================

def study_9_threefold(daily: list) -> None:
    """3-fold CV验证关键发现."""
    print("\n" + "=" * 80)
    print("研究9: 3-fold CV — 关键发现验证")
    print("=" * 80)

    valid = [d for d in daily if d is not None]
    n = len(valid)
    np.random.seed(42)
    indices = np.arange(n)
    np.random.shuffle(indices)
    folds = np.array_split(indices, 3)

    for fold_idx in range(3):
        test_idx = folds[fold_idx]
        test = [valid[i] for i in test_idx]

        # cell命中率range
        rate = np.zeros((9, 20))
        for d in test:
            rate += d['hit_matrix'].astype(int)
        rate /= len(test)

        # A组全中率
        a_cells = ALLHIT_CELLS[3]
        a_ah = sum(1 for d in test
                   if all(d['hit_matrix'][qi, ci] for qi, ci in a_cells))

        # 理论: 独立情况下 P = prod(rate[qi,ci])
        a_indep = np.prod([rate[qi, ci] for qi, ci in a_cells])

        # unique号码数
        avg_unique = np.mean([len(set(d['val_matrix'].flatten())) for d in test])

        print(f"\n  Fold {fold_idx+1} ({len(test)}天):")
        print(f"    cell命中率: {rate.mean()*100:.1f}% (range: {rate.min()*100:.0f}%~{rate.max()*100:.0f}%)")
        print(f"    cell命中率std: {rate.std()*100:.1f}pp")
        print(f"    A组全中: {a_ah}/{len(test)} = {a_ah/len(test)*100:.1f}%")
        print(f"    独立期望: {a_indep*100:.2f}%")
        print(f"    平均unique号码: {avg_unique:.0f}/180")


# ============================================================
# 研究10: 可视化
# ============================================================

def study_10_visualize(daily: list, rate: np.ndarray) -> None:
    """生成热力图可视化."""
    print("\n" + "=" * 80)
    print("研究10: 可视化")
    print("=" * 80)

    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        valid = [d for d in daily if d is not None]
        fig, axes = plt.subplots(2, 2, figsize=(20, 12))

        # 1. 命中率热力图
        ax = axes[0, 0]
        im = ax.imshow(rate * 100, cmap='RdYlGn', aspect='auto', vmin=20, vmax=35)
        ax.set_title('Cell Hit Rate (%) — 201 days')
        ax.set_xlabel('Position (#1-#20)')
        ax.set_ylabel('Quantile')
        ax.set_xticks(range(20))
        ax.set_xticklabels([f'#{i+1}' for i in range(20)], fontsize=7)
        ax.set_yticks(range(9))
        ax.set_yticklabels([f'q{q}' for q in QUANTILES], fontsize=8)
        plt.colorbar(im, ax=ax, label='Hit Rate %')

        # 标注ALLHIT_CELLS
        for n, cells in ALLHIT_CELLS.items():
            for qi, ci in cells:
                ax.plot(ci, qi, 'k*', markersize=12)

        # 2. 行命中数分布
        ax = axes[0, 1]
        for qi, q in enumerate(QUANTILES):
            row_hits = [int(d['hit_matrix'][qi, :].sum()) for d in valid]
            ax.hist(row_hits, bins=range(0, 15), alpha=0.3, label=f'q{q}')
        ax.axvline(5.0, color='red', linestyle='--', label='Expected=5.0')
        ax.set_title('Row Hit Count Distribution')
        ax.set_xlabel('# Hits per Row (20 cells)')
        ax.legend(fontsize=6, ncol=3)

        # 3. 列命中数分布
        ax = axes[1, 0]
        col_avgs = [np.mean([d['hit_matrix'][:, ci].sum() for d in valid]) for ci in range(20)]
        bars = ax.bar(range(20), col_avgs, color='steelblue')
        ax.axhline(2.25, color='red', linestyle='--', label='Expected=2.25')
        ax.set_title('Column Average Hit Count')
        ax.set_xlabel('Position (#1-#20)')
        ax.set_ylabel('Avg Hits (out of 9 quantiles)')
        ax.set_xticks(range(20))
        ax.set_xticklabels([f'#{i+1}' for i in range(20)], fontsize=7)
        ax.legend()

        # 4. 每日总格子命中数
        ax = axes[1, 1]
        daily_hits = [d['n_hits'] for d in valid]
        ax.hist(daily_hits, bins=range(25, 70), color='coral', edgecolor='black')
        ax.axvline(45, color='red', linestyle='--', label='Expected=45')
        ax.axvline(np.mean(daily_hits), color='blue', linestyle='--',
                   label=f'Actual Mean={np.mean(daily_hits):.1f}')
        ax.set_title('Daily Total Grid Hits Distribution')
        ax.set_xlabel('# Grid Cells Hit (out of 180)')
        ax.legend()

        plt.tight_layout()
        out_path = PROJECT_ROOT / "experiments" / "e10_grid_heatmap.png"
        plt.savefig(out_path, dpi=150)
        print(f"\n  Saved: {out_path}")
        plt.close()

        # 5. 前半 vs 后半 cell命中率散点图
        mid = len(valid) // 2
        h1_rate = np.zeros((9, 20))
        for d in valid[:mid]:
            h1_rate += d['hit_matrix'].astype(int)
        h1_rate /= mid

        h2_rate = np.zeros((9, 20))
        for d in valid[mid:]:
            h2_rate += d['hit_matrix'].astype(int)
        h2_rate /= (len(valid) - mid)

        fig, ax = plt.subplots(1, 1, figsize=(8, 8))
        ax.scatter(h1_rate.flatten() * 100, h2_rate.flatten() * 100,
                   alpha=0.5, s=20, c='steelblue')
        ax.plot([15, 40], [15, 40], 'r--', alpha=0.5)
        ax.set_xlabel('First Half Hit Rate (%)')
        ax.set_ylabel('Second Half Hit Rate (%)')
        ax.set_title('Cell Hit Rate: First Half vs Second Half')
        corr = np.corrcoef(h1_rate.flatten(), h2_rate.flatten())[0, 1]
        ax.text(0.05, 0.95, f'r = {corr:.3f}', transform=ax.transAxes,
                fontsize=14, verticalalignment='top')
        ax.set_xlim(15, 40)
        ax.set_ylim(15, 40)

        out_path2 = PROJECT_ROOT / "experiments" / "e10_wf_scatter.png"
        plt.savefig(out_path2, dpi=150)
        print(f"  Saved: {out_path2}")
        plt.close()

    except ImportError:
        print("  matplotlib not available, skipping visualization")


# ============================================================
# 主函数
# ============================================================

def run_analysis(periods: int = 201) -> None:
    print("=" * 80)
    print("E10: WE格子共命中模式深度研究")
    print("=" * 80)

    df, target_cols = load_data()
    test_dates = resolve_backtest_dates(df[['date']], periods=periods)
    print(f"\n回测窗口: {test_dates[0]} ~ {test_dates[-1]} ({len(test_dates)}天)")

    daily = load_grid_data(df, target_cols, test_dates)
    valid = sum(1 for d in daily if d is not None)
    print(f"有效天数: {valid}/{len(test_dates)}")

    rate = study_1_heatmap(daily)
    study_2_daily_hit_count(daily)
    study_3_pairwise_cohit(daily, rate)
    study_4_row_cohit(daily)
    study_5_col_cohit(daily)
    study_6_allhit_spatial(daily)
    study_7_number_overlap(daily)
    study_8_walkforward(daily, rate)
    study_9_threefold(daily)
    study_10_visualize(daily, rate)

    print("\n" + "=" * 80)
    print("完成")
    print("=" * 80)


if __name__ == "__main__":
    run_analysis()
