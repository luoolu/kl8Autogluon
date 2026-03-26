#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
方向1: 日间预测独立性验证

第一性原理问题：
  当前所有p值计算假设每天的预测是独立的超几何试验。
  但相邻天的模型预测可能高度相关（仅新增1天训练数据）。
  如果日间相关性强，有效样本量 << 201天，p值被严重低估。

分析内容：
  1. 日间预测集合Jaccard相似度（每个模型×分位）
  2. 日间Top-K选号集合的Jaccard相似度（引擎输出层）
  3. 自相关函数（ACF）分析命中序列
  4. 有效自由度估计（Newey-West / block bootstrap）
  5. 修正后的p值重新评估
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from collections import defaultdict
from itertools import combinations

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from Tools.accuracy_first_engine import (
    load_data,
    load_predictions_raw,
    get_actual,
    hybrid_scoring,
    select_accuracy_first,
    PRED_DIR,
    BACKTEST_BASELINE_HIT_RATE,
)
from kl8Forecasting.backtest_window import resolve_backtest_dates


# ============================================================
# 1. 日间Jaccard相似度 — 原始预测层
# ============================================================

def compute_daily_prediction_sets(
    dates: list[str],
) -> dict[str, dict[str, list[set[int]]]]:
    """加载每天每个模型×分位的预测集合。

    Returns:
        {model: {quantile: [set_day0, set_day1, ...]}}
    """
    result: dict[str, dict[str, list[set[int]]]] = defaultdict(lambda: defaultdict(list))
    valid_dates: list[str] = []

    for date_str in dates:
        pred_raw = load_predictions_raw(date_str)
        if pred_raw is None:
            continue
        valid_dates.append(date_str)
        for model, quantiles in pred_raw.items():
            for q, data in quantiles.items():
                result[model][q].append(data['set'])

    return dict(result), valid_dates


def jaccard_similarity(a: set, b: set) -> float:
    """Jaccard similarity between two sets."""
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def compute_jaccard_matrix(
    prediction_sets: dict[str, dict[str, list[set[int]]]],
) -> pd.DataFrame:
    """计算每个模型×分位的日间平均Jaccard相似度。"""
    rows = []
    for model, quantiles in sorted(prediction_sets.items()):
        for q, daily_sets in sorted(quantiles.items()):
            if len(daily_sets) < 2:
                continue
            # 相邻天Jaccard (lag=1)
            lag1_jaccards = [
                jaccard_similarity(daily_sets[i], daily_sets[i + 1])
                for i in range(len(daily_sets) - 1)
            ]
            # lag=2
            lag2_jaccards = [
                jaccard_similarity(daily_sets[i], daily_sets[i + 2])
                for i in range(len(daily_sets) - 2)
            ] if len(daily_sets) > 2 else []
            # lag=5
            lag5_jaccards = [
                jaccard_similarity(daily_sets[i], daily_sets[i + 5])
                for i in range(len(daily_sets) - 5)
            ] if len(daily_sets) > 5 else []
            # 随机基线: 两个随机20-from-80集合的期望Jaccard
            # E[J] = C(80,20)相关 ≈ (20*20/80) / (20+20 - 20*20/80) = 5/35 ≈ 0.143
            rows.append({
                'model': model,
                'quantile': q,
                'n_days': len(daily_sets),
                'avg_set_size': np.mean([len(s) for s in daily_sets]),
                'jaccard_lag1': np.mean(lag1_jaccards),
                'jaccard_lag2': np.mean(lag2_jaccards) if lag2_jaccards else np.nan,
                'jaccard_lag5': np.mean(lag5_jaccards) if lag5_jaccards else np.nan,
                'jaccard_lag1_std': np.std(lag1_jaccards),
            })

    return pd.DataFrame(rows)


# ============================================================
# 2. 引擎输出层 — Top-K选号的日间相似度
# ============================================================

def compute_engine_topk_similarity(
    df: pd.DataFrame,
    target_cols: list[str],
    dates: list[str],
    k_values: tuple[int, ...] = (5, 10, 20),
) -> dict[int, dict]:
    """计算引擎Top-K选号集合的日间Jaccard。"""
    daily_topk: dict[int, list[set[int]]] = {k: [] for k in k_values}
    daily_hits: dict[int, list[int]] = {k: [] for k in k_values}
    valid_dates: list[str] = []

    for date_str in dates:
        actual = get_actual(df, target_cols, date_str)
        if actual is None:
            continue
        pred_raw = load_predictions_raw(date_str)
        if pred_raw is None:
            continue
        train_df = df[df['date'] < pd.Timestamp(date_str)]
        if len(train_df) < 100:
            continue

        sr = hybrid_scoring(pred_raw, train_df, target_cols, date_str)
        sel = select_accuracy_first(sr)
        sorted_final = sel['all_sorted']

        valid_dates.append(date_str)
        for k in k_values:
            nums = set(n for n, _ in sorted_final[:k])
            daily_topk[k].append(nums)
            daily_hits[k].append(len(actual & nums))

    results = {}
    for k in k_values:
        sets = daily_topk[k]
        hits = daily_hits[k]
        if len(sets) < 2:
            continue

        lag1 = [jaccard_similarity(sets[i], sets[i + 1]) for i in range(len(sets) - 1)]
        lag2 = [jaccard_similarity(sets[i], sets[i + 2]) for i in range(len(sets) - 2)]
        lag5 = [jaccard_similarity(sets[i], sets[i + 5]) for i in range(len(sets) - 5)]

        results[k] = {
            'n_days': len(sets),
            'jaccard_lag1_mean': np.mean(lag1),
            'jaccard_lag1_std': np.std(lag1),
            'jaccard_lag2_mean': np.mean(lag2),
            'jaccard_lag5_mean': np.mean(lag5) if lag5 else np.nan,
            'hit_sequence': hits,
            'dates': valid_dates,
        }

    return results


# ============================================================
# 3. 命中序列自相关 (ACF) 分析
# ============================================================

def compute_hit_acf(
    hits: list[int],
    max_lag: int = 20,
) -> list[float]:
    """计算命中数序列的自相关函数。"""
    n = len(hits)
    if n < max_lag + 1:
        max_lag = n - 1
    x = np.array(hits, dtype=float)
    x_centered = x - x.mean()
    var = np.var(x)
    if var == 0:
        return [1.0] + [0.0] * max_lag

    acf = []
    for lag in range(max_lag + 1):
        if lag == 0:
            acf.append(1.0)
        else:
            c = np.mean(x_centered[:-lag] * x_centered[lag:])
            acf.append(c / var)
    return acf


def compute_binary_hit_acf(
    hits: list[int],
    pool_size: int,
    max_lag: int = 20,
) -> list[float]:
    """将命中数转为"高于期望"的0/1序列后计算ACF。"""
    expected = pool_size * BACKTEST_BASELINE_HIT_RATE
    binary = [1 if h > expected else 0 for h in hits]
    return compute_hit_acf(binary, max_lag)


# ============================================================
# 4. 有效自由度估计
# ============================================================

def effective_sample_size_acf(
    acf_values: list[float],
    n: int,
) -> float:
    """基于ACF估计有效样本量。

    n_eff = n / (1 + 2 * sum(rho_k)) for k=1..K
    其中K是第一个ACF变为负数或不显著的lag。
    """
    tau = 0.0
    for k in range(1, len(acf_values)):
        if acf_values[k] < 0:
            break
        # Bartlett 95% CI: ±1.96/sqrt(n)
        if abs(acf_values[k]) < 1.96 / np.sqrt(n):
            break
        tau += acf_values[k]

    inflation = 1.0 + 2.0 * tau
    if inflation <= 0:
        inflation = 1.0
    return n / inflation


def block_bootstrap_p_value(
    hits: list[int],
    pool_sizes: list[int],
    block_size: int = 5,
    n_bootstrap: int = 10000,
    seed: int = 42,
) -> float:
    """Block bootstrap p值估计（H0下的方差修正）。

    方法：
    1. 用block bootstrap估计test statistic的方差（保留时间相关性）
    2. 计算z-score并转为p值
    3. 与iid bootstrap方差对比，得到方差膨胀因子(VIF)
    """
    rng = np.random.RandomState(seed)
    n = len(hits)

    # 每天的超额命中 (observed - expected)
    excess = np.array([h - p * BACKTEST_BASELINE_HIT_RATE for h, p in zip(hits, pool_sizes)])
    observed_mean_excess = np.mean(excess)

    # Block bootstrap: 估计 mean(excess) 的抽样分布
    boot_means = []
    for _ in range(n_bootstrap):
        boot_excess = []
        while len(boot_excess) < n:
            start = rng.randint(0, max(1, n - block_size + 1))
            end = min(start + block_size, n)
            boot_excess.extend(excess[start:end].tolist())
        boot_excess = boot_excess[:n]
        boot_means.append(np.mean(boot_excess))

    boot_means = np.array(boot_means)
    boot_se = np.std(boot_means)

    # iid bootstrap方差 (假设独立)
    iid_se = np.std(excess) / np.sqrt(n)

    # 方差膨胀因子
    vif = (boot_se / iid_se) ** 2 if iid_se > 0 else 1.0

    # z-score under H0 (mean excess = 0)
    z = observed_mean_excess / boot_se if boot_se > 0 else 0.0

    # one-sided p-value
    from scipy.stats import norm
    p_value = 1.0 - norm.cdf(z)

    return p_value, vif, boot_se, iid_se


# ============================================================
# 5. 综合分析和报告
# ============================================================

def random_jaccard_expected(set_size: int, universe: int = 80) -> float:
    """两个随机k-from-N集合的期望Jaccard。

    E[|A∩B|] = k²/N, E[|A∪B|] = 2k - k²/N
    E[J] ≈ k²/N / (2k - k²/N)
    """
    intersect = set_size ** 2 / universe
    union = 2 * set_size - intersect
    return intersect / union if union > 0 else 0.0


def run_analysis(periods: int = 201) -> None:
    """运行完整的独立性分析。"""
    print("=" * 80)
    print("方向1: 日间预测独立性验证")
    print("=" * 80)

    # 加载数据
    df, target_cols = load_data()
    test_dates = resolve_backtest_dates(df[['date']], periods=periods)
    print(f"\n回测窗口: {test_dates[0]} ~ {test_dates[-1]} ({len(test_dates)}天)")

    # ── Part 1: 原始预测层Jaccard ──
    print("\n" + "─" * 70)
    print("Part 1: 原始预测层 — 模型×分位的日间Jaccard相似度")
    print("─" * 70)

    pred_sets, valid_dates = compute_daily_prediction_sets(test_dates)
    jdf = compute_jaccard_matrix(pred_sets)

    if jdf.empty:
        print("  无有效预测数据!")
        return

    # 随机基线
    avg_set_size = jdf['avg_set_size'].mean()
    random_baseline = random_jaccard_expected(int(round(avg_set_size)))
    print(f"\n  平均预测集合大小: {avg_set_size:.1f}")
    print(f"  随机Jaccard基线 (k={int(round(avg_set_size))}, N=80): {random_baseline:.4f}")

    print(f"\n  {'Model':<35} {'Q':>5} {'Days':>5} {'SetSz':>6} "
          f"{'J_lag1':>8} {'J_lag2':>8} {'J_lag5':>8} {'相关性':>8}")
    print("  " + "-" * 95)

    for _, row in jdf.sort_values('jaccard_lag1', ascending=False).iterrows():
        # 判定相关性等级
        excess = row['jaccard_lag1'] - random_baseline
        if excess > 0.3:
            level = "极强"
        elif excess > 0.15:
            level = "强"
        elif excess > 0.05:
            level = "中等"
        else:
            level = "弱/无"

        print(f"  {row['model']:<35} {row['quantile']:>5} {row['n_days']:>5} "
              f"{row['avg_set_size']:>6.1f} {row['jaccard_lag1']:>8.4f} "
              f"{row['jaccard_lag2']:>8.4f} "
              f"{row['jaccard_lag5']:>8.4f} "
              f"{level:>8}")

    # 汇总统计
    print(f"\n  ─ 汇总 ─")
    print(f"  所有模型×分位 lag-1 Jaccard: "
          f"mean={jdf['jaccard_lag1'].mean():.4f}, "
          f"median={jdf['jaccard_lag1'].median():.4f}, "
          f"min={jdf['jaccard_lag1'].min():.4f}, "
          f"max={jdf['jaccard_lag1'].max():.4f}")
    print(f"  随机基线: {random_baseline:.4f}")
    print(f"  超额相关 (mean - baseline): {jdf['jaccard_lag1'].mean() - random_baseline:+.4f}")

    # ── Part 2: 引擎输出层Top-K Jaccard ──
    print("\n" + "─" * 70)
    print("Part 2: 引擎输出层 — Top-K选号的日间Jaccard相似度")
    print("─" * 70)

    topk_results = compute_engine_topk_similarity(df, target_cols, test_dates)

    for k, res in sorted(topk_results.items()):
        random_j = random_jaccard_expected(k)
        excess = res['jaccard_lag1_mean'] - random_j
        print(f"\n  Top-{k}: {res['n_days']}天")
        print(f"    Jaccard lag-1: {res['jaccard_lag1_mean']:.4f} ± {res['jaccard_lag1_std']:.4f}")
        print(f"    Jaccard lag-2: {res['jaccard_lag2_mean']:.4f}")
        print(f"    Jaccard lag-5: {res['jaccard_lag5_mean']:.4f}")
        print(f"    随机基线:      {random_j:.4f}")
        print(f"    超额相关:      {excess:+.4f} ({'极强' if excess > 0.3 else '强' if excess > 0.15 else '中等' if excess > 0.05 else '弱/无'})")

    # ── Part 3: 命中序列ACF ──
    print("\n" + "─" * 70)
    print("Part 3: 命中序列自相关函数 (ACF)")
    print("─" * 70)

    for k, res in sorted(topk_results.items()):
        hits = res['hit_sequence']
        acf = compute_hit_acf(hits, max_lag=min(20, len(hits) // 4))
        n = len(hits)
        bartlett = 1.96 / np.sqrt(n)

        print(f"\n  Top-{k} 命中序列ACF (n={n}, 95%CI=±{bartlett:.3f}):")
        print(f"    {'Lag':>5} {'ACF':>8} {'显著?':>6}")
        significant_lags = 0
        for lag in range(1, len(acf)):
            sig = "*" if abs(acf[lag]) > bartlett else ""
            if sig:
                significant_lags += 1
            print(f"    {lag:>5} {acf[lag]:>8.4f} {sig:>6}")

        # 有效样本量
        n_eff = effective_sample_size_acf(acf, n)
        print(f"    有效样本量: {n_eff:.1f} / {n} (比率: {n_eff / n:.2%})")
        print(f"    显著lag数: {significant_lags} / {len(acf) - 1}")

    # ── Part 4: p值修正 ──
    print("\n" + "─" * 70)
    print("Part 4: p值修正 — 考虑日间相关性后的有效显著性")
    print("─" * 70)

    strategies = {
        'Top-5': 5,
        'Top-10': 10,
        'Top-20': 20,
    }

    for name, k in strategies.items():
        if k not in topk_results:
            continue
        res = topk_results[k]
        hits = res['hit_sequence']
        n = len(hits)
        pool_sizes = [k] * n

        # 原始p值 (假设独立)
        from scipy import stats as sp_stats
        total_hits = sum(hits)
        distribution = np.array([1.0])
        for _ in range(n):
            support = np.arange(0, k + 1)
            pmf = sp_stats.hypergeom.pmf(support, 80, 20, k)
            pmf = pmf / pmf.sum()
            distribution = np.convolve(distribution, pmf)
        p_original = float(np.clip(distribution[total_hits:].sum(), 0.0, 1.0))

        # ACF修正: 用有效样本量重新计算
        acf = compute_hit_acf(hits, max_lag=min(20, n // 4))
        n_eff = effective_sample_size_acf(acf, n)

        # 简化修正: 用n_eff天的卷积近似
        n_eff_int = max(1, int(round(n_eff)))
        avg_hits_per_day = total_hits / n
        scaled_total = int(round(avg_hits_per_day * n_eff_int))
        dist_corrected = np.array([1.0])
        for _ in range(n_eff_int):
            support = np.arange(0, k + 1)
            pmf = sp_stats.hypergeom.pmf(support, 80, 20, k)
            pmf = pmf / pmf.sum()
            dist_corrected = np.convolve(dist_corrected, pmf)
        p_corrected = float(np.clip(dist_corrected[scaled_total:].sum(), 0.0, 1.0))

        # Block bootstrap: 方差膨胀因子和修正p值
        for bs in [3, 5, 10]:
            p_boot, vif, boot_se, iid_se = block_bootstrap_p_value(
                hits, pool_sizes, block_size=bs,
            )
            if bs == 5:
                p_bootstrap_5 = p_boot
                vif_5 = vif

        # 多个block size的结果
        print(f"\n  {name} (n={n}, n_eff_acf={n_eff:.1f}, ratio={n_eff/n:.2%}):")
        print(f"    总命中: {total_hits}, 期望: {n * k * 0.25:.0f}, "
              f"精度: {total_hits / (n * k):.3%}")
        print(f"    原始p值 (独立假设):     {p_original:.6f} "
              f"{'***' if p_original < 0.001 else '**' if p_original < 0.01 else '*' if p_original < 0.05 else 'n.s.'}")
        print(f"    ACF修正p值:             {p_corrected:.6f} "
              f"{'***' if p_corrected < 0.001 else '**' if p_corrected < 0.01 else '*' if p_corrected < 0.05 else 'n.s.'}")

        # Block bootstrap with multiple block sizes
        for bs in [3, 5, 10]:
            p_boot, vif, boot_se, iid_se = block_bootstrap_p_value(
                hits, pool_sizes, block_size=bs,
            )
            sig = '***' if p_boot < 0.001 else '**' if p_boot < 0.01 else '*' if p_boot < 0.05 else 'n.s.'
            print(f"    Block bootstrap (b={bs:>2}):  {p_boot:.6f} {sig}  "
                  f"VIF={vif:.2f}, SE_boot={boot_se:.4f}, SE_iid={iid_se:.4f}")

    # ── Part 5: 关键信号修正 ──
    print("\n" + "─" * 70)
    print("Part 5: 关键信号的独立性分析")
    print("─" * 70)
    print("\n  分析CM_q0.6_ge8和CQ_RecursiveTabular信号的日间变化...")

    # 分析CM_q0.6_ge8的日间变化
    cm_sets: list[set[int]] = []
    cq_rt9_sets: list[set[int]] = []
    cm_dates: list[str] = []

    for date_str in test_dates:
        pred_raw = load_predictions_raw(date_str)
        if pred_raw is None:
            continue

        # CM_q0.6_ge8
        from Tools.accuracy_first_engine import compute_cross_model_signals
        cm_signals, _ = compute_cross_model_signals(pred_raw)
        cm_key = "CM_q0.6_ge8"
        cm_set = cm_signals.get(cm_key, set())
        cm_sets.append(cm_set)

        # CQ_RecursiveTabular_ge9
        from Tools.accuracy_first_engine import compute_cross_quantile_signals
        cq_signals = compute_cross_quantile_signals(pred_raw)
        cq_key = "CQ_RecursiveTabular_ge9"
        cq_set = cq_signals.get(cq_key, set())
        cq_rt9_sets.append(cq_set)
        cm_dates.append(date_str)

    # CM分析
    if len(cm_sets) > 1:
        nonempty_indices = [i for i, s in enumerate(cm_sets) if len(s) > 0]
        print(f"\n  CM_q0.6_ge8:")
        print(f"    非空天数: {len(nonempty_indices)} / {len(cm_sets)}")
        if len(nonempty_indices) >= 2:
            avg_size = np.mean([len(cm_sets[i]) for i in nonempty_indices])
            print(f"    平均集合大小: {avg_size:.1f}")

            # 相邻非空天的Jaccard
            adj_jaccards = []
            for idx in range(len(nonempty_indices) - 1):
                i, j = nonempty_indices[idx], nonempty_indices[idx + 1]
                if j - i <= 3:  # 相邻3天内
                    adj_jaccards.append(jaccard_similarity(cm_sets[i], cm_sets[j]))

            if adj_jaccards:
                print(f"    相邻触发天Jaccard: {np.mean(adj_jaccards):.4f} "
                      f"(n={len(adj_jaccards)}, "
                      f"随机基线≈{random_jaccard_expected(int(round(avg_size))):.4f})")

    # CQ_RT分析
    if len(cq_rt9_sets) > 1:
        nonempty_indices = [i for i, s in enumerate(cq_rt9_sets) if len(s) > 0]
        print(f"\n  CQ_RecursiveTabular_ge9:")
        print(f"    非空天数: {len(nonempty_indices)} / {len(cq_rt9_sets)}")
        if len(nonempty_indices) >= 2:
            avg_size = np.mean([len(cq_rt9_sets[i]) for i in nonempty_indices])
            print(f"    平均集合大小: {avg_size:.1f}")
            lag1 = [
                jaccard_similarity(cq_rt9_sets[i], cq_rt9_sets[i + 1])
                for i in range(len(cq_rt9_sets) - 1)
                if len(cq_rt9_sets[i]) > 0 and len(cq_rt9_sets[i + 1]) > 0
            ]
            if lag1:
                print(f"    连续天Jaccard lag-1: {np.mean(lag1):.4f} "
                      f"(n={len(lag1)}, "
                      f"随机基线≈{random_jaccard_expected(int(round(avg_size))):.4f})")

    # ── 总结 ──
    print("\n" + "=" * 80)
    print("总结")
    print("=" * 80)

    # 汇总所有Top-K的有效样本比率
    print("\n  有效样本量汇总:")
    for k, res in sorted(topk_results.items()):
        hits = res['hit_sequence']
        acf = compute_hit_acf(hits, max_lag=min(20, len(hits) // 4))
        n = len(hits)
        n_eff = effective_sample_size_acf(acf, n)
        print(f"    Top-{k}: n_eff={n_eff:.1f}/{n} ({n_eff/n:.1%})")

    print("\n  解读指南:")
    print("    n_eff/n > 80%: 独立性假设基本成立, p值可信")
    print("    n_eff/n 50-80%: 中等相关, p值需上修1.2-2倍")
    print("    n_eff/n 30-50%: 强相关, p值需上修2-3倍")
    print("    n_eff/n < 30%: 极强相关, p值不可信, 需block bootstrap")
    print()


if __name__ == "__main__":
    run_analysis()
