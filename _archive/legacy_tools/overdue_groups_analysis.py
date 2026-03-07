#!/usr/bin/env python3
"""
精选超期号码组 v2.0
目标：构建4组号码（7/8/9/10码），使其在未来某天同时出现的概率最大化

方法：
1. 历史共现频率矩阵 + 超额共现分析
2. 超期Z分数加权
3. 模型预测共识度加权
4. 贪心最大团搜索（最大化组内最小共现度）
5. 蒙特卡洛模拟 + 历史回测
6. 多策略对比选优
"""

import sys
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime, timedelta
from itertools import combinations
from collections import Counter, defaultdict
from scipy.special import comb as scipy_comb
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

PROJECT_ROOT = Path("/home/luolu/PycharmProjects/kl8Autogluon")
DATA_FILE = PROJECT_ROOT / "Data" / "kl8_data.csv"
FORECASTED_DIR = PROJECT_ROOT / "Forecasted" / "kl8"

TOTAL = 80
DRAWN = 20


def load_data():
    df = pd.read_csv(DATA_FILE)
    df['date'] = pd.to_datetime(df['date'])
    num_cols = [f'num_{i}' for i in range(1, 21)]
    df['winning_numbers'] = df[num_cols].apply(
        lambda row: set(int(x) for x in row), axis=1
    )
    return df[['date', 'winning_numbers']].sort_values('date').reset_index(drop=True)


def load_predictions(date_str):
    pred_file = FORECASTED_DIR / date_str / 'predictions.csv'
    if not pred_file.exists():
        return None
    df = pd.read_csv(pred_file)
    num_cols = [f'number_{i}' for i in range(1, 21)]
    df['predicted_numbers'] = df[num_cols].apply(
        lambda row: set(int(x) for x in row if pd.notna(x) and 1 <= int(x) <= 80), axis=1
    )
    return df


def calc_absence_streaks(lottery_df):
    df = lottery_df.sort_values('date', ascending=False).reset_index(drop=True)
    streaks = {}
    for num in range(1, 81):
        streak = 0
        for _, row in df.iterrows():
            if num in row['winning_numbers']:
                break
            streak += 1
        streaks[num] = streak
    return streaks


def calc_intervals(lottery_df, recent_n=365):
    recent = lottery_df.tail(recent_n).reset_index(drop=True)
    intervals = {}
    for num in range(1, 81):
        idxs = [i for i, row in recent.iterrows() if num in row['winning_numbers']]
        if len(idxs) >= 2:
            diffs = np.diff(idxs)
            intervals[num] = {'mean': np.mean(diffs), 'std': max(np.std(diffs), 0.5),
                              'freq': len(idxs) / len(recent)}
        else:
            intervals[num] = {'mean': 4.0, 'std': 2.0, 'freq': len(idxs) / len(recent)}
    return intervals


def calc_cooccurrence(lottery_df, recent_n=365):
    """精确共现矩阵：cooc[i][j] = 号码i和j同时出现的概率"""
    recent = lottery_df.tail(recent_n)
    total = len(recent)
    cooc = np.zeros((80, 80))
    for _, row in recent.iterrows():
        nums = sorted(row['winning_numbers'])
        for i in range(len(nums)):
            for j in range(i + 1, len(nums)):
                cooc[nums[i] - 1][nums[j] - 1] += 1
                cooc[nums[j] - 1][nums[i] - 1] += 1
    return cooc / total


def calc_model_consensus(predictions_df):
    if predictions_df is None:
        return {}
    consensus = Counter()
    count = 0
    for _, row in predictions_df.iterrows():
        if row.get('quantile', 'mean') == 'mean':
            continue
        count += 1
        for num in row['predicted_numbers']:
            consensus[num] += 1
    return {num: consensus.get(num, 0) / max(count, 1) for num in range(1, 81)}


def prob_all_m(m):
    """m个指定号码全部出现在一次20/80开奖中的概率"""
    if m > DRAWN or m <= 0:
        return 0.0
    return float(scipy_comb(TOTAL - m, DRAWN - m, exact=True)) / float(scipy_comb(TOTAL, DRAWN, exact=True))


def prob_all_m_in_k(m, k):
    """m个指定号码在k天内至少有一天全部出现"""
    p = prob_all_m(m)
    return 1 - (1 - p) ** k


def historical_group_coappearance(lottery_df, group, recent_n=365):
    """历史上这组号码全部同时出现的次数"""
    recent = lottery_df.tail(recent_n)
    full_hits = 0
    max_hit = 0
    hit_counts = []
    for _, row in recent.iterrows():
        hit = len(set(group) & row['winning_numbers'])
        hit_counts.append(hit)
        if hit == len(group):
            full_hits += 1
        max_hit = max(max_hit, hit)
    return {
        'full_hits': full_hits,
        'max_hit': max_hit,
        'avg_hit': np.mean(hit_counts),
        'hit_rate': np.mean(hit_counts) / len(group),
        'hit_counts': hit_counts,
        'p_ge_m_minus_1': np.mean(np.array(hit_counts) >= len(group) - 1),
        'p_ge_m_minus_2': np.mean(np.array(hit_counts) >= len(group) - 2),
    }


def group_min_cooccurrence(group, cooc):
    """组内最小共现频率（瓶颈对）"""
    if len(group) < 2:
        return 1.0
    min_cooc = 1.0
    for i in range(len(group)):
        for j in range(i + 1, len(group)):
            c = cooc[group[i] - 1][group[j] - 1]
            min_cooc = min(min_cooc, c)
    return min_cooc


def group_avg_cooccurrence(group, cooc):
    """组内平均共现频率"""
    if len(group) < 2:
        return 0.0
    total = 0
    count = 0
    for i in range(len(group)):
        for j in range(i + 1, len(group)):
            total += cooc[group[i] - 1][group[j] - 1]
            count += 1
    return total / count


def greedy_max_cooc_group(candidates, cooc, target_size, overdue_weights=None):
    """
    贪心构建最大共现组：
    每步选择与当前组的平均共现度最高的号码
    """
    if len(candidates) == 0:
        return []

    # 先选共现度最高的一对
    best_pair = None
    best_cooc = -1
    for i in range(len(candidates)):
        for j in range(i + 1, len(candidates)):
            a, b = candidates[i], candidates[j]
            c = cooc[a - 1][b - 1]
            if overdue_weights:
                c *= (1 + overdue_weights.get(a, 0) * 0.2) * (1 + overdue_weights.get(b, 0) * 0.2)
            if c > best_cooc:
                best_cooc = c
                best_pair = (a, b)

    group = list(best_pair)
    remaining = set(candidates) - set(group)

    while len(group) < target_size and remaining:
        best_num = None
        best_score = -np.inf

        for num in remaining:
            # 平均共现度
            avg_cooc = np.mean([cooc[num - 1][g - 1] for g in group])
            # 最小共现度（瓶颈约束）
            min_cooc = min([cooc[num - 1][g - 1] for g in group])
            # 综合 = 0.5*avg + 0.5*min（保证没有极弱对）
            score = 0.5 * avg_cooc + 0.5 * min_cooc
            if overdue_weights:
                score *= (1 + overdue_weights.get(num, 0) * 0.15)

            if score > best_score:
                best_score = score
                best_num = num

        if best_num:
            group.append(best_num)
            remaining.remove(best_num)
        else:
            break

    return sorted(group)


def strategy_overdue_cooc(candidates, cooc, streaks, intervals, consensus, target_size):
    """策略1: 超期 + 共现优化"""
    # 计算超期权重
    overdue_w = {}
    for num in candidates:
        z = (streaks[num] - intervals[num]['mean']) / intervals[num]['std']
        overdue_w[num] = max(z, 0)  # 只考虑正超期

    return greedy_max_cooc_group(candidates, cooc, target_size, overdue_w)


def strategy_model_cooc(candidates, cooc, consensus, target_size):
    """策略2: 模型共识 + 共现优化"""
    # 按模型共识度排序，取top
    sorted_by_model = sorted(candidates, key=lambda n: -consensus.get(n, 0))
    top = sorted_by_model[:target_size * 3]
    return greedy_max_cooc_group(top, cooc, target_size)


def strategy_pure_cooc(candidates, cooc, target_size):
    """策略3: 纯共现最优"""
    return greedy_max_cooc_group(candidates, cooc, target_size)


def strategy_hybrid(candidates, cooc, streaks, intervals, consensus, target_size):
    """策略4: 混合策略 - 综合评分后共现优化"""
    scores = {}
    for num in candidates:
        z = (streaks[num] - intervals[num]['mean']) / intervals[num]['std']
        z_weight = max(z, 0) * 0.3
        model_weight = consensus.get(num, 0) * 0.4
        freq_weight = intervals[num]['freq'] * 0.3
        scores[num] = z_weight + model_weight + freq_weight

    # 取综合分top候选
    sorted_nums = sorted(scores.items(), key=lambda x: -x[1])
    top = [n for n, _ in sorted_nums[:target_size * 3]]

    overdue_w = {}
    for num in top:
        z = (streaks[num] - intervals[num]['mean']) / intervals[num]['std']
        overdue_w[num] = max(z, 0)

    return greedy_max_cooc_group(top, cooc, target_size, overdue_w)


def strategy_historical_cluster(lottery_df, target_size, recent_n=100):
    """策略5: 历史聚类 - 找到历史上同时出现次数最多的号码组合"""
    recent = lottery_df.tail(recent_n)

    # 对于小的target_size，可以直接搜索历史高频组合
    # 先找高频对
    pair_freq = Counter()
    for _, row in recent.iterrows():
        nums = sorted(row['winning_numbers'])
        for i in range(len(nums)):
            for j in range(i + 1, len(nums)):
                pair_freq[(nums[i], nums[j])] += 1

    # 从最高频对开始贪心扩展
    top_pairs = pair_freq.most_common(20)
    if not top_pairs:
        return list(range(1, target_size + 1))

    best_pair = top_pairs[0][0]
    group = list(best_pair)

    all_nums = set(range(1, 81))
    remaining = all_nums - set(group)

    while len(group) < target_size and remaining:
        best_num = None
        best_count = -1

        for num in remaining:
            # 计算该号码与组内所有号码的总共现次数
            total_cooc = sum(pair_freq.get(tuple(sorted((num, g))), 0) for g in group)
            # 最小共现（确保没有极弱联系）
            min_cooc = min(pair_freq.get(tuple(sorted((num, g))), 0) for g in group)
            score = total_cooc * 0.6 + min_cooc * len(group) * 0.4

            if score > best_count:
                best_count = score
                best_num = num

        if best_num is not None:
            group.append(best_num)
            remaining.remove(best_num)
        else:
            break

    return sorted(group)


def monte_carlo_sim(group, k_days, n_sim=200000):
    """蒙特卡洛模拟"""
    m = len(group)
    pool_set = set(group)
    all_nums = np.arange(1, 81)

    max_hits = np.zeros(n_sim)
    for i in range(n_sim):
        for _ in range(k_days):
            drawn = set(np.random.choice(all_nums, size=DRAWN, replace=False))
            hit = len(pool_set & drawn)
            if hit > max_hits[i]:
                max_hits[i] = hit

    return {
        'avg': np.mean(max_hits),
        'p_all': np.mean(max_hits >= m),
        'p_m1': np.mean(max_hits >= m - 1),
        'p_m2': np.mean(max_hits >= m - 2),
        'p50': np.percentile(max_hits, 50),
        'p90': np.percentile(max_hits, 90),
        'p99': np.percentile(max_hits, 99),
        'max': np.max(max_hits),
    }


def evaluate_group(group, lottery_df, cooc, streaks, intervals, consensus):
    """综合评估一个号码组"""
    m = len(group)

    # 理论概率
    p_single = prob_all_m(m)
    p_7d = prob_all_m_in_k(m, 7)
    p_15d = prob_all_m_in_k(m, 15)
    p_21d = prob_all_m_in_k(m, 21)

    # 组内共现统计
    avg_cooc = group_avg_cooccurrence(group, cooc)
    min_cooc = group_min_cooccurrence(group, cooc)

    # 历史回测
    hist = historical_group_coappearance(lottery_df, group, recent_n=365)

    # 超期统计
    avg_absence = np.mean([streaks[n] for n in group])
    avg_z = np.mean([(streaks[n] - intervals[n]['mean']) / intervals[n]['std'] for n in group])

    # 模型共识
    avg_consensus = np.mean([consensus.get(n, 0) for n in group])

    return {
        'group': group,
        'size': m,
        'p_single': p_single,
        'p_7d': p_7d,
        'p_15d': p_15d,
        'p_21d': p_21d,
        'avg_cooc': avg_cooc,
        'min_cooc': min_cooc,
        'hist_full': hist['full_hits'],
        'hist_max': hist['max_hit'],
        'hist_avg': hist['avg_hit'],
        'hist_rate': hist['hit_rate'],
        'hist_p_m1': hist['p_ge_m_minus_1'],
        'hist_p_m2': hist['p_ge_m_minus_2'],
        'avg_absence': avg_absence,
        'avg_z': avg_z,
        'avg_consensus': avg_consensus,
    }


def main():
    print("=" * 70)
    print("精选超期号码组分析 - 7中7/8中8/9中9/10中10")
    print("=" * 70)

    lottery_df = load_data()
    latest_date = lottery_df['date'].max()
    next_date = latest_date + timedelta(days=1)
    print(f"数据截至: {latest_date.strftime('%Y-%m-%d')}")

    predictions = load_predictions(next_date.strftime('%Y-%m-%d'))
    streaks = calc_absence_streaks(lottery_df)
    intervals = calc_intervals(lottery_df, recent_n=365)
    cooc = calc_cooccurrence(lottery_df, recent_n=365)
    consensus = calc_model_consensus(predictions)

    # 候选号码：所有1-80
    all_candidates = list(range(1, 81))

    # 对每种尺寸，运行5种策略，选最优
    target_sizes = [7, 8, 9, 10]
    strategies = {
        '超期+共现': lambda c, sz: strategy_overdue_cooc(c, cooc, streaks, intervals, consensus, sz),
        '模型+共现': lambda c, sz: strategy_model_cooc(c, cooc, consensus, sz),
        '纯共现': lambda c, sz: strategy_pure_cooc(c, cooc, sz),
        '混合策略': lambda c, sz: strategy_hybrid(c, cooc, streaks, intervals, consensus, sz),
        '历史聚类': lambda c, sz: strategy_historical_cluster(lottery_df, sz, recent_n=100),
    }

    best_groups = {}  # {size: best_group}
    all_evals = {}    # {size: [(strategy_name, eval_result), ...]}

    for sz in target_sizes:
        print(f"\n{'='*50}")
        print(f"构建 {sz}中{sz} 号码组")
        print(f"{'='*50}")

        evals = []
        for sname, sfunc in strategies.items():
            group = sfunc(all_candidates, sz)
            ev = evaluate_group(group, lottery_df, cooc, streaks, intervals, consensus)
            evals.append((sname, ev))
            print(f"  {sname}: {group}")
            print(f"    avg_cooc={ev['avg_cooc']:.4f}, min_cooc={ev['min_cooc']:.4f}, "
                  f"hist_max={ev['hist_max']}, hist_rate={ev['hist_rate']:.1%}, "
                  f"avg_z={ev['avg_z']:.2f}, consensus={ev['avg_consensus']:.1%}")

        # 选最优：综合 hist_rate * 0.3 + avg_cooc * 0.3 + min_cooc * 0.2 + avg_consensus * 0.2
        def composite_score(ev):
            return (ev['hist_rate'] * 0.30 +
                    ev['avg_cooc'] * 3.0 * 0.25 +
                    ev['min_cooc'] * 5.0 * 0.20 +
                    ev['avg_consensus'] * 0.15 +
                    max(ev['avg_z'], 0) * 0.05 * 0.10)

        evals.sort(key=lambda x: -composite_score(x[1]))
        best_name, best_ev = evals[0]
        best_groups[sz] = best_ev['group']
        all_evals[sz] = evals

        print(f"\n  >>> 最优策略: {best_name}")
        print(f"  >>> 最优号码组: {best_ev['group']}")

    # 蒙特卡洛模拟最优组
    print("\n" + "=" * 60)
    print("蒙特卡洛模拟（各最优组，200000次）")
    print("=" * 60)

    mc_results = {}
    for sz in target_sizes:
        group = best_groups[sz]
        print(f"\n{sz}中{sz}: {group}")
        mc_results[sz] = {}
        for k in [7, 15, 21]:
            mc = monte_carlo_sim(group, k, n_sim=200000)
            mc_results[sz][k] = mc
            print(f"  {k}天: avg_max={mc['avg']:.1f}, P(全中)={mc['p_all']*100:.6f}%, "
                  f"P({sz-1}+)={mc['p_m1']*100:.4f}%, P({sz-2}+)={mc['p_m2']*100:.2f}%")

    # 近14天回测
    print("\n" + "=" * 60)
    print("近14天回测")
    print("=" * 60)

    recent_14 = lottery_df.tail(14)
    backtest_14 = {}
    for sz in target_sizes:
        group = best_groups[sz]
        hits = []
        for _, row in recent_14.iterrows():
            h = len(set(group) & row['winning_numbers'])
            hits.append(h)
        backtest_14[sz] = hits
        print(f"{sz}中{sz}: {group}")
        print(f"  命中序列: {hits}")
        print(f"  平均: {np.mean(hits):.1f}, 最高: {max(hits)}, 命中率: {np.mean(hits)/sz:.1%}")

    # ========== 生成报告 ==========
    report = generate_section(
        best_groups, all_evals, mc_results, backtest_14,
        streaks, intervals, consensus, cooc, lottery_df
    )

    output = FORECASTED_DIR / "OVERDUE_GROUPS_SECTION.md"
    with open(output, 'w', encoding='utf-8') as f:
        f.write(report)
    print(f"\n报告已保存: {output}")
    return report


def generate_section(best_groups, all_evals, mc_results, backtest_14,
                     streaks, intervals, consensus, cooc, lottery_df):
    """生成超期精选号码组报告"""
    lines = []

    lines.append("### 14.11 精选超期号码组（7中7 / 8中8 / 9中9 / 10中10）")
    lines.append("")
    lines.append("> **目标**: 在未来7/15/21天内，找到某一天同时出现的高概率号码组。")
    lines.append("> **方法**: 5种策略（超期+共现、模型+共现、纯共现、混合、历史聚类）分别构建，")
    lines.append("> 按综合评分（历史命中率30%、平均共现25%、最小共现20%、模型共识15%、超期10%）选最优。")
    lines.append("")

    # 理论概率
    lines.append("#### 理论概率基准")
    lines.append("")
    lines.append("| 组大小 | 单次全中概率 | 7天全中 | 15天全中 | 21天全中 |")
    lines.append("|--------|-----------|--------|---------|---------|")
    for m in [7, 8, 9, 10]:
        p1 = prob_all_m(m)
        p7 = prob_all_m_in_k(m, 7)
        p15 = prob_all_m_in_k(m, 15)
        p21 = prob_all_m_in_k(m, 21)
        lines.append(f"| {m}中{m} | {p1:.8f} ({p1:.6%}) | {p7:.6%} | {p15:.6%} | {p21:.6%} |")
    lines.append("")

    # 各组详情
    for sz in [7, 8, 9, 10]:
        group = best_groups[sz]
        evals = all_evals[sz]
        best_name, best_ev = evals[0]

        lines.append(f"#### {sz}中{sz} 最优号码组")
        lines.append("")
        lines.append(f"**推荐号码**: `{group}`")
        lines.append(f"- 最优策略: {best_name}")
        lines.append(f"- 历史365天命中率: {best_ev['hist_rate']:.1%}")
        lines.append(f"- 历史最高单日命中: {best_ev['hist_max']}/{sz}")
        lines.append(f"- 历史全中次数: {best_ev['hist_full']}次/365天")
        lines.append(f"- 组内平均共现: {best_ev['avg_cooc']:.4f}")
        lines.append(f"- 组内最小共现: {best_ev['min_cooc']:.4f}（瓶颈对）")
        lines.append(f"- 平均超期Z分: {best_ev['avg_z']:.2f}")
        lines.append(f"- 平均模型共识: {best_ev['avg_consensus']:.1%}")
        lines.append("")

        # 号码详情
        lines.append(f"| 号码 | 缺席期 | 超期Z | 模型共识 | 历史频率 |")
        lines.append(f"|------|--------|-------|---------|---------|")
        for num in group:
            z = (streaks[num] - intervals[num]['mean']) / intervals[num]['std']
            cons = consensus.get(num, 0)
            freq = intervals[num]['freq']
            lines.append(f"| {num} | {streaks[num]} | {z:+.2f} | {cons:.1%} | {freq:.3f} |")
        lines.append("")

        # MC模拟结果
        lines.append(f"**蒙特卡洛模拟（200K次）**:")
        lines.append("")
        lines.append(f"| 时间窗口 | 平均最大命中 | P(全中{sz}) | P(≥{sz-1}) | P(≥{sz-2}) | P50 | P90 | P99 |")
        lines.append(f"|---------|------------|---------|---------|---------|-----|-----|-----|")
        for k in [7, 15, 21]:
            mc = mc_results[sz][k]
            lines.append(f"| {k}天 | {mc['avg']:.1f} | {mc['p_all']*100:.4f}% | "
                         f"{mc['p_m1']*100:.3f}% | {mc['p_m2']*100:.2f}% | "
                         f"{mc['p50']:.0f} | {mc['p90']:.0f} | {mc['p99']:.0f} |")
        lines.append("")

        # 近14天回测
        hits = backtest_14[sz]
        dates = lottery_df.tail(14)['date'].dt.strftime('%m-%d').tolist()
        lines.append(f"**近14天回测**:")
        lines.append("")
        header = "| " + " | ".join(dates) + " | 均值 | 最高 |"
        sep = "|" + "|".join(["-----"] * 14) + "|------|------|"
        lines.append(header)
        lines.append(sep)
        hits_str = " | ".join([f"**{h}**" if h >= sz else (f"*{h}*" if h >= sz-1 else str(h)) for h in hits])
        lines.append(f"| {hits_str} | {np.mean(hits):.1f} | {max(hits)} |")
        lines.append("")

        # 策略对比
        lines.append(f"**5种策略对比**:")
        lines.append("")
        lines.append(f"| 策略 | 号码组 | 命中率 | 最高命中 | 平均共现 | 最小共现 |")
        lines.append(f"|------|--------|--------|---------|---------|---------|")
        for sname, ev in evals:
            mark = " ✓" if ev['group'] == group else ""
            lines.append(f"| {sname}{mark} | {ev['group']} | {ev['hist_rate']:.1%} | "
                         f"{ev['hist_max']} | {ev['avg_cooc']:.4f} | {ev['min_cooc']:.4f} |")
        lines.append("")
        lines.append("---")
        lines.append("")

    # 综合建议
    lines.append("#### 综合使用建议")
    lines.append("")
    lines.append(f"| 目标 | 号码组 | 时间窗口 | 全中概率(MC) | 差1个概率 | 建议 |")
    lines.append(f"|------|--------|---------|------------|---------|------|")
    for sz in [7, 8, 9, 10]:
        group = best_groups[sz]
        mc21 = mc_results[sz][21]
        mc7 = mc_results[sz][7]
        lines.append(f"| {sz}中{sz} | `{group}` | 21天 | {mc21['p_all']*100:.4f}% | "
                     f"{mc21['p_m1']*100:.3f}% | "
                     f"{'可追踪' if mc21['p_all'] > 0.001 else '极限挑战'} |")
    lines.append("")
    lines.append("> **重要提示**: ")
    lines.append("> - 7中7在21天内全中概率最高，是最现实的目标")
    lines.append("> - 10中10全中极其困难，但「差1-2个」的概率明显更高")
    lines.append("> - 建议优先使用7中7和8中8作为核心策略")
    lines.append("> - 将超期号码组与其他选号策略（模型预测、频率分析）结合使用效果更佳")
    lines.append("")
    lines.append(f"*精选号码组分析时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*")

    return "\n".join(lines)


if __name__ == '__main__':
    main()
