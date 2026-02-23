#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""深度洞见分析脚本 - 为 findings.md 生成新的分析维度和2026-02-24选号策略。"""

import csv
import json
from pathlib import Path
from collections import Counter, defaultdict
from itertools import combinations
import math

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = PROJECT_ROOT / 'Data' / 'kl8_data.csv'
PRED_DIR = PROJECT_ROOT / 'Forecasted' / 'kl8'

TOTAL_NUMBERS = 80
WINNING_COUNT = 20
BASELINE = 0.25


def load_data():
    """加载开奖数据，返回 [(date, [nums]), ...]"""
    rows = []
    with open(DATA_FILE) as f:
        reader = csv.DictReader(f)
        for row in reader:
            date = row['date']
            nums = sorted([int(row[f'num_{i}']) for i in range(1, 21)])
            rows.append((date, nums))
    return rows


def load_predictions_for_date(date_str):
    """加载指定日期的预测数据"""
    pred_file = PRED_DIR / date_str / 'predictions.csv'
    if not pred_file.exists():
        return []
    preds = []
    with open(pred_file) as f:
        reader = csv.DictReader(f)
        for row in reader:
            model = row['model']
            quantile = row['quantile']
            nums = []
            for i in range(1, 21):
                v = int(float(row[f'number_{i}']))
                nums.append(max(1, min(80, v)))
            preds.append({'model': model, 'quantile': quantile, 'numbers': sorted(set(nums))})
    return preds


def analyze_number_frequency(data, recent_n=30):
    """号码频率分析：全量 vs 近期"""
    all_counter = Counter()
    recent_counter = Counter()
    for _, nums in data:
        for n in nums:
            all_counter[n] += 1
    for _, nums in data[-recent_n:]:
        for n in nums:
            recent_counter[n] += 1

    total_draws = len(data)
    recent_draws = min(recent_n, len(data))
    expected_freq = WINNING_COUNT / TOTAL_NUMBERS  # 0.25

    result = {}
    for num in range(1, 81):
        all_freq = all_counter[num] / total_draws
        rec_freq = recent_counter[num] / recent_draws
        deviation = rec_freq - all_freq
        result[num] = {
            'all_freq': all_freq,
            'recent_freq': rec_freq,
            'deviation': deviation,
            'all_count': all_counter[num],
            'recent_count': recent_counter[num],
        }
    return result


def analyze_consecutive_numbers(data, recent_n=30):
    """连号分析：每期中连续号码的组数和长度"""
    def count_consecutive(nums):
        groups = []
        start = nums[0]
        length = 1
        for i in range(1, len(nums)):
            if nums[i] == nums[i-1] + 1:
                length += 1
            else:
                if length >= 2:
                    groups.append((start, length))
                start = nums[i]
                length = 1
        if length >= 2:
            groups.append((start, length))
        return groups

    all_groups = []
    recent_groups = []
    all_counts = []
    recent_counts = []

    for i, (_, nums) in enumerate(data):
        groups = count_consecutive(nums)
        group_count = len(groups)
        total_in_groups = sum(g[1] for g in groups)
        all_groups.append(groups)
        all_counts.append((group_count, total_in_groups))
        if i >= len(data) - recent_n:
            recent_groups.append(groups)
            recent_counts.append((group_count, total_in_groups))

    avg_groups_all = sum(c[0] for c in all_counts) / len(all_counts)
    avg_nums_all = sum(c[1] for c in all_counts) / len(all_counts)
    avg_groups_recent = sum(c[0] for c in recent_counts) / len(recent_counts)
    avg_nums_recent = sum(c[1] for c in recent_counts) / len(recent_counts)

    # 连号长度分布
    len_dist_all = Counter()
    len_dist_recent = Counter()
    for groups in all_groups:
        for _, l in groups:
            len_dist_all[l] += 1
    for groups in recent_groups:
        for _, l in groups:
            len_dist_recent[l] += 1

    return {
        'avg_groups_all': avg_groups_all,
        'avg_nums_in_groups_all': avg_nums_all,
        'avg_groups_recent': avg_groups_recent,
        'avg_nums_in_groups_recent': avg_nums_recent,
        'len_dist_all': dict(sorted(len_dist_all.items())),
        'len_dist_recent': dict(sorted(len_dist_recent.items())),
    }


def analyze_odd_even(data, recent_n=30):
    """奇偶比分析"""
    all_odd = []
    recent_odd = []
    for i, (_, nums) in enumerate(data):
        odd_count = sum(1 for n in nums if n % 2 == 1)
        all_odd.append(odd_count)
        if i >= len(data) - recent_n:
            recent_odd.append(odd_count)

    avg_all = sum(all_odd) / len(all_odd)
    avg_recent = sum(recent_odd) / len(recent_odd)

    # 分布
    dist_all = Counter(all_odd)
    dist_recent = Counter(recent_odd)
    return {
        'avg_odd_all': avg_all,
        'avg_odd_recent': avg_recent,
        'dist_all': dict(sorted(dist_all.items())),
        'dist_recent': dict(sorted(dist_recent.items())),
    }


def analyze_sum_value(data, recent_n=30):
    """和值分析"""
    all_sums = []
    recent_sums = []
    for i, (_, nums) in enumerate(data):
        s = sum(nums)
        all_sums.append(s)
        if i >= len(data) - recent_n:
            recent_sums.append(s)

    return {
        'avg_sum_all': sum(all_sums) / len(all_sums),
        'avg_sum_recent': sum(recent_sums) / len(recent_sums),
        'min_all': min(all_sums),
        'max_all': max(all_sums),
        'min_recent': min(recent_sums),
        'max_recent': max(recent_sums),
        'std_all': (sum((s - sum(all_sums)/len(all_sums))**2 for s in all_sums) / len(all_sums)) ** 0.5,
        'recent_sums': recent_sums,
    }


def analyze_zone_transitions(data, recent_n=30):
    """区间转移分析：某区间号码多的期次后，下期各区间的变化"""
    def zone_counts(nums):
        z = [0, 0, 0, 0]
        for n in nums:
            z[(n - 1) // 20] += 1
        return z

    transitions = defaultdict(list)  # dominant_zone -> next_zone_counts
    recent_data = data[-recent_n-1:]

    for i in range(len(recent_data) - 1):
        _, nums = recent_data[i]
        _, next_nums = recent_data[i + 1]
        zc = zone_counts(nums)
        next_zc = zone_counts(next_nums)
        dominant = zc.index(max(zc))
        transitions[dominant].append(next_zc)

    result = {}
    for zone, next_list in transitions.items():
        avg = [sum(n[j] for n in next_list) / len(next_list) for j in range(4)]
        result[zone] = avg
    return result


def analyze_gap_patterns(data, recent_n=30):
    """号码间距分析"""
    all_gaps = []
    recent_gaps = []
    for i, (_, nums) in enumerate(data):
        gaps = [nums[j+1] - nums[j] for j in range(len(nums)-1)]
        avg_gap = sum(gaps) / len(gaps)
        max_gap = max(gaps)
        all_gaps.append((avg_gap, max_gap))
        if i >= len(data) - recent_n:
            recent_gaps.append((avg_gap, max_gap))

    return {
        'avg_gap_all': sum(g[0] for g in all_gaps) / len(all_gaps),
        'avg_gap_recent': sum(g[0] for g in recent_gaps) / len(recent_gaps),
        'avg_max_gap_all': sum(g[1] for g in all_gaps) / len(all_gaps),
        'avg_max_gap_recent': sum(g[1] for g in recent_gaps) / len(recent_gaps),
    }


def analyze_repeat_from_previous(data, recent_n=30):
    """与上期重复号码分析"""
    all_repeats = []
    recent_repeats = []
    for i in range(1, len(data)):
        _, prev = data[i-1]
        _, curr = data[i]
        repeat = len(set(prev) & set(curr))
        all_repeats.append(repeat)
        if i >= len(data) - recent_n:
            recent_repeats.append(repeat)

    return {
        'avg_repeat_all': sum(all_repeats) / len(all_repeats),
        'avg_repeat_recent': sum(recent_repeats) / len(recent_repeats),
        'min_all': min(all_repeats),
        'max_all': max(all_repeats),
    }


def analyze_number_absence(data):
    """号码缺失期数（遗漏值）分析"""
    last_seen = {}
    total = len(data)
    current_absence = {}

    for i, (_, nums) in enumerate(data):
        for n in nums:
            last_seen[n] = i

    for n in range(1, 81):
        if n in last_seen:
            current_absence[n] = total - 1 - last_seen[n]
        else:
            current_absence[n] = total

    return current_absence


def analyze_prediction_vs_actual_detailed(data, recent_n=7):
    """对最近有对照数据的日期，详细分析预测 vs 实际"""
    results = []
    for i in range(max(0, len(data) - recent_n), len(data)):
        date, actual = data[i]
        preds = load_predictions_for_date(date)
        if not preds:
            continue
        actual_set = set(actual)
        for p in preds:
            hits = set(p['numbers']) & actual_set
            p['hits'] = len(hits)
            p['hit_rate'] = len(hits) / len(p['numbers']) if p['numbers'] else 0
        results.append({'date': date, 'actual': actual, 'predictions': preds})
    return results


def build_2024_strategy(data, preds_0224):
    """为2026-02-24构建综合选号策略"""
    # 1. 从预测中提取高频号码
    num_counter = Counter()
    model_quantile_nums = {}
    for p in preds_0224:
        key = f"{p['model']}_{p['quantile']}"
        valid_nums = [n for n in p['numbers'] if 1 <= n <= 80]
        model_quantile_nums[key] = valid_nums
        for n in valid_nums:
            num_counter[n] += 1

    # 2. 号码频率分析
    freq = analyze_number_frequency(data, recent_n=30)

    # 3. 遗漏值分析
    absence = analyze_number_absence(data)

    # 4. 连号分析
    consec = analyze_consecutive_numbers(data, recent_n=30)

    # 5. 上期号码
    last_date, last_nums = data[-1]
    last_set = set(last_nums)

    # 6. 综合评分
    scores = {}
    for num in range(1, 81):
        score = 0.0
        # 预测频次（越多模型预测越高分）
        pred_freq = num_counter.get(num, 0)
        score += pred_freq * 1.0

        # 近期频率偏差（近期偏高的加分）
        dev = freq[num]['deviation']
        score += dev * 20

        # 遗漏值（适度遗漏加分，过长遗漏减分）
        abs_val = absence[num]
        if 2 <= abs_val <= 5:
            score += 2.0
        elif abs_val > 10:
            score -= 1.0

        # 与上期重复（适度减分避免过度重复）
        if num in last_set:
            score -= 0.5

        scores[num] = score

    # 7. 关键策略池
    # WE 0.5 + 0.6 并集（报告中最优）
    we_05 = set(model_quantile_nums.get('WeightedEnsemble_0.5', []))
    we_06 = set(model_quantile_nums.get('WeightedEnsemble_0.6', []))
    pool_we_union = we_05 | we_06

    # WE 0.2∩0.8 交集（高密度核心）
    we_02 = set(model_quantile_nums.get('WeightedEnsemble_0.2', []))
    we_08 = set(model_quantile_nums.get('WeightedEnsemble_0.8', []))
    pool_we_intersect = we_02 & we_08

    # 跨模型最优: WE(0.6) + RecursiveTabular(0.7)
    rt_07 = set(model_quantile_nums.get('RecursiveTabular_0.7', []))
    pool_cross_best = we_06 | rt_07

    # RecursiveTabular(0.9) + DirectTabular(0.6)
    rt_09 = set(model_quantile_nums.get('RecursiveTabular_0.9', []))
    dt_06 = set(model_quantile_nums.get('DirectTabular_0.6', []))
    pool_cross_2nd = rt_09 | dt_06

    # 8. 综合评分排名选号
    sorted_nums = sorted(scores.items(), key=lambda x: -x[1])
    top20_by_score = [n for n, _ in sorted_nums[:20]]
    top30_by_score = [n for n, _ in sorted_nums[:30]]

    # 9. 区间平衡调整
    def zone_balance(nums, target_per_zone=5):
        zones = {0: [], 1: [], 2: [], 3: []}
        for n in nums:
            zones[(n-1)//20].append(n)
        return {f'{z*20+1}-{(z+1)*20}': len(v) for z, v in zones.items()}

    return {
        'num_counter': dict(num_counter.most_common()),
        'scores': {n: round(s, 2) for n, s in sorted_nums[:40]},
        'top20_by_score': sorted(top20_by_score),
        'top30_by_score': sorted(top30_by_score),
        'pool_we_union_05_06': sorted(pool_we_union),
        'pool_we_intersect_02_08': sorted(pool_we_intersect),
        'pool_cross_best': sorted(pool_cross_best),
        'pool_cross_2nd': sorted(pool_cross_2nd),
        'zone_top20': zone_balance(top20_by_score),
        'zone_we_union': zone_balance(pool_we_union),
        'last_draw': {'date': last_date, 'numbers': last_nums},
        'absence_top10': sorted(absence.items(), key=lambda x: -x[1])[:10],
    }


def main():
    print('[1/6] 加载数据...')
    data = load_data()
    print(f'  共 {len(data)} 期数据，最新: {data[-1][0]}')

    print('[2/6] 号码频率分析...')
    freq = analyze_number_frequency(data, recent_n=30)

    print('[3/6] 结构特征分析...')
    consec = analyze_consecutive_numbers(data, recent_n=30)
    odd_even = analyze_odd_even(data, recent_n=30)
    sum_val = analyze_sum_value(data, recent_n=30)
    gaps = analyze_gap_patterns(data, recent_n=30)
    repeats = analyze_repeat_from_previous(data, recent_n=30)
    absence = analyze_number_absence(data)
    zone_trans = analyze_zone_transitions(data, recent_n=30)

    print('[4/6] 加载2026-02-24预测...')
    preds_0224 = load_predictions_for_date('2026-02-24')
    print(f'  共 {len(preds_0224)} 条预测记录')

    print('[5/6] 构建选号策略...')
    strategy = build_2024_strategy(data, preds_0224)

    print('[6/6] 输出分析结果...')

    # 输出结构化结果
    output = {
        'data_range': f'{data[0][0]} 至 {data[-1][0]}',
        'total_draws': len(data),
        'frequency_analysis': {
            'hot_numbers_recent30': sorted(
                [(n, d['recent_count'], round(d['recent_freq'], 4), round(d['deviation'], 4))
                 for n, d in freq.items()],
                key=lambda x: -x[2]
            )[:15],
            'cold_numbers_recent30': sorted(
                [(n, d['recent_count'], round(d['recent_freq'], 4), round(d['deviation'], 4))
                 for n, d in freq.items()],
                key=lambda x: x[2]
            )[:15],
        },
        'consecutive_analysis': consec,
        'odd_even_analysis': odd_even,
        'sum_analysis': {
            'avg_sum_all': round(sum_val['avg_sum_all'], 1),
            'avg_sum_recent': round(sum_val['avg_sum_recent'], 1),
            'std_all': round(sum_val['std_all'], 1),
            'recent_sums': sum_val['recent_sums'],
        },
        'gap_analysis': {k: round(v, 2) for k, v in gaps.items()},
        'repeat_analysis': repeats,
        'absence_top15': sorted(absence.items(), key=lambda x: -x[1])[:15],
        'zone_transitions': {str(k): [round(v, 2) for v in vals] for k, vals in zone_trans.items()},
        'strategy_2026_02_24': strategy,
    }

    # 保存JSON
    output_file = PROJECT_ROOT / 'Forecasted' / 'kl8' / 'deep_insights_results.json'
    with open(output_file, 'w') as f:
        json.dump(output, f, ensure_ascii=False, indent=2, default=str)
    print(f'结果已保存到 {output_file}')

    # 打印关键结果
    print('\n' + '='*60)
    print('关键分析结果摘要')
    print('='*60)

    print(f'\n📊 数据范围: {output["data_range"]} ({output["total_draws"]}期)')

    print(f'\n🔥 近30期热号 (出现频率最高):')
    for n, cnt, freq_val, dev in output['frequency_analysis']['hot_numbers_recent30'][:10]:
        print(f'  {n:2d}号: {cnt}次 (频率{freq_val:.3f}, 偏差{dev:+.4f})')

    print(f'\n❄️ 近30期冷号 (出现频率最低):')
    for n, cnt, freq_val, dev in output['frequency_analysis']['cold_numbers_recent30'][:10]:
        print(f'  {n:2d}号: {cnt}次 (频率{freq_val:.3f}, 偏差{dev:+.4f})')

    print(f'\n📈 连号特征:')
    print(f'  全量平均: {consec["avg_groups_all"]:.2f}组/期, {consec["avg_nums_in_groups_all"]:.2f}个号码在连号中')
    print(f'  近30期: {consec["avg_groups_recent"]:.2f}组/期, {consec["avg_nums_in_groups_recent"]:.2f}个号码在连号中')

    print(f'\n⚖️ 奇偶比:')
    print(f'  全量平均奇数: {odd_even["avg_odd_all"]:.2f}/20')
    print(f'  近30期平均奇数: {odd_even["avg_odd_recent"]:.2f}/20')

    print(f'\n➕ 和值:')
    print(f'  全量平均: {sum_val["avg_sum_all"]:.1f}, 近30期: {sum_val["avg_sum_recent"]:.1f}')

    print(f'\n🔄 与上期重复:')
    print(f'  全量平均: {repeats["avg_repeat_all"]:.2f}个, 近30期: {repeats["avg_repeat_recent"]:.2f}个')

    print(f'\n⏳ 当前最大遗漏号码:')
    for n, abs_val in output['absence_top15'][:10]:
        print(f'  {n:2d}号: 已{abs_val}期未出')

    print(f'\n🎯 2026-02-24 选号策略:')
    s = strategy
    print(f'  上期开奖({s["last_draw"]["date"]}): {s["last_draw"]["numbers"]}')
    print(f'\n  [策略A] 综合评分Top20: {s["top20_by_score"]}')
    print(f'  区间分布: {s["zone_top20"]}')
    print(f'\n  [策略B] WE(0.5+0.6)并集({len(s["pool_we_union_05_06"])}个): {s["pool_we_union_05_06"]}')
    print(f'  [策略C] WE(0.2∩0.8)核心({len(s["pool_we_intersect_02_08"])}个): {s["pool_we_intersect_02_08"]}')
    print(f'  [策略D] 跨模型最优 WE(0.6)+RT(0.7) ({len(s["pool_cross_best"])}个): {s["pool_cross_best"]}')
    print(f'  [策略E] 跨模型次优 RT(0.9)+DT(0.6) ({len(s["pool_cross_2nd"])}个): {s["pool_cross_2nd"]}')

    # 推荐20个号码
    print(f'\n  [最终推荐] 综合评分Top20: {s["top20_by_score"]}')


if __name__ == '__main__':
    main()
