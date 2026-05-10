#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
KL8 历史开奖深度统计分析引擎

维度：和值、尾号、升平降、跨距、4/8分区、号段、奇偶、
      历史跟随、质数合数、1-20定位、AC值、连号个数
"""

import pandas as pd
import numpy as np
from collections import Counter, defaultdict
from pathlib import Path
from itertools import combinations

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = PROJECT_ROOT / "Data" / "kl8_data.csv"

PRIMES = {2,3,5,7,11,13,17,19,23,29,31,37,41,43,47,53,59,61,67,71,73,79}


def load_data():
    """Load KL8 history. Time-axis = ``issue`` (gap-free across 春节/国庆 holidays)."""
    df = pd.read_csv(DATA_FILE)
    df['date'] = pd.to_datetime(df['date'])
    df = (
        df.sort_values('issue')
          .drop_duplicates(subset='issue', keep='last')
          .reset_index(drop=True)
    )
    target_cols = [f'num_{i}' for i in range(1, 21)]
    return df, target_cols


def get_nums(row, target_cols):
    return sorted([int(row[c]) for c in target_cols])


# ============================================================
# 特征计算
# ============================================================

def calc_sum(nums):
    """和值"""
    return sum(nums)

def calc_span(nums):
    """跨距 = max - min"""
    return max(nums) - min(nums)

def calc_odd_even(nums):
    """奇偶比"""
    odd = sum(1 for n in nums if n % 2 == 1)
    return odd, 20 - odd  # (奇, 偶)

def calc_prime_composite(nums):
    """质合比"""
    prime_count = sum(1 for n in nums if n in PRIMES)
    return prime_count, 20 - prime_count

def calc_zones_4(nums):
    """4分区 (1-20, 21-40, 41-60, 61-80)"""
    zones = [0, 0, 0, 0]
    for n in nums:
        zones[(n-1)//20] += 1
    return tuple(zones)

def calc_zones_8(nums):
    """8分区 (每10个)"""
    zones = [0]*8
    for n in nums:
        zones[min((n-1)//10, 7)] += 1
    return tuple(zones)

def calc_segments(nums):
    """号段分析: 小(1-27), 中(28-54), 大(55-80)"""
    small = sum(1 for n in nums if n <= 27)
    mid = sum(1 for n in nums if 28 <= n <= 54)
    big = sum(1 for n in nums if n >= 55)
    return small, mid, big

def calc_tails(nums):
    """尾号分布 (0-9)"""
    tails = Counter(n % 10 for n in nums)
    return tails

def calc_consecutive(nums):
    """连号个数和组"""
    s = sorted(nums)
    groups = []
    current = [s[0]]
    for i in range(1, len(s)):
        if s[i] == s[i-1] + 1:
            current.append(s[i])
        else:
            if len(current) >= 2:
                groups.append(tuple(current))
            current = [s[i]]
    if len(current) >= 2:
        groups.append(tuple(current))
    total_consec = sum(len(g) for g in groups)
    return total_consec, groups

def calc_ac_value(nums):
    """AC值 = 不同差值数 - (20-1)"""
    diffs = set()
    for a, b in combinations(nums, 2):
        diffs.add(abs(a - b))
    return len(diffs) - 19  # 20个号码，减去19

def calc_rise_fall(prev_nums, curr_nums):
    """升平降: 对比上期，每个位置上升/持平/下降"""
    if prev_nums is None:
        return None, None, None
    rise = sum(1 for a, b in zip(prev_nums, curr_nums) if b > a)
    flat = sum(1 for a, b in zip(prev_nums, curr_nums) if b == a)
    fall = sum(1 for a, b in zip(prev_nums, curr_nums) if b < a)
    return rise, flat, fall

def calc_follow_pairs(prev_nums, curr_nums):
    """历史跟随: 上期出现的号码中，本期继续出现的"""
    return len(set(prev_nums) & set(curr_nums))

def calc_position_range(nums):
    """1-20定位: 每个位置的号码范围统计"""
    return {i+1: nums[i] for i in range(20)}


# ============================================================
# 全量统计
# ============================================================

def compute_all_features(df, target_cols, lookback=None):
    """计算全量历史特征"""
    if lookback:
        df = df.tail(lookback).reset_index(drop=True)

    features = []
    prev_nums = None

    for idx, (_, row) in enumerate(df.iterrows()):
        nums = get_nums(row, target_cols)
        f = {
            'date': row['date'],
            'sum': calc_sum(nums),
            'span': calc_span(nums),
            'odd': calc_odd_even(nums)[0],
            'even': calc_odd_even(nums)[1],
            'prime': calc_prime_composite(nums)[0],
            'composite': calc_prime_composite(nums)[1],
            'ac': calc_ac_value(nums),
        }

        # 分区
        z4 = calc_zones_4(nums)
        for i in range(4):
            f[f'zone4_{i+1}'] = z4[i]
        z8 = calc_zones_8(nums)
        for i in range(8):
            f[f'zone8_{i+1}'] = z8[i]

        # 号段
        s, m, b = calc_segments(nums)
        f['seg_small'] = s
        f['seg_mid'] = m
        f['seg_big'] = b

        # 尾号
        tails = calc_tails(nums)
        for t in range(10):
            f[f'tail_{t}'] = tails.get(t, 0)

        # 连号
        consec_count, consec_groups = calc_consecutive(nums)
        f['consec_count'] = consec_count
        f['consec_groups'] = len(consec_groups)

        # 升平降
        rise, flat, fall = calc_rise_fall(prev_nums, nums)
        f['rise'] = rise
        f['flat'] = flat
        f['fall'] = fall

        # 跟随
        f['follow'] = calc_follow_pairs(prev_nums, nums) if prev_nums else 0

        prev_nums = nums
        features.append(f)

    return pd.DataFrame(features)


def predict_ranges(feat_df, lookback=30):
    """基于近N期统计，预测下期各特征的范围"""
    recent = feat_df.tail(lookback)
    predictions = {}

    for col in ['sum', 'span', 'odd', 'prime', 'ac', 'consec_count', 'follow',
                'zone4_1', 'zone4_2', 'zone4_3', 'zone4_4',
                'seg_small', 'seg_mid', 'seg_big']:
        vals = recent[col].dropna()
        if len(vals) == 0:
            continue
        predictions[col] = {
            'mean': round(vals.mean(), 1),
            'std': round(vals.std(), 1),
            'min': int(vals.min()),
            'max': int(vals.max()),
            'p25': round(vals.quantile(0.25), 1),
            'p75': round(vals.quantile(0.75), 1),
            'last': round(vals.iloc[-1], 1),
            'trend_3': round(vals.tail(3).mean() - vals.mean(), 1),
        }

    # 尾号分布
    tail_means = {}
    for t in range(10):
        col = f'tail_{t}'
        if col in recent.columns:
            tail_means[t] = round(recent[col].mean(), 2)
    predictions['tail_distribution'] = tail_means

    return predictions


def score_number_by_stats(n, predictions, feat_df):
    """基于统计特征，评估号码n的选入概率调整。连续量化，不用硬阈值。"""
    score = 0.0
    details = []

    # --- 奇偶均值回归 ---
    if 'odd' in predictions:
        last_odd = predictions['odd']['last']
        mean_odd = predictions['odd']['mean']
        deviation = last_odd - mean_odd  # 正=偏奇, 负=偏偶
        if n % 2 == 0 and deviation > 0:
            s = deviation * 0.8
            score += s
            details.append(f'even_rv({last_odd:.0f}odd)')
        elif n % 2 == 1 and deviation < 0:
            s = abs(deviation) * 0.8
            score += s
            details.append(f'odd_rv({last_odd:.0f}odd)')
        elif n % 2 == 0 and deviation < -1:
            score -= abs(deviation) * 0.3
        elif n % 2 == 1 and deviation > 1:
            score -= deviation * 0.3

    # --- 质合均值回归 ---
    if 'prime' in predictions:
        last_prime = predictions['prime']['last']
        mean_prime = predictions['prime']['mean']
        dev = last_prime - mean_prime
        is_prime = n in PRIMES
        if is_prime and dev < 0:
            score += abs(dev) * 0.6
            details.append(f'prime_rv({last_prime:.0f}p)')
        elif not is_prime and dev > 0:
            score += dev * 0.6
            details.append(f'comp_rv({last_prime:.0f}p)')

    # --- 4分区均衡 (连续评分) ---
    for z in range(1, 5):
        key = f'zone4_{z}'
        if key in predictions:
            lo, hi = (z-1)*20+1, z*20
            if lo <= n <= hi:
                zone_mean = predictions[key]['mean']
                zone_last = predictions[key]['last']
                deficit = zone_mean - zone_last  # 正=亏缺，负=过剩
                score += deficit * 1.5
                if abs(deficit) >= 0.5:
                    details.append(f'z{z}({"+" if deficit>0 else ""}{deficit:.1f})')

    # --- 号段均衡 ---
    if n <= 27:
        seg = 'seg_small'
    elif n <= 54:
        seg = 'seg_mid'
    else:
        seg = 'seg_big'
    if seg in predictions:
        seg_mean = predictions[seg]['mean']
        seg_last = predictions[seg]['last']
        deficit = seg_mean - seg_last
        score += deficit * 1.0
        if abs(deficit) >= 0.5:
            details.append(f'{seg[:5]}({"+" if deficit>0 else ""}{deficit:.1f})')

    # --- 尾号均衡 ---
    tail = n % 10
    if 'tail_distribution' in predictions:
        tail_mean = predictions['tail_distribution'].get(tail, 2.0)
        recent_tail_col = f'tail_{tail}'
        if recent_tail_col in feat_df.columns:
            last3_avg = feat_df[recent_tail_col].tail(3).mean()
            deficit = tail_mean - last3_avg
            score += deficit * 1.2
            if abs(deficit) >= 0.3:
                details.append(f't{tail}({"+" if deficit>0 else ""}{deficit:.1f})')

    # --- 升平降趋势 (震荡回归) ---
    if 'rise' in feat_df.columns:
        last_rise = feat_df['rise'].tail(1).values[0] if pd.notna(feat_df['rise'].tail(1).values[0]) else 10
        # 如果上期大幅上升(>14), 本期可能回落 -> 小号加分
        if last_rise >= 14 and n <= 40:
            score += 1.5
            details.append(f'fall_exp(rise={last_rise:.0f})')
        elif last_rise <= 6 and n >= 41:
            score += 1.5
            details.append(f'rise_exp(rise={last_rise:.0f})')

    # --- 跟随信号 ---
    if 'follow' in predictions:
        follow_mean = predictions['follow']['mean']
        # 上期出现的号码有 follow_mean/20 概率继续出现
        if len(feat_df) > 0:
            last_nums_row = feat_df.iloc[-1]
            # 从特征df无法直接获取号码，用date关联
            pass

    # --- AC值趋势 ---
    if 'ac' in predictions:
        ac_trend = predictions['ac']['trend_3']
        ac_last = predictions['ac']['last']
        ac_mean = predictions['ac']['mean']
        # AC偏高 -> 号码分散 -> 各区均匀; AC偏低 -> 号码集中
        if ac_last > ac_mean + 3:
            # 分散趋势，边缘号码加分
            if n <= 10 or n >= 71:
                score += 1.0
                details.append(f'AC_spread({ac_last:.0f})')
        elif ac_last < ac_mean - 3:
            # 集中趋势，中间号码加分
            if 25 <= n <= 55:
                score += 1.0
                details.append(f'AC_cluster({ac_last:.0f})')

    # --- 连号信号 ---
    if 'consec_count' in predictions:
        consec_last = predictions['consec_count']['last']
        consec_mean = predictions['consec_count']['mean']
        # 上期连号多 -> 本期可能回落; 少 -> 可能补涨
        # 这个信号影响连号对选取，在外部处理

    return score, details


def run_stats_analysis(target_date='2026-03-06'):
    """运行完整统计分析并输出"""
    df, target_cols = load_data()
    train_df = df[df['date'] < target_date].copy()

    print(f"{'='*70}")
    print(f"KL8 历史统计深度分析 — {target_date}")
    print(f"{'='*70}")
    print(f"数据: {len(train_df)} 期")
    print()

    # 全量特征
    feat_df = compute_all_features(train_df, target_cols)
    feat_recent = feat_df.tail(30)

    # 最近5期详情
    print("=== 最近5期详情 ===")
    for _, row in feat_df.tail(5).iterrows():
        d = row['date'].strftime('%Y-%m-%d') if hasattr(row['date'], 'strftime') else str(row['date'])
        print(f"  {d}: sum={row['sum']:.0f} span={row['span']:.0f} "
              f"odd:even={row['odd']:.0f}:{row['even']:.0f} "
              f"prime:comp={row['prime']:.0f}:{row['composite']:.0f} "
              f"AC={row['ac']:.0f} consec={row['consec_count']:.0f} "
              f"follow={row['follow']:.0f} "
              f"z4=[{row['zone4_1']:.0f},{row['zone4_2']:.0f},{row['zone4_3']:.0f},{row['zone4_4']:.0f}] "
              f"seg=[{row['seg_small']:.0f},{row['seg_mid']:.0f},{row['seg_big']:.0f}]")

    print()

    # 预测范围
    predictions = predict_ranges(feat_df, lookback=30)

    print("=== 下期特征预测范围 (基于近30期) ===")
    for key in ['sum', 'span', 'odd', 'prime', 'ac', 'consec_count', 'follow']:
        if key in predictions:
            p = predictions[key]
            trend = p['trend_3']
            trend_str = f"{'↑' if trend > 0 else '↓'}{abs(trend):.1f}" if trend != 0 else "→"
            print(f"  {key:15s}: mean={p['mean']:.1f} [{p['p25']:.0f}~{p['p75']:.0f}] last={p['last']:.0f} trend={trend_str}")

    print()

    # 分区预测
    print("=== 分区预测 ===")
    for z in range(1, 5):
        key = f'zone4_{z}'
        lo, hi = (z-1)*20+1, z*20
        if key in predictions:
            p = predictions[key]
            print(f"  Zone {z} ({lo:2d}-{hi:2d}): mean={p['mean']:.1f} last={p['last']:.0f} "
                  f"{'DEFICIT' if p['last'] < p['mean']-1 else 'EXCESS' if p['last'] > p['mean']+1 else 'OK'}")

    print()

    # 尾号分析
    print("=== 尾号分布 (近30期均值 vs 近3期) ===")
    tail_preds = predictions.get('tail_distribution', {})
    for t in range(10):
        mean_30 = tail_preds.get(t, 2.0)
        col = f'tail_{t}'
        if col in feat_df.columns:
            last3 = feat_df[col].tail(3).mean()
            status = 'COLD' if last3 < mean_30 * 0.5 else 'HOT' if last3 > mean_30 * 1.5 else 'OK'
            print(f"  尾{t}: 30d_avg={mean_30:.1f} last3={last3:.1f} {status}")

    print()

    # 升平降分析
    print("=== 升平降趋势 (近10期) ===")
    for _, row in feat_df.tail(10).iterrows():
        if pd.notna(row.get('rise')):
            d = row['date'].strftime('%m-%d') if hasattr(row['date'], 'strftime') else str(row['date'])[-5:]
            print(f"  {d}: ↑{row['rise']:.0f} →{row['flat']:.0f} ↓{row['fall']:.0f}")

    print()

    # 号码评分
    print("=== 统计信号评分 (每个号码 1-80) ===")
    stat_scores = {}
    stat_details = {}
    for n in range(1, 81):
        s, d = score_number_by_stats(n, predictions, feat_df)
        stat_scores[n] = s
        stat_details[n] = d

    # 排序
    sorted_stats = sorted(stat_scores.items(), key=lambda x: -x[1])
    print("  Top-20 (统计信号最佳):")
    for n, s in sorted_stats[:20]:
        dets = ', '.join(stat_details[n][:4])
        print(f"    #{n:2d} score={s:+.1f} [{dets}]")

    print()
    print("  Bottom-10 (统计信号最差):")
    for n, s in sorted_stats[-10:]:
        dets = ', '.join(stat_details[n][:3])
        print(f"    #{n:2d} score={s:+.1f} [{dets}]")

    return stat_scores, stat_details, predictions, feat_df


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--date', type=str, default='2026-03-06')
    args = parser.parse_args()
    run_stats_analysis(args.date)
