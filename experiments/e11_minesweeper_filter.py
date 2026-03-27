#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E11: 扫雷式号码淘汰 — 用"不可能模式"过滤预测

核心思路: 实际开奖20个号码有结构约束, 某些模式极少出现。
         用这些约束淘汰WE预测中的"不可能号码"。

研究:
  Phase 1: 发现所有不可能/极少模式 (201天历史)
  Phase 2: 量化每条规则的淘汰力和精度
  Phase 3: 组合规则回测 + 3-fold CV + WF
  Phase 4: 可视化
"""

import sys
from pathlib import Path
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
from scipy import stats as sp_stats

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from Tools.accuracy_first_engine import (
    load_data, load_predictions_raw, get_actual,
    compute_exact_hit_p_value,
    PRED_DIR, BACKTEST_BASELINE_HIT_RATE as BASELINE,
)
from Tools.we_grid_picker import _load_we_matrix, QUANTILES
from kl8Forecasting.backtest_window import resolve_backtest_dates

PRIMES = {2,3,5,7,11,13,17,19,23,29,31,37,41,43,47,53,59,61,67,71,73,79}


# ============================================================
# Phase 1: 发现不可能模式
# ============================================================

def analyze_draw_patterns(df: pd.DataFrame, target_cols: list[str],
                          dates: list[str]) -> dict:
    """统计201天开奖的所有结构特征."""
    print("\n" + "=" * 80)
    print("Phase 1: 开奖号码的结构特征 (201天)")
    print("=" * 80)

    stats = {
        'overlap_with_prev': [],     # 与前一天重叠数
        'max_consecutive_run': [],   # 最长连续run
        'odd_count': [],             # 奇数个数
        'high_count': [],            # 大号(>40)个数
        'min_gap': [],               # 最小间距
        'max_gap': [],               # 最大间距
        'sum_total': [],             # 号码总和
        'prime_count': [],           # 质数个数
        'tail_max': [],              # 尾数最多出现次数
        'tail_zero_count': [],       # 缺失尾数数
        'decade_max': [],            # 十位段最多个数
        'decade_zero': [],           # 空十位段数
        'row_max_hit': [],           # WE单行最多命中
    }

    prev_actual = None
    actuals = []

    for date_str in dates:
        actual = get_actual(df, target_cols, date_str)
        if actual is None:
            prev_actual = None
            continue

        nums = sorted(actual)
        actuals.append(nums)

        # 1. 与前天重叠
        if prev_actual is not None:
            overlap = len(actual & prev_actual)
            stats['overlap_with_prev'].append(overlap)

        # 2. 最长连续run
        max_run = 1
        cur_run = 1
        for i in range(1, len(nums)):
            if nums[i] == nums[i-1] + 1:
                cur_run += 1
                max_run = max(max_run, cur_run)
            else:
                cur_run = 1
        stats['max_consecutive_run'].append(max_run)

        # 3. 奇偶
        odd = sum(1 for n in nums if n % 2 == 1)
        stats['odd_count'].append(odd)

        # 4. 大小
        high = sum(1 for n in nums if n > 40)
        stats['high_count'].append(high)

        # 5. 间距
        gaps = [nums[i] - nums[i-1] for i in range(1, len(nums))]
        stats['min_gap'].append(min(gaps))
        stats['max_gap'].append(max(gaps))

        # 6. 总和
        stats['sum_total'].append(sum(nums))

        # 7. 质数
        prime_cnt = sum(1 for n in nums if n in PRIMES)
        stats['prime_count'].append(prime_cnt)

        # 8. 尾数分布 (0-9)
        tails = Counter(n % 10 for n in nums)
        stats['tail_max'].append(max(tails.values()))
        stats['tail_zero_count'].append(10 - len(tails))

        # 9. 十位段分布 (1-10, 11-20, ..., 71-80)
        decades = Counter((n - 1) // 10 for n in nums)
        stats['decade_max'].append(max(decades.values()))
        stats['decade_zero'].append(8 - len(decades))

        # 10. WE单行最多命中
        we = _load_we_matrix(date_str)
        if we is not None:
            row_hits = []
            for q in QUANTILES:
                if q in we:
                    h = sum(1 for v in we[q] if v in actual)
                    row_hits.append(h)
            stats['row_max_hit'].append(max(row_hits) if row_hits else 0)

        prev_actual = actual

    # 输出每个特征的分布
    print(f"\n  {'特征':<25} {'min':>5} {'p5':>5} {'p25':>5} {'med':>5} "
          f"{'p75':>5} {'p95':>5} {'max':>5} {'mean':>6}")
    print("  " + "-" * 80)

    rules = {}
    for key, vals in stats.items():
        if not vals:
            continue
        arr = np.array(vals)
        p5, p25, med, p75, p95 = np.percentile(arr, [5, 25, 50, 75, 95])
        print(f"  {key:<25} {arr.min():>5.0f} {p5:>5.1f} {p25:>5.1f} "
              f"{med:>5.1f} {p75:>5.1f} {p95:>5.1f} {arr.max():>5.0f} {arr.mean():>5.1f}")
        rules[key] = {
            'min': float(arr.min()), 'max': float(arr.max()),
            'p1': float(np.percentile(arr, 1)),
            'p5': float(p5), 'p95': float(p95),
            'p99': float(np.percentile(arr, 99)),
            'mean': float(arr.mean()),
        }

    return rules, stats


def derive_rules(rules: dict) -> list[dict]:
    """从历史统计推导淘汰规则."""
    print("\n" + "=" * 80)
    print("Phase 1b: 推导扫雷规则")
    print("=" * 80)

    minesweeper_rules = []

    # 规则1: 与昨天重叠不超过max(历史)
    r = rules.get('overlap_with_prev', {})
    minesweeper_rules.append({
        'name': 'overlap_cap',
        'desc': f"与昨天重叠≤{r.get('max', 15):.0f}个",
        'max_overlap': int(r.get('max', 15)),
        'p99': int(r.get('p99', 13)),
    })

    # 规则2: 连续run≤max(历史)
    r = rules.get('max_consecutive_run', {})
    minesweeper_rules.append({
        'name': 'consecutive_cap',
        'desc': f"最长连续run≤{r.get('max', 8):.0f}",
        'max_run': int(r.get('max', 8)),
        'p99': int(r.get('p99', 6)),
    })

    # 规则3: 奇数个数在[min, max]
    r = rules.get('odd_count', {})
    minesweeper_rules.append({
        'name': 'odd_range',
        'desc': f"奇数个数∈[{r.get('min', 4):.0f}, {r.get('max', 16):.0f}]",
        'min_odd': int(r.get('min', 4)),
        'max_odd': int(r.get('max', 16)),
    })

    # 规则4: 大号个数在[min, max]
    r = rules.get('high_count', {})
    minesweeper_rules.append({
        'name': 'high_range',
        'desc': f"大号(>40)个数∈[{r.get('min', 3):.0f}, {r.get('max', 17):.0f}]",
        'min_high': int(r.get('min', 3)),
        'max_high': int(r.get('max', 17)),
    })

    # 规则5: 十位段不能全空或全满
    r = rules.get('decade_max', {})
    minesweeper_rules.append({
        'name': 'decade_cap',
        'desc': f"单十位段最多{r.get('max', 6):.0f}个",
        'max_per_decade': int(r.get('max', 6)),
    })

    # 规则6: 尾数不能太集中
    r = rules.get('tail_max', {})
    minesweeper_rules.append({
        'name': 'tail_cap',
        'desc': f"单尾数最多{r.get('max', 5):.0f}个",
        'max_per_tail': int(r.get('max', 5)),
    })

    # 规则7: WE单行最多命中
    r = rules.get('row_max_hit', {})
    minesweeper_rules.append({
        'name': 'row_hit_cap',
        'desc': f"WE单行最多命中{r.get('max', 10):.0f}个",
        'max_row_hit': int(r.get('max', 10)),
    })

    # 规则8: 总和范围
    r = rules.get('sum_total', {})
    minesweeper_rules.append({
        'name': 'sum_range',
        'desc': f"号码总和∈[{r.get('min', 500):.0f}, {r.get('max', 1100):.0f}]",
        'min_sum': int(r.get('min', 500)),
        'max_sum': int(r.get('max', 1100)),
    })

    # 规则9: 质数个数范围
    r = rules.get('prime_count', {})
    minesweeper_rules.append({
        'name': 'prime_range',
        'desc': f"质数个数∈[{r.get('min', 1):.0f}, {r.get('max', 10):.0f}]",
        'min_prime': int(r.get('min', 1)),
        'max_prime': int(r.get('max', 10)),
    })

    print(f"\n  共{len(minesweeper_rules)}条规则:")
    for i, rule in enumerate(minesweeper_rules, 1):
        print(f"  {i}. {rule['desc']}")

    return minesweeper_rules


# ============================================================
# Phase 2: 量化每条规则的淘汰力
# ============================================================

def evaluate_single_rules(
    df: pd.DataFrame, target_cols: list[str], dates: list[str],
    minesweeper_rules: list[dict], stats: dict,
) -> None:
    """评估每条规则单独应用时的淘汰力."""
    print("\n" + "=" * 80)
    print("Phase 2: 单条规则淘汰力评估")
    print("=" * 80)

    # 对于每条规则, 统计:
    # - 在Top-20预测中, 有多少天会触发排除?
    # - 排除的号码中命中/未命中各多少?
    # 但规则是约束集合整体, 不是约束单个号码...
    # 需要转换: 如果Top-20违反规则, 找到使其合规的最小修改

    # 更实际的方法: 对每条规则, 看WE预测Top-20违反的频率
    print(f"\n  每条规则在Top-20/Top-10预测上的违反频率:")
    print(f"  {'规则':<25} {'Top-20违反天':>12} {'Top-10违反天':>12}")
    print("  " + "-" * 55)

    prev_actual = None

    for rule in minesweeper_rules:
        violations_20 = 0
        violations_10 = 0
        total = 0

        prev_actual_set = None
        for date_str in dates:
            actual = get_actual(df, target_cols, date_str)
            pred = load_predictions_raw(date_str)
            if actual is None or pred is None:
                prev_actual_set = None
                continue

            # 构建WE Top-20 (按频率排序)
            num_freq = Counter()
            for model in pred:
                for q, data in pred[model].items():
                    for n in data['set']:
                        num_freq[n] += 1
            top20 = sorted(num_freq.keys(), key=lambda n: -num_freq[n])[:20]
            top10 = top20[:10]
            total += 1

            for topk, label in [(top20, 20), (top10, 10)]:
                violated = False
                nums = sorted(topk)

                if rule['name'] == 'overlap_cap' and prev_actual_set is not None:
                    overlap = len(set(nums) & prev_actual_set)
                    if overlap > rule['max_overlap']:
                        violated = True

                elif rule['name'] == 'consecutive_cap':
                    max_run = 1
                    cur = 1
                    for i in range(1, len(nums)):
                        if nums[i] == nums[i-1] + 1:
                            cur += 1
                            max_run = max(max_run, cur)
                        else:
                            cur = 1
                    if max_run > rule['max_run']:
                        violated = True

                elif rule['name'] == 'odd_range':
                    odd = sum(1 for n in nums if n % 2 == 1)
                    if odd < rule['min_odd'] or odd > rule['max_odd']:
                        violated = True

                elif rule['name'] == 'high_range':
                    high = sum(1 for n in nums if n > 40)
                    if high < rule['min_high'] or high > rule['max_high']:
                        violated = True

                elif rule['name'] == 'decade_cap':
                    decades = Counter((n - 1) // 10 for n in nums)
                    if decades and max(decades.values()) > rule['max_per_decade']:
                        violated = True

                elif rule['name'] == 'tail_cap':
                    tails = Counter(n % 10 for n in nums)
                    if tails and max(tails.values()) > rule['max_per_tail']:
                        violated = True

                elif rule['name'] == 'sum_range':
                    s = sum(nums)
                    if s < rule['min_sum'] or s > rule['max_sum']:
                        violated = True

                elif rule['name'] == 'prime_range':
                    pc = sum(1 for n in nums if n in PRIMES)
                    if pc < rule['min_prime'] or pc > rule['max_prime']:
                        violated = True

                if violated:
                    if label == 20:
                        violations_20 += 1
                    else:
                        violations_10 += 1

            prev_actual_set = actual

        print(f"  {rule['name']:<25} {violations_20:>5}/{total} ({violations_20/total*100:>4.0f}%)"
              f"   {violations_10:>5}/{total} ({violations_10/total*100:>4.0f}%)")


# ============================================================
# Phase 2b: 号码级淘汰测试
# ============================================================

def evaluate_number_elimination(
    df: pd.DataFrame, target_cols: list[str], dates: list[str],
) -> dict:
    """实际应用扫雷规则淘汰号码, 测量效果."""
    print("\n" + "=" * 80)
    print("Phase 2b: 号码级淘汰 — 边际号码排除效果")
    print("=" * 80)

    # 策略: 从80个号码中, 用规则排除"不可能"号码
    # 规则A: 排除使连续run>6的号码 (如果已有1,2,3,4,5,6, 则排除7)
    # 规则B: 排除使某尾数>4的号码
    # 规则C: 排除使某十位段>5的号码
    # 规则D: 排除与昨天重叠>12的号码

    # 但问题: 这些规则约束的是最终选出的20个, 不是单个号码
    # 真正的淘汰逻辑: 从候选池中贪心选号, 每选一个号检查是否违反规则

    # 更简单的测试: 直接看80个号码中, 有多少因为规则可以提前排除
    # 例如: 如果昨天开了1-10, 今天不太可能再开全部1-10

    # 实际上最有价值的淘汰: 基于"与昨天重叠不超过N"
    print(f"\n  策略: 如果昨天开了某号码, 今天该号码命中率是否更低?")

    prev_actual = None
    in_prev_hit, in_prev_total = 0, 0
    not_prev_hit, not_prev_total = 0, 0

    for date_str in dates:
        actual = get_actual(df, target_cols, date_str)
        if actual is None:
            prev_actual = None
            continue
        if prev_actual is not None:
            for n in range(1, 81):
                if n in prev_actual:
                    in_prev_total += 1
                    if n in actual: in_prev_hit += 1
                else:
                    not_prev_total += 1
                    if n in actual: not_prev_hit += 1
        prev_actual = actual

    in_rate = in_prev_hit / in_prev_total if in_prev_total else 0
    not_rate = not_prev_hit / not_prev_total if not_prev_total else 0
    print(f"    昨天开过的号码今天命中率: {in_rate:.1%} ({in_prev_hit}/{in_prev_total})")
    print(f"    昨天没开的号码今天命中率: {not_rate:.1%} ({not_prev_hit}/{not_prev_total})")
    print(f"    差异: {in_rate - not_rate:+.1%}")
    p = sp_stats.binomtest(in_prev_hit, in_prev_total, 0.25, 'two-sided').pvalue
    print(f"    p值(vs 25%): {p:.4f}")

    # 2天前开过的
    print(f"\n  扩展: N天前开过的号码, 今天命中率")
    print(f"  {'N天前':>6} {'命中率':>8} {'n':>6} {'vs基线':>8}")
    for lookback in [1, 2, 3, 5, 10]:
        h, t = 0, 0
        history = []
        for date_str in dates:
            actual = get_actual(df, target_cols, date_str)
            if actual is None:
                history = []
                continue
            if len(history) >= lookback:
                prev_set = history[-lookback]
                for n in prev_set:
                    t += 1
                    if n in actual: h += 1
            history.append(actual)

        if t > 0:
            r = h / t
            print(f"  {lookback:>5}天 {r:>7.1%} {t:>6} {r - 0.25:>+7.1%}")

    return {}


# ============================================================
# Phase 3: 组合扫雷规则回测
# ============================================================

def backtest_minesweeper(
    df: pd.DataFrame, target_cols: list[str], dates: list[str],
) -> dict:
    """应用扫雷规则过滤Top-20, 测量命中率变化."""
    print("\n" + "=" * 80)
    print("Phase 3: 组合扫雷规则回测")
    print("=" * 80)

    # 策略: 从Top-30中贪心选20个, 跳过违反规则的号码
    # 规则:
    #   R1: 不选使连续run>6的号码
    #   R2: 不选使某尾数>4的号码
    #   R3: 不选使某十位段>5的号码
    #   R4: 不选使奇数>15或<5的号码

    prev_actual = None

    # 基线: 纯Top-20
    base_hits, base_total = 0, 0
    # 扫雷: 规则过滤后的Top-20
    mine_hits, mine_total = 0, 0
    # 对照: 扫雷排除的号码有多少实际命中
    excluded_hits, excluded_total = 0, 0

    records_base = []
    records_mine = []

    for date_str in dates:
        actual = get_actual(df, target_cols, date_str)
        pred = load_predictions_raw(date_str)
        if actual is None or pred is None:
            prev_actual = None
            continue

        # 构建候选排序
        num_freq = Counter()
        for model in pred:
            for q, data in pred[model].items():
                for n in data['set']:
                    num_freq[n] += 1
        sorted_nums = sorted(num_freq.keys(), key=lambda n: -num_freq[n])

        # 基线Top-20
        top20_base = sorted_nums[:20]
        b_hits = len(set(top20_base) & actual)
        base_hits += b_hits
        base_total += len(top20_base)
        records_base.append({'pool': len(top20_base), 'hits': b_hits})

        # 扫雷选号: 从sorted_nums贪心选, 检查每条规则
        selected = []
        excluded = []
        for n in sorted_nums:
            if len(selected) >= 20:
                break

            # 模拟加入n后检查规则
            test_set = sorted(selected + [n])

            # R1: 连续run
            ok = True
            max_run = 1
            cur = 1
            for i in range(1, len(test_set)):
                if test_set[i] == test_set[i-1] + 1:
                    cur += 1
                    if cur > 6:
                        ok = False
                        break
                    max_run = max(max_run, cur)
                else:
                    cur = 1

            # R2: 尾数不超过4
            if ok:
                tails = Counter(x % 10 for x in test_set)
                if tails and max(tails.values()) > 4:
                    ok = False

            # R3: 十位段不超过5
            if ok:
                decades = Counter((x - 1) // 10 for x in test_set)
                if decades and max(decades.values()) > 5:
                    ok = False

            # R4: 奇数5-15
            if ok:
                odd = sum(1 for x in test_set if x % 2 == 1)
                if odd > 15 or odd < 5:
                    ok = False

            if ok:
                selected.append(n)
            else:
                excluded.append(n)
                if len(excluded) <= 10:  # 只记录前10个被排除的
                    excluded_total += 1
                    if n in actual:
                        excluded_hits += 1

        m_hits = len(set(selected) & actual)
        mine_hits += m_hits
        mine_total += len(selected)
        records_mine.append({'pool': len(selected), 'hits': m_hits})

        prev_actual = actual

    base_rate = base_hits / base_total if base_total else 0
    mine_rate = mine_hits / mine_total if mine_total else 0
    excl_rate = excluded_hits / excluded_total if excluded_total else 0

    base_p = compute_exact_hit_p_value(records_base)
    mine_p = compute_exact_hit_p_value(records_mine)

    print(f"\n  {'策略':<20} {'命中率':>8} {'总命中':>8} {'总选号':>8} {'p值':>10}")
    print("  " + "-" * 60)
    print(f"  {'纯Top-20(基线)':<20} {base_rate:>7.1%} {base_hits:>8} {base_total:>8} {base_p:>9.4f}")
    print(f"  {'扫雷Top-20':<20} {mine_rate:>7.1%} {mine_hits:>8} {mine_total:>8} {mine_p:>9.4f}")
    print(f"  {'被排除号码':<20} {excl_rate:>7.1%} {excluded_hits:>8} {excluded_total:>8}")
    print(f"\n  扫雷 vs 基线: {mine_rate - base_rate:+.2%}")

    # 更严格的规则
    print(f"\n  === 严格版: 连续run≤4, 尾数≤3, 十位段≤4 ===")
    mine2_hits, mine2_total = 0, 0
    records_mine2 = []

    for date_str in dates:
        actual = get_actual(df, target_cols, date_str)
        pred = load_predictions_raw(date_str)
        if actual is None or pred is None:
            continue

        num_freq = Counter()
        for model in pred:
            for q, data in pred[model].items():
                for n in data['set']:
                    num_freq[n] += 1
        sorted_nums = sorted(num_freq.keys(), key=lambda n: -num_freq[n])

        selected = []
        for n in sorted_nums:
            if len(selected) >= 20:
                break
            test_set = sorted(selected + [n])
            ok = True

            # 严格R1: run≤4
            cur = 1
            for i in range(1, len(test_set)):
                if test_set[i] == test_set[i-1] + 1:
                    cur += 1
                    if cur > 4:
                        ok = False; break
                else:
                    cur = 1

            # 严格R2: 尾数≤3
            if ok:
                tails = Counter(x % 10 for x in test_set)
                if tails and max(tails.values()) > 3:
                    ok = False

            # 严格R3: 十位段≤4
            if ok:
                decades = Counter((x - 1) // 10 for x in test_set)
                if decades and max(decades.values()) > 4:
                    ok = False

            if ok:
                selected.append(n)

        m2_hits = len(set(selected) & actual)
        mine2_hits += m2_hits
        mine2_total += len(selected)
        records_mine2.append({'pool': len(selected), 'hits': m2_hits})

    mine2_rate = mine2_hits / mine2_total if mine2_total else 0
    mine2_p = compute_exact_hit_p_value(records_mine2)
    print(f"  {'严格扫雷Top-20':<20} {mine2_rate:>7.1%} {mine2_hits:>8} {mine2_total:>8} {mine2_p:>9.4f}")
    print(f"  严格 vs 基线: {mine2_rate - base_rate:+.2%}")

    return {
        'base': {'rate': base_rate, 'p': base_p, 'records': records_base},
        'mine': {'rate': mine_rate, 'p': mine_p, 'records': records_mine},
        'mine_strict': {'rate': mine2_rate, 'p': mine2_p, 'records': records_mine2},
    }


# ============================================================
# Phase 3b: 3-fold CV
# ============================================================

def threefold_cv(
    df: pd.DataFrame, target_cols: list[str], dates: list[str],
) -> None:
    """3-fold CV验证扫雷规则."""
    print("\n" + "=" * 80)
    print("Phase 3b: 3-fold CV — 扫雷 vs 基线")
    print("=" * 80)

    # 收集每天的base/mine命中数
    daily_results = []
    for date_str in dates:
        actual = get_actual(df, target_cols, date_str)
        pred = load_predictions_raw(date_str)
        if actual is None or pred is None:
            continue

        num_freq = Counter()
        for model in pred:
            for q, data in pred[model].items():
                for n in data['set']:
                    num_freq[n] += 1
        sorted_nums = sorted(num_freq.keys(), key=lambda n: -num_freq[n])

        top20 = sorted_nums[:20]
        base_h = len(set(top20) & actual)

        # 扫雷
        selected = []
        for n in sorted_nums:
            if len(selected) >= 20:
                break
            test_set = sorted(selected + [n])
            ok = True
            cur = 1
            for i in range(1, len(test_set)):
                if test_set[i] == test_set[i-1] + 1:
                    cur += 1
                    if cur > 6: ok = False; break
                else: cur = 1
            if ok:
                tails = Counter(x % 10 for x in test_set)
                if tails and max(tails.values()) > 4: ok = False
            if ok:
                decades = Counter((x - 1) // 10 for x in test_set)
                if decades and max(decades.values()) > 5: ok = False
            if ok:
                selected.append(n)

        mine_h = len(set(selected) & actual)
        daily_results.append({'base': base_h, 'mine': mine_h})

    np.random.seed(42)
    indices = np.arange(len(daily_results))
    np.random.shuffle(indices)
    folds = np.array_split(indices, 3)

    for fold_idx in range(3):
        test_idx = folds[fold_idx]
        base_total = sum(daily_results[i]['base'] for i in test_idx)
        mine_total = sum(daily_results[i]['mine'] for i in test_idx)
        n = len(test_idx) * 20
        base_r = base_total / n
        mine_r = mine_total / n
        print(f"  Fold {fold_idx+1} ({len(test_idx)}天): "
              f"基线={base_r:.1%} 扫雷={mine_r:.1%} Δ={mine_r-base_r:+.1%}")


# ============================================================
# Phase 3c: Walk-Forward
# ============================================================

def walkforward(
    df: pd.DataFrame, target_cols: list[str], dates: list[str],
) -> None:
    """WF: 前半 vs 后半."""
    print("\n" + "=" * 80)
    print("Phase 3c: Walk-Forward验证")
    print("=" * 80)

    daily_results = []
    for date_str in dates:
        actual = get_actual(df, target_cols, date_str)
        pred = load_predictions_raw(date_str)
        if actual is None or pred is None:
            continue

        num_freq = Counter()
        for model in pred:
            for q, data in pred[model].items():
                for n in data['set']:
                    num_freq[n] += 1
        sorted_nums = sorted(num_freq.keys(), key=lambda n: -num_freq[n])

        top20 = sorted_nums[:20]
        base_h = len(set(top20) & actual)

        selected = []
        for n in sorted_nums:
            if len(selected) >= 20: break
            test_set = sorted(selected + [n])
            ok = True
            cur = 1
            for i in range(1, len(test_set)):
                if test_set[i] == test_set[i-1] + 1:
                    cur += 1
                    if cur > 6: ok = False; break
                else: cur = 1
            if ok:
                tails = Counter(x % 10 for x in test_set)
                if tails and max(tails.values()) > 4: ok = False
            if ok:
                decades = Counter((x - 1) // 10 for x in test_set)
                if decades and max(decades.values()) > 5: ok = False
            if ok:
                selected.append(n)

        mine_h = len(set(selected) & actual)
        daily_results.append({'base': base_h, 'mine': mine_h})

    mid = len(daily_results) // 2
    for label, subset in [('前半', daily_results[:mid]), ('后半', daily_results[mid:])]:
        n = len(subset) * 20
        base_t = sum(d['base'] for d in subset)
        mine_t = sum(d['mine'] for d in subset)
        print(f"  {label} ({len(subset)}天): 基线={base_t/n:.1%} 扫雷={mine_t/n:.1%} "
              f"Δ={mine_t/n - base_t/n:+.2%}")


# ============================================================
# Phase 4: 可视化
# ============================================================

def visualize(stats: dict) -> None:
    """生成关键分布图."""
    print("\n" + "=" * 80)
    print("Phase 4: 可视化")
    print("=" * 80)

    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(2, 3, figsize=(18, 10))

        # 1. 与昨天重叠数
        ax = axes[0, 0]
        vals = stats.get('overlap_with_prev', [])
        if vals:
            ax.hist(vals, bins=range(0, 18), color='steelblue', edgecolor='black')
            ax.axvline(np.mean(vals), color='red', linestyle='--',
                       label=f'mean={np.mean(vals):.1f}')
            ax.set_title('Overlap with Previous Day')
            ax.set_xlabel('# Overlapping Numbers')
            ax.legend()

        # 2. 最长连续run
        ax = axes[0, 1]
        vals = stats.get('max_consecutive_run', [])
        if vals:
            ax.hist(vals, bins=range(1, 10), color='coral', edgecolor='black')
            ax.set_title('Max Consecutive Run Length')
            ax.set_xlabel('Run Length')

        # 3. 奇数个数
        ax = axes[0, 2]
        vals = stats.get('odd_count', [])
        if vals:
            ax.hist(vals, bins=range(3, 18), color='mediumseagreen', edgecolor='black')
            ax.axvline(10, color='red', linestyle='--', label='Expected=10')
            ax.set_title('Odd Number Count (out of 20)')
            ax.legend()

        # 4. 尾数最大出现次数
        ax = axes[1, 0]
        vals = stats.get('tail_max', [])
        if vals:
            ax.hist(vals, bins=range(2, 8), color='plum', edgecolor='black')
            ax.set_title('Max Tail Digit Frequency')

        # 5. 十位段最大个数
        ax = axes[1, 1]
        vals = stats.get('decade_max', [])
        if vals:
            ax.hist(vals, bins=range(2, 9), color='lightskyblue', edgecolor='black')
            ax.set_title('Max Decade Group Size')

        # 6. 号码总和
        ax = axes[1, 2]
        vals = stats.get('sum_total', [])
        if vals:
            ax.hist(vals, bins=30, color='sandybrown', edgecolor='black')
            ax.axvline(810, color='red', linestyle='--', label='Expected=810')
            ax.set_title('Sum of 20 Numbers')
            ax.legend()

        plt.suptitle('E11: Draw Pattern Distributions (201 days)', fontsize=14)
        plt.tight_layout()
        out = PROJECT_ROOT / "experiments" / "e11_patterns.png"
        plt.savefig(out, dpi=150)
        print(f"  Saved: {out}")
        plt.close()

    except ImportError:
        print("  matplotlib not available")


# ============================================================
# Phase 5: 理论分析
# ============================================================

def theoretical_analysis() -> None:
    """从概率论角度分析扫雷规则的理论上限."""
    print("\n" + "=" * 80)
    print("Phase 5: 理论分析 — 扫雷规则的信息量上界")
    print("=" * 80)

    # KL8: 从80个号码中随机摇出20个
    # 总组合数: C(80,20) ≈ 3.5×10^18
    from math import comb, log2

    total = comb(80, 20)
    print(f"\n  总组合数 C(80,20) = {total:.2e}")
    print(f"  信息量: log2(C(80,20)) = {log2(total):.1f} bits")

    # 各规则排除的组合比例
    # 连续run>6: 很难精确计算, 用Monte Carlo估计
    np.random.seed(42)
    n_mc = 100000
    violations = defaultdict(int)

    for _ in range(n_mc):
        nums = sorted(np.random.choice(80, 20, replace=False) + 1)

        # 连续run
        max_run = 1
        cur = 1
        for i in range(1, 20):
            if nums[i] == nums[i-1] + 1:
                cur += 1
                max_run = max(max_run, cur)
            else:
                cur = 1
        if max_run > 6: violations['run>6'] += 1
        if max_run > 4: violations['run>4'] += 1

        # 尾数
        tails = Counter(n % 10 for n in nums)
        if max(tails.values()) > 4: violations['tail>4'] += 1
        if max(tails.values()) > 3: violations['tail>3'] += 1

        # 十位段
        decades = Counter((n-1) // 10 for n in nums)
        if max(decades.values()) > 5: violations['decade>5'] += 1
        if max(decades.values()) > 4: violations['decade>4'] += 1

        # 奇偶极端
        odd = sum(1 for n in nums if n % 2 == 1)
        if odd < 5 or odd > 15: violations['odd_extreme'] += 1

        # 任一规则
        any_violated = False
        if max_run > 6 or max(tails.values()) > 4 or max(decades.values()) > 5:
            any_violated = True
        if any_violated: violations['any_loose'] += 1

        any_strict = False
        if max_run > 4 or max(tails.values()) > 3 or max(decades.values()) > 4:
            any_strict = True
        if any_strict: violations['any_strict'] += 1

    print(f"\n  Monte Carlo估计 ({n_mc:,}次随机抽样):")
    print(f"  {'规则':<20} {'违反率':>8} {'排除组合比例':>12}")
    print("  " + "-" * 45)
    for rule in ['run>6', 'run>4', 'tail>4', 'tail>3',
                 'decade>5', 'decade>4', 'odd_extreme',
                 'any_loose', 'any_strict']:
        v = violations[rule]
        r = v / n_mc
        print(f"  {rule:<20} {r:>7.1%} {r:>11.1%}")

    print(f"\n  关键: 宽松规则(any_loose)仅排除{violations['any_loose']/n_mc:.1%}的随机组合")
    print(f"  严格规则(any_strict)排除{violations['any_strict']/n_mc:.1%}")
    print(f"  → 扫雷规则能排除的搜索空间极少, 信息增益极小")
    print(f"  → 理论上不可能显著提升命中率")


# ============================================================
# 主函数
# ============================================================

def run_analysis(periods: int = 201) -> None:
    print("=" * 80)
    print("E11: 扫雷式号码淘汰 — 深度研究")
    print("=" * 80)

    df, target_cols = load_data()
    test_dates = resolve_backtest_dates(df[['date']], periods=periods)
    print(f"\n回测窗口: {test_dates[0]} ~ {test_dates[-1]} ({len(test_dates)}天)")

    rules, stats = analyze_draw_patterns(df, target_cols, test_dates)
    minesweeper_rules = derive_rules(rules)
    evaluate_single_rules(df, target_cols, test_dates, minesweeper_rules, stats)
    evaluate_number_elimination(df, target_cols, test_dates)
    bt = backtest_minesweeper(df, target_cols, test_dates)
    threefold_cv(df, target_cols, test_dates)
    walkforward(df, target_cols, test_dates)
    visualize(stats)
    theoretical_analysis()

    print("\n" + "=" * 80)
    print("完成")
    print("=" * 80)


if __name__ == "__main__":
    run_analysis()
