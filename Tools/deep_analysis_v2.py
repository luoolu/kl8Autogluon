#!/usr/bin/env python3
"""
深度分析 Part 2:
1. 多模型同分位深度分析
2. 创新维度探索（预测稳定性、排斥信号、分位窄化、模型权重、位置精度等）
"""

import pandas as pd
import numpy as np
import os
import json
from collections import defaultdict, Counter
from itertools import combinations

BASE_DIR = "/home/luolu/PycharmProjects/kl8Autogluon"
FORECAST_DIR = os.path.join(BASE_DIR, "Forecasted/kl8")
DATA_FILE = os.path.join(BASE_DIR, "Data/kl8_data.csv")

QUANTILES = ['0.1', '0.2', '0.3', '0.4', '0.5', '0.6', '0.7', '0.8', '0.9']
ALL_MODELS = ['WeightedEnsemble', 'DeepAR', 'TemporalFusionTransformer',
              'Chronos2SmallFineTuned', 'ChronosWithRegressor[bolt_small]',
              'Chronos2', 'DirectTabular', 'RecursiveTabular', 'SeasonalNaive']

def load_actual_draws():
    df = pd.read_csv(DATA_FILE)
    draws = {}
    for _, row in df.iterrows():
        date = str(row['date'])
        nums = set()
        for i in range(1, 21):
            nums.add(int(row[f'num_{i}']))
        draws[date] = nums
    return draws

def load_predictions(date_str):
    for fname in ["predictions.csv", "predictions_v2.csv"]:
        path = os.path.join(FORECAST_DIR, date_str, fname)
        if os.path.exists(path):
            return pd.read_csv(path)
    return None

def parse_predictions(df):
    result = {}
    for _, row in df.iterrows():
        model = row['model']
        q = str(row['quantile'])
        nums = set()
        for i in range(1, 21):
            v = int(round(float(row[f'number_{i}'])))
            if 1 <= v <= 80:
                nums.add(v)
        if model not in result:
            result[model] = {}
        result[model][q] = nums
    return result

def parse_predictions_with_positions(df):
    """保留位置信息的解析"""
    result = {}
    for _, row in df.iterrows():
        model = row['model']
        q = str(row['quantile'])
        positions = {}
        for i in range(1, 21):
            v = float(row[f'number_{i}'])
            positions[i] = v
        if model not in result:
            result[model] = {}
        result[model][q] = positions
    return result

def get_valid_dates():
    actual = load_actual_draws()
    dates = []
    for d in sorted(os.listdir(FORECAST_DIR)):
        if d.startswith("2026-") and os.path.isdir(os.path.join(FORECAST_DIR, d)):
            for fname in ["predictions.csv", "predictions_v2.csv"]:
                if os.path.exists(os.path.join(FORECAST_DIR, d, fname)):
                    if d in actual:
                        dates.append(d)
                    break
    return dates, actual

# ================================================================
# 分析1: 多模型同分位深度分析
# ================================================================
def analysis_1_same_quantile_deep(dates, actual):
    print("=" * 90)
    print("分析1: 多模型同分位深度分析")
    print("=" * 90)

    # 对每个分位、每个投票门槛，统计精度
    # 同时记录：哪些模型组合在该分位最强
    results = {}  # {(quantile, threshold): {hits, total, daily}}

    # 更细的分析：哪些具体的模型组合在同分位最强
    model_combo_results = defaultdict(lambda: {'hits': 0, 'total': 0, 'days': 0})

    for date_str in dates:
        df = load_predictions(date_str)
        if df is None:
            continue
        preds = parse_predictions(df)
        act = actual[date_str]
        available = [m for m in ALL_MODELS if m in preds]

        for q in QUANTILES:
            # 收集各模型在该分位的预测
            model_sets = {}
            for model in available:
                if q in preds[model]:
                    model_sets[model] = preds[model][q]

            if len(model_sets) < 2:
                continue

            # 统计每个号码的投票数
            votes = Counter()
            voter_detail = defaultdict(list)  # num -> [model_names]
            for model, nums in model_sets.items():
                for n in nums:
                    if 1 <= n <= 80:
                        votes[n] += 1
                        voter_detail[n].append(model)

            # 对每个门槛统计
            for threshold in range(2, len(available) + 1):
                selected = {n for n, c in votes.items() if c >= threshold}
                key = (q, threshold)
                if key not in results:
                    results[key] = {'hits': 0, 'total': 0, 'daily': [], 'days_with_output': 0}
                n_sel = len(selected)
                n_hit = len(selected & act)
                results[key]['hits'] += n_hit
                results[key]['total'] += n_sel
                if n_sel > 0:
                    results[key]['days_with_output'] += 1
                results[key]['daily'].append({
                    'date': date_str, 'selected': n_sel, 'hits': n_hit,
                    'numbers': sorted(selected), 'hit_nums': sorted(selected & act)
                })

            # 具体模型对/三元组在同分位的交集分析
            models_list = list(model_sets.keys())
            # 两两交集
            for i in range(len(models_list)):
                for j in range(i+1, len(models_list)):
                    m1, m2 = models_list[i], models_list[j]
                    inter = model_sets[m1] & model_sets[m2]
                    inter = {n for n in inter if 1 <= n <= 80}
                    key = (q, tuple(sorted([m1[:8], m2[:8]])))
                    model_combo_results[key]['total'] += len(inter)
                    model_combo_results[key]['hits'] += len(inter & act)
                    if inter:
                        model_combo_results[key]['days'] += 1

    # 输出：分位×门槛 精度矩阵
    print("\n--- 分位 × 投票门槛 精度矩阵 (命中率%) ---")
    print(f"{'分位':<6}", end="")
    for t in range(3, 10):
        print(f"{'≥'+str(t)+'模型':>10}", end="")
    print(f"{'':>4}")
    print("-" * 80)

    best_combos = []
    for q in QUANTILES:
        print(f"q={q:<4}", end="")
        for t in range(3, 10):
            key = (q, t)
            if key in results and results[key]['total'] > 0:
                rate = results[key]['hits'] / results[key]['total']
                total = results[key]['total']
                days = results[key]['days_with_output']
                print(f" {rate:>5.1%}({total:>3})", end="")
                if rate > 0.28 and days >= 5:
                    best_combos.append({
                        'quantile': q, 'threshold': t, 'hit_rate': rate,
                        'hits': results[key]['hits'], 'total': total,
                        'days': days, 'daily': results[key]['daily']
                    })
            else:
                print(f"{'---':>10}", end="")
        print()

    # 排序最优组合
    best_combos.sort(key=lambda x: -x['hit_rate'])
    print(f"\n--- 最优同分位策略 TOP20 (命中率>28%, 活跃>=5天) ---")
    print(f"{'排名':<4} {'分位':<6} {'门槛':<6} {'命中率':>8} {'命中/选':>10} {'活跃天':>6} {'日均选号':>8}")
    print("-" * 55)
    for i, c in enumerate(best_combos[:20], 1):
        avg_sel = c['total'] / c['days'] if c['days'] > 0 else 0
        print(f"{i:<4} q={c['quantile']:<4} ≥{c['threshold']}M    {c['hit_rate']:>7.1%} {c['hits']:>4}/{c['total']:<5} {c['days']:>5} {avg_sel:>7.1f}")

    # 模型对分析
    print(f"\n--- 最优模型对 × 同分位 TOP20 (活跃>=10天) ---")
    combo_list = []
    for (q, combo), data in model_combo_results.items():
        if data['total'] > 0 and data['days'] >= 10:
            rate = data['hits'] / data['total']
            combo_list.append({
                'quantile': q, 'models': combo,
                'hit_rate': rate, 'hits': data['hits'], 'total': data['total'], 'days': data['days']
            })
    combo_list.sort(key=lambda x: -x['hit_rate'])
    print(f"{'排名':<4} {'分位':<6} {'模型对':<30} {'命中率':>8} {'命中/选':>10} {'活跃天':>6}")
    print("-" * 70)
    for i, c in enumerate(combo_list[:20], 1):
        pair_str = f"{c['models'][0]}+{c['models'][1]}"
        print(f"{i:<4} q={c['quantile']:<4} {pair_str:<30} {c['hit_rate']:>7.1%} {c['hits']:>4}/{c['total']:<5} {c['days']:>5}")

    return best_combos, combo_list

# ================================================================
# 分析2: 预测稳定性分析 (连续N天出在同策略中的号)
# ================================================================
def analysis_2_prediction_stability(dates, actual):
    print("\n" + "=" * 90)
    print("分析2: 预测稳定性 — 连续出现在RT(0.3∩0.9)中的号码命中率")
    print("=" * 90)

    # 对TOP策略，追踪号码连续出现天数与命中率关系
    strategy_key = 'RT_03_09'  # RecursiveTabular 0.3∩0.9
    daily_selections = {}  # date -> set(numbers)

    for date_str in dates:
        df = load_predictions(date_str)
        if df is None:
            continue
        preds = parse_predictions(df)
        if 'RecursiveTabular' in preds:
            q03 = preds['RecursiveTabular'].get('0.3', set())
            q09 = preds['RecursiveTabular'].get('0.9', set())
            inter = {n for n in (q03 & q09) if 1 <= n <= 80}
            daily_selections[date_str] = inter
        else:
            daily_selections[date_str] = set()

    # 计算每个号码在每天的连续出现天数
    consecutive_hit_data = defaultdict(list)  # consecutive_days -> [(date, num, hit)]

    for i, date_str in enumerate(dates):
        if date_str not in daily_selections:
            continue
        act = actual[date_str]
        for num in daily_selections[date_str]:
            # 往回数连续出现天数
            consec = 1
            for j in range(i-1, -1, -1):
                prev_date = dates[j]
                if prev_date in daily_selections and num in daily_selections[prev_date]:
                    consec += 1
                else:
                    break
            hit = num in act
            consecutive_hit_data[consec].append((date_str, num, hit))

    print(f"\n{'连续天数':<8} {'样本数':>6} {'命中数':>6} {'命中率':>8} {'提升vs基线':>12}")
    print("-" * 45)
    for days in sorted(consecutive_hit_data.keys()):
        data = consecutive_hit_data[days]
        total = len(data)
        hits = sum(1 for _, _, h in data if h)
        rate = hits / total if total > 0 else 0
        lift = rate - 0.25
        if total >= 5:
            print(f"{days:<8} {total:>6} {hits:>6} {rate:>7.1%} {lift:>+11.1%}")

    # 对所有TOP策略做同样分析
    print(f"\n--- 多策略连续性分析 (连续2+天出现时的命中率) ---")
    strategy_defs = {
        'RT(0.3∩0.9)': ('RecursiveTabular', '0.3', '0.9'),
        'DeepAR(0.7∩0.9)': ('DeepAR', '0.7', '0.9'),
        'DT(0.7∩0.8)': ('DirectTabular', '0.7', '0.8'),
        'RT(0.1∩0.9)': ('RecursiveTabular', '0.1', '0.9'),
        'TFT(0.4∩0.7)': ('TemporalFusionTransformer', '0.4', '0.7'),
    }

    print(f"{'策略':<20} {'首次出现命中率':>14} {'连续2+天命中率':>14} {'连续3+天命中率':>14} {'稳定性提升':>10}")
    print("-" * 80)
    for sname, (model, q_low, q_high) in strategy_defs.items():
        daily_sel = {}
        for date_str in dates:
            df = load_predictions(date_str)
            if df is None:
                continue
            preds = parse_predictions(df)
            if model in preds:
                s1 = preds[model].get(q_low, set())
                s2 = preds[model].get(q_high, set())
                inter = {n for n in (s1 & s2) if 1 <= n <= 80}
                daily_sel[date_str] = inter
            else:
                daily_sel[date_str] = set()

        consec_data = {1: [], 2: [], 3: []}
        for i, date_str in enumerate(dates):
            if date_str not in daily_sel:
                continue
            act = actual[date_str]
            for num in daily_sel[date_str]:
                consec = 1
                for j in range(i-1, -1, -1):
                    prev = dates[j]
                    if prev in daily_sel and num in daily_sel[prev]:
                        consec += 1
                    else:
                        break
                hit = num in act
                if consec == 1:
                    consec_data[1].append(hit)
                elif consec == 2:
                    consec_data[2].append(hit)
                else:
                    consec_data[3].append(hit)

        r1 = np.mean(consec_data[1]) if consec_data[1] else 0
        r2 = np.mean(consec_data[2]) if consec_data[2] else 0
        r3 = np.mean(consec_data[3]) if consec_data[3] else 0
        n1, n2, n3 = len(consec_data[1]), len(consec_data[2]), len(consec_data[3])
        lift = r2 - r1 if n2 >= 5 else 0
        r1s = f"{r1:.1%}({n1})" if n1 >= 5 else f"N/A({n1})"
        r2s = f"{r2:.1%}({n2})" if n2 >= 5 else f"N/A({n2})"
        r3s = f"{r3:.1%}({n3})" if n3 >= 5 else f"N/A({n3})"
        print(f"{sname:<20} {r1s:>14} {r2s:>14} {r3s:>14} {lift:>+9.1%}")


# ================================================================
# 分析3: 排斥信号 — 无模型预测的号码分析
# ================================================================
def analysis_3_exclusion_signal(dates, actual):
    print("\n" + "=" * 90)
    print("分析3: 排斥信号 — 0模型预测的号码是否真的不中?")
    print("=" * 90)

    exclusion_data = defaultdict(list)  # coverage_count -> [hit_bool]

    for date_str in dates:
        df = load_predictions(date_str)
        if df is None:
            continue
        preds = parse_predictions(df)
        act = actual[date_str]
        available = [m for m in ALL_MODELS if m in preds]

        # 统计每个号码被多少模型(任意分位)覆盖
        coverage = Counter()
        for model in available:
            all_nums = set()
            for q in QUANTILES:
                if q in preds[model]:
                    all_nums |= preds[model][q]
            for n in all_nums:
                if 1 <= n <= 80:
                    coverage[n] += 1

        for num in range(1, 81):
            cov = coverage.get(num, 0)
            hit = num in act
            exclusion_data[cov].append(hit)

    print(f"\n{'模型覆盖数':<10} {'样本数':>8} {'命中数':>6} {'命中率':>8} {'vs基线':>10} {'解读'}")
    print("-" * 65)
    for cov in sorted(exclusion_data.keys()):
        data = exclusion_data[cov]
        total = len(data)
        hits = sum(data)
        rate = hits / total if total > 0 else 0
        lift = rate - 0.25
        interp = ""
        if rate < 0.20:
            interp = "排斥有效"
        elif rate < 0.24:
            interp = "弱排斥"
        elif rate < 0.27:
            interp = "≈随机"
        else:
            interp = "无排斥效果"
        print(f"{cov:<10} {total:>8} {hits:>6} {rate:>7.1%} {lift:>+9.1%}   {interp}")


# ================================================================
# 分析4: 分位窄化信号 — 模型预测不确定性越低越准?
# ================================================================
def analysis_4_quantile_narrowing(dates, actual):
    print("\n" + "=" * 90)
    print("分析4: 分位窄化 — 模型不确定性越低(q0.9-q0.1区间窄)的位置预测越准?")
    print("=" * 90)

    # 对每个位置(num_1...num_20)，计算q0.9-q0.1的间距
    # 然后看间距与命中率的关系
    width_hit_data = defaultdict(list)  # width_bucket -> [hit_bool]

    for date_str in dates:
        df = load_predictions(date_str)
        if df is None:
            continue
        preds_pos = parse_predictions_with_positions(df)
        act = actual[date_str]

        for model in ALL_MODELS:
            if model not in preds_pos:
                continue
            if '0.1' not in preds_pos[model] or '0.9' not in preds_pos[model]:
                continue
            if '0.5' not in preds_pos[model]:
                continue

            for pos in range(1, 21):
                v_low = preds_pos[model]['0.1'][pos]
                v_high = preds_pos[model]['0.9'][pos]
                v_mid = preds_pos[model]['0.5'][pos]
                width = v_high - v_low

                # 中位数预测值(四舍五入)
                predicted_num = int(round(v_mid))
                if predicted_num < 1 or predicted_num > 80:
                    continue
                hit = predicted_num in act

                # 分桶
                if width <= 5:
                    bucket = '0-5'
                elif width <= 10:
                    bucket = '5-10'
                elif width <= 15:
                    bucket = '10-15'
                elif width <= 20:
                    bucket = '15-20'
                elif width <= 25:
                    bucket = '20-25'
                else:
                    bucket = '25+'

                width_hit_data[bucket].append(hit)

    print(f"\n{'q0.9-q0.1宽度':<14} {'样本数':>8} {'命中数':>6} {'命中率':>8} {'vs基线':>10}")
    print("-" * 50)
    for bucket in ['0-5', '5-10', '10-15', '15-20', '20-25', '25+']:
        if bucket in width_hit_data:
            data = width_hit_data[bucket]
            total = len(data)
            hits = sum(data)
            rate = hits / total if total > 0 else 0
            print(f"{bucket:<14} {total:>8} {hits:>6} {rate:>7.1%} {rate-0.25:>+9.1%}")


# ================================================================
# 分析5: 位置精度 — 哪个位置(num_1~20)预测最准
# ================================================================
def analysis_5_position_accuracy(dates, actual):
    print("\n" + "=" * 90)
    print("分析5: 位置精度 — 哪个位置(num_1~num_20)的预测最准?")
    print("=" * 90)

    # 对每个位置，用q0.5预测值做命中检验
    pos_model_hits = defaultdict(lambda: defaultdict(lambda: {'hits': 0, 'total': 0}))

    for date_str in dates:
        df = load_predictions(date_str)
        if df is None:
            continue
        preds_pos = parse_predictions_with_positions(df)
        act = actual[date_str]
        actual_sorted = sorted(act)

        for model in ALL_MODELS:
            if model not in preds_pos or '0.5' not in preds_pos[model]:
                continue
            for pos in range(1, 21):
                v = int(round(preds_pos[model]['0.5'][pos]))
                if 1 <= v <= 80:
                    hit = v in act
                    pos_model_hits[pos][model]['total'] += 1
                    if hit:
                        pos_model_hits[pos][model]['hits'] += 1

    # 汇总各位置的平均精度
    print(f"\n{'位置':<6}", end="")
    for m in ALL_MODELS:
        print(f" {m[:8]:>9}", end="")
    print(f" {'平均':>8}")
    print("-" * (6 + 10 * len(ALL_MODELS) + 9))

    pos_avg = {}
    for pos in range(1, 21):
        print(f"num_{pos:<2}", end="")
        rates = []
        for m in ALL_MODELS:
            d = pos_model_hits[pos][m]
            if d['total'] > 0:
                r = d['hits'] / d['total']
                rates.append(r)
                print(f" {r:>8.1%}", end="")
            else:
                print(f"{'---':>9}", end="")
        avg = np.mean(rates) if rates else 0
        pos_avg[pos] = avg
        print(f" {avg:>7.1%}")

    # 找最准的位置
    best_pos = sorted(pos_avg.items(), key=lambda x: -x[1])
    print(f"\n位置精度排名: ", end="")
    for pos, rate in best_pos[:5]:
        print(f"num_{pos}({rate:.1%})", end=" > ")
    print()


# ================================================================
# 分析6: 模型分位精度图谱 — 每个模型每个分位的预测精度
# ================================================================
def analysis_6_model_quantile_heatmap(dates, actual):
    print("\n" + "=" * 90)
    print("分析6: 模型×分位 精度图谱")
    print("=" * 90)

    # 统计: 某模型某分位预测的20个号码中，命中多少个
    mq_data = defaultdict(lambda: {'hits': 0, 'total': 0, 'days': 0})

    for date_str in dates:
        df = load_predictions(date_str)
        if df is None:
            continue
        preds = parse_predictions(df)
        act = actual[date_str]

        for model in ALL_MODELS:
            if model not in preds:
                continue
            for q in QUANTILES:
                if q not in preds[model]:
                    continue
                predicted = {n for n in preds[model][q] if 1 <= n <= 80}
                n_hit = len(predicted & act)
                mq_data[(model, q)]['hits'] += n_hit
                mq_data[(model, q)]['total'] += len(predicted)
                mq_data[(model, q)]['days'] += 1

    print(f"\n{'模型':<16}", end="")
    for q in QUANTILES:
        print(f" q{q:>5}", end="")
    print(f" {'最优':>8}")
    print("-" * (16 + 7 * len(QUANTILES) + 9))

    model_best = {}
    for model in ALL_MODELS:
        print(f"{model[:15]:<16}", end="")
        best_q = None
        best_rate = 0
        for q in QUANTILES:
            d = mq_data[(model, q)]
            if d['total'] > 0:
                r = d['hits'] / d['total']
                print(f" {r:>5.1%}", end="")
                if r > best_rate:
                    best_rate = r
                    best_q = q
            else:
                print(f" {'---':>5}", end="")
        model_best[model] = (best_q, best_rate)
        print(f" q{best_q}={best_rate:.1%}" if best_q else "")

    # 找全局最优的模型×分位组合
    all_combos = []
    for (model, q), d in mq_data.items():
        if d['total'] > 0:
            all_combos.append((model, q, d['hits'] / d['total'], d['hits'], d['total']))
    all_combos.sort(key=lambda x: -x[2])
    print(f"\n全局TOP10 模型×分位:")
    for i, (m, q, r, h, t) in enumerate(all_combos[:10], 1):
        print(f"  {i}. {m[:20]}(q={q}): {r:.1%} ({h}/{t})")

    return mq_data


# ================================================================
# 分析7: 号码"反共识"信号 — 模型预测次数少但命中率高的号
# ================================================================
def analysis_7_anti_consensus(dates, actual):
    print("\n" + "=" * 90)
    print("分析7: 反共识探测 — 是否存在'少数派正确'的号码?")
    print("=" * 90)

    # 统计每个号码在N个模型预测时的命中率
    model_count_hits = defaultdict(lambda: defaultdict(list))  # model_count -> num -> [hit_bool]

    for date_str in dates:
        df = load_predictions(date_str)
        if df is None:
            continue
        preds = parse_predictions(df)
        act = actual[date_str]
        available = [m for m in ALL_MODELS if m in preds]

        for num in range(1, 81):
            mc = 0
            for model in available:
                predicted = False
                for q in QUANTILES:
                    if q in preds[model] and num in preds[model][q]:
                        predicted = True
                        break
                if predicted:
                    mc += 1
            hit = num in act
            model_count_hits[mc][num].append(hit)

    # 整体：模型覆盖数 vs 命中率
    print(f"\n{'模型覆盖数':<10} {'总样本':>8} {'总命中':>6} {'命中率':>8}")
    print("-" * 35)
    for mc in sorted(model_count_hits.keys()):
        all_hits = []
        for num, hits_list in model_count_hits[mc].items():
            all_hits.extend(hits_list)
        total = len(all_hits)
        hits = sum(all_hits)
        rate = hits / total if total > 0 else 0
        print(f"{mc:<10} {total:>8} {hits:>6} {rate:>7.1%}")

    # 找"低覆盖高命中"的号码
    print(f"\n--- 低覆盖(1-4模型)但高命中率(>35%)的号码 ---")
    low_cov_stars = []
    for mc in range(1, 5):
        for num, hits_list in model_count_hits[mc].items():
            if len(hits_list) >= 5:
                rate = np.mean(hits_list)
                if rate > 0.35:
                    low_cov_stars.append((num, mc, rate, len(hits_list), sum(hits_list)))
    low_cov_stars.sort(key=lambda x: -x[2])
    for num, mc, rate, total, hits in low_cov_stars[:15]:
        print(f"  号码 {num:>2}: 覆盖{mc}模型时命中率 {rate:.1%} ({hits}/{total}天)")


# ================================================================
# 分析8: 跨日预测漂移 — 预测的稳定系数
# ================================================================
def analysis_8_prediction_drift(dates, actual):
    print("\n" + "=" * 90)
    print("分析8: 跨日漂移 — 预测对比前一天变化多大? 变化越小越准?")
    print("=" * 90)

    # 对每天，计算与前一天预测的Jaccard相似度
    # 然后看Jaccard高(稳定)vs低(漂移)时的命中率

    jaccard_hit = defaultdict(list)  # bucket -> [daily_hit_rate]

    prev_selected = {}  # model_q -> set
    for date_str in dates:
        df = load_predictions(date_str)
        if df is None:
            continue
        preds = parse_predictions(df)
        act = actual[date_str]

        curr_selected = {}
        jaccards = []
        for model in ALL_MODELS:
            if model not in preds:
                continue
            for q in QUANTILES:
                if q not in preds[model]:
                    continue
                key = (model, q)
                curr = {n for n in preds[model][q] if 1 <= n <= 80}
                curr_selected[key] = curr
                if key in prev_selected and len(prev_selected[key]) > 0:
                    intersection = len(curr & prev_selected[key])
                    union = len(curr | prev_selected[key])
                    if union > 0:
                        jaccards.append(intersection / union)

        if jaccards:
            avg_jaccard = np.mean(jaccards)
            # 整体命中率
            all_predicted = set()
            for model in ALL_MODELS:
                if model not in preds:
                    continue
                for q in QUANTILES:
                    if q in preds[model]:
                        all_predicted |= {n for n in preds[model][q] if 1 <= n <= 80}

            # 分桶
            if avg_jaccard >= 0.7:
                bucket = '高稳定(J≥0.7)'
            elif avg_jaccard >= 0.5:
                bucket = '中稳定(0.5-0.7)'
            else:
                bucket = '低稳定(J<0.5)'

            # 只看RT(0.3∩0.9)的当日命中
            if 'RecursiveTabular' in preds:
                q03 = preds['RecursiveTabular'].get('0.3', set())
                q09 = preds['RecursiveTabular'].get('0.9', set())
                inter = {n for n in (q03 & q09) if 1 <= n <= 80}
                if inter:
                    hit_rate = len(inter & act) / len(inter)
                    jaccard_hit[bucket].append(hit_rate)

        prev_selected = curr_selected

    print(f"\n{'稳定性分桶':<18} {'天数':>6} {'RT策略平均命中率':>16}")
    print("-" * 44)
    for bucket in ['高稳定(J≥0.7)', '中稳定(0.5-0.7)', '低稳定(J<0.5)']:
        if bucket in jaccard_hit:
            data = jaccard_hit[bucket]
            avg = np.mean(data)
            print(f"{bucket:<18} {len(data):>6} {avg:>15.1%}")


# ================================================================
# 分析9: 号码热度轮转 — 实际开奖的号码间隔分析
# ================================================================
def analysis_9_actual_draw_patterns(dates, actual):
    print("\n" + "=" * 90)
    print("分析9: 实际开奖规律 — 号码间隔(遗漏)与命中模式")
    print("=" * 90)

    # 计算每个号码的历史间隔
    num_appearances = defaultdict(list)  # num -> [date_index]
    for i, date_str in enumerate(dates):
        act = actual[date_str]
        for num in act:
            num_appearances[num].append(i)

    # 当前遗漏（距最后出现的天数）
    last_day_idx = len(dates) - 1
    current_gaps = {}
    for num in range(1, 81):
        if num_appearances[num]:
            current_gaps[num] = last_day_idx - num_appearances[num][-1]
        else:
            current_gaps[num] = len(dates)

    # 统计：不同遗漏期数下，下一天命中率
    gap_hit_data = defaultdict(list)
    for i in range(1, len(dates)):
        date_str = dates[i]
        act = actual[date_str]
        for num in range(1, 81):
            # 该号码在第i天之前的间隔
            prev_apps = [idx for idx in num_appearances[num] if idx < i]
            if prev_apps:
                gap = i - prev_apps[-1]
            else:
                gap = i + 10  # 长遗漏
            hit = num in act
            if gap <= 1:
                gap_hit_data['1(昨日刚中)'].append(hit)
            elif gap <= 2:
                gap_hit_data['2'].append(hit)
            elif gap <= 3:
                gap_hit_data['3'].append(hit)
            elif gap <= 5:
                gap_hit_data['4-5'].append(hit)
            elif gap <= 8:
                gap_hit_data['6-8'].append(hit)
            elif gap <= 12:
                gap_hit_data['9-12'].append(hit)
            else:
                gap_hit_data['13+'].append(hit)

    print(f"\n--- 遗漏期数 vs 下期命中率 ---")
    print(f"{'遗漏期数':<14} {'样本数':>8} {'命中率':>8} {'vs基线':>10}")
    print("-" * 44)
    for bucket in ['1(昨日刚中)', '2', '3', '4-5', '6-8', '9-12', '13+']:
        if bucket in gap_hit_data:
            data = gap_hit_data[bucket]
            total = len(data)
            rate = np.mean(data)
            print(f"{bucket:<14} {total:>8} {rate:>7.1%} {rate-0.25:>+9.1%}")

    # 今日各号码遗漏情况
    print(f"\n--- 当前遗漏最大的号码 (截至 {dates[-1]}) ---")
    sorted_gaps = sorted(current_gaps.items(), key=lambda x: -x[1])
    for num, gap in sorted_gaps[:15]:
        print(f"  号码 {num:>2}: 已遗漏 {gap} 期")


# ================================================================
# 分析10: 区间覆盖分析 — 8区间哪些区间信号最强
# ================================================================
def analysis_10_zone_analysis(dates, actual):
    print("\n" + "=" * 90)
    print("分析10: 8区间信号强度分析")
    print("=" * 90)

    zones = [(1,10), (11,20), (21,30), (31,40), (41,50), (51,60), (61,70), (71,80)]
    zone_names = ['01-10', '11-20', '21-30', '31-40', '41-50', '51-60', '61-70', '71-80']

    # RT(0.3∩0.9)策略在各区间的命中率
    zone_data = defaultdict(lambda: {'hits': 0, 'selected': 0})

    for date_str in dates:
        df = load_predictions(date_str)
        if df is None:
            continue
        preds = parse_predictions(df)
        act = actual[date_str]

        if 'RecursiveTabular' not in preds:
            continue
        q03 = preds['RecursiveTabular'].get('0.3', set())
        q09 = preds['RecursiveTabular'].get('0.9', set())
        inter = {n for n in (q03 & q09) if 1 <= n <= 80}

        for zi, (lo, hi) in enumerate(zones):
            zone_sel = {n for n in inter if lo <= n <= hi}
            zone_hit = zone_sel & act
            zone_data[zone_names[zi]]['selected'] += len(zone_sel)
            zone_data[zone_names[zi]]['hits'] += len(zone_hit)

    print(f"\n--- RT(0.3∩0.9) 各区间命中率 ---")
    print(f"{'区间':<8} {'选中数':>8} {'命中数':>6} {'命中率':>8}")
    print("-" * 35)
    for zn in zone_names:
        d = zone_data[zn]
        if d['selected'] > 0:
            rate = d['hits'] / d['selected']
            print(f"{zn:<8} {d['selected']:>8} {d['hits']:>6} {rate:>7.1%}")


# ================================================================
# 分析11: 今日应用 — 综合所有分析输出今日号码
# ================================================================
def analysis_11_today_application(dates, actual, mq_data, best_same_q, best_combos):
    print("\n" + "=" * 90)
    print("分析11: 2026-02-28 今日综合应用")
    print("=" * 90)

    today = '2026-02-28'
    df = load_predictions(today)
    if df is None:
        print("ERROR: 无今日预测!")
        return

    preds = parse_predictions(df)

    # 1. 多模型同分位今日输出
    print("\n--- 多模型同分位策略今日输出 ---")
    available = [m for m in ALL_MODELS if m in preds]

    for q in QUANTILES:
        model_sets = {}
        for model in available:
            if q in preds[model]:
                model_sets[model] = preds[model][q]
        if not model_sets:
            continue

        votes = Counter()
        for model, nums in model_sets.items():
            for n in nums:
                if 1 <= n <= 80:
                    votes[n] += 1

        for threshold in [6, 7, 8]:
            selected = sorted([n for n, c in votes.items() if c >= threshold])
            if selected:
                # 查回测精度
                bt_key = (q, threshold)
                bt_rate = "无数据"
                for combo in best_same_q:
                    if combo['quantile'] == q and combo['threshold'] == threshold:
                        bt_rate = f"{combo['hit_rate']:.1%}"
                        break
                print(f"  q={q} ≥{threshold}模型: {selected} (回测:{bt_rate})")

    # 2. 最优模型对今日交集
    print("\n--- 最优模型对同分位交集今日输出 ---")
    for combo in best_combos[:10]:
        q = combo['quantile']
        m1_short, m2_short = combo['models']
        # 找全名
        m1_full = [m for m in available if m[:8] == m1_short]
        m2_full = [m for m in available if m[:8] == m2_short]
        if not m1_full or not m2_full or q not in preds.get(m1_full[0], {}) or q not in preds.get(m2_full[0], {}):
            continue
        inter = preds[m1_full[0]][q] & preds[m2_full[0]][q]
        inter = sorted([n for n in inter if 1 <= n <= 80])
        if inter:
            print(f"  {m1_short}+{m2_short} q={q}: {inter} (回测:{combo['hit_rate']:.1%}, {combo['days']}天)")

    # 3. 昨日遗漏分析
    yesterday = dates[-1]  # 2026-02-27
    yesterday_act = actual[yesterday]
    print(f"\n--- 遗漏分析今日应用 ---")
    # 计算当前遗漏
    num_last_seen = {}
    for i, d in enumerate(dates):
        for n in actual[d]:
            num_last_seen[n] = i
    last_idx = len(dates)  # 今天是dates之后的下一天
    for num in range(1, 81):
        if num not in num_last_seen:
            num_last_seen[num] = -10

    current_gaps = {n: last_idx - num_last_seen.get(n, -10) for n in range(1, 81)}
    high_gap = [(n, g) for n, g in current_gaps.items() if g >= 8]
    high_gap.sort(key=lambda x: -x[1])
    if high_gap:
        print(f"  遗漏>=8期的号码(超期候选):")
        for n, g in high_gap[:10]:
            # 检查是否在今日模型中
            mc = sum(1 for m in available if any(n in preds[m].get(q, set()) for q in QUANTILES))
            print(f"    号码 {n:>2}: 遗漏{g}期, 今日{mc}模型覆盖")


# ================================================================
# 主函数
# ================================================================
def main():
    dates, actual = get_valid_dates()
    print(f"回测日期: {dates[0]} ~ {dates[-1]} ({len(dates)}天)")

    # 1. 多模型同分位深度分析
    best_same_q, best_combos = analysis_1_same_quantile_deep(dates, actual)

    # 2. 预测稳定性
    analysis_2_prediction_stability(dates, actual)

    # 3. 排斥信号
    analysis_3_exclusion_signal(dates, actual)

    # 4. 分位窄化
    analysis_4_quantile_narrowing(dates, actual)

    # 5. 位置精度
    analysis_5_position_accuracy(dates, actual)

    # 6. 模型×分位图谱
    mq_data = analysis_6_model_quantile_heatmap(dates, actual)

    # 7. 反共识
    analysis_7_anti_consensus(dates, actual)

    # 8. 跨日漂移
    analysis_8_prediction_drift(dates, actual)

    # 9. 实际开奖规律
    analysis_9_actual_draw_patterns(dates, actual)

    # 10. 区间分析
    analysis_10_zone_analysis(dates, actual)

    # 11. 今日应用
    analysis_11_today_application(dates, actual, mq_data, best_same_q, best_combos)

    print("\n\n" + "=" * 90)
    print("全部分析完成")
    print("=" * 90)

if __name__ == '__main__':
    main()
