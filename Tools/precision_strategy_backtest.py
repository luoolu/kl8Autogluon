#!/usr/bin/env python3
"""
精度优先策略回测分析
目标：从模型预测中找到高确定性的号码，准确度优先
回测所有历史预测日期，测试50+种策略的单号命中精度
"""

import pandas as pd
import numpy as np
import os
import json
from collections import defaultdict, Counter
from itertools import combinations
from datetime import datetime, timedelta

BASE_DIR = "/home/luolu/PycharmProjects/kl8Autogluon"
FORECAST_DIR = os.path.join(BASE_DIR, "Forecasted/kl8")
DATA_FILE = os.path.join(BASE_DIR, "Data/kl8_data.csv")

# ============================================================
# 1. 数据加载
# ============================================================

def load_actual_draws():
    """加载实际开奖数据"""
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
    """加载某天的预测数据"""
    # 尝试两种文件名
    for fname in ["predictions.csv", "predictions_v2.csv"]:
        path = os.path.join(FORECAST_DIR, date_str, fname)
        if os.path.exists(path):
            df = pd.read_csv(path)
            return df
    return None

def parse_predictions(df):
    """解析预测数据为结构化字典
    返回: {model: {quantile: set(numbers)}}
    """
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

def get_all_prediction_dates():
    """获取所有有预测文件的日期"""
    dates = []
    for d in sorted(os.listdir(FORECAST_DIR)):
        if d.startswith("2026-") and os.path.isdir(os.path.join(FORECAST_DIR, d)):
            # 检查是否有预测文件
            for fname in ["predictions.csv", "predictions_v2.csv"]:
                if os.path.exists(os.path.join(FORECAST_DIR, d, fname)):
                    dates.append(d)
                    break
    return dates

# ============================================================
# 2. 特征提取：对每个号码计算各种指标
# ============================================================

QUANTILES = ['0.1', '0.2', '0.3', '0.4', '0.5', '0.6', '0.7', '0.8', '0.9']
ALL_MODELS = ['WeightedEnsemble', 'DeepAR', 'TemporalFusionTransformer',
              'Chronos2SmallFineTuned', 'ChronosWithRegressor[bolt_small]',
              'Chronos2', 'DirectTabular', 'RecursiveTabular', 'SeasonalNaive']

def compute_number_features(preds, num):
    """为单个号码计算所有特征"""
    features = {}

    # A. 跨模型频率：多少个模型在任意分位预测了该号
    model_count = 0
    model_quantile_detail = {}
    for model in ALL_MODELS:
        if model not in preds:
            continue
        q_hits = []
        for q in QUANTILES:
            if q in preds[model] and num in preds[model][q]:
                q_hits.append(q)
        if q_hits:
            model_count += 1
            model_quantile_detail[model] = q_hits
    features['model_count'] = model_count
    features['model_detail'] = model_quantile_detail

    # B. 总分位出现次数 (model×quantile combinations)
    total_appearances = sum(len(v) for v in model_quantile_detail.values())
    features['total_appearances'] = total_appearances

    # C. 高分位信号 (0.7, 0.8, 0.9)
    high_q_count = 0
    for model in ALL_MODELS:
        if model not in preds:
            continue
        for q in ['0.7', '0.8', '0.9']:
            if q in preds[model] and num in preds[model][q]:
                high_q_count += 1
    features['high_q_count'] = high_q_count

    # D. 低分位信号 (0.1, 0.2, 0.3)
    low_q_count = 0
    for model in ALL_MODELS:
        if model not in preds:
            continue
        for q in ['0.1', '0.2', '0.3']:
            if q in preds[model] and num in preds[model][q]:
                low_q_count += 1
    features['low_q_count'] = low_q_count

    # E. 中分位信号 (0.4, 0.5, 0.6)
    mid_q_count = 0
    for model in ALL_MODELS:
        if model not in preds:
            continue
        for q in ['0.4', '0.5', '0.6']:
            if q in preds[model] and num in preds[model][q]:
                mid_q_count += 1
    features['mid_q_count'] = mid_q_count

    # F. 分位跨度：出现在最低到最高分位的范围
    all_q_values = []
    for model, qs in model_quantile_detail.items():
        for q in qs:
            all_q_values.append(float(q))
    if all_q_values:
        features['q_span'] = max(all_q_values) - min(all_q_values)
        features['q_min'] = min(all_q_values)
        features['q_max'] = max(all_q_values)
        features['q_mean'] = np.mean(all_q_values)
    else:
        features['q_span'] = 0
        features['q_min'] = 0
        features['q_max'] = 0
        features['q_mean'] = 0

    # G. 同分位共识：在同一分位上出现的最大模型数
    q_model_counts = {}
    for model, qs in model_quantile_detail.items():
        for q in qs:
            q_model_counts[q] = q_model_counts.get(q, 0) + 1
    features['max_same_q_models'] = max(q_model_counts.values()) if q_model_counts else 0
    features['best_consensus_q'] = max(q_model_counts, key=q_model_counts.get) if q_model_counts else 'none'
    features['q_model_counts'] = q_model_counts

    # H. 分位交集特征 (单模型内 q_low ∩ q_high)
    intra_model_intersections = {}
    for model, qs in model_quantile_detail.items():
        q_floats = [float(q) for q in qs]
        if len(q_floats) >= 2:
            span = max(q_floats) - min(q_floats)
            intra_model_intersections[model] = span
    features['models_with_wide_span'] = sum(1 for s in intra_model_intersections.values() if s >= 0.5)
    features['models_with_full_span'] = sum(1 for s in intra_model_intersections.values() if s >= 0.7)

    return features

# ============================================================
# 3. 策略定义
# ============================================================

def define_strategies():
    """定义所有要回测的策略"""
    strategies = {}

    # --- 类别A: 跨模型共识策略 ---
    for threshold in [5, 6, 7, 8, 9]:
        strategies[f'A_model_consensus_{threshold}+'] = {
            'filter': lambda f, t=threshold: f['model_count'] >= t,
            'desc': f'{threshold}+个模型预测该号'
        }

    # --- 类别B: 总出现次数策略 ---
    for threshold in [15, 20, 25, 30, 35, 40]:
        strategies[f'B_total_appearances_{threshold}+'] = {
            'filter': lambda f, t=threshold: f['total_appearances'] >= t,
            'desc': f'总出现次数>={threshold}'
        }

    # --- 类别C: 高分位集中策略 ---
    for threshold in [5, 7, 9, 12, 15]:
        strategies[f'C_high_q_{threshold}+'] = {
            'filter': lambda f, t=threshold: f['high_q_count'] >= t,
            'desc': f'高分位(0.7-0.9)出现>={threshold}次'
        }

    # --- 类别D: 低分位集中策略 ---
    for threshold in [5, 7, 9, 12]:
        strategies[f'D_low_q_{threshold}+'] = {
            'filter': lambda f, t=threshold: f['low_q_count'] >= t,
            'desc': f'低分位(0.1-0.3)出现>={threshold}次'
        }

    # --- 类别E: 同分位强共识 ---
    for threshold in [4, 5, 6, 7, 8]:
        strategies[f'E_same_q_consensus_{threshold}+'] = {
            'filter': lambda f, t=threshold: f['max_same_q_models'] >= t,
            'desc': f'同一分位{threshold}+模型共识'
        }

    # --- 类别F: 分位跨度策略 ---
    strategies['F_wide_span_0.6+'] = {
        'filter': lambda f: f['q_span'] >= 0.6 and f['model_count'] >= 5,
        'desc': '分位跨度>=0.6 且 5+模型'
    }
    strategies['F_wide_span_0.8+'] = {
        'filter': lambda f: f['q_span'] >= 0.8 and f['model_count'] >= 5,
        'desc': '分位跨度>=0.8 且 5+模型'
    }
    strategies['F_full_span_models_3+'] = {
        'filter': lambda f: f['models_with_wide_span'] >= 3,
        'desc': '3+模型内跨度>=0.5'
    }
    strategies['F_full_span_models_5+'] = {
        'filter': lambda f: f['models_with_wide_span'] >= 5,
        'desc': '5+模型内跨度>=0.5'
    }

    # --- 类别G: 组合策略 ---
    # G1: 高模型共识 + 高分位集中
    strategies['G1_model7_highq7'] = {
        'filter': lambda f: f['model_count'] >= 7 and f['high_q_count'] >= 7,
        'desc': '7+模型 且 高分位>=7'
    }
    strategies['G1_model8_highq9'] = {
        'filter': lambda f: f['model_count'] >= 8 and f['high_q_count'] >= 9,
        'desc': '8+模型 且 高分位>=9'
    }
    strategies['G1_model9_highq5'] = {
        'filter': lambda f: f['model_count'] >= 9 and f['high_q_count'] >= 5,
        'desc': '全模型 且 高分位>=5'
    }

    # G2: 同分位共识 + 高出现
    strategies['G2_sameq5_total20'] = {
        'filter': lambda f: f['max_same_q_models'] >= 5 and f['total_appearances'] >= 20,
        'desc': '同分位5+共识 且 总出现>=20'
    }
    strategies['G2_sameq6_total25'] = {
        'filter': lambda f: f['max_same_q_models'] >= 6 and f['total_appearances'] >= 25,
        'desc': '同分位6+共识 且 总出现>=25'
    }
    strategies['G2_sameq7_total20'] = {
        'filter': lambda f: f['max_same_q_models'] >= 7 and f['total_appearances'] >= 20,
        'desc': '同分位7+共识 且 总出现>=20'
    }

    # G3: 高+低分位同时出现 (被多个分位"夹击")
    strategies['G3_highlow_pincer'] = {
        'filter': lambda f: f['high_q_count'] >= 5 and f['low_q_count'] >= 5,
        'desc': '高+低分位各>=5 (夹击信号)'
    }
    strategies['G3_highlow_pincer_strong'] = {
        'filter': lambda f: f['high_q_count'] >= 7 and f['low_q_count'] >= 7,
        'desc': '高+低分位各>=7 (强夹击)'
    }

    # G4: 全频段覆盖
    strategies['G4_allband_coverage'] = {
        'filter': lambda f: f['high_q_count'] >= 5 and f['mid_q_count'] >= 5 and f['low_q_count'] >= 5,
        'desc': '高+中+低分位各>=5'
    }
    strategies['G4_allband_strong'] = {
        'filter': lambda f: f['high_q_count'] >= 7 and f['mid_q_count'] >= 7 and f['low_q_count'] >= 5,
        'desc': '高>=7 中>=7 低>=5'
    }

    # G5: 模型全覆盖 + 高出现次数
    strategies['G5_model9_total30'] = {
        'filter': lambda f: f['model_count'] >= 9 and f['total_appearances'] >= 30,
        'desc': '全模型 且 总出现>=30'
    }
    strategies['G5_model9_total35'] = {
        'filter': lambda f: f['model_count'] >= 9 and f['total_appearances'] >= 35,
        'desc': '全模型 且 总出现>=35'
    }
    strategies['G5_model9_total40'] = {
        'filter': lambda f: f['model_count'] >= 9 and f['total_appearances'] >= 40,
        'desc': '全模型 且 总出现>=40'
    }

    # --- 类别H: 分位逻辑运算策略 ---
    # H1: 特定分位交集 (单模型)
    strategies['H1_intra_model_full_span_4+'] = {
        'filter': lambda f: f['models_with_full_span'] >= 4,
        'desc': '4+模型内部跨度>=0.7'
    }

    # --- 类别I: 极端选择策略 ---
    strategies['I_ultra_consensus'] = {
        'filter': lambda f: f['model_count'] >= 9 and f['max_same_q_models'] >= 6 and f['total_appearances'] >= 30,
        'desc': '全模型+同分位6+共识+总出现30+'
    }
    strategies['I_triple_lock'] = {
        'filter': lambda f: f['model_count'] >= 8 and f['high_q_count'] >= 9 and f['max_same_q_models'] >= 5,
        'desc': '8+模型+高分位9++同分位5+'
    }

    return strategies

# ============================================================
# 4. 分位逻辑运算策略（跨模型）
# ============================================================

def compute_quantile_logic_strategies(preds):
    """
    计算基于分位逻辑运算的策略候选号码
    返回 {strategy_name: set(numbers)}
    """
    results = {}

    # 获取可用模型列表
    available_models = [m for m in ALL_MODELS if m in preds]

    # --- L1: 单模型分位交集 q_low ∩ q_high ---
    for model in available_models:
        if model not in preds:
            continue
        for q_low, q_high in [('0.1','0.9'), ('0.2','0.8'), ('0.3','0.7'), ('0.3','0.9'), ('0.1','0.7')]:
            if q_low in preds[model] and q_high in preds[model]:
                intersection = preds[model][q_low] & preds[model][q_high]
                key = f'L1_{model[:8]}_{q_low}∩{q_high}'
                results[key] = intersection

    # --- L2: 跨模型同分位交集 ---
    for q in QUANTILES:
        sets = []
        for model in available_models:
            if q in preds.get(model, {}):
                sets.append(preds[model][q])
        if len(sets) >= 2:
            # 全模型交集
            full_intersect = sets[0]
            for s in sets[1:]:
                full_intersect = full_intersect & s
            results[f'L2_all_models_q{q}'] = full_intersect

            # 任意N个模型交集
            for n_models in [5, 6, 7]:
                if len(sets) >= n_models:
                    union_of_intersections = set()
                    for combo in combinations(range(len(sets)), n_models):
                        inter = sets[combo[0]]
                        for idx in combo[1:]:
                            inter = inter & sets[idx]
                        union_of_intersections |= inter
                    results[f'L2_{n_models}models_q{q}'] = union_of_intersections

    # --- L3: 跨分位跨模型交集 ---
    # 例: RT(0.3) ∩ DeepAR(0.9) 这类组合
    key_combos = [
        ('RecursiveTabular', '0.3', 'RecursiveTabular', '0.9'),
        ('RecursiveTabular', '0.1', 'RecursiveTabular', '0.9'),
        ('DeepAR', '0.7', 'DeepAR', '0.9'),
        ('DirectTabular', '0.7', 'DirectTabular', '0.8'),
        ('TemporalFusionTransformer', '0.4', 'TemporalFusionTransformer', '0.7'),
        ('RecursiveTabular', '0.3', 'DeepAR', '0.9'),
        ('RecursiveTabular', '0.9', 'SeasonalNaive', '0.5'),
        ('DirectTabular', '0.7', 'DeepAR', '0.9'),
        ('RecursiveTabular', '0.9', 'DirectTabular', '0.9'),
        ('DeepAR', '0.9', 'TemporalFusionTransformer', '0.9'),
    ]
    for m1, q1, m2, q2 in key_combos:
        if m1 in preds and q1 in preds[m1] and m2 in preds and q2 in preds[m2]:
            inter = preds[m1][q1] & preds[m2][q2]
            results[f'L3_{m1[:6]}({q1})∩{m2[:6]}({q2})'] = inter

    # --- L4: 多模型高分位(0.9)交集 ---
    high_sets = []
    for model in available_models:
        if '0.9' in preds.get(model, {}):
            high_sets.append((model, preds[model]['0.9']))
    if len(high_sets) >= 2:
        for n in [3, 4, 5, 6, 7]:
            if len(high_sets) >= n:
                votes = Counter()
                for _, s in high_sets:
                    for num in s:
                        votes[num] += 1
                selected = {num for num, cnt in votes.items() if cnt >= n}
                results[f'L4_q0.9_{n}+models'] = selected

    # --- L5: 多模型低分位(0.1)交集 ---
    low_sets = []
    for model in available_models:
        if '0.1' in preds.get(model, {}):
            low_sets.append((model, preds[model]['0.1']))
    if len(low_sets) >= 2:
        for n in [3, 4, 5, 6, 7]:
            if len(low_sets) >= n:
                votes = Counter()
                for _, s in low_sets:
                    for num in s:
                        votes[num] += 1
                selected = {num for num, cnt in votes.items() if cnt >= n}
                results[f'L5_q0.1_{n}+models'] = selected

    # --- L6: 高分位∩低分位 跨模型 ---
    for n_high in [3, 4, 5]:
        for n_low in [3, 4, 5]:
            high_votes = Counter()
            low_votes = Counter()
            for model in available_models:
                if '0.9' in preds.get(model, {}):
                    for num in preds[model]['0.9']:
                        high_votes[num] += 1
                if '0.1' in preds.get(model, {}):
                    for num in preds[model]['0.1']:
                        low_votes[num] += 1
            high_sel = {n for n, c in high_votes.items() if c >= n_high}
            low_sel = {n for n, c in low_votes.items() if c >= n_low}
            intersection = high_sel & low_sel
            if intersection:
                results[f'L6_q0.9({n_high}+)∩q0.1({n_low}+)'] = intersection

    # --- L7: 中位数分位交集 ---
    mid_sets = []
    for model in available_models:
        if '0.5' in preds.get(model, {}):
            mid_sets.append(preds[model]['0.5'])
    if len(mid_sets) >= 2:
        for n in [5, 6, 7, 8]:
            if len(mid_sets) >= n:
                votes = Counter()
                for s in mid_sets:
                    for num in s:
                        votes[num] += 1
                selected = {num for num, cnt in votes.items() if cnt >= n}
                results[f'L7_q0.5_{n}+models'] = selected

    # --- L8: 三分位锁定 (q0.1 ∩ q0.5 ∩ q0.9 跨模型投票) ---
    for threshold in [2, 3, 4]:
        votes_01 = Counter()
        votes_05 = Counter()
        votes_09 = Counter()
        for model in available_models:
            for q, votes in [('0.1', votes_01), ('0.5', votes_05), ('0.9', votes_09)]:
                if q in preds.get(model, {}):
                    for num in preds[model][q]:
                        votes[num] += 1
        sel_01 = {n for n, c in votes_01.items() if c >= threshold}
        sel_05 = {n for n, c in votes_05.items() if c >= threshold}
        sel_09 = {n for n, c in votes_09.items() if c >= threshold}
        triple = sel_01 & sel_05 & sel_09
        results[f'L8_triple_lock_t{threshold}'] = triple

    return results

# ============================================================
# 5. 主回测引擎
# ============================================================

def run_backtest():
    """运行完整回测"""
    print("=" * 80)
    print("KL8 精度优先策略回测分析")
    print("=" * 80)

    actual_draws = load_actual_draws()
    pred_dates = get_all_prediction_dates()

    # 排除最后一天(2026-02-28)因为还没有开奖结果
    pred_dates_valid = [d for d in pred_dates if d in actual_draws]
    print(f"\n预测日期总数: {len(pred_dates)}")
    print(f"有开奖结果的预测日期: {len(pred_dates_valid)}")
    print(f"日期范围: {pred_dates_valid[0]} ~ {pred_dates_valid[-1]}")

    # 基础特征策略
    strategies = define_strategies()
    strategy_results = {name: {'hits': 0, 'total_selected': 0, 'daily': []} for name in strategies}

    # 分位逻辑运算策略
    logic_results = defaultdict(lambda: {'hits': 0, 'total_selected': 0, 'daily': []})

    # 可靠度动量特殊策略(需要前一天数据)
    momentum_results = {
        'M_hit_yesterday_pred_today': {'hits': 0, 'total_selected': 0, 'daily': []},
        'M_hit_2days_pred_today': {'hits': 0, 'total_selected': 0, 'daily': []},
        'M_momentum_model7+': {'hits': 0, 'total_selected': 0, 'daily': []},
        'M_momentum_model8+': {'hits': 0, 'total_selected': 0, 'daily': []},
        'M_momentum_model9': {'hits': 0, 'total_selected': 0, 'daily': []},
    }

    # 特定号码追踪 (62, 16, 28, 50)
    tracking_numbers = {62: [], 16: [], 28: [], 50: []}

    for i, date_str in enumerate(pred_dates_valid):
        actual = actual_draws[date_str]
        df = load_predictions(date_str)
        if df is None:
            continue
        preds = parse_predictions(df)

        # 计算每个号码的特征
        all_features = {}
        for num in range(1, 81):
            all_features[num] = compute_number_features(preds, num)

        # 评估基础策略
        for sname, sdef in strategies.items():
            selected = [num for num in range(1, 81) if sdef['filter'](all_features[num])]
            n_selected = len(selected)
            n_hits = len(set(selected) & actual)
            strategy_results[sname]['total_selected'] += n_selected
            strategy_results[sname]['hits'] += n_hits
            strategy_results[sname]['daily'].append({
                'date': date_str,
                'selected': n_selected,
                'hits': n_hits,
                'hit_rate': n_hits / n_selected if n_selected > 0 else 0,
                'numbers': sorted(selected),
                'hit_numbers': sorted(set(selected) & actual)
            })

        # 评估分位逻辑运算策略
        logic_candidates = compute_quantile_logic_strategies(preds)
        for lname, lnums in logic_candidates.items():
            valid_nums = {n for n in lnums if 1 <= n <= 80}
            n_selected = len(valid_nums)
            n_hits = len(valid_nums & actual)
            logic_results[lname]['total_selected'] += n_selected
            logic_results[lname]['hits'] += n_hits
            logic_results[lname]['daily'].append({
                'date': date_str,
                'selected': n_selected,
                'hits': n_hits,
                'hit_rate': n_hits / n_selected if n_selected > 0 else 0,
                'numbers': sorted(valid_nums),
                'hit_numbers': sorted(valid_nums & actual)
            })

        # 可靠度动量策略
        if i > 0:
            prev_date = pred_dates_valid[i - 1]
            prev_actual = actual_draws.get(prev_date, set())
            prev_df = load_predictions(prev_date)
            if prev_df is not None:
                prev_preds = parse_predictions(prev_df)
                # 昨日预测的号码
                prev_all_predicted = set()
                for model_preds in prev_preds.values():
                    for q_nums in model_preds.values():
                        prev_all_predicted |= q_nums

                # 今日预测的号码(被model_count >= N的)
                today_predicted_by_models = {}
                for num in range(1, 81):
                    today_predicted_by_models[num] = all_features[num]['model_count']

                # M1: 昨日命中 + 今日任意模型继续预测
                hit_yesterday = prev_actual  # 昨天实际中的
                pred_today = {n for n in range(1, 81) if today_predicted_by_models[n] >= 1}
                momentum_nums = hit_yesterday & pred_today
                momentum_nums = {n for n in momentum_nums if 1 <= n <= 80}
                n_sel = len(momentum_nums)
                n_hit = len(momentum_nums & actual)
                momentum_results['M_hit_yesterday_pred_today']['total_selected'] += n_sel
                momentum_results['M_hit_yesterday_pred_today']['hits'] += n_hit
                momentum_results['M_hit_yesterday_pred_today']['daily'].append({
                    'date': date_str, 'selected': n_sel, 'hits': n_hit,
                    'hit_rate': n_hit / n_sel if n_sel > 0 else 0,
                    'numbers': sorted(momentum_nums),
                    'hit_numbers': sorted(momentum_nums & actual)
                })

                # M3-5: 昨日命中 + 今日N+模型预测
                for n_threshold, key in [(7, 'M_momentum_model7+'), (8, 'M_momentum_model8+'), (9, 'M_momentum_model9')]:
                    pred_today_n = {n for n in range(1, 81) if today_predicted_by_models[n] >= n_threshold}
                    momentum_nums_n = hit_yesterday & pred_today_n
                    momentum_nums_n = {n for n in momentum_nums_n if 1 <= n <= 80}
                    n_sel = len(momentum_nums_n)
                    n_hit = len(momentum_nums_n & actual)
                    momentum_results[key]['total_selected'] += n_sel
                    momentum_results[key]['hits'] += n_hit
                    momentum_results[key]['daily'].append({
                        'date': date_str, 'selected': n_sel, 'hits': n_hit,
                        'hit_rate': n_hit / n_sel if n_sel > 0 else 0,
                        'numbers': sorted(momentum_nums_n),
                        'hit_numbers': sorted(momentum_nums_n & actual)
                    })

        # M2: 连续2日命中 + 今日预测
        if i > 1:
            prev2_date = pred_dates_valid[i - 2]
            prev2_actual = actual_draws.get(prev2_date, set())
            prev_actual = actual_draws.get(pred_dates_valid[i - 1], set())
            hit_2days = prev_actual & prev2_actual  # 连续两天都中的号
            pred_today = {n for n in range(1, 81) if today_predicted_by_models[n] >= 1}
            momentum_2d = hit_2days & pred_today
            momentum_2d = {n for n in momentum_2d if 1 <= n <= 80}
            n_sel = len(momentum_2d)
            n_hit = len(momentum_2d & actual)
            momentum_results['M_hit_2days_pred_today']['total_selected'] += n_sel
            momentum_results['M_hit_2days_pred_today']['hits'] += n_hit
            momentum_results['M_hit_2days_pred_today']['daily'].append({
                'date': date_str, 'selected': n_sel, 'hits': n_hit,
                'hit_rate': n_hit / n_sel if n_sel > 0 else 0,
                'numbers': sorted(momentum_2d),
                'hit_numbers': sorted(momentum_2d & actual)
            })

        # 追踪特定号码
        for num in tracking_numbers:
            f = all_features[num]
            hit = num in actual
            tracking_numbers[num].append({
                'date': date_str,
                'hit': hit,
                'model_count': f['model_count'],
                'total_appearances': f['total_appearances'],
                'high_q_count': f['high_q_count'],
                'max_same_q_models': f['max_same_q_models']
            })

    return strategy_results, logic_results, momentum_results, tracking_numbers, pred_dates_valid

# ============================================================
# 6. 结果分析与排名
# ============================================================

def analyze_results(strategy_results, logic_results, momentum_results, tracking_numbers, pred_dates_valid):
    """分析所有结果，按精度排序"""

    all_strategies = {}

    # 合并所有策略结果
    for name, data in strategy_results.items():
        all_strategies[name] = data
    for name, data in logic_results.items():
        all_strategies[name] = dict(data)
    for name, data in momentum_results.items():
        all_strategies[name] = data

    # 计算汇总指标
    summary = []
    for name, data in all_strategies.items():
        total_sel = data['total_selected']
        total_hits = data['hits']
        if total_sel == 0:
            continue
        hit_rate = total_hits / total_sel
        days_active = len([d for d in data['daily'] if d['selected'] > 0])
        avg_selected = total_sel / days_active if days_active > 0 else 0

        # 计算单日命中率的标准差
        daily_rates = [d['hit_rate'] for d in data['daily'] if d['selected'] > 0]
        std_rate = np.std(daily_rates) if daily_rates else 0
        min_rate = min(daily_rates) if daily_rates else 0
        max_rate = max(daily_rates) if daily_rates else 0

        # 计算"全灭日"比例 (该策略选了号但一个都没中)
        zero_hit_days = sum(1 for d in data['daily'] if d['selected'] > 0 and d['hits'] == 0)
        zero_rate = zero_hit_days / days_active if days_active > 0 else 1

        summary.append({
            'strategy': name,
            'hit_rate': hit_rate,
            'total_hits': total_hits,
            'total_selected': total_sel,
            'avg_selected_per_day': avg_selected,
            'days_active': days_active,
            'std_rate': std_rate,
            'min_rate': min_rate,
            'max_rate': max_rate,
            'zero_hit_day_rate': zero_rate,
            'daily': data['daily'],
        })

    # 按精度排序
    summary.sort(key=lambda x: (-x['hit_rate'], x['zero_hit_day_rate'], -x['days_active']))

    return summary

# ============================================================
# 7. 今日号码应用
# ============================================================

def apply_to_today(pred_dates_valid, actual_draws):
    """将最优策略应用到2026-02-28的预测"""
    today = '2026-02-28'
    df = load_predictions(today)
    if df is None:
        print("ERROR: No predictions for today!")
        return None

    preds = parse_predictions(df)

    # 昨日实际开奖
    yesterday = '2026-02-27'
    yesterday_actual = actual_draws.get(yesterday, set())

    # 前日实际开奖
    day_before = '2026-02-26'
    day_before_actual = actual_draws.get(day_before, set())

    # 计算所有号码特征
    all_features = {}
    for num in range(1, 81):
        all_features[num] = compute_number_features(preds, num)

    # 分位逻辑运算
    logic_candidates = compute_quantile_logic_strategies(preds)

    # 动量候选
    momentum_candidates = {}
    today_model_counts = {n: all_features[n]['model_count'] for n in range(1, 81)}

    for threshold in [1, 5, 7, 8, 9]:
        pred_today = {n for n in range(1, 81) if today_model_counts[n] >= threshold}
        momentum_nums = yesterday_actual & pred_today
        momentum_candidates[f'momentum_hit_yesterday_model{threshold}+'] = momentum_nums

    # 连续2日命中+今日预测
    hit_2days = yesterday_actual & day_before_actual
    momentum_candidates['momentum_2day_hit'] = hit_2days & {n for n in range(1, 81) if today_model_counts[n] >= 1}

    return {
        'features': all_features,
        'logic': logic_candidates,
        'momentum': momentum_candidates,
        'preds': preds,
        'yesterday_actual': yesterday_actual,
    }

# ============================================================
# 8. 主函数
# ============================================================

def main():
    print("加载数据...")
    strategy_results, logic_results, momentum_results, tracking_numbers, pred_dates_valid = run_backtest()
    actual_draws = load_actual_draws()

    print("\n分析结果...")
    summary = analyze_results(strategy_results, logic_results, momentum_results, tracking_numbers, pred_dates_valid)

    # ==========================================
    # 输出: 精度TOP策略
    # ==========================================
    print("\n" + "=" * 100)
    print("精度TOP50策略 (命中率从高到低, 需至少10天活跃)")
    print("=" * 100)
    print(f"{'排名':<4} {'策略':<45} {'命中率':>8} {'命中/选中':>12} {'日均选号':>8} {'活跃天':>6} {'全灭率':>8} {'波动':>8}")
    print("-" * 100)

    top_strategies = [s for s in summary if s['days_active'] >= 10 and s['avg_selected_per_day'] >= 1]
    for rank, s in enumerate(top_strategies[:50], 1):
        print(f"{rank:<4} {s['strategy']:<45} {s['hit_rate']:>7.1%} {s['total_hits']:>4}/{s['total_selected']:<6} "
              f"{s['avg_selected_per_day']:>7.1f} {s['days_active']:>5} {s['zero_hit_day_rate']:>7.1%} {s['std_rate']:>7.3f}")

    # ==========================================
    # 输出: 高精度+少量选号 (核心需求)
    # ==========================================
    print("\n" + "=" * 100)
    print("高精度少量选号策略 (命中率>30%, 日均选号<=10)")
    print("=" * 100)
    precision_strats = [s for s in summary
                       if s['hit_rate'] > 0.30
                       and s['avg_selected_per_day'] <= 10
                       and s['days_active'] >= 5]
    precision_strats.sort(key=lambda x: (-x['hit_rate'], x['avg_selected_per_day']))

    for rank, s in enumerate(precision_strats[:30], 1):
        print(f"{rank:<4} {s['strategy']:<45} {s['hit_rate']:>7.1%} {s['total_hits']:>4}/{s['total_selected']:<6} "
              f"{s['avg_selected_per_day']:>7.1f} {s['days_active']:>5} {s['zero_hit_day_rate']:>7.1%}")

    # ==========================================
    # 输出: 特定号码追踪
    # ==========================================
    print("\n" + "=" * 100)
    print("特定号码历史追踪 (62, 16, 28, 50)")
    print("=" * 100)
    for num, records in tracking_numbers.items():
        total_days = len(records)
        hit_days = sum(1 for r in records if r['hit'])
        print(f"\n--- 号码 {num} ---")
        print(f"  总天数: {total_days}, 命中天数: {hit_days}, 命中率: {hit_days/total_days:.1%}")
        print(f"  最近10天记录:")
        for r in records[-10:]:
            status = "HIT ★" if r['hit'] else "MISS"
            print(f"    {r['date']} | {status} | 模型数:{r['model_count']} | 总出现:{r['total_appearances']} | 高分位:{r['high_q_count']} | 同分位共识:{r['max_same_q_models']}")

    # ==========================================
    # 今日应用
    # ==========================================
    print("\n" + "=" * 100)
    print("2026-02-28 今日策略应用")
    print("=" * 100)

    today_result = apply_to_today(pred_dates_valid, actual_draws)
    if today_result:
        features = today_result['features']
        logic = today_result['logic']
        momentum = today_result['momentum']
        yesterday_actual = today_result['yesterday_actual']

        # 按top策略筛选今日号码
        print("\n--- 回测TOP策略今日推荐 ---")
        strategies_def = define_strategies()
        for s in precision_strats[:10]:
            sname = s['strategy']
            if sname in strategies_def:
                selected = sorted([n for n in range(1, 81) if strategies_def[sname]['filter'](features[n])])
                print(f"  {sname} (回测命中率:{s['hit_rate']:.1%}): {selected}")

        # 分位逻辑运算今日结果
        print("\n--- 分位逻辑运算今日结果 (仅显示非空) ---")
        logic_with_backtest = []
        for lname, lnums in logic.items():
            valid = sorted([n for n in lnums if 1 <= n <= 80])
            if valid:
                # 查找回测精度
                bt = None
                for s in summary:
                    if s['strategy'] == lname:
                        bt = s
                        break
                bt_rate = bt['hit_rate'] if bt else -1
                logic_with_backtest.append((lname, valid, bt_rate, bt))

        # 按回测精度排序
        logic_with_backtest.sort(key=lambda x: -x[2])
        for lname, valid, bt_rate, bt in logic_with_backtest[:30]:
            bt_str = f"回测:{bt_rate:.1%}" if bt_rate >= 0 else "无回测数据"
            days_str = f" [{bt['days_active']}天]" if bt else ""
            print(f"  {lname}: {valid} ({bt_str}{days_str})")

        # 动量候选
        print("\n--- 动量策略今日结果 ---")
        print(f"  昨日(02-27)开奖: {sorted(yesterday_actual)}")
        for mname, mnums in sorted(momentum.items()):
            valid = sorted([n for n in mnums if 1 <= n <= 80])
            if valid:
                print(f"  {mname}: {valid}")

        # ==========================================
        # 综合打分: 集成所有高精度策略的投票
        # ==========================================
        print("\n--- 综合投票 (所有回测命中率>30%的策略投票) ---")
        vote_counter = Counter()
        vote_details = defaultdict(list)

        # 基础策略投票
        for s in summary:
            if s['hit_rate'] < 0.30 or s['days_active'] < 5:
                continue
            sname = s['strategy']

            # 获取今日选号
            today_selected = set()
            if sname in strategies_def:
                today_selected = {n for n in range(1, 81) if strategies_def[sname]['filter'](features[n])}
            elif sname in logic:
                today_selected = {n for n in logic[sname] if 1 <= n <= 80}
            elif sname in momentum:
                today_selected = {n for n in momentum[sname] if 1 <= n <= 80}

            weight = s['hit_rate']  # 用精度作为权重
            for num in today_selected:
                vote_counter[num] += weight
                vote_details[num].append(f"{sname}({s['hit_rate']:.0%})")

        # 排名输出
        if vote_counter:
            print(f"\n  号码加权投票排名 (权重=策略回测命中率):")
            print(f"  {'排名':<4} {'号码':<6} {'加权票数':>8} {'支持策略数':>10} {'部分支持策略'}")
            print(f"  {'-'*80}")
            for rank, (num, score) in enumerate(vote_counter.most_common(30), 1):
                n_strategies = len(vote_details[num])
                detail_str = '; '.join(vote_details[num][:3])
                if n_strategies > 3:
                    detail_str += f' +{n_strategies-3}more'
                print(f"  {rank:<4} {num:<6} {score:>7.2f} {n_strategies:>10} {detail_str}")

    # ==========================================
    # 输出JSON供报告使用
    # ==========================================
    output = {
        'backtest_date_range': f"{pred_dates_valid[0]}~{pred_dates_valid[-1]}",
        'total_backtest_days': len(pred_dates_valid),
        'top_precision_strategies': [],
        'tracking_numbers': {},
        'today_recommendations': {},
    }

    for s in precision_strats[:20]:
        output['top_precision_strategies'].append({
            'strategy': s['strategy'],
            'hit_rate': round(s['hit_rate'], 4),
            'total_hits': s['total_hits'],
            'total_selected': s['total_selected'],
            'avg_selected_per_day': round(s['avg_selected_per_day'], 1),
            'days_active': s['days_active'],
            'zero_hit_day_rate': round(s['zero_hit_day_rate'], 4),
        })

    for num, records in tracking_numbers.items():
        total_days = len(records)
        hit_days = sum(1 for r in records if r['hit'])
        output['tracking_numbers'][str(num)] = {
            'total_days': total_days,
            'hit_days': hit_days,
            'hit_rate': round(hit_days / total_days, 4) if total_days > 0 else 0,
            'recent_10': records[-10:]
        }

    if today_result and vote_counter:
        output['today_recommendations'] = {
            'vote_ranking': [(num, round(score, 3)) for num, score in vote_counter.most_common(20)],
            'momentum': {k: sorted(list(v)) for k, v in momentum.items() if v},
        }

    output_path = os.path.join(FORECAST_DIR, '2026-02-28', 'precision_backtest_results.json')
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    print(f"\n结果已保存: {output_path}")

    return summary, precision_strats, tracking_numbers, today_result, vote_counter, vote_details

if __name__ == '__main__':
    main()
