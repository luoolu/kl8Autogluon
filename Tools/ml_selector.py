#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
KL8 ML-Based Number Selector v1.0

黑箱方法：从predictions.csv中学习哪些号码模式对应高命中率。
使用LightGBM LambdaRank，严格Walk-Forward回测。

架构：
  predictions.csv (9模型×10分位)
      → 特征提取 (每号码~30特征)
      → LightGBM排序模型
      → 概率输出 + 分层选号

用法:
    python Tools/ml_selector.py                    # Walk-Forward回测
    python Tools/ml_selector.py --predict 2026-03-11  # 预测特定日期
    python Tools/ml_selector.py --live             # 预测最新日期
"""

import os
import sys
import json
import argparse
import warnings
import numpy as np
import pandas as pd
import lightgbm as lgb
from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime

warnings.filterwarnings('ignore')
os.environ['HF_HUB_OFFLINE'] = '1'

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from Tools.accuracy_first_engine import (
    load_data, load_predictions_raw, get_actual,
    PRED_DIR, MODEL_QUALITY, get_model_weight,
    compute_exact_hit_p_value,
)

# ============================================================
# 特征提取
# ============================================================

def extract_features_for_date(date_str, pred_raw, df, target_cols):
    """提取某日80个号码的特征矩阵 + 标签"""
    actual = get_actual(df, target_cols, date_str)
    train_df = df[df['date'] < pd.Timestamp(date_str)]

    features = []
    labels = []
    numbers = list(range(1, 81))

    # ---- 预计算：投票统计 ----
    vote_total = Counter()       # 总投票
    vote_weighted = Counter()    # 加权投票
    vote_by_quantile = defaultdict(lambda: Counter())  # {quantile: {num: count}}
    vote_by_model = defaultdict(lambda: Counter())     # {model: {num: count}}
    positions_map = defaultdict(list)  # {num: [positions...]}

    all_quantiles = ['mean', '0.1', '0.2', '0.3', '0.4', '0.5', '0.6', '0.7', '0.8', '0.9']
    all_models = list(pred_raw.keys())

    for model in pred_raw:
        w = get_model_weight(model)
        for q, data in pred_raw[model].items():
            nums_set = data['set']
            positions = data['positions']
            for pos_idx, n in enumerate(positions):
                vote_total[n] += 1
                vote_weighted[n] += w
                vote_by_quantile[q][n] += 1
                vote_by_model[model][n] += 1
                positions_map[n].append(pos_idx + 1)  # 1-indexed

    # ---- 预计算：历史统计 (向量化) ----
    if len(train_df) >= 30:
        # 构建drawn矩阵 (每行一期，每列是否包含该号码)
        def build_drawn_sets(sub_df):
            drawn = defaultdict(int)
            vals = sub_df[target_cols].values.astype(int)
            for row in vals:
                for n in row:
                    drawn[n] += 1
            return drawn

        freq_30 = build_drawn_sets(train_df.tail(30))
        freq_10 = build_drawn_sets(train_df.tail(10))
        freq_5 = build_drawn_sets(train_df.tail(5))

        # 遗漏值（向量化）
        overdue = {}
        vals_rev = train_df[target_cols].values.astype(int)[::-1]
        found = set()
        for gap_idx, row in enumerate(vals_rev):
            for n in row:
                if n not in found:
                    overdue[n] = gap_idx
                    found.add(n)
            if len(found) == 80:
                break
        for n in numbers:
            if n not in overdue:
                overdue[n] = len(vals_rev)

        # 上期开奖
        last_draw = set(int(train_df.iloc[-1][c]) for c in target_cols)
    else:
        freq_30 = freq_10 = freq_5 = defaultdict(int)
        overdue = {n: 0 for n in numbers}
        last_draw = set()

    # 引擎评分跳过(太慢) — 用原始特征替代
    engine_scores = None
    engine_cal = None
    engine_confirmations = None

    # ---- 逐号码提取特征 ----
    for n in numbers:
        f = {}

        # Group A: 模型共识
        f['vote_total'] = vote_total.get(n, 0)
        f['vote_weighted'] = vote_weighted.get(n, 0.0)

        # 每分位投票 (10个)
        for q in all_quantiles:
            f[f'vote_q_{q}'] = vote_by_quantile[q].get(n, 0)

        # 每模型投票 (汇总为统计量而非9个独立特征，减少维度)
        model_votes = [vote_by_model[m].get(n, 0) for m in all_models]
        f['model_vote_max'] = max(model_votes) if model_votes else 0
        f['model_vote_min'] = min(model_votes) if model_votes else 0
        f['model_vote_std'] = np.std(model_votes) if model_votes else 0

        # 峰值分位 & 分位斜率
        q_votes = [vote_by_quantile[q].get(n, 0) for q in ['0.1', '0.2', '0.3', '0.4', '0.5', '0.6', '0.7', '0.8', '0.9']]
        f['best_quantile_votes'] = max(q_votes) if q_votes else 0
        f['quantile_slope'] = (sum(q_votes[5:8]) - sum(q_votes[0:3])) / 3.0  # 高分位vs低分位

        # 投票spread (多少个分位有≥3模型投票)
        f['vote_spread'] = sum(1 for v in q_votes if v >= 3)

        # Group B: 位置特征
        pos_list = positions_map.get(n, [])
        if pos_list:
            f['mean_position'] = np.mean(pos_list)
            f['position_std'] = np.std(pos_list) if len(pos_list) > 1 else 0
            f['position_min'] = min(pos_list)
            f['position_max'] = max(pos_list)
        else:
            f['mean_position'] = 10.5
            f['position_std'] = 0
            f['position_min'] = 0
            f['position_max'] = 0

        # Group C: 历史统计
        f['freq_30'] = freq_30[n] / 30.0 if isinstance(freq_30, defaultdict) else freq_30.get(n, 0) / 30.0
        f['freq_10'] = freq_10[n] / 10.0 if isinstance(freq_10, defaultdict) else freq_10.get(n, 0) / 10.0
        f['freq_5'] = freq_5[n] / 5.0 if isinstance(freq_5, defaultdict) else freq_5.get(n, 0) / 5.0
        f['overdue'] = overdue.get(n, 0)
        f['in_last_draw'] = 1 if n in last_draw else 0

        # Group D: 跳过引擎meta特征(计算太慢)
        # 改用从prediction直接计算的替代特征
        # 同一模型跨分位出现次数最大值 (CQ proxy)
        f['max_model_q_coverage'] = max(
            (vote_by_model[m].get(n, 0) for m in all_models), default=0
        )
        # 跨≥3模型的分位数 (cross-quantile stability)
        strict_q_count = 0
        for q in ['0.1', '0.2', '0.3', '0.4', '0.5', '0.6', '0.7', '0.8', '0.9']:
            if vote_by_quantile[q].get(n, 0) >= 3:
                strict_q_count += 1
        f['cross_q_stability'] = strict_q_count

        # Group E: 号码属性
        f['number'] = n
        f['zone'] = (n - 1) // 20  # 0-3
        f['is_edge'] = 1 if n <= 10 or n >= 71 else 0

        features.append(f)
        labels.append(1 if actual and n in actual else 0)

    feature_df = pd.DataFrame(features)
    label_arr = np.array(labels)
    return feature_df, label_arr, numbers


def build_dataset(df, target_cols, dates):
    """构建完整特征数据集"""
    all_features = []
    all_labels = []
    all_dates = []
    all_numbers = []

    for date_str in dates:
        actual = get_actual(df, target_cols, date_str)
        if actual is None:
            continue
        pred_raw = load_predictions_raw(date_str)
        if pred_raw is None:
            continue

        feat_df, labels, numbers = extract_features_for_date(
            date_str, pred_raw, df, target_cols
        )
        feat_df['_date'] = date_str
        feat_df['_number'] = numbers
        all_features.append(feat_df)
        all_labels.extend(labels)
        all_dates.extend([date_str] * 80)
        all_numbers.extend(numbers)

    if not all_features:
        return None, None, None, None

    X = pd.concat(all_features, ignore_index=True)
    y = np.array(all_labels)

    # 分离meta列
    meta_cols = ['_date', '_number']
    feature_cols = [c for c in X.columns if c not in meta_cols]

    return X[feature_cols], y, X['_date'].values, X['_number'].values


# ============================================================
# 模型训练 & Walk-Forward回测
# ============================================================

def train_lgbm_ranker(X_train, y_train, groups_train, X_val=None, y_val=None, groups_val=None):
    """训练LightGBM排序模型"""
    params = {
        'objective': 'lambdarank',
        'metric': 'ndcg',
        'ndcg_eval_at': [5, 10, 20],
        'num_leaves': 15,
        'max_depth': 5,
        'min_child_samples': 80,
        'learning_rate': 0.05,
        'n_estimators': 300,
        'reg_alpha': 2.0,
        'reg_lambda': 2.0,
        'subsample': 0.8,
        'colsample_bytree': 0.7,
        'verbose': -1,
        'random_state': 42,
    }

    train_data = lgb.Dataset(X_train, label=y_train, group=groups_train)

    callbacks = [lgb.log_evaluation(0)]
    valid_sets = [train_data]
    valid_names = ['train']

    if X_val is not None and y_val is not None and groups_val is not None:
        val_data = lgb.Dataset(X_val, label=y_val, group=groups_val)
        valid_sets.append(val_data)
        valid_names.append('valid')
        callbacks.append(lgb.early_stopping(30))

    model = lgb.train(
        params,
        train_data,
        num_boost_round=params['n_estimators'],
        valid_sets=valid_sets,
        valid_names=valid_names,
        callbacks=callbacks,
    )
    return model


def train_lgbm_binary(X_train, y_train, X_val=None, y_val=None):
    """训练LightGBM二分类模型"""
    params = {
        'objective': 'binary',
        'metric': 'binary_logloss',
        'num_leaves': 12,
        'max_depth': 4,
        'min_child_samples': 100,
        'learning_rate': 0.01,
        'n_estimators': 500,
        'reg_alpha': 3.0,
        'reg_lambda': 3.0,
        'subsample': 0.7,
        'colsample_bytree': 0.6,
        'scale_pos_weight': 3.0,
        'verbose': -1,
        'random_state': 42,
        'min_gain_to_split': 0.01,
    }

    train_data = lgb.Dataset(X_train, label=y_train)
    callbacks = [lgb.log_evaluation(0)]
    valid_sets = [train_data]
    valid_names = ['train']

    if X_val is not None and y_val is not None:
        val_data = lgb.Dataset(X_val, label=y_val)
        valid_sets.append(val_data)
        valid_names.append('valid')
        # 更宽容的early stopping
        callbacks.append(lgb.early_stopping(50))

    model = lgb.train(
        params,
        train_data,
        num_boost_round=params['n_estimators'],
        valid_sets=valid_sets,
        valid_names=valid_names,
        callbacks=callbacks,
    )
    return model


def walk_forward_backtest(df, target_cols, all_dates, train_window=40, val_window=10,
                          model_type='binary', verbose=False):
    """Walk-Forward回测（预计算所有特征，然后按日期切片）"""
    print(f"\n{'='*70}")
    print(f"  Walk-Forward 回测 (模型: {model_type})")
    print(f"  训练窗口: {train_window}天, 验证窗口: {val_window}天")
    print(f"  总可用日期: {len(all_dates)}天")
    print(f"{'='*70}\n")

    min_start = train_window + val_window
    if len(all_dates) < min_start + 1:
        print(f"错误: 需要至少{min_start+1}天数据")
        return None

    # ---- 预计算所有日期的特征 ----
    print("预计算特征...")
    all_X, all_y, all_d, all_n = build_dataset(df, target_cols, all_dates)
    if all_X is None:
        print("无有效数据")
        return None

    feature_cols = all_X.columns.tolist()
    print(f"  特征数: {len(feature_cols)}, 样本数: {len(all_X)}")

    # 按日期建立索引
    unique_dates = sorted(set(all_d))
    date_to_idx = {}
    for i, d in enumerate(all_d):
        if d not in date_to_idx:
            date_to_idx[d] = []
        date_to_idx[d].append(i)

    print(f"  有效日期: {len(unique_dates)}天")
    print(f"  测试天数: {len(unique_dates) - min_start}天\n")

    results = []
    feature_importance_acc = Counter()

    for test_pos in range(min_start, len(unique_dates)):
        test_date = unique_dates[test_pos]
        train_date_list = unique_dates[max(0, test_pos - train_window - val_window):test_pos - val_window]
        val_date_list = unique_dates[test_pos - val_window:test_pos]

        # 切片
        train_idx = [i for d in train_date_list for i in date_to_idx.get(d, [])]
        val_idx = [i for d in val_date_list for i in date_to_idx.get(d, [])]
        test_idx = date_to_idx.get(test_date, [])

        if not train_idx or not val_idx or not test_idx:
            continue

        X_train = all_X.iloc[train_idx]
        y_train = all_y[train_idx]
        X_val = all_X.iloc[val_idx]
        y_val = all_y[val_idx]
        X_test = all_X.iloc[test_idx]
        y_test = all_y[test_idx]
        test_numbers = all_n[test_idx]

        actual = get_actual(df, target_cols, test_date)
        if actual is None:
            continue

        # 训练
        if model_type == 'ranker':
            groups_train = [80] * len(train_date_list)
            groups_val = [80] * len(val_date_list)
            model = train_lgbm_ranker(
                X_train, y_train, groups_train,
                X_val, y_val, groups_val
            )
        else:
            model = train_lgbm_binary(X_train, y_train, X_val, y_val)

        # 预测
        scores = model.predict(X_test)

        # 排名
        ranked = sorted(zip(test_numbers, scores, y_test), key=lambda x: -x[1])

        # 特征重要性累积
        importance = model.feature_importance(importance_type='gain')
        for fname, imp in zip(feature_cols, importance):
            feature_importance_acc[fname] += imp

        # 评估各策略
        day_result = {'date': test_date}
        for k in [3, 5, 8, 10, 15, 20]:
            top_k = set(n for n, s, _ in ranked[:k])
            hits = len(actual & top_k)
            prec = hits / k
            day_result[f'top{k}_hits'] = hits
            day_result[f'top{k}_prec'] = prec
            day_result[f'top{k}_nums'] = sorted(top_k)

        # 自适应S级
        mean_score = np.mean(scores)
        std_score = np.std(scores)
        s_threshold = mean_score + 1.5 * std_score
        s_nums = set(n for n, s, _ in ranked if s >= s_threshold)
        if s_nums:
            s_hits = len(actual & s_nums)
            day_result['s_pool'] = len(s_nums)
            day_result['s_hits'] = s_hits
            day_result['s_prec'] = s_hits / len(s_nums)
        else:
            day_result['s_pool'] = 0
            day_result['s_hits'] = 0
            day_result['s_prec'] = 0.0

        results.append(day_result)

        if verbose:
            s_str = f"S={day_result['s_hits']}/{day_result['s_pool']}" if day_result['s_pool'] > 0 else "S=[]"
            print(f"  {test_date}: {s_str} top5={day_result['top5_hits']}/5 "
                  f"top10={day_result['top10_hits']}/10 top20={day_result['top20_hits']}/20")

    if not results:
        print("无有效结果")
        return None

    # 汇总
    rdf = pd.DataFrame(results)
    print(f"\n{'='*70}")
    print(f"  Walk-Forward 回测结果 ({len(rdf)}天)")
    print(f"  日期范围: {rdf['date'].iloc[0]} ~ {rdf['date'].iloc[-1]}")
    print(f"{'='*70}\n")

    print(f"{'策略':<12} {'平均池':<8} {'精度':<8} {'Lift':<10} {'p值':<12} {'显著性'}")
    print(f"{'-'*60}")

    for strategy in ['s', 'top3', 'top5', 'top8', 'top10', 'top15', 'top20']:
        if strategy == 's':
            valid = rdf[rdf['s_pool'] > 0]
            if len(valid) == 0:
                continue
            total_hits = valid['s_hits'].sum()
            total_pool = valid['s_pool'].sum()
            avg_pool = valid['s_pool'].mean()
            label = 'S级(ML)'
        else:
            k = int(strategy.replace('top', ''))
            total_hits = rdf[f'top{k}_hits'].sum()
            total_pool = len(rdf) * k
            avg_pool = k
            label = f'Top-{k}'

        prec = total_hits / total_pool * 100 if total_pool > 0 else 0
        lift = prec - 25

        # p值 (二项近似)
        from scipy.stats import binomtest
        bt = binomtest(int(total_hits), int(total_pool), 0.25, alternative='greater')
        p = bt.pvalue

        sig = '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else ''
        print(f"  {label:<12} {avg_pool:<8.1f} {prec:<8.1f}% {lift:+8.1f}pp  {p:<12.6f} {sig}")

    # 特征重要性
    print(f"\n{'='*70}")
    print(f"  Top-15 特征重要性 (累计gain)")
    print(f"{'='*70}\n")
    top_features = feature_importance_acc.most_common(15)
    for rank, (fname, imp) in enumerate(top_features, 1):
        print(f"  {rank:2d}. {fname:<30} {imp:.1f}")

    # 最近10天趋势
    if len(rdf) >= 10:
        last10 = rdf.tail(10)
        print(f"\n最近10天表现:")
        for _, row in last10.iterrows():
            s_str = f"S={row['s_hits']}/{row['s_pool']}" if row['s_pool'] > 0 else "S=[]"
            print(f"  {row['date']}: {s_str} top5={row['top5_hits']}/5 top20={row['top20_hits']}/20")

    return rdf, feature_importance_acc


def predict_single_date(date_str, df, target_cols, all_dates, train_window=50):
    """预测单日号码"""
    # 找到date_str在all_dates中的位置
    if date_str in all_dates:
        idx = all_dates.index(date_str)
        train_dates = all_dates[max(0, idx - train_window):idx]
    else:
        # 使用所有可用日期训练
        train_dates = all_dates[-train_window:]

    print(f"\n预测日期: {date_str}")
    print(f"训练数据: {train_dates[0]} ~ {train_dates[-1]} ({len(train_dates)}天)")

    # 构建训练集
    X_train, y_train, d_train, n_train = build_dataset(df, target_cols, train_dates)
    if X_train is None:
        print("训练数据不足")
        return None

    # 训练模型
    model = train_lgbm_binary(X_train, y_train)

    # 预测
    pred_raw = load_predictions_raw(date_str)
    if pred_raw is None:
        print(f"无{date_str}的predictions.csv")
        return None

    X_test, y_test, numbers = extract_features_for_date(
        date_str, pred_raw, df, target_cols
    )
    scores = model.predict(X_test)

    # 排名
    ranked = sorted(zip(numbers, scores), key=lambda x: -x[1])

    # S级（高置信）
    mean_s = np.mean(scores)
    std_s = np.std(scores)
    s_threshold = mean_s + 1.5 * std_s
    a_threshold = mean_s + 0.8 * std_s

    print(f"\n{'='*60}")
    print(f"  ML Selector 预测结果 — {date_str}")
    print(f"{'='*60}")

    # S级
    s_nums = [(n, s) for n, s in ranked if s >= s_threshold]
    a_nums = [(n, s) for n, s in ranked if a_threshold <= s < s_threshold]

    print(f"\n  S级(ML) [{len(s_nums)}个]: {[n for n, s in s_nums]}")
    for n, s in s_nums:
        print(f"    #{n:2d}  score={s:.4f}")

    print(f"\n  A级(ML) [{len(a_nums)}个]: {[n for n, s in a_nums]}")
    for n, s in a_nums:
        print(f"    #{n:2d}  score={s:.4f}")

    print(f"\n  Top-5:  {[n for n, s in ranked[:5]]}")
    print(f"  Top-10: {[n for n, s in ranked[:10]]}")
    print(f"  Top-20: {[n for n, s in ranked[:20]]}")

    # AVOID
    avoid = [n for n, s in ranked[-10:] if s < mean_s - std_s]
    print(f"  AVOID:  {avoid}")

    # 验证（如果有实际数据）
    actual = get_actual(df, target_cols, date_str)
    if actual:
        print(f"\n  实际开奖: {sorted(actual)}")
        for label, nums_list in [
            ('S级', [n for n, s in s_nums]),
            ('Top-5', [n for n, s in ranked[:5]]),
            ('Top-10', [n for n, s in ranked[:10]]),
            ('Top-20', [n for n, s in ranked[:20]]),
        ]:
            hits = set(nums_list) & actual
            pct = len(hits) / len(nums_list) * 100 if nums_list else 0
            print(f"  {label}: {len(hits)}/{len(nums_list)} ({pct:.1f}%) → {sorted(hits)}")

    # 特征重要性
    importance = model.feature_importance(importance_type='gain')
    top_feat = sorted(zip(X_test.columns, importance), key=lambda x: -x[1])[:10]
    print(f"\n  Top-10 特征:")
    for fname, imp in top_feat:
        print(f"    {fname:<30} {imp:.1f}")

    return {
        'date': date_str,
        'ranked': ranked,
        's_nums': [n for n, s in s_nums],
        'a_nums': [n for n, s in a_nums],
        'top5': [n for n, s in ranked[:5]],
        'top10': [n for n, s in ranked[:10]],
        'top20': [n for n, s in ranked[:20]],
        'avoid': avoid,
        'model': model,
    }


# ============================================================
# 主程序
# ============================================================

def main():
    parser = argparse.ArgumentParser(description='KL8 ML-Based Number Selector')
    parser.add_argument('--predict', type=str, help='预测特定日期')
    parser.add_argument('--live', action='store_true', help='预测最新日期')
    parser.add_argument('--model', type=str, default='binary', choices=['binary', 'ranker'],
                        help='模型类型 (default: binary)')
    parser.add_argument('--train-window', type=int, default=50, help='训练窗口天数')
    parser.add_argument('--val-window', type=int, default=10, help='验证窗口天数')
    parser.add_argument('--verbose', '-v', action='store_true', help='详细输出')
    args = parser.parse_args()

    # 加载数据
    df, target_cols = load_data()

    # 收集所有有效日期
    all_dates = sorted([
        d.name for d in PRED_DIR.iterdir()
        if d.is_dir() and d.name.startswith('202')
    ])
    print(f"可用预测日期: {len(all_dates)}天 ({all_dates[0]} ~ {all_dates[-1]})")

    if args.predict:
        predict_single_date(args.predict, df, target_cols, all_dates, args.train_window)
    elif args.live:
        # 预测最新日期
        predict_single_date(all_dates[-1], df, target_cols, all_dates, args.train_window)
    else:
        # Walk-Forward回测
        walk_forward_backtest(
            df, target_cols, all_dates,
            train_window=args.train_window,
            val_window=args.val_window,
            model_type=args.model,
            verbose=args.verbose,
        )


if __name__ == '__main__':
    main()
