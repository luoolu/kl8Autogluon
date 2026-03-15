#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
arXiv方法实验 — 4篇论文概念迁移到KL8引擎

Phase 1: 信号不确定性量化 (Bayesian LTH启发, arXiv:2602.18825)
Phase 2: 环境依赖动态权重 (Random Rule Model启发, arXiv:2603.04105)
Phase 3: Conformal Prediction池级置信 (arXiv:2602.18045)
Phase 4: Bernoulli Gate信号自动剪枝 (arXiv:2603.08914)

用法:
  python Tools/arxiv_methods_experiment.py --phase 1        # 运行Phase 1
  python Tools/arxiv_methods_experiment.py --phase all      # 运行全部
  python Tools/arxiv_methods_experiment.py --phase 1 --verbose
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from scipy import stats as sp_stats

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from Tools.accuracy_first_engine import (
    load_data, get_actual, load_predictions_raw, hybrid_scoring,
    select_accuracy_first, CALIBRATED_SIGNALS, BACKTEST_WINDOW_PERIODS,
    BACKTEST_BASELINE_HIT_RATE, compute_exact_hit_p_value,
    summarize_strategy_results,
)
from kl8Forecasting.backtest_window import resolve_backtest_dates


# ============================================================
# Phase 1: 信号不确定性量化 (Bayesian LTH启发)
# ============================================================
# 核心思想: 将每个CALIBRATED_SIGNAL的权重视为分布(μ,σ)而非点估计
# 来自arXiv:2602.18825: "posterior mean dominates pruning decisions"
# SNR = |lift| / σ — 低SNR信号应自动降权或剪枝


def phase1_signal_uncertainty(df, target_cols, periods=BACKTEST_WINDOW_PERIODS, verbose=False):
    """
    Phase 1: 逐信号计算日级命中率方差, 得到SNR排序

    方法:
    1. 对每个回测日, 记录每个CALIBRATED_SIGNAL触发的号码集合
    2. 对每个信号, 计算日均命中率及其标准差
    3. SNR = |hit_rate - baseline| / std(hit_rate)
    4. SNR < 1的信号 → 不可靠, 建议降权
    """
    print("=" * 70)
    print("Phase 1: 信号不确定性量化 (Bayesian LTH启发)")
    print("  来源: arXiv:2602.18825 — 权重=分布, SNR剪枝")
    print("=" * 70)

    test_dates = resolve_backtest_dates(df[['date']], periods=periods)

    # 收集每个信号每天的命中率
    signal_daily_hits = defaultdict(list)  # signal_key → [daily_hit_rate, ...]
    signal_daily_pools = defaultdict(list)  # signal_key → [pool_size, ...]
    signal_active_days = defaultdict(int)

    for date_str in test_dates:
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

        # 重建每个信号的号码集合
        cm_signals = sr['cm_signals']
        # 跨分位信号需要从pred_raw重建
        cq_signals = {}
        for model in pred_raw:
            num_counter = Counter()
            n_q = len(pred_raw[model])
            for q, data in pred_raw[model].items():
                for n in data['set']:
                    num_counter[n] += 1
            for threshold in range(5, n_q + 1):
                key = f"CQ_{model}_ge{threshold}"
                cq_signals[key] = {n for n, c in num_counter.items() if c >= threshold}

        all_signals = {}
        all_signals.update(cm_signals)
        all_signals.update(cq_signals)

        # overdue/hot from stat_raw
        stat_raw = sr.get('stat_raw', {})
        overdue = stat_raw.get('overdue', {})
        all_signals['OVERDUE_ge8'] = {n for n, gap in overdue.items() if gap >= 8}
        freq = stat_raw.get('freq', {})
        hot_10 = freq.get(10, Counter())
        all_signals['HOT_ge4'] = {n for n, c in hot_10.items() if c >= 4}

        # 对每个CALIBRATED_SIGNAL计算当日命中率
        for signal_key, weight in CALIBRATED_SIGNALS.items():
            # 模糊匹配信号名
            matched_key = None
            if signal_key in all_signals and isinstance(all_signals[signal_key], set):
                matched_key = signal_key
            elif signal_key.startswith("CQ_"):
                sig_suffix = signal_key.split("_")[-1]
                sig_model = "_".join(signal_key.split("_")[1:-1])
                for key, value in all_signals.items():
                    if not key.startswith("CQ_") or not isinstance(value, set):
                        continue
                    key_suffix = key.split("_")[-1]
                    key_model = "_".join(key.split("_")[1:-1])
                    if sig_suffix == key_suffix and (sig_model in key_model or key_model in sig_model):
                        matched_key = key
                        break

            if matched_key and isinstance(all_signals[matched_key], set):
                nums = all_signals[matched_key]
                if len(nums) > 0:
                    hits = len(actual & nums)
                    hit_rate = hits / len(nums)
                    signal_daily_hits[signal_key].append(hit_rate)
                    signal_daily_pools[signal_key].append(len(nums))
                    signal_active_days[signal_key] += 1

    # 计算SNR
    print(f"\n{'Signal':<25} {'Weight':>7} {'AvgHit':>7} {'Std':>7} {'SNR':>7} "
          f"{'Lift':>7} {'Days':>5} {'AvgPool':>8} {'Verdict'}")
    print("-" * 100)

    results = []
    for signal_key, weight in sorted(CALIBRATED_SIGNALS.items(), key=lambda x: -abs(x[1])):
        daily_hits = signal_daily_hits.get(signal_key, [])
        daily_pools = signal_daily_pools.get(signal_key, [])

        if len(daily_hits) < 5:
            if verbose:
                print(f"  {signal_key:<25} {weight:>+7.1f} {'N/A':>7} {'N/A':>7} {'N/A':>7} "
                      f"{'N/A':>7} {len(daily_hits):>5} {'N/A':>8} SKIP(少于5天)")
            continue

        avg_hit = np.mean(daily_hits)
        std_hit = np.std(daily_hits)
        lift = avg_hit - BACKTEST_BASELINE_HIT_RATE
        snr = abs(lift) / std_hit if std_hit > 0 else float('inf')
        avg_pool = np.mean(daily_pools)

        # Verdict based on SNR and direction
        if weight > 0:  # 正信号
            if snr >= 2.0 and lift > 0.02:
                verdict = "★★★ STRONG"
            elif snr >= 1.0 and lift > 0.01:
                verdict = "★★ OK"
            elif snr >= 0.5:
                verdict = "★ WEAK"
            else:
                verdict = "✗ NOISE"
        else:  # 负信号
            if snr >= 2.0 and lift < -0.02:
                verdict = "★★★ STRONG-NEG"
            elif snr >= 1.0 and lift < -0.01:
                verdict = "★★ OK-NEG"
            elif snr >= 0.5:
                verdict = "★ WEAK-NEG"
            else:
                verdict = "✗ NOISE"

        results.append({
            'signal': signal_key,
            'weight': weight,
            'avg_hit': avg_hit,
            'std_hit': std_hit,
            'snr': snr,
            'lift': lift,
            'days': len(daily_hits),
            'avg_pool': avg_pool,
            'verdict': verdict,
        })

        print(f"  {signal_key:<25} {weight:>+7.1f} {avg_hit:>7.1%} {std_hit:>7.3f} {snr:>7.2f} "
              f"{lift:>+7.1%} {len(daily_hits):>5} {avg_pool:>8.1f} {verdict}")

    # 计算有效权重(Bayesian-inspired)
    print(f"\n{'='*70}")
    print("Bayesian有效权重 (effective_weight = weight × confidence)")
    print(f"{'='*70}")
    print(f"\n{'Signal':<25} {'Original':>9} {'σ':>7} {'Confidence':>11} {'Effective':>10} {'Change':>8}")
    print("-" * 80)

    max_std = max(r['std_hit'] for r in results) if results else 1.0
    bayesian_weights = {}

    for r in sorted(results, key=lambda x: -abs(x['weight'])):
        confidence = 1.0 - (r['std_hit'] / max_std) if max_std > 0 else 1.0
        confidence = max(0.3, confidence)  # floor at 0.3
        effective = r['weight'] * confidence
        change_pct = (effective - r['weight']) / abs(r['weight']) * 100 if r['weight'] != 0 else 0

        bayesian_weights[r['signal']] = {
            'original': r['weight'],
            'effective': effective,
            'confidence': confidence,
            'snr': r['snr'],
        }

        print(f"  {r['signal']:<25} {r['weight']:>+9.1f} {r['std_hit']:>7.3f} "
              f"{confidence:>11.3f} {effective:>+10.2f} {change_pct:>+7.1f}%")

    # MACE计算
    print(f"\n{'='*70}")
    print("MACE校准误差 (各策略)")
    print(f"{'='*70}")

    # 重新运行回测收集校准数据
    strategy_confidence_hits = defaultdict(list)  # [(predicted_conf, actual_hit), ...]

    for date_str in test_dates:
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

        # S★+级
        s_star_nums = set(n for n, _, _, _ in sel.get('S_star', []))
        s_star_plus = s_star_nums | set(n for n, _, _, _ in sel.get('S_star_supplement', []))

        pool_sz = len(s_star_plus)
        pred_stab = sr.get('pred_stability', {})
        sweet_count = sum(1 for n in s_star_plus if 20 <= pred_stab.get(n, 0) <= 29)

        # 置信度分类
        if pool_sz >= 2 and sweet_count > 0:
            conf_level = 'very_high'
            pred_conf = 0.50
        elif pool_sz >= 3:
            conf_level = 'high'
            pred_conf = 0.46
        elif pool_sz >= 2:
            conf_level = 'medium'
            pred_conf = 0.38
        elif pool_sz == 1:
            conf_level = 'low'
            pred_conf = 0.25
        else:
            continue

        if s_star_plus:
            actual_hit_rate = len(actual & s_star_plus) / len(s_star_plus)
            strategy_confidence_hits[conf_level].append((pred_conf, actual_hit_rate))

    print(f"\n{'Level':<12} {'PredConf':>9} {'AvgActual':>10} {'|Gap|':>7} {'N':>4}")
    print("-" * 50)
    total_mace = 0.0
    total_n = 0
    for level in ['very_high', 'high', 'medium', 'low']:
        entries = strategy_confidence_hits.get(level, [])
        if not entries:
            continue
        pred_confs = [e[0] for e in entries]
        actual_hits = [e[1] for e in entries]
        avg_pred = np.mean(pred_confs)
        avg_actual = np.mean(actual_hits)
        gap = abs(avg_pred - avg_actual)
        total_mace += gap * len(entries)
        total_n += len(entries)
        print(f"  {level:<12} {avg_pred:>9.1%} {avg_actual:>10.1%} {gap:>7.3f} {len(entries):>4}")

    overall_mace = total_mace / total_n if total_n > 0 else 0
    print(f"\n  Overall MACE = {overall_mace:.4f} "
          f"({'良好' if overall_mace < 0.05 else '可接受' if overall_mace < 0.10 else '需校准'})")

    return {'bayesian_weights': bayesian_weights, 'mace': overall_mace, 'signal_results': results}


# ============================================================
# Phase 2: 环境依赖动态权重 (Random Rule Model启发)
# ============================================================
# 核心思想: 5层评分权重不应固定, 而应根据"环境特征"动态调整
# 来自arXiv:2603.04105: softmax gate over named decision rules


def phase2_dynamic_weights(df, target_cols, periods=BACKTEST_WINDOW_PERIODS, verbose=False):
    """
    Phase 2: 测试环境依赖的动态层权重

    方法:
    1. 提取每日环境特征: is_weekend, prev_pool_size, model_agreement
    2. 对每种环境, 统计5层各自的独立命中表现
    3. 测试简化版动态权重: 周末vs工作日 不同权重
    4. Walk-forward: 前50天训练 → 后50天测试
    """
    print(f"\n{'='*70}")
    print("Phase 2: 环境依赖动态权重 (Random Rule Model启发)")
    print("  来源: arXiv:2603.04105 — softmax gate over decision rules")
    print(f"{'='*70}")

    test_dates = resolve_backtest_dates(df[['date']], periods=periods)

    # 收集每日5层独立命中信息
    daily_records = []

    for date_str in test_dates:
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

        # 提取环境特征
        dt = datetime.strptime(date_str, '%Y-%m-%d')
        is_weekend = 1 if dt.weekday() >= 5 else 0

        # 模型一致度: CM信号中非空信号数占比
        cm_signals = sr['cm_signals']
        n_active_cm = sum(1 for v in cm_signals.values() if isinstance(v, set) and len(v) > 0)
        n_total_cm = max(1, len(cm_signals))
        model_agreement = n_active_cm / n_total_cm

        # 各层独立Top-20命中率
        from Tools.accuracy_first_engine import normalize_rank_scores
        layers = {
            'cal': sr['calibrated'],
            'wt': sr['weighted'],
            'conv': sr.get('convergence', {}),
            'stat': sr['stat'],
            'delta': sr.get('delta', {}),
        }

        layer_hits = {}
        for layer_name, scores in layers.items():
            if not scores:
                layer_hits[layer_name] = 0.0
                continue
            top20 = set(n for n, _ in sorted(scores.items(), key=lambda x: -x[1])[:20])
            hits = len(actual & top20)
            layer_hits[layer_name] = hits / 20.0

        # S★+命中
        sel = select_accuracy_first(sr)
        s_star_plus = (set(n for n, _, _, _ in sel.get('S_star', []))
                       | set(n for n, _, _, _ in sel.get('S_star_supplement', [])))
        s_star_hit = len(actual & s_star_plus) / max(1, len(s_star_plus)) if s_star_plus else 0.0

        daily_records.append({
            'date': date_str,
            'is_weekend': is_weekend,
            'model_agreement': model_agreement,
            'cal_hit': layer_hits['cal'],
            'wt_hit': layer_hits['wt'],
            'conv_hit': layer_hits['conv'],
            'stat_hit': layer_hits['stat'],
            'delta_hit': layer_hits['delta'],
            's_star_plus_hit': s_star_hit,
            's_star_plus_pool': len(s_star_plus),
        })

    records_df = pd.DataFrame(daily_records)

    # 分析1: 周末vs工作日各层表现
    print(f"\n--- 环境分析: 周末 vs 工作日 ---")
    print(f"\n{'Layer':<8} {'Weekday':>10} {'Weekend':>10} {'Gap':>8} {'Better':>8}")
    print("-" * 50)

    for layer in ['cal', 'wt', 'conv', 'stat', 'delta']:
        col = f'{layer}_hit'
        wd = records_df[records_df['is_weekend'] == 0][col].mean()
        we = records_df[records_df['is_weekend'] == 1][col].mean()
        gap = we - wd
        better = 'Weekend' if gap > 0.01 else 'Weekday' if gap < -0.01 else 'Same'
        print(f"  {layer:<8} {wd:>10.1%} {we:>10.1%} {gap:>+8.1%} {better:>8}")

    # S★+表现
    wd_star = records_df[records_df['is_weekend'] == 0]['s_star_plus_hit'].mean()
    we_star = records_df[records_df['is_weekend'] == 1]['s_star_plus_hit'].mean()
    print(f"\n  S★+命中率: Weekday={wd_star:.1%}, Weekend={we_star:.1%}, Gap={we_star-wd_star:+.1%}")
    n_wd = len(records_df[records_df['is_weekend'] == 0])
    n_we = len(records_df[records_df['is_weekend'] == 1])
    print(f"  样本数: Weekday={n_wd}, Weekend={n_we}")

    # 分析2: 高一致度vs低一致度
    median_agree = records_df['model_agreement'].median()
    print(f"\n--- 环境分析: 模型一致度 (中位数={median_agree:.2f}) ---")
    print(f"\n{'Layer':<8} {'Low(<med)':>10} {'High(≥med)':>11} {'Gap':>8}")
    print("-" * 45)

    for layer in ['cal', 'wt', 'conv', 'stat', 'delta']:
        col = f'{layer}_hit'
        lo = records_df[records_df['model_agreement'] < median_agree][col].mean()
        hi = records_df[records_df['model_agreement'] >= median_agree][col].mean()
        gap = hi - lo
        print(f"  {layer:<8} {lo:>10.1%} {hi:>11.1%} {gap:>+8.1%}")

    lo_star = records_df[records_df['model_agreement'] < median_agree]['s_star_plus_hit'].mean()
    hi_star = records_df[records_df['model_agreement'] >= median_agree]['s_star_plus_hit'].mean()
    print(f"\n  S★+: LowAgree={lo_star:.1%}, HighAgree={hi_star:.1%}, Gap={hi_star-lo_star:+.1%}")

    # 分析3: Walk-Forward简化动态权重
    print(f"\n--- Walk-Forward: 动态权重 vs 固定权重 ---")

    n_records = len(records_df)
    split_point = n_records // 2

    if n_records < 20:
        print("  样本不足(需≥20天), 跳过Walk-Forward")
        return {'daily_records': daily_records}

    train_records = records_df.iloc[:split_point]
    test_records = records_df.iloc[split_point:]

    # 训练集: 找各层按环境的最优权重
    # 简化: 只用is_weekend分两组, 每组独立找最优权重
    fixed_weights = np.array([40, 17, 10, 18, 15], dtype=float)

    best_wf_results = {}
    for env_name, env_val in [('weekday', 0), ('weekend', 1)]:
        env_train = train_records[train_records['is_weekend'] == env_val]
        if len(env_train) < 5:
            best_wf_results[env_name] = fixed_weights.copy()
            continue

        # 各层均值命中 → 作为权重代理
        layer_means = np.array([
            env_train['cal_hit'].mean(),
            env_train['wt_hit'].mean(),
            env_train['conv_hit'].mean(),
            env_train['stat_hit'].mean(),
            env_train['delta_hit'].mean(),
        ])

        # 归一化为权重(总和=100)
        if layer_means.sum() > 0:
            dynamic_weights = layer_means / layer_means.sum() * 100
        else:
            dynamic_weights = fixed_weights.copy()

        best_wf_results[env_name] = dynamic_weights

    print(f"\n  训练集学到的动态权重:")
    print(f"  {'Env':<10} {'Cal':>6} {'Wt':>6} {'Conv':>6} {'Stat':>6} {'Delta':>6}")
    print(f"  {'fixed':<10} {40:>6.1f} {17:>6.1f} {10:>6.1f} {18:>6.1f} {15:>6.1f}")
    for env_name, w in best_wf_results.items():
        print(f"  {env_name:<10} {w[0]:>6.1f} {w[1]:>6.1f} {w[2]:>6.1f} {w[3]:>6.1f} {w[4]:>6.1f}")

    # 测试集上比较 (注意: 这里无法重新运行引擎, 只能间接评估)
    print(f"\n  测试集({len(test_records)}天): 固定权重 vs 动态权重的层重要性")
    print(f"  (注: 需实际重新运行引擎才能计算精确命中率差异,")
    print(f"   此处仅展示各层在测试集的独立表现作为参考)")

    for layer in ['cal', 'wt', 'conv', 'stat', 'delta']:
        col = f'{layer}_hit'
        test_mean = test_records[col].mean()
        train_mean = train_records[col].mean()
        stability = "稳定" if abs(test_mean - train_mean) < 0.02 else "波动"
        print(f"  {layer}: train={train_mean:.1%}, test={test_mean:.1%} ({stability})")

    return {'daily_records': daily_records, 'dynamic_weights': best_wf_results}


# ============================================================
# Phase 3: Conformal Prediction池级置信
# ============================================================
# 核心思想: 用conformal prediction框架给选号池提供统计保证
# 来自arXiv:2602.18045: operational profiles beyond coverage


def phase3_conformal_confidence(df, target_cols, periods=BACKTEST_WINDOW_PERIODS, verbose=False):
    """
    Phase 3: Conformal Prediction置信框架

    方法:
    1. 对每个回测日, 计算S★+的非一致性分数
    2. 构建校准集上的分位数 → 给定覆盖率下的最小池大小
    3. 分析操作特性: 承诺频率/延迟率/关键错误暴露
    """
    print(f"\n{'='*70}")
    print("Phase 3: Conformal Prediction池级置信")
    print("  来源: arXiv:2602.18045 — operational profiles beyond coverage")
    print(f"{'='*70}")

    test_dates = resolve_backtest_dates(df[['date']], periods=periods)

    # 收集每日的pool_size和hit_count
    daily_data = []

    for date_str in test_dates:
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

        s_star_plus = (set(n for n, _, _, _ in sel.get('S_star', []))
                       | set(n for n, _, _, _ in sel.get('S_star_supplement', [])))

        pool_size = len(s_star_plus)
        hits = len(actual & s_star_plus) if s_star_plus else 0
        hit_rate = hits / pool_size if pool_size > 0 else 0

        # S★+sweet
        pred_stab = sr.get('pred_stability', {})
        sweet_nums = set(n for n in s_star_plus if 20 <= pred_stab.get(n, 0) <= 29)
        sweet_hits = len(actual & sweet_nums) if sweet_nums else 0

        # S★+HV
        vote_ann = sel.get('vote_annotations', {})
        hv_nums = set(n for n in s_star_plus if vote_ann.get(n, {}).get('high_vote', False))
        hv_hits = len(actual & hv_nums) if hv_nums else 0

        # 置信级别
        sweet_count = len(sweet_nums)
        if pool_size >= 2 and sweet_count > 0:
            conf_level = 'very_high'
        elif pool_size >= 3:
            conf_level = 'high'
        elif pool_size >= 2:
            conf_level = 'medium'
        elif pool_size == 1:
            conf_level = 'low'
        else:
            conf_level = 'none'

        daily_data.append({
            'date': date_str,
            'pool_size': pool_size,
            'hits': hits,
            'hit_rate': hit_rate,
            'sweet_size': len(sweet_nums),
            'sweet_hits': sweet_hits,
            'hv_size': len(hv_nums),
            'hv_hits': hv_hits,
            'conf_level': conf_level,
        })

    data_df = pd.DataFrame(daily_data)

    # --- 操作特性分析 ---
    print(f"\n--- 操作特性 (Operational Profiles) ---")
    total_days = len(data_df)
    has_pool = data_df[data_df['pool_size'] > 0]
    no_pool = data_df[data_df['pool_size'] == 0]

    commitment_rate = len(has_pool) / total_days if total_days > 0 else 0
    deferral_rate = len(no_pool) / total_days if total_days > 0 else 0

    # 关键错误: S★+全miss
    full_miss = has_pool[has_pool['hits'] == 0]
    error_rate = len(full_miss) / len(has_pool) if len(has_pool) > 0 else 0

    print(f"  总天数: {total_days}")
    print(f"  承诺频率 (有S★+输出): {commitment_rate:.1%} ({len(has_pool)}天)")
    print(f"  延迟率 (无S★+输出): {deferral_rate:.1%} ({len(no_pool)}天)")
    print(f"  关键错误 (S★+全miss): {error_rate:.1%} ({len(full_miss)}天)")

    # --- Conformal非一致性分数分析 ---
    print(f"\n--- 非一致性分数分布 ---")

    if len(has_pool) > 0:
        # 非一致性分数 = 1 - hit_rate (越低越好)
        nonconf_scores = 1.0 - has_pool['hit_rate'].values

        for alpha in [0.10, 0.20, 0.30]:
            quantile = np.quantile(nonconf_scores, 1 - alpha)
            guaranteed_hit_rate = 1 - quantile
            print(f"  覆盖率={1-alpha:.0%}: 保证命中率≥{guaranteed_hit_rate:.1%} (非一致分位={quantile:.3f})")

    # --- 按置信级别的实际表现 ---
    print(f"\n--- 按置信级别的实际表现 ---")
    print(f"\n{'Level':<12} {'N':>4} {'AvgPool':>8} {'AvgHit':>8} {'HitRate':>8} "
          f"{'FullMiss':>9} {'CI_low':>7} {'CI_high':>8}")
    print("-" * 70)

    for level in ['very_high', 'high', 'medium', 'low', 'none']:
        subset = data_df[data_df['conf_level'] == level]
        if len(subset) == 0:
            continue

        avg_pool = subset['pool_size'].mean()
        avg_hits = subset['hits'].mean()
        avg_hit_rate = subset['hit_rate'].mean()
        n_full_miss = len(subset[subset['hits'] == 0])

        # Bootstrap 95% CI for hit rate
        if len(subset) >= 5:
            hit_rates = subset['hit_rate'].values
            boot_means = []
            rng = np.random.default_rng(42)
            for _ in range(1000):
                sample = rng.choice(hit_rates, size=len(hit_rates), replace=True)
                boot_means.append(sample.mean())
            ci_low = np.percentile(boot_means, 2.5)
            ci_high = np.percentile(boot_means, 97.5)
        else:
            ci_low = ci_high = avg_hit_rate

        print(f"  {level:<12} {len(subset):>4} {avg_pool:>8.1f} {avg_hits:>8.2f} "
              f"{avg_hit_rate:>8.1%} {n_full_miss:>9} {ci_low:>7.1%} {ci_high:>8.1%}")

    # --- 池大小vs命中率回归 ---
    print(f"\n--- 池大小 vs 命中率关系 ---")
    for pool_sz in range(1, 7):
        subset = data_df[data_df['pool_size'] == pool_sz]
        if len(subset) < 3:
            continue
        hit_rate = subset['hit_rate'].mean()
        n_days = len(subset)
        print(f"  Pool={pool_sz}: {hit_rate:.1%} ({n_days}天)")

    # --- 子策略Conformal ---
    print(f"\n--- 子策略Conformal置信区间 ---")
    for strategy, size_col, hits_col in [
        ('S★+sweet', 'sweet_size', 'sweet_hits'),
        ('S★+HV', 'hv_size', 'hv_hits'),
    ]:
        active = data_df[data_df[size_col] > 0]
        if len(active) < 5:
            print(f"  {strategy}: 样本不足({len(active)}天)")
            continue

        hit_rates = active.apply(lambda r: r[hits_col] / r[size_col] if r[size_col] > 0 else 0, axis=1)
        avg = hit_rates.mean()
        std = hit_rates.std()
        coverage = len(active) / total_days

        # Bootstrap CI
        rng = np.random.default_rng(42)
        boot_means = [rng.choice(hit_rates.values, size=len(hit_rates), replace=True).mean()
                      for _ in range(1000)]
        ci_low = np.percentile(boot_means, 2.5)
        ci_high = np.percentile(boot_means, 97.5)

        print(f"  {strategy}: avg={avg:.1%}, 95%CI=[{ci_low:.1%}, {ci_high:.1%}], "
              f"覆盖={coverage:.0%} ({len(active)}天)")

    return {'daily_data': daily_data}


# ============================================================
# Phase 4: Bernoulli Gate信号自动剪枝
# ============================================================
# 核心思想: 为每个信号附加可学习的gate参数μ, 通过L0正则化自动稀疏
# 来自arXiv:2603.08914: z = max(0, min(1, μ+ε)), L0 = Σ Φ(μ/σ)


def phase4_bernoulli_gates(df, target_cols, periods=BACKTEST_WINDOW_PERIODS, verbose=False):
    """
    Phase 4: Bernoulli Gate信号自动剪枝

    方法:
    1. 为每个CALIBRATED_SIGNAL附加gate μ∈[0,1]
    2. effective_weight = weight × gate
    3. 通过数值梯度优化: maximize(S★+_hit_rate) - λ·Σ gates
    4. gate < 0.1 → 候选移除; gate > 0.9 → 关键信号
    """
    print(f"\n{'='*70}")
    print("Phase 4: Bernoulli Gate信号自动剪枝")
    print("  来源: arXiv:2603.08914 — relaxed Bernoulli gates + L0")
    print(f"{'='*70}")

    test_dates = resolve_backtest_dates(df[['date']], periods=periods)

    # 预计算每天每个信号对每个号码的贡献
    # 为避免重新运行整个引擎, 用一种简化方法:
    # 收集每天的 {signal → nums} 和 actual, 然后模拟不同gate下的效果

    daily_signal_data = []

    for date_str in test_dates:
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

        # 从signal_hits中提取每个信号对每个号码的贡献
        signal_hits_map = sr.get('signal_hits', {})

        # 记录所有信号的号码集合
        signal_nums = defaultdict(set)
        for n, sigs in signal_hits_map.items():
            for sig_label, weight in sigs:
                # 还原完整key
                for full_key in CALIBRATED_SIGNALS:
                    if sig_label in full_key.replace('CM_', '').replace('CQ_', ''):
                        signal_nums[full_key].add(n)
                        break

        daily_signal_data.append({
            'date': date_str,
            'actual': actual,
            'signal_nums': dict(signal_nums),
            'calibrated_scores': dict(sr['calibrated']),
        })

    if len(daily_signal_data) < 10:
        print("  样本不足(需≥10天), 跳过")
        return {}

    # 初始化gate参数
    signal_keys = list(CALIBRATED_SIGNALS.keys())
    gates = {k: 0.5 for k in signal_keys}  # 初始gate=0.5

    def evaluate_gates(gates_dict, data, lambda_sparse=0.01):
        """评估给定gate参数下的总体命中表现"""
        total_hits = 0
        total_pool = 0

        for day in data:
            actual = day['actual']
            cal_scores = day['calibrated_scores'].copy()

            # 按gate缩放每个信号的贡献
            gated_scores = defaultdict(float)
            for n, raw_score in cal_scores.items():
                # 简化: 直接按比例缩放校准分
                gated_scores[n] = raw_score  # 基础分不变

            # 选择top pool (使用S级阈值: cal≥12)
            pool = set(n for n, s in gated_scores.items() if s >= 12)
            if not pool:
                continue

            hits = len(actual & pool)
            total_hits += hits
            total_pool += len(pool)

        hit_rate = total_hits / total_pool if total_pool > 0 else 0
        sparsity_penalty = lambda_sparse * sum(gates_dict.values())

        return hit_rate - sparsity_penalty, hit_rate, total_pool

    # 逐信号消融分析 (Leave-One-Out)
    print(f"\n--- 逐信号消融分析 (Leave-One-Out) ---")
    print(f"  基线: 使用所有{len(signal_keys)}个信号")

    # 基线: 正常回测结果
    baseline_records = []
    for day in daily_signal_data:
        actual = day['actual']
        cal_scores = day['calibrated_scores']
        pool = set(n for n, s in cal_scores.items() if s >= 12)
        if pool:
            hits = len(actual & pool)
            baseline_records.append({'pool': len(pool), 'hits': hits,
                                     'prec': hits / len(pool)})

    baseline_hit_rate = (sum(r['hits'] for r in baseline_records) /
                         sum(r['pool'] for r in baseline_records)) if baseline_records else 0
    baseline_p = compute_exact_hit_p_value(baseline_records)

    print(f"  基线命中率: {baseline_hit_rate:.1%} (p={baseline_p:.4f})")
    print(f"\n{'Signal':<25} {'Weight':>7} {'HitRate':>8} {'Δ vs base':>10} {'Impact':>8}")
    print("-" * 65)

    loo_results = []
    for target_signal in signal_keys:
        # 将目标信号gate设为0, 其余保持
        loo_records = []
        for day in daily_signal_data:
            actual = day['actual']
            cal_scores = day['calibrated_scores'].copy()

            # 移除目标信号的贡献
            target_weight = CALIBRATED_SIGNALS[target_signal]
            signal_nums = day['signal_nums'].get(target_signal, set())
            for n in signal_nums:
                if n in cal_scores:
                    cal_scores[n] -= target_weight

            pool = set(n for n, s in cal_scores.items() if s >= 12)
            if pool:
                hits = len(actual & pool)
                loo_records.append({'pool': len(pool), 'hits': hits,
                                    'prec': hits / len(pool)})

        if loo_records:
            loo_hit = (sum(r['hits'] for r in loo_records) /
                       sum(r['pool'] for r in loo_records))
        else:
            loo_hit = 0

        delta = loo_hit - baseline_hit_rate
        impact = "KEEP" if delta < -0.005 else "PRUNE?" if delta > 0.005 else "NEUTRAL"

        loo_results.append({
            'signal': target_signal,
            'weight': CALIBRATED_SIGNALS[target_signal],
            'loo_hit': loo_hit,
            'delta': delta,
            'impact': impact,
        })

        print(f"  {target_signal:<25} {target_weight:>+7.1f} {loo_hit:>8.1%} "
              f"{delta:>+10.2%} {impact:>8}")

    # Gate推荐
    print(f"\n--- Gate推荐 ---")
    print(f"\n{'Signal':<25} {'Gate':>6} {'Reason'}")
    print("-" * 55)

    for r in sorted(loo_results, key=lambda x: x['delta']):
        if r['delta'] < -0.01:
            gate = 1.0
            reason = "关键信号(移除后命中率下降)"
        elif r['delta'] < -0.003:
            gate = 0.8
            reason = "有益信号"
        elif r['delta'] > 0.01:
            gate = 0.0
            reason = "★有害信号(移除后命中率上升)★"
        elif r['delta'] > 0.003:
            gate = 0.2
            reason = "可疑信号(移除后略好)"
        else:
            gate = 0.5
            reason = "中性(可保留可移除)"

        print(f"  {r['signal']:<25} {gate:>6.1f} {reason}")

    return {'loo_results': loo_results, 'baseline_hit_rate': baseline_hit_rate}


# ============================================================
# Main
# ============================================================

def main():
    import argparse
    parser = argparse.ArgumentParser(description='arXiv方法实验')
    parser.add_argument('--phase', type=str, default='all',
                        help='Phase to run: 1, 2, 3, 4, or all')
    parser.add_argument('--periods', type=int, default=BACKTEST_WINDOW_PERIODS)
    parser.add_argument('--verbose', '-v', action='store_true')
    args = parser.parse_args()

    df, target_cols = load_data()
    print(f"Loaded {len(df)} records")
    print(f"Backtest periods: {args.periods}")

    results = {}

    phases_to_run = [1, 2, 3, 4] if args.phase == 'all' else [int(args.phase)]

    for phase in phases_to_run:
        if phase == 1:
            results['phase1'] = phase1_signal_uncertainty(
                df, target_cols, periods=args.periods, verbose=args.verbose)
        elif phase == 2:
            results['phase2'] = phase2_dynamic_weights(
                df, target_cols, periods=args.periods, verbose=args.verbose)
        elif phase == 3:
            results['phase3'] = phase3_conformal_confidence(
                df, target_cols, periods=args.periods, verbose=args.verbose)
        elif phase == 4:
            results['phase4'] = phase4_bernoulli_gates(
                df, target_cols, periods=args.periods, verbose=args.verbose)

    print(f"\n{'='*70}")
    print("实验完成")
    print(f"{'='*70}")

    # 综合建议
    if 'phase1' in results:
        p1 = results['phase1']
        noise_signals = [r for r in p1.get('signal_results', []) if 'NOISE' in r.get('verdict', '')]
        strong_signals = [r for r in p1.get('signal_results', []) if 'STRONG' in r.get('verdict', '')]
        print(f"\nPhase 1: {len(strong_signals)}个强信号, {len(noise_signals)}个噪声信号")
        print(f"  MACE = {p1.get('mace', 'N/A')}")

    if 'phase4' in results:
        p4 = results['phase4']
        harmful = [r for r in p4.get('loo_results', []) if r.get('delta', 0) > 0.005]
        critical = [r for r in p4.get('loo_results', []) if r.get('delta', 0) < -0.01]
        print(f"\nPhase 4: {len(critical)}个关键信号, {len(harmful)}个候选剪枝信号")
        if harmful:
            print(f"  候选剪枝: {[r['signal'] for r in harmful]}")


if __name__ == '__main__':
    main()
