#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Phase 3: 对比分析 — nvw=1(新) vs nvw=2(旧) predictions 回测
============================================================
1. 检查新predictions完成度
2. 用引擎对新predictions做回测
3. 对比 新/旧 S★+/S★+sweet/S★+HV/CFM_top5 等策略
4. 分析模型权重/预测分布差异
5. 决策建议
"""

import os
import sys
import json
import pandas as pd
import numpy as np
from pathlib import Path
from collections import Counter

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

OLD_PRED_DIR = PROJECT_ROOT / "Forecasted" / "kl8"
NEW_PRED_DIR = Path(__file__).resolve().parent / "predictions"

from Tools.accuracy_first_engine import (
    load_data, get_actual, load_predictions_raw,
    hybrid_scoring, select_accuracy_first,
    compute_exact_hit_p_value, PRED_DIR,
    summarize_strategy_results, print_backtest_results,
)


def load_predictions_from_dir(date_str, pred_dir):
    """加载指定目录的predictions"""
    pf = pred_dir / date_str / "predictions.csv"
    if not pf.exists():
        return None
    preds = pd.read_csv(pf)
    result = {}
    for _, row in preds.iterrows():
        model = row['model']
        q = str(row['quantile'])
        positions = []
        for i in range(1, 21):
            v = row[f'number_{i}']
            if pd.notna(v):
                positions.append(int(round(max(1, min(80, v)))))
            else:
                positions.append(None)
        nums = set(v for v in positions if v is not None and 1 <= v <= 80)
        if model not in result:
            result[model] = {}
        result[model][q] = {'positions': positions, 'set': nums}
    return result


def run_backtest_with_dir(df, target_cols, pred_dir, dates, label=""):
    """用指定predictions目录做回测"""
    from collections import defaultdict
    results = defaultdict(list)
    eligible_days = 0

    for date_str in dates:
        actual = get_actual(df, target_cols, date_str)
        if actual is None:
            continue
        pred_raw = load_predictions_from_dir(date_str, pred_dir)
        if pred_raw is None:
            continue
        train_df = df[df['date'] < pd.Timestamp(date_str)]
        if len(train_df) < 100:
            continue
        eligible_days += 1

        sr = hybrid_scoring(pred_raw, train_df, target_cols, date_str)
        sel = select_accuracy_first(sr)

        # S★+
        s_star_nums = set(n for n, _, _, _ in sel.get('S_star', []))
        s_star_plus = s_star_nums | set(n for n, _, _, _ in sel.get('S_star_supplement', []))
        if s_star_plus:
            hits = len(actual & s_star_plus)
            results['S*+'].append({
                'date': date_str, 'pool': len(s_star_plus), 'hits': hits,
                'prec': hits / len(s_star_plus)})

        # S★+p2
        if len(s_star_plus) >= 2:
            hits = len(actual & s_star_plus)
            results['S*+p2'].append({
                'date': date_str, 'pool': len(s_star_plus), 'hits': hits,
                'prec': hits / len(s_star_plus)})

        # S★+sweet
        pred_stab = sr.get('pred_stability', {})
        sweet = set(n for n in s_star_plus if 20 <= pred_stab.get(n, 0) <= 29)
        if sweet:
            hits = len(actual & sweet)
            results['S*+sweet'].append({
                'date': date_str, 'pool': len(sweet), 'hits': hits,
                'prec': hits / len(sweet)})

        # S★+HV
        vote_ann = sel.get('vote_annotations', {})
        hv = set(n for n in s_star_plus if vote_ann.get(n, {}).get('high_vote', False))
        if hv:
            hits = len(actual & hv)
            results['S*+HV'].append({
                'date': date_str, 'pool': len(hv), 'hits': hits,
                'prec': hits / len(hv)})

        # CFM_top5
        cfm5 = set(sel.get('cfm_top5', []))
        if cfm5:
            hits = len(actual & cfm5)
            results['CFM_top5'].append({
                'date': date_str, 'pool': len(cfm5), 'hits': hits,
                'prec': hits / len(cfm5)})

        # Top-5/10
        sorted_final = sel['all_sorted']
        for k in [5, 10]:
            nums = set(n for n, _ in sorted_final[:k])
            hits = len(actual & nums)
            results[f'Top-{k}'].append({
                'date': date_str, 'pool': k, 'hits': hits,
                'prec': hits / k})

        # AVOID
        avoid = set(sel.get('avoid', []))
        if avoid:
            hits = len(actual & avoid)
            results['AVOID'].append({
                'date': date_str, 'pool': len(avoid), 'hits': hits,
                'prec': hits / len(avoid)})

    results['_meta'] = {'eligible_days': eligible_days}
    return results


def print_comparison(old_results, new_results, label_old="旧(nvw=2)", label_new="新(nvw=1)"):
    """对比打印两组回测结果"""
    strategies = ['S*+', 'S*+p2', 'S*+sweet', 'S*+HV', 'CFM_top5', 'Top-5', 'Top-10', 'AVOID']

    print(f"\n{'Strategy':<12} │ {label_old:^30} │ {label_new:^30} │ {'Delta':>6}")
    print(f"{'':─<12}─┼─{'':─<30}─┼─{'':─<30}─┼─{'':─<6}")

    for strat in strategies:
        old_data = old_results.get(strat, [])
        new_data = new_results.get(strat, [])

        old_elig = old_results.get('_meta', {}).get('eligible_days', 0)
        new_elig = new_results.get('_meta', {}).get('eligible_days', 0)

        if old_data:
            old_sum = summarize_strategy_results(old_data, old_elig)
            old_str = f"{old_sum['selection_precision']:5.1%} p={old_sum['p_value_exact']:.4f} n={old_sum['days']}"
        else:
            old_str = "N/A"
            old_sum = None

        if new_data:
            new_sum = summarize_strategy_results(new_data, new_elig)
            new_str = f"{new_sum['selection_precision']:5.1%} p={new_sum['p_value_exact']:.4f} n={new_sum['days']}"
        else:
            new_str = "N/A"
            new_sum = None

        if old_sum and new_sum:
            delta = (new_sum['selection_precision'] - old_sum['selection_precision']) * 100
            delta_str = f"{delta:+5.1f}pp"
        else:
            delta_str = ""

        print(f"  {strat:<10} │ {old_str:>30} │ {new_str:>30} │ {delta_str:>6}")


def analyze_prediction_differences(old_dir, new_dir, dates):
    """分析预测差异"""
    we_overlaps = []
    tft_overlaps = []
    all_model_overlaps = {}

    for date_str in dates:
        old_pred = load_predictions_from_dir(date_str, old_dir)
        new_pred = load_predictions_from_dir(date_str, new_dir)
        if old_pred is None or new_pred is None:
            continue

        for model in set(old_pred.keys()) & set(new_pred.keys()):
            if 'mean' in old_pred[model] and 'mean' in new_pred[model]:
                old_s = old_pred[model]['mean']['set']
                new_s = new_pred[model]['mean']['set']
                overlap = len(old_s & new_s) / 20 if old_s and new_s else 0
                if model not in all_model_overlaps:
                    all_model_overlaps[model] = []
                all_model_overlaps[model].append(overlap)

    print("\n模型预测重叠度 (旧 vs 新):")
    print(f"  {'Model':<35} {'Avg Overlap':>12} {'Min':>6} {'Max':>6}")
    print(f"  {'─'*35} {'─'*12} {'─'*6} {'─'*6}")
    for model, overlaps in sorted(all_model_overlaps.items()):
        avg = np.mean(overlaps)
        print(f"  {model:<35} {avg:>11.1%} {min(overlaps):>5.1%} {max(overlaps):>5.1%}")


def main():
    print("=" * 80)
    print("Phase 3: 对比分析 — nvw=1(新) vs nvw=2(旧)")
    print("=" * 80)

    # 检查新predictions完成度
    old_dates = sorted(d.name for d in OLD_PRED_DIR.iterdir()
                       if d.is_dir() and (d / 'predictions.csv').exists())
    new_dates = sorted(d.name for d in NEW_PRED_DIR.iterdir()
                       if d.is_dir() and (d / 'predictions.csv').exists())

    common_dates = sorted(set(old_dates) & set(new_dates))
    print(f"\n旧predictions: {len(old_dates)} 天")
    print(f"新predictions: {len(new_dates)} 天")
    print(f"共同日期: {len(common_dates)} 天")

    if len(common_dates) < 10:
        print(f"\n⚠️ 共同日期不足10天, 等待更多重跑完成")
        return

    # 加载数据
    df, target_cols = load_data()

    # 分析预测差异
    print(f"\n{'='*80}")
    print("预测差异分析")
    print(f"{'='*80}")
    analyze_prediction_differences(OLD_PRED_DIR, NEW_PRED_DIR, common_dates)

    # 回测对比
    print(f"\n{'='*80}")
    print(f"回测对比 ({len(common_dates)} 天)")
    print(f"{'='*80}")

    old_results = run_backtest_with_dir(df, target_cols, OLD_PRED_DIR, common_dates, "旧")
    new_results = run_backtest_with_dir(df, target_cols, NEW_PRED_DIR, common_dates, "新")

    print_comparison(old_results, new_results)

    # Walk-Forward稳定性
    print(f"\n{'='*80}")
    print("Walk-Forward 稳定性 (前半 vs 后半)")
    print(f"{'='*80}")

    mid = len(common_dates) // 2
    first_half = common_dates[:mid]
    second_half = common_dates[mid:]

    print(f"\n前半 ({len(first_half)} 天: {first_half[0]}~{first_half[-1]}):")
    new_first = run_backtest_with_dir(df, target_cols, NEW_PRED_DIR, first_half)
    for strat in ['S*+', 'S*+sweet', 'Top-5']:
        data = new_first.get(strat, [])
        if data:
            s = summarize_strategy_results(data, new_first['_meta']['eligible_days'])
            print(f"  {strat}: {s['selection_precision']:.1%} (p={s['p_value_exact']:.4f})")

    print(f"\n后半 ({len(second_half)} 天: {second_half[0]}~{second_half[-1]}):")
    new_second = run_backtest_with_dir(df, target_cols, NEW_PRED_DIR, second_half)
    for strat in ['S*+', 'S*+sweet', 'Top-5']:
        data = new_second.get(strat, [])
        if data:
            s = summarize_strategy_results(data, new_second['_meta']['eligible_days'])
            print(f"  {strat}: {s['selection_precision']:.1%} (p={s['p_value_exact']:.4f})")

    # Leaderboard分析
    print(f"\n{'='*80}")
    print("模型排行榜汇总")
    print(f"{'='*80}")
    all_scores = {}
    for date_str in common_dates:
        lb_file = NEW_PRED_DIR / date_str / 'leaderboard.csv'
        if lb_file.exists():
            lb = pd.read_csv(lb_file)
            for _, row in lb.iterrows():
                model = row['model']
                if model not in all_scores:
                    all_scores[model] = []
                all_scores[model].append(row['score_val'])

    if all_scores:
        print(f"\n  {'Model':<35} {'Avg WQL':>10} {'Rank':>6}")
        sorted_models = sorted(all_scores.items(), key=lambda x: -np.mean(x[1]))
        for rank, (model, scores) in enumerate(sorted_models, 1):
            print(f"  {model:<35} {np.mean(scores):>10.4f} #{rank}")

    # 决策建议
    print(f"\n{'='*80}")
    print("决策建议")
    print(f"{'='*80}")

    new_ssp = new_results.get('S*+', [])
    old_ssp = old_results.get('S*+', [])
    if new_ssp and old_ssp:
        new_s = summarize_strategy_results(new_ssp, new_results['_meta']['eligible_days'])
        old_s = summarize_strategy_results(old_ssp, old_results['_meta']['eligible_days'])
        delta = new_s['selection_precision'] - old_s['selection_precision']
        if delta > 0.02:
            print(f"\n  ✓ 新配置S★+精度 +{delta*100:.1f}pp, 建议替换生产predictions")
        elif delta < -0.02:
            print(f"\n  ⚠ 新配置S★+精度 {delta*100:.1f}pp, 需要进一步分析")
        else:
            print(f"\n  → 差异不显著 ({delta*100:+.1f}pp), 但新配置修复了known_covariates bug")
            print(f"    建议: 替换生产predictions以确保配置一致性")

        if new_s['p_value_exact'] < 0.001:
            print(f"  → 新配置S★+ p={new_s['p_value_exact']:.6f} 仍然高度显著")
        elif new_s['p_value_exact'] < 0.05:
            print(f"  → 新配置S★+ p={new_s['p_value_exact']:.4f} 显著但较弱")
        else:
            print(f"  ⚠ 新配置S★+ p={new_s['p_value_exact']:.4f} 不显著!")


if __name__ == '__main__':
    main()
