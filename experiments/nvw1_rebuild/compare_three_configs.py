#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
三组对照分析: 精确定位信号崩塌根因
================================================================
A组: 旧predictions (nvw=2 + 11个known_cov[batch] 或 nvw=2 + 2个known_cov[daily])
B组: nvw=1 + 2个known_cov (正确配置)
C组: nvw=2 + 2个known_cov (对照组 — 仅修复known_cov, 保持nvw=2)

对照矩阵:
  A vs C: 隔离known_cov效应 (nvw都是2, 但known_cov不同)
  A vs B: 全部修复 (nvw+known_cov都变了)
  B vs C: 隔离nvw效应 (known_cov都正确, nvw不同)
"""

import os, sys
import pandas as pd
import numpy as np
from pathlib import Path
from collections import defaultdict

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

OLD_PRED_DIR = PROJECT_ROOT / "Forecasted" / "kl8"          # A组
NVW1_PRED_DIR = Path(__file__).resolve().parent / "predictions"  # B组
NVW2_FIXED_DIR = Path(__file__).resolve().parent / "predictions_nvw2_fixed"  # C组

from Tools.accuracy_first_engine import (
    load_data, get_actual, hybrid_scoring, select_accuracy_first,
    compute_exact_hit_p_value, summarize_strategy_results,
    PRED_DIR,
)


def load_predictions_from_dir(date_str, pred_dir):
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


def run_engine_backtest(df, target_cols, pred_dir, dates):
    """Run the EXISTING engine (old weights) against any prediction dir"""
    results = defaultdict(list)
    eligible = 0

    import Tools.accuracy_first_engine as engine
    orig_pred_dir = engine.PRED_DIR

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
        eligible += 1

        # Temporarily override PRED_DIR for delta signals
        engine.PRED_DIR = pred_dir
        sr = hybrid_scoring(pred_raw, train_df, target_cols, date_str)
        sel = select_accuracy_first(sr)
        engine.PRED_DIR = orig_pred_dir

        # S★+
        s_star = set(n for n, _, _, _ in sel.get('S_star', []))
        s_star_plus = s_star | set(n for n, _, _, _ in sel.get('S_star_supplement', []))

        for strat_name, nums in [
            ('S*+', s_star_plus),
            ('S*+p2', s_star_plus if len(s_star_plus) >= 2 else set()),
        ]:
            if nums:
                h = len(actual & nums)
                results[strat_name].append({
                    'date': date_str, 'pool': len(nums), 'hits': h,
                    'prec': h / len(nums)})

        # S★+sweet
        pred_stab = sr.get('pred_stability', {})
        sweet = set(n for n in s_star_plus if 20 <= pred_stab.get(n, 0) <= 29)
        if sweet:
            h = len(actual & sweet)
            results['S*+sweet'].append({
                'date': date_str, 'pool': len(sweet), 'hits': h,
                'prec': h / len(sweet)})

        # Top-K
        sorted_final = sel['all_sorted']
        for k in [5, 10]:
            nums = set(n for n, _ in sorted_final[:k])
            h = len(actual & nums)
            results[f'Top-{k}'].append({
                'date': date_str, 'pool': k, 'hits': h, 'prec': h / k})

    results['_meta'] = {'eligible_days': eligible}
    return results


def summarize(results, strat):
    data = results.get(strat, [])
    if not data:
        return None
    elig = results.get('_meta', {}).get('eligible_days', 0)
    return summarize_strategy_results(data, elig)


def main():
    print("=" * 90)
    print("三组对照分析: 精确定位信号崩塌根因")
    print("=" * 90)

    # Find common dates
    c_dates = sorted(d.name for d in NVW2_FIXED_DIR.iterdir()
                     if d.is_dir() and (d / 'predictions.csv').exists())
    a_dates = sorted(d.name for d in OLD_PRED_DIR.iterdir()
                     if d.is_dir() and (d / 'predictions.csv').exists())
    b_dates = sorted(d.name for d in NVW1_PRED_DIR.iterdir()
                     if d.is_dir() and (d / 'predictions.csv').exists())

    common = sorted(set(a_dates) & set(b_dates) & set(c_dates))
    print(f"\nA组 (旧): {len(a_dates)} 天")
    print(f"B组 (nvw=1+fix): {len(b_dates)} 天")
    print(f"C组 (nvw=2+fix): {len(c_dates)} 天")
    print(f"三组共同: {len(common)} 天")

    if len(common) < 10:
        print(f"\n⚠️ 共同日期不足10天, 等待C组完成")
        return

    print(f"共同日期: {common[0]} ~ {common[-1]}")

    df, target_cols = load_data()

    # 预测重叠分析
    print(f"\n{'='*90}")
    print("预测重叠分析 (WE mean)")
    print(f"{'='*90}")

    ab_overlaps = []
    ac_overlaps = []
    bc_overlaps = []
    for d in common:
        a = load_predictions_from_dir(d, OLD_PRED_DIR)
        b = load_predictions_from_dir(d, NVW1_PRED_DIR)
        c = load_predictions_from_dir(d, NVW2_FIXED_DIR)
        if not all([a, b, c]):
            continue
        for model in ['WeightedEnsemble', 'TemporalFusionTransformer', 'RecursiveTabular']:
            for pred, label in [(a, 'A'), (b, 'B'), (c, 'C')]:
                pass  # just checking existence
            a_set = b_set = c_set = set()
            for pred, sets in [(a, 'a_set'), (b, 'b_set'), (c, 'c_set')]:
                for mk in pred:
                    if model in mk and 'mean' in pred[mk]:
                        if sets == 'a_set': a_set = pred[mk]['mean']['set']
                        elif sets == 'b_set': b_set = pred[mk]['mean']['set']
                        else: c_set = pred[mk]['mean']['set']

            if a_set and b_set and c_set:
                if model == 'WeightedEnsemble':
                    ab_overlaps.append(len(a_set & b_set) / 20)
                    ac_overlaps.append(len(a_set & c_set) / 20)
                    bc_overlaps.append(len(b_set & c_set) / 20)

    if ab_overlaps:
        print(f"\n  WE mean overlap (across {len(ab_overlaps)} days):")
        print(f"    A↔B (旧 vs nvw=1): {np.mean(ab_overlaps):.1%}")
        print(f"    A↔C (旧 vs nvw=2+fix): {np.mean(ac_overlaps):.1%}")
        print(f"    B↔C (nvw=1 vs nvw=2+fix): {np.mean(bc_overlaps):.1%}")
        print()
        if np.mean(ac_overlaps) > 0.8:
            print("    → A≈C: known_cov bug影响不大, nvw是主要因素")
        elif np.mean(ac_overlaps) < 0.4:
            print("    → A≠C: known_cov bug是主要因素!")
        else:
            print("    → A与C中等重叠: 两者都有影响")

    # 回测对比
    print(f"\n{'='*90}")
    print(f"引擎回测对比 ({len(common)} 天, 使用旧引擎权重)")
    print(f"{'='*90}")

    res_a = run_engine_backtest(df, target_cols, OLD_PRED_DIR, common)
    res_b = run_engine_backtest(df, target_cols, NVW1_PRED_DIR, common)
    res_c = run_engine_backtest(df, target_cols, NVW2_FIXED_DIR, common)

    strategies = ['S*+', 'S*+p2', 'S*+sweet', 'Top-5', 'Top-10']

    print(f"\n{'Strategy':<12} │ {'A:旧(nvw2+bug)':^22} │ {'B:nvw1+fix':^22} │ {'C:nvw2+fix':^22}")
    print(f"{'─'*12}─┼─{'─'*22}─┼─{'─'*22}─┼─{'─'*22}")

    for strat in strategies:
        parts = []
        for res in [res_a, res_b, res_c]:
            s = summarize(res, strat)
            if s:
                p_str = f"{s['selection_precision']:.1%} p={s['p_value_exact']:.3f}"
                sig = '***' if s['p_value_exact'] < 0.001 else '**' if s['p_value_exact'] < 0.01 else '*' if s['p_value_exact'] < 0.05 else ''
                parts.append(f"{p_str}{sig}")
            else:
                parts.append("N/A")
        print(f"  {strat:<10} │ {parts[0]:>22} │ {parts[1]:>22} │ {parts[2]:>22}")

    # 诊断结论
    print(f"\n{'='*90}")
    print("诊断结论")
    print(f"{'='*90}")

    sa = summarize(res_a, 'S*+')
    sb = summarize(res_b, 'S*+')
    sc = summarize(res_c, 'S*+')

    if sa and sb and sc:
        pa = sa['selection_precision']
        pb = sb['selection_precision']
        pc = sc['selection_precision']

        print(f"\n  S★+ 精度: A={pa:.1%}  B={pb:.1%}  C={pc:.1%}")
        print(f"  A→C (修known_cov): {(pc-pa)*100:+.1f}pp")
        print(f"  A→B (修known_cov+nvw): {(pb-pa)*100:+.1f}pp")
        print(f"  C→B (修nvw): {(pb-pc)*100:+.1f}pp")

        # Attribution
        known_cov_effect = pc - pa
        nvw_effect = pb - pc
        total_effect = pb - pa

        print(f"\n  归因分析:")
        print(f"    known_cov效应: {known_cov_effect*100:+.1f}pp ({abs(known_cov_effect/total_effect)*100:.0f}% of total)" if total_effect != 0 else "")
        print(f"    nvw效应: {nvw_effect*100:+.1f}pp ({abs(nvw_effect/total_effect)*100:.0f}% of total)" if total_effect != 0 else "")
        print(f"    总效应: {total_effect*100:+.1f}pp")

        if abs(known_cov_effect) > abs(nvw_effect) * 2:
            print(f"\n  → 结论: known_cov bug是主因!")
        elif abs(nvw_effect) > abs(known_cov_effect) * 2:
            print(f"\n  → 结论: nvw变更是主因!")
        else:
            print(f"\n  → 结论: known_cov和nvw都有显著影响")


if __name__ == '__main__':
    main()
