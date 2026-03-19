#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
B组回测分析 — 对比基线(Forecasted/kl8/) vs B组(+PatchTST+DLinear)
================================================================

分析维度:
  1. 逐模型WQL和命中率对比
  2. PatchTST/DLinear的增量贡献
  3. Ensemble权重变化
  4. 引擎信号(CM/CQ/S★+)端到端命中率对比
  5. 互补性分析: PatchTST/DLinear与TFT的独立命中
"""
import os, sys, json
import numpy as np
import pandas as pd
from pathlib import Path
from collections import Counter, defaultdict
from scipy import stats as sp_stats

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_FILE = PROJECT_ROOT / 'Data' / 'kl8_data.csv'
BASELINE_DIR = PROJECT_ROOT / 'Forecasted' / 'kl8'
B_DIR = PROJECT_ROOT / 'experiments' / 'model_diversity' / 'backtest_B'


def load_lottery_data():
    """加载开奖数据"""
    df = pd.read_csv(DATA_FILE)
    df['date'] = pd.to_datetime(df['date'].str.strip())
    target_cols = [f'num_{i}' for i in range(1, 21)]
    for c in target_cols:
        df[c] = pd.to_numeric(df[c], errors='coerce')
    df = df.sort_values('date').drop_duplicates(subset='date', keep='last').reset_index(drop=True)
    return df, target_cols


def get_actual_numbers(df, target_cols, date_str):
    """获取某日实际开奖号码"""
    row = df[df['date'] == pd.Timestamp(date_str)]
    if len(row) == 0:
        return None
    return set(int(row[c].values[0]) for c in target_cols)


def parse_predictions(pred_file):
    """解析predictions.csv → {model: {quantile: [numbers]}}"""
    pred_df = pd.read_csv(pred_file)
    result = {}
    for _, row in pred_df.iterrows():
        model = row['model']
        q = str(row['quantile'])
        nums = []
        for i in range(1, 21):
            v = row.get(f'number_{i}')
            if pd.notna(v):
                nums.append(int(round(float(v))))
        if model not in result:
            result[model] = {}
        result[model][q] = set(nums)
    return result


def compute_cm_signals(preds, q_str='0.8', threshold=6):
    """计算跨模型共识信号 — CM_q{q}_ge{threshold}"""
    counter = Counter()
    models = [m for m in preds if m != 'WeightedEnsemble']
    for m in models:
        if q_str in preds[m]:
            for n in preds[m][q_str]:
                counter[n] += 1
    return set(n for n, c in counter.items() if c >= threshold)


def compute_top_n(preds, n=5):
    """简化版Top-N: 加权投票"""
    model_weights = {
        'DirectTabular': 1.3, 'RecursiveTabular': 1.1,
        'Chronos2': 0.95, 'Chronos2SmallFineTuned': 1.0,
        'ChronosWithRegressor[bolt_small]': 0.9,
        'TemporalFusionTransformer': 0.75, 'DeepAR': 0.6,
        'SeasonalNaive': 0.8,
        'PatchTST': 0.85, 'DLinear': 0.85,  # 新模型初始权重
    }
    votes = Counter()
    for m, qs in preds.items():
        if m == 'WeightedEnsemble':
            continue
        w = model_weights.get(m, 0.8)
        for q_str in ['mean', '0.5', '0.8']:
            if q_str in qs:
                for num in qs[q_str]:
                    votes[num] += w
    return [n for n, _ in votes.most_common(n)]


def main():
    print("=" * 70)
    print("  B组回测分析: 基线 vs +PatchTST+DLinear")
    print("=" * 70)

    df, target_cols = load_lottery_data()

    # 获取B组所有日期
    b_dates = sorted([d.name for d in B_DIR.iterdir()
                      if d.is_dir() and (d / 'predictions.csv').exists()])
    print(f"B组回测天数: {len(b_dates)} ({b_dates[0]}~{b_dates[-1]})")

    # 找基线对应日期(从Forecasted/kl8/)
    baseline_dates = sorted([d.name for d in BASELINE_DIR.iterdir()
                             if d.is_dir() and (d / 'predictions.csv').exists()
                             and d.name in set(b_dates)])
    common_dates = sorted(set(b_dates) & set(baseline_dates))
    print(f"基线可用天数: {len(baseline_dates)}")
    print(f"共同日期: {len(common_dates)}")

    # ================================================================
    # 1. 逐模型分析
    # ================================================================
    print("\n" + "=" * 70)
    print("  1. 逐模型Top-20命中率")
    print("=" * 70)

    # B组逐模型命中率
    model_hits = defaultdict(list)  # model -> [hit_rate per day]
    model_unique_hits = defaultdict(list)  # model -> [hit numbers per day]

    for date in b_dates:
        actual = get_actual_numbers(df, target_cols, date)
        if actual is None:
            continue

        pred_file = B_DIR / date / 'predictions.csv'
        preds = parse_predictions(pred_file)

        for model, qs in preds.items():
            # 用mean分位的20个号码
            if 'mean' in qs:
                predicted = qs['mean']
                hits = len(predicted & actual)
                model_hits[model].append(hits / 20)
                model_unique_hits[model].append(predicted & actual)

    print(f"\n{'模型':<40} {'天数':>5} {'平均命中':>8} {'p值':>10} {'Sig':>5}")
    print("-" * 70)
    model_summary = []
    for model in sorted(model_hits.keys()):
        rates = model_hits[model]
        avg = np.mean(rates)
        total_hits = sum(int(r * 20) for r in rates)
        total_pool = 20 * len(rates)
        p = sp_stats.binomtest(total_hits, total_pool, 0.25, alternative='greater').pvalue
        sig = '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else ''
        print(f"  {model:<38} {len(rates):>5} {avg:>8.1%} {p:>10.4f} {sig:>5}")
        model_summary.append({
            'model': model, 'days': len(rates), 'avg_hit': round(avg, 4),
            'total_hits': total_hits, 'total_pool': total_pool, 'p': round(p, 6), 'sig': sig
        })

    # ================================================================
    # 2. PatchTST/DLinear 增量贡献
    # ================================================================
    print("\n" + "=" * 70)
    print("  2. PatchTST/DLinear 增量贡献(独立命中)")
    print("=" * 70)

    new_models = ['PatchTST', 'DLinear']
    old_models = ['SeasonalNaive', 'RecursiveTabular', 'DirectTabular',
                  'TemporalFusionTransformer', 'DeepAR',
                  'Chronos2', 'Chronos2SmallFineTuned',
                  'ChronosWithRegressor[bolt_small]']

    # 独立命中 = 新模型命中但所有旧模型未命中
    unique_hit_days = {m: 0 for m in new_models}
    unique_hit_numbers = {m: [] for m in new_models}
    overlap_with_tft = {m: 0 for m in new_models}
    total_days = 0

    for date in b_dates:
        actual = get_actual_numbers(df, target_cols, date)
        if actual is None:
            continue

        preds = parse_predictions(B_DIR / date / 'predictions.csv')
        total_days += 1

        # 收集旧模型所有mean预测的命中号码
        old_hits = set()
        for m in old_models:
            if m in preds and 'mean' in preds[m]:
                old_hits.update(preds[m]['mean'] & actual)

        tft_hits = set()
        if 'TemporalFusionTransformer' in preds and 'mean' in preds['TemporalFusionTransformer']:
            tft_hits = preds['TemporalFusionTransformer']['mean'] & actual

        for nm in new_models:
            if nm in preds and 'mean' in preds[nm]:
                nm_hits = preds[nm]['mean'] & actual
                unique = nm_hits - old_hits
                if unique:
                    unique_hit_days[nm] += 1
                    unique_hit_numbers[nm].extend(unique)
                # 与TFT重叠
                overlap_with_tft[nm] += len(nm_hits & tft_hits)

    for nm in new_models:
        print(f"\n  {nm}:")
        print(f"    独立命中天数: {unique_hit_days[nm]}/{total_days} ({unique_hit_days[nm]/total_days:.1%})")
        print(f"    独立命中号码数: {len(unique_hit_numbers[nm])}")
        print(f"    与TFT重叠命中: {overlap_with_tft[nm]}")

    # ================================================================
    # 3. CM信号对比 (核心: 这是引擎最终使用的信号)
    # ================================================================
    print("\n" + "=" * 70)
    print("  3. CM信号对比: 8模型 vs 10模型")
    print("=" * 70)

    cm_configs = [
        ('CM8_q0.8_ge7', '0.8', 7, old_models),
        ('CM8_q0.8_ge6', '0.8', 6, old_models),
        ('CM10_q0.8_ge7', '0.8', 7, None),  # None = all models
        ('CM10_q0.8_ge6', '0.8', 6, None),
        ('CM10_q0.8_ge8', '0.8', 8, None),  # 新阈值
        ('CM8_qmean_ge7', 'mean', 7, old_models),
        ('CM10_qmean_ge7', 'mean', 7, None),
        ('CM10_qmean_ge8', 'mean', 8, None),
    ]

    cm_results = {}
    for label, q_str, threshold, model_subset in cm_configs:
        hits_total = 0
        pool_total = 0
        active_days = 0

        for date in b_dates:
            actual = get_actual_numbers(df, target_cols, date)
            if actual is None:
                continue

            preds = parse_predictions(B_DIR / date / 'predictions.csv')

            # 计算CM
            counter = Counter()
            models = model_subset if model_subset else [m for m in preds if m != 'WeightedEnsemble']
            for m in models:
                if m in preds and q_str in preds[m]:
                    for n in preds[m][q_str]:
                        counter[n] += 1
            selected = set(n for n, c in counter.items() if c >= threshold)

            if selected:
                active_days += 1
                hits_total += len(selected & actual)
                pool_total += len(selected)

        if pool_total > 0:
            precision = hits_total / pool_total
            p = sp_stats.binomtest(hits_total, pool_total, 0.25, alternative='greater').pvalue
            sig = '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else ''
            avg_pool = pool_total / active_days if active_days > 0 else 0
            cm_results[label] = {
                'precision': precision, 'p': p, 'sig': sig,
                'active': active_days, 'avg_pool': avg_pool,
                'hits': hits_total, 'pool': pool_total
            }
            print(f"  {label:<20} {precision:>6.1%} p={p:.4f}{sig:>4} "
                  f"active={active_days:>3} avg_pool={avg_pool:.1f}")
        else:
            print(f"  {label:<20} (无数据)")

    # ================================================================
    # 4. Top-N 对比
    # ================================================================
    print("\n" + "=" * 70)
    print("  4. Top-N 命中率对比")
    print("=" * 70)

    for top_n in [5, 10, 20]:
        hits_b = 0
        pool_b = 0
        hits_baseline = 0
        pool_baseline = 0

        for date in common_dates:
            actual = get_actual_numbers(df, target_cols, date)
            if actual is None:
                continue

            # B组
            preds_b = parse_predictions(B_DIR / date / 'predictions.csv')
            top_b = compute_top_n(preds_b, top_n)
            hits_b += len(set(top_b) & actual)
            pool_b += top_n

            # 基线
            preds_a = parse_predictions(BASELINE_DIR / date / 'predictions.csv')
            top_a = compute_top_n(preds_a, top_n)
            hits_baseline += len(set(top_a) & actual)
            pool_baseline += top_n

        prec_b = hits_b / pool_b if pool_b else 0
        prec_a = hits_baseline / pool_baseline if pool_baseline else 0
        p_b = sp_stats.binomtest(hits_b, pool_b, 0.25, alternative='greater').pvalue if pool_b else 1
        p_a = sp_stats.binomtest(hits_baseline, pool_baseline, 0.25, alternative='greater').pvalue if pool_baseline else 1
        diff = prec_b - prec_a

        print(f"  Top-{top_n}: B={prec_b:.1%}(p={p_b:.4f}) vs A={prec_a:.1%}(p={p_a:.4f}) diff={diff:+.1%}")

    # ================================================================
    # 5. Ensemble权重分析 (B组中PatchTST/DLinear是否被ensemble选中)
    # ================================================================
    print("\n" + "=" * 70)
    print("  5. WeightedEnsemble vs TFT(单模型) — B组")
    print("=" * 70)

    we_wins = 0
    tft_wins = 0
    equal = 0

    for date in b_dates:
        actual = get_actual_numbers(df, target_cols, date)
        if actual is None:
            continue

        preds = parse_predictions(B_DIR / date / 'predictions.csv')
        if 'WeightedEnsemble' not in preds or 'TemporalFusionTransformer' not in preds:
            continue

        we_hits = len(preds['WeightedEnsemble'].get('mean', set()) & actual)
        tft_hits = len(preds['TemporalFusionTransformer'].get('mean', set()) & actual)

        if we_hits > tft_hits:
            we_wins += 1
        elif tft_hits > we_hits:
            tft_wins += 1
        else:
            equal += 1

    total = we_wins + tft_wins + equal
    print(f"  WE > TFT: {we_wins}/{total} ({we_wins/total:.1%})")
    print(f"  TFT > WE: {tft_wins}/{total} ({tft_wins/total:.1%})")
    print(f"  相同: {equal}/{total} ({equal/total:.1%})")

    # ================================================================
    # 6. PatchTST+DLinear互补性: 当TFT miss时是否补救
    # ================================================================
    print("\n" + "=" * 70)
    print("  6. 互补性: TFT miss时PatchTST/DLinear是否补救")
    print("=" * 70)

    rescue_count = {m: 0 for m in new_models}
    tft_miss_days = 0

    for date in b_dates:
        actual = get_actual_numbers(df, target_cols, date)
        if actual is None:
            continue

        preds = parse_predictions(B_DIR / date / 'predictions.csv')
        if 'TemporalFusionTransformer' not in preds:
            continue

        tft_mean = preds['TemporalFusionTransformer'].get('mean', set())
        tft_hits = tft_mean & actual

        # TFT miss的号码
        tft_misses = actual - tft_hits

        if not tft_misses:
            continue

        tft_miss_days += 1

        for nm in new_models:
            if nm in preds and 'mean' in preds[nm]:
                nm_pred = preds[nm]['mean']
                rescued = nm_pred & tft_misses  # 新模型预测到了TFT miss的号码
                rescue_count[nm] += len(rescued)

    for nm in new_models:
        avg_rescue = rescue_count[nm] / tft_miss_days if tft_miss_days else 0
        print(f"  {nm}: 平均每天补救TFT miss的号码 = {avg_rescue:.2f}个 (共{rescue_count[nm]}个, {tft_miss_days}天)")

    # ================================================================
    # 7. 模型多样性指标
    # ================================================================
    print("\n" + "=" * 70)
    print("  7. 模型多样性 (Jaccard距离)")
    print("=" * 70)

    model_pairs = [
        ('PatchTST', 'TemporalFusionTransformer'),
        ('DLinear', 'TemporalFusionTransformer'),
        ('PatchTST', 'DLinear'),
        ('PatchTST', 'DeepAR'),
        ('DLinear', 'DeepAR'),
        ('Chronos2', 'TemporalFusionTransformer'),
    ]

    pair_jaccard = {p: [] for p in model_pairs}

    for date in b_dates:
        preds = parse_predictions(B_DIR / date / 'predictions.csv')
        for m1, m2 in model_pairs:
            if m1 in preds and m2 in preds and 'mean' in preds[m1] and 'mean' in preds[m2]:
                s1 = preds[m1]['mean']
                s2 = preds[m2]['mean']
                if s1 | s2:
                    jaccard = len(s1 & s2) / len(s1 | s2)
                    pair_jaccard[(m1, m2)].append(jaccard)

    print(f"\n  {'模型对':<50} {'Jaccard相似度':>12} {'互补性':>8}")
    print("  " + "-" * 72)
    for pair in model_pairs:
        vals = pair_jaccard[pair]
        if vals:
            avg_j = np.mean(vals)
            complementarity = 1 - avg_j
            print(f"  {pair[0]} vs {pair[1]:<35} {avg_j:>12.3f} {complementarity:>8.3f}")

    # ================================================================
    # 汇总
    # ================================================================
    print("\n" + "=" * 70)
    print("  汇总结论")
    print("=" * 70)

    # 保存结果
    summary = {
        'b_dates': len(b_dates),
        'common_dates': len(common_dates),
        'model_summary': model_summary,
        'cm_results': {k: {kk: float(vv) if isinstance(vv, (np.floating, float)) else vv
                           for kk, vv in v.items()} for k, v in cm_results.items()},
    }

    output_file = B_DIR / 'ANALYSIS_REPORT.json'
    with open(output_file, 'w') as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"\n结果已保存: {output_file}")


if __name__ == '__main__':
    main()
