#!/usr/bin/env python3
"""
更新V3增强报告 - 添加14天命中曲线、Pareto最优分析、今日推荐
分析日期范围扩展至2026-02-09，推荐日期为2026-02-10
"""

import sys
import os
import re
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime, timedelta
from itertools import combinations
from collections import Counter
from scipy import stats

PROJECT_ROOT = Path("/home/luolu/PycharmProjects/kl8Autogluon")
FORECASTED_DIR = PROJECT_ROOT / "Forecasted" / "kl8"
DATA_FILE = PROJECT_ROOT / "Data" / "kl8_data.csv"

TOTAL_NUMBERS = 80
WINNING_COUNT = 20
RANDOM_HIT_RATE = WINNING_COUNT / TOTAL_NUMBERS  # 25%

sys.path.insert(0, str(PROJECT_ROOT))
try:
    from kl8Forecasting.advanced_selection_strategies import (
        select_numbers, compute_expected_hits, compute_prob_exceeds_threshold,
    )
except Exception:
    select_numbers = None
    compute_expected_hits = None
    compute_prob_exceeds_threshold = None


def load_lottery_data(filepath):
    df = pd.read_csv(filepath)
    df['date'] = pd.to_datetime(df['date'])
    num_cols = [f'num_{i}' for i in range(1, 21)]
    df['winning_numbers'] = df[num_cols].apply(
        lambda row: set(int(x) for x in row), axis=1
    )
    return df[['date', 'winning_numbers']]


def load_predictions(base_path, start_date, end_date):
    all_predictions = []
    start = datetime.strptime(start_date, '%Y-%m-%d')
    end = datetime.strptime(end_date, '%Y-%m-%d')
    current = start
    while current <= end:
        date_str = current.strftime('%Y-%m-%d')
        pred_file = Path(base_path) / date_str / 'predictions.csv'
        if pred_file.exists():
            df = pd.read_csv(pred_file)
            df['prediction_date'] = date_str
            all_predictions.append(df)
        current += timedelta(days=1)
    if not all_predictions:
        raise ValueError("未找到预测文件")
    combined = pd.concat(all_predictions, ignore_index=True)
    num_cols = [f'number_{i}' for i in range(1, 21)]
    combined['predicted_numbers'] = combined[num_cols].apply(
        lambda row: set(int(x) for x in row if pd.notna(x) and 1 <= x <= 80), axis=1
    )
    return combined


def load_predictions_for_date(base_path, date_str):
    pred_file = Path(base_path) / date_str / 'predictions.csv'
    if not pred_file.exists():
        return None
    df = pd.read_csv(pred_file)
    df['prediction_date'] = date_str
    num_cols = [f'number_{i}' for i in range(1, 21)]
    df['predicted_numbers'] = df[num_cols].apply(
        lambda row: set(int(x) for x in row if pd.notna(x) and 1 <= x <= 80), axis=1
    )
    return df


def get_predicted_numbers(predictions_df, date_str, model, quantile):
    rows = predictions_df[
        (predictions_df['model'] == model) &
        (predictions_df['quantile'] == quantile) &
        (predictions_df['prediction_date'] == date_str)
    ]
    if len(rows) == 0:
        return set()
    return rows.iloc[0]['predicted_numbers']


def get_cross_model_numbers(predictions_df, date_str, combo_name):
    """解析跨模型组合名称获取号码并集"""
    numbers = set()
    pattern = r'(\w+(?:\[[\w_]+\])?)\(([\d.]+)\)'
    matches = re.findall(pattern, combo_name)
    for model, q in matches:
        nums = get_predicted_numbers(predictions_df, date_str, model, q)
        numbers |= nums
    return numbers


def get_we_combo_numbers(predictions_df, date_str, combo_name):
    """解析WE两分位组合名获取号码并集"""
    numbers = set()
    parts = combo_name.split('+')
    for q in parts:
        q = q.strip()
        nums = get_predicted_numbers(predictions_df, date_str, 'WeightedEnsemble', q)
        numbers |= nums
    return numbers


def analyze_cross_model_combination(predictions_df, lottery_df, model_quantile_pairs):
    """分析跨模型分位组合"""
    results = []
    dates = predictions_df['prediction_date'].unique()
    daily_hit_rates = []

    for date in dates:
        combined_pred = None
        for model, quantile in model_quantile_pairs:
            model_pred = predictions_df[
                (predictions_df['model'] == model) &
                (predictions_df['quantile'] == quantile) &
                (predictions_df['prediction_date'] == date)
            ]
            if len(model_pred) > 0:
                nums = model_pred.iloc[0]['predicted_numbers']
                if combined_pred is None:
                    combined_pred = nums
                else:
                    combined_pred = combined_pred | nums

        if combined_pred and len(combined_pred) > 0:
            pred_date = pd.to_datetime(date)
            lottery_row = lottery_df[lottery_df['date'] == pred_date]
            if len(lottery_row) > 0:
                actual = lottery_row.iloc[0]['winning_numbers']
                hits = len(combined_pred & actual)
                num_predicted = len(combined_pred)
                hit_rate = hits / num_predicted
                results.append({
                    'date': pred_date,
                    'hits': hits,
                    'num_predicted': num_predicted,
                    'hit_rate': hit_rate
                })
                daily_hit_rates.append(hit_rate)

    if not results:
        return {'total_days': 0, 'hits_list': [], 'avg_hits': 0, 'details': results}

    hits_list = [r['hits'] for r in results]
    num_predicted_list = [r['num_predicted'] for r in results]

    # 统计检验
    t_stat, p_value = stats.ttest_1samp(daily_hit_rates, RANDOM_HIT_RATE)
    p_one_sided = p_value / 2 if t_stat > 0 else 1 - p_value / 2

    return {
        'total_days': len(results),
        'hits_list': hits_list,
        'avg_hits': np.mean(hits_list),
        'max_hits': max(hits_list),
        'min_hits': min(hits_list),
        'total_hits': sum(hits_list),
        'avg_num_predicted': np.mean(num_predicted_list),
        'hit_rate': np.mean(daily_hit_rates) * 100,
        'vs_random_p': p_one_sided,
        'is_significant': p_one_sided < 0.05,
        'details': results
    }


def find_pareto_optimal(results, minimize_key, maximize_key):
    """Pareto前沿筛选"""
    valid = [r for r in results if r.get(minimize_key, 0) > 0 and r.get(maximize_key, 0) > 0]
    if not valid:
        return []
    pareto = []
    for r in valid:
        dominated = False
        for o in valid:
            if o is r:
                continue
            if (o.get(minimize_key) <= r.get(minimize_key) and
                o.get(maximize_key) >= r.get(maximize_key) and
                (o.get(minimize_key) < r.get(minimize_key) or
                 o.get(maximize_key) > r.get(maximize_key))):
                dominated = True
                break
        if not dominated:
            pareto.append(r)
    pareto.sort(key=lambda x: x.get(maximize_key, 0), reverse=True)
    return pareto


def compute_14day_hit_curve(details, end_date_str):
    """计算过去14天每日命中数量"""
    end_date = pd.to_datetime(end_date_str)
    start_14 = end_date - timedelta(days=13)

    sorted_details = sorted(details, key=lambda x: x['date'])
    curve = []
    for d in sorted_details:
        if start_14 <= d['date'] <= end_date:
            curve.append({
                'date': d['date'].strftime('%m-%d'),
                'hits': d['hits'],
                'hit_rate': d['hit_rate'],
                'pool_size': d.get('num_predicted', 20)
            })
    return curve


def format_sparkline(hits_list):
    """用ASCII字符生成迷你趋势线"""
    if not hits_list:
        return ""
    bars = "▁▂▃▄▅▆▇█"
    min_v = min(hits_list)
    max_v = max(hits_list)
    rng = max_v - min_v
    if rng == 0:
        return bars[4] * len(hits_list)
    return "".join(bars[min(int((v - min_v) / rng * 7), 7)] for v in hits_list)


def main():
    print("=" * 60)
    print("V3增强报告更新工具 - 分析至2026-02-09")
    print("=" * 60)

    # 加载数据
    print("加载数据...")
    lottery_df = load_lottery_data(str(DATA_FILE))
    lottery_end_date = lottery_df['date'].max().strftime('%Y-%m-%d')
    print(f"开奖数据最新日期: {lottery_end_date}")

    start_date = '2026-01-02'
    end_date = min('2026-02-10', lottery_end_date)  # 分析到开奖数据可用日期
    print(f"分析日期范围: {start_date} 至 {end_date}")

    predictions_df = load_predictions(str(FORECASTED_DIR), start_date, '2026-02-10')

    # 获取所有模型和分位
    models = list(predictions_df['model'].unique())
    quantiles = [q for q in predictions_df['quantile'].unique() if q != 'mean']
    quantiles = [q for q in quantiles if isinstance(q, (int, float)) or (isinstance(q, str) and q.replace('.', '').isdigit())]
    quantiles = sorted([str(q) for q in quantiles], key=lambda x: float(x))

    print(f"模型数: {len(models)}, 分位数: {len(quantiles)}")

    # 过滤只保留有开奖数据的预测
    pred_with_lottery = predictions_df[
        predictions_df['prediction_date'].apply(
            lambda d: pd.to_datetime(d) <= pd.to_datetime(end_date)
        )
    ]

    # ==========================================
    # 1. 全模型两分位Pareto最优分析 + 14天曲线
    # ==========================================
    print("\n计算全模型两分位Pareto最优...")

    primary_models = ['WeightedEnsemble', 'TemporalFusionTransformer', 'RecursiveTabular',
                      'Chronos2', 'SeasonalNaive', 'DeepAR', 'DirectTabular',
                      'ChronosWithRegressor[bolt_small]', 'Chronos2SmallFineTuned',
                      'AutoETS', 'DynamicOptimizedTheta']
    primary_models = [m for m in primary_models if m in models]
    key_quantiles = [q for q in ['0.3', '0.5', '0.6', '0.7', '0.9'] if q in quantiles]

    all_cross_results = []
    total_combos = len(list(combinations(primary_models, 2))) * len(key_quantiles) ** 2
    done = 0

    for m1, m2 in combinations(primary_models, 2):
        for q1 in key_quantiles:
            for q2 in key_quantiles:
                combo = [(m1, q1), (m2, q2)]
                result = analyze_cross_model_combination(pred_with_lottery, lottery_df, combo)
                if result['total_days'] > 0:
                    result['combination'] = f"{m1}({q1})+{m2}({q2})"
                    all_cross_results.append(result)
                done += 1
                if done % 200 == 0:
                    print(f"  进度: {done}/{total_combos}")

    print(f"  总组合数: {len(all_cross_results)}")

    # Pareto最优
    total_days_available = pred_with_lottery['prediction_date'].nunique()
    min_coverage = max(total_days_available * 0.8, 20)
    qualified = [r for r in all_cross_results if r.get('total_days', 0) >= min_coverage]
    pareto_results = find_pareto_optimal(qualified, 'avg_num_predicted', 'hit_rate')

    print(f"  Pareto最优组合数: {len(pareto_results)}")

    # 为Pareto最优组合计算14天曲线
    pareto_with_curves = []
    for r in pareto_results[:10]:
        curve = compute_14day_hit_curve(r['details'], end_date)
        r['curve_14d'] = curve
        r['curve_hits'] = [c['hits'] for c in curve]
        r['curve_dates'] = [c['date'] for c in curve]
        # 计算14天内命中>=10的天数
        r['days_ge_10'] = sum(1 for c in curve if c['hits'] >= 10)
        r['days_ge_9'] = sum(1 for c in curve if c['hits'] >= 9)
        r['density_ge_10'] = r['days_ge_10'] / len(curve) * 100 if curve else 0
        r['density_ge_9'] = r['days_ge_9'] / len(curve) * 100 if curve else 0
        r['avg_14d_hits'] = np.mean(r['curve_hits']) if r['curve_hits'] else 0
        r['avg_14d_rate'] = np.mean([c['hit_rate'] * 100 for c in curve]) if curve else 0
        pareto_with_curves.append(r)

    # ==========================================
    # 2. 优化池14天命中曲线 (使用hierarchical策略)
    # ==========================================
    print("\n计算优化池14天命中曲线...")

    # 使用所有模型的最佳分位
    all_model_best_q = {}
    for model in models:
        best_q = None
        best_rate = 0
        for q in quantiles:
            rows = pred_with_lottery[
                (pred_with_lottery['model'] == model) &
                (pred_with_lottery['quantile'] == q)
            ]
            if len(rows) == 0:
                continue
            rates = []
            for _, row in rows.iterrows():
                pred_date = pd.to_datetime(row['prediction_date'])
                lottery_row = lottery_df[lottery_df['date'] == pred_date]
                if len(lottery_row) > 0:
                    actual = lottery_row.iloc[0]['winning_numbers']
                    hits = len(row['predicted_numbers'] & actual)
                    rates.append(hits / len(row['predicted_numbers']) if len(row['predicted_numbers']) > 0 else 0)
            if rates:
                avg_rate = np.mean(rates)
                if avg_rate > best_rate:
                    best_rate = avg_rate
                    best_q = q
        if best_q:
            all_model_best_q[model] = best_q

    print(f"  各模型最佳分位: {all_model_best_q}")

    # 优化池回测（使用select_numbers策略）
    optimized_pool_daily = []
    if select_numbers is not None:
        top_quantiles = ['0.6', '0.8', '0.2']  # 从之前的分析得到
        top_quantiles = [q for q in top_quantiles if q in quantiles]

        model_quantile_map = {}
        for model, q in sorted(all_model_best_q.items(), key=lambda x: x[1], reverse=False)[:5]:
            model_quantile_map[model] = q

        for date in sorted(pred_with_lottery['prediction_date'].unique()):
            pred_date = pd.to_datetime(date)
            lottery_row = lottery_df[lottery_df['date'] == pred_date]
            if lottery_row.empty:
                continue

            q_preds = {}
            for q in top_quantiles:
                nums = get_predicted_numbers(pred_with_lottery, date, 'WeightedEnsemble', q)
                if nums:
                    q_preds[str(q)] = nums

            m_preds = {}
            for model, q in model_quantile_map.items():
                nums = get_predicted_numbers(pred_with_lottery, date, model, q)
                if nums:
                    m_preds[model] = nums

            if not q_preds or not m_preds:
                continue

            history = lottery_df[lottery_df['date'] < pred_date].sort_values('date').tail(14)
            history_draws = list(history['winning_numbers'])

            for strategy in ['hierarchical']:
                for pool_size in [12, 16, 20]:
                    try:
                        result = select_numbers(
                            q_preds, m_preds,
                            historical_draws=history_draws,
                            strategy=strategy,
                            total_size=pool_size
                        )
                        pool = result.full_selection
                        if not pool:
                            continue
                        actual = lottery_row.iloc[0]['winning_numbers']
                        hits = len(pool & actual)
                        optimized_pool_daily.append({
                            'date': pred_date,
                            'hits': hits,
                            'hit_rate': hits / len(pool),
                            'pool_size': len(pool),
                            'strategy': strategy,
                            'target_size': pool_size
                        })
                    except Exception as e:
                        pass

    # ==========================================
    # 3. 综合最优今日推荐
    # ==========================================
    print("\n计算今日推荐 (2026-02-10)...")

    next_date = '2026-02-10'
    next_df = load_predictions_for_date(str(FORECASTED_DIR), next_date)

    # 收集所有满足条件的组合: 池小、命中>9、命中率高、密度高
    best_combos_for_today = []

    # 从Pareto最优中筛选
    for r in pareto_with_curves:
        if r['avg_hits'] >= 8 and r['hit_rate'] > 26:
            # 获取今天的预测号码
            if next_df is not None:
                nums = get_cross_model_numbers(next_df, next_date, r['combination'])
                if nums:
                    r['today_numbers'] = sorted(nums)
                    r['today_pool_size'] = len(nums)
                    best_combos_for_today.append(r)

    # 从全量跨模型结果中筛选：小池 + 高命中率 + 命中>=9
    high_density_combos = []
    for r in all_cross_results:
        if (r.get('avg_num_predicted', 40) <= 35 and
            r.get('hit_rate', 0) > 26 and
            r.get('avg_hits', 0) >= 9 and
            r.get('total_days', 0) >= min_coverage):

            curve = compute_14day_hit_curve(r['details'], end_date)
            r['curve_14d'] = curve
            r['curve_hits'] = [c['hits'] for c in curve]
            r['days_ge_10'] = sum(1 for c in curve if c['hits'] >= 10)
            r['days_ge_9'] = sum(1 for c in curve if c['hits'] >= 9)
            r['density_ge_10'] = r['days_ge_10'] / len(curve) * 100 if curve else 0
            r['density_ge_9'] = r['days_ge_9'] / len(curve) * 100 if curve else 0
            r['avg_14d_hits'] = np.mean(r['curve_hits']) if r['curve_hits'] else 0

            if next_df is not None:
                nums = get_cross_model_numbers(next_df, next_date, r['combination'])
                if nums:
                    r['today_numbers'] = sorted(nums)
                    r['today_pool_size'] = len(nums)
                    high_density_combos.append(r)

    # 按综合评分排序: 命中率 * 0.3 + 密度(>=10) * 0.3 + 平均14天命中 * 0.2 - 池大小 * 0.2
    for r in high_density_combos:
        pool = r.get('avg_num_predicted', 35)
        r['composite'] = (
            r['hit_rate'] * 0.35 +
            r['density_ge_10'] * 0.25 +
            r['avg_14d_hits'] * 2.0 -
            pool * 0.3 +
            r['density_ge_9'] * 0.10
        )

    high_density_combos.sort(key=lambda x: x['composite'], reverse=True)

    # ==========================================
    # 4. 生成报告内容
    # ==========================================
    print("\n生成更新报告...")

    total_days = len(pred_with_lottery['prediction_date'].unique())

    lines = []
    lines.append(f"# 预测结果命中分析报告 v3.1")
    lines.append("")
    lines.append(f"**分析日期范围**: {start_date} 至 {end_date} (共{total_days}天)")
    lines.append(f"**报告生成日期**: {datetime.now().strftime('%Y-%m-%d')}")
    lines.append(f"**分析模型**: {', '.join(models)}")
    lines.append(f"**分位范围**: {', '.join(quantiles)}")
    lines.append(f"**数据说明**: 预测数据截至 2026-02-10，开奖数据截至 {end_date}，统计仅覆盖至 {end_date}")
    lines.append("")
    lines.append("---")
    lines.append("")

    # ========== Section 0: 模型状态 ==========
    lines.append("## 0. 模型运行状态与数据质量")
    lines.append("")
    lines.append("### 模型失败警告")
    lines.append("- **DynamicOptimizedTheta/W0**: 100%失败，已使用SeasonalNaive替代")
    lines.append("- **AutoETS/W0**: 100%失败，已使用SeasonalNaive替代")
    lines.append("")
    lines.append("### 影响评估")
    lines.append("- 预测多样性降低，部分时间序列过度依赖SeasonalNaive")
    lines.append("- 建议：检查数据完整性和模型参数配置")
    lines.append("")
    lines.append("---")
    lines.append("")

    # ========== Section 1: WE各分位 ==========
    lines.append("## 1. WeightedEnsemble 各分位命中分析")
    lines.append("")
    lines.append("| 分位 | 平均命中 | 最大 | 最小 | 标准差 | 命中率 | 95% CI | vs随机p值 | 显著性 |")
    lines.append("|------|---------|------|------|--------|--------|--------|-----------|--------|")

    we_results = {}
    for q in quantiles:
        rows = pred_with_lottery[
            (pred_with_lottery['model'] == 'WeightedEnsemble') &
            (pred_with_lottery['quantile'] == q)
        ]
        hits_list = []
        hit_rates = []
        for _, row in rows.iterrows():
            pred_date = pd.to_datetime(row['prediction_date'])
            lottery_row = lottery_df[lottery_df['date'] == pred_date]
            if len(lottery_row) > 0:
                actual = lottery_row.iloc[0]['winning_numbers']
                hits = len(row['predicted_numbers'] & actual)
                n_pred = len(row['predicted_numbers'])
                hits_list.append(hits)
                hit_rates.append(hits / n_pred if n_pred > 0 else 0)

        if hits_list:
            avg_hits = np.mean(hits_list)
            avg_rate = np.mean(hit_rates) * 100
            # Bootstrap CI
            boot_means = [np.mean(np.random.choice(hit_rates, len(hit_rates), replace=True)) for _ in range(1000)]
            ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])
            # t-test
            t_stat, p_val = stats.ttest_1samp(hit_rates, RANDOM_HIT_RATE)
            p_one = p_val / 2 if t_stat > 0 else 1 - p_val / 2
            sig = "是" if p_one < 0.05 else "否"

            we_results[q] = {
                'avg_hits': avg_hits, 'max_hits': max(hits_list), 'min_hits': min(hits_list),
                'std': np.std(hits_list), 'hit_rate': avg_rate, 'ci': (ci_low*100, ci_high*100),
                'p_value': p_one, 'significant': sig, 'hit_rates': hit_rates, 'hits_list': hits_list
            }

            lines.append(
                f"| {q} | {avg_hits:.2f} | {max(hits_list)} | {min(hits_list)} | "
                f"{np.std(hits_list):.2f} | {avg_rate:.2f}% | [{ci_low*100:.1f}%, {ci_high*100:.1f}%] | "
                f"{p_one:.4f} | {sig} |"
            )

    lines.append("")
    lines.append("---")
    lines.append("")

    # ========== Section: Pareto最优 + 14天曲线 ==========
    lines.append("## 7. 全模型两分位Pareto最优分析")
    lines.append("")
    lines.append("### 7.1 Pareto前沿（小池+高命中率）")
    lines.append("")
    lines.append(f"筛选条件: 覆盖天数 >= {min_coverage:.0f}, 数据范围 {start_date} 至 {end_date}")
    lines.append("")
    lines.append("| # | 组合 | 池大小 | 命中率 | 平均命中 | 总命中 | 覆盖天数 | 14天均命中 | 14天≥10天数 | 密度(≥10) | 显著 |")
    lines.append("|---|------|--------|--------|---------|--------|---------|----------|-----------|----------|------|")

    for i, r in enumerate(pareto_with_curves[:10], 1):
        sig = "是" if r.get('is_significant') else "否"
        lines.append(
            f"| {i} | {r['combination']} | {r['avg_num_predicted']:.1f} | "
            f"{r['hit_rate']:.2f}% | {r['avg_hits']:.2f} | {r['total_hits']} | "
            f"{r['total_days']} | {r['avg_14d_hits']:.2f} | {r['days_ge_10']}/14 | "
            f"{r['density_ge_10']:.1f}% | {sig} |"
        )

    lines.append("")

    # 14天命中曲线
    lines.append("### 7.2 Pareto最优 过去14天命中数量曲线")
    lines.append("")

    # 表头 - 日期
    if pareto_with_curves and pareto_with_curves[0].get('curve_dates'):
        dates_header = pareto_with_curves[0]['curve_dates']
        header = "| 组合 | " + " | ".join(dates_header) + " | 趋势 | 均值 |"
        sep = "|------|" + "|".join(["-----"] * len(dates_header)) + "|------|------|"
        lines.append(header)
        lines.append(sep)

        for r in pareto_with_curves[:10]:
            hits = r.get('curve_hits', [])
            if hits:
                sparkline = format_sparkline(hits)
                avg = np.mean(hits)
                cells = " | ".join(f"**{h}**" if h >= 10 else str(h) for h in hits)
                lines.append(f"| {r['combination'][:40]} | {cells} | {sparkline} | {avg:.1f} |")

    lines.append("")
    lines.append("> **加粗**数字表示命中≥10")
    lines.append("")
    lines.append("---")
    lines.append("")

    # ========== Section: 优化池14天曲线 ==========
    lines.append("## 8. 高级选号池优化与14天命中曲线")
    lines.append("")

    if optimized_pool_daily:
        # 按策略和池大小分组
        for target_size in [12, 16, 20]:
            records = [r for r in optimized_pool_daily if r['target_size'] == target_size]
            if not records:
                continue

            avg_hits = np.mean([r['hits'] for r in records])
            avg_rate = np.mean([r['hit_rate'] for r in records]) * 100

            # 14天曲线
            end_dt = pd.to_datetime(end_date)
            start_14 = end_dt - timedelta(days=13)
            recent = [r for r in records if start_14 <= r['date'] <= end_dt]
            recent.sort(key=lambda x: x['date'])

            lines.append(f"### 8.1 Hierarchical策略 {target_size}码池")
            lines.append(f"- 全期平均命中: {avg_hits:.2f}")
            lines.append(f"- 全期命中率: {avg_rate:.2f}%")
            lines.append(f"- 覆盖天数: {len(records)}")
            lines.append("")

            if recent:
                lines.append(f"**过去14天命中曲线**:")
                lines.append("")
                lines.append("| 日期 | 命中数 | 池大小 | 命中率 | ≥10? |")
                lines.append("|------|--------|--------|--------|------|")

                for r in recent:
                    ge10 = "✓" if r['hits'] >= 10 else ""
                    lines.append(
                        f"| {r['date'].strftime('%m-%d')} | "
                        f"{'**'+str(r['hits'])+'**' if r['hits'] >= 10 else str(r['hits'])} | "
                        f"{r['pool_size']} | {r['hit_rate']*100:.1f}% | {ge10} |"
                    )

                hits_14 = [r['hits'] for r in recent]
                days_ge10 = sum(1 for h in hits_14 if h >= 10)
                lines.append(f"\n- 14天平均命中: {np.mean(hits_14):.2f}")
                lines.append(f"- 14天≥10天数: {days_ge10}/{len(recent)}")
                lines.append(f"- 14天命中趋势: {format_sparkline(hits_14)}")
                lines.append("")
    else:
        lines.append("> 优化池分析需要 advanced_selection_strategies 模块")
        lines.append("")

    lines.append("---")
    lines.append("")

    # ========== Section: 综合最优今日推荐 ==========
    lines.append("## 9. 2026-02-10 综合最优推荐")
    lines.append("")
    lines.append("### 9.1 筛选标准")
    lines.append("- 池大小 ≤ 35")
    lines.append("- 历史平均命中 ≥ 9")
    lines.append("- 命中率 > 26%")
    lines.append("- 14天内命中≥10天数最多")
    lines.append("- 预测密度(≥9命中天数/14天)最高")
    lines.append("")

    lines.append("### 9.2 最优组合排名（按综合评分）")
    lines.append("")
    lines.append("| # | 组合 | 池 | 命中率 | 均命中 | 14天均命中 | ≥10天 | ≥9天 | 密度(≥10) | 密度(≥9) | 今日池 | 评分 |")
    lines.append("|---|------|-----|--------|--------|----------|-------|------|----------|---------|--------|------|")

    for i, r in enumerate(high_density_combos[:20], 1):
        lines.append(
            f"| {i} | {r['combination'][:45]} | {r['avg_num_predicted']:.0f} | "
            f"{r['hit_rate']:.2f}% | {r['avg_hits']:.1f} | {r.get('avg_14d_hits', 0):.1f} | "
            f"{r.get('days_ge_10', 0)} | {r.get('days_ge_9', 0)} | "
            f"{r.get('density_ge_10', 0):.0f}% | {r.get('density_ge_9', 0):.0f}% | "
            f"{r.get('today_pool_size', '-')} | {r.get('composite', 0):.1f} |"
        )

    lines.append("")

    # 14天命中曲线 - Top5
    lines.append("### 9.3 Top 5 组合14天命中曲线")
    lines.append("")

    for i, r in enumerate(high_density_combos[:5], 1):
        curve = r.get('curve_14d', [])
        if curve:
            lines.append(f"**#{i} {r['combination']}** (池={r['avg_num_predicted']:.0f}, 率={r['hit_rate']:.2f}%)")
            lines.append("")
            lines.append("| " + " | ".join(c['date'] for c in curve) + " |")
            lines.append("|" + "|".join(["-----"] * len(curve)) + "|")
            hits_row = " | ".join(
                f"**{c['hits']}**" if c['hits'] >= 10 else
                (f"*{c['hits']}*" if c['hits'] >= 9 else str(c['hits']))
                for c in curve
            )
            lines.append(f"| {hits_row} |")
            lines.append(f"\n趋势: {format_sparkline([c['hits'] for c in curve])}")
            lines.append("")

    # 综合推荐号码
    lines.append("### 9.4 综合推荐号码池 (2026-02-10)")
    lines.append("")

    if high_density_combos and next_df is not None:
        # 用综合评分加权投票
        vote_counter = Counter()
        for r in high_density_combos[:15]:
            nums = r.get('today_numbers', [])
            weight = r.get('composite', 1) / max(high_density_combos[0].get('composite', 1), 1)
            for n in nums:
                vote_counter[n] += weight

        sorted_nums = sorted(vote_counter.items(), key=lambda x: x[1], reverse=True)

        # 核心8码（区间平衡）
        core_8 = []
        zone_count = {1: 0, 2: 0, 3: 0, 4: 0}
        for num, score in sorted_nums:
            if len(core_8) >= 8:
                break
            zone = min((num - 1) // 20 + 1, 4)
            if zone_count[zone] < 3:
                core_8.append(num)
                zone_count[zone] += 1
        for num, score in sorted_nums:
            if len(core_8) >= 8:
                break
            if num not in core_8:
                core_8.append(num)

        top_15 = [n for n, _ in sorted_nums[:15]]
        top_20 = [n for n, _ in sorted_nums[:20]]
        top_25 = [n for n, _ in sorted_nums[:25]]

        lines.append(f"- **核心8码（高置信度）**: `{sorted(core_8)}`")
        lines.append(f"- **精选15码**: `{sorted(top_15)}`")
        lines.append(f"- **推荐20码**: `{sorted(top_20)}`")
        lines.append(f"- **扩展25码**: `{sorted(top_25)}`")
        lines.append("")

        # 投票热力统计
        lines.append("### 9.5 号码投票热力统计 (加权票数 Top 30)")
        lines.append("")
        lines.append("| 排名 | 号码 | 加权票数 | 区间 |")
        lines.append("|------|------|---------|------|")

        zone_names = {1: "1-20", 2: "21-40", 3: "41-60", 4: "61-80"}
        for i, (num, score) in enumerate(sorted_nums[:30], 1):
            zone = min((num - 1) // 20 + 1, 4)
            lines.append(f"| {i} | **{num}** | {score:.3f} | {zone_names[zone]} |")

        lines.append("")

        # 区间分布
        lines.append("### 9.6 推荐号码区间分布")
        lines.append("")
        lines.append("| 层级 | 1-20 | 21-40 | 41-60 | 61-80 | 合计 |")
        lines.append("|------|------|-------|-------|-------|------|")

        for label, pool in [("核心8码", core_8), ("精选15码", top_15), ("推荐20码", top_20)]:
            zones = {1: 0, 2: 0, 3: 0, 4: 0}
            for n in pool:
                z = min((n - 1) // 20 + 1, 4)
                zones[z] += 1
            lines.append(f"| {label} | {zones[1]} | {zones[2]} | {zones[3]} | {zones[4]} | {len(pool)} |")

        lines.append("")

        # 各精选组合的具体号码
        lines.append("### 9.7 各Top组合的今日具体号码")
        lines.append("")
        lines.append("| # | 组合 | 池大小 | 号码 |")
        lines.append("|---|------|--------|------|")

        for i, r in enumerate(high_density_combos[:10], 1):
            nums = r.get('today_numbers', [])
            lines.append(f"| {i} | {r['combination'][:45]} | {len(nums)} | {nums} |")

        lines.append("")

    # 回测验证推荐池
    lines.append("### 9.8 推荐池历史回测验证")
    lines.append("")

    if high_density_combos:
        # 对top_20做简单的历史模拟
        lines.append("> 使用综合投票Top-20号码在过去14天的回测表现：")
        lines.append("")

        # 计算top20组合在过去14天的表现
        end_dt = pd.to_datetime(end_date)
        backtest_results = []

        for days_back in range(14):
            test_date = end_dt - timedelta(days=days_back)
            test_date_str = test_date.strftime('%Y-%m-%d')

            lottery_row = lottery_df[lottery_df['date'] == test_date]
            if lottery_row.empty:
                continue
            actual = lottery_row.iloc[0]['winning_numbers']

            # 模拟该天的投票推荐
            test_pred_df = load_predictions_for_date(str(FORECASTED_DIR), test_date_str)
            if test_pred_df is None:
                continue

            day_vote = Counter()
            for r in high_density_combos[:15]:
                nums = get_cross_model_numbers(test_pred_df, test_date_str, r['combination'])
                if nums:
                    weight = r.get('composite', 1) / max(high_density_combos[0].get('composite', 1), 1)
                    for n in nums:
                        day_vote[n] += weight

            if not day_vote:
                continue

            day_sorted = sorted(day_vote.items(), key=lambda x: x[1], reverse=True)
            for pool_size in [15, 20, 25]:
                pool_nums = set(n for n, _ in day_sorted[:pool_size])
                hits = len(pool_nums & actual)
                backtest_results.append({
                    'date': test_date,
                    'pool_size': pool_size,
                    'hits': hits,
                    'hit_rate': hits / pool_size * 100
                })

        if backtest_results:
            lines.append("| 池大小 | 14天均命中 | 命中率 | 最高 | 最低 | ≥10天数 | ≥9天数 |")
            lines.append("|--------|----------|--------|------|------|---------|--------|")

            for ps in [15, 20, 25]:
                ps_results = [r for r in backtest_results if r['pool_size'] == ps]
                if ps_results:
                    hits = [r['hits'] for r in ps_results]
                    rates = [r['hit_rate'] for r in ps_results]
                    ge10 = sum(1 for h in hits if h >= 10)
                    ge9 = sum(1 for h in hits if h >= 9)
                    lines.append(
                        f"| {ps}码 | {np.mean(hits):.2f} | {np.mean(rates):.1f}% | "
                        f"{max(hits)} | {min(hits)} | {ge10}/{len(ps_results)} | {ge9}/{len(ps_results)} |"
                    )

            lines.append("")

            # 详细14天回测
            lines.append("**14天逐日命中详情 (20码池)**:")
            lines.append("")
            lines.append("| 日期 | 命中数 | 命中率 | ≥10? | ≥9? |")
            lines.append("|------|--------|--------|------|------|")

            ps20 = sorted([r for r in backtest_results if r['pool_size'] == 20],
                         key=lambda x: x['date'])
            for r in ps20:
                ge10 = "✓" if r['hits'] >= 10 else ""
                ge9 = "✓" if r['hits'] >= 9 else ""
                h_str = f"**{r['hits']}**" if r['hits'] >= 10 else (f"*{r['hits']}*" if r['hits'] >= 9 else str(r['hits']))
                lines.append(f"| {r['date'].strftime('%m-%d')} | {h_str} | {r['hit_rate']:.1f}% | {ge10} | {ge9} |")

            if ps20:
                hits_20 = [r['hits'] for r in ps20]
                lines.append(f"\n命中趋势: {format_sparkline(hits_20)}")

    lines.append("")
    lines.append("---")
    lines.append("")

    # 风险提示
    lines.append("### 9.9 风险提示")
    lines.append("")
    lines.append("> **免责声明**: 以上推荐基于历史回测统计，彩票开奖具有随机性，任何策略均不能保证中奖。请理性投注。")
    lines.append("")
    lines.append(f"*报告生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*")

    # 写入报告
    report_content = "\n".join(lines)

    # 更新V3增强报告
    v3_path = FORECASTED_DIR / "PREDICTION_ANALYSIS_REPORT_V3_ENHANCED.md"

    # 读取现有V3报告以保留sections 12和13
    existing_sections_12_13 = ""
    if v3_path.exists():
        with open(v3_path, 'r', encoding='utf-8') as f:
            existing_content = f.read()

        # 提取Section 12和13
        match = re.search(r'(## 12\. 高维分位向量空间分析.*)', existing_content, re.DOTALL)
        if match:
            existing_sections_12_13 = match.group(1)

    # 组合完整报告
    # 先读取V2报告（如果刚刚重新生成了的话）
    v2_path = FORECASTED_DIR / "PREDICTION_ANALYSIS_REPORT_V2.md"
    if v2_path.exists():
        with open(v2_path, 'r', encoding='utf-8') as f:
            v2_content = f.read()

        # 从V2中提取sections 1-6B (基础分析部分)
        # 找到Section 7之前的内容
        match = re.search(r'^(# 预测结果命中分析报告.*?)(?=## 7\. |## 7 |$)', v2_content, re.DOTALL | re.MULTILINE)
        if match:
            base_content = match.group(1)
        else:
            base_content = v2_content

        # 更新标题和日期
        base_content = re.sub(
            r'# 预测结果命中分析报告 v\d+\.\d+',
            '# 预测结果命中分析报告 v3.1',
            base_content
        )
        base_content = re.sub(
            r'\*\*分析日期范围\*\*:.*?天\)',
            f'**分析日期范围**: {start_date} 至 {end_date} (共{total_days}天)',
            base_content
        )
        base_content = re.sub(
            r'\*\*报告生成日期\*\*:.*',
            f'**报告生成日期**: {datetime.now().strftime("%Y-%m-%d")}',
            base_content
        )
        base_content = re.sub(
            r'\*\*数据说明\*\*:.*',
            f'**数据说明**: 预测数据截至 2026-02-10，开奖数据截至 {end_date}，统计仅覆盖至 {end_date}',
            base_content
        )

        # 新Sections 7-9
        new_sections = "\n".join(lines[lines.index("## 7. 全模型两分位Pareto最优分析"):])

        # 组合完整报告
        full_report = base_content.rstrip() + "\n\n" + new_sections
    else:
        # 如果没有V2，直接使用新生成的内容
        full_report = report_content

    # 追加sections 12-13
    if existing_sections_12_13:
        full_report = full_report.rstrip() + "\n\n---\n\n" + existing_sections_12_13

    with open(v3_path, 'w', encoding='utf-8') as f:
        f.write(full_report)

    print(f"\n报告已保存至: {v3_path}")
    print(f"报告大小: {len(full_report)} 字符")

    # 打印推荐摘要
    print("\n" + "=" * 60)
    print("2026-02-10 推荐摘要")
    print("=" * 60)

    if high_density_combos:
        print(f"\n最优组合: {high_density_combos[0]['combination']}")
        print(f"  命中率: {high_density_combos[0]['hit_rate']:.2f}%")
        print(f"  平均命中: {high_density_combos[0]['avg_hits']:.1f}")
        print(f"  14天均命中: {high_density_combos[0].get('avg_14d_hits', 0):.1f}")
        print(f"  14天≥10天数: {high_density_combos[0].get('days_ge_10', 0)}")
        print(f"  今日号码: {high_density_combos[0].get('today_numbers', [])}")

    if 'core_8' in dir():
        print(f"\n综合投票核心8码: {sorted(core_8)}")
        print(f"综合投票推荐20码: {sorted(top_20)}")

    print("\n完成!")


if __name__ == '__main__':
    main()
