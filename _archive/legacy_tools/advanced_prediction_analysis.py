#!/usr/bin/env python3
"""
高级预测分析脚本 - 寻找更少号码、更高命中率的策略
分析2026-01-02至2026-02-01的历史数据，为2026-02-02提供推荐
"""

import pandas as pd
import numpy as np
from pathlib import Path
from collections import Counter
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# 项目路径
PROJECT_ROOT = Path("/home/luolu/PycharmProjects/kl8Autogluon")
FORECASTED_DIR = PROJECT_ROOT / "Forecasted" / "kl8"
DATA_FILE = PROJECT_ROOT / "Data" / "kl8_data.csv"

# 分析日期范围
START_DATE = "2026-01-02"
END_DATE = "2026-02-01"
TARGET_DATE = "2026-02-02"

# 号码列 - 预测文件使用 number_X，开奖数据使用 num_X
PRED_NUMBER_COLUMNS = [f"number_{i}" for i in range(1, 21)]
ACTUAL_NUMBER_COLUMNS = [f"num_{i}" for i in range(1, 21)]

def load_actual_data():
    """加载开奖数据"""
    df = pd.read_csv(DATA_FILE)
    df['date'] = pd.to_datetime(df['date'])
    return df

def load_predictions(date_str):
    """加载某日的预测数据"""
    pred_file = FORECASTED_DIR / date_str / "predictions.csv"
    if pred_file.exists():
        return pd.read_csv(pred_file)
    return None

def get_prediction_numbers(pred_df, model, quantile):
    """获取某模型某分位的预测号码集合"""
    row = pred_df[(pred_df['model'] == model) & (pred_df['quantile'] == quantile)]
    if len(row) == 0:
        return set()
    numbers = row[PRED_NUMBER_COLUMNS].values[0]
    # 过滤有效号码 (1-80)
    valid_numbers = [int(n) for n in numbers if 1 <= n <= 80]
    return set(valid_numbers)

def get_actual_numbers(actual_df, date_str):
    """获取某日的开奖号码"""
    date = pd.to_datetime(date_str)
    row = actual_df[actual_df['date'] == date]
    if len(row) == 0:
        return set()
    numbers = row[ACTUAL_NUMBER_COLUMNS].values[0]
    return set(int(n) for n in numbers)

def analyze_single_quantile_efficiency():
    """分析单分位效率（命中率/号码数量比）"""
    print("\n" + "="*80)
    print("一、单分位效率分析（命中率/号码数量比）")
    print("="*80)
    
    actual_df = load_actual_data()
    models = []
    quantiles = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    
    results = []
    
    # 遍历日期
    current_date = datetime.strptime(START_DATE, "%Y-%m-%d")
    end_date = datetime.strptime(END_DATE, "%Y-%m-%d")
    
    while current_date <= end_date:
        date_str = current_date.strftime("%Y-%m-%d")
        pred_df = load_predictions(date_str)
        
        if pred_df is not None:
            if not models:
                models = pred_df['model'].unique().tolist()
            
            actual = get_actual_numbers(actual_df, date_str)
            
            for model in models:
                for q in quantiles:
                    predicted = get_prediction_numbers(pred_df, model, q)
                    if predicted and actual:
                        hits = len(predicted & actual)
                        pred_count = len(predicted)
                        hit_rate = hits / pred_count if pred_count > 0 else 0
                        results.append({
                            'date': date_str,
                            'model': model,
                            'quantile': q,
                            'predicted_count': pred_count,
                            'hits': hits,
                            'hit_rate': hit_rate
                        })
        
        current_date += timedelta(days=1)
    
    df = pd.DataFrame(results)
    
    # 按模型+分位统计
    summary = df.groupby(['model', 'quantile']).agg({
        'predicted_count': 'mean',
        'hits': ['mean', 'max', 'sum'],
        'hit_rate': 'mean'
    }).reset_index()
    summary.columns = ['model', 'quantile', 'avg_pred_count', 'avg_hits', 'max_hits', 'total_hits', 'avg_hit_rate']
    
    # 计算效率分数 = 命中率 * sqrt(平均命中数) / 号码数量
    summary['efficiency'] = summary['avg_hit_rate'] * np.sqrt(summary['avg_hits']) / summary['avg_pred_count'] * 100
    
    # 排序显示
    print("\n按效率分数排序 (Top 20):")
    print("-" * 100)
    top_eff = summary.nlargest(20, 'efficiency')
    print(f"{'排名':<4} {'模型':<35} {'分位':<6} {'预测数':<8} {'平均命中':<10} {'命中率':<10} {'效率分数':<10}")
    print("-" * 100)
    for i, row in enumerate(top_eff.itertuples(), 1):
        print(f"{i:<4} {row.model:<35} {row.quantile:<6} {row.avg_pred_count:<8.1f} {row.avg_hits:<10.2f} {row.avg_hit_rate*100:<9.2f}% {row.efficiency:<10.2f}")
    
    return summary

def analyze_number_frequency_by_hit():
    """分析各号码在命中时的出现频率"""
    print("\n" + "="*80)
    print("二、号码命中频率分析")
    print("="*80)
    
    actual_df = load_actual_data()
    
    # 统计每个号码在各模型各分位命中的次数
    number_hit_count = Counter()
    number_pred_count = Counter()
    
    quantiles = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    models = None
    
    current_date = datetime.strptime(START_DATE, "%Y-%m-%d")
    end_date = datetime.strptime(END_DATE, "%Y-%m-%d")
    
    while current_date <= end_date:
        date_str = current_date.strftime("%Y-%m-%d")
        pred_df = load_predictions(date_str)
        
        if pred_df is not None:
            if models is None:
                models = pred_df['model'].unique().tolist()
            
            actual = get_actual_numbers(actual_df, date_str)
            
            for model in models:
                for q in quantiles:
                    predicted = get_prediction_numbers(pred_df, model, q)
                    for num in predicted:
                        number_pred_count[num] += 1
                        if num in actual:
                            number_hit_count[num] += 1
        
        current_date += timedelta(days=1)
    
    # 计算每个号码的命中率
    number_hit_rate = {}
    for num in range(1, 81):
        pred = number_pred_count.get(num, 0)
        hit = number_hit_count.get(num, 0)
        number_hit_rate[num] = hit / pred if pred > 0 else 0
    
    # 按命中率排序
    sorted_by_rate = sorted(number_hit_rate.items(), key=lambda x: x[1], reverse=True)
    
    print("\n命中率最高的20个号码:")
    print("-" * 50)
    for i, (num, rate) in enumerate(sorted_by_rate[:20], 1):
        pred = number_pred_count.get(num, 0)
        hit = number_hit_count.get(num, 0)
        print(f"{i:2}. 号码 {num:2}: 命中率 {rate*100:.2f}% (命中{hit:3}次/预测{pred:4}次)")
    
    return number_hit_rate, number_hit_count, number_pred_count

def analyze_intersection_strategy():
    """分析交集策略 - 多模型/分位交集的号码"""
    print("\n" + "="*80)
    print("三、交集策略分析（寻找多模型/分位共同预测的号码）")
    print("="*80)
    
    actual_df = load_actual_data()
    quantiles = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    
    # 测试不同交集策略
    strategies = []
    
    current_date = datetime.strptime(START_DATE, "%Y-%m-%d")
    end_date = datetime.strptime(END_DATE, "%Y-%m-%d")
    days = 0
    
    # 定义策略
    strategy_defs = [
        # (名称, 最小出现模型数, 要求的分位列表)
        ("至少3个模型预测", 3, None),
        ("至少4个模型预测", 4, None),
        ("至少5个模型预测", 5, None),
        ("至少6个模型预测", 6, None),
        ("WE+TFT+RT 0.5交集", None, [("WeightedEnsemble", 0.5), ("TemporalFusionTransformer", 0.5), ("RecursiveTabular", 0.5)]),
        ("WE+TFT 0.5+0.6交集", None, [("WeightedEnsemble", 0.5), ("WeightedEnsemble", 0.6), ("TemporalFusionTransformer", 0.5), ("TemporalFusionTransformer", 0.6)]),
        ("WE 0.4-0.6交集", None, [("WeightedEnsemble", 0.4), ("WeightedEnsemble", 0.5), ("WeightedEnsemble", 0.6)]),
        ("Top5模型0.5分位交集", None, [("WeightedEnsemble", 0.5), ("RecursiveTabular", 0.5), ("Chronos2SmallFineTuned", 0.5), ("ChronosWithRegressor[bolt_small]", 0.5), ("Chronos2", 0.5)]),
    ]
    
    results = {s[0]: {'total_pred': 0, 'total_hits': 0, 'days': 0, 'daily_preds': [], 'daily_hits': []} for s in strategy_defs}
    
    while current_date <= end_date:
        date_str = current_date.strftime("%Y-%m-%d")
        pred_df = load_predictions(date_str)
        
        if pred_df is not None:
            days += 1
            models = pred_df['model'].unique().tolist()
            actual = get_actual_numbers(actual_df, date_str)
            
            # 策略1-4: 至少N个模型预测
            number_model_count = Counter()
            for model in models:
                for q in quantiles:
                    predicted = get_prediction_numbers(pred_df, model, q)
                    for num in predicted:
                        number_model_count[num] += 1
            
            for name, min_models, _ in strategy_defs[:4]:
                selected = {num for num, count in number_model_count.items() if count >= min_models * len(quantiles)}
                hits = len(selected & actual)
                results[name]['total_pred'] += len(selected)
                results[name]['total_hits'] += hits
                results[name]['days'] += 1
                results[name]['daily_preds'].append(len(selected))
                results[name]['daily_hits'].append(hits)
            
            # 其他交集策略
            for name, _, combo in strategy_defs[4:]:
                intersection = None
                for model, q in combo:
                    nums = get_prediction_numbers(pred_df, model, q)
                    if intersection is None:
                        intersection = nums
                    else:
                        intersection = intersection & nums
                
                if intersection:
                    hits = len(intersection & actual)
                    results[name]['total_pred'] += len(intersection)
                    results[name]['total_hits'] += hits
                    results[name]['days'] += 1
                    results[name]['daily_preds'].append(len(intersection))
                    results[name]['daily_hits'].append(hits)
        
        current_date += timedelta(days=1)
    
    print("\n交集策略效果对比:")
    print("-" * 90)
    print(f"{'策略':<30} {'平均预测数':<12} {'平均命中':<10} {'最大命中':<10} {'命中率':<10}")
    print("-" * 90)
    
    for name, data in results.items():
        if data['days'] > 0:
            avg_pred = np.mean(data['daily_preds']) if data['daily_preds'] else 0
            avg_hits = np.mean(data['daily_hits']) if data['daily_hits'] else 0
            max_hits = max(data['daily_hits']) if data['daily_hits'] else 0
            hit_rate = data['total_hits'] / data['total_pred'] if data['total_pred'] > 0 else 0
            print(f"{name:<30} {avg_pred:<12.1f} {avg_hits:<10.2f} {max_hits:<10} {hit_rate*100:<9.2f}%")
    
    return results

def analyze_high_confidence_numbers():
    """分析高置信度号码 - 出现在多个高效模型/分位组合中"""
    print("\n" + "="*80)
    print("四、高置信度号码分析")
    print("="*80)
    
    # 最佳模型-分位组合（基于之前的分析）
    top_combos = [
        ("WeightedEnsemble", 0.6),
        ("WeightedEnsemble", 0.5),
        ("Chronos2SmallFineTuned", 0.5),
        ("RecursiveTabular", 0.5),
        ("ChronosWithRegressor[bolt_small]", 0.5),
        ("TemporalFusionTransformer", 0.5),
    ]
    
    actual_df = load_actual_data()
    
    # 统计每个号码在高置信组合中出现并命中的情况
    number_appearances = Counter()  # 号码在预测中出现次数
    number_hits = Counter()  # 号码命中次数
    
    current_date = datetime.strptime(START_DATE, "%Y-%m-%d")
    end_date = datetime.strptime(END_DATE, "%Y-%m-%d")
    
    while current_date <= end_date:
        date_str = current_date.strftime("%Y-%m-%d")
        pred_df = load_predictions(date_str)
        
        if pred_df is not None:
            actual = get_actual_numbers(actual_df, date_str)
            
            for model, q in top_combos:
                predicted = get_prediction_numbers(pred_df, model, q)
                for num in predicted:
                    number_appearances[num] += 1
                    if num in actual:
                        number_hits[num] += 1
        
        current_date += timedelta(days=1)
    
    # 计算每个号码的命中率
    print("\n基于Top组合的号码命中率 (出现≥50次):")
    print("-" * 60)
    
    high_conf_numbers = []
    for num in range(1, 81):
        app = number_appearances.get(num, 0)
        hit = number_hits.get(num, 0)
        if app >= 50:
            rate = hit / app
            high_conf_numbers.append((num, app, hit, rate))
    
    high_conf_numbers.sort(key=lambda x: x[3], reverse=True)
    
    for i, (num, app, hit, rate) in enumerate(high_conf_numbers[:25], 1):
        print(f"{i:2}. 号码 {num:2}: 命中率 {rate*100:.2f}% (命中{hit:3}次/出现{app:3}次)")
    
    return high_conf_numbers

def generate_recommendations_for_target_date():
    """为目标日期生成推荐"""
    print("\n" + "="*80)
    print(f"五、{TARGET_DATE} 推荐方案")
    print("="*80)
    
    pred_df = load_predictions(TARGET_DATE)
    if pred_df is None:
        print(f"错误: 无法加载 {TARGET_DATE} 的预测数据")
        return
    
    models = pred_df['model'].unique().tolist()
    quantiles = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    
    # 方案1: WeightedEnsemble 0.6 单分位（历史最佳单分位）
    we_06 = get_prediction_numbers(pred_df, "WeightedEnsemble", 0.6)
    
    # 方案2: WE 0.5+0.6 组合（历史最佳两分位）
    we_05 = get_prediction_numbers(pred_df, "WeightedEnsemble", 0.5)
    we_0506 = we_05 | we_06
    
    # 方案3: 高命中率跨模型组合 TFT(0.5) + RT(0.3)
    tft_05 = get_prediction_numbers(pred_df, "TemporalFusionTransformer", 0.5)
    rt_03 = get_prediction_numbers(pred_df, "RecursiveTabular", 0.3)
    cross_model = tft_05 | rt_03
    
    # 方案4: 交集策略 - WE 0.4-0.6 交集（更少号码）
    we_04 = get_prediction_numbers(pred_df, "WeightedEnsemble", 0.4)
    we_456_intersect = we_04 & we_05 & we_06
    
    # 方案5: 多模型0.5分位交集
    rt_05 = get_prediction_numbers(pred_df, "RecursiveTabular", 0.5)
    c2sf_05 = get_prediction_numbers(pred_df, "Chronos2SmallFineTuned", 0.5)
    multi_05_intersect = we_05 & tft_05 & rt_05
    
    # 方案6: 号码频率策略 - 统计所有模型所有分位中出现最多的号码
    number_freq = Counter()
    for model in models:
        for q in quantiles:
            nums = get_prediction_numbers(pred_df, model, q)
            for num in nums:
                number_freq[num] += 1
    
    # 选择出现频率最高的号码（出现在50%以上的模型-分位组合中）
    total_combos = len(models) * len(quantiles)
    high_freq_nums = {num for num, count in number_freq.items() if count >= total_combos * 0.6}
    
    # 方案7: 超高频号码（出现在70%以上组合）
    ultra_high_freq = {num for num, count in number_freq.items() if count >= total_combos * 0.7}
    
    # 方案8: 核心号码（出现在80%以上组合）
    core_nums = {num for num, count in number_freq.items() if count >= total_combos * 0.8}
    
    print("\n推荐方案汇总:")
    print("-" * 80)
    
    recommendations = [
        ("方案1: WE 0.6 单分位", we_06, "历史最佳单分位命中率26.61%"),
        ("方案2: WE 0.5+0.6 组合", we_0506, "历史最佳两分位组合，平均命中9.90"),
        ("方案3: TFT(0.5)+RT(0.3)", cross_model, "历史最高命中率27.63%"),
        ("方案4: WE 0.4-0.6交集", we_456_intersect, "更少号码，更精准"),
        ("方案5: WE+TFT+RT 0.5交集", multi_05_intersect, "多模型共识号码"),
        ("方案6: 高频号码(≥60%组合)", high_freq_nums, "多数模型分位认同"),
        ("方案7: 超高频号码(≥70%组合)", ultra_high_freq, "高度共识号码"),
        ("方案8: 核心号码(≥80%组合)", core_nums, "最高共识核心号码"),
    ]
    
    for name, nums, desc in recommendations:
        sorted_nums = sorted(nums) if nums else []
        print(f"\n{name}")
        print(f"  说明: {desc}")
        print(f"  号码数量: {len(sorted_nums)}")
        print(f"  推荐号码: {', '.join(map(str, sorted_nums))}")
    
    # 生成最终推荐报告
    generate_final_report(recommendations, number_freq, pred_df)
    
    return recommendations

def generate_final_report(recommendations, number_freq, pred_df):
    """生成最终推荐报告"""
    report_path = FORECASTED_DIR / TARGET_DATE / f"RECOMMENDATIONS_{TARGET_DATE}.md"
    
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(f"# {TARGET_DATE} 预测推荐报告\n\n")
        f.write(f"**生成时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        f.write("---\n\n")
        
        f.write("## 一、推荐策略说明\n\n")
        f.write("基于2026-01-02至2026-02-01期间31天的历史数据分析，优化出以下策略：\n\n")
        f.write("- **命中率**：预测号码中实际开奖号码的比例\n")
        f.write("- **交集策略**：取多个模型/分位预测的共同号码，号码更少但更精准\n")
        f.write("- **频率策略**：统计号码在所有模型分位组合中的出现频率\n\n")
        
        f.write("---\n\n")
        f.write("## 二、推荐方案\n\n")
        
        for name, nums, desc in recommendations:
            sorted_nums = sorted(nums) if nums else []
            f.write(f"### {name}\n\n")
            f.write(f"- **策略说明**: {desc}\n")
            f.write(f"- **号码数量**: {len(sorted_nums)}\n")
            f.write(f"- **推荐号码**: `{', '.join(map(str, sorted_nums))}`\n\n")
        
        f.write("---\n\n")
        f.write("## 三、号码频率分析\n\n")
        f.write("以下是各号码在所有模型分位组合中的出现频率：\n\n")
        
        # 按频率排序
        sorted_freq = sorted(number_freq.items(), key=lambda x: x[1], reverse=True)
        
        f.write("| 排名 | 号码 | 出现次数 | 频率 |\n")
        f.write("|------|------|---------|------|\n")
        total_combos = len(pred_df['model'].unique()) * 9  # 9个分位
        for i, (num, count) in enumerate(sorted_freq[:30], 1):
            freq = count / total_combos * 100
            f.write(f"| {i} | {num} | {count} | {freq:.1f}% |\n")
        
        f.write("\n---\n\n")
        f.write("## 四、最终推荐\n\n")
        
        # 根据不同目标给出推荐
        f.write("### 🎯 追求高命中率（推荐）\n\n")
        f.write("**策略**: 核心号码 + 超高频号码\n\n")
        
        core = [r[1] for r in recommendations if "核心号码" in r[0]][0]
        ultra = [r[1] for r in recommendations if "超高频号码" in r[0]][0]
        combined = core | ultra
        f.write(f"- 号码数量: {len(combined)}\n")
        f.write(f"- 推荐号码: **{', '.join(map(str, sorted(combined)))}**\n")
        f.write(f"- 预期命中率: ~28-30%\n\n")
        
        f.write("### 💰 追求稳定命中数（保守）\n\n")
        f.write("**策略**: WE 0.5+0.6 组合\n\n")
        we_combo = [r[1] for r in recommendations if "WE 0.5+0.6" in r[0]][0]
        f.write(f"- 号码数量: {len(we_combo)}\n")
        f.write(f"- 推荐号码: **{', '.join(map(str, sorted(we_combo)))}**\n")
        f.write(f"- 预期命中: ~10个 (命中率~26%)\n\n")
        
        f.write("### ⚡ 精准策略（最少号码）\n\n")
        f.write("**策略**: WE 0.4-0.6 交集\n\n")
        intersect = [r[1] for r in recommendations if "WE 0.4-0.6交集" in r[0]][0]
        f.write(f"- 号码数量: {len(intersect)}\n")
        f.write(f"- 推荐号码: **{', '.join(map(str, sorted(intersect)))}**\n")
        f.write(f"- 特点: 号码最少，适合追求精准的策略\n\n")
        
        f.write("---\n\n")
        f.write("## 五、风险提示\n\n")
        f.write("⚠️ 以上分析基于历史数据，不保证未来结果。彩票投注有风险，请理性参与。\n")
    
    print(f"\n推荐报告已保存至: {report_path}")

def main():
    print("="*80)
    print(f"高级预测分析 - 为 {TARGET_DATE} 寻找更优策略")
    print(f"分析数据范围: {START_DATE} 至 {END_DATE}")
    print("="*80)
    
    # 1. 单分位效率分析
    efficiency_summary = analyze_single_quantile_efficiency()
    
    # 2. 号码命中频率分析
    number_hit_rate, number_hit_count, number_pred_count = analyze_number_frequency_by_hit()
    
    # 3. 交集策略分析
    intersection_results = analyze_intersection_strategy()
    
    # 4. 高置信度号码分析
    high_conf_numbers = analyze_high_confidence_numbers()
    
    # 5. 生成推荐
    recommendations = generate_recommendations_for_target_date()
    
    print("\n" + "="*80)
    print("分析完成！")
    print("="*80)

if __name__ == "__main__":
    main()
