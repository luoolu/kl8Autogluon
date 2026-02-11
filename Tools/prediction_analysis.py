#!/usr/bin/env python3
"""
预测结果分析脚本
分析模型预测结果与实际开奖数据的命中情况
"""

import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime, timedelta
from itertools import combinations
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')


def load_lottery_data(filepath: str) -> pd.DataFrame:
    """加载开奖数据"""
    df = pd.read_csv(filepath)
    df['date'] = pd.to_datetime(df['date'])
    # 提取中奖号码列
    num_cols = [f'num_{i}' for i in range(1, 21)]
    df['winning_numbers'] = df[num_cols].apply(
        lambda row: set(int(x) for x in row), axis=1
    )
    return df[['date', 'winning_numbers']]


def load_predictions(base_path: str, start_date: str, end_date: str) -> pd.DataFrame:
    """加载指定日期范围内的预测数据"""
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
    
    # 提取预测号码
    num_cols = [f'number_{i}' for i in range(1, 21)]
    combined['predicted_numbers'] = combined[num_cols].apply(
        lambda row: set(int(x) for x in row if pd.notna(x) and x >= 1 and x <= 80), axis=1
    )
    
    return combined


def calculate_hits(predicted: set, actual: set) -> int:
    """计算命中数量"""
    return len(predicted & actual)


def analyze_single_quantile(predictions_df: pd.DataFrame, lottery_df: pd.DataFrame, 
                            model: str, quantile: str) -> dict:
    """分析单个模型单个分位的命中情况"""
    model_preds = predictions_df[
        (predictions_df['model'] == model) & 
        (predictions_df['quantile'] == quantile)
    ].copy()
    
    results = []
    for _, row in model_preds.iterrows():
        pred_date = pd.to_datetime(row['prediction_date'])
        lottery_row = lottery_df[lottery_df['date'] == pred_date]
        
        if len(lottery_row) > 0:
            actual = lottery_row.iloc[0]['winning_numbers']
            hits = calculate_hits(row['predicted_numbers'], actual)
            results.append({
                'date': pred_date,
                'hits': hits,
                'predicted': row['predicted_numbers'],
                'actual': actual
            })
    
    if not results:
        return {'total_days': 0, 'hits_list': [], 'avg_hits': 0, 'hit_rate': 0}
    
    hits_list = [r['hits'] for r in results]
    return {
        'total_days': len(results),
        'hits_list': hits_list,
        'avg_hits': np.mean(hits_list),
        'max_hits': max(hits_list),
        'min_hits': min(hits_list),
        'total_hits': sum(hits_list),
        'hit_rate': np.mean(hits_list) / 20 * 100,  # 以20个号码为基准的命中率
        'details': results
    }


def analyze_quantile_combination(predictions_df: pd.DataFrame, lottery_df: pd.DataFrame,
                                  model: str, quantiles: list) -> dict:
    """分析单个模型多个分位组合的命中情况（取并集）"""
    results = []
    
    # 获取所有日期
    dates = predictions_df['prediction_date'].unique()
    
    for date in dates:
        combined_pred = set()
        
        for q in quantiles:
            model_pred = predictions_df[
                (predictions_df['model'] == model) & 
                (predictions_df['quantile'] == q) &
                (predictions_df['prediction_date'] == date)
            ]
            
            if len(model_pred) > 0:
                combined_pred |= model_pred.iloc[0]['predicted_numbers']
        
        if combined_pred:
            pred_date = pd.to_datetime(date)
            lottery_row = lottery_df[lottery_df['date'] == pred_date]
            
            if len(lottery_row) > 0:
                actual = lottery_row.iloc[0]['winning_numbers']
                hits = calculate_hits(combined_pred, actual)
                results.append({
                    'date': pred_date,
                    'hits': hits,
                    'num_predicted': len(combined_pred),
                    'predicted': combined_pred,
                    'actual': actual
                })
    
    if not results:
        return {'total_days': 0, 'hits_list': [], 'avg_hits': 0}
    
    hits_list = [r['hits'] for r in results]
    num_predicted_list = [r['num_predicted'] for r in results]
    avg_num_predicted = np.mean(num_predicted_list)
    
    return {
        'total_days': len(results),
        'hits_list': hits_list,
        'avg_hits': np.mean(hits_list),
        'max_hits': max(hits_list),
        'min_hits': min(hits_list),
        'total_hits': sum(hits_list),
        'avg_num_predicted': avg_num_predicted,
        'hit_rate': np.mean(hits_list) / avg_num_predicted * 100 if avg_num_predicted > 0 else 0,
        'details': results
    }


def analyze_cross_model_combination(predictions_df: pd.DataFrame, lottery_df: pd.DataFrame,
                                     model_quantile_pairs: list) -> dict:
    """分析跨模型分位组合的命中情况"""
    results = []
    dates = predictions_df['prediction_date'].unique()
    
    for date in dates:
        combined_pred = set()
        
        for model, quantile in model_quantile_pairs:
            model_pred = predictions_df[
                (predictions_df['model'] == model) & 
                (predictions_df['quantile'] == quantile) &
                (predictions_df['prediction_date'] == date)
            ]
            
            if len(model_pred) > 0:
                combined_pred |= model_pred.iloc[0]['predicted_numbers']
        
        if combined_pred:
            pred_date = pd.to_datetime(date)
            lottery_row = lottery_df[lottery_df['date'] == pred_date]
            
            if len(lottery_row) > 0:
                actual = lottery_row.iloc[0]['winning_numbers']
                hits = calculate_hits(combined_pred, actual)
                results.append({
                    'date': pred_date,
                    'hits': hits,
                    'num_predicted': len(combined_pred),
                    'predicted': combined_pred,
                    'actual': actual
                })
    
    if not results:
        return {'total_days': 0, 'hits_list': [], 'avg_hits': 0}
    
    hits_list = [r['hits'] for r in results]
    num_predicted_list = [r['num_predicted'] for r in results]
    avg_num_predicted = np.mean(num_predicted_list)
    
    return {
        'total_days': len(results),
        'hits_list': hits_list,
        'avg_hits': np.mean(hits_list),
        'max_hits': max(hits_list),
        'min_hits': min(hits_list),
        'total_hits': sum(hits_list),
        'avg_num_predicted': avg_num_predicted,
        'hit_rate': np.mean(hits_list) / avg_num_predicted * 100 if avg_num_predicted > 0 else 0,
        'details': results
    }


def main():
    # 路径配置
    base_path = '/home/luolu/PycharmProjects/kl8Autogluon/Forecasted/kl8'
    lottery_path = '/home/luolu/PycharmProjects/kl8Autogluon/Data/kl8_data.csv'
    
    # 日期范围
    start_date = '2026-01-02'
    end_date = '2026-02-01'
    
    print("=" * 80)
    print("预测结果命中分析报告")
    print(f"分析日期范围: {start_date} 至 {end_date}")
    print("=" * 80)
    
    # 加载数据
    print("\n正在加载数据...")
    lottery_df = load_lottery_data(lottery_path)
    predictions_df = load_predictions(base_path, start_date, end_date)
    
    # 获取所有模型和分位
    models = predictions_df['model'].unique()
    quantiles = [q for q in predictions_df['quantile'].unique() if q != 'mean']
    quantiles = sorted([q for q in quantiles if isinstance(q, (int, float)) or (isinstance(q, str) and q.replace('.', '').isdigit())])
    
    print(f"发现 {len(models)} 个模型: {list(models)}")
    print(f"发现分位: {quantiles}")
    
    # ========== 1. WeightedEnsemble 各分位命中分析 ==========
    print("\n" + "=" * 80)
    print("1. WeightedEnsemble 各分位命中分析")
    print("=" * 80)
    
    we_results = {}
    for q in quantiles:
        result = analyze_single_quantile(predictions_df, lottery_df, 'WeightedEnsemble', q)
        we_results[q] = result
        if result['total_days'] > 0:
            print(f"\n分位 {q}:")
            print(f"  分析天数: {result['total_days']}")
            print(f"  平均命中: {result['avg_hits']:.2f}")
            print(f"  最大命中: {result['max_hits']}")
            print(f"  最小命中: {result['min_hits']}")
            print(f"  总命中数: {result['total_hits']}")
            print(f"  命中率: {result['hit_rate']:.2f}%")
            print(f"  每日命中: {result['hits_list']}")
    
    # ========== 2. WeightedEnsemble 分位组合分析 ==========
    print("\n" + "=" * 80)
    print("2. WeightedEnsemble 分位组合分析 (寻找最优组合)")
    print("=" * 80)
    
    # 分析所有2分位组合
    print("\n--- 两分位组合 ---")
    two_quantile_results = []
    for q1, q2 in combinations(quantiles, 2):
        result = analyze_quantile_combination(predictions_df, lottery_df, 'WeightedEnsemble', [q1, q2])
        if result['total_days'] > 0:
            two_quantile_results.append({
                'quantiles': f"{q1}+{q2}",
                'avg_hits': result['avg_hits'],
                'max_hits': result['max_hits'],
                'total_hits': result['total_hits'],
                'avg_num_predicted': result['avg_num_predicted'],
                'hit_rate': result['hit_rate']
            })
    
    # 按平均命中数排序
    two_quantile_results.sort(key=lambda x: x['avg_hits'], reverse=True)
    print("\n按平均命中数排序 (Top 10):")
    for i, r in enumerate(two_quantile_results[:10]):
        print(f"  {i+1}. {r['quantiles']}: 平均命中={r['avg_hits']:.2f}, 最大={r['max_hits']}, "
              f"总计={r['total_hits']}, 预测数量={r['avg_num_predicted']:.1f}, 命中率={r['hit_rate']:.2f}%")
    
    # 按命中率排序
    two_quantile_results_by_rate = sorted(two_quantile_results, key=lambda x: x['hit_rate'], reverse=True)
    print("\n按命中率排序 (Top 10):")
    for i, r in enumerate(two_quantile_results_by_rate[:10]):
        print(f"  {i+1}. {r['quantiles']}: 命中率={r['hit_rate']:.2f}%, 平均命中={r['avg_hits']:.2f}, "
              f"预测数量={r['avg_num_predicted']:.1f}")
    
    # 分析所有3分位组合
    print("\n--- 三分位组合 ---")
    three_quantile_results = []
    for qs in combinations(quantiles, 3):
        result = analyze_quantile_combination(predictions_df, lottery_df, 'WeightedEnsemble', list(qs))
        if result['total_days'] > 0:
            three_quantile_results.append({
                'quantiles': '+'.join(map(str, qs)),
                'avg_hits': result['avg_hits'],
                'max_hits': result['max_hits'],
                'total_hits': result['total_hits'],
                'avg_num_predicted': result['avg_num_predicted'],
                'hit_rate': result['hit_rate']
            })
    
    three_quantile_results.sort(key=lambda x: x['avg_hits'], reverse=True)
    print("\n按平均命中数排序 (Top 10):")
    for i, r in enumerate(three_quantile_results[:10]):
        print(f"  {i+1}. {r['quantiles']}: 平均命中={r['avg_hits']:.2f}, 最大={r['max_hits']}, "
              f"总计={r['total_hits']}, 预测数量={r['avg_num_predicted']:.1f}, 命中率={r['hit_rate']:.2f}%")
    
    # ========== 3. 其他模型各分位命中分析 ==========
    print("\n" + "=" * 80)
    print("3. 其他模型各分位命中分析")
    print("=" * 80)
    
    all_model_results = {}
    for model in models:
        if model == 'WeightedEnsemble':
            all_model_results[model] = we_results
            continue
        
        print(f"\n--- {model} ---")
        model_results = {}
        for q in quantiles:
            result = analyze_single_quantile(predictions_df, lottery_df, model, q)
            model_results[q] = result
            if result['total_days'] > 0:
                print(f"  分位 {q}: 平均命中={result['avg_hits']:.2f}, 最大={result['max_hits']}, "
                      f"最小={result['min_hits']}, 命中率={result['hit_rate']:.2f}%")
        all_model_results[model] = model_results
    
    # 生成模型分位汇总表
    print("\n--- 各模型各分位平均命中数汇总表 ---")
    print(f"{'模型':<35}", end='')
    for q in quantiles:
        print(f"{q:>8}", end='')
    print()
    print("-" * (35 + 8 * len(quantiles)))
    
    for model in models:
        print(f"{model:<35}", end='')
        for q in quantiles:
            if q in all_model_results[model] and all_model_results[model][q]['total_days'] > 0:
                print(f"{all_model_results[model][q]['avg_hits']:>8.2f}", end='')
            else:
                print(f"{'N/A':>8}", end='')
        print()
    
    # ========== 4. 跨模型分位组合分析 ==========
    print("\n" + "=" * 80)
    print("4. 跨模型分位组合分析")
    print("=" * 80)
    
    # 定义要分析的跨模型组合 (使用字符串形式的分位值)
    cross_model_combinations = [
        # WeightedEnsemble + TemporalFusionTransformer 相同分位组合
        [('WeightedEnsemble', '0.1'), ('TemporalFusionTransformer', '0.1')],
        [('WeightedEnsemble', '0.2'), ('TemporalFusionTransformer', '0.2')],
        [('WeightedEnsemble', '0.3'), ('TemporalFusionTransformer', '0.3')],
        [('WeightedEnsemble', '0.5'), ('TemporalFusionTransformer', '0.5')],
        [('WeightedEnsemble', '0.7'), ('TemporalFusionTransformer', '0.7')],
        [('WeightedEnsemble', '0.8'), ('TemporalFusionTransformer', '0.8')],
        [('WeightedEnsemble', '0.9'), ('TemporalFusionTransformer', '0.9')],
        # 交叉组合
        [('WeightedEnsemble', '0.2'), ('TemporalFusionTransformer', '0.8')],
        [('WeightedEnsemble', '0.8'), ('TemporalFusionTransformer', '0.2')],
        [('WeightedEnsemble', '0.1'), ('TemporalFusionTransformer', '0.9')],
        [('WeightedEnsemble', '0.9'), ('TemporalFusionTransformer', '0.1')],
        [('WeightedEnsemble', '0.3'), ('TemporalFusionTransformer', '0.7')],
        [('WeightedEnsemble', '0.7'), ('TemporalFusionTransformer', '0.3')],
    ]
    
    print("\n--- WeightedEnsemble + TemporalFusionTransformer 组合 ---")
    cross_results = []
    for combo in cross_model_combinations:
        result = analyze_cross_model_combination(predictions_df, lottery_df, combo)
        if result['total_days'] > 0:
            combo_name = ' + '.join([f"{m}({q})" for m, q in combo])
            cross_results.append({
                'combination': combo_name,
                'avg_hits': result['avg_hits'],
                'max_hits': result['max_hits'],
                'total_hits': result['total_hits'],
                'avg_num_predicted': result['avg_num_predicted'],
                'hit_rate': result['hit_rate']
            })
            print(f"\n{combo_name}:")
            print(f"  平均命中: {result['avg_hits']:.2f}, 最大: {result['max_hits']}, "
                  f"预测数量: {result['avg_num_predicted']:.1f}, 命中率: {result['hit_rate']:.2f}%")
    
    # 更多跨模型组合
    print("\n--- 多模型组合分析 ---")
    multi_model_combos = [
        # 三模型组合
        [('WeightedEnsemble', '0.5'), ('TemporalFusionTransformer', '0.5'), ('RecursiveTabular', '0.5')],
        [('WeightedEnsemble', '0.2'), ('TemporalFusionTransformer', '0.2'), ('Chronos2', '0.2')],
        [('WeightedEnsemble', '0.8'), ('TemporalFusionTransformer', '0.8'), ('Chronos2', '0.8')],
        # 极端分位组合
        [('WeightedEnsemble', '0.1'), ('WeightedEnsemble', '0.9')],
        [('WeightedEnsemble', '0.2'), ('WeightedEnsemble', '0.8')],
        [('TemporalFusionTransformer', '0.1'), ('TemporalFusionTransformer', '0.9')],
        # 低分位多模型
        [('WeightedEnsemble', '0.1'), ('TemporalFusionTransformer', '0.1'), ('RecursiveTabular', '0.1')],
        # 高分位多模型  
        [('WeightedEnsemble', '0.9'), ('TemporalFusionTransformer', '0.9'), ('RecursiveTabular', '0.9')],
    ]
    
    for combo in multi_model_combos:
        result = analyze_cross_model_combination(predictions_df, lottery_df, combo)
        if result['total_days'] > 0:
            combo_name = ' + '.join([f"{m}({q})" for m, q in combo])
            print(f"\n{combo_name}:")
            print(f"  平均命中: {result['avg_hits']:.2f}, 最大: {result['max_hits']}, "
                  f"预测数量: {result['avg_num_predicted']:.1f}, 命中率: {result['hit_rate']:.2f}%")
    
    # ========== 5. 全面的跨模型分位组合搜索 ==========
    print("\n" + "=" * 80)
    print("5. 全面跨模型分位组合搜索 (寻找最优组合)")
    print("=" * 80)
    
    # 主要模型
    main_models = ['WeightedEnsemble', 'TemporalFusionTransformer', 'RecursiveTabular', 'Chronos2']
    main_models = [m for m in main_models if m in models]
    key_quantiles = ['0.1', '0.2', '0.3', '0.5', '0.7', '0.8', '0.9']
    key_quantiles = [q for q in key_quantiles if q in quantiles]
    
    print(f"\n分析模型: {main_models}")
    print(f"分析分位: {key_quantiles}")
    
    # 生成所有两模型两分位组合
    all_cross_combos = []
    for m1, m2 in combinations(main_models, 2):
        for q1 in key_quantiles:
            for q2 in key_quantiles:
                combo = [(m1, q1), (m2, q2)]
                result = analyze_cross_model_combination(predictions_df, lottery_df, combo)
                if result['total_days'] > 0:
                    all_cross_combos.append({
                        'combination': f"{m1}({q1}) + {m2}({q2})",
                        'avg_hits': result['avg_hits'],
                        'max_hits': result['max_hits'],
                        'total_hits': result['total_hits'],
                        'avg_num_predicted': result['avg_num_predicted'],
                        'hit_rate': result['hit_rate']
                    })
    
    # 按平均命中数排序
    all_cross_combos.sort(key=lambda x: x['avg_hits'], reverse=True)
    print("\n按平均命中数排序 (Top 20):")
    for i, r in enumerate(all_cross_combos[:20]):
        print(f"  {i+1}. {r['combination']}: 平均命中={r['avg_hits']:.2f}, 最大={r['max_hits']}, "
              f"预测数量={r['avg_num_predicted']:.1f}, 命中率={r['hit_rate']:.2f}%")
    
    # 按命中率排序
    all_cross_combos_by_rate = sorted(all_cross_combos, key=lambda x: x['hit_rate'], reverse=True)
    print("\n按命中率排序 (Top 20):")
    for i, r in enumerate(all_cross_combos_by_rate[:20]):
        print(f"  {i+1}. {r['combination']}: 命中率={r['hit_rate']:.2f}%, 平均命中={r['avg_hits']:.2f}, "
              f"预测数量={r['avg_num_predicted']:.1f}")
    
    # ========== 6. 总结 ==========
    print("\n" + "=" * 80)
    print("总结")
    print("=" * 80)
    
    # WeightedEnsemble 最优单分位
    best_we_quantile = max(we_results.items(), key=lambda x: x[1].get('avg_hits', 0) if x[1]['total_days'] > 0 else 0)
    print(f"\n1. WeightedEnsemble 最优单分位: {best_we_quantile[0]}")
    print(f"   平均命中: {best_we_quantile[1]['avg_hits']:.2f}, 命中率: {best_we_quantile[1]['hit_rate']:.2f}%")
    
    # WeightedEnsemble 最优两分位组合
    if two_quantile_results:
        best_two = two_quantile_results[0]
        print(f"\n2. WeightedEnsemble 最优两分位组合: {best_two['quantiles']}")
        print(f"   平均命中: {best_two['avg_hits']:.2f}, 最大命中: {best_two['max_hits']}, "
              f"预测数量: {best_two['avg_num_predicted']:.1f}")
    
    # 跨模型最优组合
    if all_cross_combos:
        best_cross = all_cross_combos[0]
        print(f"\n3. 跨模型最优组合 (按平均命中): {best_cross['combination']}")
        print(f"   平均命中: {best_cross['avg_hits']:.2f}, 最大命中: {best_cross['max_hits']}, "
              f"预测数量: {best_cross['avg_num_predicted']:.1f}")
        
        best_cross_rate = all_cross_combos_by_rate[0]
        print(f"\n4. 跨模型最优组合 (按命中率): {best_cross_rate['combination']}")
        print(f"   命中率: {best_cross_rate['hit_rate']:.2f}%, 平均命中: {best_cross_rate['avg_hits']:.2f}")
    
    print("\n" + "=" * 80)
    print("分析完成")
    print("=" * 80)


if __name__ == '__main__':
    main()
