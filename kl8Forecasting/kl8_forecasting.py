#!/usr/bin/env python
# -*- coding: utf-8 -*-
# @Time    : 1/31/26
# @Author  : luoolu
# @Github  : https://luoolu.github.io
# @Software: PyCharm
# @File    : kl8_forecasting.py

import os
import pandas as pd
import numpy as np
from datetime import timedelta
from autogluon.timeseries import TimeSeriesDataFrame, TimeSeriesPredictor


def load_and_preprocess_data(data_path):
    """
    加载数据并处理节假日造成的缺失数据问题
    """
    df = pd.read_csv(data_path)
    df['date'] = pd.to_datetime(df['date'])
    
    # 只保留需要的列：date 和 num_1 到 num_20
    target_cols = [f'num_{i}' for i in range(1, 21)]
    df = df[['date'] + target_cols].copy()
    
    # 将 num 列转换为数值类型
    for col in target_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    
    # 创建完整的日期范围并填充缺失日期
    full_date_range = pd.date_range(start=df['date'].min(), end=df['date'].max(), freq='D')
    df_full = pd.DataFrame({'date': full_date_range})
    df_full = df_full.merge(df, on='date', how='left')
    
    # 使用前向填充处理节假日缺失数据
    df_full[target_cols] = df_full[target_cols].ffill()
    
    # 如果开头有缺失，使用后向填充
    df_full[target_cols] = df_full[target_cols].bfill()
    
    return df_full, target_cols


def prepare_timeseries_data(df, target_cols):
    """
    准备 AutoGluon 时间序列数据格式
    将宽格式转换为长格式（每个目标列作为一个独立的时间序列）
    """
    records = []
    for col in target_cols:
        for _, row in df.iterrows():
            records.append({
                'item_id': col,
                'timestamp': row['date'],
                'target': row[col]
            })
    
    ts_df = pd.DataFrame(records)
    ts_df = ts_df.sort_values(['item_id', 'timestamp']).reset_index(drop=True)
    
    return TimeSeriesDataFrame.from_data_frame(
        ts_df,
        id_column='item_id',
        timestamp_column='timestamp'
    )


def run_forecasting(data_path, output_base_dir, preset='high_quality', prediction_length=1):
    """
    运行时间序列预测
    """
    print("=" * 60)
    print("开始 KL8 时间序列预测")
    print("=" * 60)
    
    # 加载和预处理数据
    print("\n[1/4] 加载和预处理数据...")
    df, target_cols = load_and_preprocess_data(data_path)
    print(f"数据范围: {df['date'].min()} 到 {df['date'].max()}")
    print(f"总记录数: {len(df)}")
    
    # 计算预测日期
    last_date = df['date'].max()
    forecast_date = last_date + timedelta(days=1)
    print(f"预测日期: {forecast_date.strftime('%Y-%m-%d')}")
    
    # 准备时间序列数据
    print("\n[2/4] 准备时间序列数据...")
    ts_data = prepare_timeseries_data(df, target_cols)
    print(f"时间序列数量: {len(target_cols)}")
    
    # 创建输出目录
    output_dir = os.path.join(output_base_dir, forecast_date.strftime('%Y-%m-%d'))
    os.makedirs(output_dir, exist_ok=True)
    print(f"输出目录: {output_dir}")
    
    # 训练模型
    print(f"\n[3/4] 训练 AutoGluon 模型 (preset: {preset})...")
    predictor = TimeSeriesPredictor(
        prediction_length=prediction_length,
        path=os.path.join(output_dir, 'ag_models'),
        target='target',
        eval_metric='WQL',
        quantile_levels=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    )
    
    predictor.fit(
        train_data=ts_data,
        presets=preset,
        time_limit=None,
        excluded_model_types=['AutoETS', 'DynamicOptimizedTheta'],
    )
    
    # 获取预测结果
    print("\n[4/4] 生成预测结果...")
    predictions = predictor.predict(ts_data)
    
    # 获取模型排行榜
    leaderboard = predictor.leaderboard(ts_data)
    print("\n模型排行榜:")
    print(leaderboard)
    
    # 保存预测结果
    save_predictions(predictions, predictor, forecast_date, output_dir, target_cols, preset, ts_data)
    
    print("\n" + "=" * 60)
    print("预测完成!")
    print("=" * 60)
    
    return predictions, predictor


def save_predictions(predictions, predictor, forecast_date, output_dir, target_cols, preset, ts_data):
    """
    保存预测结果为指定格式
    格式: model,preset,timestamp,quantile,number_1,...,number_20
    """
    # 获取所有模型名称
    leaderboard = predictor.leaderboard()
    model_names = leaderboard['model'].tolist()
    
    results = []
    timestamp = pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')
    
    # 对于每个模型，收集预测结果
    for model_name in model_names:
        try:
            # 获取该模型的预测
            model_predictions = predictor.predict(ts_data, model=model_name)
            
            # 处理每个分位数/列
            for quantile_col in model_predictions.columns:
                row_data = {
                    'model': model_name,
                    'preset': preset,
                    'timestamp': timestamp,
                    'quantile': quantile_col
                }
                
                # 为每个 number 列添加预测值
                for i, target_col in enumerate(target_cols, 1):
                    try:
                        value = model_predictions.loc[target_col, quantile_col].values[0]
                        row_data[f'number_{i}'] = round(value)
                    except (KeyError, IndexError):
                        row_data[f'number_{i}'] = np.nan
                
                results.append(row_data)
        except Exception as e:
            print(f"警告: 无法获取模型 {model_name} 的预测: {e}")
            continue
    
    # 如果无法获取单独模型的预测，使用默认预测（ensemble）
    if not results:
        for quantile_col in predictions.columns:
            row_data = {
                'model': 'WeightedEnsemble',
                'preset': preset,
                'timestamp': timestamp,
                'quantile': quantile_col
            }
            
            for i, target_col in enumerate(target_cols, 1):
                try:
                    value = predictions.loc[target_col, quantile_col].values[0]
                    row_data[f'number_{i}'] = round(value)
                except (KeyError, IndexError):
                    row_data[f'number_{i}'] = np.nan
            
            results.append(row_data)
    
    # 创建 DataFrame 并保存
    result_df = pd.DataFrame(results)
    
    # 定义列顺序
    number_cols = [f'number_{i}' for i in range(1, 21)]
    column_order = ['model', 'preset', 'timestamp', 'quantile'] + number_cols
    result_df = result_df[column_order]
    
    # 保存结果
    output_file = os.path.join(output_dir, 'predictions.csv')
    result_df.to_csv(output_file, index=False)
    print(f"\n预测结果已保存到: {output_file}")
    
    # 同时保存一个更详细的版本
    detailed_file = os.path.join(output_dir, 'predictions_detailed.csv')
    predictions.to_csv(detailed_file)
    print(f"详细预测结果已保存到: {detailed_file}")
    
    return result_df


def main():
    # 获取项目根目录
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    
    # 数据路径
    data_path = os.path.join(base_dir, 'Data', 'kl8_data.csv')
    
    # 输出目录
    output_base_dir = os.path.join(base_dir, 'Forecasted', 'kl8')
    
    # 运行预测
    run_forecasting(
        data_path=data_path,
        output_base_dir=output_base_dir,
        preset='high_quality',
        prediction_length=1
    )


if __name__ == "__main__":
    main()
