#!/usr/bin/env python
# -*- coding: utf-8 -*-
# @Time    : 2026-01-31
# @Author  : AI Assistant
# @File    : generate_7days_predictions.py
# @Description: 为过去N天分别生成predictions.csv（避免数据泄漏）

import os
import argparse
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from autogluon.timeseries import TimeSeriesDataFrame, TimeSeriesPredictor
import shutil
import warnings
warnings.filterwarnings('ignore')


def load_and_preprocess_data(data_path, cutoff_date):
    """
    加载数据并处理节假日造成的缺失数据问题
    只使用cutoff_date之前的数据（避免数据泄漏）
    """
    df = pd.read_csv(data_path)
    df['date'] = pd.to_datetime(df['date'])
    
    # 只保留cutoff_date之前的数据
    df = df[df['date'] < cutoff_date].copy()
    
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


def run_forecasting_for_date(
    data_path,
    forecast_date,
    output_dir,
    preset='high_quality',
    time_limit=300,
):
    """
    为指定日期运行预测
    使用forecast_date之前的数据训练模型
    """
    print(f"\n{'='*60}")
    print(f"生成 {forecast_date.strftime('%Y-%m-%d')} 的预测")
    print('='*60)
    
    # 加载数据（只使用forecast_date之前的数据）
    df, target_cols = load_and_preprocess_data(data_path, forecast_date)
    print(f"训练数据范围: {df['date'].min().strftime('%Y-%m-%d')} 到 {df['date'].max().strftime('%Y-%m-%d')}")
    print(f"训练数据量: {len(df)} 天")
    
    # 准备时间序列数据
    ts_data = prepare_timeseries_data(df, target_cols)
    
    # 创建输出目录
    date_output_dir = os.path.join(output_dir, forecast_date.strftime('%Y-%m-%d'))
    os.makedirs(date_output_dir, exist_ok=True)
    
    # 训练模型（使用较短时间限制加速）
    print(f"训练模型 (preset: {preset})...")
    model_path = os.path.join(date_output_dir, 'ag_models')
    if os.path.exists(model_path) and os.listdir(model_path):
        ts_suffix = datetime.now().strftime('%Y%m%d%H%M%S')
        model_path = os.path.join(date_output_dir, f'ag_models_{ts_suffix}')
    
    predictor = TimeSeriesPredictor(
        prediction_length=1,
        path=model_path,
        target='target',
        eval_metric='WQL',
        quantile_levels=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    )
    
    predictor.fit(
        train_data=ts_data,
        presets=preset,
        time_limit=time_limit,  # seconds
        excluded_model_types=['AutoETS', 'DynamicOptimizedTheta'],
    )
    
    # 获取预测结果
    print("生成预测结果...")
    predictions = predictor.predict(ts_data)
    
    # 保存预测结果
    save_predictions(predictions, predictor, forecast_date, date_output_dir, target_cols, preset, ts_data)
    
    # 清理模型文件以节省空间
    if os.path.exists(model_path):
        shutil.rmtree(model_path)
    
    print(f"完成 {forecast_date.strftime('%Y-%m-%d')} 的预测")
    
    return predictions


def save_predictions(predictions, predictor, forecast_date, output_dir, target_cols, preset, ts_data):
    """
    保存预测结果
    """
    # 获取所有模型名称
    leaderboard = predictor.leaderboard()
    model_names = leaderboard['model'].tolist()
    
    results = []
    timestamp = forecast_date.strftime('%Y-%m-%d') + ' 00:00:00'
    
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
    
    # 如果无法获取单独模型的预测，使用默认预测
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
    print(f"预测结果已保存到: {output_file}")
    
    return result_df


def _parse_date(value):
    return datetime.strptime(value, "%Y-%m-%d")


def _build_date_range(data_path, days, start_date, end_date):
    df = pd.read_csv(data_path)
    df['date'] = pd.to_datetime(df['date'])
    max_date = df['date'].max().to_pydatetime()

    if end_date is None:
        end_date = max_date
    if start_date is None:
        start_date = end_date - timedelta(days=days - 1)

    return [start_date + timedelta(days=i) for i in range((end_date - start_date).days + 1)]


def main():
    # 路径配置
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_path = os.path.join(project_root, 'Data', 'kl8_data.csv')
    output_base_dir = os.path.join(project_root, 'Forecasted', 'kl8')

    parser = argparse.ArgumentParser(description="生成过去N天的predictions.csv（避免数据泄漏）")
    parser.add_argument("--days", type=int, default=7, help="回测天数（默认: 7）")
    parser.add_argument("--start-date", type=_parse_date, default=None, help="回测起始日期 YYYY-MM-DD")
    parser.add_argument("--end-date", type=_parse_date, default=None, help="回测结束日期 YYYY-MM-DD（默认: 数据最后日期）")
    parser.add_argument("--preset", type=str, default="high_quality", help="AutoGluon preset")
    parser.add_argument("--time-limit", type=int, default=300, help="每次训练的时间上限(秒)")
    parser.add_argument("--force", action="store_true", help="强制覆盖已有 predictions.csv")
    args = parser.parse_args()

    print("="*80)
    print("KL8 彩票 - 生成过去N天的predictions.csv")
    print("="*80)
    print(f"\n数据文件: {data_path}")
    print(f"输出目录: {output_base_dir}")
    print(f"回测天数: {args.days}")
    if args.start_date:
        print(f"回测起始: {args.start_date.strftime('%Y-%m-%d')}")
    if args.end_date:
        print(f"回测结束: {args.end_date.strftime('%Y-%m-%d')}")

    dates_to_predict = _build_date_range(
        data_path=data_path,
        days=args.days,
        start_date=args.start_date,
        end_date=args.end_date,
    )
    
    print(f"\n将为以下日期生成预测:")
    for d in dates_to_predict:
        print(f"  - {d.strftime('%Y-%m-%d')}")
    
    # 为每个日期生成预测
    for forecast_date in dates_to_predict:
        try:
            date_dir = os.path.join(output_base_dir, forecast_date.strftime('%Y-%m-%d'))
            pred_file = os.path.join(date_dir, 'predictions.csv')
            if os.path.exists(pred_file) and not args.force:
                print(f"跳过 {forecast_date.strftime('%Y-%m-%d')} (已存在)")
                continue
            run_forecasting_for_date(
                data_path=data_path,
                forecast_date=forecast_date,
                output_dir=output_base_dir,
                preset=args.preset,
                time_limit=args.time_limit,
            )
        except Exception as e:
            print(f"错误: 无法为 {forecast_date.strftime('%Y-%m-%d')} 生成预测: {e}")
            continue
    
    print("\n" + "="*80)
    print("所有预测生成完成!")
    print("="*80)
    
    # 显示生成的文件
    print("\n生成的文件:")
    for d in dates_to_predict:
        date_dir = os.path.join(output_base_dir, d.strftime('%Y-%m-%d'))
        pred_file = os.path.join(date_dir, 'predictions.csv')
        if os.path.exists(pred_file):
            print(f"  ✓ {pred_file}")
        else:
            print(f"  ✗ {pred_file} (未生成)")


if __name__ == '__main__':
    main()
