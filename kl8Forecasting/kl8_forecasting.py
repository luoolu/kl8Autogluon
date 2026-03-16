#!/usr/bin/env python
# -*- coding: utf-8 -*-
# @Time    : 1/31/26
# @Author  : luoolu
# @Github  : https://luoolu.github.io
# @Software: PyCharm
# @File    : kl8_forecasting.py
#
# v4.0: 增强特征+TFT大模型 (训练优化实验: WQL +53%)
#       新增10个特征: _std/_span/_sum_lag1-2/_sum_diff2/_sum_ma5-10/_sum_std5/_span_ma5/_odd_diff
#       TFT: context_length=128, hidden_dim=64, variable_dim=64
#       DeepAR: context_length=128
#       time_limit: 1800→2400
# v3.0: P0协变量分类修正 — 9个开奖派生特征从known→past_covariates
# v2.0: 加入日期协变量、聚合lag特征、结构特征

import os
import pandas as pd
import numpy as np
from datetime import timedelta
from autogluon.timeseries import TimeSeriesDataFrame, TimeSeriesPredictor


def load_and_preprocess_data(data_path):
    """
    加载数据并处理节假日造成的缺失数据问题。

    v2.0: 新增聚合特征计算(和值、奇偶比、区间分布、连号数、遗漏等),
          用于后续协变量注入。

    关键设计决策：不使用 ffill 填充休市日期。
    原因：ffill 会在春节（~10天）和国庆（~4天）休市期间生成大量
    完全相同的假数据行，导致模型训练质量下降。
    """
    df = pd.read_csv(data_path)
    df['date'] = pd.to_datetime(df['date'])

    # 只保留需要的列：date 和 num_1 到 num_20
    target_cols = [f'num_{i}' for i in range(1, 21)]
    df = df[['date'] + target_cols].copy()

    # 将 num 列转换为数值类型
    for col in target_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce')

    # 丢弃全为 NaN 的行（如有）
    df = df.dropna(subset=target_cols, how='all').reset_index(drop=True)

    # 按日期排序并去重（同一天只保留最后一条）
    df = df.sort_values('date').drop_duplicates(subset='date', keep='last').reset_index(drop=True)

    # === v2.0: 计算聚合特征 ===
    nums_array = df[target_cols].values.astype(int)

    # 和值
    df['_sum'] = nums_array.sum(axis=1)

    # 奇数个数
    df['_odd_count'] = np.sum(nums_array % 2 == 1, axis=1)

    # 区间分布 (1-20, 21-40, 41-60, 61-80)
    for z in range(4):
        lo, hi = z * 20 + 1, (z + 1) * 20
        df[f'_zone_{z+1}'] = np.sum((nums_array >= lo) & (nums_array <= hi), axis=1)

    # 连号组数
    def count_consecutive(row_nums):
        s = sorted(row_nums)
        return sum(1 for i in range(len(s) - 1) if s[i + 1] - s[i] == 1)
    df['_consec'] = [count_consecutive(nums_array[i]) for i in range(len(nums_array))]

    # 尾号分布熵 (衡量尾号均匀程度)
    def tail_entropy(row_nums):
        tails = [n % 10 for n in row_nums]
        from collections import Counter
        freq = Counter(tails)
        total = sum(freq.values())
        ent = -sum((f / total) * np.log2(f / total + 1e-10) for f in freq.values())
        return ent
    df['_tail_entropy'] = [tail_entropy(nums_array[i]) for i in range(len(nums_array))]

    # 日期特征 (映射到0-6整数以便回归)
    df['_day_of_week'] = df['date'].dt.dayofweek  # 0=Monday .. 6=Sunday

    # 距上期的真实天数间隔 (捕获休市后的变化)
    df['_day_gap'] = df['date'].diff().dt.days.fillna(1).astype(int).clip(1, 15)

    # 和值的lag-1差分
    df['_sum_diff'] = df['_sum'].diff().fillna(0)

    # v4.0: 增强特征 (训练优化实验验证: WQL +53%)
    df['_std'] = nums_array.std(axis=1)  # 号码标准差 (FI=0.075, 最强)
    df['_span'] = nums_array[:, -1] - nums_array[:, 0]  # num_20 - num_1 (FI=0.052)
    df['_sum_lag1'] = df['_sum'].shift(1).fillna(df['_sum'].mean())  # 和值lag-1
    df['_sum_lag2'] = df['_sum'].shift(2).fillna(df['_sum'].mean())  # 和值lag-2 (FI=0.038)
    df['_sum_diff2'] = df['_sum'].diff().diff().fillna(0)  # 和值二阶差分
    df['_sum_ma5'] = df['_sum'].rolling(5, min_periods=1).mean()  # 和值5期均线
    df['_sum_ma10'] = df['_sum'].rolling(10, min_periods=1).mean()  # 和值10期均线
    df['_sum_std5'] = df['_sum'].rolling(5, min_periods=1).std().fillna(0)  # 和值5期波动
    df['_span_ma5'] = df['_span'].rolling(5, min_periods=1).mean()  # 跨度5期均线
    df['_odd_diff'] = df['_odd_count'].diff().fillna(0)  # 奇数变化

    # 不填充休市日期——直接用实际开奖日作为时间索引
    base_date = pd.Timestamp('2000-01-01')
    df['_ts_index'] = [base_date + pd.Timedelta(days=i) for i in range(len(df))]

    # 诊断信息
    date_gaps = df['date'].diff().dt.days
    big_gaps = date_gaps[date_gaps > 2]
    if len(big_gaps) > 0:
        print(f"  检测到 {len(big_gaps)} 个休市间隔（>2天），最大间隔 {int(big_gaps.max())} 天")
        print(f"  使用期号索引（不填充假数据），共 {len(df)} 期实际数据")

    # v2.0 特征统计
    feat_cols = [c for c in df.columns if c.startswith('_') and c not in ('_ts_index',)]
    print(f"  聚合特征: {len(feat_cols)} 个 → {feat_cols}")

    return df, target_cols


def prepare_timeseries_data(df, target_cols):
    """
    准备 AutoGluon 时间序列数据格式 (v2.0)

    将宽格式转换为长格式（每个目标列作为一个独立的时间序列）。
    同时注入聚合特征作为 past_covariates (static_features 或 known_covariates)。
    AutoGluon TimeSeries 的 known_covariates 需要未来值也可用,
    而我们的聚合特征只有历史值, 所以作为额外列直接加入 DataFrame,
    让支持协变量的模型(如 TFT, DeepAR)自动利用。
    """
    # 聚合特征列 (所有 _ 开头的非索引列)
    # v4.0: 21个协变量 (增强特征, 训练优化实验验证WQL+53%)
    cov_cols = ['_sum', '_odd_count', '_zone_1', '_zone_2', '_zone_3', '_zone_4',
                '_consec', '_tail_entropy', '_day_of_week', '_day_gap', '_sum_diff',
                '_std', '_span', '_sum_lag1', '_sum_lag2', '_sum_diff2',
                '_sum_ma5', '_sum_ma10', '_sum_std5', '_span_ma5', '_odd_diff']

    records = []
    for col in target_cols:
        for _, row in df.iterrows():
            rec = {
                'item_id': col,
                'timestamp': row['_ts_index'],
                'target': row[col],
            }
            # 将聚合特征作为额外列
            for cv in cov_cols:
                if cv in df.columns:
                    rec[cv] = row[cv]
            records.append(rec)

    ts_df = pd.DataFrame(records)
    ts_df = ts_df.sort_values(['item_id', 'timestamp']).reset_index(drop=True)

    # 确保特征列为 float
    for cv in cov_cols:
        if cv in ts_df.columns:
            ts_df[cv] = ts_df[cv].astype(float)

    return TimeSeriesDataFrame.from_data_frame(
        ts_df,
        id_column='item_id',
        timestamp_column='timestamp'
    )


def prepare_known_covariates_future(df, target_cols, prediction_length=1):
    """
    为预测期准备 known_covariates (仅真正可提前知道的特征)。

    v3.0 修正: 只有 _day_of_week 和 _day_gap 是真正可提前知道的。
    其余 9 个特征(_sum, _odd_count, _zone_1-4, _consec, _tail_entropy, _sum_diff)
    都是从开奖结果派生的, 不可能提前知道, 已改为 past_covariates。
    past_covariates 不需要提供未来值, AutoGluon 自动从训练数据中处理。
    """
    last_row = df.iloc[-1]
    last_ts = last_row['_ts_index']
    last_date = last_row['date']

    # v3.0: 只有这2个特征是真正的 known_covariates
    known_cov_cols = ['_day_of_week', '_day_gap']

    records = []
    for step in range(1, prediction_length + 1):
        future_ts = last_ts + pd.Timedelta(days=step)
        future_date = last_date + timedelta(days=step)

        for col in target_cols:
            rec = {
                'item_id': col,
                'timestamp': future_ts,
            }
            # day_of_week 可以精确推算
            rec['_day_of_week'] = float(future_date.weekday())
            # day_gap: 假设正常间隔1天
            rec['_day_gap'] = 1.0
            records.append(rec)

    future_df = pd.DataFrame(records)
    future_df = future_df.sort_values(['item_id', 'timestamp']).reset_index(drop=True)

    return TimeSeriesDataFrame.from_data_frame(
        future_df,
        id_column='item_id',
        timestamp_column='timestamp'
    )


def run_forecasting(data_path, output_base_dir, preset='high_quality', prediction_length=1):
    """
    运行时间序列预测 (v2.0 — 含协变量)
    """
    print("=" * 60)
    print("开始 KL8 时间序列预测 v2.0 (含协变量+特征工程)")
    print("=" * 60)

    # 加载和预处理数据
    print("\n[1/5] 加载和预处理数据...")
    df, target_cols = load_and_preprocess_data(data_path)
    print(f"数据范围: {df['date'].min()} 到 {df['date'].max()}")
    print(f"实际开奖期数: {len(df)}")

    # 计算预测日期（基于真实日期，而非合成索引）
    last_real_date = df['date'].max()
    forecast_date = last_real_date + timedelta(days=1)
    print(f"预测日期: {forecast_date.strftime('%Y-%m-%d')}")

    # 准备时间序列数据
    print("\n[2/5] 准备时间序列数据 (含协变量)...")
    ts_data = prepare_timeseries_data(df, target_cols)
    print(f"时间序列数量: {len(target_cols)}")
    extra_cols = [c for c in ts_data.columns if c not in ('target',)]
    print(f"协变量列: {extra_cols}")

    # 准备未来协变量
    # v3.0 修正: 只有 _day_of_week 和 _day_gap 是真正可提前知道的 known_covariates
    # 其余 9 个特征(_sum, _odd_count 等)是从开奖结果派生的 past_covariates
    # AutoGluon 会自动将 TimeSeriesDataFrame 中未列入 known_covariates_names 的
    # 非 target 列识别为 past_covariates, 无需额外声明
    print("\n[3/5] 准备未来协变量...")
    known_covariates_names = ['_day_of_week', '_day_gap']
    past_covariates_info = ['_sum', '_odd_count', '_zone_1', '_zone_2', '_zone_3',
                            '_zone_4', '_consec', '_tail_entropy', '_sum_diff',
                            '_std', '_span', '_sum_lag1', '_sum_lag2', '_sum_diff2',
                            '_sum_ma5', '_sum_ma10', '_sum_std5', '_span_ma5', '_odd_diff']
    print(f"  known_covariates (可提前知道): {known_covariates_names}")
    print(f"  past_covariates (自动识别): {past_covariates_info}")
    future_cov = prepare_known_covariates_future(df, target_cols, prediction_length)
    print(f"未来协变量形状: {future_cov.shape}")

    # 创建输出目录
    output_dir = os.path.join(output_base_dir, forecast_date.strftime('%Y-%m-%d'))
    os.makedirs(output_dir, exist_ok=True)
    print(f"输出目录: {output_dir}")

    # 训练模型
    print(f"\n[4/5] 训练 AutoGluon 模型 (preset: {preset})...")
    predictor = TimeSeriesPredictor(
        prediction_length=prediction_length,
        path=os.path.join(output_dir, 'ag_models'),
        target='target',
        eval_metric='WQL',
        quantile_levels=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
        known_covariates_names=known_covariates_names,
    )

    # v4.0: TFT大模型 + DeepAR context128 (训练优化实验验证WQL+53%)
    predictor.fit(
        train_data=ts_data,
        time_limit=2400,
        num_val_windows=2,
        excluded_model_types=['AutoETS', 'DynamicOptimizedTheta'],
        hyperparameters={
            'SeasonalNaive': {},
            'RecursiveTabular': {},
            'DirectTabular': {},
            'TemporalFusionTransformer': {
                'context_length': 128,
                'hidden_dim': 64,
                'variable_dim': 64,
            },
            'DeepAR': {'context_length': 128},
            'Chronos2': [
                {},
                {'ag_args': {'name_suffix': 'SmallFineTuned'},
                 'model_path': 'autogluon/chronos-2-small',
                 'fine_tune': True, 'eval_during_fine_tune': True},
            ],
            'Chronos': {
                'ag_args': {'name_suffix': 'WithRegressor'},
                'model_path': 'bolt_small',
                'target_scaler': 'standard',
                'covariate_regressor': {'model_name': 'CAT',
                                        'model_hyperparameters': {'iterations': 1000}},
            },
        },
    )

    # 获取预测结果
    print("\n[5/5] 生成预测结果...")
    predictions = predictor.predict(ts_data, known_covariates=future_cov)

    # 获取模型排行榜
    leaderboard = predictor.leaderboard(ts_data)
    print("\n模型排行榜:")
    print(leaderboard)

    # v3.0 P1: Feature Importance分析
    print("\n[5.5/5] 特征重要性分析...")
    try:
        importance = predictor.feature_importance(ts_data, num_iterations=3)
        print("\n特征重要性 (permutation-based):")
        print(importance.to_string())
        # 保存到文件
        importance_path = os.path.join(output_dir, 'feature_importance.csv')
        importance.to_csv(importance_path)
        print(f"  Saved: {importance_path}")
    except Exception as e:
        print(f"  feature_importance 跳过 (可能不支持): {e}")

    # 保存预测结果
    save_predictions(predictions, predictor, forecast_date, output_dir,
                     target_cols, preset, ts_data, future_cov)

    print("\n" + "=" * 60)
    print("预测完成!")
    print("=" * 60)

    return predictions, predictor


def save_predictions(predictions, predictor, forecast_date, output_dir,
                     target_cols, preset, ts_data, future_cov=None):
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
            predict_kwargs = {'data': ts_data, 'model': model_name}
            if future_cov is not None:
                predict_kwargs['known_covariates'] = future_cov
            model_predictions = predictor.predict(**predict_kwargs)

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
