#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
双色球 (SSQ) 时间序列预测 v1.0

结构: 红球6个号码(1-33) + 蓝球1个号码(1-16)
时间轴: 使用期号序号（非日期），因为开奖非每日（周二/四/日）
模型: AutoGluon TimeSeries，红球和蓝球分开训练

参照 kl8Forecasting/kl8_forecasting.py v3.0 架构
"""

import os
import pandas as pd
import numpy as np
from datetime import timedelta
from autogluon.timeseries import TimeSeriesDataFrame, TimeSeriesPredictor


# ── 数据加载与预处理 ──────────────────────────────────────


def load_and_preprocess_data(data_path):
    """
    加载双色球数据并计算聚合特征。

    红球: red_1..red_6 (1-33)
    蓝球: blue_1 (1-16)
    时间轴: 期号序号（等间隔伪时间戳）
    """
    df = pd.read_csv(data_path)
    df["date"] = pd.to_datetime(df["date"])

    red_cols = [f"red_{i}" for i in range(1, 7)]
    blue_cols = ["blue_1"]

    for col in red_cols + blue_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=red_cols + blue_cols, how="all").reset_index(drop=True)
    df = (
        df.sort_values("date")
        .drop_duplicates(subset="issue", keep="last")
        .reset_index(drop=True)
    )

    # === 红球聚合特征 ===
    red_array = df[red_cols].values.astype(int)

    df["_red_sum"] = red_array.sum(axis=1)
    df["_red_odd_count"] = np.sum(red_array % 2 == 1, axis=1)

    # 红球分区 (1-11, 12-22, 23-33)
    df["_red_zone_1"] = np.sum((red_array >= 1) & (red_array <= 11), axis=1)
    df["_red_zone_2"] = np.sum((red_array >= 12) & (red_array <= 22), axis=1)
    df["_red_zone_3"] = np.sum((red_array >= 23) & (red_array <= 33), axis=1)

    # 红球连号组数
    def count_consecutive(row_nums):
        s = sorted(row_nums)
        return sum(1 for i in range(len(s) - 1) if s[i + 1] - s[i] == 1)

    df["_red_consec"] = [count_consecutive(red_array[i]) for i in range(len(red_array))]

    # 红球尾号分布熵
    def tail_entropy(row_nums):
        from collections import Counter

        tails = [n % 10 for n in row_nums]
        freq = Counter(tails)
        total = sum(freq.values())
        return -sum((f / total) * np.log2(f / total + 1e-10) for f in freq.values())

    df["_red_tail_entropy"] = [
        tail_entropy(red_array[i]) for i in range(len(red_array))
    ]

    # === 蓝球特征 ===
    blue_array = df[blue_cols].values.astype(int).flatten()
    df["_blue_odd"] = (blue_array % 2).astype(int)
    df["_blue_zone"] = (blue_array > 8).astype(int)  # 0=小(1-8), 1=大(9-16)

    # === 通用特征 ===
    df["_day_of_week"] = df["date"].dt.dayofweek
    df["_day_gap"] = df["date"].diff().dt.days.fillna(1).astype(int).clip(1, 15)
    df["_red_sum_diff"] = df["_red_sum"].diff().fillna(0)

    # 期号序号作为时间轴
    base_date = pd.Timestamp("2000-01-01")
    df["_ts_index"] = [base_date + pd.Timedelta(days=i) for i in range(len(df))]

    # 诊断
    date_gaps = df["date"].diff().dt.days
    big_gaps = date_gaps[date_gaps > 4]
    if len(big_gaps) > 0:
        print(
            f"  检测到 {len(big_gaps)} 个大间隔（>4天），最大间隔 {int(big_gaps.max())} 天"
        )
    print(f"  使用期号索引，共 {len(df)} 期实际数据")

    feat_cols = [c for c in df.columns if c.startswith("_") and c != "_ts_index"]
    print(f"  聚合特征: {len(feat_cols)} 个 → {feat_cols}")

    return df, red_cols, blue_cols


# ── 时间序列准备 ──────────────────────────────────────────


def prepare_timeseries_data(
    df: pd.DataFrame,
    target_cols: list[str],
    cov_cols: list[str],
) -> TimeSeriesDataFrame:
    """准备 AutoGluon 时间序列数据格式（pd.melt 向量化版）"""
    existing_covs = [cv for cv in cov_cols if cv in df.columns]

    id_vars = ["_ts_index"] + existing_covs
    ts_df = pd.melt(
        df,
        id_vars=id_vars,
        value_vars=target_cols,
        var_name="item_id",
        value_name="target",
    )
    ts_df = ts_df.rename(columns={"_ts_index": "timestamp"})
    ts_df = ts_df.sort_values(["item_id", "timestamp"]).reset_index(drop=True)

    for cv in existing_covs:
        ts_df[cv] = ts_df[cv].astype(float)

    return TimeSeriesDataFrame.from_data_frame(
        ts_df, id_column="item_id", timestamp_column="timestamp"
    )


def prepare_known_covariates_future(
    df, target_cols, known_cov_cols, prediction_length=1
):
    """为预测期准备 known_covariates"""
    last_row = df.iloc[-1]
    last_ts = last_row["_ts_index"]
    last_date = last_row["date"]

    records = []
    for step in range(1, prediction_length + 1):
        future_ts = last_ts + pd.Timedelta(days=step)
        future_date = last_date + timedelta(days=step)

        for col in target_cols:
            rec = {
                "item_id": col,
                "timestamp": future_ts,
                "_day_of_week": float(future_date.weekday()),
                "_day_gap": 2.0,  # 双色球通常间隔2-3天
            }
            records.append(rec)

    future_df = pd.DataFrame(records)
    future_df = future_df.sort_values(["item_id", "timestamp"]).reset_index(drop=True)

    return TimeSeriesDataFrame.from_data_frame(
        future_df, id_column="item_id", timestamp_column="timestamp"
    )


# ── 训练与预测 ────────────────────────────────────────────


def train_and_predict(
    ts_data,
    future_cov,
    output_dir,
    zone_name,
    known_cov_names,
    time_limit=1800,
    preset="high_quality",
):
    """训练模型并生成预测"""
    predictor = TimeSeriesPredictor(
        prediction_length=1,
        path=os.path.join(output_dir, f"ag_models_{zone_name}"),
        target="target",
        eval_metric="SQL",  # E140: 同 kl8 —— 每个位置在号池里各占 1 槽位, 理应等权;
        # WQL 汇总原始 pinball loss, 尺度大的位置权重偏高。SQL 按各序列自身
        # lag-1 绝对误差归一, 接近等权, 且覆盖整个分位扇面。
        eval_metric_seasonal_period=1,  # 开奖序列无周期性 (合成日索引会让默认季节性=7)
        quantile_levels=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
        known_covariates_names=known_cov_names,
    )

    predictor.fit(
        train_data=ts_data,
        presets=preset,
        time_limit=time_limit,
        num_val_windows=2,
        # E96 (2026-05-04): 与 kl8 同步, 启用 high_quality 全部默认模型 (含 AutoETS / DynamicOptimizedTheta).
    )

    predictions = predictor.predict(ts_data, known_covariates=future_cov)

    leaderboard = predictor.leaderboard(ts_data)
    print(f"\n{zone_name} 模型排行榜:")
    print(leaderboard)

    try:
        importance = predictor.feature_importance(ts_data, num_iterations=3)
        print(f"\n{zone_name} 特征重要性:")
        print(importance.to_string())
        importance.to_csv(
            os.path.join(output_dir, f"feature_importance_{zone_name}.csv")
        )
    except Exception as e:
        print(f"  feature_importance 跳过: {e}")

    return predictions, predictor


def save_predictions(
    predictions_red,
    predictions_blue,
    predictor_red,
    predictor_blue,
    forecast_date,
    output_dir,
    red_cols,
    blue_cols,
    preset,
    ts_red,
    ts_blue,
    future_cov_red,
    future_cov_blue,
):
    """保存红球+蓝球预测结果"""
    timestamp = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")
    results = []

    for zone_name, predictor, preds, target_cols, ts_data, future_cov, col_prefix in [
        (
            "red",
            predictor_red,
            predictions_red,
            red_cols,
            ts_red,
            future_cov_red,
            "red",
        ),
        (
            "blue",
            predictor_blue,
            predictions_blue,
            blue_cols,
            ts_blue,
            future_cov_blue,
            "blue",
        ),
    ]:
        leaderboard = predictor.leaderboard()
        model_names = leaderboard["model"].tolist()

        for model_name in model_names:
            try:
                predict_kwargs = {"data": ts_data, "model": model_name}
                if future_cov is not None:
                    predict_kwargs["known_covariates"] = future_cov
                model_predictions = predictor.predict(**predict_kwargs)

                for quantile_col in model_predictions.columns:
                    row_data = {
                        "zone": zone_name,
                        "model": model_name,
                        "preset": preset,
                        "timestamp": timestamp,
                        "quantile": quantile_col,
                    }
                    for i, tc in enumerate(target_cols, 1):
                        try:
                            value = model_predictions.loc[tc, quantile_col].values[0]
                            row_data[f"{col_prefix}_{i}"] = round(value)
                        except (KeyError, IndexError):
                            row_data[f"{col_prefix}_{i}"] = np.nan
                    results.append(row_data)
            except Exception as e:
                print(f"警告: 无法获取模型 {model_name} ({zone_name}) 的预测: {e}")

    result_df = pd.DataFrame(results)
    output_file = os.path.join(output_dir, "predictions.csv")
    result_df.to_csv(output_file, index=False)
    print(f"\n预测结果已保存到: {output_file}")

    # 详细版本
    detailed_red = (
        predictions_red.to_frame()
        if hasattr(predictions_red, "to_frame")
        else predictions_red
    )
    detailed_blue = (
        predictions_blue.to_frame()
        if hasattr(predictions_blue, "to_frame")
        else predictions_blue
    )

    detailed_red.to_csv(os.path.join(output_dir, "predictions_detailed_red.csv"))
    detailed_blue.to_csv(os.path.join(output_dir, "predictions_detailed_blue.csv"))
    print("详细预测已保存")

    return result_df


# ── 主流程 ────────────────────────────────────────────────


def run_forecasting(data_path, output_base_dir, preset="high_quality"):
    """运行双色球时间序列预测"""
    print("=" * 60)
    print("开始 双色球(SSQ) 时间序列预测 v1.0")
    print("=" * 60)

    print("\n[1/6] 加载和预处理数据...")
    df, red_cols, blue_cols = load_and_preprocess_data(data_path)
    print(f"数据范围: {df['date'].min()} ~ {df['date'].max()}")
    print(f"实际开奖期数: {len(df)}")

    last_real_date = df["date"].max()
    forecast_date = last_real_date + timedelta(days=1)
    # 找下一个开奖日 (周二=1, 周四=3, 周日=6)
    draw_days = {1, 3, 6}
    while forecast_date.weekday() not in draw_days:
        forecast_date += timedelta(days=1)
    forecast_date_str = forecast_date.strftime("%Y-%m-%d")
    print(f"预测目标日期: {forecast_date_str}")

    output_dir = os.path.join(output_base_dir, forecast_date_str)
    os.makedirs(output_dir, exist_ok=True)

    # 协变量
    known_cov_names = ["_day_of_week", "_day_gap"]
    red_past_covs = [
        "_red_sum",
        "_red_odd_count",
        "_red_zone_1",
        "_red_zone_2",
        "_red_zone_3",
        "_red_consec",
        "_red_tail_entropy",
        "_red_sum_diff",
    ]
    blue_past_covs = ["_blue_odd", "_blue_zone"]
    red_all_covs = known_cov_names + red_past_covs
    blue_all_covs = known_cov_names + blue_past_covs

    # 红球时间序列
    print("\n[2/6] 准备红球时间序列 (6个序列, 1-33)...")
    ts_red = prepare_timeseries_data(df, red_cols, red_all_covs)
    future_cov_red = prepare_known_covariates_future(df, red_cols, known_cov_names)
    print(f"红球时间序列形状: {ts_red.shape}")

    # 蓝球时间序列
    print("\n[3/6] 准备蓝球时间序列 (1个序列, 1-16)...")
    ts_blue = prepare_timeseries_data(df, blue_cols, blue_all_covs)
    future_cov_blue = prepare_known_covariates_future(df, blue_cols, known_cov_names)
    print(f"蓝球时间序列形状: {ts_blue.shape}")

    # 训练红球模型
    print(f"\n[4/6] 训练红球模型 (preset: {preset}, time_limit: 1800s)...")
    predictions_red, predictor_red = train_and_predict(
        ts_red,
        future_cov_red,
        output_dir,
        "red",
        known_cov_names,
        time_limit=1800,
        preset=preset,
    )

    # 训练蓝球模型
    print(f"\n[5/6] 训练蓝球模型 (preset: {preset}, time_limit: 300s)...")
    predictions_blue, predictor_blue = train_and_predict(
        ts_blue,
        future_cov_blue,
        output_dir,
        "blue",
        known_cov_names,
        time_limit=300,
        preset=preset,
    )

    # 保存结果
    print("\n[6/6] 保存预测结果...")
    save_predictions(
        predictions_red,
        predictions_blue,
        predictor_red,
        predictor_blue,
        forecast_date_str,
        output_dir,
        red_cols,
        blue_cols,
        preset,
        ts_red,
        ts_blue,
        future_cov_red,
        future_cov_blue,
    )

    print("\n" + "=" * 60)
    print("双色球预测完成!")
    print(f"输出目录: {output_dir}")
    print("=" * 60)

    return predictions_red, predictions_blue


def main():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_path = os.path.join(base_dir, "Data", "ssq_data.csv")
    output_base_dir = os.path.join(base_dir, "Forecasted", "ssq")
    run_forecasting(data_path, output_base_dir, preset="high_quality")


if __name__ == "__main__":
    main()
