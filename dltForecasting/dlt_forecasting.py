#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
大乐透 (DLT) 时间序列预测 v1.0

结构: 前区5个号码(1-35) + 后区2个号码(1-12)
时间轴: 使用期号序号（非日期），因为开奖非每日（周一/三/六）
模型: AutoGluon TimeSeries，前区和后区分开训练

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
    加载大乐透数据并计算聚合特征。

    前区: front_1..front_5 (1-35)
    后区: back_1..back_2 (1-12)
    时间轴: 期号序号（等间隔伪时间戳）
    """
    df = pd.read_csv(data_path)
    df["date"] = pd.to_datetime(df["date"])

    front_cols = [f"front_{i}" for i in range(1, 6)]
    back_cols = [f"back_{i}" for i in range(1, 3)]

    for col in front_cols + back_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=front_cols + back_cols, how="all").reset_index(drop=True)
    df = (
        df.sort_values("date")
        .drop_duplicates(subset="issue", keep="last")
        .reset_index(drop=True)
    )

    # === 前区聚合特征 ===
    front_array = df[front_cols].values.astype(int)

    df["_front_sum"] = front_array.sum(axis=1)
    df["_front_odd_count"] = np.sum(front_array % 2 == 1, axis=1)

    # 前区分区 (1-17, 18-35)
    df["_front_zone_1"] = np.sum((front_array >= 1) & (front_array <= 17), axis=1)
    df["_front_zone_2"] = np.sum((front_array >= 18) & (front_array <= 35), axis=1)

    # 前区连号组数
    def count_consecutive(row_nums):
        s = sorted(row_nums)
        return sum(1 for i in range(len(s) - 1) if s[i + 1] - s[i] == 1)

    df["_front_consec"] = [
        count_consecutive(front_array[i]) for i in range(len(front_array))
    ]

    # 前区尾号分布熵
    def tail_entropy(row_nums):
        from collections import Counter

        tails = [n % 10 for n in row_nums]
        freq = Counter(tails)
        total = sum(freq.values())
        return -sum((f / total) * np.log2(f / total + 1e-10) for f in freq.values())

    df["_front_tail_entropy"] = [
        tail_entropy(front_array[i]) for i in range(len(front_array))
    ]

    # === 后区聚合特征 ===
    back_array = df[back_cols].values.astype(int)
    df["_back_sum"] = back_array.sum(axis=1)
    df["_back_odd_count"] = np.sum(back_array % 2 == 1, axis=1)
    df["_back_diff"] = np.abs(back_array[:, 1] - back_array[:, 0])

    # === 通用特征 ===
    df["_day_of_week"] = df["date"].dt.dayofweek
    df["_day_gap"] = df["date"].diff().dt.days.fillna(1).astype(int).clip(1, 15)
    df["_front_sum_diff"] = df["_front_sum"].diff().fillna(0)

    # 期号序号作为时间轴（等间隔）
    base_date = pd.Timestamp("2000-01-01")
    df["_ts_index"] = [base_date + pd.Timedelta(days=i) for i in range(len(df))]

    # 诊断信息
    date_gaps = df["date"].diff().dt.days
    big_gaps = date_gaps[date_gaps > 4]
    if len(big_gaps) > 0:
        print(
            f"  检测到 {len(big_gaps)} 个大间隔（>4天），最大间隔 {int(big_gaps.max())} 天"
        )
    print(f"  使用期号索引，共 {len(df)} 期实际数据")

    feat_cols = [c for c in df.columns if c.startswith("_") and c != "_ts_index"]
    print(f"  聚合特征: {len(feat_cols)} 个 → {feat_cols}")

    return df, front_cols, back_cols


# ── 时间序列准备 ──────────────────────────────────────────


def prepare_timeseries_data(
    df: pd.DataFrame,
    target_cols: list[str],
    cov_cols: list[str],
) -> TimeSeriesDataFrame:
    """
    准备 AutoGluon 时间序列数据格式（向量化版本）。
    每个目标列作为一个独立时间序列。
    使用 pd.melt 替代 iterrows，性能提升 ~100x。
    """
    existing_cov_cols = [c for c in cov_cols if c in df.columns]

    # Wide → Long: melt target columns, keep covariates via merge
    ts_df = pd.melt(
        df[["_ts_index"] + target_cols],
        id_vars=["_ts_index"],
        value_vars=target_cols,
        var_name="item_id",
        value_name="target",
    ).rename(columns={"_ts_index": "timestamp"})

    # Attach covariate columns by joining on timestamp
    if existing_cov_cols:
        cov_df = df[["_ts_index"] + existing_cov_cols].rename(
            columns={"_ts_index": "timestamp"}
        )
        ts_df = ts_df.merge(cov_df, on="timestamp", how="left")

    ts_df = ts_df.sort_values(["item_id", "timestamp"]).reset_index(drop=True)

    for cv in existing_cov_cols:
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
                "_day_gap": 2.0,  # 大乐透通常间隔2-3天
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

    # Feature importance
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
    predictions_front,
    predictions_back,
    predictor_front,
    predictor_back,
    forecast_date,
    output_dir,
    front_cols,
    back_cols,
    preset,
    ts_front,
    ts_back,
    future_cov_front,
    future_cov_back,
):
    """保存前区+后区预测结果"""
    timestamp = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")
    results = []

    # 收集前区 + 后区的预测
    for zone_name, predictor, preds, target_cols, ts_data, future_cov, col_prefix in [
        (
            "front",
            predictor_front,
            predictions_front,
            front_cols,
            ts_front,
            future_cov_front,
            "front",
        ),
        (
            "back",
            predictor_back,
            predictions_back,
            back_cols,
            ts_back,
            future_cov_back,
            "back",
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

    # 保存
    output_file = os.path.join(output_dir, "predictions.csv")
    result_df.to_csv(output_file, index=False)
    print(f"\n预测结果已保存到: {output_file}")

    # 保存详细版本（ensemble）
    detailed_front = (
        predictions_front.to_frame()
        if hasattr(predictions_front, "to_frame")
        else predictions_front
    )
    detailed_back = (
        predictions_back.to_frame()
        if hasattr(predictions_back, "to_frame")
        else predictions_back
    )

    detailed_front_path = os.path.join(output_dir, "predictions_detailed_front.csv")
    detailed_back_path = os.path.join(output_dir, "predictions_detailed_back.csv")
    detailed_front.to_csv(detailed_front_path)
    detailed_back.to_csv(detailed_back_path)
    print(f"详细预测(前区): {detailed_front_path}")
    print(f"详细预测(后区): {detailed_back_path}")

    return result_df


# ── 主流程 ────────────────────────────────────────────────


def run_forecasting(data_path, output_base_dir, preset="high_quality"):
    """运行大乐透时间序列预测"""
    print("=" * 60)
    print("开始 大乐透(DLT) 时间序列预测 v1.0")
    print("=" * 60)

    # 加载数据
    print("\n[1/6] 加载和预处理数据...")
    df, front_cols, back_cols = load_and_preprocess_data(data_path)
    print(f"数据范围: {df['date'].min()} ~ {df['date'].max()}")
    print(f"实际开奖期数: {len(df)}")

    last_real_date = df["date"].max()
    forecast_date = last_real_date + timedelta(days=1)
    # 找下一个开奖日 (周一=0, 周三=2, 周六=5)
    draw_days = {0, 2, 5}
    while forecast_date.weekday() not in draw_days:
        forecast_date += timedelta(days=1)
    forecast_date_str = forecast_date.strftime("%Y-%m-%d")
    print(f"预测目标日期: {forecast_date_str}")

    output_dir = os.path.join(output_base_dir, forecast_date_str)
    os.makedirs(output_dir, exist_ok=True)

    # 协变量定义
    known_cov_names = ["_day_of_week", "_day_gap"]
    front_past_covs = [
        "_front_sum",
        "_front_odd_count",
        "_front_zone_1",
        "_front_zone_2",
        "_front_consec",
        "_front_tail_entropy",
        "_front_sum_diff",
    ]
    back_past_covs = ["_back_sum", "_back_odd_count", "_back_diff"]
    front_all_covs = known_cov_names + front_past_covs
    back_all_covs = known_cov_names + back_past_covs

    # 前区时间序列
    print("\n[2/6] 准备前区时间序列 (5个序列, 1-35)...")
    ts_front = prepare_timeseries_data(df, front_cols, front_all_covs)
    future_cov_front = prepare_known_covariates_future(df, front_cols, known_cov_names)
    print(f"前区时间序列形状: {ts_front.shape}")

    # 后区时间序列
    print("\n[3/6] 准备后区时间序列 (2个序列, 1-12)...")
    ts_back = prepare_timeseries_data(df, back_cols, back_all_covs)
    future_cov_back = prepare_known_covariates_future(df, back_cols, known_cov_names)
    print(f"后区时间序列形状: {ts_back.shape}")

    # 训练前区模型
    print(f"\n[4/6] 训练前区模型 (preset: {preset}, time_limit: 1800s)...")
    predictions_front, predictor_front = train_and_predict(
        ts_front,
        future_cov_front,
        output_dir,
        "front",
        known_cov_names,
        time_limit=1800,
        preset=preset,
    )

    # 训练后区模型
    print(f"\n[5/6] 训练后区模型 (preset: {preset}, time_limit: 600s)...")
    predictions_back, predictor_back = train_and_predict(
        ts_back,
        future_cov_back,
        output_dir,
        "back",
        known_cov_names,
        time_limit=600,
        preset=preset,
    )

    # 保存结果
    print("\n[6/6] 保存预测结果...")
    save_predictions(
        predictions_front,
        predictions_back,
        predictor_front,
        predictor_back,
        forecast_date_str,
        output_dir,
        front_cols,
        back_cols,
        preset,
        ts_front,
        ts_back,
        future_cov_front,
        future_cov_back,
    )

    print("\n" + "=" * 60)
    print("大乐透预测完成!")
    print(f"输出目录: {output_dir}")
    print("=" * 60)

    return predictions_front, predictions_back


def main():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_path = os.path.join(base_dir, "Data", "dlt_data.csv")
    output_base_dir = os.path.join(base_dir, "Forecasted", "dlt")
    run_forecasting(data_path, output_base_dir, preset="high_quality")


if __name__ == "__main__":
    main()
