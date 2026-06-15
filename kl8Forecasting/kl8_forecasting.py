#!/usr/bin/env python
# -*- coding: utf-8 -*-
# @Time    : 1/31/26
# @Author  : luoolu
# @Github  : https://luoolu.github.io
# @Software: PyCharm
# @File    : kl8_forecasting.py
#
# v3.0: P0协变量分类修正 — 9个开奖派生特征从known→past_covariates
#       P1新增 feature_importance() 输出
#       仅 _day_of_week + _day_gap 保留为 known_covariates
# v2.0: 加入日期协变量、聚合lag特征、结构特征
#       优化数据准备流程，支持 known_covariates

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
    df["date"] = pd.to_datetime(df["date"])

    # 只保留需要的列：issue/date 和 num_1 到 num_20
    target_cols = [f"num_{i}" for i in range(1, 21)]
    df = df[["issue", "date"] + target_cols].copy()
    df["issue"] = pd.to_numeric(df["issue"], errors="coerce").astype("Int64")

    # 将 num 列转换为数值类型
    for col in target_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # 丢弃全为 NaN 的行（如有）
    df = df.dropna(subset=target_cols, how="all").reset_index(drop=True)

    # 按期号排序并去重（同一期只保留最后一条）
    df = (
        df.sort_values("issue")
        .drop_duplicates(subset="issue", keep="last")
        .reset_index(drop=True)
    )

    # === v2.0: 计算聚合特征 ===
    nums_array = df[target_cols].values.astype(int)

    # 和值
    df["_sum"] = nums_array.sum(axis=1)

    # 奇数个数
    df["_odd_count"] = np.sum(nums_array % 2 == 1, axis=1)

    # 区间分布 (1-20, 21-40, 41-60, 61-80)
    for z in range(4):
        lo, hi = z * 20 + 1, (z + 1) * 20
        df[f"_zone_{z + 1}"] = np.sum((nums_array >= lo) & (nums_array <= hi), axis=1)

    # 连号组数
    def count_consecutive(row_nums):
        s = sorted(row_nums)
        return sum(1 for i in range(len(s) - 1) if s[i + 1] - s[i] == 1)

    df["_consec"] = [count_consecutive(nums_array[i]) for i in range(len(nums_array))]

    # 尾号分布熵 (衡量尾号均匀程度)
    def tail_entropy(row_nums):
        tails = [n % 10 for n in row_nums]
        from collections import Counter

        freq = Counter(tails)
        total = sum(freq.values())
        ent = -sum((f / total) * np.log2(f / total + 1e-10) for f in freq.values())
        return ent

    df["_tail_entropy"] = [tail_entropy(nums_array[i]) for i in range(len(nums_array))]

    # 日期特征 (映射到0-6整数以便回归)
    df["_day_of_week"] = df["date"].dt.dayofweek  # 0=Monday .. 6=Sunday

    # 距上期的真实天数间隔 (捕获休市后的变化)
    df["_day_gap"] = df["date"].diff().dt.days.fillna(1).astype(int).clip(1, 15)

    # 和值的lag-1差分
    df["_sum_diff"] = df["_sum"].diff().fillna(0)

    # 不填充休市日期——直接用原始期号作为时间索引。
    # AutoGluon 会把整数 timestamp 转成 datetime64[ns]，因此 predictor 显式使用 freq='ns'。
    df["_ts_index"] = df["issue"].astype("int64")

    # 诊断信息
    date_gaps = df["date"].diff().dt.days
    big_gaps = date_gaps[date_gaps > 2]
    if len(big_gaps) > 0:
        print(
            f"  检测到 {len(big_gaps)} 个休市间隔（>2天），最大间隔 {int(big_gaps.max())} 天"
        )
        print(f"  使用原始期号索引（不填充假数据），共 {len(df)} 期实际数据")

    # v2.0 特征统计
    feat_cols = [c for c in df.columns if c.startswith("_") and c not in ("_ts_index",)]
    print(f"  聚合特征: {len(feat_cols)} 个 → {feat_cols}")

    return df, target_cols


def _advance_issue(current_issue, future_date):
    """Advance KL8 issue by one draw, resetting the in-year counter at new year."""
    current_issue = int(current_issue)
    issue_year = current_issue // 1000
    future_year = int(future_date.year)
    if future_year > issue_year:
        return future_year * 1000 + 1
    return current_issue + 1


def prepare_timeseries_data(df, target_cols):
    """
    准备 AutoGluon 时间序列数据格式 (v2.0, v3.1向量化优化)

    将宽格式转换为长格式（每个目标列作为一个独立的时间序列）。
    同时注入聚合特征作为 past_covariates。

    v3.1: 使用 pd.melt 替代 iterrows 三层循环, 提速10-100x。
    """
    # 聚合特征列
    cov_cols = [
        "_sum",
        "_odd_count",
        "_zone_1",
        "_zone_2",
        "_zone_3",
        "_zone_4",
        "_consec",
        "_tail_entropy",
        "_day_of_week",
        "_day_gap",
        "_sum_diff",
    ]
    cov_cols_present = [c for c in cov_cols if c in df.columns]

    # 向量化: pd.melt 一次性将所有 target_cols 从宽转长
    id_vars = ["_ts_index"] + cov_cols_present
    ts_df = df[id_vars + target_cols].melt(
        id_vars=id_vars,
        value_vars=target_cols,
        var_name="item_id",
        value_name="target",
    )
    ts_df = ts_df.rename(columns={"_ts_index": "timestamp"})
    ts_df = ts_df.sort_values(["item_id", "timestamp"]).reset_index(drop=True)

    # 确保特征列为 float
    for cv in cov_cols_present:
        ts_df[cv] = ts_df[cv].astype(float)

    return TimeSeriesDataFrame.from_data_frame(
        ts_df, id_column="item_id", timestamp_column="timestamp"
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
    current_issue = int(last_row["_ts_index"])
    last_date = last_row["date"]

    records = []
    for step in range(1, prediction_length + 1):
        future_date = last_date + timedelta(days=step)
        current_issue = _advance_issue(current_issue, future_date)
        future_ts = current_issue

        for col in target_cols:
            rec = {
                "item_id": col,
                "timestamp": future_ts,
            }
            # day_of_week 可以精确推算
            rec["_day_of_week"] = float(future_date.weekday())
            # day_gap: 计算实际间隔（考虑休市）
            if step == 1:
                ld = last_date.date() if hasattr(last_date, "date") else last_date
                fd = future_date.date() if hasattr(future_date, "date") else future_date
                actual_gap = (fd - ld).days
                rec["_day_gap"] = float(max(1, min(actual_gap, 15)))
            else:
                rec["_day_gap"] = 1.0
            records.append(rec)

    future_df = pd.DataFrame(records)
    future_df = future_df.sort_values(["item_id", "timestamp"]).reset_index(drop=True)

    return TimeSeriesDataFrame.from_data_frame(
        future_df, id_column="item_id", timestamp_column="timestamp"
    )


def run_forecasting(
    data_path, output_base_dir, preset="high_quality", prediction_length=1
):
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
    last_real_date = df["date"].max()
    forecast_date = last_real_date + timedelta(days=1)
    print(f"预测日期: {forecast_date.strftime('%Y-%m-%d')}")

    # 准备时间序列数据
    print("\n[2/5] 准备时间序列数据 (含协变量)...")
    ts_data = prepare_timeseries_data(df, target_cols)
    print(f"时间序列数量: {len(target_cols)}")
    extra_cols = [c for c in ts_data.columns if c not in ("target",)]
    print(f"协变量列: {extra_cols}")

    # 准备未来协变量
    # v3.0 修正: 只有 _day_of_week 和 _day_gap 是真正可提前知道的 known_covariates
    # 其余 9 个特征(_sum, _odd_count 等)是从开奖结果派生的 past_covariates
    # AutoGluon 会自动将 TimeSeriesDataFrame 中未列入 known_covariates_names 的
    # 非 target 列识别为 past_covariates, 无需额外声明
    print("\n[3/5] 准备未来协变量...")
    known_covariates_names = ["_day_of_week", "_day_gap"]
    past_covariates_info = [
        "_sum",
        "_odd_count",
        "_zone_1",
        "_zone_2",
        "_zone_3",
        "_zone_4",
        "_consec",
        "_tail_entropy",
        "_sum_diff",
    ]
    print(f"  known_covariates (可提前知道): {known_covariates_names}")
    print(f"  past_covariates (自动识别): {past_covariates_info}")
    future_cov = prepare_known_covariates_future(df, target_cols, prediction_length)
    print(f"未来协变量形状: {future_cov.shape}")

    # 创建输出目录
    output_dir = os.path.join(output_base_dir, forecast_date.strftime("%Y-%m-%d"))
    os.makedirs(output_dir, exist_ok=True)
    print(f"输出目录: {output_dir}")

    # 训练模型
    print(f"\n[4/5] 训练 AutoGluon 模型 (preset: {preset})...")
    predictor = TimeSeriesPredictor(
        prediction_length=prediction_length,
        path=os.path.join(output_dir, "ag_models"),
        target="target",
        eval_metric="WQL",
        quantile_levels=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
        known_covariates_names=known_covariates_names,
        freq="ns",
    )

    predictor.fit(
        train_data=ts_data,
        presets=preset,
        time_limit=1800,
        num_val_windows=2,  # nvw=2: 对照实验证明nvw效应仅-3.3pp, known_cov修复是关键
        # E96 (2026-05-04): 启用 high_quality 预设的全部默认模型 — 不再 exclude AutoETS / DynamicOptimizedTheta.
        # 之前的排除是历史遗留性能调优, 在当前数据规模下两者训练时间已可接受;
        # 启用全部模型让 WeightedEnsemble 有最大的候选集, 不损失任何潜在 SOTA 信号源.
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
        importance_path = os.path.join(output_dir, "feature_importance.csv")
        importance.to_csv(importance_path)
        print(f"  Saved: {importance_path}")
    except Exception as e:
        print(f"  feature_importance 跳过 (可能不支持): {e}")

    # 保存预测结果
    save_predictions(
        predictions,
        predictor,
        forecast_date,
        output_dir,
        target_cols,
        preset,
        ts_data,
        future_cov,
    )

    print("\n" + "=" * 60)
    print("预测完成!")
    print("=" * 60)

    return predictions, predictor


def _clamp_kl8(value):
    """Round a model prediction to a valid KL8 number in [1, 80].

    Extreme quantiles of the per-position value distribution can extrapolate
    below 1 or above 80; those can never match a real draw and only waste pool
    slots (a contributor to AG methods scoring at/under random — see E100).
    Returns ``np.nan`` for non-finite predictions.
    """
    try:
        v = float(value)
    except (TypeError, ValueError):
        return np.nan
    if not np.isfinite(v):
        return np.nan
    return int(min(80, max(1, round(v))))


def _dedupe_kl8_sequence(values, target_size: int = 20):
    """Return a sorted KL8 pool with ``target_size`` unique valid numbers.

    Quantile/order-stat forecasts can round or clamp multiple slots to the same
    integer (for example two ``80`` values).  Downstream methods treat a row as
    a set, so duplicates silently shrink the pool.  We keep first occurrences
    and replace duplicate/invalid slots with the nearest still-missing number.
    """
    chosen: list[int] = []
    seen: set[int] = set()
    holes: list[int | None] = []
    for raw in values:
        v = _clamp_kl8(raw)
        if isinstance(v, float) and np.isnan(v):
            holes.append(None)
            continue
        iv = int(v)
        if iv in seen:
            holes.append(iv)
            continue
        chosen.append(iv)
        seen.add(iv)

    missing = [n for n in range(1, 81) if n not in seen]
    for hint in holes:
        if len(chosen) >= target_size or not missing:
            break
        if hint is None:
            fill = missing[0]
        else:
            fill = min(missing, key=lambda n: (abs(n - hint), n))
        chosen.append(fill)
        seen.add(fill)
        missing.remove(fill)

    for fill in missing:
        if len(chosen) >= target_size:
            break
        chosen.append(fill)

    return sorted(chosen[:target_size])


def save_predictions(
    predictions,
    predictor,
    forecast_date,
    output_dir,
    target_cols,
    preset,
    ts_data,
    future_cov=None,
):
    """
    保存预测结果为指定格式
    格式: model,preset,timestamp,quantile,number_1,...,number_20
    """
    # 获取所有模型名称
    leaderboard = predictor.leaderboard()
    model_names = leaderboard["model"].tolist()

    results = []
    timestamp = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")

    # 对于每个模型，收集预测结果
    for model_name in model_names:
        try:
            # 获取该模型的预测
            predict_kwargs = {"data": ts_data, "model": model_name}
            if future_cov is not None:
                predict_kwargs["known_covariates"] = future_cov
            model_predictions = predictor.predict(**predict_kwargs)

            # 处理每个分位数/列
            for quantile_col in model_predictions.columns:
                row_data = {
                    "model": model_name,
                    "preset": preset,
                    "timestamp": timestamp,
                    "quantile": quantile_col,
                }

                # 为每个 number 列添加预测值
                for i, target_col in enumerate(target_cols, 1):
                    try:
                        value = model_predictions.loc[target_col, quantile_col].values[
                            0
                        ]
                        row_data[f"number_{i}"] = _clamp_kl8(value)
                    except (KeyError, IndexError):
                        row_data[f"number_{i}"] = np.nan

                fixed_nums = _dedupe_kl8_sequence(
                    [row_data[f"number_{i}"] for i in range(1, 21)]
                )
                for i, value in enumerate(fixed_nums, 1):
                    row_data[f"number_{i}"] = value

                results.append(row_data)
        except Exception as e:
            print(f"警告: 无法获取模型 {model_name} 的预测: {e}")
            continue

    # 如果无法获取单独模型的预测，使用默认预测（ensemble）
    if not results:
        for quantile_col in predictions.columns:
            row_data = {
                "model": "WeightedEnsemble",
                "preset": preset,
                "timestamp": timestamp,
                "quantile": quantile_col,
            }

            for i, target_col in enumerate(target_cols, 1):
                try:
                    value = predictions.loc[target_col, quantile_col].values[0]
                    row_data[f"number_{i}"] = _clamp_kl8(value)
                except (KeyError, IndexError):
                    row_data[f"number_{i}"] = np.nan

            fixed_nums = _dedupe_kl8_sequence(
                [row_data[f"number_{i}"] for i in range(1, 21)]
            )
            for i, value in enumerate(fixed_nums, 1):
                row_data[f"number_{i}"] = value

            results.append(row_data)

    # 创建 DataFrame 并保存
    result_df = pd.DataFrame(results)

    # 定义列顺序
    number_cols = [f"number_{i}" for i in range(1, 21)]
    column_order = ["model", "preset", "timestamp", "quantile"] + number_cols
    result_df = result_df[column_order]

    # --- 过滤复读行 ---
    # 统计模型 (SeasonalNaive, DynamicOptimizedTheta, AutoETS) 对排序整数序列
    # 的 mean/q0.5 预测会退化为"复制最后一个观测值"，即完全复读上期开奖。
    # 检测: 如果某行预测与训练数据最后一期完全一致 (20/20)，则为退化行，移除。
    last_target_values = []
    for tc in target_cols:
        try:
            last_val = round(float(ts_data.loc[tc]["target"].iloc[-1]))
            last_target_values.append(last_val)
        except Exception:
            last_target_values.append(None)

    if all(v is not None for v in last_target_values):
        last_set = set(last_target_values)
        mask_keep = []
        n_dropped = 0
        for _, row in result_df.iterrows():
            pred_set = set(
                int(row[f"number_{i}"])
                for i in range(1, 21)
                if pd.notna(row.get(f"number_{i}"))
            )
            if pred_set == last_set:
                mask_keep.append(False)
                n_dropped += 1
            else:
                mask_keep.append(True)
        if n_dropped > 0:
            result_df = result_df[mask_keep].reset_index(drop=True)
            print(f"  ⚠️ 过滤 {n_dropped} 行退化预测 (完全复读上期开奖)")
    # --- 过滤结束 ---

    # 保存结果
    output_file = os.path.join(output_dir, "predictions.csv")
    result_df.to_csv(output_file, index=False)
    print(f"\n预测结果已保存到: {output_file}")

    # 同时保存一个更详细的版本
    detailed_file = os.path.join(output_dir, "predictions_detailed.csv")
    predictions.to_csv(detailed_file)
    print(f"详细预测结果已保存到: {detailed_file}")

    return result_df


def main():
    # 获取项目根目录
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    # 数据路径
    data_path = os.path.join(base_dir, "Data", "kl8_data.csv")

    # 输出目录
    output_base_dir = os.path.join(base_dir, "Forecasted", "kl8")

    # 运行预测
    run_forecasting(
        data_path=data_path,
        output_base_dir=output_base_dir,
        preset="high_quality",
        prediction_length=1,
    )


if __name__ == "__main__":
    main()
