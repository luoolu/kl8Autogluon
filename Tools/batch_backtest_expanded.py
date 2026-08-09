#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
KL8 扩展回测脚本 v3.0
- 扩展至最近 100 期的完整回测
- 分层策略：近期 high_quality，远期 medium_quality
- 断点续跑 + 进度监控
"""

import os
import sys
import pandas as pd
import numpy as np
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import time
from collections import Counter

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from kl8Forecasting.backtest_window import (
    DEFAULT_BACKTEST_PERIODS,
    load_backtest_dates_from_csv,
)

DATA_FILE = PROJECT_ROOT / "Data" / "kl8_data.csv"
PRED_DIR = PROJECT_ROOT / "Forecasted" / "kl8"


def compute_features(df, target_cols):
    """计算聚合特征 (与 kl8_forecasting.py v2.0 一致)"""
    nums_array = df[target_cols].values.astype(int)

    df["_sum"] = nums_array.sum(axis=1)
    df["_odd_count"] = np.sum(nums_array % 2 == 1, axis=1)

    for z in range(4):
        lo, hi = z * 20 + 1, (z + 1) * 20
        df[f"_zone_{z + 1}"] = np.sum((nums_array >= lo) & (nums_array <= hi), axis=1)

    def count_consecutive(row_nums):
        s = sorted(row_nums)
        return sum(1 for i in range(len(s) - 1) if s[i + 1] - s[i] == 1)

    df["_consec"] = [count_consecutive(nums_array[i]) for i in range(len(nums_array))]

    def tail_entropy(row_nums):
        tails = [n % 10 for n in row_nums]
        freq = Counter(tails)
        total = sum(freq.values())
        ent = -sum((f / total) * np.log2(f / total + 1e-10) for f in freq.values())
        return ent

    df["_tail_entropy"] = [tail_entropy(nums_array[i]) for i in range(len(nums_array))]

    df["_day_of_week"] = df["date"].dt.dayofweek
    df["_day_gap"] = df["date"].diff().dt.days.fillna(1).astype(int).clip(1, 15)
    df["_sum_diff"] = df["_sum"].diff().fillna(0)

    return df


def load_and_preprocess_for_date(data_path, forecast_date_str):
    df = pd.read_csv(data_path)
    df["date"] = pd.to_datetime(df["date"])

    target_cols = [f"num_{i}" for i in range(1, 21)]
    df = df[["issue", "date"] + target_cols].copy()
    df["issue"] = pd.to_numeric(df["issue"], errors="coerce").astype("Int64")

    for col in target_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=target_cols, how="all").reset_index(drop=True)
    df = (
        df.sort_values("issue")
        .drop_duplicates(subset="issue", keep="last")
        .reset_index(drop=True)
    )

    forecast_date = pd.Timestamp(forecast_date_str)
    df = df[df["date"] < forecast_date].reset_index(drop=True)

    if len(df) == 0:
        return None, target_cols

    df = compute_features(df, target_cols)

    # 时间轴用 issue（不是 date），但取"期号序位"而非期号原值：期号跨年会跳变
    # (2025xxx -> 2026001)，而 freq='ns' 会让 AutoGluon 把跳变重采样成几百行 NaN。
    # 与 kl8Forecasting/kl8_forecasting.py 保持一致。
    df["_issue"] = df["issue"].astype("int64")
    df["_ts_index"] = np.arange(len(df), dtype="int64")

    return df, target_cols


def _advance_issue(current_issue, future_date):
    current_issue = int(current_issue)
    issue_year = current_issue // 1000
    future_year = int(future_date.year)
    if future_year > issue_year:
        return future_year * 1000 + 1
    return current_issue + 1


def prepare_ts_data_v2(df, target_cols):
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

    records = []
    for col in target_cols:
        for _, row in df.iterrows():
            rec = {
                "item_id": col,
                "timestamp": row["_ts_index"],
                "target": row[col],
            }
            for cv in cov_cols:
                if cv in df.columns:
                    rec[cv] = float(row[cv])
            records.append(rec)

    ts_df = pd.DataFrame(records)
    ts_df = ts_df.sort_values(["item_id", "timestamp"]).reset_index(drop=True)

    for cv in cov_cols:
        if cv in ts_df.columns:
            ts_df[cv] = ts_df[cv].astype(float)

    from autogluon.timeseries import TimeSeriesDataFrame

    return TimeSeriesDataFrame.from_data_frame(
        ts_df, id_column="item_id", timestamp_column="timestamp"
    )


def prepare_future_cov(df, target_cols, forecast_date_str):
    from autogluon.timeseries import TimeSeriesDataFrame

    last_row = df.iloc[-1]
    current_issue = int(last_row["_issue"])
    last_pos = int(last_row["_ts_index"])
    forecast_date = pd.Timestamp(forecast_date_str)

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

    records = []
    _advance_issue(current_issue, forecast_date)  # 期号标签仍按原规则推进
    future_ts = last_pos + 1

    for col in target_cols:
        rec = {
            "item_id": col,
            "timestamp": future_ts,
        }
        rec["_day_of_week"] = float(forecast_date.weekday())
        rec["_day_gap"] = 1.0
        for cv in cov_cols:
            if cv not in ("_day_of_week", "_day_gap") and cv in df.columns:
                rec[cv] = float(df[cv].iloc[-30:].mean())
        records.append(rec)

    future_df = pd.DataFrame(records)
    future_df = future_df.sort_values(["item_id", "timestamp"]).reset_index(drop=True)

    return TimeSeriesDataFrame.from_data_frame(
        future_df, id_column="item_id", timestamp_column="timestamp"
    )


def run_single_forecast(
    forecast_date_str, gpu_id=0, preset="medium_quality", time_limit=300
):
    """对单个日期用v2协变量模型训练+预测"""
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    # 使用本地缓存，避免代理/网络问题
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["NO_PROXY"] = "*"
    os.environ["no_proxy"] = "*"

    output_dir = PRED_DIR / forecast_date_str
    pred_file = output_dir / "predictions.csv"

    # 断点续跑 - 已有v2预测则跳过
    if pred_file.exists():
        try:
            existing = pd.read_csv(pred_file)
            if len(existing) >= 50:
                return forecast_date_str, "skipped(v2_exists)", 0
        except Exception:
            pass

    start = time.time()
    try:
        from autogluon.timeseries import TimeSeriesPredictor

        df, target_cols = load_and_preprocess_for_date(
            str(DATA_FILE), forecast_date_str
        )
        if df is None or len(df) < 100:
            return (
                forecast_date_str,
                f"skip_insufficient({len(df) if df is not None else 0})",
                0,
            )

        ts_data = prepare_ts_data_v2(df, target_cols)
        future_cov = prepare_future_cov(df, target_cols, forecast_date_str)

        # P0 FIX: 仅2个known_covariates, 其余9个是past_covariates (AutoGluon自动识别)
        # 旧代码错误地将全部11个特征声明为known, 导致模型学到错误的依赖关系
        known_covariates_names = ["_day_of_week", "_day_gap"]

        model_dir = output_dir / "ag_models"
        import shutil

        if model_dir.exists():
            shutil.rmtree(model_dir)

        # E140: Chronos2SmallFineTuned 会污染 torch matmul 精度状态, 不打补丁的话
        # 排在它后面的 TFT / DeepAR 会静默训练失败 (见 kl8_forecasting 里的说明)
        from kl8Forecasting.kl8_forecasting import patch_lightning_matmul_check

        patch_lightning_matmul_check()

        predictor = TimeSeriesPredictor(
            prediction_length=1,
            path=str(model_dir),
            target="target",
            eval_metric="SQL",  # E140: 与生产一致, 见 kl8_forecasting.py 的说明
            eval_metric_seasonal_period=1,
            quantile_levels=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
            known_covariates_names=known_covariates_names,
            freq="ns",
            verbosity=0,
        )
        predictor.fit(
            train_data=ts_data,
            presets=preset,
            time_limit=time_limit,
            num_val_windows=1,  # P1 FIX: nvw=1 (WQL最优, 与生产一致)
            # E96: 启用 high_quality 全部默认模型 (含 AutoETS / DynamicOptimizedTheta), 与生产 kl8_forecasting.py 对齐
        )

        leaderboard = predictor.leaderboard()
        model_names = leaderboard["model"].tolist()

        results = []
        timestamp = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")

        for model_name in model_names:
            try:
                model_preds = predictor.predict(
                    ts_data, model=model_name, known_covariates=future_cov
                )
                for quantile_col in model_preds.columns:
                    row_data = {
                        "model": model_name,
                        "preset": preset,
                        "timestamp": timestamp,
                        "quantile": quantile_col,
                    }
                    for i, target_col in enumerate(target_cols, 1):
                        try:
                            value = model_preds.loc[target_col, quantile_col].values[0]
                            row_data[f"number_{i}"] = round(value)
                        except (KeyError, IndexError):
                            row_data[f"number_{i}"] = np.nan
                    results.append(row_data)
            except Exception:
                continue

        if not results:
            return forecast_date_str, "no_results", time.time() - start

        result_df = pd.DataFrame(results)
        number_cols = [f"number_{i}" for i in range(1, 21)]
        column_order = ["model", "preset", "timestamp", "quantile"] + number_cols
        result_df = result_df[column_order]

        os.makedirs(output_dir, exist_ok=True)
        result_df.to_csv(pred_file, index=False)

        if model_dir.exists():
            shutil.rmtree(model_dir)

        elapsed = time.time() - start
        n_models = len(model_names)
        return forecast_date_str, f"ok({n_models}m,{preset[:3]})", elapsed

    except Exception as e:
        elapsed = time.time() - start
        return forecast_date_str, f"error: {str(e)[:100]}", elapsed


def worker(args):
    return run_single_forecast(*args)


def generate_all_lottery_dates(
    data_path, start_date=None, periods=DEFAULT_BACKTEST_PERIODS
):
    """从数据中提取所有可回测日期"""
    return load_backtest_dates_from_csv(
        data_path, start_date=start_date, periods=periods
    )


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Expanded backtest v3")
    parser.add_argument(
        "--start-date",
        type=str,
        default=None,
        help="Backtest start date; if omitted, use the latest rolling window",
    )
    parser.add_argument(
        "--periods",
        type=int,
        default=DEFAULT_BACKTEST_PERIODS,
        help="Number of most recent draw dates to include when start date is omitted",
    )
    parser.add_argument("--workers", type=int, default=2, help="Parallel workers")
    parser.add_argument("--force", action="store_true", help="Force re-run all")
    parser.add_argument(
        "--time-limit", type=int, default=300, help="AutoGluon time limit per date"
    )
    parser.add_argument(
        "--preset",
        type=str,
        default="high_quality",
        choices=["medium_quality", "high_quality", "best_quality"],
    )
    args = parser.parse_args()

    # 生成完整回测日期列表
    all_dates = generate_all_lottery_dates(
        str(DATA_FILE), args.start_date, args.periods
    )

    # 排除最后一天（03-04）之后的日期（没有实际结果无法验证）
    # 但保留 03-05（今天的预测）
    print(f"{'=' * 60}")
    print("KL8 扩展回测 v3.0")
    print(f"{'=' * 60}")
    print(f"回测起点: {all_dates[0]} | 总窗口: {len(all_dates)}期")
    print(f"总日期: {len(all_dates)}")
    print(f"预设: {args.preset}, 时限: {args.time_limit}s")
    print(f"并行数: {args.workers}")
    print(f"{'=' * 60}")

    # 为所有日期创建目录
    for d in all_dates:
        (PRED_DIR / d).mkdir(parents=True, exist_ok=True)

    # 分配任务
    tasks = [(d, i % 2, args.preset, args.time_limit) for i, d in enumerate(all_dates)]

    if args.force:
        # 强制重跑
        pass
    else:
        # 断点续跑：过滤已完成的
        remaining = []
        skipped = 0
        for t in tasks:
            pred_file = PRED_DIR / t[0] / "predictions.csv"
            if pred_file.exists():
                try:
                    existing = pd.read_csv(pred_file)
                    if len(existing) >= 50:
                        skipped += 1
                        continue
                except Exception:
                    pass
            remaining.append(t)
        print(f"已跳过: {skipped}, 待处理: {len(remaining)}")
        tasks = remaining

    if not tasks:
        print("所有日期均已完成！")
        return

    completed = 0
    errors = []
    ok_count = 0
    total_time = 0

    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(worker, task): task[0] for task in tasks}

        for future in as_completed(futures):
            date_str = futures[future]
            try:
                d, status, elapsed = future.result()
                completed += 1
                total_time += elapsed
                mins = elapsed / 60
                if "ok" in status:
                    ok_count += 1
                avg_mins = (total_time / ok_count / 60) if ok_count > 0 else 0
                remaining_est = (
                    (len(tasks) - completed) * avg_mins / max(args.workers, 1)
                )
                print(
                    f"[{completed}/{len(tasks)}] {d}: {status} ({mins:.1f}min) "
                    f"ETA: {remaining_est:.0f}min"
                )
                if "error" in status:
                    errors.append((d, status))
            except Exception as e:
                completed += 1
                print(f"[{completed}/{len(tasks)}] {date_str}: EXCEPTION: {e}")
                errors.append((date_str, str(e)))

    print(f"\n{'=' * 60}")
    print(f"完成: {completed}/{len(tasks)}, 成功: {ok_count}, 错误: {len(errors)}")
    print(f"总耗时: {total_time / 60:.1f}min")
    if errors:
        for d, e in errors:
            print(f"  {d}: {e}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
