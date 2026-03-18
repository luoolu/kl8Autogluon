#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
num_val_windows 实验 — 验证窗口数对预测质量的影响

实验设计:
1. 对同一份数据, 用 num_val_windows=[1,2,3,4,5] 分别训练模型
2. 比较5组predictions的差异(模型选择/权重/预测分布)
3. 用引擎评分衡量哪组predictions最优
4. 分析是否存在可利用的"窗口差异"信号

用法:
  python Tools/val_windows_experiment.py              # 训练5个窗口
  python Tools/val_windows_experiment.py --skip-train  # 跳过训练, 只分析
  python Tools/val_windows_experiment.py --windows 1 3 5  # 指定窗口
"""

import os
import sys
import shutil
import json
import numpy as np
import pandas as pd
from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime, timedelta

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

PRED_BASE = PROJECT_ROOT / "Forecasted" / "kl8"
DATA_FILE = PROJECT_ROOT / "Data" / "kl8_data.csv"
EXPERIMENT_DIR = PROJECT_ROOT / "Forecasted" / "kl8_val_windows_exp"


def train_with_windows(num_val_windows, data_path, output_dir, time_limit=600):
    """用指定窗口数训练模型并保存predictions"""
    os.environ['HF_HUB_OFFLINE'] = '1'

    from autogluon.timeseries import TimeSeriesPredictor
    from kl8Forecasting.kl8_forecasting import (
        load_and_preprocess_data, prepare_timeseries_data,
        prepare_known_covariates_future, save_predictions
    )

    print(f"\n{'='*60}")
    print(f"训练 num_val_windows={num_val_windows}")
    print(f"{'='*60}")

    df, target_cols = load_and_preprocess_data(data_path)
    last_date = df['date'].max()
    forecast_date = last_date + timedelta(days=1)
    print(f"数据: {len(df)}期, 预测: {forecast_date.strftime('%Y-%m-%d')}")

    ts_data = prepare_timeseries_data(df, target_cols)
    known_covariates_names = ['_day_of_week', '_day_gap', '_sum', '_odd_count',
                              '_zone_1', '_zone_2', '_zone_3', '_zone_4',
                              '_consec', '_tail_entropy', '_sum_diff']
    future_cov = prepare_known_covariates_future(df, target_cols, 1)

    out_dir = os.path.join(output_dir, f"w{num_val_windows}")
    os.makedirs(out_dir, exist_ok=True)

    predictor = TimeSeriesPredictor(
        prediction_length=1,
        path=os.path.join(out_dir, 'ag_models'),
        target='target',
        eval_metric='WQL',
        quantile_levels=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
        known_covariates_names=known_covariates_names,
    )

    predictor.fit(
        train_data=ts_data,
        presets='high_quality',
        time_limit=time_limit,
        num_val_windows=num_val_windows,
        excluded_model_types=['AutoETS', 'DynamicOptimizedTheta'],
    )

    predictions = predictor.predict(ts_data, known_covariates=future_cov)
    leaderboard = predictor.leaderboard(ts_data)

    print(f"\n模型排行榜 (windows={num_val_windows}):")
    print(leaderboard[['model', 'score_val', 'pred_time_val']].to_string())

    save_predictions(predictions, predictor, forecast_date, out_dir,
                     target_cols, 'high_quality', ts_data, future_cov)

    # 保存排行榜
    leaderboard.to_csv(os.path.join(out_dir, 'leaderboard.csv'), index=False)

    # 清理ag_models目录节省磁盘
    ag_path = os.path.join(out_dir, 'ag_models')
    if os.path.exists(ag_path):
        shutil.rmtree(ag_path)
        print(f"  清理: {ag_path}")

    return forecast_date.strftime('%Y-%m-%d')


def load_window_predictions(experiment_dir, windows):
    """加载各窗口的predictions"""
    from Tools.accuracy_first_engine import load_predictions_raw

    all_preds = {}
    for w in windows:
        pred_dir = Path(experiment_dir) / f"w{w}"
        pred_file = pred_dir / "predictions.csv"
        if not pred_file.exists():
            print(f"  ⚠️ w{w}: 无predictions.csv")
            continue

        # 手动加载 (不使用标准路径)
        preds = pd.read_csv(pred_file)
        result = {}
        for _, row in preds.iterrows():
            model = row['model']
            q = str(row['quantile'])
            positions = []
            for i in range(1, 21):
                v = row[f'number_{i}']
                if pd.notna(v):
                    positions.append(int(round(max(1, min(80, v)))))
                else:
                    positions.append(None)
            nums = set(v for v in positions if v is not None and 1 <= v <= 80)
            if model not in result:
                result[model] = {}
            result[model][q] = {'positions': positions, 'set': nums}

        all_preds[w] = result
        n_models = len(result)
        print(f"  w{w}: {n_models}个模型加载完成")

    return all_preds


def analyze_window_differences(all_preds, windows, actual=None):
    """分析不同窗口间predictions的差异"""
    print(f"\n{'='*60}")
    print("窗口差异分析")
    print(f"{'='*60}")

    if len(all_preds) < 2:
        print("  需要至少2个窗口的预测数据")
        return {}

    # 1. 模型列表对比
    print(f"\n--- 各窗口训练的模型 ---")
    for w in windows:
        if w in all_preds:
            models = sorted(all_preds[w].keys())
            print(f"  w{w}: {models}")

    # 2. 每个号码在各窗口中的出现频率
    print(f"\n--- 号码频率差异 (各窗口中模型×分位出现次数) ---")
    window_freq = {}  # {w: {num: count}}

    for w in windows:
        if w not in all_preds:
            continue
        freq = Counter()
        for model in all_preds[w]:
            for q_str in all_preds[w][model]:
                for n in all_preds[w][model][q_str]['set']:
                    freq[n] += 1
        window_freq[w] = freq

    # 找差异最大的号码
    all_nums = set()
    for w in window_freq:
        all_nums.update(window_freq[w].keys())

    diffs = {}
    for n in all_nums:
        counts = [window_freq[w].get(n, 0) for w in windows if w in window_freq]
        if counts:
            diffs[n] = max(counts) - min(counts)

    top_diff_nums = sorted(diffs.items(), key=lambda x: -x[1])[:15]

    print(f"\n{'Num':>4}", end="")
    for w in windows:
        if w in window_freq:
            print(f"  w{w:>2}", end="")
    print(f"  {'Diff':>5}  {'Actual':>6}")
    print("-" * (8 + 5 * len([w for w in windows if w in window_freq]) + 14))

    for n, diff in top_diff_nums:
        line = f"  {n:>3}"
        for w in windows:
            if w in window_freq:
                line += f"  {window_freq[w].get(n, 0):>3}"
        hit_mark = " ✓" if actual and n in actual else ""
        line += f"  {diff:>5}{hit_mark:>6}"
        print(line)

    # 3. 窗口间Top-20重叠度
    print(f"\n--- 窗口间Top-20重叠度 ---")
    window_top20 = {}
    for w in windows:
        if w not in window_freq:
            continue
        top20 = set(n for n, _ in window_freq[w].most_common(20))
        window_top20[w] = top20

    active_windows = [w for w in windows if w in window_top20]
    for i, w1 in enumerate(active_windows):
        for w2 in active_windows[i+1:]:
            overlap = len(window_top20[w1] & window_top20[w2])
            print(f"  w{w1} ∩ w{w2}: {overlap}/20 ({overlap/20:.0%})")

    # 4. 窗口共识信号 — 在多个窗口的top-20中都出现的号码
    print(f"\n--- 跨窗口共识号码 (在≥N个窗口的top-20中) ---")
    num_window_count = Counter()
    for w in active_windows:
        for n in window_top20[w]:
            num_window_count[n] += 1

    for threshold in range(len(active_windows), 1, -1):
        consensus_nums = sorted(n for n, c in num_window_count.items() if c >= threshold)
        if consensus_nums:
            if actual:
                hits = sorted(n for n in consensus_nums if n in actual)
                hit_rate = len(hits) / len(consensus_nums) if consensus_nums else 0
                print(f"  ≥{threshold}窗口共识 [{len(consensus_nums)}个]: {consensus_nums} "
                      f"→ 命中{len(hits)}/{len(consensus_nums)}={hit_rate:.0%} {hits}")
            else:
                print(f"  ≥{threshold}窗口共识 [{len(consensus_nums)}个]: {consensus_nums}")

    # 5. 窗口差异号码 — 只在1个窗口top-20中出现的
    unique_nums = {w: [] for w in active_windows}
    for n, c in num_window_count.items():
        if c == 1:
            for w in active_windows:
                if n in window_top20[w]:
                    unique_nums[w].append(n)

    print(f"\n--- 窗口独有号码 (仅在1个窗口的top-20) ---")
    for w in active_windows:
        nums = sorted(unique_nums[w])
        if actual:
            hits = [n for n in nums if n in actual]
            print(f"  w{w} 独有 [{len(nums)}个]: {nums} → 命中{len(hits)}")
        else:
            print(f"  w{w} 独有 [{len(nums)}个]: {nums}")

    # 6. 用引擎评分各窗口 (需要实际引擎评分)
    print(f"\n--- 各窗口引擎评分 ---")
    from Tools.accuracy_first_engine import hybrid_scoring, select_accuracy_first, load_data

    df, target_cols = load_data()
    train_df = df  # 使用完整数据(当天预测用)

    for w in active_windows:
        pred_raw = all_preds[w]
        try:
            # 获取预测日期
            forecast_date = (df['date'].max() + timedelta(days=1)).strftime('%Y-%m-%d')
            sr = hybrid_scoring(pred_raw, train_df, target_cols, forecast_date)
            sel = select_accuracy_first(sr)

            s_star_plus = (set(n for n, _, _, _ in sel.get('S_star', []))
                           | set(n for n, _, _, _ in sel.get('S_star_supplement', [])))

            if actual:
                hits = len(actual & s_star_plus)
                hit_rate = hits / len(s_star_plus) if s_star_plus else 0
                print(f"  w{w}: S★+={sorted(s_star_plus)} [{len(s_star_plus)}个]"
                      f" → 命中{hits}={hit_rate:.0%}")
            else:
                print(f"  w{w}: S★+={sorted(s_star_plus)} [{len(s_star_plus)}个]")
        except Exception as e:
            print(f"  w{w}: 引擎评分失败 — {e}")

    return {
        'window_freq': window_freq,
        'window_top20': window_top20,
        'num_window_count': num_window_count,
    }


def main():
    import argparse
    parser = argparse.ArgumentParser(description='num_val_windows实验')
    parser.add_argument('--windows', type=int, nargs='+', default=[1, 2, 3, 4, 5])
    parser.add_argument('--skip-train', action='store_true', help='跳过训练, 只分析')
    parser.add_argument('--time-limit', type=int, default=600, help='每次训练时间限制(秒)')
    parser.add_argument('--actual', type=str, default=None,
                        help='实际开奖号码(逗号分隔), 用于验证')
    args = parser.parse_args()

    exp_dir = str(EXPERIMENT_DIR)
    os.makedirs(exp_dir, exist_ok=True)

    forecast_date = None

    if not args.skip_train:
        print(f"实验目录: {exp_dir}")
        print(f"窗口列表: {args.windows}")
        print(f"每次训练时间限制: {args.time_limit}秒")

        for w in args.windows:
            forecast_date = train_with_windows(
                num_val_windows=w,
                data_path=str(DATA_FILE),
                output_dir=exp_dir,
                time_limit=args.time_limit,
            )
        print(f"\n所有窗口训练完成! 预测日期: {forecast_date}")

    # 分析
    print(f"\n加载各窗口predictions...")
    all_preds = load_window_predictions(exp_dir, args.windows)

    actual = None
    if args.actual:
        actual = set(int(x) for x in args.actual.split(','))
        print(f"实际开奖: {sorted(actual)}")

    analyze_window_differences(all_preds, args.windows, actual=actual)


if __name__ == '__main__':
    main()
