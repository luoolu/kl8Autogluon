#!/usr/bin/env python3
"""
稀疏模型实验 — Croston/ADIDA/IMAPA/NPTS对80个号码的0/1出现序列建模
==================================================================

核心思路:
  当前引擎将20个号码建模为"第k小的值"(连续)
  稀疏模型将80个号码各自建模为"是否出现"(0/1间歇需求)

  Croston: 分别预测间隔时间和需求量级 → P(下期出现)
  ADIDA: 聚合-分解法
  IMAPA: 多尺度聚合
  NPTS: 非参数核方法

  如果某模型能显著预测号码出现概率 → 新的独立信号源!

注意: 这些模型不在当前predictions.csv中, 是全新的建模方式
"""

import os
import sys
import numpy as np
import pandas as pd
from pathlib import Path
from collections import Counter
from scipy import stats as sp_stats

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_PATH = PROJECT_ROOT / 'Data' / 'kl8_data.csv'

os.environ['HF_HUB_OFFLINE'] = '1'


def load_data():
    df = pd.read_csv(DATA_PATH)
    df['date'] = pd.to_datetime(df['date'].str.strip())
    target_cols = [f'num_{i}' for i in range(1, 21)]
    for c in target_cols:
        df[c] = pd.to_numeric(df[c], errors='coerce')
    df = df.sort_values('date').drop_duplicates(subset='date', keep='last').reset_index(drop=True)
    return df, target_cols


def build_binary_series(df, target_cols, number_n):
    """构建号码n的0/1出现时间序列"""
    nums_array = df[target_cols].values.astype(int)
    binary = [1 if number_n in set(nums_array[i]) else 0 for i in range(len(df))]
    return binary


def main():
    print("=" * 60)
    print("  稀疏模型实验: Croston/ADIDA/IMAPA/NPTS")
    print("=" * 60)

    df, target_cols = load_data()
    N = len(df)
    nums_array = df[target_cols].values.astype(int)
    print(f"数据: {N} 期")

    # 用最近100天做测试
    test_size = 100
    train_end = N - test_size

    from autogluon.timeseries import TimeSeriesDataFrame, TimeSeriesPredictor

    # 对每个号码(1-80)用稀疏模型预测
    # 为了效率, 一次性建80个时间序列
    print("\n构建80个号码的0/1时间序列...")

    base_date = pd.Timestamp('2000-01-01')
    records = []
    for n in range(1, 81):
        for i in range(N):
            ts = base_date + pd.Timedelta(days=i)
            appeared = 1 if n in set(nums_array[i]) else 0
            records.append({'item_id': f'num_{n}', 'timestamp': ts, 'target': appeared})

    ts_df = pd.DataFrame(records)
    ts_data_full = TimeSeriesDataFrame.from_data_frame(
        ts_df, id_column='item_id', timestamp_column='timestamp'
    )

    print(f"时间序列: 80个, 每个{N}期")

    # 分割: 用前train_end期训练, 后test_size期测试
    # AutoGluon的prediction_length=1, 逐步预测

    # 方法: 训练一次(用全部训练数据), 预测最后1步
    # 然后用预测概率排序选号

    models_to_test = {
        'Croston_SBA': {'Croston': {'variant': 'SBA'}},
        'Croston_optimized': {'Croston': {'variant': 'optimized'}},
        'ADIDA': {'ADIDA': {}},
        'IMAPA': {'IMAPA': {}},
        'NPTS': {'NPTS': {}},
        'NPTS_uniform': {'NPTS': {'kernel_type': 'uniform'}},
    }

    # 简化: 用expanding window (每天重新截断数据预测)
    # 但80号码×100天×6模型太慢, 简化为: 只用最后一次训练做全量预测

    print("\n训练稀疏模型(一次性, 用前1787期)...")

    # 截断到训练期
    train_records = [r for r in records if r['timestamp'] < base_date + pd.Timedelta(days=train_end)]
    train_df = pd.DataFrame(train_records)
    ts_train = TimeSeriesDataFrame.from_data_frame(
        train_df, id_column='item_id', timestamp_column='timestamp'
    )

    results = {}

    for model_name, hp in models_to_test.items():
        print(f"\n--- {model_name} ---")
        try:
            predictor = TimeSeriesPredictor(
                prediction_length=1,
                path=f'/tmp/sparse_exp_{model_name}',
                target='target',
                eval_metric='WQL',
                quantile_levels=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
                verbosity=0,
            )

            predictor.fit(
                train_data=ts_train,
                hyperparameters=hp,
                time_limit=300,
                enable_ensemble=False,
            )

            # 预测下一期
            preds = predictor.predict(ts_train)
            print(f"  预测形状: {preds.shape}")

            # 提取每个号码的预测概率
            probs = {}
            for n in range(1, 81):
                item = f'num_{n}'
                try:
                    # mean预测值 ≈ P(出现)
                    prob = float(preds.loc[item, 'mean'].values[0])
                    probs[n] = max(0, min(1, prob))
                except (KeyError, IndexError):
                    probs[n] = 0.25

            # 实际开奖(第train_end期)
            actual = set(nums_array[train_end])

            # 按概率排序, 选top-N
            sorted_probs = sorted(probs.items(), key=lambda x: -x[1])

            print(f"  Top-5 预测: {[(n, f'{p:.3f}') for n, p in sorted_probs[:5]]}")
            print(f"  Bot-5 预测: {[(n, f'{p:.3f}') for n, p in sorted_probs[-5:]]}")
            print(f"  概率范围: {min(probs.values()):.3f} ~ {max(probs.values()):.3f}")

            # 评估各top-N
            for top_n in [5, 10, 20]:
                top_nums = set(n for n, p in sorted_probs[:top_n])
                hits = len(top_nums & actual)
                print(f"  Top-{top_n}: {hits}/{top_n} = {hits/top_n:.1%}")

            results[model_name] = probs

            # 清理
            import shutil
            shutil.rmtree(f'/tmp/sparse_exp_{model_name}', ignore_errors=True)

        except Exception as e:
            print(f"  FAILED: {e}")
            import traceback
            traceback.print_exc()

    # 多天滚动验证(简化: 用最后20天)
    print("\n" + "=" * 60)
    print("  滚动验证(最后20天)")
    print("=" * 60)

    for model_name, hp in list(models_to_test.items())[:3]:  # 只测前3个模型(速度)
        print(f"\n--- {model_name} (20天滚动) ---")
        daily_results = {5: [], 10: [], 20: []}

        for day_offset in range(20):
            test_idx = N - 20 + day_offset
            # 截断训练数据
            train_recs = [r for r in records if r['timestamp'] < base_date + pd.Timedelta(days=test_idx)]
            tr_df = pd.DataFrame(train_recs)
            tr_ts = TimeSeriesDataFrame.from_data_frame(tr_df, id_column='item_id', timestamp_column='timestamp')

            try:
                predictor = TimeSeriesPredictor(
                    prediction_length=1,
                    path=f'/tmp/sparse_roll_{model_name}',
                    target='target', eval_metric='WQL',
                    quantile_levels=[0.5],
                    verbosity=0,
                )
                predictor.fit(train_data=tr_ts, hyperparameters=hp, time_limit=60, enable_ensemble=False)
                preds = predictor.predict(tr_ts)

                probs = {}
                for n in range(1, 81):
                    try:
                        probs[n] = max(0, float(preds.loc[f'num_{n}', 'mean'].values[0]))
                    except (KeyError, IndexError):
                        probs[n] = 0.25

                actual = set(nums_array[test_idx])
                sorted_p = sorted(probs.items(), key=lambda x: -x[1])

                for top_n in [5, 10, 20]:
                    top_set = set(n for n, _ in sorted_p[:top_n])
                    daily_results[top_n].append(len(top_set & actual) / top_n)

                import shutil
                shutil.rmtree(f'/tmp/sparse_roll_{model_name}', ignore_errors=True)

            except Exception:
                for top_n in [5, 10, 20]:
                    daily_results[top_n].append(0.25)

        for top_n in [5, 10, 20]:
            avg = np.mean(daily_results[top_n])
            total_hits = int(sum(r * top_n for r in daily_results[top_n]))
            total_pool = top_n * len(daily_results[top_n])
            p = sp_stats.binomtest(total_hits, total_pool, 0.25, alternative='greater').pvalue
            sig = '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else ''
            print(f"  Top-{top_n}: {avg:.1%} p={p:.4f}{sig}")

    print("\n" + "=" * 60)
    print("  结论")
    print("=" * 60)
    print("  对比: S★+p2=47.7%, Top-5=35.0%")


if __name__ == '__main__':
    main()
