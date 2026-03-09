#!/usr/bin/env python3
"""
量化分位性能追踪器 - Phase 1: 数据准备

功能:
1. 构建历史性能数据库: 追踪90个模型×分位组合的每日命中率
2. 计算每日命中率 (hits/20)
3. 标注高密度日 (hit_rate ≥ 8/20, 9/20, 11/20)
4. 计算滚动统计 (7日、14日、30日均值、标准差)
5. 检测连续高/低密度日

作者: Claude Opus 4.6
日期: 2026-03-09
"""

import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional
import json
from collections import defaultdict


class QuantilePerformanceTracker:
    """追踪模型×分位的历史性能"""

    def __init__(self, forecasted_dir: str = "Forecasted/kl8", data_file: str = "Data/kl8_data.csv"):
        self.forecasted_dir = Path(forecasted_dir)
        self.data_file = Path(data_file)
        self.performance_db = None

    def load_actual_results(self) -> pd.DataFrame:
        """加载实际开奖结果"""
        df = pd.read_csv(self.data_file)
        df['date'] = pd.to_datetime(df['date'])

        # 提取20个中奖号码
        winning_cols = [f'num_{i}' for i in range(1, 21)]
        df['winning_numbers'] = df[winning_cols].apply(lambda row: set(row.values), axis=1)

        return df[['date', 'issue', 'winning_numbers']]

    def load_predictions(self, date_str: str) -> Optional[pd.DataFrame]:
        """加载指定日期的预测"""
        pred_file = self.forecasted_dir / date_str / "predictions.csv"
        if not pred_file.exists():
            return None

        df = pd.read_csv(pred_file)
        return df

    def calculate_hit_rate(self, predicted_numbers: set, winning_numbers: set) -> float:
        """计算命中率"""
        hits = len(predicted_numbers & winning_numbers)
        return hits / 20.0

    def build_performance_database(self, start_date: str = "2025-11-18",
                                   end_date: Optional[str] = None) -> pd.DataFrame:
        """
        构建历史性能数据库

        返回格式:
        - date: 预测日期
        - actual_date: 实际开奖日期 (预测日期的下一期)
        - model: 模型名称
        - quantile: 分位点
        - predicted_numbers: 预测的20个号码
        - winning_numbers: 实际中奖的20个号码
        - hits: 命中数量
        - hit_rate: 命中率 (hits/20)
        - is_high_density_8: 是否高密度日 (≥8/20)
        - is_high_density_9: 是否高密度日 (≥9/20)
        - is_high_density_11: 是否高密度日 (≥11/20)
        """
        print("Loading actual results...")
        actual_df = self.load_actual_results()
        actual_df = actual_df.sort_values('date')

        # 构建日期到开奖结果的映射
        date_to_winning = dict(zip(actual_df['date'].dt.strftime('%Y-%m-%d'),
                                   actual_df['winning_numbers']))

        # 获取所有预测日期
        pred_dates = sorted([d.name for d in self.forecasted_dir.iterdir()
                           if d.is_dir() and d.name >= start_date])

        if end_date:
            pred_dates = [d for d in pred_dates if d <= end_date]

        print(f"Found {len(pred_dates)} prediction dates from {pred_dates[0]} to {pred_dates[-1]}")

        records = []

        for pred_date in pred_dates:
            # 预测日期对应的是下一期开奖
            # 需要找到预测日期之后的第一个开奖日期
            pred_dt = datetime.strptime(pred_date, '%Y-%m-%d')

            # 查找预测日期之后的第一个开奖日期
            actual_date = None
            winning_numbers = None
            for i in range(1, 5):  # 最多往后找4天
                check_date = (pred_dt + timedelta(days=i)).strftime('%Y-%m-%d')
                if check_date in date_to_winning:
                    actual_date = check_date
                    winning_numbers = date_to_winning[check_date]
                    break

            if winning_numbers is None:
                print(f"Warning: No actual result found for prediction date {pred_date}")
                continue

            # 加载预测
            predictions = self.load_predictions(pred_date)
            if predictions is None:
                print(f"Warning: No predictions found for {pred_date}")
                continue

            # 处理每个模型×分位组合
            for _, row in predictions.iterrows():
                model = row['model']
                quantile = row['quantile']

                # 提取预测的20个号码
                pred_cols = [f'number_{i}' for i in range(1, 21)]
                predicted_numbers = set(row[pred_cols].values)

                # 计算命中率
                hits = len(predicted_numbers & winning_numbers)
                hit_rate = hits / 20.0

                records.append({
                    'date': pred_date,
                    'actual_date': actual_date,
                    'model': model,
                    'quantile': str(quantile),
                    'hits': hits,
                    'hit_rate': hit_rate,
                    'is_high_density_8': hits >= 8,
                    'is_high_density_9': hits >= 9,
                    'is_high_density_11': hits >= 11,
                    'predicted_numbers': predicted_numbers,
                    'winning_numbers': winning_numbers
                })

        df = pd.DataFrame(records)
        df['date'] = pd.to_datetime(df['date'])
        df['actual_date'] = pd.to_datetime(df['actual_date'])

        print(f"\nBuilt performance database: {len(df)} records")
        print(f"Models: {df['model'].nunique()}")
        print(f"Quantiles: {df['quantile'].nunique()}")
        print(f"Date range: {df['date'].min()} to {df['date'].max()}")

        self.performance_db = df
        return df

    def add_rolling_statistics(self, df: pd.DataFrame, windows: List[int] = [7, 14, 30]) -> pd.DataFrame:
        """添加滚动统计特征"""
        df = df.sort_values(['model', 'quantile', 'date'])

        for window in windows:
            # 滚动均值
            df[f'hit_rate_ma{window}'] = df.groupby(['model', 'quantile'])['hit_rate'].transform(
                lambda x: x.rolling(window, min_periods=1).mean()
            )

            # 滚动标准差
            df[f'hit_rate_std{window}'] = df.groupby(['model', 'quantile'])['hit_rate'].transform(
                lambda x: x.rolling(window, min_periods=2).std()
            )

            # 变异系数
            df[f'hit_rate_cv{window}'] = df[f'hit_rate_std{window}'] / (df[f'hit_rate_ma{window}'] + 1e-6)

        return df

    def detect_streaks(self, df: pd.DataFrame, threshold: int = 8) -> pd.DataFrame:
        """检测连续高/低密度日"""
        df = df.sort_values(['model', 'quantile', 'date'])

        def calculate_streak(series):
            """计算连续高密度日的长度"""
            streaks = []
            current_streak = 0
            for val in series:
                if val:
                    current_streak += 1
                else:
                    current_streak = 0
                streaks.append(current_streak)
            return streaks

        df['high_density_streak'] = df.groupby(['model', 'quantile'])[f'is_high_density_{threshold}'].transform(
            calculate_streak
        )

        return df

    def get_summary_statistics(self, df: pd.DataFrame) -> pd.DataFrame:
        """获取每个模型×分位的汇总统计"""
        summary = df.groupby(['model', 'quantile']).agg({
            'hit_rate': ['mean', 'std', 'min', 'max', 'median'],
            'hits': ['mean', 'std'],
            'is_high_density_8': 'sum',
            'is_high_density_9': 'sum',
            'is_high_density_11': 'sum',
            'date': 'count'
        }).reset_index()

        summary.columns = ['_'.join(col).strip('_') for col in summary.columns.values]
        summary = summary.rename(columns={'date_count': 'total_days'})

        # 计算高密度日频率
        summary['high_density_8_freq'] = summary['is_high_density_8_sum'] / summary['total_days']
        summary['high_density_9_freq'] = summary['is_high_density_9_sum'] / summary['total_days']
        summary['high_density_11_freq'] = summary['is_high_density_11_sum'] / summary['total_days']

        return summary

    def identify_best_performers(self, df: pd.DataFrame, top_n: int = 10) -> pd.DataFrame:
        """识别表现最好的模型×分位组合"""
        summary = self.get_summary_statistics(df)

        # 按平均命中率排序
        best = summary.sort_values('hit_rate_mean', ascending=False).head(top_n)

        return best

    def identify_high_density_candidates(self, df: pd.DataFrame, min_freq: float = 0.1) -> pd.DataFrame:
        """识别有高密度日潜力的模型×分位组合"""
        summary = self.get_summary_statistics(df)

        # 筛选至少有10%的日子达到8/20的组合
        candidates = summary[summary['high_density_8_freq'] >= min_freq].copy()
        candidates = candidates.sort_values('high_density_9_freq', ascending=False)

        return candidates

    def save_database(self, output_file: str = "Data/quantile_performance_db.csv"):
        """保存性能数据库"""
        if self.performance_db is None:
            raise ValueError("Performance database not built yet. Call build_performance_database() first.")

        # 保存时去掉set类型的列
        save_df = self.performance_db.drop(columns=['predicted_numbers', 'winning_numbers'])
        save_df.to_csv(output_file, index=False)
        print(f"Saved performance database to {output_file}")

    def load_database(self, input_file: str = "Data/quantile_performance_db.csv") -> pd.DataFrame:
        """加载性能数据库"""
        df = pd.read_csv(input_file)
        df['date'] = pd.to_datetime(df['date'])
        df['actual_date'] = pd.to_datetime(df['actual_date'])
        self.performance_db = df
        return df


def main():
    """主函数: 构建性能数据库"""
    print("=" * 80)
    print("量化分位性能追踪器 - Phase 1: 数据准备")
    print("=" * 80)

    tracker = QuantilePerformanceTracker()

    # 构建性能数据库 (100期回测窗口)
    print("\n[1/5] Building performance database...")
    df = tracker.build_performance_database(start_date="2025-11-19", end_date="2026-03-08")

    # 添加滚动统计
    print("\n[2/5] Adding rolling statistics...")
    df = tracker.add_rolling_statistics(df, windows=[7, 14, 30])

    # 检测连续高密度日
    print("\n[3/5] Detecting streaks...")
    df = tracker.detect_streaks(df, threshold=8)

    tracker.performance_db = df

    # 保存数据库
    print("\n[4/5] Saving database...")
    tracker.save_database()

    # 生成汇总报告
    print("\n[5/5] Generating summary report...")

    print("\n" + "=" * 80)
    print("SUMMARY STATISTICS")
    print("=" * 80)

    summary = tracker.get_summary_statistics(df)
    print(f"\nTotal model×quantile combinations: {len(summary)}")
    print(f"Average hit rate: {summary['hit_rate_mean'].mean():.3f} ({summary['hit_rate_mean'].mean()*20:.1f}/20)")
    print(f"Best hit rate: {summary['hit_rate_mean'].max():.3f} ({summary['hit_rate_mean'].max()*20:.1f}/20)")
    print(f"Worst hit rate: {summary['hit_rate_mean'].min():.3f} ({summary['hit_rate_mean'].min()*20:.1f}/20)")

    print("\n" + "-" * 80)
    print("HIGH DENSITY DAY STATISTICS")
    print("-" * 80)

    total_days = df['date'].nunique()
    print(f"\nTotal prediction days: {total_days}")
    print(f"Days with ≥8/20: {df[df['is_high_density_8']].shape[0]} ({df[df['is_high_density_8']].shape[0]/len(df)*100:.1f}%)")
    print(f"Days with ≥9/20: {df[df['is_high_density_9']].shape[0]} ({df[df['is_high_density_9']].shape[0]/len(df)*100:.1f}%)")
    print(f"Days with ≥11/20: {df[df['is_high_density_11']].shape[0]} ({df[df['is_high_density_11']].shape[0]/len(df)*100:.1f}%)")

    print("\n" + "-" * 80)
    print("TOP 10 BEST PERFORMERS (by average hit rate)")
    print("-" * 80)

    best = tracker.identify_best_performers(df, top_n=10)
    print("\n", best[['model', 'quantile', 'hit_rate_mean', 'hit_rate_std',
                      'is_high_density_8_sum', 'is_high_density_9_sum', 'total_days']].to_string(index=False))

    print("\n" + "-" * 80)
    print("HIGH DENSITY CANDIDATES (≥10% days with 8/20)")
    print("-" * 80)

    candidates = tracker.identify_high_density_candidates(df, min_freq=0.10)
    print(f"\nFound {len(candidates)} candidates")
    if len(candidates) > 0:
        print("\n", candidates[['model', 'quantile', 'hit_rate_mean',
                                'high_density_8_freq', 'high_density_9_freq',
                                'is_high_density_9_sum', 'total_days']].head(20).to_string(index=False))

    print("\n" + "=" * 80)
    print("Phase 1 Complete! Database saved to Data/quantile_performance_db.csv")
    print("=" * 80)


if __name__ == "__main__":
    main()
