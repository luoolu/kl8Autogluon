#!/usr/bin/env python3
"""
量化分位密度分析 - Phase 3: 特征工程

功能:
1. 时序特征: 星期几、月份、距离上次高密度日天数、动量、加速度
2. 分位收敛度特征: IQR、全距、变异系数、一致性
3. 熵与信息特征: Shannon熵、KL散度、交叉熵
4. 统计对齐度特征: 和值Z-score、分区分布距离、奇偶比差异
5. 跨模型特征: Jaccard相似度、共识强度、分歧度

作者: Claude Opus 4.6
日期: 2026-03-09
"""

import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional
from scipy.stats import entropy
from scipy.spatial.distance import jensenshannon
from collections import Counter
import warnings
warnings.filterwarnings('ignore')


class QuantileFeatureEngineer:
    """量化分位特征工程"""

    def __init__(self,
                 db_file: str = "Data/quantile_performance_db.csv",
                 data_file: str = "Data/kl8_data.csv",
                 forecasted_dir: str = "Forecasted/kl8"):
        self.db_file = Path(db_file)
        self.data_file = Path(data_file)
        self.forecasted_dir = Path(forecasted_dir)
        self.df = None
        self.historical_stats = None

    def load_data(self):
        """加载数据"""
        print("Loading performance database...")
        self.df = pd.read_csv(self.db_file)
        self.df['date'] = pd.to_datetime(self.df['date'])
        self.df['actual_date'] = pd.to_datetime(self.df['actual_date'])

        # 加载历史统计
        print("Loading historical lottery data...")
        hist_df = pd.read_csv(self.data_file)
        hist_df['date'] = pd.to_datetime(hist_df['date'])

        # 计算历史统计基线
        winning_cols = [f'num_{i}' for i in range(1, 21)]
        hist_df['sum'] = hist_df[winning_cols].sum(axis=1)
        hist_df['odd_count'] = hist_df[winning_cols].apply(lambda row: sum(x % 2 == 1 for x in row), axis=1)

        # 分区统计
        def count_zones(row):
            nums = row[winning_cols].values
            z1 = sum(1 for x in nums if 1 <= x <= 20)
            z2 = sum(1 for x in nums if 21 <= x <= 40)
            z3 = sum(1 for x in nums if 41 <= x <= 60)
            z4 = sum(1 for x in nums if 61 <= x <= 80)
            return pd.Series([z1, z2, z3, z4])

        hist_df[['z1', 'z2', 'z3', 'z4']] = hist_df.apply(count_zones, axis=1)

        self.historical_stats = {
            'sum_mean': hist_df['sum'].mean(),
            'sum_std': hist_df['sum'].std(),
            'odd_mean': hist_df['odd_count'].mean(),
            'odd_std': hist_df['odd_count'].std(),
            'zone_mean': [hist_df['z1'].mean(), hist_df['z2'].mean(),
                         hist_df['z3'].mean(), hist_df['z4'].mean()],
            'zone_std': [hist_df['z1'].std(), hist_df['z2'].std(),
                        hist_df['z3'].std(), hist_df['z4'].std()]
        }

        print(f"Loaded {len(self.df)} records")
        return self.df

    def add_temporal_features(self):
        """添加时序特征"""
        print("\n[1/5] Adding temporal features...")

        # 星期几 (0=Monday, 6=Sunday)
        self.df['day_of_week'] = self.df['date'].dt.dayofweek

        # 月份中的日期
        self.df['day_of_month'] = self.df['date'].dt.day

        # 月份
        self.df['month'] = self.df['date'].dt.month

        # 距离上次高密度日的天数
        def days_since_high_density(group):
            days_since = []
            last_high_density_date = None

            for idx, row in group.iterrows():
                if last_high_density_date is None:
                    days_since.append(-1)  # 第一条记录
                else:
                    days_since.append((row['date'] - last_high_density_date).days)

                if row['is_high_density_8']:
                    last_high_density_date = row['date']

            return pd.Series(days_since, index=group.index)

        self.df['days_since_high_density'] = self.df.groupby(['model', 'quantile']).apply(
            days_since_high_density
        ).reset_index(level=[0, 1], drop=True)

        # 命中率动量 (一阶差分)
        self.df['hit_rate_momentum'] = self.df.groupby(['model', 'quantile'])['hit_rate'].diff()

        # 命中率加速度 (二阶差分)
        self.df['hit_rate_acceleration'] = self.df.groupby(['model', 'quantile'])['hit_rate_momentum'].diff()

        print(f"Added temporal features: day_of_week, day_of_month, month, days_since_high_density, momentum, acceleration")

    def add_quantile_convergence_features(self):
        """添加分位收敛度特征"""
        print("\n[2/5] Adding quantile convergence features...")

        # 对每个日期×模型，计算不同分位的统计
        convergence_features = []

        for (date, model), group in self.df.groupby(['date', 'model']):
            hit_rates = group['hit_rate'].values

            # IQR (四分位距)
            q75, q25 = np.percentile(hit_rates, [75, 25])
            iqr = q75 - q25

            # 全距
            range_val = hit_rates.max() - hit_rates.min()

            # 变异系数
            cv = hit_rates.std() / (hit_rates.mean() + 1e-6)

            # 一致性得分 (标准差的倒数)
            consistency = 1.0 / (hit_rates.std() + 1e-6)

            for _, row in group.iterrows():
                convergence_features.append({
                    'date': date,
                    'model': model,
                    'quantile': row['quantile'],
                    'quantile_iqr': iqr,
                    'quantile_range': range_val,
                    'quantile_cv': cv,
                    'quantile_consistency': consistency
                })

        conv_df = pd.DataFrame(convergence_features)
        self.df = self.df.merge(conv_df, on=['date', 'model', 'quantile'], how='left')

        print(f"Added quantile convergence features: iqr, range, cv, consistency")

    def add_entropy_features(self):
        """添加熵与信息特征"""
        print("\n[3/5] Adding entropy and information features...")

        # 需要加载预测文件来计算预测分布的熵
        entropy_features = []

        for date_str in self.df['date'].dt.strftime('%Y-%m-%d').unique():
            pred_file = self.forecasted_dir / date_str / "predictions.csv"
            if not pred_file.exists():
                continue

            pred_df = pd.read_csv(pred_file)

            for _, row in pred_df.iterrows():
                model = row['model']
                quantile = row['quantile']

                # 提取预测的20个号码
                pred_cols = [f'number_{i}' for i in range(1, 21)]
                predicted_numbers = row[pred_cols].values

                # 计算预测分布 (80个号码的概率分布)
                pred_dist = np.zeros(80)
                for num in predicted_numbers:
                    if 1 <= num <= 80:
                        pred_dist[num - 1] = 1.0 / 20.0

                # Shannon熵
                shannon_ent = entropy(pred_dist + 1e-10)

                # 与均匀分布的KL散度
                uniform_dist = np.ones(80) / 80.0
                kl_div = entropy(pred_dist + 1e-10, uniform_dist + 1e-10)

                # 与历史分布的JS散度 (对称KL散度)
                # 简化: 假设历史分布也是均匀的
                js_div = jensenshannon(pred_dist + 1e-10, uniform_dist + 1e-10)

                entropy_features.append({
                    'date': date_str,
                    'model': model,
                    'quantile': str(quantile),
                    'shannon_entropy': shannon_ent,
                    'kl_divergence': kl_div,
                    'js_divergence': js_div
                })

        entropy_df = pd.DataFrame(entropy_features)
        entropy_df['date'] = pd.to_datetime(entropy_df['date'])

        self.df = self.df.merge(entropy_df, on=['date', 'model', 'quantile'], how='left')

        print(f"Added entropy features: shannon_entropy, kl_divergence, js_divergence")

    def add_statistical_alignment_features(self):
        """添加统计对齐度特征"""
        print("\n[4/5] Adding statistical alignment features...")

        alignment_features = []

        for date_str in self.df['date'].dt.strftime('%Y-%m-%d').unique():
            pred_file = self.forecasted_dir / date_str / "predictions.csv"
            if not pred_file.exists():
                continue

            pred_df = pd.read_csv(pred_file)

            for _, row in pred_df.iterrows():
                model = row['model']
                quantile = row['quantile']

                # 提取预测的20个号码
                pred_cols = [f'number_{i}' for i in range(1, 21)]
                predicted_numbers = row[pred_cols].values

                # 和值
                pred_sum = predicted_numbers.sum()
                sum_zscore = (pred_sum - self.historical_stats['sum_mean']) / self.historical_stats['sum_std']

                # 奇偶比
                pred_odd_count = sum(1 for x in predicted_numbers if x % 2 == 1)
                odd_zscore = (pred_odd_count - self.historical_stats['odd_mean']) / self.historical_stats['odd_std']

                # 分区分布
                z1 = sum(1 for x in predicted_numbers if 1 <= x <= 20)
                z2 = sum(1 for x in predicted_numbers if 21 <= x <= 40)
                z3 = sum(1 for x in predicted_numbers if 41 <= x <= 60)
                z4 = sum(1 for x in predicted_numbers if 61 <= x <= 80)

                zone_zscores = [
                    (z1 - self.historical_stats['zone_mean'][0]) / self.historical_stats['zone_std'][0],
                    (z2 - self.historical_stats['zone_mean'][1]) / self.historical_stats['zone_std'][1],
                    (z3 - self.historical_stats['zone_mean'][2]) / self.historical_stats['zone_std'][2],
                    (z4 - self.historical_stats['zone_mean'][3]) / self.historical_stats['zone_std'][3]
                ]

                # 分区Z-score的绝对值之和 (衡量整体偏离程度)
                zone_deviation = sum(abs(z) for z in zone_zscores)

                alignment_features.append({
                    'date': date_str,
                    'model': model,
                    'quantile': str(quantile),
                    'sum_zscore': sum_zscore,
                    'odd_zscore': odd_zscore,
                    'zone_deviation': zone_deviation,
                    'z1_zscore': zone_zscores[0],
                    'z2_zscore': zone_zscores[1],
                    'z3_zscore': zone_zscores[2],
                    'z4_zscore': zone_zscores[3]
                })

        alignment_df = pd.DataFrame(alignment_features)
        alignment_df['date'] = pd.to_datetime(alignment_df['date'])

        self.df = self.df.merge(alignment_df, on=['date', 'model', 'quantile'], how='left')

        print(f"Added statistical alignment features: sum_zscore, odd_zscore, zone_deviation, z1-z4_zscore")

    def add_cross_model_features(self):
        """添加跨模型特征"""
        print("\n[5/5] Adding cross-model features...")

        cross_model_features = []

        for date_str in self.df['date'].dt.strftime('%Y-%m-%d').unique():
            pred_file = self.forecasted_dir / date_str / "predictions.csv"
            if not pred_file.exists():
                continue

            pred_df = pd.read_csv(pred_file)

            # 对每个分位，计算跨模型特征
            for quantile in pred_df['quantile'].unique():
                quantile_group = pred_df[pred_df['quantile'] == quantile]

                # 收集所有模型的预测
                all_predictions = []
                for _, row in quantile_group.iterrows():
                    pred_cols = [f'number_{i}' for i in range(1, 21)]
                    predicted_numbers = set(row[pred_cols].values)
                    all_predictions.append(predicted_numbers)

                # 计算跨模型Jaccard相似度 (平均)
                jaccard_sims = []
                for i in range(len(all_predictions)):
                    for j in range(i + 1, len(all_predictions)):
                        intersection = len(all_predictions[i] & all_predictions[j])
                        union = len(all_predictions[i] | all_predictions[j])
                        jaccard_sims.append(intersection / union if union > 0 else 0)

                avg_jaccard = np.mean(jaccard_sims) if jaccard_sims else 0

                # 模型共识强度 (所有模型预测的号码的交集大小)
                consensus = set.intersection(*all_predictions) if all_predictions else set()
                consensus_strength = len(consensus)

                # 模型分歧度 (并集大小 - 交集大小)
                union_set = set.union(*all_predictions) if all_predictions else set()
                divergence = len(union_set) - len(consensus)

                # 为该分位的每个模型添加特征
                for _, row in quantile_group.iterrows():
                    cross_model_features.append({
                        'date': date_str,
                        'model': row['model'],
                        'quantile': str(quantile),
                        'avg_jaccard_similarity': avg_jaccard,
                        'consensus_strength': consensus_strength,
                        'model_divergence': divergence
                    })

        cross_df = pd.DataFrame(cross_model_features)
        cross_df['date'] = pd.to_datetime(cross_df['date'])

        self.df = self.df.merge(cross_df, on=['date', 'model', 'quantile'], how='left')

        print(f"Added cross-model features: avg_jaccard_similarity, consensus_strength, model_divergence")

    def create_target_variable(self):
        """创建目标变量"""
        print("\nCreating target variables...")

        # 已有的目标变量
        # is_high_density_8, is_high_density_9, is_high_density_11

        # 添加连续目标变量
        self.df['target_hit_rate'] = self.df['hit_rate']
        self.df['target_hits'] = self.df['hits']

        print("Target variables: is_high_density_8/9/11, target_hit_rate, target_hits")

    def get_feature_summary(self):
        """获取特征汇总"""
        print("\n" + "="*80)
        print("FEATURE ENGINEERING SUMMARY")
        print("="*80)

        # 特征分类
        temporal_features = ['day_of_week', 'day_of_month', 'month', 'days_since_high_density',
                            'hit_rate_momentum', 'hit_rate_acceleration']

        rolling_features = [col for col in self.df.columns if 'ma' in col or 'std' in col or 'cv' in col]

        quantile_features = ['quantile_iqr', 'quantile_range', 'quantile_cv', 'quantile_consistency']

        entropy_features = ['shannon_entropy', 'kl_divergence', 'js_divergence']

        alignment_features = ['sum_zscore', 'odd_zscore', 'zone_deviation',
                             'z1_zscore', 'z2_zscore', 'z3_zscore', 'z4_zscore']

        cross_model_features = ['avg_jaccard_similarity', 'consensus_strength', 'model_divergence']

        all_features = (temporal_features + rolling_features + quantile_features +
                       entropy_features + alignment_features + cross_model_features)

        print(f"\nTotal features: {len(all_features)}")
        print(f"  - Temporal: {len(temporal_features)}")
        print(f"  - Rolling statistics: {len(rolling_features)}")
        print(f"  - Quantile convergence: {len(quantile_features)}")
        print(f"  - Entropy & information: {len(entropy_features)}")
        print(f"  - Statistical alignment: {len(alignment_features)}")
        print(f"  - Cross-model: {len(cross_model_features)}")

        # 检查缺失值
        print(f"\nMissing values:")
        missing = self.df[all_features].isnull().sum()
        missing = missing[missing > 0].sort_values(ascending=False)
        if len(missing) > 0:
            print(missing)
        else:
            print("  No missing values!")

        return all_features

    def save_features(self, output_file: str = "Data/quantile_features.csv"):
        """保存特征数据"""
        print(f"\nSaving features to {output_file}...")
        self.df.to_csv(output_file, index=False)
        print(f"Saved {len(self.df)} records with {len(self.df.columns)} columns")

    def run_pipeline(self):
        """运行完整的特征工程pipeline"""
        print("="*80)
        print("量化分位密度分析 - Phase 3: 特征工程")
        print("="*80)

        # 加载数据
        self.load_data()

        # 添加各类特征
        self.add_temporal_features()
        self.add_quantile_convergence_features()
        self.add_entropy_features()
        self.add_statistical_alignment_features()
        self.add_cross_model_features()

        # 创建目标变量
        self.create_target_variable()

        # 获取特征汇总
        all_features = self.get_feature_summary()

        # 保存
        self.save_features()

        print("\n" + "="*80)
        print("Feature Engineering Complete!")
        print("="*80)

        return self.df, all_features


def main():
    """主函数"""
    engineer = QuantileFeatureEngineer()
    df, features = engineer.run_pipeline()

    print(f"\nReady for modeling with {len(features)} features!")
    print(f"Dataset shape: {df.shape}")
    print(f"Target distribution (is_high_density_9): {df['is_high_density_9'].value_counts().to_dict()}")


if __name__ == "__main__":
    main()
