#!/usr/bin/env python3
"""
量化分位密度评分器 - Phase 4集成模块

功能:
1. 加载训练好的高密度预测模型
2. 为给定日期的所有模型×分位计算特征
3. 输出高密度概率 (0-1之间)

集成到accuracy_first_engine.py，用于增强号码选择

作者: Claude Opus 4.6
日期: 2026-03-09
"""

import pandas as pd
import numpy as np
from pathlib import Path
import joblib
import json
import warnings
from datetime import datetime, timedelta
from collections import Counter
warnings.filterwarnings('ignore')

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_ROOT / "research" / "models"
DATA_FILE = PROJECT_ROOT / "Data" / "kl8_data.csv"
PRED_DIR = PROJECT_ROOT / "Forecasted" / "kl8"


class QuantileDensityScorer:
    """量化分位密度评分器"""

    def __init__(self):
        """初始化，加载模型"""
        self.model = None
        self.scaler = None
        self.feature_cols = None
        self.metadata = None
        self._load_model()

    def _load_model(self):
        """加载训练好的模型"""
        try:
            self.model = joblib.load(MODEL_DIR / "quantile_density_classifier.pkl")
            self.scaler = joblib.load(MODEL_DIR / "quantile_density_scaler.pkl")

            with open(MODEL_DIR / "feature_columns.json", 'r') as f:
                self.feature_cols = json.load(f)

            with open(MODEL_DIR / "model_metadata.json", 'r') as f:
                self.metadata = json.load(f)

            print(f"✓ Loaded quantile density model (AUC: {self.metadata['test_auc_roc']:.4f})")
        except Exception as e:
            print(f"✗ Failed to load quantile density model: {e}")
            raise

    def compute_features_for_date(self, target_date, lookback_days=30):
        """
        为给定日期的所有模型×分位计算特征

        Args:
            target_date: 目标日期 (str, 'YYYY-MM-DD')
            lookback_days: 回溯天数 (用于计算滚动统计)

        Returns:
            DataFrame with columns: [model, quantile, feature1, feature2, ...]
        """
        # 加载历史中奖数据
        df_lottery = pd.read_csv(DATA_FILE)
        df_lottery['date'] = pd.to_datetime(df_lottery['date'])
        df_lottery = df_lottery.sort_values('date')

        target_dt = pd.to_datetime(target_date)

        # 获取历史预测日期列表
        history_dates = []
        current_date = target_dt - timedelta(days=1)
        for _ in range(lookback_days):
            date_str = current_date.strftime('%Y-%m-%d')
            pred_file = PRED_DIR / date_str / "predictions.csv"
            if pred_file.exists():
                history_dates.append(date_str)
            current_date -= timedelta(days=1)

        history_dates = sorted(history_dates)

        if len(history_dates) < 7:
            print(f"⚠️  Warning: Only {len(history_dates)} historical predictions found (need ≥7)")

        print(f"  Found {len(history_dates)} days with predictions (from {history_dates[0] if history_dates else 'N/A'} to {history_dates[-1] if history_dates else 'N/A'})")

        # 收集历史性能数据
        performance_records = []

        for date_str in history_dates:
            # 加载预测
            pred_file = PRED_DIR / date_str / "predictions.csv"
            df_pred = pd.read_csv(pred_file)

            # 加载实际中奖号码
            actual_row = df_lottery[df_lottery['date'] == pd.to_datetime(date_str)]
            if len(actual_row) == 0:
                continue

            actual_numbers = set()
            for col in actual_row.columns:
                if col.startswith('num_') and col[4:].isdigit():
                    actual_numbers.add(int(actual_row[col].iloc[0]))

            # 计算每个模型×分位的命中数
            for _, row in df_pred.iterrows():
                model = row['model']
                quantile = str(row['quantile'])

                # 提取预测号码 (number_1 到 number_20)
                pred_numbers = set()
                for i in range(1, 21):
                    col_name = f'number_{i}'
                    if col_name in row and pd.notna(row[col_name]):
                        pred_numbers.add(int(row[col_name]))

                if len(pred_numbers) == 0:
                    continue

                # 计算命中数
                hits = len(pred_numbers & actual_numbers)
                hit_rate = hits / 20.0

                performance_records.append({
                    'date': date_str,
                    'model': model,
                    'quantile': quantile,
                    'hits': hits,
                    'hit_rate': hit_rate
                })

        if len(performance_records) == 0:
            print(f"✗ No performance records found for {target_date}")
            return None

        df_perf = pd.DataFrame(performance_records)
        print(f"✓ Collected {len(df_perf)} performance records from {len(history_dates)} days")

        # 计算特征
        features_list = []

        for model in df_perf['model'].unique():
            for quantile in df_perf['quantile'].unique():
                mask = (df_perf['model'] == model) & (df_perf['quantile'] == quantile)
                subset = df_perf[mask].sort_values('date')

                if len(subset) == 0:
                    continue

                # 调试：检查第一个组合
                if len(features_list) == 0:
                    print(f"\n  Debug first combination: {model}_{quantile}")
                    print(f"    Subset length: {len(subset)}")
                    print(f"    Hit rate range: [{subset['hit_rate'].min():.3f}, {subset['hit_rate'].max():.3f}]")
                    print(f"    Hit rate mean: {subset['hit_rate'].mean():.3f}")

                features = self._compute_features(subset, target_dt)

                # 调试：检查第一个特征
                if len(features_list) == 0:
                    print(f"    Computed features sample:")
                    for k, v in list(features.items())[:8]:
                        print(f"      {k}: {v}")

                features['model'] = model
                features['quantile'] = quantile
                features_list.append(features)

        if len(features_list) == 0:
            return None

        df_features = pd.DataFrame(features_list)

        # 确保所有特征列存在
        for col in self.feature_cols:
            if col not in df_features.columns:
                df_features[col] = 0

        # 调试：显示特征统计
        print(f"✓ Computed features for {len(df_features)} model×quantile combinations")
        print(f"  Feature stats (first 5 features):")
        for col in self.feature_cols[:5]:
            if col in df_features.columns:
                print(f"    {col}: mean={df_features[col].mean():.4f}, std={df_features[col].std():.4f}")

        return df_features

    def _compute_features(self, subset, target_dt):
        """计算单个模型×分位的特征"""
        features = {}

        # 时序特征
        features['day_of_week'] = target_dt.dayofweek
        features['day_of_month'] = target_dt.day
        features['month'] = target_dt.month

        # 滚动统计特征 (14天、30天)
        if len(subset) >= 14:
            recent_14 = subset['hit_rate'].tail(14)
            features['hit_rate_std14'] = float(recent_14.std())
            mean_14 = recent_14.mean()
            features['hit_rate_cv14'] = float(recent_14.std() / (mean_14 + 1e-10)) if mean_14 > 0 else 0
        else:
            features['hit_rate_std14'] = 0
            features['hit_rate_cv14'] = 0

        if len(subset) >= 30:
            recent_30 = subset['hit_rate'].tail(30)
            features['hit_rate_ma30'] = float(recent_30.mean())
            features['hit_rate_std30'] = float(recent_30.std())
            mean_30 = recent_30.mean()
            features['hit_rate_cv30'] = float(recent_30.std() / (mean_30 + 1e-10)) if mean_30 > 0 else 0
        else:
            features['hit_rate_ma30'] = 0
            features['hit_rate_std30'] = 0
            features['hit_rate_cv30'] = 0

        # 分位收敛度特征
        overall_std = subset['hit_rate'].std()
        overall_mean = subset['hit_rate'].mean()
        features['quantile_cv'] = float(overall_std / (overall_mean + 1e-10)) if overall_mean > 0 else 0
        features['quantile_consistency'] = float(1.0 / (features['quantile_cv'] + 1e-10))

        # 使用四分位距作为代理
        q75 = subset['hit_rate'].quantile(0.75)
        q25 = subset['hit_rate'].quantile(0.25)
        features['quantile_iqr'] = float(q75 - q25)
        features['quantile_range'] = float(subset['hit_rate'].max() - subset['hit_rate'].min())

        # 熵与信息特征
        hit_rates = subset['hit_rate'].values
        if len(hit_rates) > 0 and hit_rates.sum() > 0:
            # 归一化为概率分布
            probs = hit_rates / hit_rates.sum()
            probs = probs[probs > 0]
            features['shannon_entropy'] = float(-np.sum(probs * np.log(probs + 1e-10)))
        else:
            features['shannon_entropy'] = 0

        # KL散度和JS散度 (与均匀分布比较)
        uniform_prob = 1.0 / len(hit_rates) if len(hit_rates) > 0 else 0
        if len(hit_rates) > 0 and hit_rates.sum() > 0:
            probs = hit_rates / hit_rates.sum()
            probs = np.clip(probs, 1e-10, 1.0)
            features['kl_divergence'] = float(np.sum(probs * np.log(probs / uniform_prob)))

            # JS散度
            m = 0.5 * (probs + uniform_prob)
            js_div = 0.5 * np.sum(probs * np.log(probs / m)) + 0.5 * np.sum(uniform_prob * np.log(uniform_prob / m))
            features['js_divergence'] = float(js_div)
        else:
            features['kl_divergence'] = 0
            features['js_divergence'] = 0

        # 统计对齐度特征 (占位，实际应用中需要预测号码的统计特征)
        features['sum_zscore'] = 0
        features['odd_zscore'] = 0
        features['zone_deviation'] = 0
        features['z1_zscore'] = 0
        features['z2_zscore'] = 0
        features['z3_zscore'] = 0
        features['z4_zscore'] = 0

        # 跨模型特征 (占位)
        features['avg_jaccard_similarity'] = 0
        features['consensus_strength'] = 0
        features['model_divergence'] = 0

        return features

    def score_all_combinations(self, target_date, lookback_days=30):
        """
        为给定日期的所有模型×分位计算高密度概率

        Args:
            target_date: 目标日期 (str, 'YYYY-MM-DD')
            lookback_days: 回溯天数

        Returns:
            Dict[str, float]: {'model_quantile': probability, ...}
        """
        df_features = self.compute_features_for_date(target_date, lookback_days)

        if df_features is None or len(df_features) == 0:
            print(f"✗ No features computed for {target_date}")
            return {}

        # 提取特征矩阵
        X = df_features[self.feature_cols].fillna(0).values

        # 标准化
        X_scaled = self.scaler.transform(X)

        # 预测概率
        probs = self.model.predict_proba(X_scaled)[:, 1]

        # 构建结果字典
        scores = {}
        for i, row in df_features.iterrows():
            key = f"{row['model']}_{row['quantile']}"
            scores[key] = float(probs[i])

        return scores

    def get_high_density_combinations(self, target_date, threshold=0.7, lookback_days=30):
        """
        获取高密度概率超过阈值的模型×分位组合

        Args:
            target_date: 目标日期
            threshold: 概率阈值 (默认0.7)
            lookback_days: 回溯天数

        Returns:
            List[Tuple[str, float]]: [(model_quantile, probability), ...]
        """
        scores = self.score_all_combinations(target_date, lookback_days)

        high_density = [(k, v) for k, v in scores.items() if v >= threshold]
        high_density = sorted(high_density, key=lambda x: -x[1])

        return high_density


def main():
    """测试函数"""
    print("="*80)
    print("Quantile Density Scorer - Test")
    print("="*80)

    scorer = QuantileDensityScorer()

    # 测试日期: 2026-03-08 (最近一天)
    test_date = "2026-03-08"

    print(f"\nScoring all model×quantile combinations for {test_date}...")
    scores = scorer.score_all_combinations(test_date, lookback_days=50)  # 增加到50天

    if len(scores) == 0:
        print("✗ No scores computed")
        return

    print(f"\n✓ Computed {len(scores)} scores")

    # 显示Top 10高密度组合
    sorted_scores = sorted(scores.items(), key=lambda x: -x[1])

    print("\nTop 10 High Density Combinations:")
    print(f"{'Rank':<6} {'Model×Quantile':<40} {'Probability':>12}")
    print("-" * 60)
    for i, (combo, prob) in enumerate(sorted_scores[:10], 1):
        print(f"{i:<6} {combo:<40} {prob:>12.4f}")

    # 显示高密度组合 (threshold=0.7)
    high_density = scorer.get_high_density_combinations(test_date, threshold=0.7)

    print(f"\nHigh Density Combinations (prob ≥ 0.7): {len(high_density)}")
    for combo, prob in high_density:
        print(f"  {combo}: {prob:.4f}")

    print("\n" + "="*80)
    print("Test Complete!")
    print("="*80)


if __name__ == "__main__":
    main()
