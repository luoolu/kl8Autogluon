#!/usr/bin/env python3
"""
量化分位密度分析 - Phase 2: 探索性分析

功能:
1. 可视化模型×分位热力图 (100天 × 90组合)
2. 识别高密度模式和时序聚类
3. 分析特征与高密度日的相关性
4. 时序分析: ACF/PACF, 季节分解

作者: Claude Opus 4.6
日期: 2026-03-09
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from scipy import stats
from statsmodels.tsa.stattools import acf, pacf
from statsmodels.tsa.seasonal import seasonal_decompose
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial Unicode MS', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False


class QuantileDensityAnalyzer:
    """量化分位密度探索性分析"""

    def __init__(self, db_file: str = "Data/quantile_performance_db.csv"):
        self.db_file = Path(db_file)
        self.df = None
        self.output_dir = Path("research/figures")
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def load_data(self):
        """加载性能数据库"""
        print("Loading performance database...")
        self.df = pd.read_csv(self.db_file)
        self.df['date'] = pd.to_datetime(self.df['date'])
        self.df['actual_date'] = pd.to_datetime(self.df['actual_date'])
        print(f"Loaded {len(self.df)} records")
        return self.df

    def plot_heatmap(self, metric='hit_rate', figsize=(20, 12)):
        """绘制模型×分位热力图"""
        print(f"\nGenerating heatmap for {metric}...")

        # 创建透视表
        pivot = self.df.pivot_table(
            values=metric,
            index=['model', 'quantile'],
            columns='date',
            aggfunc='mean'
        )

        # 创建图形
        fig, ax = plt.subplots(figsize=figsize)

        # 绘制热力图
        sns.heatmap(pivot, cmap='RdYlGn', center=0.25, vmin=0.1, vmax=0.4,
                   cbar_kws={'label': 'Hit Rate'}, ax=ax)

        ax.set_title(f'Model×Quantile Hit Rate Heatmap (100 days)', fontsize=16, pad=20)
        ax.set_xlabel('Date', fontsize=12)
        ax.set_ylabel('Model × Quantile', fontsize=12)

        # 旋转x轴标签
        plt.xticks(rotation=90, ha='right')
        plt.yticks(rotation=0)

        plt.tight_layout()
        output_file = self.output_dir / f'heatmap_{metric}.png'
        plt.savefig(output_file, dpi=150, bbox_inches='tight')
        print(f"Saved to {output_file}")
        plt.close()

    def plot_high_density_distribution(self):
        """绘制高密度日分布"""
        print("\nAnalyzing high density day distribution...")

        fig, axes = plt.subplots(2, 2, figsize=(16, 12))

        # 1. 每个模型×分位的高密度日频率
        summary = self.df.groupby(['model', 'quantile']).agg({
            'is_high_density_8': 'sum',
            'is_high_density_9': 'sum',
            'date': 'count'
        }).reset_index()
        summary['freq_8'] = summary['is_high_density_8'] / summary['date']
        summary['freq_9'] = summary['is_high_density_9'] / summary['date']
        summary['model_quantile'] = summary['model'] + '_' + summary['quantile'].astype(str)

        # 排序
        summary = summary.sort_values('freq_9', ascending=False)

        # 绘制频率分布
        ax = axes[0, 0]
        x = np.arange(len(summary))
        ax.bar(x, summary['freq_8'], alpha=0.6, label='≥8/20')
        ax.bar(x, summary['freq_9'], alpha=0.8, label='≥9/20')
        ax.set_xlabel('Model × Quantile (sorted by ≥9/20 freq)', fontsize=10)
        ax.set_ylabel('Frequency', fontsize=10)
        ax.set_title('High Density Day Frequency by Model×Quantile', fontsize=12)
        ax.legend()
        ax.grid(axis='y', alpha=0.3)

        # 2. 每日高密度事件数量
        ax = axes[0, 1]
        daily_counts = self.df.groupby('date').agg({
            'is_high_density_8': 'sum',
            'is_high_density_9': 'sum'
        }).reset_index()

        ax.plot(daily_counts['date'], daily_counts['is_high_density_8'],
               label='≥8/20 events', alpha=0.7, linewidth=2)
        ax.plot(daily_counts['date'], daily_counts['is_high_density_9'],
               label='≥9/20 events', alpha=0.7, linewidth=2)
        ax.set_xlabel('Date', fontsize=10)
        ax.set_ylabel('Number of Events', fontsize=10)
        ax.set_title('Daily High Density Events Over Time', fontsize=12)
        ax.legend()
        ax.grid(alpha=0.3)
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')

        # 3. 命中率分布直方图
        ax = axes[1, 0]
        ax.hist(self.df['hit_rate'], bins=30, alpha=0.7, edgecolor='black')
        ax.axvline(8/20, color='red', linestyle='--', linewidth=2, label='8/20 threshold')
        ax.axvline(9/20, color='darkred', linestyle='--', linewidth=2, label='9/20 threshold')
        ax.axvline(self.df['hit_rate'].mean(), color='blue', linestyle='-',
                  linewidth=2, label=f'Mean: {self.df["hit_rate"].mean():.3f}')
        ax.set_xlabel('Hit Rate', fontsize=10)
        ax.set_ylabel('Frequency', fontsize=10)
        ax.set_title('Hit Rate Distribution (All Model×Quantile×Day)', fontsize=12)
        ax.legend()
        ax.grid(axis='y', alpha=0.3)

        # 4. Top performers的命中率时序
        ax = axes[1, 1]
        top_performers = summary.head(5)
        for _, row in top_performers.iterrows():
            model_q = row['model_quantile']
            model, quantile = row['model'], str(row['quantile'])
            subset = self.df[(self.df['model'] == model) & (self.df['quantile'] == quantile)]
            subset = subset.sort_values('date')
            ax.plot(subset['date'], subset['hit_rate'], label=model_q, alpha=0.7, linewidth=1.5)

        ax.axhline(8/20, color='red', linestyle='--', alpha=0.5, linewidth=1)
        ax.set_xlabel('Date', fontsize=10)
        ax.set_ylabel('Hit Rate', fontsize=10)
        ax.set_title('Top 5 Performers Hit Rate Over Time', fontsize=12)
        ax.legend(fontsize=8, loc='best')
        ax.grid(alpha=0.3)
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')

        plt.tight_layout()
        output_file = self.output_dir / 'high_density_distribution.png'
        plt.savefig(output_file, dpi=150, bbox_inches='tight')
        print(f"Saved to {output_file}")
        plt.close()

    def analyze_temporal_clustering(self):
        """分析高密度日的时序聚类"""
        print("\nAnalyzing temporal clustering...")

        # 对每个模型×分位，分析高密度日是否聚类
        results = []

        for (model, quantile), group in self.df.groupby(['model', 'quantile']):
            group = group.sort_values('date')

            # 计算高密度日之间的间隔
            high_density_dates = group[group['is_high_density_8']]['date'].values
            if len(high_density_dates) < 2:
                continue

            intervals = np.diff(high_density_dates).astype('timedelta64[D]').astype(int)

            # 统计
            results.append({
                'model': model,
                'quantile': quantile,
                'n_high_density': len(high_density_dates),
                'mean_interval': intervals.mean(),
                'std_interval': intervals.std(),
                'min_interval': intervals.min(),
                'max_interval': intervals.max()
            })

        results_df = pd.DataFrame(results)

        # 绘制间隔分布
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))

        ax = axes[0]
        ax.hist(results_df['mean_interval'], bins=20, alpha=0.7, edgecolor='black')
        ax.set_xlabel('Mean Interval (days)', fontsize=12)
        ax.set_ylabel('Frequency', fontsize=12)
        ax.set_title('Distribution of Mean Intervals Between High Density Days', fontsize=14)
        ax.grid(axis='y', alpha=0.3)

        ax = axes[1]
        ax.scatter(results_df['n_high_density'], results_df['mean_interval'], alpha=0.6, s=100)
        ax.set_xlabel('Number of High Density Days', fontsize=12)
        ax.set_ylabel('Mean Interval (days)', fontsize=12)
        ax.set_title('High Density Frequency vs Interval', fontsize=14)
        ax.grid(alpha=0.3)

        plt.tight_layout()
        output_file = self.output_dir / 'temporal_clustering.png'
        plt.savefig(output_file, dpi=150, bbox_inches='tight')
        print(f"Saved to {output_file}")
        plt.close()

        return results_df

    def analyze_autocorrelation(self, top_n=6):
        """分析命中率的自相关性"""
        print("\nAnalyzing autocorrelation...")

        # 选择top performers
        summary = self.df.groupby(['model', 'quantile']).agg({
            'hit_rate': 'mean',
            'is_high_density_9': 'sum'
        }).reset_index()
        summary = summary.sort_values('is_high_density_9', ascending=False).head(top_n)

        fig, axes = plt.subplots(top_n, 2, figsize=(16, 3*top_n))

        for idx, (_, row) in enumerate(summary.iterrows()):
            model, quantile = row['model'], str(row['quantile'])
            subset = self.df[(self.df['model'] == model) & (self.df['quantile'] == quantile)]
            subset = subset.sort_values('date')

            hit_rates = subset['hit_rate'].values

            # ACF
            ax = axes[idx, 0]
            acf_vals = acf(hit_rates, nlags=20, fft=True)
            ax.stem(range(len(acf_vals)), acf_vals, basefmt=' ')
            ax.axhline(0, color='black', linewidth=0.8)
            ax.axhline(1.96/np.sqrt(len(hit_rates)), color='red', linestyle='--', alpha=0.5)
            ax.axhline(-1.96/np.sqrt(len(hit_rates)), color='red', linestyle='--', alpha=0.5)
            ax.set_xlabel('Lag', fontsize=10)
            ax.set_ylabel('ACF', fontsize=10)
            ax.set_title(f'{model}_{quantile} - Autocorrelation', fontsize=11)
            ax.grid(alpha=0.3)

            # PACF
            ax = axes[idx, 1]
            pacf_vals = pacf(hit_rates, nlags=20)
            ax.stem(range(len(pacf_vals)), pacf_vals, basefmt=' ')
            ax.axhline(0, color='black', linewidth=0.8)
            ax.axhline(1.96/np.sqrt(len(hit_rates)), color='red', linestyle='--', alpha=0.5)
            ax.axhline(-1.96/np.sqrt(len(hit_rates)), color='red', linestyle='--', alpha=0.5)
            ax.set_xlabel('Lag', fontsize=10)
            ax.set_ylabel('PACF', fontsize=10)
            ax.set_title(f'{model}_{quantile} - Partial Autocorrelation', fontsize=11)
            ax.grid(alpha=0.3)

        plt.tight_layout()
        output_file = self.output_dir / 'autocorrelation_analysis.png'
        plt.savefig(output_file, dpi=150, bbox_inches='tight')
        print(f"Saved to {output_file}")
        plt.close()

    def correlation_with_features(self):
        """分析命中率与滚动统计特征的相关性"""
        print("\nAnalyzing correlation with rolling features...")

        # 选择数值特征
        feature_cols = [col for col in self.df.columns if 'ma' in col or 'std' in col or 'cv' in col]
        feature_cols.append('hit_rate')

        # 计算相关矩阵
        corr_matrix = self.df[feature_cols].corr()

        # 绘制热力图
        fig, ax = plt.subplots(figsize=(12, 10))
        sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm',
                   center=0, square=True, ax=ax, cbar_kws={'label': 'Correlation'})
        ax.set_title('Correlation Matrix: Hit Rate vs Rolling Features', fontsize=14, pad=20)

        plt.tight_layout()
        output_file = self.output_dir / 'feature_correlation.png'
        plt.savefig(output_file, dpi=150, bbox_inches='tight')
        print(f"Saved to {output_file}")
        plt.close()

    def generate_summary_report(self):
        """生成汇总报告"""
        print("\n" + "="*80)
        print("EXPLORATORY ANALYSIS SUMMARY")
        print("="*80)

        # 基本统计
        print(f"\nTotal records: {len(self.df)}")
        print(f"Date range: {self.df['date'].min()} to {self.df['date'].max()}")
        print(f"Models: {self.df['model'].nunique()}")
        print(f"Quantiles: {self.df['quantile'].nunique()}")

        # 高密度日统计
        print("\n" + "-"*80)
        print("HIGH DENSITY DAY STATISTICS")
        print("-"*80)

        total_records = len(self.df)
        print(f"\nRecords with ≥8/20: {self.df['is_high_density_8'].sum()} ({self.df['is_high_density_8'].sum()/total_records*100:.1f}%)")
        print(f"Records with ≥9/20: {self.df['is_high_density_9'].sum()} ({self.df['is_high_density_9'].sum()/total_records*100:.1f}%)")
        print(f"Records with ≥11/20: {self.df['is_high_density_11'].sum()} ({self.df['is_high_density_11'].sum()/total_records*100:.1f}%)")

        # 识别最佳候选
        print("\n" + "-"*80)
        print("TOP CANDIDATES FOR HIGH DENSITY PREDICTION")
        print("-"*80)

        summary = self.df.groupby(['model', 'quantile']).agg({
            'hit_rate': ['mean', 'std'],
            'is_high_density_8': 'sum',
            'is_high_density_9': 'sum',
            'date': 'count'
        }).reset_index()
        summary.columns = ['model', 'quantile', 'hit_rate_mean', 'hit_rate_std',
                          'n_high_8', 'n_high_9', 'total_days']
        summary['freq_9'] = summary['n_high_9'] / summary['total_days']

        # 筛选至少有5次≥9/20的组合
        candidates = summary[summary['n_high_9'] >= 5].sort_values('freq_9', ascending=False)

        print(f"\nFound {len(candidates)} candidates with ≥5 days of 9/20 hit rate")
        print("\n", candidates[['model', 'quantile', 'hit_rate_mean', 'n_high_9', 'freq_9', 'total_days']].head(10).to_string(index=False))

        # 统计显著性检验
        print("\n" + "-"*80)
        print("STATISTICAL SIGNIFICANCE TEST")
        print("-"*80)

        # 对top candidates进行t检验: 命中率是否显著高于随机基线(0.25)
        baseline = 0.25
        for _, row in candidates.head(5).iterrows():
            model, quantile = row['model'], str(row['quantile'])
            subset = self.df[(self.df['model'] == model) & (self.df['quantile'] == quantile)]
            t_stat, p_value = stats.ttest_1samp(subset['hit_rate'], baseline)

            sig = "***" if p_value < 0.001 else "**" if p_value < 0.01 else "*" if p_value < 0.05 else "ns"
            print(f"{model}_{quantile}: mean={row['hit_rate_mean']:.3f}, t={t_stat:.2f}, p={p_value:.4f} {sig}")


def main():
    """主函数"""
    print("="*80)
    print("量化分位密度分析 - Phase 2: 探索性分析")
    print("="*80)

    analyzer = QuantileDensityAnalyzer()

    # 加载数据
    analyzer.load_data()

    # 1. 热力图
    analyzer.plot_heatmap()

    # 2. 高密度日分布
    analyzer.plot_high_density_distribution()

    # 3. 时序聚类分析
    analyzer.analyze_temporal_clustering()

    # 4. 自相关分析
    analyzer.analyze_autocorrelation(top_n=6)

    # 5. 特征相关性
    analyzer.correlation_with_features()

    # 6. 汇总报告
    analyzer.generate_summary_report()

    print("\n" + "="*80)
    print("Phase 2 Complete! Figures saved to research/figures/")
    print("="*80)


if __name__ == "__main__":
    main()
