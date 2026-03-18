#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
可视化因子发现 — 从数据中寻找新模式
====================================

用113天回测数据+1887期开奖数据生成全面可视化分析:
1. 号码命中率热力图 (80号码×时间)
2. 引擎预测 vs 实际的偏差模式
3. 和值/跨度/奇偶的时序趋势与预测关联
4. 号码间共现网络图
5. 预测精度的时间衰减分析
6. 模型权重 vs 实际贡献的散点图
7. S★+命中日 vs miss日的特征对比
8. 号码出现的周期性频谱分析

所有图保存到 experiments/visualizations/
同时输出发现的候选因子
"""

import os
import sys
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from collections import Counter, defaultdict
from scipy import stats as sp_stats
from scipy.fft import fft

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_PATH = PROJECT_ROOT / 'Data' / 'kl8_data.csv'
PRED_DIR = PROJECT_ROOT / 'Forecasted' / 'kl8'
VIS_DIR = PROJECT_ROOT / 'experiments' / 'visualizations'
os.makedirs(VIS_DIR, exist_ok=True)

plt.rcParams['font.size'] = 10
plt.rcParams['figure.dpi'] = 120


def load_data():
    df = pd.read_csv(DATA_PATH)
    df['date'] = pd.to_datetime(df['date'].str.strip())
    df = df.sort_values('date').drop_duplicates(subset='date', keep='last').reset_index(drop=True)
    target_cols = [f'num_{i}' for i in range(1, 21)]
    for c in target_cols:
        df[c] = pd.to_numeric(df[c], errors='coerce')
    return df, target_cols


def load_predictions(date_str):
    f = PRED_DIR / date_str / 'predictions.csv'
    if not f.exists():
        return None
    df = pd.read_csv(f)
    result = {}
    for _, row in df.iterrows():
        model = row['model']
        q = str(row['quantile'])
        nums = set()
        for i in range(1, 21):
            v = row.get(f'number_{i}')
            if pd.notna(v):
                n = int(round(float(v)))
                if 1 <= n <= 80:
                    nums.add(n)
        if model not in result:
            result[model] = {}
        result[model][q] = nums
    return result


def get_backtest_dates(draws):
    dates = []
    for d in sorted(PRED_DIR.iterdir()):
        if d.is_dir() and d.name.startswith('2') and (d / 'predictions.csv').exists():
            if d.name in draws:
                dates.append(d.name)
    return dates


def main():
    print("=" * 60)
    print("  可视化因子发现")
    print("=" * 60)

    df, target_cols = load_data()
    nums_array = df[target_cols].values.astype(int)
    N = len(df)

    draws = {}
    for _, row in df.iterrows():
        date = row['date'].strftime('%Y-%m-%d')
        draws[date] = set(int(row[c]) for c in target_cols)

    dates = get_backtest_dates(draws)
    print(f"开奖数据: {N}期, 回测日期: {len(dates)}天")

    findings = []

    # ================================================================
    # 图1: 号码命中频率热力图 (最近200期)
    # ================================================================
    print("\n[1/8] 号码命中频率热力图...")
    recent = df.tail(200)
    freq_matrix = np.zeros((200, 80))
    for i, (_, row) in enumerate(recent.iterrows()):
        for c in target_cols:
            n = int(row[c])
            if 1 <= n <= 80:
                freq_matrix[i, n - 1] = 1

    # 滚动10期命中率
    rolling_freq = np.zeros((191, 80))
    for i in range(191):
        rolling_freq[i] = freq_matrix[i:i + 10].mean(axis=0)

    fig, ax = plt.subplots(figsize=(16, 8))
    sns.heatmap(rolling_freq.T, cmap='YlOrRd', ax=ax,
                xticklabels=50, yticklabels=10)
    ax.set_xlabel('Period (rolling 10)')
    ax.set_ylabel('Number (1-80)')
    ax.set_title('Number Hit Rate Heatmap (Rolling 10-period, Last 200)')
    plt.tight_layout()
    plt.savefig(VIS_DIR / '01_number_heatmap.png')
    plt.close()

    # 找持续高频或持续低频的号码
    last_20_freq = freq_matrix[-20:].mean(axis=0)
    prev_20_freq = freq_matrix[-40:-20].mean(axis=0)
    momentum = last_20_freq - prev_20_freq
    hot_nums = np.argsort(momentum)[-5:] + 1
    cold_nums = np.argsort(momentum)[:5] + 1
    print(f"  动量最高(近20vs前20): {sorted(hot_nums)}")
    print(f"  动量最低: {sorted(cold_nums)}")

    # ================================================================
    # 图2: S★+命中日 vs Miss日 特征对比
    # ================================================================
    print("\n[2/8] S★+命中日 vs Miss日分析...")
    hit_days_features = []
    miss_days_features = []

    for date in dates:
        report_file = PRED_DIR / date / 'daily_report.json'
        if not report_file.exists():
            continue
        with open(report_file) as f:
            report = json.load(f)

        splus = set(report.get('s_star_plus', []))
        splus.update(report.get('s_star', []))
        if not splus:
            continue

        actual = draws.get(date, set())
        hit_count = len(splus & actual)

        # 该天的特征
        idx = df.index[df['date'] == pd.Timestamp(date)]
        if len(idx) == 0:
            continue
        idx = idx[0]
        if idx < 30:
            continue

        row_nums = nums_array[idx - 1]  # 上一期
        features = {
            'sum': int(row_nums.sum()),
            'std': float(row_nums.std()),
            'span': int(row_nums[-1] - row_nums[0]),
            'odd_count': int(sum(1 for x in row_nums if x % 2 == 1)),
            'consec': sum(1 for i in range(19) if sorted(row_nums)[i + 1] - sorted(row_nums)[i] == 1),
            'pool_size': len(splus),
        }

        if hit_count > 0:
            hit_days_features.append(features)
        else:
            miss_days_features.append(features)

    if hit_days_features and miss_days_features:
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        for i, feat in enumerate(['sum', 'std', 'span', 'odd_count', 'consec', 'pool_size']):
            ax = axes[i // 3, i % 3]
            h_vals = [f[feat] for f in hit_days_features]
            m_vals = [f[feat] for f in miss_days_features]
            ax.hist(h_vals, bins=15, alpha=0.6, label=f'Hit({len(h_vals)})', color='green')
            ax.hist(m_vals, bins=15, alpha=0.6, label=f'Miss({len(m_vals)})', color='red')
            ax.set_title(feat)
            ax.legend()

            # t-test
            if len(h_vals) >= 5 and len(m_vals) >= 5:
                t, p = sp_stats.ttest_ind(h_vals, m_vals)
                if p < 0.05:
                    ax.set_title(f'{feat} (p={p:.3f}*)')
                    findings.append(f"S★+命中日 {feat} 显著不同: hit={np.mean(h_vals):.1f} vs miss={np.mean(m_vals):.1f}, p={p:.3f}")

        plt.suptitle('S*+ Hit Days vs Miss Days Feature Comparison')
        plt.tight_layout()
        plt.savefig(VIS_DIR / '02_hit_vs_miss.png')
        plt.close()

    # ================================================================
    # 图3: 和值时序趋势 + 预测偏差
    # ================================================================
    print("\n[3/8] 和值趋势分析...")
    sums = nums_array.sum(axis=1)
    fig, axes = plt.subplots(3, 1, figsize=(16, 12))

    # 和值时序
    ax = axes[0]
    ax.plot(sums[-200:], linewidth=0.8, alpha=0.7)
    ax.axhline(y=np.mean(sums), color='r', linestyle='--', label=f'Mean={np.mean(sums):.0f}')
    ax.fill_between(range(200), np.mean(sums) - np.std(sums), np.mean(sums) + np.std(sums), alpha=0.1, color='red')
    ax.set_title('Sum of 20 Numbers (Last 200 periods)')
    ax.legend()

    # 和值自相关
    ax = axes[1]
    from statsmodels.graphics.tsaplots import plot_acf
    try:
        plot_acf(sums[-200:], lags=30, ax=ax, alpha=0.05)
        ax.set_title('Sum Autocorrelation (Last 200)')
    except Exception:
        ax.set_title('Sum Autocorrelation (failed)')

    # 和值偏差 vs 下期命中
    ax = axes[2]
    sum_z = (sums - pd.Series(sums).rolling(30).mean()) / pd.Series(sums).rolling(30).std()
    ax.plot(sum_z.values[-200:], linewidth=0.8)
    ax.axhline(y=0, color='k', linestyle='-')
    ax.axhline(y=2, color='r', linestyle='--', alpha=0.5)
    ax.axhline(y=-2, color='r', linestyle='--', alpha=0.5)
    ax.set_title('Sum Z-Score (30-period rolling)')

    plt.tight_layout()
    plt.savefig(VIS_DIR / '03_sum_trends.png')
    plt.close()

    # 和值极端后的下期命中率
    sum_z_clean = sum_z.dropna()
    extreme_high_days = sum_z_clean[sum_z_clean > 1.5].index
    extreme_low_days = sum_z_clean[sum_z_clean < -1.5].index
    normal_days = sum_z_clean[(sum_z_clean >= -1) & (sum_z_clean <= 1)].index
    print(f"  和值极端高({len(extreme_high_days)}天), 极端低({len(extreme_low_days)}天), 正常({len(normal_days)}天)")

    # ================================================================
    # 图4: 号码周期性频谱分析
    # ================================================================
    print("\n[4/8] 号码周期性频谱分析...")
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    for idx, n in enumerate([10, 25, 50, 75]):
        ax = axes[idx // 2, idx % 2]
        # 构建出现序列
        signal = np.array([1 if n in set(nums_array[i]) else 0 for i in range(N)])
        signal = signal - signal.mean()  # 去均值

        # FFT
        spectrum = np.abs(fft(signal[-500:]))[:250]
        freqs = np.arange(250) / 500

        ax.plot(1 / freqs[1:50], spectrum[1:50], linewidth=0.8)
        ax.set_xlabel('Period (draws)')
        ax.set_ylabel('Amplitude')
        ax.set_title(f'Number {n} Frequency Spectrum')

        # 找主频
        peak_idx = np.argmax(spectrum[2:30]) + 2
        peak_period = 500 / peak_idx
        ax.axvline(x=peak_period, color='r', linestyle='--', alpha=0.5, label=f'Peak={peak_period:.1f}')
        ax.legend()

    plt.suptitle('Number Periodicity (FFT, Last 500 periods)')
    plt.tight_layout()
    plt.savefig(VIS_DIR / '04_periodicity.png')
    plt.close()

    # ================================================================
    # 图5: 预测精度时间趋势
    # ================================================================
    print("\n[5/8] 预测精度时间趋势...")
    daily_precision = []
    for date in dates:
        actual = draws.get(date, set())
        pred = load_predictions(date)
        if not pred or 'WeightedEnsemble' not in pred:
            continue

        # WE q0.8 精度
        we_q08 = pred['WeightedEnsemble'].get('0.8', set())
        hits = len(we_q08 & actual)
        daily_precision.append({
            'date': date,
            'we_q08_hits': hits,
            'we_q08_prec': hits / max(len(we_q08), 1),
        })

    if daily_precision:
        prec_df = pd.DataFrame(daily_precision)
        prec_df['date'] = pd.to_datetime(prec_df['date'])
        prec_df = prec_df.sort_values('date')

        fig, axes = plt.subplots(2, 1, figsize=(14, 8))

        ax = axes[0]
        ax.bar(range(len(prec_df)), prec_df['we_q08_hits'], color='steelblue', alpha=0.7)
        ax.axhline(y=5, color='r', linestyle='--', label='Expected(5/20)')
        ax.set_title('WE q0.8 Daily Hits (out of 20)')
        ax.set_ylabel('Hits')
        ax.legend()

        ax = axes[1]
        rolling_prec = prec_df['we_q08_prec'].rolling(10, min_periods=1).mean()
        ax.plot(rolling_prec.values, linewidth=1.5, color='green')
        ax.axhline(y=0.25, color='r', linestyle='--', label='Baseline(25%)')
        ax.set_title('WE q0.8 Precision (10-day rolling)')
        ax.set_ylabel('Precision')
        ax.legend()

        plt.tight_layout()
        plt.savefig(VIS_DIR / '05_precision_trend.png')
        plt.close()

        # 检查精度是否有时间趋势
        from scipy.stats import spearmanr
        r, p = spearmanr(range(len(prec_df)), prec_df['we_q08_prec'])
        print(f"  精度时间趋势: Spearman r={r:.3f}, p={p:.3f}")
        if p < 0.05:
            findings.append(f"预测精度有时间{'上升' if r > 0 else '下降'}趋势 (r={r:.3f}, p={p:.3f})")

    # ================================================================
    # 图6: 区间分布模式
    # ================================================================
    print("\n[6/8] 区间分布模式...")
    zone_data = np.zeros((N, 4))
    for i in range(N):
        for v in nums_array[i]:
            zone_data[i, (v - 1) // 20] += 1

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    for z in range(4):
        ax = axes[z // 2, z % 2]
        recent_zone = zone_data[-100:, z]
        ax.hist(recent_zone, bins=range(0, 12), alpha=0.7, edgecolor='black')
        ax.axvline(x=5, color='r', linestyle='--', label='Expected(5)')
        ax.set_title(f'Zone {z + 1} ({z * 20 + 1}-{(z + 1) * 20}) Distribution (Last 100)')
        ax.set_xlabel('Count')
        ax.legend()

    plt.suptitle('Zone Distribution Patterns')
    plt.tight_layout()
    plt.savefig(VIS_DIR / '06_zone_distribution.png')
    plt.close()

    # 区间连续偏差: 如果Z1连续3期≥7, 下期Z1会回归吗?
    for z in range(4):
        streaks_high = []
        streaks_result = []
        streak = 0
        for i in range(N - 1):
            if zone_data[i, z] >= 7:
                streak += 1
            else:
                if streak >= 3:
                    streaks_high.append(streak)
                    streaks_result.append(zone_data[i, z])
                streak = 0
        if streaks_high:
            avg_after = np.mean(streaks_result)
            print(f"  Z{z + 1}连续≥7(共{len(streaks_high)}次): 之后均值={avg_after:.1f} (期望5)")
            if abs(avg_after - 5) > 0.5:
                findings.append(f"Z{z + 1}连续高频后回归效应: 后续均值={avg_after:.1f}")

    # ================================================================
    # 图7: 号码间距分布 + 异常检测
    # ================================================================
    print("\n[7/8] 号码间距分析...")
    gaps = []
    for i in range(N):
        sorted_nums = sorted(nums_array[i])
        for j in range(19):
            gaps.append(sorted_nums[j + 1] - sorted_nums[j])

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax = axes[0]
    ax.hist(gaps, bins=range(1, 20), alpha=0.7, edgecolor='black', density=True)
    ax.set_title('Adjacent Number Gap Distribution (All periods)')
    ax.set_xlabel('Gap')

    # 每天的平均间距 vs 下期命中率
    ax = axes[1]
    daily_avg_gaps = []
    for i in range(N):
        sorted_nums = sorted(nums_array[i])
        avg_gap = np.mean([sorted_nums[j + 1] - sorted_nums[j] for j in range(19)])
        daily_avg_gaps.append(avg_gap)

    ax.scatter(daily_avg_gaps[:-1], daily_avg_gaps[1:], alpha=0.1, s=5)
    ax.set_xlabel('Today Avg Gap')
    ax.set_ylabel('Tomorrow Avg Gap')
    ax.set_title('Gap Autocorrelation (lag-1)')
    r, p = sp_stats.pearsonr(daily_avg_gaps[:-1], daily_avg_gaps[1:])
    ax.set_title(f'Gap Autocorrelation (r={r:.3f}, p={p:.3f})')

    plt.tight_layout()
    plt.savefig(VIS_DIR / '07_gap_analysis.png')
    plt.close()

    if abs(r) > 0.05 and p < 0.05:
        findings.append(f"间距自相关: r={r:.3f}, p={p:.3f}")

    # ================================================================
    # 图8: 模型贡献度分析
    # ================================================================
    print("\n[8/8] 模型贡献度分析...")
    model_hits = defaultdict(lambda: defaultdict(lambda: [0, 0]))

    for date in dates:
        actual = draws.get(date, set())
        pred = load_predictions(date)
        if not pred:
            continue
        for model, qs in pred.items():
            for q, nums in qs.items():
                for n in nums:
                    model_hits[model][q][1] += 1
                    if n in actual:
                        model_hits[model][q][0] += 1

    models = sorted(model_hits.keys())
    q_list = ['0.1', '0.2', '0.3', '0.4', '0.5', '0.6', '0.7', '0.8', '0.9', 'mean']

    heatmap_data = np.zeros((len(models), len(q_list)))
    for i, m in enumerate(models):
        for j, q in enumerate(q_list):
            h, t = model_hits[m].get(q, [0, 1])
            heatmap_data[i, j] = h / max(t, 1)

    fig, ax = plt.subplots(figsize=(12, 8))
    sns.heatmap(heatmap_data, annot=True, fmt='.1%', cmap='RdYlGn',
                xticklabels=q_list, yticklabels=[m[:20] for m in models],
                center=0.25, ax=ax)
    ax.set_title('Model × Quantile Hit Rate (113 days)')
    plt.tight_layout()
    plt.savefig(VIS_DIR / '08_model_quantile_heatmap.png')
    plt.close()

    # 找最强/最弱模型×分位组合
    best_combo = None
    best_rate = 0
    for i, m in enumerate(models):
        for j, q in enumerate(q_list):
            rate = heatmap_data[i, j]
            if rate > best_rate:
                best_rate = rate
                best_combo = (m, q)
    if best_combo:
        print(f"  最强组合: {best_combo[0]}×{best_combo[1]} = {best_rate:.1%}")

    # ================================================================
    # 汇总发现
    # ================================================================
    print("\n" + "=" * 60)
    print("  可视化分析发现")
    print("=" * 60)

    if findings:
        for i, f in enumerate(findings, 1):
            print(f"  {i}. {f}")
    else:
        print("  无新显著发现 — 数据模式与已知一致")

    print(f"\n已保存8张图到: {VIS_DIR}/")

    # 保存发现
    with open(VIS_DIR / 'findings.json', 'w') as f:
        json.dump({'findings': findings, 'n_charts': 8}, f, indent=2)


if __name__ == '__main__':
    main()
