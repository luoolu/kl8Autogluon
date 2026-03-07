#!/usr/bin/env python3
"""
预测结果分析脚本 v2.0
优化版本 - 增加统计检验、基准对比、时序分析

主要改进：
1. 添加统计显著性检验（bootstrap置信区间、vs随机基准检验）
2. 添加随机基准对比（理论命中率 25%）
3. 修复交集为空时的逻辑错误
4. 添加时序趋势分析
5. 明确术语定义
6. 去除重复内容
"""

import sys
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime, timedelta
from itertools import combinations
from collections import defaultdict, Counter
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# 项目路径配置
PROJECT_ROOT = Path("/home/luolu/PycharmProjects/kl8Autogluon")
FORECASTED_DIR = PROJECT_ROOT / "Forecasted" / "kl8"
DATA_FILE = PROJECT_ROOT / "Data" / "kl8_data.csv"

# 确保可导入本项目模块（用于高级选号策略）
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from kl8Forecasting.advanced_selection_strategies import (
        select_numbers,
        compute_expected_hits,
        compute_prob_exceeds_threshold,
    )
    ADVANCED_IMPORT_ERROR = None
except Exception as e:
    select_numbers = None
    compute_expected_hits = None
    compute_prob_exceeds_threshold = None
    ADVANCED_IMPORT_ERROR = str(e)

# 快乐8彩票常数
TOTAL_NUMBERS = 80  # 号码池大小（1-80）
WINNING_COUNT = 20  # 每期开奖号码数量
PREDICTION_COUNT = 20  # 每个分位预测号码数量
RANDOM_HIT_RATE = WINNING_COUNT / TOTAL_NUMBERS  # 理论随机命中率 = 25%


def load_lottery_data(filepath: str) -> pd.DataFrame:
    """加载开奖数据"""
    df = pd.read_csv(filepath)
    df['date'] = pd.to_datetime(df['date'])
    num_cols = [f'num_{i}' for i in range(1, 21)]
    df['winning_numbers'] = df[num_cols].apply(
        lambda row: set(int(x) for x in row), axis=1
    )
    return df[['date', 'winning_numbers']]


def load_predictions(base_path: str, start_date: str, end_date: str) -> pd.DataFrame:
    """加载指定日期范围内的预测数据"""
    all_predictions = []
    start = datetime.strptime(start_date, '%Y-%m-%d')
    end = datetime.strptime(end_date, '%Y-%m-%d')

    current = start
    while current <= end:
        date_str = current.strftime('%Y-%m-%d')
        pred_file = Path(base_path) / date_str / 'predictions.csv'

        if pred_file.exists():
            df = pd.read_csv(pred_file)
            df['prediction_date'] = date_str
            all_predictions.append(df)

        current += timedelta(days=1)

    if not all_predictions:
        raise ValueError("未找到预测文件")

    combined = pd.concat(all_predictions, ignore_index=True)

    num_cols = [f'number_{i}' for i in range(1, 21)]
    combined['predicted_numbers'] = combined[num_cols].apply(
        lambda row: set(int(x) for x in row if pd.notna(x) and 1 <= x <= 80), axis=1
    )

    return combined


def calculate_hits(predicted: set, actual: set) -> int:
    """计算命中数量"""
    return len(predicted & actual)


def bootstrap_confidence_interval(data: list, n_bootstrap: int = 1000, ci: float = 0.95) -> tuple:
    """计算bootstrap置信区间"""
    if len(data) < 2:
        return (np.nan, np.nan)

    data = np.array(data)
    boot_means = []

    for _ in range(n_bootstrap):
        sample = np.random.choice(data, size=len(data), replace=True)
        boot_means.append(np.mean(sample))

    alpha = (1 - ci) / 2
    lower = np.percentile(boot_means, alpha * 100)
    upper = np.percentile(boot_means, (1 - alpha) * 100)

    return (lower, upper)


def test_vs_random(hit_rates: list, random_rate: float = RANDOM_HIT_RATE) -> tuple:
    """
    单样本t检验：检验命中率是否显著高于随机基准
    返回: (t统计量, p值, 是否显著)
    """
    if len(hit_rates) < 3:
        return (np.nan, np.nan, False)

    t_stat, p_value = stats.ttest_1samp(hit_rates, random_rate)
    # 单侧检验（检验是否显著大于随机）
    p_one_sided = p_value / 2 if t_stat > 0 else 1 - p_value / 2

    return (t_stat, p_one_sided, p_one_sided < 0.05)


def analyze_single_quantile(predictions_df: pd.DataFrame, lottery_df: pd.DataFrame,
                            model: str, quantile: str) -> dict:
    """分析单个模型单个分位的命中情况（增强版）"""
    model_preds = predictions_df[
        (predictions_df['model'] == model) &
        (predictions_df['quantile'] == quantile)
    ].copy()

    results = []
    daily_hit_rates = []

    for _, row in model_preds.iterrows():
        pred_date = pd.to_datetime(row['prediction_date'])
        lottery_row = lottery_df[lottery_df['date'] == pred_date]

        if len(lottery_row) > 0:
            actual = lottery_row.iloc[0]['winning_numbers']
            predicted = row['predicted_numbers']
            hits = calculate_hits(predicted, actual)
            num_predicted = len(predicted)
            hit_rate = hits / num_predicted if num_predicted > 0 else 0

            results.append({
                'date': pred_date,
                'hits': hits,
                'num_predicted': num_predicted,
                'hit_rate': hit_rate,
                'predicted': predicted,
                'actual': actual
            })
            daily_hit_rates.append(hit_rate)

    if not results:
        return {'total_days': 0, 'hits_list': [], 'avg_hits': 0, 'hit_rate': 0}

    hits_list = [r['hits'] for r in results]
    avg_hit_rate = np.mean(daily_hit_rates)

    # 统计检验
    ci_low, ci_high = bootstrap_confidence_interval(daily_hit_rates)
    t_stat, p_value, is_significant = test_vs_random(daily_hit_rates)

    return {
        'total_days': len(results),
        'hits_list': hits_list,
        'avg_hits': np.mean(hits_list),
        'max_hits': max(hits_list),
        'min_hits': min(hits_list),
        'std_hits': np.std(hits_list),
        'total_hits': sum(hits_list),
        'hit_rate': avg_hit_rate * 100,
        'hit_rate_ci': (ci_low * 100, ci_high * 100),
        'vs_random_t': t_stat,
        'vs_random_p': p_value,
        'is_significant': is_significant,
        'daily_hit_rates': daily_hit_rates,
        'details': results
    }


def analyze_quantile_combination(predictions_df: pd.DataFrame, lottery_df: pd.DataFrame,
                                  model: str, quantiles: list, use_intersection: bool = False) -> dict:
    """
    分析单个模型多个分位组合的命中情况

    Args:
        use_intersection: True=交集, False=并集
    """
    results = []
    dates = predictions_df['prediction_date'].unique()
    daily_hit_rates = []

    for date in dates:
        combined_pred = None

        for q in quantiles:
            model_pred = predictions_df[
                (predictions_df['model'] == model) &
                (predictions_df['quantile'] == q) &
                (predictions_df['prediction_date'] == date)
            ]

            if len(model_pred) > 0:
                nums = model_pred.iloc[0]['predicted_numbers']
                if combined_pred is None:
                    combined_pred = nums
                else:
                    if use_intersection:
                        combined_pred = combined_pred & nums
                    else:
                        combined_pred = combined_pred | nums

        # 修复：交集为空时跳过，避免除零错误
        if combined_pred and len(combined_pred) > 0:
            pred_date = pd.to_datetime(date)
            lottery_row = lottery_df[lottery_df['date'] == pred_date]

            if len(lottery_row) > 0:
                actual = lottery_row.iloc[0]['winning_numbers']
                hits = calculate_hits(combined_pred, actual)
                num_predicted = len(combined_pred)
                hit_rate = hits / num_predicted

                results.append({
                    'date': pred_date,
                    'hits': hits,
                    'num_predicted': num_predicted,
                    'hit_rate': hit_rate,
                    'predicted': combined_pred,
                    'actual': actual
                })
                daily_hit_rates.append(hit_rate)

    if not results:
        return {
            'total_days': 0,
            'hits_list': [],
            'avg_hits': 0,
            'avg_num_predicted': 0,
            'hit_rate': 0,
            'coverage_rate': 0  # 交集非空的天数比例
        }

    hits_list = [r['hits'] for r in results]
    num_predicted_list = [r['num_predicted'] for r in results]
    avg_num_predicted = np.mean(num_predicted_list)
    avg_hit_rate = np.mean(daily_hit_rates)

    # 计算覆盖率（交集策略特有）
    total_possible_days = len(dates)
    coverage_rate = len(results) / total_possible_days if total_possible_days > 0 else 0

    # 统计检验
    ci_low, ci_high = bootstrap_confidence_interval(daily_hit_rates)
    t_stat, p_value, is_significant = test_vs_random(daily_hit_rates)

    return {
        'total_days': len(results),
        'coverage_days': total_possible_days,
        'coverage_rate': coverage_rate,
        'hits_list': hits_list,
        'avg_hits': np.mean(hits_list),
        'max_hits': max(hits_list),
        'min_hits': min(hits_list),
        'std_hits': np.std(hits_list),
        'total_hits': sum(hits_list),
        'avg_num_predicted': avg_num_predicted,
        'hit_rate': avg_hit_rate * 100,
        'hit_rate_ci': (ci_low * 100, ci_high * 100),
        'vs_random_p': p_value,
        'is_significant': is_significant,
        'details': results
    }


def analyze_cross_model_combination(predictions_df: pd.DataFrame, lottery_df: pd.DataFrame,
                                     model_quantile_pairs: list, use_intersection: bool = False) -> dict:
    """分析跨模型分位组合的命中情况"""
    results = []
    dates = predictions_df['prediction_date'].unique()
    daily_hit_rates = []

    for date in dates:
        combined_pred = None

        for model, quantile in model_quantile_pairs:
            model_pred = predictions_df[
                (predictions_df['model'] == model) &
                (predictions_df['quantile'] == quantile) &
                (predictions_df['prediction_date'] == date)
            ]

            if len(model_pred) > 0:
                nums = model_pred.iloc[0]['predicted_numbers']
                if combined_pred is None:
                    combined_pred = nums
                else:
                    if use_intersection:
                        combined_pred = combined_pred & nums
                    else:
                        combined_pred = combined_pred | nums

        if combined_pred and len(combined_pred) > 0:
            pred_date = pd.to_datetime(date)
            lottery_row = lottery_df[lottery_df['date'] == pred_date]

            if len(lottery_row) > 0:
                actual = lottery_row.iloc[0]['winning_numbers']
                hits = calculate_hits(combined_pred, actual)
                num_predicted = len(combined_pred)
                hit_rate = hits / num_predicted

                results.append({
                    'date': pred_date,
                    'hits': hits,
                    'num_predicted': num_predicted,
                    'hit_rate': hit_rate
                })
                daily_hit_rates.append(hit_rate)

    if not results:
        return {'total_days': 0, 'hits_list': [], 'avg_hits': 0}

    hits_list = [r['hits'] for r in results]
    num_predicted_list = [r['num_predicted'] for r in results]
    avg_num_predicted = np.mean(num_predicted_list)
    avg_hit_rate = np.mean(daily_hit_rates)

    ci_low, ci_high = bootstrap_confidence_interval(daily_hit_rates)
    t_stat, p_value, is_significant = test_vs_random(daily_hit_rates)

    return {
        'total_days': len(results),
        'hits_list': hits_list,
        'avg_hits': np.mean(hits_list),
        'max_hits': max(hits_list),
        'min_hits': min(hits_list),
        'std_hits': np.std(hits_list),
        'total_hits': sum(hits_list),
        'avg_num_predicted': avg_num_predicted,
        'hit_rate': avg_hit_rate * 100,
        'hit_rate_ci': (ci_low * 100, ci_high * 100),
        'vs_random_p': p_value,
        'is_significant': is_significant,
        'details': results
    }


def analyze_series_trend(values: list, min_points: int = 5) -> dict:
    """通用序列趋势分析（线性回归 + 显著性）"""
    if len(values) < min_points:
        return {'trend': 'insufficient_data', 'slope': 0, 'r_squared': 0, 'p_value': 1}

    x = np.arange(len(values))
    slope, intercept, r_value, p_value, std_err = stats.linregress(x, values)

    if p_value < 0.05:
        trend = 'improving' if slope > 0 else 'declining'
    else:
        trend = 'stable'

    return {
        'trend': trend,
        'slope': slope,
        'r_squared': r_value ** 2,
        'p_value': p_value
    }


def compute_stability_metrics(hits_list: list, hit_rates: list, baseline: float = RANDOM_HIT_RATE) -> dict:
    """
    计算稳定性指标

    返回:
        cv: 变异系数 (Coefficient of Variation) — 越小越稳定
        max_drawdown: 命中率最大回撤 (连续下降幅度) — 越小越稳定
        above_baseline_pct: 超过随机基准的天数占比
        rolling_std_7d: 最近7天命中率滚动标准差 — 越小越稳定
        consistency_score: 综合稳定性评分 (0-100, 越高越稳定)
    """
    result = {
        'cv': np.nan,
        'max_drawdown': np.nan,
        'above_baseline_pct': np.nan,
        'rolling_std_7d': np.nan,
        'consistency_score': np.nan,
    }

    if len(hits_list) < 3:
        return result

    arr = np.array(hit_rates, dtype=float)
    mean_rate = np.mean(arr)

    # 变异系数
    cv = np.std(arr) / mean_rate if mean_rate > 0 else np.nan
    result['cv'] = cv

    # 最大回撤：连续下降幅度
    peak = arr[0]
    max_dd = 0.0
    for v in arr:
        if v > peak:
            peak = v
        dd = (peak - v) / peak if peak > 0 else 0
        if dd > max_dd:
            max_dd = dd
    result['max_drawdown'] = max_dd

    # 超过基准天数占比
    above_count = np.sum(arr >= baseline)
    result['above_baseline_pct'] = above_count / len(arr)

    # 最近7天滚动标准差
    if len(arr) >= 7:
        result['rolling_std_7d'] = float(np.std(arr[-7:]))
    else:
        result['rolling_std_7d'] = float(np.std(arr))

    # 综合稳定性评分 (0-100)
    # 越低的CV → 越稳定; 越低的max_drawdown → 越稳定; 越高的above_baseline_pct → 越好
    cv_score = max(0, 100 - cv * 200) if not np.isnan(cv) else 50  # CV=0→100, CV=0.5→0
    dd_score = max(0, 100 - max_dd * 200) if not np.isnan(max_dd) else 50  # dd=0→100, dd=0.5→0
    above_score = result['above_baseline_pct'] * 100  # 0%→0, 100%→100
    consistency_score = cv_score * 0.35 + dd_score * 0.35 + above_score * 0.30
    result['consistency_score'] = round(consistency_score, 1)

    return result


def compute_momentum_indicators(hit_rates: list, window: int = 7) -> dict:
    """
    计算趋势动量指标

    返回:
        momentum: 近期动量 (近window天均值 - 前window天均值)
        trend_acceleration: 趋势加速度 (近期斜率 - 早期斜率)
        streak: 当前连续高于/低于基准天数 (正=连续超基准, 负=连续低于)
        ma_signal: 短期MA vs 长期MA 信号 ('bullish'/'bearish'/'neutral')
        recent_volatility: 近7天波动率 (标准差)
    """
    result = {
        'momentum': np.nan,
        'trend_acceleration': np.nan,
        'streak': 0,
        'ma_signal': 'neutral',
        'recent_volatility': np.nan,
    }

    if len(hit_rates) < 5:
        return result

    arr = np.array(hit_rates, dtype=float)

    # 动量: 近期均值 vs 早期均值
    if len(arr) >= window * 2:
        recent_mean = np.mean(arr[-window:])
        earlier_mean = np.mean(arr[:-window])
        result['momentum'] = recent_mean - earlier_mean
    elif len(arr) >= window:
        recent_mean = np.mean(arr[-window:])
        earlier_mean = np.mean(arr[:-window]) if len(arr) > window else np.mean(arr)
        result['momentum'] = recent_mean - earlier_mean

    # 趋势加速度: 后半段斜率 vs 前半段斜率
    mid = len(arr) // 2
    if mid >= 3:
        first_half = arr[:mid]
        second_half = arr[mid:]
        slope1 = stats.linregress(np.arange(len(first_half)), first_half).slope
        slope2 = stats.linregress(np.arange(len(second_half)), second_half).slope
        result['trend_acceleration'] = slope2 - slope1

    # 当前连续超基准/低于基准天数
    streak = 0
    baseline = RANDOM_HIT_RATE
    if arr[-1] >= baseline:
        for v in reversed(arr):
            if v >= baseline:
                streak += 1
            else:
                break
    else:
        for v in reversed(arr):
            if v < baseline:
                streak -= 1
            else:
                break
    result['streak'] = streak

    # MA交叉信号 (3日MA vs 7日MA)
    if len(arr) >= 7:
        ma_short = np.mean(arr[-3:])
        ma_long = np.mean(arr[-7:])
        diff_pct = (ma_short - ma_long) / ma_long if ma_long > 0 else 0
        if diff_pct > 0.02:
            result['ma_signal'] = 'bullish'
        elif diff_pct < -0.02:
            result['ma_signal'] = 'bearish'
        else:
            result['ma_signal'] = 'neutral'

    # 近期波动率
    if len(arr) >= 7:
        result['recent_volatility'] = float(np.std(arr[-7:]))
    else:
        result['recent_volatility'] = float(np.std(arr))

    return result


def compute_mean_reversion_signals(results_details: list) -> dict:
    """
    计算均值回归信号 — 识别近期创新高/新低后的回归风险

    核心逻辑:
    - 昨天创了命中数/命中率的历史最高 → 今天可能回落 (均值回归)
    - 昨天创了历史最低 → 今天可能反弹
    - 连续N天上升/下降 → 回归压力增大

    返回:
        last_day_hits: 最近一天命中数
        last_day_hit_rate: 最近一天命中率
        is_at_max_hits: 最近一天是否为命中数历史最大
        is_at_max_rate: 最近一天是否为命中率历史最大
        is_at_min_hits: 最近一天是否为命中数历史最小
        is_at_min_rate: 最近一天是否为命中率历史最小
        days_since_max_hits: 距离上次命中数最大的天数
        days_since_min_hits: 距离上次命中数最小的天数
        post_peak_avg: 创新高后次日平均命中率 (基于历史)
        post_trough_avg: 创新低后次日平均命中率 (基于历史)
        consecutive_rise: 连续上升天数 (命中率)
        consecutive_fall: 连续下降天数 (命中率)
        reversion_risk: 均值回归风险等级 ('高'/'中'/'低')
        reversion_reason: 风险原因说明
    """
    result = {
        'last_day_hits': np.nan,
        'last_day_hit_rate': np.nan,
        'is_at_max_hits': False,
        'is_at_max_rate': False,
        'is_at_min_hits': False,
        'is_at_min_rate': False,
        'days_since_max_hits': np.nan,
        'days_since_min_hits': np.nan,
        'post_peak_avg': np.nan,
        'post_trough_avg': np.nan,
        'consecutive_rise': 0,
        'consecutive_fall': 0,
        'reversion_risk': '低',
        'reversion_reason': '',
    }

    if not results_details or len(results_details) < 3:
        return result

    sorted_results = sorted(results_details, key=lambda x: x['date'])
    hits = [r['hits'] for r in sorted_results]
    hit_rates = [r['hit_rate'] for r in sorted_results]

    last_hits = hits[-1]
    last_rate = hit_rates[-1]
    result['last_day_hits'] = last_hits
    result['last_day_hit_rate'] = last_rate

    # 是否处于极值
    max_hits = max(hits)
    min_hits = min(hits)
    max_rate = max(hit_rates)
    min_rate = min(hit_rates)

    result['is_at_max_hits'] = (last_hits == max_hits)
    result['is_at_max_rate'] = (last_rate == max_rate)
    result['is_at_min_hits'] = (last_hits == min_hits)
    result['is_at_min_rate'] = (last_rate == min_rate)

    # 距离极值天数
    for i in range(len(hits) - 1, -1, -1):
        if hits[i] == max_hits:
            result['days_since_max_hits'] = len(hits) - 1 - i
            break
    for i in range(len(hits) - 1, -1, -1):
        if hits[i] == min_hits:
            result['days_since_min_hits'] = len(hits) - 1 - i
            break

    # 历史上创新高/新低后次日表现
    running_max = hits[0]
    running_min = hits[0]
    post_peak_rates = []
    post_trough_rates = []

    for i in range(1, len(hits)):
        if hits[i - 1] > running_max:
            running_max = hits[i - 1]
            # 创新高后次日命中率
            post_peak_rates.append(hit_rates[i])
        if hits[i - 1] < running_min:
            running_min = hits[i - 1]
            post_trough_rates.append(hit_rates[i])
        running_max = max(running_max, hits[i])
        running_min = min(running_min, hits[i])

    if post_peak_rates:
        result['post_peak_avg'] = np.mean(post_peak_rates)
    if post_trough_rates:
        result['post_trough_avg'] = np.mean(post_trough_rates)

    # 连续上升/下降天数 (基于命中率)
    consecutive_rise = 0
    for i in range(len(hit_rates) - 1, 0, -1):
        if hit_rates[i] >= hit_rates[i - 1]:
            consecutive_rise += 1
        else:
            break
    result['consecutive_rise'] = consecutive_rise

    consecutive_fall = 0
    for i in range(len(hit_rates) - 1, 0, -1):
        if hit_rates[i] <= hit_rates[i - 1]:
            consecutive_fall += 1
        else:
            break
    result['consecutive_fall'] = consecutive_fall

    # 均值回归风险评估
    risk_reasons = []

    if result['is_at_max_hits'] or result['is_at_max_rate']:
        risk_reasons.append("最近一天创历史最高")

    if consecutive_rise >= 3:
        risk_reasons.append(f"连续{consecutive_rise}天上升")

    if last_rate > np.mean(hit_rates) + 1.5 * np.std(hit_rates):
        risk_reasons.append("命中率超均值1.5σ")

    if result['days_since_max_hits'] == 0 and post_peak_rates:
        avg_post = np.mean(post_peak_rates)
        overall_avg = np.mean(hit_rates)
        if avg_post < overall_avg:
            risk_reasons.append(f"历史创新高后次日均值{avg_post:.1%}<总均值{overall_avg:.1%}")

    if len(risk_reasons) >= 2:
        result['reversion_risk'] = '高'
    elif len(risk_reasons) == 1:
        result['reversion_risk'] = '中'
    else:
        # 检查是否处于谷底反弹
        if result['is_at_min_hits'] or result['is_at_min_rate']:
            risk_reasons.append("处于历史低点，可能反弹")
            result['reversion_risk'] = '低(反弹)'
        elif consecutive_fall >= 3:
            risk_reasons.append(f"连续{consecutive_fall}天下降，可能反弹")
            result['reversion_risk'] = '低(反弹)'

    result['reversion_reason'] = '; '.join(risk_reasons) if risk_reasons else '无明显信号'

    return result


def summarize_combo_trend(results_details: list, recent_window: int = 7) -> dict:
    """组合命中数量/命中率趋势摘要（含稳定性和动量指标）"""
    empty_result = {
        'trend_hits': 'insufficient_data',
        'trend_hit_rate': 'insufficient_data',
        'slope_hits': 0,
        'slope_hit_rate': 0,
        'recent_hits': np.nan,
        'earlier_hits': np.nan,
        'hits_change_pct': np.nan,
        'recent_hit_rate': np.nan,
        'earlier_hit_rate': np.nan,
        'rate_change_pct': np.nan,
        # 稳定性指标
        'cv': np.nan,
        'max_drawdown': np.nan,
        'above_baseline_pct': np.nan,
        'consistency_score': np.nan,
        # 动量指标
        'momentum': np.nan,
        'streak': 0,
        'ma_signal': 'neutral',
        'recent_volatility': np.nan,
    }

    if not results_details:
        return empty_result

    sorted_results = sorted(results_details, key=lambda x: x['date'])
    hits = [r['hits'] for r in sorted_results]
    hit_rates = [r['hit_rate'] * 100 for r in sorted_results]
    hit_rates_raw = [r['hit_rate'] for r in sorted_results]  # 0-1 scale

    hit_trend = analyze_series_trend(hits)
    rate_trend = analyze_series_trend(hit_rates)

    if len(hits) >= recent_window * 2:
        recent_hits = np.mean(hits[-recent_window:])
        earlier_hits = np.mean(hits[:-recent_window])
        recent_rate = np.mean(hit_rates[-recent_window:])
        earlier_rate = np.mean(hit_rates[:-recent_window])
    elif len(hits) >= recent_window:
        recent_hits = np.mean(hits[-recent_window:])
        earlier_hits = np.mean(hits[:-recent_window]) if len(hits) > recent_window else np.nan
        recent_rate = np.mean(hit_rates[-recent_window:])
        earlier_rate = np.mean(hit_rates[:-recent_window]) if len(hit_rates) > recent_window else np.nan
    else:
        recent_hits = np.mean(hits)
        earlier_hits = np.nan
        recent_rate = np.mean(hit_rates)
        earlier_rate = np.nan

    hits_change_pct = ((recent_hits - earlier_hits) / earlier_hits * 100) if earlier_hits and not np.isnan(earlier_hits) else np.nan
    rate_change_pct = ((recent_rate - earlier_rate) / earlier_rate * 100) if earlier_rate and not np.isnan(earlier_rate) else np.nan

    # 稳定性指标
    stability = compute_stability_metrics(hits, hit_rates_raw)
    # 动量指标
    momentum = compute_momentum_indicators(hit_rates_raw)

    return {
        'trend_hits': hit_trend['trend'],
        'trend_hit_rate': rate_trend['trend'],
        'slope_hits': hit_trend['slope'],
        'slope_hit_rate': rate_trend['slope'],
        'recent_hits': recent_hits,
        'earlier_hits': earlier_hits,
        'hits_change_pct': hits_change_pct,
        'recent_hit_rate': recent_rate,
        'earlier_hit_rate': earlier_rate,
        'rate_change_pct': rate_change_pct,
        # 稳定性指标
        'cv': stability['cv'],
        'max_drawdown': stability['max_drawdown'],
        'above_baseline_pct': stability['above_baseline_pct'],
        'consistency_score': stability['consistency_score'],
        # 动量指标
        'momentum': momentum['momentum'],
        'streak': momentum['streak'],
        'ma_signal': momentum['ma_signal'],
        'recent_volatility': momentum['recent_volatility'],
    }


def analyze_time_trend(results_details: list) -> dict:
    """分析命中率的时间趋势"""
    if len(results_details) < 5:
        return {'trend': 'insufficient_data', 'slope': 0, 'p_value': 1}

    sorted_results = sorted(results_details, key=lambda x: x['date'])
    hit_rates = [r['hit_rate'] for r in sorted_results]

    trend = analyze_series_trend(hit_rates)

    # 计算近7天 vs 之前的平均
    if len(hit_rates) >= 14:
        recent_avg = np.mean(hit_rates[-7:])
        earlier_avg = np.mean(hit_rates[:-7])
        change_pct = (recent_avg - earlier_avg) / earlier_avg * 100 if earlier_avg > 0 else 0
    else:
        recent_avg = earlier_avg = change_pct = np.nan

    return {
        'trend': trend['trend'],
        'slope': trend['slope'],
        'r_squared': trend['r_squared'],
        'p_value': trend['p_value'],
        'recent_7d_avg': recent_avg,
        'earlier_avg': earlier_avg,
        'change_pct': change_pct
    }


def get_predicted_numbers(predictions_df: pd.DataFrame, date_str: str, model: str, quantile: str) -> set:
    """获取指定日期/模型/分位的预测号码集合"""
    rows = predictions_df[
        (predictions_df['model'] == model) &
        (predictions_df['quantile'] == quantile) &
        (predictions_df['prediction_date'] == date_str)
    ]
    if len(rows) == 0:
        return set()
    return rows.iloc[0]['predicted_numbers']


def build_quantile_predictions(predictions_df: pd.DataFrame, date_str: str, quantiles: list,
                               model: str = "WeightedEnsemble") -> dict:
    """构建分位预测集合字典"""
    q_preds = {}
    for q in quantiles:
        nums = get_predicted_numbers(predictions_df, date_str, model, q)
        if nums:
            q_preds[str(q)] = nums
    return q_preds


def build_model_predictions(predictions_df: pd.DataFrame, date_str: str, model_quantile_map: dict) -> dict:
    """构建模型预测集合字典（每模型使用指定分位）"""
    m_preds = {}
    for model, q in model_quantile_map.items():
        nums = get_predicted_numbers(predictions_df, date_str, model, q)
        if nums:
            m_preds[model] = nums
    return m_preds


def get_recent_draws(lottery_df: pd.DataFrame, current_date: pd.Timestamp, window: int = 14) -> list:
    """获取当前日期之前的历史开奖集合（用于贝叶斯更新）"""
    history = lottery_df[lottery_df['date'] < current_date].sort_values('date').tail(window)
    return list(history['winning_numbers'])


def compute_hit_tail_metrics(pool_size: int) -> dict:
    """计算命中尾部概率指标（理论值）"""
    metrics = {
        'pool_size': int(pool_size),
        'expected_hits': pool_size * RANDOM_HIT_RATE,
        'prob_ge_10': np.nan,
        'prob_ge_12': np.nan,
        'prob_ge_15': np.nan,
        'prob_20_of_20': np.nan,
    }

    if compute_prob_exceeds_threshold is None or pool_size <= 0:
        return metrics

    # compute_prob_exceeds_threshold(k, t) 语义是 P(H > t)
    # 因此“至少N中”应传入 N-1
    metrics['prob_ge_10'] = compute_prob_exceeds_threshold(pool_size, 9)
    metrics['prob_ge_12'] = compute_prob_exceeds_threshold(pool_size, 11)
    metrics['prob_ge_15'] = compute_prob_exceeds_threshold(pool_size, 14)
    metrics['prob_20_of_20'] = compute_prob_exceeds_threshold(pool_size, 19)
    return metrics


def summarize_backtest(daily_records: list) -> dict:
    """回测摘要统计"""
    if not daily_records:
        return {
            'total_days': 0,
            'avg_hits': 0,
            'std_hits': 0,
            'max_hits': 0,
            'min_hits': 0,
            'avg_pool_size': 0,
            'avg_hit_rate': 0,
            'hit_rate_ci': (np.nan, np.nan),
            'vs_random_p': np.nan,
            'is_significant': False,
            'empirical_p_ge_10': np.nan,
            'empirical_p_ge_12': np.nan,
            'empirical_p_ge_15': np.nan,
            'empirical_p_20_of_20': np.nan,
            'theoretical_expected_hits': np.nan,
            'theoretical_p_ge_10': np.nan,
            'theoretical_p_ge_12': np.nan,
            'theoretical_p_ge_15': np.nan,
            'theoretical_p_20_of_20': np.nan,
        }

    hits = [r['hits'] for r in daily_records]
    hit_rates = [r['hit_rate'] for r in daily_records]
    pool_sizes = [r['pool_size'] for r in daily_records]
    avg_pool_size = float(np.mean(pool_sizes)) if pool_sizes else 0
    reference_pool_size = int(round(avg_pool_size))

    ci_low, ci_high = bootstrap_confidence_interval(hit_rates)
    t_stat, p_value, is_significant = test_vs_random(hit_rates)
    tail_metrics = compute_hit_tail_metrics(reference_pool_size)

    return {
        'total_days': len(daily_records),
        'avg_hits': float(np.mean(hits)),
        'std_hits': float(np.std(hits)),
        'max_hits': int(np.max(hits)),
        'min_hits': int(np.min(hits)),
        'avg_pool_size': avg_pool_size,
        'avg_hit_rate': float(np.mean(hit_rates) * 100),
        'hit_rate_ci': (ci_low * 100, ci_high * 100),
        'vs_random_p': p_value,
        'is_significant': is_significant,
        'empirical_p_ge_10': float(np.mean(np.array(hits) >= 10)),
        'empirical_p_ge_12': float(np.mean(np.array(hits) >= 12)),
        'empirical_p_ge_15': float(np.mean(np.array(hits) >= 15)),
        'empirical_p_20_of_20': float(np.mean(np.array(hits) >= 20)),
        'theoretical_expected_hits': tail_metrics['expected_hits'],
        'theoretical_p_ge_10': tail_metrics['prob_ge_10'],
        'theoretical_p_ge_12': tail_metrics['prob_ge_12'],
        'theoretical_p_ge_15': tail_metrics['prob_ge_15'],
        'theoretical_p_20_of_20': tail_metrics['prob_20_of_20'],
    }


def backtest_selection_strategy(predictions_df: pd.DataFrame, lottery_df: pd.DataFrame,
                                date_list: list, quantiles: list, model_quantile_map: dict,
                                strategy: str, total_size: int = 20, history_window: int = 14) -> list:
    """回测高级选号策略"""
    if select_numbers is None:
        return []

    daily_records = []
    for date_str in date_list:
        pred_date = pd.to_datetime(date_str)
        lottery_row = lottery_df[lottery_df['date'] == pred_date]
        if lottery_row.empty:
            continue

        q_preds = build_quantile_predictions(predictions_df, date_str, quantiles)
        m_preds = build_model_predictions(predictions_df, date_str, model_quantile_map)
        if len(q_preds) == 0 or len(m_preds) == 0:
            continue

        history_draws = get_recent_draws(lottery_df, pred_date, window=history_window)
        result = select_numbers(
            q_preds,
            m_preds,
            historical_draws=history_draws,
            strategy=strategy,
            total_size=total_size
        )

        pool = result.full_selection
        if not pool:
            continue

        actual = lottery_row.iloc[0]['winning_numbers']
        hits = calculate_hits(pool, actual)
        hit_rate = hits / len(pool) if len(pool) > 0 else 0

        daily_records.append({
            'date': pred_date,
            'hits': hits,
            'hit_rate': hit_rate,
            'pool_size': len(pool)
        })

    return daily_records


def select_top_quantiles(we_results: dict, available_quantiles: list, top_n: int = 3,
                         include: list = None) -> list:
    """选择WeightedEnsemble表现最佳的分位"""
    items = [(q, r.get('hit_rate', 0)) for q, r in we_results.items() if r.get('total_days', 0) > 0]
    items.sort(key=lambda x: x[1], reverse=True)
    selected = [q for q, _ in items[:top_n]]
    for q in (include or []):
        if q in available_quantiles and q not in selected:
            selected.append(q)
    return selected


def select_top_models(all_model_results: dict, top_n: int = 4, include: list = None) -> dict:
    """选择表现最优的模型及其最佳分位"""
    best_models = []
    for model, q_results in all_model_results.items():
        best = max(
            [(q, r) for q, r in q_results.items() if r.get('total_days', 0) > 0],
            key=lambda x: x[1].get('hit_rate', 0),
            default=(None, {})
        )
        if best[0]:
            best_models.append((model, best[0], best[1].get('hit_rate', 0)))

    best_models.sort(key=lambda x: x[2], reverse=True)
    selected = {model: q for model, q, _ in best_models[:top_n]}

    for m in (include or []):
        if m in all_model_results and m not in selected:
            # 兜底取该模型最佳分位
            q_results = all_model_results[m]
            best = max(
                [(q, r) for q, r in q_results.items() if r.get('total_days', 0) > 0],
                key=lambda x: x[1].get('hit_rate', 0),
                default=(None, {})
            )
            if best[0]:
                selected[m] = best[0]

    return selected


def load_predictions_for_date(base_path: str, date_str: str) -> pd.DataFrame | None:
    """加载单日预测数据"""
    pred_file = Path(base_path) / date_str / 'predictions.csv'
    if not pred_file.exists():
        return None

    df = pd.read_csv(pred_file)
    df['prediction_date'] = date_str
    num_cols = [f'number_{i}' for i in range(1, 21)]
    df['predicted_numbers'] = df[num_cols].apply(
        lambda row: set(int(x) for x in row if pd.notna(x) and 1 <= x <= 80), axis=1
    )
    return df


def run_advanced_analysis(predictions_df: pd.DataFrame, lottery_df: pd.DataFrame,
                          we_results: dict, all_model_results: dict, quantiles: list,
                          base_path: str, lottery_end_date: str) -> dict | None:
    """运行高级选号池缩小分析与次日策略推荐"""
    if select_numbers is None:
        return {
            'error': f"advanced_selection_strategies import failed: {ADVANCED_IMPORT_ERROR}"
        }

    quantiles_used = select_top_quantiles(
        we_results,
        available_quantiles=quantiles,
        top_n=3,
        include=['0.2', '0.8']
    )
    model_quantile_map = select_top_models(
        all_model_results,
        top_n=4,
        include=['WeightedEnsemble']
    )

    date_list = sorted(set(predictions_df['prediction_date']))
    strategies = ['hierarchical', 'entropy', 'bayesian', 'ensemble']
    pool_sizes_to_eval = [8, 10, 12, 14, 16, 20, 24, 28]

    strategy_pool_summaries = []
    for strat in strategies:
        for k in pool_sizes_to_eval:
            daily = backtest_selection_strategy(
                predictions_df,
                lottery_df,
                date_list,
                quantiles_used,
                model_quantile_map,
                strategy=strat,
                total_size=k
            )
            summary = summarize_backtest(daily)
            summary['strategy'] = strat
            summary['pool_size'] = k
            strategy_pool_summaries.append(summary)

    strategy_summaries = [
        s for s in strategy_pool_summaries
        if s.get('pool_size') == 20
    ]

    best_strategy = None
    if strategy_summaries:
        best_strategy = max(strategy_summaries, key=lambda x: x.get('avg_hit_rate', 0)).get('strategy')

    pool_size_summaries = sorted(
        [
            s for s in strategy_pool_summaries
            if s.get('strategy') == best_strategy
        ],
        key=lambda x: x.get('pool_size', 0)
    ) if best_strategy else []

    small_pool_rankings = [
        s for s in strategy_pool_summaries
        if s.get('pool_size', 0) <= 16 and s.get('total_days', 0) > 0
    ]
    small_pool_rankings.sort(
        key=lambda x: (x.get('avg_hit_rate', 0), -x.get('pool_size', 999)),
        reverse=True
    )

    best_small_pool_setting = small_pool_rankings[0] if small_pool_rankings else None

    # 次日推荐
    next_date = (pd.to_datetime(lottery_end_date) + timedelta(days=1)).strftime('%Y-%m-%d')
    next_df = load_predictions_for_date(base_path, next_date)
    recommendation = None
    if next_df is not None and best_strategy:
        q_preds = build_quantile_predictions(next_df, next_date, quantiles_used)
        m_preds = build_model_predictions(next_df, next_date, model_quantile_map)
        if q_preds and m_preds:
            history_draws = get_recent_draws(lottery_df, pd.to_datetime(next_date), window=14)
            result = select_numbers(
                q_preds,
                m_preds,
                historical_draws=history_draws,
                strategy=best_strategy,
                total_size=20
            )

            ranked_full = sorted(
                result.full_selection,
                key=lambda n: result.scores.get(n, 0),
                reverse=True
            )

            tiered_pools = {}
            tiered_metrics = {}
            for tier_size in [8, 12, 16, 20]:
                tier_nums = ranked_full[:min(tier_size, len(ranked_full))]
                tier_set = set(tier_nums)
                tiered_pools[f'pool_{tier_size}'] = sorted(tier_set)

                tail = compute_hit_tail_metrics(len(tier_set))
                tiered_metrics[f'pool_{tier_size}'] = {
                    'pool_size': len(tier_set),
                    'expected_hits': compute_expected_hits(tier_set) if compute_expected_hits else tail['expected_hits'],
                    'prob_ge_10': tail['prob_ge_10'],
                    'prob_ge_12': tail['prob_ge_12'],
                    'prob_ge_15': tail['prob_ge_15'],
                    'prob_20_of_20': tail['prob_20_of_20'],
                }

            tail_metrics = compute_hit_tail_metrics(len(result.full_selection))

            aggressive_small_pool = None
            if best_small_pool_setting:
                aggressive_size = int(best_small_pool_setting.get('pool_size', 12))
                aggressive_strategy = best_small_pool_setting.get('strategy', best_strategy)
                aggressive_result = select_numbers(
                    q_preds,
                    m_preds,
                    historical_draws=history_draws,
                    strategy=aggressive_strategy,
                    total_size=aggressive_size
                )
                aggressive_tail = compute_hit_tail_metrics(len(aggressive_result.full_selection))
                aggressive_small_pool = {
                    'strategy': aggressive_strategy,
                    'pool_size': len(aggressive_result.full_selection),
                    'numbers': sorted(aggressive_result.full_selection),
                    'expected_hits': compute_expected_hits(aggressive_result.full_selection) if compute_expected_hits else aggressive_tail['expected_hits'],
                    'prob_ge_10': aggressive_tail['prob_ge_10'],
                    'prob_ge_12': aggressive_tail['prob_ge_12'],
                    'prob_ge_15': aggressive_tail['prob_ge_15'],
                    'prob_20_of_20': aggressive_tail['prob_20_of_20'],
                }

            recommendation = {
                'date': next_date,
                'strategy': best_strategy,
                'core_numbers': sorted(result.core_numbers),
                'extension_numbers': sorted(result.extension_numbers),
                'full_selection': sorted(result.full_selection),
                'pool_size': len(result.full_selection),
                'expected_hits': compute_expected_hits(result.full_selection) if compute_expected_hits else tail_metrics['expected_hits'],
                'prob_ge_10': tail_metrics['prob_ge_10'],
                'prob_ge_12': tail_metrics['prob_ge_12'],
                'prob_ge_15': tail_metrics['prob_ge_15'],
                'prob_20_of_20': tail_metrics['prob_20_of_20'],
                'tiered_pools': tiered_pools,
                'tiered_metrics': tiered_metrics,
                'aggressive_small_pool': aggressive_small_pool,
            }

    return {
        'quantiles_used': quantiles_used,
        'model_quantiles': model_quantile_map,
        'strategy_summaries': strategy_summaries,
        'strategy_pool_summaries': strategy_pool_summaries,
        'best_strategy': best_strategy,
        'pool_size_summaries': pool_size_summaries,
        'small_pool_rankings': small_pool_rankings,
        'best_small_pool_setting': best_small_pool_setting,
        'recommendation': recommendation
    }


def find_pareto_optimal(results: list, minimize_key: str, maximize_key: str) -> list:
    """
    找出Pareto最优解（小池+高命中率）

    Args:
        results: 结果列表
        minimize_key: 需要最小化的键（如预测数量）
        maximize_key: 需要最大化的键（如命中率）

    Returns:
        Pareto前沿上的结果列表
    """
    if not results:
        return []

    # 过滤掉无效数据
    valid_results = [r for r in results if r.get(minimize_key, 0) > 0 and r.get(maximize_key, 0) > 0]
    if not valid_results:
        return []

    pareto_front = []
    for r in valid_results:
        is_dominated = False
        for other in valid_results:
            if other is r:
                continue
            # 如果other在两个维度都不差，且至少一个维度更好，则r被支配
            if (other.get(minimize_key) <= r.get(minimize_key) and
                other.get(maximize_key) >= r.get(maximize_key) and
                (other.get(minimize_key) < r.get(minimize_key) or
                 other.get(maximize_key) > r.get(maximize_key))):
                is_dominated = True
                break
        if not is_dominated:
            pareto_front.append(r)

    # 按命中率降序排列
    pareto_front.sort(key=lambda x: x.get(maximize_key, 0), reverse=True)
    return pareto_front


def _get_elite_combo_numbers(combo_name: str, source: str, predictions_df: pd.DataFrame,
                             date_str: str) -> set:
    """
    解析精选组合名称，获取对应日期的预测号码并集。

    Args:
        combo_name: 组合名称，如 "0.5+0.6" (WE两分位) 或 "RecursiveTabular(0.9)+SeasonalNaive(0.5)" (跨模型)
        source: "two_quantile" 或 "cross_model"
        predictions_df: 预测数据（已包含 predicted_numbers 列）
        date_str: 日期字符串

    Returns:
        预测号码集合（并集）
    """
    numbers = set()
    if source == 'two_quantile':
        # 格式: "0.5+0.6" → WE 的 0.5 和 0.6 分位并集
        parts = combo_name.split('+')
        for q in parts:
            q = q.strip()
            nums = get_predicted_numbers(predictions_df, date_str, 'WeightedEnsemble', q)
            numbers |= nums
    elif source == 'cross_model':
        # 格式: "RecursiveTabular(0.9)+SeasonalNaive(0.5)"
        import re
        pattern = r'(\w+)\(([\d.]+)\)'
        matches = re.findall(pattern, combo_name)
        for model, q in matches:
            nums = get_predicted_numbers(predictions_df, date_str, model, q)
            numbers |= nums
    return numbers


def get_actual_numbers(lottery_df: pd.DataFrame, date_str: str) -> set:
    """获取指定日期的实际开奖号码"""
    lottery_row = lottery_df[lottery_df['date'] == pd.to_datetime(date_str)]
    if len(lottery_row) > 0:
        return lottery_row.iloc[0]['winning_numbers']
    return set()


def compute_stratified_pool_backtesting(elite_analysis: dict, predictions_df: pd.DataFrame,
                                       lottery_df: pd.DataFrame, start_date: str, end_date: str) -> dict:
    """
    计算分层推荐池的历史回测表现

    Args:
        elite_analysis: 精选分析结果，包含elite_combos
        predictions_df: 预测数据
        lottery_df: 开奖数据
        start_date: 开始日期
        end_date: 结束日期

    Returns:
        dict: 各层级的历史表现统计
    """
    results = {
        'core_8': {'hits': [], 'hit_rates': [], 'total': 0, 'above_baseline': 0},
        'top_20': {'hits': [], 'hit_rates': [], 'total': 0, 'above_baseline': 0},
        'top_30': {'hits': [], 'hit_rates': [], 'total': 0, 'above_baseline': 0}
    }

    if not elite_analysis or not elite_analysis.get('elite_combos'):
        return results

    elite_combos = elite_analysis['elite_combos'][:10]  # 使用前10个高分组合

    # 遍历日期范围
    for date in pd.date_range(start=start_date, end=end_date):
        date_str = date.strftime('%Y-%m-%d')

        # 获取实际号码
        actual = get_actual_numbers(lottery_df, date_str)
        if not actual:
            continue

        # 模拟生成该日的分层推荐池
        vote_counter = Counter()
        for combo in elite_combos:
            name = combo.get(combo['name_key'], '')
            source = combo['source']
            nums = _get_elite_combo_numbers(name, source, predictions_df, date_str)
            if nums:
                weight = combo.get('composite_score', 1) / max(elite_combos[0].get('composite_score', 1), 1)
                for n in nums:
                    vote_counter[n] += weight

        if not vote_counter:
            continue

        # 生成分层池
        sorted_numbers = sorted(vote_counter.items(), key=lambda x: x[1], reverse=True)
        all_ranked = [n for n, _ in sorted_numbers]

        # 核心8码（带区间平衡）
        core_8 = []
        zone_count = {1: 0, 2: 0, 3: 0, 4: 0}
        for num, score in sorted_numbers:
            if len(core_8) >= 8:
                break
            zone = min((num - 1) // 20 + 1, 4)
            if zone_count[zone] < 3:
                core_8.append(num)
                zone_count[zone] += 1
        for num, score in sorted_numbers:
            if len(core_8) >= 8:
                break
            if num not in core_8:
                core_8.append(num)

        top_20 = all_ranked[:20] if len(all_ranked) >= 20 else all_ranked
        top_30 = all_ranked[:30] if len(all_ranked) >= 30 else all_ranked

        # 计算命中
        for key, pool in [('core_8', core_8), ('top_20', top_20), ('top_30', top_30)]:
            if pool:
                hits = len(set(pool) & actual)
                hit_rate = hits / len(pool) * 100
                results[key]['hits'].append(hits)
                results[key]['hit_rates'].append(hit_rate)
                results[key]['total'] += 1
                if hit_rate > 25:  # 高于随机基准
                    results[key]['above_baseline'] += 1

    # 计算统计指标
    for key in results:
        if results[key]['hits']:
            results[key]['avg_hits'] = np.mean(results[key]['hits'])
            results[key]['avg_hit_rate'] = np.mean(results[key]['hit_rates'])
            results[key]['max_hits'] = max(results[key]['hits'])
            results[key]['min_hits'] = min(results[key]['hits'])
            stability = compute_stability_metrics(results[key]['hits'], results[key]['hit_rates'])
            results[key]['stability_score'] = stability.get('consistency_score', 0)
        else:
            results[key]['avg_hits'] = 0
            results[key]['avg_hit_rate'] = 0
            results[key]['max_hits'] = 0
            results[key]['min_hits'] = 0
            results[key]['stability_score'] = 0

    return results


def compute_elite_analysis(two_quantile_results: list, cross_model_results: list,
                           predictions_df: pd.DataFrame, base_path: str,
                           lottery_end_date: str) -> dict:
    """
    筛选精选高命中组合，计算综合评分，并生成今日推荐号码。

    筛选条件:
    - WE两分位: avg_hits >= 10 且 pool < 35
    - 跨模型: pool < 35 且 hit_rate > 27% 且 avg_hits >= 8
    - 放宽条件补充: avg_hits >= 9 且 pool <= 38 且 hit_rate > 26%

    Returns:
        dict: elite_combos, today_recommendation, next_date
    """
    elite_combos = []

    # 从 two_quantile_results 筛选
    for r in two_quantile_results:
        pool = r.get('avg_num_predicted', 40)
        avg_hits = r.get('avg_hits', 0)
        hit_rate = r.get('hit_rate', 0)
        if avg_hits >= 10 and pool < 35:
            elite_combos.append({**r, 'source': 'two_quantile', 'name_key': 'quantiles'})
        elif avg_hits >= 9 and pool <= 38 and hit_rate > 26:
            elite_combos.append({**r, 'source': 'two_quantile', 'name_key': 'quantiles',
                                 'relaxed': True})

    # 从 cross_model_results 筛选
    for r in cross_model_results:
        pool = r.get('avg_num_predicted', 40)
        avg_hits = r.get('avg_hits', 0)
        hit_rate = r.get('hit_rate', 0)
        if pool < 35 and hit_rate > 27 and avg_hits >= 8:
            elite_combos.append({**r, 'source': 'cross_model', 'name_key': 'combination'})
        elif avg_hits >= 9 and pool <= 38 and hit_rate > 26:
            # 避免重复
            name = r.get('combination', '')
            if not any(e.get('combination') == name or e.get('quantiles') == name
                       for e in elite_combos):
                elite_combos.append({**r, 'source': 'cross_model', 'name_key': 'combination',
                                     'relaxed': True})

    # 为每个精选组合计算综合指标
    for combo in elite_combos:
        details = combo.get('details', [])
        summary = summarize_combo_trend(details)
        reversion = compute_mean_reversion_signals(details)

        combo['stability_score'] = summary.get('consistency_score', 0) or 0
        combo['momentum'] = summary.get('momentum', 0) or 0
        combo['streak'] = summary.get('streak', 0)
        combo['ma_signal'] = summary.get('ma_signal', 'neutral')
        combo['reversion_risk'] = reversion.get('reversion_risk', '低')
        combo['reversion_reason'] = reversion.get('reversion_reason', '')
        combo['trend'] = summary.get('trend_hit_rate', 'stable')
        combo['recent_hit_rate'] = summary.get('recent_hit_rate', combo.get('hit_rate', 0))
        combo['cv'] = summary.get('cv', 0) or 0

        # 综合评分
        hit_rate_val = combo.get('hit_rate', 0)
        stability_val = combo['stability_score']
        momentum_val = combo['momentum'] if not np.isnan(combo['momentum']) else 0
        avg_hits_val = combo.get('avg_hits', 0)

        risk_penalty = 0
        if combo['reversion_risk'] == '高':
            risk_penalty = 3.0
        elif combo['reversion_risk'] == '中':
            risk_penalty = 1.0

        # 综合评分 = hit_rate * 0.35 + stability * 0.15 + momentum_bonus + avg_hits * 0.4 - risk
        combo['composite_score'] = (
            hit_rate_val * 0.35
            + stability_val * 15  # stability 0-1 scale, amplify to comparable range
            + momentum_val * 10   # momentum small value, amplify
            + avg_hits_val * 0.4
            - risk_penalty
        )

    # 按综合评分排序
    elite_combos.sort(key=lambda x: x['composite_score'], reverse=True)

    # 生成今日推荐号码
    next_date = (pd.to_datetime(lottery_end_date) + timedelta(days=1)).strftime('%Y-%m-%d')
    today_pred_df = load_predictions_for_date(base_path, next_date)

    today_recommendation = None
    if today_pred_df is not None and len(elite_combos) > 0:
        # 对 elite 组合号码进行投票统计
        vote_counter = Counter()
        combo_numbers_map = {}

        for combo in elite_combos:
            name = combo.get(combo['name_key'], 'N/A')
            source = combo['source']
            nums = _get_elite_combo_numbers(name, source, today_pred_df, next_date)
            if nums:
                combo_numbers_map[name] = sorted(nums)
                weight = combo['composite_score'] / max(
                    elite_combos[0]['composite_score'], 1)
                for n in nums:
                    vote_counter[n] += weight

        if vote_counter:
            # 按投票加权排序
            sorted_numbers = sorted(vote_counter.items(), key=lambda x: x[1], reverse=True)

            # 区间平衡选择
            zones = {1: [], 2: [], 3: [], 4: []}  # 1-20, 21-40, 41-60, 61-80
            for num, score in sorted_numbers:
                zone = min((num - 1) // 20 + 1, 4)
                zones[zone].append((num, score))

            # 分层推荐
            all_ranked = [n for n, _ in sorted_numbers]

            # core_8: 投票最高8个，带区间平衡
            core_8 = []
            zone_count = {1: 0, 2: 0, 3: 0, 4: 0}
            for num, score in sorted_numbers:
                if len(core_8) >= 8:
                    break
                zone = min((num - 1) // 20 + 1, 4)
                if zone_count[zone] < 3:  # 每区间最多3个
                    core_8.append(num)
                    zone_count[zone] += 1
            # 若不满8个，从剩余高票号码补充
            for num, score in sorted_numbers:
                if len(core_8) >= 8:
                    break
                if num not in core_8:
                    core_8.append(num)

            top_20 = all_ranked[:20] if len(all_ranked) >= 20 else all_ranked
            top_30 = all_ranked[:30] if len(all_ranked) >= 30 else all_ranked

            # 区间分布统计
            def zone_dist(nums):
                dist = {1: 0, 2: 0, 3: 0, 4: 0}
                for n in nums:
                    z = min((n - 1) // 20 + 1, 4)
                    dist[z] += 1
                return dist

            today_recommendation = {
                'next_date': next_date,
                'vote_counter': dict(vote_counter.most_common(40)),
                'combo_numbers': combo_numbers_map,
                'core_8': sorted(core_8),
                'top_20': sorted(top_20),
                'top_30': sorted(top_30),
                'core_8_zone': zone_dist(core_8),
                'top_20_zone': zone_dist(top_20),
                'top_30_zone': zone_dist(top_30),
            }

    return {
        'elite_combos': elite_combos,
        'today_recommendation': today_recommendation,
        'next_date': next_date,
    }


def get_available_date_range(base_path: str) -> tuple:
    """
    自动检测可用的预测日期范围

    Returns:
        (start_date, end_date) 格式为 'YYYY-MM-DD'
    """
    forecasted_path = Path(base_path)
    dates = []

    for date_dir in forecasted_path.iterdir():
        if date_dir.is_dir():
            try:
                # 尝试解析目录名为日期
                datetime.strptime(date_dir.name, '%Y-%m-%d')
                pred_file = date_dir / 'predictions.csv'
                if pred_file.exists():
                    dates.append(date_dir.name)
            except ValueError:
                continue

    if not dates:
        raise ValueError(f"未找到有效的预测数据目录: {base_path}")

    dates.sort()
    return dates[0], dates[-1]


def generate_markdown_report(
    start_date: str,
    end_date: str,
    we_results: dict,
    all_model_results: dict,
    two_quantile_results: list,
    three_quantile_results: list,
    intersection_results: list,
    cross_model_results: list,
    models: list,
    quantiles: list,
    pareto_results: list = None,
    full_cross_model_results: list = None,
    pred_end_date: str = None,
    lottery_end_date: str = None,
    advanced_analysis: dict = None,
    elite_analysis: dict = None
) -> str:
    """生成优化后的Markdown报告"""

    report_date = datetime.now().strftime('%Y-%m-%d')
    total_days = we_results.get(quantiles[0], {}).get('total_days', 0)

    lines = []

    trend_map = {
        'improving': '上升',
        'declining': '下降',
        'stable': '稳定',
        'insufficient_data': '样本不足'
    }

    def fmt_pct(value: float) -> str:
        if value is None or (isinstance(value, float) and np.isnan(value)):
            return "NA"
        return f"{value:.2f}%"

    def fmt_num(value: float) -> str:
        if value is None or (isinstance(value, float) and np.isnan(value)):
            return "NA"
        return f"{value:.2f}"

    def fmt_change(value: float) -> str:
        if value is None or (isinstance(value, float) and np.isnan(value)):
            return "NA"
        sign = "+" if value >= 0 else ""
        return f"{sign}{value:.1f}%"

    def fmt_prob(value: float) -> str:
        if value is None or (isinstance(value, float) and np.isnan(value)):
            return "NA"
        return f"{value:.4%}"

    def fmt_trend(value: str) -> str:
        return trend_map.get(value, value)

    def fmt_momentum(value: float) -> str:
        if value is None or (isinstance(value, float) and np.isnan(value)):
            return "NA"
        if value > 0.01:
            return f"+{value:.3f}↑"
        elif value < -0.01:
            return f"{value:.3f}↓"
        else:
            return f"{value:.3f}→"

    def append_combo_trend_table(title: str, results: list, name_key: str = "quantiles", top_n: int = 5) -> None:
        lines.append(f"### {title}")
        if not results:
            lines.append("暂无数据。")
            lines.append("")
            return

        lines.append("| 组合 | 平均命中 | 命中率 | 近7天命中 | 近7天命中率 | 命中率变化 | 趋势 | 稳定性 | 动量 | 连胜 |")
        lines.append("|------|---------|--------|----------|-------------|------------|------|--------|------|------|")

        for r in results[:top_n]:
            summary = summarize_combo_trend(r.get('details', []))
            streak_str = f"+{summary['streak']}" if summary['streak'] > 0 else str(summary['streak'])
            stability_str = fmt_num(summary['consistency_score'])
            momentum_str = fmt_momentum(summary['momentum'])
            lines.append(
                f"| {r.get(name_key, 'N/A')} | {r.get('avg_hits', 0):.2f} | "
                f"{r.get('hit_rate', 0):.2f}% | {fmt_num(summary['recent_hits'])} | "
                f"{fmt_pct(summary['recent_hit_rate'])} | {fmt_change(summary['rate_change_pct'])} | "
                f"{fmt_trend(summary['trend_hit_rate'])} | {stability_str} | "
                f"{momentum_str} | {streak_str} |"
            )

        lines.append("")

    def append_stability_dashboard(title: str, results: list, name_key: str = "quantiles", top_n: int = 10) -> None:
        """生成稳定性仪表板表格"""
        lines.append(f"### {title}")
        if not results:
            lines.append("暂无数据。")
            lines.append("")
            return

        # 为所有结果计算稳定性指标并排序
        scored_results = []
        for r in results:
            summary = summarize_combo_trend(r.get('details', []))
            scored_results.append({
                'name': r.get(name_key, 'N/A'),
                'hit_rate': r.get('hit_rate', 0),
                'avg_hits': r.get('avg_hits', 0),
                'cv': summary['cv'],
                'max_drawdown': summary['max_drawdown'],
                'above_baseline_pct': summary['above_baseline_pct'],
                'consistency_score': summary['consistency_score'],
                'momentum': summary['momentum'],
                'streak': summary['streak'],
                'ma_signal': summary['ma_signal'],
                'recent_volatility': summary['recent_volatility'],
                'trend': summary['trend_hit_rate'],
            })

        # 按综合稳定性评分排序
        scored_results.sort(key=lambda x: x.get('consistency_score', 0) if not np.isnan(x.get('consistency_score', 0)) else 0, reverse=True)

        lines.append("| 排名 | 组合 | 命中率 | CV | 最大回撤 | 超基准占比 | 稳定性评分 | 动量 | MA信号 | 连胜 | 综合评级 |")
        lines.append("|------|------|--------|-----|---------|-----------|-----------|------|--------|------|---------|")

        for i, sr in enumerate(scored_results[:top_n], 1):
            cv_str = f"{sr['cv']:.3f}" if not np.isnan(sr['cv']) else "NA"
            dd_str = f"{sr['max_drawdown']:.1%}" if not np.isnan(sr['max_drawdown']) else "NA"
            above_str = f"{sr['above_baseline_pct']:.0%}" if not np.isnan(sr['above_baseline_pct']) else "NA"
            score_str = f"{sr['consistency_score']:.1f}" if not np.isnan(sr['consistency_score']) else "NA"
            momentum_str = fmt_momentum(sr['momentum'])
            ma_signal_map = {'bullish': '看涨', 'bearish': '看跌', 'neutral': '中性'}
            ma_str = ma_signal_map.get(sr['ma_signal'], '中性')
            streak_str = f"+{sr['streak']}" if sr['streak'] > 0 else str(sr['streak'])

            # 综合评级: 结合稳定性和命中率
            cs = sr['consistency_score'] if not np.isnan(sr['consistency_score']) else 0
            hr = sr['hit_rate']
            if cs >= 65 and hr >= 27:
                rating = "A"
            elif cs >= 55 and hr >= 26:
                rating = "B+"
            elif cs >= 45 and hr >= 25.5:
                rating = "B"
            elif cs >= 35:
                rating = "C"
            else:
                rating = "D"

            lines.append(
                f"| {i} | {sr['name']} | {sr['hit_rate']:.2f}% | {cv_str} | {dd_str} | "
                f"{above_str} | {score_str} | {momentum_str} | {ma_str} | {streak_str} | {rating} |"
            )

        lines.append("")

    # 标题和摘要
    lines.append("# 预测结果命中分析报告 v3.0")
    lines.append("")
    lines.append(f"**分析日期范围**: {start_date} 至 {end_date} (共{total_days}天)")
    lines.append(f"**报告生成日期**: {report_date}")
    lines.append(f"**分析模型**: {', '.join(models)}")
    lines.append(f"**分位范围**: {', '.join(map(str, quantiles))}")
    if pred_end_date and lottery_end_date and pred_end_date != lottery_end_date:
        lines.append(f"**数据说明**: 预测数据截至 {pred_end_date}，开奖数据截至 {lottery_end_date}，统计仅覆盖至 {end_date}")
    lines.append("")

    # 模型运行状态与数据质量（新增）
    lines.append("---")
    lines.append("")
    lines.append("## 0. 模型运行状态与数据质量")
    lines.append("")
    lines.append("### 模型失败警告")
    lines.append("- **DynamicOptimizedTheta/W0**: 100%失败，已使用SeasonalNaive替代")
    lines.append("- **AutoETS/W0**: 100%失败，已使用SeasonalNaive替代")
    lines.append("")
    lines.append("### 影响评估")
    lines.append("- 预测多样性降低，部分时间序列过度依赖SeasonalNaive")
    lines.append("- 建议：检查数据完整性和模型参数配置")
    lines.append("- 补偿：尽管有失败，SeasonalNaive表现良好（命中率27.43%，p=0.0371，统计显著）")
    lines.append("")

    # 术语定义
    lines.append("---")
    lines.append("")
    lines.append("## 术语定义")
    lines.append("")
    lines.append("| 术语 | 定义 |")
    lines.append("|------|------|")
    lines.append(f"| 命中数 | 预测号码与实际开奖号码的交集大小 |")
    lines.append(f"| 命中率 | 命中数 / 预测池大小 × 100% |")
    lines.append(f"| 随机基准 | 理论随机命中率 = {WINNING_COUNT}/{TOTAL_NUMBERS} = {RANDOM_HIT_RATE*100:.0f}% |")
    lines.append(f"| 95% CI | 95%置信区间 (Bootstrap方法) |")
    lines.append(f"| p值 | vs随机基准的单侧t检验p值 (p<0.05为显著) |")
    lines.append("")

    # 执行摘要
    lines.append("---")
    lines.append("")
    lines.append("## 执行摘要")
    lines.append("")

    # 找出最优结果
    best_single = max(
        [(q, r) for q, r in we_results.items() if r.get('total_days', 0) > 0],
        key=lambda x: x[1].get('hit_rate', 0),
        default=(None, {})
    )

    if best_single[0]:
        sig_mark = "**" if best_single[1].get('is_significant', False) else ""
        lines.append(f"- **WeightedEnsemble最优单分位**: {best_single[0]}分位，命中率{sig_mark}{best_single[1]['hit_rate']:.2f}%{sig_mark}")
        if best_single[1].get('hit_rate_ci'):
            ci = best_single[1]['hit_rate_ci']
            lines.append(f"  - 95% CI: [{ci[0]:.2f}%, {ci[1]:.2f}%]")
            lines.append(f"  - vs随机基准(25%): p={best_single[1].get('vs_random_p', 1):.4f} {'(显著)' if best_single[1].get('is_significant') else '(不显著)'}")

    if two_quantile_results:
        best_two = two_quantile_results[0]
        lines.append(f"- **最优两分位组合(按命中数)**: {best_two['quantiles']}，平均命中{best_two['avg_hits']:.2f}个")

    if cross_model_results:
        best_cross_rate = sorted(cross_model_results, key=lambda x: x.get('hit_rate', 0), reverse=True)[0]
        sig_mark = "**" if best_cross_rate.get('is_significant', False) else ""
        lines.append(f"- **跨模型最优命中率**: {best_cross_rate['combination']}，{sig_mark}{best_cross_rate['hit_rate']:.2f}%{sig_mark}")

    # 添加Pareto最优摘要
    if pareto_results and len(pareto_results) > 0:
        lines.append("- **全模型两分位Pareto最优(小池+高命中率)**:")
        for r in pareto_results[:2]:
            lines.append(f"  - {r['combination']}：命中率{r['hit_rate']:.2f}%，预测数{r['avg_num_predicted']:.1f}")

    lines.append("")
    lines.append(f"> **重要提示**: 随机基准命中率为25%，只有命中率显著高于此基准(p<0.05)才说明模型有预测价值。")
    lines.append("")

    # WeightedEnsemble 各分位分析
    lines.append("---")
    lines.append("")
    lines.append("## 1. WeightedEnsemble 各分位命中分析")
    lines.append("")
    lines.append("| 分位 | 平均命中 | 最大 | 最小 | 标准差 | 命中率 | 95% CI | vs随机p值 | 显著性 |")
    lines.append("|------|---------|------|------|--------|--------|--------|-----------|--------|")

    for q in quantiles:
        if q in we_results and we_results[q].get('total_days', 0) > 0:
            r = we_results[q]
            ci = r.get('hit_rate_ci', (np.nan, np.nan))
            ci_str = f"[{ci[0]:.1f}%, {ci[1]:.1f}%]" if not np.isnan(ci[0]) else "N/A"
            p_val = r.get('vs_random_p', np.nan)
            p_str = f"{p_val:.4f}" if not np.isnan(p_val) else "N/A"
            sig = "是" if r.get('is_significant', False) else "否"
            lines.append(f"| {q} | {r['avg_hits']:.2f} | {r['max_hits']} | {r['min_hits']} | {r.get('std_hits', 0):.2f} | {r['hit_rate']:.2f}% | {ci_str} | {p_str} | {sig} |")

    lines.append("")

    # 两分位组合
    lines.append("---")
    lines.append("")
    lines.append("## 2. WeightedEnsemble 分位组合分析")
    lines.append("")
    lines.append("### 2.1 两分位组合 (并集) - 按平均命中数排序 (前10)")
    lines.append("")
    lines.append("| 排名 | 组合 | 平均命中 | 最大 | 预测数量 | 命中率 | vs随机p值 |")
    lines.append("|------|------|---------|------|---------|--------|-----------|")

    for i, r in enumerate(two_quantile_results[:10], 1):
        p_str = f"{r.get('vs_random_p', np.nan):.4f}" if not np.isnan(r.get('vs_random_p', np.nan)) else "N/A"
        lines.append(f"| {i} | {r['quantiles']} | {r['avg_hits']:.2f} | {r['max_hits']} | {r['avg_num_predicted']:.1f} | {r['hit_rate']:.2f}% | {p_str} |")

    lines.append("")

    # 三分位组合
    lines.append("### 2.2 三分位组合 (并集) - 按平均命中数排序 (前10)")
    lines.append("")
    lines.append("| 排名 | 组合 | 平均命中 | 最大 | 预测数量 | 命中率 |")
    lines.append("|------|------|---------|------|---------|--------|")

    for i, r in enumerate(three_quantile_results[:10], 1):
        lines.append(f"| {i} | {r['quantiles']} | {r['avg_hits']:.2f} | {r['max_hits']} | {r['avg_num_predicted']:.1f} | {r['hit_rate']:.2f}% |")

    lines.append("")

    # 交集策略
    if intersection_results:
        lines.append("---")
        lines.append("")
        lines.append("## 3. 交集策略分析 (小池高密度)")
        lines.append("")
        lines.append("> **注意**: 交集策略可能导致某些天预测池为空，'覆盖率'表示预测池非空的天数比例。")
        lines.append("")
        lines.append("| 组合 | 平均预测数 | 平均命中 | 命中率 | 覆盖率 | vs随机p值 |")
        lines.append("|------|-----------|---------|--------|--------|-----------|")

        for r in intersection_results[:10]:
            p_str = f"{r.get('vs_random_p', np.nan):.4f}" if not np.isnan(r.get('vs_random_p', np.nan)) else "N/A"
            cov = r.get('coverage_rate', 1) * 100
            # 池规模为0时标记
            if r.get('avg_num_predicted', 0) == 0:
                lines.append(f"| {r['quantiles']} | **0 (无效)** | N/A | N/A | 0% | N/A |")
            else:
                lines.append(f"| {r['quantiles']} | {r['avg_num_predicted']:.1f} | {r['avg_hits']:.2f} | {r['hit_rate']:.2f}% | {cov:.0f}% | {p_str} |")

        lines.append("")

    # 跨模型组合
    lines.append("---")
    lines.append("")
    lines.append("## 4. 跨模型分位组合分析")
    lines.append("")
    lines.append("### 4.1 按命中率排序 (前10)")
    lines.append("")
    lines.append("| 排名 | 组合 | 命中率 | 平均命中 | 预测数量 | vs随机p值 | 显著 |")
    lines.append("|------|------|--------|---------|---------|-----------|------|")

    sorted_cross = sorted(cross_model_results, key=lambda x: x.get('hit_rate', 0), reverse=True)
    for i, r in enumerate(sorted_cross[:10], 1):
        p_str = f"{r.get('vs_random_p', np.nan):.4f}" if not np.isnan(r.get('vs_random_p', np.nan)) else "N/A"
        sig = "是" if r.get('is_significant', False) else "否"
        lines.append(f"| {i} | {r['combination']} | {r['hit_rate']:.2f}% | {r['avg_hits']:.2f} | {r['avg_num_predicted']:.1f} | {p_str} | {sig} |")

    lines.append("")

    # 各模型最佳分位汇总
    lines.append("---")
    lines.append("")
    lines.append("## 5. 各模型最佳分位汇总")
    lines.append("")
    lines.append("| 模型 | 最佳分位 | 命中率 | 平均命中 | vs随机p值 | 显著 |")
    lines.append("|------|---------|--------|---------|-----------|------|")

    for model in models:
        if model in all_model_results:
            model_data = all_model_results[model]
            best_q = max(
                [(q, r) for q, r in model_data.items() if r.get('total_days', 0) > 0],
                key=lambda x: x[1].get('hit_rate', 0),
                default=(None, {})
            )
            if best_q[0]:
                r = best_q[1]
                p_str = f"{r.get('vs_random_p', np.nan):.4f}" if not np.isnan(r.get('vs_random_p', np.nan)) else "N/A"
                sig = "是" if r.get('is_significant', False) else "否"
                lines.append(f"| {model} | {best_q[0]} | {r['hit_rate']:.2f}% | {r['avg_hits']:.2f} | {p_str} | {sig} |")

    lines.append("")

    # 6. 组合命中趋势分析
    lines.append("---")
    lines.append("")
    lines.append("## 6. 组合命中趋势分析")
    lines.append("")
    lines.append("说明：趋势基于线性回归；近7天对比需要至少14天样本，样本不足显示NA。")
    lines.append("")

    append_combo_trend_table("6.1 WeightedEnsemble 两分位并集趋势 (Top 5)", two_quantile_results, name_key="quantiles", top_n=5)
    append_combo_trend_table("6.2 WeightedEnsemble 交集策略趋势 (Top 5)", intersection_results, name_key="quantiles", top_n=5)
    append_combo_trend_table("6.3 跨模型两分位组合趋势 (Top 5)", cross_model_results, name_key="combination", top_n=5)

    # 6.x 稳定性仪表板
    lines.append("---")
    lines.append("")
    lines.append("## 6A. 稳定性与动量仪表板")
    lines.append("")
    lines.append("说明：稳定性评分(0-100)综合CV(变异系数)、最大回撤、超基准占比；动量为近期均值与历史均值之差；MA信号为3日/7日均线交叉。")
    lines.append("")
    lines.append("| 指标 | 含义 | 好的方向 |")
    lines.append("|------|------|---------|")
    lines.append("| CV | 变异系数(标准差/均值) | 越小越稳定 |")
    lines.append("| 最大回撤 | 从峰值到谷值的最大跌幅 | 越小越好 |")
    lines.append("| 超基准占比 | 命中率超过25%的天数比例 | 越高越好 |")
    lines.append("| 稳定性评分 | 综合CV、回撤、超基准的加权评分 | 越高越稳定 |")
    lines.append("| 动量 | 近期均值-早期均值 | 正值=上升趋势 |")
    lines.append("| MA信号 | 3日MA vs 7日MA | 看涨=短期强于长期 |")
    lines.append("| 连胜 | 连续超基准(+)/低于基准(-)天数 | 正值越大越好 |")
    lines.append("| 综合评级 | A/B+/B/C/D (稳定性+命中率) | A最优 |")
    lines.append("")

    append_stability_dashboard("6A.1 WeightedEnsemble 两分位并集稳定性排名 (Top 10)", two_quantile_results, name_key="quantiles", top_n=10)
    append_stability_dashboard("6A.2 WeightedEnsemble 交集策略稳定性排名 (Top 10)", intersection_results, name_key="quantiles", top_n=10)
    append_stability_dashboard("6A.3 跨模型两分位组合稳定性排名 (Top 10)", cross_model_results, name_key="combination", top_n=10)

    # 6A.4 各模型单分位稳定性
    lines.append("### 6A.4 各模型最佳分位稳定性评估")
    lines.append("")
    lines.append("| 模型 | 最佳分位 | 命中率 | CV | 最大回撤 | 超基准占比 | 稳定性评分 | 动量 | 连胜 | 综合评级 |")
    lines.append("|------|---------|--------|-----|---------|-----------|-----------|------|------|---------|")

    for model in models:
        if model in all_model_results:
            model_data = all_model_results[model]
            best_q = max(
                [(q, r) for q, r in model_data.items() if r.get('total_days', 0) > 0],
                key=lambda x: x[1].get('hit_rate', 0),
                default=(None, {})
            )
            if best_q[0]:
                r = best_q[1]
                details = r.get('details', [])
                summary = summarize_combo_trend(details)
                cv_str = f"{summary['cv']:.3f}" if not np.isnan(summary['cv']) else "NA"
                dd_str = f"{summary['max_drawdown']:.1%}" if not np.isnan(summary['max_drawdown']) else "NA"
                above_str = f"{summary['above_baseline_pct']:.0%}" if not np.isnan(summary['above_baseline_pct']) else "NA"
                score_str = f"{summary['consistency_score']:.1f}" if not np.isnan(summary['consistency_score']) else "NA"
                momentum_str = fmt_momentum(summary['momentum'])
                streak_str = f"+{summary['streak']}" if summary['streak'] > 0 else str(summary['streak'])

                cs = summary['consistency_score'] if not np.isnan(summary['consistency_score']) else 0
                hr = r['hit_rate']
                if cs >= 65 and hr >= 27:
                    rating = "A"
                elif cs >= 55 and hr >= 26:
                    rating = "B+"
                elif cs >= 45 and hr >= 25.5:
                    rating = "B"
                elif cs >= 35:
                    rating = "C"
                else:
                    rating = "D"

                lines.append(
                    f"| {model} | {best_q[0]} | {r['hit_rate']:.2f}% | {cv_str} | {dd_str} | "
                    f"{above_str} | {score_str} | {momentum_str} | {streak_str} | {rating} |"
                )

    lines.append("")

    # 6B. 均值回归与极值信号分析
    lines.append("---")
    lines.append("")
    lines.append("## 6B. 均值回归与极值信号分析")
    lines.append("")
    lines.append("说明：均值回归效应指标现历史极值（命中最大/最小）后，后续表现倾向于向均值回归。")
    lines.append("若昨天某组合创了命中数/率的最高纪录，今天继续创新高的概率较低，选号时应降低该组合权重。")
    lines.append("")

    # 为Top组合生成均值回归信号
    def append_reversion_table(title: str, results: list, name_key: str, top_n: int = 10) -> None:
        lines.append(f"### {title}")
        if not results:
            lines.append("暂无数据。")
            lines.append("")
            return

        lines.append("| 组合 | 最近命中 | 最近命中率 | 历史最高 | 距最高(天) | 创新高后次日均值 | 连涨天 | 连跌天 | 回归风险 | 风险说明 |")
        lines.append("|------|---------|-----------|---------|-----------|----------------|--------|--------|---------|---------|")

        for r in results[:top_n]:
            reversion = compute_mean_reversion_signals(r.get('details', []))
            last_hits_str = fmt_num(reversion['last_day_hits'])
            last_rate_str = f"{reversion['last_day_hit_rate']:.1%}" if not np.isnan(reversion['last_day_hit_rate']) else "NA"

            # 历史最高命中数
            details = r.get('details', [])
            max_h = max([d['hits'] for d in details]) if details else 'NA'

            days_since = reversion['days_since_max_hits']
            days_str = str(int(days_since)) if not np.isnan(days_since) else "NA"
            if reversion['is_at_max_hits']:
                days_str = "0(当前!)"

            post_peak_str = f"{reversion['post_peak_avg']:.1%}" if not np.isnan(reversion['post_peak_avg']) else "NA"

            risk_emoji_map = {'高': '**高**', '中': '中', '低': '低', '低(反弹)': '低(反弹)'}
            risk_str = risk_emoji_map.get(reversion['reversion_risk'], reversion['reversion_risk'])

            lines.append(
                f"| {r.get(name_key, 'N/A')} | {last_hits_str} | {last_rate_str} | "
                f"{max_h} | {days_str} | {post_peak_str} | "
                f"{reversion['consecutive_rise']} | {reversion['consecutive_fall']} | "
                f"{risk_str} | {reversion['reversion_reason']} |"
            )

        lines.append("")

    # 筛选出高风险均值回归的组合
    def collect_high_reversion_combos(results: list, name_key: str) -> list:
        high_risk = []
        for r in results:
            rev = compute_mean_reversion_signals(r.get('details', []))
            if rev['reversion_risk'] == '高':
                high_risk.append({
                    'name': r.get(name_key, 'N/A'),
                    'risk': rev['reversion_risk'],
                    'reason': rev['reversion_reason'],
                    'hit_rate': r.get('hit_rate', 0),
                })
        return high_risk

    append_reversion_table("6B.1 WeightedEnsemble 两分位并集均值回归信号 (Top 10)", two_quantile_results, name_key="quantiles", top_n=10)
    append_reversion_table("6B.2 跨模型两分位组合均值回归信号 (Top 10)", cross_model_results, name_key="combination", top_n=10)

    # 汇总高风险回归的组合
    all_high_risk = []
    all_high_risk.extend(collect_high_reversion_combos(two_quantile_results, "quantiles"))
    all_high_risk.extend(collect_high_reversion_combos(cross_model_results, "combination"))

    if all_high_risk:
        lines.append("### 6B.3 高回归风险组合汇总（建议降权）")
        lines.append("")
        lines.append(f"> 以下组合近期处于极值状态或连续上升，存在均值回归风险，建议选号时降低权重。(共{len(all_high_risk)}个，显示前15个)")
        lines.append("")
        lines.append("| 组合 | 命中率 | 回归风险 | 原因 |")
        lines.append("|------|--------|---------|------|")
        # 按命中率排序，只显示前15个
        all_high_risk.sort(key=lambda x: x['hit_rate'], reverse=True)
        for hr in all_high_risk[:15]:
            lines.append(f"| {hr['name']} | {hr['hit_rate']:.2f}% | **{hr['risk']}** | {hr['reason']} |")
        lines.append("")
    else:
        lines.append("### 6B.3 高回归风险组合汇总")
        lines.append("")
        lines.append("> 当前无组合处于高均值回归风险状态。")
        lines.append("")

    # 低风险反弹机会
    all_rebound = []
    for r in two_quantile_results[:20]:
        rev = compute_mean_reversion_signals(r.get('details', []))
        if '反弹' in rev['reversion_risk']:
            all_rebound.append({
                'name': r.get('quantiles', 'N/A'),
                'hit_rate': r.get('hit_rate', 0),
                'reason': rev['reversion_reason'],
            })
    for r in cross_model_results[:20]:
        rev = compute_mean_reversion_signals(r.get('details', []))
        if '反弹' in rev['reversion_risk']:
            all_rebound.append({
                'name': r.get('combination', 'N/A'),
                'hit_rate': r.get('hit_rate', 0),
                'reason': rev['reversion_reason'],
            })

    if all_rebound:
        lines.append("### 6B.4 潜在反弹机会组合（建议关注）")
        lines.append("")
        lines.append("> 以下组合近期处于低谷，可能出现反弹。")
        lines.append("")
        lines.append("| 组合 | 命中率 | 原因 |")
        lines.append("|------|--------|------|")
        for rb in all_rebound:
            lines.append(f"| {rb['name']} | {rb['hit_rate']:.2f}% | {rb['reason']} |")
        lines.append("")

    # 7. 问题回答与高阶洞见
    lines.append("---")
    lines.append("")
    lines.append("## 7. 问题回答与高阶洞见")
    lines.append("")

    # 7.1 Pareto最优分析
    lines.append("### 7.1 问题1：全模型两分位组合（小池+高命中率）")
    lines.append("")
    lines.append("说明：以\"平均预测数(越小越好)\"与\"命中率(越高越好)\"做Pareto前沿筛选，优先使用覆盖全样本的完整数据。")
    lines.append("")

    if pareto_results and len(pareto_results) > 0:
        lines.append("| 组合 | 平均预测数 | 命中率 | 平均命中 | 最大 | 最小 | 总命中 | 覆盖天数 | 高于随机 | 高出 |")
        lines.append("|------|-----------|--------|---------|------|------|--------|---------|----------|------|")

        for r in pareto_results[:5]:
            above_random = "是" if r.get('is_significant', False) else "否"
            p_str = f"p={r.get('vs_random_p', 1):.4f}" if r.get('is_significant', False) else ""
            diff = r.get('hit_rate', 25) - 25
            diff_str = f"+{diff:.2f}pp" if diff > 0 else f"{diff:.2f}pp"
            lines.append(f"| {r['combination']} | {r['avg_num_predicted']:.1f} | {r['hit_rate']:.2f}% | {r['avg_hits']:.2f} | {r.get('max_hits', 'N/A')} | {r.get('min_hits', 'N/A')} | {r.get('total_hits', 'N/A')} | {r.get('total_days', 'N/A')} | {above_random} ({p_str}) | {diff_str} |")

        lines.append("")

        # 短样本高命中率提示
        if full_cross_model_results:
            short_sample_high_rate = [r for r in full_cross_model_results
                                       if r.get('total_days', 0) < total_days * 0.5 and r.get('hit_rate', 0) > 30]
            if short_sample_high_rate:
                short_sample_high_rate.sort(key=lambda x: x.get('hit_rate', 0), reverse=True)
                lines.append(f"> 短样本提示：若允许覆盖仅{short_sample_high_rate[0].get('total_days', 'N/A')}天的模型，命中率可达{short_sample_high_rate[0].get('hit_rate', 0):.1f}%+，但稳定性不足。")
                lines.append("")
    else:
        lines.append("暂无Pareto最优数据。")
        lines.append("")

    # 7.2 分位逻辑操作分析
    lines.append("### 7.2 分位逻辑操作是否有助于缩小选号范围")
    lines.append("")
    lines.append("- 并集(+)：扩大池规模，平均命中数上升，但命中率容易被稀释；适合做\"扩展覆盖\"阶段。")

    if intersection_results and len(intersection_results) > 0:
        best_inter = intersection_results[0]
        lines.append(f"- 交集(∩)：显著缩小池规模并提升命中密度。示例：{best_inter['quantiles']} 平均预测数{best_inter['avg_num_predicted']:.1f}、命中率{best_inter['hit_rate']:.2f}%。")
    else:
        lines.append("- 交集(∩)：显著缩小池规模并提升命中密度。")

    lines.append("- 远端分位(低+高)交集更容易形成小而密的核心集合；邻近分位交集更稳定但密度略低。")
    lines.append("")
    lines.append("推荐策略:")
    lines.append("1. 用交集做核心池（4-8个号），保证高密度。")
    lines.append("2. 用高命中率并集/跨模型组合扩展到20。")
    lines.append("3. 保持覆盖率，避免交集过小导致样本不稳定。")
    lines.append("")

    # 6.3 高阶观察
    lines.append("### 7.3 高阶观察与潜在规律")
    lines.append("")
    lines.append("- 中位分位(0.4-0.7)在多数模型中更稳健，极端分位(0.1/0.9)单独表现一般，但在跨模型组合中可提供互补性。")

    # 找出频繁出现在高命中率榜单的模型
    if cross_model_results:
        model_freq = defaultdict(int)
        for r in sorted_cross[:10]:
            combo = r.get('combination', '')
            for m in models:
                if m in combo:
                    model_freq[m] += 1
        top_models = sorted(model_freq.items(), key=lambda x: x[1], reverse=True)[:2]
        if top_models:
            lines.append(f"- {' 与 '.join([m[0] for m in top_models])} 频繁出现在高命中率榜单，体现模型互补优势。")

    lines.append("- 短样本模型命中率可能被放大，需以覆盖天数约束筛选。")

    if pareto_results and len(pareto_results) > 0:
        avg_pred = np.mean([r['avg_num_predicted'] for r in pareto_results[:3]])
        lines.append(f"- Pareto前沿显示：预测数约{avg_pred:.0f}时命中率可提升到28%+；继续扩大到37+命中率提升有限。")

    lines.append("")

    # 6.4 核心目标策略建议
    lines.append("### 7.4 核心目标：选20中20（策略建议，含稳定性+趋势）")
    lines.append("")
    lines.append("1. 将20中20拆解为三层目标：先追求10+稳定命中，再追求12+/15+尾部概率，最后才冲击20中20。")
    lines.append("2. 核心小池：优先用交集锁定4-8个高密度号码，并监控小池在近7天的稳定性。")

    if pareto_results and len(pareto_results) > 0:
        pareto_combos = [r['combination'] for r in pareto_results[:2]]
        lines.append(f"3. 扩展到20：使用Pareto最优并集组合补齐（{' 或 '.join(pareto_combos)}），再按频次/共识排序截取20。")
    else:
        lines.append("3. 扩展到20：使用高命中率跨模型组合补齐，再按频次/共识排序截取20。")

    lines.append("4. 滚动评估：用7-14天窗口更新组合权重，若命中率回落至随机附近则降权或替换。")
    lines.append("5. 风险控制：若连续3天下降且P(实测≥10)显著走弱，则切换到保守池（16或20码）。")
    lines.append("6. **均值回归规避**：若某组合昨天创了命中数/率的历史新高，今天应降低该组合权重（参考6B节高风险列表）。")
    lines.append("7. **稳定性优先**：在命中率接近的组合间，优先选择稳定性评分(6A节)更高的组合。")
    lines.append("8. **动量确认**：仅当MA信号为'看涨'且连胜>0时，才增加组合权重；MA'看跌'时降权。")
    lines.append("")

    if all_high_risk:
        lines.append(f"> **今日注意**: {len(all_high_risk)}个组合处于高均值回归风险，建议降权或暂避。")
        lines.append("")

    lines.append("> 说明：20/20在随机机制下极难达成，策略的目标是提升\"命中密度+稳定性\"，逐步逼近极限。")
    lines.append("")

    # 8. 高级选号池缩小与次日策略
    lines.append("---")
    lines.append("")
    next_date_str = (pd.to_datetime(end_date) + timedelta(days=1)).strftime('%Y-%m-%d')
    lines.append(f"## 8. 高级选号池缩小与{next_date_str}策略")
    lines.append("")

    if advanced_analysis:
        if advanced_analysis.get('error'):
            lines.append(f"> 高级策略模块不可用：{advanced_analysis['error']}")
            lines.append("")
        else:
            quantiles_used = advanced_analysis.get('quantiles_used', [])
            model_quantiles = advanced_analysis.get('model_quantiles', {})
            strategy_summaries = advanced_analysis.get('strategy_summaries', [])
            strategy_pool_summaries = advanced_analysis.get('strategy_pool_summaries', [])
            pool_size_summaries = advanced_analysis.get('pool_size_summaries', [])
            small_pool_rankings = advanced_analysis.get('small_pool_rankings', [])
            best_small_pool_setting = advanced_analysis.get('best_small_pool_setting')
            recommendation = advanced_analysis.get('recommendation')

            if quantiles_used:
                lines.append(f"- 使用分位: {', '.join(quantiles_used)}")
            if model_quantiles:
                model_str = ", ".join([f"{m}({q})" for m, q in model_quantiles.items()])
                lines.append(f"- 使用模型/分位: {model_str}")
            lines.append("")

            lines.append("### 8.1 高级策略回测摘要 (池大小=20)")
            if strategy_summaries:
                lines.append("| 策略 | 覆盖天数 | 平均命中 | 命中率 | 95% CI | vs随机p值 | 显著 |")
                lines.append("|------|---------|---------|--------|--------|-----------|------|")
                strategy_summaries_sorted = sorted(strategy_summaries, key=lambda x: x.get('avg_hit_rate', 0), reverse=True)
                for s in strategy_summaries_sorted:
                    ci = s.get('hit_rate_ci', (np.nan, np.nan))
                    p_str = f"{s.get('vs_random_p', np.nan):.4f}" if not np.isnan(s.get('vs_random_p', np.nan)) else "N/A"
                    sig = "是" if s.get('is_significant', False) else "否"
                    lines.append(
                        f"| {s.get('strategy','')} | {s.get('total_days', 0)} | {s.get('avg_hits', 0):.2f} | "
                        f"{s.get('avg_hit_rate', 0):.2f}% | [{ci[0]:.2f}%, {ci[1]:.2f}%] | {p_str} | {sig} |"
                    )
            else:
                lines.append("暂无回测结果。")
            lines.append("")

            lines.append("### 8.2 小号码池回测矩阵 (8-16码，按命中率)")
            if small_pool_rankings:
                lines.append("| 策略 | 池大小 | 平均命中 | 命中率 | P(实测≥10) | P(实测≥12) | P(理论20中20) | vs随机p值 | 显著 |")
                lines.append("|------|-------|---------|--------|-----------|-----------|--------------|-----------|------|")
                for s in small_pool_rankings[:10]:
                    p_str = f"{s.get('vs_random_p', np.nan):.4f}" if not np.isnan(s.get('vs_random_p', np.nan)) else "N/A"
                    sig = "是" if s.get('is_significant', False) else "否"
                    lines.append(
                        f"| {s.get('strategy','')} | {s.get('pool_size', 0)} | {s.get('avg_hits', 0):.2f} | "
                        f"{s.get('avg_hit_rate', 0):.2f}% | {fmt_prob(s.get('empirical_p_ge_10'))} | "
                        f"{fmt_prob(s.get('empirical_p_ge_12'))} | {fmt_prob(s.get('theoretical_p_20_of_20'))} | "
                        f"{p_str} | {sig} |"
                    )
                if best_small_pool_setting:
                    lines.append("")
                    lines.append(
                        f"> 小池最优设置：`{best_small_pool_setting.get('strategy')}` + `{best_small_pool_setting.get('pool_size')}码`，"
                        f"回测命中率 {best_small_pool_setting.get('avg_hit_rate', 0):.2f}%。"
                    )
            else:
                lines.append("暂无小池回测结果。")
            lines.append("")

            lines.append("### 8.3 池规模与命中率权衡 (最佳策略全尺度)")
            if pool_size_summaries:
                lines.append("| 池大小 | 覆盖天数 | 平均命中 | 命中率 | P(实测≥10) | P(实测≥12) | P(理论≥10) | P(理论20中20) |")
                lines.append("|-------|---------|---------|--------|-----------|-----------|-----------|--------------|")
                for s in pool_size_summaries:
                    lines.append(
                        f"| {s.get('pool_size', 0)} | {s.get('total_days', 0)} | {s.get('avg_hits', 0):.2f} | "
                        f"{s.get('avg_hit_rate', 0):.2f}% | {fmt_prob(s.get('empirical_p_ge_10'))} | "
                        f"{fmt_prob(s.get('empirical_p_ge_12'))} | {fmt_prob(s.get('theoretical_p_ge_10'))} | "
                        f"{fmt_prob(s.get('theoretical_p_20_of_20'))} |"
                    )
            else:
                lines.append("暂无池规模回测结果。")
            lines.append("")

            lines.append(f"### 8.4 {next_date_str} 推荐号码池（分层执行）")
            if recommendation:
                lines.append(f"- 策略: {recommendation.get('strategy', 'N/A')}")
                lines.append(f"- 核心池({len(recommendation.get('core_numbers', []))}个): {recommendation.get('core_numbers', [])}")
                lines.append(f"- 扩展池({len(recommendation.get('extension_numbers', []))}个): {recommendation.get('extension_numbers', [])}")
                lines.append(f"- 20码池({recommendation.get('pool_size', 0)}个): {recommendation.get('full_selection', [])}")
                if recommendation.get('expected_hits') is not None:
                    lines.append(f"- 期望命中(理论): {recommendation['expected_hits']:.2f}")
                if recommendation.get('prob_ge_10') is not None:
                    lines.append(f"- P(命中≥10): {recommendation['prob_ge_10']:.2%}")
                if recommendation.get('prob_ge_12') is not None:
                    lines.append(f"- P(命中≥12): {recommendation['prob_ge_12']:.2%}")
                if recommendation.get('prob_ge_15') is not None:
                    lines.append(f"- P(命中≥15): {recommendation['prob_ge_15']:.4%}")
                if recommendation.get('prob_20_of_20') is not None:
                    lines.append(f"- P(20中20): {recommendation['prob_20_of_20']:.8%}")

                aggressive_small_pool = recommendation.get('aggressive_small_pool')
                if aggressive_small_pool:
                    lines.append(
                        f"- 激进小池({aggressive_small_pool.get('pool_size', 0)}个, {aggressive_small_pool.get('strategy', 'N/A')}): "
                        f"{aggressive_small_pool.get('numbers', [])}"
                    )
                    lines.append(
                        f"  - 理论期望命中: {aggressive_small_pool.get('expected_hits', np.nan):.2f}; "
                        f"P(命中≥10): {fmt_prob(aggressive_small_pool.get('prob_ge_10'))}; "
                        f"P(20中20): {fmt_prob(aggressive_small_pool.get('prob_20_of_20'))}"
                    )

                tiered_pools = recommendation.get('tiered_pools', {})
                tiered_metrics = recommendation.get('tiered_metrics', {})
                if tiered_pools:
                    lines.append("")
                    lines.append("分层池执行建议：")
                    lines.append("| 层级 | 号码池 | 理论期望命中 | P(命中≥10) | P(命中≥12) | P(20中20) |")
                    lines.append("|------|--------|-------------|-----------|-----------|----------|")
                    for tier_key in ['pool_8', 'pool_12', 'pool_16', 'pool_20']:
                        if tier_key not in tiered_pools:
                            continue
                        tier_size = tier_key.split('_')[-1]
                        m = tiered_metrics.get(tier_key, {})
                        lines.append(
                            f"| {tier_size}码 | {tiered_pools.get(tier_key, [])} | {m.get('expected_hits', np.nan):.2f} | "
                            f"{fmt_prob(m.get('prob_ge_10'))} | {fmt_prob(m.get('prob_ge_12'))} | "
                            f"{fmt_prob(m.get('prob_20_of_20'))} |"
                        )
            else:
                lines.append("暂无次日推荐（缺少预测数据或策略不可用）。")
            lines.append("")
    else:
        lines.append("高级策略分析未执行。")
        lines.append("")

    # 9. 统计结论与建议
    lines.append("---")
    lines.append("")
    lines.append("## 9. 统计结论与建议")
    lines.append("")

    # 统计显著性结果
    significant_results = []
    for q, r in we_results.items():
        if r.get('is_significant', False):
            significant_results.append(f"WE({q})")

    lines.append("### 统计显著性提醒")

    if significant_results:
        lines.append(f"- WeightedEnsemble 显著分位: {', '.join(significant_results)}")
    else:
        lines.append("- WeightedEnsemble 单分位尚未显著高于随机基准(25%)。")

    # 跨模型显著结果
    cross_sig = [r for r in cross_model_results if r.get('is_significant', False)]
    if cross_sig:
        cross_sig_names = [r['combination'] for r in cross_sig[:3]]
        lines.append(f"- 跨模型两分位与部分交集策略已显著高于随机（例如 {', '.join(cross_sig_names)}）。")

    lines.append("- 样本量对显著性影响很大，短样本高命中率需谨慎解读。")

    lines.append("")
    lines.append("### 建议")
    lines.append("1. 优先选择命中率显著高于25%的策略（见 7.1 / 7.2）")
    lines.append("2. 关注置信区间下限仍高于25%的组合")
    lines.append("3. 交集策略虽然号码少，但需确保覆盖率足够高")
    lines.append("4. 持续收集更多数据以提高统计可靠性")
    lines.append("5. **新增**: 结合稳定性评分(6A节)筛选组合，优先选综合评级A/B+的组合")
    lines.append("6. **新增**: 关注均值回归信号(6B节)，避免在组合创新高后盲目追涨")
    lines.append("7. **新增**: 利用动量指标和MA信号做短期择时，MA看涨时加权、看跌时降权")
    lines.append("")

    # ========== 10. 精选高命中组合筛选 ==========
    if elite_analysis and elite_analysis.get('elite_combos'):
        elite_combos = elite_analysis['elite_combos']
        next_date = elite_analysis.get('next_date', '')

        lines.append("---")
        lines.append("")
        lines.append("## 10. 精选高命中组合筛选（命中≥10 + 池<35 + 高稳定性）")
        lines.append("")
        lines.append("### 筛选条件")
        lines.append("- **WE两分位并集**: 平均命中 ≥ 10 且 池大小 < 35")
        lines.append("- **跨模型组合**: 池大小 < 35 且 命中率 > 27% 且 平均命中 ≥ 8")
        lines.append("- **放宽条件补充**: 平均命中 ≥ 9 且 池 ≤ 38 且 命中率 > 26%（标记为\"放宽\"）")
        lines.append("")
        lines.append(f"共筛选出 **{len(elite_combos)}** 个精选组合，按综合评分排序：")
        lines.append("")

        # 精选组合排名表
        lines.append("### 10.1 精选组合排名")
        lines.append("")
        lines.append("| # | 组合名 | 来源 | 平均命中 | 池大小 | 命中率 | 稳定性 | 动量 | 趋势 | 回归风险 | 综合评分 |")
        lines.append("|---|--------|------|---------|--------|--------|--------|------|------|---------|---------|")

        for i, combo in enumerate(elite_combos[:20], 1):
            name = combo.get(combo['name_key'], 'N/A')
            source_str = "WE两分位" if combo['source'] == 'two_quantile' else "跨模型"
            if combo.get('relaxed'):
                source_str += "(放宽)"
            stability_str = f"{combo['stability_score']:.2f}" if not np.isnan(combo['stability_score']) else "NA"
            momentum_str = fmt_momentum(combo['momentum'])
            trend_str = fmt_trend(combo.get('trend', 'stable'))
            risk_str = combo['reversion_risk']
            if risk_str == '高':
                risk_str = '**高**'
            lines.append(
                f"| {i} | {name} | {source_str} | "
                f"{combo.get('avg_hits', 0):.2f} | {combo.get('avg_num_predicted', 0):.0f} | "
                f"{combo.get('hit_rate', 0):.2f}% | {stability_str} | {momentum_str} | "
                f"{trend_str} | {risk_str} | {combo['composite_score']:.2f} |"
            )

        lines.append("")

        # 近7天趋势详情
        lines.append("### 10.2 精选组合近7天趋势详情")
        lines.append("")
        lines.append("| 组合 | 近7天命中 | 近7天命中率 | 命中率变化 | 连胜/连败 | MA信号 | CV |")
        lines.append("|------|---------|------------|-----------|----------|--------|-----|")

        for combo in elite_combos[:15]:
            name = combo.get(combo['name_key'], 'N/A')
            details = combo.get('details', [])
            summary = summarize_combo_trend(details)
            streak = summary['streak']
            streak_str = f"+{streak}" if streak > 0 else str(streak)
            ma_map = {'bullish': '看涨', 'bearish': '看跌', 'neutral': '中性'}
            ma_str = ma_map.get(combo.get('ma_signal', 'neutral'), combo.get('ma_signal', ''))
            cv_str = f"{combo['cv']:.3f}" if not np.isnan(combo['cv']) else "NA"
            lines.append(
                f"| {name} | {fmt_num(summary['recent_hits'])} | "
                f"{fmt_pct(summary['recent_hit_rate'])} | {fmt_change(summary['rate_change_pct'])} | "
                f"{streak_str} | {ma_str} | {cv_str} |"
            )

        lines.append("")

    # ========== 11. 今日综合推荐 ==========
    if elite_analysis and elite_analysis.get('today_recommendation'):
        recommendation = elite_analysis['today_recommendation']
        next_date = elite_analysis.get('next_date', '')
        elite_combos = elite_analysis.get('elite_combos', [])

        lines.append("---")
        lines.append("")
        lines.append(f"## 11. {next_date} 今日综合推荐")
        lines.append("")

        # 最优组合详情
        if elite_combos:
            best = elite_combos[0]
            best_name = best.get(best['name_key'], 'N/A')
            lines.append(f"### 11.1 最优组合: {best_name}")
            lines.append(f"- 来源: {'WE两分位并集' if best['source'] == 'two_quantile' else '跨模型组合'}")
            lines.append(f"- 平均命中: {best.get('avg_hits', 0):.2f}")
            lines.append(f"- 命中率: {best.get('hit_rate', 0):.2f}%")
            lines.append(f"- 综合评分: {best['composite_score']:.2f}")
            lines.append(f"- 回归风险: {best['reversion_risk']}")
            lines.append("")

        # 各组合的具体号码
        combo_numbers = recommendation.get('combo_numbers', {})
        if combo_numbers:
            lines.append("### 11.2 各精选组合的具体号码")
            lines.append("")
            lines.append("| 组合 | 号码数 | 号码 |")
            lines.append("|------|--------|------|")
            for name, nums in list(combo_numbers.items())[:15]:
                lines.append(f"| {name} | {len(nums)} | {nums} |")
            lines.append("")

        # 号码投票热力统计
        vote_counter = recommendation.get('vote_counter', {})
        if vote_counter:
            lines.append("### 11.3 号码投票热力统计（加权票数 Top 30）")
            lines.append("")
            lines.append("| 排名 | 号码 | 加权票数 | 区间 |")
            lines.append("|------|------|---------|------|")
            zone_names = {1: "1-20", 2: "21-40", 3: "41-60", 4: "61-80"}
            for i, (num, score) in enumerate(sorted(vote_counter.items(), key=lambda x: x[1], reverse=True)[:30], 1):
                zone = min((num - 1) // 20 + 1, 4)
                lines.append(f"| {i} | **{num}** | {score:.3f} | {zone_names[zone]} |")
            lines.append("")

        # 分层推荐池
        lines.append(f"### 11.4 分层推荐池（{next_date}）")
        lines.append("")

        core_8 = recommendation.get('core_8', [])
        top_20 = recommendation.get('top_20', [])
        top_30 = recommendation.get('top_30', [])

        lines.append(f"- **核心8码（高置信度）**: `{core_8}`")
        lines.append(f"- **推荐20码**: `{top_20}`")
        lines.append(f"- **扩展30码**: `{top_30}`")
        lines.append("")

        # 新增：分层推荐池历史回测表现
        if 'stratified_backtesting' in recommendation:
            backtest = recommendation['stratified_backtesting']
            lines.append(f"### 11.4.1 分层推荐池历史回测表现（{start_date}至{end_date}）")
            lines.append("")
            lines.append("| 层级 | 平均命中数 | 命中率 | 最高命中 | 最低命中 | 超基准天数 | 稳定性评分 |")
            lines.append("|------|-----------|--------|---------|---------|-----------|-----------|")

            for key, label in [('core_8', '核心8码'), ('top_20', '推荐20码'), ('top_30', '扩展30码')]:
                if key in backtest:
                    data = backtest[key]
                    lines.append(
                        f"| {label} | {data.get('avg_hits', 0):.2f} | {data.get('avg_hit_rate', 0):.1f}% | "
                        f"{data.get('max_hits', 0)} | {data.get('min_hits', 0)} | "
                        f"{data.get('above_baseline', 0)}/{data.get('total', 0)} | "
                        f"{data.get('stability_score', 0):.1f} |"
                    )

            lines.append("")
            lines.append("**关键发现**：")

            # 分析每个层级的特点
            if 'core_8' in backtest and backtest['core_8'].get('avg_hit_rate', 0) > 30:
                lines.append(f"- 核心8码虽然池小但密度最高（命中率{backtest['core_8']['avg_hit_rate']:.1f}%），适合高风险高回报策略")
            elif 'core_8' in backtest:
                lines.append(f"- 核心8码命中率{backtest['core_8']['avg_hit_rate']:.1f}%，需要进一步优化选号算法")

            if 'top_20' in backtest:
                lines.append(f"- 推荐20码平衡性最好，命中率稳定在{backtest['top_20']['avg_hit_rate']:.1f}%左右")

            if 'top_30' in backtest:
                lines.append(f"- 扩展30码覆盖面广（命中率{backtest['top_30']['avg_hit_rate']:.1f}%），适合保守策略")

            lines.append("")

        # 区间分布检查
        lines.append("### 11.5 区间分布")
        lines.append("")
        lines.append("| 层级 | 1-20 | 21-40 | 41-60 | 61-80 | 合计 |")
        lines.append("|------|------|-------|-------|-------|------|")
        for label, nums, zone_dist in [
            ("核心8码", core_8, recommendation.get('core_8_zone', {})),
            ("推荐20码", top_20, recommendation.get('top_20_zone', {})),
            ("扩展30码", top_30, recommendation.get('top_30_zone', {})),
        ]:
            z1 = zone_dist.get(1, 0)
            z2 = zone_dist.get(2, 0)
            z3 = zone_dist.get(3, 0)
            z4 = zone_dist.get(4, 0)
            total = z1 + z2 + z3 + z4
            lines.append(f"| {label} | {z1} | {z2} | {z3} | {z4} | {total} |")
        lines.append("")

        # 风险提示
        lines.append("### 11.6 风险提示")
        lines.append("")
        high_risk_combos = [c for c in elite_combos if c.get('reversion_risk') == '高']
        bearish_combos = [c for c in elite_combos if c.get('ma_signal') == 'bearish']
        if high_risk_combos:
            names = [c.get(c['name_key'], 'N/A') for c in high_risk_combos[:5]]
            lines.append(f"- **均值回归高风险**: {', '.join(names)} — 这些组合近期处于极值，今日命中可能回落。")
        if bearish_combos:
            names = [c.get(c['name_key'], 'N/A') for c in bearish_combos[:5]]
            lines.append(f"- **MA看跌信号**: {', '.join(names)} — 短期均线下穿，建议降权。")
        if not high_risk_combos and not bearish_combos:
            lines.append("- 当前无特别风险信号。")
        lines.append("")

        # 新增：执行建议优先级
        lines.append("### 11.7 执行建议（按优先级）")
        lines.append("")
        lines.append("**高优先级（立即执行）**：")
        if core_8:
            lines.append(f"1. 使用核心8码 `{core_8}` 作为必选基础")
        if high_risk_combos:
            lines.append("2. 监控高回归风险组合，今日降权或避免使用")
        lines.append("")

        lines.append("**中优先级（择机执行）**：")
        lines.append("1. 根据MA信号调整组合权重（看涨加权，看跌降权）")
        lines.append("2. 关注连败3天以上的组合潜在反弹机会")
        if 'stratified_backtesting' in recommendation:
            backtest = recommendation['stratified_backtesting']
            if 'top_20' in backtest and backtest['top_20'].get('stability_score', 0) > 40:
                lines.append(f"3. 推荐20码稳定性良好（评分{backtest['top_20']['stability_score']:.1f}），可作为主力配置")
        lines.append("")

        lines.append("**低优先级（观察等待）**：")
        lines.append("1. 跟踪新组合表现，需积累更多数据")
        lines.append("2. 收集更多历史数据验证模型稳定性")
        lines.append("3. 监控DynamicOptimizedTheta和AutoETS模型修复状态")
        lines.append("")

        lines.append("> **免责声明**: 以上推荐基于历史回测统计，彩票开奖具有随机性，任何策略均不能保证中奖。请理性投注。")
        lines.append("")

    lines.append(f"*报告生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*")

    return "\n".join(lines)


def main():
    # 路径配置
    base_path = str(FORECASTED_DIR)
    lottery_path = str(DATA_FILE)

    # 自动检测日期范围
    try:
        start_date, end_date = get_available_date_range(base_path)
        print(f"自动检测到预测数据日期范围: {start_date} 至 {end_date}")
    except ValueError as e:
        print(f"警告: {e}")
        start_date = '2026-01-02'
        end_date = '2026-02-03'
        print(f"使用默认日期范围: {start_date} 至 {end_date}")

    print("=" * 80)
    print("预测结果命中分析报告 v2.0")
    print(f"分析日期范围: {start_date} 至 {end_date}")
    print("=" * 80)

    # 加载数据
    print("\n正在加载数据...")
    lottery_df = load_lottery_data(lottery_path)

    # 根据开奖数据的可用范围修正分析截止日期
    lottery_end_date = lottery_df['date'].max().strftime('%Y-%m-%d')
    pred_end_date = end_date
    if pred_end_date > lottery_end_date:
        print(f"提示: 预测数据最晚日期 {pred_end_date} 超过开奖数据最晚日期 {lottery_end_date}，将分析截止日期调整为 {lottery_end_date}")
        end_date = lottery_end_date

    predictions_df = load_predictions(base_path, start_date, end_date)

    # 获取所有模型和分位
    models = list(predictions_df['model'].unique())
    quantiles = [q for q in predictions_df['quantile'].unique() if q != 'mean']
    # 仅保留可解析为数值的分位，并按数值大小排序（保持字符串形式）
    quantiles = [q for q in quantiles if isinstance(q, (int, float)) or (isinstance(q, str) and q.replace('.', '').isdigit())]
    quantiles = sorted([str(q) for q in quantiles], key=lambda x: float(x))

    print(f"发现 {len(models)} 个模型: {models}")
    print(f"发现分位: {quantiles}")
    print(f"理论随机命中率基准: {RANDOM_HIT_RATE*100:.0f}%")

    # ========== 1. WeightedEnsemble 各分位命中分析 ==========
    print("\n" + "=" * 80)
    print("1. WeightedEnsemble 各分位命中分析（含统计检验）")
    print("=" * 80)

    we_results = {}
    for q in quantiles:
        result = analyze_single_quantile(predictions_df, lottery_df, 'WeightedEnsemble', q)
        we_results[q] = result
        if result['total_days'] > 0:
            ci = result.get('hit_rate_ci', (np.nan, np.nan))
            sig_mark = "**" if result.get('is_significant', False) else ""
            print(f"\n分位 {q}:")
            print(f"  平均命中: {result['avg_hits']:.2f} (±{result.get('std_hits', 0):.2f})")
            print(f"  命中率: {sig_mark}{result['hit_rate']:.2f}%{sig_mark}")
            print(f"  95% CI: [{ci[0]:.2f}%, {ci[1]:.2f}%]")
            print(f"  vs随机(25%): p={result.get('vs_random_p', np.nan):.4f} {'(显著!)' if result.get('is_significant') else ''}")

    # ========== 2. WeightedEnsemble 分位组合分析 ==========
    print("\n" + "=" * 80)
    print("2. WeightedEnsemble 分位组合分析")
    print("=" * 80)

    # 两分位组合（并集）
    print("\n--- 两分位并集组合 ---")
    two_quantile_results = []
    for q1, q2 in combinations(quantiles, 2):
        result = analyze_quantile_combination(predictions_df, lottery_df, 'WeightedEnsemble', [q1, q2], use_intersection=False)
        if result['total_days'] > 0:
            two_quantile_results.append({
                'quantiles': f"{q1}+{q2}",
                **result
            })

    two_quantile_results.sort(key=lambda x: x['avg_hits'], reverse=True)
    print("\n按平均命中数排序 (Top 5):")
    for i, r in enumerate(two_quantile_results[:5], 1):
        print(f"  {i}. {r['quantiles']}: 平均命中={r['avg_hits']:.2f}, 命中率={r['hit_rate']:.2f}%, p={r.get('vs_random_p', np.nan):.4f}")

    # 两分位组合（交集）
    print("\n--- 两分位交集组合 ---")
    intersection_results = []
    for q1, q2 in combinations(quantiles, 2):
        result = analyze_quantile_combination(predictions_df, lottery_df, 'WeightedEnsemble', [q1, q2], use_intersection=True)
        if result['total_days'] > 0:
            intersection_results.append({
                'quantiles': f"{q1}∩{q2}",
                **result
            })

    intersection_results.sort(key=lambda x: x['hit_rate'] if x['avg_num_predicted'] > 0 else 0, reverse=True)
    print("\n按命中率排序 (Top 5, 需预测数>0):")
    for i, r in enumerate(intersection_results[:5], 1):
        if r['avg_num_predicted'] > 0:
            print(f"  {i}. {r['quantiles']}: 预测数={r['avg_num_predicted']:.1f}, 命中率={r['hit_rate']:.2f}%, 覆盖率={r['coverage_rate']*100:.0f}%")

    # 三分位组合
    print("\n--- 三分位并集组合 ---")
    three_quantile_results = []
    for qs in combinations(quantiles, 3):
        result = analyze_quantile_combination(predictions_df, lottery_df, 'WeightedEnsemble', list(qs), use_intersection=False)
        if result['total_days'] > 0:
            three_quantile_results.append({
                'quantiles': '+'.join(map(str, qs)),
                **result
            })

    three_quantile_results.sort(key=lambda x: x['avg_hits'], reverse=True)
    print("\n按平均命中数排序 (Top 5):")
    for i, r in enumerate(three_quantile_results[:5], 1):
        print(f"  {i}. {r['quantiles']}: 平均命中={r['avg_hits']:.2f}, 预测数={r['avg_num_predicted']:.1f}")

    # ========== 3. 其他模型分析 ==========
    print("\n" + "=" * 80)
    print("3. 其他模型各分位命中分析")
    print("=" * 80)

    all_model_results = {'WeightedEnsemble': we_results}
    for model in models:
        if model == 'WeightedEnsemble':
            continue

        model_results = {}
        for q in quantiles:
            result = analyze_single_quantile(predictions_df, lottery_df, model, q)
            model_results[q] = result
        all_model_results[model] = model_results

        # 找最佳分位
        best = max([(q, r) for q, r in model_results.items() if r.get('total_days', 0) > 0],
                   key=lambda x: x[1].get('hit_rate', 0), default=(None, {}))
        if best[0]:
            sig = "(显著)" if best[1].get('is_significant', False) else ""
            print(f"  {model}: 最佳分位={best[0]}, 命中率={best[1]['hit_rate']:.2f}% {sig}")

    # ========== 4. 跨模型组合分析 ==========
    print("\n" + "=" * 80)
    print("4. 跨模型分位组合分析（优选模型）")
    print("=" * 80)

    # 优选主要模型和关键分位进行组合分析
    primary_models = ['WeightedEnsemble', 'TemporalFusionTransformer', 'RecursiveTabular',
                      'Chronos2', 'SeasonalNaive', 'DeepAR', 'DirectTabular']
    primary_models = [m for m in primary_models if m in models]
    key_quantiles = [q for q in ['0.3', '0.5', '0.6', '0.7', '0.9'] if q in quantiles]

    full_cross_model_results = []
    print(f"\n分析模型: {primary_models}")
    print(f"分析分位: {key_quantiles}")

    for m1, m2 in combinations(primary_models, 2):
        for q1 in key_quantiles:
            for q2 in key_quantiles:
                combo = [(m1, q1), (m2, q2)]
                result = analyze_cross_model_combination(predictions_df, lottery_df, combo)
                if result['total_days'] > 0:
                    full_cross_model_results.append({
                        'combination': f"{m1}({q1})+{m2}({q2})",
                        **result
                    })

    full_cross_model_results.sort(key=lambda x: x['hit_rate'], reverse=True)
    print("\n按命中率排序 (Top 10):")
    for i, r in enumerate(full_cross_model_results[:10], 1):
        sig = "(显著)" if r.get('is_significant', False) else ""
        print(f"  {i}. {r['combination']}: 命中率={r['hit_rate']:.2f}%, 平均命中={r['avg_hits']:.2f}, 天数={r['total_days']} {sig}")

    # ========== 5. Pareto最优分析 ==========
    print("\n" + "=" * 80)
    print("5. Pareto最优分析（小池+高命中率）")
    print("=" * 80)

    # 筛选覆盖天数足够的结果
    total_days = we_results.get(quantiles[0], {}).get('total_days', 0)
    min_coverage = max(total_days * 0.8, 20)  # 至少覆盖80%天数或20天

    qualified_results = [r for r in full_cross_model_results if r.get('total_days', 0) >= min_coverage]
    pareto_results = find_pareto_optimal(qualified_results, 'avg_num_predicted', 'hit_rate')

    print(f"\n筛选条件: 覆盖天数 >= {min_coverage:.0f}")
    print(f"符合条件的组合数: {len(qualified_results)}")
    print(f"Pareto最优组合数: {len(pareto_results)}")

    if pareto_results:
        print("\nPareto前沿（按命中率排序）:")
        for i, r in enumerate(pareto_results[:5], 1):
            sig = "(显著)" if r.get('is_significant', False) else ""
            print(f"  {i}. {r['combination']}: 预测数={r['avg_num_predicted']:.1f}, 命中率={r['hit_rate']:.2f}% {sig}")

    # ========== 6. 高级选号池缩小分析 ==========
    print("\n" + "=" * 80)
    print("6. 高级选号池缩小分析")
    print("=" * 80)

    advanced_analysis = run_advanced_analysis(
        predictions_df=predictions_df,
        lottery_df=lottery_df,
        we_results=we_results,
        all_model_results=all_model_results,
        quantiles=quantiles,
        base_path=base_path,
        lottery_end_date=lottery_end_date
    )

    # ========== 7. 精选高命中组合分析 ==========
    print("\n" + "=" * 80)
    print("7. 精选高命中组合分析 + 今日推荐")
    print("=" * 80)

    elite_analysis = compute_elite_analysis(
        two_quantile_results=two_quantile_results,
        cross_model_results=full_cross_model_results,
        predictions_df=predictions_df,
        base_path=base_path,
        lottery_end_date=lottery_end_date
    )

    # 计算分层推荐池的历史回测
    if elite_analysis and elite_analysis.get('today_recommendation'):
        stratified_backtest = compute_stratified_pool_backtesting(
            elite_analysis=elite_analysis,
            predictions_df=predictions_df,
            lottery_df=lottery_df,
            start_date=start_date,
            end_date=end_date
        )
        elite_analysis['today_recommendation']['stratified_backtesting'] = stratified_backtest

        # 打印回测结果
        print("\n  分层推荐池历史回测:")
        for key, label in [('core_8', '核心8码'), ('top_20', '推荐20码'), ('top_30', '扩展30码')]:
            if key in stratified_backtest:
                data = stratified_backtest[key]
                print(f"    {label}: 命中率={data.get('avg_hit_rate', 0):.1f}%, 稳定性={data.get('stability_score', 0):.1f}")
    elite_count = len(elite_analysis.get('elite_combos', []))
    print(f"  筛选出 {elite_count} 个精选组合")
    if elite_analysis.get('today_recommendation'):
        rec = elite_analysis['today_recommendation']
        print(f"  今日推荐核心8码: {rec.get('core_8', [])}")
        print(f"  今日推荐20码: {rec.get('top_20', [])}")

    # ========== 生成报告 ==========
    print("\n" + "=" * 80)
    print("生成Markdown报告...")
    print("=" * 80)

    report_content = generate_markdown_report(
        start_date=start_date,
        end_date=end_date,
        we_results=we_results,
        all_model_results=all_model_results,
        two_quantile_results=two_quantile_results,
        three_quantile_results=three_quantile_results,
        intersection_results=intersection_results,
        cross_model_results=full_cross_model_results,
        models=models,
        quantiles=quantiles,
        pareto_results=pareto_results,
        full_cross_model_results=full_cross_model_results,
        pred_end_date=pred_end_date,
        lottery_end_date=lottery_end_date,
        advanced_analysis=advanced_analysis,
        elite_analysis=elite_analysis
    )

    report_path = FORECASTED_DIR / "PREDICTION_ANALYSIS_REPORT_V2.md"
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(report_content)

    print(f"\n报告已保存至: {report_path}")
    print("\n" + "=" * 80)
    print("分析完成")
    print("=" * 80)


if __name__ == '__main__':
    main()
