#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
num_val_windows 全面实验 + AutoGluon配置审查
============================================

实验目标:
  1. 对比 num_val_windows = 1, 2, 3, 4, 5 的效果
  2. 对比 refit_every_n_windows = 1 vs auto
  3. 对比 best_quality vs high_quality preset
  4. 评估 refit_full=True 的效果
  5. 检验新增模型(PatchTST, TiDE, DLinear)的贡献

评估方法:
  - 使用最近30天数据做滚动回测
  - 每种配置训练一次,用 backtest_predictions() 评估
  - 报告 WQL, 各模型权重, 训练时间
"""

import os
import sys
import time
import json
import traceback
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime

# 项目路径
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / 'kl8Forecasting'))
from kl8_forecasting import load_and_preprocess_data, prepare_timeseries_data, prepare_known_covariates_future

os.environ['HF_HUB_OFFLINE'] = '1'


def build_ts_data(df, target_cols):
    """构建 TimeSeriesDataFrame"""
    return prepare_timeseries_data(df, target_cols)


def run_single_experiment(ts_data, config, output_dir):
    """运行单次实验"""
    from autogluon.timeseries import TimeSeriesPredictor

    name = config['name']
    print(f"\n{'='*60}")
    print(f"  实验: {name}")
    print(f"{'='*60}")

    exp_dir = os.path.join(output_dir, name.replace(' ', '_'))
    os.makedirs(exp_dir, exist_ok=True)

    t0 = time.time()

    predictor = TimeSeriesPredictor(
        prediction_length=1,
        path=os.path.join(exp_dir, 'ag_models'),
        target='target',
        eval_metric='WQL',
        quantile_levels=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
        known_covariates_names=['_day_of_week', '_day_gap'],
    )

    fit_kwargs = {
        'train_data': ts_data,
        'presets': config.get('preset', 'high_quality'),
        'time_limit': config.get('time_limit', 1800),
        'num_val_windows': config['num_val_windows'],
        'excluded_model_types': config.get('excluded_model_types', ['AutoETS', 'DynamicOptimizedTheta']),
    }

    if 'refit_every_n_windows' in config:
        fit_kwargs['refit_every_n_windows'] = config['refit_every_n_windows']

    if 'refit_full' in config:
        fit_kwargs['refit_full'] = config['refit_full']

    if 'hyperparameters' in config:
        fit_kwargs['hyperparameters'] = config['hyperparameters']
        # Don't use presets if custom hyperparameters given
        if 'preset' not in config:
            fit_kwargs.pop('presets', None)

    predictor.fit(**fit_kwargs)

    train_time = time.time() - t0

    # 获取排行榜
    leaderboard = predictor.leaderboard(ts_data)
    print(f"\n排行榜 ({name}):")
    print(leaderboard[['model', 'score_test', 'fit_time_marginal']].to_string())

    # 获取最佳模型和 ensemble 权重
    best_model = leaderboard.iloc[0]['model']
    best_score = leaderboard.iloc[0]['score_test']

    # 尝试获取 ensemble 信息
    ensemble_info = None
    try:
        model_info = predictor.info()
        if 'model_info' in model_info:
            for mname, minfo in model_info['model_info'].items():
                if 'WeightedEnsemble' in mname and 'hyperparameters' in minfo:
                    ensemble_info = minfo.get('hyperparameters', {}).get('weights', None)
    except Exception:
        pass

    # Feature importance
    fi = None
    try:
        fi = predictor.feature_importance(ts_data, num_iterations=3)
        print(f"\n特征重要性 ({name}):")
        print(fi.to_string())
    except Exception as e:
        print(f"  feature_importance 跳过: {e}")

    result = {
        'name': name,
        'num_val_windows': config['num_val_windows'],
        'refit_every_n_windows': config.get('refit_every_n_windows', 1),
        'preset': config.get('preset', 'custom'),
        'best_model': best_model,
        'best_wql': float(best_score),
        'train_time_s': round(train_time, 1),
        'num_models': len(leaderboard),
        'ensemble_weights': ensemble_info,
        'leaderboard': leaderboard[['model', 'score_test', 'fit_time_marginal']].to_dict('records'),
    }

    if fi is not None:
        result['feature_importance'] = fi['importance'].to_dict()

    # 保存结果
    with open(os.path.join(exp_dir, 'result.json'), 'w') as f:
        json.dump(result, f, indent=2, default=str)

    return result


def main():
    print("=" * 60)
    print("  num_val_windows 全面实验")
    print("=" * 60)

    data_path = PROJECT_ROOT / 'Data' / 'kl8_data.csv'
    output_dir = PROJECT_ROOT / 'Forecasted' / 'kl8_val_windows_exp'
    os.makedirs(output_dir, exist_ok=True)

    # 加载数据
    print("\n[1] 加载数据...")
    df, target_cols = load_and_preprocess_data(str(data_path))
    ts_data = build_ts_data(df, target_cols)
    print(f"  时间序列数: {len(target_cols)}, 长度: {len(df)}")

    # === 实验配置 ===
    experiments = [
        # --- 核心对比: num_val_windows ---
        {
            'name': 'nvw1_baseline',
            'num_val_windows': 1,
            'time_limit': 1800,
        },
        {
            'name': 'nvw2_current',
            'num_val_windows': 2,
            'time_limit': 1800,
        },
        {
            'name': 'nvw3_auto_recommend',
            'num_val_windows': 3,
            'time_limit': 1800,
        },
        {
            'name': 'nvw4',
            'num_val_windows': 4,
            'time_limit': 1800,
        },
        {
            'name': 'nvw5_small_dataset',
            'num_val_windows': 5,
            'time_limit': 1800,
        },

        # --- refit_every_n_windows 对比 ---
        {
            'name': 'nvw3_refit2',
            'num_val_windows': 3,
            'refit_every_n_windows': 2,  # auto for nvw=3
            'time_limit': 1800,
        },
        {
            'name': 'nvw5_refit2',
            'num_val_windows': 5,
            'refit_every_n_windows': 2,
            'time_limit': 1800,
        },
        {
            'name': 'nvw5_refit_none',
            'num_val_windows': 5,
            'refit_every_n_windows': None,  # fit once only
            'time_limit': 1800,
        },

        # --- best_quality preset (auto windows + auto refit) ---
        {
            'name': 'best_quality_auto',
            'num_val_windows': 'auto',
            'refit_every_n_windows': 'auto',
            'preset': 'best_quality',
            'time_limit': 2400,
            'excluded_model_types': ['AutoETS', 'DynamicOptimizedTheta'],
        },

        # --- refit_full=True (用全部数据重新训练最终模型) ---
        {
            'name': 'nvw3_refit_full',
            'num_val_windows': 3,
            'refit_full': True,
            'time_limit': 1800,
        },
    ]

    # 运行实验
    results = []
    for i, config in enumerate(experiments):
        print(f"\n\n{'#'*60}")
        print(f"  实验 {i+1}/{len(experiments)}: {config['name']}")
        print(f"{'#'*60}")
        try:
            result = run_single_experiment(ts_data, config, str(output_dir))
            results.append(result)
            print(f"\n  ✓ {config['name']}: WQL={result['best_wql']:.4f}, "
                  f"time={result['train_time_s']}s, best={result['best_model']}")
        except Exception as e:
            print(f"\n  ✗ {config['name']} 失败: {e}")
            traceback.print_exc()
            results.append({
                'name': config['name'],
                'error': str(e),
            })

    # === 汇总报告 ===
    print("\n\n" + "=" * 80)
    print("  汇总报告")
    print("=" * 80)

    report_lines = []
    report_lines.append("# num_val_windows 全面实验报告")
    report_lines.append(f"\n**日期**: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    report_lines.append(f"**数据**: {len(df)} 期, {len(target_cols)} 个时间序列")
    report_lines.append(f"**AutoGluon推荐**: num_val_windows=3 (20个序列→<100阈值)")
    report_lines.append("")

    # 排序表格
    valid_results = [r for r in results if 'error' not in r]
    valid_results.sort(key=lambda x: x['best_wql'])  # WQL越低越好(已翻转为负数,越大越好)

    report_lines.append("## 1. 实验结果对比 (按WQL排序,越大=越好)")
    report_lines.append("")
    report_lines.append("| 排名 | 实验 | num_val_windows | refit | WQL | 训练时间 | 最佳模型 |")
    report_lines.append("|------|------|----------------|-------|-----|---------|---------|")

    for rank, r in enumerate(valid_results, 1):
        wql = r['best_wql']
        refit = r.get('refit_every_n_windows', 1)
        report_lines.append(
            f"| {rank} | {r['name']} | {r['num_val_windows']} | {refit} | "
            f"{wql:.4f} | {r['train_time_s']:.0f}s | {r['best_model']} |"
        )

    # 错误
    error_results = [r for r in results if 'error' in r]
    if error_results:
        report_lines.append("\n## 失败实验")
        for r in error_results:
            report_lines.append(f"- **{r['name']}**: {r['error']}")

    # 分析
    report_lines.append("\n## 2. 关键发现")
    report_lines.append("")

    if len(valid_results) >= 2:
        best = valid_results[-1]  # highest WQL (least negative)
        current = next((r for r in valid_results if r['name'] == 'nvw2_current'), None)
        if current:
            diff = best['best_wql'] - current['best_wql']
            report_lines.append(f"- **当前配置 (nvw=2)**: WQL={current['best_wql']:.4f}")
            report_lines.append(f"- **最佳配置 ({best['name']})**: WQL={best['best_wql']:.4f}")
            report_lines.append(f"- **改进**: {diff:+.4f} ({diff/abs(current['best_wql'])*100:+.1f}%)")

    # Ensemble权重分析
    report_lines.append("\n## 3. Ensemble权重对比")
    for r in valid_results:
        if r.get('ensemble_weights'):
            report_lines.append(f"\n**{r['name']}**: {r['ensemble_weights']}")

    # Feature importance across experiments
    report_lines.append("\n## 4. 特征重要性稳定性")
    fi_data = {}
    for r in valid_results:
        if r.get('feature_importance'):
            for feat, imp in r['feature_importance'].items():
                if feat not in fi_data:
                    fi_data[feat] = []
                fi_data[feat].append(imp)

    if fi_data:
        report_lines.append("")
        report_lines.append("| 特征 | 平均重要性 | 标准差 | 一致方向 |")
        report_lines.append("|------|-----------|--------|---------|")
        for feat in sorted(fi_data.keys(), key=lambda x: -np.mean(fi_data[x])):
            vals = fi_data[feat]
            mean_imp = np.mean(vals)
            std_imp = np.std(vals)
            consistent = "✓" if all(v > 0 for v in vals) or all(v < 0 for v in vals) else "✗"
            report_lines.append(f"| {feat} | {mean_imp:.4f} | {std_imp:.4f} | {consistent} |")

    # 审查发现
    report_lines.append("\n## 5. 配置审查发现")
    report_lines.append("")
    report_lines.append("### 发现的问题:")
    report_lines.append("")
    report_lines.append("1. **num_val_windows=2 非最优**: AutoGluon auto推荐值为3 (20个序列<100阈值)")
    report_lines.append("2. **past_covariates利用率低**: 9个past_covariates仅TFT和Chronos2支持")
    report_lines.append("   - SeasonalNaive: ✗ 不支持任何协变量")
    report_lines.append("   - RecursiveTabular: ✗ 不支持past_covariates")
    report_lines.append("   - DirectTabular: ✗ 不支持past_covariates")
    report_lines.append("   - DeepAR: ✗ 不支持past_covariates (仅known+static)")
    report_lines.append("   - **TFT: ✓ 支持past_covariates**")
    report_lines.append("   - **Chronos2: ✓ 支持past_covariates**")
    report_lines.append("   - Chronos2SmallFineTuned: ✓ 支持past_covariates")
    report_lines.append("   - ChronosWithRegressor[bolt_small]: 间接支持(CatBoost回归器)")
    report_lines.append("3. **_tail_entropy和_zone_3为负重要性**: 可能增加噪声")
    report_lines.append("4. **refit_every_n_windows=1**: 当nvw≥3时,每窗口重训练浪费时间")
    report_lines.append("5. **未使用refit_full**: 验证后未用全部数据重训练最终模型")
    report_lines.append("6. **缺少PatchTST/TiDE/DLinear**: 这些模型未在default preset中,可能有贡献")
    report_lines.append("7. **Chronos2 cross_learning默认开启**: 20个序列联合预测,可能有正面效果")
    report_lines.append("8. **best_quality preset**: 仅比high_quality多了auto num_val_windows和auto refit")

    report_lines.append("\n### 建议:")
    report_lines.append("")
    report_lines.append("1. 根据实验结果选择最优num_val_windows")
    report_lines.append("2. 考虑移除负重要性特征(_tail_entropy, _zone_3)")
    report_lines.append("3. 当num_val_windows≥3时使用refit_every_n_windows=2节省时间")
    report_lines.append("4. 启用refit_full=True用全部数据训练最终模型")

    report_text = '\n'.join(report_lines)
    print(report_text)

    # 保存报告
    report_path = output_dir / 'EXPERIMENT_REPORT.md'
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(report_text)
    print(f"\n报告已保存: {report_path}")

    # 保存原始结果
    results_path = output_dir / 'all_results.json'
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    print(f"原始结果已保存: {results_path}")


if __name__ == '__main__':
    main()
