#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
KL8 日间分位数对比分析工具 v1.0

对比连续两天的预测文件（predictions.csv + predictions_detailed.csv），
分析模型共识变化、IQR收敛/发散、方向偏移，
提取最强日间变化信号作为补充选号依据。
"""

import os
import sys
import json
import pandas as pd
import numpy as np
from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime, timedelta

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PRED_DIR = PROJECT_ROOT / "Forecasted" / "kl8"
DATA_FILE = PROJECT_ROOT / "Data" / "kl8_data.csv"


def load_detailed(date_str):
    """加载 predictions_detailed.csv (WeightedEnsemble 的分位预测值)"""
    path = PRED_DIR / date_str / "predictions_detailed.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path)
    df = df.set_index('item_id')
    return df


def load_multi_model(date_str):
    """加载 predictions.csv (多模型×多分位)"""
    path = PRED_DIR / date_str / "predictions.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path)
    return df


def analyze_detailed_shifts(today_det, yest_det):
    """分析 WeightedEnsemble 分位预测的日间变化"""
    results = {}

    for pos in range(1, 21):
        item_id = f"num_{pos}"
        if item_id not in today_det.index or item_id not in yest_det.index:
            continue

        t_row = today_det.loc[item_id]
        y_row = yest_det.loc[item_id]

        t_mean = t_row['mean']
        y_mean = y_row['mean']
        mean_shift = t_mean - y_mean

        # IQR change (0.8 - 0.2)
        t_iqr = t_row['0.8'] - t_row['0.2']
        y_iqr = y_row['0.8'] - y_row['0.2']
        iqr_change = t_iqr - y_iqr

        # Skewness: (q0.9 - q0.5) / (q0.5 - q0.1)
        t_upper = t_row['0.9'] - t_row['0.5']
        t_lower = t_row['0.5'] - t_row['0.1']
        t_skew = t_upper / max(t_lower, 0.1) if t_lower > 0.1 else 1.0

        y_upper = y_row['0.9'] - y_row['0.5']
        y_lower = y_row['0.5'] - y_row['0.1']
        y_skew = y_upper / max(y_lower, 0.1) if y_lower > 0.1 else 1.0

        results[pos] = {
            'today_mean': round(t_mean, 2),
            'yest_mean': round(y_mean, 2),
            'mean_shift': round(mean_shift, 2),
            'today_iqr': round(t_iqr, 2),
            'yest_iqr': round(y_iqr, 2),
            'iqr_change': round(iqr_change, 2),
            'today_skew': round(t_skew, 3),
            'yest_skew': round(y_skew, 3),
            'converging': iqr_change < -0.3,
            'diverging': iqr_change > 0.3,
        }

    return results


def analyze_model_consensus(today_preds, yest_preds):
    """分析跨模型共识变化"""
    def count_consensus(df, quantile_str='mean'):
        """统计每个号码被多少个模型预测到"""
        subset = df[df['quantile'].astype(str) == quantile_str]
        num_counter = Counter()
        for _, row in subset.iterrows():
            for i in range(1, 21):
                v = row[f'number_{i}']
                if pd.notna(v):
                    num = int(round(max(1, min(80, v))))
                    num_counter[num] += 1
        return num_counter

    results = {}
    for q in ['mean', '0.5', '0.8', '0.2']:
        t_counts = count_consensus(today_preds, q)
        y_counts = count_consensus(yest_preds, q)

        changes = {}
        for n in range(1, 81):
            tc = t_counts.get(n, 0)
            yc = y_counts.get(n, 0)
            if tc != yc:
                changes[n] = {'today': tc, 'yesterday': yc, 'delta': tc - yc}

        results[q] = changes

    return results


def compute_composite_signal(detailed_shifts, consensus_changes):
    """计算综合日间信号分数"""
    scores = defaultdict(float)
    details = defaultdict(list)

    # 1. IQR convergence/divergence (from detailed shifts)
    for pos, data in detailed_shifts.items():
        # Map position to approximate number range
        approx_num = int(round(data['today_mean']))
        if 1 <= approx_num <= 80:
            if data['converging']:
                scores[approx_num] += abs(data['iqr_change']) * 3.0
                details[approx_num].append(f'IQR收敛{data["iqr_change"]:.1f}')
            elif data['diverging']:
                scores[approx_num] -= abs(data['iqr_change']) * 2.0
                details[approx_num].append(f'IQR发散+{data["iqr_change"]:.1f}')

    # 2. Consensus changes (weighted by quantile importance)
    q_weights = {'mean': 2.0, '0.5': 1.5, '0.8': 2.5, '0.2': 1.0}
    for q, changes in consensus_changes.items():
        w = q_weights.get(q, 1.0)
        for n, data in changes.items():
            delta = data['delta']
            scores[n] += delta * w
            if abs(delta) >= 2:
                details[n].append(f'q{q}共识{delta:+d}')

    return dict(scores), dict(details)


def generate_comparison_report(today_str, yest_str):
    """生成完整日间对比报告"""
    today_det = load_detailed(today_str)
    yest_det = load_detailed(yest_str)
    today_preds = load_multi_model(today_str)
    yest_preds = load_multi_model(yest_str)

    if any(x is None for x in [today_det, yest_det, today_preds, yest_preds]):
        print("ERROR: Missing prediction files for comparison")
        return None

    # Analysis
    detailed_shifts = analyze_detailed_shifts(today_det, yest_det)
    consensus_changes = analyze_model_consensus(today_preds, yest_preds)
    composite_scores, composite_details = compute_composite_signal(
        detailed_shifts, consensus_changes
    )

    # Sort by composite score
    sorted_scores = sorted(composite_scores.items(), key=lambda x: -x[1])

    # Report
    lines = []
    def p(line=''):
        lines.append(line)
        print(line)

    p(f"# KL8 日间分位对比分析 — {yest_str} → {today_str}")
    p()

    # Top positive signals
    p("## 正向信号 Top-10 (日间共识增强+收敛)")
    p()
    p("| 号码 | 综合分 | 信号详情 |")
    p("|------|--------|---------|")
    for n, score in sorted_scores[:10]:
        if score <= 0:
            break
        detail_str = ', '.join(composite_details.get(n, []))
        p(f"| **{n}** | {score:+.1f} | {detail_str} |")
    p()

    # Top negative signals
    p("## 负向信号 Top-10 (日间共识减弱+发散)")
    p()
    p("| 号码 | 综合分 | 信号详情 |")
    p("|------|--------|---------|")
    for n, score in sorted_scores[-10:]:
        if score >= 0:
            continue
        detail_str = ', '.join(composite_details.get(n, []))
        p(f"| **{n}** | {score:+.1f} | {detail_str} |")
    p()

    # Position-level convergence
    p("## 位置级分位变化")
    p()
    p("| 位置 | 今均值 | 昨均值 | 偏移 | 今IQR | 昨IQR | 收敛/发散 |")
    p("|------|--------|--------|------|-------|-------|----------|")
    for pos in range(1, 21):
        if pos in detailed_shifts:
            d = detailed_shifts[pos]
            tag = "收敛" if d['converging'] else "发散" if d['diverging'] else "稳定"
            p(f"| num_{pos} | {d['today_mean']:.1f} | {d['yest_mean']:.1f} | "
              f"{d['mean_shift']:+.1f} | {d['today_iqr']:.1f} | {d['yest_iqr']:.1f} | {tag} |")
    p()

    # Save
    out_dir = PRED_DIR / today_str
    os.makedirs(out_dir, exist_ok=True)
    report_path = out_dir / "DAY_COMPARISON.md"
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))

    json_path = out_dir / "day_comparison.json"
    with open(json_path, 'w') as f:
        json.dump({
            'today': today_str,
            'yesterday': yest_str,
            'top_positive': [(n, round(s, 2)) for n, s in sorted_scores[:15] if s > 0],
            'top_negative': [(n, round(s, 2)) for n, s in sorted_scores[-15:] if s < 0],
            'position_shifts': {
            k: {sk: sv for sk, sv in v.items() if sk not in ('converging', 'diverging')}
            for k, v in detailed_shifts.items()
        },
        }, f, indent=2, ensure_ascii=False)

    print(f"\n  Saved: {report_path}")
    print(f"  Saved: {json_path}")

    return composite_scores, composite_details


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description='KL8 日间分位数对比分析')
    parser.add_argument('--today', type=str, default=None)
    parser.add_argument('--yesterday', type=str, default=None)
    args = parser.parse_args()

    if args.today is None:
        # Auto-detect latest two dates
        dirs = sorted([
            d.name for d in PRED_DIR.iterdir()
            if d.is_dir() and d.name.startswith('2')
            and (d / 'predictions.csv').exists()
        ])
        if len(dirs) < 2:
            print("ERROR: Need at least 2 prediction dates")
            sys.exit(1)
        args.today = dirs[-1]
        args.yesterday = dirs[-2]
    elif args.yesterday is None:
        dt = datetime.strptime(args.today, '%Y-%m-%d')
        args.yesterday = (dt - timedelta(days=1)).strftime('%Y-%m-%d')

    print(f"Comparing: {args.yesterday} → {args.today}")
    generate_comparison_report(args.today, args.yesterday)
