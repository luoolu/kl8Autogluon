#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
双色球 (SSQ) 选号引擎 v2.0 — SSQ专属架构

红球: 从33个号码中选6个 (基线 6/33 = 18.2%)
蓝球: 从16个号码中选1个 (基线 1/16 = 6.25%)

v2.0 核心发现 (3427期历史分析):
  1. 红球排序: red_1(均4.7) < red_2(9.5) < ... < red_6(29.0) → 位置级方法
  2. 蓝球完全均匀(卡方p=0.87), 自相关≈0 → 纯随机, 极难预测
  3. 简单策略均不显著: 红球频率法18.8%(p=0.32), 蓝球频率法8.5%(p=0.12)
  4. 蓝球是最难预测的(1/16=6.25%), 但也是最关键的(中蓝球才有小奖)

引擎架构:
  A. 红球: 位置级分位分析(同DLT), 跨模型共识筛选
  B. 蓝球: 全模型×全分位加权投票 → Top-1/Top-3推荐
  C. 输出: 6+1完整号码
"""

import os
import sys
import json
import argparse
import pandas as pd
import numpy as np
from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from scipy import stats as sp_stats

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = PROJECT_ROOT / "Data" / "ssq_data.csv"
PRED_DIR = PROJECT_ROOT / "Forecasted" / "ssq"

ENGINE_NAME = "SSQ-AccuracyFirst"
ENGINE_VERSION = "v3.0"

# ============================================================
# 校准信号权重 — v3.0 (101天重校准, 2026-03-27)
# ============================================================
# v3.0重大修正: 30天信号大部分过拟合, 101天验证后重新校准
#
# 蓝球 (基线6.25%):
#   30天声称的CQ_DT_ge3=53.8%/ge4=66.7% 全部归零(过拟合!)
#   CM_q0.6_ge3: 11.5% p=0.036* (101天, 85天活跃) — 唯一存活信号
#
# 红球 (基线18.2%):
#   CQ_DirectTabular_ge3: 21.1% p=0.0062** (101天, 有效)
#   CQ_Chr2SF_ge4: 29.4% p=0.0153* (50天活跃)
#   CQ_ChrReg_ge4: 26.4% p=0.0214* (72天活跃)
#   CQ_ChrReg_ge3: 20.9% p=0.0344* (101天活跃)
#   CM_q0.4_ge5: 22.7% p=0.0399* (90天活跃)
#   CM_q0.4_ge4: 21.1% p=0.0440* (101天活跃)
# ============================================================
BLUE_CALIBRATED = {
    # v3.0: 30天CQ_DT信号全部证伪, 仅保留CM_q0.6_ge3
    'CM_q0.6_ge3': +5.0,               # 11.5% p=0.036* 85天活跃
}

RED_CALIBRATED = {
    # v3.0: 基于101天重校准
    'CQ_DirectTabular_ge3': +8.0,       # 21.1% p=0.0062** 101天
    'CQ_Chronos2SmallFineTuned_ge4': +10.0,  # 29.4% p=0.0153* 50天
    'CQ_ChronosWithRegressor_ge4': +8.0,     # 26.4% p=0.0214* 72天
    'CQ_ChronosWithRegressor_ge3': +5.0,     # 20.9% p=0.0344* 101天
    'CM_q0.4_ge5': +6.0,               # 22.7% p=0.0399* 90天
    'CM_q0.4_ge4': +4.0,               # 21.1% p=0.0440* 101天
}

# 模型质量权重 (初始值, 待回测校准)
RED_MODEL_QUALITY = {
    'WeightedEnsemble': 1.3,
    'TemporalFusionTransformer': 1.2,
    'DeepAR': 1.1,
    'Chronos2': 1.0,
    'Chronos2SmallFineTuned': 1.0,
    'ChronosWithRegressor': 0.9,
    'DirectTabular': 0.9,
    'RecursiveTabular': 0.8,
    'SeasonalNaive': 0.5,
}

BLUE_MODEL_QUALITY = {
    'WeightedEnsemble': 1.3,
    'TemporalFusionTransformer': 1.3,
    'RecursiveTabular': 1.1,
    'DeepAR': 1.0,
    'DirectTabular': 0.9,
    'Chronos2': 0.8,
    'SeasonalNaive': 0.5,
}


def get_model_weight(model_name, zone='red'):
    quality = RED_MODEL_QUALITY if zone == 'red' else BLUE_MODEL_QUALITY
    for key, weight in quality.items():
        if key in model_name:
            return weight
    return 1.0


def load_data():
    df = pd.read_csv(DATA_FILE)
    df['date'] = pd.to_datetime(df['date'])
    df = df.sort_values('date').reset_index(drop=True)
    red_cols = [f'red_{i}' for i in range(1, 7)]
    blue_cols = ['blue_1']
    return df, red_cols, blue_cols


def load_predictions_raw(date_str, zone='red'):
    pf = PRED_DIR / date_str / "predictions.csv"
    if not pf.exists():
        return None
    preds = pd.read_csv(pf)
    zone_preds = preds[preds['zone'] == zone]
    if zone_preds.empty:
        return None

    if zone == 'red':
        col_prefix, n_cols, num_range = 'red', 6, (1, 33)
    else:
        col_prefix, n_cols, num_range = 'blue', 1, (1, 16)

    result = {}
    for _, row in zone_preds.iterrows():
        model = row['model']
        q = str(row['quantile'])
        positions = []
        for i in range(1, n_cols + 1):
            col_name = f'{col_prefix}_{i}'
            if col_name in row and pd.notna(row[col_name]):
                v = int(round(max(num_range[0], min(num_range[1], row[col_name]))))
                positions.append(v)
            else:
                positions.append(None)
        nums = set(v for v in positions if v is not None)
        if model not in result:
            result[model] = {}
        result[model][q] = {'positions': positions, 'set': nums}
    return result


# ── 红球: 位置级分析 ──────────────────────────────────────

def analyze_red_positions(pred_raw):
    """红球位置级分析 (同DLT前区方法)"""
    position_analysis = {}
    for pos in range(6):
        all_values = []
        weighted_values = []
        for model, quantiles in pred_raw.items():
            w = get_model_weight(model, 'red')
            for q, data in quantiles.items():
                if pos < len(data['positions']) and data['positions'][pos] is not None:
                    v = data['positions'][pos]
                    all_values.append(v)
                    weighted_values.extend([v] * int(w * 10))
        if not all_values:
            continue

        freq = Counter(all_values)
        median_val = int(round(np.median(all_values)))
        iqr = np.percentile(all_values, 75) - np.percentile(all_values, 25)
        wfreq = Counter(weighted_values)
        weighted_mode = wfreq.most_common(1)[0][0]
        top3 = [n for n, _ in freq.most_common(3)]

        position_analysis[pos + 1] = {
            'median': median_val,
            'weighted_mode': weighted_mode,
            'iqr': round(iqr, 1),
            'top3': top3,
            'freq': dict(freq),
            'convergence': 'HIGH' if iqr <= 3 else 'MEDIUM' if iqr <= 5 else 'LOW',
        }
    return position_analysis


def select_red_numbers(position_analysis, pred_raw):
    """红球选号 v2.1: 位置级 + 跨模型共识 + 校准信号"""
    number_scores = defaultdict(float)
    number_positions = defaultdict(set)
    cal_hits = defaultdict(list)

    for model, quantiles in pred_raw.items():
        w = get_model_weight(model, 'red')
        for q, data in quantiles.items():
            for pos, v in enumerate(data['positions']):
                if v is not None and 1 <= v <= 33:
                    number_scores[v] += w
                    number_positions[v].add(pos + 1)

    # v2.1: 校准信号加分 (CQ + CM)
    for model in pred_raw:
        num_counter = Counter()
        for q, data in pred_raw[model].items():
            for n in data['set']:
                if 1 <= n <= 33:
                    num_counter[n] += 1
        for sig_key, weight in RED_CALIBRATED.items():
            if sig_key.startswith('CQ_'):
                sig_model = sig_key.split('_')[1]
                parts = sig_key.split('_ge')
                threshold = int(parts[-1])
                if sig_model in model:
                    for n, c in num_counter.items():
                        if c >= threshold:
                            number_scores[n] += weight
                            cal_hits[n].append(sig_key)
        # Generic CQ加分
        for n, c in num_counter.items():
            if c >= 5:
                number_scores[n] += c * 2.0

    # CM校准信号
    quantiles = set(q for m in pred_raw for q in pred_raw[m])
    for q in quantiles:
        num_counter = Counter()
        for m in pred_raw:
            if q in pred_raw[m]:
                for n in pred_raw[m][q]['set']:
                    num_counter[n] += 1
        for sig_key, weight in RED_CALIBRATED.items():
            if sig_key.startswith('CM_'):
                parts = sig_key.split('_ge')
                sig_q = sig_key.split('_')[1]
                threshold = int(parts[-1])
                if sig_q == f'q{q}':
                    for n, c in num_counter.items():
                        if c >= threshold:
                            number_scores[n] += weight
                            cal_hits[n].append(sig_key)

    # 每位置选号, 确保排序
    selected = []
    used = set()
    for pos in range(1, 7):
        pa = position_analysis.get(pos, {})
        candidates = pa.get('top3', [])
        scored = [(n, number_scores.get(n, 0)) for n in candidates if n not in used]
        scored.sort(key=lambda x: -x[1])

        if scored:
            chosen = scored[0][0]
            if selected and chosen <= selected[-1]:
                for n, s in scored:
                    if n > selected[-1]:
                        chosen = n
                        break
                else:
                    chosen = max(selected[-1] + 1, pa.get('median', selected[-1] + 1))
            selected.append(min(33, chosen))
            used.add(chosen)
        else:
            fallback = pa.get('median', (selected[-1] + 1) if selected else pos * 5)
            if selected and fallback <= selected[-1]:
                fallback = selected[-1] + 1
            selected.append(min(33, fallback))

    return sorted(selected[:6]), number_scores


# ── 蓝球: 全投票 ──────────────────────────────────────────

def analyze_blue(pred_raw):
    """
    蓝球分析 v2.1: 加权投票 + 校准信号
    CQ_DirectTabular_ge3=53.8%(p<0.0001) 是最强蓝球信号!
    """
    weighted_freq = defaultdict(float)
    raw_freq = Counter()
    cal_boost = defaultdict(float)
    cal_details = defaultdict(list)

    for model, quantiles in pred_raw.items():
        w = get_model_weight(model, 'blue')
        for q, data in quantiles.items():
            for v in data['set']:
                if 1 <= v <= 16:
                    weighted_freq[v] += w
                    raw_freq[v] += 1

    # v2.1: 校准信号加分
    for model in pred_raw:
        num_counter = Counter()
        for q, data in pred_raw[model].items():
            for n in data['set']:
                if 1 <= n <= 16:
                    num_counter[n] += 1
        for sig_key, weight in BLUE_CALIBRATED.items():
            if sig_key.startswith('CQ_'):
                sig_model = sig_key.split('_')[1]
                parts = sig_key.split('_ge')
                threshold = int(parts[-1])
                if sig_model in model:
                    for n, c in num_counter.items():
                        if c >= threshold:
                            cal_boost[n] += weight
                            cal_details[n].append(sig_key)

    # CM校准信号
    quantiles = set(q for m in pred_raw for q in pred_raw[m])
    for q in quantiles:
        num_counter = Counter()
        for m in pred_raw:
            if q in pred_raw[m]:
                for n in pred_raw[m][q]['set']:
                    num_counter[n] += 1
        for sig_key, weight in BLUE_CALIBRATED.items():
            if sig_key.startswith('CM_'):
                parts = sig_key.split('_ge')
                sig_q = sig_key.split('_')[1]
                threshold = int(parts[-1])
                if sig_q == f'q{q}':
                    for n, c in num_counter.items():
                        if c >= threshold:
                            cal_boost[n] += weight
                            cal_details[n].append(sig_key)

    # 综合分 = 加权投票 + 校准加分
    combined = defaultdict(float)
    for n in range(1, 17):
        combined[n] = weighted_freq.get(n, 0) + cal_boost.get(n, 0)

    sorted_combined = sorted(combined.items(), key=lambda x: -x[1])
    sorted_weighted = sorted(weighted_freq.items(), key=lambda x: -x[1])

    return {
        'weighted_freq': dict(weighted_freq),
        'raw_freq': dict(raw_freq),
        'cal_boost': dict(cal_boost),
        'cal_details': dict(cal_details),
        'top1': sorted_combined[0] if sorted_combined else (8, 0),
        'top3': sorted_combined[:3],
        'all_ranked': sorted_combined,
    }


# ── 统计画像 ──────────────────────────────────────────────

def compute_stat_profile(df, target_date):
    train = df[df['date'] < target_date]
    red_cols = [f'red_{i}' for i in range(1, 7)]
    stat = {'n_periods': len(train)}
    if len(train) < 30:
        return stat

    last = train.iloc[-1]
    stat['last_red'] = sorted(int(last[c]) for c in red_cols)
    stat['last_blue'] = int(last['blue_1'])

    # 红球和值
    red_sums = [sum(int(row[c]) for c in red_cols) for _, row in train.tail(30).iterrows()]
    stat['red_sum_last'] = sum(stat['last_red'])
    stat['red_sum_mean'] = round(np.mean(red_sums), 1)

    # 红球遗漏
    overdue = {}
    for n in range(1, 34):
        gap = 0
        for idx in range(len(train) - 1, -1, -1):
            if n in set(int(train.iloc[idx][c]) for c in red_cols):
                break
            gap += 1
        overdue[n] = gap
    stat['red_overdue'] = overdue

    # 蓝球遗漏
    blue_overdue = {}
    for n in range(1, 17):
        gap = 0
        for idx in range(len(train) - 1, -1, -1):
            if int(train.iloc[idx]['blue_1']) == n:
                break
            gap += 1
        blue_overdue[n] = gap
    stat['blue_overdue'] = blue_overdue

    return stat


# ── 报告 ──────────────────────────────────────────────────

def generate_report(target_date, save=True):
    df, red_cols, blue_cols = load_data()
    train_df = df[df['date'] < target_date]

    pred_red = load_predictions_raw(target_date, 'red')
    pred_blue = load_predictions_raw(target_date, 'blue')

    if pred_red is None and pred_blue is None:
        print(f"ERROR: No predictions for {target_date}")
        return None

    stat = compute_stat_profile(df, target_date)
    report_lines = []
    report_data = {
        'date': target_date, 'engine': ENGINE_NAME, 'version': ENGINE_VERSION,
        'generated_at': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
    }

    def p(line=''):
        report_lines.append(line)
        print(line)

    p(f"# 双色球 选号日报 {ENGINE_VERSION} — {target_date}")
    p()
    p(f"**Engine**: {ENGINE_NAME} {ENGINE_VERSION} (位置级分析 + 蓝球全投票)")
    p(f"**数据**: {len(train_df)} 期")
    p()

    # 统计画像
    p("## 1. 统计画像")
    p()
    if 'last_red' in stat:
        p(f"上期红球: {stat['last_red']} (和值 {stat['red_sum_last']}, 30期均值 {stat['red_sum_mean']})")
        p(f"上期蓝球: **{stat['last_blue']}**")

        red_od = stat.get('red_overdue', {})
        red_od_top = sorted(red_od.items(), key=lambda x: -x[1])[:5]
        p(f"红球遗漏: {', '.join(f'#{n}({g}期)' for n, g in red_od_top)}")

        blue_od = stat.get('blue_overdue', {})
        blue_od_top = sorted(blue_od.items(), key=lambda x: -x[1])[:5]
        p(f"蓝球遗漏: {', '.join(f'#{n}({g}期)' for n, g in blue_od_top)}")
    p()
    p("---")
    p()

    # ── 蓝球优先 ──
    if pred_blue:
        p("## 2. 蓝球分析 (1/16, 基线6.25%) — 优先!")
        p()
        p("> 中蓝球才有小奖。蓝球历史完全均匀(卡方p=0.87), 自相关≈0, 极难预测")
        p()

        blue_analysis = analyze_blue(pred_blue)
        top1_num, top1_score = blue_analysis['top1']
        top3 = blue_analysis['top3']

        report_data['blue'] = {
            'recommended': top1_num,
            'top3': [(n, round(s, 1)) for n, s in top3],
            'all_ranked': [(n, round(s, 1)) for n, s in blue_analysis['all_ranked']],
        }

        p(f"### 推荐蓝球: **{top1_num:02d}**")
        p(f"备选 Top-3: {[(n, round(s,1)) for n, s in top3]}")
        p()

        # 校准信号命中
        cal_boost = blue_analysis.get('cal_boost', {})
        cal_details = blue_analysis.get('cal_details', {})
        if cal_boost:
            p("**校准信号命中 (30期回测验证):**")
            for n in sorted(cal_boost.keys(), key=lambda x: -cal_boost[x]):
                sigs = sorted(set(cal_details.get(n, [])))
                p(f"  #{n:02d}: +{cal_boost[n]:.0f}分 <- {', '.join(sigs)}")
            p()

        p("### 蓝球全排名 (加权投票+校准)")
        p()
        p("| 号码 | 综合分 | 投票分 | 校准加分 |")
        p("|------|--------|--------|---------|")
        for n, s in blue_analysis['all_ranked']:
            wf = blue_analysis['weighted_freq'].get(n, 0)
            cb = cal_boost.get(n, 0)
            p(f"| **{n:02d}** | {s:.1f} | {wf:.1f} | {cb:+.0f} |")
        p()

    # ── 红球 ──
    if pred_red:
        p("## 3. 红球分析 (6/33, 基线18.2%)")
        p()
        p("> 排序: red_1(均4.7) < red_2(9.5) < red_3(14.3) < red_4(19.2) < red_5(24.1) < red_6(29.0)")
        p()

        red_analysis = analyze_red_positions(pred_red)
        red_selected, red_scores = select_red_numbers(red_analysis, pred_red)

        report_data['red'] = {'recommended': red_selected}

        p(f"### 推荐红球: {' '.join(f'{n:02d}' for n in red_selected)}")
        p()

        p("### 位置级分位分析")
        p()
        p("| 位置 | 中位数 | 加权众数 | IQR | 收敛度 | Top-3 |")
        p("|------|--------|---------|-----|--------|-------|")
        for pos in range(1, 7):
            pa = red_analysis.get(pos, {})
            p(f"| red_{pos} | {pa.get('median', '-')} | {pa.get('weighted_mode', '-')} | "
              f"{pa.get('iqr', '-')} | {pa.get('convergence', '-')} | {pa.get('top3', [])} |")
        p()

        # Top-10 评分
        sorted_scores = sorted(red_scores.items(), key=lambda x: -x[1])
        p("### 红球评分 Top-10")
        p()
        p("| 号码 | 加权分 |")
        p("|------|--------|")
        for n, s in sorted_scores[:10]:
            p(f"| **{n:02d}** | {s:.1f} |")
        p()

    # 汇总
    p("---")
    p()
    p("## 4. 最终推荐")
    p()
    red_rec = report_data.get('red', {}).get('recommended', [])
    blue_rec = report_data.get('blue', {}).get('recommended', 0)
    p(f"**红球**: {' '.join(f'{n:02d}' for n in red_rec)}")
    p(f"**蓝球**: **{blue_rec:02d}**")
    p()
    p(f"### {' '.join(f'{n:02d}' for n in red_rec)} + {blue_rec:02d}")
    p()

    # ── Section 5: WE Grid Picks v2 (回测优化) ──
    p("## 5. WE Grid Picks v2 (固定最优格子)")
    p()
    sys.path.insert(0, str(PROJECT_ROOT))
    from Tools.ssq_grid_picker import pick_red_numbers as ssq_gp_pick, pick_allhit as ssq_ah_pick
    grid_picks = ssq_gp_pick(target_date)
    if grid_picks:
        p("| 格子 | 号码 |")
        p("|------|------|")
        for gp in grid_picks:
            p(f"| {gp['cell']} | **{gp['number']:02d}** |")
        gp_nums = sorted(gp['number'] for gp in grid_picks)
        p()
        p(f"**Grid红球: {' '.join(f'{n:02d}' for n in gp_nums)}**")
        p(f"**Grid完整: {' '.join(f'{n:02d}' for n in gp_nums)} + {blue_rec:02d}**")
        p()
        # 单日全中选号
        p("### 单日全中选号 (100天穷举最优)")
        p()
        p("| 选N | 格子 | 号码 | 全中率 | 频率 |")
        p("|-----|------|------|--------|------|")
        allhit_data = {}
        for n_ah in [3, 4]:
            ah = ssq_ah_pick(target_date, n_ah)
            if ah:
                ah_nums = sorted(a['number'] for a in ah)
                ah_cells = ', '.join(a['cell'] for a in ah)
                rate = '3.0%' if n_ah == 3 else '2.0%'
                freq = '每33天' if n_ah == 3 else '每50天'
                p(f"| 选{n_ah} | {ah_cells} | **{ah_nums}** | {rate} | {freq} |")
                allhit_data[n_ah] = ah_nums
        p()
        report_data['grid_picks'] = {
            'red_numbers': gp_nums,
            'blue_number': blue_rec,
            'cells': [gp['cell'] for gp in grid_picks],
            'allhit': allhit_data,
        }
    p()

    p("## 6. 风险与方法论")
    p()
    p("- 红球基线: 18.2% (6/33) | 蓝球基线: 6.25% (1/16)")
    p("- Grid v2: 100天穷举最优格子 (选3全中3.0%, 选4全中2.0%)")
    p("- 6中6在100天内未出现 (概率极低)")
    p("- 红球频率法18.8%(p=0.32) → 不显著, 格子命中率≈基线")

    if save:
        out_dir = PRED_DIR / target_date
        os.makedirs(out_dir, exist_ok=True)
        report_path = out_dir / "PRECISION_REPORT.md"
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(report_lines))
        print(f"\n  Saved: {report_path}")
        json_path = out_dir / "daily_report.json"
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(report_data, f, indent=2, ensure_ascii=False)
        print(f"  Saved: {json_path}")

    return report_data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='双色球选号引擎')
    parser.add_argument('--date', type=str, default=None)
    args = parser.parse_args()

    if args.date:
        target = args.date
    else:
        dirs = sorted([
            d.name for d in PRED_DIR.iterdir()
            if d.is_dir() and d.name.startswith('2')
            and (d / 'predictions.csv').exists()
        ]) if PRED_DIR.exists() else []
        if not dirs:
            print("ERROR: No prediction directories found")
            sys.exit(1)
        target = dirs[-1]

    generate_report(target)
