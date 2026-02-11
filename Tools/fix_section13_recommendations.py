#!/usr/bin/env python3
"""
修复V3报告中Section 13的推荐日期：
将2026-02-09的推荐更新为2026-02-10（使用2026-02-10的预测数据）
"""

import sys
import re
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime, timedelta
from collections import Counter

PROJECT_ROOT = Path("/home/luolu/PycharmProjects/kl8Autogluon")
FORECASTED_DIR = PROJECT_ROOT / "Forecasted" / "kl8"
DATA_FILE = PROJECT_ROOT / "Data" / "kl8_data.csv"
REPORT_FILE = FORECASTED_DIR / "PREDICTION_ANALYSIS_REPORT_V3_ENHANCED.md"
TOTAL_NUMBERS = 80
WINNING_COUNT = 20
QUANTILES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

TARGET_DATE = "2026-02-10"  # 今天的日期，推荐应该是这一天


def load_lottery_data():
    df = pd.read_csv(DATA_FILE)
    df['date'] = pd.to_datetime(df['date'])
    num_cols = [f'num_{i}' for i in range(1, 21)]
    df['winning_numbers'] = df[num_cols].apply(
        lambda row: set(int(x) for x in row), axis=1
    )
    return df[['date', 'winning_numbers']]


def load_we_predictions(start_date, end_date):
    """加载WeightedEnsemble的所有分位预测"""
    results = {}
    current = datetime.strptime(start_date, '%Y-%m-%d')
    end = datetime.strptime(end_date, '%Y-%m-%d')
    while current <= end:
        date_str = current.strftime('%Y-%m-%d')
        pred_file = FORECASTED_DIR / date_str / 'predictions.csv'
        if pred_file.exists():
            df = pd.read_csv(pred_file)
            we_df = df[(df['model'] == 'WeightedEnsemble') & (df['quantile'] != 'mean')]
            if not we_df.empty:
                date_preds = {}
                num_cols = [f'number_{i}' for i in range(1, 21)]
                for _, row in we_df.iterrows():
                    q = float(row['quantile'])
                    numbers = set(int(x) for x in row[num_cols] if pd.notna(x) and 1 <= x <= 80)
                    date_preds[q] = sorted(numbers)
                if len(date_preds) == 9:
                    results[date_str] = date_preds
        current += timedelta(days=1)
    return results


def load_all_models_predictions(start_date, end_date):
    """加载全部模型的q=0.5预测"""
    results = {}
    current = datetime.strptime(start_date, '%Y-%m-%d')
    end = datetime.strptime(end_date, '%Y-%m-%d')
    while current <= end:
        date_str = current.strftime('%Y-%m-%d')
        pred_file = FORECASTED_DIR / date_str / 'predictions.csv'
        if pred_file.exists():
            df = pd.read_csv(pred_file)
            q5_df = df[df['quantile'].astype(str) == '0.5']
            if not q5_df.empty:
                date_models = {}
                num_cols = [f'number_{i}' for i in range(1, 21)]
                for _, row in q5_df.iterrows():
                    model = row['model']
                    numbers = set(int(x) for x in row[num_cols] if pd.notna(x) and 1 <= x <= 80)
                    if numbers:
                        date_models[model] = numbers
                if date_models:
                    results[date_str] = date_models
        current += timedelta(days=1)
    return results


def numbers_to_binary(numbers):
    vec = np.zeros(TOTAL_NUMBERS, dtype=int)
    for n in numbers:
        if 1 <= n <= TOTAL_NUMBERS:
            vec[n - 1] = 1
    return vec


def compute_joint_analysis(we_predictions, lottery_df, pred_dates):
    """计算联合空间分析的关键指标（draw_freq, pred_freq等）"""
    # 构建历史开奖和预测的二进制矩阵
    draw_vecs = []
    pred_vecs_q5 = []
    draw_dates = []

    for d in pred_dates:
        date_dt = pd.to_datetime(d)
        lottery_row = lottery_df[lottery_df['date'] == date_dt]
        if not lottery_row.empty and d in we_predictions:
            draw_vecs.append(numbers_to_binary(lottery_row.iloc[0]['winning_numbers']))
            pred_vecs_q5.append(numbers_to_binary(we_predictions[d][0.5]))
            draw_dates.append(d)

    if not draw_vecs:
        return {}

    draw_vecs = np.array(draw_vecs)
    pred_vecs_q5 = np.array(pred_vecs_q5)

    draw_freq = draw_vecs.mean(axis=0)
    pred_freq = pred_vecs_q5.mean(axis=0)
    freq_bias = pred_freq - draw_freq

    over_predicted = (np.where(freq_bias > 0.15)[0] + 1).tolist()
    under_predicted = (np.where(freq_bias < -0.15)[0] + 1).tolist()

    # 高置信度池
    high_confidence = set()
    for num in range(TOTAL_NUMBERS):
        if draw_freq[num] > 0.20 and pred_freq[num] > 0.3:
            high_confidence.add(num + 1)

    # 异常号码
    anomaly_numbers = set()
    for num in range(TOTAL_NUMBERS):
        if pred_freq[num] > 0.5 and draw_freq[num] < 0.15:
            anomaly_numbers.add(num + 1)

    # 共现推荐
    latest_date = pred_dates[-1]
    recommended_additions = set()
    if latest_date in we_predictions:
        latest_preds = we_predictions[latest_date]
        latest_q5 = set(latest_preds[0.5])
        latest_all = set()
        for q in QUANTILES:
            latest_all.update(latest_preds[q])

        cooc = draw_vecs.T @ draw_vecs / len(draw_vecs)
        for num in latest_q5:
            if 1 <= num <= TOTAL_NUMBERS:
                row = cooc[num - 1].copy()
                row[num - 1] = 0
                top_cooc = np.argsort(row)[-5:][::-1] + 1
                for partner in top_cooc:
                    if partner not in latest_all and draw_freq[partner - 1] > 0.22:
                        recommended_additions.add(int(partner))

    return {
        'draw_freq': {int(i + 1): float(draw_freq[i]) for i in range(TOTAL_NUMBERS)},
        'pred_freq': {int(i + 1): float(pred_freq[i]) for i in range(TOTAL_NUMBERS)},
        'high_confidence_pool': sorted(high_confidence),
        'anomaly_numbers': sorted(anomaly_numbers),
        'recommended_additions': sorted(recommended_additions),
        'over_predicted': over_predicted,
        'under_predicted': under_predicted,
    }


def compute_pool_scoring(we_predictions, lottery_df, pred_dates, joint_results,
                          multi_model_preds):
    """计算号码评分和推荐池"""
    latest_date = pred_dates[-1]
    if latest_date not in we_predictions:
        return {'error': 'no latest prediction'}

    latest_preds = we_predictions[latest_date]
    draw_freq = joint_results.get('draw_freq', {})
    pred_freq = joint_results.get('pred_freq', {})

    # 多模型共识
    latest_model_preds = multi_model_preds.get(latest_date, {})
    total_models = len(latest_model_preds)
    model_consensus = {}
    for num in range(1, TOTAL_NUMBERS + 1):
        count = sum(1 for m_nums in latest_model_preds.values() if num in m_nums)
        model_consensus[num] = count

    # 评分
    scores = {}
    for num in range(1, TOTAL_NUMBERS + 1):
        score = 0.0
        reasons = []

        # S1: 分位覆盖度
        quantile_count = sum(1 for q in QUANTILES if num in latest_preds[q])
        if quantile_count >= 7:
            score += 3.0
            reasons.append(f"高共识({quantile_count}/9分位)")
        elif quantile_count >= 4:
            score += 1.5
            reasons.append(f"中共识({quantile_count}/9分位)")
        elif quantile_count >= 1:
            score += 0.5
            reasons.append(f"低共识({quantile_count}/9分位)")

        # S2: 历史频率
        hist_f = draw_freq.get(num, 0.25)
        if hist_f > 0.30:
            score += 1.5
            reasons.append(f"历史高频({hist_f:.2f})")
        elif hist_f > 0.25:
            score += 0.5
            reasons.append(f"历史略高({hist_f:.2f})")
        elif hist_f < 0.18:
            score -= 1.0
            reasons.append(f"历史低频({hist_f:.2f})")

        # S3: 预测-历史一致性
        pred_f = pred_freq.get(num, 0)
        if pred_f > 0.3 and hist_f > 0.25:
            score += 1.0
            reasons.append("预测+历史双高")
        elif pred_f > 0.5 and hist_f < 0.18:
            score -= 1.5
            reasons.append("预测高但历史低(异常)")

        # S4: 高置信度池
        if num in joint_results.get('high_confidence_pool', []):
            score += 1.0
            reasons.append("高置信度池")

        # S5: 共现推荐
        if num in joint_results.get('recommended_additions', []):
            score += 0.5
            reasons.append("共现推荐")

        # S6: 异常扣分
        if num in joint_results.get('anomaly_numbers', []):
            score -= 2.0
            reasons.append("异常号码")

        # S7: 多模型共识
        mc = model_consensus.get(num, 0)
        if total_models > 0:
            if mc >= 8:
                score += 3.0
                reasons.append(f"模型强共识({mc}/{total_models})")
            elif mc >= 5:
                score += 2.0
                reasons.append(f"模型中共识({mc}/{total_models})")
            elif mc >= 3:
                score += 1.0
                reasons.append(f"模型弱共识({mc}/{total_models})")
            elif mc == 0:
                score -= 1.5
                reasons.append(f"无模型支持(0/{total_models})")

        # S8: 模型-历史一致性
        if total_models > 0:
            if mc >= 5 and hist_f > 0.25:
                score += 1.0
                reasons.append("模型+历史双验证")
            elif mc <= 1 and hist_f > 0.30:
                score -= 1.0
                reasons.append("历史高频但模型不认可")

        scores[num] = {
            'score': float(score),
            'quantile_count': quantile_count,
            'model_consensus': mc,
            'reasons': reasons,
        }

    ranked = sorted(scores.items(), key=lambda x: x[1]['score'], reverse=True)

    pool_15 = sorted([r[0] for r in ranked[:15]])
    pool_20 = sorted([r[0] for r in ranked[:20]])
    pool_25 = sorted([r[0] for r in ranked[:25]])
    pool_30 = sorted([r[0] for r in ranked[:30]])

    # 回测（不含最后一天）
    pools = {'15码池': pool_15, '20码池': pool_20, '25码池': pool_25, '30码池': pool_30}
    backtest = {}
    for pool_name, pool in pools.items():
        pool_set = set(pool)
        hits_list = []
        for d in pred_dates[:-1]:
            date_dt = pd.to_datetime(d)
            lottery_row = lottery_df[lottery_df['date'] == date_dt]
            if not lottery_row.empty:
                actual = lottery_row.iloc[0]['winning_numbers']
                hits = len(pool_set & actual)
                hits_list.append(hits)
        if hits_list:
            backtest[pool_name] = {
                'pool_size': len(pool),
                'avg_hits': float(np.mean(hits_list)),
                'hit_rate': float(np.mean(hits_list) / len(pool)),
                'max_hits': int(np.max(hits_list)),
                'min_hits': int(np.min(hits_list)),
            }

    return {
        'scores': {k: v for k, v in ranked[:40]},
        'pool_15': pool_15,
        'pool_20': pool_20,
        'pool_25': pool_25,
        'pool_30': pool_30,
        'backtest': backtest,
        'latest_date': latest_date,
        'model_consensus': model_consensus,
        'total_models': total_models,
    }


def greedy_pool_expansion(core_pool, lottery_df, pred_dates, scores, max_size=35):
    """贪心扩展"""
    core_set = set(core_pool)
    current_pool = set(core_pool)
    candidates = sorted(
        [(num, info['score']) for num, info in scores.items() if num not in core_set],
        key=lambda x: x[1], reverse=True
    )
    candidate_nums = [c[0] for c in candidates]

    daily_actuals = []
    for d in pred_dates[:-1]:
        date_dt = pd.to_datetime(d)
        lottery_row = lottery_df[lottery_df['date'] == date_dt]
        if not lottery_row.empty:
            daily_actuals.append(lottery_row.iloc[0]['winning_numbers'])

    if not daily_actuals:
        return {'error': 'no data'}

    def calc_hit_rate(pool_set):
        hits = [len(pool_set & actual) for actual in daily_actuals]
        return np.mean(hits) / len(pool_set)

    expansion_log = []
    base_hr = calc_hit_rate(current_pool)
    expansion_log.append({
        'step': 0, 'pool_size': len(current_pool),
        'added_number': None, 'hit_rate': float(base_hr), 'delta': 0.0
    })

    for step in range(max_size - len(core_pool)):
        best_num = None
        best_hr = -1
        for num in candidate_nums:
            if num in current_pool:
                continue
            trial = current_pool | {num}
            hr = calc_hit_rate(trial)
            if hr > best_hr:
                best_hr = hr
                best_num = num
        if best_num is None:
            break
        prev_hr = calc_hit_rate(current_pool)
        current_pool.add(best_num)
        delta = best_hr - prev_hr
        expansion_log.append({
            'step': step + 1, 'pool_size': len(current_pool),
            'added_number': best_num, 'hit_rate': float(best_hr),
            'delta': float(delta)
        })

    pool_30 = None
    pool_35 = None
    for entry in expansion_log:
        if entry['pool_size'] == 30:
            pool_30 = set(core_pool)
            for e in expansion_log[1:]:
                if e['added_number']:
                    pool_30.add(e['added_number'])
                if len(pool_30) >= 30:
                    break
        if entry['pool_size'] == 35:
            pool_35 = set(core_pool)
            for e in expansion_log[1:]:
                if e['added_number']:
                    pool_35.add(e['added_number'])
                if len(pool_35) >= 35:
                    break

    # 回测优化池
    optimized_backtest = {}
    for name, pool in [('30码优化池', pool_30), ('35码优化池', pool_35)]:
        if pool:
            pool_set = set(pool)
            hits_list = [len(pool_set & actual) for actual in daily_actuals]
            optimized_backtest[name] = {
                'pool_size': len(pool),
                'avg_hits': float(np.mean(hits_list)),
                'hit_rate': float(np.mean(hits_list) / len(pool)),
                'max_hits': int(np.max(hits_list)),
                'min_hits': int(np.min(hits_list)),
                'std_hits': float(np.std(hits_list)),
            }

    return {
        'expansion_log': expansion_log,
        'pool_30_optimized': sorted(pool_30) if pool_30 else [],
        'pool_35_optimized': sorted(pool_35) if pool_35 else [],
        'optimized_backtest': optimized_backtest,
    }


def generate_section_13_10(pool_results, greedy_results, next_date_str, joint_results,
                            lottery_df, pred_dates):
    """生成Section 13.10 和 13.10.1 的markdown内容"""
    lines = []

    # 13.10 评分表
    lines.append(f"### 13.10 高维约束选号池（{next_date_str}）")
    lines.append("")
    lines.append("> 基于高维空间分析的选号池优化策略：综合分位共识度、历史频率校准、共现约束、异常检测等多个维度，")
    lines.append("> 对每个候选号码进行综合评分，生成经过数据驱动筛选的精简池。")
    lines.append("")
    lines.append("**评分规则**：")
    lines.append("")
    lines.append("| 因子 | 加分条件 | 扣分条件 |")
    lines.append("|------|---------|---------|")
    lines.append("| S1 分位共识度 | 7+/9分位选中=+3, 4-6=+1.5, 1-3=+0.5 | 0/9=不加分 |")
    lines.append("| S2 历史频率 | >0.30=+1.5, >0.25=+0.5 | <0.18=-1.0 |")
    lines.append("| S3 预测-历史一致性 | 双高=+1.0 | 预测高+历史低=-1.5 |")
    lines.append("| S4 高置信度池 | 命中=+1.0 | - |")
    lines.append("| S5 共现推荐 | 命中=+0.5 | - |")
    lines.append("| S6 异常检测 | - | 异常号码=-2.0 |")
    lines.append("| **S7 多模型共识** | **8+/11=+3, 5-7=+2, 3-4=+1** | **0/11=-1.5** |")
    lines.append("| **S8 模型-历史一致性** | **模型5+且历史>0.25=+1** | **模型≤1且历史>0.30=-1** |")
    lines.append("")

    scores = pool_results.get('scores', {})
    total_models = pool_results.get('total_models', 0)
    if scores:
        lines.append(f"**号码综合评分（TOP-30）**：")
        lines.append("")
        lines.append("| 排名 | 号码 | 综合分 | 分位共识 | 模型共识(/{}) | 关键因素 |".format(total_models))
        lines.append("|------|------|--------|---------|---------|---------|")
        for i, (num, info) in enumerate(list(scores.items())[:30]):
            reasons_str = ", ".join(info['reasons'][:3]) if info['reasons'] else ""
            lines.append(f"| {i+1} | {num} | {info['score']:.1f} | {info['quantile_count']}/9 | {info['model_consensus']} | {reasons_str} |")
        lines.append("")

    # 推荐池
    lines.append(f"**推荐选号池（{next_date_str}）**：")
    lines.append("")
    lines.append(f"- **精选15码**: `{pool_results['pool_15']}`")
    lines.append(f"- **标准20码**: `{pool_results['pool_20']}`")
    lines.append(f"- **扩展25码**: `{pool_results['pool_25']}`")
    lines.append(f"- **保守30码**: `{pool_results['pool_30']}`")
    lines.append("")

    # 回测
    backtest = pool_results.get('backtest', {})
    if backtest:
        lines.append("**回测验证**（使用评分系统的静态池 vs 历史开奖）：")
        lines.append("")
        lines.append("| 池 | 大小 | 平均命中 | 命中率 | 最高 | 最低 |")
        lines.append("|-----|------|---------|--------|------|------|")
        for name in ['15码池', '20码池', '25码池', '30码池']:
            if name in backtest:
                bt = backtest[name]
                lines.append(f"| {name} | {bt['pool_size']} | {bt['avg_hits']:.2f} | {bt['hit_rate']*100:.1f}% | {bt['max_hits']} | {bt['min_hits']} |")
        lines.append("")

    # 共现推荐
    recommended = joint_results.get('recommended_additions', [])
    if recommended:
        lines.append(f"- **共现推荐补充号码**: {recommended}")
        lines.append("  (基于当前预测号码的历史共现伙伴，不在预测联合集中但历史频率>0.22)")
    lines.append("")
    lines.append("")

    # 13.10.1 贪心扩展
    if greedy_results and 'error' not in greedy_results:
        lines.append(f"### 13.10.1 贪心扩展优化（从15码核心池扩展到35码）")
        lines.append("")
        lines.append("> **方法**: 从回测最优的15码核心池出发，每步贪心添加使命中率下降最小的号码，")
        lines.append("> 逐步扩展到35码。这确保每个新增号码的边际贡献最大化。")
        lines.append("")
        lines.append("**扩展过程（每步边际贡献）**：")
        lines.append("")
        lines.append("| 步骤 | 池大小 | 新增号码 | 命中率 | 边际变化 |")
        lines.append("|------|--------|---------|--------|---------|")
        for entry in greedy_results['expansion_log']:
            added = entry.get('added_number', '-')
            if added is None:
                added = '-'
            delta_str = "-" if entry['step'] == 0 else f"{entry['delta']*100:+.2f}pp"
            lines.append(f"| {entry['step']} | {entry['pool_size']} | {added} | {entry['hit_rate']*100:.1f}% | {delta_str} |")
        lines.append("")

        # 今日开奖验证行
        # 获取最新一天的开奖数据（如果有）
        latest_lottery_date = pred_dates[-1]
        latest_dt = pd.to_datetime(latest_lottery_date)
        lottery_row = lottery_df[lottery_df['date'] == latest_dt]
        if not lottery_row.empty:
            actual_numbers = lottery_row.iloc[0]['winning_numbers']
            actual_str = ",".join(str(n) for n in sorted(actual_numbers))
            lines.append(f"**贪心优化选号池（{next_date_str}）**： {latest_lottery_date},{actual_str}")
        else:
            lines.append(f"**贪心优化选号池（{next_date_str}）**：")
        lines.append("")

        pool_30 = greedy_results.get('pool_30_optimized', [])
        pool_35 = greedy_results.get('pool_35_optimized', [])

        if pool_30:
            lines.append(f"- **30码优化池**: ")
            lines.append(f"- {pool_30}")
        if pool_35:
            # 标记命中号码
            if not lottery_row.empty:
                actual_set = lottery_row.iloc[0]['winning_numbers']
                marked = []
                for n in pool_35:
                    if n in actual_set:
                        marked.append(f"`{n}`")
                    else:
                        marked.append(str(n))
                lines.append(f"- **35码优化池**: ")
                lines.append(f"- [{', '.join(marked)}]")
            else:
                lines.append(f"- **35码优化池**: ")
                lines.append(f"- {pool_35}")
        lines.append("")

        # 优化池回测
        opt_bt = greedy_results.get('optimized_backtest', {})
        if opt_bt:
            lines.append("**优化池回测**：")
            lines.append("")
            lines.append("| 池 | 大小 | 平均命中 | 命中率 | 最高 | 最低 | 标准差 |")
            lines.append("|-----|------|---------|--------|------|------|--------|")
            for name, bt in opt_bt.items():
                lines.append(f"| {name} | {bt['pool_size']} | {bt['avg_hits']:.2f} | {bt['hit_rate']*100:.1f}% | {bt['max_hits']} | {bt['min_hits']} | {bt['std_hits']:.2f} |")
            lines.append("")
            lines.append("> **对比**: 贪心优化通过精选边际贡献最大的号码，在扩大池时最大程度保持命中密度。")
        lines.append("")

    return "\n".join(lines)


def update_report(new_section_content):
    """替换V3报告中的13.10和13.10.1部分"""
    with open(REPORT_FILE, 'r', encoding='utf-8') as f:
        content = f.read()

    # 找到 "### 13.10 高维约束选号池" 开始（可能带日期后缀）
    import re
    match = re.search(r'### 13\.10 高维约束选号池[^\n]*\n', content)
    start_idx = match.start() if match else -1
    # 到 "### 13.11" 之前结束
    end_pattern = "### 13.11"
    end_idx = content.find(end_pattern)

    if start_idx == -1:
        print(f"ERROR: 找不到 '{start_pattern}'")
        return False
    if end_idx == -1:
        print(f"ERROR: 找不到 '{end_pattern}'")
        return False

    new_content = content[:start_idx] + new_section_content + "\n\n" + content[end_idx:]

    with open(REPORT_FILE, 'w', encoding='utf-8') as f:
        f.write(new_content)

    return True


def main():
    print("=" * 60)
    print("修复V3报告Section 13推荐 → 2026-02-10")
    print("=" * 60)

    # 1. 加载数据
    print("\n[1/6] 加载开奖数据...")
    lottery_df = load_lottery_data()
    latest_lottery = lottery_df['date'].max().strftime('%Y-%m-%d')
    print(f"  开奖数据截至: {latest_lottery}")

    # 2. 加载WE预测（包含2026-02-10）
    print("[2/6] 加载WeightedEnsemble预测...")
    we_predictions = load_we_predictions('2026-01-02', TARGET_DATE)
    pred_dates = sorted(we_predictions.keys())
    print(f"  加载 {len(pred_dates)} 天预测，最后: {pred_dates[-1] if pred_dates else 'N/A'}")

    # 确保2026-02-10在里面
    if TARGET_DATE not in we_predictions:
        print(f"  ERROR: {TARGET_DATE} 预测不存在!")
        sys.exit(1)
    print(f"  ✓ {TARGET_DATE} 预测已加载")

    # 3. 加载多模型预测
    print("[3/6] 加载全模型q=0.5预测...")
    multi_model_preds = load_all_models_predictions('2026-01-02', TARGET_DATE)
    print(f"  加载 {len(multi_model_preds)} 天多模型预测")
    if TARGET_DATE in multi_model_preds:
        print(f"  {TARGET_DATE} 模型数: {len(multi_model_preds[TARGET_DATE])}")

    # 4. 计算联合分析
    print("[4/6] 计算联合空间分析...")
    # 只用有开奖数据的日期做分析（不含最后一天）
    analysis_dates = [d for d in pred_dates if d <= latest_lottery]
    joint_results = compute_joint_analysis(we_predictions, lottery_df, analysis_dates)
    print(f"  高置信度池: {joint_results.get('high_confidence_pool', [])}")
    print(f"  异常号码: {joint_results.get('anomaly_numbers', [])}")
    print(f"  共现推荐: {joint_results.get('recommended_additions', [])}")

    # 5. 计算评分和推荐池（使用2026-02-10的预测）
    print("[5/6] 计算号码评分和推荐池...")
    pool_results = compute_pool_scoring(
        we_predictions, lottery_df, pred_dates, joint_results, multi_model_preds
    )
    if 'error' in pool_results:
        print(f"  ERROR: {pool_results['error']}")
        sys.exit(1)
    print(f"  精选15码: {pool_results['pool_15']}")
    print(f"  标准20码: {pool_results['pool_20']}")
    for name, bt in pool_results['backtest'].items():
        print(f"  {name}: 命中率={bt['hit_rate']*100:.1f}%, 均命中={bt['avg_hits']:.2f}")

    # 6. 贪心扩展
    print("[6/6] 贪心扩展优化...")
    greedy_results = greedy_pool_expansion(
        pool_results['pool_15'], lottery_df, pred_dates,
        pool_results['scores'], max_size=35
    )
    if 'error' not in greedy_results:
        print(f"  30码优化池: {greedy_results['pool_30_optimized']}")
        print(f"  35码优化池: {greedy_results['pool_35_optimized']}")
        for name, bt in greedy_results['optimized_backtest'].items():
            print(f"  {name}: 命中率={bt['hit_rate']*100:.1f}%")

    # 生成新的Section 13.10 内容
    print("\n生成Section 13.10/13.10.1...")
    next_date_str = TARGET_DATE
    new_content = generate_section_13_10(
        pool_results, greedy_results, next_date_str, joint_results,
        lottery_df, pred_dates
    )

    # 更新报告
    print("更新V3报告...")
    success = update_report(new_content)
    if success:
        print(f"\n✓ V3报告已更新，Section 13推荐现在指向 {TARGET_DATE}")
    else:
        print("\n✗ 更新失败")
        sys.exit(1)


if __name__ == '__main__':
    main()
