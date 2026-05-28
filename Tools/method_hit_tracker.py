#!/usr/bin/env python3
"""每日方法命中率统计追踪器

对所有预测方法计算历史命中数/命中率/趋势，生成每日提醒报告。

用法:
    python Tools/method_hit_tracker.py [--date 2026-05-27]

输出:
    Forecasted/kl8/{date}/METHOD_STATS.md      — 人类可读报告
    Forecasted/kl8/{date}/method_stats.json    — 结构化数据
"""
import pandas as pd, json, os, argparse
from collections import defaultdict
from datetime import date
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_CSV = PROJECT_ROOT / "Data" / "kl8_data.csv"
FORECAST_DIR = PROJECT_ROOT / "Forecasted" / "kl8"


def load_draws():
    """加载所有开奖数据"""
    kl8 = pd.read_csv(DATA_CSV)
    num_cols = [f'num_{i}' for i in range(1, 21)]
    draws = {}
    for _, row in kl8.iterrows():
        d = row['date']
        draws[d] = set(int(row[c]) for c in num_cols)
    return draws


def get_available_days():
    """获取有ALL_METHODS_PREDICTIONS.json的天"""
    days = []
    for d in sorted(os.listdir(FORECAST_DIR)):
        if d.startswith('2026-') and (FORECAST_DIR / d / "ALL_METHODS_PREDICTIONS.json").exists():
            days.append(d)
    return days


def compute_stats(target_date: str):
    draws = load_draws()
    days = [d for d in get_available_days() if d < target_date]

    if not days:
        print(f"No historical days with predictions before {target_date}")
        return

    # 收集每个方法每天的命中数
    method_history = defaultdict(list)  # method -> [(date, hits, pool_size)]

    for day in days:
        if day not in draws:
            continue
        actual = draws[day]
        json_path = FORECAST_DIR / day / "ALL_METHODS_PREDICTIONS.json"
        with open(json_path) as f:
            data = json.load(f)

        for pred in data['predictions']:
            method = pred['method']
            nums = set(pred['numbers'])
            hits = len(nums & actual)
            method_history[method].append((day, hits, pred['size']))

    # 计算统计指标
    stats = {}
    for method, history in method_history.items():
        n_days = len(history)
        if n_days == 0:
            continue
        hits_list = [h for _, h, _ in history]
        sizes = [s for _, _, s in history]
        avg_size = sum(sizes) / n_days
        avg_hits = sum(hits_list) / n_days
        hit_rate = avg_hits / avg_size if avg_size > 0 else 0
        max_hits = max(hits_list)
        min_hits = min(hits_list)

        # 趋势: 最近3天 vs 全部
        recent = hits_list[-3:] if n_days >= 3 else hits_list
        recent_rate = (sum(recent) / len(recent)) / avg_size if avg_size > 0 else 0
        trend = recent_rate - hit_rate  # 正=上升, 负=下降

        # 高命中天数 (≥35%)
        high_days = sum(1 for _, h, s in history if s > 0 and h / s >= 0.35)

        # 类别
        cat = method.split('_')[0]
        if method.startswith('DensityOpt_'):
            cat = 'DensityOpt'

        stats[method] = {
            'category': cat,
            'n_days': n_days,
            'avg_size': round(avg_size, 1),
            'avg_hits': round(avg_hits, 2),
            'hit_rate': round(hit_rate, 4),
            'max_hits': max_hits,
            'min_hits': min_hits,
            'high_days': high_days,
            'high_rate': round(high_days / n_days, 3),
            'trend': round(trend, 4),
            'recent_hits': recent,
            'last_hits': hits_list[-1] if hits_list else 0,
        }

    # 排序
    ranked = sorted(stats.items(), key=lambda x: -x[1]['hit_rate'])

    # 分类统计
    cat_stats = defaultdict(list)
    for method, s in ranked:
        cat_stats[s['category']].append((method, s))

    # 生成报告
    out_dir = FORECAST_DIR / target_date
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- JSON ---
    json_out = {
        'date': target_date,
        'eval_days': len(days),
        'total_methods': len(stats),
        'top_methods': [{
            'method': m, **s
        } for m, s in ranked[:50]],
        'alerts': [],
    }

    # 生成提醒
    alerts = []

    # 高命中率方法 (>30%)
    elite = [(m, s) for m, s in ranked if s['hit_rate'] > 0.30 and s['n_days'] >= 3]
    if elite:
        alerts.append({
            'type': 'HIGH_HIT',
            'message': f"🏆 {len(elite)}个方法命中率>30%",
            'methods': [m for m, _ in elite[:10]]
        })

    # 上升趋势 (trend > +5pp)
    rising = [(m, s) for m, s in ranked if s['trend'] > 0.05 and s['n_days'] >= 3]
    if rising:
        alerts.append({
            'type': 'RISING',
            'message': f"📈 {len(rising)}个方法近期上升趋势",
            'methods': [m for m, _ in rising[:10]]
        })

    # 下降趋势 (trend < -5pp)
    falling = [(m, s) for m, s in ranked if s['trend'] < -0.05 and s['n_days'] >= 3]
    if falling:
        alerts.append({
            'type': 'FALLING',
            'message': f"📉 {len(falling)}个方法近期下降",
            'methods': [m for m, _ in falling[:10]]
        })

    # 稳定高命中 (high_rate >= 50%)
    stable_high = [(m, s) for m, s in ranked if s['high_rate'] >= 0.5 and s['n_days'] >= 3]
    if stable_high:
        alerts.append({
            'type': 'STABLE_HIGH',
            'message': f"⭐ {len(stable_high)}个方法≥50%天命中率>35%",
            'methods': [m for m, _ in stable_high[:10]]
        })

    # --- 反转效应: 昨天Top方法今天应回避 ---
    # 加载昨天的命中率来计算反转推荐
    prev_day_rates = {}
    if len(days) >= 1:
        last_day = days[-1]
        if last_day in draws:
            last_actual = draws[last_day]
            last_json = FORECAST_DIR / last_day / "ALL_METHODS_PREDICTIONS.json"
            if last_json.exists():
                import json as _json
                with open(last_json) as _f:
                    last_data = _json.load(_f)
                for p in last_data.get('predictions', []):
                    if p['size'] > 0:
                        prev_day_rates[p['method']] = len(set(p['numbers']) & last_actual) / p['size']

    reversal_avoid = []
    reversal_prefer = []
    if prev_day_rates:
        prev_ranked_methods = sorted(prev_day_rates.items(), key=lambda x: -x[1])
        # 昨天Top-20 → 今天回避
        reversal_avoid = [m for m, r in prev_ranked_methods[:20] if r >= 0.35]
        # 昨天Bottom-20中有历史高命中率的 → 今天优先
        prev_bottom = [m for m, r in prev_ranked_methods[-30:] if r <= 0.20]
        reversal_prefer = [m for m in prev_bottom if m in stats and stats[m]['hit_rate'] > 0.27]

        if reversal_avoid:
            alerts.append({
                'type': 'REVERSAL_AVOID',
                'message': f"🔄 反转回避: 昨天Top {len(reversal_avoid)}个方法(≥35%)今天大概率回落",
                'methods': reversal_avoid[:8]
            })
        if reversal_prefer:
            alerts.append({
                'type': 'REVERSAL_PREFER',
                'message': f"🔄 反转优先: 昨天低命中但历史强的{len(reversal_prefer)}个方法今天可能反弹",
                'methods': reversal_prefer[:8]
            })

    # --- Sharpe稳定性排名 ---
    import numpy as np
    sharpe_ranked = []
    for method, hist in method_history.items():
        if len(hist) < 4:
            continue
        rates = [h / s if s > 0 else 0 for _, h, s in hist]
        avg = np.mean(rates)
        std = np.std(rates)
        sharpe = avg - 0.5 * std
        sharpe_ranked.append((method, sharpe, avg, std))
    sharpe_ranked.sort(key=lambda x: -x[1])

    json_out['sharpe_top15'] = [{'method': m, 'sharpe': round(sh, 4), 'avg': round(a, 4), 'std': round(s, 4)}
                                 for m, sh, a, s in sharpe_ranked[:15]]
    json_out['reversal_avoid'] = reversal_avoid[:10]
    json_out['reversal_prefer'] = reversal_prefer[:10]

    # 组合建议: 找互补方法 (命中号码不重叠的高命中方法)
    json_out['alerts'] = alerts

    # --- 今日推荐Top-3: Sharpe排名 + 排除反转回避 ---
    today_rec = []
    avoid_set = set(reversal_avoid)
    # 加载今天的号码池
    today_json = out_dir / "ALL_METHODS_PREDICTIONS.json"
    today_pred_map = {}
    if today_json.exists():
        with open(today_json) as _f:
            _td = json.load(_f)
        today_pred_map = {p['method']: p['numbers'] for p in _td.get('predictions', [])}

    for m, sh, avg, std in sharpe_ranked:
        if m not in avoid_set:
            today_rec.append({'method': m, 'sharpe': round(sh, 4),
                              'avg': round(avg, 4), 'std': round(std, 4),
                              'numbers': sorted(today_pred_map.get(m, []))})
        if len(today_rec) >= 3:
            break
    json_out['today_recommended_top3'] = today_rec

    # --- Top-2/Top-3 组合 ---
    combo_data = {}
    if len(today_rec) >= 2:
        s1 = set(today_rec[0].get('numbers', []))
        s2 = set(today_rec[1].get('numbers', []))
        s3 = set(today_rec[2].get('numbers', [])) if len(today_rec) >= 3 else set()
        # 找第一个与#1不同的方法作为互补
        complement = s3 if s1 == s2 and s3 else s2
        union = sorted(s1 | complement)
        intersection = sorted(s1 & complement)
        combo_data = {
            'union': union,
            'union_size': len(union),
            'intersection': intersection,
            'intersection_size': len(intersection),
            'methods_used': [today_rec[0]['method'],
                             today_rec[2]['method'] if s1 == s2 and s3 else today_rec[1]['method']],
        }
        if s3 and s1 != s2:
            full_union = sorted(s1 | s2 | s3)
            full_inter = sorted(s1 & s2 & s3)
            combo_data['full_union'] = full_union
            combo_data['full_union_size'] = len(full_union)
            combo_data['full_intersection'] = full_inter
    json_out['combo'] = combo_data

    with open(out_dir / "method_stats.json", 'w') as f:
        json.dump(json_out, f, ensure_ascii=False, indent=2)

    # --- Markdown ---
    md = [
        f"# 方法命中率统计 — {target_date}\n",
        f"**评估天数**: {len(days)} | **方法总数**: {len(stats)} | **基线**: 25%\n",
        "---\n",
    ]

    # 今日推荐Top-3
    if today_rec:
        md.append("\n## 🎯 今日推荐 Top-3 (Sharpe稳定 + 反转过滤)\n")
        for i, r in enumerate(today_rec):
            nums_str = ', '.join(str(n) for n in r['numbers'])
            md.append(f"**#{i+1} {r['method']}**")
            md.append(f"- Sharpe={r['sharpe']:.4f} | 均值={r['avg']:.1%} | 标准差={r['std']:.1%}")
            md.append(f"- 号码({len(r['numbers'])}): `{nums_str}`\n")
        md.append("> 选择逻辑: Sharpe稳定性排名前列 + 排除昨天≥35%命中的反转回避方法\n")

    # 组合推荐
    if combo_data:
        md.append("\n## 🔗 Top组合 (追求更高命中数)\n")
        methods_used = combo_data.get('methods_used', [])
        union = combo_data.get('union', [])
        inter = combo_data.get('intersection', [])
        md.append(f"**组合方法**: {' + '.join(m.split('_', 1)[-1][:30] for m in methods_used)}\n")
        md.append(f"**并集 ({len(union)}号)** — 命中数最大化:")
        md.append(f"- `{', '.join(str(n) for n in union)}`\n")
        md.append(f"**交集 ({len(inter)}号)** — 密度最高:")
        md.append(f"- `{', '.join(str(n) for n in inter)}`\n")
        if 'full_union' in combo_data:
            fu = combo_data['full_union']
            md.append(f"**三方并集 ({len(fu)}号)**:")
            md.append(f"- `{', '.join(str(n) for n in fu)}`\n")

    # 提醒
    if alerts:
        md.append("## ⚡ 今日提醒\n")
        for a in alerts:
            md.append(f"- **{a['message']}**")
            md.append(f"  - {', '.join(a['methods'][:5])}")
        md.append("")

    # Top-30 方法
    md.append("## 🏆 命中率 Top-30\n")
    md.append("| # | 方法 | 类别 | 天数 | 池大小 | 均命中 | 命中率 | 最高 | 高命中天% | 趋势 | 近期 |")
    md.append("|---|------|------|------|--------|--------|--------|------|-----------|------|------|")
    for i, (m, s) in enumerate(ranked[:30]):
        trend_mark = '📈' if s['trend'] > 0.03 else '📉' if s['trend'] < -0.03 else '→'
        recent_str = '/'.join(str(x) for x in s['recent_hits'])
        md.append(f"| {i+1} | {m[:40]} | {s['category']} | {s['n_days']} | {s['avg_size']:.0f} | "
                  f"{s['avg_hits']:.1f} | **{s['hit_rate']:.1%}** | {s['max_hits']} | "
                  f"{s['high_rate']:.0%} | {trend_mark} | {recent_str} |")

    # 按类别最佳
    md.append("\n## 📊 各类别最佳方法\n")
    for cat in ['AG', 'LSTM', 'LSTM', 'xLSTM', 'Sparse', 'NF', 'DensityOpt', 'E57', 'E97']:
        cat_methods = cat_stats.get(cat, [])
        if not cat_methods:
            continue
        best = cat_methods[0]
        m, s = best
        md.append(f"- **{cat}**: {m} — {s['hit_rate']:.1%} (均{s['avg_hits']:.1f}/{s['avg_size']:.0f}, "
                  f"max={s['max_hits']}, 趋势{'↑' if s['trend']>0.02 else '↓' if s['trend']<-0.02 else '→'})")

    # 长期低命中警告
    md.append("\n## ⚠️ 长期低命中方法 (命中率<22%, 低于随机)\n")
    low = [(m, s) for m, s in ranked if s['hit_rate'] < 0.22 and s['n_days'] >= 3]
    if low:
        md.append("| 方法 | 命中率 | 天数 | 建议 |")
        md.append("|------|--------|------|------|")
        for m, s in low[-15:]:
            md.append(f"| {m[:40]} | {s['hit_rate']:.1%} | {s['n_days']} | 考虑排除 |")
    else:
        md.append("(无)")

    # 组合建议
    md.append("\n## 🔗 组合建议\n")
    md.append("以下方法命中率高且来自不同类别，适合组合使用:\n")
    # 每个类别取最佳1个
    combo = []
    seen_cats = set()
    for m, s in ranked:
        if s['category'] not in seen_cats and s['hit_rate'] > 0.27 and s['n_days'] >= 3:
            combo.append((m, s))
            seen_cats.add(s['category'])
        if len(combo) >= 5:
            break
    for m, s in combo:
        md.append(f"- **{m}** ({s['category']}) — {s['hit_rate']:.1%}")

    # Sharpe稳定性排名
    if sharpe_ranked:
        md.append("\n## 📐 Sharpe稳定性 Top-10 (均值高+波动小)\n")
        md.append("| # | 方法 | Sharpe | 均值 | 标准差 |")
        md.append("|---|------|--------|------|--------|")
        for i, (m, sh, a, s) in enumerate(sharpe_ranked[:10]):
            md.append(f"| {i+1} | {m[:45]} | {sh:.4f} | {a:.1%} | {s:.1%} |")
        md.append("\n> Sharpe = 均值 - 0.5×标准差. 越高=越稳定可靠.")

    # 反转信号
    if reversal_avoid or reversal_prefer:
        md.append("\n## 🔄 反转效应 (前一天Top→第二天平均回落20pp)\n")
        if reversal_avoid:
            md.append(f"\n**今日回避** (昨天≥35%命中, 今天大概率回落):")
            for m in reversal_avoid[:8]:
                r = prev_day_rates.get(m, 0)
                md.append(f"- ~~{m}~~ (昨{r:.0%})")
        if reversal_prefer:
            md.append(f"\n**今日优先** (昨天低命中但历史强, 反弹信号):")
            for m in reversal_prefer[:8]:
                s = stats.get(m, {})
                md.append(f"- **{m}** (历史{s.get('hit_rate',0):.1%}, 昨{prev_day_rates.get(m,0):.0%}→反弹)")

    with open(out_dir / "METHOD_STATS.md", 'w') as f:
        f.write('\n'.join(md))

    # 打印摘要
    print(f"[{target_date}] 评估{len(days)}天, {len(stats)}个方法")
    print(f"  Top-5 命中率:")
    for m, s in ranked[:5]:
        print(f"    {m[:45]:45s} {s['hit_rate']:.1%} (avg {s['avg_hits']:.1f}/{s['avg_size']:.0f})")
    if alerts:
        print(f"  提醒: {len(alerts)}条")
        for a in alerts:
            print(f"    {a['message']}")
    print(f"  → {out_dir / 'METHOD_STATS.md'}")
    print(f"  → {out_dir / 'method_stats.json'}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--date', default=str(date.today()))
    args = parser.parse_args()
    compute_stats(args.date)
