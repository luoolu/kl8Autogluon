#!/usr/bin/env python3
"""生成每日全方法预测汇总 (ALL_METHODS_PREDICTIONS.json + .md)

用法:
    python Tools/generate_all_methods_summary.py [--date 2026-05-27]

输出:
    Forecasted/kl8/{date}/ALL_METHODS_PREDICTIONS.json
    Forecasted/kl8/{date}/ALL_METHODS_PREDICTIONS.md
"""
import pandas as pd, json, os, sys, argparse
from collections import Counter
from datetime import date


def generate_summary(target_date: str):
    base = f"Forecasted/kl8/{target_date}"
    if not os.path.isdir(base):
        print(f"ERROR: {base} not found. Run pipeline first.")
        sys.exit(1)

    results = []
    num_cols = [f'number_{i}' for i in range(1, 21)]
    lstm_cols = [f'num_{i}' for i in range(1, 21)]

    # 1. AG predictions
    path = f"{base}/predictions.csv"
    if os.path.exists(path):
        pred = pd.read_csv(path)
        for _, row in pred.iterrows():
            nums = sorted([int(row[c]) for c in num_cols])
            results.append({'method': f"AG_{row['model']}_q{row['quantile']}",
                            'category': 'AutoGluon', 'size': len(nums), 'numbers': nums})

    # 2. LSTM predictions
    path = f"{base}/lstm_predictions.csv"
    if os.path.exists(path):
        df = pd.read_csv(path)
        cols = [c for c in df.columns if c.startswith('num_')]
        for _, row in df.iterrows():
            nums = sorted([int(row[c]) for c in cols])
            results.append({'method': f"LSTM_{row['window']}",
                            'category': 'LSTM', 'size': len(nums), 'numbers': nums})

    # 3. xLSTM predictions
    path = f"{base}/xlstm_predictions.csv"
    if os.path.exists(path):
        df = pd.read_csv(path)
        cols = [c for c in df.columns if c.startswith('num_')]
        for _, row in df.iterrows():
            nums = sorted([int(row[c]) for c in cols])
            results.append({'method': f"xLSTM_{row['window']}",
                            'category': 'xLSTM', 'size': len(nums), 'numbers': nums})

    # 4. LSTM+Cov
    path = f"{base}/lstm_predictions_cov.csv"
    if os.path.exists(path):
        df = pd.read_csv(path)
        cols = [c for c in df.columns if c.startswith('num_')]
        for _, row in df.iterrows():
            nums = sorted([int(row[c]) for c in cols])
            results.append({'method': f"LSTM_cov_{row['window']}",
                            'category': 'LSTM_Cov', 'size': len(nums), 'numbers': nums})

    # 5. xLSTM+Cov
    path = f"{base}/xlstm_predictions_cov.csv"
    if os.path.exists(path):
        df = pd.read_csv(path)
        cols = [c for c in df.columns if c.startswith('num_')]
        for _, row in df.iterrows():
            nums = sorted([int(row[c]) for c in cols])
            results.append({'method': f"xLSTM_cov_{row['window']}",
                            'category': 'xLSTM_Cov', 'size': len(nums), 'numbers': nums})

    # 6. Sparse predictions
    path = f"{base}/sparse_predictions.csv"
    if os.path.exists(path):
        df = pd.read_csv(path)
        cols = [c for c in df.columns if c.startswith('num_')]
        for _, row in df.iterrows():
            nums = sorted([int(row[c]) for c in cols])
            results.append({'method': f"Sparse_{row['window']}",
                            'category': 'Sparse', 'size': len(nums), 'numbers': nums})

    # 7. NF predictions
    path = f"{base}/nf_predictions.csv"
    if os.path.exists(path):
        df = pd.read_csv(path)
        cols = [c for c in df.columns if c.startswith('num_')]
        name_col = 'window' if 'window' in df.columns else 'model'
        for _, row in df.iterrows():
            nums = sorted([int(row[c]) for c in cols])
            results.append({'method': f"NF_{row[name_col]}",
                            'category': 'NeuralForecast', 'size': len(nums), 'numbers': nums})

    # 8. Density Optimizer strategies
    path = f"{base}/lstm_density_optimizer.json"
    if os.path.exists(path):
        with open(path) as f:
            density = json.load(f)
        for name, v in density.get('today_candidates', {}).items():
            pool = sorted(v['pool'])
            results.append({'method': f"DensityOpt_{name}",
                            'category': 'DensityOptimizer', 'size': len(pool), 'numbers': pool})

    # 9. E57 MultiPool
    path = f"{base}/e57_multipool_recommendation.json"
    if os.path.exists(path):
        with open(path) as f:
            e57 = json.load(f)
        for plan in e57.get('plans', []):
            results.append({'method': f"E57_{plan['name']}",
                            'category': 'E57_MultiPool', 'size': len(plan['pool']),
                            'numbers': sorted(plan['pool'])})

    # 10. E97 Hyper
    path = f"{base}/e97_hyper_consensus.json"
    if os.path.exists(path):
        with open(path) as f:
            e97 = json.load(f)
        for name, pool in e97.get('pools', e97).items():
            if isinstance(pool, list):
                results.append({'method': f"E97_{name}",
                                'category': 'E97_Hyper', 'size': len(pool),
                                'numbers': sorted(pool)})

    # --- Output ---
    cats = Counter(r['category'] for r in results)
    output = {
        'date': target_date,
        'total_methods': len(results),
        'categories': dict(cats.most_common()),
        'predictions': results
    }

    json_path = f"{base}/ALL_METHODS_PREDICTIONS.json"
    with open(json_path, 'w') as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    # Markdown
    md = [f"# 全方法预测汇总 — {target_date}\n",
          f"**总方法数**: {len(results)}\n",
          "| 类别 | 方法数 |", "|------|--------|"]
    for cat, cnt in cats.most_common():
        md.append(f"| {cat} | {cnt} |")
    md.append("\n---\n")

    cat_order = ['AutoGluon', 'LSTM', 'LSTM_Cov', 'xLSTM', 'xLSTM_Cov',
                 'Sparse', 'NeuralForecast', 'DensityOptimizer', 'E57_MultiPool', 'E97_Hyper']
    for cat in cat_order:
        cat_results = [r for r in results if r['category'] == cat]
        if not cat_results:
            continue
        md.append(f"\n## {cat} ({len(cat_results)}个方法)\n")
        md.append("| 方法 | 池大小 | 号码 |")
        md.append("|------|--------|------|")
        for r in cat_results:
            nums_str = ','.join(str(n) for n in r['numbers'])
            md.append(f"| {r['method']} | {r['size']} | {nums_str} |")

    md_path = f"{base}/ALL_METHODS_PREDICTIONS.md"
    with open(md_path, 'w') as f:
        f.write('\n'.join(md))

    print(f"[{target_date}] {len(results)} methods, {len(cats)} categories")
    print(f"  → {json_path}")
    print(f"  → {md_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--date', default=str(date.today()))
    args = parser.parse_args()
    generate_summary(args.date)
