#!/usr/bin/env python3
"""生成每日全方法预测汇总 (ALL_METHODS_PREDICTIONS.json + .md)

用法:
    python Tools/generate_all_methods_summary.py [--date 2026-05-27]

输出:
    Forecasted/kl8/{date}/ALL_METHODS_PREDICTIONS.json
    Forecasted/kl8/{date}/ALL_METHODS_PREDICTIONS.md
"""
import pandas as pd, json, os, sys, argparse
from collections import Counter, defaultdict
from datetime import date


def _numbers_from_row(row, cols):
    nums = []
    for c in cols:
        try:
            nums.append(int(row[c]))
        except (KeyError, TypeError, ValueError):
            continue
    return sorted(nums)


def load_timestral_predictions(base):
    """E154: Timestral-209M tracking stream (FoundationTS, NEGATIVE in replay)."""
    path = os.path.join(base, "timestral_predictions.csv")
    if not os.path.exists(path):
        return []
    df = pd.read_csv(path)
    cols = [c for c in df.columns if c.startswith("num_")]
    return [
        {
            "method": f"FM_{row['model']}",
            "category": "FoundationTS",
            "size": len(_numbers_from_row(row, cols)),
            "numbers": _numbers_from_row(row, cols),
        }
        for _, row in df.iterrows()
    ]


def duplicate_pool_groups(results):
    """Return exact duplicate number-pool groups across all methods.

    Different labels can legitimately resolve to the same top-20 pool
    (qmean/q0.5, equivalent optimizers, etc.). They are provenance aliases, not
    independent signals.
    """
    by_pool = defaultdict(list)
    for r in results:
        key = tuple(sorted(int(n) for n in r.get("numbers", [])))
        if key:
            by_pool[key].append(str(r.get("method", "")))
    groups = [
        {"size": len(pool), "numbers": list(pool), "methods": methods}
        for pool, methods in by_pool.items()
        if len(methods) > 1
    ]
    groups.sort(key=lambda g: (-len(g["methods"]), g["methods"][0]))
    return groups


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
            nums = _numbers_from_row(row, num_cols)
            results.append({'method': f"AG_{row['model']}_q{row['quantile']}",
                            'category': 'AutoGluon', 'size': len(nums), 'numbers': nums})

    # 2. LSTM predictions
    path = f"{base}/lstm_predictions.csv"
    if os.path.exists(path):
        df = pd.read_csv(path)
        cols = [c for c in df.columns if c.startswith('num_')]
        for _, row in df.iterrows():
            nums = _numbers_from_row(row, cols)
            results.append({'method': f"LSTM_{row['window']}",
                            'category': 'LSTM', 'size': len(nums), 'numbers': nums})

    # 3. xLSTM predictions
    path = f"{base}/xlstm_predictions.csv"
    if os.path.exists(path):
        df = pd.read_csv(path)
        cols = [c for c in df.columns if c.startswith('num_')]
        for _, row in df.iterrows():
            nums = _numbers_from_row(row, cols)
            results.append({'method': f"xLSTM_{row['window']}",
                            'category': 'xLSTM', 'size': len(nums), 'numbers': nums})

    # 4. LSTM+Cov
    path = f"{base}/lstm_predictions_cov.csv"
    if os.path.exists(path):
        df = pd.read_csv(path)
        cols = [c for c in df.columns if c.startswith('num_')]
        for _, row in df.iterrows():
            nums = _numbers_from_row(row, cols)
            results.append({'method': f"LSTM_cov_{row['window']}",
                            'category': 'LSTM_Cov', 'size': len(nums), 'numbers': nums})

    # 5. xLSTM+Cov
    path = f"{base}/xlstm_predictions_cov.csv"
    if os.path.exists(path):
        df = pd.read_csv(path)
        cols = [c for c in df.columns if c.startswith('num_')]
        for _, row in df.iterrows():
            nums = _numbers_from_row(row, cols)
            results.append({'method': f"xLSTM_cov_{row['window']}",
                            'category': 'xLSTM_Cov', 'size': len(nums), 'numbers': nums})

    # 6. Sparse predictions
    path = f"{base}/sparse_predictions.csv"
    if os.path.exists(path):
        df = pd.read_csv(path)
        cols = [c for c in df.columns if c.startswith('num_')]
        for _, row in df.iterrows():
            nums = _numbers_from_row(row, cols)
            results.append({'method': f"Sparse_{row['window']}",
                            'category': 'Sparse', 'size': len(nums), 'numbers': nums})

    # 7. NF predictions
    path = f"{base}/nf_predictions.csv"
    if os.path.exists(path):
        df = pd.read_csv(path)
        cols = [c for c in df.columns if c.startswith('num_')]
        name_col = 'window' if 'window' in df.columns else 'model'
        for _, row in df.iterrows():
            nums = _numbers_from_row(row, cols)
            results.append({'method': f"NF_{row[name_col]}",
                            'category': 'NeuralForecast', 'size': len(nums), 'numbers': nums})

    # 8. Time-series foundation models (TimesFM / TiRex / Moirai / Time-MoE / etc.)
    path = f"{base}/foundation_predictions.csv"
    if os.path.exists(path):
        df = pd.read_csv(path)
        cols = [c for c in df.columns if c.startswith('num_')]
        name_col = 'model' if 'model' in df.columns else 'window'
        for row_idx, row in df.iterrows():
            label = row.get(name_col, f"row{row_idx}") if name_col in row else f"row{row_idx}"
            nums = _numbers_from_row(row, cols)
            results.append({'method': f"FM_{label}",
                            'category': 'FoundationTS', 'size': len(nums), 'numbers': nums})

    results.extend(load_timestral_predictions(base))

    # 9. Density Optimizer strategies
    path = f"{base}/lstm_density_optimizer.json"
    if os.path.exists(path):
        with open(path) as f:
            density = json.load(f)
        for name, v in density.get('today_candidates', {}).items():
            pool = sorted(v['pool'])
            results.append({'method': f"DensityOpt_{name}",
                            'category': 'DensityOptimizer', 'size': len(pool), 'numbers': pool})

    # 10. E57 MultiPool
    path = f"{base}/e57_multipool_recommendation.json"
    if os.path.exists(path):
        with open(path) as f:
            e57 = json.load(f)
        # E152: the file has never had a 'plans' key, so E57 was never ingested.
        for name in ('steady_20', 'anti_overfit_20', 'top5_25'):
            plan = e57.get(name)
            pool = plan.get('picked') if isinstance(plan, dict) else None
            if pool:
                results.append({'method': f"E57_{name}",
                                'category': 'E57_MultiPool', 'size': len(pool),
                                'numbers': sorted(int(n) for n in pool)})

    # 11. E97 Hyper
    path = f"{base}/e97_hyper_consensus.json"
    if os.path.exists(path):
        with open(path) as f:
            e97 = json.load(f)
        # E152: only intersections / unions / supplement_pools hold number pools.
        # The old loop took every top-level list, so 'ranked_seeds' (method
        # *names*) became a pool: size 0 when empty, a crash in int() otherwise.
        for group in ('intersections', 'unions', 'supplement_pools'):
            for name, pool in (e97.get(group) or {}).items():
                if isinstance(pool, list) and pool and all(
                    isinstance(n, (int, float)) for n in pool
                ):
                    results.append({'method': f"E97_{group}_{name}",
                                    'category': 'E97_Hyper', 'size': len(pool),
                                    'numbers': sorted(int(n) for n in pool)})

    # --- Output ---
    cats = Counter(r['category'] for r in results)
    duplicate_groups = duplicate_pool_groups(results)
    output = {
        'date': target_date,
        'total_methods': len(results),
        'unique_pools': len(results) - sum(len(g['methods']) - 1 for g in duplicate_groups),
        'duplicate_pool_groups': duplicate_groups,
        'categories': dict(cats.most_common()),
        'predictions': results
    }

    json_path = f"{base}/ALL_METHODS_PREDICTIONS.json"
    with open(json_path, 'w') as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    # Markdown
    md = [f"# 全方法预测汇总 — {target_date}\n",
          f"**总方法数**: {len(results)} | **唯一号码池**: {output['unique_pools']} | "
          f"**重复池组**: {len(duplicate_groups)}\n",
          "| 类别 | 方法数 |", "|------|--------|"]
    for cat, cnt in cats.most_common():
        md.append(f"| {cat} | {cnt} |")
    md.append("\n---\n")

    if duplicate_groups:
        md.append("\n## 完全重复号码池检查\n")
        md.append("| # | 别名数 | 池大小 | 方法 |")
        md.append("|---:|------:|------:|------|")
        for i, g in enumerate(duplicate_groups[:30], 1):
            methods = "; ".join(g['methods'][:8])
            if len(g['methods']) > 8:
                methods += f"; ... (+{len(g['methods']) - 8})"
            md.append(f"| {i} | {len(g['methods'])} | {g['size']} | {methods} |")
        md.append("\n> 完全重复池会在趋势/互补/双高分析中作为同一信号处理，避免 q0.5/qmean 等别名刷榜。\n")

    cat_order = ['AutoGluon', 'LSTM', 'LSTM_Cov', 'xLSTM', 'xLSTM_Cov',
                 'Sparse', 'NeuralForecast', 'FoundationTS', 'DensityOptimizer',
                 'E57_MultiPool', 'E97_Hyper']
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
