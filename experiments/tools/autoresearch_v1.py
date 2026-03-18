#!/usr/bin/env python3
"""
Autoresearch v1: ML-based number selector trained on predictions.csv features
==============================================================================

Instead of hand-crafted rules (CM/CQ/Delta/etc.), train a model to predict
which numbers will hit, using features extracted from predictions.csv.

Features per number per day:
- q08_votes: # models predicting this number at q0.8
- q05_votes: # models at q0.5
- qmean_votes: # models at mean
- total_votes: across all model×quantile
- q08_rank: rank among 80 numbers by q08_votes
- iqr_score: convergence from IQR
- slope: q0.1→q0.8 vote trend
- stability_band: [20-29] indicator
- delta_score: day-over-day change (if available)

Target: 1 if number hit, 0 otherwise
Training: leave-one-out by day (no leakage)
"""

import numpy as np
import pandas as pd
from pathlib import Path
from collections import Counter, defaultdict
from scipy import stats as sp_stats
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_PATH = PROJECT_ROOT / 'Data' / 'kl8_data.csv'
PRED_DIR = PROJECT_ROOT / 'Forecasted' / 'kl8'


def load_draws():
    df = pd.read_csv(DATA_PATH)
    draws = {}
    for _, row in df.iterrows():
        date = row['date'].strip()
        draws[date] = set(int(row[f'num_{i}']) for i in range(1, 21))
    return draws


def extract_features(date_str, prev_date_str=None):
    """Extract features for all 80 numbers from one day's predictions"""
    f = PRED_DIR / date_str / 'predictions.csv'
    if not f.exists():
        return None
    df = pd.read_csv(f)
    pred = {}
    for _, row in df.iterrows():
        m = row['model']; q = str(row['quantile'])
        nums = set()
        positions = []
        for i in range(1, 21):
            v = row.get(f'number_{i}')
            if pd.notna(v):
                n = int(round(float(v)))
                if 1 <= n <= 80:
                    nums.add(n)
                positions.append(n)
        if m not in pred:
            pred[m] = {}
        pred[m][q] = {'set': nums, 'pos': positions}

    features = {}
    for n in range(1, 81):
        f = {}
        # Vote counts per quantile
        for q in ['0.1', '0.2', '0.3', '0.4', '0.5', '0.6', '0.7', '0.8', '0.9', 'mean']:
            f[f'votes_{q}'] = sum(1 for m in pred if q in pred[m] and n in pred[m][q]['set'])

        f['total_votes'] = sum(f[k] for k in f if k.startswith('votes_'))
        f['q08_votes'] = f['votes_0.8']
        f['q05_votes'] = f['votes_0.5']
        f['qmean_votes'] = f['votes_mean']

        # Slope: q0.8 - q0.1
        f['slope'] = f['votes_0.8'] - f['votes_0.1']

        # Stability band
        f['in_sweet_spot'] = 1 if 20 <= f['total_votes'] <= 29 else 0

        # High vote indicator
        f['high_vote'] = 1 if f['total_votes'] >= 25 else 0

        # Cross-family consensus
        families = {
            'chronos': ['Chronos2', 'Chronos2SmallFineTuned', 'ChronosWithRegressor'],
            'tabular': ['DirectTabular', 'RecursiveTabular'],
            'dl': ['TemporalFusionTransformer', 'DeepAR'],
        }
        for fname, members in families.items():
            fam_votes = 0
            fam_total = 0
            for m in pred:
                if any(mem in m for mem in members):
                    if '0.8' in pred[m] and n in pred[m]['0.8']['set']:
                        fam_votes += 1
                    fam_total += 1
            f[f'fam_{fname}'] = fam_votes / max(fam_total, 1)

        f['cfm'] = min(f['fam_chronos'], f['fam_tabular'], f['fam_dl'])

        # IQR-based convergence
        iqr_scores = []
        for m in pred:
            numeric_qs = {}
            for q_str, data in pred[m].items():
                if q_str == 'mean':
                    continue
                try:
                    numeric_qs[float(q_str)] = data['pos']
                except (ValueError, KeyError):
                    continue
            if len(numeric_qs) >= 5:
                sorted_q = sorted(numeric_qs.keys())
                for pos in range(20):
                    vals = [numeric_qs[ql][pos] for ql in sorted_q if pos < len(numeric_qs[ql])]
                    if len(vals) >= 5:
                        median_val = int(round(np.median(vals)))
                        if median_val == n:
                            iqr = np.percentile(vals, 75) - np.percentile(vals, 25)
                            iqr_scores.append(iqr)

        f['avg_iqr'] = np.mean(iqr_scores) if iqr_scores else 10
        f['low_iqr'] = 1 if f['avg_iqr'] <= 3 else 0

        features[n] = f

    return features


def main():
    print("=" * 60)
    print("  Autoresearch v1: ML Number Selector")
    print("=" * 60)

    draws = load_draws()
    dates = sorted([d.name for d in PRED_DIR.iterdir()
                    if d.is_dir() and d.name.startswith('2') and (d / 'predictions.csv').exists()
                    and d.name in draws])[-100:]
    print(f"Days: {len(dates)}")

    # Extract features for all days
    print("Extracting features...")
    all_features = {}
    for date in dates:
        feats = extract_features(date)
        if feats:
            all_features[date] = feats

    print(f"Feature extraction done: {len(all_features)} days")

    # Build training data (expanding window, no leakage)
    feature_names = list(next(iter(all_features.values()))[1].keys())
    print(f"Features: {len(feature_names)}")

    # Strategy: for each test day, train on all previous days
    min_train = 30  # need at least 30 days to train

    results = {'gbm_top2': [], 'gbm_top3': [], 'gbm_top5': [], 'lr_top5': []}

    for test_idx in range(min_train, len(dates)):
        test_date = dates[test_idx]
        train_dates = dates[:test_idx]

        if test_date not in all_features:
            continue

        # Build train set
        X_train, y_train = [], []
        for td in train_dates:
            if td not in all_features:
                continue
            actual = draws[td]
            for n in range(1, 81):
                feats = all_features[td][n]
                X_train.append([feats[fn] for fn in feature_names])
                y_train.append(1 if n in actual else 0)

        X_train = np.array(X_train)
        y_train = np.array(y_train)

        # Build test set
        X_test = []
        for n in range(1, 81):
            feats = all_features[test_date][n]
            X_test.append([feats[fn] for fn in feature_names])
        X_test = np.array(X_test)

        actual = draws[test_date]

        # GBM
        gbm = GradientBoostingClassifier(n_estimators=50, max_depth=3, learning_rate=0.1, random_state=42)
        gbm.fit(X_train, y_train)
        probs = gbm.predict_proba(X_test)[:, 1]

        for top_n, key in [(2, 'gbm_top2'), (3, 'gbm_top3'), (5, 'gbm_top5')]:
            top_nums = set(np.argsort(probs)[-top_n:] + 1)
            hits = len(top_nums & actual)
            results[key].append({'pool': top_n, 'hits': hits})

        # LR
        lr = LogisticRegression(max_iter=300, random_state=42)
        lr.fit(X_train, y_train)
        lr_probs = lr.predict_proba(X_test)[:, 1]
        top_nums = set(np.argsort(lr_probs)[-5:] + 1)
        hits = len(top_nums & actual)
        results['lr_top5'].append({'pool': 5, 'hits': hits})

    # Evaluate
    print("\n" + "=" * 60)
    print("  Results (expanding window, no leakage)")
    print("=" * 60)

    for key, recs in results.items():
        if not recs:
            continue
        total_hits = sum(r['hits'] for r in recs)
        total_pool = sum(r['pool'] for r in recs)
        prec = total_hits / max(total_pool, 1)
        p = sp_stats.binomtest(total_hits, total_pool, 0.25, alternative='greater').pvalue
        sig = '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else ''
        print(f"  {key:>12s}: {prec:.1%} ({total_hits}/{total_pool}) p={p:.4f}{sig}")

    print(f"\n  Baseline S★+: 44.2% (pool=2.3)")
    print(f"  Baseline Top-5: 35.0%")

    # Feature importance from last GBM
    if 'gbm' in dir():
        print("\n  Feature importance (last GBM):")
        imp = sorted(zip(feature_names, gbm.feature_importances_), key=lambda x: -x[1])
        for fn, fi in imp[:10]:
            print(f"    {fn:>20s}: {fi:.3f}")


if __name__ == '__main__':
    main()
