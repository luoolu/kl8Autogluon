#!/usr/bin/env python3
"""
Phase 3: 模型诊断 - 检查数据泄露和特征重要性

作者: Claude Opus 4.6
日期: 2026-03-09
"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')


def diagnose_model():
    """诊断模型，检查数据泄露"""
    print("="*80)
    print("MODEL DIAGNOSIS - Checking for Data Leakage")
    print("="*80)

    # 加载数据
    df = pd.read_csv("Data/quantile_features.csv")
    df['date'] = pd.to_datetime(df['date'])
    df = df.sort_values('date')

    # 准备特征
    exclude_cols = ['date', 'actual_date', 'model', 'quantile', 'hits', 'hit_rate',
                   'is_high_density_8', 'is_high_density_9', 'is_high_density_11',
                   'target_hit_rate', 'target_hits', 'high_density_streak']

    feature_cols = [col for col in df.columns if col not in exclude_cols]
    X = df[feature_cols].fillna(0)
    y = df['is_high_density_9']

    # 时序分割
    n_samples = len(X)
    train_end = int(n_samples * 0.70)
    val_end = int(n_samples * 0.84)

    X_train, y_train = X.iloc[:train_end], y.iloc[:train_end]
    X_test, y_test = X.iloc[val_end:], y.iloc[val_end:]

    # 训练模型
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42)
    model.fit(X_train_scaled, y_train)

    # 特征重要性 (系数绝对值)
    feature_importance = pd.DataFrame({
        'feature': feature_cols,
        'coefficient': model.coef_[0],
        'abs_coefficient': np.abs(model.coef_[0])
    }).sort_values('abs_coefficient', ascending=False)

    print("\nTop 15 Most Important Features:")
    print(feature_importance.head(15).to_string(index=False))

    # 检查可疑特征
    print("\n" + "="*80)
    print("SUSPICIOUS FEATURES CHECK")
    print("="*80)

    suspicious = []

    # 检查滚动统计特征
    rolling_features = [f for f in feature_cols if 'ma' in f or 'std' in f or 'cv' in f]
    print(f"\n1. Rolling Statistics Features ({len(rolling_features)}):")
    for f in rolling_features:
        if f in feature_importance.head(10)['feature'].values:
            print(f"   ⚠️  {f} is in top 10 - may contain look-ahead bias")
            suspicious.append(f)

    # 检查hit_rate相关特征
    hit_rate_features = [f for f in feature_cols if 'hit_rate' in f]
    print(f"\n2. Hit Rate Features ({len(hit_rate_features)}):")
    for f in hit_rate_features:
        if f in feature_importance.head(10)['feature'].values:
            print(f"   ⚠️  {f} is in top 10 - may be too correlated with target")
            suspicious.append(f)

    # 检查high_density相关特征
    high_density_features = [f for f in feature_cols if 'high_density' in f or 'density' in f]
    print(f"\n3. High Density Features ({len(high_density_features)}):")
    for f in high_density_features:
        print(f"   ⚠️  {f} - directly related to target!")
        suspicious.append(f)

    # 重新训练，排除可疑特征
    print("\n" + "="*80)
    print("RETRAIN WITHOUT SUSPICIOUS FEATURES")
    print("="*80)

    clean_features = [f for f in feature_cols if f not in suspicious]
    print(f"\nRemoved {len(suspicious)} suspicious features")
    print(f"Remaining {len(clean_features)} clean features")

    X_train_clean = X_train[clean_features]
    X_test_clean = X_test[clean_features]

    scaler_clean = StandardScaler()
    X_train_clean_scaled = scaler_clean.fit_transform(X_train_clean)
    X_test_clean_scaled = scaler_clean.transform(X_test_clean)

    model_clean = LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42)
    model_clean.fit(X_train_clean_scaled, y_train)

    # 评估
    from sklearn.metrics import roc_auc_score, average_precision_score

    y_test_pred_proba = model_clean.predict_proba(X_test_clean_scaled)[:, 1]
    auc_roc = roc_auc_score(y_test, y_test_pred_proba)
    auc_pr = average_precision_score(y_test, y_test_pred_proba)

    # Precision@10
    top_10_indices = np.argsort(y_test_pred_proba)[-10:]
    p_at_10 = y_test.iloc[top_10_indices].mean()

    print(f"\nClean Model Performance:")
    print(f"  Test AUC-ROC: {auc_roc:.4f}")
    print(f"  Test AUC-PR:  {auc_pr:.4f}")
    print(f"  Test P@10:    {p_at_10:.4f}")

    # 对比
    print("\n" + "="*80)
    print("COMPARISON")
    print("="*80)
    print(f"Original Model (with suspicious features):")
    print(f"  AUC-ROC: 0.9950")
    print(f"  AUC-PR:  0.8069")
    print(f"  P@10:    1.0000")
    print(f"\nClean Model (without suspicious features):")
    print(f"  AUC-ROC: {auc_roc:.4f}")
    print(f"  AUC-PR:  {auc_pr:.4f}")
    print(f"  P@10:    {p_at_10:.4f}")

    if auc_roc < 0.60:
        print("\n❌ CRITICAL: Clean model AUC < 0.60")
        print("   Original high performance was due to data leakage!")
        print("   Recommendation: Fix data leakage and retrain")
    elif auc_roc < 0.70:
        print("\n⚠️  WARNING: Clean model AUC dropped significantly")
        print("   Some performance was due to suspicious features")
        print("   Recommendation: Use clean model, continue with caution")
    else:
        print("\n✅ GOOD: Clean model still performs well")
        print("   Original performance was not primarily due to leakage")

    # 保存清洁特征列表
    with open('research/models/clean_features.txt', 'w') as f:
        f.write('\n'.join(clean_features))

    print(f"\nSaved clean features to research/models/clean_features.txt")


if __name__ == "__main__":
    diagnose_model()
