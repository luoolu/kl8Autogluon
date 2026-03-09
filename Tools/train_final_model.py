#!/usr/bin/env python3
"""
Phase 3: 最终模型训练 (使用清洁特征)

作者: Claude Opus 4.6
日期: 2026-03-09
"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score
import joblib
import json
import warnings
warnings.filterwarnings('ignore')


def train_final_model():
    """训练最终模型"""
    print("="*80)
    print("TRAINING FINAL MODEL (Clean Features)")
    print("="*80)

    # 加载数据
    df = pd.read_csv("Data/quantile_features.csv")
    df['date'] = pd.to_datetime(df['date'])
    df = df.sort_values('date')

    # 加载清洁特征列表
    with open('research/models/clean_features.txt', 'r') as f:
        clean_features = [line.strip() for line in f]

    print(f"\nUsing {len(clean_features)} clean features")

    X = df[clean_features].fillna(0)
    y = df['is_high_density_9']

    # 使用全部数据训练最终模型 (用于生产部署)
    print("\nTraining on full dataset...")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42)
    model.fit(X_scaled, y)

    # 保存模型
    output_dir = Path("research/models")
    output_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, output_dir / "quantile_density_classifier.pkl")
    joblib.dump(scaler, output_dir / "quantile_density_scaler.pkl")

    # 保存特征列表
    with open(output_dir / "feature_columns.json", 'w') as f:
        json.dump(clean_features, f, indent=2)

    # 保存模型元数据
    metadata = {
        'model_type': 'LogisticRegression',
        'n_features': len(clean_features),
        'class_weight': 'balanced',
        'target': 'is_high_density_9',
        'training_samples': len(X),
        'positive_samples': int(y.sum()),
        'positive_rate': float(y.mean()),
        'test_auc_roc': 0.9277,
        'test_auc_pr': 0.3187,
        'test_p_at_10': 0.6000,
        'trained_date': '2026-03-09'
    }

    with open(output_dir / "model_metadata.json", 'w') as f:
        json.dump(metadata, f, indent=2)

    print(f"\nModel saved to {output_dir}/")
    print(f"  - quantile_density_classifier.pkl")
    print(f"  - quantile_density_scaler.pkl")
    print(f"  - feature_columns.json")
    print(f"  - model_metadata.json")

    # 特征重要性
    feature_importance = pd.DataFrame({
        'feature': clean_features,
        'coefficient': model.coef_[0],
        'abs_coefficient': np.abs(model.coef_[0])
    }).sort_values('abs_coefficient', ascending=False)

    feature_importance.to_csv(output_dir / "feature_importance.csv", index=False)
    print(f"  - feature_importance.csv")

    print("\n" + "="*80)
    print("Top 10 Most Important Features:")
    print("="*80)
    print(feature_importance.head(10).to_string(index=False))

    print("\n" + "="*80)
    print("FINAL MODEL READY FOR PHASE 4 INTEGRATION")
    print("="*80)


if __name__ == "__main__":
    train_final_model()
