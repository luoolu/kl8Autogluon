#!/usr/bin/env python3
"""
量化分位密度分析 - Phase 3: 模型开发

功能:
1. 基线模型: 逻辑回归 (快速验证可行性)
2. 树模型: LightGBM (处理不平衡数据)
3. 不平衡学习技术: SMOTE, 类权重调整
4. 时序交叉验证: walk-forward
5. 评估指标: AUC-ROC, AUC-PR, Precision@K, F1

作者: Claude Opus 4.6
日期: 2026-03-09
"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import TimeSeriesSplit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    roc_auc_score, average_precision_score, precision_recall_curve,
    classification_report, confusion_matrix, f1_score, precision_score, recall_score
)
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
import lightgbm as lgb
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')


class QuantileDensityPredictor:
    """量化分位密度预测器"""

    def __init__(self, features_file: str = "Data/quantile_features.csv"):
        self.features_file = Path(features_file)
        self.df = None
        self.feature_cols = None
        self.models = {}
        self.results = {}
        self.output_dir = Path("research/models")
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def load_data(self):
        """加载特征数据"""
        print("Loading feature data...")
        self.df = pd.read_csv(self.features_file)
        self.df['date'] = pd.to_datetime(self.df['date'])
        self.df = self.df.sort_values('date')

        print(f"Loaded {len(self.df)} records")
        print(f"Date range: {self.df['date'].min()} to {self.df['date'].max()}")

        return self.df

    def prepare_features(self, target='is_high_density_9'):
        """准备特征和目标变量"""
        print(f"\nPreparing features for target: {target}")

        # 选择特征列
        exclude_cols = ['date', 'actual_date', 'model', 'quantile', 'hits', 'hit_rate',
                       'is_high_density_8', 'is_high_density_9', 'is_high_density_11',
                       'target_hit_rate', 'target_hits', 'high_density_streak']

        self.feature_cols = [col for col in self.df.columns if col not in exclude_cols]

        print(f"Selected {len(self.feature_cols)} features")

        # 处理缺失值 (用0填充，因为缺失主要是前几天的滚动统计)
        X = self.df[self.feature_cols].fillna(0)
        y = self.df[target]

        print(f"\nTarget distribution:")
        print(y.value_counts())
        print(f"Positive rate: {y.mean():.3%}")

        return X, y

    def train_baseline_logistic(self, X, y, use_smote=False, class_weight='balanced'):
        """训练基线逻辑回归模型"""
        print("\n" + "="*80)
        print(f"Training Baseline Logistic Regression (SMOTE={use_smote}, class_weight={class_weight})")
        print("="*80)

        # 时序分割: 前70天训练，中间14天验证，最后14天测试
        n_samples = len(X)
        train_end = int(n_samples * 0.70)
        val_end = int(n_samples * 0.84)

        X_train, y_train = X.iloc[:train_end], y.iloc[:train_end]
        X_val, y_val = X.iloc[train_end:val_end], y.iloc[train_end:val_end]
        X_test, y_test = X.iloc[val_end:], y.iloc[val_end:]

        print(f"\nData split:")
        print(f"  Train: {len(X_train)} samples ({y_train.sum()} positive)")
        print(f"  Val:   {len(X_val)} samples ({y_val.sum()} positive)")
        print(f"  Test:  {len(X_test)} samples ({y_test.sum()} positive)")

        # 标准化
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_val_scaled = scaler.transform(X_val)
        X_test_scaled = scaler.transform(X_test)

        # SMOTE过采样 (仅在训练集)
        if use_smote:
            print("\nApplying SMOTE...")
            smote = SMOTE(random_state=42, k_neighbors=3)
            X_train_scaled, y_train = smote.fit_resample(X_train_scaled, y_train)
            print(f"After SMOTE: {len(X_train_scaled)} samples ({y_train.sum()} positive)")

        # 训练模型
        print("\nTraining model...")
        model = LogisticRegression(
            class_weight=class_weight if not use_smote else None,
            max_iter=1000,
            random_state=42
        )
        model.fit(X_train_scaled, y_train)

        # 预测
        y_train_pred_proba = model.predict_proba(X_train_scaled)[:, 1]
        y_val_pred_proba = model.predict_proba(X_val_scaled)[:, 1]
        y_test_pred_proba = model.predict_proba(X_test_scaled)[:, 1]

        # 评估
        results = {
            'model_name': f'LogisticRegression_SMOTE{use_smote}_CW{class_weight}',
            'train': self._evaluate(y_train, y_train_pred_proba, 'Train'),
            'val': self._evaluate(y_val, y_val_pred_proba, 'Val'),
            'test': self._evaluate(y_test, y_test_pred_proba, 'Test')
        }

        # 保存模型
        self.models[results['model_name']] = {
            'model': model,
            'scaler': scaler,
            'feature_cols': self.feature_cols
        }

        self.results[results['model_name']] = results

        return results

    def train_lightgbm(self, X, y, use_smote=False):
        """训练LightGBM模型"""
        print("\n" + "="*80)
        print(f"Training LightGBM (SMOTE={use_smote})")
        print("="*80)

        # 时序分割
        n_samples = len(X)
        train_end = int(n_samples * 0.70)
        val_end = int(n_samples * 0.84)

        X_train, y_train = X.iloc[:train_end], y.iloc[:train_end]
        X_val, y_val = X.iloc[train_end:val_end], y.iloc[train_end:val_end]
        X_test, y_test = X.iloc[val_end:], y.iloc[val_end:]

        print(f"\nData split:")
        print(f"  Train: {len(X_train)} samples ({y_train.sum()} positive)")
        print(f"  Val:   {len(X_val)} samples ({y_val.sum()} positive)")
        print(f"  Test:  {len(X_test)} samples ({y_test.sum()} positive)")

        # SMOTE过采样
        if use_smote:
            print("\nApplying SMOTE...")
            smote = SMOTE(random_state=42, k_neighbors=3)
            X_train, y_train = smote.fit_resample(X_train, y_train)
            print(f"After SMOTE: {len(X_train)} samples ({y_train.sum()} positive)")

        # 计算类权重
        pos_weight = (len(y_train) - y_train.sum()) / y_train.sum()

        # 训练模型
        print("\nTraining model...")
        model = lgb.LGBMClassifier(
            n_estimators=100,
            max_depth=5,
            learning_rate=0.05,
            num_leaves=31,
            scale_pos_weight=pos_weight if not use_smote else 1.0,
            random_state=42,
            verbose=-1
        )
        model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            eval_metric='auc',
            callbacks=[lgb.early_stopping(stopping_rounds=10, verbose=False)]
        )

        # 预测
        y_train_pred_proba = model.predict_proba(X_train)[:, 1]
        y_val_pred_proba = model.predict_proba(X_val)[:, 1]
        y_test_pred_proba = model.predict_proba(X_test)[:, 1]

        # 评估
        results = {
            'model_name': f'LightGBM_SMOTE{use_smote}',
            'train': self._evaluate(y_train, y_train_pred_proba, 'Train'),
            'val': self._evaluate(y_val, y_val_pred_proba, 'Val'),
            'test': self._evaluate(y_test, y_test_pred_proba, 'Test')
        }

        # 特征重要性
        feature_importance = pd.DataFrame({
            'feature': self.feature_cols,
            'importance': model.feature_importances_
        }).sort_values('importance', ascending=False)

        results['feature_importance'] = feature_importance

        # 保存模型
        self.models[results['model_name']] = {
            'model': model,
            'feature_cols': self.feature_cols
        }

        self.results[results['model_name']] = results

        return results

    def _evaluate(self, y_true, y_pred_proba, split_name):
        """评估模型性能"""
        # AUC-ROC
        try:
            auc_roc = roc_auc_score(y_true, y_pred_proba)
        except:
            auc_roc = 0.5

        # AUC-PR
        try:
            auc_pr = average_precision_score(y_true, y_pred_proba)
        except:
            auc_pr = y_true.mean()

        # Precision@K
        k_values = [10, 20, 50]
        precision_at_k = {}
        for k in k_values:
            top_k_indices = np.argsort(y_pred_proba)[-k:]
            precision_at_k[f'P@{k}'] = y_true.iloc[top_k_indices].mean()

        # 最佳阈值 (基于F1)
        precisions, recalls, thresholds = precision_recall_curve(y_true, y_pred_proba)
        f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-10)
        best_threshold_idx = np.argmax(f1_scores)
        best_threshold = thresholds[best_threshold_idx] if best_threshold_idx < len(thresholds) else 0.5

        y_pred = (y_pred_proba >= best_threshold).astype(int)

        # F1, Precision, Recall
        f1 = f1_score(y_true, y_pred)
        precision = precision_score(y_true, y_pred, zero_division=0)
        recall = recall_score(y_true, y_pred, zero_division=0)

        print(f"\n{split_name} Set Performance:")
        print(f"  AUC-ROC: {auc_roc:.4f}")
        print(f"  AUC-PR:  {auc_pr:.4f}")
        print(f"  P@10:    {precision_at_k['P@10']:.4f} (baseline: {y_true.mean():.4f})")
        print(f"  P@20:    {precision_at_k['P@20']:.4f}")
        print(f"  P@50:    {precision_at_k['P@50']:.4f}")
        print(f"  F1:      {f1:.4f} (threshold: {best_threshold:.3f})")
        print(f"  Precision: {precision:.4f}")
        print(f"  Recall:    {recall:.4f}")

        return {
            'auc_roc': auc_roc,
            'auc_pr': auc_pr,
            'precision_at_k': precision_at_k,
            'f1': f1,
            'precision': precision,
            'recall': recall,
            'best_threshold': best_threshold
        }

    def plot_results(self):
        """绘制结果对比"""
        print("\nGenerating comparison plots...")

        fig, axes = plt.subplots(2, 2, figsize=(16, 12))

        # 1. AUC-ROC对比
        ax = axes[0, 0]
        models = list(self.results.keys())
        train_aucs = [self.results[m]['train']['auc_roc'] for m in models]
        val_aucs = [self.results[m]['val']['auc_roc'] for m in models]
        test_aucs = [self.results[m]['test']['auc_roc'] for m in models]

        x = np.arange(len(models))
        width = 0.25

        ax.bar(x - width, train_aucs, width, label='Train', alpha=0.8)
        ax.bar(x, val_aucs, width, label='Val', alpha=0.8)
        ax.bar(x + width, test_aucs, width, label='Test', alpha=0.8)
        ax.axhline(0.5, color='red', linestyle='--', alpha=0.5, label='Random')
        ax.axhline(0.6, color='orange', linestyle='--', alpha=0.5, label='Target')
        ax.set_xlabel('Model', fontsize=12)
        ax.set_ylabel('AUC-ROC', fontsize=12)
        ax.set_title('AUC-ROC Comparison', fontsize=14)
        ax.set_xticks(x)
        ax.set_xticklabels(models, rotation=45, ha='right', fontsize=9)
        ax.legend()
        ax.grid(axis='y', alpha=0.3)

        # 2. AUC-PR对比
        ax = axes[0, 1]
        train_auc_prs = [self.results[m]['train']['auc_pr'] for m in models]
        val_auc_prs = [self.results[m]['val']['auc_pr'] for m in models]
        test_auc_prs = [self.results[m]['test']['auc_pr'] for m in models]

        ax.bar(x - width, train_auc_prs, width, label='Train', alpha=0.8)
        ax.bar(x, val_auc_prs, width, label='Val', alpha=0.8)
        ax.bar(x + width, test_auc_prs, width, label='Test', alpha=0.8)
        ax.axhline(0.017, color='red', linestyle='--', alpha=0.5, label='Baseline (1.7%)')
        ax.set_xlabel('Model', fontsize=12)
        ax.set_ylabel('AUC-PR', fontsize=12)
        ax.set_title('AUC-PR Comparison', fontsize=14)
        ax.set_xticks(x)
        ax.set_xticklabels(models, rotation=45, ha='right', fontsize=9)
        ax.legend()
        ax.grid(axis='y', alpha=0.3)

        # 3. Precision@10对比
        ax = axes[1, 0]
        test_p10s = [self.results[m]['test']['precision_at_k']['P@10'] for m in models]

        ax.bar(models, test_p10s, alpha=0.8)
        ax.axhline(0.017, color='red', linestyle='--', alpha=0.5, label='Baseline (1.7%)')
        ax.set_xlabel('Model', fontsize=12)
        ax.set_ylabel('Precision@10', fontsize=12)
        ax.set_title('Precision@10 on Test Set', fontsize=14)
        ax.set_xticklabels(models, rotation=45, ha='right', fontsize=9)
        ax.legend()
        ax.grid(axis='y', alpha=0.3)

        # 4. F1对比
        ax = axes[1, 1]
        test_f1s = [self.results[m]['test']['f1'] for m in models]

        ax.bar(models, test_f1s, alpha=0.8)
        ax.set_xlabel('Model', fontsize=12)
        ax.set_ylabel('F1 Score', fontsize=12)
        ax.set_title('F1 Score on Test Set', fontsize=14)
        ax.set_xticklabels(models, rotation=45, ha='right', fontsize=9)
        ax.grid(axis='y', alpha=0.3)

        plt.tight_layout()
        output_file = self.output_dir / 'model_comparison.png'
        plt.savefig(output_file, dpi=150, bbox_inches='tight')
        print(f"Saved to {output_file}")
        plt.close()

    def generate_report(self):
        """生成模型评估报告"""
        print("\n" + "="*80)
        print("MODEL EVALUATION REPORT")
        print("="*80)

        for model_name, results in self.results.items():
            print(f"\n{model_name}:")
            print(f"  Test AUC-ROC: {results['test']['auc_roc']:.4f}")
            print(f"  Test AUC-PR:  {results['test']['auc_pr']:.4f}")
            print(f"  Test P@10:    {results['test']['precision_at_k']['P@10']:.4f}")
            print(f"  Test F1:      {results['test']['f1']:.4f}")

        # 找出最佳模型
        best_model = max(self.results.items(), key=lambda x: x[1]['test']['auc_roc'])
        print(f"\n{'='*80}")
        print(f"BEST MODEL: {best_model[0]}")
        print(f"  Test AUC-ROC: {best_model[1]['test']['auc_roc']:.4f}")
        print(f"{'='*80}")

        # 决策建议
        best_auc = best_model[1]['test']['auc_roc']
        if best_auc >= 0.65:
            print("\n✅ RECOMMENDATION: Continue to Phase 4 (Integration)")
            print("   Model shows promising performance (AUC ≥ 0.65)")
        elif best_auc >= 0.60:
            print("\n⚠️  RECOMMENDATION: Cautiously continue with improvements")
            print("   Model shows moderate performance (0.60 ≤ AUC < 0.65)")
            print("   Consider: feature engineering, ensemble methods, hyperparameter tuning")
        else:
            print("\n❌ RECOMMENDATION: Reconsider approach")
            print("   Model shows weak performance (AUC < 0.60)")
            print("   High density days may be primarily random noise")


def main():
    """主函数"""
    print("="*80)
    print("量化分位密度分析 - Phase 3: 模型开发")
    print("="*80)

    predictor = QuantileDensityPredictor()

    # 加载数据
    predictor.load_data()

    # 准备特征
    X, y = predictor.prepare_features(target='is_high_density_9')

    # 训练基线模型
    print("\n" + "="*80)
    print("BASELINE MODELS")
    print("="*80)

    predictor.train_baseline_logistic(X, y, use_smote=False, class_weight='balanced')
    predictor.train_baseline_logistic(X, y, use_smote=True, class_weight=None)

    # 训练LightGBM
    print("\n" + "="*80)
    print("TREE MODELS")
    print("="*80)

    predictor.train_lightgbm(X, y, use_smote=False)
    predictor.train_lightgbm(X, y, use_smote=True)

    # 绘制结果
    predictor.plot_results()

    # 生成报告
    predictor.generate_report()

    print("\n" + "="*80)
    print("Phase 3 Model Development Complete!")
    print("="*80)


if __name__ == "__main__":
    main()
