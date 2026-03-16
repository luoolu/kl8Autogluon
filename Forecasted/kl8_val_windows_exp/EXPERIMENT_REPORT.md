# num_val_windows 全面实验报告

**日期**: 2026-03-16 12:49
**数据**: 1885 期, 20 个时间序列
**AutoGluon推荐**: num_val_windows=3 (20个序列→<100阈值)

## 1. 实验结果对比 (按WQL排序,越大=越好)

| 排名 | 实验 | num_val_windows | refit | WQL | 训练时间 | 最佳模型 |
|------|------|----------------|-------|-----|---------|---------|
| 1 | nvw5_small_dataset | 5 | 1 | -0.1315 | 1231s | DeepAR |
| 2 | nvw5_refit2 | 5 | 2 | -0.1199 | 801s | TemporalFusionTransformer |
| 3 | nvw3_auto_recommend | 3 | 1 | -0.1173 | 682s | TemporalFusionTransformer |
| 4 | nvw5_refit_none | 5 | None | -0.1105 | 307s | TemporalFusionTransformer |
| 5 | nvw2_current | 2 | 1 | -0.1068 | 642s | TemporalFusionTransformer |
| 6 | nvw4 | 4 | 1 | -0.0884 | 1096s | TemporalFusionTransformer |
| 7 | nvw3_refit2 | 3 | 2 | -0.0726 | 557s | TemporalFusionTransformer |
| 8 | best_quality_auto | auto | auto | -0.0726 | 560s | TemporalFusionTransformer |
| 9 | nvw1_baseline | 1 | 1 | -0.0637 | 367s | WeightedEnsemble |

## 失败实验
- **nvw3_refit_full**: 'Chronos2SmallFineTuned_FULL'

## 2. 关键发现

- **当前配置 (nvw=2)**: WQL=-0.1068
- **最佳配置 (nvw1_baseline)**: WQL=-0.0637
- **改进**: +0.0432 (+40.4%)

## 3. Ensemble权重对比

## 4. 特征重要性稳定性

| 特征 | 平均重要性 | 标准差 | 一致方向 |
|------|-----------|--------|---------|
| _consec | 0.0217 | 0.0199 | ✗ |
| _odd_count | 0.0206 | 0.0248 | ✗ |
| _sum | 0.0160 | 0.0189 | ✗ |
| _zone_4 | 0.0144 | 0.0134 | ✗ |
| _sum_diff | 0.0123 | 0.0125 | ✗ |
| _tail_entropy | 0.0098 | 0.0128 | ✗ |
| _zone_2 | 0.0086 | 0.0128 | ✗ |
| _zone_1 | 0.0072 | 0.0114 | ✗ |
| _zone_3 | 0.0037 | 0.0063 | ✗ |
| _day_of_week | 0.0020 | 0.0026 | ✓ |
| _day_gap | -0.0005 | 0.0010 | ✗ |

## 5. 配置审查发现

### 发现的问题:

1. **num_val_windows=2 非最优**: AutoGluon auto推荐值为3 (20个序列<100阈值)
2. **past_covariates利用率低**: 9个past_covariates仅TFT和Chronos2支持
   - SeasonalNaive: ✗ 不支持任何协变量
   - RecursiveTabular: ✗ 不支持past_covariates
   - DirectTabular: ✗ 不支持past_covariates
   - DeepAR: ✗ 不支持past_covariates (仅known+static)
   - **TFT: ✓ 支持past_covariates**
   - **Chronos2: ✓ 支持past_covariates**
   - Chronos2SmallFineTuned: ✓ 支持past_covariates
   - ChronosWithRegressor[bolt_small]: 间接支持(CatBoost回归器)
3. **_tail_entropy和_zone_3为负重要性**: 可能增加噪声
4. **refit_every_n_windows=1**: 当nvw≥3时,每窗口重训练浪费时间
5. **未使用refit_full**: 验证后未用全部数据重训练最终模型
6. **缺少PatchTST/TiDE/DLinear**: 这些模型未在default preset中,可能有贡献
7. **Chronos2 cross_learning默认开启**: 20个序列联合预测,可能有正面效果
8. **best_quality preset**: 仅比high_quality多了auto num_val_windows和auto refit

### 建议:

1. 根据实验结果选择最优num_val_windows
2. 考虑移除负重要性特征(_tail_entropy, _zone_3)
3. 当num_val_windows≥3时使用refit_every_n_windows=2节省时间
4. 启用refit_full=True用全部数据训练最终模型