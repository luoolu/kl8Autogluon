# 模型训练端优化实验报告

日期: 2026-03-16

## 结果

| 排名 | 配置 | 特征数 | WQL | vs基线 | 训练时间 | 最佳模型 |
|------|------|--------|-----|--------|---------|--------|
| 1 | 03_minimal_features | 2 | -0.1258 | -0.0189 | 490s | DeepAR |
| 2 | 04_tft_context128 | 11 | -0.1258 | -0.0189 | 500s | DeepAR |
| 3 | 05_tft_large | 11 | -0.1126 | -0.0057 | 603s | WeightedEnsemble |
| 4 | 01_baseline | 11 | -0.1068 | - | 698s | TemporalFusionTransformer |
| 5 | 06_time3600 | 11 | -0.1068 | +0.0000 | 652s | TemporalFusionTransformer |
| 6 | 02_enhanced_features | 21 | -0.0966 | +0.0102 | 514s | WeightedEnsemble |
| 7 | 07_enhanced_plus_tft_large | 21 | -0.0498 | +0.0571 | 677s | WeightedEnsemble |
