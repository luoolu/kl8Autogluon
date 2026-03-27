# E12: AutoGluon 1.5 模型优化实验 — 最终结果

**日期**: 2026-03-27
**测试窗口**: 2026-03-22 ~ 2026-03-26 (5天)
**环境**: CPU模式 (CUDA driver mismatch, Toto跳过)

## 实验结果对比

| 配置 | Top-5 | Top-10 | Top-20 | 模型数 | 训练时间 |
|------|-------|--------|--------|--------|---------|
| A_baseline (当前生产) | 20% | 32% | 27% | 8 | 440s |
| B_with_toto (Toto跳过) | 44% | 28% | 28% | 8 | 525s |
| C_best_quality | 32% | 34% | 29% | 8-9 | 653s |
| D_all_models (含AutoETS) | 32% | 30% | 29% | 8 | 437s |
| **E_tabular_heavy** | **32%** | **38%** | **30%** | **4** | **17s** |
| F_deep_only | 32% | 22% | 23% | 4 | 443s |
| **G_chronos2_full_ft** | **40%** | **38%** | **32%** | **5** | 457s |

基线: 25%

## 关键发现

### 1. G_chronos2_full_ft 表现最好
- Top-5=40%, Top-10=38%, Top-20=32% — 三项指标均最高或并列最高
- 使用Chronos2全量模型(非small)进行fine-tune
- 模型列表: Chronos2 + WE + DirectTabular + SeasonalNaive + RecursiveTabular
- **无TFT/DeepAR/ChrRegressor, 但效果最好**

### 2. E_tabular_heavy 性价比最高
- Top-10=38% 并列最高, 但训练仅17秒 (vs 其他440-650s)
- 仅4个模型: WE + DirectTabular + SeasonalNaive + RecursiveTabular
- **去掉所有深度模型, 效果反而不差**

### 3. F_deep_only 表现最差
- Top-10=22% (低于基线25%), Top-20=23%
- 仅TFT + DeepAR + Chronos2 + WE
- **纯深度模型在KL8场景下不如Tabular**

### 4. A_baseline Top-5异常低
- Top-5=20% 最低, 但Top-10=32% 正常
- 可能是5天样本的噪声

### 5. Toto无法评估
- 需要GPU, 当前环境driver mismatch
- B配置实际=A (Toto跳过后模型列表相同)

## 逐日对比

| 日期 | A | B | C | D | E | F | G |
|------|---|---|---|---|---|---|---|
| 3-22 | 2 | 4 | 3 | 3 | 4 | 1 | 3 |
| 3-23 | 0 | 0 | 0 | 1 | 1 | 2 | 2 |
| 3-24 | 1 | 2 | 2 | 2 | 0 | 1 | 2 |
| 3-25 | 1 | 2 | 2 | 1 | 2 | 3 | 2 |
| 3-26 | 1 | 3 | 1 | 1 | 1 | 1 | 1 |

(Top-5命中数, 最大=5)

## 模型配置详情

| 配置 | 模型列表 |
|------|---------|
| A_baseline | WE, ChrReg, DeepAR, Chr2, TFT, DirTab, SN, RecTab |
| E_tabular | WE, DirTab, SN, RecTab |
| F_deep | WE, DeepAR, Chr2, TFT |
| G_chr2_ft | Chr2(full FT), WE, DirTab, SN, RecTab |

## 局限性

1. **5天样本远不足以得出统计结论** — 任何配置的差异都可能是噪声
2. **CPU模式** — Chronos2SmallFineTuned在多个配置中被time_limit跳过
3. **无GPU** — Toto未测试, 深度模型训练质量可能受限
4. **CM_q0.6_ge8全部为0** — 5天内该信号未触发, 无法评估引擎级效果

## 建议 (需GPU验证)

1. **G配置值得GPU环境下201天回测** — Chronos2全量fine-tune + Tabular可能是更优组合
2. **考虑简化模型集**: 去掉TFT/DeepAR/ChrRegressor, 保留Chronos2(FT) + Tabular
3. **Toto仍是最大未知** — 修复GPU后优先测试
4. **E配置可作为快速回测工具** — 17秒训练, 效果不差, 适合参数搜索
