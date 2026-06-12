# 方法命中率统计 — 2026-06-03

**评估天数**: 141 | **有效方法**: 455 | **已剔除**: 35 | **基线**: 25%

> ⚠️ **可达性说明 (E100, 141天回测)**: KL8 每号≈i.i.d. Bernoulli(0.25), size-20 池期望命中 5.0; 历史最佳方法均值 ~6.5/20 (33%), 单日 max 8-9. **size-20 稳定命中 10-12 不可达** (结构上限). 目标1(大池冲命中数)见下方 size-30/35 共识池 (mean≈7.8/9.1, max 10/12); 目标2(选k中k全中)属彩票级长尾(0/9 回测). 推荐按 bootstrap 95%CI 下界排序, 而非单点命中率.

---


## 🎯 今日推荐 Top-3 (可靠性优先: CI下界 > 基线)

**#1 xLSTM_h256_w10**  [✅可靠]
- 命中率=28.9% | 95%CI[25.4%, 32.9%] | t=+2.0 | 历史14天
- 号码(20): `5, 7, 8, 11, 12, 13, 20, 26, 32, 35, 41, 46, 47, 54, 57, 58, 59, 63, 69, 78`

**#2 DensityOpt_lstm_blk10_sel28_overdue7_35**  [✅可靠]
- 命中率=26.9% | 95%CI[25.3%, 28.6%] | t=+2.2 | 历史14天
- 号码(35): `3, 5, 6, 8, 11, 13, 14, 20, 21, 25, 29, 32, 33, 36, 37, 38, 39, 41, 42, 43, 44, 45, 46, 47, 51, 55, 57, 59, 60, 61, 64, 65, 67, 74, 80`

**#3 AG_Chronos2_q0.4**  [✅可靠]
- 命中率=26.6% | 95%CI[25.2%, 27.9%] | t=+2.2 | 历史141天
- 号码(20): `2, 6, 9, 13, 17, 21, 25, 29, 33, 36, 40, 44, 48, 52, 56, 61, 65, 69, 73, 78`

> 选择逻辑: 先选 bootstrap 95%CI 下界 > 25% 的 reliable+ 方法, 其次 tentative+ (命中率>27%但历史<8天), 剔除 dead 与昨日反转回避. 三注已强制去相关(跨类别+池差异).


## 🎫 多注 max-of-3 (冲命中数最优实战打法)

| 注 | 方法 | 号码(20) |
|---|------|----------|
| P1 | xLSTM_h256_w10 | 5, 7, 8, 11, 12, 13, 20, 26, 32, 35, 41, 46, 47, 54, 57, 58, 59, 63, 69, 78 |
| P2 | LSTM_h64_w7 | 2, 5, 7, 9, 11, 12, 13, 15, 18, 27, 34, 52, 53, 54, 56, 59, 63, 64, 71, 73 |
| P3 | LSTM_cov_h128_w30 | 2, 5, 7, 9, 12, 15, 16, 27, 28, 34, 44, 52, 53, 54, 56, 59, 63, 64, 71, 73 |

**3注并集 (35号)** — 扫雷, 回测均值≈10命中(max 12):
- `2, 5, 7, 8, 9, 11, 12, 13, 15, 16, 18, 20, 26, 27, 28, 32, 34, 35, 41, 44, 46, 47, 52, 53, 54, 56, 57, 58, 59, 63, 64, 69, 71, 73, 78`

> best-of-3≈6.9/20 (P≥8≈22%, max 8); 3注并集~36号≈10命中(max 12). 单池命中率不变(~32%), 但多注取最好的一注/并集能稳定提升**命中数** — 这是 size-20 上限下唯一可行的'更多命中'路径.


## 🎯 目标1 — 大池冲命中数 (共识 top-N)

**size-30** (回测 mean≈7.8, max 10):
- `2, 5, 7, 9, 12, 13, 15, 18, 21, 25, 27, 34, 39, 43, 44, 50, 52, 53, 54, 55, 56, 59, 61, 63, 64, 68, 71, 73, 77, 79`

**size-35** (回测 mean≈9.1, max 12):
- `2, 5, 7, 9, 12, 13, 14, 15, 16, 18, 21, 25, 27, 34, 36, 39, 41, 43, 44, 50, 52, 53, 54, 55, 56, 57, 59, 61, 63, 64, 68, 71, 73, 77, 79`

> ⚠️ 命中 15/30 在 9 天回测里**从未出现** (上限 ~10/30, ~12/35). 大池只提升命中**数**, 不提升命中**率**; 期望 ≈ size×33%.


## 🎰 目标2 — 小池全中 选k中k (高置信核)

| 选k | 共识高置信核 | overdue 备选 |
|---|---|---|
| 选7 | 5, 12, 27, 53, 54, 63, 71 | 5, 25, 43, 46, 55, 58, 80 |
| 选8 | 5, 12, 27, 53, 54, 59, 63, 71 | 5, 25, 32, 43, 46, 55, 58, 80 |
| 选9 | 5, 7, 12, 27, 53, 54, 59, 63, 71 | 5, 25, 27, 32, 43, 46, 55, 58, 80 |
| 选10 | 5, 7, 12, 15, 27, 53, 54, 59, 63, 71 | 5, 25, 27, 29, 32, 43, 46, 55, 58, 80 |

> ⚠️ **全中是彩票级长尾**: 随机 选7中7≈1/41000, 选10中10≈1/8.9M; 9 天回测 0 次全中. 此核为'最可能全中'的押注号, **非可达目标**. 理性当娱乐, 勿加注.


## 🔗 Top组合 (追求更高命中数)

**组合方法**: h256_w10 + lstm_blk10_sel28_overdue7_35

**并集 (44号)** — 命中数最大化:
- `3, 5, 6, 7, 8, 11, 12, 13, 14, 20, 21, 25, 26, 29, 32, 33, 35, 36, 37, 38, 39, 41, 42, 43, 44, 45, 46, 47, 51, 54, 55, 57, 58, 59, 60, 61, 63, 64, 65, 67, 69, 74, 78, 80`

**交集 (11号)** — 密度最高:
- `5, 8, 11, 13, 20, 32, 41, 46, 47, 57, 59`

**三方并集 (52号)**:
- `2, 3, 5, 6, 7, 8, 9, 11, 12, 13, 14, 17, 20, 21, 25, 26, 29, 32, 33, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 51, 52, 54, 55, 56, 57, 58, 59, 60, 61, 63, 64, 65, 67, 69, 73, 74, 78, 80`

## ⚡ 今日提醒

- **📈 15个方法近期上升趋势**
  - xLSTM_h128_w15, xLSTM_h64_w60, xLSTM_h256_w40, AG_TemporalFusionTransformer_q0.4, xLSTM_h256_w7
- **📉 73个方法近期下降**
  - DensityOpt_lstm_core17_cold5_22, DensityOpt_lstm_recent10_core17_cold5_22, LSTM_cov_h128_w40, DensityOpt_lstm_h256w50_core15_cold5, LSTM_cov_h256_w5
- **⭐ 2个方法≥50%天命中率>35%**
  - xLSTM_cov_h96_w20cov, LSTM_cov_h192_w20
- **🔄 反转回避: 昨天Top 20个方法(≥35%)今天大概率回落**
  - AG_Chronos2SmallFineTuned_qmean, AG_Chronos2SmallFineTuned_q0.5, AG_DirectTabular_q0.3, AG_DirectTabular_q0.8, xLSTM_h64_w7


## ⭐ 高命中方法追踪 (45+/50+) 与次日表现

> **诚实头条**: 所有方法在任意 45+ 命中日之后, **次日平均命中率 = 23.4%** (n=314 次) — 紧贴 25% 基线。45+/50+ 是孤立尖峰, **不预测明天** (E106/E107: 当日赢家每日重排, lag-k 自相关≈0)。下表用于识别'多次高命中但次日回落'的方法, 避免追昨日运气。

### 多次 45+ 命中的方法 (按次数排序)

| 方法 | 类别 | 45+次 | 50+次 | 次日均命中 | 次日n | 历史均 | CI下界 | 天数 | 判定 |
|------|------|------:|------:|------:|------:|------:|------:|----:|------|
| AG_DirectTabular_q0.1 | AG | 6 | 3 | 29.2% | 6 | 25.5% | 24.0% | 141 | 🎲 尖峰(次日回落) |
| AG_TemporalFusionTransformer_q0.9 | AG | 5 | 2 | 30.0% | 5 | 23.9% | 22.4% | 140 | 🎲 尖峰(次日回落) |
| AG_TemporalFusionTransformer_q0.5 | AG | 5 | 2 | 24.0% | 5 | 24.2% | 22.6% | 140 | 🎲 尖峰(次日回落) |
| AG_TemporalFusionTransformer_qmean | AG | 5 | 2 | 24.0% | 5 | 24.2% | 22.6% | 140 | 🎲 尖峰(次日回落) |
| AG_ChronosWithRegressor[bolt_small]_q0 | AG | 5 | 1 | 31.0% | 5 | 25.1% | 23.8% | 141 | 🎲 尖峰(次日回落) |
| AG_TemporalFusionTransformer_q0.6 | AG | 5 | 1 | 26.0% | 5 | 25.6% | 24.3% | 140 | 🎲 尖峰(次日回落) |
| AG_Chronos2SmallFineTuned_q0.7 | AG | 5 | 1 | 25.0% | 5 | 25.3% | 23.9% | 140 | 🎲 尖峰(次日回落) |
| AG_DirectTabular_q0.3 | AG | 5 | 0 | 30.0% | 4 | 26.3% | 24.8% | 141 | 🎲 尖峰(次日回落) |
| AG_Chronos2SmallFineTuned_q0.5 | AG | 5 | 0 | 26.2% | 4 | 25.4% | 24.1% | 140 | 🎲 尖峰(次日回落) |
| AG_Chronos2SmallFineTuned_qmean | AG | 5 | 0 | 26.2% | 4 | 25.4% | 24.1% | 140 | 🎲 尖峰(次日回落) |
| AG_ChronosWithRegressor[bolt_small]_q0 | AG | 5 | 0 | 23.0% | 5 | 24.3% | 22.8% | 141 | 🎲 尖峰(次日回落) |
| AG_DeepAR_q0.2 | AG | 5 | 0 | 23.0% | 5 | 24.7% | 23.2% | 140 | 🎲 尖峰(次日回落) |
| AG_WeightedEnsemble_q0.8 | AG | 4 | 3 | 25.0% | 4 | 25.1% | 23.7% | 141 | 🎲 尖峰(次日回落) |
| AG_Chronos2_q0.8 | AG | 4 | 1 | 31.2% | 4 | 26.4% | 25.0% | 141 | 🎲 尖峰(次日回落) |
| AG_ChronosWithRegressor[bolt_small]_q0 | AG | 4 | 1 | 28.7% | 4 | 25.6% | 24.3% | 141 | 🎲 尖峰(次日回落) |
| AG_DirectTabular_q0.2 | AG | 4 | 1 | 28.7% | 4 | 25.4% | 24.0% | 141 | 🎲 尖峰(次日回落) |
| AG_Chronos2SmallFineTuned_q0.3 | AG | 4 | 1 | 22.5% | 4 | 24.8% | 23.4% | 140 | 🎲 尖峰(次日回落) |
| AG_WeightedEnsemble_q0.3 | AG | 4 | 1 | 20.0% | 4 | 24.3% | 22.9% | 141 | 🎲 尖峰(次日回落) |
| AG_Chronos2SmallFineTuned_q0.1 | AG | 4 | 0 | 30.0% | 4 | 26.1% | 24.7% | 140 | 🎲 尖峰(次日回落) |
| AG_RecursiveTabular_q0.4 | AG | 4 | 0 | 30.0% | 4 | 24.4% | 23.2% | 141 | 🎲 尖峰(次日回落) |
| AG_SeasonalNaive_q0.4 | AG | 4 | 0 | 27.5% | 4 | 24.1% | 22.8% | 141 | 🎲 尖峰(次日回落) |
| AG_TemporalFusionTransformer_q0.1 | AG | 4 | 0 | 25.0% | 4 | 23.6% | 22.3% | 140 | 🎲 尖峰(次日回落) |
| AG_WeightedEnsemble_q0.2 | AG | 4 | 0 | 23.8% | 4 | 24.0% | 22.7% | 141 | 🎲 尖峰(次日回落) |
| AG_Chronos2_q0.6 | AG | 3 | 2 | 26.7% | 3 | 26.2% | 25.0% | 141 | 🎲 尖峰(次日回落) |
| AG_Chronos2SmallFineTuned_q0.9 | AG | 3 | 2 | 21.7% | 3 | 25.6% | 24.2% | 140 | 🎲 尖峰(次日回落) |

### 🗑️ 建议忽略 (长期低命中, n≥20 且 CI 上界 ≤ 25%): 35 个

| 方法 | 类别 | 历史均命中 | CI上界 | 天数 | 原因 |
|------|------|------:|------:|----:|------|
| E97_ranked_seeds | E97 | 0.0% | 0.0% | 14 | dead (机制退化/统计性低于随机) |
| AG_SeasonalNaive_q0.1 | AG | 20.3% | 21.8% | 141 | dead (机制退化/统计性低于随机) |
| Sparse_NPTS_s20 | Sparse | 20.7% | 24.6% | 14 | dead (机制退化/统计性低于随机) |
| DensityOpt_sparse_npts_only_25 | DensityOpt | 20.9% | 24.2% | 14 | dead (机制退化/统计性低于随机) |
| AG_SeasonalNaive_q0.9 | AG | 21.0% | 22.4% | 141 | dead (机制退化/统计性低于随机) |
| DensityOpt_sparse_npts_only_20 | DensityOpt | 21.1% | 25.0% | 14 | dead (机制退化/统计性低于随机) |
| Sparse_NPTS_s40 | Sparse | 21.1% | 25.0% | 14 | dead (机制退化/统计性低于随机) |
| AG_DirectTabular_q0.9 | AG | 21.4% | 22.6% | 141 | dead (机制退化/统计性低于随机) |
| AG_RecursiveTabular_q0.1 | AG | 21.7% | 23.1% | 141 | dead (机制退化/统计性低于随机) |
| DensityOpt_nf_deepar_only_20 | DensityOpt | 21.8% | 23.9% | 14 | dead (机制退化/统计性低于随机) |
| NF_DeepAR_Bernoulli | NF | 21.8% | 23.9% | 14 | dead (机制退化/统计性低于随机) |
| Sparse_Theta_s10 | Sparse | 22.1% | 26.8% | 14 | dead (机制退化/统计性低于随机) |
| AG_DeepAR_q0.9 | AG | 22.2% | 23.5% | 140 | dead (机制退化/统计性低于随机) |
| AG_SeasonalNaive_q0.2 | AG | 22.2% | 23.5% | 141 | dead (机制退化/统计性低于随机) |
| AG_RecursiveTabular_q0.9 | AG | 22.2% | 23.6% | 141 | dead (机制退化/统计性低于随机) |
| AG_RecursiveTabular_q0.2 | AG | 22.4% | 23.8% | 141 | dead (机制退化/统计性低于随机) |
| AG_SeasonalNaive_q0.8 | AG | 22.5% | 23.8% | 141 | dead (机制退化/统计性低于随机) |
| DensityOpt_lstm_freq_sel25_a05 | DensityOpt | 22.9% | 26.6% | 14 | dead (机制退化/统计性低于随机) |
| DensityOpt_lstm_freq_sel25_a10 | DensityOpt | 22.9% | 26.6% | 14 | dead (机制退化/统计性低于随机) |
| DensityOpt_recency_d080_pure_20 | DensityOpt | 22.9% | 27.5% | 14 | dead (机制退化/统计性低于随机) |
| DensityOpt_recency_d095_pure_20 | DensityOpt | 22.9% | 27.9% | 14 | dead (机制退化/统计性低于随机) |
| Sparse_ETS_s20 | Sparse | 22.9% | 28.6% | 14 | dead (机制退化/统计性低于随机) |
| Sparse_Theta_s20 | Sparse | 22.9% | 28.6% | 14 | dead (机制退化/统计性低于随机) |
| Sparse_Theta_s40 | Sparse | 22.9% | 27.5% | 14 | dead (机制退化/统计性低于随机) |
| AG_SeasonalNaive_q0.7 | AG | 23.0% | 24.3% | 141 | dead (机制退化/统计性低于随机) |

## 🏆 命中率 Top-30 (已剔除 dead 方法)

| # | 方法 | 类别 | 天数 | 命中率 | 95%CI | 可靠性 | 最高 | 趋势 | 近期 |
|---|------|------|------|--------|-------|------|------|------|------|
| 1 | DensityOpt_lstm_core17_cold5_22 | DensityOpt | 14 | **29.2%** | [24%,34%] | 🟡tentative+ | 10 | 📉 | 3/5/6 |
| 2 | DensityOpt_lstm_recent10_core17_cold5_ | DensityOpt | 14 | **29.2%** | [24%,34%] | 🟡tentative+ | 10 | 📉 | 3/5/6 |
| 3 | xLSTM_h256_w10 | xLSTM | 14 | **28.9%** | [25%,33%] | ✅reliable+ | 9 | → | 6/6/4 |
| 4 | LSTM_cov_h128_w40 | LSTM | 14 | **28.9%** | [24%,34%] | 🟡tentative+ | 10 | 📉 | 2/6/6 |
| 5 | DensityOpt_lstm_h256w50_core15_cold5 | DensityOpt | 14 | **28.9%** | [24%,34%] | 🟡tentative+ | 8 | 📉 | 3/4/6 |
| 6 | xLSTM_h128_w15 | xLSTM | 14 | **28.6%** | [24%,33%] | 🟡tentative+ | 10 | 📈 | 4/10/7 |
| 7 | LSTM_cov_h256_w5 | LSTM | 14 | **28.6%** | [23%,34%] | 🟡tentative+ | 10 | 📉 | 2/6/6 |
| 8 | DensityOpt_lstm_core15_cold5_vote20 | DensityOpt | 14 | **28.6%** | [24%,33%] | 🟡tentative+ | 8 | 📉 | 3/4/6 |
| 9 | DensityOpt_joint_core17_cold5_22 | DensityOpt | 14 | **27.9%** | [23%,32%] | 🟡tentative+ | 9 | 📉 | 3/7/6 |
| 10 | xLSTM_cov_h96_w20cov | xLSTM | 14 | **27.9%** | [22%,33%] | 🟡tentative+ | 8 | 📉 | 4/5/3 |
| 11 | xLSTM_cov_h128_w10cov | xLSTM | 14 | **27.9%** | [24%,32%] | 🟡tentative+ | 9 | → | 5/7/6 |
| 12 | LSTM_h256_w30 | LSTM | 15 | **27.7%** | [24%,32%] | 🟡tentative+ | 8 | → | 3/7/5 |
| 13 | LSTM_h128_w15 | LSTM | 15 | **27.7%** | [23%,31%] | 🟡tentative+ | 8 | → | 4/6/6 |
| 14 | LSTM_h64_w7 | LSTM | 14 | **27.5%** | [24%,31%] | 🟡tentative+ | 7 | → | 3/6/6 |
| 15 | xLSTM_h64_w60 | xLSTM | 14 | **27.5%** | [21%,34%] | 🟡tentative+ | 10 | 📈 | 8/9/4 |
| 16 | xLSTM_h256_w60 | xLSTM | 14 | **27.5%** | [23%,32%] | 🟡tentative+ | 8 | → | 4/7/5 |
| 17 | LSTM_cov_h64_w5 | LSTM | 14 | **27.5%** | [24%,31%] | 🟡tentative+ | 7 | → | 3/7/5 |
| 18 | LSTM_cov_h128_w5 | LSTM | 14 | **27.5%** | [24%,31%] | 🟡tentative+ | 9 | 📉 | 4/5/5 |
| 19 | xLSTM_cov_h128_w5cov | xLSTM | 14 | **27.5%** | [24%,31%] | 🟡tentative+ | 9 | → | 6/5/5 |
| 20 | xLSTM_cov_h128_w60cov | xLSTM | 14 | **27.5%** | [24%,32%] | 🟡tentative+ | 8 | → | 4/6/6 |
| 21 | DensityOpt_lstm_staple_b15_sel16_overd | DensityOpt | 14 | **27.5%** | [22%,32%] | 🟡tentative+ | 9 | 📉 | 3/8/3 |
| 22 | DensityOpt_lstm_core17_overdue5_22 | DensityOpt | 14 | **27.3%** | [23%,31%] | 🟡tentative+ | 9 | 📉 | 3/4/7 |
| 23 | LSTM_h128_w5 | LSTM | 14 | **27.1%** | [23%,31%] | 🟡tentative+ | 8 | 📉 | 3/5/6 |
| 24 | LSTM_h128_w12 | LSTM | 14 | **27.1%** | [23%,31%] | 🟡tentative+ | 7 | → | 2/7/7 |
| 25 | xLSTM_h64_w7 | xLSTM | 14 | **27.1%** | [22%,32%] | 🟡tentative+ | 9 | → | 6/2/9 |
| 26 | xLSTM_h128_w20 | xLSTM | 14 | **27.1%** | [22%,32%] | 🟡tentative+ | 9 | → | 3/5/7 |
| 27 | xLSTM_h256_w30 | xLSTM | 14 | **27.1%** | [23%,31%] | 🟡tentative+ | 8 | → | 5/5/5 |
| 28 | LSTM_cov_h128_w30 | LSTM | 14 | **27.1%** | [24%,30%] | 🟡tentative+ | 7 | 📉 | 4/5/5 |
| 29 | LSTM_cov_h192_w20 | LSTM | 14 | **27.1%** | [22%,32%] | 🟡tentative+ | 8 | → | 3/7/7 |
| 30 | LSTM_cov_h256_w3 | LSTM | 14 | **27.1%** | [22%,32%] | 🟡tentative+ | 8 | → | 3/8/4 |

## 📊 各类别最佳方法

- **AG**: AG_DynamicOptimizedTheta_q0.3 — 26.8% (均5.4/20, max=9, 趋势↓)
- **LSTM**: LSTM_cov_h128_w40 — 28.9% (均5.8/20, max=10, 趋势↓)
- **LSTM**: LSTM_cov_h128_w40 — 28.9% (均5.8/20, max=10, 趋势↓)
- **xLSTM**: xLSTM_h256_w10 — 28.9% (均5.8/20, max=9, 趋势↓)
- **NF**: NF_PatchTST_MAE — 23.2% (均4.6/20, max=9, 趋势→)
- **DensityOpt**: DensityOpt_lstm_core17_cold5_22 — 29.2% (均6.4/22, max=10, 趋势↓)

## 🗑️ 已剔除方法 (35个, 不进入排名/推荐)

| 方法 | 命中率 | 天数 | CI上界 | 剔除原因 |
|------|--------|------|--------|----------|
| E97_ranked_seeds | 0.0% | 14 | 0.0% | mechanism-degenerate |
| AG_SeasonalNaive_q0.1 | 20.3% | 141 | 21.8% | statistically-dead (n=141, CI_hi=0.218<0.25) |
| Sparse_NPTS_s20 | 20.7% | 14 | 24.6% | mechanism-degenerate |
| DensityOpt_sparse_npts_only_25 | 20.9% | 14 | 24.2% | mechanism-degenerate |
| AG_SeasonalNaive_q0.9 | 21.0% | 141 | 22.4% | statistically-dead (n=141, CI_hi=0.224<0.25) |
| Sparse_NPTS_s40 | 21.1% | 14 | 25.0% | mechanism-degenerate |
| DensityOpt_sparse_npts_only_20 | 21.1% | 14 | 25.0% | mechanism-degenerate |
| AG_DirectTabular_q0.9 | 21.4% | 141 | 22.6% | statistically-dead (n=141, CI_hi=0.226<0.25) |
| AG_RecursiveTabular_q0.1 | 21.7% | 141 | 23.1% | statistically-dead (n=141, CI_hi=0.230<0.25) |
| NF_DeepAR_Bernoulli | 21.8% | 14 | 23.9% | mechanism-degenerate |
| DensityOpt_nf_deepar_only_20 | 21.8% | 14 | 23.9% | mechanism-degenerate |
| Sparse_Theta_s10 | 22.1% | 14 | 26.8% | mechanism-degenerate |
| AG_DeepAR_q0.9 | 22.2% | 140 | 23.5% | statistically-dead (n=140, CI_hi=0.235<0.25) |
| AG_SeasonalNaive_q0.2 | 22.2% | 141 | 23.5% | statistically-dead (n=141, CI_hi=0.235<0.25) |
| AG_RecursiveTabular_q0.9 | 22.2% | 141 | 23.6% | statistically-dead (n=141, CI_hi=0.237<0.25) |
| AG_RecursiveTabular_q0.2 | 22.4% | 141 | 23.8% | statistically-dead (n=141, CI_hi=0.238<0.25) |
| AG_SeasonalNaive_q0.8 | 22.5% | 141 | 23.8% | statistically-dead (n=141, CI_hi=0.238<0.25) |
| Sparse_Theta_s20 | 22.9% | 14 | 28.6% | mechanism-degenerate |
| Sparse_Theta_s40 | 22.9% | 14 | 27.5% | mechanism-degenerate |
| Sparse_ETS_s20 | 22.9% | 14 | 28.6% | mechanism-degenerate |
| DensityOpt_lstm_freq_sel25_a05 | 22.9% | 14 | 26.6% | mechanism-degenerate |
| DensityOpt_lstm_freq_sel25_a10 | 22.9% | 14 | 26.6% | mechanism-degenerate |
| DensityOpt_recency_d095_pure_20 | 22.9% | 14 | 27.9% | mechanism-degenerate |
| DensityOpt_recency_d080_pure_20 | 22.9% | 14 | 27.5% | mechanism-degenerate |
| AG_SeasonalNaive_q0.7 | 23.0% | 141 | 24.3% | statistically-dead (n=141, CI_hi=0.243<0.25) |
| AG_DirectTabular_q0.8 | 23.2% | 141 | 24.6% | statistically-dead (n=141, CI_hi=0.246<0.25) |
| AG_RecursiveTabular_q0.7 | 23.2% | 141 | 24.6% | statistically-dead (n=141, CI_hi=0.246<0.25) |
| AG_WeightedEnsemble_q0.9 | 23.2% | 141 | 24.7% | statistically-dead (n=141, CI_hi=0.247<0.25) |
| AG_RecursiveTabular_q0.8 | 23.3% | 141 | 24.7% | statistically-dead (n=141, CI_hi=0.247<0.25) |
| AG_RecursiveTabular_q0.6 | 23.3% | 141 | 24.5% | statistically-dead (n=141, CI_hi=0.245<0.25) |
| AG_RecursiveTabular_q0.3 | 23.3% | 141 | 24.8% | statistically-dead (n=141, CI_hi=0.248<0.25) |
| AG_Chronos2_qmean | 23.4% | 141 | 24.8% | statistically-dead (n=141, CI_hi=0.248<0.25) |
| AG_Chronos2_q0.5 | 23.4% | 141 | 24.8% | statistically-dead (n=141, CI_hi=0.248<0.25) |
| AG_Chronos2_q0.1 | 23.5% | 141 | 25.0% | statistically-dead (n=141, CI_hi=0.250<0.25) |
| AG_SeasonalNaive_q0.6 | 23.8% | 141 | 25.0% | statistically-dead (n=141, CI_hi=0.250<0.25) |

## 🔗 组合建议

以下方法命中率高且来自不同类别，适合组合使用:

- **DensityOpt_lstm_core17_cold5_22** (DensityOpt) — 29.2%
- **xLSTM_h256_w10** (xLSTM) — 28.9%
- **LSTM_cov_h128_w40** (LSTM) — 28.9%

## 📐 Sharpe稳定性 Top-10 (均值高+波动小)

| # | 方法 | Sharpe | 均值 | 标准差 |
|---|------|--------|------|--------|
| 1 | xLSTM_h256_w10 | 0.2537 | 28.9% | 7.1% |
| 2 | DensityOpt_lstm_blk10_sel28_overdue7_35 | 0.2534 | 26.9% | 3.2% |
| 3 | xLSTM_cov_h256_w12cov | 0.2509 | 27.1% | 4.1% |
| 4 | DensityOpt_lstm_blk14_sel25_overdue7_32 | 0.2495 | 26.8% | 3.7% |
| 5 | DensityOpt_lstm_blk14_sel28_overdue7_35 | 0.2490 | 26.7% | 3.7% |
| 6 | DensityOpt_lstm_blk10_sel25_overdue7_32 | 0.2460 | 26.3% | 3.5% |
| 7 | DensityOpt_lstm_core17_cold5_22 | 0.2446 | 29.2% | 9.5% |
| 8 | DensityOpt_lstm_recent10_core17_cold5_22 | 0.2446 | 29.2% | 9.5% |
| 9 | LSTM_h64_w7 | 0.2440 | 27.5% | 6.2% |
| 10 | DensityOpt_lstm_h256w50_core15_cold5 | 0.2438 | 28.9% | 9.1% |

> Sharpe = 均值 - 0.5×标准差. 越高=越稳定可靠.

## 🔄 反转效应 (前一天Top→第二天平均回落20pp)


**今日回避** (昨天≥35%命中, 今天大概率回落):
- ~~AG_Chronos2SmallFineTuned_qmean~~ (昨45%)
- ~~AG_Chronos2SmallFineTuned_q0.5~~ (昨45%)
- ~~AG_DirectTabular_q0.3~~ (昨45%)
- ~~AG_DirectTabular_q0.8~~ (昨45%)
- ~~xLSTM_h64_w7~~ (昨45%)
- ~~AG_ChronosWithRegressor[bolt_small]_qmean~~ (昨40%)
- ~~AG_ChronosWithRegressor[bolt_small]_q0.5~~ (昨40%)
- ~~xLSTM_cov_h128_w15cov~~ (昨40%)