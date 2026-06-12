# 方法命中率统计 — 2026-06-04

**评估天数**: 142 | **有效方法**: 456 | **已剔除**: 34 | **基线**: 25%

> ⚠️ **可达性说明 (E100, 142天回测)**: KL8 每号≈i.i.d. Bernoulli(0.25), size-20 池期望命中 5.0; 历史最佳方法均值 ~6.5/20 (33%), 单日 max 8-9. **size-20 稳定命中 10-12 不可达** (结构上限). 目标1(大池冲命中数)见下方 size-30/35 共识池 (mean≈7.8/9.1, max 10/12); 目标2(选k中k全中)属彩票级长尾(0/9 回测). 推荐按 bootstrap 95%CI 下界排序, 而非单点命中率.

---


## 🎯 今日推荐 Top-3 (可靠性优先: CI下界 > 基线)

**#1 AG_Chronos2_q0.4**  [✅可靠]
- 命中率=26.5% | 95%CI[25.1%, 27.9%] | t=+2.1 | 历史142天
- 号码(20): `2, 6, 9, 13, 17, 21, 25, 28, 32, 36, 40, 44, 48, 52, 56, 60, 64, 69, 73, 77`

**#2 DensityOpt_lstm_core17_cold5_22**  [🟡待验]
- 命中率=29.7% | 95%CI[24.9%, 34.5%] | t=+1.9 | 历史15天
- 号码(22): `2, 5, 7, 9, 12, 13, 21, 25, 27, 34, 50, 52, 53, 54, 55, 59, 63, 64, 68, 71, 77, 79`

**#3 xLSTM_h128_w15**  [🟡待验]
- 命中率=28.3% | 95%CI[24.3%, 33.3%] | t=+1.5 | 历史15天
- 号码(20): `3, 5, 6, 7, 8, 12, 13, 21, 22, 43, 45, 49, 50, 54, 59, 60, 62, 63, 65, 79`

> 选择逻辑: 先选 bootstrap 95%CI 下界 > 25% 的 reliable+ 方法, 其次 tentative+ (命中率>27%但历史<8天), 剔除 dead 与昨日反转回避. 三注已强制去相关(跨类别+池差异).


## 🎫 多注 max-of-3 (冲命中数最优实战打法)

| 注 | 方法 | 号码(20) |
|---|------|----------|
| P1 | DensityOpt_lstm_h256w50_core15_c | 2, 5, 9, 12, 13, 21, 25, 27, 34, 52, 53, 54, 55, 59, 63, 64, 68, 71, 77, 79 |
| P2 | xLSTM_h128_w15 | 3, 5, 6, 7, 8, 12, 13, 21, 22, 43, 45, 49, 50, 54, 59, 60, 62, 63, 65, 79 |
| P3 | xLSTM_h256_w10 | 3, 4, 5, 6, 10, 15, 16, 21, 34, 39, 45, 48, 52, 58, 60, 65, 68, 76, 77, 79 |

**3注并集 (40号)** — 扫雷, 回测均值≈10命中(max 12):
- `2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 13, 15, 16, 21, 22, 25, 27, 34, 39, 43, 45, 48, 49, 50, 52, 53, 54, 55, 58, 59, 60, 62, 63, 64, 65, 68, 71, 76, 77, 79`

> best-of-3≈6.9/20 (P≥8≈22%, max 8); 3注并集~36号≈10命中(max 12). 单池命中率不变(~32%), 但多注取最好的一注/并集能稳定提升**命中数** — 这是 size-20 上限下唯一可行的'更多命中'路径.


## 🎯 目标1 — 大池冲命中数 (共识 top-N)

**size-30** (回测 mean≈7.8, max 10):
- `1, 2, 5, 7, 9, 12, 13, 15, 16, 21, 25, 27, 28, 34, 41, 44, 50, 52, 53, 54, 55, 56, 59, 63, 64, 68, 71, 73, 77, 79`

**size-35** (回测 mean≈9.1, max 12):
- `1, 2, 5, 7, 9, 12, 13, 15, 16, 18, 21, 25, 27, 28, 34, 39, 41, 44, 50, 52, 53, 54, 55, 56, 59, 61, 63, 64, 65, 68, 71, 73, 77, 79, 80`

> ⚠️ 命中 15/30 在 9 天回测里**从未出现** (上限 ~10/30, ~12/35). 大池只提升命中**数**, 不提升命中**率**; 期望 ≈ size×33%.


## 🎰 目标2 — 小池全中 选k中k (高置信核)

| 选k | 共识高置信核 | overdue 备选 |
|---|---|---|
| 选7 | 5, 12, 27, 34, 53, 59, 63 | 5, 25, 32, 43, 46, 58, 80 |
| 选8 | 5, 12, 27, 34, 53, 54, 59, 63 | 5, 25, 29, 32, 43, 46, 58, 80 |
| 选9 | 5, 12, 27, 34, 50, 53, 54, 59, 63 | 5, 25, 29, 32, 43, 46, 58, 67, 80 |
| 选10 | 2, 5, 12, 27, 34, 50, 53, 54, 59, 63 | 5, 25, 29, 32, 42, 43, 46, 58, 67, 80 |

> ⚠️ **全中是彩票级长尾**: 随机 选7中7≈1/41000, 选10中10≈1/8.9M; 9 天回测 0 次全中. 此核为'最可能全中'的押注号, **非可达目标**. 理性当娱乐, 勿加注.


## 🔗 Top组合 (追求更高命中数)

**组合方法**: Chronos2_q0.4 + lstm_core17_cold5_22

**并集 (34号)** — 命中数最大化:
- `2, 5, 6, 7, 9, 12, 13, 17, 21, 25, 27, 28, 32, 34, 36, 40, 44, 48, 50, 52, 53, 54, 55, 56, 59, 60, 63, 64, 68, 69, 71, 73, 77, 79`

**交集 (8号)** — 密度最高:
- `2, 9, 13, 21, 25, 52, 64, 77`

**三方并集 (42号)**:
- `2, 3, 5, 6, 7, 8, 9, 12, 13, 17, 21, 22, 25, 27, 28, 32, 34, 36, 40, 43, 44, 45, 48, 49, 50, 52, 53, 54, 55, 56, 59, 60, 62, 63, 64, 65, 68, 69, 71, 73, 77, 79`

## ⚡ 今日提醒

- **📈 50个方法近期上升趋势**
  - xLSTM_h64_w60, xLSTM_h128_w15, LSTM_cov_h192_w20, LSTM_h128_w30, LSTM_h192_w15
- **📉 40个方法近期下降**
  - xLSTM_h256_w10, AG_Chronos2_q0.8, DensityOpt_lstm_blk10_sel28_overdue7_35, AG_DeepAR_q0.1, AG_Chronos2SmallFineTuned_q0.1
- **🔄 反转回避: 昨天Top 20个方法(≥35%)今天大概率回落**
  - LSTM_h192_w15, LSTM_cov_h128_w5, AG_DeepAR_q0.6, LSTM_h256_w15, xLSTM_h96_w60


## ⭐ 高命中方法追踪 (45+/50+) 与次日表现

> **诚实头条**: 所有方法在任意 45+ 命中日之后, **次日平均命中率 = 23.5%** (n=319 次) — 紧贴 25% 基线。45+/50+ 是孤立尖峰, **不预测明天** (E106/E107: 当日赢家每日重排, lag-k 自相关≈0)。下表用于识别'多次高命中但次日回落'的方法, 避免追昨日运气。

### 多次 45+ 命中的方法 (按次数排序)

| 方法 | 类别 | 45+次 | 50+次 | 次日均命中 | 次日n | 历史均 | CI下界 | 天数 | 判定 |
|------|------|------:|------:|------:|------:|------:|------:|----:|------|
| AG_DirectTabular_q0.1 | AG | 6 | 3 | 29.2% | 6 | 25.5% | 24.0% | 142 | 🎲 尖峰(次日回落) |
| AG_TemporalFusionTransformer_q0.9 | AG | 5 | 2 | 30.0% | 5 | 23.9% | 22.5% | 141 | 🎲 尖峰(次日回落) |
| AG_TemporalFusionTransformer_q0.5 | AG | 5 | 2 | 24.0% | 5 | 24.2% | 22.6% | 141 | 🎲 尖峰(次日回落) |
| AG_TemporalFusionTransformer_qmean | AG | 5 | 2 | 24.0% | 5 | 24.2% | 22.6% | 141 | 🎲 尖峰(次日回落) |
| AG_ChronosWithRegressor[bolt_small]_q0 | AG | 5 | 1 | 31.0% | 5 | 25.2% | 23.8% | 142 | 🎲 尖峰(次日回落) |
| AG_TemporalFusionTransformer_q0.6 | AG | 5 | 1 | 26.0% | 5 | 25.6% | 24.3% | 141 | 🎲 尖峰(次日回落) |
| AG_Chronos2SmallFineTuned_q0.7 | AG | 5 | 1 | 25.0% | 5 | 25.2% | 23.9% | 141 | 🎲 尖峰(次日回落) |
| AG_DirectTabular_q0.3 | AG | 5 | 0 | 31.0% | 5 | 26.3% | 24.9% | 142 | 🎲 尖峰(次日回落) |
| AG_Chronos2SmallFineTuned_q0.5 | AG | 5 | 0 | 26.0% | 5 | 25.4% | 24.1% | 141 | 🎲 尖峰(次日回落) |
| AG_Chronos2SmallFineTuned_qmean | AG | 5 | 0 | 26.0% | 5 | 25.4% | 24.1% | 141 | 🎲 尖峰(次日回落) |
| AG_ChronosWithRegressor[bolt_small]_q0 | AG | 5 | 0 | 23.0% | 5 | 24.3% | 22.8% | 142 | 🎲 尖峰(次日回落) |
| AG_DeepAR_q0.2 | AG | 5 | 0 | 23.0% | 5 | 24.7% | 23.3% | 141 | 🎲 尖峰(次日回落) |
| AG_WeightedEnsemble_q0.8 | AG | 4 | 3 | 25.0% | 4 | 25.0% | 23.6% | 142 | 🎲 尖峰(次日回落) |
| AG_Chronos2_q0.8 | AG | 4 | 1 | 31.2% | 4 | 26.4% | 24.9% | 142 | 🎲 尖峰(次日回落) |
| AG_ChronosWithRegressor[bolt_small]_q0 | AG | 4 | 1 | 28.7% | 4 | 25.6% | 24.2% | 142 | 🎲 尖峰(次日回落) |
| AG_DirectTabular_q0.2 | AG | 4 | 1 | 28.7% | 4 | 25.4% | 23.9% | 142 | 🎲 尖峰(次日回落) |
| AG_Chronos2SmallFineTuned_q0.3 | AG | 4 | 1 | 22.5% | 4 | 24.8% | 23.4% | 141 | 🎲 尖峰(次日回落) |
| AG_WeightedEnsemble_q0.3 | AG | 4 | 1 | 20.0% | 4 | 24.4% | 23.1% | 142 | 🎲 尖峰(次日回落) |
| AG_Chronos2SmallFineTuned_q0.1 | AG | 4 | 0 | 30.0% | 4 | 26.0% | 24.6% | 141 | 🎲 尖峰(次日回落) |
| AG_RecursiveTabular_q0.4 | AG | 4 | 0 | 30.0% | 4 | 24.5% | 23.2% | 142 | 🎲 尖峰(次日回落) |
| AG_SeasonalNaive_q0.4 | AG | 4 | 0 | 27.5% | 4 | 24.1% | 22.9% | 142 | 🎲 尖峰(次日回落) |
| AG_TemporalFusionTransformer_q0.1 | AG | 4 | 0 | 25.0% | 4 | 23.6% | 22.3% | 141 | 🗑️ 忽略 |
| AG_WeightedEnsemble_q0.2 | AG | 4 | 0 | 23.8% | 4 | 24.0% | 22.8% | 142 | 🎲 尖峰(次日回落) |
| AG_DeepAR_q0.6 | AG | 4 | 0 | 23.3% | 3 | 25.2% | 24.0% | 141 | 🎲 尖峰(次日回落) |
| AG_Chronos2_q0.6 | AG | 3 | 2 | 26.7% | 3 | 26.2% | 24.8% | 142 | 🎲 尖峰(次日回落) |

### 🗑️ 建议忽略 (长期低命中, n≥20 且 CI 上界 ≤ 25%): 35 个

| 方法 | 类别 | 历史均命中 | CI上界 | 天数 | 原因 |
|------|------|------:|------:|----:|------|
| E97_ranked_seeds | E97 | 0.0% | 0.0% | 15 | dead (机制退化/统计性低于随机) |
| AG_SeasonalNaive_q0.1 | AG | 20.3% | 21.7% | 142 | dead (机制退化/统计性低于随机) |
| Sparse_NPTS_s20 | Sparse | 20.3% | 24.0% | 15 | dead (机制退化/统计性低于随机) |
| DensityOpt_sparse_npts_only_25 | DensityOpt | 20.9% | 24.3% | 15 | dead (机制退化/统计性低于随机) |
| DensityOpt_nf_deepar_only_20 | DensityOpt | 21.0% | 23.7% | 15 | dead (机制退化/统计性低于随机) |
| DensityOpt_sparse_npts_only_20 | DensityOpt | 21.0% | 25.0% | 15 | dead (机制退化/统计性低于随机) |
| NF_DeepAR_Bernoulli | NF | 21.0% | 23.7% | 15 | dead (机制退化/统计性低于随机) |
| AG_SeasonalNaive_q0.9 | AG | 21.0% | 22.4% | 142 | dead (机制退化/统计性低于随机) |
| Sparse_NPTS_s40 | Sparse | 21.3% | 25.3% | 15 | dead (机制退化/统计性低于随机) |
| Sparse_Theta_s10 | Sparse | 21.3% | 25.7% | 15 | dead (机制退化/统计性低于随机) |
| AG_DirectTabular_q0.9 | AG | 21.4% | 22.7% | 142 | dead (机制退化/统计性低于随机) |
| AG_RecursiveTabular_q0.1 | AG | 21.8% | 23.0% | 142 | dead (机制退化/统计性低于随机) |
| Sparse_ETS_s20 | Sparse | 22.0% | 27.7% | 15 | dead (机制退化/统计性低于随机) |
| Sparse_Theta_s20 | Sparse | 22.0% | 27.7% | 15 | dead (机制退化/统计性低于随机) |
| AG_RecursiveTabular_q0.9 | AG | 22.1% | 23.4% | 142 | dead (机制退化/统计性低于随机) |
| AG_SeasonalNaive_q0.2 | AG | 22.1% | 23.5% | 142 | dead (机制退化/统计性低于随机) |
| AG_DeepAR_q0.9 | AG | 22.2% | 23.5% | 141 | dead (机制退化/统计性低于随机) |
| DensityOpt_recency_d095_pure_20 | DensityOpt | 22.3% | 26.7% | 15 | dead (机制退化/统计性低于随机) |
| AG_SeasonalNaive_q0.8 | AG | 22.5% | 23.8% | 142 | dead (机制退化/统计性低于随机) |
| AG_RecursiveTabular_q0.2 | AG | 22.5% | 23.8% | 142 | dead (机制退化/统计性低于随机) |
| DensityOpt_recency_d080_pure_20 | DensityOpt | 22.7% | 27.0% | 15 | dead (机制退化/统计性低于随机) |
| Sparse_Theta_s40 | Sparse | 22.7% | 27.0% | 15 | dead (机制退化/统计性低于随机) |
| DensityOpt_lstm_freq_sel25_a05 | DensityOpt | 22.9% | 26.7% | 15 | dead (机制退化/统计性低于随机) |
| DensityOpt_lstm_freq_sel25_a10 | DensityOpt | 22.9% | 26.7% | 15 | dead (机制退化/统计性低于随机) |
| AG_SeasonalNaive_q0.7 | AG | 23.0% | 24.2% | 142 | dead (机制退化/统计性低于随机) |

## 🏆 命中率 Top-30 (已剔除 dead 方法)

| # | 方法 | 类别 | 天数 | 命中率 | 95%CI | 可靠性 | 最高 | 趋势 | 近期 |
|---|------|------|------|--------|-------|------|------|------|------|
| 1 | DensityOpt_lstm_core17_cold5_22 | DensityOpt | 15 | **29.7%** | [25%,35%] | 🟡tentative+ | 10 | → | 5/6/8 |
| 2 | DensityOpt_lstm_recent10_core17_cold5_ | DensityOpt | 15 | **29.7%** | [25%,35%] | 🟡tentative+ | 10 | → | 5/6/8 |
| 3 | DensityOpt_lstm_h256w50_core15_cold5 | DensityOpt | 15 | **29.3%** | [25%,34%] | 🟡tentative+ | 8 | → | 4/6/7 |
| 4 | LSTM_cov_h128_w5 | LSTM | 15 | **29.0%** | [25%,33%] | 🟡tentative+ | 10 | 📈 | 5/5/10 |
| 5 | LSTM_cov_h256_w5 | LSTM | 15 | **29.0%** | [24%,34%] | 🟡tentative+ | 10 | → | 6/6/7 |
| 6 | DensityOpt_lstm_core15_cold5_vote20 | DensityOpt | 15 | **29.0%** | [25%,33%] | 🟡tentative+ | 8 | → | 4/6/7 |
| 7 | LSTM_cov_h128_w40 | LSTM | 15 | **28.7%** | [24%,33%] | 🟡tentative+ | 10 | → | 6/6/5 |
| 8 | xLSTM_h64_w60 | xLSTM | 15 | **28.3%** | [22%,34%] | 🟡tentative+ | 10 | 📈 | 9/4/8 |
| 9 | xLSTM_h128_w15 | xLSTM | 15 | **28.3%** | [24%,33%] | 🟡tentative+ | 10 | 📈 | 10/7/5 |
| 10 | xLSTM_h256_w60 | xLSTM | 15 | **28.3%** | [23%,33%] | 🟡tentative+ | 8 | 📈 | 7/5/8 |
| 11 | LSTM_cov_h64_w5 | LSTM | 15 | **28.3%** | [24%,32%] | 🟡tentative+ | 8 | 📈 | 7/5/8 |
| 12 | DensityOpt_joint_core17_cold5_22 | DensityOpt | 15 | **28.2%** | [23%,33%] | 🟡tentative+ | 9 | → | 7/6/7 |
| 13 | xLSTM_h256_w10 | xLSTM | 15 | **28.0%** | [24%,32%] | 🟡tentative+ | 9 | 📉 | 6/4/3 |
| 14 | xLSTM_cov_h96_w20cov | xLSTM | 15 | **28.0%** | [23%,33%] | 🟡tentative+ | 8 | 📉 | 5/3/6 |
| 15 | xLSTM_cov_h128_w60cov | xLSTM | 15 | **28.0%** | [24%,31%] | 🟡tentative+ | 8 | 📈 | 6/6/7 |
| 16 | DensityOpt_lstm_core17_overdue5_22 | DensityOpt | 15 | **27.9%** | [24%,32%] | 🟡tentative+ | 9 | → | 4/7/8 |
| 17 | LSTM_h128_w15 | LSTM | 16 | **27.8%** | [24%,32%] | 🟡tentative+ | 8 | → | 6/6/6 |
| 18 | DensityOpt_joint_core20_cold5_25 | DensityOpt | 15 | **27.7%** | [23%,32%] | 🟡tentative+ | 10 | → | 8/6/9 |
| 19 | DensityOpt_lstm_vote25_replace5_cold | DensityOpt | 15 | **27.7%** | [23%,32%] | 🟡tentative+ | 10 | → | 7/6/9 |
| 20 | LSTM_h128_w5 | LSTM | 15 | **27.7%** | [24%,31%] | 🟡tentative+ | 8 | → | 5/6/7 |
| 21 | LSTM_h128_w50 | LSTM | 15 | **27.7%** | [23%,32%] | 🟡tentative+ | 10 | 📈 | 4/7/8 |
| 22 | LSTM_cov_h192_w7 | LSTM | 15 | **27.7%** | [24%,31%] | 🟡tentative+ | 8 | → | 5/5/8 |
| 23 | LSTM_h256_w30 | LSTM | 16 | **27.5%** | [24%,31%] | 🟡tentative+ | 8 | → | 7/5/5 |
| 24 | DensityOpt_lstm_core20_cold5_25 | DensityOpt | 15 | **27.5%** | [23%,32%] | 🟡tentative+ | 10 | → | 7/6/8 |
| 25 | DensityOpt_lstm_recent10_core20_cold5_ | DensityOpt | 15 | **27.5%** | [23%,32%] | 🟡tentative+ | 10 | → | 7/6/8 |
| 26 | LSTM_h64_w7 | LSTM | 15 | **27.3%** | [24%,30%] | 🟡tentative+ | 7 | → | 6/6/5 |
| 27 | LSTM_h256_w8 | LSTM | 15 | **27.3%** | [23%,32%] | 🟡tentative+ | 9 | → | 5/4/8 |
| 28 | xLSTM_h128_w20 | xLSTM | 15 | **27.3%** | [23%,32%] | 🟡tentative+ | 9 | → | 5/7/6 |
| 29 | xLSTM_h256_w30 | xLSTM | 15 | **27.3%** | [23%,31%] | 🟡tentative+ | 8 | → | 5/5/6 |
| 30 | LSTM_cov_h64_w60 | LSTM | 15 | **27.3%** | [23%,31%] | 🟡tentative+ | 8 | → | 6/5/7 |

## 📊 各类别最佳方法

- **AG**: AG_DynamicOptimizedTheta_q0.7 — 26.7% (均5.3/20, max=8, 趋势→)
- **LSTM**: LSTM_cov_h128_w5 — 29.0% (均5.8/20, max=10, 趋势↑)
- **LSTM**: LSTM_cov_h128_w5 — 29.0% (均5.8/20, max=10, 趋势↑)
- **xLSTM**: xLSTM_h64_w60 — 28.3% (均5.7/20, max=10, 趋势↑)
- **NF**: NF_PatchTST_MAE — 23.0% (均4.6/20, max=9, 趋势→)
- **DensityOpt**: DensityOpt_lstm_core17_cold5_22 — 29.7% (均6.5/22, max=10, 趋势→)

## 🗑️ 已剔除方法 (34个, 不进入排名/推荐)

| 方法 | 命中率 | 天数 | CI上界 | 剔除原因 |
|------|--------|------|--------|----------|
| E97_ranked_seeds | 0.0% | 15 | 0.0% | mechanism-degenerate |
| AG_SeasonalNaive_q0.1 | 20.3% | 142 | 21.7% | statistically-dead (n=142, CI_hi=0.217<0.25) |
| Sparse_NPTS_s20 | 20.3% | 15 | 24.0% | mechanism-degenerate |
| DensityOpt_sparse_npts_only_25 | 20.9% | 15 | 24.3% | mechanism-degenerate |
| NF_DeepAR_Bernoulli | 21.0% | 15 | 23.7% | mechanism-degenerate |
| DensityOpt_sparse_npts_only_20 | 21.0% | 15 | 25.0% | mechanism-degenerate |
| DensityOpt_nf_deepar_only_20 | 21.0% | 15 | 23.7% | mechanism-degenerate |
| AG_SeasonalNaive_q0.9 | 21.0% | 142 | 22.4% | statistically-dead (n=142, CI_hi=0.224<0.25) |
| Sparse_Theta_s10 | 21.3% | 15 | 25.7% | mechanism-degenerate |
| Sparse_NPTS_s40 | 21.3% | 15 | 25.3% | mechanism-degenerate |
| AG_DirectTabular_q0.9 | 21.4% | 142 | 22.7% | statistically-dead (n=142, CI_hi=0.227<0.25) |
| AG_RecursiveTabular_q0.1 | 21.8% | 142 | 23.0% | statistically-dead (n=142, CI_hi=0.230<0.25) |
| Sparse_Theta_s20 | 22.0% | 15 | 27.7% | mechanism-degenerate |
| Sparse_ETS_s20 | 22.0% | 15 | 27.7% | mechanism-degenerate |
| AG_RecursiveTabular_q0.9 | 22.1% | 142 | 23.4% | statistically-dead (n=142, CI_hi=0.235<0.25) |
| AG_SeasonalNaive_q0.2 | 22.1% | 142 | 23.5% | statistically-dead (n=142, CI_hi=0.235<0.25) |
| AG_DeepAR_q0.9 | 22.2% | 141 | 23.5% | statistically-dead (n=141, CI_hi=0.235<0.25) |
| DensityOpt_recency_d095_pure_20 | 22.3% | 15 | 26.7% | mechanism-degenerate |
| AG_SeasonalNaive_q0.8 | 22.5% | 142 | 23.8% | statistically-dead (n=142, CI_hi=0.238<0.25) |
| AG_RecursiveTabular_q0.2 | 22.5% | 142 | 23.8% | statistically-dead (n=142, CI_hi=0.238<0.25) |
| Sparse_Theta_s40 | 22.7% | 15 | 27.0% | mechanism-degenerate |
| DensityOpt_recency_d080_pure_20 | 22.7% | 15 | 27.0% | mechanism-degenerate |
| DensityOpt_lstm_freq_sel25_a05 | 22.9% | 15 | 26.7% | mechanism-degenerate |
| DensityOpt_lstm_freq_sel25_a10 | 22.9% | 15 | 26.7% | mechanism-degenerate |
| AG_SeasonalNaive_q0.7 | 23.0% | 142 | 24.2% | statistically-dead (n=142, CI_hi=0.242<0.25) |
| AG_WeightedEnsemble_q0.9 | 23.2% | 142 | 24.6% | statistically-dead (n=142, CI_hi=0.246<0.25) |
| AG_DirectTabular_q0.8 | 23.2% | 142 | 24.5% | statistically-dead (n=142, CI_hi=0.245<0.25) |
| AG_RecursiveTabular_q0.8 | 23.2% | 142 | 24.6% | statistically-dead (n=142, CI_hi=0.246<0.25) |
| AG_RecursiveTabular_q0.3 | 23.3% | 142 | 24.7% | statistically-dead (n=142, CI_hi=0.247<0.25) |
| AG_RecursiveTabular_q0.7 | 23.3% | 142 | 24.7% | statistically-dead (n=142, CI_hi=0.247<0.25) |
| AG_RecursiveTabular_q0.6 | 23.3% | 142 | 24.5% | statistically-dead (n=142, CI_hi=0.245<0.25) |
| AG_Chronos2_qmean | 23.4% | 142 | 24.8% | statistically-dead (n=142, CI_hi=0.248<0.25) |
| AG_Chronos2_q0.5 | 23.4% | 142 | 24.8% | statistically-dead (n=142, CI_hi=0.248<0.25) |
| AG_Chronos2_q0.1 | 23.5% | 142 | 24.8% | statistically-dead (n=142, CI_hi=0.248<0.25) |

## 🔗 组合建议

以下方法命中率高且来自不同类别，适合组合使用:

- **DensityOpt_lstm_core17_cold5_22** (DensityOpt) — 29.7%
- **LSTM_cov_h128_w5** (LSTM) — 29.0%
- **xLSTM_h64_w60** (xLSTM) — 28.3%

## 📐 Sharpe稳定性 Top-10 (均值高+波动小)

| # | 方法 | Sharpe | 均值 | 标准差 |
|---|------|--------|------|--------|
| 1 | DensityOpt_lstm_core17_cold5_22 | 0.2501 | 29.7% | 9.4% |
| 2 | DensityOpt_lstm_recent10_core17_cold5_22 | 0.2501 | 29.7% | 9.4% |
| 3 | xLSTM_cov_h256_w12cov | 0.2500 | 27.0% | 4.0% |
| 4 | DensityOpt_lstm_h256w50_core15_cold5 | 0.2487 | 29.3% | 8.9% |
| 5 | DensityOpt_lstm_core15_cold5_vote20 | 0.2470 | 29.0% | 8.6% |
| 6 | LSTM_cov_h64_w5 | 0.2450 | 28.3% | 7.7% |
| 7 | LSTM_cov_h128_w5 | 0.2433 | 29.0% | 9.3% |
| 8 | LSTM_h64_w7 | 0.2432 | 27.3% | 6.0% |
| 9 | xLSTM_cov_h128_w60cov | 0.2426 | 28.0% | 7.5% |
| 10 | xLSTM_h256_w10 | 0.2415 | 28.0% | 7.7% |

> Sharpe = 均值 - 0.5×标准差. 越高=越稳定可靠.

## 🔄 反转效应 (前一天Top→第二天平均回落20pp)


**今日回避** (昨天≥35%命中, 今天大概率回落):
- ~~LSTM_h192_w15~~ (昨50%)
- ~~LSTM_cov_h128_w5~~ (昨50%)
- ~~AG_DeepAR_q0.6~~ (昨45%)
- ~~LSTM_h256_w15~~ (昨45%)
- ~~xLSTM_h96_w60~~ (昨45%)
- ~~AG_ChronosWithRegressor[bolt_small]_q0.7~~ (昨40%)
- ~~AG_RecursiveTabular_q0.4~~ (昨40%)
- ~~LSTM_h128_w50~~ (昨40%)