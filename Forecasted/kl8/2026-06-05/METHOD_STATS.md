# 方法命中率统计 — 2026-06-05

**评估天数**: 143 | **有效方法**: 455 | **已剔除**: 35 | **基线**: 25%

> ⚠️ **可达性说明 (E100, 143天回测)**: KL8 每号≈i.i.d. Bernoulli(0.25), size-20 池期望命中 5.0; 历史最佳方法均值 ~6.5/20 (33%), 单日 max 8-9. **size-20 稳定命中 10-12 不可达** (结构上限). 目标1(大池冲命中数)见下方 size-30/35 共识池 (mean≈7.8/9.1, max 10/12); 目标2(选k中k全中)属彩票级长尾(0/9 回测). 推荐按 bootstrap 95%CI 下界排序, 而非单点命中率.

---


## 🎯 今日推荐 Top-3 (可靠性优先: CI下界 > 基线)

**#1 DensityOpt_lstm_core17_cold5_22**  [✅可靠]
- 命中率=29.5% | 95%CI[25.3%, 34.1%] | t=+1.9 | 历史16天
- 号码(22): `2, 5, 7, 9, 12, 13, 15, 21, 25, 27, 34, 52, 53, 55, 56, 63, 64, 68, 71, 73, 77, 79`

**#2 AG_Chronos2_q0.4**  [✅可靠]
- 命中率=26.5% | 95%CI[25.1%, 27.9%] | t=+2.2 | 历史143天
- 号码(20): `2, 6, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45, 49, 53, 57, 61, 65, 69, 73, 77`

**#3 LSTM_cov_h128_w5**  [🟡待验]
- 命中率=29.1% | 95%CI[24.7%, 32.8%] | t=+1.7 | 历史16天
- 号码(20): `2, 5, 7, 9, 12, 13, 15, 27, 34, 36, 50, 52, 53, 54, 56, 63, 64, 71, 73, 77`

> 选择逻辑: 先选 bootstrap 95%CI 下界 > 25% 的 reliable+ 方法, 其次 tentative+ (命中率>27%但历史<8天), 剔除 dead 与昨日反转回避. 三注已强制去相关(跨类别+池差异).


## 🎫 多注 max-of-3 (冲命中数最优实战打法)

| 注 | 方法 | 号码(20) |
|---|------|----------|
| P1 | LSTM_cov_h128_w5 | 2, 5, 7, 9, 12, 13, 15, 27, 34, 36, 50, 52, 53, 54, 56, 63, 64, 71, 73, 77 |
| P2 | DensityOpt_lstm_core15_cold5_vot | 2, 5, 9, 12, 13, 15, 21, 25, 27, 34, 53, 55, 56, 63, 64, 68, 71, 73, 77, 79 |
| P3 | LSTM_h64_w7 | 2, 5, 7, 9, 11, 12, 13, 18, 27, 30, 40, 41, 52, 53, 54, 63, 64, 66, 71, 73 |

**3注并集 (31号)** — 扫雷, 回测均值≈10命中(max 12):
- `2, 5, 7, 9, 11, 12, 13, 15, 18, 21, 25, 27, 30, 34, 36, 40, 41, 50, 52, 53, 54, 55, 56, 63, 64, 66, 68, 71, 73, 77, 79`

> best-of-3≈6.9/20 (P≥8≈22%, max 8); 3注并集~36号≈10命中(max 12). 单池命中率不变(~32%), 但多注取最好的一注/并集能稳定提升**命中数** — 这是 size-20 上限下唯一可行的'更多命中'路径.


## 🎯 目标1 — 大池冲命中数 (共识 top-N)

**size-30** (回测 mean≈7.8, max 10):
- `1, 2, 5, 7, 9, 12, 13, 15, 16, 21, 25, 27, 32, 34, 41, 44, 50, 52, 53, 54, 55, 56, 59, 63, 64, 69, 71, 73, 77, 79`

**size-35** (回测 mean≈9.1, max 12):
- `1, 2, 5, 7, 9, 12, 13, 15, 16, 18, 21, 25, 27, 28, 32, 34, 35, 41, 44, 50, 52, 53, 54, 55, 56, 57, 59, 63, 64, 68, 69, 71, 73, 77, 79`

> ⚠️ 命中 15/30 在 9 天回测里**从未出现** (上限 ~10/30, ~12/35). 大池只提升命中**数**, 不提升命中**率**; 期望 ≈ size×33%.


## 🎰 目标2 — 小池全中 选k中k (高置信核)

| 选k | 共识高置信核 | overdue 备选 |
|---|---|---|
| 选7 | 2, 5, 12, 27, 53, 63, 73 | 25, 42, 43, 46, 58, 67, 80 |
| 选8 | 2, 5, 9, 12, 27, 53, 63, 73 | 25, 42, 43, 45, 46, 58, 67, 80 |
| 选9 | 2, 5, 9, 12, 27, 53, 63, 71, 73 | 13, 25, 42, 43, 45, 46, 58, 67, 80 |
| 选10 | 2, 5, 9, 12, 27, 34, 53, 63, 71, 73 | 13, 17, 25, 42, 43, 45, 46, 58, 67, 80 |

> ⚠️ **全中是彩票级长尾**: 随机 选7中7≈1/41000, 选10中10≈1/8.9M; 9 天回测 0 次全中. 此核为'最可能全中'的押注号, **非可达目标**. 理性当娱乐, 勿加注.


## 🔗 Top组合 (追求更高命中数)

**组合方法**: lstm_core17_cold5_22 + Chronos2_q0.4

**并集 (34号)** — 命中数最大化:
- `2, 5, 6, 7, 9, 12, 13, 15, 17, 21, 25, 27, 29, 33, 34, 37, 41, 45, 49, 52, 53, 55, 56, 57, 61, 63, 64, 65, 68, 69, 71, 73, 77, 79`

**交集 (8号)** — 密度最高:
- `2, 9, 13, 21, 25, 53, 73, 77`

**三方并集 (37号)**:
- `2, 5, 6, 7, 9, 12, 13, 15, 17, 21, 25, 27, 29, 33, 34, 36, 37, 41, 45, 49, 50, 52, 53, 54, 55, 56, 57, 61, 63, 64, 65, 68, 69, 71, 73, 77, 79`

## ⚡ 今日提醒

- **📉 1个方法近期下降**
  - AG_WeightedEnsemble_q0.7
- **🔄 反转回避: 昨天Top 20个方法(≥35%)今天大概率回落**
  - AG_ChronosWithRegressor[bolt_small]_q0.3, AG_DynamicOptimizedTheta_q0.3, AG_AutoETS_q0.3, LSTM_cov_h128_w8, LSTM_cov_h256_w15


## ⭐ 高命中方法追踪 (45+/50+) 与次日表现

> **诚实头条**: 所有方法在任意 45+ 命中日之后, **次日平均命中率 = 23.6%** (n=324 次) — 紧贴 25% 基线。45+/50+ 是孤立尖峰, **不预测明天** (E106/E107: 当日赢家每日重排, lag-k 自相关≈0)。下表用于识别'多次高命中但次日回落'的方法, 避免追昨日运气。

### 多次 45+ 命中的方法 (按次数排序)

| 方法 | 类别 | 45+次 | 50+次 | 次日均命中 | 次日n | 历史均 | CI下界 | 天数 | 判定 |
|------|------|------:|------:|------:|------:|------:|------:|----:|------|
| AG_DirectTabular_q0.1 | AG | 6 | 3 | 29.2% | 6 | 25.5% | 23.9% | 143 | 🎲 尖峰(次日回落) |
| AG_TemporalFusionTransformer_q0.9 | AG | 5 | 2 | 30.0% | 5 | 23.9% | 22.4% | 142 | 🎲 尖峰(次日回落) |
| AG_TemporalFusionTransformer_q0.5 | AG | 5 | 2 | 24.0% | 5 | 24.2% | 22.8% | 142 | 🎲 尖峰(次日回落) |
| AG_TemporalFusionTransformer_qmean | AG | 5 | 2 | 24.0% | 5 | 24.2% | 22.8% | 142 | 🎲 尖峰(次日回落) |
| AG_ChronosWithRegressor[bolt_small]_q0 | AG | 5 | 1 | 31.0% | 5 | 25.2% | 23.9% | 143 | 🎲 尖峰(次日回落) |
| AG_ChronosWithRegressor[bolt_small]_q0 | AG | 5 | 1 | 28.7% | 4 | 25.8% | 24.4% | 143 | 🎲 尖峰(次日回落) |
| AG_TemporalFusionTransformer_q0.6 | AG | 5 | 1 | 26.0% | 5 | 25.6% | 24.2% | 142 | 🎲 尖峰(次日回落) |
| AG_Chronos2SmallFineTuned_q0.7 | AG | 5 | 1 | 25.0% | 5 | 25.2% | 23.8% | 142 | 🎲 尖峰(次日回落) |
| AG_DirectTabular_q0.3 | AG | 5 | 0 | 31.0% | 5 | 26.3% | 24.9% | 143 | 🎲 尖峰(次日回落) |
| AG_Chronos2SmallFineTuned_q0.5 | AG | 5 | 0 | 26.0% | 5 | 25.4% | 24.1% | 142 | 🎲 尖峰(次日回落) |
| AG_Chronos2SmallFineTuned_qmean | AG | 5 | 0 | 26.0% | 5 | 25.4% | 24.1% | 142 | 🎲 尖峰(次日回落) |
| AG_ChronosWithRegressor[bolt_small]_q0 | AG | 5 | 0 | 23.0% | 5 | 24.2% | 22.8% | 143 | 🎲 尖峰(次日回落) |
| AG_DeepAR_q0.2 | AG | 5 | 0 | 23.0% | 5 | 24.7% | 23.3% | 142 | 🎲 尖峰(次日回落) |
| AG_WeightedEnsemble_q0.8 | AG | 4 | 3 | 25.0% | 4 | 25.0% | 23.5% | 143 | 🎲 尖峰(次日回落) |
| AG_Chronos2_q0.8 | AG | 4 | 1 | 31.2% | 4 | 26.4% | 25.0% | 143 | 🎲 尖峰(次日回落) |
| AG_DirectTabular_q0.2 | AG | 4 | 1 | 28.7% | 4 | 25.3% | 23.9% | 143 | 🎲 尖峰(次日回落) |
| AG_Chronos2SmallFineTuned_q0.3 | AG | 4 | 1 | 22.5% | 4 | 24.8% | 23.4% | 142 | 🎲 尖峰(次日回落) |
| AG_WeightedEnsemble_q0.3 | AG | 4 | 1 | 20.0% | 4 | 24.5% | 23.0% | 143 | 🎲 尖峰(次日回落) |
| AG_Chronos2SmallFineTuned_q0.1 | AG | 4 | 0 | 30.0% | 4 | 26.0% | 24.6% | 142 | 🎲 尖峰(次日回落) |
| AG_RecursiveTabular_q0.4 | AG | 4 | 0 | 30.0% | 4 | 24.5% | 23.3% | 143 | 🎲 尖峰(次日回落) |
| AG_SeasonalNaive_q0.4 | AG | 4 | 0 | 27.5% | 4 | 24.2% | 22.8% | 143 | 🎲 尖峰(次日回落) |
| AG_DeepAR_q0.6 | AG | 4 | 0 | 25.0% | 4 | 25.2% | 24.0% | 142 | 🎲 尖峰(次日回落) |
| AG_TemporalFusionTransformer_q0.1 | AG | 4 | 0 | 25.0% | 4 | 23.6% | 22.3% | 142 | 🗑️ 忽略 |
| AG_WeightedEnsemble_q0.2 | AG | 4 | 0 | 23.8% | 4 | 24.1% | 22.8% | 143 | 🎲 尖峰(次日回落) |
| AG_Chronos2_q0.6 | AG | 3 | 2 | 26.7% | 3 | 26.3% | 24.9% | 143 | 🎲 尖峰(次日回落) |

### 🗑️ 建议忽略 (长期低命中, n≥20 且 CI 上界 ≤ 25%): 35 个

| 方法 | 类别 | 历史均命中 | CI上界 | 天数 | 原因 |
|------|------|------:|------:|----:|------|
| E97_ranked_seeds | E97 | 0.0% | 0.0% | 16 | dead (机制退化/统计性低于随机) |
| Sparse_NPTS_s20 | Sparse | 20.3% | 23.8% | 16 | dead (机制退化/统计性低于随机) |
| AG_SeasonalNaive_q0.1 | AG | 20.3% | 21.6% | 143 | dead (机制退化/统计性低于随机) |
| DensityOpt_sparse_npts_only_25 | DensityOpt | 20.8% | 23.7% | 16 | dead (机制退化/统计性低于随机) |
| AG_SeasonalNaive_q0.9 | AG | 20.9% | 22.2% | 143 | dead (机制退化/统计性低于随机) |
| DensityOpt_sparse_npts_only_20 | DensityOpt | 20.9% | 24.4% | 16 | dead (机制退化/统计性低于随机) |
| Sparse_NPTS_s40 | Sparse | 20.9% | 24.7% | 16 | dead (机制退化/统计性低于随机) |
| DensityOpt_nf_deepar_only_20 | DensityOpt | 21.2% | 23.8% | 16 | dead (机制退化/统计性低于随机) |
| NF_DeepAR_Bernoulli | NF | 21.2% | 23.8% | 16 | dead (机制退化/统计性低于随机) |
| Sparse_Theta_s10 | Sparse | 21.2% | 25.3% | 16 | dead (机制退化/统计性低于随机) |
| AG_DirectTabular_q0.9 | AG | 21.4% | 22.7% | 143 | dead (机制退化/统计性低于随机) |
| AG_RecursiveTabular_q0.1 | AG | 21.8% | 23.1% | 143 | dead (机制退化/统计性低于随机) |
| Sparse_ETS_s20 | Sparse | 21.9% | 26.9% | 16 | dead (机制退化/统计性低于随机) |
| Sparse_Theta_s20 | Sparse | 21.9% | 26.9% | 16 | dead (机制退化/统计性低于随机) |
| AG_RecursiveTabular_q0.9 | AG | 22.1% | 23.5% | 143 | dead (机制退化/统计性低于随机) |
| AG_DeepAR_q0.9 | AG | 22.1% | 23.5% | 142 | dead (机制退化/统计性低于随机) |
| AG_SeasonalNaive_q0.2 | AG | 22.2% | 23.5% | 143 | dead (机制退化/统计性低于随机) |
| AG_SeasonalNaive_q0.8 | AG | 22.4% | 23.6% | 143 | dead (机制退化/统计性低于随机) |
| AG_RecursiveTabular_q0.2 | AG | 22.5% | 23.9% | 143 | dead (机制退化/统计性低于随机) |
| DensityOpt_lstm_freq_sel25_a05 | DensityOpt | 22.5% | 26.2% | 16 | dead (机制退化/统计性低于随机) |
| DensityOpt_lstm_freq_sel25_a10 | DensityOpt | 22.5% | 26.2% | 16 | dead (机制退化/统计性低于随机) |
| DensityOpt_recency_d080_pure_20 | DensityOpt | 22.8% | 26.9% | 16 | dead (机制退化/统计性低于随机) |
| DensityOpt_recency_d095_pure_20 | DensityOpt | 22.8% | 27.2% | 16 | dead (机制退化/统计性低于随机) |
| AG_SeasonalNaive_q0.7 | AG | 23.0% | 24.2% | 143 | dead (机制退化/统计性低于随机) |
| Sparse_Theta_s40 | Sparse | 23.1% | 27.2% | 16 | dead (机制退化/统计性低于随机) |

## 🏆 命中率 Top-30 (已剔除 dead 方法)

> 排名按全样本命中率 (CI 下界判可靠); `近14期` = 最近 14 期命中率 (描述性近况, 非预测), 与全样本对比看趋势.

| # | 方法 | 类别 | 天数 | 命中率 | 95%CI | 可靠性 | 最高 | 趋势 | 近14期 |
|---|------|------|------|--------|-------|------|------|------|------|
| 1 | DensityOpt_lstm_core17_cold5_22 | DensityOpt | 16 | **29.5%** | [25%,34%] | ✅reliable+ | 10 | → | 30% (14d) |
| 2 | DensityOpt_lstm_recent10_core17_cold5_ | DensityOpt | 16 | **29.5%** | [25%,34%] | ✅reliable+ | 10 | → | 30% (14d) |
| 3 | LSTM_cov_h128_w5 | LSTM | 16 | **29.1%** | [25%,33%] | 🟡tentative+ | 10 | → | 29% (14d) |
| 4 | LSTM_cov_h128_w40 | LSTM | 16 | **29.1%** | [24%,33%] | 🟡tentative+ | 10 | → | 30% (14d) |
| 5 | LSTM_cov_h256_w5 | LSTM | 16 | **29.1%** | [24%,33%] | 🟡tentative+ | 10 | → | 30% (14d) |
| 6 | DensityOpt_lstm_core15_cold5_vote20 | DensityOpt | 16 | **29.1%** | [25%,33%] | 🟡tentative+ | 8 | → | 30% (14d) |
| 7 | DensityOpt_lstm_h256w50_core15_cold5 | DensityOpt | 16 | **29.1%** | [25%,33%] | 🟡tentative+ | 8 | → | 30% (14d) |
| 8 | LSTM_h128_w15 | LSTM | 17 | **28.5%** | [25%,32%] | 🟡tentative+ | 8 | → | 29% (14d) |
| 9 | LSTM_cov_h64_w5 | LSTM | 16 | **28.1%** | [24%,32%] | 🟡tentative+ | 8 | → | 29% (14d) |
| 10 | xLSTM_cov_h96_w20cov | xLSTM | 16 | **28.1%** | [23%,32%] | 🟡tentative+ | 8 | → | 27% (14d) |
| 11 | DensityOpt_joint_core17_cold5_22 | DensityOpt | 16 | **28.1%** | [24%,32%] | 🟡tentative+ | 9 | → | 29% (14d) |
| 12 | LSTM_h128_w30 | LSTM | 17 | **27.9%** | [24%,32%] | 🟡tentative+ | 8 | → | 29% (14d) |
| 13 | DensityOpt_lstm_core17_overdue5_22 | DensityOpt | 16 | **27.8%** | [24%,31%] | 🟡tentative+ | 9 | → | 29% (14d) |
| 14 | LSTM_h128_w50 | LSTM | 16 | **27.8%** | [23%,32%] | 🟡tentative+ | 10 | → | 28% (14d) |
| 15 | xLSTM_h64_w60 | xLSTM | 16 | **27.8%** | [22%,34%] | 🟡tentative+ | 10 | → | 28% (14d) |
| 16 | xLSTM_h256_w10 | xLSTM | 16 | **27.8%** | [24%,31%] | 🟡tentative+ | 9 | → | 28% (14d) |
| 17 | LSTM_cov_h192_w7 | LSTM | 16 | **27.8%** | [24%,31%] | 🟡tentative+ | 8 | → | 28% (14d) |
| 18 | xLSTM_cov_h128_w60cov | xLSTM | 16 | **27.8%** | [24%,31%] | 🟡tentative+ | 8 | → | 28% (14d) |
| 19 | DensityOpt_joint_core20_cold5_25 | DensityOpt | 16 | **27.8%** | [23%,32%] | 🟡tentative+ | 10 | → | 29% (14d) |
| 20 | DensityOpt_lstm_vote25_replace5_cold | DensityOpt | 16 | **27.8%** | [23%,32%] | 🟡tentative+ | 10 | → | 29% (14d) |
| 21 | LSTM_h64_w7 | LSTM | 16 | **27.5%** | [24%,30%] | 🟡tentative+ | 7 | → | 28% (14d) |
| 22 | LSTM_h128_w40 | LSTM | 16 | **27.5%** | [24%,31%] | 🟡tentative+ | 8 | → | 28% (14d) |
| 23 | xLSTM_h96_w60 | xLSTM | 16 | **27.5%** | [23%,32%] | 🟡tentative+ | 9 | → | 28% (14d) |
| 24 | xLSTM_h128_w15 | xLSTM | 16 | **27.5%** | [23%,32%] | 🟡tentative+ | 10 | → | 28% (14d) |
| 25 | xLSTM_h128_w20 | xLSTM | 16 | **27.5%** | [23%,32%] | 🟡tentative+ | 9 | → | 27% (14d) |
| 26 | xLSTM_h256_w60 | xLSTM | 16 | **27.5%** | [23%,32%] | 🟡tentative+ | 8 | → | 28% (14d) |
| 27 | LSTM_cov_h64_w60 | LSTM | 16 | **27.5%** | [23%,31%] | 🟡tentative+ | 8 | → | 28% (14d) |
| 28 | LSTM_cov_h128_w30 | LSTM | 16 | **27.5%** | [24%,30%] | 🟡tentative+ | 7 | → | 28% (14d) |
| 29 | LSTM_cov_h192_w20 | LSTM | 16 | **27.5%** | [23%,32%] | 🟡tentative+ | 8 | → | 28% (14d) |
| 30 | LSTM_cov_h256_w3 | LSTM | 16 | **27.5%** | [23%,32%] | 🟡tentative+ | 8 | → | 29% (14d) |

## 📊 各类别最佳方法

- **AG**: AG_DynamicOptimizedTheta_q0.3 — 27.2% (均5.4/20, max=9, 趋势→)
- **LSTM**: LSTM_cov_h128_w5 — 29.1% (均5.8/20, max=10, 趋势→)
- **LSTM**: LSTM_cov_h128_w5 — 29.1% (均5.8/20, max=10, 趋势→)
- **xLSTM**: xLSTM_cov_h96_w20cov — 28.1% (均5.6/20, max=8, 趋势→)
- **NF**: NF_PatchTST_MAE — 23.4% (均4.7/20, max=9, 趋势→)
- **DensityOpt**: DensityOpt_lstm_core17_cold5_22 — 29.5% (均6.5/22, max=10, 趋势→)

## 🗑️ 已剔除方法 (35个, 不进入排名/推荐)

| 方法 | 命中率 | 天数 | CI上界 | 剔除原因 |
|------|--------|------|--------|----------|
| E97_ranked_seeds | 0.0% | 16 | 0.0% | mechanism-degenerate |
| Sparse_NPTS_s20 | 20.3% | 16 | 23.8% | mechanism-degenerate |
| AG_SeasonalNaive_q0.1 | 20.3% | 143 | 21.6% | statistically-dead (n=143, CI_hi=0.216<0.25) |
| DensityOpt_sparse_npts_only_25 | 20.8% | 16 | 23.7% | mechanism-degenerate |
| AG_SeasonalNaive_q0.9 | 20.9% | 143 | 22.2% | statistically-dead (n=143, CI_hi=0.222<0.25) |
| Sparse_NPTS_s40 | 20.9% | 16 | 24.7% | mechanism-degenerate |
| DensityOpt_sparse_npts_only_20 | 20.9% | 16 | 24.4% | mechanism-degenerate |
| Sparse_Theta_s10 | 21.2% | 16 | 25.3% | mechanism-degenerate |
| NF_DeepAR_Bernoulli | 21.2% | 16 | 23.8% | mechanism-degenerate |
| DensityOpt_nf_deepar_only_20 | 21.2% | 16 | 23.8% | mechanism-degenerate |
| AG_DirectTabular_q0.9 | 21.4% | 143 | 22.7% | statistically-dead (n=143, CI_hi=0.227<0.25) |
| AG_RecursiveTabular_q0.1 | 21.8% | 143 | 23.1% | statistically-dead (n=143, CI_hi=0.231<0.25) |
| Sparse_Theta_s20 | 21.9% | 16 | 26.9% | mechanism-degenerate |
| Sparse_ETS_s20 | 21.9% | 16 | 26.9% | mechanism-degenerate |
| AG_RecursiveTabular_q0.9 | 22.1% | 143 | 23.5% | statistically-dead (n=143, CI_hi=0.235<0.25) |
| AG_DeepAR_q0.9 | 22.1% | 142 | 23.5% | statistically-dead (n=142, CI_hi=0.235<0.25) |
| AG_SeasonalNaive_q0.2 | 22.2% | 143 | 23.5% | statistically-dead (n=143, CI_hi=0.235<0.25) |
| AG_SeasonalNaive_q0.8 | 22.4% | 143 | 23.6% | statistically-dead (n=143, CI_hi=0.236<0.25) |
| AG_RecursiveTabular_q0.2 | 22.5% | 143 | 23.9% | statistically-dead (n=143, CI_hi=0.239<0.25) |
| DensityOpt_lstm_freq_sel25_a05 | 22.5% | 16 | 26.2% | mechanism-degenerate |
| DensityOpt_lstm_freq_sel25_a10 | 22.5% | 16 | 26.2% | mechanism-degenerate |
| DensityOpt_recency_d095_pure_20 | 22.8% | 16 | 27.2% | mechanism-degenerate |
| DensityOpt_recency_d080_pure_20 | 22.8% | 16 | 26.9% | mechanism-degenerate |
| AG_SeasonalNaive_q0.7 | 23.0% | 143 | 24.2% | statistically-dead (n=143, CI_hi=0.242<0.25) |
| Sparse_Theta_s40 | 23.1% | 16 | 27.2% | mechanism-degenerate |
| AG_RecursiveTabular_q0.3 | 23.2% | 143 | 24.7% | statistically-dead (n=143, CI_hi=0.247<0.25) |
| AG_WeightedEnsemble_q0.9 | 23.2% | 143 | 24.8% | statistically-dead (n=143, CI_hi=0.248<0.25) |
| AG_RecursiveTabular_q0.7 | 23.2% | 143 | 24.6% | statistically-dead (n=143, CI_hi=0.246<0.25) |
| AG_DirectTabular_q0.8 | 23.3% | 143 | 24.6% | statistically-dead (n=143, CI_hi=0.246<0.25) |
| AG_RecursiveTabular_q0.8 | 23.3% | 143 | 24.6% | statistically-dead (n=143, CI_hi=0.246<0.25) |
| AG_Chronos2_qmean | 23.4% | 143 | 24.7% | statistically-dead (n=143, CI_hi=0.247<0.25) |
| AG_Chronos2_q0.5 | 23.4% | 143 | 24.7% | statistically-dead (n=143, CI_hi=0.247<0.25) |
| AG_RecursiveTabular_q0.6 | 23.4% | 143 | 24.6% | statistically-dead (n=143, CI_hi=0.246<0.25) |
| AG_Chronos2_q0.1 | 23.5% | 143 | 24.8% | statistically-dead (n=143, CI_hi=0.248<0.25) |
| AG_TemporalFusionTransformer_q0.1 | 23.6% | 142 | 24.9% | statistically-dead (n=142, CI_hi=0.249<0.25) |

## 🔗 组合建议

以下方法命中率高且来自不同类别，适合组合使用:

- **DensityOpt_lstm_core17_cold5_22** (DensityOpt) — 29.5%
- **LSTM_cov_h128_w5** (LSTM) — 29.1%
- **xLSTM_cov_h96_w20cov** (xLSTM) — 28.1%
- **AG_DynamicOptimizedTheta_q0.3** (AG) — 27.2%

## 📐 Sharpe稳定性 Top-10 (均值高+波动小)

| # | 方法 | Sharpe | 均值 | 标准差 |
|---|------|--------|------|--------|
| 1 | DensityOpt_lstm_core17_cold5_22 | 0.2500 | 29.5% | 9.1% |
| 2 | DensityOpt_lstm_recent10_core17_cold5_22 | 0.2500 | 29.5% | 9.1% |
| 3 | DensityOpt_lstm_core15_cold5_vote20 | 0.2490 | 29.1% | 8.3% |
| 4 | DensityOpt_lstm_h256w50_core15_cold5 | 0.2471 | 29.1% | 8.7% |
| 5 | LSTM_cov_h128_w30 | 0.2457 | 27.5% | 5.9% |
| 6 | LSTM_h64_w7 | 0.2457 | 27.5% | 5.9% |
| 7 | LSTM_cov_h128_w5 | 0.2454 | 29.1% | 9.1% |
| 8 | LSTM_h128_w15 | 0.2453 | 28.5% | 8.0% |
| 9 | LSTM_cov_h128_w40 | 0.2445 | 29.1% | 9.2% |
| 10 | xLSTM_cov_h256_w12cov | 0.2445 | 26.6% | 4.2% |

> Sharpe = 均值 - 0.5×标准差. 越高=越稳定可靠.

## 🔄 反转效应 (前一天Top→第二天平均回落20pp)


**今日回避** (昨天≥35%命中, 今天大概率回落):
- ~~AG_ChronosWithRegressor[bolt_small]_q0.3~~ (昨45%)
- ~~AG_DynamicOptimizedTheta_q0.3~~ (昨45%)
- ~~AG_AutoETS_q0.3~~ (昨45%)
- ~~LSTM_cov_h128_w8~~ (昨45%)
- ~~LSTM_cov_h256_w15~~ (昨45%)
- ~~AG_WeightedEnsemble_q0.2~~ (昨40%)
- ~~AG_TemporalFusionTransformer_q0.2~~ (昨40%)
- ~~AG_ChronosWithRegressor[bolt_small]_q0.1~~ (昨40%)