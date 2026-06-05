# 方法命中率统计 — 2026-06-06

**评估天数**: 144 | **有效方法**: 455 | **已剔除**: 35 | **基线**: 25%

> ⚠️ **可达性说明 (E100, 144天回测)**: KL8 每号≈i.i.d. Bernoulli(0.25), size-20 池期望命中 5.0; 历史最佳方法均值 ~6.5/20 (33%), 单日 max 8-9. **size-20 稳定命中 10-12 不可达** (结构上限). 目标1(大池冲命中数)见下方 size-30/35 共识池 (mean≈7.8/9.1, max 10/12); 目标2(选k中k全中)属彩票级长尾(0/9 回测). 推荐按 bootstrap 95%CI 下界排序, 而非单点命中率.

---


## 🎯 今日推荐 Top-3 (可靠性优先: CI下界 > 基线)

**#1 LSTM_cov_h128_w5**  [✅可靠]
- 命中率=29.4% | 95%CI[25.3%, 33.8%] | t=+2.0 | 历史17天
- 号码(20): `2, 5, 7, 9, 12, 13, 15, 16, 27, 34, 36, 50, 53, 54, 56, 63, 64, 71, 73, 75`

**#2 xLSTM_h256_w10**  [🟡待验]
- 命中率=28.5% | 95%CI[25.0%, 32.1%] | t=+1.8 | 历史17天
- 号码(20): `2, 5, 10, 14, 15, 16, 26, 27, 34, 45, 48, 51, 52, 56, 58, 60, 62, 65, 70, 73`

**#3 LSTM_h64_w7**  [🟡待验]
- 命中率=27.7% | 95%CI[25.0%, 30.3%] | t=+1.9 | 历史17天
- 号码(20): `1, 2, 5, 7, 9, 11, 12, 13, 18, 27, 34, 52, 53, 54, 56, 63, 64, 71, 73, 77`

> 选择逻辑: 先选 bootstrap 95%CI 下界 > 25% 的 reliable+ 方法, 其次 tentative+ (命中率>27%但历史<8天), 剔除 dead 与昨日反转回避. 三注已强制去相关(跨类别+池差异).


## 🎫 多注 max-of-3 (冲命中数最优实战打法)

| 注 | 方法 | 号码(20) |
|---|------|----------|
| P1 | LSTM_cov_h128_w5 | 2, 5, 7, 9, 12, 13, 15, 16, 27, 34, 36, 50, 53, 54, 56, 63, 64, 71, 73, 75 |
| P2 | xLSTM_h256_w10 | 2, 5, 10, 14, 15, 16, 26, 27, 34, 45, 48, 51, 52, 56, 58, 60, 62, 65, 70, 73 |
| P3 | LSTM_h64_w7 | 1, 2, 5, 7, 9, 11, 12, 13, 18, 27, 34, 52, 53, 54, 56, 63, 64, 71, 73, 77 |

**3注并集 (36号)** — 扫雷, 回测均值≈10命中(max 12):
- `1, 2, 5, 7, 9, 10, 11, 12, 13, 14, 15, 16, 18, 26, 27, 34, 36, 45, 48, 50, 51, 52, 53, 54, 56, 58, 60, 62, 63, 64, 65, 70, 71, 73, 75, 77`

> best-of-3≈6.9/20 (P≥8≈22%, max 8); 3注并集~36号≈10命中(max 12). 单池命中率不变(~32%), 但多注取最好的一注/并集能稳定提升**命中数** — 这是 size-20 上限下唯一可行的'更多命中'路径.


## 🎯 目标1 — 大池冲命中数 (共识 top-N)

**size-30** (回测 mean≈7.8, max 10):
- `1, 2, 5, 7, 9, 12, 13, 15, 16, 21, 25, 27, 32, 34, 44, 50, 52, 53, 54, 55, 56, 58, 59, 63, 64, 69, 71, 73, 77, 79`

**size-35** (回测 mean≈9.1, max 12):
- `1, 2, 5, 7, 9, 10, 12, 13, 14, 15, 16, 21, 25, 27, 32, 34, 35, 41, 44, 50, 52, 53, 54, 55, 56, 58, 59, 63, 64, 69, 71, 73, 77, 78, 79`

> ⚠️ 命中 15/30 在 9 天回测里**从未出现** (上限 ~10/30, ~12/35). 大池只提升命中**数**, 不提升命中**率**; 期望 ≈ size×33%.


## 🎰 目标2 — 小池全中 选k中k (高置信核)

| 选k | 共识高置信核 | overdue 备选 |
|---|---|---|
| 选7 | 2, 9, 12, 27, 34, 53, 63 | 13, 25, 42, 46, 58, 67, 80 |
| 选8 | 2, 5, 9, 12, 27, 34, 53, 63 | 13, 17, 25, 42, 46, 58, 67, 80 |
| 选9 | 2, 5, 9, 12, 27, 34, 53, 56, 63 | 8, 13, 17, 25, 42, 46, 58, 67, 80 |
| 选10 | 2, 5, 9, 12, 27, 34, 53, 56, 63, 71 | 8, 13, 17, 25, 42, 46, 58, 62, 67, 80 |

> ⚠️ **全中是彩票级长尾**: 随机 选7中7≈1/41000, 选10中10≈1/8.9M; 9 天回测 0 次全中. 此核为'最可能全中'的押注号, **非可达目标**. 理性当娱乐, 勿加注.


## 🔗 Top组合 (追求更高命中数)

**组合方法**: cov_h128_w5 + h256_w10

**并集 (32号)** — 命中数最大化:
- `2, 5, 7, 9, 10, 12, 13, 14, 15, 16, 26, 27, 34, 36, 45, 48, 50, 51, 52, 53, 54, 56, 58, 60, 62, 63, 64, 65, 70, 71, 73, 75`

**交集 (8号)** — 密度最高:
- `2, 5, 15, 16, 27, 34, 56, 73`

**三方并集 (36号)**:
- `1, 2, 5, 7, 9, 10, 11, 12, 13, 14, 15, 16, 18, 26, 27, 34, 36, 45, 48, 50, 51, 52, 53, 54, 56, 58, 60, 62, 63, 64, 65, 70, 71, 73, 75, 77`

## ⚡ 今日提醒

- **🔄 反转回避: 昨天Top 20个方法(≥35%)今天大概率回落**
  - AG_WeightedEnsemble_q0.6, AG_TemporalFusionTransformer_q0.6, AG_Chronos2_qmean, AG_Chronos2_q0.5, xLSTM_h256_w40
- **🔄 反转优先: 昨天低命中但历史强的1个方法今天可能反弹**
  - DensityOpt_lstm_h256w50_core15_cold5


## ⭐ 高命中方法追踪 (45+/50+) 与次日表现

> **诚实头条**: 所有方法在任意 45+ 命中日之后, **次日平均命中率 = 23.4%** (n=329 次) — 紧贴 25% 基线。45+/50+ 是孤立尖峰, **不预测明天** (E106/E107: 当日赢家每日重排, lag-k 自相关≈0)。下表用于识别'多次高命中但次日回落'的方法, 避免追昨日运气。

### 多次 45+ 命中的方法 (按次数排序)

| 方法 | 类别 | 45+次 | 50+次 | 次日均命中 | 次日n | 历史均 | CI下界 | 天数 | 判定 |
|------|------|------:|------:|------:|------:|------:|------:|----:|------|
| AG_DirectTabular_q0.1 | AG | 6 | 3 | 29.2% | 6 | 25.6% | 24.0% | 144 | 🎲 尖峰(次日回落) |
| AG_TemporalFusionTransformer_q0.6 | AG | 6 | 1 | 26.0% | 5 | 25.7% | 24.4% | 143 | 🎲 尖峰(次日回落) |
| AG_TemporalFusionTransformer_q0.9 | AG | 5 | 2 | 30.0% | 5 | 24.0% | 22.6% | 143 | 🎲 尖峰(次日回落) |
| AG_TemporalFusionTransformer_q0.5 | AG | 5 | 2 | 24.0% | 5 | 24.3% | 22.6% | 143 | 🎲 尖峰(次日回落) |
| AG_TemporalFusionTransformer_qmean | AG | 5 | 2 | 24.0% | 5 | 24.3% | 22.6% | 143 | 🎲 尖峰(次日回落) |
| AG_ChronosWithRegressor[bolt_small]_q0 | AG | 5 | 1 | 31.0% | 5 | 25.2% | 23.8% | 144 | 🎲 尖峰(次日回落) |
| AG_ChronosWithRegressor[bolt_small]_q0 | AG | 5 | 1 | 26.0% | 5 | 25.7% | 24.3% | 144 | 🎲 尖峰(次日回落) |
| AG_Chronos2SmallFineTuned_q0.7 | AG | 5 | 1 | 25.0% | 5 | 25.1% | 23.7% | 143 | 🎲 尖峰(次日回落) |
| AG_DirectTabular_q0.3 | AG | 5 | 0 | 31.0% | 5 | 26.2% | 24.8% | 144 | 🎲 尖峰(次日回落) |
| AG_Chronos2SmallFineTuned_q0.5 | AG | 5 | 0 | 26.0% | 5 | 25.4% | 24.1% | 143 | 🎲 尖峰(次日回落) |
| AG_Chronos2SmallFineTuned_qmean | AG | 5 | 0 | 26.0% | 5 | 25.4% | 24.1% | 143 | 🎲 尖峰(次日回落) |
| AG_ChronosWithRegressor[bolt_small]_q0 | AG | 5 | 0 | 23.0% | 5 | 24.2% | 22.8% | 144 | 🎲 尖峰(次日回落) |
| AG_DeepAR_q0.2 | AG | 5 | 0 | 23.0% | 5 | 24.6% | 23.2% | 143 | 🎲 尖峰(次日回落) |
| AG_WeightedEnsemble_q0.8 | AG | 4 | 3 | 25.0% | 4 | 24.9% | 23.3% | 144 | 🎲 尖峰(次日回落) |
| AG_Chronos2_q0.8 | AG | 4 | 1 | 31.2% | 4 | 26.4% | 24.9% | 144 | 🎲 尖峰(次日回落) |
| AG_DirectTabular_q0.2 | AG | 4 | 1 | 28.7% | 4 | 25.4% | 23.9% | 144 | 🎲 尖峰(次日回落) |
| AG_Chronos2SmallFineTuned_q0.3 | AG | 4 | 1 | 22.5% | 4 | 24.8% | 23.5% | 143 | 🎲 尖峰(次日回落) |
| AG_WeightedEnsemble_q0.3 | AG | 4 | 1 | 20.0% | 4 | 24.5% | 23.2% | 144 | 🎲 尖峰(次日回落) |
| AG_Chronos2SmallFineTuned_q0.1 | AG | 4 | 0 | 30.0% | 4 | 25.9% | 24.4% | 143 | 🎲 尖峰(次日回落) |
| AG_RecursiveTabular_q0.4 | AG | 4 | 0 | 30.0% | 4 | 24.5% | 23.3% | 144 | 🎲 尖峰(次日回落) |
| AG_SeasonalNaive_q0.4 | AG | 4 | 0 | 27.5% | 4 | 24.0% | 22.5% | 144 | 🎲 尖峰(次日回落) |
| AG_DeepAR_q0.6 | AG | 4 | 0 | 25.0% | 4 | 25.2% | 23.9% | 143 | 🎲 尖峰(次日回落) |
| AG_TemporalFusionTransformer_q0.1 | AG | 4 | 0 | 25.0% | 4 | 23.5% | 22.3% | 143 | 🗑️ 忽略 |
| AG_WeightedEnsemble_q0.2 | AG | 4 | 0 | 23.8% | 4 | 24.1% | 22.7% | 144 | 🎲 尖峰(次日回落) |
| AG_Chronos2_q0.6 | AG | 3 | 2 | 26.7% | 3 | 26.2% | 24.8% | 144 | 🎲 尖峰(次日回落) |

### 🗑️ 建议忽略 (长期低命中, n≥20 且 CI 上界 ≤ 25%): 35 个

| 方法 | 类别 | 历史均命中 | CI上界 | 天数 | 原因 |
|------|------|------:|------:|----:|------|
| E97_ranked_seeds | E97 | 0.0% | 0.0% | 17 | dead (机制退化/统计性低于随机) |
| Sparse_NPTS_s20 | Sparse | 19.7% | 23.2% | 17 | dead (机制退化/统计性低于随机) |
| DensityOpt_sparse_npts_only_25 | DensityOpt | 20.2% | 23.2% | 17 | dead (机制退化/统计性低于随机) |
| DensityOpt_sparse_npts_only_20 | DensityOpt | 20.3% | 23.8% | 17 | dead (机制退化/统计性低于随机) |
| Sparse_NPTS_s40 | Sparse | 20.3% | 23.8% | 17 | dead (机制退化/统计性低于随机) |
| AG_SeasonalNaive_q0.1 | AG | 20.4% | 21.7% | 144 | dead (机制退化/统计性低于随机) |
| AG_SeasonalNaive_q0.9 | AG | 21.0% | 22.4% | 144 | dead (机制退化/统计性低于随机) |
| DensityOpt_nf_deepar_only_20 | DensityOpt | 21.2% | 23.5% | 17 | dead (机制退化/统计性低于随机) |
| NF_DeepAR_Bernoulli | NF | 21.2% | 23.5% | 17 | dead (机制退化/统计性低于随机) |
| AG_DirectTabular_q0.9 | AG | 21.5% | 22.7% | 144 | dead (机制退化/统计性低于随机) |
| Sparse_Theta_s10 | Sparse | 21.8% | 25.9% | 17 | dead (机制退化/统计性低于随机) |
| AG_RecursiveTabular_q0.1 | AG | 21.8% | 23.1% | 144 | dead (机制退化/统计性低于随机) |
| AG_RecursiveTabular_q0.9 | AG | 22.1% | 23.5% | 144 | dead (机制退化/统计性低于随机) |
| AG_SeasonalNaive_q0.2 | AG | 22.1% | 23.5% | 144 | dead (机制退化/统计性低于随机) |
| AG_DeepAR_q0.9 | AG | 22.2% | 23.4% | 143 | dead (机制退化/统计性低于随机) |
| AG_SeasonalNaive_q0.8 | AG | 22.4% | 23.6% | 144 | dead (机制退化/统计性低于随机) |
| AG_RecursiveTabular_q0.2 | AG | 22.5% | 24.0% | 144 | dead (机制退化/统计性低于随机) |
| Sparse_ETS_s20 | Sparse | 22.7% | 27.9% | 17 | dead (机制退化/统计性低于随机) |
| Sparse_Theta_s20 | Sparse | 22.7% | 27.9% | 17 | dead (机制退化/统计性低于随机) |
| DensityOpt_lstm_freq_sel25_a05 | DensityOpt | 22.8% | 26.1% | 17 | dead (机制退化/统计性低于随机) |
| DensityOpt_lstm_freq_sel25_a10 | DensityOpt | 22.8% | 26.1% | 17 | dead (机制退化/统计性低于随机) |
| DensityOpt_recency_d080_pure_20 | DensityOpt | 22.9% | 26.8% | 17 | dead (机制退化/统计性低于随机) |
| AG_SeasonalNaive_q0.7 | AG | 23.1% | 24.5% | 144 | dead (机制退化/统计性低于随机) |
| AG_RecursiveTabular_q0.3 | AG | 23.2% | 24.6% | 144 | dead (机制退化/统计性低于随机) |
| AG_RecursiveTabular_q0.7 | AG | 23.2% | 24.6% | 144 | dead (机制退化/统计性低于随机) |

## 🏆 命中率 Top-30 (已剔除 dead 方法)

> 排名按全样本命中率 (CI 下界判可靠); `近14期` = 最近 14 期命中率 (描述性近况, 非预测), 与全样本对比看趋势.

| # | 方法 | 类别 | 天数 | 命中率 | 95%CI | 可靠性 | 最高 | 趋势 | 近14期 |
|---|------|------|------|--------|-------|------|------|------|------|
| 1 | LSTM_cov_h128_w40 | LSTM | 17 | **29.7%** | [25%,34%] | ✅reliable+ | 10 | → | 30% (14d) |
| 2 | LSTM_cov_h128_w5 | LSTM | 17 | **29.4%** | [25%,34%] | ✅reliable+ | 10 | → | 29% (14d) |
| 3 | DensityOpt_lstm_core17_cold5_22 | DensityOpt | 17 | **29.1%** | [25%,33%] | 🟡tentative+ | 10 | → | 30% (14d) |
| 4 | DensityOpt_lstm_recent10_core17_cold5_ | DensityOpt | 17 | **29.1%** | [25%,33%] | 🟡tentative+ | 10 | → | 30% (14d) |
| 5 | LSTM_cov_h256_w5 | LSTM | 17 | **29.1%** | [24%,33%] | 🟡tentative+ | 10 | → | 30% (14d) |
| 6 | LSTM_h128_w15 | LSTM | 18 | **28.9%** | [25%,33%] | 🟡tentative+ | 8 | → | 30% (14d) |
| 7 | xLSTM_h256_w10 | xLSTM | 17 | **28.5%** | [25%,32%] | 🟡tentative+ | 9 | → | 28% (14d) |
| 8 | xLSTM_cov_h96_w20cov | xLSTM | 17 | **28.5%** | [24%,33%] | 🟡tentative+ | 8 | → | 27% (14d) |
| 9 | DensityOpt_lstm_core15_cold5_vote20 | DensityOpt | 17 | **28.5%** | [25%,32%] | 🟡tentative+ | 8 | → | 29% (14d) |
| 10 | xLSTM_h128_w20 | xLSTM | 17 | **28.2%** | [24%,33%] | 🟡tentative+ | 9 | → | 28% (14d) |
| 11 | xLSTM_cov_h128_w10cov | xLSTM | 17 | **28.2%** | [24%,32%] | 🟡tentative+ | 9 | → | 30% (14d) |
| 12 | DensityOpt_lstm_h256w50_core15_cold5 | DensityOpt | 17 | **28.2%** | [24%,33%] | 🟡tentative+ | 8 | → | 29% (14d) |
| 13 | LSTM_h64_w8 | LSTM | 17 | **27.9%** | [25%,31%] | 🟡tentative+ | 8 | → | 29% (14d) |
| 14 | xLSTM_h64_w60 | xLSTM | 17 | **27.9%** | [22%,33%] | 🟡tentative+ | 10 | → | 29% (14d) |
| 15 | xLSTM_h256_w60 | xLSTM | 17 | **27.9%** | [23%,33%] | 🟡tentative+ | 8 | → | 29% (14d) |
| 16 | LSTM_cov_h64_w5 | LSTM | 17 | **27.9%** | [24%,31%] | 🟡tentative+ | 8 | → | 29% (14d) |
| 17 | DensityOpt_lstm_core17_overdue5_22 | DensityOpt | 17 | **27.8%** | [24%,31%] | 🟡tentative+ | 9 | → | 29% (14d) |
| 18 | DensityOpt_joint_core17_cold5_22 | DensityOpt | 17 | **27.8%** | [24%,32%] | 🟡tentative+ | 9 | → | 29% (14d) |
| 19 | LSTM_h256_w30 | LSTM | 18 | **27.8%** | [24%,31%] | 🟡tentative+ | 8 | → | 28% (14d) |
| 20 | LSTM_h64_w7 | LSTM | 17 | **27.7%** | [25%,30%] | 🟡tentative+ | 7 | → | 29% (14d) |
| 21 | LSTM_h128_w5 | LSTM | 17 | **27.7%** | [24%,31%] | 🟡tentative+ | 8 | → | 28% (14d) |
| 22 | LSTM_h192_w12 | LSTM | 17 | **27.7%** | [24%,31%] | 🟡tentative+ | 8 | → | 29% (14d) |
| 23 | LSTM_h192_w15 | LSTM | 17 | **27.7%** | [23%,33%] | 🟡tentative+ | 10 | → | 29% (14d) |
| 24 | LSTM_cov_h64_w60 | LSTM | 17 | **27.7%** | [24%,31%] | 🟡tentative+ | 8 | → | 29% (14d) |
| 25 | LSTM_cov_h128_w30 | LSTM | 17 | **27.7%** | [25%,30%] | 🟡tentative+ | 7 | → | 28% (14d) |
| 26 | LSTM_cov_h192_w7 | LSTM | 17 | **27.7%** | [24%,31%] | 🟡tentative+ | 8 | → | 28% (14d) |
| 27 | LSTM_cov_h192_w8 | LSTM | 17 | **27.7%** | [24%,32%] | 🟡tentative+ | 8 | → | 28% (14d) |
| 28 | xLSTM_cov_h128_w60cov | xLSTM | 17 | **27.7%** | [24%,31%] | 🟡tentative+ | 8 | → | 28% (14d) |
| 29 | DensityOpt_joint_core20_cold5_25 | DensityOpt | 17 | **27.5%** | [24%,32%] | 🟡tentative+ | 10 | → | 29% (14d) |
| 30 | DensityOpt_lstm_vote25_replace5_cold | DensityOpt | 17 | **27.5%** | [24%,32%] | 🟡tentative+ | 10 | → | 29% (14d) |

## 📊 各类别最佳方法

- **AG**: AG_Chronos2_q0.4 — 26.5% (均5.3/20, max=9, 趋势↓)
- **LSTM**: LSTM_cov_h128_w40 — 29.7% (均5.9/20, max=10, 趋势→)
- **LSTM**: LSTM_cov_h128_w40 — 29.7% (均5.9/20, max=10, 趋势→)
- **xLSTM**: xLSTM_h256_w10 — 28.5% (均5.7/20, max=9, 趋势→)
- **NF**: NF_PatchTST_MAE — 24.1% (均4.8/20, max=9, 趋势→)
- **DensityOpt**: DensityOpt_lstm_core17_cold5_22 — 29.1% (均6.4/22, max=10, 趋势→)

## 🗑️ 已剔除方法 (35个, 不进入排名/推荐)

| 方法 | 命中率 | 天数 | CI上界 | 剔除原因 |
|------|--------|------|--------|----------|
| E97_ranked_seeds | 0.0% | 17 | 0.0% | mechanism-degenerate |
| Sparse_NPTS_s20 | 19.7% | 17 | 23.2% | mechanism-degenerate |
| DensityOpt_sparse_npts_only_25 | 20.2% | 17 | 23.2% | mechanism-degenerate |
| Sparse_NPTS_s40 | 20.3% | 17 | 23.8% | mechanism-degenerate |
| DensityOpt_sparse_npts_only_20 | 20.3% | 17 | 23.8% | mechanism-degenerate |
| AG_SeasonalNaive_q0.1 | 20.4% | 144 | 21.7% | statistically-dead (n=144, CI_hi=0.217<0.25) |
| AG_SeasonalNaive_q0.9 | 21.0% | 144 | 22.4% | statistically-dead (n=144, CI_hi=0.224<0.25) |
| NF_DeepAR_Bernoulli | 21.2% | 17 | 23.5% | mechanism-degenerate |
| DensityOpt_nf_deepar_only_20 | 21.2% | 17 | 23.5% | mechanism-degenerate |
| AG_DirectTabular_q0.9 | 21.5% | 144 | 22.7% | statistically-dead (n=144, CI_hi=0.227<0.25) |
| Sparse_Theta_s10 | 21.8% | 17 | 25.9% | mechanism-degenerate |
| AG_RecursiveTabular_q0.1 | 21.8% | 144 | 23.1% | statistically-dead (n=144, CI_hi=0.231<0.25) |
| AG_RecursiveTabular_q0.9 | 22.1% | 144 | 23.5% | statistically-dead (n=144, CI_hi=0.235<0.25) |
| AG_SeasonalNaive_q0.2 | 22.1% | 144 | 23.5% | statistically-dead (n=144, CI_hi=0.235<0.25) |
| AG_DeepAR_q0.9 | 22.2% | 143 | 23.4% | statistically-dead (n=143, CI_hi=0.234<0.25) |
| AG_SeasonalNaive_q0.8 | 22.4% | 144 | 23.6% | statistically-dead (n=144, CI_hi=0.236<0.25) |
| AG_RecursiveTabular_q0.2 | 22.5% | 144 | 24.0% | statistically-dead (n=144, CI_hi=0.240<0.25) |
| Sparse_Theta_s20 | 22.7% | 17 | 27.9% | mechanism-degenerate |
| Sparse_ETS_s20 | 22.7% | 17 | 27.9% | mechanism-degenerate |
| DensityOpt_lstm_freq_sel25_a05 | 22.8% | 17 | 26.1% | mechanism-degenerate |
| DensityOpt_lstm_freq_sel25_a10 | 22.8% | 17 | 26.1% | mechanism-degenerate |
| DensityOpt_recency_d080_pure_20 | 22.9% | 17 | 26.8% | mechanism-degenerate |
| AG_SeasonalNaive_q0.7 | 23.1% | 144 | 24.5% | statistically-dead (n=144, CI_hi=0.245<0.25) |
| AG_RecursiveTabular_q0.3 | 23.2% | 144 | 24.6% | statistically-dead (n=144, CI_hi=0.247<0.25) |
| AG_RecursiveTabular_q0.7 | 23.2% | 144 | 24.6% | statistically-dead (n=144, CI_hi=0.246<0.25) |
| AG_RecursiveTabular_q0.8 | 23.2% | 144 | 24.6% | statistically-dead (n=144, CI_hi=0.246<0.25) |
| DensityOpt_recency_d095_pure_20 | 23.2% | 17 | 27.1% | mechanism-degenerate |
| AG_DirectTabular_q0.8 | 23.3% | 144 | 24.6% | statistically-dead (n=144, CI_hi=0.245<0.25) |
| AG_WeightedEnsemble_q0.9 | 23.3% | 144 | 24.9% | statistically-dead (n=144, CI_hi=0.249<0.25) |
| AG_Chronos2_q0.1 | 23.4% | 144 | 24.8% | statistically-dead (n=144, CI_hi=0.248<0.25) |
| AG_RecursiveTabular_q0.6 | 23.5% | 144 | 24.7% | statistically-dead (n=144, CI_hi=0.247<0.25) |
| AG_TemporalFusionTransformer_q0.1 | 23.5% | 143 | 24.9% | statistically-dead (n=143, CI_hi=0.249<0.25) |
| Sparse_Theta_s40 | 23.5% | 17 | 27.4% | mechanism-degenerate |
| AG_Chronos2_qmean | 23.6% | 144 | 24.9% | statistically-dead (n=144, CI_hi=0.249<0.25) |
| AG_Chronos2_q0.5 | 23.6% | 144 | 24.9% | statistically-dead (n=144, CI_hi=0.249<0.25) |

## 🔗 组合建议

以下方法命中率高且来自不同类别，适合组合使用:

- **LSTM_cov_h128_w40** (LSTM) — 29.7%
- **DensityOpt_lstm_core17_cold5_22** (DensityOpt) — 29.1%
- **xLSTM_h256_w10** (xLSTM) — 28.5%

## 📐 Sharpe稳定性 Top-10 (均值高+波动小)

| # | 方法 | Sharpe | 均值 | 标准差 |
|---|------|--------|------|--------|
| 1 | LSTM_cov_h128_w40 | 0.2505 | 29.7% | 9.3% |
| 2 | LSTM_cov_h128_w5 | 0.2497 | 29.4% | 8.9% |
| 3 | LSTM_h128_w15 | 0.2493 | 28.9% | 7.9% |
| 4 | LSTM_cov_h128_w30 | 0.2479 | 27.6% | 5.7% |
| 5 | LSTM_h64_w7 | 0.2479 | 27.6% | 5.7% |
| 6 | LSTM_h64_w8 | 0.2473 | 27.9% | 6.4% |
| 7 | DensityOpt_lstm_core17_cold5_22 | 0.2466 | 29.1% | 9.0% |
| 8 | DensityOpt_lstm_recent10_core17_cold5_22 | 0.2466 | 29.1% | 9.0% |
| 9 | xLSTM_h256_w10 | 0.2462 | 28.5% | 7.8% |
| 10 | LSTM_cov_h256_w5 | 0.2448 | 29.1% | 9.3% |

> Sharpe = 均值 - 0.5×标准差. 越高=越稳定可靠.

## 🔄 反转效应 (前一天Top→第二天平均回落20pp)


**今日回避** (昨天≥35%命中, 今天大概率回落):
- ~~AG_WeightedEnsemble_q0.6~~ (昨45%)
- ~~AG_TemporalFusionTransformer_q0.6~~ (昨45%)
- ~~AG_Chronos2_qmean~~ (昨45%)
- ~~AG_Chronos2_q0.5~~ (昨45%)
- ~~xLSTM_h256_w40~~ (昨45%)
- ~~LSTM_cov_h128_w3~~ (昨45%)
- ~~xLSTM_cov_h128_w50cov~~ (昨45%)
- ~~xLSTM_cov_h256_w15cov~~ (昨45%)

**今日优先** (昨天低命中但历史强, 反弹信号):
- **DensityOpt_lstm_h256w50_core15_cold5** (历史28.2%, 昨15%→反弹)