# 方法命中率统计 — 2026-06-02

**评估天数**: 140 | **有效方法**: 456 | **已剔除**: 34 | **基线**: 25%

> ⚠️ **可达性说明 (E100, 140天回测)**: KL8 每号≈i.i.d. Bernoulli(0.25), size-20 池期望命中 5.0; 历史最佳方法均值 ~6.5/20 (33%), 单日 max 8-9. **size-20 稳定命中 10-12 不可达** (结构上限). 目标1(大池冲命中数)见下方 size-30/35 共识池 (mean≈7.8/9.1, max 10/12); 目标2(选k中k全中)属彩票级长尾(0/9 回测). 推荐按 bootstrap 95%CI 下界排序, 而非单点命中率.

---


## 🎯 今日推荐 Top-3 (可靠性优先: CI下界 > 基线)

**#1 xLSTM_h256_w10**  [✅可靠]
- 命中率=29.6% | 95%CI[26.2%, 33.5%] | t=+2.3 | 历史13天
- 号码(20): `5, 7, 9, 11, 13, 15, 18, 25, 32, 35, 42, 45, 52, 54, 58, 59, 60, 62, 69, 77`

**#2 DensityOpt_lstm_blk10_sel28_overdue7_35**  [✅可靠]
- 命中率=27.5% | 95%CI[25.9%, 28.8%] | t=+3.2 | 历史13天
- 号码(35): `3, 5, 9, 10, 11, 13, 14, 20, 21, 25, 26, 32, 33, 35, 36, 37, 39, 42, 43, 44, 46, 48, 55, 57, 59, 61, 64, 68, 69, 70, 72, 77, 78, 79, 80`

**#3 AG_Chronos2_q0.4**  [✅可靠]
- 命中率=26.6% | 95%CI[25.3%, 28.1%] | t=+2.3 | 历史140天
- 号码(20): `2, 6, 10, 13, 17, 21, 25, 29, 33, 37, 41, 44, 48, 52, 56, 61, 65, 69, 73, 77`

> 选择逻辑: 先选 bootstrap 95%CI 下界 > 25% 的 reliable+ 方法, 其次 tentative+ (命中率>27%但历史<8天), 剔除 dead 与昨日反转回避. 三注已强制去相关(跨类别+池差异).


## 🎫 多注 max-of-3 (冲命中数最优实战打法)

| 注 | 方法 | 号码(20) |
|---|------|----------|
| P1 | xLSTM_h256_w10 | 5, 7, 9, 11, 13, 15, 18, 25, 32, 35, 42, 45, 52, 54, 58, 59, 60, 62, 69, 77 |
| P2 | LSTM_cov_h128_w30 | 2, 7, 9, 12, 15, 21, 27, 34, 44, 50, 52, 53, 54, 56, 57, 59, 63, 64, 71, 73 |
| P3 | xLSTM_cov_h128_w10cov | 7, 8, 9, 14, 18, 21, 32, 34, 37, 44, 45, 47, 50, 52, 56, 63, 64, 66, 70, 73 |

**3注并集 (40号)** — 扫雷, 回测均值≈10命中(max 12):
- `2, 5, 7, 8, 9, 11, 12, 13, 14, 15, 18, 21, 25, 27, 32, 34, 35, 37, 42, 44, 45, 47, 50, 52, 53, 54, 56, 57, 58, 59, 60, 62, 63, 64, 66, 69, 70, 71, 73, 77`

> best-of-3≈6.9/20 (P≥8≈22%, max 8); 3注并集~36号≈10命中(max 12). 单池命中率不变(~32%), 但多注取最好的一注/并集能稳定提升**命中数** — 这是 size-20 上限下唯一可行的'更多命中'路径.


## 🎯 目标1 — 大池冲命中数 (共识 top-N)

**size-30** (回测 mean≈7.8, max 10):
- `2, 5, 7, 9, 10, 12, 13, 14, 20, 21, 25, 26, 27, 32, 33, 37, 43, 46, 48, 52, 53, 56, 59, 61, 63, 64, 70, 71, 72, 79`

**size-35** (回测 mean≈9.1, max 12):
- `2, 5, 7, 9, 10, 12, 13, 14, 15, 20, 21, 25, 26, 27, 32, 33, 34, 36, 37, 43, 46, 48, 52, 53, 54, 56, 59, 61, 63, 64, 68, 70, 71, 72, 79`

> ⚠️ 命中 15/30 在 9 天回测里**从未出现** (上限 ~10/30, ~12/35). 大池只提升命中**数**, 不提升命中**率**; 期望 ≈ size×33%.


## 🎰 目标2 — 小池全中 选k中k (高置信核)

| 选k | 共识高置信核 | overdue 备选 |
|---|---|---|
| 选7 | 5, 13, 21, 25, 32, 64, 79 | 5, 25, 43, 46, 55, 68, 78 |
| 选8 | 5, 13, 21, 25, 32, 46, 64, 79 | 5, 25, 43, 46, 55, 58, 68, 78 |
| 选9 | 5, 13, 21, 25, 26, 32, 46, 64, 79 | 5, 25, 43, 46, 55, 58, 68, 78, 80 |
| 选10 | 5, 13, 21, 25, 26, 32, 33, 46, 64, 79 | 5, 25, 32, 43, 46, 55, 58, 68, 78, 80 |

> ⚠️ **全中是彩票级长尾**: 随机 选7中7≈1/41000, 选10中10≈1/8.9M; 9 天回测 0 次全中. 此核为'最可能全中'的押注号, **非可达目标**. 理性当娱乐, 勿加注.


## 🔗 Top组合 (追求更高命中数)

**组合方法**: h256_w10 + lstm_blk10_sel28_overdue7_35

**并集 (44号)** — 命中数最大化:
- `3, 5, 7, 9, 10, 11, 13, 14, 15, 18, 20, 21, 25, 26, 32, 33, 35, 36, 37, 39, 42, 43, 44, 45, 46, 48, 52, 54, 55, 57, 58, 59, 60, 61, 62, 64, 68, 69, 70, 72, 77, 78, 79, 80`

**交集 (11号)** — 密度最高:
- `5, 9, 11, 13, 25, 32, 35, 42, 59, 69, 77`

**三方并集 (52号)**:
- `2, 3, 5, 6, 7, 9, 10, 11, 13, 14, 15, 17, 18, 20, 21, 25, 26, 29, 32, 33, 35, 36, 37, 39, 41, 42, 43, 44, 45, 46, 48, 52, 54, 55, 56, 57, 58, 59, 60, 61, 62, 64, 65, 68, 69, 70, 72, 73, 77, 78, 79, 80`

## ⚡ 今日提醒

- **📈 37个方法近期上升趋势**
  - xLSTM_h64_w60, xLSTM_h128_w15, xLSTM_cov_h128_w5cov, xLSTM_cov_h128_w10cov, DensityOpt_cov3_sel17_20
- **📉 24个方法近期下降**
  - AG_DynamicOptimizedTheta_q0.3, AG_AutoETS_q0.3, xLSTM_h64_w5, xLSTM_h128_w20, AG_DynamicOptimizedTheta_q0.2
- **⭐ 1个方法≥50%天命中率>35%**
  - xLSTM_cov_h96_w20cov
- **🔄 反转回避: 昨天Top 20个方法(≥35%)今天大概率回落**
  - xLSTM_h128_w15, xLSTM_h256_w40, xLSTM_cov_h64_w12cov, DensityOpt_cov3_sel17_20, DensityOpt_cov3_blk3_sel14_ov2_22


## ⭐ 高命中方法追踪 (45+/50+) 与次日表现

> **诚实头条**: 所有方法在任意 45+ 命中日之后, **次日平均命中率 = 23.8%** (n=294 次) — 紧贴 25% 基线。45+/50+ 是孤立尖峰, **不预测明天** (E106/E107: 当日赢家每日重排, lag-k 自相关≈0)。下表用于识别'多次高命中但次日回落'的方法, 避免追昨日运气。

### 多次 45+ 命中的方法 (按次数排序)

| 方法 | 类别 | 45+次 | 50+次 | 次日均命中 | 次日n | 历史均 | CI下界 | 天数 | 判定 |
|------|------|------:|------:|------:|------:|------:|------:|----:|------|
| AG_DirectTabular_q0.1 | AG | 6 | 3 | 29.2% | 6 | 25.6% | 24.0% | 140 | 🎲 尖峰(次日回落) |
| AG_TemporalFusionTransformer_q0.9 | AG | 5 | 2 | 30.0% | 5 | 24.0% | 22.6% | 139 | 🎲 尖峰(次日回落) |
| AG_TemporalFusionTransformer_q0.5 | AG | 5 | 2 | 24.0% | 5 | 24.3% | 22.8% | 139 | 🎲 尖峰(次日回落) |
| AG_TemporalFusionTransformer_qmean | AG | 5 | 2 | 24.0% | 5 | 24.3% | 22.8% | 139 | 🎲 尖峰(次日回落) |
| AG_ChronosWithRegressor[bolt_small]_q0 | AG | 5 | 1 | 31.0% | 5 | 25.1% | 23.8% | 140 | 🎲 尖峰(次日回落) |
| AG_TemporalFusionTransformer_q0.6 | AG | 5 | 1 | 26.0% | 5 | 25.6% | 24.1% | 139 | 🎲 尖峰(次日回落) |
| AG_Chronos2SmallFineTuned_q0.7 | AG | 5 | 1 | 25.0% | 5 | 25.3% | 23.8% | 139 | 🎲 尖峰(次日回落) |
| AG_ChronosWithRegressor[bolt_small]_q0 | AG | 5 | 0 | 23.0% | 5 | 24.4% | 23.0% | 140 | 🎲 尖峰(次日回落) |
| AG_DeepAR_q0.2 | AG | 5 | 0 | 22.5% | 4 | 24.7% | 23.2% | 139 | 🎲 尖峰(次日回落) |
| AG_WeightedEnsemble_q0.8 | AG | 4 | 3 | 25.0% | 4 | 25.1% | 23.6% | 140 | 🎲 尖峰(次日回落) |
| AG_Chronos2_q0.8 | AG | 4 | 1 | 31.2% | 4 | 26.5% | 25.1% | 140 | 🎲 尖峰(次日回落) |
| AG_ChronosWithRegressor[bolt_small]_q0 | AG | 4 | 1 | 28.7% | 4 | 25.6% | 24.3% | 140 | 🎲 尖峰(次日回落) |
| AG_DirectTabular_q0.2 | AG | 4 | 1 | 28.7% | 4 | 25.3% | 23.9% | 140 | 🎲 尖峰(次日回落) |
| AG_Chronos2SmallFineTuned_q0.3 | AG | 4 | 1 | 22.5% | 4 | 24.8% | 23.4% | 139 | 🎲 尖峰(次日回落) |
| AG_WeightedEnsemble_q0.3 | AG | 4 | 1 | 20.0% | 4 | 24.3% | 22.9% | 140 | 🎲 尖峰(次日回落) |
| AG_Chronos2SmallFineTuned_q0.1 | AG | 4 | 0 | 30.0% | 4 | 26.3% | 24.9% | 139 | 🎲 尖峰(次日回落) |
| AG_DirectTabular_q0.3 | AG | 4 | 0 | 30.0% | 4 | 26.1% | 24.7% | 140 | 🎲 尖峰(次日回落) |
| AG_RecursiveTabular_q0.4 | AG | 4 | 0 | 30.0% | 4 | 24.4% | 23.1% | 140 | 🎲 尖峰(次日回落) |
| AG_SeasonalNaive_q0.4 | AG | 4 | 0 | 27.5% | 4 | 24.1% | 22.8% | 140 | 🎲 尖峰(次日回落) |
| AG_Chronos2SmallFineTuned_q0.5 | AG | 4 | 0 | 26.2% | 4 | 25.2% | 23.9% | 139 | 🎲 尖峰(次日回落) |
| AG_Chronos2SmallFineTuned_qmean | AG | 4 | 0 | 26.2% | 4 | 25.2% | 23.9% | 139 | 🎲 尖峰(次日回落) |
| AG_TemporalFusionTransformer_q0.1 | AG | 4 | 0 | 25.0% | 4 | 23.7% | 22.3% | 139 | 🎲 尖峰(次日回落) |
| AG_WeightedEnsemble_q0.2 | AG | 4 | 0 | 23.8% | 4 | 24.0% | 22.6% | 140 | 🎲 尖峰(次日回落) |
| AG_Chronos2_q0.6 | AG | 3 | 2 | 26.7% | 3 | 26.3% | 24.9% | 140 | 🎲 尖峰(次日回落) |
| AG_Chronos2SmallFineTuned_q0.9 | AG | 3 | 2 | 21.7% | 3 | 25.6% | 24.2% | 139 | 🎲 尖峰(次日回落) |

### 🗑️ 建议忽略 (长期低命中, n≥20 且 CI 上界 ≤ 25%): 34 个

| 方法 | 类别 | 历史均命中 | CI上界 | 天数 | 原因 |
|------|------|------:|------:|----:|------|
| E97_ranked_seeds | E97 | 0.0% | 0.0% | 13 | dead (机制退化/统计性低于随机) |
| AG_SeasonalNaive_q0.1 | AG | 20.4% | 21.8% | 140 | dead (机制退化/统计性低于随机) |
| AG_SeasonalNaive_q0.9 | AG | 21.0% | 22.4% | 140 | dead (机制退化/统计性低于随机) |
| DensityOpt_sparse_npts_only_25 | DensityOpt | 21.4% | 25.0% | 13 | dead (机制退化/统计性低于随机) |
| AG_DirectTabular_q0.9 | AG | 21.5% | 22.8% | 140 | dead (机制退化/统计性低于随机) |
| DensityOpt_nf_deepar_only_20 | DensityOpt | 21.5% | 23.8% | 13 | dead (机制退化/统计性低于随机) |
| NF_DeepAR_Bernoulli | NF | 21.5% | 23.8% | 13 | dead (机制退化/统计性低于随机) |
| Sparse_NPTS_s20 | Sparse | 21.5% | 25.4% | 13 | dead (机制退化/统计性低于随机) |
| Sparse_NPTS_s40 | Sparse | 21.5% | 25.4% | 13 | dead (机制退化/统计性低于随机) |
| AG_RecursiveTabular_q0.1 | AG | 21.8% | 23.0% | 140 | dead (机制退化/统计性低于随机) |
| DensityOpt_sparse_npts_only_20 | DensityOpt | 21.9% | 25.8% | 13 | dead (机制退化/统计性低于随机) |
| Sparse_Theta_s10 | Sparse | 21.9% | 26.9% | 13 | dead (机制退化/统计性低于随机) |
| AG_SeasonalNaive_q0.2 | AG | 22.1% | 23.3% | 140 | dead (机制退化/统计性低于随机) |
| AG_RecursiveTabular_q0.9 | AG | 22.1% | 23.6% | 140 | dead (机制退化/统计性低于随机) |
| AG_DeepAR_q0.9 | AG | 22.2% | 23.6% | 139 | dead (机制退化/统计性低于随机) |
| AG_RecursiveTabular_q0.2 | AG | 22.5% | 23.8% | 140 | dead (机制退化/统计性低于随机) |
| AG_SeasonalNaive_q0.8 | AG | 22.6% | 23.9% | 140 | dead (机制退化/统计性低于随机) |
| DensityOpt_recency_d080_pure_20 | DensityOpt | 22.7% | 27.7% | 13 | dead (机制退化/统计性低于随机) |
| DensityOpt_recency_d095_pure_20 | DensityOpt | 22.7% | 27.7% | 13 | dead (机制退化/统计性低于随机) |
| Sparse_ETS_s20 | Sparse | 22.7% | 28.8% | 13 | dead (机制退化/统计性低于随机) |
| Sparse_Theta_s20 | Sparse | 22.7% | 28.8% | 13 | dead (机制退化/统计性低于随机) |
| Sparse_Theta_s40 | Sparse | 22.7% | 27.7% | 13 | dead (机制退化/统计性低于随机) |
| AG_SeasonalNaive_q0.7 | AG | 22.9% | 24.2% | 140 | dead (机制退化/统计性低于随机) |
| AG_DirectTabular_q0.8 | AG | 23.0% | 24.4% | 140 | dead (机制退化/统计性低于随机) |
| AG_RecursiveTabular_q0.7 | AG | 23.2% | 24.5% | 140 | dead (机制退化/统计性低于随机) |

## 🏆 命中率 Top-30 (已剔除 dead 方法)

| # | 方法 | 类别 | 天数 | 命中率 | 95%CI | 可靠性 | 最高 | 趋势 | 近期 |
|---|------|------|------|--------|-------|------|------|------|------|
| 1 | xLSTM_h256_w10 | xLSTM | 13 | **29.6%** | [26%,33%] | ✅reliable+ | 9 | → | 6/6/6 |
| 2 | DensityOpt_lstm_core17_cold5_22 | DensityOpt | 13 | **29.4%** | [24%,35%] | 🟡tentative+ | 10 | → | 10/3/5 |
| 3 | DensityOpt_lstm_recent10_core17_cold5_ | DensityOpt | 13 | **29.4%** | [24%,35%] | 🟡tentative+ | 10 | → | 10/3/5 |
| 4 | LSTM_cov_h128_w40 | LSTM | 13 | **28.8%** | [23%,34%] | 🟡tentative+ | 10 | → | 10/2/6 |
| 5 | xLSTM_cov_h96_w20cov | xLSTM | 13 | **28.8%** | [23%,34%] | 🟡tentative+ | 8 | → | 7/4/5 |
| 6 | DensityOpt_lstm_h256w50_core15_cold5 | DensityOpt | 13 | **28.8%** | [23%,34%] | 🟡tentative+ | 8 | 📉 | 8/3/4 |
| 7 | LSTM_cov_h256_w5 | LSTM | 13 | **28.5%** | [23%,34%] | 🟡tentative+ | 10 | → | 10/2/6 |
| 8 | DensityOpt_lstm_core15_cold5_vote20 | DensityOpt | 13 | **28.5%** | [23%,33%] | 🟡tentative+ | 8 | 📉 | 8/3/4 |
| 9 | DensityOpt_lstm_staple_b15_sel16_overd | DensityOpt | 13 | **28.5%** | [23%,33%] | 🟡tentative+ | 9 | 📈 | 8/3/8 |
| 10 | DensityOpt_lstm_staple_b1_sel14_overdu | DensityOpt | 13 | **28.4%** | [22%,34%] | 🟡tentative+ | 8 | 📈 | 6/3/7 |
| 11 | xLSTM_h64_w60 | xLSTM | 13 | **28.1%** | [22%,35%] | 🟡tentative+ | 10 | 📈 | 5/8/9 |
| 12 | xLSTM_h128_w15 | xLSTM | 13 | **28.1%** | [23%,33%] | 🟡tentative+ | 10 | 📈 | 7/4/10 |
| 13 | DensityOpt_lstm_staple_b1_sel17_overdu | DensityOpt | 13 | **28.1%** | [23%,33%] | 🟡tentative+ | 9 | 📈 | 8/3/8 |
| 14 | DensityOpt_lstm_staple_b15_sel17_overd | DensityOpt | 13 | **28.1%** | [23%,33%] | 🟡tentative+ | 9 | 📈 | 8/3/8 |
| 15 | DensityOpt_meta2_K10_top10_meanScore_2 | DensityOpt | 13 | **28.1%** | [23%,32%] | 🟡tentative+ | 9 | 📈 | 7/4/8 |
| 16 | DensityOpt_joint_core17_cold5_22 | DensityOpt | 13 | **28.0%** | [23%,33%] | 🟡tentative+ | 9 | → | 9/3/7 |
| 17 | LSTM_h256_w30 | LSTM | 14 | **27.9%** | [24%,32%] | 🟡tentative+ | 8 | → | 8/3/7 |
| 18 | DensityOpt_lstm_blk3_sel15_overdue3_18 | DensityOpt | 13 | **27.8%** | [23%,33%] | 🟡tentative+ | 8 | 📈 | 7/3/7 |
| 19 | DensityOpt_lstm_staple_b1_sel16_overdu | DensityOpt | 13 | **27.8%** | [22%,33%] | 🟡tentative+ | 8 | 📈 | 6/3/8 |
| 20 | xLSTM_h256_w60 | xLSTM | 13 | **27.7%** | [22%,33%] | 🟡tentative+ | 8 | 📈 | 8/4/7 |
| 21 | LSTM_cov_h64_w5 | LSTM | 13 | **27.7%** | [23%,32%] | 🟡tentative+ | 7 | → | 7/3/7 |
| 22 | LSTM_cov_h128_w5 | LSTM | 13 | **27.7%** | [23%,32%] | 🟡tentative+ | 9 | → | 7/4/5 |
| 23 | LSTM_cov_h256_w3 | LSTM | 13 | **27.7%** | [23%,33%] | 🟡tentative+ | 8 | 📈 | 8/3/8 |
| 24 | xLSTM_cov_h128_w5cov | xLSTM | 13 | **27.7%** | [23%,32%] | 🟡tentative+ | 9 | 📈 | 9/6/5 |
| 25 | xLSTM_cov_h128_w10cov | xLSTM | 13 | **27.7%** | [24%,32%] | 🟡tentative+ | 9 | 📈 | 9/5/7 |
| 26 | DensityOpt_lstm_staple_b15_sel15_overd | DensityOpt | 13 | **27.7%** | [23%,32%] | 🟡tentative+ | 9 | → | 7/3/7 |
| 27 | DensityOpt_lstm_staple_b2_sel15_overdu | DensityOpt | 13 | **27.7%** | [23%,32%] | 🟡tentative+ | 9 | → | 7/3/7 |
| 28 | DensityOpt_lstm_staple_b1_sel16_overdu | DensityOpt | 13 | **27.7%** | [23%,32%] | 🟡tentative+ | 9 | → | 7/3/8 |
| 29 | DensityOpt_ag_lstm_core14_ag3_ov3_20 | DensityOpt | 13 | **27.7%** | [22%,33%] | 🟡tentative+ | 10 | → | 7/3/8 |
| 30 | DensityOpt_ag_lstm_core16_ag2_ov2_20 | DensityOpt | 13 | **27.7%** | [23%,33%] | 🟡tentative+ | 9 | → | 6/3/8 |

## 📊 各类别最佳方法

- **AG**: AG_DynamicOptimizedTheta_q0.3 — 26.9% (均5.4/20, max=9, 趋势↓)
- **LSTM**: LSTM_cov_h128_w40 — 28.8% (均5.8/20, max=10, 趋势→)
- **LSTM**: LSTM_cov_h128_w40 — 28.8% (均5.8/20, max=10, 趋势→)
- **xLSTM**: xLSTM_h256_w10 — 29.6% (均5.9/20, max=9, 趋势→)
- **NF**: NF_PatchTST_MAE — 22.7% (均4.5/20, max=9, 趋势↓)
- **DensityOpt**: DensityOpt_lstm_core17_cold5_22 — 29.4% (均6.5/22, max=10, 趋势↓)

## 🗑️ 已剔除方法 (34个, 不进入排名/推荐)

| 方法 | 命中率 | 天数 | CI上界 | 剔除原因 |
|------|--------|------|--------|----------|
| E97_ranked_seeds | 0.0% | 13 | 0.0% | mechanism-degenerate |
| AG_SeasonalNaive_q0.1 | 20.4% | 140 | 21.8% | statistically-dead (n=140, CI_hi=0.218<0.25) |
| AG_SeasonalNaive_q0.9 | 21.0% | 140 | 22.4% | statistically-dead (n=140, CI_hi=0.224<0.25) |
| DensityOpt_sparse_npts_only_25 | 21.4% | 13 | 25.0% | mechanism-degenerate |
| AG_DirectTabular_q0.9 | 21.5% | 140 | 22.8% | statistically-dead (n=140, CI_hi=0.228<0.25) |
| Sparse_NPTS_s20 | 21.5% | 13 | 25.4% | mechanism-degenerate |
| Sparse_NPTS_s40 | 21.5% | 13 | 25.4% | mechanism-degenerate |
| NF_DeepAR_Bernoulli | 21.5% | 13 | 23.8% | mechanism-degenerate |
| DensityOpt_nf_deepar_only_20 | 21.5% | 13 | 23.8% | mechanism-degenerate |
| AG_RecursiveTabular_q0.1 | 21.8% | 140 | 23.0% | statistically-dead (n=140, CI_hi=0.230<0.25) |
| Sparse_Theta_s10 | 21.9% | 13 | 26.9% | mechanism-degenerate |
| DensityOpt_sparse_npts_only_20 | 21.9% | 13 | 25.8% | mechanism-degenerate |
| AG_SeasonalNaive_q0.2 | 22.1% | 140 | 23.3% | statistically-dead (n=140, CI_hi=0.233<0.25) |
| AG_RecursiveTabular_q0.9 | 22.1% | 140 | 23.6% | statistically-dead (n=140, CI_hi=0.236<0.25) |
| AG_DeepAR_q0.9 | 22.2% | 139 | 23.6% | statistically-dead (n=139, CI_hi=0.236<0.25) |
| AG_RecursiveTabular_q0.2 | 22.5% | 140 | 23.8% | statistically-dead (n=140, CI_hi=0.238<0.25) |
| AG_SeasonalNaive_q0.8 | 22.6% | 140 | 23.9% | statistically-dead (n=140, CI_hi=0.239<0.25) |
| Sparse_Theta_s20 | 22.7% | 13 | 28.8% | mechanism-degenerate |
| Sparse_Theta_s40 | 22.7% | 13 | 27.7% | mechanism-degenerate |
| Sparse_ETS_s20 | 22.7% | 13 | 28.8% | mechanism-degenerate |
| DensityOpt_recency_d095_pure_20 | 22.7% | 13 | 27.7% | mechanism-degenerate |
| DensityOpt_recency_d080_pure_20 | 22.7% | 13 | 27.7% | mechanism-degenerate |
| AG_SeasonalNaive_q0.7 | 22.9% | 140 | 24.2% | statistically-dead (n=140, CI_hi=0.242<0.25) |
| AG_DirectTabular_q0.8 | 23.0% | 140 | 24.4% | statistically-dead (n=140, CI_hi=0.244<0.25) |
| AG_RecursiveTabular_q0.7 | 23.2% | 140 | 24.5% | statistically-dead (n=140, CI_hi=0.245<0.25) |
| AG_WeightedEnsemble_q0.9 | 23.3% | 140 | 24.8% | statistically-dead (n=140, CI_hi=0.248<0.25) |
| AG_RecursiveTabular_q0.8 | 23.3% | 140 | 24.6% | statistically-dead (n=140, CI_hi=0.246<0.25) |
| AG_Chronos2_qmean | 23.3% | 140 | 24.5% | statistically-dead (n=140, CI_hi=0.245<0.25) |
| AG_Chronos2_q0.5 | 23.3% | 140 | 24.5% | statistically-dead (n=140, CI_hi=0.245<0.25) |
| AG_RecursiveTabular_q0.6 | 23.4% | 140 | 24.5% | statistically-dead (n=140, CI_hi=0.245<0.25) |
| DensityOpt_lstm_freq_sel25_a05 | 23.4% | 13 | 27.4% | mechanism-degenerate |
| DensityOpt_lstm_freq_sel25_a10 | 23.4% | 13 | 27.4% | mechanism-degenerate |
| AG_RecursiveTabular_q0.3 | 23.4% | 140 | 24.9% | statistically-dead (n=140, CI_hi=0.249<0.25) |
| AG_Chronos2_q0.1 | 23.6% | 140 | 24.9% | statistically-dead (n=140, CI_hi=0.249<0.25) |

## 🔗 组合建议

以下方法命中率高且来自不同类别，适合组合使用:

- **xLSTM_h256_w10** (xLSTM) — 29.6%
- **DensityOpt_lstm_core17_cold5_22** (DensityOpt) — 29.4%
- **LSTM_cov_h128_w40** (LSTM) — 28.8%

## 📐 Sharpe稳定性 Top-10 (均值高+波动小)

| # | 方法 | Sharpe | 均值 | 标准差 |
|---|------|--------|------|--------|
| 1 | xLSTM_h256_w10 | 0.2615 | 29.6% | 6.9% |
| 2 | DensityOpt_lstm_blk10_sel28_overdue7_35 | 0.2615 | 27.5% | 2.6% |
| 3 | DensityOpt_lstm_blk14_sel25_overdue7_32 | 0.2539 | 27.2% | 3.5% |
| 4 | DensityOpt_lstm_blk14_sel28_overdue7_35 | 0.2521 | 27.0% | 3.7% |
| 5 | xLSTM_cov_h256_w12cov | 0.2520 | 27.3% | 4.2% |
| 6 | DensityOpt_lstm_blk10_sel25_overdue7_32 | 0.2499 | 26.7% | 3.4% |
| 7 | DensityOpt_lstm_core17_cold5_22 | 0.2444 | 29.4% | 9.9% |
| 8 | DensityOpt_lstm_recent10_core17_cold5_22 | 0.2444 | 29.4% | 9.9% |
| 9 | LSTM_cov_h128_w30 | 0.2427 | 27.3% | 6.1% |
| 10 | DensityOpt_lstm_h256w50_core15_cold5 | 0.2413 | 28.8% | 9.4% |

> Sharpe = 均值 - 0.5×标准差. 越高=越稳定可靠.

## 🔄 反转效应 (前一天Top→第二天平均回落20pp)


**今日回避** (昨天≥35%命中, 今天大概率回落):
- ~~xLSTM_h128_w15~~ (昨50%)
- ~~xLSTM_h256_w40~~ (昨50%)
- ~~xLSTM_cov_h64_w12cov~~ (昨50%)
- ~~DensityOpt_cov3_sel17_20~~ (昨50%)
- ~~DensityOpt_cov3_blk3_sel14_ov2_22~~ (昨45%)
- ~~DensityOpt_cov5_blk3_sel12_ov2_22~~ (昨45%)
- ~~AG_Chronos2_q0.2~~ (昨45%)
- ~~AG_DeepAR_q0.2~~ (昨45%)