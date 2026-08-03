# 方法命中率统计 — 2026-08-04

**评估天数**: 203 | **有效方法**: 458 | **已剔除**: 30 | **已退役(过时)**: 15 | **基线**: 25%

> ⚠️ **可达性说明 (E100, 203天回测)**: KL8 每号≈i.i.d. Bernoulli(0.25), size-20 池期望命中 5.0; 历史最佳方法均值 ~6.5/20 (33%), 单日 max 8-9. **size-20 稳定命中 10-12 不可达** (结构上限). 目标1(大池冲命中数)见下方 size-30/35 共识池 (mean≈7.8/9.1, max 10/12); 目标2(选k中k全中)属彩票级长尾(0/9 回测). 推荐按 bootstrap 95%CI 下界排序, 而非单点命中率.

---


## 🎯 今日推荐 Top-3 (可靠性优先: CI下界 > 基线)

**#1 LSTM_cov_h128_w10**  [✅可靠]
- 命中率=27.4% | 95%CI[25.6%, 28.9%] | t=+2.8 | 历史76天
- 号码(20): `1, 2, 5, 7, 9, 12, 13, 15, 21, 27, 44, 52, 53, 54, 56, 57, 59, 63, 71, 73`

**#2 xLSTM_h256_w40**  [✅可靠]
- 命中率=27.1% | 95%CI[25.5%, 28.7%] | t=+2.4 | 历史76天
- 号码(20): `1, 2, 7, 9, 10, 12, 14, 16, 27, 28, 30, 32, 43, 44, 51, 66, 68, 73, 75, 77`

**#3 LSTM_cov_h256_w15**  [✅可靠]
- 命中率=27.4% | 95%CI[25.4%, 29.4%] | t=+2.3 | 历史76天
- 号码(20): `1, 2, 4, 5, 9, 12, 16, 18, 27, 32, 36, 39, 44, 50, 52, 61, 64, 66, 69, 71`

> 选择逻辑: 先选 bootstrap 95%CI 下界 > 25% 的 reliable+ 方法, 其次 tentative+ (命中率>27%但历史<8天), 剔除 dead 与昨日反转回避. 三注已强制去相关(跨类别+池差异).


## 🎫 多注 max-of-3 (冲命中数最优实战打法)

| 注 | 方法 | 号码(20) |
|---|------|----------|
| P1 | LSTM_cov_h128_w10 | 1, 2, 5, 7, 9, 12, 13, 15, 21, 27, 44, 52, 53, 54, 56, 57, 59, 63, 71, 73 |
| P2 | xLSTM_h256_w40 | 1, 2, 7, 9, 10, 12, 14, 16, 27, 28, 30, 32, 43, 44, 51, 66, 68, 73, 75, 77 |
| P3 | LSTM_cov_h256_w15 | 1, 2, 4, 5, 9, 12, 16, 18, 27, 32, 36, 39, 44, 50, 52, 61, 64, 66, 69, 71 |

**3注并集 (40号)** — 扫雷, 回测均值≈10命中(max 12):
- `1, 2, 4, 5, 7, 9, 10, 12, 13, 14, 15, 16, 18, 21, 27, 28, 30, 32, 36, 39, 43, 44, 50, 51, 52, 53, 54, 56, 57, 59, 61, 63, 64, 66, 68, 69, 71, 73, 75, 77`

> best-of-3≈6.9/20 (P≥8≈22%, max 8); 3注并集~36号≈10命中(max 12). 单池命中率不变(~32%), 但多注取最好的一注/并集能稳定提升**命中数** — 这是 size-20 上限下唯一可行的'更多命中'路径.


## 🎯 目标1 — 大池冲命中数 (共识 top-N)

**size-30** (回测 mean≈7.8, max 10):
- `1, 2, 5, 7, 8, 9, 12, 15, 16, 21, 27, 30, 32, 34, 39, 44, 46, 50, 52, 53, 54, 56, 57, 59, 63, 64, 69, 71, 73, 77`

**size-35** (回测 mean≈9.1, max 12):
- `1, 2, 5, 6, 7, 8, 9, 11, 12, 15, 16, 21, 27, 30, 32, 34, 35, 36, 39, 41, 44, 46, 50, 52, 53, 54, 56, 57, 59, 63, 64, 69, 71, 73, 77`

> ⚠️ 命中 15/30 在 9 天回测里**从未出现** (上限 ~10/30, ~12/35). 大池只提升命中**数**, 不提升命中**率**; 期望 ≈ size×33%.


## 🎰 目标2 — 小池全中 选k中k (高置信核)

| 选k | 共识高置信核 | overdue 备选 |
|---|---|---|
| 选7 | 2, 7, 9, 12, 27, 63, 71 | 6, 8, 23, 30, 41, 69, 72 |
| 选8 | 2, 5, 7, 9, 12, 27, 63, 71 | 6, 8, 23, 30, 41, 69, 72, 75 |
| 选9 | 2, 5, 7, 9, 12, 27, 52, 63, 71 | 6, 8, 14, 23, 30, 41, 69, 72, 75 |
| 选10 | 2, 5, 7, 9, 12, 27, 52, 59, 63, 71 | 6, 8, 14, 18, 23, 30, 41, 69, 72, 75 |

> ⚠️ **全中是彩票级长尾**: 随机 选7中7≈1/41000, 选10中10≈1/8.9M; 9 天回测 0 次全中. 此核为'最可能全中'的押注号, **非可达目标**. 理性当娱乐, 勿加注.


## 🔗 Top组合 (追求更高命中数)

**组合方法**: cov_h128_w10 + h256_w40

**并集 (32号)** — 命中数最大化:
- `1, 2, 5, 7, 9, 10, 12, 13, 14, 15, 16, 21, 27, 28, 30, 32, 43, 44, 51, 52, 53, 54, 56, 57, 59, 63, 66, 68, 71, 73, 75, 77`

**交集 (8号)** — 密度最高:
- `1, 2, 7, 9, 12, 27, 44, 73`

**三方并集 (40号)**:
- `1, 2, 4, 5, 7, 9, 10, 12, 13, 14, 15, 16, 18, 21, 27, 28, 30, 32, 36, 39, 43, 44, 50, 51, 52, 53, 54, 56, 57, 59, 61, 63, 64, 66, 68, 69, 71, 73, 75, 77`

## ⚡ 今日提醒

- **📣 本周提醒: 24个方法近7天≥2次高命中(40+/45+/50+) — 趋势状态见'多次高命中'区块 (描述性, 不预测明天)**
  - AG_ChronosWithRegressor[bolt_small(近7天1×50+/📈), AG_Chronos2_q0.4(近7天1×45+/📈), AG_AutoETS_q0.1(近7天1×45+/📈), AG_DynamicOptimizedTheta_q0.1(近7天1×45+/📈), AG_Chronos2_q0.3(近7天1×45+/→)
- **📈 1个方法近期上升趋势**
  - xLSTM_cov_h256_w60cov
- **📉 3个方法近期下降**
  - xLSTM_h64_w15, AG_Chronos2SmallFineTuned_q0.1, xLSTM_cov_h96_w7cov
- **🔄 反转回避: 昨天Top 20个方法(≥35%)今天大概率回落**
  - xLSTM_h128_w15, AG_TemporalFusionTransformer_q0.3, AG_Chronos2_q0.3, LSTM_h256_w30, xLSTM_h128_w7


## ⭐ 高命中方法追踪 (45+/50+) 与次日表现

> **诚实头条**: 所有方法在任意 45+ 命中日之后, **次日平均命中率 = 24.2%** (n=885 次) — 紧贴 25% 基线。45+/50+ 是孤立尖峰, **不预测明天** (E106/E107: 当日赢家每日重排, lag-k 自相关≈0)。下表用于识别'多次高命中但次日回落'的方法, 避免追昨日运气。

### 多次 45+ 命中的方法 (按次数排序)

| 方法 | 类别 | 45+次 | 50+次 | 次日均命中 | 次日n | 历史均 | CI下界 | 天数 | 判定 |
|------|------|------:|------:|------:|------:|------:|------:|----:|------|
| AG_DirectTabular_q0.1 | AG | 10 | 3 | 27.0% | 10 | 25.4% | 24.2% | 203 | 🎲 尖峰(次日回落) |
| AG_AutoETS_q0.3 | AG | 8 | 4 | 26.9% | 8 | 27.6% | 25.2% | 76 | 🎲 尖峰(次日回落) |
| AG_DynamicOptimizedTheta_q0.3 | AG | 8 | 4 | 26.9% | 8 | 27.6% | 25.2% | 76 | 🎲 尖峰(次日回落) |
| xLSTM_h64_w7 | xLSTM | 8 | 3 | 22.5% | 8 | 26.8% | 24.7% | 76 | 🎲 尖峰(次日回落) |
| AG_TemporalFusionTransformer_q0.9 | AG | 8 | 2 | 27.5% | 8 | 24.6% | 23.4% | 202 | 🎲 尖峰(次日回落) |
| AG_ChronosWithRegressor[bolt_small]_q0 | AG | 8 | 0 | 24.4% | 8 | 24.8% | 23.6% | 203 | 🎲 尖峰(次日回落) |
| AG_Chronos2_q0.4 | AG | 8 | 0 | 21.2% | 8 | 26.3% | 25.2% | 203 | 🎲 尖峰(次日回落) |
| AG_TemporalFusionTransformer_q0.5 | AG | 7 | 2 | 21.4% | 7 | 24.3% | 23.0% | 202 | 🎲 尖峰(次日回落) |
| AG_TemporalFusionTransformer_qmean | AG | 7 | 2 | 21.4% | 7 | 24.3% | 23.0% | 202 | 🎲 尖峰(次日回落) |
| AG_ChronosWithRegressor[bolt_small]_q0 | AG | 7 | 1 | 28.6% | 7 | 25.1% | 24.0% | 203 | 🎲 尖峰(次日回落) |
| AG_Chronos2SmallFineTuned_q0.7 | AG | 7 | 1 | 26.4% | 7 | 25.0% | 23.7% | 202 | 🎲 尖峰(次日回落) |
| AG_SeasonalNaive_q0.4 | AG | 7 | 1 | 25.7% | 7 | 24.8% | 23.6% | 203 | 🎲 尖峰(次日回落) |
| AG_ChronosWithRegressor[bolt_small]_q0 | AG | 7 | 1 | 25.0% | 7 | 25.9% | 24.8% | 203 | 🎲 尖峰(次日回落) |
| AG_DirectTabular_q0.2 | AG | 6 | 3 | 25.8% | 6 | 25.5% | 24.2% | 203 | 🎲 尖峰(次日回落) |
| AG_Chronos2_q0.7 | AG | 6 | 2 | 32.5% | 6 | 25.1% | 23.9% | 203 | 🎲 尖峰(次日回落) |
| AG_ChronosWithRegressor[bolt_small]_q0 | AG | 6 | 2 | 31.7% | 6 | 24.8% | 23.7% | 203 | 🎲 尖峰(次日回落) |
| AG_TemporalFusionTransformer_q0.3 | AG | 6 | 2 | 28.0% | 5 | 24.3% | 23.0% | 202 | 🎲 尖峰(次日回落) |
| xLSTM_h256_w20 | xLSTM | 6 | 2 | 27.5% | 6 | 26.2% | 24.2% | 76 | 🎲 尖峰(次日回落) |
| AG_TemporalFusionTransformer_q0.6 | AG | 6 | 1 | 25.0% | 6 | 25.2% | 24.2% | 202 | 🎲 尖峰(次日回落) |
| AG_DirectTabular_q0.3 | AG | 6 | 0 | 30.8% | 6 | 25.9% | 24.8% | 203 | 🎲 尖峰(次日回落) |
| AG_Chronos2SmallFineTuned_q0.1 | AG | 6 | 0 | 27.5% | 6 | 25.5% | 24.4% | 202 | 🎲 尖峰(次日回落) |
| AG_Chronos2SmallFineTuned_q0.5 | AG | 6 | 0 | 25.8% | 6 | 25.5% | 24.5% | 202 | 🎲 尖峰(次日回落) |
| AG_Chronos2SmallFineTuned_qmean | AG | 6 | 0 | 25.8% | 6 | 25.5% | 24.5% | 202 | 🎲 尖峰(次日回落) |
| AG_Chronos2SmallFineTuned_q0.4 | AG | 6 | 0 | 18.3% | 6 | 25.1% | 24.0% | 202 | 🎲 尖峰(次日回落) |
| AG_WeightedEnsemble_q0.8 | AG | 5 | 3 | 27.0% | 5 | 25.1% | 23.8% | 203 | 🎲 尖峰(次日回落) |

### 🗑️ 建议忽略 (长期低命中, n≥20 且 CI 上界 ≤ 25%): 30 个

| 方法 | 类别 | 历史均命中 | CI上界 | 天数 | 原因 |
|------|------|------:|------:|----:|------|
| E97_ranked_seeds | E97 | 0.0% | 0.0% | 76 | dead (机制退化/统计性低于随机) |
| AG_SeasonalNaive_q0.1 | AG | 21.4% | 22.5% | 203 | dead (机制退化/统计性低于随机) |
| AG_SeasonalNaive_q0.9 | AG | 22.2% | 23.4% | 203 | dead (机制退化/统计性低于随机) |
| AG_DeepAR_q0.9 | AG | 22.5% | 23.6% | 202 | dead (机制退化/统计性低于随机) |
| AG_DirectTabular_q0.9 | AG | 22.6% | 23.7% | 203 | dead (机制退化/统计性低于随机) |
| AG_RecursiveTabular_q0.1 | AG | 22.6% | 23.7% | 203 | dead (机制退化/统计性低于随机) |
| AG_RecursiveTabular_q0.9 | AG | 22.9% | 24.1% | 203 | dead (机制退化/统计性低于随机) |
| AG_RecursiveTabular_q0.7 | AG | 22.9% | 24.1% | 203 | dead (机制退化/统计性低于随机) |
| AG_SeasonalNaive_q0.8 | AG | 23.0% | 24.1% | 203 | dead (机制退化/统计性低于随机) |
| AG_RecursiveTabular_q0.2 | AG | 23.1% | 24.2% | 203 | dead (机制退化/统计性低于随机) |
| AG_SeasonalNaive_q0.2 | AG | 23.1% | 24.2% | 203 | dead (机制退化/统计性低于随机) |
| AG_RecursiveTabular_q0.8 | AG | 23.4% | 24.6% | 203 | dead (机制退化/统计性低于随机) |
| Sparse_Theta_s40 | Sparse | 23.5% | 25.1% | 76 | dead (机制退化/统计性低于随机) |
| DensityOpt_recency_d095_pure_20 | DensityOpt | 23.6% | 25.2% | 76 | dead (机制退化/统计性低于随机) |
| AG_DirectTabular_q0.8 | AG | 23.6% | 24.8% | 203 | dead (机制退化/统计性低于随机) |
| AG_SeasonalNaive_q0.7 | AG | 23.6% | 24.8% | 203 | dead (机制退化/统计性低于随机) |
| AG_RecursiveTabular_q0.6 | AG | 23.7% | 24.7% | 203 | dead (机制退化/统计性低于随机) |
| DensityOpt_recency_d080_pure_20 | DensityOpt | 23.7% | 25.2% | 76 | dead (机制退化/统计性低于随机) |
| Sparse_ETS_s20 | Sparse | 23.7% | 25.5% | 76 | dead (机制退化/统计性低于随机) |
| Sparse_Theta_s20 | Sparse | 23.7% | 25.5% | 76 | dead (机制退化/统计性低于随机) |
| Sparse_Theta_s10 | Sparse | 23.9% | 25.6% | 76 | dead (机制退化/统计性低于随机) |
| Sparse_NPTS_s20 | Sparse | 24.0% | 25.7% | 76 | dead (机制退化/统计性低于随机) |
| AG_TemporalFusionTransformer_q0.7 | AG | 24.0% | 24.9% | 202 | dead (机制退化/统计性低于随机) |
| DensityOpt_sparse_npts_only_20 | DensityOpt | 24.3% | 25.8% | 76 | dead (机制退化/统计性低于随机) |
| DensityOpt_sparse_npts_only_25 | DensityOpt | 24.3% | 25.8% | 76 | dead (机制退化/统计性低于随机) |


## 📈 多次高命中方法追踪 (40+/45+/50+ × 周/10天/半月/月) 与命中趋势

> 统计每个方法在 **近1周(7)/近10天/近半月(15)/近1月(30)** 内出现 **≥40% / ≥45% / ≥50%** 命中的次数 (每格 `50+/45+/40+`), 并给出 近7天 vs 近30天 命中趋势 (📈近期热/📉冷/→平)。**描述性近况, 非预测**: 任意 40+ 命中日之后次日平均命中率 = 24.6% (n=3013) 紧贴 25% 基线, 高命中不预测明天 (E106/E108)。

### 📣 本周提醒 — 近7天内 ≥2 次高命中的方法 (趋势状态, 共 24 个)

- **AG_ChronosWithRegressor[bolt_small]_q0.2** (AG) — 近7天 1×50+ / 1×45+ / 2×40+; 趋势 📈 (近7天 29% vs 近30天 25%, Δ+4%)
- **AG_Chronos2_q0.4** (AG) — 近7天 0×50+ / 1×45+ / 2×40+; 趋势 📈 (近7天 30% vs 近30天 26%, Δ+4%)
- **AG_AutoETS_q0.1** (AG) — 近7天 0×50+ / 1×45+ / 2×40+; 趋势 📈 (近7天 29% vs 近30天 25%, Δ+4%)
- **AG_DynamicOptimizedTheta_q0.1** (AG) — 近7天 0×50+ / 1×45+ / 2×40+; 趋势 📈 (近7天 29% vs 近30天 25%, Δ+4%)
- **AG_Chronos2_q0.3** (AG) — 近7天 0×50+ / 1×45+ / 2×40+; 趋势 → (近7天 27% vs 近30天 28%, Δ-0%)
- **xLSTM_cov_h256_w7cov** (xLSTM) — 近7天 0×50+ / 1×45+ / 2×40+; 趋势 → (近7天 23% vs 近30天 25%, Δ-2%)
- **AG_Chronos2_q0.8** (AG) — 近7天 0×50+ / 0×45+ / 2×40+; 趋势 📈 (近7天 30% vs 近30天 25%, Δ+5%)
- **AG_Chronos2SmallFineTuned_q0.7** (AG) — 近7天 0×50+ / 0×45+ / 2×40+; 趋势 📈 (近7天 30% vs 近30天 25%, Δ+5%)
- **AG_WeightedEnsemble_q0.4** (AG) — 近7天 0×50+ / 0×45+ / 2×40+; 趋势 📈 (近7天 30% vs 近30天 26%, Δ+4%)
- **AG_TemporalFusionTransformer_q0.4** (AG) — 近7天 0×50+ / 0×45+ / 2×40+; 趋势 📈 (近7天 29% vs 近30天 25%, Δ+3%)
- **xLSTM_cov_h96_w20cov** (xLSTM) — 近7天 0×50+ / 0×45+ / 2×40+; 趋势 → (近7天 29% vs 近30天 27%, Δ+2%)
- **DensityOpt_lstm_staple_b1_sel15_overdue5** (DensityOpt) — 近7天 0×50+ / 0×45+ / 2×40+; 趋势 → (近7天 29% vs 近30天 27%, Δ+2%)
- **DensityOpt_lstm_staple_b15_sel15_overdue** (DensityOpt) — 近7天 0×50+ / 0×45+ / 2×40+; 趋势 → (近7天 29% vs 近30天 28%, Δ+2%)
- **LSTM_cov_h128_w7** (LSTM) — 近7天 0×50+ / 0×45+ / 2×40+; 趋势 → (近7天 27% vs 近30天 27%, Δ+0%)
- **DensityOpt_ag_lstm_core15_ag5_20** (DensityOpt) — 近7天 0×50+ / 0×45+ / 2×40+; 趋势 → (近7天 25% vs 近30天 25%, Δ+0%)
- **AG_Chronos2SmallFineTuned_q0.5** (AG) — 近7天 0×50+ / 0×45+ / 2×40+; 趋势 → (近7天 27% vs 近30天 27%, Δ+0%)
- **AG_Chronos2SmallFineTuned_qmean** (AG) — 近7天 0×50+ / 0×45+ / 2×40+; 趋势 → (近7天 27% vs 近30天 27%, Δ+0%)
- **xLSTM_h96_w30** (xLSTM) — 近7天 0×50+ / 0×45+ / 2×40+; 趋势 → (近7天 27% vs 近30天 27%, Δ-0%)
- **DensityOpt_ag_lstm_beta10_sel17_ov3_20** (DensityOpt) — 近7天 0×50+ / 0×45+ / 2×40+; 趋势 → (近7天 26% vs 近30天 26%, Δ-0%)
- **LSTM_h192_w20** (LSTM) — 近7天 0×50+ / 0×45+ / 2×40+; 趋势 → (近7天 28% vs 近30天 28%, Δ-0%)

### 多次高命中明细 (共 271 个方法符合, 按高命中次数取前 30; 每格 `50+/45+/40+` 次数)

| 方法 | 类别 | 近1周 | 近10天 | 近半月 | 近1月 | 命中趋势(7v30) | 历史均 | CI下界 | 判定 |
|------|------|:---:|:---:|:---:|:---:|------|------:|------:|------|
| AG_ChronosWithRegressor[bolt_small | AG | 1/1/2 | 2/2/3 | 2/2/3 | 2/3/4 | 📈 29%(Δ+4%) | 24.8% | 23.7% | 🎲尖峰 |
| AG_TemporalFusionTransformer_q0.3 | AG | 0/1/1 | 2/3/3 | 2/3/3 | 2/3/4 | 📉 18%(Δ-6%) | 24.3% | 23.0% | 🎲尖峰 |
| LSTM_cov_h128_w3 | LSTM | 0/0/0 | 0/0/0 | 1/1/1 | 2/2/3 | → 27%(Δ+0%) | 26.3% | 24.5% | 🎲尖峰 |
| DensityOpt_lstm_blk3_sel14_overdue | DensityOpt | 0/0/0 | 0/0/0 | 0/0/0 | 2/2/3 | → 27%(Δ-1%) | 25.4% | 23.1% | 🎲尖峰 |
| DensityOpt_lstm_staple_b1_sel14_ov | DensityOpt | 0/0/0 | 0/0/0 | 0/0/0 | 2/2/3 | → 27%(Δ-1%) | 26.1% | 23.8% | 🎲尖峰 |
| xLSTM_cov_h64_w7cov | xLSTM | 0/1/1 | 1/2/2 | 1/3/3 | 1/3/6 | → 30%(Δ+2%) | 25.3% | 23.4% | 🎲尖峰 |
| xLSTM_cov_h128_w15cov | xLSTM | 0/1/1 | 0/1/1 | 0/2/2 | 1/3/3 | → 29%(Δ+2%) | 25.7% | 23.8% | 🎲尖峰 |
| AG_DirectTabular_q0.4 | AG | 0/0/1 | 0/0/1 | 0/1/2 | 1/2/6 | → 28%(Δ-0%) | 25.4% | 24.3% | 🎲尖峰 |
| DensityOpt_cov2_blk3_sel13_ov2_20 | DensityOpt | 0/0/1 | 0/0/1 | 0/0/1 | 1/2/5 | → 25%(Δ-2%) | 25.3% | 23.1% | 🎲尖峰 |
| DensityOpt_cov3_blk3_sel12_ov2_20 | DensityOpt | 0/0/1 | 0/0/1 | 0/0/1 | 1/2/5 | → 25%(Δ-1%) | 25.1% | 23.0% | 🎲尖峰 |
| DensityOpt_lstm_staple_b3_sel15_ov | DensityOpt | 0/0/1 | 0/0/1 | 0/0/1 | 1/2/3 | → 30%(Δ+2%) | 25.9% | 23.9% | 🎲尖峰 |
| DensityOpt_meta_ens_K7_top3_20 | DensityOpt | 0/1/1 | 0/1/1 | 0/1/1 | 1/2/3 | → 26%(Δ-0%) | 25.0% | 23.2% | 🎲尖峰 |
| DensityOpt_ag_weighted_a05b15_sel1 | DensityOpt | 0/0/0 | 0/0/0 | 0/0/0 | 1/2/3 | → 26%(Δ-1%) | 25.6% | 23.5% | 🎲尖峰 |
| DensityOpt_zone24_meta_K14_decay03 | DensityOpt | 0/1/1 | 0/1/1 | 0/1/1 | 1/2/3 | → 26%(Δ-1%) | 25.7% | 23.8% | 🎲尖峰 |
| DensityOpt_zone24_meta_K20_decay03 | DensityOpt | 0/1/1 | 0/1/1 | 0/1/1 | 1/2/3 | → 26%(Δ-1%) | 25.7% | 23.8% | 🎲尖峰 |
| xLSTM_h256_w20 | xLSTM | 0/0/0 | 0/0/0 | 0/1/1 | 1/2/3 | 📉 21%(Δ-5%) | 26.2% | 24.2% | 🎲尖峰 |
| xLSTM_h64_w7 | xLSTM | 0/0/0 | 0/1/1 | 0/1/1 | 1/2/3 | 📉 21%(Δ-6%) | 26.8% | 24.7% | 🎲尖峰 |
| LSTM_h128_w7 | LSTM | 0/0/0 | 0/0/0 | 0/1/1 | 1/2/2 | → 28%(Δ-0%) | 27.2% | 25.4% | 🎲尖峰 |
| DensityOpt_ag_lstm_beta05_sel17_ov | DensityOpt | 0/0/0 | 0/0/0 | 0/0/0 | 1/2/2 | → 26%(Δ-1%) | 25.2% | 23.3% | 🎲尖峰 |
| AG_RecursiveTabular_q0.3 | AG | 0/0/0 | 0/0/0 | 0/0/0 | 1/2/2 | 📉 19%(Δ-6%) | 23.8% | 22.5% | 🎲尖峰 |
| DensityOpt_ag_lstm_beta20_sel17_ov | DensityOpt | 0/0/2 | 0/0/2 | 0/0/2 | 1/1/6 | → 27%(Δ-1%) | 25.7% | 23.7% | 🎲尖峰 |
| DensityOpt_lstm_staple_b15_sel15_o | DensityOpt | 0/0/2 | 0/0/2 | 0/0/2 | 1/1/5 | → 29%(Δ+2%) | 25.9% | 23.8% | 🎲尖峰 |
| DensityOpt_lstm_staple_b15_sel16_o | DensityOpt | 0/0/1 | 0/0/1 | 0/0/1 | 1/1/5 | → 29%(Δ+0%) | 26.4% | 24.4% | 🎲尖峰 |
| DensityOpt_lstm_staple_b1_sel15_ov | DensityOpt | 0/0/2 | 0/0/2 | 0/0/2 | 1/1/5 | → 29%(Δ+2%) | 25.4% | 23.3% | 🎲尖峰 |
| DensityOpt_lstm_staple_b1_sel14_ov | DensityOpt | 0/0/1 | 0/0/1 | 0/0/1 | 1/1/5 | → 28%(Δ+1%) | 25.7% | 23.7% | 🎲尖峰 |
| LSTM_h64_w15 | LSTM | 0/0/1 | 0/0/2 | 0/0/3 | 1/1/5 | → 27%(Δ-1%) | 25.9% | 24.1% | — |
| DensityOpt_ag_lstm_beta10_sel17_ov | DensityOpt | 0/0/2 | 0/0/2 | 0/0/2 | 1/1/5 | → 26%(Δ-0%) | 25.1% | 23.2% | 🎲尖峰 |
| AG_AutoETS_q0.3 | AG | 0/0/1 | 0/0/1 | 0/0/3 | 1/1/5 | → 26%(Δ-2%) | 27.6% | 25.2% | 🎲尖峰 |
| AG_DynamicOptimizedTheta_q0.3 | AG | 0/0/1 | 0/0/1 | 0/0/3 | 1/1/5 | → 26%(Δ-2%) | 27.6% | 25.2% | 🎲尖峰 |
| xLSTM_cov_h256_w10cov | xLSTM | 0/0/1 | 0/0/1 | 0/0/2 | 1/1/5 | 📉 24%(Δ-4%) | 27.5% | 25.7% | 🎲尖峰 |

## 🏆 命中率 Top-30 (已剔除 dead 方法)

> 排名按全样本命中率 (CI 下界判可靠); `近14期` = 最近 14 期命中率 (描述性近况, 非预测), 与全样本对比看趋势.

| # | 方法 | 类别 | 天数 | 命中率 | 95%CI | 可靠性 | 最高 | 趋势 | 近14期 |
|---|------|------|------|--------|-------|------|------|------|------|
| 1 | AG_DynamicOptimizedTheta_q0.3 | AG | 76 | **27.6%** | [25%,30%] | ✅reliable+ | 10 | → | 26% (14d) |
| 2 | AG_AutoETS_q0.3 | AG | 76 | **27.6%** | [25%,30%] | ✅reliable+ | 10 | → | 26% (14d) |
| 3 | xLSTM_cov_h256_w10cov | xLSTM | 76 | **27.5%** | [26%,29%] | ✅reliable+ | 10 | → | 27% (14d) |
| 4 | LSTM_cov_h128_w10 | LSTM | 76 | **27.4%** | [26%,29%] | ✅reliable+ | 9 | → | 28% (14d) |
| 5 | LSTM_cov_h256_w15 | LSTM | 76 | **27.4%** | [25%,29%] | ✅reliable+ | 9 | → | 29% (14d) |
| 6 | LSTM_h128_w7 | LSTM | 76 | **27.2%** | [25%,29%] | ✅reliable+ | 10 | → | 27% (14d) |
| 7 | LSTM_cov_h192_w60 | LSTM | 76 | **27.2%** | [26%,29%] | ✅reliable+ | 9 | → | 26% (14d) |
| 8 | xLSTM_cov_h64_w60cov | xLSTM | 76 | **27.2%** | [25%,29%] | ✅reliable+ | 10 | 📉 | 23% (14d) |
| 9 | LSTM_h192_w12 | LSTM | 76 | **27.1%** | [25%,29%] | ✅reliable+ | 8 | → | 26% (14d) |
| 10 | xLSTM_h128_w15 | xLSTM | 76 | **27.1%** | [25%,29%] | ✅reliable+ | 10 | → | 28% (14d) |
| 11 | xLSTM_h256_w40 | xLSTM | 76 | **27.1%** | [25%,29%] | ✅reliable+ | 10 | → | 25% (14d) |
| 12 | xLSTM_h256_w60 | xLSTM | 76 | **27.1%** | [25%,29%] | ✅reliable+ | 10 | → | 27% (14d) |
| 13 | xLSTM_h96_w60 | xLSTM | 76 | **27.0%** | [25%,29%] | ✅reliable+ | 10 | → | 25% (14d) |
| 14 | xLSTM_h256_w30 | xLSTM | 76 | **27.0%** | [25%,29%] | ✅reliable+ | 10 | → | 27% (14d) |
| 15 | xLSTM_cov_h128_w7cov | xLSTM | 76 | **27.0%** | [25%,29%] | ✅reliable+ | 11 | → | 27% (14d) |
| 16 | DensityOpt_lstm_core17_overdue5_22 | DensityOpt | 76 | **27.0%** | [25%,29%] | ✅reliable+ | 9 | → | 28% (14d) |
| 17 | LSTM_h128_w30 | LSTM | 77 | **27.0%** | [25%,29%] | ✅reliable+ | 9 | → | 25% (14d) |
| 18 | LSTM_h64_w7 | LSTM | 76 | **27.0%** | [25%,29%] | ✅reliable+ | 10 | → | 25% (14d) |
| 19 | LSTM_h128_w8 | LSTM | 76 | **27.0%** | [25%,29%] | ✅reliable+ | 10 | → | 27% (14d) |
| 20 | LSTM_cov_h192_w12 | LSTM | 76 | **27.0%** | [25%,29%] | ✅reliable+ | 9 | → | 29% (14d) |
| 21 | LSTM_cov_h256_w5 | LSTM | 76 | **27.0%** | [25%,29%] | ✅reliable+ | 10 | → | 26% (14d) |
| 22 | LSTM_h256_w5 | LSTM | 76 | **26.9%** | [25%,29%] | ✅reliable+ | 11 | → | 26% (14d) |
| 23 | xLSTM_h64_w7 | xLSTM | 76 | **26.8%** | [25%,29%] | ⚪neutral | 10 | → | 26% (14d) |
| 24 | xLSTM_cov_h96_w20cov | xLSTM | 76 | **26.8%** | [25%,29%] | ⚪neutral | 9 | → | 28% (14d) |
| 25 | LSTM_h128_w5 | LSTM | 76 | **26.8%** | [25%,29%] | ⚪neutral | 10 | → | 24% (14d) |
| 26 | LSTM_h128_w12 | LSTM | 76 | **26.8%** | [25%,29%] | ⚪neutral | 9 | → | 29% (14d) |
| 27 | LSTM_h192_w60 | LSTM | 76 | **26.8%** | [25%,28%] | ✅reliable+ | 8 | → | 26% (14d) |
| 28 | LSTM_cov_h128_w30 | LSTM | 76 | **26.8%** | [25%,28%] | ✅reliable+ | 9 | → | 25% (14d) |
| 29 | LSTM_cov_h128_w40 | LSTM | 76 | **26.8%** | [25%,29%] | ⚪neutral | 10 | → | 26% (14d) |
| 30 | LSTM_cov_h128_w50 | LSTM | 76 | **26.7%** | [25%,29%] | ⚪neutral | 10 | → | 27% (14d) |

## 📊 各类别最佳方法

- **AG**: AG_DynamicOptimizedTheta_q0.3 — 27.6% (均5.5/20, max=10, 趋势→)
- **LSTM**: LSTM_cov_h128_w10 — 27.4% (均5.5/20, max=9, 趋势→)
- **LSTM**: LSTM_cov_h128_w10 — 27.4% (均5.5/20, max=9, 趋势→)
- **xLSTM**: xLSTM_cov_h256_w10cov — 27.5% (均5.5/20, max=10, 趋势→)
- **NF**: NF_PatchTST_MAE — 24.0% (均4.8/20, max=9, 趋势→)
- **DensityOpt**: DensityOpt_lstm_core17_overdue5_22 — 27.0% (均6.0/22, max=9, 趋势→)

## 🗑️ 已剔除方法 (30个, 不进入排名/推荐)

| 方法 | 命中率 | 天数 | CI上界 | 剔除原因 |
|------|--------|------|--------|----------|
| E97_ranked_seeds | 0.0% | 76 | 0.0% | mechanism-degenerate |
| AG_SeasonalNaive_q0.1 | 21.4% | 203 | 22.5% | statistically-dead (n=203, CI_hi=0.225<0.25) |
| AG_SeasonalNaive_q0.9 | 22.2% | 203 | 23.4% | statistically-dead (n=203, CI_hi=0.234<0.25) |
| AG_DeepAR_q0.9 | 22.5% | 202 | 23.6% | statistically-dead (n=202, CI_hi=0.236<0.25) |
| AG_DirectTabular_q0.9 | 22.6% | 203 | 23.7% | statistically-dead (n=203, CI_hi=0.237<0.25) |
| AG_RecursiveTabular_q0.1 | 22.6% | 203 | 23.7% | statistically-dead (n=203, CI_hi=0.237<0.25) |
| AG_RecursiveTabular_q0.9 | 22.9% | 203 | 24.1% | statistically-dead (n=203, CI_hi=0.241<0.25) |
| AG_RecursiveTabular_q0.7 | 22.9% | 203 | 24.1% | statistically-dead (n=203, CI_hi=0.241<0.25) |
| AG_SeasonalNaive_q0.8 | 23.0% | 203 | 24.1% | statistically-dead (n=203, CI_hi=0.241<0.25) |
| AG_RecursiveTabular_q0.2 | 23.1% | 203 | 24.2% | statistically-dead (n=203, CI_hi=0.242<0.25) |
| AG_SeasonalNaive_q0.2 | 23.1% | 203 | 24.2% | statistically-dead (n=203, CI_hi=0.242<0.25) |
| AG_RecursiveTabular_q0.8 | 23.4% | 203 | 24.6% | statistically-dead (n=203, CI_hi=0.246<0.25) |
| Sparse_Theta_s40 | 23.5% | 76 | 25.1% | mechanism-degenerate |
| DensityOpt_recency_d095_pure_20 | 23.6% | 76 | 25.2% | mechanism-degenerate |
| AG_DirectTabular_q0.8 | 23.6% | 203 | 24.8% | statistically-dead (n=203, CI_hi=0.248<0.25) |
| AG_SeasonalNaive_q0.7 | 23.6% | 203 | 24.8% | statistically-dead (n=203, CI_hi=0.248<0.25) |
| AG_RecursiveTabular_q0.6 | 23.7% | 203 | 24.7% | statistically-dead (n=203, CI_hi=0.247<0.25) |
| Sparse_Theta_s20 | 23.7% | 76 | 25.5% | mechanism-degenerate |
| Sparse_ETS_s20 | 23.7% | 76 | 25.5% | mechanism-degenerate |
| DensityOpt_recency_d080_pure_20 | 23.7% | 76 | 25.2% | mechanism-degenerate |
| Sparse_Theta_s10 | 23.9% | 76 | 25.6% | mechanism-degenerate |
| Sparse_NPTS_s20 | 24.0% | 76 | 25.7% | mechanism-degenerate |
| AG_TemporalFusionTransformer_q0.7 | 24.0% | 202 | 24.9% | statistically-dead (n=202, CI_hi=0.249<0.25) |
| DensityOpt_sparse_npts_only_20 | 24.3% | 76 | 25.8% | mechanism-degenerate |
| DensityOpt_sparse_npts_only_25 | 24.3% | 76 | 25.8% | mechanism-degenerate |
| Sparse_NPTS_s40 | 24.7% | 76 | 26.4% | mechanism-degenerate |
| DensityOpt_lstm_freq_sel25_a05 | 25.3% | 76 | 26.8% | mechanism-degenerate |
| DensityOpt_lstm_freq_sel25_a10 | 25.3% | 76 | 26.7% | mechanism-degenerate |
| NF_DeepAR_Bernoulli | 25.3% | 76 | 26.9% | mechanism-degenerate |
| DensityOpt_nf_deepar_only_20 | 25.3% | 76 | 26.9% | mechanism-degenerate |

## 🚮 已退役方法 (15个, 流水线已停产 ≥14个产出日)

> 这些方法已不再生成, 历史命中率无法兑现, 已整体移出追踪 (不计入有效方法).

| 方法 | 最后产出日 | 停产产出日数 | 历史天数 |
|------|-----------|------------|---------|
| AG_SeasonalNaive_q0.5 | 2026-04-12 | 76 | 127 |
| AG_SeasonalNaive_qmean | 2026-04-12 | 76 | 127 |
| LSTM_ h1024_w5 | 2026-04-12 | 76 | 1 |
| LSTM_ h128_w5 | 2026-04-12 | 76 | 1 |
| LSTM_ h256_w5 | 2026-04-12 | 76 | 1 |
| LSTM_ h512_w5 | 2026-04-12 | 76 | 1 |
| LSTM_ h64_w5 | 2026-04-12 | 76 | 1 |
| LSTM_h1024_w10 | 2026-04-12 | 76 | 1 |
| LSTM_h1024_w15 | 2026-04-12 | 76 | 1 |
| LSTM_h1024_w30 | 2026-04-12 | 76 | 1 |
| LSTM_h1024_w60 | 2026-04-12 | 76 | 1 |
| LSTM_h512_w10 | 2026-04-12 | 76 | 1 |
| LSTM_h512_w15 | 2026-04-12 | 76 | 1 |
| LSTM_h512_w30 | 2026-04-12 | 76 | 1 |
| LSTM_h512_w60 | 2026-04-12 | 76 | 1 |

## 🔗 组合建议

以下方法命中率高且来自不同类别，适合组合使用:

- **AG_DynamicOptimizedTheta_q0.3** (AG) — 27.6%
- **xLSTM_cov_h256_w10cov** (xLSTM) — 27.5%
- **LSTM_cov_h128_w10** (LSTM) — 27.4%
- **DensityOpt_lstm_core17_overdue5_22** (DensityOpt) — 27.0%

## 📐 Sharpe稳定性 Top-10 (均值高+波动小)

| # | 方法 | Sharpe | 均值 | 标准差 |
|---|------|--------|------|--------|
| 1 | LSTM_cov_h128_w10 | 0.2371 | 27.4% | 7.3% |
| 2 | xLSTM_cov_h256_w10cov | 0.2356 | 27.5% | 7.9% |
| 3 | DensityOpt_lstm_core17_overdue5_22 | 0.2352 | 27.0% | 7.0% |
| 4 | LSTM_h192_w12 | 0.2345 | 27.1% | 7.3% |
| 5 | DensityOpt_lstm_core20_overdue5_25 | 0.2342 | 26.6% | 6.3% |
| 6 | LSTM_h192_w60 | 0.2341 | 26.8% | 6.7% |
| 7 | xLSTM_h256_w40 | 0.2336 | 27.1% | 7.5% |
| 8 | LSTM_cov_h192_w60 | 0.2334 | 27.2% | 7.8% |
| 9 | LSTM_h128_w7 | 0.2311 | 27.2% | 8.2% |
| 10 | LSTM_cov_h128_w30 | 0.2304 | 26.8% | 7.5% |

> Sharpe = 均值 - 0.5×标准差. 越高=越稳定可靠.

## 🔄 反转效应 (前一天Top→第二天平均回落20pp)


**今日回避** (昨天≥35%命中, 今天大概率回落):
- ~~xLSTM_h128_w15~~ (昨50%)
- ~~AG_TemporalFusionTransformer_q0.3~~ (昨45%)
- ~~AG_Chronos2_q0.3~~ (昨45%)
- ~~LSTM_h256_w30~~ (昨45%)
- ~~xLSTM_h128_w7~~ (昨45%)
- ~~AG_ChronosWithRegressor[bolt_small]_q0.3~~ (昨40%)
- ~~AG_Chronos2SmallFineTuned_qmean~~ (昨40%)
- ~~AG_Chronos2SmallFineTuned_q0.5~~ (昨40%)