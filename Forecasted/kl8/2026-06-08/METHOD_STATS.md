# 方法命中率统计 — 2026-06-08

**评估天数**: 146 | **有效方法**: 455 | **已剔除**: 35 | **基线**: 25%

> ⚠️ **可达性说明 (E100, 146天回测)**: KL8 每号≈i.i.d. Bernoulli(0.25), size-20 池期望命中 5.0; 历史最佳方法均值 ~6.5/20 (33%), 单日 max 8-9. **size-20 稳定命中 10-12 不可达** (结构上限). 目标1(大池冲命中数)见下方 size-30/35 共识池 (mean≈7.8/9.1, max 10/12); 目标2(选k中k全中)属彩票级长尾(0/9 回测). 推荐按 bootstrap 95%CI 下界排序, 而非单点命中率.

---


## 🎯 今日推荐 Top-3 (可靠性优先: CI下界 > 基线)

**#1 LSTM_cov_h128_w40**  [✅可靠]
- 命中率=29.5% | 95%CI[25.3%, 33.4%] | t=+2.1 | 历史19天
- 号码(20): `1, 2, 5, 9, 12, 15, 27, 34, 36, 44, 46, 52, 53, 54, 56, 59, 63, 64, 71, 73`

**#2 xLSTM_cov_h128_w60cov**  [🟡待验]
- 命中率=28.2% | 95%CI[25.0%, 31.6%] | t=+1.9 | 历史19天
- 号码(20): `2, 11, 12, 29, 30, 41, 45, 46, 53, 56, 57, 58, 61, 62, 69, 71, 74, 77, 78, 79`

**#3 LSTM_h256_w30**  [🟡待验]
- 命中率=28.2% | 95%CI[24.8%, 31.5%] | t=+1.9 | 历史20天
- 号码(20): `1, 2, 12, 21, 27, 28, 29, 41, 43, 45, 46, 49, 52, 56, 59, 63, 64, 69, 71, 79`

> 选择逻辑: 先选 bootstrap 95%CI 下界 > 25% 的 reliable+ 方法, 其次 tentative+ (命中率>27%但历史<8天), 剔除 dead 与昨日反转回避. 三注已强制去相关(跨类别+池差异).


## 🎫 多注 max-of-3 (冲命中数最优实战打法)

| 注 | 方法 | 号码(20) |
|---|------|----------|
| P1 | LSTM_cov_h128_w40 | 1, 2, 5, 9, 12, 15, 27, 34, 36, 44, 46, 52, 53, 54, 56, 59, 63, 64, 71, 73 |
| P2 | xLSTM_cov_h128_w60cov | 2, 11, 12, 29, 30, 41, 45, 46, 53, 56, 57, 58, 61, 62, 69, 71, 74, 77, 78, 79 |
| P3 | LSTM_h256_w30 | 1, 2, 12, 21, 27, 28, 29, 41, 43, 45, 46, 49, 52, 56, 59, 63, 64, 69, 71, 79 |

**3注并集 (38号)** — 扫雷, 回测均值≈10命中(max 12):
- `1, 2, 5, 9, 11, 12, 15, 21, 27, 28, 29, 30, 34, 36, 41, 43, 44, 45, 46, 49, 52, 53, 54, 56, 57, 58, 59, 61, 62, 63, 64, 69, 71, 73, 74, 77, 78, 79`

> best-of-3≈6.9/20 (P≥8≈22%, max 8); 3注并集~36号≈10命中(max 12). 单池命中率不变(~32%), 但多注取最好的一注/并集能稳定提升**命中数** — 这是 size-20 上限下唯一可行的'更多命中'路径.


## 🎯 目标1 — 大池冲命中数 (共识 top-N)

**size-30** (回测 mean≈7.8, max 10):
- `1, 2, 5, 7, 9, 11, 12, 13, 15, 16, 21, 27, 28, 34, 41, 43, 44, 50, 52, 53, 54, 56, 58, 59, 63, 64, 69, 71, 73, 77`

**size-35** (回测 mean≈9.1, max 12):
- `1, 2, 5, 7, 9, 11, 12, 13, 15, 16, 21, 25, 27, 28, 29, 32, 34, 35, 39, 41, 43, 44, 50, 52, 53, 54, 56, 58, 59, 63, 64, 69, 71, 73, 77`

> ⚠️ 命中 15/30 在 9 天回测里**从未出现** (上限 ~10/30, ~12/35). 大池只提升命中**数**, 不提升命中**率**; 期望 ≈ size×33%.


## 🎰 目标2 — 小池全中 选k中k (高置信核)

| 选k | 共识高置信核 | overdue 备选 |
|---|---|---|
| 选7 | 2, 5, 12, 27, 53, 63, 71 | 8, 13, 16, 25, 46, 58, 80 |
| 选8 | 2, 5, 9, 12, 27, 53, 63, 71 | 8, 13, 16, 20, 25, 46, 58, 80 |
| 选9 | 2, 5, 9, 12, 27, 52, 53, 63, 71 | 8, 13, 16, 20, 25, 46, 49, 58, 80 |
| 选10 | 2, 5, 9, 12, 27, 52, 53, 59, 63, 71 | 8, 13, 16, 20, 21, 25, 46, 49, 58, 80 |

> ⚠️ **全中是彩票级长尾**: 随机 选7中7≈1/41000, 选10中10≈1/8.9M; 9 天回测 0 次全中. 此核为'最可能全中'的押注号, **非可达目标**. 理性当娱乐, 勿加注.


## 🔗 Top组合 (追求更高命中数)

**组合方法**: cov_h128_w40 + cov_h128_w60cov

**并集 (34号)** — 命中数最大化:
- `1, 2, 5, 9, 11, 12, 15, 27, 29, 30, 34, 36, 41, 44, 45, 46, 52, 53, 54, 56, 57, 58, 59, 61, 62, 63, 64, 69, 71, 73, 74, 77, 78, 79`

**交集 (6号)** — 密度最高:
- `2, 12, 46, 53, 56, 71`

**三方并集 (38号)**:
- `1, 2, 5, 9, 11, 12, 15, 21, 27, 28, 29, 30, 34, 36, 41, 43, 44, 45, 46, 49, 52, 53, 54, 56, 57, 58, 59, 61, 62, 63, 64, 69, 71, 73, 74, 77, 78, 79`

## ⚡ 今日提醒

- **📣 本周提醒: 20个方法近7天≥2次高命中(40+/45+/50+) — 趋势状态见'多次高命中'区块 (描述性, 不预测明天)**
  - xLSTM_h256_w40(近7天1×50+/📈), LSTM_h192_w15(近7天1×50+/📈), xLSTM_h64_w60(近7天1×45+/→), AG_Chronos2_q0.2(近7天1×45+/📈), AG_ChronosWithRegressor[bolt_small(近7天1×45+/📈)
- **📈 2个方法近期上升趋势**
  - AG_Chronos2SmallFineTuned_q0.2, AG_Chronos2_q0.2
- **🔄 反转回避: 昨天Top 20个方法(≥35%)今天大概率回落**
  - AG_DeepAR_q0.7, AG_ChronosWithRegressor[bolt_small]_qmean, AG_ChronosWithRegressor[bolt_small]_q0.5, LSTM_h64_w7, LSTM_cov_h256_w50
- **🔄 反转优先: 昨天低命中但历史强的2个方法今天可能反弹**
  - DensityOpt_lstm_core17_cold5_22, DensityOpt_lstm_recent10_core17_cold5_22


## ⭐ 高命中方法追踪 (45+/50+) 与次日表现

> **诚实头条**: 所有方法在任意 45+ 命中日之后, **次日平均命中率 = 23.4%** (n=338 次) — 紧贴 25% 基线。45+/50+ 是孤立尖峰, **不预测明天** (E106/E107: 当日赢家每日重排, lag-k 自相关≈0)。下表用于识别'多次高命中但次日回落'的方法, 避免追昨日运气。

### 多次 45+ 命中的方法 (按次数排序)

| 方法 | 类别 | 45+次 | 50+次 | 次日均命中 | 次日n | 历史均 | CI下界 | 天数 | 判定 |
|------|------|------:|------:|------:|------:|------:|------:|----:|------|
| AG_DirectTabular_q0.1 | AG | 6 | 3 | 29.2% | 6 | 25.6% | 24.0% | 146 | 🎲 尖峰(次日回落) |
| AG_TemporalFusionTransformer_q0.6 | AG | 6 | 1 | 25.0% | 6 | 25.7% | 24.4% | 145 | 🎲 尖峰(次日回落) |
| AG_TemporalFusionTransformer_q0.9 | AG | 5 | 2 | 30.0% | 5 | 24.1% | 22.7% | 145 | 🎲 尖峰(次日回落) |
| AG_TemporalFusionTransformer_q0.5 | AG | 5 | 2 | 24.0% | 5 | 24.3% | 22.9% | 145 | 🎲 尖峰(次日回落) |
| AG_TemporalFusionTransformer_qmean | AG | 5 | 2 | 24.0% | 5 | 24.3% | 22.9% | 145 | 🎲 尖峰(次日回落) |
| AG_ChronosWithRegressor[bolt_small]_q0 | AG | 5 | 1 | 31.0% | 5 | 25.0% | 23.5% | 146 | 🎲 尖峰(次日回落) |
| AG_ChronosWithRegressor[bolt_small]_q0 | AG | 5 | 1 | 26.0% | 5 | 25.8% | 24.4% | 146 | 🎲 尖峰(次日回落) |
| AG_Chronos2SmallFineTuned_q0.7 | AG | 5 | 1 | 25.0% | 5 | 25.1% | 23.7% | 145 | 🎲 尖峰(次日回落) |
| AG_DirectTabular_q0.3 | AG | 5 | 0 | 31.0% | 5 | 26.1% | 24.7% | 146 | 🎲 尖峰(次日回落) |
| AG_Chronos2SmallFineTuned_q0.5 | AG | 5 | 0 | 26.0% | 5 | 25.4% | 24.1% | 145 | 🎲 尖峰(次日回落) |
| AG_Chronos2SmallFineTuned_qmean | AG | 5 | 0 | 26.0% | 5 | 25.4% | 24.1% | 145 | 🎲 尖峰(次日回落) |
| AG_SeasonalNaive_q0.4 | AG | 5 | 0 | 25.0% | 5 | 24.1% | 22.6% | 146 | 🎲 尖峰(次日回落) |
| AG_ChronosWithRegressor[bolt_small]_q0 | AG | 5 | 0 | 23.0% | 5 | 24.2% | 22.8% | 146 | 🎲 尖峰(次日回落) |
| AG_DeepAR_q0.2 | AG | 5 | 0 | 23.0% | 5 | 24.7% | 23.3% | 145 | 🎲 尖峰(次日回落) |
| AG_WeightedEnsemble_q0.8 | AG | 4 | 3 | 25.0% | 4 | 24.9% | 23.5% | 146 | 🎲 尖峰(次日回落) |
| AG_Chronos2_q0.8 | AG | 4 | 1 | 31.2% | 4 | 26.4% | 25.0% | 146 | 🎲 尖峰(次日回落) |
| AG_DirectTabular_q0.2 | AG | 4 | 1 | 28.7% | 4 | 25.3% | 23.9% | 146 | 🎲 尖峰(次日回落) |
| AG_Chronos2SmallFineTuned_q0.3 | AG | 4 | 1 | 22.5% | 4 | 24.8% | 23.5% | 145 | 🎲 尖峰(次日回落) |
| AG_WeightedEnsemble_q0.3 | AG | 4 | 1 | 20.0% | 4 | 24.5% | 23.2% | 146 | 🎲 尖峰(次日回落) |
| AG_Chronos2SmallFineTuned_q0.1 | AG | 4 | 0 | 30.0% | 4 | 25.8% | 24.4% | 145 | 🎲 尖峰(次日回落) |
| AG_ChronosWithRegressor[bolt_small]_q0 | AG | 4 | 0 | 30.0% | 3 | 25.4% | 24.1% | 146 | 🎲 尖峰(次日回落) |
| AG_ChronosWithRegressor[bolt_small]_qm | AG | 4 | 0 | 30.0% | 3 | 25.4% | 24.1% | 146 | 🎲 尖峰(次日回落) |
| AG_RecursiveTabular_q0.4 | AG | 4 | 0 | 30.0% | 4 | 24.6% | 23.3% | 146 | 🎲 尖峰(次日回落) |
| AG_DeepAR_q0.6 | AG | 4 | 0 | 25.0% | 4 | 25.1% | 23.9% | 145 | 🎲 尖峰(次日回落) |
| AG_TemporalFusionTransformer_q0.1 | AG | 4 | 0 | 25.0% | 4 | 23.5% | 22.2% | 145 | 🗑️ 忽略 |

### 🗑️ 建议忽略 (长期低命中, n≥20 且 CI 上界 ≤ 25%): 35 个

| 方法 | 类别 | 历史均命中 | CI上界 | 天数 | 原因 |
|------|------|------:|------:|----:|------|
| E97_ranked_seeds | E97 | 0.0% | 0.0% | 19 | dead (机制退化/统计性低于随机) |
| AG_SeasonalNaive_q0.1 | AG | 20.3% | 21.7% | 146 | dead (机制退化/统计性低于随机) |
| DensityOpt_sparse_npts_only_20 | DensityOpt | 20.5% | 23.9% | 19 | dead (机制退化/统计性低于随机) |
| Sparse_NPTS_s20 | Sparse | 20.5% | 23.9% | 19 | dead (机制退化/统计性低于随机) |
| Sparse_NPTS_s40 | Sparse | 20.8% | 24.2% | 19 | dead (机制退化/统计性低于随机) |
| DensityOpt_sparse_npts_only_25 | DensityOpt | 20.9% | 24.0% | 19 | dead (机制退化/统计性低于随机) |
| AG_SeasonalNaive_q0.9 | AG | 21.0% | 22.3% | 146 | dead (机制退化/统计性低于随机) |
| AG_DirectTabular_q0.9 | AG | 21.6% | 22.9% | 146 | dead (机制退化/统计性低于随机) |
| DensityOpt_nf_deepar_only_20 | DensityOpt | 21.6% | 23.7% | 19 | dead (机制退化/统计性低于随机) |
| NF_DeepAR_Bernoulli | NF | 21.6% | 23.7% | 19 | dead (机制退化/统计性低于随机) |
| AG_RecursiveTabular_q0.1 | AG | 21.8% | 23.0% | 146 | dead (机制退化/统计性低于随机) |
| AG_SeasonalNaive_q0.2 | AG | 22.1% | 23.4% | 146 | dead (机制退化/统计性低于随机) |
| AG_RecursiveTabular_q0.9 | AG | 22.1% | 23.4% | 146 | dead (机制退化/统计性低于随机) |
| AG_DeepAR_q0.9 | AG | 22.2% | 23.5% | 145 | dead (机制退化/统计性低于随机) |
| AG_SeasonalNaive_q0.8 | AG | 22.4% | 23.8% | 146 | dead (机制退化/统计性低于随机) |
| AG_RecursiveTabular_q0.2 | AG | 22.5% | 23.8% | 146 | dead (机制退化/统计性低于随机) |
| Sparse_Theta_s10 | Sparse | 22.6% | 26.3% | 19 | dead (机制退化/统计性低于随机) |
| Sparse_ETS_s20 | Sparse | 22.9% | 27.1% | 19 | dead (机制退化/统计性低于随机) |
| Sparse_Theta_s20 | Sparse | 22.9% | 27.1% | 19 | dead (机制退化/统计性低于随机) |
| AG_RecursiveTabular_q0.8 | AG | 23.2% | 24.5% | 146 | dead (机制退化/统计性低于随机) |
| DensityOpt_lstm_freq_sel25_a05 | DensityOpt | 23.2% | 26.1% | 19 | dead (机制退化/统计性低于随机) |
| DensityOpt_lstm_freq_sel25_a10 | DensityOpt | 23.2% | 26.1% | 19 | dead (机制退化/统计性低于随机) |
| AG_SeasonalNaive_q0.7 | AG | 23.2% | 24.6% | 146 | dead (机制退化/统计性低于随机) |
| AG_WeightedEnsemble_q0.9 | AG | 23.2% | 24.7% | 146 | dead (机制退化/统计性低于随机) |
| AG_RecursiveTabular_q0.7 | AG | 23.2% | 24.6% | 146 | dead (机制退化/统计性低于随机) |


## 📈 多次高命中方法追踪 (40+/45+/50+ × 周/10天/半月/月) 与命中趋势

> 统计每个方法在 **近1周(7)/近10天/近半月(15)/近1月(30)** 内出现 **≥40% / ≥45% / ≥50%** 命中的次数 (每格 `50+/45+/40+`), 并给出 近7天 vs 近30天 命中趋势 (📈近期热/📉冷/→平)。**描述性近况, 非预测**: 任意 40+ 命中日之后次日平均命中率 = 23.6% (n=1183) 紧贴 25% 基线, 高命中不预测明天 (E106/E108)。

### 📣 本周提醒 — 近7天内 ≥2 次高命中的方法 (趋势状态, 共 20 个)

- **xLSTM_h256_w40** (xLSTM) — 近7天 1×50+ / 2×45+ / 2×40+; 趋势 📈 (近7天 30% vs 近30天 27%, Δ+3%)
- **LSTM_h192_w15** (LSTM) — 近7天 1×50+ / 1×45+ / 2×40+; 趋势 📈 (近7天 34% vs 近30天 28%, Δ+6%)
- **xLSTM_h64_w60** (xLSTM) — 近7天 0×50+ / 1×45+ / 3×40+; 趋势 → (近7天 31% vs 近30天 28%, Δ+3%)
- **AG_Chronos2_q0.2** (AG) — 近7天 0×50+ / 1×45+ / 2×40+; 趋势 📈 (近7天 31% vs 近30天 26%, Δ+6%)
- **AG_ChronosWithRegressor[bolt_small]_q0.5** (AG) — 近7天 0×50+ / 1×45+ / 2×40+; 趋势 📈 (近7天 33% vs 近30天 28%, Δ+5%)
- **AG_ChronosWithRegressor[bolt_small]_qmea** (AG) — 近7天 0×50+ / 1×45+ / 2×40+; 趋势 📈 (近7天 33% vs 近30天 28%, Δ+5%)
- **xLSTM_h96_w60** (xLSTM) — 近7天 0×50+ / 1×45+ / 2×40+; 趋势 📈 (近7天 31% vs 近30天 27%, Δ+4%)
- **AG_AutoETS_q0.6** (AG) — 近7天 0×50+ / 1×45+ / 2×40+; 趋势 📈 (近7天 29% vs 近30天 26%, Δ+4%)
- **AG_DynamicOptimizedTheta_q0.6** (AG) — 近7天 0×50+ / 1×45+ / 2×40+; 趋势 📈 (近7天 29% vs 近30天 26%, Δ+4%)
- **LSTM_cov_h128_w3** (LSTM) — 近7天 0×50+ / 1×45+ / 2×40+; 趋势 → (近7天 29% vs 近30天 26%, Δ+3%)
- **LSTM_cov_h256_w15** (LSTM) — 近7天 0×50+ / 1×45+ / 2×40+; 趋势 → (近7天 29% vs 近30天 26%, Δ+3%)
- **LSTM_cov_h256_w50** (LSTM) — 近7天 0×50+ / 1×45+ / 2×40+; 趋势 → (近7天 29% vs 近30天 26%, Δ+2%)
- **xLSTM_h64_w7** (xLSTM) — 近7天 0×50+ / 1×45+ / 2×40+; 趋势 → (近7天 28% vs 近30天 27%, Δ+0%)
- **AG_AutoETS_q0.3** (AG) — 近7天 0×50+ / 1×45+ / 2×40+; 趋势 → (近7天 24% vs 近30天 26%, Δ-2%)
- **AG_DynamicOptimizedTheta_q0.3** (AG) — 近7天 0×50+ / 1×45+ / 2×40+; 趋势 → (近7天 24% vs 近30天 26%, Δ-2%)
- **LSTM_h128_w30** (LSTM) — 近7天 0×50+ / 0×45+ / 2×40+; 趋势 📈 (近7天 31% vs 近30天 28%, Δ+4%)
- **xLSTM_cov_h128_w10cov** (xLSTM) — 近7天 0×50+ / 0×45+ / 2×40+; 趋势 📈 (近7天 32% vs 近30天 29%, Δ+3%)
- **xLSTM_h128_w60** (xLSTM) — 近7天 0×50+ / 0×45+ / 2×40+; 趋势 → (近7天 29% vs 近30天 26%, Δ+3%)
- **DensityOpt_lstm_sel_prod_b3_25** (DensityOpt) — 近7天 0×50+ / 0×45+ / 2×40+; 趋势 → (近7天 26% vs 近30天 24%, Δ+2%)
- **LSTM_cov_h128_w12** (LSTM) — 近7天 0×50+ / 0×45+ / 2×40+; 趋势 → (近7天 29% vs 近30天 27%, Δ+2%)

### 多次高命中明细 (共 150 个方法符合, 按高命中次数取前 30; 每格 `50+/45+/40+` 次数)

| 方法 | 类别 | 近1周 | 近10天 | 近半月 | 近1月 | 命中趋势(7v30) | 历史均 | CI下界 | 判定 |
|------|------|:---:|:---:|:---:|:---:|------|------:|------:|------|
| xLSTM_cov_h64_w12cov | xLSTM | 1/1/1 | 1/2/2 | 1/2/2 | 1/3/3 | → 28%(Δ+2%) | 25.8% | 20.5% | 🎲尖峰 |
| AG_DeepAR_q0.7 | AG | 1/1/1 | 1/2/2 | 1/2/2 | 1/3/3 | → 23%(Δ+0%) | 23.9% | 22.5% | 🎲尖峰 |
| xLSTM_h64_w60 | xLSTM | 0/1/3 | 0/1/4 | 1/2/5 | 1/2/5 | → 31%(Δ+3%) | 28.2% | 22.6% | 🎲尖峰 |
| AG_DeepAR_qmean | AG | 0/0/0 | 0/0/1 | 1/1/2 | 1/2/4 | 📉 19%(Δ-7%) | 25.4% | 24.1% | 🎲尖峰 |
| xLSTM_h256_w40 | xLSTM | 1/2/2 | 1/2/3 | 1/2/3 | 1/2/3 | 📈 30%(Δ+3%) | 26.8% | 23.2% | 🎲尖峰 |
| AG_TemporalFusionTransformer_q0.6 | AG | 0/1/1 | 0/1/1 | 1/2/2 | 1/2/3 | 📈 29%(Δ+3%) | 25.7% | 24.4% | 🎲尖峰 |
| LSTM_cov_h128_w5 | LSTM | 1/1/1 | 1/1/1 | 1/1/1 | 1/2/2 | → 29%(Δ+1%) | 28.4% | 24.5% | 🎲尖峰 |
| AG_Chronos2_q0.7 | AG | 0/0/1 | 0/0/2 | 0/0/3 | 1/1/5 | → 27%(Δ+2%) | 24.8% | 23.5% | 🎲尖峰 |
| LSTM_h192_w15 | LSTM | 1/1/2 | 1/1/3 | 1/1/4 | 1/1/4 | 📈 34%(Δ+6%) | 27.6% | 22.6% | — |
| AG_Chronos2SmallFineTuned_q0.9 | AG | 0/0/0 | 0/0/0 | 0/0/0 | 1/1/3 | 📉 21%(Δ-3%) | 25.4% | 24.1% | 🎲尖峰 |
| LSTM_cov_h128_w40 | LSTM | 0/0/1 | 1/1/2 | 1/1/2 | 1/1/2 | → 31%(Δ+1%) | 29.5% | 25.3% | — |
| AG_WeightedEnsemble_q0.3 | AG | 0/0/0 | 0/0/0 | 0/0/0 | 1/1/2 | → 29%(Δ+1%) | 24.5% | 23.2% | 🎲尖峰 |
| AG_WeightedEnsemble_q0.4 | AG | 0/0/0 | 0/0/0 | 0/0/0 | 1/1/2 | → 28%(Δ+2%) | 25.8% | 24.4% | 🎲尖峰 |
| DensityOpt_nf_all_vote_20 | DensityOpt | 0/0/1 | 1/1/2 | 1/1/2 | 1/1/2 | → 27%(Δ+2%) | 25.5% | 21.1% | — |
| LSTM_h128_w50 | LSTM | 0/0/1 | 1/1/2 | 1/1/2 | 1/1/2 | → 26%(Δ-1%) | 26.3% | 22.4% | — |
| DensityOpt_cov3_sel17_20 | DensityOpt | 1/1/1 | 1/1/1 | 1/1/1 | 1/1/2 | → 24%(Δ-1%) | 25.0% | 20.3% | — |
| DensityOpt_ag_lstm_core14_ag3_ov3_ | DensityOpt | 0/0/1 | 0/0/1 | 0/0/1 | 1/1/2 | 📉 21%(Δ-3%) | 24.7% | 20.0% | — |
| DensityOpt_lstm_staple_b1_sel14_ov | DensityOpt | 0/0/1 | 0/0/1 | 0/0/1 | 1/1/2 | 📉 21%(Δ-4%) | 25.0% | 19.7% | — |
| AG_DeepAR_q0.2 | AG | 0/1/1 | 0/1/1 | 0/2/2 | 0/3/4 | 📈 28%(Δ+3%) | 24.7% | 23.3% | 🎲尖峰 |
| AG_DeepAR_q0.3 | AG | 0/0/0 | 0/1/1 | 0/2/3 | 0/2/4 | 📉 20%(Δ-6%) | 25.2% | 23.7% | 🎲尖峰 |
| AG_ChronosWithRegressor[bolt_small | AG | 0/1/2 | 0/1/2 | 0/1/2 | 0/2/3 | 📈 33%(Δ+5%) | 25.4% | 24.1% | 🎲尖峰 |
| AG_ChronosWithRegressor[bolt_small | AG | 0/1/2 | 0/1/2 | 0/1/2 | 0/2/3 | 📈 33%(Δ+5%) | 25.4% | 24.1% | 🎲尖峰 |
| AG_AutoETS_q0.3 | AG | 0/1/2 | 0/2/3 | 0/2/3 | 0/2/3 | → 24%(Δ-2%) | 26.1% | 21.1% | 🎲尖峰 |
| AG_DynamicOptimizedTheta_q0.3 | AG | 0/1/2 | 0/2/3 | 0/2/3 | 0/2/3 | → 24%(Δ-2%) | 26.1% | 21.1% | 🎲尖峰 |
| AG_TemporalFusionTransformer_q0.5 | AG | 0/0/0 | 0/0/0 | 0/1/2 | 0/2/3 | → 24%(Δ+1%) | 24.3% | 22.9% | 🎲尖峰 |
| AG_TemporalFusionTransformer_qmean | AG | 0/0/0 | 0/0/0 | 0/1/2 | 0/2/3 | → 24%(Δ+1%) | 24.3% | 22.9% | 🎲尖峰 |
| AG_Chronos2SmallFineTuned_q0.7 | AG | 0/0/0 | 0/0/0 | 0/0/0 | 0/2/2 | → 23%(Δ-0%) | 25.1% | 23.7% | 🎲尖峰 |
| AG_Chronos2_q0.8 | AG | 0/0/1 | 0/0/1 | 0/1/3 | 0/1/5 | 📉 23%(Δ-4%) | 26.4% | 25.0% | 🎲尖峰 |
| AG_ChronosWithRegressor[bolt_small | AG | 0/1/1 | 0/1/1 | 0/1/3 | 0/1/4 | → 27%(Δ+1%) | 25.8% | 24.4% | 🎲尖峰 |
| xLSTM_cov_h128_w10cov | xLSTM | 0/0/2 | 0/1/3 | 0/1/3 | 0/1/3 | 📈 32%(Δ+3%) | 28.9% | 25.3% | — |

## 🏆 命中率 Top-30 (已剔除 dead 方法)

> 排名按全样本命中率 (CI 下界判可靠); `近14期` = 最近 14 期命中率 (描述性近况, 非预测), 与全样本对比看趋势.

| # | 方法 | 类别 | 天数 | 命中率 | 95%CI | 可靠性 | 最高 | 趋势 | 近14期 |
|---|------|------|------|--------|-------|------|------|------|------|
| 1 | LSTM_cov_h128_w40 | LSTM | 19 | **29.5%** | [25%,33%] | ✅reliable+ | 10 | → | 30% (14d) |
| 2 | xLSTM_cov_h128_w10cov | xLSTM | 19 | **28.9%** | [25%,33%] | ✅reliable+ | 9 | → | 31% (14d) |
| 3 | LSTM_h64_w7 | LSTM | 19 | **28.4%** | [26%,31%] | ✅reliable+ | 9 | → | 29% (14d) |
| 4 | xLSTM_h128_w20 | xLSTM | 19 | **28.4%** | [24%,32%] | 🟡tentative+ | 9 | → | 28% (14d) |
| 5 | LSTM_cov_h128_w5 | LSTM | 19 | **28.4%** | [24%,33%] | 🟡tentative+ | 10 | → | 29% (14d) |
| 6 | LSTM_cov_h256_w5 | LSTM | 19 | **28.4%** | [24%,33%] | 🟡tentative+ | 10 | → | 28% (14d) |
| 7 | LSTM_h256_w30 | LSTM | 20 | **28.2%** | [25%,32%] | 🟡tentative+ | 8 | → | 29% (14d) |
| 8 | LSTM_h128_w60 | LSTM | 20 | **28.2%** | [24%,32%] | 🟡tentative+ | 8 | → | 29% (14d) |
| 9 | xLSTM_h64_w60 | xLSTM | 19 | **28.2%** | [23%,33%] | 🟡tentative+ | 10 | → | 27% (14d) |
| 10 | xLSTM_cov_h96_w20cov | xLSTM | 19 | **28.2%** | [24%,32%] | 🟡tentative+ | 8 | → | 25% (14d) |
| 11 | xLSTM_cov_h128_w60cov | xLSTM | 19 | **28.2%** | [25%,32%] | 🟡tentative+ | 8 | → | 29% (14d) |
| 12 | LSTM_h128_w15 | LSTM | 20 | **28.0%** | [24%,32%] | 🟡tentative+ | 8 | → | 28% (14d) |
| 13 | DensityOpt_lstm_core17_cold5_22 | DensityOpt | 19 | **28.0%** | [24%,32%] | 🟡tentative+ | 10 | → | 27% (14d) |
| 14 | DensityOpt_lstm_recent10_core17_cold5_ | DensityOpt | 19 | **28.0%** | [24%,32%] | 🟡tentative+ | 10 | → | 27% (14d) |
| 15 | xLSTM_h256_w10 | xLSTM | 19 | **27.9%** | [24%,32%] | 🟡tentative+ | 9 | → | 28% (14d) |
| 16 | xLSTM_h256_w60 | xLSTM | 19 | **27.9%** | [23%,32%] | 🟡tentative+ | 8 | → | 28% (14d) |
| 17 | LSTM_h64_w8 | LSTM | 19 | **27.6%** | [25%,30%] | 🟡tentative+ | 8 | → | 28% (14d) |
| 18 | LSTM_h192_w15 | LSTM | 19 | **27.6%** | [23%,32%] | 🟡tentative+ | 10 | → | 28% (14d) |
| 19 | LSTM_cov_h128_w30 | LSTM | 19 | **27.6%** | [25%,30%] | 🟡tentative+ | 7 | → | 28% (14d) |
| 20 | LSTM_h128_w30 | LSTM | 20 | **27.5%** | [24%,31%] | 🟡tentative+ | 8 | → | 28% (14d) |
| 21 | LSTM_h64_w3 | LSTM | 19 | **27.4%** | [24%,31%] | 🟡tentative+ | 8 | → | 29% (14d) |
| 22 | LSTM_h128_w8 | LSTM | 19 | **27.4%** | [23%,31%] | 🟡tentative+ | 8 | → | 26% (14d) |
| 23 | LSTM_h192_w12 | LSTM | 19 | **27.4%** | [24%,31%] | 🟡tentative+ | 8 | → | 28% (14d) |
| 24 | xLSTM_h64_w7 | xLSTM | 19 | **27.4%** | [23%,32%] | 🟡tentative+ | 9 | → | 28% (14d) |
| 25 | LSTM_cov_h64_w60 | LSTM | 19 | **27.4%** | [24%,31%] | 🟡tentative+ | 8 | → | 28% (14d) |
| 26 | DensityOpt_lstm_vote25_replace5_cold | DensityOpt | 19 | **27.4%** | [24%,31%] | 🟡tentative+ | 10 | → | 28% (14d) |
| 27 | DensityOpt_lstm_core17_npts3_20 | DensityOpt | 19 | **27.4%** | [24%,31%] | 🟡tentative+ | 9 | → | 28% (14d) |
| 28 | LSTM_h128_w5 | LSTM | 19 | **27.1%** | [23%,31%] | 🟡tentative+ | 8 | → | 28% (14d) |
| 29 | LSTM_h128_w12 | LSTM | 19 | **27.1%** | [24%,30%] | 🟡tentative+ | 7 | → | 27% (14d) |
| 30 | LSTM_h192_w60 | LSTM | 19 | **27.1%** | [24%,30%] | 🟡tentative+ | 7 | → | 29% (14d) |

## 📊 各类别最佳方法

- **AG**: AG_Chronos2_q0.8 — 26.4% (均5.3/20, max=10, 趋势→)
- **LSTM**: LSTM_cov_h128_w40 — 29.5% (均5.9/20, max=10, 趋势→)
- **LSTM**: LSTM_cov_h128_w40 — 29.5% (均5.9/20, max=10, 趋势→)
- **xLSTM**: xLSTM_cov_h128_w10cov — 28.9% (均5.8/20, max=9, 趋势→)
- **NF**: NF_PatchTST_MAE — 25.3% (均5.0/20, max=9, 趋势→)
- **DensityOpt**: DensityOpt_lstm_core17_cold5_22 — 28.0% (均6.2/22, max=10, 趋势→)

## 🗑️ 已剔除方法 (35个, 不进入排名/推荐)

| 方法 | 命中率 | 天数 | CI上界 | 剔除原因 |
|------|--------|------|--------|----------|
| E97_ranked_seeds | 0.0% | 19 | 0.0% | mechanism-degenerate |
| AG_SeasonalNaive_q0.1 | 20.3% | 146 | 21.7% | statistically-dead (n=146, CI_hi=0.217<0.25) |
| Sparse_NPTS_s20 | 20.5% | 19 | 23.9% | mechanism-degenerate |
| DensityOpt_sparse_npts_only_20 | 20.5% | 19 | 23.9% | mechanism-degenerate |
| Sparse_NPTS_s40 | 20.8% | 19 | 24.2% | mechanism-degenerate |
| DensityOpt_sparse_npts_only_25 | 20.9% | 19 | 24.0% | mechanism-degenerate |
| AG_SeasonalNaive_q0.9 | 21.0% | 146 | 22.3% | statistically-dead (n=146, CI_hi=0.223<0.25) |
| AG_DirectTabular_q0.9 | 21.6% | 146 | 22.9% | statistically-dead (n=146, CI_hi=0.229<0.25) |
| NF_DeepAR_Bernoulli | 21.6% | 19 | 23.7% | mechanism-degenerate |
| DensityOpt_nf_deepar_only_20 | 21.6% | 19 | 23.7% | mechanism-degenerate |
| AG_RecursiveTabular_q0.1 | 21.8% | 146 | 23.0% | statistically-dead (n=146, CI_hi=0.230<0.25) |
| AG_SeasonalNaive_q0.2 | 22.1% | 146 | 23.4% | statistically-dead (n=146, CI_hi=0.234<0.25) |
| AG_RecursiveTabular_q0.9 | 22.1% | 146 | 23.4% | statistically-dead (n=146, CI_hi=0.234<0.25) |
| AG_DeepAR_q0.9 | 22.2% | 145 | 23.5% | statistically-dead (n=145, CI_hi=0.235<0.25) |
| AG_SeasonalNaive_q0.8 | 22.4% | 146 | 23.8% | statistically-dead (n=146, CI_hi=0.238<0.25) |
| AG_RecursiveTabular_q0.2 | 22.5% | 146 | 23.8% | statistically-dead (n=146, CI_hi=0.238<0.25) |
| Sparse_Theta_s10 | 22.6% | 19 | 26.3% | mechanism-degenerate |
| Sparse_Theta_s20 | 22.9% | 19 | 27.1% | mechanism-degenerate |
| Sparse_ETS_s20 | 22.9% | 19 | 27.1% | mechanism-degenerate |
| AG_RecursiveTabular_q0.8 | 23.2% | 146 | 24.5% | statistically-dead (n=146, CI_hi=0.245<0.25) |
| DensityOpt_lstm_freq_sel25_a05 | 23.2% | 19 | 26.1% | mechanism-degenerate |
| DensityOpt_lstm_freq_sel25_a10 | 23.2% | 19 | 26.1% | mechanism-degenerate |
| AG_WeightedEnsemble_q0.9 | 23.2% | 146 | 24.7% | statistically-dead (n=146, CI_hi=0.247<0.25) |
| AG_SeasonalNaive_q0.7 | 23.2% | 146 | 24.6% | statistically-dead (n=146, CI_hi=0.246<0.25) |
| AG_RecursiveTabular_q0.7 | 23.2% | 146 | 24.6% | statistically-dead (n=146, CI_hi=0.246<0.25) |
| AG_DirectTabular_q0.8 | 23.2% | 146 | 24.6% | statistically-dead (n=146, CI_hi=0.246<0.25) |
| AG_Chronos2_q0.1 | 23.4% | 146 | 24.7% | statistically-dead (n=146, CI_hi=0.247<0.25) |
| AG_RecursiveTabular_q0.6 | 23.4% | 146 | 24.6% | statistically-dead (n=146, CI_hi=0.246<0.25) |
| AG_RecursiveTabular_q0.3 | 23.4% | 146 | 25.0% | statistically-dead (n=146, CI_hi=0.250<0.25) |
| Sparse_Theta_s40 | 23.4% | 19 | 27.1% | mechanism-degenerate |
| DensityOpt_recency_d095_pure_20 | 23.4% | 19 | 27.1% | mechanism-degenerate |
| AG_TemporalFusionTransformer_q0.1 | 23.5% | 145 | 24.7% | statistically-dead (n=145, CI_hi=0.247<0.25) |
| AG_Chronos2_qmean | 23.7% | 146 | 24.9% | statistically-dead (n=146, CI_hi=0.249<0.25) |
| AG_Chronos2_q0.5 | 23.7% | 146 | 24.9% | statistically-dead (n=146, CI_hi=0.249<0.25) |
| DensityOpt_recency_d080_pure_20 | 23.7% | 19 | 27.1% | mechanism-degenerate |

## 🔗 组合建议

以下方法命中率高且来自不同类别，适合组合使用:

- **LSTM_cov_h128_w40** (LSTM) — 29.5%
- **xLSTM_cov_h128_w10cov** (xLSTM) — 28.9%
- **DensityOpt_lstm_core17_cold5_22** (DensityOpt) — 28.0%

## 📐 Sharpe稳定性 Top-10 (均值高+波动小)

| # | 方法 | Sharpe | 均值 | 标准差 |
|---|------|--------|------|--------|
| 1 | LSTM_h64_w7 | 0.2507 | 28.4% | 6.7% |
| 2 | LSTM_cov_h128_w40 | 0.2489 | 29.5% | 9.2% |
| 3 | xLSTM_cov_h128_w10cov | 0.2485 | 28.9% | 8.2% |
| 4 | xLSTM_cov_h128_w60cov | 0.2470 | 28.2% | 6.9% |
| 5 | LSTM_cov_h128_w30 | 0.2467 | 27.6% | 5.9% |
| 6 | LSTM_h256_w30 | 0.2460 | 28.2% | 7.3% |
| 7 | LSTM_h64_w8 | 0.2456 | 27.6% | 6.1% |
| 8 | LSTM_h128_w60 | 0.2428 | 28.2% | 7.9% |
| 9 | xLSTM_h256_w10 | 0.2406 | 27.9% | 7.7% |
| 10 | xLSTM_h128_w20 | 0.2405 | 28.4% | 8.7% |

> Sharpe = 均值 - 0.5×标准差. 越高=越稳定可靠.

## 🔄 反转效应 (前一天Top→第二天平均回落20pp)


**今日回避** (昨天≥35%命中, 今天大概率回落):
- ~~AG_DeepAR_q0.7~~ (昨50%)
- ~~AG_ChronosWithRegressor[bolt_small]_qmean~~ (昨45%)
- ~~AG_ChronosWithRegressor[bolt_small]_q0.5~~ (昨45%)
- ~~LSTM_h64_w7~~ (昨45%)
- ~~LSTM_cov_h256_w50~~ (昨45%)
- ~~AG_SeasonalNaive_q0.7~~ (昨40%)
- ~~AG_RecursiveTabular_q0.3~~ (昨40%)
- ~~xLSTM_h64_w40~~ (昨40%)

**今日优先** (昨天低命中但历史强, 反弹信号):
- **DensityOpt_lstm_core17_cold5_22** (历史28.0%, 昨14%→反弹)
- **DensityOpt_lstm_recent10_core17_cold5_22** (历史28.0%, 昨14%→反弹)