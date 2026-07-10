# 方法命中率统计 — 2026-07-11

**评估天数**: 179 | **有效方法**: 453 | **已剔除**: 35 | **已退役(过时)**: 15 | **基线**: 25%

> ⚠️ **可达性说明 (E100, 179天回测)**: KL8 每号≈i.i.d. Bernoulli(0.25), size-20 池期望命中 5.0; 历史最佳方法均值 ~6.5/20 (33%), 单日 max 8-9. **size-20 稳定命中 10-12 不可达** (结构上限). 目标1(大池冲命中数)见下方 size-30/35 共识池 (mean≈7.8/9.1, max 10/12); 目标2(选k中k全中)属彩票级长尾(0/9 回测). 推荐按 bootstrap 95%CI 下界排序, 而非单点命中率.

---


## 🎯 今日推荐 Top-3 (可靠性优先: CI下界 > 基线)

**#1 xLSTM_cov_h64_w60cov**  [✅可靠]
- 命中率=28.1% | 95%CI[25.9%, 30.1%] | t=+2.8 | 历史52天
- 号码(20): `2, 7, 11, 13, 24, 25, 52, 53, 54, 58, 59, 61, 64, 65, 67, 71, 72, 74, 77, 79`

**#2 LSTM_h64_w7**  [✅可靠]
- 命中率=27.6% | 95%CI[25.5%, 30.0%] | t=+2.2 | 历史52天
- 号码(20): `2, 5, 7, 9, 11, 12, 18, 21, 27, 34, 41, 52, 53, 54, 56, 63, 64, 69, 71, 73`

**#3 LSTM_h192_w12**  [✅可靠]
- 命中率=27.4% | 95%CI[25.5%, 29.3%] | t=+2.3 | 历史52天
- 号码(20): `2, 5, 7, 8, 9, 10, 12, 16, 18, 27, 34, 41, 50, 53, 56, 57, 59, 63, 71, 73`

> 选择逻辑: 先选 bootstrap 95%CI 下界 > 25% 的 reliable+ 方法, 其次 tentative+ (命中率>27%但历史<8天), 剔除 dead 与昨日反转回避. 三注已强制去相关(跨类别+池差异).


## 🎫 多注 max-of-3 (冲命中数最优实战打法)

| 注 | 方法 | 号码(20) |
|---|------|----------|
| P1 | xLSTM_cov_h64_w60cov | 2, 7, 11, 13, 24, 25, 52, 53, 54, 58, 59, 61, 64, 65, 67, 71, 72, 74, 77, 79 |
| P2 | LSTM_h64_w7 | 2, 5, 7, 9, 11, 12, 18, 21, 27, 34, 41, 52, 53, 54, 56, 63, 64, 69, 71, 73 |
| P3 | LSTM_h192_w12 | 2, 5, 7, 8, 9, 10, 12, 16, 18, 27, 34, 41, 50, 53, 56, 57, 59, 63, 71, 73 |

**3注并集 (37号)** — 扫雷, 回测均值≈10命中(max 12):
- `2, 5, 7, 8, 9, 10, 11, 12, 13, 16, 18, 21, 24, 25, 27, 34, 41, 50, 52, 53, 54, 56, 57, 58, 59, 61, 63, 64, 65, 67, 69, 71, 72, 73, 74, 77, 79`

> best-of-3≈6.9/20 (P≥8≈22%, max 8); 3注并集~36号≈10命中(max 12). 单池命中率不变(~32%), 但多注取最好的一注/并集能稳定提升**命中数** — 这是 size-20 上限下唯一可行的'更多命中'路径.


## 🎯 目标1 — 大池冲命中数 (共识 top-N)

**size-30** (回测 mean≈7.8, max 10):
- `2, 5, 7, 9, 11, 12, 13, 15, 18, 21, 27, 34, 36, 41, 44, 50, 51, 52, 53, 54, 56, 57, 59, 61, 63, 64, 66, 69, 71, 73`

**size-35** (回测 mean≈9.1, max 12):
- `1, 2, 5, 7, 9, 11, 12, 13, 15, 18, 21, 26, 27, 28, 34, 36, 41, 44, 50, 51, 52, 53, 54, 56, 57, 59, 61, 63, 64, 66, 69, 71, 73, 77, 78`

> ⚠️ 命中 15/30 在 9 天回测里**从未出现** (上限 ~10/30, ~12/35). 大池只提升命中**数**, 不提升命中**率**; 期望 ≈ size×33%.


## 🎰 目标2 — 小池全中 选k中k (高置信核)

| 选k | 共识高置信核 | overdue 备选 |
|---|---|---|
| 选7 | 2, 5, 7, 12, 27, 53, 71 | 3, 4, 17, 24, 51, 52, 66 |
| 选8 | 2, 5, 7, 12, 27, 53, 63, 71 | 3, 4, 17, 24, 51, 52, 66, 75 |
| 选9 | 2, 5, 7, 12, 27, 34, 53, 63, 71 | 3, 4, 17, 24, 25, 51, 52, 66, 75 |
| 选10 | 2, 5, 7, 12, 27, 34, 52, 53, 63, 71 | 3, 4, 17, 24, 25, 31, 51, 52, 66, 75 |

> ⚠️ **全中是彩票级长尾**: 随机 选7中7≈1/41000, 选10中10≈1/8.9M; 9 天回测 0 次全中. 此核为'最可能全中'的押注号, **非可达目标**. 理性当娱乐, 勿加注.


## 🔗 Top组合 (追求更高命中数)

**组合方法**: cov_h64_w60cov + h64_w7

**并集 (32号)** — 命中数最大化:
- `2, 5, 7, 9, 11, 12, 13, 18, 21, 24, 25, 27, 34, 41, 52, 53, 54, 56, 58, 59, 61, 63, 64, 65, 67, 69, 71, 72, 73, 74, 77, 79`

**交集 (8号)** — 密度最高:
- `2, 7, 11, 52, 53, 54, 64, 71`

**三方并集 (37号)**:
- `2, 5, 7, 8, 9, 10, 11, 12, 13, 16, 18, 21, 24, 25, 27, 34, 41, 50, 52, 53, 54, 56, 57, 58, 59, 61, 63, 64, 65, 67, 69, 71, 72, 73, 74, 77, 79`

## ⚡ 今日提醒

- **📣 本周提醒: 133个方法近7天≥2次高命中(40+/45+/50+) — 趋势状态见'多次高命中'区块 (描述性, 不预测明天)**
  - DensityOpt_lstm_staple_b1_sel14_ov(近7天2×50+/📈), DensityOpt_lstm_blk3_sel14_overdue(近7天2×50+/📈), DensityOpt_zone24_meta_K14_decay03(近7天2×50+/📈), DensityOpt_zone24_meta_K20_decay03(近7天2×50+/📈), DensityOpt_cov2_blk3_sel13_ov2_20(近7天1×50+/📈)
- **📈 51个方法近期上升趋势**
  - DensityOpt_lstm_staple_b1_sel16_overdue2_18, DensityOpt_lstm_staple_b1_sel14_overdue2_16, DensityOpt_lstm_staple_b15_sel17_overdue3_20, DensityOpt_lstm_blk3_sel16_overdue2_18, DensityOpt_lstm_staple_b15_sel16_overdue4_20
- **🔄 反转回避: 昨天Top 20个方法(≥35%)今天大概率回落**
  - AG_WeightedEnsemble_q0.7, AG_Chronos2_q0.7, AG_ChronosWithRegressor[bolt_small]_q0.8, xLSTM_h96_w5, xLSTM_h128_w40
- **🔄 反转优先: 昨天低命中但历史强的2个方法今天可能反弹**
  - xLSTM_h64_w30, xLSTM_h96_w15


## ⭐ 高命中方法追踪 (45+/50+) 与次日表现

> **诚实头条**: 所有方法在任意 45+ 命中日之后, **次日平均命中率 = 24.4%** (n=761 次) — 紧贴 25% 基线。45+/50+ 是孤立尖峰, **不预测明天** (E106/E107: 当日赢家每日重排, lag-k 自相关≈0)。下表用于识别'多次高命中但次日回落'的方法, 避免追昨日运气。

### 多次 45+ 命中的方法 (按次数排序)

| 方法 | 类别 | 45+次 | 50+次 | 次日均命中 | 次日n | 历史均 | CI下界 | 天数 | 判定 |
|------|------|------:|------:|------:|------:|------:|------:|----:|------|
| AG_DirectTabular_q0.1 | AG | 8 | 3 | 25.6% | 8 | 25.2% | 24.0% | 179 | 🎲 尖峰(次日回落) |
| AG_AutoETS_q0.3 | AG | 7 | 3 | 30.7% | 7 | 27.9% | 25.2% | 52 | ✅ 持续(罕见) |
| AG_DynamicOptimizedTheta_q0.3 | AG | 7 | 3 | 30.7% | 7 | 27.9% | 25.2% | 52 | ✅ 持续(罕见) |
| AG_TemporalFusionTransformer_q0.5 | AG | 7 | 2 | 21.4% | 7 | 24.4% | 23.2% | 178 | 🎲 尖峰(次日回落) |
| AG_TemporalFusionTransformer_qmean | AG | 7 | 2 | 21.4% | 7 | 24.4% | 23.2% | 178 | 🎲 尖峰(次日回落) |
| AG_ChronosWithRegressor[bolt_small]_q0 | AG | 7 | 1 | 28.6% | 7 | 25.2% | 23.9% | 179 | 🎲 尖峰(次日回落) |
| AG_SeasonalNaive_q0.4 | AG | 7 | 1 | 25.7% | 7 | 24.6% | 23.2% | 179 | 🎲 尖峰(次日回落) |
| AG_ChronosWithRegressor[bolt_small]_q0 | AG | 7 | 1 | 25.0% | 7 | 25.9% | 24.6% | 179 | 🎲 尖峰(次日回落) |
| AG_DirectTabular_q0.2 | AG | 6 | 3 | 25.8% | 6 | 25.7% | 24.3% | 179 | 🎲 尖峰(次日回落) |
| AG_TemporalFusionTransformer_q0.9 | AG | 6 | 2 | 28.3% | 6 | 24.2% | 22.8% | 178 | 🎲 尖峰(次日回落) |
| xLSTM_h64_w7 | xLSTM | 6 | 2 | 20.8% | 6 | 27.2% | 24.4% | 52 | 🎲 尖峰(次日回落) |
| AG_TemporalFusionTransformer_q0.6 | AG | 6 | 1 | 25.0% | 6 | 25.4% | 24.1% | 178 | 🎲 尖峰(次日回落) |
| AG_Chronos2SmallFineTuned_q0.1 | AG | 6 | 0 | 27.5% | 6 | 25.7% | 24.4% | 178 | 🎲 尖峰(次日回落) |
| AG_ChronosWithRegressor[bolt_small]_q0 | AG | 6 | 0 | 20.8% | 6 | 24.4% | 23.2% | 179 | 🎲 尖峰(次日回落) |
| AG_WeightedEnsemble_q0.8 | AG | 5 | 3 | 27.0% | 5 | 25.0% | 23.7% | 179 | 🎲 尖峰(次日回落) |
| AG_Chronos2_q0.7 | AG | 5 | 2 | 36.2% | 4 | 25.2% | 23.8% | 179 | 🎲 尖峰(次日回落) |
| xLSTM_h256_w20 | xLSTM | 5 | 2 | 27.0% | 5 | 26.2% | 23.6% | 52 | 🎲 尖峰(次日回落) |
| xLSTM_cov_h64_w12cov | xLSTM | 5 | 2 | 20.0% | 5 | 25.8% | 23.1% | 52 | 🎲 尖峰(次日回落) |
| AG_TemporalFusionTransformer_q0.1 | AG | 5 | 1 | 26.0% | 5 | 24.0% | 22.8% | 178 | 🎲 尖峰(次日回落) |
| AG_Chronos2SmallFineTuned_q0.7 | AG | 5 | 1 | 25.0% | 5 | 25.0% | 23.7% | 178 | 🎲 尖峰(次日回落) |
| AG_Chronos2SmallFineTuned_q0.3 | AG | 5 | 1 | 22.0% | 5 | 25.3% | 24.2% | 178 | 🎲 尖峰(次日回落) |
| AG_DirectTabular_q0.3 | AG | 5 | 0 | 31.0% | 5 | 25.8% | 24.5% | 179 | 🎲 尖峰(次日回落) |
| AG_Chronos2SmallFineTuned_q0.5 | AG | 5 | 0 | 26.0% | 5 | 25.3% | 24.1% | 178 | 🎲 尖峰(次日回落) |
| AG_Chronos2SmallFineTuned_qmean | AG | 5 | 0 | 26.0% | 5 | 25.3% | 24.1% | 178 | 🎲 尖峰(次日回落) |
| AG_WeightedEnsemble_q0.2 | AG | 5 | 0 | 24.0% | 5 | 24.5% | 23.3% | 179 | 🎲 尖峰(次日回落) |

### 🗑️ 建议忽略 (长期低命中, n≥20 且 CI 上界 ≤ 25%): 35 个

| 方法 | 类别 | 历史均命中 | CI上界 | 天数 | 原因 |
|------|------|------:|------:|----:|------|
| E97_ranked_seeds | E97 | 0.0% | 0.0% | 52 | dead (机制退化/统计性低于随机) |
| AG_SeasonalNaive_q0.1 | AG | 20.9% | 22.1% | 179 | dead (机制退化/统计性低于随机) |
| AG_DirectTabular_q0.9 | AG | 22.0% | 23.1% | 179 | dead (机制退化/统计性低于随机) |
| AG_SeasonalNaive_q0.9 | AG | 22.1% | 23.4% | 179 | dead (机制退化/统计性低于随机) |
| AG_RecursiveTabular_q0.1 | AG | 22.1% | 23.3% | 179 | dead (机制退化/统计性低于随机) |
| AG_DeepAR_q0.9 | AG | 22.5% | 23.7% | 178 | dead (机制退化/统计性低于随机) |
| AG_RecursiveTabular_q0.9 | AG | 22.6% | 23.8% | 179 | dead (机制退化/统计性低于随机) |
| AG_SeasonalNaive_q0.2 | AG | 22.8% | 24.0% | 179 | dead (机制退化/统计性低于随机) |
| AG_RecursiveTabular_q0.2 | AG | 23.0% | 24.2% | 179 | dead (机制退化/统计性低于随机) |
| AG_SeasonalNaive_q0.8 | AG | 23.0% | 24.2% | 179 | dead (机制退化/统计性低于随机) |
| AG_RecursiveTabular_q0.7 | AG | 23.0% | 24.2% | 179 | dead (机制退化/统计性低于随机) |
| Sparse_ETS_s20 | Sparse | 23.1% | 25.3% | 52 | dead (机制退化/统计性低于随机) |
| Sparse_Theta_s20 | Sparse | 23.1% | 25.3% | 52 | dead (机制退化/统计性低于随机) |
| DensityOpt_recency_d095_pure_20 | DensityOpt | 23.3% | 25.3% | 52 | dead (机制退化/统计性低于随机) |
| AG_SeasonalNaive_q0.7 | AG | 23.4% | 24.5% | 179 | dead (机制退化/统计性低于随机) |
| AG_WeightedEnsemble_q0.9 | AG | 23.4% | 24.7% | 179 | dead (机制退化/统计性低于随机) |
| DensityOpt_recency_d080_pure_20 | DensityOpt | 23.4% | 25.5% | 52 | dead (机制退化/统计性低于随机) |
| Sparse_Theta_s40 | Sparse | 23.4% | 25.4% | 52 | dead (机制退化/统计性低于随机) |
| Sparse_Theta_s10 | Sparse | 23.5% | 25.7% | 52 | dead (机制退化/统计性低于随机) |
| AG_RecursiveTabular_q0.6 | AG | 23.5% | 24.7% | 179 | dead (机制退化/统计性低于随机) |
| AG_DirectTabular_q0.8 | AG | 23.6% | 24.9% | 179 | dead (机制退化/统计性低于随机) |
| AG_RecursiveTabular_q0.8 | AG | 23.6% | 24.9% | 179 | dead (机制退化/统计性低于随机) |
| AG_SeasonalNaive_q0.6 | AG | 23.6% | 24.8% | 179 | dead (机制退化/统计性低于随机) |
| AG_Chronos2_q0.2 | AG | 23.7% | 24.9% | 179 | dead (机制退化/统计性低于随机) |
| AG_Chronos2_q0.5 | AG | 23.8% | 25.0% | 179 | dead (机制退化/统计性低于随机) |


## 📈 多次高命中方法追踪 (40+/45+/50+ × 周/10天/半月/月) 与命中趋势

> 统计每个方法在 **近1周(7)/近10天/近半月(15)/近1月(30)** 内出现 **≥40% / ≥45% / ≥50%** 命中的次数 (每格 `50+/45+/40+`), 并给出 近7天 vs 近30天 命中趋势 (📈近期热/📉冷/→平)。**描述性近况, 非预测**: 任意 40+ 命中日之后次日平均命中率 = 24.8% (n=2459) 紧贴 25% 基线, 高命中不预测明天 (E106/E108)。

### 📣 本周提醒 — 近7天内 ≥2 次高命中的方法 (趋势状态, 共 133 个)

- **DensityOpt_lstm_staple_b1_sel14_overdue2** (DensityOpt) — 近7天 2×50+ / 2×45+ / 2×40+; 趋势 📈 (近7天 38% vs 近30天 28%, Δ+11%)
- **DensityOpt_lstm_blk3_sel14_overdue2_16** (DensityOpt) — 近7天 2×50+ / 2×45+ / 2×40+; 趋势 📈 (近7天 38% vs 近30天 27%, Δ+10%)
- **DensityOpt_zone24_meta_K14_decay03_20** (DensityOpt) — 近7天 2×50+ / 2×45+ / 2×40+; 趋势 📈 (近7天 36% vs 近30天 27%, Δ+9%)
- **DensityOpt_zone24_meta_K20_decay03_20** (DensityOpt) — 近7天 2×50+ / 2×45+ / 2×40+; 趋势 📈 (近7天 36% vs 近30天 27%, Δ+9%)
- **DensityOpt_cov2_blk3_sel13_ov2_20** (DensityOpt) — 近7天 1×50+ / 2×45+ / 3×40+; 趋势 📈 (近7天 37% vs 近30天 27%, Δ+10%)
- **DensityOpt_cov3_blk3_sel12_ov2_20** (DensityOpt) — 近7天 1×50+ / 2×45+ / 3×40+; 趋势 📈 (近7天 36% vs 近30天 27%, Δ+9%)
- **DensityOpt_ag_lstm_beta05_sel17_ov3_20** (DensityOpt) — 近7天 1×50+ / 2×45+ / 2×40+; 趋势 📈 (近7天 36% vs 近30天 27%, Δ+9%)
- **DensityOpt_lstm_staple_b3_sel15_overdue5** (DensityOpt) — 近7天 1×50+ / 2×45+ / 2×40+; 趋势 📈 (近7天 36% vs 近30天 27%, Δ+9%)
- **DensityOpt_meta_K10_decay03_20** (DensityOpt) — 近7天 1×50+ / 2×45+ / 2×40+; 趋势 📈 (近7天 35% vs 近30天 27%, Δ+8%)
- **DensityOpt_meta_K14_decay03_20** (DensityOpt) — 近7天 1×50+ / 2×45+ / 2×40+; 趋势 📈 (近7天 35% vs 近30天 27%, Δ+8%)
- **DensityOpt_meta_K20_decay03_20** (DensityOpt) — 近7天 1×50+ / 2×45+ / 2×40+; 趋势 📈 (近7天 35% vs 近30天 27%, Δ+8%)
- **DensityOpt_ag_weighted_a05b15_sel17_ov3_** (DensityOpt) — 近7天 1×50+ / 2×45+ / 2×40+; 趋势 📈 (近7天 35% vs 近30天 27%, Δ+8%)
- **DensityOpt_lstm_staple_b1_sel16_overdue4** (DensityOpt) — 近7天 1×50+ / 1×45+ / 4×40+; 趋势 📈 (近7天 37% vs 近30天 27%, Δ+10%)
- **DensityOpt_lstm_blk5_sel15_overdue5_20** (DensityOpt) — 近7天 1×50+ / 1×45+ / 4×40+; 趋势 📈 (近7天 36% vs 近30天 27%, Δ+10%)
- **DensityOpt_lstm_staple_b1_sel15_overdue5** (DensityOpt) — 近7天 1×50+ / 1×45+ / 4×40+; 趋势 📈 (近7天 36% vs 近30天 27%, Δ+10%)
- **DensityOpt_lstm_sel15_overdue5_20** (DensityOpt) — 近7天 1×50+ / 1×45+ / 4×40+; 趋势 📈 (近7天 36% vs 近30天 26%, Δ+9%)
- **DensityOpt_lstm_blk4_sel15_overdue5_20** (DensityOpt) — 近7天 1×50+ / 1×45+ / 4×40+; 趋势 📈 (近7天 36% vs 近30天 27%, Δ+9%)
- **DensityOpt_lstm_blk3_sel15_overdue5_20** (DensityOpt) — 近7天 1×50+ / 1×45+ / 4×40+; 趋势 📈 (近7天 36% vs 近30天 27%, Δ+9%)
- **DensityOpt_lstm_blk3_sel15_overdue3_18** (DensityOpt) — 近7天 1×50+ / 1×45+ / 3×40+; 趋势 📈 (近7天 39% vs 近30天 28%, Δ+11%)
- **DensityOpt_lstm_staple_b1_sel17_overdue3** (DensityOpt) — 近7天 1×50+ / 1×45+ / 3×40+; 趋势 📈 (近7天 36% vs 近30天 27%, Δ+10%)

### 多次高命中明细 (共 341 个方法符合, 按高命中次数取前 30; 每格 `50+/45+/40+` 次数)

| 方法 | 类别 | 近1周 | 近10天 | 近半月 | 近1月 | 命中趋势(7v30) | 历史均 | CI下界 | 判定 |
|------|------|:---:|:---:|:---:|:---:|------|------:|------:|------|
| AG_AutoETS_q0.3 | AG | 0/0/1 | 0/0/1 | 2/3/4 | 3/5/6 | → 29%(Δ-1%) | 27.9% | 25.2% | ✅持续 |
| AG_DynamicOptimizedTheta_q0.3 | AG | 0/0/1 | 0/0/1 | 2/3/4 | 3/5/6 | → 29%(Δ-1%) | 27.9% | 25.2% | ✅持续 |
| xLSTM_h64_w7 | xLSTM | 0/0/1 | 0/0/1 | 0/0/1 | 2/4/7 | → 28%(Δ+1%) | 27.2% | 24.4% | 🎲尖峰 |
| xLSTM_h256_w20 | xLSTM | 1/1/1 | 1/1/1 | 1/2/2 | 2/4/5 | → 29%(Δ+3%) | 26.2% | 23.6% | 🎲尖峰 |
| DensityOpt_lstm_staple_b3_sel15_ov | DensityOpt | 1/2/2 | 1/2/3 | 1/2/3 | 2/3/4 | 📈 36%(Δ+9%) | 25.7% | 23.2% | 🎲尖峰 |
| xLSTM_cov_h96_w7cov | xLSTM | 1/1/1 | 1/1/1 | 1/1/1 | 2/3/4 | → 29%(Δ+2%) | 26.5% | 23.9% | 🎲尖峰 |
| xLSTM_cov_h64_w30cov | xLSTM | 1/1/1 | 1/1/1 | 1/1/3 | 2/2/5 | → 26%(Δ-1%) | 25.6% | 23.2% | 🎲尖峰 |
| AG_DirectTabular_q0.2 | AG | 0/0/0 | 0/0/0 | 0/0/2 | 2/2/5 | 📉 24%(Δ-4%) | 25.7% | 24.3% | 🎲尖峰 |
| LSTM_h64_w7 | LSTM | 1/1/1 | 1/1/2 | 1/1/2 | 2/2/4 | → 30%(Δ+3%) | 27.6% | 25.5% | 🎲尖峰 |
| LSTM_h192_w10 | LSTM | 1/1/1 | 1/1/1 | 1/1/1 | 2/2/4 | → 29%(Δ+3%) | 24.7% | 22.6% | 🎲尖峰 |
| xLSTM_h128_w15 | xLSTM | 0/0/0 | 0/0/0 | 0/0/1 | 2/2/4 | 📉 24%(Δ-3%) | 26.8% | 24.4% | 🎲尖峰 |
| DensityOpt_lstm_staple_b1_sel14_ov | DensityOpt | 2/2/2 | 2/2/2 | 2/2/2 | 2/2/3 | 📈 38%(Δ+11%) | 26.6% | 23.7% | 🎲尖峰 |
| DensityOpt_lstm_blk3_sel14_overdue | DensityOpt | 2/2/2 | 2/2/2 | 2/2/2 | 2/2/3 | 📈 38%(Δ+10%) | 25.7% | 22.8% | 🎲尖峰 |
| DensityOpt_zone24_meta_K14_decay03 | DensityOpt | 2/2/2 | 2/2/2 | 2/2/2 | 2/2/3 | 📈 36%(Δ+9%) | 25.8% | 23.6% | 🎲尖峰 |
| DensityOpt_zone24_meta_K20_decay03 | DensityOpt | 2/2/2 | 2/2/2 | 2/2/2 | 2/2/3 | 📈 36%(Δ+9%) | 25.8% | 23.6% | 🎲尖峰 |
| DensityOpt_recency_top5_K14_20 | DensityOpt | 1/1/1 | 1/1/1 | 1/1/1 | 2/2/3 | 📈 31%(Δ+4%) | 26.2% | 24.0% | 🎲尖峰 |
| LSTM_cov_h64_w12 | LSTM | 1/1/1 | 1/1/1 | 1/1/1 | 2/2/2 | 📈 31%(Δ+4%) | 26.5% | 24.2% | 🎲尖峰 |
| xLSTM_h96_w30 | xLSTM | 1/1/1 | 2/2/2 | 2/2/2 | 2/2/2 | 📈 31%(Δ+7%) | 25.1% | 23.0% | 🎲尖峰 |
| xLSTM_h128_w40 | xLSTM | 0/2/3 | 0/2/3 | 0/2/4 | 1/4/6 | 📈 31%(Δ+4%) | 26.1% | 23.6% | 🎲尖峰 |
| xLSTM_h128_w5 | xLSTM | 0/0/0 | 0/1/1 | 0/1/1 | 1/4/4 | → 25%(Δ-2%) | 26.2% | 23.9% | 🎲尖峰 |
| LSTM_cov_h192_w40 | LSTM | 0/1/1 | 0/1/1 | 0/1/1 | 1/3/4 | → 29%(Δ+1%) | 27.0% | 24.6% | 🎲尖峰 |
| LSTM_h64_w20 | LSTM | 0/1/1 | 0/1/1 | 0/1/1 | 1/3/3 | 📈 34%(Δ+9%) | 25.5% | 23.1% | 🎲尖峰 |
| DensityOpt_cov2_blk3_sel13_ov2_20 | DensityOpt | 1/2/3 | 1/2/4 | 1/2/5 | 1/2/6 | 📈 37%(Δ+10%) | 25.9% | 23.2% | 🎲尖峰 |
| DensityOpt_lstm_staple_b15_sel17_o | DensityOpt | 1/1/3 | 1/1/3 | 1/1/4 | 1/2/5 | 📈 36%(Δ+9%) | 26.4% | 23.9% | 🎲尖峰 |
| DensityOpt_lstm_staple_b2_sel15_ov | DensityOpt | 1/1/3 | 1/1/4 | 1/1/4 | 1/2/5 | 📈 36%(Δ+10%) | 26.0% | 23.5% | 🎲尖峰 |
| DensityOpt_lstm_staple_b15_sel15_o | DensityOpt | 1/1/3 | 1/1/4 | 1/1/4 | 1/2/5 | 📈 36%(Δ+9%) | 26.1% | 23.6% | 🎲尖峰 |
| DensityOpt_lstm_blk8_sel15_overdue | DensityOpt | 1/1/3 | 1/1/3 | 1/1/4 | 1/2/5 | 📈 35%(Δ+9%) | 24.6% | 22.4% | 🎲尖峰 |
| LSTM_h256_w5 | LSTM | 1/1/2 | 1/1/2 | 1/1/3 | 1/2/5 | 📈 33%(Δ+4%) | 27.2% | 25.0% | 🎲尖峰 |
| LSTM_cov_h128_w50 | LSTM | 0/0/2 | 0/0/2 | 0/0/2 | 1/2/5 | → 29%(Δ+2%) | 26.8% | 24.2% | 🎲尖峰 |
| DensityOpt_ag_lstm_beta20_sel17_ov | DensityOpt | 1/1/3 | 1/1/3 | 1/1/3 | 1/2/4 | 📈 36%(Δ+8%) | 25.8% | 23.4% | 🎲尖峰 |

## 🏆 命中率 Top-30 (已剔除 dead 方法)

> 排名按全样本命中率 (CI 下界判可靠); `近14期` = 最近 14 期命中率 (描述性近况, 非预测), 与全样本对比看趋势.

| # | 方法 | 类别 | 天数 | 命中率 | 95%CI | 可靠性 | 最高 | 趋势 | 近14期 |
|---|------|------|------|--------|-------|------|------|------|------|
| 1 | xLSTM_cov_h128_w60cov | xLSTM | 52 | **28.2%** | [26%,30%] | ✅reliable+ | 9 | → | 31% (14d) |
| 2 | xLSTM_cov_h64_w60cov | xLSTM | 52 | **28.1%** | [26%,30%] | ✅reliable+ | 10 | → | 29% (14d) |
| 3 | AG_DynamicOptimizedTheta_q0.3 | AG | 52 | **27.9%** | [25%,31%] | ✅reliable+ | 10 | → | 31% (14d) |
| 4 | AG_AutoETS_q0.3 | AG | 52 | **27.9%** | [25%,31%] | ✅reliable+ | 10 | → | 31% (14d) |
| 5 | xLSTM_h64_w5 | xLSTM | 52 | **27.8%** | [26%,30%] | ✅reliable+ | 9 | 📉 | 25% (14d) |
| 6 | xLSTM_h256_w60 | xLSTM | 52 | **27.8%** | [25%,30%] | ✅reliable+ | 10 | → | 29% (14d) |
| 7 | LSTM_h128_w30 | LSTM | 53 | **27.7%** | [25%,30%] | ✅reliable+ | 9 | → | 27% (14d) |
| 8 | xLSTM_h256_w40 | xLSTM | 52 | **27.7%** | [26%,30%] | ✅reliable+ | 10 | → | 28% (14d) |
| 9 | LSTM_h64_w7 | LSTM | 52 | **27.6%** | [25%,30%] | ✅reliable+ | 10 | → | 28% (14d) |
| 10 | LSTM_cov_h192_w60 | LSTM | 52 | **27.6%** | [25%,30%] | ✅reliable+ | 9 | 📈 | 31% (14d) |
| 11 | LSTM_cov_h256_w5 | LSTM | 52 | **27.6%** | [25%,30%] | ✅reliable+ | 10 | → | 28% (14d) |
| 12 | xLSTM_h96_w60 | xLSTM | 52 | **27.5%** | [25%,30%] | ✅reliable+ | 10 | 📈 | 31% (14d) |
| 13 | LSTM_h128_w5 | LSTM | 52 | **27.4%** | [25%,30%] | 🟡tentative+ | 10 | → | 29% (14d) |
| 14 | LSTM_h192_w12 | LSTM | 52 | **27.4%** | [25%,29%] | ✅reliable+ | 8 | → | 28% (14d) |
| 15 | xLSTM_h256_w10 | xLSTM | 52 | **27.4%** | [25%,29%] | ✅reliable+ | 9 | → | 27% (14d) |
| 16 | LSTM_cov_h128_w60 | LSTM | 52 | **27.4%** | [25%,30%] | ✅reliable+ | 9 | → | 29% (14d) |
| 17 | LSTM_cov_h192_w8 | LSTM | 52 | **27.4%** | [25%,30%] | ✅reliable+ | 9 | → | 28% (14d) |
| 18 | LSTM_h192_w3 | LSTM | 52 | **27.3%** | [25%,30%] | 🟡tentative+ | 9 | → | 28% (14d) |
| 19 | xLSTM_h64_w10 | xLSTM | 52 | **27.3%** | [25%,30%] | ✅reliable+ | 9 | → | 29% (14d) |
| 20 | LSTM_cov_h128_w5 | LSTM | 52 | **27.3%** | [25%,30%] | 🟡tentative+ | 11 | → | 28% (14d) |
| 21 | LSTM_cov_h128_w10 | LSTM | 52 | **27.3%** | [25%,30%] | ✅reliable+ | 9 | → | 29% (14d) |
| 22 | LSTM_h128_w7 | LSTM | 52 | **27.2%** | [25%,29%] | 🟡tentative+ | 10 | → | 29% (14d) |
| 23 | LSTM_h256_w5 | LSTM | 52 | **27.2%** | [25%,30%] | 🟡tentative+ | 11 | 📈 | 30% (14d) |
| 24 | xLSTM_h64_w7 | xLSTM | 52 | **27.2%** | [24%,30%] | 🟡tentative+ | 10 | → | 25% (14d) |
| 25 | LSTM_cov_h128_w30 | LSTM | 52 | **27.2%** | [25%,29%] | ✅reliable+ | 9 | → | 29% (14d) |
| 26 | LSTM_h128_w60 | LSTM | 53 | **27.2%** | [25%,29%] | 🟡tentative+ | 10 | → | 27% (14d) |
| 27 | LSTM_h64_w10 | LSTM | 53 | **27.2%** | [25%,29%] | 🟡tentative+ | 10 | → | 29% (14d) |
| 28 | LSTM_h128_w8 | LSTM | 52 | **27.1%** | [25%,30%] | 🟡tentative+ | 10 | → | 28% (14d) |
| 29 | xLSTM_h64_w30 | xLSTM | 52 | **27.1%** | [25%,29%] | ✅reliable+ | 8 | → | 28% (14d) |
| 30 | xLSTM_h96_w15 | xLSTM | 52 | **27.1%** | [25%,29%] | 🟡tentative+ | 9 | → | 24% (14d) |

## 📊 各类别最佳方法

- **AG**: AG_DynamicOptimizedTheta_q0.3 — 27.9% (均5.6/20, max=10, 趋势↑)
- **LSTM**: LSTM_h128_w30 — 27.7% (均5.5/20, max=9, 趋势→)
- **LSTM**: LSTM_h128_w30 — 27.7% (均5.5/20, max=9, 趋势→)
- **xLSTM**: xLSTM_cov_h128_w60cov — 28.2% (均5.6/20, max=9, 趋势↑)
- **NF**: NF_PatchTST_MAE — 23.5% (均4.7/20, max=9, 趋势→)
- **DensityOpt**: DensityOpt_lstm_core17_overdue5_22 — 27.1% (均6.0/22, max=9, 趋势↑)

## 🗑️ 已剔除方法 (35个, 不进入排名/推荐)

| 方法 | 命中率 | 天数 | CI上界 | 剔除原因 |
|------|--------|------|--------|----------|
| E97_ranked_seeds | 0.0% | 52 | 0.0% | mechanism-degenerate |
| AG_SeasonalNaive_q0.1 | 20.9% | 179 | 22.1% | statistically-dead (n=179, CI_hi=0.221<0.25) |
| AG_DirectTabular_q0.9 | 22.0% | 179 | 23.1% | statistically-dead (n=179, CI_hi=0.231<0.25) |
| AG_SeasonalNaive_q0.9 | 22.1% | 179 | 23.4% | statistically-dead (n=179, CI_hi=0.234<0.25) |
| AG_RecursiveTabular_q0.1 | 22.1% | 179 | 23.3% | statistically-dead (n=179, CI_hi=0.233<0.25) |
| AG_DeepAR_q0.9 | 22.5% | 178 | 23.7% | statistically-dead (n=178, CI_hi=0.237<0.25) |
| AG_RecursiveTabular_q0.9 | 22.6% | 179 | 23.8% | statistically-dead (n=179, CI_hi=0.238<0.25) |
| AG_SeasonalNaive_q0.2 | 22.8% | 179 | 24.0% | statistically-dead (n=179, CI_hi=0.240<0.25) |
| AG_RecursiveTabular_q0.2 | 23.0% | 179 | 24.2% | statistically-dead (n=179, CI_hi=0.242<0.25) |
| AG_SeasonalNaive_q0.8 | 23.0% | 179 | 24.2% | statistically-dead (n=179, CI_hi=0.242<0.25) |
| AG_RecursiveTabular_q0.7 | 23.0% | 179 | 24.2% | statistically-dead (n=179, CI_hi=0.242<0.25) |
| Sparse_Theta_s20 | 23.1% | 52 | 25.3% | mechanism-degenerate |
| Sparse_ETS_s20 | 23.1% | 52 | 25.3% | mechanism-degenerate |
| DensityOpt_recency_d095_pure_20 | 23.3% | 52 | 25.3% | mechanism-degenerate |
| AG_WeightedEnsemble_q0.9 | 23.4% | 179 | 24.7% | statistically-dead (n=179, CI_hi=0.247<0.25) |
| AG_SeasonalNaive_q0.7 | 23.4% | 179 | 24.5% | statistically-dead (n=179, CI_hi=0.245<0.25) |
| Sparse_Theta_s40 | 23.4% | 52 | 25.4% | mechanism-degenerate |
| DensityOpt_recency_d080_pure_20 | 23.4% | 52 | 25.5% | mechanism-degenerate |
| Sparse_Theta_s10 | 23.5% | 52 | 25.7% | mechanism-degenerate |
| AG_RecursiveTabular_q0.6 | 23.5% | 179 | 24.7% | statistically-dead (n=179, CI_hi=0.247<0.25) |
| AG_DirectTabular_q0.8 | 23.6% | 179 | 24.9% | statistically-dead (n=179, CI_hi=0.249<0.25) |
| AG_RecursiveTabular_q0.8 | 23.6% | 179 | 24.9% | statistically-dead (n=179, CI_hi=0.249<0.25) |
| AG_SeasonalNaive_q0.6 | 23.6% | 179 | 24.8% | statistically-dead (n=179, CI_hi=0.248<0.25) |
| AG_Chronos2_q0.2 | 23.7% | 179 | 24.9% | statistically-dead (n=179, CI_hi=0.249<0.25) |
| AG_Chronos2_qmean | 23.8% | 179 | 25.0% | statistically-dead (n=179, CI_hi=0.250<0.25) |
| AG_Chronos2_q0.5 | 23.8% | 179 | 25.0% | statistically-dead (n=179, CI_hi=0.250<0.25) |
| AG_TemporalFusionTransformer_q0.7 | 23.9% | 178 | 25.0% | statistically-dead (n=178, CI_hi=0.250<0.25) |
| DensityOpt_sparse_npts_only_25 | 23.9% | 52 | 25.8% | mechanism-degenerate |
| Sparse_NPTS_s20 | 24.0% | 52 | 26.2% | mechanism-degenerate |
| DensityOpt_sparse_npts_only_20 | 24.1% | 52 | 26.2% | mechanism-degenerate |
| Sparse_NPTS_s40 | 24.3% | 52 | 26.5% | mechanism-degenerate |
| DensityOpt_lstm_freq_sel25_a10 | 25.5% | 52 | 27.4% | mechanism-degenerate |
| DensityOpt_lstm_freq_sel25_a05 | 25.5% | 52 | 27.5% | mechanism-degenerate |
| NF_DeepAR_Bernoulli | 25.8% | 52 | 27.5% | mechanism-degenerate |
| DensityOpt_nf_deepar_only_20 | 25.8% | 52 | 27.5% | mechanism-degenerate |

## 🚮 已退役方法 (15个, 流水线已停产 ≥14个产出日)

> 这些方法已不再生成, 历史命中率无法兑现, 已整体移出追踪 (不计入有效方法).

| 方法 | 最后产出日 | 停产产出日数 | 历史天数 |
|------|-----------|------------|---------|
| AG_SeasonalNaive_q0.5 | 2026-04-12 | 52 | 127 |
| AG_SeasonalNaive_qmean | 2026-04-12 | 52 | 127 |
| LSTM_ h1024_w5 | 2026-04-12 | 52 | 1 |
| LSTM_ h128_w5 | 2026-04-12 | 52 | 1 |
| LSTM_ h256_w5 | 2026-04-12 | 52 | 1 |
| LSTM_ h512_w5 | 2026-04-12 | 52 | 1 |
| LSTM_ h64_w5 | 2026-04-12 | 52 | 1 |
| LSTM_h1024_w10 | 2026-04-12 | 52 | 1 |
| LSTM_h1024_w15 | 2026-04-12 | 52 | 1 |
| LSTM_h1024_w30 | 2026-04-12 | 52 | 1 |
| LSTM_h1024_w60 | 2026-04-12 | 52 | 1 |
| LSTM_h512_w10 | 2026-04-12 | 52 | 1 |
| LSTM_h512_w15 | 2026-04-12 | 52 | 1 |
| LSTM_h512_w30 | 2026-04-12 | 52 | 1 |
| LSTM_h512_w60 | 2026-04-12 | 52 | 1 |

## 🔗 组合建议

以下方法命中率高且来自不同类别，适合组合使用:

- **xLSTM_cov_h128_w60cov** (xLSTM) — 28.2%
- **AG_DynamicOptimizedTheta_q0.3** (AG) — 27.9%
- **LSTM_h128_w30** (LSTM) — 27.7%
- **DensityOpt_lstm_core17_overdue5_22** (DensityOpt) — 27.1%

## 📐 Sharpe稳定性 Top-10 (均值高+波动小)

| # | 方法 | Sharpe | 均值 | 标准差 |
|---|------|--------|------|--------|
| 1 | xLSTM_cov_h64_w60cov | 0.2421 | 28.1% | 7.7% |
| 2 | xLSTM_h256_w10 | 0.2406 | 27.4% | 6.7% |
| 3 | xLSTM_cov_h128_w60cov | 0.2401 | 28.2% | 8.3% |
| 4 | xLSTM_h256_w40 | 0.2379 | 27.7% | 7.8% |
| 5 | LSTM_h192_w12 | 0.2369 | 27.4% | 7.4% |
| 6 | xLSTM_h64_w5 | 0.2365 | 27.8% | 8.3% |
| 7 | DensityOpt_lstm_core17_npts5_22 | 0.2345 | 27.1% | 7.3% |
| 8 | LSTM_h64_w7 | 0.2342 | 27.6% | 8.3% |
| 9 | LSTM_cov_h128_w10 | 0.2340 | 27.3% | 7.8% |
| 10 | LSTM_cov_h128_w30 | 0.2340 | 27.2% | 7.6% |

> Sharpe = 均值 - 0.5×标准差. 越高=越稳定可靠.

## 🔄 反转效应 (前一天Top→第二天平均回落20pp)


**今日回避** (昨天≥35%命中, 今天大概率回落):
- ~~AG_WeightedEnsemble_q0.7~~ (昨45%)
- ~~AG_Chronos2_q0.7~~ (昨45%)
- ~~AG_ChronosWithRegressor[bolt_small]_q0.8~~ (昨45%)
- ~~xLSTM_h96_w5~~ (昨45%)
- ~~xLSTM_h128_w40~~ (昨45%)
- ~~xLSTM_cov_h128_w60cov~~ (昨45%)
- ~~DensityOpt_lstm_staple_b3_sel15_overdue5_20~~ (昨45%)
- ~~DensityOpt_lstm_core17_overdue5_22~~ (昨41%)

**今日优先** (昨天低命中但历史强, 反弹信号):
- **xLSTM_h64_w30** (历史27.1%, 昨15%→反弹)
- **xLSTM_h96_w15** (历史27.1%, 昨15%→反弹)