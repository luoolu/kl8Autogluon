# 方法命中率统计 — 2026-06-01

**评估天数**: 139 | **有效方法**: 457 | **已剔除**: 33 | **基线**: 25%

> ⚠️ **可达性说明 (E100, 139天回测)**: KL8 每号≈i.i.d. Bernoulli(0.25), size-20 池期望命中 5.0; 历史最佳方法均值 ~6.5/20 (33%), 单日 max 8-9. **size-20 稳定命中 10-12 不可达** (结构上限). 目标1(大池冲命中数)见下方 size-30/35 共识池 (mean≈7.8/9.1, max 10/12); 目标2(选k中k全中)属彩票级长尾(0/9 回测). 推荐按 bootstrap 95%CI 下界排序, 而非单点命中率.

---


## 🎯 今日推荐 Top-3 (可靠性优先: CI下界 > 基线)

**#1 DensityOpt_lstm_blk10_sel28_overdue7_35**  [✅可靠]
- 命中率=27.4% | 95%CI[25.9%, 28.8%] | t=+2.9 | 历史12天
- 号码(35): `3, 5, 9, 10, 13, 20, 21, 25, 26, 29, 32, 33, 36, 39, 40, 41, 42, 43, 44, 45, 46, 48, 51, 55, 57, 59, 62, 64, 68, 69, 70, 74, 76, 78, 80`

**#2 xLSTM_h256_w10**  [✅可靠]
- 命中率=29.6% | 95%CI[25.4%, 33.8%] | t=+2.1 | 历史12天
- 号码(20): `3, 5, 14, 18, 20, 21, 27, 32, 34, 35, 39, 42, 48, 51, 56, 58, 64, 68, 70, 77`

**#3 DensityOpt_lstm_blk14_sel25_overdue7_32**  [🟡待验]
- 命中率=27.1% | 95%CI[25.0%, 29.2%] | t=+1.9 | 历史12天
- 号码(32): `3, 5, 9, 10, 13, 20, 21, 25, 26, 29, 32, 33, 36, 40, 41, 42, 44, 45, 46, 48, 51, 55, 57, 59, 64, 67, 68, 69, 74, 76, 78, 80`

> 选择逻辑: 先选 bootstrap 95%CI 下界 > 25% 的 reliable+ 方法, 其次 tentative+ (命中率>27%但历史<8天), 剔除 dead 与昨日反转回避. 三注已强制去相关(跨类别+池差异).


## 🎫 多注 max-of-3 (冲命中数最优实战打法)

| 注 | 方法 | 号码(20) |
|---|------|----------|
| P1 | xLSTM_h256_w10 | 3, 5, 14, 18, 20, 21, 27, 32, 34, 35, 39, 42, 48, 51, 56, 58, 64, 68, 70, 77 |
| P2 | DensityOpt_lstm_h256w50_core15_c | 2, 4, 5, 9, 12, 13, 15, 21, 27, 34, 52, 53, 55, 56, 63, 64, 68, 69, 71, 79 |
| P3 | LSTM_cov_h128_w30 | 2, 5, 7, 9, 12, 15, 27, 34, 44, 50, 52, 53, 54, 56, 59, 63, 64, 69, 71, 73 |

**3注并集 (39号)** — 扫雷, 回测均值≈10命中(max 12):
- `2, 3, 4, 5, 7, 9, 12, 13, 14, 15, 18, 20, 21, 27, 32, 34, 35, 39, 42, 44, 48, 50, 51, 52, 53, 54, 55, 56, 58, 59, 63, 64, 68, 69, 70, 71, 73, 77, 79`

> best-of-3≈6.9/20 (P≥8≈22%, max 8); 3注并集~36号≈10命中(max 12). 单池命中率不变(~32%), 但多注取最好的一注/并集能稳定提升**命中数** — 这是 size-20 上限下唯一可行的'更多命中'路径.


## 🎯 目标1 — 大池冲命中数 (共识 top-N)

**size-30** (回测 mean≈7.8, max 10):
- `2, 5, 9, 12, 13, 15, 20, 21, 25, 27, 29, 33, 34, 40, 43, 48, 50, 51, 52, 53, 56, 57, 59, 63, 64, 68, 69, 70, 71, 78`

**size-35** (回测 mean≈9.1, max 12):
- `2, 5, 9, 12, 13, 15, 20, 21, 25, 26, 27, 29, 33, 34, 40, 43, 45, 48, 50, 51, 52, 53, 56, 57, 59, 63, 64, 68, 69, 70, 71, 73, 76, 77, 78`

> ⚠️ 命中 15/30 在 9 天回测里**从未出现** (上限 ~10/30, ~12/35). 大池只提升命中**数**, 不提升命中**率**; 期望 ≈ size×33%.


## 🎰 目标2 — 小池全中 选k中k (高置信核)

| 选k | 共识高置信核 | overdue 备选 |
|---|---|---|
| 选7 | 5, 12, 13, 21, 27, 59, 64 | 5, 25, 43, 46, 55, 68, 78 |
| 选8 | 5, 12, 13, 21, 27, 34, 59, 64 | 5, 25, 43, 46, 55, 58, 68, 78 |
| 选9 | 5, 12, 13, 21, 27, 34, 56, 59, 64 | 5, 25, 43, 46, 55, 58, 68, 78, 80 |
| 选10 | 5, 9, 12, 13, 21, 27, 34, 56, 59, 64 | 5, 25, 32, 43, 46, 55, 58, 68, 78, 80 |

> ⚠️ **全中是彩票级长尾**: 随机 选7中7≈1/41000, 选10中10≈1/8.9M; 9 天回测 0 次全中. 此核为'最可能全中'的押注号, **非可达目标**. 理性当娱乐, 勿加注.


## 🔗 Top组合 (追求更高命中数)

**组合方法**: lstm_blk10_sel28_overdue7_35 + h256_w10

**并集 (43号)** — 命中数最大化:
- `3, 5, 9, 10, 13, 14, 18, 20, 21, 25, 26, 27, 29, 32, 33, 34, 35, 36, 39, 40, 41, 42, 43, 44, 45, 46, 48, 51, 55, 56, 57, 58, 59, 62, 64, 68, 69, 70, 74, 76, 77, 78, 80`

**交集 (12号)** — 密度最高:
- `3, 5, 20, 21, 32, 39, 42, 48, 51, 64, 68, 70`

**三方并集 (44号)**:
- `3, 5, 9, 10, 13, 14, 18, 20, 21, 25, 26, 27, 29, 32, 33, 34, 35, 36, 39, 40, 41, 42, 43, 44, 45, 46, 48, 51, 55, 56, 57, 58, 59, 62, 64, 67, 68, 69, 70, 74, 76, 77, 78, 80`

## ⚡ 今日提醒

- **📈 25个方法近期上升趋势**
  - xLSTM_cov_h128_w5cov, xLSTM_h64_w7, xLSTM_cov_h128_w10cov, xLSTM_cov_h128_w7cov, AG_DeepAR_q0.1
- **📉 47个方法近期下降**
  - DensityOpt_lstm_core17_cold5_22, DensityOpt_lstm_recent10_core17_cold5_22, DensityOpt_lstm_h256w50_core15_cold5, xLSTM_cov_h96_w20cov, DensityOpt_lstm_core15_cold5_vote20
- **⭐ 3个方法≥50%天命中率>35%**
  - DensityOpt_lstm_h256w50_core15_cold5, xLSTM_cov_h96_w20cov, DensityOpt_lstm_core15_cold5_vote20
- **🔄 反转回避: 昨天Top 17个方法(≥35%)今天大概率回落**
  - AG_ChronosWithRegressor[bolt_small]_q0.4, AG_Chronos2_q0.1, xLSTM_h64_w60, AG_WeightedEnsemble_q0.6, AG_DeepAR_q0.6

## 🏆 命中率 Top-30 (已剔除 dead 方法)

| # | 方法 | 类别 | 天数 | 命中率 | 95%CI | 可靠性 | 最高 | 趋势 | 近期 |
|---|------|------|------|--------|-------|------|------|------|------|
| 1 | DensityOpt_lstm_core17_cold5_22 | DensityOpt | 12 | **29.9%** | [24%,36%] | 🟡tentative+ | 10 | 📉 | 3/10/3 |
| 2 | DensityOpt_lstm_recent10_core17_cold5_ | DensityOpt | 12 | **29.9%** | [24%,36%] | 🟡tentative+ | 10 | 📉 | 3/10/3 |
| 3 | xLSTM_h256_w10 | xLSTM | 12 | **29.6%** | [25%,34%] | ✅reliable+ | 9 | → | 5/6/6 |
| 4 | DensityOpt_lstm_h256w50_core15_cold5 | DensityOpt | 12 | **29.6%** | [24%,35%] | 🟡tentative+ | 8 | 📉 | 2/8/3 |
| 5 | xLSTM_cov_h96_w20cov | xLSTM | 12 | **29.2%** | [23%,35%] | 🟡tentative+ | 8 | 📉 | 1/7/4 |
| 6 | DensityOpt_lstm_core15_cold5_vote20 | DensityOpt | 12 | **29.2%** | [24%,34%] | 🟡tentative+ | 8 | 📉 | 2/8/3 |
| 7 | LSTM_cov_h128_w40 | LSTM | 12 | **28.7%** | [23%,35%] | 🟡tentative+ | 10 | → | 4/10/2 |
| 8 | LSTM_cov_h256_w5 | LSTM | 12 | **28.3%** | [22%,35%] | 🟡tentative+ | 10 | → | 4/10/2 |
| 9 | xLSTM_h64_w5 | xLSTM | 12 | **27.9%** | [22%,33%] | 🟡tentative+ | 8 | 📉 | 6/5/2 |
| 10 | LSTM_cov_h128_w5 | LSTM | 12 | **27.9%** | [23%,33%] | 🟡tentative+ | 9 | → | 4/7/4 |
| 11 | xLSTM_cov_h128_w5cov | xLSTM | 12 | **27.9%** | [23%,32%] | 🟡tentative+ | 9 | 📈 | 5/9/6 |
| 12 | DensityOpt_lstm_core17_overdue5_22 | DensityOpt | 12 | **27.7%** | [23%,32%] | 🟡tentative+ | 9 | → | 5/9/3 |
| 13 | DensityOpt_joint_core17_cold5_22 | DensityOpt | 12 | **27.7%** | [22%,33%] | 🟡tentative+ | 9 | 📉 | 2/9/3 |
| 14 | AG_DynamicOptimizedTheta_q0.3 | AG | 12 | **27.5%** | [22%,32%] | 🟡tentative+ | 9 | → | 9/5/4 |
| 15 | AG_AutoETS_q0.3 | AG | 12 | **27.5%** | [22%,32%] | 🟡tentative+ | 9 | → | 9/5/4 |
| 16 | xLSTM_h256_w30 | xLSTM | 12 | **27.5%** | [22%,32%] | 🟡tentative+ | 8 | → | 5/8/5 |
| 17 | LSTM_cov_h128_w30 | LSTM | 12 | **27.5%** | [24%,31%] | 🟡tentative+ | 7 | → | 6/7/4 |
| 18 | xLSTM_cov_h64_w60cov | xLSTM | 12 | **27.5%** | [22%,32%] | 🟡tentative+ | 7 | 📉 | 3/7/4 |
| 19 | DensityOpt_lstm_staple_b15_sel16_overd | DensityOpt | 12 | **27.5%** | [22%,33%] | 🟡tentative+ | 9 | → | 5/8/3 |
| 20 | DensityOpt_lstm_blk10_sel28_overdue7_3 | DensityOpt | 12 | **27.4%** | [26%,29%] | ✅reliable+ | 11 | → | 11/10/8 |
| 21 | DensityOpt_lstm_core20_cold5_25 | DensityOpt | 12 | **27.3%** | [22%,33%] | 🟡tentative+ | 10 | 📉 | 3/10/3 |
| 22 | DensityOpt_lstm_recent10_core20_cold5_ | DensityOpt | 12 | **27.3%** | [22%,33%] | 🟡tentative+ | 10 | 📉 | 3/10/3 |
| 23 | DensityOpt_lstm_vote25_replace5_cold | DensityOpt | 12 | **27.3%** | [22%,33%] | 🟡tentative+ | 10 | 📉 | 3/10/3 |
| 24 | LSTM_h256_w30 | LSTM | 13 | **27.3%** | [23%,32%] | 🟡tentative+ | 8 | 📉 | 3/8/3 |
| 25 | LSTM_h128_w15 | LSTM | 13 | **27.3%** | [23%,32%] | 🟡tentative+ | 8 | → | 5/6/4 |
| 26 | AG_DynamicOptimizedTheta_q0.2 | AG | 12 | **27.1%** | [23%,31%] | 🟡tentative+ | 8 | 📉 | 6/6/2 |
| 27 | AG_AutoETS_q0.2 | AG | 12 | **27.1%** | [23%,31%] | 🟡tentative+ | 8 | 📉 | 6/6/2 |
| 28 | LSTM_h64_w7 | LSTM | 12 | **27.1%** | [23%,31%] | 🟡tentative+ | 7 | → | 5/7/3 |
| 29 | LSTM_h128_w5 | LSTM | 12 | **27.1%** | [22%,32%] | 🟡tentative+ | 8 | → | 6/8/3 |
| 30 | LSTM_h256_w8 | LSTM | 12 | **27.1%** | [22%,33%] | 🟡tentative+ | 9 | → | 4/9/2 |

## 📊 各类别最佳方法

- **AG**: AG_DynamicOptimizedTheta_q0.3 — 27.5% (均5.5/20, max=9, 趋势↑)
- **LSTM**: LSTM_cov_h128_w40 — 28.7% (均5.8/20, max=10, 趋势↓)
- **LSTM**: LSTM_cov_h128_w40 — 28.7% (均5.8/20, max=10, 趋势↓)
- **xLSTM**: xLSTM_h256_w10 — 29.6% (均5.9/20, max=9, 趋势→)
- **NF**: NF_PatchTST_MAE — 22.9% (均4.6/20, max=9, 趋势↑)
- **DensityOpt**: DensityOpt_lstm_core17_cold5_22 — 29.9% (均6.6/22, max=10, 趋势↓)

## 🗑️ 已剔除方法 (33个, 不进入排名/推荐)

| 方法 | 命中率 | 天数 | CI上界 | 剔除原因 |
|------|--------|------|--------|----------|
| E97_ranked_seeds | 0.0% | 12 | 0.0% | mechanism-degenerate |
| AG_SeasonalNaive_q0.1 | 20.4% | 139 | 21.8% | statistically-dead (n=139, CI_hi=0.218<0.25) |
| Sparse_NPTS_s40 | 20.4% | 12 | 24.6% | mechanism-degenerate |
| DensityOpt_sparse_npts_only_25 | 20.7% | 12 | 24.4% | mechanism-degenerate |
| Sparse_NPTS_s20 | 20.8% | 12 | 25.0% | mechanism-degenerate |
| AG_SeasonalNaive_q0.9 | 21.1% | 139 | 22.5% | statistically-dead (n=139, CI_hi=0.225<0.25) |
| NF_DeepAR_Bernoulli | 21.2% | 12 | 24.2% | mechanism-degenerate |
| DensityOpt_sparse_npts_only_20 | 21.2% | 12 | 25.4% | mechanism-degenerate |
| DensityOpt_nf_deepar_only_20 | 21.2% | 12 | 24.2% | mechanism-degenerate |
| AG_DirectTabular_q0.9 | 21.4% | 139 | 22.8% | statistically-dead (n=139, CI_hi=0.228<0.25) |
| Sparse_Theta_s10 | 21.7% | 12 | 27.5% | mechanism-degenerate |
| DensityOpt_recency_d095_pure_20 | 21.7% | 12 | 27.1% | mechanism-degenerate |
| AG_RecursiveTabular_q0.1 | 21.7% | 139 | 22.9% | statistically-dead (n=139, CI_hi=0.229<0.25) |
| AG_SeasonalNaive_q0.2 | 22.0% | 139 | 23.4% | statistically-dead (n=139, CI_hi=0.234<0.25) |
| Sparse_Theta_s20 | 22.1% | 12 | 28.8% | mechanism-degenerate |
| Sparse_Theta_s40 | 22.1% | 12 | 27.5% | mechanism-degenerate |
| Sparse_ETS_s20 | 22.1% | 12 | 28.8% | mechanism-degenerate |
| DensityOpt_recency_d080_pure_20 | 22.1% | 12 | 27.9% | mechanism-degenerate |
| AG_RecursiveTabular_q0.9 | 22.1% | 139 | 23.5% | statistically-dead (n=139, CI_hi=0.235<0.25) |
| AG_DeepAR_q0.9 | 22.3% | 138 | 23.6% | statistically-dead (n=138, CI_hi=0.236<0.25) |
| DensityOpt_lstm_freq_sel25_a05 | 22.3% | 12 | 26.7% | mechanism-degenerate |
| DensityOpt_lstm_freq_sel25_a10 | 22.3% | 12 | 26.7% | mechanism-degenerate |
| AG_RecursiveTabular_q0.2 | 22.6% | 139 | 23.9% | statistically-dead (n=139, CI_hi=0.239<0.25) |
| AG_SeasonalNaive_q0.8 | 22.6% | 139 | 24.0% | statistically-dead (n=139, CI_hi=0.240<0.25) |
| AG_SeasonalNaive_q0.7 | 22.9% | 139 | 24.2% | statistically-dead (n=139, CI_hi=0.242<0.25) |
| AG_DirectTabular_q0.8 | 23.0% | 139 | 24.3% | statistically-dead (n=139, CI_hi=0.243<0.25) |
| AG_RecursiveTabular_q0.7 | 23.2% | 139 | 24.6% | statistically-dead (n=139, CI_hi=0.246<0.25) |
| AG_RecursiveTabular_q0.8 | 23.2% | 139 | 24.6% | statistically-dead (n=139, CI_hi=0.246<0.25) |
| AG_WeightedEnsemble_q0.9 | 23.3% | 139 | 24.8% | statistically-dead (n=139, CI_hi=0.248<0.25) |
| AG_Chronos2_qmean | 23.4% | 139 | 24.7% | statistically-dead (n=139, CI_hi=0.247<0.25) |
| AG_Chronos2_q0.5 | 23.4% | 139 | 24.7% | statistically-dead (n=139, CI_hi=0.247<0.25) |
| AG_RecursiveTabular_q0.6 | 23.4% | 139 | 24.5% | statistically-dead (n=139, CI_hi=0.245<0.25) |
| AG_RecursiveTabular_q0.3 | 23.5% | 139 | 24.9% | statistically-dead (n=139, CI_hi=0.249<0.25) |

## 🔗 组合建议

以下方法命中率高且来自不同类别，适合组合使用:

- **DensityOpt_lstm_core17_cold5_22** (DensityOpt) — 29.9%
- **xLSTM_h256_w10** (xLSTM) — 29.6%
- **LSTM_cov_h128_w40** (LSTM) — 28.7%
- **AG_DynamicOptimizedTheta_q0.3** (AG) — 27.5%

## 📐 Sharpe稳定性 Top-10 (均值高+波动小)

| # | 方法 | Sharpe | 均值 | 标准差 |
|---|------|--------|------|--------|
| 1 | DensityOpt_lstm_blk10_sel28_overdue7_35 | 0.2602 | 27.4% | 2.7% |
| 2 | xLSTM_h256_w10 | 0.2598 | 29.6% | 7.2% |
| 3 | DensityOpt_lstm_blk14_sel25_overdue7_32 | 0.2524 | 27.1% | 3.7% |
| 4 | xLSTM_cov_h256_w12cov | 0.2493 | 27.1% | 4.3% |
| 5 | DensityOpt_lstm_core17_cold5_22 | 0.2489 | 29.9% | 10.1% |
| 6 | DensityOpt_lstm_recent10_core17_cold5_22 | 0.2489 | 29.9% | 10.1% |
| 7 | DensityOpt_lstm_blk14_sel28_overdue7_35 | 0.2488 | 26.7% | 3.6% |
| 8 | DensityOpt_lstm_h256w50_core15_cold5 | 0.2486 | 29.6% | 9.5% |
| 9 | DensityOpt_lstm_blk10_sel25_overdue7_32 | 0.2482 | 26.6% | 3.5% |
| 10 | DensityOpt_lstm_core15_cold5_vote20 | 0.2462 | 29.2% | 9.1% |

> Sharpe = 均值 - 0.5×标准差. 越高=越稳定可靠.

## 🔄 反转效应 (前一天Top→第二天平均回落20pp)


**今日回避** (昨天≥35%命中, 今天大概率回落):
- ~~AG_ChronosWithRegressor[bolt_small]_q0.4~~ (昨40%)
- ~~AG_Chronos2_q0.1~~ (昨40%)
- ~~xLSTM_h64_w60~~ (昨40%)
- ~~AG_WeightedEnsemble_q0.6~~ (昨35%)
- ~~AG_DeepAR_q0.6~~ (昨35%)
- ~~AG_DirectTabular_q0.9~~ (昨35%)
- ~~AG_TemporalFusionTransformer_q0.4~~ (昨35%)
- ~~AG_ChronosWithRegressor[bolt_small]_qmean~~ (昨35%)