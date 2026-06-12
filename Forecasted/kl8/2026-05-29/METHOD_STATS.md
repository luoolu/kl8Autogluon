# 方法命中率统计 — 2026-05-29

**评估天数**: 136 | **有效方法**: 456 | **已剔除**: 34 | **基线**: 25%

> ⚠️ **可达性说明 (E100, 136天回测)**: KL8 每号≈i.i.d. Bernoulli(0.25), size-20 池期望命中 5.0; 历史最佳方法均值 ~6.5/20 (33%), 单日 max 8-9. **size-20 稳定命中 10-12 不可达** (结构上限). 目标1(大池冲命中数)见下方 size-30/35 共识池 (mean≈7.8/9.1, max 10/12); 目标2(选k中k全中)属彩票级长尾(0/9 回测). 推荐按 bootstrap 95%CI 下界排序, 而非单点命中率.

---


## 🎯 今日推荐 Top-3 (可靠性优先: CI下界 > 基线)

**#1 DensityOpt_lstm_h256w50_core15_cold5**  [✅可靠]
- 命中率=32.2% | 95%CI[28.3%, 36.1%] | t=+3.5 | 历史9天
- 号码(20): `3, 4, 15, 19, 23, 27, 31, 34, 35, 39, 50, 54, 55, 58, 62, 69, 73, 74, 77, 79`

**#2 xLSTM_cov_h96_w20cov**  [✅可靠]
- 命中率=32.2% | 95%CI[27.2%, 36.7%] | t=+2.7 | 历史9天
- 号码(20): `4, 8, 12, 15, 20, 24, 27, 31, 35, 40, 43, 45, 49, 54, 58, 62, 65, 70, 73, 77`

**#3 DensityOpt_lstm_blk10_sel28_overdue7_35**  [✅可靠]
- 命中率=27.3% | 95%CI[25.7%, 28.9%] | t=+2.7 | 历史9天
- 号码(35): `1, 2, 3, 5, 6, 8, 9, 10, 11, 12, 13, 14, 16, 17, 23, 25, 30, 31, 34, 36, 38, 39, 41, 42, 43, 44, 46, 50, 55, 61, 62, 66, 68, 69, 78`

> 选择逻辑: 先选 bootstrap 95%CI 下界 > 25% 的 reliable+ 方法, 其次 tentative+ (命中率>27%但历史<8天), 剔除 dead 与昨日反转回避. 三注已强制去相关(跨类别+池差异).


## 🎫 多注 max-of-3 (冲命中数最优实战打法)

| 注 | 方法 | 号码(20) |
|---|------|----------|
| P1 | DensityOpt_lstm_h256w50_core15_c | 3, 4, 15, 19, 23, 27, 31, 34, 35, 39, 50, 54, 55, 58, 62, 69, 73, 74, 77, 79 |
| P2 | xLSTM_cov_h96_w20cov | 4, 8, 12, 15, 20, 24, 27, 31, 35, 40, 43, 45, 49, 54, 58, 62, 65, 70, 73, 77 |
| P3 | xLSTM_h128_w20 | 4, 8, 12, 16, 19, 23, 28, 31, 35, 39, 42, 46, 50, 54, 58, 62, 66, 69, 73, 77 |

**3注并集 (35号)** — 扫雷, 回测均值≈10命中(max 12):
- `3, 4, 8, 12, 15, 16, 19, 20, 23, 24, 27, 28, 31, 34, 35, 39, 40, 42, 43, 45, 46, 49, 50, 54, 55, 58, 62, 65, 66, 69, 70, 73, 74, 77, 79`

> best-of-3≈6.9/20 (P≥8≈22%, max 8); 3注并集~36号≈10命中(max 12). 单池命中率不变(~32%), 但多注取最好的一注/并集能稳定提升**命中数** — 这是 size-20 上限下唯一可行的'更多命中'路径.


## 🎯 目标1 — 大池冲命中数 (共识 top-N)

**size-30** (回测 mean≈7.8, max 10):
- `3, 4, 7, 8, 11, 12, 15, 19, 23, 27, 30, 31, 34, 35, 38, 39, 42, 43, 46, 47, 50, 54, 58, 61, 62, 65, 66, 69, 73, 77`

**size-35** (回测 mean≈9.1, max 12):
- `3, 4, 5, 7, 8, 11, 12, 15, 19, 23, 27, 30, 31, 34, 35, 38, 39, 41, 42, 43, 46, 47, 50, 54, 55, 58, 61, 62, 65, 66, 69, 70, 73, 77, 79`

> ⚠️ 命中 15/30 在 9 天回测里**从未出现** (上限 ~10/30, ~12/35). 大池只提升命中**数**, 不提升命中**率**; 期望 ≈ size×33%.


## 🎰 目标2 — 小池全中 选k中k (高置信核)

| 选k | 共识高置信核 | overdue 备选 |
|---|---|---|
| 选7 | 8, 11, 31, 39, 43, 46, 69 | 3, 5, 7, 25, 36, 41, 69 |
| 选8 | 4, 8, 11, 31, 39, 43, 46, 69 | 3, 5, 7, 25, 36, 41, 43, 69 |
| 选9 | 4, 8, 11, 31, 39, 43, 46, 50, 69 | 3, 5, 7, 25, 36, 41, 43, 44, 69 |
| 选10 | 4, 8, 11, 31, 39, 43, 46, 50, 69, 73 | 3, 5, 7, 25, 36, 41, 43, 44, 46, 69 |

> ⚠️ **全中是彩票级长尾**: 随机 选7中7≈1/41000, 选10中10≈1/8.9M; 9 天回测 0 次全中. 此核为'最可能全中'的押注号, **非可达目标**. 理性当娱乐, 勿加注.


## 🔗 Top组合 (追求更高命中数)

**组合方法**: lstm_h256w50_core15_cold5 + cov_h96_w20cov

**并集 (30号)** — 命中数最大化:
- `3, 4, 8, 12, 15, 19, 20, 23, 24, 27, 31, 34, 35, 39, 40, 43, 45, 49, 50, 54, 55, 58, 62, 65, 69, 70, 73, 74, 77, 79`

**交集 (10号)** — 密度最高:
- `4, 15, 27, 31, 35, 54, 58, 62, 73, 77`

**三方并集 (53号)**:
- `1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 19, 20, 23, 24, 25, 27, 30, 31, 34, 35, 36, 38, 39, 40, 41, 42, 43, 44, 45, 46, 49, 50, 54, 55, 58, 61, 62, 65, 66, 68, 69, 70, 73, 74, 77, 78, 79`

## ⚡ 今日提醒

- **🏆 6个方法命中率>30%**
  - xLSTM_cov_h96_w20cov, DensityOpt_lstm_h256w50_core15_cold5, DensityOpt_lstm_core17_cold5_22, DensityOpt_lstm_recent10_core17_cold5_22, DensityOpt_lstm_core15_cold5_vote20
- **📈 17个方法近期上升趋势**
  - AG_Chronos2_q0.8, AG_TemporalFusionTransformer_q0.6, AG_ChronosWithRegressor[bolt_small]_q0.3, AG_DeepAR_qmean, LSTM_h64_w10
- **📉 12个方法近期下降**
  - xLSTM_cov_h96_w20cov, xLSTM_h128_w5, xLSTM_h64_w15, xLSTM_h64_w60, xLSTM_h256_w30
- **⭐ 4个方法≥50%天命中率>35%**
  - xLSTM_cov_h96_w20cov, DensityOpt_lstm_h256w50_core15_cold5, DensityOpt_lstm_core15_cold5_vote20, xLSTM_h64_w5
- **🔄 反转回避: 昨天Top 20个方法(≥35%)今天大概率回落**
  - AG_WeightedEnsemble_q0.8, AG_DeepAR_qmean, AG_DeepAR_q0.3, xLSTM_h128_w60, xLSTM_cov_h64_w7cov

## 🏆 命中率 Top-30 (已剔除 dead 方法)

| # | 方法 | 类别 | 天数 | 命中率 | 95%CI | 可靠性 | 最高 | 趋势 | 近期 |
|---|------|------|------|--------|-------|------|------|------|------|
| 1 | xLSTM_cov_h96_w20cov | xLSTM | 9 | **32.2%** | [27%,37%] | ✅reliable+ | 8 | 📉 | 3/5/8 |
| 2 | DensityOpt_lstm_h256w50_core15_cold5 | DensityOpt | 9 | **32.2%** | [28%,36%] | ✅reliable+ | 8 | → | 6/7/7 |
| 3 | DensityOpt_lstm_core17_cold5_22 | DensityOpt | 9 | **31.8%** | [27%,36%] | ✅reliable+ | 9 | → | 6/9/7 |
| 4 | DensityOpt_lstm_recent10_core17_cold5_ | DensityOpt | 9 | **31.8%** | [27%,36%] | ✅reliable+ | 9 | → | 6/9/7 |
| 5 | DensityOpt_lstm_core15_cold5_vote20 | DensityOpt | 9 | **31.7%** | [28%,35%] | ✅reliable+ | 8 | → | 6/7/7 |
| 6 | xLSTM_h128_w20 | xLSTM | 9 | **30.6%** | [25%,36%] | 🟡tentative+ | 9 | → | 4/8/7 |
| 7 | xLSTM_h64_w5 | xLSTM | 9 | **30.0%** | [24%,36%] | 🟡tentative+ | 8 | → | 4/8/6 |
| 8 | xLSTM_h256_w10 | xLSTM | 9 | **30.0%** | [25%,36%] | 🟡tentative+ | 9 | 📈 | 4/9/7 |
| 9 | DensityOpt_joint_core17_cold5_22 | DensityOpt | 9 | **29.8%** | [26%,34%] | ✅reliable+ | 9 | → | 6/8/7 |
| 10 | LSTM_cov_h128_w40 | LSTM | 9 | **29.4%** | [24%,33%] | 🟡tentative+ | 7 | → | 4/7/7 |
| 11 | DensityOpt_lstm_core20_cold5_25 | DensityOpt | 9 | **29.3%** | [24%,34%] | 🟡tentative+ | 10 | → | 6/10/8 |
| 12 | DensityOpt_lstm_recent10_core20_cold5_ | DensityOpt | 9 | **29.3%** | [24%,34%] | 🟡tentative+ | 10 | → | 6/10/8 |
| 13 | DensityOpt_joint_core20_cold5_25 | DensityOpt | 9 | **29.3%** | [25%,33%] | ✅reliable+ | 9 | → | 6/9/8 |
| 14 | DensityOpt_lstm_vote25_replace5_cold | DensityOpt | 9 | **29.3%** | [24%,34%] | 🟡tentative+ | 10 | → | 6/10/8 |
| 15 | xLSTM_h128_w5 | xLSTM | 9 | **28.9%** | [23%,33%] | 🟡tentative+ | 7 | 📉 | 2/5/7 |
| 16 | LSTM_cov_h64_w5 | LSTM | 9 | **28.9%** | [25%,32%] | 🟡tentative+ | 7 | → | 4/7/7 |
| 17 | LSTM_cov_h128_w5 | LSTM | 9 | **28.9%** | [24%,34%] | 🟡tentative+ | 9 | → | 4/6/7 |
| 18 | LSTM_cov_h256_w5 | LSTM | 9 | **28.9%** | [23%,33%] | 🟡tentative+ | 7 | → | 3/6/7 |
| 19 | xLSTM_cov_h64_w60cov | xLSTM | 9 | **28.9%** | [24%,33%] | 🟡tentative+ | 7 | → | 4/7/7 |
| 20 | LSTM_h256_w30 | LSTM | 10 | **28.5%** | [24%,32%] | 🟡tentative+ | 8 | 📈 | 4/7/8 |
| 21 | AG_DynamicOptimizedTheta_q0.2 | AG | 9 | **28.3%** | [26%,32%] | ✅reliable+ | 8 | 📈 | 8/6/5 |
| 22 | AG_DynamicOptimizedTheta_q0.7 | AG | 9 | **28.3%** | [24%,33%] | 🟡tentative+ | 8 | → | 5/7/6 |
| 23 | AG_AutoETS_q0.2 | AG | 9 | **28.3%** | [26%,32%] | ✅reliable+ | 8 | 📈 | 8/6/5 |
| 24 | AG_AutoETS_q0.7 | AG | 9 | **28.3%** | [24%,33%] | 🟡tentative+ | 8 | → | 5/7/6 |
| 25 | LSTM_h64_w12 | LSTM | 9 | **28.3%** | [24%,33%] | 🟡tentative+ | 8 | 📈 | 4/7/8 |
| 26 | LSTM_h128_w8 | LSTM | 9 | **28.3%** | [22%,33%] | 🟡tentative+ | 8 | 📉 | 2/7/6 |
| 27 | xLSTM_h64_w15 | xLSTM | 9 | **28.3%** | [23%,34%] | 🟡tentative+ | 9 | 📉 | 3/4/6 |
| 28 | DensityOpt_lstm_core17_overdue5_22 | DensityOpt | 9 | **28.3%** | [24%,32%] | 🟡tentative+ | 8 | → | 6/7/7 |
| 29 | LSTM_h128_w15 | LSTM | 10 | **28.0%** | [22%,33%] | 🟡tentative+ | 8 | → | 2/8/8 |
| 30 | LSTM_h128_w60 | LSTM | 10 | **28.0%** | [23%,32%] | 🟡tentative+ | 8 | → | 3/7/8 |

## 📊 各类别最佳方法

- **AG**: AG_DynamicOptimizedTheta_q0.2 — 28.3% (均5.7/20, max=8, 趋势↑)
- **LSTM**: LSTM_cov_h128_w40 — 29.4% (均5.9/20, max=7, 趋势→)
- **LSTM**: LSTM_cov_h128_w40 — 29.4% (均5.9/20, max=7, 趋势→)
- **xLSTM**: xLSTM_cov_h96_w20cov — 32.2% (均6.4/20, max=8, 趋势↓)
- **NF**: NF_PatchTST_MAE — 21.7% (均4.3/20, max=8, 趋势↑)
- **DensityOpt**: DensityOpt_lstm_h256w50_core15_cold5 — 32.2% (均6.4/20, max=8, 趋势→)

## 🗑️ 已剔除方法 (34个, 不进入排名/推荐)

| 方法 | 命中率 | 天数 | CI上界 | 剔除原因 |
|------|--------|------|--------|----------|
| E97_ranked_seeds | 0.0% | 9 | 0.0% | mechanism-degenerate |
| Sparse_Theta_s20 | 20.0% | 9 | 24.4% | mechanism-degenerate |
| Sparse_ETS_s20 | 20.0% | 9 | 24.4% | mechanism-degenerate |
| Sparse_NPTS_s20 | 20.0% | 9 | 23.4% | mechanism-degenerate |
| AG_SeasonalNaive_q0.1 | 20.2% | 136 | 21.6% | statistically-dead (n=136, CI_hi=0.216<0.25) |
| DensityOpt_sparse_npts_only_25 | 20.5% | 9 | 24.0% | mechanism-degenerate |
| Sparse_Theta_s10 | 20.6% | 9 | 23.9% | mechanism-degenerate |
| Sparse_NPTS_s40 | 20.6% | 9 | 25.0% | mechanism-degenerate |
| NF_DeepAR_Bernoulli | 20.6% | 9 | 23.9% | mechanism-degenerate |
| DensityOpt_recency_d095_pure_20 | 20.6% | 9 | 25.6% | mechanism-degenerate |
| DensityOpt_sparse_npts_only_20 | 20.6% | 9 | 23.9% | mechanism-degenerate |
| DensityOpt_nf_deepar_only_20 | 20.6% | 9 | 23.9% | mechanism-degenerate |
| AG_SeasonalNaive_q0.9 | 21.0% | 136 | 22.3% | statistically-dead (n=136, CI_hi=0.223<0.25) |
| Sparse_Theta_s40 | 21.1% | 9 | 26.1% | mechanism-degenerate |
| DensityOpt_recency_d080_pure_20 | 21.1% | 9 | 24.4% | mechanism-degenerate |
| AG_DirectTabular_q0.9 | 21.4% | 136 | 22.8% | statistically-dead (n=136, CI_hi=0.228<0.25) |
| AG_RecursiveTabular_q0.1 | 21.6% | 136 | 23.0% | statistically-dead (n=136, CI_hi=0.230<0.25) |
| DensityOpt_lstm_freq_sel25_a05 | 21.8% | 9 | 24.9% | mechanism-degenerate |
| DensityOpt_lstm_freq_sel25_a10 | 21.8% | 9 | 24.9% | mechanism-degenerate |
| AG_SeasonalNaive_q0.2 | 22.0% | 136 | 23.4% | statistically-dead (n=136, CI_hi=0.234<0.25) |
| AG_RecursiveTabular_q0.9 | 22.2% | 136 | 23.6% | statistically-dead (n=136, CI_hi=0.236<0.25) |
| AG_DeepAR_q0.9 | 22.3% | 135 | 23.8% | statistically-dead (n=135, CI_hi=0.238<0.25) |
| AG_SeasonalNaive_q0.8 | 22.4% | 136 | 23.6% | statistically-dead (n=136, CI_hi=0.236<0.25) |
| AG_RecursiveTabular_q0.2 | 22.7% | 136 | 24.0% | statistically-dead (n=136, CI_hi=0.240<0.25) |
| AG_SeasonalNaive_q0.7 | 23.0% | 136 | 24.4% | statistically-dead (n=136, CI_hi=0.244<0.25) |
| AG_DirectTabular_q0.8 | 23.1% | 136 | 24.5% | statistically-dead (n=136, CI_hi=0.245<0.25) |
| AG_WeightedEnsemble_q0.9 | 23.3% | 136 | 24.9% | statistically-dead (n=136, CI_hi=0.249<0.25) |
| AG_Chronos2_qmean | 23.3% | 136 | 24.6% | statistically-dead (n=136, CI_hi=0.246<0.25) |
| AG_Chronos2_q0.5 | 23.3% | 136 | 24.6% | statistically-dead (n=136, CI_hi=0.246<0.25) |
| AG_RecursiveTabular_q0.7 | 23.3% | 136 | 24.7% | statistically-dead (n=136, CI_hi=0.247<0.25) |
| AG_RecursiveTabular_q0.8 | 23.4% | 136 | 24.9% | statistically-dead (n=136, CI_hi=0.249<0.25) |
| AG_Chronos2_q0.1 | 23.5% | 136 | 24.8% | statistically-dead (n=136, CI_hi=0.248<0.25) |
| AG_RecursiveTabular_q0.6 | 23.5% | 136 | 24.7% | statistically-dead (n=136, CI_hi=0.247<0.25) |
| AG_RecursiveTabular_q0.3 | 23.6% | 136 | 25.0% | statistically-dead (n=136, CI_hi=0.250<0.25) |

## 🔗 组合建议

以下方法命中率高且来自不同类别，适合组合使用:

- **xLSTM_cov_h96_w20cov** (xLSTM) — 32.2%
- **DensityOpt_lstm_h256w50_core15_cold5** (DensityOpt) — 32.2%
- **LSTM_cov_h128_w40** (LSTM) — 29.4%
- **AG_DynamicOptimizedTheta_q0.2** (AG) — 28.3%

## 📐 Sharpe稳定性 Top-10 (均值高+波动小)

| # | 方法 | Sharpe | 均值 | 标准差 |
|---|------|--------|------|--------|
| 1 | DensityOpt_lstm_h256w50_core15_cold5 | 0.2931 | 32.2% | 5.8% |
| 2 | DensityOpt_lstm_core15_cold5_vote20 | 0.2903 | 31.7% | 5.3% |
| 3 | xLSTM_cov_h96_w20cov | 0.2847 | 32.2% | 7.5% |
| 4 | DensityOpt_lstm_core17_cold5_22 | 0.2843 | 31.8% | 6.8% |
| 5 | DensityOpt_lstm_recent10_core17_cold5_22 | 0.2843 | 31.8% | 6.8% |
| 6 | DensityOpt_joint_core17_cold5_22 | 0.2675 | 29.8% | 6.1% |
| 7 | xLSTM_h128_w20 | 0.2640 | 30.6% | 8.3% |
| 8 | DensityOpt_joint_core20_cold5_25 | 0.2635 | 29.3% | 6.0% |
| 9 | DensityOpt_lstm_blk10_sel28_overdue7_35 | 0.2611 | 27.3% | 2.4% |
| 10 | LSTM_cov_h64_w5 | 0.2606 | 28.9% | 5.7% |

> Sharpe = 均值 - 0.5×标准差. 越高=越稳定可靠.

## 🔄 反转效应 (前一天Top→第二天平均回落20pp)


**今日回避** (昨天≥35%命中, 今天大概率回落):
- ~~AG_WeightedEnsemble_q0.8~~ (昨50%)
- ~~AG_DeepAR_qmean~~ (昨50%)
- ~~AG_DeepAR_q0.3~~ (昨45%)
- ~~xLSTM_h128_w60~~ (昨45%)
- ~~xLSTM_cov_h64_w7cov~~ (昨45%)
- ~~xLSTM_cov_h64_w40cov~~ (昨45%)
- ~~xLSTM_cov_h128_w40cov~~ (昨45%)
- ~~xLSTM_cov_h256_w10cov~~ (昨45%)