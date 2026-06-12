# 方法命中率统计 — 2026-05-31

**评估天数**: 138 | **有效方法**: 456 | **已剔除**: 34 | **基线**: 25%

> ⚠️ **可达性说明 (E100, 138天回测)**: KL8 每号≈i.i.d. Bernoulli(0.25), size-20 池期望命中 5.0; 历史最佳方法均值 ~6.5/20 (33%), 单日 max 8-9. **size-20 稳定命中 10-12 不可达** (结构上限). 目标1(大池冲命中数)见下方 size-30/35 共识池 (mean≈7.8/9.1, max 10/12); 目标2(选k中k全中)属彩票级长尾(0/9 回测). 推荐按 bootstrap 95%CI 下界排序, 而非单点命中率.

---


## 🎯 今日推荐 Top-3 (可靠性优先: CI下界 > 基线)

**#1 DensityOpt_lstm_blk10_sel28_overdue7_35**  [✅可靠]
- 命中率=27.8% | 95%CI[26.5%, 29.1%] | t=+3.6 | 历史11天
- 号码(35): `1, 2, 3, 5, 6, 8, 9, 10, 11, 12, 13, 14, 16, 21, 23, 25, 30, 31, 34, 38, 39, 42, 43, 46, 55, 57, 61, 62, 65, 66, 68, 69, 74, 78, 80`

**#2 AG_DynamicOptimizedTheta_q0.2**  [✅可靠]
- 命中率=28.6% | 95%CI[26.4%, 31.4%] | t=+2.7 | 历史11天
- 号码(19): `1, 7, 8, 12, 13, 18, 19, 26, 30, 32, 34, 35, 49, 56, 60, 61, 65, 68, 77`

**#3 DensityOpt_lstm_h256w50_core15_cold5**  [✅可靠]
- 命中率=30.9% | 95%CI[25.9%, 35.9%] | t=+2.1 | 历史11天
- 号码(20): `4, 8, 15, 19, 23, 27, 31, 34, 35, 39, 50, 54, 55, 58, 68, 69, 73, 74, 77, 79`

> 选择逻辑: 先选 bootstrap 95%CI 下界 > 25% 的 reliable+ 方法, 其次 tentative+ (命中率>27%但历史<8天), 剔除 dead 与昨日反转回避. 三注已强制去相关(跨类别+池差异).


## 🎫 多注 max-of-3 (冲命中数最优实战打法)

| 注 | 方法 | 号码(20) |
|---|------|----------|
| P1 | DensityOpt_lstm_h256w50_core15_c | 4, 8, 15, 19, 23, 27, 31, 34, 35, 39, 50, 54, 55, 58, 68, 69, 73, 74, 77, 79 |
| P2 | xLSTM_h256_w10 | 4, 8, 11, 15, 19, 22, 27, 30, 36, 38, 43, 47, 49, 54, 58, 61, 66, 69, 72, 77 |
| P3 | xLSTM_h64_w5 | 4, 8, 11, 16, 19, 23, 26, 30, 35, 39, 42, 47, 51, 53, 58, 62, 65, 70, 73, 77 |

**3注并集 (39号)** — 扫雷, 回测均值≈10命中(max 12):
- `4, 8, 11, 15, 16, 19, 22, 23, 26, 27, 30, 31, 34, 35, 36, 38, 39, 42, 43, 47, 49, 50, 51, 53, 54, 55, 58, 61, 62, 65, 66, 68, 69, 70, 72, 73, 74, 77, 79`

> best-of-3≈6.9/20 (P≥8≈22%, max 8); 3注并集~36号≈10命中(max 12). 单池命中率不变(~32%), 但多注取最好的一注/并集能稳定提升**命中数** — 这是 size-20 上限下唯一可行的'更多命中'路径.


## 🎯 目标1 — 大池冲命中数 (共识 top-N)

**size-30** (回测 mean≈7.8, max 10):
- `4, 5, 7, 8, 11, 15, 19, 23, 27, 30, 31, 34, 35, 38, 39, 42, 43, 46, 47, 50, 54, 57, 58, 61, 65, 66, 68, 69, 73, 77`

**size-35** (回测 mean≈9.1, max 12):
- `4, 5, 7, 8, 11, 12, 15, 19, 23, 25, 27, 30, 31, 34, 35, 38, 39, 42, 43, 46, 47, 50, 54, 55, 57, 58, 61, 62, 65, 66, 68, 69, 73, 74, 77`

> ⚠️ 命中 15/30 在 9 天回测里**从未出现** (上限 ~10/30, ~12/35). 大池只提升命中**数**, 不提升命中**率**; 期望 ≈ size×33%.


## 🎰 目标2 — 小池全中 选k中k (高置信核)

| 选k | 共识高置信核 | overdue 备选 |
|---|---|---|
| 选7 | 8, 11, 39, 43, 46, 50, 65 | 5, 25, 38, 43, 46, 68, 78 |
| 选8 | 8, 11, 31, 39, 43, 46, 50, 65 | 5, 25, 38, 43, 46, 55, 68, 78 |
| 选9 | 4, 8, 11, 31, 39, 43, 46, 50, 65 | 5, 25, 38, 43, 46, 55, 58, 68, 78 |
| 选10 | 4, 8, 11, 31, 39, 43, 46, 50, 65, 77 | 5, 25, 38, 43, 46, 55, 58, 68, 74, 78 |

> ⚠️ **全中是彩票级长尾**: 随机 选7中7≈1/41000, 选10中10≈1/8.9M; 9 天回测 0 次全中. 此核为'最可能全中'的押注号, **非可达目标**. 理性当娱乐, 勿加注.


## 🔗 Top组合 (追求更高命中数)

**组合方法**: lstm_blk10_sel28_overdue7_35 + DynamicOptimizedTheta_q0.2

**并集 (45号)** — 命中数最大化:
- `1, 2, 3, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 16, 18, 19, 21, 23, 25, 26, 30, 31, 32, 34, 35, 38, 39, 42, 43, 46, 49, 55, 56, 57, 60, 61, 62, 65, 66, 68, 69, 74, 77, 78, 80`

**交集 (9号)** — 密度最高:
- `1, 8, 12, 13, 30, 34, 61, 65, 68`

**三方并集 (53号)**:
- `1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 18, 19, 21, 23, 25, 26, 27, 30, 31, 32, 34, 35, 38, 39, 42, 43, 46, 49, 50, 54, 55, 56, 57, 58, 60, 61, 62, 65, 66, 68, 69, 73, 74, 77, 78, 79, 80`

## ⚡ 今日提醒

- **🏆 5个方法命中率>30%**
  - DensityOpt_lstm_core17_cold5_22, DensityOpt_lstm_recent10_core17_cold5_22, DensityOpt_lstm_h256w50_core15_cold5, LSTM_cov_h128_w40, DensityOpt_lstm_core15_cold5_vote20
- **📈 96个方法近期上升趋势**
  - LSTM_h128_w5, LSTM_h128_w50, LSTM_cov_h128_w30, DensityOpt_lstm_blk3_sel15_overdue3_18, xLSTM_h256_w60
- **📉 14个方法近期下降**
  - xLSTM_h128_w20, AG_Chronos2_q0.6, AG_WeightedEnsemble_q0.4, AG_Chronos2SmallFineTuned_q0.9, AG_TemporalFusionTransformer_q0.6
- **⭐ 3个方法≥50%天命中率>35%**
  - DensityOpt_lstm_h256w50_core15_cold5, DensityOpt_lstm_core15_cold5_vote20, xLSTM_cov_h96_w20cov
- **🔄 反转回避: 昨天Top 20个方法(≥35%)今天大概率回落**
  - LSTM_h128_w50, LSTM_cov_h128_w40, LSTM_cov_h256_w5, DensityOpt_lstm_core17_cold5_22, DensityOpt_lstm_recent10_core17_cold5_22

## 🏆 命中率 Top-30 (已剔除 dead 方法)

| # | 方法 | 类别 | 天数 | 命中率 | 95%CI | 可靠性 | 最高 | 趋势 | 近期 |
|---|------|------|------|--------|-------|------|------|------|------|
| 1 | DensityOpt_lstm_core17_cold5_22 | DensityOpt | 11 | **31.4%** | [26%,37%] | ✅reliable+ | 10 | → | 7/3/10 |
| 2 | DensityOpt_lstm_recent10_core17_cold5_ | DensityOpt | 11 | **31.4%** | [26%,37%] | ✅reliable+ | 10 | → | 7/3/10 |
| 3 | DensityOpt_lstm_h256w50_core15_cold5 | DensityOpt | 11 | **30.9%** | [26%,36%] | ✅reliable+ | 8 | → | 7/2/8 |
| 4 | LSTM_cov_h128_w40 | LSTM | 11 | **30.4%** | [25%,36%] | 🟡tentative+ | 10 | 📈 | 7/4/10 |
| 5 | DensityOpt_lstm_core15_cold5_vote20 | DensityOpt | 11 | **30.4%** | [25%,35%] | ✅reliable+ | 8 | → | 7/2/8 |
| 6 | LSTM_cov_h256_w5 | LSTM | 11 | **30.0%** | [24%,36%] | 🟡tentative+ | 10 | 📈 | 7/4/10 |
| 7 | xLSTM_cov_h96_w20cov | xLSTM | 11 | **30.0%** | [24%,35%] | 🟡tentative+ | 8 | 📉 | 8/1/7 |
| 8 | xLSTM_h64_w5 | xLSTM | 11 | **29.5%** | [25%,34%] | 🟡tentative+ | 8 | → | 6/6/5 |
| 9 | xLSTM_h256_w10 | xLSTM | 11 | **29.5%** | [25%,34%] | ✅reliable+ | 9 | → | 7/5/6 |
| 10 | DensityOpt_lstm_core17_overdue5_22 | DensityOpt | 11 | **28.9%** | [25%,33%] | 🟡tentative+ | 9 | → | 7/5/9 |
| 11 | DensityOpt_joint_core17_cold5_22 | DensityOpt | 11 | **28.9%** | [24%,34%] | 🟡tentative+ | 9 | → | 7/2/9 |
| 12 | DensityOpt_lstm_core20_cold5_25 | DensityOpt | 11 | **28.7%** | [24%,34%] | 🟡tentative+ | 10 | → | 8/3/10 |
| 13 | DensityOpt_lstm_recent10_core20_cold5_ | DensityOpt | 11 | **28.7%** | [24%,34%] | 🟡tentative+ | 10 | → | 8/3/10 |
| 14 | DensityOpt_lstm_vote25_replace5_cold | DensityOpt | 11 | **28.7%** | [24%,34%] | 🟡tentative+ | 10 | → | 8/3/10 |
| 15 | AG_DynamicOptimizedTheta_q0.2 | AG | 11 | **28.6%** | [26%,31%] | ✅reliable+ | 8 | → | 5/6/6 |
| 16 | AG_AutoETS_q0.2 | AG | 11 | **28.6%** | [26%,31%] | ✅reliable+ | 8 | → | 5/6/6 |
| 17 | LSTM_h256_w8 | LSTM | 11 | **28.6%** | [24%,34%] | 🟡tentative+ | 9 | 📈 | 6/4/9 |
| 18 | LSTM_cov_h128_w5 | LSTM | 11 | **28.6%** | [24%,34%] | 🟡tentative+ | 9 | → | 7/4/7 |
| 19 | DensityOpt_lstm_staple_b15_sel16_overd | DensityOpt | 11 | **28.6%** | [24%,33%] | 🟡tentative+ | 9 | 📈 | 6/5/8 |
| 20 | DensityOpt_joint_core20_cold5_25 | DensityOpt | 11 | **28.4%** | [23%,33%] | 🟡tentative+ | 10 | → | 8/2/10 |
| 21 | LSTM_h256_w30 | LSTM | 12 | **28.3%** | [24%,33%] | 🟡tentative+ | 8 | 📈 | 8/3/8 |
| 22 | LSTM_h128_w60 | LSTM | 12 | **28.3%** | [24%,33%] | 🟡tentative+ | 8 | 📈 | 8/5/7 |
| 23 | AG_DynamicOptimizedTheta_q0.3 | AG | 11 | **28.2%** | [23%,33%] | 🟡tentative+ | 9 | 📈 | 5/9/5 |
| 24 | AG_AutoETS_q0.3 | AG | 11 | **28.2%** | [23%,33%] | 🟡tentative+ | 9 | 📈 | 5/9/5 |
| 25 | LSTM_h64_w7 | LSTM | 11 | **28.2%** | [25%,32%] | 🟡tentative+ | 7 | 📈 | 7/5/7 |
| 26 | LSTM_h128_w5 | LSTM | 11 | **28.2%** | [23%,32%] | 🟡tentative+ | 8 | 📈 | 7/6/8 |
| 27 | LSTM_h128_w50 | LSTM | 11 | **28.2%** | [24%,33%] | 🟡tentative+ | 10 | 📈 | 7/5/10 |
| 28 | LSTM_cov_h64_w5 | LSTM | 11 | **28.2%** | [24%,32%] | 🟡tentative+ | 7 | → | 7/3/7 |
| 29 | LSTM_cov_h128_w30 | LSTM | 11 | **28.2%** | [25%,32%] | 🟡tentative+ | 7 | 📈 | 7/6/7 |
| 30 | xLSTM_cov_h64_w60cov | xLSTM | 11 | **28.2%** | [24%,32%] | 🟡tentative+ | 7 | → | 7/3/7 |

## 📊 各类别最佳方法

- **AG**: AG_DynamicOptimizedTheta_q0.2 — 28.6% (均5.7/20, max=8, 趋势→)
- **LSTM**: LSTM_cov_h128_w40 — 30.4% (均6.1/20, max=10, 趋势↑)
- **LSTM**: LSTM_cov_h128_w40 — 30.4% (均6.1/20, max=10, 趋势↑)
- **xLSTM**: xLSTM_cov_h96_w20cov — 30.0% (均6.0/20, max=8, 趋势↓)
- **NF**: NF_PatchTST_MAE — 22.7% (均4.5/20, max=9, 趋势↑)
- **DensityOpt**: DensityOpt_lstm_core17_cold5_22 — 31.4% (均6.9/22, max=10, 趋势→)

## 🗑️ 已剔除方法 (34个, 不进入排名/推荐)

| 方法 | 命中率 | 天数 | CI上界 | 剔除原因 |
|------|--------|------|--------|----------|
| E97_ranked_seeds | 0.0% | 11 | 0.0% | mechanism-degenerate |
| AG_SeasonalNaive_q0.1 | 20.3% | 138 | 21.7% | statistically-dead (n=138, CI_hi=0.217<0.25) |
| NF_DeepAR_Bernoulli | 20.9% | 11 | 23.6% | mechanism-degenerate |
| DensityOpt_nf_deepar_only_20 | 20.9% | 11 | 23.6% | mechanism-degenerate |
| AG_SeasonalNaive_q0.9 | 21.1% | 138 | 22.5% | statistically-dead (n=138, CI_hi=0.225<0.25) |
| AG_DirectTabular_q0.9 | 21.3% | 138 | 22.6% | statistically-dead (n=138, CI_hi=0.226<0.25) |
| Sparse_NPTS_s40 | 21.4% | 11 | 25.4% | mechanism-degenerate |
| DensityOpt_recency_d095_pure_20 | 21.4% | 11 | 27.3% | mechanism-degenerate |
| DensityOpt_sparse_npts_only_25 | 21.7% | 11 | 25.2% | mechanism-degenerate |
| AG_RecursiveTabular_q0.1 | 21.7% | 138 | 23.0% | statistically-dead (n=138, CI_hi=0.230<0.25) |
| Sparse_Theta_s20 | 21.8% | 11 | 28.6% | mechanism-degenerate |
| Sparse_Theta_s40 | 21.8% | 11 | 27.7% | mechanism-degenerate |
| Sparse_ETS_s20 | 21.8% | 11 | 28.6% | mechanism-degenerate |
| Sparse_NPTS_s20 | 21.8% | 11 | 25.9% | mechanism-degenerate |
| AG_SeasonalNaive_q0.2 | 22.0% | 138 | 23.3% | statistically-dead (n=138, CI_hi=0.233<0.25) |
| AG_RecursiveTabular_q0.9 | 22.2% | 138 | 23.6% | statistically-dead (n=138, CI_hi=0.236<0.25) |
| Sparse_Theta_s10 | 22.3% | 11 | 27.7% | mechanism-degenerate |
| DensityOpt_sparse_npts_only_20 | 22.3% | 11 | 26.4% | mechanism-degenerate |
| AG_DeepAR_q0.9 | 22.4% | 137 | 23.6% | statistically-dead (n=137, CI_hi=0.236<0.25) |
| AG_RecursiveTabular_q0.2 | 22.6% | 138 | 24.1% | statistically-dead (n=138, CI_hi=0.241<0.25) |
| AG_SeasonalNaive_q0.8 | 22.6% | 138 | 23.9% | statistically-dead (n=138, CI_hi=0.239<0.25) |
| DensityOpt_recency_d080_pure_20 | 22.7% | 11 | 28.2% | mechanism-degenerate |
| AG_SeasonalNaive_q0.7 | 22.9% | 138 | 24.3% | statistically-dead (n=138, CI_hi=0.243<0.25) |
| AG_DirectTabular_q0.8 | 23.0% | 138 | 24.5% | statistically-dead (n=138, CI_hi=0.245<0.25) |
| AG_WeightedEnsemble_q0.9 | 23.3% | 138 | 24.7% | statistically-dead (n=138, CI_hi=0.247<0.25) |
| AG_RecursiveTabular_q0.7 | 23.3% | 138 | 24.6% | statistically-dead (n=138, CI_hi=0.246<0.25) |
| DensityOpt_lstm_freq_sel25_a05 | 23.3% | 11 | 26.9% | mechanism-degenerate |
| DensityOpt_lstm_freq_sel25_a10 | 23.3% | 11 | 26.9% | mechanism-degenerate |
| AG_Chronos2_qmean | 23.4% | 138 | 24.7% | statistically-dead (n=138, CI_hi=0.247<0.25) |
| AG_Chronos2_q0.5 | 23.4% | 138 | 24.7% | statistically-dead (n=138, CI_hi=0.247<0.25) |
| AG_RecursiveTabular_q0.8 | 23.4% | 138 | 24.8% | statistically-dead (n=138, CI_hi=0.248<0.25) |
| AG_RecursiveTabular_q0.6 | 23.4% | 138 | 24.7% | statistically-dead (n=138, CI_hi=0.247<0.25) |
| AG_RecursiveTabular_q0.3 | 23.5% | 138 | 24.9% | statistically-dead (n=138, CI_hi=0.249<0.25) |
| AG_Chronos2_q0.1 | 23.5% | 138 | 24.8% | statistically-dead (n=138, CI_hi=0.248<0.25) |

## 🔗 组合建议

以下方法命中率高且来自不同类别，适合组合使用:

- **DensityOpt_lstm_core17_cold5_22** (DensityOpt) — 31.4%
- **LSTM_cov_h128_w40** (LSTM) — 30.4%
- **xLSTM_cov_h96_w20cov** (xLSTM) — 30.0%
- **AG_DynamicOptimizedTheta_q0.2** (AG) — 28.6%

## 📐 Sharpe稳定性 Top-10 (均值高+波动小)

| # | 方法 | Sharpe | 均值 | 标准差 |
|---|------|--------|------|--------|
| 1 | DensityOpt_lstm_core17_cold5_22 | 0.2681 | 31.4% | 9.2% |
| 2 | DensityOpt_lstm_recent10_core17_cold5_22 | 0.2681 | 31.4% | 9.2% |
| 3 | DensityOpt_lstm_blk10_sel28_overdue7_35 | 0.2656 | 27.8% | 2.5% |
| 4 | DensityOpt_lstm_h256w50_core15_cold5 | 0.2654 | 30.9% | 8.7% |
| 5 | AG_DynamicOptimizedTheta_q0.2 | 0.2648 | 28.6% | 4.3% |
| 6 | AG_AutoETS_q0.2 | 0.2648 | 28.6% | 4.3% |
| 7 | DensityOpt_lstm_core15_cold5_vote20 | 0.2626 | 30.5% | 8.4% |
| 8 | LSTM_cov_h128_w40 | 0.2588 | 30.5% | 9.2% |
| 9 | xLSTM_h256_w10 | 0.2578 | 29.5% | 7.5% |
| 10 | xLSTM_h64_w5 | 0.2549 | 29.5% | 8.1% |

> Sharpe = 均值 - 0.5×标准差. 越高=越稳定可靠.

## 🔄 反转效应 (前一天Top→第二天平均回落20pp)


**今日回避** (昨天≥35%命中, 今天大概率回落):
- ~~LSTM_h128_w50~~ (昨50%)
- ~~LSTM_cov_h128_w40~~ (昨50%)
- ~~LSTM_cov_h256_w5~~ (昨50%)
- ~~DensityOpt_lstm_core17_cold5_22~~ (昨45%)
- ~~DensityOpt_lstm_recent10_core17_cold5_22~~ (昨45%)
- ~~DensityOpt_lstm_core17_npts5_22~~ (昨45%)
- ~~AG_SeasonalNaive_q0.8~~ (昨45%)
- ~~LSTM_h256_w8~~ (昨45%)