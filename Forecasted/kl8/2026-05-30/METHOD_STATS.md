# 方法命中率统计 — 2026-05-30

**评估天数**: 137 | **有效方法**: 457 | **已剔除**: 33 | **基线**: 25%

> ⚠️ **可达性说明 (E100, 137天回测)**: KL8 每号≈i.i.d. Bernoulli(0.25), size-20 池期望命中 5.0; 历史最佳方法均值 ~6.5/20 (33%), 单日 max 8-9. **size-20 稳定命中 10-12 不可达** (结构上限). 目标1(大池冲命中数)见下方 size-30/35 共识池 (mean≈7.8/9.1, max 10/12); 目标2(选k中k全中)属彩票级长尾(0/9 回测). 推荐按 bootstrap 95%CI 下界排序, 而非单点命中率.

---


## 🎯 今日推荐 Top-3 (可靠性优先: CI下界 > 基线)

**#1 DensityOpt_lstm_blk10_sel28_overdue7_35**  [✅可靠]
- 命中率=27.7% | 95%CI[26.3%, 29.1%] | t=+3.2 | 历史10天
- 号码(35): `1, 2, 3, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 16, 21, 23, 25, 27, 30, 31, 34, 38, 39, 42, 43, 46, 55, 61, 62, 66, 68, 69, 74, 78, 80`

**#2 AG_DynamicOptimizedTheta_q0.2**  [✅可靠]
- 命中率=28.5% | 95%CI[26.0%, 32.0%] | t=+2.3 | 历史10天
- 号码(18): `1, 3, 5, 6, 9, 14, 17, 18, 21, 25, 31, 35, 36, 40, 43, 47, 50, 58`

**#3 AG_Chronos2_q0.4**  [✅可靠]
- 命中率=26.6% | 95%CI[25.2%, 27.9%] | t=+2.2 | 历史137天
- 号码(20): `2, 6, 10, 13, 17, 21, 25, 29, 33, 37, 41, 45, 49, 53, 57, 61, 65, 69, 73, 77`

> 选择逻辑: 先选 bootstrap 95%CI 下界 > 25% 的 reliable+ 方法, 其次 tentative+ (命中率>27%但历史<8天), 剔除 dead 与昨日反转回避. 三注已强制去相关(跨类别+池差异).


## 🎫 多注 max-of-3 (冲命中数最优实战打法)

| 注 | 方法 | 号码(20) |
|---|------|----------|
| P1 | xLSTM_h256_w10 | 4, 7, 11, 14, 19, 23, 28, 30, 34, 39, 42, 47, 50, 54, 59, 61, 66, 69, 73, 77 |
| P2 | DensityOpt_lstm_h256w50_core15_c | 4, 15, 19, 23, 27, 31, 34, 35, 39, 50, 54, 55, 58, 62, 65, 69, 73, 74, 77, 79 |
| P3 | LSTM_cov_h128_w40 | 4, 8, 11, 15, 18, 23, 27, 31, 35, 39, 42, 47, 50, 54, 58, 61, 65, 69, 73, 77 |

**3注并集 (32号)** — 扫雷, 回测均值≈10命中(max 12):
- `4, 7, 8, 11, 14, 15, 18, 19, 23, 27, 28, 30, 31, 34, 35, 39, 42, 47, 50, 54, 55, 58, 59, 61, 62, 65, 66, 69, 73, 74, 77, 79`

> best-of-3≈6.9/20 (P≥8≈22%, max 8); 3注并集~36号≈10命中(max 12). 单池命中率不变(~32%), 但多注取最好的一注/并集能稳定提升**命中数** — 这是 size-20 上限下唯一可行的'更多命中'路径.


## 🎯 目标1 — 大池冲命中数 (共识 top-N)

**size-30** (回测 mean≈7.8, max 10):
- `3, 4, 8, 11, 15, 19, 23, 27, 30, 31, 34, 35, 38, 39, 42, 43, 46, 47, 50, 54, 55, 58, 61, 62, 65, 66, 69, 73, 74, 77`

**size-35** (回测 mean≈9.1, max 12):
- `3, 4, 5, 7, 8, 11, 12, 15, 19, 23, 25, 27, 30, 31, 34, 35, 38, 39, 42, 43, 46, 47, 50, 54, 55, 58, 61, 62, 65, 66, 69, 73, 74, 77, 79`

> ⚠️ 命中 15/30 在 9 天回测里**从未出现** (上限 ~10/30, ~12/35). 大池只提升命中**数**, 不提升命中**率**; 期望 ≈ size×33%.


## 🎰 目标2 — 小池全中 选k中k (高置信核)

| 选k | 共识高置信核 | overdue 备选 |
|---|---|---|
| 选7 | 4, 11, 23, 58, 69, 73, 77 | 3, 5, 25, 43, 46, 61, 69 |
| 选8 | 4, 11, 23, 27, 58, 69, 73, 77 | 3, 5, 25, 38, 43, 46, 61, 69 |
| 选9 | 4, 11, 23, 27, 31, 58, 69, 73, 77 | 3, 5, 25, 38, 43, 46, 61, 68, 69 |
| 选10 | 4, 11, 23, 27, 31, 39, 58, 69, 73, 77 | 3, 5, 25, 38, 43, 46, 61, 68, 69, 78 |

> ⚠️ **全中是彩票级长尾**: 随机 选7中7≈1/41000, 选10中10≈1/8.9M; 9 天回测 0 次全中. 此核为'最可能全中'的押注号, **非可达目标**. 理性当娱乐, 勿加注.


## 🔗 Top组合 (追求更高命中数)

**组合方法**: lstm_blk10_sel28_overdue7_35 + DynamicOptimizedTheta_q0.2

**并集 (43号)** — 命中数最大化:
- `1, 2, 3, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 16, 17, 18, 21, 23, 25, 27, 30, 31, 34, 35, 36, 38, 39, 40, 42, 43, 46, 47, 50, 55, 58, 61, 62, 66, 68, 69, 74, 78, 80`

**交集 (10号)** — 密度最高:
- `1, 3, 5, 6, 9, 14, 21, 25, 31, 43`

**三方并集 (54号)**:
- `1, 2, 3, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 16, 17, 18, 21, 23, 25, 27, 29, 30, 31, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 45, 46, 47, 49, 50, 53, 55, 57, 58, 61, 62, 65, 66, 68, 69, 73, 74, 77, 78, 80`

## ⚡ 今日提醒

- **📈 62个方法近期上升趋势**
  - xLSTM_h256_w10, AG_DynamicOptimizedTheta_q0.3, AG_AutoETS_q0.3, LSTM_h128_w15, LSTM_h128_w60
- **📉 11个方法近期下降**
  - xLSTM_cov_h96_w20cov, xLSTM_h64_w15, AG_Chronos2_q0.6, AG_Chronos2SmallFineTuned_q0.9, xLSTM_h64_w60
- **⭐ 4个方法≥50%天命中率>35%**
  - xLSTM_h64_w5, DensityOpt_lstm_h256w50_core15_cold5, xLSTM_cov_h96_w20cov, DensityOpt_lstm_core15_cold5_vote20
- **🔄 反转回避: 昨天Top 20个方法(≥35%)今天大概率回落**
  - Sparse_Theta_s20, Sparse_ETS_s20, DensityOpt_nf_all_vote_20, DensityOpt_sparse_all_vote_25, DensityOpt_nf_all_vote_25
- **🔄 反转优先: 昨天低命中但历史强的6个方法今天可能反弹**
  - xLSTM_h128_w20, DensityOpt_lstm_core15_cold5_vote20, DensityOpt_lstm_h256w50_core15_cold5, DensityOpt_joint_core17_cold5_22, DensityOpt_joint_core20_cold5_25

## 🏆 命中率 Top-30 (已剔除 dead 方法)

| # | 方法 | 类别 | 天数 | 命中率 | 95%CI | 可靠性 | 最高 | 趋势 | 近期 |
|---|------|------|------|--------|-------|------|------|------|------|
| 1 | xLSTM_h64_w5 | xLSTM | 10 | **30.0%** | [24%,36%] | 🟡tentative+ | 8 | 📈 | 8/6/6 |
| 2 | DensityOpt_lstm_h256w50_core15_cold5 | DensityOpt | 10 | **30.0%** | [24%,35%] | 🟡tentative+ | 8 | 📉 | 7/7/2 |
| 3 | DensityOpt_lstm_core17_cold5_22 | DensityOpt | 10 | **30.0%** | [25%,35%] | 🟡tentative+ | 9 | → | 9/7/3 |
| 4 | DensityOpt_lstm_recent10_core17_cold5_ | DensityOpt | 10 | **30.0%** | [25%,35%] | 🟡tentative+ | 9 | → | 9/7/3 |
| 5 | xLSTM_h256_w10 | xLSTM | 10 | **29.5%** | [25%,34%] | 🟡tentative+ | 9 | 📈 | 9/7/5 |
| 6 | xLSTM_cov_h96_w20cov | xLSTM | 10 | **29.5%** | [22%,36%] | 🟡tentative+ | 8 | 📉 | 5/8/1 |
| 7 | DensityOpt_lstm_core15_cold5_vote20 | DensityOpt | 10 | **29.5%** | [24%,34%] | 🟡tentative+ | 8 | → | 7/7/2 |
| 8 | AG_DynamicOptimizedTheta_q0.2 | AG | 10 | **28.5%** | [26%,32%] | ✅reliable+ | 8 | → | 6/5/6 |
| 9 | AG_DynamicOptimizedTheta_q0.3 | AG | 10 | **28.5%** | [23%,34%] | 🟡tentative+ | 9 | 📈 | 7/5/9 |
| 10 | AG_AutoETS_q0.2 | AG | 10 | **28.5%** | [26%,32%] | ✅reliable+ | 8 | → | 6/5/6 |
| 11 | AG_AutoETS_q0.3 | AG | 10 | **28.5%** | [23%,34%] | 🟡tentative+ | 9 | 📈 | 7/5/9 |
| 12 | xLSTM_h128_w20 | xLSTM | 10 | **28.5%** | [22%,34%] | 🟡tentative+ | 9 | → | 8/7/2 |
| 13 | LSTM_cov_h128_w40 | LSTM | 10 | **28.5%** | [24%,32%] | 🟡tentative+ | 7 | → | 7/7/4 |
| 14 | LSTM_cov_h128_w5 | LSTM | 10 | **28.0%** | [23%,34%] | 🟡tentative+ | 9 | → | 6/7/4 |
| 15 | LSTM_cov_h256_w5 | LSTM | 10 | **28.0%** | [23%,32%] | 🟡tentative+ | 7 | → | 6/7/4 |
| 16 | LSTM_h128_w15 | LSTM | 11 | **27.7%** | [22%,33%] | 🟡tentative+ | 8 | 📈 | 8/8/5 |
| 17 | LSTM_h128_w60 | LSTM | 11 | **27.7%** | [24%,32%] | 🟡tentative+ | 8 | 📈 | 7/8/5 |
| 18 | DensityOpt_lstm_core17_overdue5_22 | DensityOpt | 10 | **27.7%** | [24%,31%] | 🟡tentative+ | 8 | → | 7/7/5 |
| 19 | DensityOpt_joint_core17_cold5_22 | DensityOpt | 10 | **27.7%** | [22%,33%] | 🟡tentative+ | 9 | → | 8/7/2 |
| 20 | DensityOpt_lstm_blk10_sel28_overdue7_3 | DensityOpt | 10 | **27.7%** | [26%,29%] | ✅reliable+ | 11 | → | 9/9/11 |
| 21 | DensityOpt_lstm_core20_cold5_25 | DensityOpt | 10 | **27.6%** | [22%,33%] | 🟡tentative+ | 10 | → | 10/8/3 |
| 22 | DensityOpt_lstm_recent10_core20_cold5_ | DensityOpt | 10 | **27.6%** | [22%,33%] | 🟡tentative+ | 10 | → | 10/8/3 |
| 23 | DensityOpt_lstm_vote25_replace5_cold | DensityOpt | 10 | **27.6%** | [22%,33%] | 🟡tentative+ | 10 | → | 10/8/3 |
| 24 | AG_DynamicOptimizedTheta_q0.7 | AG | 10 | **27.5%** | [23%,32%] | 🟡tentative+ | 8 | → | 7/6/4 |
| 25 | AG_AutoETS_q0.7 | AG | 10 | **27.5%** | [23%,32%] | 🟡tentative+ | 8 | → | 7/6/4 |
| 26 | LSTM_h64_w7 | LSTM | 10 | **27.5%** | [24%,31%] | 🟡tentative+ | 7 | 📈 | 7/7/5 |
| 27 | xLSTM_h128_w5 | xLSTM | 10 | **27.5%** | [22%,32%] | 🟡tentative+ | 7 | → | 5/7/3 |
| 28 | LSTM_cov_h64_w5 | LSTM | 10 | **27.5%** | [23%,32%] | 🟡tentative+ | 7 | → | 7/7/3 |
| 29 | LSTM_cov_h128_w30 | LSTM | 10 | **27.5%** | [24%,31%] | 🟡tentative+ | 7 | 📈 | 6/7/6 |
| 30 | xLSTM_cov_h64_w60cov | xLSTM | 10 | **27.5%** | [22%,32%] | 🟡tentative+ | 7 | → | 7/7/3 |

## 📊 各类别最佳方法

- **AG**: AG_DynamicOptimizedTheta_q0.2 — 28.5% (均5.7/20, max=8, 趋势→)
- **LSTM**: LSTM_cov_h128_w40 — 28.5% (均5.7/20, max=7, 趋势→)
- **LSTM**: LSTM_cov_h128_w40 — 28.5% (均5.7/20, max=7, 趋势→)
- **xLSTM**: xLSTM_h64_w5 — 30.0% (均6.0/20, max=8, 趋势↑)
- **NF**: NF_PatchTST_MAE — 24.0% (均4.8/20, max=9, 趋势↑)
- **DensityOpt**: DensityOpt_lstm_h256w50_core15_cold5 — 30.0% (均6.0/20, max=8, 趋势↓)

## 🗑️ 已剔除方法 (33个, 不进入排名/推荐)

| 方法 | 命中率 | 天数 | CI上界 | 剔除原因 |
|------|--------|------|--------|----------|
| E97_ranked_seeds | 0.0% | 10 | 0.0% | mechanism-degenerate |
| AG_SeasonalNaive_q0.1 | 20.3% | 137 | 21.6% | statistically-dead (n=137, CI_hi=0.216<0.25) |
| Sparse_NPTS_s20 | 20.5% | 10 | 24.0% | mechanism-degenerate |
| Sparse_NPTS_s40 | 20.5% | 10 | 24.5% | mechanism-degenerate |
| NF_DeepAR_Bernoulli | 20.5% | 10 | 23.5% | mechanism-degenerate |
| DensityOpt_nf_deepar_only_20 | 20.5% | 10 | 23.5% | mechanism-degenerate |
| DensityOpt_sparse_npts_only_25 | 20.7% | 10 | 23.9% | mechanism-degenerate |
| DensityOpt_sparse_npts_only_20 | 21.0% | 10 | 24.5% | mechanism-degenerate |
| AG_SeasonalNaive_q0.9 | 21.1% | 137 | 22.5% | statistically-dead (n=137, CI_hi=0.225<0.25) |
| AG_DirectTabular_q0.9 | 21.4% | 137 | 22.7% | statistically-dead (n=137, CI_hi=0.227<0.25) |
| AG_RecursiveTabular_q0.1 | 21.7% | 137 | 22.9% | statistically-dead (n=137, CI_hi=0.229<0.25) |
| DensityOpt_lstm_freq_sel25_a05 | 22.0% | 10 | 24.8% | mechanism-degenerate |
| DensityOpt_lstm_freq_sel25_a10 | 22.0% | 10 | 24.8% | mechanism-degenerate |
| AG_SeasonalNaive_q0.2 | 22.0% | 137 | 23.4% | statistically-dead (n=137, CI_hi=0.234<0.25) |
| AG_RecursiveTabular_q0.9 | 22.2% | 137 | 23.6% | statistically-dead (n=137, CI_hi=0.236<0.25) |
| AG_DeepAR_q0.9 | 22.4% | 136 | 23.7% | statistically-dead (n=136, CI_hi=0.237<0.25) |
| AG_SeasonalNaive_q0.8 | 22.4% | 137 | 23.7% | statistically-dead (n=137, CI_hi=0.237<0.25) |
| DensityOpt_recency_d095_pure_20 | 22.5% | 10 | 28.0% | mechanism-degenerate |
| AG_RecursiveTabular_q0.2 | 22.7% | 137 | 24.1% | statistically-dead (n=137, CI_hi=0.241<0.25) |
| AG_SeasonalNaive_q0.7 | 23.0% | 137 | 24.4% | statistically-dead (n=137, CI_hi=0.244<0.25) |
| Sparse_Theta_s10 | 23.0% | 10 | 29.0% | mechanism-degenerate |
| Sparse_Theta_s20 | 23.0% | 10 | 30.0% | mechanism-degenerate |
| Sparse_Theta_s40 | 23.0% | 10 | 28.5% | mechanism-degenerate |
| Sparse_ETS_s20 | 23.0% | 10 | 30.0% | mechanism-degenerate |
| AG_DirectTabular_q0.8 | 23.1% | 137 | 24.4% | statistically-dead (n=137, CI_hi=0.244<0.25) |
| AG_WeightedEnsemble_q0.9 | 23.2% | 137 | 24.8% | statistically-dead (n=137, CI_hi=0.248<0.25) |
| AG_Chronos2_qmean | 23.3% | 137 | 24.6% | statistically-dead (n=137, CI_hi=0.246<0.25) |
| AG_Chronos2_q0.5 | 23.3% | 137 | 24.6% | statistically-dead (n=137, CI_hi=0.246<0.25) |
| AG_RecursiveTabular_q0.7 | 23.3% | 137 | 24.6% | statistically-dead (n=137, CI_hi=0.246<0.25) |
| AG_RecursiveTabular_q0.8 | 23.4% | 137 | 24.8% | statistically-dead (n=137, CI_hi=0.248<0.25) |
| AG_RecursiveTabular_q0.6 | 23.4% | 137 | 24.6% | statistically-dead (n=137, CI_hi=0.246<0.25) |
| AG_Chronos2_q0.1 | 23.5% | 137 | 24.7% | statistically-dead (n=137, CI_hi=0.247<0.25) |
| DensityOpt_recency_d080_pure_20 | 23.5% | 10 | 29.5% | mechanism-degenerate |

## 🔗 组合建议

以下方法命中率高且来自不同类别，适合组合使用:

- **xLSTM_h64_w5** (xLSTM) — 30.0%
- **DensityOpt_lstm_h256w50_core15_cold5** (DensityOpt) — 30.0%
- **AG_DynamicOptimizedTheta_q0.2** (AG) — 28.5%
- **LSTM_cov_h128_w40** (LSTM) — 28.5%

## 📐 Sharpe稳定性 Top-10 (均值高+波动小)

| # | 方法 | Sharpe | 均值 | 标准差 |
|---|------|--------|------|--------|
| 1 | DensityOpt_lstm_blk10_sel28_overdue7_35 | 0.2643 | 27.7% | 2.6% |
| 2 | AG_DynamicOptimizedTheta_q0.2 | 0.2625 | 28.5% | 4.5% |
| 3 | AG_AutoETS_q0.2 | 0.2625 | 28.5% | 4.5% |
| 4 | xLSTM_h64_w5 | 0.2582 | 30.0% | 8.4% |
| 5 | DensityOpt_lstm_core17_cold5_22 | 0.2578 | 30.0% | 8.4% |
| 6 | DensityOpt_lstm_recent10_core17_cold5_22 | 0.2578 | 30.0% | 8.4% |
| 7 | DensityOpt_lstm_h256w50_core15_cold5 | 0.2567 | 30.0% | 8.7% |
| 8 | xLSTM_h256_w10 | 0.2556 | 29.5% | 7.9% |
| 9 | DensityOpt_lstm_core15_cold5_vote20 | 0.2540 | 29.5% | 8.2% |
| 10 | DensityOpt_lstm_blk14_sel25_overdue7_32 | 0.2520 | 27.2% | 4.0% |

> Sharpe = 均值 - 0.5×标准差. 越高=越稳定可靠.

## 🔄 反转效应 (前一天Top→第二天平均回落20pp)


**今日回避** (昨天≥35%命中, 今天大概率回落):
- ~~Sparse_Theta_s20~~ (昨50%)
- ~~Sparse_ETS_s20~~ (昨50%)
- ~~DensityOpt_nf_all_vote_20~~ (昨50%)
- ~~DensityOpt_sparse_all_vote_25~~ (昨48%)
- ~~DensityOpt_nf_all_vote_25~~ (昨48%)
- ~~AG_DeepAR_q0.3~~ (昨45%)
- ~~AG_DeepAR_q0.7~~ (昨45%)
- ~~AG_DynamicOptimizedTheta_q0.3~~ (昨45%)

**今日优先** (昨天低命中但历史强, 反弹信号):
- **xLSTM_h128_w20** (历史28.5%, 昨10%→反弹)
- **DensityOpt_lstm_core15_cold5_vote20** (历史29.5%, 昨10%→反弹)
- **DensityOpt_lstm_h256w50_core15_cold5** (历史30.0%, 昨10%→反弹)
- **DensityOpt_joint_core17_cold5_22** (历史27.7%, 昨9%→反弹)
- **DensityOpt_joint_core20_cold5_25** (历史27.2%, 昨8%→反弹)
- **xLSTM_cov_h96_w20cov** (历史29.5%, 昨5%→反弹)