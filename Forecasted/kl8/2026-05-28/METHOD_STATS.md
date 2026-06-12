# 方法命中率统计 — 2026-05-28

**评估天数**: 8 | **方法总数**: 488 | **基线**: 25%

---


## 🎯 今日推荐 Top-3 (Sharpe稳定 + 反转过滤)

**#1 DensityOpt_lstm_h256w50_core15_cold5**
- Sharpe=0.2883 | 均值=31.9% | 标准差=6.1%
- 号码(20): `4, 11, 15, 19, 22, 23, 27, 31, 34, 35, 39, 50, 54, 55, 58, 62, 69, 73, 77, 79`

**#2 DensityOpt_lstm_core15_cold5_vote20**
- Sharpe=0.2853 | 均值=31.2% | 标准差=5.5%
- 号码(20): `4, 11, 15, 19, 22, 23, 27, 31, 34, 35, 39, 50, 54, 55, 58, 62, 69, 73, 77, 79`

**#3 xLSTM_cov_h96_w20cov**
- Sharpe=0.2755 | 均值=31.2% | 标准差=7.4%
- 号码(20): `4, 7, 11, 15, 19, 23, 26, 30, 35, 39, 43, 47, 49, 54, 58, 62, 66, 69, 73, 77`

> 选择逻辑: Sharpe稳定性排名前列 + 排除昨天≥35%命中的反转回避方法


## 🔗 Top组合 (追求更高命中数)

**组合方法**: lstm_h256w50_core15_cold5 + cov_h96_w20cov

**并集 (27号)** — 命中数最大化:
- `4, 7, 11, 15, 19, 22, 23, 26, 27, 30, 31, 34, 35, 39, 43, 47, 49, 50, 54, 55, 58, 62, 66, 69, 73, 77, 79`

**交集 (13号)** — 密度最高:
- `4, 11, 15, 19, 23, 35, 39, 54, 58, 62, 69, 73, 77`

## ⚡ 今日提醒

- **🏆 7个方法命中率>30%**
  - AG_ChronosWithRegressor[bolt_small]_q0.3, DensityOpt_lstm_h256w50_core15_cold5, DensityOpt_lstm_core17_cold5_22, DensityOpt_lstm_recent10_core17_cold5_22, xLSTM_cov_h96_w20cov
- **📈 14个方法近期上升趋势**
  - AG_TemporalFusionTransformer_q0.6, AG_Chronos2_q0.8, AG_Chronos2_q0.6, AG_Chronos2SmallFineTuned_q0.6, AG_DeepAR_q0.2
- **📉 25个方法近期下降**
  - xLSTM_cov_h96_w20cov, xLSTM_h64_w15, xLSTM_h128_w5, LSTM_h256_w8, xLSTM_h64_w60
- **⭐ 10个方法≥50%天命中率>35%**
  - AG_ChronosWithRegressor[bolt_small]_q0.3, DensityOpt_lstm_h256w50_core15_cold5, DensityOpt_lstm_core17_cold5_22, DensityOpt_lstm_recent10_core17_cold5_22, xLSTM_cov_h96_w20cov
- **🔄 反转回避: 昨天Top 20个方法(≥35%)今天大概率回落**
  - AG_TemporalFusionTransformer_q0.6, AG_ChronosWithRegressor[bolt_small]_q0.6, AG_RecursiveTabular_q0.4, xLSTM_h256_w10, xLSTM_h256_w12

## 🏆 命中率 Top-30

| # | 方法 | 类别 | 天数 | 池大小 | 均命中 | 命中率 | 最高 | 高命中天% | 趋势 | 近期 |
|---|------|------|------|--------|--------|--------|------|-----------|------|------|
| 1 | AG_ChronosWithRegressor[bolt_small]_q0.3 | AG | 8 | 20 | 6.5 | **32.5%** | 8 | 50% | 📈 | 7/7/8 |
| 2 | DensityOpt_lstm_h256w50_core15_cold5 | DensityOpt | 8 | 20 | 6.4 | **31.9%** | 8 | 50% | → | 7/6/7 |
| 3 | DensityOpt_lstm_core17_cold5_22 | DensityOpt | 8 | 22 | 7.0 | **31.8%** | 9 | 50% | 📈 | 8/6/9 |
| 4 | DensityOpt_lstm_recent10_core17_cold5_22 | DensityOpt | 8 | 22 | 7.0 | **31.8%** | 9 | 50% | 📈 | 8/6/9 |
| 5 | xLSTM_cov_h96_w20cov | xLSTM | 8 | 20 | 6.2 | **31.2%** | 8 | 62% | 📉 | 6/3/5 |
| 6 | DensityOpt_lstm_core15_cold5_vote20 | DensityOpt | 8 | 20 | 6.2 | **31.2%** | 8 | 50% | → | 7/6/7 |
| 7 | AG_DeepAR_q0.3 | AG | 8 | 20 | 6.1 | **30.6%** | 8 | 50% | 📉 | 8/4/4 |
| 8 | xLSTM_h64_w5 | xLSTM | 8 | 20 | 6.0 | **30.0%** | 8 | 62% | → | 7/4/8 |
| 9 | xLSTM_h128_w20 | xLSTM | 8 | 20 | 6.0 | **30.0%** | 9 | 38% | → | 5/4/8 |
| 10 | DensityOpt_joint_core17_cold5_22 | DensityOpt | 8 | 22 | 6.5 | **29.5%** | 9 | 25% | → | 7/6/8 |
| 11 | AG_DeepAR_q0.6 | AG | 8 | 20 | 5.9 | **29.4%** | 7 | 38% | → | 6/6/7 |
| 12 | xLSTM_h256_w10 | xLSTM | 8 | 20 | 5.9 | **29.4%** | 9 | 25% | → | 5/4/9 |
| 13 | DensityOpt_lstm_core20_cold5_25 | DensityOpt | 8 | 25 | 7.2 | **29.0%** | 10 | 38% | 📈 | 9/6/10 |
| 14 | DensityOpt_lstm_recent10_core20_cold5_25 | DensityOpt | 8 | 25 | 7.2 | **29.0%** | 10 | 38% | 📈 | 9/6/10 |
| 15 | DensityOpt_joint_core20_cold5_25 | DensityOpt | 8 | 25 | 7.2 | **29.0%** | 9 | 38% | → | 9/6/9 |
| 16 | DensityOpt_lstm_vote25_replace5_cold | DensityOpt | 8 | 25 | 7.2 | **29.0%** | 10 | 38% | 📈 | 9/6/10 |
| 17 | AG_Chronos2SmallFineTuned_q0.1 | AG | 8 | 20 | 5.8 | **28.7%** | 7 | 50% | → | 4/6/7 |
| 18 | AG_ChronosWithRegressor[bolt_small]_q0.6 | AG | 8 | 20 | 5.8 | **28.7%** | 9 | 25% | → | 5/5/9 |
| 19 | AG_DynamicOptimizedTheta_q0.2 | AG | 8 | 20 | 5.8 | **28.7%** | 8 | 12% | → | 5/8/6 |
| 20 | AG_AutoETS_q0.2 | AG | 8 | 20 | 5.8 | **28.7%** | 8 | 12% | → | 5/8/6 |
| 21 | LSTM_cov_h128_w40 | LSTM | 8 | 20 | 5.8 | **28.7%** | 7 | 38% | → | 6/4/7 |
| 22 | AG_TemporalFusionTransformer_q0.6 | AG | 8 | 20 | 5.6 | **28.1%** | 10 | 12% | 📈 | 5/5/10 |
| 23 | AG_Chronos2_q0.8 | AG | 8 | 20 | 5.6 | **28.1%** | 9 | 38% | 📈 | 8/9/4 |
| 24 | AG_DynamicOptimizedTheta_q0.7 | AG | 8 | 20 | 5.6 | **28.1%** | 8 | 38% | → | 5/5/7 |
| 25 | AG_AutoETS_q0.7 | AG | 8 | 20 | 5.6 | **28.1%** | 8 | 38% | → | 5/5/7 |
| 26 | LSTM_h128_w8 | LSTM | 8 | 20 | 5.6 | **28.1%** | 8 | 38% | 📉 | 6/2/7 |
| 27 | xLSTM_h64_w15 | xLSTM | 8 | 20 | 5.6 | **28.1%** | 9 | 25% | 📉 | 6/3/4 |
| 28 | xLSTM_h128_w5 | xLSTM | 8 | 20 | 5.6 | **28.1%** | 7 | 38% | 📉 | 6/2/5 |
| 29 | LSTM_cov_h64_w5 | LSTM | 8 | 20 | 5.6 | **28.1%** | 7 | 25% | → | 6/4/7 |
| 30 | LSTM_cov_h128_w5 | LSTM | 8 | 20 | 5.6 | **28.1%** | 9 | 25% | → | 7/4/6 |

## 📊 各类别最佳方法

- **AG**: AG_ChronosWithRegressor[bolt_small]_q0.3 — 32.5% (均6.5/20, max=8, 趋势↑)
- **LSTM**: LSTM_cov_h128_w40 — 28.7% (均5.8/20, max=7, 趋势→)
- **LSTM**: LSTM_cov_h128_w40 — 28.7% (均5.8/20, max=7, 趋势→)
- **xLSTM**: xLSTM_cov_h96_w20cov — 31.2% (均6.2/20, max=8, 趋势↓)
- **Sparse**: Sparse_NPTS_s40 — 21.2% (均4.2/20, max=6, 趋势↓)
- **NF**: NF_DeepAR_Bernoulli — 21.2% (均4.2/20, max=6, 趋势→)
- **DensityOpt**: DensityOpt_lstm_h256w50_core15_cold5 — 31.9% (均6.4/20, max=8, 趋势→)
- **E97**: E97_ranked_seeds — 0.0% (均0.0/6, max=0, 趋势→)

## ⚠️ 长期低命中方法 (命中率<22%, 低于随机)

| 方法 | 命中率 | 天数 | 建议 |
|------|--------|------|------|
| DensityOpt_sparse_all_vote_25 | 20.5% | 8 | 考虑排除 |
| DensityOpt_blend_blk3_lstm_only_22 | 20.4% | 8 | 考虑排除 |
| xLSTM_cov_h64_w20cov | 20.0% | 8 | 考虑排除 |
| Sparse_Theta_s40 | 20.0% | 8 | 考虑排除 |
| Sparse_NPTS_s20 | 20.0% | 8 | 考虑排除 |
| NF_PatchTST_MAE | 19.4% | 8 | 考虑排除 |
| DensityOpt_recency_d095_pure_20 | 19.4% | 8 | 考虑排除 |
| AG_TemporalFusionTransformer_qmean | 18.8% | 8 | 考虑排除 |
| AG_TemporalFusionTransformer_q0.5 | 18.8% | 8 | 考虑排除 |
| AG_SeasonalNaive_q0.8 | 18.8% | 8 | 考虑排除 |
| Sparse_Theta_s20 | 18.8% | 8 | 考虑排除 |
| Sparse_ETS_s20 | 18.8% | 8 | 考虑排除 |
| AG_RecursiveTabular_q0.1 | 18.1% | 8 | 考虑排除 |
| AG_SeasonalNaive_q0.1 | 15.6% | 8 | 考虑排除 |
| E97_ranked_seeds | 0.0% | 8 | 考虑排除 |

## 🔗 组合建议

以下方法命中率高且来自不同类别，适合组合使用:

- **AG_ChronosWithRegressor[bolt_small]_q0.3** (AG) — 32.5%
- **DensityOpt_lstm_h256w50_core15_cold5** (DensityOpt) — 31.9%
- **xLSTM_cov_h96_w20cov** (xLSTM) — 31.2%
- **LSTM_cov_h128_w40** (LSTM) — 28.7%

## 📐 Sharpe稳定性 Top-10 (均值高+波动小)

| # | 方法 | Sharpe | 均值 | 标准差 |
|---|------|--------|------|--------|
| 1 | AG_ChronosWithRegressor[bolt_small]_q0.3 | 0.2944 | 32.5% | 6.1% |
| 2 | DensityOpt_lstm_h256w50_core15_cold5 | 0.2883 | 31.9% | 6.1% |
| 3 | DensityOpt_lstm_core15_cold5_vote20 | 0.2853 | 31.2% | 5.4% |
| 4 | DensityOpt_lstm_core17_cold5_22 | 0.2822 | 31.8% | 7.2% |
| 5 | DensityOpt_lstm_recent10_core17_cold5_22 | 0.2822 | 31.8% | 7.2% |
| 6 | xLSTM_cov_h96_w20cov | 0.2755 | 31.2% | 7.4% |
| 7 | AG_DeepAR_q0.3 | 0.2722 | 30.6% | 6.8% |
| 8 | DensityOpt_joint_core17_cold5_22 | 0.2633 | 29.5% | 6.4% |
| 9 | AG_DynamicOptimizedTheta_q0.2 | 0.2633 | 28.7% | 4.8% |
| 10 | AG_AutoETS_q0.2 | 0.2633 | 28.7% | 4.8% |

> Sharpe = 均值 - 0.5×标准差. 越高=越稳定可靠.

## 🔄 反转效应 (前一天Top→第二天平均回落20pp)


**今日回避** (昨天≥35%命中, 今天大概率回落):
- ~~AG_TemporalFusionTransformer_q0.6~~ (昨50%)
- ~~AG_ChronosWithRegressor[bolt_small]_q0.6~~ (昨45%)
- ~~AG_RecursiveTabular_q0.4~~ (昨45%)
- ~~xLSTM_h256_w10~~ (昨45%)
- ~~xLSTM_h256_w12~~ (昨45%)
- ~~xLSTM_h256_w20~~ (昨45%)
- ~~DensityOpt_lstm_core20_cold5_cw60_25~~ (昨44%)
- ~~DensityOpt_lstm_core17_cold5_22~~ (昨41%)