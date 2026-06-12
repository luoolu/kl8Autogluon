# 方法命中率统计 — 2026-05-27

**评估天数**: 7 | **方法总数**: 488 | **基线**: 25%

---

## ⚡ 今日提醒

- **🏆 7个方法命中率>30%**
  - AG_DeepAR_q0.3, xLSTM_cov_h96_w20cov, AG_ChronosWithRegressor[bolt_small]_q0.3, DensityOpt_lstm_h256w50_core15_cold5, DensityOpt_lstm_core15_cold5_vote20
- **📈 16个方法近期上升趋势**
  - AG_DynamicOptimizedTheta_q0.1, AG_AutoETS_q0.1, AG_DeepAR_q0.2, DensityOpt_cov5_blk3_sel12_ov2_22, AG_Chronos2_q0.6
- **📉 11个方法近期下降**
  - xLSTM_cov_h96_w20cov, xLSTM_h64_w15, AG_TemporalFusionTransformer_q0.2, AG_DeepAR_q0.4, xLSTM_h64_w40
- **⭐ 3个方法≥50%天命中率>35%**
  - AG_DeepAR_q0.3, xLSTM_cov_h96_w20cov, xLSTM_h64_w5

## 🏆 命中率 Top-30

| # | 方法 | 类别 | 天数 | 池大小 | 均命中 | 命中率 | 最高 | 高命中天% | 趋势 | 近期 |
|---|------|------|------|--------|--------|--------|------|-----------|------|------|
| 1 | AG_DeepAR_q0.3 | AG | 7 | 20 | 6.4 | **32.1%** | 8 | 57% | → | 7/8/4 |
| 2 | xLSTM_cov_h96_w20cov | xLSTM | 7 | 20 | 6.4 | **32.1%** | 8 | 71% | 📉 | 7/6/3 |
| 3 | AG_ChronosWithRegressor[bolt_small]_q0.3 | AG | 7 | 20 | 6.3 | **31.4%** | 8 | 43% | → | 6/7/7 |
| 4 | DensityOpt_lstm_h256w50_core15_cold5 | DensityOpt | 7 | 20 | 6.3 | **31.4%** | 8 | 43% | 📈 | 8/7/6 |
| 5 | DensityOpt_lstm_core15_cold5_vote20 | DensityOpt | 7 | 20 | 6.1 | **30.7%** | 8 | 43% | → | 7/7/6 |
| 6 | DensityOpt_lstm_core17_cold5_22 | DensityOpt | 7 | 22 | 6.7 | **30.5%** | 9 | 43% | → | 8/8/6 |
| 7 | DensityOpt_lstm_recent10_core17_cold5_22 | DensityOpt | 7 | 22 | 6.7 | **30.5%** | 9 | 43% | → | 8/8/6 |
| 8 | AG_Chronos2_q0.8 | AG | 7 | 20 | 5.9 | **29.3%** | 9 | 43% | 📈 | 3/8/9 |
| 9 | xLSTM_h64_w15 | xLSTM | 7 | 20 | 5.9 | **29.3%** | 9 | 29% | 📉 | 5/6/3 |
| 10 | AG_ChronosWithRegressor[bolt_small]_q0.2 | AG | 7 | 20 | 5.7 | **28.6%** | 9 | 14% | → | 5/5/6 |
| 11 | AG_DeepAR_q0.6 | AG | 7 | 20 | 5.7 | **28.6%** | 7 | 29% | → | 5/6/6 |
| 12 | AG_DynamicOptimizedTheta_q0.2 | AG | 7 | 20 | 5.7 | **28.6%** | 8 | 14% | 📈 | 6/5/8 |
| 13 | AG_AutoETS_q0.2 | AG | 7 | 20 | 5.7 | **28.6%** | 8 | 14% | 📈 | 6/5/8 |
| 14 | xLSTM_h64_w5 | xLSTM | 7 | 20 | 5.7 | **28.6%** | 8 | 57% | 📈 | 8/7/4 |
| 15 | xLSTM_h64_w60 | xLSTM | 7 | 20 | 5.7 | **28.6%** | 10 | 43% | 📈 | 10/6/3 |
| 16 | xLSTM_h128_w5 | xLSTM | 7 | 20 | 5.7 | **28.6%** | 7 | 43% | 📉 | 7/6/2 |
| 17 | xLSTM_h128_w20 | xLSTM | 7 | 20 | 5.7 | **28.6%** | 9 | 29% | → | 7/5/4 |
| 18 | DensityOpt_joint_core17_cold5_22 | DensityOpt | 7 | 22 | 6.3 | **28.6%** | 9 | 14% | → | 7/7/6 |
| 19 | DensityOpt_lstm_blk5_sel15_overdue7_22 | DensityOpt | 7 | 22 | 6.3 | **28.6%** | 9 | 14% | → | 7/6/7 |
| 20 | DensityOpt_joint_core20_cold5_25 | DensityOpt | 7 | 25 | 7.0 | **28.0%** | 9 | 29% | → | 8/9/6 |
| 21 | DensityOpt_lstm_blk6_sel18_overdue7_25 | DensityOpt | 7 | 25 | 7.0 | **28.0%** | 9 | 14% | → | 7/7/7 |
| 22 | DensityOpt_lstm_blk8_sel15_overdue7_22 | DensityOpt | 7 | 22 | 6.1 | **27.9%** | 9 | 14% | → | 6/5/6 |
| 23 | AG_TemporalFusionTransformer_q0.2 | AG | 7 | 20 | 5.6 | **27.9%** | 9 | 29% | 📉 | 2/6/3 |
| 24 | AG_Chronos2SmallFineTuned_q0.1 | AG | 7 | 20 | 5.6 | **27.9%** | 7 | 43% | → | 5/4/6 |
| 25 | AG_Chronos2SmallFineTuned_q0.9 | AG | 7 | 20 | 5.6 | **27.9%** | 8 | 43% | → | 7/6/3 |
| 26 | AG_DynamicOptimizedTheta_q0.1 | AG | 7 | 20 | 5.6 | **27.9%** | 8 | 43% | 📈 | 5/8/8 |
| 27 | AG_AutoETS_q0.1 | AG | 7 | 20 | 5.6 | **27.9%** | 8 | 43% | 📈 | 5/8/8 |
| 28 | LSTM_h256_w8 | LSTM | 7 | 20 | 5.6 | **27.9%** | 8 | 29% | → | 7/4/4 |
| 29 | xLSTM_h128_w15 | xLSTM | 7 | 20 | 5.6 | **27.9%** | 7 | 43% | → | 7/7/4 |
| 30 | LSTM_cov_h128_w5 | LSTM | 7 | 20 | 5.6 | **27.9%** | 9 | 29% | → | 5/7/4 |

## 📊 各类别最佳方法

- **AG**: AG_DeepAR_q0.3 — 32.1% (均6.4/20, max=8, 趋势→)
- **LSTM**: LSTM_h256_w8 — 27.9% (均5.6/20, max=8, 趋势↓)
- **LSTM**: LSTM_h256_w8 — 27.9% (均5.6/20, max=8, 趋势↓)
- **xLSTM**: xLSTM_cov_h96_w20cov — 32.1% (均6.4/20, max=8, 趋势↓)
- **Sparse**: Sparse_NPTS_s40 — 22.9% (均4.6/20, max=6, 趋势↑)
- **NF**: NF_DeepAR_Bernoulli — 20.7% (均4.1/20, max=6, 趋势↓)
- **DensityOpt**: DensityOpt_lstm_h256w50_core15_cold5 — 31.4% (均6.3/20, max=8, 趋势↑)
- **E97**: E97_ranked_seeds — 0.0% (均0.0/6, max=0, 趋势→)

## ⚠️ 长期低命中方法 (命中率<22%, 低于随机)

| 方法 | 命中率 | 天数 | 建议 |
|------|--------|------|------|
| AG_RecursiveTabular_q0.2 | 20.0% | 7 | 考虑排除 |
| xLSTM_cov_h128_w20cov | 20.0% | 7 | 考虑排除 |
| NF_PatchTST_MAE | 20.0% | 7 | 考虑排除 |
| DensityOpt_recency_d095_pure_20 | 20.0% | 7 | 考虑排除 |
| AG_TemporalFusionTransformer_qmean | 19.3% | 7 | 考虑排除 |
| AG_TemporalFusionTransformer_q0.5 | 19.3% | 7 | 考虑排除 |
| xLSTM_cov_h64_w15cov | 19.3% | 7 | 考虑排除 |
| xLSTM_cov_h64_w20cov | 19.3% | 7 | 考虑排除 |
| Sparse_Theta_s20 | 19.3% | 7 | 考虑排除 |
| Sparse_ETS_s20 | 19.3% | 7 | 考虑排除 |
| AG_DirectTabular_q0.9 | 18.6% | 7 | 考虑排除 |
| AG_SeasonalNaive_q0.8 | 18.6% | 7 | 考虑排除 |
| AG_RecursiveTabular_q0.1 | 16.4% | 7 | 考虑排除 |
| AG_SeasonalNaive_q0.1 | 15.0% | 7 | 考虑排除 |
| E97_ranked_seeds | 0.0% | 7 | 考虑排除 |

## 🔗 组合建议

以下方法命中率高且来自不同类别，适合组合使用:

- **AG_DeepAR_q0.3** (AG) — 32.1%
- **xLSTM_cov_h96_w20cov** (xLSTM) — 32.1%
- **DensityOpt_lstm_h256w50_core15_cold5** (DensityOpt) — 31.4%
- **LSTM_h256_w8** (LSTM) — 27.9%