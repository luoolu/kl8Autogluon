<!-- ELITE-HEADLINE-BEGIN -->
# 🎯 KL8 v2.4 头版推荐 — 2027-01-02

**方法**: LSTM 7-池 consensus + top5_vote20 + 多池实证回测  
**回测**: 212 天 walk-forward (2026-05-27 ~ 2027-01-01)  
**核心发现**: v2.3 anti-overfit 不再作为默认 (已落盘样本 n=212, mean 5.11, ≥10=1)  
**新策略**: 不过滤, 直接 LSTM 多池硬投票, mean **5.10/20**

## ⭐ 池 A — 主推 (LSTM 7-池 consensus, 20 号)

```
[02, 05, 07, 09, 12, 15, 16, 21, 27, 34, 41, 52, 53, 54, 56, 59, 63, 69, 71, 73]
```

### 各号被多少 LSTM 池推荐

| 号 | 票数/7 | 来源 |
|---:|:---:|---|
| **02** | 7/7 | top3·v20, top5·v20, h256·or·w50·v20, h256·512·or·w15·50·v20, lstm·core15·cold5·v20, joint·lstm·xlstm·all·v20, lstm·h256w50·core15·cold5 |
| **07** | 7/7 | top3·v20, top5·v20, h256·or·w50·v20, h256·512·or·w15·50·v20, lstm·core15·cold5·v20, joint·lstm·xlstm·all·v20, lstm·h256w50·core15·cold5 |
| **09** | 7/7 | top3·v20, top5·v20, h256·or·w50·v20, h256·512·or·w15·50·v20, lstm·core15·cold5·v20, joint·lstm·xlstm·all·v20, lstm·h256w50·core15·cold5 |
| **12** | 7/7 | top3·v20, top5·v20, h256·or·w50·v20, h256·512·or·w15·50·v20, lstm·core15·cold5·v20, joint·lstm·xlstm·all·v20, lstm·h256w50·core15·cold5 |
| **15** | 7/7 | top3·v20, top5·v20, h256·or·w50·v20, h256·512·or·w15·50·v20, lstm·core15·cold5·v20, joint·lstm·xlstm·all·v20, lstm·h256w50·core15·cold5 |
| **27** | 7/7 | top3·v20, top5·v20, h256·or·w50·v20, h256·512·or·w15·50·v20, lstm·core15·cold5·v20, joint·lstm·xlstm·all·v20, lstm·h256w50·core15·cold5 |
| **34** | 7/7 | top3·v20, top5·v20, h256·or·w50·v20, h256·512·or·w15·50·v20, lstm·core15·cold5·v20, joint·lstm·xlstm·all·v20, lstm·h256w50·core15·cold5 |
| **52** | 7/7 | top3·v20, top5·v20, h256·or·w50·v20, h256·512·or·w15·50·v20, lstm·core15·cold5·v20, joint·lstm·xlstm·all·v20, lstm·h256w50·core15·cold5 |
| **53** | 7/7 | top3·v20, top5·v20, h256·or·w50·v20, h256·512·or·w15·50·v20, lstm·core15·cold5·v20, joint·lstm·xlstm·all·v20, lstm·h256w50·core15·cold5 |
| **54** | 7/7 | top3·v20, top5·v20, h256·or·w50·v20, h256·512·or·w15·50·v20, lstm·core15·cold5·v20, joint·lstm·xlstm·all·v20, lstm·h256w50·core15·cold5 |
| **59** | 7/7 | top3·v20, top5·v20, h256·or·w50·v20, h256·512·or·w15·50·v20, lstm·core15·cold5·v20, joint·lstm·xlstm·all·v20, lstm·h256w50·core15·cold5 |
| **63** | 7/7 | top3·v20, top5·v20, h256·or·w50·v20, h256·512·or·w15·50·v20, lstm·core15·cold5·v20, joint·lstm·xlstm·all·v20, lstm·h256w50·core15·cold5 |
| **69** | 7/7 | top3·v20, top5·v20, h256·or·w50·v20, h256·512·or·w15·50·v20, lstm·core15·cold5·v20, joint·lstm·xlstm·all·v20, lstm·h256w50·core15·cold5 |
| **71** | 7/7 | top3·v20, top5·v20, h256·or·w50·v20, h256·512·or·w15·50·v20, lstm·core15·cold5·v20, joint·lstm·xlstm·all·v20, lstm·h256w50·core15·cold5 |
| **73** | 7/7 | top3·v20, top5·v20, h256·or·w50·v20, h256·512·or·w15·50·v20, lstm·core15·cold5·v20, joint·lstm·xlstm·all·v20, lstm·h256w50·core15·cold5 |
| **05** | 5/7 | top3·v20, top5·v20, h256·or·w50·v20, h256·512·or·w15·50·v20, joint·lstm·xlstm·all·v20 |
| **41** | 5/7 | h256·or·w50·v20, h256·512·or·w15·50·v20, lstm·core15·cold5·v20, joint·lstm·xlstm·all·v20, lstm·h256w50·core15·cold5 |
| **56** | 5/7 | top3·v20, top5·v20, h256·or·w50·v20, h256·512·or·w15·50·v20, joint·lstm·xlstm·all·v20 |
| **16** | 4/7 | top3·v20, h256·or·w50·v20, h256·512·or·w15·50·v20, joint·lstm·xlstm·all·v20 |
| **21** | 3/7 | h256·or·w50·v20, h256·512·or·w15·50·v20, joint·lstm·xlstm·all·v20 |

## 🛡️ 池 B — 对冲 (`top5_vote20`, 单池强基线 mean=5.14)

```
[02, 05, 07, 09, 12, 15, 27, 32, 34, 50, 52, 53, 54, 56, 59, 63, 64, 69, 71, 73]
```

## 🔒 池 C — 双池共识 A∩B (17 号)

```
[02, 05, 07, 09, 12, 15, 27, 34, 52, 53, 54, 56, 59, 63, 69, 71, 73]
```

## 🌐 池 A∪B (23 号, 尾部覆盖)

```
[02, 05, 07, 09, 12, 15, 16, 21, 27, 32, 34, 41, 50, 52, 53, 54, 56, 59, 63, 64, 69, 71, 73]
```

- **仅 A 推 (3)**: `[16, 21, 41]`
- **仅 B 推 (3)**: `[32, 50, 64]`

## 📊 212 天 walk-forward 回测 (2026-05-27 ~ 2027-01-01)

| 池 | size | mean | ≥8 | ≥9 | ≥10 | ≥11 | ≥12 | max |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **A (LSTM 7-池 consensus)** | 20 | **5.10** | 15 | 8 | 1 | 0 | **0** | 10 |
| **B (`top5_vote20`)** | 20 | 5.14 | 16 | 7 | 2 | 0 | 0 | 10 |
| C (A∩B 共识) | ~17 | 4.87 | 11 | 6 | 0 | 0 | 0 | 9 |
| **A∪B (并集)** | 23 | **5.37** | 23 | 11 | **2** | 1 | 0 | **11** |
| ⚠️ v2.3 池 A (anti-overfit) | 20 | 5.11 | 20 | 1 | 1 | 0 | 0 | 10 |
| 随机基线 (n=212 天期望) | 20 | 5.00 | 15.03 | 4.46 | 1.01 | 0.17 | 0.021 | — |

## 🎯 命中 ≥12 的统计上限分析

| 单号命中率 q | E[X] | P(X≥10) | P(X≥11) | P(X≥12) | 平均 N 天 1 次 |
|:---:|:---:|:---:|:---:|:---:|:---:|
| 0.250 | 5.0 | 0.0047 | 0.0008 | **0.0001** | **9979** |
| 0.275 | 5.5 | 0.0270 | 0.0086 | **0.0023** | **433** |
| 0.300 | 6.0 | 0.0480 | 0.0171 | **0.0051** | **195** |
| 0.350 | 7.0 | 0.1218 | 0.0532 | **0.0196** | **51** |
| 0.400 | 8.0 | 0.2447 | 0.1275 | **0.0565** | **18** |
| 0.500 | 10.0 | 0.5881 | 0.4119 | **0.2517** | **4** |
| 0.600 | 12.0 | 0.8725 | 0.7553 | **0.5956** | **2** |

## 📜 历史单日曾 ≥50% 的策略 (事后筛选, 不代表稳定性)

| 策略 | 历史最大命中 | 权重 |
|---|---:|---:|
| `lstm_blk3_sel15_overdue3_18` | 55.6% | 3.0 |
| `meta_K20_decay03_20` | 55.0% | 3.0 |
| `lstm_staple_b1_sel15_overdue5_20` | 55.0% | 3.0 |
| `lstm_staple_b15_sel15_overdue5_20` | 55.0% | 3.0 |
| `lstm_staple_b2_sel15_overdue5_20` | 55.0% | 3.0 |
| `meta2_K10_top4_decay08_mean_20` | 55.0% | 3.0 |
| `zone24_meta2_K10_top4_decay08_mean_20` | 55.0% | 3.0 |
| `lstm_blk3_sel15_overdue5_20` | 55.0% | 3.0 |
| `cov3_sel17_20` | 55.0% | 3.0 |
| `lstm_blk4_sel15_overdue5_20` | 55.0% | 3.0 |
| `lstm_blk5_sel15_overdue5_20` | 55.0% | 3.0 |
| `lstm_staple_b3_sel15_overdue5_20` | 55.0% | 3.0 |
| `meta_K14_decay03_20` | 55.0% | 3.0 |
| `meta_K10_decay03_20` | 55.0% | 3.0 |
| `zone24_meta_K14_decay03_20` | 55.0% | 3.0 |
| `zone24_meta_K20_decay03_20` | 55.0% | 3.0 |
| `nf_all_vote_20` | 55.0% | 3.0 |
| `meta_K7_mean_22` | 54.5% | 2.5 |
| `lstm_staple_b075_sel15_overdue7_22` | 54.5% | 2.5 |
| `lstm_blk5_sel15_overdue7_22` | 54.5% | 2.5 |
| `ag_lstm_core14_ag3_ov3_20` | 50.0% | 2.0 |
| `lstm_staple_b1_sel14_overdue2_16` | 50.0% | 2.0 |
| `ag_lstm_beta10_sel17_ov3_20` | 50.0% | 2.0 |
| `lstm_staple_b1_sel17_overdue3_20` | 50.0% | 2.0 |
| `lstm_staple_b1_sel16_overdue4_20` | 50.0% | 2.0 |
| `ag_lstm_beta05_sel17_ov3_20` | 50.0% | 2.0 |
| `ag_lstm_beta20_sel17_ov3_20` | 50.0% | 2.0 |
| `ag_weighted_a03b20_sel17_ov3_20` | 50.0% | 2.0 |
| `ag_weighted_a05b15_sel17_ov3_20` | 50.0% | 2.0 |
| `lstm_sel15_overdue5_20` | 50.0% | 2.0 |
| `lstm_staple_b15_sel16_overdue4_20` | 50.0% | 2.0 |
| `lstm_staple_b15_sel17_overdue3_20` | 50.0% | 2.0 |
| `lstm_staple_b1_sel14_overdue6_20` | 50.0% | 2.0 |
| `meta2_K10_top10_meanScore_20` | 50.0% | 2.0 |
| `meta_ens_K7_top3_20` | 50.0% | 2.0 |
| `lstm_staple_b1_sel16_overdue2_18` | 50.0% | 2.0 |
| `ag_blk3_core14_ag2_16` | 50.0% | 2.0 |
| `lstm_blk3_sel14_overdue2_16` | 50.0% | 2.0 |
| `ag_blk5_core15_ag4_ov3_22` | 50.0% | 2.0 |
| `lstm_blk5_lb30_sel15_overdue7_22` | 50.0% | 2.0 |
| `lstm_blk8_sel15_overdue7_22` | 50.0% | 2.0 |
| `ag_w_blk3_a05b15_sel15_ov5_20` | 50.0% | 2.0 |
| `cov2_blk3_sel13_ov2_20` | 50.0% | 2.0 |
| `cov2_sel18_20` | 50.0% | 2.0 |
| `cov3_blk3_sel12_ov2_20` | 50.0% | 2.0 |
| `lstm_blk8_sel15_overdue5_20` | 50.0% | 2.0 |
| `triple_eq_sel17_ov3_20` | 50.0% | 2.0 |
| `lstm_blk3_sel16_overdue2_18` | 50.0% | 2.0 |
| `ag_w_blk3_a05b15_sel17_ov5_22` | 50.0% | 2.0 |
| `cov3_blk3_sel14_ov2_22` | 50.0% | 2.0 |
| `meta_regime_ag_20` | 50.0% | 2.0 |
| `meta_K14_jackpot_20` | 50.0% | 2.0 |
| `lstm_h256w50_core15_cold5` | 50.0% | 2.0 |
| `lstm_core17_overdue5_22` | 50.0% | 2.0 |
| `recency_top5_K14_20` | 50.0% | 2.0 |
| `lstm_core15_nf5_20` | 50.0% | 2.0 |
| `lstm_core15_npts5_20` | 50.0% | 2.0 |
| `lstm_core17_npts3_20` | 50.0% | 2.0 |
| `lstm_core17_npts5_22` | 50.0% | 2.0 |
| `recency_top3_K10_20` | 50.0% | 2.0 |

## 🔬 原始信号源 Top-15 (诊断)

| 源 | Top-15 |
|---|---|
| LSTM vote | `[12, 27, 02, 53, 71, 15, 63, 73, 34, 09, 07, 52, 05, 54, 16]` |
| xLSTM vote | `[71, 12, 27, 15, 34, 10, 25, 54, 05, 53, 63, 02, 16, 59, 74]` |
| AG q0.5-0.8+mean | `[27, 24, 60, 79, 64, 80, 22, 38, 61, 66, 18, 28, 74, 77, 11]` |

## 💡 说明

- **v2.4 结论**: 默认禁用 v2.3 短窗 anti-overfit, 改用 LSTM 多池硬投票 consensus。
- **P(≥12) 精确值**: 任意 20 号池在 80 选 20 的均匀开奖下 P(≥12) = 0.0100% (超几何), 平均约 9979 期 1 次, 与选号方式无关。
- **执行建议**: 稳健单注用池 A 或池 B; 追尾部覆盖用 A∪B; 池 C 是高共识骨架但 size 较小。
- **不做的事**: 不再把 5-7 天短窗口过滤参数作为默认头版策略。

<!-- ELITE-HEADLINE-END -->
