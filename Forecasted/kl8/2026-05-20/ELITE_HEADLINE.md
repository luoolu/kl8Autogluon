<!-- ELITE-HEADLINE-BEGIN -->
# 🎯 KL8 v2.4 头版推荐 — 2026-05-20

**方法**: LSTM 7-池 consensus + top5_vote20 + 多池实证回测  
**回测**: 17 天 walk-forward (2026-05-03 ~ 2026-05-19)  
**核心发现**: v2.3 anti-overfit 不再作为默认 (已落盘样本 n=7, mean 4.57, ≥10=0)  
**新策略**: 不过滤, 直接 LSTM 多池硬投票, mean **5.53/20**

## ⭐ 池 A — 主推 (LSTM 7-池 consensus, 20 号)

```
[04, 08, 11, 15, 19, 23, 27, 31, 35, 39, 43, 46, 50, 54, 58, 62, 66, 69, 73, 77]
```

### 各号被多少 LSTM 池推荐

| 号 | 票数/7 | 来源 |
|---:|:---:|---|
| **04** | 7/7 | top3·v20, top5·v20, h256·or·w50·v20, h256·512·or·w15·50·v20, lstm·core15·cold5·v20, joint·lstm·xlstm·all·v20, lstm·h256w50·core15·cold5 |
| **08** | 7/7 | top3·v20, top5·v20, h256·or·w50·v20, h256·512·or·w15·50·v20, lstm·core15·cold5·v20, joint·lstm·xlstm·all·v20, lstm·h256w50·core15·cold5 |
| **11** | 7/7 | top3·v20, top5·v20, h256·or·w50·v20, h256·512·or·w15·50·v20, lstm·core15·cold5·v20, joint·lstm·xlstm·all·v20, lstm·h256w50·core15·cold5 |
| **15** | 7/7 | top3·v20, top5·v20, h256·or·w50·v20, h256·512·or·w15·50·v20, lstm·core15·cold5·v20, joint·lstm·xlstm·all·v20, lstm·h256w50·core15·cold5 |
| **19** | 7/7 | top3·v20, top5·v20, h256·or·w50·v20, h256·512·or·w15·50·v20, lstm·core15·cold5·v20, joint·lstm·xlstm·all·v20, lstm·h256w50·core15·cold5 |
| **23** | 7/7 | top3·v20, top5·v20, h256·or·w50·v20, h256·512·or·w15·50·v20, lstm·core15·cold5·v20, joint·lstm·xlstm·all·v20, lstm·h256w50·core15·cold5 |
| **27** | 7/7 | top3·v20, top5·v20, h256·or·w50·v20, h256·512·or·w15·50·v20, lstm·core15·cold5·v20, joint·lstm·xlstm·all·v20, lstm·h256w50·core15·cold5 |
| **31** | 7/7 | top3·v20, top5·v20, h256·or·w50·v20, h256·512·or·w15·50·v20, lstm·core15·cold5·v20, joint·lstm·xlstm·all·v20, lstm·h256w50·core15·cold5 |
| **50** | 7/7 | top3·v20, top5·v20, h256·or·w50·v20, h256·512·or·w15·50·v20, lstm·core15·cold5·v20, joint·lstm·xlstm·all·v20, lstm·h256w50·core15·cold5 |
| **54** | 7/7 | top3·v20, top5·v20, h256·or·w50·v20, h256·512·or·w15·50·v20, lstm·core15·cold5·v20, joint·lstm·xlstm·all·v20, lstm·h256w50·core15·cold5 |
| **58** | 7/7 | top3·v20, top5·v20, h256·or·w50·v20, h256·512·or·w15·50·v20, lstm·core15·cold5·v20, joint·lstm·xlstm·all·v20, lstm·h256w50·core15·cold5 |
| **69** | 7/7 | top3·v20, top5·v20, h256·or·w50·v20, h256·512·or·w15·50·v20, lstm·core15·cold5·v20, joint·lstm·xlstm·all·v20, lstm·h256w50·core15·cold5 |
| **73** | 7/7 | top3·v20, top5·v20, h256·or·w50·v20, h256·512·or·w15·50·v20, lstm·core15·cold5·v20, joint·lstm·xlstm·all·v20, lstm·h256w50·core15·cold5 |
| **77** | 7/7 | top3·v20, top5·v20, h256·or·w50·v20, h256·512·or·w15·50·v20, lstm·core15·cold5·v20, joint·lstm·xlstm·all·v20, lstm·h256w50·core15·cold5 |
| **62** | 6/7 | top5·v20, h256·or·w50·v20, h256·512·or·w15·50·v20, lstm·core15·cold5·v20, joint·lstm·xlstm·all·v20, lstm·h256w50·core15·cold5 |
| **35** | 5/7 | top3·v20, top5·v20, h256·or·w50·v20, h256·512·or·w15·50·v20, joint·lstm·xlstm·all·v20 |
| **39** | 5/7 | h256·or·w50·v20, h256·512·or·w15·50·v20, lstm·core15·cold5·v20, joint·lstm·xlstm·all·v20, lstm·h256w50·core15·cold5 |
| **66** | 5/7 | top3·v20, top5·v20, h256·or·w50·v20, h256·512·or·w15·50·v20, joint·lstm·xlstm·all·v20 |
| **43** | 3/7 | top3·v20, top5·v20, h256·512·or·w15·50·v20 |
| **46** | 3/7 | h256·or·w50·v20, h256·512·or·w15·50·v20, joint·lstm·xlstm·all·v20 |

## 🛡️ 池 B — 对冲 (`top5_vote20`, 单池强基线 mean=5.47)

```
[04, 08, 11, 15, 19, 23, 27, 31, 35, 38, 43, 47, 50, 54, 58, 62, 66, 69, 73, 77]
```

## 🔒 池 C — 双池共识 A∩B (18 号)

```
[04, 08, 11, 15, 19, 23, 27, 31, 35, 43, 50, 54, 58, 62, 66, 69, 73, 77]
```

## 🌐 池 A∪B (22 号, 尾部覆盖)

```
[04, 08, 11, 15, 19, 23, 27, 31, 35, 38, 39, 43, 46, 47, 50, 54, 58, 62, 66, 69, 73, 77]
```

- **仅 A 推 (2)**: `[39, 46]`
- **仅 B 推 (2)**: `[38, 47]`

## 📊 17 天 walk-forward 回测 (2026-05-03 ~ 2026-05-19)

| 池 | size | mean | ≥8 | ≥9 | ≥10 | ≥11 | ≥12 | max |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **A (LSTM 7-池 consensus)** | 20 | **5.53** | 3 | 2 | 1 | 1 | **1** | 12 |
| **B (`top5_vote20`)** | 20 | 5.47 | 2 | 2 | 2 | 0 | 0 | 10 |
| C (A∩B 共识) | ~18 | 4.71 | 2 | 2 | 1 | 0 | 0 | 10 |
| **A∪B (并集)** | 22 | **6.29** | 5 | 2 | **2** | 1 | 1 | **12** |
| ⚠️ v2.3 池 A (anti-overfit) | 20 | 4.57 | 0 | 0 | 0 | 0 | 0 | 6 |
| 随机基线 | 20 | 5.00 | 1.4 | 0.36 | 0.08 | 0.014 | 0.0017 | — |

## 🎯 命中 ≥12 的统计上限分析

| 单号命中率 q | E[X] | P(X≥10) | P(X≥11) | P(X≥12) | 平均 N 天 1 次 |
|:---:|:---:|:---:|:---:|:---:|:---:|
| 0.250 | 5.0 | 0.0139 | 0.0039 | **0.0009** | **1069** |
| 0.275 | 5.5 | 0.0270 | 0.0086 | **0.0023** | **433** |
| 0.300 | 6.0 | 0.0480 | 0.0171 | **0.0051** | **195** |
| 0.350 | 7.0 | 0.1218 | 0.0532 | **0.0196** | **51** |
| 0.400 | 8.0 | 0.2447 | 0.1275 | **0.0565** | **18** |
| 0.500 | 10.0 | 0.5881 | 0.4119 | **0.2517** | **4** |
| 0.600 | 12.0 | 0.8725 | 0.7553 | **0.5956** | **2** |

## 📜 支撑信号层 — Elite 策略 (历史曾 ≥50%)

| 策略 | 历史最大命中 | 权重 |
|---|---:|---:|
| `h256_512_or_w15_50_vote20` | 55.0% | 3.0 |
| `joint_lstm_xlstm_all_vote20` | 55.0% | 3.0 |
| `lstm_vote22_replace3_cold` | 54.5% | 2.5 |
| `lstm_vote25_replace5_cold` | 52.0% | 2.5 |
| `lstm_core20_cold5_cw60_25` | 52.0% | 2.5 |
| `lstm_core20_cold3_overdue2_25` | 52.0% | 2.5 |
| `lstm_core20_cold5_25` | 52.0% | 2.5 |
| `lstm_core22_cold3_25` | 52.0% | 2.5 |
| `lstm_recent10_core20_cold5_25` | 52.0% | 2.5 |
| `lstm_vote25_replace3_cold` | 52.0% | 2.5 |
| `recency_top5_K7_20` | 50.0% | 2.0 |
| `recency_top5_K7_22` | 50.0% | 2.0 |
| `recency_top3_K10_20` | 50.0% | 2.0 |
| `recency_top7_K7_20` | 50.0% | 2.0 |
| `top3_vote20` | 50.0% | 2.0 |
| `top5_vote20` | 50.0% | 2.0 |
| `lstm_core15_cold5_vote20` | 50.0% | 2.0 |
| `lstm_h256w50_core15_cold5` | 50.0% | 2.0 |
| `joint_core17_cold5_22` | 50.0% | 2.0 |
| `lstm_core17_cold5_22` | 50.0% | 2.0 |
| `lstm_recent10_core17_cold5_22` | 50.0% | 2.0 |
| `h256_or_w50_vote20` | 50.0% | 2.0 |
| `lstm_prec_filter20_22` | 50.0% | 2.0 |
| `ag_blk3_core14_ag2_16` | 50.0% | 2.0 |

## 🔬 原始信号源 Top-15 (诊断)

| 源 | Top-15 |
|---|---|
| LSTM vote | `[04, 19, 23, 27, 54, 58, 73, 77, 15, 62, 50, 39, 69, 08, 31]` |
| xLSTM vote | `[77, 04, 69, 62, 73, 08, 12, 42, 23, 19, 15, 65, 07, 34, 35]` |
| AG q0.5-0.8+mean | `[11, 04, 15, 46, 62, 66, 78, 31, 34, 67, 70, 79, 16, 42, 54]` |

## 💡 说明

- **v2.4 结论**: 默认禁用 v2.3 短窗 anti-overfit, 改用 LSTM 多池硬投票 consensus。
- **当前实证单号命中率约 27.6%**: P(≥12) 仍只有约 0.243%, 平均约 412 天 1 次。
- **执行建议**: 稳健单注用池 A 或池 B; 追尾部覆盖用 A∪B; 池 C 是高共识骨架但 size 较小。
- **不做的事**: 不再把 5-7 天短窗口过滤参数作为默认头版策略。

<!-- ELITE-HEADLINE-END -->
