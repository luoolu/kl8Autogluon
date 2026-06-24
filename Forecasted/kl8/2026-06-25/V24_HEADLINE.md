<!-- ELITE-HEADLINE-BEGIN -->
# 🎯 KL8 v2.4 头版推荐 — 2026-06-25

**方法**: LSTM 7-池 consensus + top5_vote20 + 多池实证回测  
**回测**: 29 天 walk-forward (2026-05-27 ~ 2026-06-24)  
**核心发现**: v2.3 anti-overfit 不再作为默认 (已落盘样本 n=29, mean 5.48, ≥10=0)  
**新策略**: 不过滤, 直接 LSTM 多池硬投票, mean **5.21/20**

## ⭐ 池 A — 主推 (LSTM 7-池 consensus, 20 号)

```
[02, 05, 07, 09, 12, 15, 21, 27, 32, 34, 50, 52, 53, 54, 56, 59, 63, 64, 71, 73]
```

### 各号被多少 LSTM 池推荐

| 号 | 票数/7 | 来源 |
|---:|:---:|---|
| **02** | 7/7 | top3·v20, top5·v20, h256·or·w50·v20, h256·512·or·w15·50·v20, lstm·core15·cold5·v20, joint·lstm·xlstm·all·v20, lstm·h256w50·core15·cold5 |
| **09** | 7/7 | top3·v20, top5·v20, h256·or·w50·v20, h256·512·or·w15·50·v20, lstm·core15·cold5·v20, joint·lstm·xlstm·all·v20, lstm·h256w50·core15·cold5 |
| **12** | 7/7 | top3·v20, top5·v20, h256·or·w50·v20, h256·512·or·w15·50·v20, lstm·core15·cold5·v20, joint·lstm·xlstm·all·v20, lstm·h256w50·core15·cold5 |
| **15** | 7/7 | top3·v20, top5·v20, h256·or·w50·v20, h256·512·or·w15·50·v20, lstm·core15·cold5·v20, joint·lstm·xlstm·all·v20, lstm·h256w50·core15·cold5 |
| **27** | 7/7 | top3·v20, top5·v20, h256·or·w50·v20, h256·512·or·w15·50·v20, lstm·core15·cold5·v20, joint·lstm·xlstm·all·v20, lstm·h256w50·core15·cold5 |
| **34** | 7/7 | top3·v20, top5·v20, h256·or·w50·v20, h256·512·or·w15·50·v20, lstm·core15·cold5·v20, joint·lstm·xlstm·all·v20, lstm·h256w50·core15·cold5 |
| **52** | 7/7 | top3·v20, top5·v20, h256·or·w50·v20, h256·512·or·w15·50·v20, lstm·core15·cold5·v20, joint·lstm·xlstm·all·v20, lstm·h256w50·core15·cold5 |
| **53** | 7/7 | top3·v20, top5·v20, h256·or·w50·v20, h256·512·or·w15·50·v20, lstm·core15·cold5·v20, joint·lstm·xlstm·all·v20, lstm·h256w50·core15·cold5 |
| **54** | 7/7 | top3·v20, top5·v20, h256·or·w50·v20, h256·512·or·w15·50·v20, lstm·core15·cold5·v20, joint·lstm·xlstm·all·v20, lstm·h256w50·core15·cold5 |
| **56** | 7/7 | top3·v20, top5·v20, h256·or·w50·v20, h256·512·or·w15·50·v20, lstm·core15·cold5·v20, joint·lstm·xlstm·all·v20, lstm·h256w50·core15·cold5 |
| **59** | 7/7 | top3·v20, top5·v20, h256·or·w50·v20, h256·512·or·w15·50·v20, lstm·core15·cold5·v20, joint·lstm·xlstm·all·v20, lstm·h256w50·core15·cold5 |
| **63** | 7/7 | top3·v20, top5·v20, h256·or·w50·v20, h256·512·or·w15·50·v20, lstm·core15·cold5·v20, joint·lstm·xlstm·all·v20, lstm·h256w50·core15·cold5 |
| **71** | 7/7 | top3·v20, top5·v20, h256·or·w50·v20, h256·512·or·w15·50·v20, lstm·core15·cold5·v20, joint·lstm·xlstm·all·v20, lstm·h256w50·core15·cold5 |
| **07** | 6/7 | top3·v20, top5·v20, h256·or·w50·v20, h256·512·or·w15·50·v20, lstm·core15·cold5·v20, joint·lstm·xlstm·all·v20 |
| **05** | 5/7 | top3·v20, top5·v20, h256·or·w50·v20, h256·512·or·w15·50·v20, joint·lstm·xlstm·all·v20 |
| **21** | 5/7 | h256·or·w50·v20, h256·512·or·w15·50·v20, lstm·core15·cold5·v20, joint·lstm·xlstm·all·v20, lstm·h256w50·core15·cold5 |
| **50** | 5/7 | top3·v20, top5·v20, h256·or·w50·v20, h256·512·or·w15·50·v20, joint·lstm·xlstm·all·v20 |
| **73** | 5/7 | top3·v20, top5·v20, h256·or·w50·v20, h256·512·or·w15·50·v20, joint·lstm·xlstm·all·v20 |
| **32** | 4/7 | top3·v20, top5·v20, h256·or·w50·v20, h256·512·or·w15·50·v20 |
| **64** | 4/7 | h256·or·w50·v20, h256·512·or·w15·50·v20, joint·lstm·xlstm·all·v20, lstm·h256w50·core15·cold5 |

## 🛡️ 池 B — 对冲 (`top5_vote20`, 单池强基线 mean=5.21)

```
[02, 05, 07, 09, 12, 15, 27, 32, 34, 44, 50, 52, 53, 54, 56, 57, 59, 63, 71, 73]
```

## 🔒 池 C — 双池共识 A∩B (18 号)

```
[02, 05, 07, 09, 12, 15, 27, 32, 34, 50, 52, 53, 54, 56, 59, 63, 71, 73]
```

## 🌐 池 A∪B (22 号, 尾部覆盖)

```
[02, 05, 07, 09, 12, 15, 21, 27, 32, 34, 44, 50, 52, 53, 54, 56, 57, 59, 63, 64, 71, 73]
```

- **仅 A 推 (2)**: `[21, 64]`
- **仅 B 推 (2)**: `[44, 57]`

## 📊 29 天 walk-forward 回测 (2026-05-27 ~ 2026-06-24)

| 池 | size | mean | ≥8 | ≥9 | ≥10 | ≥11 | ≥12 | max |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **A (LSTM 7-池 consensus)** | 20 | **5.21** | 2 | 0 | 0 | 0 | **0** | 8 |
| **B (`top5_vote20`)** | 20 | 5.21 | 3 | 1 | 0 | 0 | 0 | 9 |
| C (A∩B 共识) | ~18 | 4.93 | 1 | 0 | 0 | 0 | 0 | 8 |
| **A∪B (并集)** | 22 | **5.48** | 4 | 1 | **0** | 0 | 0 | **9** |
| ⚠️ v2.3 池 A (anti-overfit) | 20 | 5.48 | 2 | 0 | 0 | 0 | 0 | 8 |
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
| `ag_lstm_core14_ag3_ov3_20` | 50.0% | 2.0 |
| `lstm_staple_b1_sel14_overdue2_16` | 50.0% | 2.0 |
| `cov3_sel17_20` | 50.0% | 2.0 |
| `lstm_staple_b3_sel15_overdue5_20` | 50.0% | 2.0 |
| `nf_all_vote_20` | 50.0% | 2.0 |
| `recency_top5_K14_20` | 50.0% | 2.0 |

## 🔬 原始信号源 Top-15 (诊断)

| 源 | Top-15 |
|---|---|
| LSTM vote | `[02, 12, 27, 63, 53, 71, 34, 56, 59, 52, 09, 05, 21, 07, 73]` |
| xLSTM vote | `[27, 51, 05, 02, 12, 63, 71, 34, 53, 08, 54, 03, 52, 30, 56]` |
| AG q0.5-0.8+mean | `[66, 38, 70, 74, 03, 58, 11, 14, 32, 40, 44, 62, 10, 23, 42]` |

## 💡 说明

- **v2.4 结论**: 默认禁用 v2.3 短窗 anti-overfit, 改用 LSTM 多池硬投票 consensus。
- **当前实证单号命中率约 26.0%**: P(≥12) 仍只有约 0.138%, 平均约 725 天 1 次。
- **执行建议**: 稳健单注用池 A 或池 B; 追尾部覆盖用 A∪B; 池 C 是高共识骨架但 size 较小。
- **不做的事**: 不再把 5-7 天短窗口过滤参数作为默认头版策略。

<!-- ELITE-HEADLINE-END -->
