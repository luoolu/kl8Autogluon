<!-- ELITE-HEADLINE-BEGIN -->
# 🎯 KL8 v2.4 头版推荐 — 2026-06-23

**方法**: LSTM 7-池 consensus + top5_vote20 + 多池实证回测  
**回测**: 27 天 walk-forward (2026-05-27 ~ 2026-06-22)  
**核心发现**: v2.3 anti-overfit 不再作为默认 (已落盘样本 n=27, mean 5.56, ≥10=0)  
**新策略**: 不过滤, 直接 LSTM 多池硬投票, mean **5.26/20**

## ⭐ 池 A — 主推 (LSTM 7-池 consensus, 20 号)

```
[02, 05, 07, 09, 12, 15, 21, 25, 27, 34, 52, 53, 54, 56, 59, 63, 64, 69, 71, 73]
```

### 各号被多少 LSTM 池推荐

| 号 | 票数/7 | 来源 |
|---:|:---:|---|
| **02** | 7/7 | top3·v20, top5·v20, h256·or·w50·v20, h256·512·or·w15·50·v20, lstm·core15·cold5·v20, joint·lstm·xlstm·all·v20, lstm·h256w50·core15·cold5 |
| **05** | 7/7 | top3·v20, top5·v20, h256·or·w50·v20, h256·512·or·w15·50·v20, lstm·core15·cold5·v20, joint·lstm·xlstm·all·v20, lstm·h256w50·core15·cold5 |
| **07** | 7/7 | top3·v20, top5·v20, h256·or·w50·v20, h256·512·or·w15·50·v20, lstm·core15·cold5·v20, joint·lstm·xlstm·all·v20, lstm·h256w50·core15·cold5 |
| **09** | 7/7 | top3·v20, top5·v20, h256·or·w50·v20, h256·512·or·w15·50·v20, lstm·core15·cold5·v20, joint·lstm·xlstm·all·v20, lstm·h256w50·core15·cold5 |
| **12** | 7/7 | top3·v20, top5·v20, h256·or·w50·v20, h256·512·or·w15·50·v20, lstm·core15·cold5·v20, joint·lstm·xlstm·all·v20, lstm·h256w50·core15·cold5 |
| **15** | 7/7 | top3·v20, top5·v20, h256·or·w50·v20, h256·512·or·w15·50·v20, lstm·core15·cold5·v20, joint·lstm·xlstm·all·v20, lstm·h256w50·core15·cold5 |
| **27** | 7/7 | top3·v20, top5·v20, h256·or·w50·v20, h256·512·or·w15·50·v20, lstm·core15·cold5·v20, joint·lstm·xlstm·all·v20, lstm·h256w50·core15·cold5 |
| **34** | 7/7 | top3·v20, top5·v20, h256·or·w50·v20, h256·512·or·w15·50·v20, lstm·core15·cold5·v20, joint·lstm·xlstm·all·v20, lstm·h256w50·core15·cold5 |
| **53** | 7/7 | top3·v20, top5·v20, h256·or·w50·v20, h256·512·or·w15·50·v20, lstm·core15·cold5·v20, joint·lstm·xlstm·all·v20, lstm·h256w50·core15·cold5 |
| **54** | 7/7 | top3·v20, top5·v20, h256·or·w50·v20, h256·512·or·w15·50·v20, lstm·core15·cold5·v20, joint·lstm·xlstm·all·v20, lstm·h256w50·core15·cold5 |
| **56** | 7/7 | top3·v20, top5·v20, h256·or·w50·v20, h256·512·or·w15·50·v20, lstm·core15·cold5·v20, joint·lstm·xlstm·all·v20, lstm·h256w50·core15·cold5 |
| **59** | 7/7 | top3·v20, top5·v20, h256·or·w50·v20, h256·512·or·w15·50·v20, lstm·core15·cold5·v20, joint·lstm·xlstm·all·v20, lstm·h256w50·core15·cold5 |
| **63** | 7/7 | top3·v20, top5·v20, h256·or·w50·v20, h256·512·or·w15·50·v20, lstm·core15·cold5·v20, joint·lstm·xlstm·all·v20, lstm·h256w50·core15·cold5 |
| **71** | 7/7 | top3·v20, top5·v20, h256·or·w50·v20, h256·512·or·w15·50·v20, lstm·core15·cold5·v20, joint·lstm·xlstm·all·v20, lstm·h256w50·core15·cold5 |
| **52** | 5/7 | top3·v20, top5·v20, h256·or·w50·v20, h256·512·or·w15·50·v20, joint·lstm·xlstm·all·v20 |
| **64** | 5/7 | top5·v20, h256·or·w50·v20, h256·512·or·w15·50·v20, lstm·core15·cold5·v20, joint·lstm·xlstm·all·v20 |
| **69** | 4/7 | h256·or·w50·v20, h256·512·or·w15·50·v20, joint·lstm·xlstm·all·v20, lstm·h256w50·core15·cold5 |
| **73** | 4/7 | top5·v20, h256·or·w50·v20, h256·512·or·w15·50·v20, joint·lstm·xlstm·all·v20 |
| **21** | 3/7 | h256·or·w50·v20, h256·512·or·w15·50·v20, joint·lstm·xlstm·all·v20 |
| **25** | 2/7 | lstm·core15·cold5·v20, lstm·h256w50·core15·cold5 |

## 🛡️ 池 B — 对冲 (`top5_vote20`, 单池强基线 mean=5.30)

```
[02, 05, 07, 09, 12, 15, 27, 34, 50, 52, 53, 54, 56, 59, 61, 63, 64, 70, 71, 73]
```

## 🔒 池 C — 双池共识 A∩B (17 号)

```
[02, 05, 07, 09, 12, 15, 27, 34, 52, 53, 54, 56, 59, 63, 64, 71, 73]
```

## 🌐 池 A∪B (23 号, 尾部覆盖)

```
[02, 05, 07, 09, 12, 15, 21, 25, 27, 34, 50, 52, 53, 54, 56, 59, 61, 63, 64, 69, 70, 71, 73]
```

- **仅 A 推 (3)**: `[21, 25, 69]`
- **仅 B 推 (3)**: `[50, 61, 70]`

## 📊 27 天 walk-forward 回测 (2026-05-27 ~ 2026-06-22)

| 池 | size | mean | ≥8 | ≥9 | ≥10 | ≥11 | ≥12 | max |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **A (LSTM 7-池 consensus)** | 20 | **5.26** | 2 | 0 | 0 | 0 | **0** | 8 |
| **B (`top5_vote20`)** | 20 | 5.30 | 3 | 1 | 0 | 0 | 0 | 9 |
| C (A∩B 共识) | ~17 | 5.00 | 1 | 0 | 0 | 0 | 0 | 8 |
| **A∪B (并集)** | 23 | **5.56** | 4 | 1 | **0** | 0 | 0 | **9** |
| ⚠️ v2.3 池 A (anti-overfit) | 20 | 5.56 | 2 | 0 | 0 | 0 | 0 | 8 |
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
| `nf_all_vote_20` | 50.0% | 2.0 |
| `recency_top5_K14_20` | 50.0% | 2.0 |

## 🔬 原始信号源 Top-15 (诊断)

| 源 | Top-15 |
|---|---|
| LSTM vote | `[27, 12, 02, 53, 71, 63, 05, 56, 59, 52, 34, 54, 15, 09, 07]` |
| xLSTM vote | `[69, 13, 12, 52, 71, 27, 53, 02, 63, 21, 34, 56, 59, 64, 05]` |
| AG q0.5-0.8+mean | `[74, 15, 27, 23, 54, 44, 46, 75, 40, 50, 77, 37, 78, 43, 71]` |

## 💡 说明

- **v2.4 结论**: 默认禁用 v2.3 短窗 anti-overfit, 改用 LSTM 多池硬投票 consensus。
- **当前实证单号命中率约 26.3%**: P(≥12) 仍只有约 0.152%, 平均约 659 天 1 次。
- **执行建议**: 稳健单注用池 A 或池 B; 追尾部覆盖用 A∪B; 池 C 是高共识骨架但 size 较小。
- **不做的事**: 不再把 5-7 天短窗口过滤参数作为默认头版策略。

<!-- ELITE-HEADLINE-END -->
