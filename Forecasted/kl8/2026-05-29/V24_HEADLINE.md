<!-- ELITE-HEADLINE-BEGIN -->
# 🎯 KL8 v2.4 头版推荐 — 2026-05-29

**方法**: LSTM 7-池 consensus + top5_vote20 + 多池实证回测  
**回测**: 2 天 walk-forward (2026-05-27 ~ 2026-05-28)  
**核心发现**: v2.3 anti-overfit 不再作为默认 (已落盘样本 n=2, mean 6.50, ≥10=0)  
**新策略**: 不过滤, 直接 LSTM 多池硬投票, mean **7.00/20**

## ⭐ 池 A — 主推 (LSTM 7-池 consensus, 20 号)

```
[04, 08, 11, 15, 19, 23, 27, 31, 35, 39, 43, 46, 50, 54, 58, 62, 66, 69, 73, 77]
```

### 各号被多少 LSTM 池推荐

| 号 | 票数/7 | 来源 |
|---:|:---:|---|
| **04** | 7/7 | top3·v20, top5·v20, h256·or·w50·v20, h256·512·or·w15·50·v20, lstm·core15·cold5·v20, joint·lstm·xlstm·all·v20, lstm·h256w50·core15·cold5 |
| **15** | 7/7 | top3·v20, top5·v20, h256·or·w50·v20, h256·512·or·w15·50·v20, lstm·core15·cold5·v20, joint·lstm·xlstm·all·v20, lstm·h256w50·core15·cold5 |
| **19** | 7/7 | top3·v20, top5·v20, h256·or·w50·v20, h256·512·or·w15·50·v20, lstm·core15·cold5·v20, joint·lstm·xlstm·all·v20, lstm·h256w50·core15·cold5 |
| **23** | 7/7 | top3·v20, top5·v20, h256·or·w50·v20, h256·512·or·w15·50·v20, lstm·core15·cold5·v20, joint·lstm·xlstm·all·v20, lstm·h256w50·core15·cold5 |
| **27** | 7/7 | top3·v20, top5·v20, h256·or·w50·v20, h256·512·or·w15·50·v20, lstm·core15·cold5·v20, joint·lstm·xlstm·all·v20, lstm·h256w50·core15·cold5 |
| **31** | 7/7 | top3·v20, top5·v20, h256·or·w50·v20, h256·512·or·w15·50·v20, lstm·core15·cold5·v20, joint·lstm·xlstm·all·v20, lstm·h256w50·core15·cold5 |
| **35** | 7/7 | top3·v20, top5·v20, h256·or·w50·v20, h256·512·or·w15·50·v20, lstm·core15·cold5·v20, joint·lstm·xlstm·all·v20, lstm·h256w50·core15·cold5 |
| **39** | 7/7 | top3·v20, top5·v20, h256·or·w50·v20, h256·512·or·w15·50·v20, lstm·core15·cold5·v20, joint·lstm·xlstm·all·v20, lstm·h256w50·core15·cold5 |
| **50** | 7/7 | top3·v20, top5·v20, h256·or·w50·v20, h256·512·or·w15·50·v20, lstm·core15·cold5·v20, joint·lstm·xlstm·all·v20, lstm·h256w50·core15·cold5 |
| **54** | 7/7 | top3·v20, top5·v20, h256·or·w50·v20, h256·512·or·w15·50·v20, lstm·core15·cold5·v20, joint·lstm·xlstm·all·v20, lstm·h256w50·core15·cold5 |
| **58** | 7/7 | top3·v20, top5·v20, h256·or·w50·v20, h256·512·or·w15·50·v20, lstm·core15·cold5·v20, joint·lstm·xlstm·all·v20, lstm·h256w50·core15·cold5 |
| **62** | 7/7 | top3·v20, top5·v20, h256·or·w50·v20, h256·512·or·w15·50·v20, lstm·core15·cold5·v20, joint·lstm·xlstm·all·v20, lstm·h256w50·core15·cold5 |
| **73** | 7/7 | top3·v20, top5·v20, h256·or·w50·v20, h256·512·or·w15·50·v20, lstm·core15·cold5·v20, joint·lstm·xlstm·all·v20, lstm·h256w50·core15·cold5 |
| **77** | 7/7 | top3·v20, top5·v20, h256·or·w50·v20, h256·512·or·w15·50·v20, lstm·core15·cold5·v20, joint·lstm·xlstm·all·v20, lstm·h256w50·core15·cold5 |
| **69** | 6/7 | top3·v20, h256·or·w50·v20, h256·512·or·w15·50·v20, lstm·core15·cold5·v20, joint·lstm·xlstm·all·v20, lstm·h256w50·core15·cold5 |
| **08** | 5/7 | top3·v20, top5·v20, h256·or·w50·v20, h256·512·or·w15·50·v20, joint·lstm·xlstm·all·v20 |
| **43** | 5/7 | top3·v20, top5·v20, h256·or·w50·v20, h256·512·or·w15·50·v20, joint·lstm·xlstm·all·v20 |
| **11** | 4/7 | top3·v20, top5·v20, h256·or·w50·v20, h256·512·or·w15·50·v20 |
| **66** | 4/7 | top3·v20, top5·v20, h256·512·or·w15·50·v20, joint·lstm·xlstm·all·v20 |
| **46** | 3/7 | h256·or·w50·v20, h256·512·or·w15·50·v20, joint·lstm·xlstm·all·v20 |

## 🛡️ 池 B — 对冲 (`top5_vote20`, 单池强基线 mean=6.50)

```
[04, 08, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 50, 54, 58, 62, 66, 70, 73, 77]
```

## 🔒 池 C — 双池共识 A∩B (18 号)

```
[04, 08, 11, 15, 19, 23, 27, 31, 35, 39, 43, 50, 54, 58, 62, 66, 73, 77]
```

## 🌐 池 A∪B (22 号, 尾部覆盖)

```
[04, 08, 11, 15, 19, 23, 27, 31, 35, 39, 43, 46, 47, 50, 54, 58, 62, 66, 69, 70, 73, 77]
```

- **仅 A 推 (2)**: `[46, 69]`
- **仅 B 推 (2)**: `[47, 70]`

## 📊 2 天 walk-forward 回测 (2026-05-27 ~ 2026-05-28)

| 池 | size | mean | ≥8 | ≥9 | ≥10 | ≥11 | ≥12 | max |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **A (LSTM 7-池 consensus)** | 20 | **7.00** | 0 | 0 | 0 | 0 | **0** | 7 |
| **B (`top5_vote20`)** | 20 | 6.50 | 1 | 0 | 0 | 0 | 0 | 8 |
| C (A∩B 共识) | ~18 | 6.00 | 0 | 0 | 0 | 0 | 0 | 7 |
| **A∪B (并集)** | 22 | **7.50** | 1 | 0 | **0** | 0 | 0 | **8** |
| ⚠️ v2.3 池 A (anti-overfit) | 20 | 6.50 | 0 | 0 | 0 | 0 | 0 | 7 |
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

## 🔬 原始信号源 Top-15 (诊断)

| 源 | Top-15 |
|---|---|
| LSTM vote | `[04, 19, 27, 54, 58, 73, 77, 23, 15, 62, 31, 35, 39, 50, 69]` |
| xLSTM vote | `[77, 04, 12, 73, 23, 35, 19, 27, 31, 62, 08, 58, 54, 69, 39]` |
| AG q0.5-0.8+mean | `[78, 34, 79, 03, 15, 12, 19, 74, 11, 16, 50, 77, 32, 36, 56]` |

## 💡 说明

- **v2.4 结论**: 默认禁用 v2.3 短窗 anti-overfit, 改用 LSTM 多池硬投票 consensus。
- **当前实证单号命中率约 35.0%**: P(≥12) 仍只有约 1.958%, 平均约 51 天 1 次。
- **执行建议**: 稳健单注用池 A 或池 B; 追尾部覆盖用 A∪B; 池 C 是高共识骨架但 size 较小。
- **不做的事**: 不再把 5-7 天短窗口过滤参数作为默认头版策略。

<!-- ELITE-HEADLINE-END -->
