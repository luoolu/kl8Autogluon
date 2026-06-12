<!-- ELITE-HEADLINE-BEGIN -->
# 🎯 KL8 v2.4 头版推荐 — 2026-05-28

**方法**: LSTM 7-池 consensus + top5_vote20 + 多池实证回测  
**回测**: 1 天 walk-forward (2026-05-27 ~ 2026-05-27)  
**核心发现**: v2.3 anti-overfit 不再作为默认 (已落盘样本 n=1, mean 6.00, ≥10=0)  
**新策略**: 不过滤, 直接 LSTM 多池硬投票, mean **7.00/20**

## ⭐ 池 A — 主推 (LSTM 7-池 consensus, 20 号)

```
[04, 08, 11, 15, 19, 23, 27, 31, 34, 35, 39, 42, 50, 54, 58, 62, 66, 69, 73, 77]
```

### 各号被多少 LSTM 池推荐

| 号 | 票数/7 | 来源 |
|---:|:---:|---|
| **04** | 7/7 | top3·v20, top5·v20, h256·or·w50·v20, h256·512·or·w15·50·v20, lstm·core15·cold5·v20, joint·lstm·xlstm·all·v20, lstm·h256w50·core15·cold5 |
| **11** | 7/7 | top3·v20, top5·v20, h256·or·w50·v20, h256·512·or·w15·50·v20, lstm·core15·cold5·v20, joint·lstm·xlstm·all·v20, lstm·h256w50·core15·cold5 |
| **15** | 7/7 | top3·v20, top5·v20, h256·or·w50·v20, h256·512·or·w15·50·v20, lstm·core15·cold5·v20, joint·lstm·xlstm·all·v20, lstm·h256w50·core15·cold5 |
| **19** | 7/7 | top3·v20, top5·v20, h256·or·w50·v20, h256·512·or·w15·50·v20, lstm·core15·cold5·v20, joint·lstm·xlstm·all·v20, lstm·h256w50·core15·cold5 |
| **23** | 7/7 | top3·v20, top5·v20, h256·or·w50·v20, h256·512·or·w15·50·v20, lstm·core15·cold5·v20, joint·lstm·xlstm·all·v20, lstm·h256w50·core15·cold5 |
| **27** | 7/7 | top3·v20, top5·v20, h256·or·w50·v20, h256·512·or·w15·50·v20, lstm·core15·cold5·v20, joint·lstm·xlstm·all·v20, lstm·h256w50·core15·cold5 |
| **31** | 7/7 | top3·v20, top5·v20, h256·or·w50·v20, h256·512·or·w15·50·v20, lstm·core15·cold5·v20, joint·lstm·xlstm·all·v20, lstm·h256w50·core15·cold5 |
| **39** | 7/7 | top3·v20, top5·v20, h256·or·w50·v20, h256·512·or·w15·50·v20, lstm·core15·cold5·v20, joint·lstm·xlstm·all·v20, lstm·h256w50·core15·cold5 |
| **50** | 7/7 | top3·v20, top5·v20, h256·or·w50·v20, h256·512·or·w15·50·v20, lstm·core15·cold5·v20, joint·lstm·xlstm·all·v20, lstm·h256w50·core15·cold5 |
| **54** | 7/7 | top3·v20, top5·v20, h256·or·w50·v20, h256·512·or·w15·50·v20, lstm·core15·cold5·v20, joint·lstm·xlstm·all·v20, lstm·h256w50·core15·cold5 |
| **58** | 7/7 | top3·v20, top5·v20, h256·or·w50·v20, h256·512·or·w15·50·v20, lstm·core15·cold5·v20, joint·lstm·xlstm·all·v20, lstm·h256w50·core15·cold5 |
| **62** | 7/7 | top3·v20, top5·v20, h256·or·w50·v20, h256·512·or·w15·50·v20, lstm·core15·cold5·v20, joint·lstm·xlstm·all·v20, lstm·h256w50·core15·cold5 |
| **69** | 7/7 | top3·v20, top5·v20, h256·or·w50·v20, h256·512·or·w15·50·v20, lstm·core15·cold5·v20, joint·lstm·xlstm·all·v20, lstm·h256w50·core15·cold5 |
| **73** | 7/7 | top3·v20, top5·v20, h256·or·w50·v20, h256·512·or·w15·50·v20, lstm·core15·cold5·v20, joint·lstm·xlstm·all·v20, lstm·h256w50·core15·cold5 |
| **77** | 7/7 | top3·v20, top5·v20, h256·or·w50·v20, h256·512·or·w15·50·v20, lstm·core15·cold5·v20, joint·lstm·xlstm·all·v20, lstm·h256w50·core15·cold5 |
| **35** | 5/7 | h256·or·w50·v20, h256·512·or·w15·50·v20, lstm·core15·cold5·v20, joint·lstm·xlstm·all·v20, lstm·h256w50·core15·cold5 |
| **08** | 4/7 | top3·v20, top5·v20, h256·512·or·w15·50·v20, joint·lstm·xlstm·all·v20 |
| **34** | 4/7 | top3·v20, top5·v20, lstm·core15·cold5·v20, lstm·h256w50·core15·cold5 |
| **42** | 4/7 | top3·v20, top5·v20, h256·or·w50·v20, h256·512·or·w15·50·v20 |
| **66** | 4/7 | top3·v20, top5·v20, h256·512·or·w15·50·v20, joint·lstm·xlstm·all·v20 |

## 🛡️ 池 B — 对冲 (`top5_vote20`, 单池强基线 mean=5.00)

```
[04, 08, 11, 15, 19, 23, 27, 31, 34, 39, 42, 47, 50, 54, 58, 62, 66, 69, 73, 77]
```

## 🔒 池 C — 双池共识 A∩B (19 号)

```
[04, 08, 11, 15, 19, 23, 27, 31, 34, 39, 42, 50, 54, 58, 62, 66, 69, 73, 77]
```

## 🌐 池 A∪B (21 号, 尾部覆盖)

```
[04, 08, 11, 15, 19, 23, 27, 31, 34, 35, 39, 42, 47, 50, 54, 58, 62, 66, 69, 73, 77]
```

- **仅 A 推 (1)**: `[35]`
- **仅 B 推 (1)**: `[47]`

## 📊 1 天 walk-forward 回测 (2026-05-27 ~ 2026-05-27)

| 池 | size | mean | ≥8 | ≥9 | ≥10 | ≥11 | ≥12 | max |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **A (LSTM 7-池 consensus)** | 20 | **7.00** | 0 | 0 | 0 | 0 | **0** | 7 |
| **B (`top5_vote20`)** | 20 | 5.00 | 0 | 0 | 0 | 0 | 0 | 5 |
| C (A∩B 共识) | ~19 | 5.00 | 0 | 0 | 0 | 0 | 0 | 5 |
| **A∪B (并集)** | 21 | **7.00** | 0 | 0 | **0** | 0 | 0 | **7** |
| ⚠️ v2.3 池 A (anti-overfit) | 20 | 6.00 | 0 | 0 | 0 | 0 | 0 | 6 |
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
| LSTM vote | `[04, 19, 27, 54, 58, 73, 77, 23, 15, 62, 69, 50, 39, 31, 66]` |
| xLSTM vote | `[77, 04, 27, 73, 23, 62, 58, 66, 19, 08, 35, 12, 70, 43, 54]` |
| AG q0.5-0.8+mean | `[20, 11, 18, 22, 26, 16, 58, 66, 67, 05, 15, 19, 49, 50, 54]` |

## 💡 说明

- **v2.4 结论**: 默认禁用 v2.3 短窗 anti-overfit, 改用 LSTM 多池硬投票 consensus。
- **当前实证单号命中率约 35.0%**: P(≥12) 仍只有约 1.958%, 平均约 51 天 1 次。
- **执行建议**: 稳健单注用池 A 或池 B; 追尾部覆盖用 A∪B; 池 C 是高共识骨架但 size 较小。
- **不做的事**: 不再把 5-7 天短窗口过滤参数作为默认头版策略。

<!-- ELITE-HEADLINE-END -->
