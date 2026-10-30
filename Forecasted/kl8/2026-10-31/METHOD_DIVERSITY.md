# 🧬 方法库多样性审计 — 2026-10-31

> **这份报告不预测号码**, 只回答一个问题: 今天推荐的这些方法池,
> 到底相当于**几次真正独立的机会**。

> 诚实底线 (E105/E115/E137): 任何无泄漏 size-S 池的期望命中恒为
> `0.25 × S`, 与选号方式无关; 融合/投票/专家路由都改不了这个期望
> (E137 实测 6 种融合规则全部 CI 含 25%)。**唯一能动的是组合几何** ——
> 池子越不重叠, 当日「至少一池高命中」的观测频率才越高。

## 📌 结论速读

- 名义方法数 **491** → **有效独立池 4.444** (平均两两 Jaccard 0.224, 折损 99%)
- 并集实际要买 **80 个号** (名义 10425 号次, 去重效率 0.01)
- 按 size 定律, 该并集期望命中 **20.00** 个
- 源文件另有 **1** 条空池条目已跳过 (size=0, 不买任何覆盖) —— 与源文件方法总数对账用

## 🎯 组合尾概率 (按有效池数折算)

| 门槛 | 单池概率 | 名义 K 组合 | **有效 K_eff 组合** | 高估幅度 |
|------|---------|------------|--------------------|---------|
| ≥50% | 0.40% | 86.11% | **1.77%** | +84.34pp |
| ≥60% | 0.01% | 3.93% | **0.04%** | +3.90pp |

> 「名义 K 组合」假装各池两两独立; 池子重叠时它是虚高的。
> 右边两列的差就是「以为分散了、其实没分散」的部分。
> 注: `K_eff` 折算是设计效应插值 —— 两两不相交与完全相同两个端点精确,
> 中间是单调近似, 看**量级**(高估了多少)即可, 不是可下注的精确概率。

## 🏷 分组冗余度

| 组 | 方法数 | 组内平均 Jaccard | 组内有效池 | 并集号数 |
|----|-------|-----------------|-----------|---------|
| AutoGluon | 104 | 0.153 | 6.21 | 80 |
| DensityOptimizer | 199 | 0.403 | 2.463 | 75 |
| FoundationTS | 4 | 0.309 | 2.077 | 41 |
| LSTM | 48 | 0.432 | 2.255 | 75 |
| LSTM_Cov | 48 | 0.442 | 2.206 | 74 |
| NeuralForecast | 2 | 0.212 | 1.65 | 33 |
| Sparse | 6 | 0.503 | 1.706 | 37 |
| xLSTM | 40 | 0.190 | 4.747 | 79 |
| xLSTM_Cov | 40 | 0.189 | 4.784 | 79 |

> 组内 Jaccard 越高 = 同族方法越像, 多推一个同族方法几乎不增加覆盖。

## ✅ 互补优选 5 注 (要打几注就打这几个)

| # | 方法 | 组 |
|---|------|-----|
| 1 | `AG_AutoETS_q0.1` | AutoGluon |
| 2 | `AG_TemporalFusionTransformer_q0.8` | AutoGluon |
| 3 | `DensityOpt_blend_lstm_only_22` | DensityOptimizer |
| 4 | `xLSTM_h128_w5` | xLSTM |
| 5 | `AG_WeightedEnsemble_q0.7` | AutoGluon |

- 该子集有效独立池 **3.769** / 名义 5 (组内平均 Jaccard 0.082)
- 并集 **72 个号**, 按 size 定律期望命中 **18.00** 个
- P(至少一池 ≥50%) = **1.61%**
- P(至少一池 ≥60%) = **0.03%**

> 对照: 从最拥挤的一组里取同样 5 个方法, 有效独立池只有 **1.139** (并集 22 号) —— 互补优选多买到 **+2.63** 个有效池。
> 注意: 这不改变每注的期望 (仍是 `0.25 × size`), 改变的只是当日至少一池高命中的观测频率。

## ♻️ 冗余对 (Jaccard ≥ 0.60, 别当两注买)

| 方法 A | 方法 B | Jaccard |
|--------|--------|---------|
| AG_AutoETS_q0.1 | AG_DynamicOptimizedTheta_q0.1 | 1.000 |
| AG_AutoETS_q0.1 | AG_SeasonalNaive_q0.1 | 1.000 |
| AG_AutoETS_q0.2 | AG_DynamicOptimizedTheta_q0.2 | 1.000 |
| AG_AutoETS_q0.2 | AG_SeasonalNaive_q0.2 | 1.000 |
| AG_AutoETS_q0.3 | AG_DynamicOptimizedTheta_q0.3 | 1.000 |
| AG_AutoETS_q0.3 | AG_SeasonalNaive_q0.3 | 1.000 |
| AG_AutoETS_q0.4 | AG_DynamicOptimizedTheta_q0.4 | 1.000 |
| AG_AutoETS_q0.4 | AG_SeasonalNaive_q0.4 | 1.000 |
| AG_AutoETS_q0.6 | AG_DynamicOptimizedTheta_q0.6 | 1.000 |
| AG_AutoETS_q0.6 | AG_SeasonalNaive_q0.6 | 1.000 |

## 🤝 最互补对 (Jaccard 最低, 覆盖最广)

| 方法 A | 方法 B | Jaccard |
|--------|--------|---------|
| DensityOpt_triple_lstmHeavy_sel17_ov3_20 | Sparse_Theta_s20 | 0.000 |
| DensityOpt_triple_lstmHeavy_sel17_ov3_20 | Sparse_Theta_s10 | 0.000 |
| DensityOpt_triple_lstmHeavy_sel17_ov3_20 | Sparse_ETS_s20 | 0.000 |
| DensityOpt_triple_lstmHeavy_sel17_ov3_20 | LSTM_h64_w10 | 0.000 |
| DensityOpt_triple_eq_sel17_ov3_20 | Sparse_Theta_s20 | 0.000 |
| DensityOpt_triple_eq_sel17_ov3_20 | Sparse_Theta_s10 | 0.000 |
| DensityOpt_triple_eq_sel17_ov3_20 | Sparse_ETS_s20 | 0.000 |
| DensityOpt_triple_eq_sel17_ov3_20 | NF_DeepAR_Bernoulli | 0.000 |
| DensityOpt_triple_blk3_sel17_ov5_22 | NF_DeepAR_Bernoulli | 0.000 |
| DensityOpt_triple_blk3_sel15_ov5_20 | Sparse_Theta_s20 | 0.000 |
