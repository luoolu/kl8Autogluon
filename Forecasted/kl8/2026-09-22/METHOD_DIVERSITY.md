# 🧬 方法库多样性审计 — 2026-09-22

> **这份报告不预测号码**, 只回答一个问题: 今天推荐的这些方法池,
> 到底相当于**几次真正独立的机会**。

> 诚实底线 (E105/E115/E137): 任何无泄漏 size-S 池的期望命中恒为
> `0.25 × S`, 与选号方式无关; 融合/投票/专家路由都改不了这个期望
> (E137 实测 6 种融合规则全部 CI 含 25%)。**唯一能动的是组合几何** ——
> 池子越不重叠, 当日「至少一池高命中」的观测频率才越高。

## 📌 结论速读

- 名义方法数 **444** → **有效独立池 3.968** (平均两两 Jaccard 0.250, 折损 99%)
- 并集实际要买 **80 个号** (名义 9480 号次, 去重效率 0.01)
- 按 size 定律, 该并集期望命中 **20.00** 个
- 源文件另有 **4** 条空池条目已跳过 (size=0, 不买任何覆盖) —— 与源文件方法总数对账用

## 🎯 组合尾概率 (按有效池数折算)

| 门槛 | 单池概率 | 名义 K 组合 | **有效 K_eff 组合** | 高估幅度 |
|------|---------|------------|--------------------|---------|
| ≥50% | 0.39% | 82.73% | **1.56%** | +81.17pp |
| ≥60% | 0.01% | 3.49% | **0.03%** | +3.46pp |

> 「名义 K 组合」假装各池两两独立; 池子重叠时它是虚高的。
> 右边两列的差就是「以为分散了、其实没分散」的部分。
> 注: `K_eff` 折算是设计效应插值 —— 两两不相交与完全相同两个端点精确,
> 中间是单调近似, 看**量级**(高估了多少)即可, 不是可下注的精确概率。

## 🏷 分组冗余度

| 组 | 方法数 | 组内平均 Jaccard | 组内有效池 | 并集号数 |
|----|-------|-----------------|-----------|---------|
| AutoGluon | 64 | 0.160 | 5.764 | 80 |
| DensityOptimizer | 196 | 0.435 | 2.283 | 76 |
| FoundationTS | 2 | 0.333 | 1.5 | 30 |
| LSTM | 48 | 0.419 | 2.32 | 71 |
| LSTM_Cov | 48 | 0.407 | 2.386 | 75 |
| Sparse | 6 | 0.464 | 1.808 | 38 |
| xLSTM | 40 | 0.195 | 4.644 | 79 |
| xLSTM_Cov | 40 | 0.189 | 4.782 | 79 |

> 组内 Jaccard 越高 = 同族方法越像, 多推一个同族方法几乎不增加覆盖。

## ✅ 互补优选 5 注 (要打几注就打这几个)

| # | 方法 | 组 |
|---|------|-----|
| 1 | `AG_AutoETS_q0.1` | AutoGluon |
| 2 | `AG_AutoETS_q0.8` | AutoGluon |
| 3 | `xLSTM_cov_h128_w15cov` | xLSTM_Cov |
| 4 | `xLSTM_cov_h128_w30cov` | xLSTM_Cov |
| 5 | `AG_RecursiveTabular_q0.9` | AutoGluon |

- 该子集有效独立池 **3.635** / 名义 5 (组内平均 Jaccard 0.094)
- 并集 **69 个号**, 按 size 定律期望命中 **17.25** 个
- P(至少一池 ≥50%) = **1.71%**
- P(至少一池 ≥60%) = **0.04%**

> 对照: 从最拥挤的一组里取同样 5 个方法, 有效独立池只有 **1.139** (并集 22 号) —— 互补优选多买到 **+2.50** 个有效池。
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
| AG_WeightedEnsemble_q0.7 | AG_WeightedEnsemble_q0.8 | 0.000 |
| AG_WeightedEnsemble_q0.6 | Sparse_Theta_s10 | 0.000 |
| AG_WeightedEnsemble_q0.6 | DensityOpt_recency_d080_pure_20 | 0.000 |
| AG_WeightedEnsemble_q0.4 | AG_WeightedEnsemble_qmean | 0.000 |
| AG_WeightedEnsemble_q0.4 | AG_WeightedEnsemble_q0.5 | 0.000 |
| AG_WeightedEnsemble_q0.3 | DensityOpt_lstm_staple_b1_sel15_overdue5_20 | 0.000 |
| AG_WeightedEnsemble_q0.3 | DensityOpt_lstm_staple_b1_sel14_overdue6_20 | 0.000 |
| AG_WeightedEnsemble_q0.3 | DensityOpt_lstm_staple_b1_sel14_overdue2_16 | 0.000 |
| AG_WeightedEnsemble_q0.3 | DensityOpt_lstm_staple_b15_sel15_overdue5_20 | 0.000 |
| AG_WeightedEnsemble_q0.3 | DensityOpt_lstm_staple_b075_sel15_overdue7_22 | 0.000 |
