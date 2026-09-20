# 🧬 方法库多样性审计 — 2026-09-21

> **这份报告不预测号码**, 只回答一个问题: 今天推荐的这些方法池,
> 到底相当于**几次真正独立的机会**。

> 诚实底线 (E105/E115/E137): 任何无泄漏 size-S 池的期望命中恒为
> `0.25 × S`, 与选号方式无关; 融合/投票/专家路由都改不了这个期望
> (E137 实测 6 种融合规则全部 CI 含 25%)。**唯一能动的是组合几何** ——
> 池子越不重叠, 当日「至少一池高命中」的观测频率才越高。

## 📌 结论速读

- 名义方法数 **444** → **有效独立池 4.025** (平均两两 Jaccard 0.247, 折损 99%)
- 并集实际要买 **80 个号** (名义 9485 号次, 去重效率 0.01)
- 按 size 定律, 该并集期望命中 **20.00** 个
- 源文件另有 **4** 条空池条目已跳过 (size=0, 不买任何覆盖) —— 与源文件方法总数对账用

## 🎯 组合尾概率 (按有效池数折算)

| 门槛 | 单池概率 | 名义 K 组合 | **有效 K_eff 组合** | 高估幅度 |
|------|---------|------------|--------------------|---------|
| ≥50% | 0.39% | 82.73% | **1.58%** | +81.15pp |
| ≥60% | 0.01% | 3.49% | **0.03%** | +3.45pp |

> 「名义 K 组合」假装各池两两独立; 池子重叠时它是虚高的。
> 右边两列的差就是「以为分散了、其实没分散」的部分。
> 注: `K_eff` 折算是设计效应插值 —— 两两不相交与完全相同两个端点精确,
> 中间是单调近似, 看**量级**(高估了多少)即可, 不是可下注的精确概率。

## 🏷 分组冗余度

| 组 | 方法数 | 组内平均 Jaccard | 组内有效池 | 并集号数 |
|----|-------|-----------------|-----------|---------|
| AutoGluon | 64 | 0.161 | 5.74 | 80 |
| DensityOptimizer | 196 | 0.419 | 2.371 | 73 |
| FoundationTS | 2 | 0.290 | 1.55 | 31 |
| LSTM | 48 | 0.439 | 2.22 | 73 |
| LSTM_Cov | 48 | 0.402 | 2.415 | 73 |
| Sparse | 6 | 0.369 | 2.107 | 45 |
| xLSTM | 40 | 0.191 | 4.745 | 80 |
| xLSTM_Cov | 40 | 0.191 | 4.746 | 79 |

> 组内 Jaccard 越高 = 同族方法越像, 多推一个同族方法几乎不增加覆盖。

## ✅ 互补优选 5 注 (要打几注就打这几个)

| # | 方法 | 组 |
|---|------|-----|
| 1 | `AG_AutoETS_q0.1` | AutoGluon |
| 2 | `AG_AutoETS_q0.8` | AutoGluon |
| 3 | `AG_Toto2_q0.2` | AutoGluon |
| 4 | `DensityOpt_lstm_blk3_sel14_overdue2_16` | DensityOptimizer |
| 5 | `LSTM_cov_h128_w60` | LSTM_Cov |

- 该子集有效独立池 **3.822** / 名义 5 (组内平均 Jaccard 0.077)
- 并集 **70 个号**, 按 size 定律期望命中 **17.50** 个
- P(至少一池 ≥50%) = **2.55%**
- P(至少一池 ≥60%) = **0.06%**

> 对照: 从最拥挤的一组里取同样 5 个方法, 有效独立池只有 **1.139** (并集 22 号) —— 互补优选多买到 **+2.68** 个有效池。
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
| xLSTM_cov_h128_w12cov | xLSTM_h256_w7 | 0.000 |
| DensityOpt_zone24_meta_K20_decay03_20 | LSTM_h64_w5 | 0.000 |
| DensityOpt_zone24_meta_K14_decay03_20 | LSTM_h64_w5 | 0.000 |
| DensityOpt_zone24_meta2_K10_top4_decay08_mean_20 | LSTM_h64_w5 | 0.000 |
| DensityOpt_zone24_meta2_K10_top4_decay08_mean_20 | LSTM_cov_h128_w30 | 0.000 |
| DensityOpt_triple_lstmHeavy_sel17_ov3_20 | LSTM_h64_w5 | 0.000 |
| DensityOpt_meta_ens_K7_top3_20 | LSTM_h64_w5 | 0.000 |
| DensityOpt_meta_ens_K7_top3_20 | LSTM_cov_h128_w30 | 0.000 |
| DensityOpt_meta_ens_K7_top2_20 | LSTM_h64_w5 | 0.000 |
| DensityOpt_meta_ens_K7_top2_20 | LSTM_cov_h128_w30 | 0.000 |
