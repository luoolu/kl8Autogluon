# 🧬 方法库多样性审计 — 2026-12-06

> **这份报告不预测号码**, 只回答一个问题: 今天推荐的这些方法池,
> 到底相当于**几次真正独立的机会**。

> 诚实底线 (E105/E115/E137): 任何无泄漏 size-S 池的期望命中恒为
> `0.25 × S`, 与选号方式无关; 融合/投票/专家路由都改不了这个期望
> (E137 实测 6 种融合规则全部 CI 含 25%)。**唯一能动的是组合几何** ——
> 池子越不重叠, 当日「至少一池高命中」的观测频率才越高。

## 📌 结论速读

- 名义方法数 **499** → **有效独立池 4.379** (平均两两 Jaccard 0.227, 折损 99%)
- 并集实际要买 **80 个号** (名义 10593 号次, 去重效率 0.01)
- 按 size 定律, 该并集期望命中 **20.00** 个

## 🎯 组合尾概率

| 门槛 | 单池概率 | 名义 K (假装独立) | **真实 (按今日池模拟)** | K_eff 插值 (已弃用) |
|------|---------|------------------|------------------------|--------------------|
| ≥50% | 0.40% | 86.55% | **60.76%** | 1.74% |
| ≥60% | 0.01% | 4.00% | **2.73%** | 0.04% |

> 「真实」= 用今日这些池对 20,000 次均匀随机开奖逐一判定, 是可直接引用的数。
> 「名义 K」假装各池独立, 偏高; 「K_eff 插值」严重偏低 (E152: 它给 ≥50% 1.75%,
> 实测近 100 期有 53 期至少一池 ≥50%), 只保留作对照, 勿引用。
> 无论哪一列, 都是**随机开奖下**的概率: 池子多所以总有一个高, 不代表任何池有优势。

## 🏷 分组冗余度

| 组 | 方法数 | 组内平均 Jaccard | 组内有效池 | 并集号数 |
|----|-------|-----------------|-----------|---------|
| AutoGluon | 108 | 0.154 | 6.159 | 80 |
| DensityOptimizer | 199 | 0.405 | 2.454 | 78 |
| E57_MultiPool | 3 | 0.486 | 1.522 | 34 |
| FoundationTS | 6 | 0.410 | 1.968 | 39 |
| LSTM | 48 | 0.446 | 2.184 | 69 |
| LSTM_Cov | 48 | 0.427 | 2.28 | 76 |
| NeuralForecast | 2 | 0.212 | 1.65 | 33 |
| Sparse | 5 | 0.380 | 1.985 | 41 |
| xLSTM | 40 | 0.194 | 4.68 | 78 |
| xLSTM_Cov | 40 | 0.188 | 4.8 | 80 |

> 组内 Jaccard 越高 = 同族方法越像, 多推一个同族方法几乎不增加覆盖。

## ✅ 互补优选 5 注 (要打几注就打这几个)

| # | 方法 | 组 |
|---|------|-----|
| 1 | `AG_AutoETS_q0.1` | AutoGluon |
| 2 | `AG_Chronos2SmallFineTuned_q0.6` | AutoGluon |
| 3 | `AG_Chronos2SmallFineTuned_q0.5` | AutoGluon |
| 4 | `DensityOpt_lstm_staple_b1_sel16_overdue4_20` | DensityOptimizer |
| 5 | `AG_DynamicOptimizedTheta_q0.4` | AutoGluon |

- 该子集有效独立池 **3.85** / 名义 5 (组内平均 Jaccard 0.075)
- 并集 **73 个号**, 按 size 定律期望命中 **18.25** 个
- P(至少一池 ≥50%) = **2.30%** (模拟)
- P(至少一池 ≥60%) = **0.06%** (模拟)

> 对照: 从最拥挤的一组里取同样 5 个方法, 有效独立池只有 **1.139** (并集 22 号) —— 互补优选多买到 **+2.71** 个有效池。
> 注意: 这不改变每注的期望 (仍是 `0.25 × size`), 改变的只是当日至少一池高命中的观测频率。

## ♻️ 冗余对 (Jaccard ≥ 0.60, 别当两注买)

| 方法 A | 方法 B | Jaccard |
|--------|--------|---------|
| AG_AutoETS_q0.5 | AG_AutoETS_qmean | 1.000 |
| AG_Chronos2SmallFineTuned_q0.5 | AG_Chronos2SmallFineTuned_qmean | 1.000 |
| AG_Chronos2_q0.5 | AG_Chronos2_qmean | 1.000 |
| AG_DeepAR_q0.5 | AG_WeightedEnsemble_q0.5 | 1.000 |
| AG_DirectTabular_q0.5 | AG_DirectTabular_qmean | 1.000 |
| AG_RecursiveTabular_q0.5 | AG_RecursiveTabular_qmean | 1.000 |
| AG_TemporalFusionTransformer_q0.5 | AG_TemporalFusionTransformer_qmean | 1.000 |
| AG_Toto2_q0.5 | AG_Toto2_qmean | 1.000 |
| DensityOpt_ag_blk3_core15_ag3_ov2_20 | DensityOpt_ag_blk5_core15_ag3_ov2_20 | 1.000 |
| DensityOpt_ag_blk3_core15_ag5_20 | DensityOpt_ag_blk5_core15_ag5_20 | 1.000 |

## 🤝 最互补对 (Jaccard 最低, 覆盖最广)

| 方法 A | 方法 B | Jaccard |
|--------|--------|---------|
| xLSTM_cov_h64_w40cov | xLSTM_h128_w5 | 0.000 |
| xLSTM_cov_h256_w10cov | xLSTM_h256_w30 | 0.000 |
| LSTM_cov_h256_w50 | Sparse_Theta_s10 | 0.000 |
| E57_anti_overfit_20 | xLSTM_cov_h256_w5cov | 0.000 |
| DensityOpt_zone24_meta2_K10_top4_decay08_mean_20 | LSTM_h64_w5 | 0.000 |
| DensityOpt_zone24_meta2_K10_top4_decay08_mean_20 | LSTM_h192_w3 | 0.000 |
| DensityOpt_zone24_meta2_K10_top4_decay08_mean_20 | LSTM_h192_w20 | 0.000 |
| DensityOpt_zone24_meta2_K10_top4_decay08_mean_20 | LSTM_cov_h64_w40 | 0.000 |
| DensityOpt_top5_vote20 | DensityOpt_zone24_meta2_K10_top4_decay08_mean_20 | 0.000 |
| DensityOpt_top3_vote20 | DensityOpt_zone24_meta2_K10_top4_decay08_mean_20 | 0.000 |
