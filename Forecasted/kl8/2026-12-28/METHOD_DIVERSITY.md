# 🧬 方法库多样性审计 — 2026-12-28

> **这份报告不预测号码**, 只回答一个问题: 今天推荐的这些方法池,
> 到底相当于**几次真正独立的机会**。

> 诚实底线 (E105/E115/E137): 任何无泄漏 size-S 池的期望命中恒为
> `0.25 × S`, 与选号方式无关; 融合/投票/专家路由都改不了这个期望
> (E137 实测 6 种融合规则全部 CI 含 25%)。**唯一能动的是组合几何** ——
> 池子越不重叠, 当日「至少一池高命中」的观测频率才越高。

## 📌 结论速读

- 名义方法数 **509** → **有效独立池 4.369** (平均两两 Jaccard 0.227, 折损 99%)
- 并集实际要买 **80 个号** (名义 10790 号次, 去重效率 0.01)
- 按 size 定律, 该并集期望命中 **20.00** 个

## 🎯 组合尾概率

| 门槛 | 单池概率 | 名义 K (假装独立) | **真实 (按今日池模拟)** | K_eff 插值 (已弃用) |
|------|---------|------------------|------------------------|--------------------|
| ≥50% | 0.40% | 87.13% | **62.98%** | 1.74% |
| ≥60% | 0.01% | 4.09% | **2.91%** | 0.04% |

> 「真实」= 用今日这些池对 20,000 次均匀随机开奖逐一判定, 是可直接引用的数。
> 「名义 K」假装各池独立, 偏高; 「K_eff 插值」严重偏低 (E152: 它给 ≥50% 1.75%,
> 实测近 100 期有 53 期至少一池 ≥50%), 只保留作对照, 勿引用。
> 无论哪一列, 都是**随机开奖下**的概率: 池子多所以总有一个高, 不代表任何池有优势。

## 🏷 分组冗余度

| 组 | 方法数 | 组内平均 Jaccard | 组内有效池 | 并集号数 |
|----|-------|-----------------|-----------|---------|
| AutoGluon | 108 | 0.151 | 6.286 | 80 |
| DensityOptimizer | 199 | 0.415 | 2.394 | 77 |
| E57_MultiPool | 3 | 0.458 | 1.566 | 34 |
| E97_Hyper | 10 | 0.929 | 1.068 | 25 |
| FoundationTS | 6 | 0.446 | 1.858 | 40 |
| LSTM | 48 | 0.424 | 2.293 | 72 |
| LSTM_Cov | 48 | 0.395 | 2.456 | 74 |
| NeuralForecast | 2 | 0.176 | 1.7 | 34 |
| Sparse | 5 | 0.372 | 2.008 | 41 |
| xLSTM | 40 | 0.182 | 4.944 | 80 |
| xLSTM_Cov | 40 | 0.173 | 5.17 | 78 |

> 组内 Jaccard 越高 = 同族方法越像, 多推一个同族方法几乎不增加覆盖。

## ✅ 互补优选 5 注 (要打几注就打这几个)

| # | 方法 | 组 |
|---|------|-----|
| 1 | `AG_AutoETS_q0.1` | AutoGluon |
| 2 | `AG_DeepAR_q0.4` | AutoGluon |
| 3 | `AG_DirectTabular_q0.7` | AutoGluon |
| 4 | `AG_RecursiveTabular_q0.9` | AutoGluon |
| 5 | `AG_TemporalFusionTransformer_q0.2` | AutoGluon |

- 该子集有效独立池 **3.814** / 名义 5 (组内平均 Jaccard 0.078)
- 并集 **73 个号**, 按 size 定律期望命中 **18.25** 个
- P(至少一池 ≥50%) = **2.46%** (模拟)
- P(至少一池 ≥60%) = **0.05%** (模拟)

> 对照: 从最拥挤的一组里取同样 5 个方法, 有效独立池只有 **1.139** (并集 22 号) —— 互补优选多买到 **+2.67** 个有效池。
> 注意: 这不改变每注的期望 (仍是 `0.25 × size`), 改变的只是当日至少一池高命中的观测频率。

## ♻️ 冗余对 (Jaccard ≥ 0.60, 别当两注买)

| 方法 A | 方法 B | Jaccard |
|--------|--------|---------|
| AG_AutoETS_q0.5 | AG_AutoETS_qmean | 1.000 |
| AG_Chronos2SmallFineTuned_q0.5 | AG_Chronos2SmallFineTuned_qmean | 1.000 |
| AG_Chronos2_q0.5 | AG_Chronos2_qmean | 1.000 |
| AG_DirectTabular_q0.5 | AG_DirectTabular_qmean | 1.000 |
| AG_RecursiveTabular_q0.5 | AG_RecursiveTabular_qmean | 1.000 |
| AG_TemporalFusionTransformer_q0.5 | AG_TemporalFusionTransformer_qmean | 1.000 |
| AG_Toto2_q0.5 | AG_Toto2_qmean | 1.000 |
| AG_WeightedEnsemble_q0.5 | AG_WeightedEnsemble_qmean | 1.000 |
| DensityOpt_ag_blk3_core17_ag3_20 | DensityOpt_meta_regime_ag_20 | 1.000 |
| DensityOpt_ag_lstm_beta10_sel17_ov3_20 | DensityOpt_ag_weighted_a03b20_sel17_ov3_20 | 1.000 |

## 🤝 最互补对 (Jaccard 最低, 覆盖最广)

| 方法 A | 方法 B | Jaccard |
|--------|--------|---------|
| LSTM_h256_w10 | xLSTM_cov_h128_w7cov | 0.000 |
| E57_anti_overfit_20 | Sparse_Theta_s10 | 0.000 |
| DensityOpt_zone24_meta2_K10_top4_decay08_mean_20 | LSTM_h256_w7 | 0.000 |
| DensityOpt_zone24_meta2_K10_top4_decay08_mean_20 | FM_Timestral_mv | 0.000 |
| DensityOpt_triple_lstmHeavy_sel17_ov3_20 | LSTM_h256_w7 | 0.000 |
| DensityOpt_recency_top1_K3_20 | xLSTM_cov_h128_w7cov | 0.000 |
| DensityOpt_recency_d080_pure_20 | E57_anti_overfit_20 | 0.000 |
| DensityOpt_multi_majority_K5_of_M7 | LSTM_h256_w7 | 0.000 |
| DensityOpt_multi_majority_K5_cap22 | LSTM_h256_w7 | 0.000 |
| DensityOpt_multi_majority_K5_cap20 | LSTM_h256_w7 | 0.000 |
