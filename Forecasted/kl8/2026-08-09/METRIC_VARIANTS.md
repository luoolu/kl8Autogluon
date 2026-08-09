# Metric 变体预测对照 (E140) — 2026-08-09

> 生产的 `eval_metric` 仍然是 **SQL**（`predictions.csv`）。本页是把 AutoGluon 1.6 新增的 **MAEB / WAPEB / MQL** 各训一套后单独落盘的结果，只供对照，**不参与生产选号**。

> ⚠️ E140 实测结论（`experiments/e140_metric_selection/`，留出最后 200 期、6 个候选预测）：
> - **MQL ≡ WQL**：比值离散度 2.2e-16，排序完全一致 —— 只是重标定，不改变任何模型选择。
> - **MAEB / WAPEB 只读 `mean` 列**，对分位扇面宽窄完全不敏感（收窄一半/正确/放大一倍三者得分极差 0.00e+00），而下游号池吃的是 q0.1..q0.9。
> - 更关键：**MAEB/WAPEB 会把 E103 的等距梯子排到第 1 名**（梯子天然无偏，偏差惩罚项反而奖励它），用它们选型会把管线推向坍缩。

> 本页由 AutoGluon **1.6.1** 生成（生产是 1.5.0）。因此这里的模型集**包含 1.6 才有的 `Toto2`**，生产的 `predictions.csv` 里没有。


## 各 metric 选出的最优模型

| eval_metric | 最优模型 (验证集) | 训练出的模型数 |
|---|---|---:|
| **SQL**（生产） | — 见 `predictions.csv` | 11 |
| MAEB | `WeightedEnsemble` | 11 |
| WAPEB | `WeightedEnsemble` | 11 |
| MQL | `WeightedEnsemble` | 11 |

## WeightedEnsemble 号池 与生产 SQL 的重合度

对每个分位取 WeightedEnsemble 的 20 号池，和生产 SQL 的同分位号池比 Jaccard。

| 分位 | MAEB | WAPEB | MQL |
|---|---|---|---|
| q0.1 | 0.33 | 0.33 | 0.74 |
| q0.2 | 0.18 | 0.21 | 0.33 |
| q0.3 | 0.14 | 0.14 | 0.43 |
| q0.4 | 0.14 | 0.18 | 0.29 |
| q0.5 | 0.38 | 0.29 | 0.43 |
| q0.6 | 0.18 | 0.18 | 0.33 |
| q0.7 | 0.18 | 0.11 | 0.33 |
| q0.8 | 0.11 | 0.14 | 0.29 |
| q0.9 | 0.14 | 0.14 | 0.21 |

## 退化行过滤情况

`save_predictions` 会删掉与上期开奖 20/20 完全一致的行（统计模型 fallback 成 SeasonalNaive 时，其 `mean`/`q0.5` 就是复读上期）。缺失的分位即被过滤者。

| 文件 | 模型 | 缺失的分位 |
|---|---|---|
| predictions.csv (SQL) | `SeasonalNaive` | 0.5, mean |
| predictions_MAEB.csv | `AutoETS` | 0.5, mean |
| predictions_MAEB.csv | `DynamicOptimizedTheta` | 0.5, mean |
| predictions_MAEB.csv | `SeasonalNaive` | 0.5, mean |
| predictions_WAPEB.csv | `AutoETS` | 0.5, mean |
| predictions_WAPEB.csv | `DynamicOptimizedTheta` | 0.5, mean |
| predictions_WAPEB.csv | `SeasonalNaive` | 0.5, mean |
| predictions_MQL.csv | `AutoETS` | 0.5, mean |
| predictions_MQL.csv | `DynamicOptimizedTheta` | 0.5, mean |
| predictions_MQL.csv | `SeasonalNaive` | 0.5, mean |

---
**诚实底线**: 换 metric 不产生 edge。KL8 每号命中率恒为 25% (i.i.d. Bernoulli)，本页只用于观察不同选型目标会挑出什么模型/号池。
