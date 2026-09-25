# E149 预注册 — paperswithcode 时序预测 SOTA 官方实现 + 多方法融合 + 概率质量

写于 2026-09-25，**在全量运行之前**。代码 `run.py` / `analyze.py` / `metrics.py` 与本文件同一提交推送到 GitHub，
提交时间即公开时间戳。之后不改规则；若需改动，另起版本并注明。

## 背景与本次的新内容

- 同一类请求 E136（2026-07-27）已做过：paperswithcode.co 对自动客户端 403，改用 arXiv，按论文机制**重新实现**
  5 个 2026 年 7 月新架构，全部 NEGATIVE；E137 六种融合规则 NEGATIVE；E112/E115/E142 基础模型线 NEGATIVE。
- 本次页面抓取再次失败（HTTP 429，搜索与 Exa 渠道同样不可用）。因此按 paperswithcode 长期预测榜单
  （ETTh/ETTm/Weather/Electricity/Traffic 等）的经典方法族选模型，只用**已安装的官方实现**（NeuralForecast 3.1.6）。
- 新增的三点：① 14 个此前从未在本项目测过的官方实现，其中 8 个是**多变量**模型，结构上可以学习"80 选 20"的跨号码约束；
  ② 目标数 150 期（E136 为 50 期）；③ 首次用**恰当评分规则**（Brier、log-loss）衡量"预测质量"，而不只看命中数。

## 模型（超参事先固定，不在目标期上调参）

共同设置：`h=1`，`input_size=20`，`max_steps=200`，`loss=MSE`（输出即"该号被开出"的条件均值），`scaler_type=identity`，
`random_seed=20260925`，`devices=1`。

- 多变量（`n_series=80`）：iTransformer、SOFTS、TSMixer、TimeMixer、TimeXer（`patch_len=4`）、StemGNN、RMoK、XLinear
- 单变量：DLinear（`moving_avg_window=5`）、NLinear、TiDE、TimesNet、KAN、BiTCN
- 不含已测过的 NHITS / PatchTST / DeepAR（E91）。

## 评估协议

- 数据 `Data/kl8_data.csv`，时间轴为期号序位；目标为最近 **150** 期（截至 2026257）。
- NeuralForecast `cross_validation(n_windows=150, step_size=1, h=1, refit=10, val_size=0)`：每 10 期用截至当期的数据重训，
  其余期用最新历史直接预测；已核对源码，训练只用各窗口截止点之前的数据。
- 每期取得分最高的 20 个号（同分取小号，因此常数预测 = 固定票 {1..20}）。

## 融合（"综合多种先进方法"）

`ens_rank_mean_all`（全部模型排名平均，E137 中最好的规则）、`ens_rank_mean_multivariate`（仅多变量模型）、
`ens_prob_mean_all`（概率平均）、`ens_shrink_to_base_rate`（概率平均向 0.25 收缩，收缩系数只用此前各期的 Brier 逐期选取）。

## 对照（同一批目标期，不计入多重比较）

固定票 {1..20}（常数 0.25）、近 30 期热号频率、上期开奖号、逐期播种随机。

## 指标与检验

- 命中：平均命中 / 20，精确零分布（每期 Hypergeom(80,20,20) 独立卷积）单侧 p；8+ / 9+ 次数；前后各 75 期的均值。
- 概率质量：Brier（常数 0.25 恒为 0.1875）、Brier 技能分、log-loss（常数为 0.5623）；逐期配对差值的单侧 t 检验。
- 多重比较：14 个模型 + 4 个融合 = 18 项，命中与 Brier 两个族分别做 BH（α=0.05）。
- 退化诊断：日间换池率、分数离散度、等于固定票的天数、每期概率和（若学到约束应接近 20）。

## 判决规则

- **命中提升**（才会接入生产）：命中 BH q < 0.05，且平均命中高于固定票对照，且前后两半均值都 > 5。
- **概率质量提升**：Brier BH q < 0.05 优于常数 0.25，且 log-loss 低于常数。
- 若无任何项目通过：不向生产新增模型池（生产已有约 492 个方法、有效独立池约 4.3 个），如实记为 NEGATIVE。

## 事前预期（按项目既有证据）

KL8 为 i.i.d.（已 32 次确认）：预期无命中提升；学习模型的 Brier 不低于 0.1875；收缩系数趋近 0。
