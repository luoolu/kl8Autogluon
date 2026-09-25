# 流水线健康检查 — 2026-09-23

状态：**⚠️ 异常：有方法类别骤降、归零或整模型消失**

基线：此前 14 份健康的全方法快照（2026-09-02 至 2026-09-15）；类别条目数低于中位数 90% 或归零，或近 7 份快照都有的模型今日全部缺失，即告警。自身告警过的日子不进入以后的基线。
告警表示当日有模型没有产出，报告照常生成但方法不完整。常见原因：依赖升级（torch 与 torchvision 不匹配）、GPU/NCCL 错误、上游预测文件缺失。排查：运行 `Tools/check_env_after_upgrade.py`，查看 `logs/cron_kl8.log` 中的“失败”。

|类别|今日条目数|基线中位数|状态|
|---|---:|---:|---|
|AutoGluon|62|104|骤降|
|DensityOptimizer|199|199|正常|
|E97_Hyper|1|1|正常|
|FoundationTS|2|4|骤降|
|LSTM|48|48|正常|
|LSTM_Cov|48|48|正常|
|NeuralForecast|0|2|归零|
|Sparse|6|6|正常|
|xLSTM|40|40|正常|
|xLSTM_Cov|40|40|正常|

消失的模型（近期每份健康快照都有、今日一个条目都没有）：

- AutoGluon：`AG_Chronos2`、`AG_Chronos2SmallFineTuned`、`AG_DeepAR`、`AG_TemporalFusionTransformer`（共 40 个条目）
- FoundationTS：`FM_TimesFM3_ft`、`FM_TimesFM3_mv_ft`（共 2 个条目）
- NeuralForecast：`NF_DeepAR_Bernoulli`、`NF_PatchTST_MAE`（共 2 个条目）
