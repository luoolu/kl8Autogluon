# 流水线健康检查 — 2026-11-14

状态：**正常**

基线：此前 14 份健康的全方法快照（2026-10-30 至 2026-11-13）；类别条目数低于中位数 90% 或归零，或近 7 份快照都有的模型今日全部缺失，即告警。自身告警过的日子不进入以后的基线。
告警表示当日有模型没有产出，报告照常生成但方法不完整。常见原因：依赖升级（torch 与 torchvision 不匹配）、GPU/NCCL 错误、上游预测文件缺失。排查：运行 `Tools/check_env_after_upgrade.py`，查看 `logs/cron_kl8.log` 中的“失败”。

|类别|今日条目数|基线中位数|状态|
|---|---:|---:|---|
|AutoGluon|108|105|正常|
|DensityOptimizer|199|199|正常|
|E57_MultiPool|3|1.5|正常|
|E97_Hyper|0|0|正常|
|FoundationTS|6|4|正常|
|LSTM|48|48|正常|
|LSTM_Cov|48|48|正常|
|NeuralForecast|2|2|正常|
|Sparse|5|5|正常|
|xLSTM|40|40|正常|
|xLSTM_Cov|40|40|正常|
