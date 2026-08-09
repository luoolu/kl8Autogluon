# v4.68.0 — 升级 AutoGluon 1.6.1 + 修 Lightning matmul 回归 (TFT/DeepAR 静默失训)

用户 2026-08-09 追加: "predictions.csv 中为啥没新版本更新的 Toto-2 模型？AutoETS 模型的 0.5 分位去哪儿了？使用最新的 MQL 了吗？"、"都更新到 v1.6.1"、"不要 1.5 旧版本了"、"单独增加 MAEB、WAPEB、MQL 的预测结果文件并更新今天的结果"。

接 v4.67.0 (E140)。这一版把主 venv 升到 1.6.1，**并在升级过程中发现并修掉一个静默的生产回归**。

---

## 1. 三个提问的答案

| 问题 | 答案 |
|---|---|
| 为什么没有 Toto-2 | 当时生产还是 AG **1.5.0**，Toto2 是 1.6 才有的模型（`Chronos2` 有，因为它 1.5 就存在）|
| AutoETS 的 q0.5 去哪了 | 被既有的**复读行过滤**删了 —— AutoETS / DynamicOptimizedTheta 都 100% fallback 成 SeasonalNaive（E96），三者 `q0.5`/`mean` 与上期开奖 **20/20 完全一致**，其余分位只重合 4~7/20 故保留。3 模型 × 2 行 = 日志里"过滤 6 行退化预测"。**不是 bug** |
| 用 MQL 了吗 | 没有，且不该用。E140 已实测 **MQL ≡ WQL**（比值离散度 2.2e-16，排序完全一致）。生产维持 **SQL** |

## 2. 升级 AutoGluon 1.5.0 → 1.6.1

连带 `torch 2.9.1+cu128 → 2.13.0+cu130`、`transformers 4.57 → 5.14`、`gluonts 0.16 → 0.17`、`numpy → 2.3.5`。

新增 **`Tools/check_env_after_upgrade.py`**：冒烟测试 NeuralForecast `fit+predict`、xLSTM 前向、CUDA、以及 1.6 四个新指标是否齐备。**全部通过**，LSTM/xLSTM/NF 整条管线完好。

## 3. ⚠️ 修复：Lightning matmul 检查导致 TFT / DeepAR **静默**失训

这是本版最重要的内容。

**成因链**
1. AG 1.6 的 `high_quality` 预设新增了 `Chronos2SmallFineTuned`
2. 它微调时，HuggingFace `TrainingArguments(tf32=True)` 与 chronos2 自己的还原代码分别走了 torch 的**旧/新**两套 matmul 精度 API
3. `torch>=2.13` 检测到混用后，之后任何 `torch.get_float32_matmul_precision()` 都抛 `RuntimeError`
4. gluonts 建 Lightning Trainer 时必调 `_check_cuda_matmul_precision()` → **排在其后训练的 TFT 和 DeepAR 全部崩溃**
5. AutoGluon 只把异常降级成一句 warning 继续跑 —— **报告照常产出，静默少两个模型**

**对照实验**

| 场景 | TFT | DeepAR |
|---|---|---|
| 仅 TFT | ✅ | — |
| Chronos2SmallFineTuned 在前 | ❌ | ❌ |
| **+ 补丁** | ✅ | ✅ |

**为什么用 shim 而不是升 lightning 或删模型**
- 升 lightning **无效**：2.6.5 与 2.5.6 该函数代码一字不差（已比对上游源码）
- 删 `Chronos2SmallFineTuned` 只治标，换个会设 tf32 的模型就复发
- 该函数**唯一作用是打印一条 Tensor Cores 建议日志**，吞掉其 `RuntimeError` 零功能影响

`patch_lightning_matmul_check()` 刻意收紧：**只吞 `RuntimeError`**（其他异常照常抛出）、**幂等**、**没有 lightning 也不炸**。已接入 `kl8_forecasting` / `batch_backtest_expanded` / `metric_variant_predictions` 三个 AG 入口。新增 `tests/test_lightning_matmul_patch.py`（4 条）。

这是上游（chronos-forecasting / transformers / lightning / torch）的兼容问题，不是本项目的 bug；上游修好后可直接删掉。

## 4. 修复的实际影响 + Toto-2 判决

| | 修复前（9 模型） | 修复后（11 模型） |
|---|---|---|
| 集成权重 | `SeasonalNaive .39 / RecursiveTabular .36 / **Toto2 .24** / DOT .01` | `**TFT .58** / SeasonalNaive .31 / DeepAR .11` |
| WeightedEnsemble SQL | −0.5753 | **−0.5510**（+4.2%）|
| 滚动 BIAS | +0.496 ± 1.441 | **+0.027 ± 1.186** |
| 分位校准平均绝对偏差 | 2.8% | **2.4%** |

**Toto-2 判决：NEGATIVE。** 它先前那 0.24 权重是**填补 TFT 缺席造成的真空**，模型集补齐后**权重归 0**。leaderboard（SQL，越大越好）：

```
WeightedEnsemble          -0.5510
TemporalFusionTransformer -0.5806   <- 最佳单模型
SeasonalNaive             -0.5845
DeepAR                    -0.6266
...
Toto2                     -0.6872   <- 第 6
Chronos2                  -0.7068   <- 第 7
Chronos2SmallFineTuned    -0.7117   <- 第 8
```

**三个 1.6 基础模型全在下半区**，与 E112/E115"基础模型对本任务 NEGATIVE"一致（第 29 次确认）；TFT 独占 58% 则与 E96"WE=100%TFT"吻合。

## 5. 滚动 BIAS 改为按期聚类

v4.67.0 的滚动 BIAS 把 `n_cutoffs × 20` 当独立样本 —— 但同一期的 20 个值是**同一次开奖的顺序统计量**，那期开得低，20 个位置一起低。

改为按期聚类（每期先平均 20 个位置，再在期间求 t 区间）后，**标准误差了 2.9 倍**，结论从"存在系统性高估"**翻正为"无系统性偏差"**（+0.027，95%CI 含 0）。朴素算法会报一个假阳性。

同时把 AutoGluon 的单窗口 BIAS 显式标注为 `⚠ 噪声主导` —— `prediction_length=1` 时 `evaluate()` 只有一个窗口，BIAS 几乎完全由当期开得高低决定（实测它在两次运行间从 +2.449 摆到 +0.311）。

## 6. MAEB / WAPEB / MQL 变体预测文件

新增 **`Tools/metric_variant_predictions.py`**：用 1.6 新增的三个指标各训一套，单独落盘，**不改生产**。

输出 `predictions_MAEB.csv` / `predictions_WAPEB.csv` / `predictions_MQL.csv`（+ 各自 `_detailed.csv`）+ `METRIC_VARIANTS.md` + `metric_variants.json`。

对照结果印证 E140：**MAEB 与 WAPEB 每一格 Jaccard 都完全相同**（两者都是点预测指标，选出同一套模型）；**MQL 明显更贴近 SQL**（同为分位指标）。

## 7. `run_daily.py --force-train`

原逻辑见 `predictions.csv` 存在就跳过训练 —— 改了模型/指标/时间轴后会拿到旧结果（本次开发中实际踩到两次）。新 flag 先清掉 `ag_models/` 与旧产物再重训。

## 测试

`857 passed, 2 skipped`（+4 条 Lightning 补丁回归测试）。

## 诚实底线

本版**依然没有任何命中率提升**。修复带来的是**数据完整性**（少训两个模型 → 补回）与**诊断正确性**（假阳性偏差结论 → 更正）。KL8 仍是 i.i.d. Bernoulli(0.25)，返奖率 ~57.5%，永不宣称 edge。

值得记一笔的教训：**AutoGluon 把模型训练异常降级成 warning，报告照常产出**。若不是去数"训练出的模型数 9 而非 11"，TFT 会一直缺席而无人察觉。
