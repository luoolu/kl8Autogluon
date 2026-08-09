# v4.67.0 — E140: 修掉 AG 时间轴 67.3% NaN 膨胀 + eval_metric 定为 SQL

用户 2026-08-09: "https://github.com/autogluon/autogluon 已经更新了，使用最新的 TimeSeries 的 Features，使用最新的最适合该场景的 forecasting metrics"、"整体全面更新"、"SQL 还是老的，MAEB and WAPEB、MQL 看看"、"使用 issue 作为 time axis"。

跟进 AutoGluon 1.5.0 → 1.6.1 的过程中，**先挖出了一个一直在生产里的时间轴 bug**，然后用实测否掉了 1.6 的三个新指标。

---

## 1. 生产级 bug：issue 轴被 AutoGluon 补成 67.3% 空行

`kl8_forecasting.py` 把**期号原值**当时间戳（`_ts_index = issue`），predictor 声明 `freq='ns'`。
期号跨年会跳变：`2025xxx → 2026001`，实测 **6 处跳变、最大跳幅 936**。

AutoGluon 在 `predictor.py:317-319`

```python
if data_freq != self.freq:
    df = df.convert_frequency(freq=self.freq)
```

会把不规则轴重采样成等间隔，于是每个跨年缺口被补成几百行空数据：

| | 修复前 | 修复后 |
|---|---|---|
| 每序列步数 | **6210** | **2031**（= 真实开奖期数） |
| target NaN 比例 | **67.29%** | **0.00%** |

**修复**：时间轴仍然是 issue（**不是 date** —— E95 的结论不变），但改用**期号序位**
（`np.arange(len(df))`）—— 期号的严格单调重标号，顺序与期号完全一致但没有跨年缺口。
期号原值移到 `_issue` 列保留，供报表/join 使用。

**影响面**：同一模式在三个文件里，已全部修复
- `kl8Forecasting/kl8_forecasting.py`（生产日报主管线）
- `Tools/batch_backtest_expanded.py`（回测）
- `Tools/sparse_stat_predictor.py`（E90 稀疏统计模型，80 条 EWM 序列）

**明确排除**：`Tools/neural_forecast_predictor.py` 实测**不受影响** —— NeuralForecast
按行处理不补缺口（构造 936 跳变的样例验证：输入 10 行 → 内部仍 10 步），故未改动。

> ⚠️ 这意味着 E96 之后所有 AG 侧结果都是在 67% 空行的数据上训出来的。
> "AG 长期 ≈ 随机"（E100）的方向不变（那是 i.i.d. 决定的），但 **AG 各模型之间的历史相对排名不可再引用**。

## 2. AG 1.6 的三个新指标：实测全部不适用

`experiments/e140_metric_selection/compare_metrics.py` —— 真实数据留出最后 200 期，
构造 6 个候选预测（climatology / 扇面收窄一半 / 扇面放大一倍 / +3 偏移 /
E103 等距梯子 / 复读上期），逐指标打分。

| 新指标 | 判决 | 证据 |
|---|---|---|
| **MQL** | ≡ 现有的 WQL | WQL/MQL 比值在 6 个候选上恒定，**离散度 2.2e-16**，排序完全一致。WQL 分母 `Σ\|y\|` 与模型无关 → MQL 只是重标定，**换过去不改变任何模型选择** |
| **MAEB** | 看不见分位扇面 | 只读 `mean` 列。收窄一半 / 正确 / 放大一倍三种扇面得分**极差 0.00e+00** |
| **WAPEB** | 同上，且更危险 | 与 MAEB 一样对扇面无感；**并把 E103 的等距梯子排到第 1 名**（梯子天然无偏 BIAS=0.0095，偏差惩罚项反而奖励它）→ 用它选型会把管线**推向坍缩** |
| **BIAS** | 只能当诊断 | `evaluate_only`（optimum=0，两侧都算差），不能作 eval_metric；但能抓出 +3 偏移 (3.47) 和复读上期 (2.71) |

下游号池吃的是 q0.1..q0.9 整个扇面，用只看 `mean` 的指标选型 = 对着用不到的那一列优化。

## 3. 结论：eval_metric = WQL → **SQL**

20 个位置在号池里各占 1 个槽位，理应等权。各位置对 metric 的贡献占比：

| metric | max/min | 最重 / 最轻 |
|---|---|---|
| WQL（原生产） | **2.81x** | num_11 6.23% / num_1 2.22% |
| MQL（1.6 新增） | 2.81x（与 WQL 同一条曲线） | 同上 |
| **SQL** | **1.19x** | num_20 5.48% / num_1 4.59% |

SQL 按各序列自身的 lag-1 绝对误差 `a_i` 归一 → 接近等权，且是覆盖整个分位扇面的
proper scoring rule。配 `eval_metric_seasonal_period=1`（顺序统计量无周期性）。

**SQL 不是 1.6 新增的（1.5 就有）—— 但它才是对的。** 已同步到 `dlt` / `ssq` /
`sparse` 三条兄弟管线（sparse 因 `quantile_levels=[0.5]` 且 80 条序列尺度一致，
a_i 极差仅 1.17x，换指标影响很小，主要是保持一致）。

## 4. 新增诊断报表 `forecast_diagnostics.json`

`report_forecast_diagnostics()`，不参与模型选择，只回答"当天这批分位预测能不能信"：

- **多指标评分** SQL / WQL / MASE / RMSSE +（AG≥1.6）MQL / MAEB / WAPEB / **BIAS**。
  版本自适应（1.5 下自动跳过并说明）。盯坍缩的信号 = "BIAS 极小 + SQL 变差"同时出现。
- **分位扇面校准**（此前从未测过的维度）：最近 30 期滚动单步预测，统计每个 q 的
  实际覆盖率 `P(y ≤ q̂)`。号池直接吃扇面，扇面偏窄会系统性漏号。

2026-08-09 实测（600 个观测）：平均绝对偏差 **2.4%**，下尾略欠覆盖、q0.8 超覆盖 5.0% → 校准良好。

## 5. 升级策略：主 venv 保持 AG 1.5.0

升 1.6.1 会连带把 `torch 2.9.1+cu128 → 2.13.0+cu130`、`numpy → 2.3.5`、
`transformers → 5.14`，波及 LSTM/xLSTM/NeuralForecast 整条日报管线。
1.6.1 装在独立 `.venv-ag16/` 验证：**API 兼容，现有数据准备 + predictor 参数原样可跑**，
四个新指标均可评分，修复在 1.6 下同样生效（NaN 0.0000）。
1.6 的 `high_quality` 默认模型集新增了 **Chronos2 / Chronos2SmallFineTuned / Toto2**
（按 E112/E115，基础模型线对本任务已多次 NEGATIVE，未纳入生产）。

**上面两项修复都不依赖升级** —— SQL 在 1.5 就有，NaN bug 与版本无关。

## 6. 其他

- 更正 `CLAUDE.md`：KL8 返奖率 **~57.5%**（非此前记的 ~71%）—— E139 已用两种独立方法从
  `extra_*` 兑奖列实测，10 种"选 N"玩法全部落在 56.8~58.7%。

## 测试

`853 passed, 2 skipped`。新增回归测试
`test_year_boundary_does_not_inflate_axis_with_nans` —— 构造跨年数据，断言按 `freq='ns'`
重采样后 **0 NaN**，把这个 bug 钉死。

## 诚实底线

本次**没有任何命中率提升**，也不应该有：KL8 仍是 i.i.d. Bernoulli(0.25)。
修的是**数据正确性**（67% 空行）与**选型目标的对齐度**（等权 + 覆盖扇面），
以及新增了一个此前完全缺失的**校准可观测性**。返奖率 ~57.5%，永不宣称 edge。
