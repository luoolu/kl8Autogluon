## KL8 彩票时间序列预测 v4.1.3

### Daily Pipeline Refresh for 2026-03-09 (2026-03-09)

#### 本轮更新

- **数据刷新**: `Data/kl8_data.csv` 更新到 `2026-03-08`
- **今日预测目标**: 新生成 `2026-03-09` 的全量预测与三条选号链路产物
- **版本升级**: Accuracy-First 引擎与项目元数据升级到 `v4.1.3`

#### 今日产物

- `Forecasted/kl8/2026-03-09/predictions.csv`
- `Forecasted/kl8/2026-03-09/predictions_detailed.csv`
- `Forecasted/kl8/2026-03-09/PRECISION_REPORT.md`
- `Forecasted/kl8/2026-03-09/daily_report.json`
- `Forecasted/kl8/2026-03-09/precision_selection.json`
- `Forecasted/kl8/2026-03-09/integrated_daily_report.json`

#### 今日 Accuracy-First 摘要

- `S级`: `[46, 69, 70, 73, 76]`
- `A级`: `[49]`
- `Top-10`: `[46, 47, 49, 53, 56, 69, 70, 73, 76, 80]`
- 100期回测窗口: `2025-11-19 ~ 2026-03-08`

#### 验证

- `python -m unittest discover -s tests -v`
- `python Tools/fetch_lottery_data.py`
- `python kl8Forecasting/kl8_forecasting.py`
- `python Tools/accuracy_first_engine.py --date 2026-03-09`
- `python Tools/precision_selector.py --date 2026-03-09`
- `python Tools/daily_precision_pipeline.py --date 2026-03-09`

---

## KL8 彩票时间序列预测 v4.1.2

### Rolling 100-Period Backtest Refresh + Pipeline Output Isolation (2026-03-08)

#### 核心更新

- **回测窗口扩展到最近 100 期**: 新增 `kl8Forecasting/backtest_window.py`，统一 CLI、日报、JSON、批量补数脚本的窗口解析逻辑
  - 默认窗口从固定 `2025-12-01` 改为“最近 100 期”
  - 当前真实窗口为 `2025-11-18 ~ 2026-03-07`
- **历史预测补齐**: 补生成 `2025-11-18` 至 `2025-11-30` 共 13 个预测目录，每天 9 模型 × 10 分位 = 90 行预测
- **pipeline 默认日期去硬编码**: `precision_selector.py` 与 `daily_precision_pipeline.py` 不再默认回落到过期的 `2026-03-06`
- **产物隔离**: `daily_precision_pipeline.py` 改为输出 `integrated_daily_report.json`，不再覆盖 Accuracy-First 的 `daily_report.json`
- **版本升级**: 引擎与项目元数据统一到 `v4.1.2`

#### v4.1.2 Accuracy-First 回测结果 (100期, 2025-11-18 ~ 2026-03-07)

| 策略 | Active/Eligible | SelPrec | Lift | p-exact | 显著性 |
|------|-----------------|---------|------|---------|--------|
| **S级** | **96/100** | **33.6%** | **+34.6%** | **0.0002** | **\*\*\*** |
| **S+A** | **100/100** | **34.1%** | **+36.2%** | **<0.0001** | **\*\*\*** |
| **Top-10** | **100/100** | **31.7%** | **+26.8%** | **<0.0001** | **\*\*\*** |
| Top-20 | 100/100 | 27.9% | +11.6% | 0.0004 | **\*\*\*** |

#### 其它 pipeline 100期同步结果

- **Precision Selector v2**
  - Tier-1(5号): 31.8%
  - Tier-2(10号): 29.4%
  - Full(20号): 29.1%
- **Integrated Precision v2**
  - Tier-1(5号): 31.0%
  - Tier-2(10号): 29.8%
  - Full(20号): 26.6%

#### 验证

- `python -m unittest discover -s tests -v`
- `python Tools/batch_backtest_expanded.py --periods 100 --workers 2 --preset high_quality --time-limit 300`
- `python Tools/accuracy_first_engine.py --backtest --backtest-periods 100`
- `python Tools/accuracy_first_engine.py --date 2026-03-08`
- `python Tools/precision_selector.py --date 2026-03-08`
- `python Tools/daily_precision_pipeline.py --date 2026-03-08`

---

## KL8 彩票时间序列预测 v4.1.1

### Accuracy-First Consistency Repair + Exact Significance + Test Baseline Restore (2026-03-08)

#### 核心修复

- **选号规则单一真值**: `Tools/accuracy_first_engine.py` 新增共享 `TIER_RULES` / `describe_tier_rule()`，消除“代码阈值”和“日报阈值”漂移
  - S级统一为 `cal>=10 && 2+维确认`
  - A级统一为 `cal>=5 && 2+维确认`
- **回测窗口统一**: 日报、CLI、JSON 输出统一使用 `2025-12-01` 作为默认回测起点
- **版本口径统一**: 引擎、日报、JSON、项目元数据统一升级到 `v4.1.1`

#### 统计验证升级

- **旧问题**: 之前日报里展示的是 56 日窗口，并使用逐日 precision 的 t-test；对动态池策略偏乐观
- **新方法**: 基于每日池大小的超几何分布，按天卷积，计算“总命中数”的**精确上尾 p 值**
- **新增指标**:
  - `Active / Eligible` 覆盖率
  - `SelPrec` 聚合选号精度 (`total_hits / total_pool`)
  - `p-exact` 精确显著性

#### v4.1.1 回测结果 (87日, 2025-12-01 ~ 2026-03-07)

| 策略 | Active/Eligible | SelPrec | Lift | p-exact | 显著性 |
|------|-----------------|---------|------|---------|--------|
| **S级** | **84/87** | **34.5%** | **+38.0%** | **0.0002** | **\*\*\*** |
| **S+A** | **87/87** | **34.2%** | **+36.9%** | **<0.0001** | **\*\*\*** |
| **Top-10** | **87/87** | **31.4%** | **+25.5%** | **<0.0001** | **\*\*\*** |
| Top-20 | 87/87 | 27.8% | +11.0% | 0.0014 | ** |

#### 自动化质量修复

- **新增 `accuracy_first_engine` 回归测试**
  - CQ 信号模糊匹配
  - 分层规则集中配置
  - 回测汇总 exact p-value / eligible-day 统计
- **恢复旧测试可执行性**
  - `test_prediction_analysis_v2_*` 兼容 `_archive/legacy_tools/prediction_analysis_v2.py`
  - `python -m unittest discover -s tests -v` 重新恢复全绿

#### 核心文件

| 文件 | 功能 | 版本 |
|------|------|------|
| `Tools/accuracy_first_engine.py` | 准确率优先主引擎 | v4.1.1 |
| `tests/test_accuracy_first_engine.py` | 引擎回归测试 | v1.0 |
| `Tools/precision_selector.py` | 校准模型信号 | v2.0 |
| `Tools/stats_analyzer.py` | 统计分析引擎 | v1.0 |
| `Tools/daily_precision_pipeline.py` | 融合选号 pipeline | v2.0 |
| `Tools/fetch_lottery_data.py` | 数据更新 | v1.0 |
| `Tools/run_daily.py` | 流水线编排 | v1.0 |
| `Tools/batch_backtest_expanded.py` | 批量回测 | v1.0 |
| `kl8Forecasting/kl8_forecasting.py` | AutoGluon 模型训练 | v2.0 |

---

## KL8 彩票时间序列预测 v4.1.0

### Accuracy-First Hybrid Engine + Bug修复 + 87日回测 (2026-03-08)

#### 核心引擎重写: accuracy_first_engine.py v4.1

- **四层混合架构**: 校准信号(50%) + 加权模型共识(20%) + 分位收敛度(10%) + 增强统计(20%)
- **模型质量加权**: 9级权重体系 DirectTabular(1.3) > WeightedEnsemble(1.25) > ... > DeepAR(0.6)
- **分位收敛度分析**: IQR衡量模型对每个位置的预测确信度
- **10维增强统计特征**: 遗漏概率/多周期频率偏差/分区Z-score/奇偶质合/和值约束/尾号均衡/星期条件/连号对/跨期跟随/AC值趋势
- **S/A/B/C四级选号**: 准确率优先，能找几个是几个，不强求凑20个

#### v4.1 关键Bug修复 (6项)

| Bug | 严重度 | 修复内容 |
|-----|--------|---------|
| CQ_信号匹配失败 | HIGH | 精确+模糊双层匹配函数 |
| 负信号集合始终为空 | HIGH | 使用统一匹配函数 |
| 归一化反转负值域 | MED-HIGH | 改用rank-based归一化 |
| 跟随分析数据泄露 | LOW | range上限修正 |
| 负信号惩罚硬悬崖 | MED | 平滑过渡0.6~1.0 |
| S级阈值文档不一致 | MED | 统一为cal>=10+2dims |

#### 87日全量回测 (2025-12-01 ~ 2026-03-07)

| 策略 | 平均号码数 | 精度 | p值 | 显著性 |
|------|-----------|------|-----|--------|
| **S级** | **3.4** | **35.5%** | **0.0011** | **\*\*** |
| **S+A** | **6.0** | **33.9%** | **<0.0001** | **\*\*\*** |
| **Top-10** | **10** | **31.4%** | **<0.0001** | **\*\*\*** |
| Top-20 | 20 | 27.8% | 0.0042 | ** |

修复前Top-10 p=0.057(不显著) → 修复后 **p<0.0001(高度显著)**

#### 超期固定投注策略研究(新增)

选10个号码固定投注30天:
- ≥5/10命中: 99.7%(模型) — 几乎确定
- ≥7/10命中: 34.2%(模型) vs 5.1%(随机) — 6.7倍提升
- ≥10/10全中: 1/891万 — 不可能

#### 仓库大清理

- Tools/ 从35个文件精简到8个核心文件
- 27个旧脚本 + 5个旧报告归档到 `_archive/`

#### 核心文件

| 文件 | 功能 | 版本 |
|------|------|------|
| `Tools/accuracy_first_engine.py` | 准确率优先主引擎 | v4.1 |
| `Tools/precision_selector.py` | 校准模型信号 | v2.0 |
| `Tools/stats_analyzer.py` | 统计分析引擎 | v1.0 |
| `Tools/daily_precision_pipeline.py` | 融合选号pipeline | v2.0 |
| `Tools/fetch_lottery_data.py` | 数据更新 | v1.0 |
| `Tools/run_daily.py` | 流水线编排 | v1.0 |
| `Tools/batch_backtest_expanded.py` | 批量回测 | v1.0 |
| `kl8Forecasting/kl8_forecasting.py` | AutoGluon模型训练 | v2.0 |

---

## KL8 彩票时间序列预测 v3.0.0

### Precision-First Engine + 84-Day Calibrated Backtest (2026-03-06)

- **v2.0 协变量模型**: 11个特征工程协变量(和值/奇偶/4分区/连号/尾号熵/星期/间隔/和值差分), 排除低效模型(AutoETS, DynamicOptimizedTheta)
- **84天扩展回测**: 2025-12-01~2026-03-05 全量 high_quality 回测, 9模型x10分位=90个预测集
- **校准信号系统**: 24个校准正负信号, 基于历史命中率加权
  - 最强: CM_q0.8_ge7 = 34.7% (+9.7pp)
  - 最强负: CM_q0.7_ge7 = 17.8% (-7.2pp)
- **精准选号引擎 v2.0**:
  - Tier-1(5号) 精度 32.0%, p=0.0006
  - Tier-2(10号) 精度 30.7%, p=0.0002
  - Tier-3(15号) 精度 28.2%, p=0.0097
- **量化分位画像**: 新增峰值分位/spread/单模型覆盖度分析
- **统计分析引擎**: 和值/跨距/分区/尾号/奇偶/质合/升平降/AC值/连号/遗漏
- **每日精准Pipeline**: `Tools/daily_precision_pipeline.py` 整合模型60%+统计40%

## KL8 彩票时间序列预测 v1.2.5

### 扩展回测与策略优化 (2026-03-05)

- **84天全量回测**：完成了从 2025-12-01 至今的 84 天连续回测，覆盖 1800+ 期数据。
- **多模型性能确认**：WeightedEnsemble 0.3/0.8 分位显著优于随机基准 (p < 0.05)。
- **终极选号器 v2.0 (UltimateSelector)**：LOO-CV 自适应权重分配，Pool-20 命中率 27.68% (p=0.0031)。
- **离线训练支持**：`HF_HUB_OFFLINE` 模式解决网络问题。

## KL8 彩票时间序列预测 v1.2.1

### 重大更新 (2026-02-27)

- **数据质量修复**：解决休市期间 `ffill` 数据污染问题。
- **综合回测框架 v6.0**：支持单模型、交集、并集及共形预测分析。
- **策略性能飞跃**：RecursiveTabular (0.3∩0.9) 交集策略命中率 35.8% (p=0.0006)。

## KL8 彩票时间序列预测 v1.1.0

### 基础功能

- 基于 AutoGluon TimeSeries 框架预测快乐8彩票20个号码
- 多模型集成（high_quality preset）
- 9个分位数概率预测
- 随机组合生成器 `Tools/random_combine.py`

### 使用方法

```bash
# 获取最新数据
python Tools/fetch_lottery_data.py

# 运行预测
python kl8Forecasting/kl8_forecasting.py

# 准确率优先日报 (v4.1.1)
python Tools/accuracy_first_engine.py --date 2026-03-08

# 回测验证
python Tools/accuracy_first_engine.py --backtest --backtest-start 2025-12-01
```
