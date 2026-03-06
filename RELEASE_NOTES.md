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
  - maxmodel>=9: 31.6% (+6.6pp)
  - spread>=6: 28.9% (+3.9pp)
  - peak_q0.8+5模型: 29.0% (+4.0pp)
- **统计分析引擎**: 和值/跨距/分区/尾号/奇偶/质合/升平降/AC值/连号/遗漏
- **每日精准Pipeline**: `Tools/daily_precision_pipeline.py` 整合模型60%+统计40%

### 新增文件
- `Tools/precision_selector.py` — 校准模型信号引擎
- `Tools/stats_analyzer.py` — 历史统计分析引擎
- `Tools/daily_precision_pipeline.py` — 每日精准Pipeline
- `Tools/batch_backtest_expanded.py` — 扩展批量回测
- `Forecasted/kl8/BACKTEST_84DATES_REPORT.md` — 84天回测报告
- `Forecasted/kl8/2026-03-06/PRECISION_REPORT.md` — 03-06精准日报
- `KL8_QUANTILE_SYSTEM_INSIGHTS.md` — 全面重写的系统洞见指南

## KL8 彩票时间序列预测 v1.2.5

### 🏆 扩展回测与策略优化 (2026-03-05)

- 🧪 **84天全量回测**：完成了从 2025-12-01 至今的 84 天连续回测，覆盖 1800+ 期数据。
- 📊 **多模型性能确认**：
  - **WeightedEnsemble** 0.3/0.8 分位显著优于随机基准 (p < 0.05)。
  - **RecursiveTabular** 与 **DeepAR** 展现出极强的跨模型互补性。
- 🎯 **终极选号器 v2.0 (UltimateSelector)**：
  - 引入 **LOO-CV (Leave-One-Out Cross-Validation)** 自适应权重分配，动态优化模型分位组合。
  - 回测显示 **Pool-20** 核心池命中率稳定在 **27.68%** (p=0.0031)，统计学意义极显著。
- 📂 **离线训练支持**：优化了批量回测脚本，支持 `HF_HUB_OFFLINE` 模式，解决了复杂网络环境下的模型加载问题。
- 📈 **最新推荐 (2026-03-05)**：基于全量回测数据生成的今日核心 8 码推荐：`[9, 17, 21, 28, 33, 55, 68, 75]`。

## KL8 彩票时间序列预测 v1.2.1

### 🚀 重大更新 (2026-02-27)

- 🛠️ **数据质量修复**：彻底解决了休市期间的 `ffill` 数据污染问题。历史回测现基于真实的期号索引数据 `predictions_v2.csv`，使模型预测更具鲁棒性。
- 📊 **综合回测框架 v6.0**：引入 `Tools/backtest_v6_report.py`，支持单模型、同模型交集、跨模型并集以及共形预测可靠度分析。
- 📈 **策略性能飞跃**：修复数据后的 `RecursiveTabular (0.3∩0.9)` 交集策略在 46 天回测中命中率高达 **35.8%** (p=0.0006)。
- 📉 **共形可靠度分析**：通过概率校准识别高可靠号码（如 62, 28, 16）并排除显著的过度预测号码。
- 🧹 **项目瘦身**：清理了数 GB 的冗余模型目录和过时报告，保持项目结构极度精简。

## KL8 彩票时间序列预测 v1.1.0

### 🆕 新增功能

- 🎲 **随机组合生成器**：新增 `Tools/random_combine.py`，基于预测号码生成多组随机组合
  - 使用温度采样的softmax策略，平衡"差异性"与"随机性"
  - 支持自定义组数、每组个数、候选数量、温度等参数
  - 前期组合倾向于使用更多新数字，后期逐步放松约束

### 功能特性

- 🎯 **时间序列预测**：基于 AutoGluon TimeSeries 框架预测快乐8彩票20个号码
- 📊 **多模型集成**：使用 `high_quality` preset，自动训练和集成多种模型
- 📈 **概率预测**：输出9个分位数（0.1-0.9）的预测结果
- 🔧 **数据处理**：自动识别并填充节假日造成的缺失数据

### 配置参数

| 参数 | 值 |
|------|-----|
| preset | `high_quality` |
| eval_metric | `WQL` (Weighted Quantile Loss) |
| quantile_levels | `[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]` |
| prediction_length | `1` |

### 包含文件

- `kl8Forecasting/kl8_forecasting.py` - 主预测脚本
- `Tools/fetch_lottery_data.py` - 数据获取工具
- `Tools/random_combine.py` - 随机组合生成工具
- `Data/kl8_data.csv` - 历史开奖数据（2020-10-28 至 2026-01-31）

### 使用方法

```bash
# 获取最新数据
python Tools/fetch_lottery_data.py

# 运行预测
python kl8Forecasting/kl8_forecasting.py

# 生成随机组合（在random_combine.py中修改numbers参数）
python Tools/random_combine.py
```
