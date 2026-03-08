# KL8 彩票时间序列预测

基于 AutoGluon TimeSeries 的快乐8彩票号码预测项目。

## 项目简介

本项目使用 AutoGluon TimeSeries 框架对快乐8彩票的20个开奖号码进行时间序列预测。通过分析历史开奖数据，利用多种时间序列模型（包括统计模型和机器学习模型）生成概率预测。

## 功能特点

- **自动化数据处理**：自动识别并填充节假日造成的缺失数据
- **多模型集成**：使用 AutoGluon 的 `high_quality` preset，自动训练和集成多种模型
- **概率预测**：输出多个分位数（0.1-0.9）的预测结果
- **评估指标**：使用 WQL（Weighted Quantile Loss）作为评估指标
- **Accuracy-First 引擎**：融合校准信号、模型质量共识、分位收敛度和统计特征生成分层选号
- **历史回测验证**：支持最近 100 期滚动回测、覆盖率统计和精确显著性检验

## 项目结构

```
kl8Autogluon/
├── Data/
│   └── kl8_data.csv          # 历史开奖数据
├── Forecasted/
│   └── kl8/
│       └── YYYY-MM-DD/       # 按日期存储的预测结果
│           ├── predictions.csv
│           └── predictions_detailed.csv
├── Tools/
│   └── fetch_lottery_data.py # 数据获取工具
├── kl8Forecasting/
│   └── kl8_forecasting.py    # 主预测脚本
├── pyproject.toml            # 项目配置
└── README.md
```

## 安装依赖

```bash
# 使用 uv 安装依赖
uv sync

# 或使用 pip
pip install autogluon.timeseries pandas numpy
```

## 使用方法

### 1. 获取最新数据

```bash
python Tools/fetch_lottery_data.py
```

### 2. 运行预测

```bash
python kl8Forecasting/kl8_forecasting.py
```

预测结果将保存到 `Forecasted/kl8/YYYY-MM-DD/` 目录。
其中 Accuracy-First 日报输出为 `daily_report.json` / `PRECISION_REPORT.md`，
融合 pipeline 输出为 `integrated_daily_report.json`，避免报告互相覆盖。

### 3. 生成 Accuracy-First 日报

```bash
python Tools/accuracy_first_engine.py --date 2026-03-08
```

### 4. 运行 Accuracy-First 回测

```bash
python Tools/accuracy_first_engine.py --backtest --backtest-periods 100
```

## 预测配置

| 参数 | 值 | 说明 |
|------|-----|------|
| preset | `high_quality` | AutoGluon 预设，使用高质量模型 |
| eval_metric | `WQL` | 加权分位数损失 |
| quantile_levels | `[0.1, 0.2, ..., 0.9]` | 预测的分位数 |
| prediction_length | `1` | 预测未来1天 |

## 输出格式

预测结果 CSV 格式：

```
model,preset,timestamp,quantile,number_1,number_2,...,number_20
```

- `model`: 模型名称
- `preset`: 使用的预设
- `timestamp`: 预测时间戳
- `quantile`: 分位数（0.1-0.9 或 mean）
- `number_1` - `number_20`: 20个预测号码

## 数据说明

- **数据来源**：历史开奖数据
- **数据范围**：2020-10-28 至今
- **目标列**：`num_1` 到 `num_20`（20个开奖号码）
- **节假日处理**：使用前向填充（forward fill）处理缺失数据

## 技术栈

- Python 3.x
- AutoGluon TimeSeries
- Pandas
- NumPy

## 许可证

MIT License

## 作者

- **luoolu** - [GitHub](https://github.com/luoolu)
