# KL8 彩票时间序列预测

基于 AutoGluon TimeSeries + Accuracy-First 引擎的快乐8彩票号码预测系统。

## 项目概述

- **预测引擎**: v4.9.2 Accuracy-First Hybrid Engine
- **训练框架**: AutoGluon TimeSeries v1.5.0 (9模型, high_quality preset)
- **数据**: 1888期 (2020-10-28至今), 80选20
- **基线**: 25% (20/80)
- **回测**: S★+p2 47.1% (p<0.00001***), S★+sweet 49.6%, Top-5 34.3%

## 核心架构

```
5层评分融合:
  校准信号(40%) + 加权共识(17%) + 收敛度(10%) + 统计(18%) + 日间变动(15%)
→ 4维确认过滤 (校准+共识+Delta+统计)
→ S★/S/A/B/C 分层选号
→ 准确率优先, 能找几个是几个
```

## 项目结构

```
kl8Autogluon/
├── Data/
│   └── kl8_data.csv              # 历史开奖数据
├── Forecasted/
│   └── kl8/YYYY-MM-DD/           # 每日预测+报告
│       ├── predictions.csv       # 9模型×10分位预测
│       ├── PRECISION_REPORT.md   # 准确率优先日报
│       ├── daily_report.json     # 结构化报告
│       └── DAY_COMPARISON.md     # 日间分位对比
├── Tools/
│   ├── accuracy_first_engine.py  # v4.9.2 核心引擎
│   ├── run_daily.py              # 每日一键 pipeline
│   ├── fetch_lottery_data.py     # 数据抓取
│   ├── quantile_day_comparison.py # 日间对比
│   ├── all_signals_audit.py      # 全因子审查工具
│   ├── delta_signal_experiment.py # Delta信号实验
│   └── num_val_windows_experiment.py # AutoGluon配置实验
├── experiments/
│   ├── model_diversity/             # 模型多样性实验 (A-E配置)
│   │   ├── backtest_B/              # B组100天回测 (600s)
│   │   └── backtest_B_2400s/        # B组100天回测 (2400s)
│   └── tools/                       # 实验脚本 (20+)
├── kl8Forecasting/
│   ├── kl8_forecasting.py        # v3.0 训练+预测 pipeline
│   └── backtest_window.py        # 回测窗口管理
├── tests/                        # 单元测试
├── findings.md                   # 研究发现汇总
├── KL8_QUANTILE_SYSTEM_INSIGHTS.md # 系统洞察
└── docs/                         # 文档
```

## 快速开始

### 每日一键运行

```bash
python Tools/run_daily.py
```

自动执行: 抓取数据 → 训练模型 → 生成报告 → 日间对比

### 分步运行

```bash
# 1. 抓取最新开奖数据
python Tools/fetch_lottery_data.py

# 2. 训练模型+生成预测
python kl8Forecasting/kl8_forecasting.py

# 3. 生成准确率优先日报
python Tools/accuracy_first_engine.py --date 2026-03-16

# 4. 运行100期回测
python Tools/accuracy_first_engine.py --backtest --backtest-periods 100
```

## 预测配置

| 参数 | 值 | 说明 |
|------|-----|------|
| preset | `high_quality` | 9个模型 (TFT, DeepAR, Chronos2, etc.) |
| eval_metric | `WQL` | 加权分位数损失 |
| quantile_levels | `[0.1-0.9]` | 9个分位数 + mean |
| prediction_length | `1` | 预测下一期 |
| num_val_windows | `1` | 验证窗口数 (v4.9.2改, WQL最优) |
| covariates | 11个 | 2 known + 9 past |

## 回测结果 (100天, 2025-11~2026-03)

| 策略 | 命中率 | vs基线 | p值 |
|------|--------|--------|-----|
| S★+sweet | 49.6% | +24.6pp | *** |
| S★+HV | 47.3% | +22.3pp | *** |
| S★+p2 | 47.1% | +22.1pp | *** |
| S★+ | 43.3% | +18.3pp | *** |
| S级 | 35.6% | +10.6pp | *** |
| Top-5 | 34.3% | +9.3pp | *** |
| Top-20 | 28.3% | +3.3pp | *** |
| AVOID | 23.0% | -2.0pp | 有效 |

## 技术栈

- Python 3.11+
- AutoGluon TimeSeries 1.5.0
- PyTorch 2.9 + CUDA 12.8
- Pandas, NumPy, SciPy

## 许可证

MIT License

## 作者

- **luoolu** - [GitHub](https://github.com/luoolu)
