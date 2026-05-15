# KL8 彩票时间序列预测

基于 AutoGluon TimeSeries + Accuracy-First 引擎的快乐8彩票号码预测系统。

## 项目概述

- **预测引擎**: **v6.20.0** — Accuracy-First + 变长高概率选号 (E54) + xLSTM (E55) + 多池 Vote Anti-overfit (E57)
- **训练框架**:
  - AutoGluon TimeSeries v3.0 (9 model × 10 quantile = 90 predictors)
  - BiLSTM 多窗口 (5 hidden × 8 window = 40 predictors)
  - **xLSTM** (arXiv 2405.04517, 4 embedding × 6 window = 24 predictors)
- **数据**: 1922 期 (2020-10-28 ~ 至今), 80 选 20
- **基线**: 25% (20/80), KL8 返奖率天花板 71%
- **变长高概率** (E54): 154 predictor 加权共识 + Monte Carlo null → strict/moderate/Bonferroni 三层
- **历史主策略**: N=9 calibrated_combo lift 2.32× CI [0.72, 4.78] (E51, ★★★)

## 核心架构

```
【预测层】 AG 90 quantile   +  LSTM 40 config  +  xLSTM 24 config  =  154 predictors
           (Forecasted/kl8/YYYY-MM-DD/predictions.csv + lstm/xlstm_predictions.csv)

【准确率优先引擎 v6.15】  5 层评分融合  →  S★/S/A/B/C 分层选号
    校准信号(40%) + 加权共识(17%) + 收敛度(10%) + 统计(18%) + 日间变动(15%)

【E54 高概率变长 picker】 historical-weighted vote  →  Monte Carlo null  →  3-tier pools
    Bonferroni 极严格 (p<0.00013) / Strict (p<0.01) / Moderate (p<0.05) / Top-20 兜底

【E53 Jackpot 组合池】    cell10 ∪ jack10 = 150 组/天, 每组 9/10 号码
    tail P(≥7)=35% CI[23%,48%], 独立于 LSTM (r=-0.06)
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
