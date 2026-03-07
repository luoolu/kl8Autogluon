# Task Plan: KL8 扩展回测与策略优化 (2026-03-05)

## Goal
执行从 2025-12-01 开始的 84 天全量扩展回测，验证模型在长期样本下的统计显著性，并通过 UltimateSelector v2.0 提供基于 LOO-CV 的最优选号推荐。

## Current Phase
Complete

## Phases

### Phase 1: 扩展回测执行
- [x] 编写并运行 `Tools/batch_backtest_expanded.py`
- [x] 解决离线模式下的模型加载问题 (HF_HUB_OFFLINE=1)
- [x] 完成 84 个日期的 high_quality 预设模型训练
- **Status:** complete

### Phase 2: 深度命中率分析
- [x] 运行 `Tools/prediction_analysis_v2.py` 生成 84 天分析报告
- [x] 验证 WeightedEnsemble 等核心模型的分位显著性 (p < 0.05)
- [x] 识别跨模型最优组合 (WE 0.3 + DeepAR 0.5)
- **Status:** complete

### Phase 3: 策略优化与推荐
- [x] 运行 `Tools/ultimate_selector.py` 利用 84 天回测数据更新权重
- [x] 生成 2026-03-05 的核心 8 码及 20 码推荐池
- [x] 更新 `findings.md` 和 `RELEASE_NOTES.md`
- **Status:** complete

## Key Questions
1. 84 天样本量是否足以证明模型有效性？ (是，p=0.0031 具有极强统计学意义)
2. 哪些模型分位最值得信赖？ (WE 0.3, WE 0.8, RT 0.9)

## Decisions Made
| Decision | Rationale |
|----------|-----------|
| 排除 AutoETS/Theta | 保证 80+ 序列并行训练的稳定性和效率 |
| 引入 LOO-CV 权重 | 自动适应模型近期波动，提升 Pool-20 稳定性 |
| 使用 HF 离线模式 | 绕过网络代理限制，确保模型顺利加载 |

## Errors Encountered
| Error | Attempt | Resolution |
|-------|---------|------------|
| HF 下载超时 | 1 | 设置 HF_HUB_OFFLINE=1 和 NO_PROXY |
| search_replace 失败 | 1 | 使用 bash 脚本直接覆写 findings.md |

## Notes
- 84 天回测数据已全部入库并保存在 Forecasted/kl8 对应日期目录下。
- 最新生成的 ULTIMATE_SELECTOR_REPORT.md 为当前最高优先级参考。
