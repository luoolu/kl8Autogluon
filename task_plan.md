# Task Plan: 扩展回测到100期并更新 Pipeline (2026-03-08)

## Goal
将当前以 87 期为主的回测与报告链路扩展到 100 期，并同步更新生成/分析 pipeline、默认窗口、测试与产出文件。

## Current Phase
Phase 1

## Phases

### Phase 1: 现状确认与范围界定
- [x] 确认 100 期窗口对应的真实起点
- [x] 确认现有预测文件覆盖范围
- [x] 定位 pipeline 中写死的回测起点与样本口径
- **Status:** complete

### Phase 2: 测试先行
- [ ] 为“动态 100 期窗口”添加失败测试
- [ ] 为 pipeline 默认窗口/报告文案添加失败测试
- [ ] 验证测试因缺少实现而失败
- **Status:** in_progress

### Phase 3: 实现与数据补齐
- [ ] 将核心回测逻辑改为默认使用 100 期窗口
- [ ] 同步更新 `accuracy_first_engine.py`、`precision_selector.py`、`daily_precision_pipeline.py`、`batch_backtest_expanded.py`
- [ ] 补齐 `2025-11-18` ~ `2025-11-30` 缺失预测数据
- **Status:** pending

### Phase 4: 产出更新
- [ ] 重跑关键回测与日报
- [ ] 更新 release notes / README / 相关产物
- [ ] 必要时更新版本号
- **Status:** pending

### Phase 5: 验证与交付
- [ ] 跑全量测试
- [ ] 复核 100 期结果与默认窗口一致
- [ ] 总结变更与风险
- **Status:** pending

## Key Questions
1. 默认窗口应写死成 `2025-11-18`，还是按“最新可用 100 期”动态计算？
2. 现有 pipeline 是否只需切换默认窗口，还是必须重算历史预测样本？
3. 哪些文档/报告必须更新到 100 期口径，才能避免再次口径漂移？

## Decisions Made
| Decision | Rationale |
|----------|-----------|
| 100 期起点以数据动态倒推，而不是手工记忆 | 当前最新开奖为 2026-03-07，对应 100 期起点为 2025-11-18；动态计算更稳妥 |
| 必须补齐 `2025-11-18` ~ `2025-11-30` 的预测数据 | 现有 `Forecasted/kl8` 目录从 2025-12-01 才开始，无法直接声称 100 期回测 |
| 先改测试，再改实现 | 遵循 TDD，避免再次引入口径回归 |

## Errors Encountered
| Error | Attempt | Resolution |
|-------|---------|------------|
|       | 1       |            |

## Notes
- 现有 `accuracy_first_engine.py` 默认窗口仍是 `2025-12-01`。
- `precision_selector.py`、`daily_precision_pipeline.py`、`batch_backtest_expanded.py` 也存在同样的硬编码起点。
