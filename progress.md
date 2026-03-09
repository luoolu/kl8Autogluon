# Progress Log

## Session: 2026-03-08

### Phase 0: 100期扩展任务启动
- **Status:** complete
- Actions:
  - 加载 `brainstorming`、`writing-plans`、`test-driven-development`、`planning-with-files`
  - 检查 planning files 和当前仓库状态
  - 确认 100 期目标不是简单文案更新，而是需要数据补齐 + pipeline 同步
- Files created/modified:
  - task_plan.md
  - findings.md
  - progress.md

### Phase 1: 覆盖范围与窗口定位
- **Status:** complete
- Actions:
  - 检查 `Forecasted/kl8` 目录，确认现有预测最早日期为 `2025-12-01`
  - 检查 `Data/kl8_data.csv`，确认当前最新开奖为 `2026-03-07`，100 期起点为 `2025-11-18`
  - 检查 `accuracy_first_engine.py`、`precision_selector.py`、`daily_precision_pipeline.py`、`batch_backtest_expanded.py` 的硬编码起点
- Files created/modified:
  - task_plan.md
  - findings.md
  - progress.md

### Phase 1: 数据更新 + 03-07验证
- **Status:** complete
- Actions:
  - 更新开奖数据至 2026-03-07 (issue 2026056)
  - 验证 03-07 预测: S级0/2, Top-5 1/5(20%), Top-20 3/20(15%) — 全面低于基线
  - 回避列表5/10被开出 — 严重失败
  - 遗漏号3/8(37.5%) — 最好的信号

### Phase 2: 代码审计 + Bug修复 (v4.0→v4.1)
- **Status:** complete
- 发现10个bug，修复6个关键bug:
  - **BUG1 HIGH**: CQ_信号匹配逻辑失败 → 改用精确+模糊双层匹配
  - **BUG2 HIGH**: 负信号集合为空(从不匹配) → 使用同一匹配函数
  - **BUG4 MED-HIGH**: 归一化反转负值域 → 改用rank-based归一化
  - **BUG6 LOW**: 跟随分析数据泄露 → range上限修正
  - **BUG8 MED**: 负信号惩罚硬悬崖 → 平滑过渡0.6~1.0
  - **BUG5 MED**: 文档不一致 → 统一S级阈值描述

### Phase 3: 87日全量回测
- **Status:** complete
- Bug修复后87日回测(2025-12-01~2026-03-07):
  - S级: 35.5%, p=0.0011** (84天有S号)
  - S+A: 33.9%, p<0.0001***
  - Top-10: 31.4%, p<0.0001***
  - 所有策略均高度显著，修复前Top-10 p=0.057→修复后p<0.0001

### Phase 4: 超期固定投注策略研究
- **Status:** complete
- 选10个号码固定投注一个月:
  - 10/10全命中: 概率1/891万 (不可能)
  - ≥7/10(30天): 34.2% (模型), 5.1% (随机) → 提升6.7x
  - ≥5/10(30天): 99.7% → 几乎确定
  - 87日实际最佳: 6/10 (5天达到此成绩)

### Phase 5: 03-08模型训练 + 报告
- **Status:** complete
- 训练9模型(600s, high_quality)
- Best: Chronos2SmallFineTuned
- 03-08选号: S级=[66], A级=[38,11,37,61,13,26,40]
- Top-5: [11,37,38,61,66]

### Phase 6: 100期回测完成 (2026-03-09)
- **Status:** complete
- Actions:
  - 扩展回测窗口到100期 (2025-11-19 ~ 2026-03-08)
  - 使用动态窗口解析 (`kl8Forecasting.backtest_window`)
  - 训练03-09模型，生成今日报告
  - 100期回测结果: S级33.7% (p=0.0002***), S+A 34.2% (p<0.0001***)
  - 所有策略高度显著 (p<0.001)
- Files modified:
  - findings.md (新增100期回测结果 + 量化分位密度研究计划)
  - KL8_QUANTILE_SYSTEM_INSIGHTS.md (更新为100期口径)
  - Forecasted/kl8/2026-03-09/ (今日报告)

### Phase 7: 量化分位密度分析研究计划
- **Status:** planned
- 研究目标: 识别哪些模型×分位在特定日期有高密度命中(9/20, 11/20)
- 5个阶段:
  1. 文献调研 + 特征工程
  2. 探索性分析 (识别高密度模式)
  3. 高级统计方法 (贝叶斯推断、熵分析、时序模式)
  4. 集成测试 (v4.2引擎)
  5. 可视化报告
- 目标: S级精度提升2pp (33.7%→35.7%+)

### Key Decisions
- v4.0→v4.1: 修复6个bug大幅提升回测可靠性
- 超期投注不建议追求10/10，改为5-6个核心号+3-4个辅助号
- 100期回测验证引擎稳定性，与87期结果高度一致
- 启动量化分位密度分析研究，探索高密度日预测方法
