# 方向4: 引擎代码重构计划

## 当前状态
- `Tools/accuracy_first_engine.py`: 2406行, 28个函数
- 单文件包含: 信号计算、评分融合、选号策略、回测、报告生成

## 拆分方案

### 目标结构
```
Tools/
├── accuracy_first_engine.py    # 入口 + generate_report() (保留向后兼容)
├── engine/
│   ├── __init__.py             # 导出公共API
│   ├── config.py               # 常量、权重、阈值 (~60行)
│   ├── data.py                 # load_data, get_actual, load_predictions_raw (~60行)
│   ├── signals.py              # 所有信号计算函数 (~400行)
│   │   - compute_cross_model_signals
│   │   - compute_cross_quantile_signals
│   │   - compute_convergence_signals
│   │   - compute_enhanced_stat_signals
│   │   - compute_day_delta_signals
│   │   - compute_quantile_slope
│   │   - compute_prediction_stability
│   │   - compute_cross_family_consensus
│   │   - compute_triple_filter
│   ├── scoring.py              # hybrid_scoring + normalize (~200行)
│   ├── selection.py            # select_accuracy_first (~200行)
│   ├── backtest.py             # backtest + summarize + p-value (~250行)
│   └── report.py               # generate_report + verify_yesterday (~300行)
```

### 不变量
1. **零逻辑变更**: 拆分后输出必须与当前完全一致
2. **向后兼容**: `accuracy_first_engine.py` 保留所有公共导入
3. **回测基线**: 拆分前后 Top-5 = 29.5%, S*+ 结果完全相同

### 验证方法
1. 拆分前: 运行 `backtest(periods=201)`, 保存完整结果JSON
2. 拆分后: 运行相同回测, 逐字段对比
3. 日报告对比: 对同一天生成报告, diff为空

### 同时清理的废弃代码
- `we_freq_delta` 计算 (v5.0.0已禁用, 但每天仍执行)
- DOW/odd_even 计算 (已证伪, 仅保留raw数据)
- 历史版本注释 (v4.1→v4.7)
- `import numpy` 函数内重复导入

### 执行顺序
1. 保存基线回测结果
2. 创建 `engine/` 目录和模块
3. 逐模块迁移, 每步验证
4. 更新 `accuracy_first_engine.py` 为薄包装层
5. 最终全量回测验证

### 风险
- 循环导入 (signals → config, scoring → signals)
- 实验脚本中的直接导入需要更新路径

### 前置条件
- 方向2结果确认后, 如果决定简化评分层数, 应先简化再重构
  (避免重构5层代码后又删掉3层)
