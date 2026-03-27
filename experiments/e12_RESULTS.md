# E12: AutoGluon 1.5 模型优化实验 — 中间结果

**日期**: 2026-03-27
**状态**: CPU模式运行中, A/B完成, C~G进行中
**环境限制**: CUDA driver mismatch → GPU不可用, 纯CPU运行

## 实验配置

| 配置 | 说明 | time_limit | 状态 |
|------|------|-----------|------|
| A_baseline | 当前生产配置(high_quality) | 600s | ✅ 5天完成 |
| B_with_toto | +Toto模型 | 900s | ✅ 5天完成(Toto跳过) |
| C_best_quality | best_quality preset | 900s | 进行中 |
| D_all_models | 恢复AutoETS/Theta | 600s | 待运行 |
| E_tabular_heavy | 纯Tabular(大样本) | 600s | 待运行 |
| F_deep_only | 纯深度模型 | 600s | 待运行 |
| G_chronos2_full_ft | Chronos2全量fine-tune | 900s | 待运行 |

## 已完成结果 (5天: 3/22~3/26)

| 配置 | Top-5 | Top-10 | 模型数 | 训练时间 |
|------|-------|--------|-------|---------|
| A_baseline | 5/25=20% | 16/50=32% | 8 | ~440s |
| B_with_toto | 11/25=44% | 14/50=28% | 8 | ~525s |
| C_best_quality | 3/5=60% | 6/10=60% | 9 | ~652s |

**注意**: 5天样本远不足以得出统计结论, 以上差异在噪声范围内。

## 关键发现

### 1. Toto模型需要GPU
```
RuntimeError: Toto/W0 requires a GPU to run
```
当前环境CUDA driver mismatch, Toto无法运行。B配置实际=A(Toto跳过)。

### 2. CPU模式下Chronos2SmallFineTuned被跳过
所有配置中Chronos2SmallFineTuned因time_limit不足被跳过。
这意味着CPU测试缺少一个关键模型, 结果不能代表GPU生产环境。

### 3. best_quality多1个模型
C配置训练出9个模型(vs A的8个), 可能包含了AutoETS或额外的Chronos变体。

### 4. A和B的差异是训练随机性
B的Top-5=44% vs A=20%, 但Toto被跳过, 两者模型列表相同。
差异来自CPU模式下训练的非确定性(不同的随机种子/截断)。

## 环境问题

```
CUDA initialization: Unexpected error from cudaGetDeviceCount()
Error 803: system has unsupported display driver / cuda driver combination
```

需要修复CUDA driver才能:
- 运行Toto (151M参数, GPU-only)
- 完整fine-tune Chronos2
- 在合理时间内完成所有实验

## 后续建议

1. **修复GPU driver** → 重新运行全部7个配置
2. **Toto是最大的未探索机会** — 151M参数预训练模型, AG 1.5新增
3. **best_quality preset值得GPU测试** — auto nvw + refit可能改善
4. **5天样本不足** → GPU修复后应跑201天回测

## 临时结论

在GPU修复前, 无法充分评估AG 1.5的新能力。CPU模式下:
- 基础模型配置差异在5天内不显著
- 最关键的新功能(Toto)需要GPU
- 现有生产配置(high_quality + 9模型)在CPU下也能正常运行
