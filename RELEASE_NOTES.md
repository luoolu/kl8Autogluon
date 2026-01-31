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
