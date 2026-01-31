## KL8 彩票时间序列预测 v1.0.0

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
- `Data/kl8_data.csv` - 历史开奖数据（2020-10-28 至 2026-01-30）

### 使用方法

```bash
# 获取最新数据
python Tools/fetch_lottery_data.py

# 运行预测
python kl8Forecasting/kl8_forecasting.py
```
