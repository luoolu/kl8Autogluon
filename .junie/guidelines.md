# KL8 Autogluon 项目规范

## 1. 项目概述

- **项目名称**：kl8autogluon
- **版本**：1.2.0
- **描述**：基于 AutoGluon TimeSeries 的快乐8彩票号码时间序列预测系统
- **Python 版本**：>= 3.11.4
- **包管理**：uv（使用 `uv sync` 安装依赖）
- **许可证**：MIT License
- **作者**：luoolu（[GitHub](https://github.com/luoolu)）

## 2. 项目结构

```
kl8Autogluon/
├── Data/                          # 数据目录
│   └── kl8_data.csv               # 历史开奖数据（2020-10-28 至今）
├── Forecasted/                    # 预测结果输出目录
│   └── kl8/
│       ├── YYYY-MM-DD/            # 按日期组织的预测结果
│       │   └── predictions.csv
│       ├── archive/               # 历史报告归档
│       └── *.md                   # 分析报告
├── kl8Forecasting/                # 核心预测模块（Python 包）
│   ├── __init__.py
│   ├── kl8_forecasting.py         # 主预测脚本
│   ├── advanced_selection_strategies.py  # 高级选号策略
│   ├── method_metrics.py          # 方法评估指标
│   ├── audit_utils.py             # 随机性审计工具
│   ├── dynamic_prob.py            # 动态概率更新（Beta-Bernoulli）
│   ├── k2_optimizer.py            # k=2/k=K 池过滤与惩罚
│   ├── pareto_utils.py            # Pareto 前沿多目标选择
│   └── ...                        # 回测、分析等子模块
├── Tools/                         # 独立工具脚本
│   ├── fetch_lottery_data.py      # 数据获取（爬虫）
│   ├── prediction_analysis_v2.py  # 预测分析 v2（主分析脚本）
│   ├── random_combine.py          # 随机组合生成器
│   ├── ultimate_selector.py       # 终极选号器
│   ├── consensus_selection.py     # 共识选号策略
│   ├── kk_strategy.py             # k中k 全中策略
│   └── ...                        # 其他分析与优化工具
├── tests/                         # 测试目录
│   ├── test_method_metrics.py
│   ├── test_prediction_analysis_v2_advanced_metrics.py
│   └── test_prediction_analysis_v2_trends.py
├── pyproject.toml                 # 项目配置
├── uv.lock                        # 依赖锁文件
├── README.md                      # 项目说明
├── RELEASE_NOTES.md               # 版本发布说明
├── findings.md                    # 研究发现
├── progress.md                    # 进度记录
└── task_plan.md                   # 任务计划
```

### 目录职责

| 目录/文件 | 职责 | 说明 |
|-----------|------|------|
| `kl8Forecasting/` | 核心预测模块 | 可作为 Python 包导入，含 `__init__.py` |
| `Tools/` | 独立工具脚本 | 通过命令行直接运行，含 `if __name__ == "__main__"` |
| `Data/` | 数据存储 | 仅存放 CSV 数据文件 |
| `Forecasted/` | 输出结果 | 预测 CSV 和分析报告，按日期子目录组织 |
| `tests/` | 单元测试 | 使用 unittest 框架 |

## 3. 编码规范

### 3.1 文件头部

核心模块文件（`kl8Forecasting/`）使用以下头部格式：

```python
#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""模块功能描述（英文或中文均可）。"""
```

主预测脚本（`kl8_forecasting.py`）额外包含作者信息块：

```python
#!/usr/bin/env python
# -*- coding: utf-8 -*-
# @Time    : 日期
# @Author  : luoolu
# @Github  : https://luoolu.github.io
# @Software: PyCharm
# @File    : 文件名
```

工具脚本（`Tools/`）可使用 `#!/usr/bin/env python3` 并以模块级 docstring 描述功能。

### 3.2 命名规范

| 元素 | 风格 | 示例 |
|------|------|------|
| 文件名 | snake_case | `fetch_lottery_data.py`、`prediction_analysis_v2.py` |
| 函数/方法 | snake_case | `load_and_preprocess_data()`、`build_we_baseline_pool()` |
| 变量 | snake_case | `target_cols`、`forecast_date` |
| 常量 | UPPER_SNAKE_CASE | `TOTAL_NUMBERS = 80`、`WINNING_COUNT = 20` |
| 类 | PascalCase | `TimeSeriesPredictor`（第三方库示例） |
| 私有函数 | 前缀下划线 | `_filter_numbers()`、`_unique()` |
| 数据列名 | snake_case | `num_1`、`item_id`、`timestamp` |

### 3.3 导入顺序

按以下分组排列，组间空一行：

```python
# 1. 标准库
import os
import sys
from datetime import timedelta
from pathlib import Path

# 2. 第三方库
import numpy as np
import pandas as pd
from scipy import stats

# 3. 本地模块
from kl8Forecasting.advanced_selection_strategies import select_numbers
```

### 3.4 类型注解

- 优先使用 Python 3.10+ 内置类型语法：`list[int]`、`dict[str, float]`、`set[int]`、`tuple[float, float]`
- 需要向前兼容时使用 `from __future__ import annotations`
- 复杂类型可使用 `typing` 模块：`Optional`、`Callable`、`Sequence`、`Iterable`
- 函数签名应包含类型注解（参数和返回值）

```python
# 推荐风格
from __future__ import annotations

def build_we_baseline_pool(q02_list: Sequence[int], q08_list: Sequence[int], size: int = 10) -> list[int]:
    ...
```

### 3.5 文档字符串（Docstring）

- 使用三引号 `"""` 格式
- 简单函数使用单行 docstring
- 复杂函数/模块使用多行 docstring
- 语言：中文或英文均可，同一文件内保持一致
- 模块级 docstring 可包含数学公式和策略说明

```python
def fetch_data(url):
    """从指定的 URL 获取数据"""
    ...

def pareto_front(
    items: Iterable[dict],
    maximize: Iterable[str] | None = None,
    minimize: Iterable[str] | None = None,
) -> list[dict]:
    """Return the Pareto-optimal subset of items.

    An item A dominates B if A is >= B on all maximize metrics and
    <= B on all minimize metrics, with at least one strict improvement.
    """
    ...
```

### 3.6 代码风格

- **缩进**：4 个空格
- **行宽**：无严格限制，但建议不超过 120 字符
- **空行**：顶层函数之间空两行，函数内逻辑块之间空一行
- **字符串**：优先使用单引号 `'`，f-string 用于格式化
- **路径处理**：核心模块使用 `pathlib.Path`，工具脚本可用 `os.path`
- **进度输出**：使用 `print()` 输出中文进度信息，格式如 `[1/4] 加载数据...`

### 3.7 项目路径引用

- **核心模块**：使用相对路径或 `Path(__file__).resolve().parent.parent` 定位项目根目录
- **工具脚本**：可使用硬编码项目根路径（如需）或 `Path(__file__)` 相对定位
- **推荐方式**：

```python
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = PROJECT_ROOT / "Data" / "kl8_data.csv"
FORECASTED_DIR = PROJECT_ROOT / "Forecasted" / "kl8"
```

## 4. 彩票领域常量

```python
TOTAL_NUMBERS = 80      # 号码池大小（1-80）
WINNING_COUNT = 20      # 每期开奖号码数量
BASELINE_HIT_RATE = 0.25  # 理论随机命中率 = 20/80
```

## 5. 测试规范

### 5.1 框架与命名

- 测试框架：**unittest**（标准库）
- 测试文件命名：`test_<模块名>.py` 或 `test_<模块名>_<功能>.py`
- 测试类命名：`Test<功能描述>`（PascalCase）
- 测试方法命名：`test_<被测行为>_<场景>`（snake_case，描述性）

```python
class TestMethodMetrics(unittest.TestCase):
    def test_build_we_baseline_pool_prefers_intersection_then_q02_then_q08(self):
        ...

    def test_full_hit_flag_subset(self):
        ...
```

### 5.2 测试组织

- 测试文件放在 `tests/` 目录下
- `kl8Forecasting/` 模块的测试直接通过包导入：`from kl8Forecasting import method_metrics`
- `Tools/` 脚本的测试通过 `importlib.util` 动态加载模块

```python
# Tools 脚本的测试加载方式
def load_prediction_analysis_module():
    module_path = Path(__file__).resolve().parents[1] / "Tools" / "prediction_analysis_v2.py"
    spec = importlib.util.spec_from_file_location("prediction_analysis_v2", module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
```

### 5.3 运行测试

```bash
# 运行所有测试
python -m unittest discover -s tests

# 运行单个测试文件
python -m unittest tests/test_method_metrics.py
```

## 6. 数据规范

### 6.1 输入数据（`Data/kl8_data.csv`）

| 列名 | 类型 | 说明 |
|------|------|------|
| `issue` | str | 期号 |
| `date` | str (YYYY-MM-DD) | 开奖日期 |
| `num_1` ~ `num_20` | int | 20 个开奖号码（1-80） |

### 6.2 预测输出（`Forecasted/kl8/YYYY-MM-DD/predictions.csv`）

| 列名 | 类型 | 说明 |
|------|------|------|
| `model` | str | 模型名称 |
| `preset` | str | AutoGluon 预设 |
| `timestamp` | str | 预测时间戳 |
| `quantile` | str | 分位数（0.1-0.9 或 mean） |
| `number_1` ~ `number_20` | int | 20 个预测号码 |

### 6.3 节假日处理

- 检测日期序列中的缺失日期
- 使用前向填充（ffill）处理节假日缺失数据
- 序列开头缺失使用后向填充（bfill）

## 7. Git 规范

### 7.1 .gitignore 规则

以下内容应被忽略：
- Python 编译文件：`__pycache__/`、`*.pyc`
- 虚拟环境：`.venv/`、`venv/`
- IDE 配置：`.idea/`、`.vscode/`
- AutoGluon 模型文件：`**/ag_models/`（文件体积大）
- OS 文件：`.DS_Store`、`Thumbs.db`

### 7.2 提交规范

- 预测结果（`Forecasted/`）按日期目录提交
- 大型模型文件（`ag_models/`）不入库
- 数据文件（`Data/kl8_data.csv`）跟踪入库

## 8. 运行工作流

### 日常预测流程

```bash
# 1. 获取最新开奖数据
python Tools/fetch_lottery_data.py

# 2. 运行时间序列预测
python kl8Forecasting/kl8_forecasting.py

# 3. 运行预测分析
python Tools/prediction_analysis_v2.py

# 4.（可选）生成选号策略
python Tools/ultimate_selector.py
python Tools/consensus_selection.py
```

### 预测配置参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `preset` | `high_quality` | AutoGluon 模型预设 |
| `eval_metric` | `WQL` | 加权分位数损失 |
| `quantile_levels` | `[0.1, 0.2, ..., 0.9]` | 预测分位数 |
| `prediction_length` | `1` | 预测未来天数 |

## 9. 文档规范

- **README.md**：项目总体说明
- **RELEASE_NOTES.md**：版本发布记录，使用 emoji 标记功能类型
- **findings.md**：研究发现和数据分析结论
- **progress.md**：开发进度跟踪
- **task_plan.md**：任务规划
- 分析报告存放在 `Forecasted/kl8/` 目录下，使用 Markdown 格式
- 文档语言：**中文**为主
