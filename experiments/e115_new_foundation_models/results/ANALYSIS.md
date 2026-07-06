# E115 — 新一代时序基础模型无泄漏评测 (2026-07-06)

## 背景

用户要求跟进 paperswithcode 时序预测最新方法并应用到 kl8 pipeline。
E112 已测 TiRex / TimesFM-2.5 / Moirai-MoE（全部无优势）。本轮测 E112 之后
发布的两个 GIFT-Eval 顶级模型：

- **Moirai 2.0** (Salesforce, 2025-08): decoder-only + quantile loss + 多 token
  预测，发布时 GIFT-Eval MASE 第一。
- **Sundial** (THUML, ICML 2025): flow-matching 生成式 TSFM，输出原始样本
  （样本均值即事件概率，天然适配 0/1 Bernoulli 目标）。

## 评测契约（与 E112 完全一致）

- issue 轴数据（E95：date 轴有 11+ 市场休市缺口），1997 期。
- 100 期 walk-forward，context 严格早于 target（无泄漏）。
- context_len=512；每期输出 80 维分数 → top-20 池 → 与实际开奖比对。
- 判据：mean_rate 的 95% CI 下界 > 0.25 才算有优势（i.i.d. 基线）。

## 结果

| 模型 | mean_rate | 95% CI | max hits | days≥10 | 判定 |
|------|-----------|--------|----------|---------|------|
| Moirai-2.0-R-small (多变量) | 0.230 | 0.216–0.244 | 8 | 0 | ❌ 显著低于基线 |
| Sundial-base-128m (80×单变量, 20样本) | 0.2495 | 0.234–0.267 | 10 | 1 | ❌ CI 覆盖 0.25，无优势 |
| i.i.d. 基线 | 0.250 | — | — | — | — |

第 **16、17 次**独立确认 kl8 号码序列 i.i.d.。Moirai 2.0 甚至显著*劣于*
随机（quantile 头对 0/1 序列输出接近常数，argsort 噪声主导）；Sundial 的
生成式采样给出方差最大的信号（0.0045）但仍与随机不可区分。

## 工程备注

- Moirai 2.0 复用 E112 的 `.venv_moirai`（uni2ts 2.0.0 已含 `moirai2` 模块）。
- Sundial 需要独立 `.venv_sundial`：其 remote code 与 transformers≥4.41 的
  `DynamicCache` API 不兼容（`seen_tokens` 已移除），钉死 `transformers==4.40.1`。
- 两模型 GPU 推理极快（100 期各 5s / 22s）。

## 结论

新一代基础模型（含生成式）同样无法在 i.i.d. 序列上产生优势——**不进生产**。
提升 50+ 观测频率的唯一诚实杠杆仍是组合学：缩小池子提高相对方差 +
N 个去相关池并行使 P(当日至少一池≥50%) = 1-(1-p)^N 随 N 上升。
该杠杆由本轮新增的 `Tools/high_density_pools.py` 落地。

## 组合器 174 天历史回放（实证验证）

对 `Forecasted/kl8` 全部 174 个可评分日期回放 5×size-12 去相关多池：

| 指标 | 观测 | 理论（独立下界） |
|------|------|------------------|
| 当日至少一池 ≥50% | **19.0%** (33/174) | 18.61% |
| 当日至少一池 ≥60% | 0.6% (1/174) | 0.56% |
| 单个 size-20 池 ≥50%（对照） | — | 0.47% |

观测与理论吻合（不相交池实为轻微负相关 → 理论是保守下界），50+ 观测频率
相对 size-20 单池提升 **~39 倍**。已接入 `run_daily.py`
（`HIGH_DENSITY_POOLS.md` + `high_density_pools.json`），
测试 `tests/test_high_density_pools.py`（8 项，全绿）。
