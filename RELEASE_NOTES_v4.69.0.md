# v4.69.0 — TimesFM 3.0 接入 pipeline (零样本 + LoRA 微调 + 原生多变量), 预注册判定 NEGATIVE

**日期**: 2026-09-03 · **上一版**: v4.68.0 (AG 1.6.1 升级 + Lightning matmul 回归修复)

## 摘要

把 Google Research 的 **TimesFM 3.0** (2026-08-28 发布, `timesfm==3.0.1`, 330.7M 参数,
fev-bench / TIME / GIFT-Eval 三榜第一) 接入 KL8 每日流水线, 每天产出 4 个变体, 并给出
预注册的 walk-forward 判定。**判定为 NEGATIVE** —— 微调与多变量都没能把命中率推离
i.i.d. Bernoulli(0.25) 地板。这是第 **30** 次独立确认。

## 覆盖的实验

- **E142** — TimesFM 3.0 接入 + 预注册验证 (`experiments/e142_timesfm3/`)
- **E143** — "未来 30 期大概率中头奖的 10 个号码" 的诚实拆解 (`experiments/e143_jackpot_10/`)

## 新增

### `Tools/timesfm3_predictor.py`

每日 4 行 → `foundation_predictions.csv` / `foundation_scores.csv` / `FOUNDATION_PREDICTIONS.md`:

| model | 说明 |
|---|---|
| `TimesFM3_zeroshot` | 单变量零样本 |
| `TimesFM3_ft` | 单变量 + LoRA 微调 |
| `TimesFM3_mv_zeroshot` | **原生多变量** (80 变量一次联合解码) |
| `TimesFM3_mv_ft` | 多变量 + LoRA 微调 |

- 框架: E103 每号占位 80 维 0/1 (非 20 个顺序统计量); cutoff 无泄漏契约复用 E90/E91 的 loader
- LoRA r=4 `all-linear` → **2.08M / 332.8M = 0.62%** 可训参数; pinball loss 对模型自带 9 分位;
  不做外部归一化 (模型内置 RevIN)
- adapter 缓存 `timesfm3_models/lora_<训练截止期号>/` (gitignored), 复用条件
  "训练 cutoff ≤ 当前 cutoff 且 ≤30 期" → **结构上不可能泄漏**; 实测复用后输出逐位一致
- 日常整步 ~85s (加载 4s + 微调 75s); 命中缓存 ~10s

### 突破"官方 inference-only"

`TimesFM3Torch.decode()` 带 `@torch.no_grad()`, 直接微调会**静默清零所有梯度**。
`torch.no_grad()` 用 `functools.wraps`, 故 `decode.__wrapped__` 给出可求导版本
(实测 logits `(B,U,1,9)`, `requires_grad=True`)。`grad_decode_fn()` **拿不到就抛错,
绝不退回零样本** —— E141 教训写成代码 + 单测。

### 流水线接通 (下游零改动)

`foundation_predictions.csv` 的落点 `generate_all_methods_summary.py:128` 与
`daily_sota_recommender.py:347` 早已写好、**一直没有生产者**。补上后 4 个
`FM_TimesFM3_*` 自动进入 `ALL_METHODS_PREDICTIONS.json` (**488 → 492 方法**) 与
`METHOD_STATS` 追踪 / 退役门。`run_daily.py` 新增该步 + `--skip-timesfm3`。

## E142 判定 (100 期 walk-forward, 2026135–2026234)

| 变体 | mean hits | rate | 95% CI | 过 0.25? | score-var |
|---|---|---|---|---|---|
| 零样本 单变量 | 5.22 | 26.1% | [24.5%, 27.7%] | ❌ | 1.6e-05 |
| 零样本 多变量 | 4.64 | 23.2% | [21.6%, 24.7%] | ❌ | 6.9e-05 |
| LoRA 单变量 | 4.91 | 24.6% | [22.9%, 26.1%] | ❌ | 1.1e-05 |
| LoRA 多变量 | 4.59 | 22.9% | [21.4%, 24.6%] | ❌ | 6.3e-05 |

微调确实跑了 (梯度非零、pinball 0.1033→0.1019); 平的结果是数据性质, 不是漏训。

**⚠️ 最有价值的一行是对照组**: 零信息的 `degenerate all-equal` (恒推 {1..20}) 同窗口
26.8% **[25.2%, 28.2%] 也过线**。100 期窗口短到足以让**可证明无信息**的规则靠运气造出
排除 0.25 的 CI —— 单窗口过线是必要条件, 远非充分。开发中 `analyze.py` 曾把对照组算进
`any_beat` 而把它当成"发现", 已修 + 增设 "Reality check" 专节。

## E143 — 选号问题的诚实答案

`P(10 中 10) = C(70,10)/C(80,20) = 1.122119e-07 = 1/8,911,711`, 表达式里只有集合大小,
**与选哪 10 个号无关**; 30 期至少中一次 = **1/297,058**。史上最热 10 (2.6561) 与最冷 10
(2.3439) 关于 2.50 **完全对称 ±0.156** —— 样本内选择伪影 (E106), 不是 edge。

唯一可优化的是**摊薄**: 重测 E139 连号扎堆, 20000 次置换 + 四分位符号稳定性 →
选十中10 r=+0.0927 p=0.00020、选十中9 r=+0.0887 p=0.00115, 四分位全正, var/mean 8.03。
**开奖均匀但投注不均匀**。交付 `07 16 23 31 39 45 54 56 64 70`, 并明确其中奖概率
与任何其他 10 号组合完全相同; 返奖率 ~57.5% 使 EV 恒为负。

## 依赖 / 配置

- `pyproject.toml`: `timesfm[torch]==3.0.1` (装进主 `.venv`, 无额外传递依赖)
- 权重 `google/timesfm-3.0-pytorch` 为 `timesfm-non-commercial-license-v1.0`,
  **仅限非商业/非生产用途** (源码仍 Apache-2.0)
- `.gitignore`: `timesfm3_models/`, `experiments/e142_timesfm3/results/`

## 测试

`880 passed / 3 skipped` (+23; 上版 857/2)。新增 `tests/test_timesfm3_predictor.py`
覆盖 cutoff 无泄漏、窗口采样确定性、pinball loss 正确性、CSV schema (下游依赖恰好 20 个
`num_` 列)、退化 tie-break, 以及 **`grad_decode_fn` 在拿不到 `__wrapped__` 时必须抛错**。

## 诚实底线

本版**没有任何命中率提升**。交付的是一条新的被追踪信号流, 加上一个把"当前最强的时序基础
模型 + 微调 + 多变量也无效"钉死的预注册否定结论。唯一诚实的杠杆仍是**池 size** (控期望,
不控命中率) 与**去相关/覆盖**。
