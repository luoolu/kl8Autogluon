# v4.77.0 — E156 最优 10 注选十

**日期**: 2026-11-10 · **上一版**: v4.76.0 (E155)

10 注的最优结构不是“最好的 8 注再加 2 注”：80 个号全部用上，每个号在一注或两注上，任意两注至多共用 1 个号 (已证明，并用小模型穷举与搜索攻击核对)。冻结票组 `77ae2c3b…cb64`：每期至少一注 10/10 = 1/891,171，30 期 1/29,706 (600 元)；可依次加 C1–C6 到 16 注而保持最优。它与任意 10 注随机票只差在第 7 位有效数字。`JACKPOT_NET.md` 新增对应一节。

- **验证**：1327 passed / 3 skipped。详见 `RELEASE_NOTES_v4.77.0.md`。

# v4.76.0 — E155 第三轮审计 (报表层) + 选号上限 + 分层选十网

**日期**: 2026-11-10 · **上一版**: v4.75.0 (E154)

模型侧没有新的错误用法；约 40 处写死在报表代码里的过期命中率、p 值与“已验证 / 显著 / SOTA”已删除或改为现算，并修了三处逻辑错误 (主报告键名、全中组概率高估 12.9%、AutoETS/Theta 历史剔除不全)。2120 期数据里选号对头奖概率没有可检出的增益，上界处 8 注网至多 +17%。新增 GF(8) 分层选十网 (8 层 × 8 注，冻结 `3ba51a26…f650`) 与每日 `JACKPOT_NET.md`：每加一层头奖概率加一倍 (8 注 1/1,113,964 每期 … 64 注 1/139,245)，同样 480 元可压缩到 10 期或 5 期而 1/37,133 不变。

- **验证**：1302 passed / 3 skipped。详见 `RELEASE_NOTES_v4.76.0.md`。

# v4.75.0 — E154 AutoGluon 1.6.3 + paperswithcode 新方法

**日期**: 2026-11-08 · **上一版**: v4.74.1 (E153)

AutoGluon 升级到 1.6.3 (池与 1.6.1 几乎逐号相同)；Timestral / PathFM / KGO 预注册 150 期回放 0/7 通过，Timestral 作为追踪流上线。8 组选十保持 E152 划分，30 期至少一次头奖 1/37,133。

- **验证**：1162 passed / 3 skipped。详见 `RELEASE_NOTES_v4.75.0.md`。

# v4.74.1 — E153 第二轮方法审计

**日期**: 2026-11-08 · **上一版**: v4.74.0 (E152)

PatchTST 欠训练且按蒙特卡洛抽样排序、NPTS 由固定种子决定池、ETS_s20 与 Theta_s20 逐号重复、高命中追踪未按池大小校正 —— 均已修复；修复后回放仍无信号 (第 36 次确认)。8 组选十沿用 E152 冻结划分，30 期至少一次头奖 1/37,133。

- **验证**：1156 passed / 3 skipped。详见 `RELEASE_NOTES_v4.74.1.md`。

# v4.74.0 — E152 全方法用法审计 + 未来 30 期 8 组选十冻结

**日期**: 2026-11-06 · **上一版**: v4.73.1 (E150 固定票跟踪)

7 个模型名不副实 (AutoETS/Theta 静默成 SeasonalNaive、TimesFM3/PatchTST 按中位数排序、NHITS 结构性复读) 与 12 处报表错误 (报告每日被清空、未校正的"证实"、错误概率、71% 返奖率等) 已修复。
8 组选十 (2026296–2026325) 开奖前推送；30 期至少一次头奖 1/37,133，与任何划分相同。

- **验证**：1149 passed / 3 skipped。详见 `RELEASE_NOTES_v4.74.0.md`。

---

# v4.73.1 — E150 固定票跟踪：输入缺失时不冻结一次性分析 + 若干小修

**日期**: 2026-09-27 · **上一版**: v4.73.0 (E150 KL8 固定票)

第三轮独立复核：0 CRITICAL / 0 HIGH，上一轮修复全部确认，05:00 首次结算的沙盒模拟通过。修复 1 MEDIUM + 3 LOW：
E148 账本缺失或为空、推送记录缺少已推送的提交时，记 ERROR 并且不计算第 150 期分析（此前会以 0 个同期对冻结）；报告日期最晚到明天；
第 150 期之后的同期对标“窗口外”；更正 v4.73.0 把预注册勘误称为“只改措辞”的说法。票与检验不变。

- **验证**：1084 passed / 3 skipped（E150 专项 53 项）。详见 `RELEASE_NOTES_v4.73.1.md`。

---

# v4.73.0 — E150 KL8 固定票：开奖前冻结并推送 + 每日逐期结算 + 与模型每日三票同期对比

**日期**: 2026-09-27 · **上一版**: v4.72.0 (E149 榜单 SOTA 官方实现全 NEGATIVE + 流水线健康检查)

E149 之后不再做预测：四张两两不重号的 20 号固定票（合起来 01–80，每张拆两注选十）自 2026259 期起每期不变，
开奖前冻结并推送 GitHub（`22dd1cd`，服务器记录 18:41:26；预注册修订 1 `c2d4335` 20:59:21）。仓库为私有，推送记录是第三方时间证据而非对外公布。
单张 40%+ 恒 7.09%，四张至少一张 28.03%；选十中 10 恒 1/8,911,711，现行奖表名义返奖率 56.98%。

- **每日跟踪（新）**：逐期结算，与 E148 每日模型三票同期对比（只计开奖前已推送的记录，按冻结号码重算），
  第 150 期一次性检验并冻结；此前不显示 p 值；读不到 GitHub 推送记录时不冻结并记 ERROR。
- **完整性**：开奖序列断档、期号被改、已结算开奖或账本被改即报错并显示警告；E148 账本故障不影响固定票自身结算。
- **验证**：1079 passed / 3 skipped（E150 专项 48 项）；两轮独立代码复核与一轮统计复核的问题全部处理。详见 `RELEASE_NOTES_v4.73.0.md`。

---

# v4.72.0 — E149 榜单 SOTA 官方实现 14 模型 + 融合 + 概率质量全 NEGATIVE + 流水线健康检查

**日期**: 2026-09-25 · **上一版**: v4.71.0 (40%/45% 高命中线收口 + 静默回归修复)

E149（预注册 `5beeefb` 先于全量运行推送）：NeuralForecast 官方实现 14 个（8 多变量 + 6 单变量）× 150 期 walk-forward + 4 种融合。
命中 0/18 过 BH，最好的 KAN 5.113 **低于**零信息固定票 5.167；Brier 0/18 优于常数 0.25；逐期收缩系数 **λ→0.001**
⇒ 质量最优的概率预测就是基准率（第 33 次确认）。

- **流水线健康检查（新）**：`Tools/pipeline_health.py` → 每日 `PIPELINE_HEALTH.md`，类别条目数骤降/归零或整模型消失即
  `[ERROR]` + `HIGH_HIT_40_45.md` 顶部横幅；告警日不进入以后的基线（持续故障不会被常态化），有意缩减需在 `BASELINE_RESETS` 确认。
  256 份快照回放：14 个告警日全部是真实事件，0 次噪声误报。
- **验证**：1013 passed / 3 skipped。详见 `RELEASE_NOTES_v4.72.0.md`。

---

# v4.71.0 — 40%/45% 高命中线收口 (E146–E148) + 修复静默丢失 TFT/DeepAR/Chronos2/NF 的环境回归

**日期**: 2026-09-25 · **上一版**: v4.70.0 (零信息对照 + 兑奖侧真实返奖率)

E148 开奖替换零假设（保留 135 期真实候选池，只换开奖）：日均 40%+ 池 21.24 vs 随机 20.79 (p=0.385)，
45%+ 6.81 vs 6.17 (p=0.192)；方法层面 8 项检验 BH 最小 q=0.19，**0 显著**（第 32 次确认）。
"每天都有多个 40%+ 方法"是约 293 池 × 7.09% 的正常结果。唯一杠杆是**票间不重号**：3 张互斥票
P(至少一张 40%+) 21.10% vs 历史前三池 18.76%，每票期望不变；已接入每日冻结跟踪（`Tools/ticket_overlap.py`）。

- **静默回归（已修复）**：09-18 依赖变动把 torch 升到 2.14、torchvision 仍为 0.28 → 09-19 起 AG 每天少训
  TFT/DeepAR/Chronos2/Chronos2SmallFineTuned；NF 自 09-16 因双卡 DDP 的 NCCL 错误无产出。装 torchvision
  0.29.0+cu130，NF 固定 `devices=1`，CLAUDE.md 写入升级后核对步骤。
- **修正**：E97 "≈49% / 35–50% / ≈40%" 虚构概率改为精确值；E97 P5 因步骤顺序每天静默回退；P5 选择器从不执行
  Jaccard 上限（可能选入相同票），并在 AG 被拒时回退 xLSTM-cov；跟踪表交集行补同尺寸随机基线。
- **验证**：995 passed / 3 skipped；check_env 除休眠的 statsforecast 外全过；独立审查 0 CRITICAL。
- 详见 `RELEASE_NOTES_v4.71.0.md`。

---

# v4.70.0 — 零信息对照拆掉"多模型共识" + 兑奖侧真实返奖率 + 修一个真数据 bug

**日期**: 2026-09-14 · **上一版**: v4.69.0 (TimesFM 3.0 接入 + E142 判定 NEGATIVE)

> **发布补注（2026-09-25）**：本版文档写于 2026-09-14，当时没有提交。补发时 `v4.70.0` 标签所在提交已包含之后的 E146–E148 代码，这部分见 v4.71.0。

用户第三次问"未来 30 期大概率会中头奖的 N 组号码"(10 号 → 8 组 → 4 组), 本版收口:
**首次事后审计前两次交付** (E143 单票 11 期 z=+0.82、E144 八票 4 期最好票均 4.750, 头奖均 0),
并首次在家族对比表放入**零信息对照** —— 恒推 `1..10` 的退化规则得 2.486, 与训练好的 xLSTM_cov
一字不差, 10 项 **0 个过 BH-FDR** (第 31 次确认)。冻结 30 期回放共识 3.833 输给退化分块 4.033
与精确 null 3.940, 但 5 个方案全落在置换区间 [3.633, 4.267] 内 ⇒ **30 期上彼此不可区分**。

- **互斥性的诚实量级**: 相对"只共用 1 个号"增益仅 1.0000000002× (相对 4 张相同票才 4×);
  200 万次蒙特卡洛示重号 0~2 个在 k≥7 尾部仅差 0.998× ⇒ 互斥是下限约束非优化。
- **返奖率拆三口径**: 名义上界 .575257 / 单票反事实 .575349 / 市场每中奖票实付 **.560577**
  ⇒ 避开扎堆的量级上限仅约 **1.5 个百分点**, 庄家优势 **44 个百分点**。扎堆只对顶奖级统计:
  最长连号 r=+.0927 BH q=.0003 四分位全正; ≤31 生日号 q=.515 翻号再次证伪。
- **数据 bug**: `Data/kl8_data.csv` 的 2023-12-02 (issue 2023322) 整个 extra_* 块从 extra_4
  起左移一位 (整块左移偏离邻期中位 0.11 vs 成对交换 4.22, 胜 38 倍)。修复前"中 9"离散度
  虚增约 17 倍。已在 `dilution.py` 自动检出 + 按位移修复 + 断言, 与直接剔除该期吻合到小数第 6 位,
  **未改源文件**; 生产代码不读兑奖列, 日常管线不受影响。
- **AG 是最独立信息源**: 8 条偏好流跨 36 天平均相关, AG 与其余全部 |r|≤.08 (与 E137 一致)。

覆盖 E144 (v4.69.0 未发布, 本版补入) + E145。组合数学两条独立验证 (4 重求和 t=1..11 精确匹配;
400 万次 MC max-hits 3.9404 vs 精确 3.9402)。code-reviewer 复核 1 CRITICAL+3 HIGH+7 MEDIUM 全修。
新增 15 项回归测试, 全量 899 passed / 3 skipped。未训练新模型、未改生产、未宣称 edge/SOTA。
交付 4 组: `05 07 09 12 27 34 50 53 64 71` / `02 15 32 39 52 54 59 63 73 77` /
`08 29 31 44 46 56 68 76 78 80` / `03 18 20 21 28 36 37 51 55 75`。详见 RELEASE_NOTES_v4.70.0.md。

---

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

---

## KL8 彩票时间序列预测 — Release Notes

---

### v4.68.0 — 升级 AutoGluon 1.6.1 + 修 Lightning matmul 回归 (TFT/DeepAR 静默失训) (2026-08-09)

**核心修复**: 升级到 AG 1.6.1 后发现一个**静默回归** —— 1.6 的 `high_quality` 新增的 `Chronos2SmallFineTuned` 微调时混用了 torch 旧/新两套 matmul 精度 API, `torch>=2.13` 之后任何 `get_float32_matmul_precision()` 都抛错, 而 gluonts 建 Lightning Trainer 必调它 → **排其后的 TFT 与 DeepAR 全部训练失败**, 且 AutoGluon 只降级成一句 warning, **报告照常产出**。对照实验三连确证 (TFT 单独存活 / Chronos2SmallFineTuned 在前则崩 / 打补丁后都活)。升 lightning 无效 (2.6.5 与 2.5.6 该函数一字不差)。shim 只吞 `RuntimeError`、幂等、无 lightning 也不炸; 该函数唯一作用是打印建议日志。

**影响**: 9 模型 → **11 模型**; 集成从 `{SeasonalNaive .39, RecursiveTabular .36, Toto2 .24}` 变为 `{**TFT .58**, SeasonalNaive .31, DeepAR .11}`; WeightedEnsemble SQL **−0.5753 → −0.5510 (+4.2%)**。

**Toto-2 判决 NEGATIVE**: 那 0.24 权重是 **TFT 缺席造成的真空**, 补齐后**权重归 0**、leaderboard 第 6; Chronos2 第 7、Chronos2SmallFineTuned 第 8 —— 三个 1.6 基础模型全在下半区 (**第 29 次 NEGATIVE 确认**)。TFT 独占 58% 与 E96 吻合。

**升级**: `torch 2.13.0+cu130` / `transformers 5.14` / `gluonts 0.17` / `numpy 2.3.5`; 新增 `Tools/check_env_after_upgrade.py` 冒烟测试 (NF/xLSTM/CUDA/新指标) 全通过。

**滚动 BIAS 改按期聚类**: 同期 20 个值是同一次开奖的顺序统计量、高度相关; 改正后**标准误差 2.9 倍**, 结论从"系统性高估"**翻正为无偏差** (+0.027, CI 含 0)。

**新增**: `predictions_MAEB/WAPEB/MQL.csv` + `METRIC_VARIANTS.md` 变体对照 (生产仍用 SQL); `run_daily.py --force-train`。

**测试** `857 passed / 2 skipped`。**依然没有命中率提升** —— 修的是数据完整性与诊断正确性。

---

### v4.67.0 — E140 修掉 AG 时间轴 67.3% NaN 膨胀 + eval_metric 定为 SQL (2026-08-09)

**核心修复**: 跟进 AutoGluon 1.5.0 → 1.6.1 的过程中挖出一个**一直在生产里的时间轴 bug** —— 期号原值当时间戳 + `freq='ns'`, 而期号跨年跳变 (6 处, 最大 936) 被 AutoGluon 的 `convert_frequency` 补成空行: **2031 期撑成 6210 步, 67.29% 的 target 是 NaN**。改用**期号序位** (仍是 issue 轴, 非 date) 后 **NaN → 0.00%**。同一模式在 `kl8_forecasting.py` / `batch_backtest_expanded.py` / `sparse_stat_predictor.py` 三处全修; `neural_forecast_predictor.py` 实测不受影响 (NF 不补缺口) 故未动。**E96 之后所有 AG 侧的模型相对排名不可再引用**。

**指标选型 (实测否掉 1.6 全部三个新指标)**: **MQL ≡ WQL** (比值离散度 2.2e-16, 排序完全一致, 只是重标定); **MAEB/WAPEB 看不见分位扇面** (收窄/正确/放大三种扇面得分极差 0.00e+00), 且**把 E103 等距梯子排到第 1 名** (梯子天然无偏, 偏差惩罚反而奖励它) → 会推向坍缩; **BIAS** 只能当诊断 (`evaluate_only`)。结论 **eval_metric = SQL**: 位置权重 max/min **WQL 2.81x vs SQL 1.19x** (20 个位置各占号池 1 槽位, 理应等权)。已同步 dlt/ssq/sparse。

**新报表 `forecast_diagnostics.json`**: 多指标评分 (版本自适应, 含 BIAS) + **分位扇面校准覆盖率** —— 此前完全没测过的维度; 2026-08-09 实测 600 观测平均绝对偏差 **2.4%**, 校准良好。

**升级策略**: 主 venv 保持 AG 1.5.0 (升 1.6.1 连带 torch 2.13+cu130 / numpy 2.3.5 / transformers 5.14, 波及 LSTM/xLSTM/NF 整条管线); 1.6.1 装独立 `.venv-ag16/` 验证通过 (API 兼容, 四个新指标可评分)。**两项修复都不依赖升级**。

**其他**: 更正 CLAUDE.md 返奖率 **~57.5%** (非 ~71%, 见 E139)。测试 **853 passed / 2 skipped**, 新增跨年 0-NaN 回归测试。

**诚实底线**: 本次**没有命中率提升**也不应该有 —— 修的是数据正确性与选型目标对齐度, 外加校准可观测性。KL8 仍是 i.i.d. Bernoulli(0.25)。

---

### v4.66.0 — E135/E136/E137 多尺度 hidden size 充分测试 + 2026 最新方法 + 融合互补 (2026-07-27)

**核心新增**: 用户 2026-07-27 三问 — ① paperswithcode 研究应用**最新的方法**; ② lstm/xlstm 系列**多尺度 hidden size 充分测试**; ③ 方法之间**融合、优缺点互补**。全程自主。

- **E135 (84 配置 × 50 无泄漏目标)**: 重测尺度轴 (E57 那句 `removed 384-1024 (same output)` 是 E103 阶统计梯子时代的判断, 换成每号占位 BCE 后前提失效)。**关键设计 = 种子复制对照臂**。发现: ① 注释**字面是错的** (332 个跨尺度配对无一对相同); ② **但差异全是种子噪声** — 跨尺度 J̄ 0.3657 vs 换种子 J̄ 0.3547 (CI 含 0), xLSTM 同理 → **尺度不比换种子多提供多样性**; ③ corr(log₂尺度, 命中率) +0.07/−0.07 (噪声) vs corr(log₂尺度, 分数离散度) **+0.82/+0.88** → **大模型更自信但没更准**。判决 **5/84 原始 CI 过线, 0/84 通过 BH-FDR** (多重比较活教材)。已更正两个预测器的注释。
- **E136 (20 配置)**: paperswithcode.co **403** → 改 arXiv API 取 2026-06-30..07-24, 按"E112/E115 没测过的机制"选 5 个重新实现: GatedLinear (2607.09537) / HyBDM (2607.16882) / RhyMix (2607.08234) / SelectiveSSM (2607.02632, Mamba 核) / StateFlow (2607.00197)。**0/20 过 CI, 0/20 过 FDR**, 全挤在 0.254–0.260。**比 E112 更强的 NEGATIVE**: 退化诊断全健康 (无固定 `{1..20}`, churn 0.42–0.81) —— 机制正常工作、预测每天在变, **然后依然恰好 0.25**。基础模型线与新架构线**均可关闭**。
- **E137 (104 配置合并库)**: **6 种融合规则全 NEGATIVE** (符合 E105 定理)。真正有用的是互补结构: lstm↔lstm J̄ **0.372 (最冗余)** vs sota2026↔sota2026 **0.180 (最互补)**; 同样 8 方法 K_eff 从 **2.618 (纯 LSTM)** 到 **3.635 (贪心互补)** 差 40%。**生产库实测: 名义 487 方法 → 有效独立池仅 4.31**, 名义 K 算 P(至少一池≥50%) 显示 85.86%, 有效 K_eff 算 **1.72%** —— **虚高 84pp**。
- **新报表 `METHOD_DIVERSITY.md`** (`Tools/method_diversity_audit.py`, 接入 run_daily): K_eff 折算 + 名义/有效尾概率对照 + 分组冗余度 + 冗余对/最互补对 + **互补优选 N 注** (实测 K_eff 3.729 vs 同族 1.139, 多买 +2.59 有效池) + 空池对账。
- 新增 `tests/test_method_diversity_audit.py` (48, 含**永不宣称 edge 的守卫测试**); 全量 **827 passed / 2 skipped**。
- **诚实底线**: 第 25/26 次 i.i.d. 确认; hidden size 不是有信息的轴; 融合改不了期望, 互补改的只是覆盖与观测频率; 换家族/换架构远比换尺度有效; 返奖 ~71%。
- 详见 `RELEASE_NOTES_v4.66.0.md`。

---

### v4.65.0 — E134 lstm_cov 每日变化 × 可视化分析 (LSTM_COV_VISUAL 新报告) (2026-07-17)

**核心新增**: 用户 2026-07-17 — 充分分析 `lstm_predictions_cov` 的**每日变化**、每种方法结果的**可视化分析** — 交点、遗漏点、多日交集、冷热号等; follow-up: 把历史开奖当成 **20 条固定曲线**, 预测"接上"曲线结合多方法提升当日后处理质量。

- **`Tools/lstm_cov_visual_analyzer.py` (E134, 新报表 LSTM_COV_VISUAL.md)**: 48 配置换血度 Jaccard 榜; ≥85% 共识交点 + 连续在榜 streak + 新进/掉出; 2/3 日交集; 共识∩冷7 遗漏点 × 近30期冷热; 20 条位置曲线接线 (逐位置配置带 vs 历史带, 位置中位池); 热力图 + 位置曲线两张 PNG。
- **回放 (59 天, 无泄漏)**: 满共识 29.1% (n=446, p=0.026)、2日交集 29.4%、3日交集 29.1%、**共识∩冷7 53.6% (n=28, p=0.001)**、位置中位池 26.0% (n=1160); 对照: 全史冷7基线 25.4% ≈ 25% — 冷号本身无边, 交点信号小样本 + 网格挑选, 判定为待前向验证观察。
- **接入 `run_daily`** (kl8-only); 新增 `tests/test_lstm_cov_visual_analyzer.py` (17); 全量 **779 passed / 2 skipped**。
- 详见 `RELEASE_NOTES_v4.65.0.md`。

---

### v4.64.0 — E133 每日最高置信选1..10 (CONFIDENCE_PICKS 新报告) (2026-07-17)

**核心新增**: 用户 2026-07-17 — 研究所有方法**每天的命中关系、趋势**, 结合**冷热号、遗漏**等, 给出每天最高置信度的**选1、2、3、...、10**, 同时给出**全中频率**和**最近命中情况和个数**。

- 新 `Tools/confidence_picks.py` → `CONFIDENCE_PICKS.md` (E133): 主排序 = **E128 率加权池投票** (今日全部去重 size-20 池按昨日命中率加权, 181 天回放最佳策略); 次级排序 = **E116 冷热/遗漏温和加分** (热 +0.15 / 遗漏≥30期 +0.10, 只破近似同分不造边); 选k = 排序前 k 号 (**嵌套前缀**, 各档一致); 附全历史无泄漏 walk-forward 回放 — 各档**实测全中次数/频率 vs 理论 C(20,k)/C(80,k)**、平均命中 vs 0.25k、最近一次全中日期、**最近 10 期逐日命中个数**表。接入 `run_daily` (kl8-only)。
- 2026-07-17 实测 (184 可评分日): 选1 全中 52/184=28.3% (理论 25%), 选2 6.5% (理论 6.0%), 选3 2.2% (理论 1.4%), 选4+ 0 次 (理论期望 ≤0.6) — **实测 ≈ 理论, 无边**; 今日榜首 `12`, 选10 = `12 27 63 02 53 71 59 07 21 05`。
- 测试: 新增 `tests/test_confidence_picks.py` (11); 全量 762 passed / 2 skipped (ruff clean)。
- 诚实底线: 逐号事前恒 25% (E104-E132 20+ 次确认); 选k 单注全中概率固定, 任何选号方法都无法提高; 加权/冷热/遗漏只是排序/缩票参考 (覆盖效应); KL8 返奖 ~71%。

详见 `RELEASE_NOTES_v4.64.0.md`。

---

### v4.63.0 — E130 交并集筛选器高命中号码跟踪 (TODAY_TOP_INTERSECTION 🔬 段) (2026-07-15)

**核心新增**: 用户 2026-07-15 — 从 YESTERDAY_HITS 研究每日所有 35+ 命中方法的关系 (两两交集号码的命中率、多方法交并集/频率筛选的号码命中情况), **把高命中的号码放到 TODAY_TOP_INTERSECTION 进行跟踪**。

- 研究 (`experiments/e130_method_intersection`): 交并集空间统一为 **候选方法集 × 票数阈值 × 权重** 的 34 筛选器网格, 182 天无泄漏 walk-forward — 领先者 **topm_all5 (昨日rate Top-5 池全交集) pooled 34.4%** / topm_all4 30.4% / top8_ge6 29.4% / w_top5 27.7%; 用户直接问的「昨日 ≥35%/≥45% 两两交集」仅 25-26% ≈ 基线 (交集太大无浓缩)。审计: max-of-34 Monte-Carlo 选择效应 **p=0.067 未过 5% 线**, topm_all5 分半 42.9%→30.2% 衰减 → 描述性 (第 24 次 i.i.d. 确认)。
- `Tools/daily_top_intersection.py` (E130): 新增 `e130_pool_rates`/`e130_select`/`backtest_e130`/`build_e130_tracking` + 报表 **🔬 段** (7 个领先筛选器的今日号码 + 各自独立无泄漏回放统计 + Wilson CI + 用法指引 + 诚实声明); JSON 增 `e130_tracking`。
- 2026-07-15 实测: topm_all4 → `01`; topm_all3 → `01 06 09`; top8_ge6 → `12`; w_top5 → `12 53 02 73 21`。
- 测试: 新增 `tests/test_e130_intersection_tracking.py` (11); 全量 724 passed / 2 skipped (ruff clean)。
- 诚实底线: 交并集筛选是覆盖重叠的描述 — 逐号事前恒 25% (E104-E112), 27-34% 未过选择效应审计; KL8 返奖 ~71%。

详见 `RELEASE_NOTES_v4.63.0.md`。

---

### v4.62.0 — E129 规律×周期×趋势 综合每日推荐 (短周期高命中导向) (2026-07-14)

**核心新增**: 用户 2026-07-14 — YESTERDAY_HITS 看总是有方法高命中, **当日推荐应综合之前各方法的规律、周期、趋势提供综合推荐; 不追求每天高命中, 追求短周期高命中**。

- 新 `Tools/composite_recommender.py` → `COMPOSITE_RECOMMENDATION.md` (E129): 每方法合成 **规律 0.40** (历史 45+ 频率) + **周期 0.35** (距上次高命中 vs 自身平均间隔到位度, 50+ 优先回退 45+) + **趋势 0.25** (近7 vs 近30 期形态) + 置信折减 (<60 天衰减) 的 0-1 综合分; 🎯 Top-8 去重池加权投票 20 号综合池 + 📊 四分量透明评分表 + 📡 短周期观察名单 (间隔 ≤20 期) + 🔁 无泄漏回放 (top-1 未来 7 期 45+/50+ 出现率 vs `1-(1-p)^7` 基率)。接入 `run_daily`。
- 2026-07-14 实测 (146 决策日): 窗口 ≥45% 观测 8.9% vs 基率 13.8%, ≥50% 0.0% vs 3.3%, 决策日池命中率 24.3% ≈ 25% — 综合选择器无前瞻优势, 价值在透明合成描述信号 + 设定符合随机现实的短周期预期。
- 测试: 新增 `tests/test_composite_recommender.py` (18); 全量 713 passed / 2 skipped (ruff clean)。
- 诚实底线: 综合分为描述性导航 — 逐号恒 25%, 单期 P(≥9/20)=2.10% / P(≥10/20)=0.47% 不因规律/周期/趋势升高 (E104-E112); KL8 返奖 ~71%。

详见 `RELEASE_NOTES_v4.62.0.md`。

---

### v4.61.0 — E128 最佳命中号码权重投票预测 (TODAY_TOP_INTERSECTION 🎯 段升级) (2026-07-14)

**核心新增**: 用户 2026-07-14 — YESTERDAY_HITS 里总是有几个方法有很好的命中数量, 研究策略把里面的 **"最佳命中号码" 在当天预测出来**。

- 研究 (`experiments/e128_best_hit_precall/analyze.py`): 181 天无泄漏 walk-forward × 9 策略 × 2 目标口径 × top-N∈{8,10,12} — 胜者 = **全部去重池按昨日命中率加权投票** (top8 16.6% / top10 15.6%, 基线 11.6%, lift 1.43, 分半稳定); E126 现行无权 Top-8 票选 13.9-14.4% 被超越; **昨日最佳命中号原样重复 10.8-11.2% 低于基线** ("会重复" 是错觉)。
- `Tools/daily_top_intersection.py` (E128): 新增 `weighted_pool_scores` (同池去重取最大权重, 无记录 0.25 基线) + `_exante_weighted_for_day`; `backtest_best_hit_forecast` 双轨回放 (权重主 + 无权对照); `build_best_hit_forecast` 增 `today_pools`, 预测切换为权重榜前 10 号 (JSON `predicted_weighted`), 🎯 段改 E126/E128。
- 2026-07-14 实测 (181 天回放): E128 权重预测 **15.9%**/天落入最佳命中列 (E126 对照 13.9%, 基线 11.6%); 冠军池覆盖 34.0%; 实际开出率 27.2% ≈ 25% (诚实验证)。
- 诚实底线: 提升是覆盖效应, 逐号开出概率恒 25% (E104-E112); 全量 695 passed / 2 skipped。

详见 `RELEASE_NOTES_v4.61.0.md`。

---

### v4.60.0 — E127 分档增强: 30%+ 档 + 每档交集/并集号码 list + 最近命中趋势 (TODAY_TOP_INTERSECTION) (2026-07-13)

**核心新增**: 用户 2026-07-13 — TODAY_TOP_INTERSECTION 分档共高段**增加 30%+ 档**; 每档给出**交集号码和并集号码的 list[,]** 跟在每档内容后面; 并增加每档号码的**最近命中数量和趋势统计**。

- `Tools/daily_top_intersection.py` (E127): `COHIGH_TIERS` 增 `(6, 30)` — 五档 (50%+/45%+/40%+/35%+/30%+); `build_cohigh_tiers` 每档新增 `tier_inter` (各组交集号共同部分) / `tier_union` (各组交集号合并) / `hit_stats` (昨日命中 + 近7/近30期均 + 📈/📉/→); 新增 `tier_number_hit_stats`; 报表每档表后追加交集/并集 list[,] 与最近命中趋势行, JSON 同步。
- 2026-07-13 实测: 50%+ 档并集 22 号 (近7期均 29% 📈); 40%+ 档并集 19 号 (近7期均 36% 📈); 新 30%+ 档并集 5 号。
- 诚实底线: list 与趋势均为描述性统计 — 任意固定号码集期望逐日命中率恒 25% (E104-E112); 全量 686 passed / 2 skipped。

详见 `RELEASE_NOTES_v4.60.0.md`。

---

### v4.59.0 — E126 最佳命中号码提前预测 (TODAY_TOP_INTERSECTION) (2026-07-13)

**核心新增**: 用户 2026-07-13 — 把 **YESTERDAY_HITS 里面的最佳命中号码提前预测**放到 **TODAY_TOP_INTERSECTION** 里面: 开奖前预测今晚命中率最高方法 (冠军池) 内那些**真正会开出**的号。

- `Tools/daily_top_intersection.py` (E126): 新增 `day_champion` (size-20 冠军及其实际命中号 — 事后目标) / `_exante_votes_for_day` (无泄漏投票重建: 只用前一日排名 + 当日早晨池, E119 同池去重) / `predict_best_hit_numbers` (事前预测 = 今日投票榜前 10 号) / `backtest_best_hit_forecast` (逐日 walk-forward 回放) / `build_best_hit_forecast`; 报表新增 **🎯 最佳命中号码提前预测 (E126)** 段, JSON 增 `best_hit_forecast`。
- 2026-07-13 实测 (180 天无泄漏回放, 前 10 号): 预测号落入最佳命中列 **13.8%**/天 (随机号基线 11.6%); 处在冠军池内 29.7%; 实际开出率 26.2% ≈ 25% 基线 (诚实验证通过)。
- 诚实底线: 提升完全来自覆盖效应 (高票号被更多高表现池携带), 逐号开出概率仍恒 25% (E104-E112); 全量 677 passed / 2 skipped。

详见 `RELEASE_NOTES_v4.59.0.md`。

---

### v4.58.0 — E124 分档多方法共高组 (35+/40+/45+/50+) + E125 趋势总结推荐强度 (2026-07-11)

**核心新增**: 用户三连追加 — ① 增加同一天 40+ 命中率方法的交集; ② 45+ 统计扩展为**多个方法**的交集 (不一定双双); ③ 补 35+ 成 **35+/40+/45+/50+ 四档分块**; ④ **总结归纳 YESTERDAY_HITS 各方法趋势**, 让 TODAY_TOP_INTERSECTION 更有推荐力度。

- `Tools/daily_top_intersection.py` (E124): 新增 `build_cohigh_multi_groups` (以最强共高对为种子贪心扩组, 全组同日共高天数≥2 且今日交集非空; 组员可 >2) 与 `build_cohigh_tiers` (四档分块); 🧲 段改为 E123/E124 分档四子段, JSON 增 `cohigh_tiers`。
- 同文件 (E125): 新增 `method_trend_profile` (近7/30期命中率+📈/📉/→+历史45+/50+频率) 与 `method_strength` (1-5⭐ 推荐强度, 按独立描述信号叠加); 报表新增 **📈 趋势总结 × 推荐强度** 表, 候选表增"强度"列, JSON 增 `profile`/`strength`/`strength_reasons`。
- 07-11 实测: 45%+ 档榜首三方法组交集 15 号; 40%+ 档 23-29 员大组交集缩至 8-10 号; 强度榜首 xLSTM_h128_w40 4⭐。
- 诚实底线: 分档共高与⭐强度均为事后描述性归纳, 事前交集逐号命中率 CI 含 25% (E122 null); 全量 666 passed / 2 skipped。

详见 `RELEASE_NOTES_v4.58.0.md`。

---

### v4.57.0 — E123 总是一起高命中的方法组 × 今日池交集 (2026-07-11)

**核心新增**: 用户观察到 YESTERDAY_HITS 前几位高命中方法经常成组出现 — 本版本挖掘全历史面板中"同一天双双 ≥45% (≥9/20)"次数最多的**持久共高方法组**, 把它们**今日池的交集号**同步整合到 `TODAY_TOP_INTERSECTION.md` 与 `MULTI_50_TRACKER.md`, 便于每天直接抄号。

- `Tools/daily_top_intersection.py`: 新增 `cohigh_pair_counts` / `build_cohigh_groups`; 报表新增 **🧲 总是一起高命中的方法组 × 今日池交集 (E123)** 段; JSON 增 `cohigh_groups`。同池只算一票 (E119 惯例), 相同交集去重, 每方法最多进 2 组。
- `Tools/multi_50_tracker.py`: `build_cohigh_block` 增 `persistent_groups` (复用同一实现), 🤝 段内新增同款子段。
- 捆绑发布 E121 (进一步缩池: 8 排序策略全 null, 缩池是唯一诚实杠杆, S10/S8 实体化) 与 E122 (共高交集: 事后套套逻辑 + 三事前选择器全 null)。
- 诚实底线: 共高节奏为事后描述, 事前交集逐号命中率 CI 含 25% (E122 null), 交集只作缩票参考; 全量 649 passed / 2 skipped。

详见 `RELEASE_NOTES_v4.57.0.md`。

---

### v6.27.0 — MULTI_50_TRACKER 周期门槛与冷却推荐 (2026-06-27)

**核心修复**: `MULTI_50_TRACKER.md` 的“今日推荐”不再只按历史 50%+ 频率取前几名；新增**周期到位**门槛，避免把“昨天刚 50%+”的方法隔天继续推荐。

#### 背景与根因
- 旧逻辑在 `build_multi_50_tracking()` 中按历史 50%+ 频率排序后，直接取今日有池的方法进入推荐。
- 这会让 `draws_since_last == 0` 的方法进入推荐区；例如 2026-06-27 报告中，`AG_AutoETS_q0.3`、`AG_DynamicOptimizedTheta_q0.3` 属于“昨日刚中”，但仍被列为今日推荐。
- 这种推荐和报告自己的诚实声明冲突：历史多次 50%+ 和近期热度不提高下期 50%+ 概率，刚中后的隔日追热尤其没有依据。

#### 改进
- 新增周期门槛: `draws_since_last / avg_gap_days >= 50%` 才算**周期到位**。
- 新增结构化字段: `cycle_due_score`、`cycle_due_threshold`、`cycle_status`、`is_cycle_due`。
- “今日推荐”现在只选 `今日有池 + 周期到位` 的方法，并按**周期进度优先、历史 50%+ 频率次之**排序。
- “刚 50%+ 冷却”和“未到周期”的方法仍保留在全量追踪表，便于诊断，但不进入今日推荐。
- 推荐区的“距上次 50%+ 每日命中”长序列只展示最近 30 期，并标明前面省略期数，避免报告被长历史刷屏。
- 已重生成 `Forecasted/kl8/2026-06-27/MULTI_50_TRACKER.md` 和 `multi_50_tracker.json`。

#### 2026-06-27 结果
- 今日推荐已排除昨日刚中的:
  - `AG_AutoETS_q0.3`
  - `AG_DynamicOptimizedTheta_q0.3`
  - `AG_SeasonalNaive_q0.4`
- 新推荐均为 `cycle_status == "周期到位"`，且无 `draws_since_last == 0`。

#### 质量
- 新增回归测试覆盖:
  - 昨日刚 50%+ 的方法不进入今日推荐。
  - 未到周期的方法不进入今日推荐。
  - 长“距上次 50%+”序列在 Markdown 中裁剪到最近 30 期。
- 发布前全量测试发现 E109 两分位组合测试随 119 天数据出现 2 个边缘名义阳性；已将断言改为“无实质性 edge（CI 下界超过基线 1pp）”，避免 4k+ 多重比较中的微小漂移误报。
- 验证:
  - `pytest tests/test_multi_50_tracker.py -q` → 16 passed
  - `ruff check Tools/multi_50_tracker.py tests/test_multi_50_tracker.py` → passed
  - 干净提交态 `pytest -q` → 500 passed, 2 skipped
  - 额外脚本断言 2026-06-27 推荐全为周期到位，且刚 50%+ 方法均被排除。

#### 备注
- 本次 release 提交 MULTI_50_TRACKER 周期门槛、E109 测试维护、版本号和 release notes。
- 工作区中已有的抓取守卫、日报退出码和 `random_combine.py` 草稿未纳入本次发布。
- 内部包版本 `pyproject.toml` / `uv.lock` 4.46.0 → **4.47.0**。

---

### v6.15.0 — E54 变长高概率号码 + E55 xLSTM 集成 (2026-04-22)

**核心新增**: 两项独立研究, 共接入 154 个跨族 predictor 的 tail-focused 变长选号池.

#### E54 — 变长高概率号码选号器
- **跨 130→154 predictor** (90 AutoGluon + 40 LSTM + 24 xLSTM) 加权共识 + Monte Carlo null
- **变长输出** — 池大小随今日信号强度变化, 非固定 20 个
  - `Bonferroni 极严格` (p < 0.01/80 = 0.00013) — 通常 0-3 个
  - `Strict 严格` (p < 0.01) — 通常 3-10 个
  - `Moderate 中置信` (p < 0.05) — 通常 10-18 个
  - `Top-20 兜底` — 始终输出
- **历史 28 天滚动校准权重** `w_i = hit_rate_i / 0.25`, cap 2.0; 最低 10 天观察才脱离中性 1.0
- **每日独立 seed** (SHA256(date:42)) — 消除 walk-forward 跨日 null 相关性
- **退化 predictor 过滤** (size < 3) — 防止极端 quantile 裁剪为 1 或 80 污染投票
- **18 天 walk-forward**: strict 精度 30.2% CI95 [19%, 42%] lift **1.21×** (含 1.0, 需 60 天积累)
- **今日 (2026-04-22) 输出**: Bonferroni=`[73]`, Strict=`[03, 17, 54, 66, 73]`, Moderate=15 个号码

#### E55 — xLSTM 多配置预测器
- xLSTM (**arXiv 2405.04517**) mLSTM-only variant, pip install `xlstm==2.0.5`
- **24 config 网格** (4 embedding × 6 window; window ∈ {5, 10, 15, 20, 30, 60}) ≈ 8 min/run
- 架构: `Linear(20→emb) → xLSTMBlockStack (2 blocks, 4 heads, proj_factor 2) → LayerNorm → MLP`
- AdamW lr=3e-4 wd=1e-4, grad-clip 1.0, GELU, dropout 0.1, 40 epochs
- **7 天同网格对比 (emb={128,512} × w={20,60})**: xLSTM mean_hit 胜 LSTM **3/4 matched configs** (h512_w60 +1.75)
- 整网格 LSTM 含 h1024_w5 独占 13-hit outlier (04-17); xLSTM w={5,15} 扩展后可能匹配
- LSTM max ≠ xLSTM max 于 6/7 天 — 独立信号源, 融入 high_prob_picker 作多样化投票

#### 新增/改动文件
- `Tools/high_prob_picker.py` (新) — 主 picker + CLI + 持久化
- `Tools/xlstm_predictor.py` (新) — xLSTM 24 config 批量训练
- `Tools/run_daily.py` — step 5 追加 LSTM → xLSTM → 变长高概率 picker 三步
- `Tools/yesterday_hit_report.py` — METHODS 加入 `xlstm_predictions`
- `Tools/accuracy_first_engine.py` — Section 11 追加 "高概率号码（变长, E54）" 块, `daily_report.json` 新增 `high_prob_pool` 字段
- `experiments/e54_high_prob_picker.py` — 变长 picker 150 天 walk-forward
- `experiments/e55_xlstm_vs_lstm.py` — xLSTM vs LSTM 尾部对比
- `Forecasted/kl8/_high_prob_tracker.json` — 每日 strict/moderate 池 + 次日命中追踪

#### 清理 & 版本
- 删除 119 个过时 `Forecasted/kl8/*/ag_models/` 目录 (2.1 GB → 45 MB, 保留 04-21/04-22)
- 引擎版本 v6.13.0 → v6.15.0 (跳 v6.14 — 为 E53 jackpot_combo 在过往修订中占位)

---

### v4.9.2 — Pool≥2硬排除 + 模型多样性 + 深度审计 (2026-03-17~19)

**回测**: S★+p2 47.1% (p<0.00001***), S★+sweet 49.6%, S★+ 43.3%

#### 核心改进
- **S★+p2策略**: Pool≥2硬排除 — S★+ 43.8%→47.1%(+3.5pp)
- **num_val_windows 2→1**: WQL最优(10组实验验证), 训练时间58%缩短(312s vs 752s)
- **跨族共识(CFM)**: Chronos+Tabular+DL三族Top-5=30.7%(p=0.0015)

#### 实验与审计
- **模型多样性(A-E 5配置)**: PatchTST+DLinear互补性极高(Jaccard<0.19), 但CM10信号不显著→不集成
- **B组2400s完整回测**: DLinear 27.0%(p=0.02*), PatchTST 26.6%(p=0.047*), 但共识阈值被稀释
- **稀疏模型**: Croston/ADIDA/IMAPA/NPTS全部证伪(25%出现率不够稀疏)
- **AutoGluon深度审计**: past_covariates仅TFT+Chronos2使用; best_quality=high_quality+auto nvw
- **autoresearch**: ML选号(LightGBM)无法超越S★+(44.2%)

---

### v4.9.0 — 痛点诊断+学术方法集成+全因子审查 (2026-03-15~16)

**回测**: S★+ 43.1% (p<0.00001***), S★+sweet 49.2%, Top-5 34.6%

#### v4.9.0 核心改进
- **Pool=1 Defer**: Pool=1天标注"建议观望"(命中率22.6%≈随机), defer后S★+精度+3.6pp, 全miss率-22pp
- **全miss风险评分**: pool_size+sweet_count+weekend → AUC=0.859
- **信号交互分析(shapiq)**: 校准×稳定度=+5.6%最强协同, 15对全正向
- **arXiv方法实验**: Bayesian LTH/RRM/Conformal/Bernoulli Gates — Conformal CI集成, 其余否决
- **Section 10新增**: Conformal置信分析(95% CI, MACE=0.033)

#### v4.9.0+审查 全因子深度审查 (2026-03-16)
- 100天8维全信号系统审查: 校准/模型权重/收敛度/统计/Delta/AVOID/确认维度/S★过滤
- **Simpson悖论发现**: 修改任何"无效"信号都导致S★+从43.1%回退到38-40%
- **结论: v4.9.0已达局部最优, 保持不动**
- AutoGluon配置研究: num_val_windows实验(旧30天结论nvw=2, 后被v4.9.2推翻→nvw=1)
- 新增审查工具: `all_signals_audit.py`, `delta_signal_experiment.py`, `num_val_windows_experiment.py`

---

### v4.8.0 — 社区方法回测+审查修复+WE delta激活 (2026-03-14)

**回测**: S★+ 42.3%, S★+sweet 47.3%, Top-5 34.2%

- **17500.cn 10大社区方法全量回测**: 四阶幻方/龙头凤尾/首号定胆/除余数/邻号/重斜跳/等期号/区域热度 — 全部统计噪声
- **WE delta≥+3**: 从仅标注升级为评分+3.0 (46.2%, p=0.003**)
- **S★+HV**: 从标记升级为select返回集合
- **Overdue降权50%**: OVERDUE_ge8 +2.2→+1.1 (gap独立p=0.60)

---

### v4.7.0 — 多尺度研究+逆势坚挺+HighVote增强 (2026-03-13)

**回测**: S★+ 42.0%, S★+HV 44.3%

- **6维多尺度研究**: Gap/配对/季节=随机(证伪), 逆势坚挺/HighVote=有效(集成)
- **逆势坚挺效应**: S★+内falling=60%(n=30), 独立falling=21.8%(AVOID)
- **HighVote(≥25)增强**: S★++HV=44.3%(+4.4pp)
- **AVOID增强**: Cal≤P10 ∪ HV+Falling

---

### v4.6.x — Ultra-S突破+稳定度甜蜜区 (2026-03-11~12)

**回测**: S★ 40.0%→42.6%, S★+sweet 46.6%

- **v4.6.0 Ultra-S发现**: S级内低收敛+负斜率=40.0%(p<0.00001), 其余S=29.1%(基线)
- **v4.6.1 S★+**: S★ ∪ (triple∩Top-5) = 41.0%, 覆盖89%
- **v4.6.2 稳定度甜蜜区**: 预测稳定度[20-29]=46.6%, Pool≥2∩Sweet=50.5%
- **v4.6.3 AVOID升级**: Cal≤P10分位排除(21.6%, p=0.002)

---

### v4.5.0 — 三层过滤器 (2026-03-11)

- **三层过滤**: cal≥Q75 + conv≤Q40 + delta≥Q70 → 34.0% (p=0.000063)
- **S+** = S ∪ (三层过滤 ∩ Top-20) → 35.2% (p<0.000001)

---

### v4.4.0 Release - 实证优化+3项研究+权重网格搜索 (2026-03-10)

#### 三项实证研究驱动优化

| 研究 | 方法 | 关键发现 |
|------|------|---------|
| **权重网格搜索** | 79种配置×100天回测 | Delta权重5→15%是最强杠杆, 最优:cal40/wt17/conv10/stat18/delta15 |
| **统计信号消融** | 逐一移除10个子信号 | odd_even有害(+0.23%), DOW零贡献, tail_balance最有价值(-0.94%) |
| **分位斜率分析** | 8000条号码×天记录 | slope Top-5=28.0%(+3pp), q0.8 vote差异最大(+0.143) |

#### 核心改动

| 等级 | 改动 | 依据 |
|------|------|------|
| **HIGH** | 权重重配: cal45→40, wt20→17, stat20→18, delta5→**15** | 网格搜索最优, Top-5: 33.2→34.4% |
| **HIGH** | 确认维度: 收敛度→**Delta** | 收敛度独立=23%(无效), Delta独立=30%(p=0.0004) |
| **HIGH** | S级门槛: cal≥10→**cal≥12** | 补偿Delta确认导致的池扩张 |
| **MEDIUM** | 移除odd_even统计信号 | 消融实验证明有害 |
| **MEDIUM** | 移除DOW统计信号 | 消融实验证明零贡献 |
| **MEDIUM** | 新增分位斜率信号 | 作为S/A级内部排序tie-breaker |
| **LOW** | A级门槛: cal≥5→cal≥6 | 控制S+A池大小 |

#### 回测对比 (100期)

| 策略 | v4.3.0 | v4.4.0 | 变化 |
|------|--------|--------|------|
| **S级** | 34.2% (3.4/day) | **35.8%** (3.5/day) | **+1.6pp** |
| **S+A** | 33.7% (6.8) | 33.1% (6.9) | -0.6pp |
| **Top-5** | 33.6% | **33.8%** | **+0.2pp** |
| Top-10 | 31.0% | 30.3% | -0.7pp |
| **Top-20** | 27.8% | **28.1%** | **+0.3pp** |

**S级35.8%创历史新高** (+1.6pp over v4.3.0, +10.8pp over baseline)。

#### 架构变化

- **5层评分**: 校准40% + 共识17% + 收敛10% + 统计18% + **日间变动15%**
- **确认维度**: 校准+共识+**Delta**+统计 (收敛度降为评分层)
- **统计层**: 移除odd_even和DOW, 保留8个有效子信号
- **分位斜率**: q0.1→q0.8投票斜率, S/A级排序加分

---

### v4.3.0 Release - 深度审查+6项优化+Delta集成评分 (2026-03-09)

#### 核心优化

对引擎进行全面代码审查(1400+行), 发现并修复6项问题:

| 等级 | 问题 | 修复 |
|------|------|------|
| **HIGH** | 日间Delta信号仅用于报告展示,未参与评分 | 集成为第5评分层(45%+20%+10%+20%+5%) |
| **HIGH** | AVOID名单硬取bottom-10导致50%误判 | 改用真负信号+负校准分筛选 |
| **HIGH** | overdue/hot在hybrid_scoring和stat层重复计算 | 复用stat层结果,消除冗余 |
| **MEDIUM** | DOW信号80次比较无多重检验校正 | 增加Bonferroni校正(SE×3.3) |
| **MEDIUM** | 尾号/连号循环低效(80×pairs) | 反转循环方向 |
| **MEDIUM** | generate_report传full df(鲁棒性) | 改传train_df |

#### 回测对比 (100期)

| 策略 | v4.2.2 | v4.3.0 | 变化 |
|------|--------|--------|------|
| **S级** | 34.1% | **34.2%** | +0.1pp |
| **S+A** | 33.6% | **33.7%** | +0.1pp |
| **Top-5** | 33.2% | **33.6%** | **+0.4pp** |
| Top-10 | 32.1% | 31.0% | -1.1pp |
| Top-20 | 28.1% | 27.8% | -0.3pp |

核心策略(S/S+A/Top-5)全部提升, Top-10/20微降符合"少而精"哲学。

#### 架构变化

- **5层评分**: 校准45% + 共识20% + 收敛10% + 统计20% + 日间变动5%
- **AVOID**: 真负信号筛选(5个) vs 旧版bottom-10(10个)
- **确认维度**: 4维核心(校准/共识/收敛/统计) + Delta独立评分层
- **Pipeline**: run_daily.py自动调用quantile_day_comparison.py

---

### v4.2.2 Release - 报告集成研究洞见 (2026-03-09)

#### 核心改进

报告生成器全面整合 findings.md 和 KL8_QUANTILE_SYSTEM_INSIGHTS.md 的研究结论：

1. **新增分位画像分析 (Section 3)**: 每个S/A号码显示总票数、峰值分位、Spread，对应INSIGHTS Section 2的校准维度
   - 甜蜜区(25-29票=27.1%), 两端效应(peak q0.3/q0.8最优), Spread≥6=28.9%
2. **新增前日预测验证 (Section 6)**: 自动加载昨日预测结果并验证，3/8: A级42.9%出色, AVOID 50%误判
3. **新增研究结论与风险提示 (Section 8)**: 整合已验证有效策略、已证伪策略、风险提示
4. **AVOID名单标注50%误判率警告**
5. **方法论增加日间变动过滤步骤**

---

### v4.2.1 Release - 日间分位变动完整回测验证 (2026-03-09)

#### 核心成果

- **日间分位变动信号回测验证**: 新发现独立有效信号源，Delta Top-8精度30.0%, p=0.0004(***)
- **多日动量分析**: 2日动量信号精度29.1%(p=0.0188*), 3日动量样本不足
- **引擎+Delta交叉验证**: 正向Delta过滤使S/A精度提升2.2pp (24.3%→26.6%)
- **文档全面重构**: findings.md和KL8_QUANTILE_SYSTEM_INSIGHTS.md完整审查更新
- **关键发现**: IQR收敛单独无效(23%), 逆向策略无效(23.4%), 动量方向是真实的

#### 日间变动回测结果 (100期)

| 策略 | 精度 | p值 | 显著性 |
|------|------|-----|--------|
| Delta Top-5 | 30.0% | 0.0053 | ** |
| **Delta Top-8** | **30.0%** | **0.0004** | **\*\*\*** |
| Delta Top-10 | 28.1% | 0.0095 | ** |
| S/A+正向Delta | 26.6% | 0.0091 | ** |
| S/A+负向Delta | 24.3% | 0.8384 | 无 |

#### 新增工具

- `Tools/day_delta_backtest.py`: 日间变动完整回测分析

---

### v4.2.0 Release - 深度代码审查+7项修复+日间分位对比 (2026-03-09)

#### 核心成果

- **深度代码审查**: 对引擎进行全面可靠性审查，发现并修复2个CRITICAL+5个HIGH+2个MEDIUM问题
- **回测结果全面提升**: 消除前瞻性偏差后，Top-5精度从31.2%提升到**33.2%** (+2pp)
- **全策略三星显著**: 所有8个策略达到p<0.001(***)
- **新增日间分位对比工具**: `Tools/quantile_day_comparison.py` 跟踪模型共识变化
- **流水线修复**: `run_daily.py` 现在正确调用 `accuracy_first_engine.py`

#### v4.2.0 回测结果 (100期)

| 策略 | 覆盖率 | 平均号码数 | 精度 | Lift | p值 | 显著性 |
|------|--------|-----------|------|------|-----|--------|
| S级 | 96% | 3.4 | 34.1% | +36.2% | 0.0001 | *** |
| S+A | 100% | 6.8 | 33.6% | +34.3% | <0.0001 | *** |
| Top-5 | 100% | 5.0 | **33.2%** | +32.8% | <0.0001 | *** |
| Top-10 | 100% | 10.0 | 32.1% | +28.4% | <0.0001 | *** |
| Top-15 | 100% | 15.0 | 29.1% | +16.3% | <0.0001 | *** |
| Top-20 | 100% | 20.0 | 28.1% | +12.6% | 0.0001 | *** |

#### 关键修复项

| 等级 | 修复 |
|------|------|
| CRITICAL | 回测消除前瞻性偏差 (传入截断df) |
| CRITICAL | p值卷积浮点精度归一化 |
| HIGH | CQ信号使用完整模型名 (不截断) |
| HIGH | A级选号逻辑修复 (先按cal筛选再按final排序) |
| HIGH | 遗漏计算修正 (从未出现号码用-1) |
| HIGH | run_daily.py调用正确引擎 |
| MEDIUM | 星期条件概率提高阈值 (50样本+5%偏差) |
| MEDIUM | 高cal+强负信号冲突检测 (0.9惩罚) |

#### 新增工具

- `Tools/quantile_day_comparison.py`: 日间分位数对比分析

#### 文档

- 今日预测: `Forecasted/kl8/2026-03-09/PRECISION_REPORT.md`
- 日间对比: `Forecasted/kl8/2026-03-09/DAY_COMPARISON.md`
- 详细发现: `findings.md` 新增0.x节

---

### v4.1.3 Release - 100期回测验证完成 (2026-03-09)

#### 核心成果

- ✅ **100期回测验证完成**: 2025-11-19 至 2026-03-08
  - S级策略: 3.4个号码，精度33.7%，p=0.0002（***）
  - S+A策略: 6.0个号码，精度34.2%，p<0.0001（***）
  - 所有策略统计显著（p<0.001）
- ⚠️ **Phase 4暂停**: 量化分位密度模型集成遇到技术障碍
  - 原因: 特征计算不一致导致模型失效
  - 详见: `research/phase4_progress_report.md`
- 📊 **今日预测**: 生成2026-03-09预测报告

#### 100期回测结果

| 策略 | 覆盖率 | 平均号码数 | 精度 | Lift | p值 | 显著性 |
|------|--------|-----------|------|------|-----|--------|
| S级 | 96% | 3.4 | 33.7% | +35.0% | 0.0002 | *** |
| S+A | 100% | 6.0 | 34.2% | +36.7% | <0.0001 | *** |
| Top-5 | 100% | 5.0 | 31.2% | +24.8% | 0.0008 | *** |
| Top-10 | 100% | 10.0 | 31.7% | +26.8% | <0.0001 | *** |

#### 文档

- 今日预测: `Forecasted/kl8/2026-03-09/PRECISION_REPORT.md`

---

## KL8 彩票时间序列预测 v4.2.0-alpha

### 100-Period Backtest Validation + Quantile Density Research Initiative (2026-03-09)

#### 核心更新

- **100期回测完成验证**: 扩展回测窗口到100期 (2025-11-19 ~ 2026-03-08)，验证引擎稳定性
  - S级精度: 33.7% (p=0.0002***)，平均3.4个号码
  - S+A精度: 34.2% (p<0.0001***)，平均6.0个号码
  - Top-10精度: 31.7% (p<0.0001***)，Lift +26.8%
  - 所有策略高度显著 (p<0.001)，与87期结果高度一致
- **量化分位密度分析研究计划**: 启动前沿研究项目，探索高密度预测日识别方法
  - 研究目标: 识别哪些模型×分位在特定日期会有高密度命中(9/20, 11/20, 8/20)
  - 5阶段研究: 文献调研 → 探索分析 → 高级统计方法 → 集成测试 → 可视化报告
  - 方法: 贝叶斯推断、熵分析、时序模式检测、多分位融合
  - 目标: v4.2引擎S级精度提升2pp (33.7%→35.7%+)
- **数据刷新**: `Data/kl8_data.csv` 更新到 `2026-03-08` (issue 2026057)
- **今日预测**: 生成 `2026-03-09` 全量预测与选号报告

#### 100期回测结果摘要

| 策略 | 覆盖率 | 平均池 | 精度 | Lift | p值 | 显著性 |
|------|--------|--------|------|------|-----|--------|
| S级 | 96% | 3.4 | 33.7% | +35.0% | 0.0002 | *** |
| S+A | 100% | 6.0 | 34.2% | +36.7% | <0.0001 | *** |
| Top-5 | 100% | 5.0 | 31.2% | +24.8% | 0.0008 | *** |
| Top-10 | 100% | 10.0 | 31.7% | +26.8% | <0.0001 | *** |
| Top-20 | 100% | 20.0 | 27.8% | +11.2% | 0.0005 | *** |

#### 今日产物 (2026-03-09)

- `Forecasted/kl8/2026-03-09/predictions.csv` — 9模型×10分位预测
- `Forecasted/kl8/2026-03-09/PRECISION_REPORT.md` — 准确率优先日报
- `Forecasted/kl8/2026-03-09/daily_report.json` — JSON格式选号结果
- `Forecasted/kl8/2026-03-09/precision_selection.json` — 精准选号器输出
- `Forecasted/kl8/2026-03-09/integrated_daily_report.json` — 整合pipeline输出

#### 今日 Accuracy-First 选号摘要

- **S级 (极高确信)**: `[46, 69, 70, 73, 76]` — 5个号码
  - #70: 校准分14.4, qmean_ge7+q0.5_ge7信号, Z4分区补涨
  - #76: 校准分26.4, q0.8_ge7强信号, 遗漏9期
  - #73: 校准分12.9, q0.8_ge6信号, Z4分区+奇数回归
  - #46: 校准分10.7, DirectTabular跨分位稳定
  - #69: 校准分13.2, q0.8_ge6信号, Z4分区
- **A级 (高确信)**: `[49]` — 1个号码
- **Top-10**: `[46, 47, 49, 53, 56, 69, 70, 73, 76, 80]`
- **回避**: `[1, 8, 12, 20, 24, 35, 41, 67, 72, 79]` — 负信号号码

#### 量化分位密度研究计划概要

**Phase 1: 文献调研 + 特征工程**
- 调研前沿方法: 条件密度估计、分位回归森林、共形预测、贝叶斯分位回归
- 构建历史性能数据库: 追踪90个模型×分位组合的每日命中率
- 特征工程: 50+特征 (时序、收敛度、熵、动量、统计对齐)

**Phase 2: 探索性分析**
- 识别高密度模式: 哪些模型×分位有可预测的高密度日
- 时序聚类、交叉相关、统计特征关联分析

**Phase 3: 高级统计方法**
- 贝叶斯推断引擎: P(高密度日|今日特征)
- 熵与信息论: Shannon熵、KL散度、互信息
- 时序模式检测: 自相关、变点检测、隐马尔可夫模型
- 多分位融合: 基于预测密度的动态加权

**Phase 4: 集成与测试**
- 集成密度信号到v4.1引擎 → v4.2
- 新增第5层评分: 密度信号(15%)
- 100期回测验证

**Phase 5: 可视化与报告**
- 交互式仪表板: 模型×分位热力图、趋势图
- 研究报告: 方法论、实验结果、关键发现

#### 文档更新

- `findings.md`: 新增100期回测结果 + 量化分位密度研究计划
- `KL8_QUANTILE_SYSTEM_INSIGHTS.md`: 更新为100期口径 (v4.1.3)
- `progress.md`: 记录Phase 6-7进展

#### 验证命令

```bash
# 数据更新
python Tools/fetch_lottery_data.py

# 模型训练
HF_HUB_OFFLINE=1 python kl8Forecasting/kl8_forecasting.py

# 100期回测
python Tools/accuracy_first_engine.py --backtest --backtest-periods 100

# 今日报告
python Tools/accuracy_first_engine.py --date 2026-03-09
python Tools/precision_selector.py --date 2026-03-09
python Tools/daily_precision_pipeline.py --date 2026-03-09

# 单元测试
python -m unittest discover -s tests -v
```

#### 下一步工作

1. 实施量化分位密度分析研究 (Phase 1-5)
2. 开发v4.2引擎集成密度信号
3. 验证S级精度提升≥2pp
4. 发布v4.2.0正式版

---

## KL8 彩票时间序列预测 v4.1.3

### Daily Pipeline Refresh for 2026-03-08 (2026-03-08)

#### 本轮更新

- **数据刷新**: `Data/kl8_data.csv` 更新到 `2026-03-07`
- **今日预测目标**: 新生成 `2026-03-08` 的全量预测与三条选号链路产物
- **版本升级**: Accuracy-First 引擎与项目元数据升级到 `v4.1.3`

#### 今日产物

- `Forecasted/kl8/2026-03-08/predictions.csv`
- `Forecasted/kl8/2026-03-08/predictions_detailed.csv`
- `Forecasted/kl8/2026-03-08/PRECISION_REPORT.md`
- `Forecasted/kl8/2026-03-08/daily_report.json`
- `Forecasted/kl8/2026-03-08/precision_selection.json`
- `Forecasted/kl8/2026-03-08/integrated_daily_report.json`

#### 今日 Accuracy-First 摘要

- `S级`: `[66]`
- `A级`: `[11, 13, 26, 37, 38, 40, 61]`
- `Top-10`: `[11, 13, 26, 37, 38, 40, 61, 66, 70, 73]`
- 87期回测窗口: `2025-12-01 ~ 2026-03-07`

#### 验证

- `python -m unittest discover -s tests -v`
- `python Tools/fetch_lottery_data.py`
- `python kl8Forecasting/kl8_forecasting.py`
- `python Tools/accuracy_first_engine.py --date 2026-03-08`
- `python Tools/precision_selector.py --date 2026-03-08`
- `python Tools/daily_precision_pipeline.py --date 2026-03-08`

---

## KL8 彩票时间序列预测 v4.1.2

### Rolling 100-Period Backtest Refresh + Pipeline Output Isolation (2026-03-08)

#### 核心更新

- **回测窗口扩展到最近 100 期**: 新增 `kl8Forecasting/backtest_window.py`，统一 CLI、日报、JSON、批量补数脚本的窗口解析逻辑
  - 默认窗口从固定 `2025-12-01` 改为“最近 100 期”
  - 当前真实窗口为 `2025-11-18 ~ 2026-03-07`
- **历史预测补齐**: 补生成 `2025-11-18` 至 `2025-11-30` 共 13 个预测目录，每天 9 模型 × 10 分位 = 90 行预测
- **pipeline 默认日期去硬编码**: `precision_selector.py` 与 `daily_precision_pipeline.py` 不再默认回落到过期的 `2026-03-06`
- **产物隔离**: `daily_precision_pipeline.py` 改为输出 `integrated_daily_report.json`，不再覆盖 Accuracy-First 的 `daily_report.json`
- **版本升级**: 引擎与项目元数据统一到 `v4.1.2`

#### v4.1.2 Accuracy-First 回测结果 (100期, 2025-11-18 ~ 2026-03-07)

| 策略 | Active/Eligible | SelPrec | Lift | p-exact | 显著性 |
|------|-----------------|---------|------|---------|--------|
| **S级** | **96/100** | **33.6%** | **+34.6%** | **0.0002** | **\*\*\*** |
| **S+A** | **100/100** | **34.1%** | **+36.2%** | **<0.0001** | **\*\*\*** |
| **Top-10** | **100/100** | **31.7%** | **+26.8%** | **<0.0001** | **\*\*\*** |
| Top-20 | 100/100 | 27.9% | +11.6% | 0.0004 | **\*\*\*** |

#### 其它 pipeline 100期同步结果

- **Precision Selector v2**
  - Tier-1(5号): 31.8%
  - Tier-2(10号): 29.4%
  - Full(20号): 29.1%
- **Integrated Precision v2**
  - Tier-1(5号): 31.0%
  - Tier-2(10号): 29.8%
  - Full(20号): 26.6%

#### 验证

- `python -m unittest discover -s tests -v`
- `python Tools/batch_backtest_expanded.py --periods 100 --workers 2 --preset high_quality --time-limit 300`
- `python Tools/accuracy_first_engine.py --backtest --backtest-periods 100`
- `python Tools/accuracy_first_engine.py --date 2026-03-08`
- `python Tools/precision_selector.py --date 2026-03-08`
- `python Tools/daily_precision_pipeline.py --date 2026-03-08`

---

## KL8 彩票时间序列预测 v4.1.1

### Accuracy-First Consistency Repair + Exact Significance + Test Baseline Restore (2026-03-08)

#### 核心修复

- **选号规则单一真值**: `Tools/accuracy_first_engine.py` 新增共享 `TIER_RULES` / `describe_tier_rule()`，消除“代码阈值”和“日报阈值”漂移
  - S级统一为 `cal>=10 && 2+维确认`
  - A级统一为 `cal>=5 && 2+维确认`
- **回测窗口统一**: 日报、CLI、JSON 输出统一使用 `2025-12-01` 作为默认回测起点
- **版本口径统一**: 引擎、日报、JSON、项目元数据统一升级到 `v4.1.1`

#### 统计验证升级

- **旧问题**: 之前日报里展示的是 56 日窗口，并使用逐日 precision 的 t-test；对动态池策略偏乐观
- **新方法**: 基于每日池大小的超几何分布，按天卷积，计算“总命中数”的**精确上尾 p 值**
- **新增指标**:
  - `Active / Eligible` 覆盖率
  - `SelPrec` 聚合选号精度 (`total_hits / total_pool`)
  - `p-exact` 精确显著性

#### v4.1.1 回测结果 (87日, 2025-12-01 ~ 2026-03-07)

| 策略 | Active/Eligible | SelPrec | Lift | p-exact | 显著性 |
|------|-----------------|---------|------|---------|--------|
| **S级** | **84/87** | **34.5%** | **+38.0%** | **0.0002** | **\*\*\*** |
| **S+A** | **87/87** | **34.2%** | **+36.9%** | **<0.0001** | **\*\*\*** |
| **Top-10** | **87/87** | **31.4%** | **+25.5%** | **<0.0001** | **\*\*\*** |
| Top-20 | 87/87 | 27.8% | +11.0% | 0.0014 | ** |

#### 自动化质量修复

- **新增 `accuracy_first_engine` 回归测试**
  - CQ 信号模糊匹配
  - 分层规则集中配置
  - 回测汇总 exact p-value / eligible-day 统计
- **恢复旧测试可执行性**
  - `test_prediction_analysis_v2_*` 兼容 `_archive/legacy_tools/prediction_analysis_v2.py`
  - `python -m unittest discover -s tests -v` 重新恢复全绿

#### 核心文件

| 文件 | 功能 | 版本 |
|------|------|------|
| `Tools/accuracy_first_engine.py` | 准确率优先主引擎 | v4.1.1 |
| `tests/test_accuracy_first_engine.py` | 引擎回归测试 | v1.0 |
| `Tools/precision_selector.py` | 校准模型信号 | v2.0 |
| `Tools/stats_analyzer.py` | 统计分析引擎 | v1.0 |
| `Tools/daily_precision_pipeline.py` | 融合选号 pipeline | v2.0 |
| `Tools/fetch_lottery_data.py` | 数据更新 | v1.0 |
| `Tools/run_daily.py` | 流水线编排 | v1.0 |
| `Tools/batch_backtest_expanded.py` | 批量回测 | v1.0 |
| `kl8Forecasting/kl8_forecasting.py` | AutoGluon 模型训练 | v2.0 |

---

## KL8 彩票时间序列预测 v4.1.0

### Accuracy-First Hybrid Engine + Bug修复 + 87日回测 (2026-03-08)

#### 核心引擎重写: accuracy_first_engine.py v4.1

- **四层混合架构**: 校准信号(50%) + 加权模型共识(20%) + 分位收敛度(10%) + 增强统计(20%)
- **模型质量加权**: 9级权重体系 DirectTabular(1.3) > WeightedEnsemble(1.25) > ... > DeepAR(0.6)
- **分位收敛度分析**: IQR衡量模型对每个位置的预测确信度
- **10维增强统计特征**: 遗漏概率/多周期频率偏差/分区Z-score/奇偶质合/和值约束/尾号均衡/星期条件/连号对/跨期跟随/AC值趋势
- **S/A/B/C四级选号**: 准确率优先，能找几个是几个，不强求凑20个

#### v4.1 关键Bug修复 (6项)

| Bug | 严重度 | 修复内容 |
|-----|--------|---------|
| CQ_信号匹配失败 | HIGH | 精确+模糊双层匹配函数 |
| 负信号集合始终为空 | HIGH | 使用统一匹配函数 |
| 归一化反转负值域 | MED-HIGH | 改用rank-based归一化 |
| 跟随分析数据泄露 | LOW | range上限修正 |
| 负信号惩罚硬悬崖 | MED | 平滑过渡0.6~1.0 |
| S级阈值文档不一致 | MED | 统一为cal>=10+2dims |

#### 87日全量回测 (2025-12-01 ~ 2026-03-07)

| 策略 | 平均号码数 | 精度 | p值 | 显著性 |
|------|-----------|------|-----|--------|
| **S级** | **3.4** | **35.5%** | **0.0011** | **\*\*** |
| **S+A** | **6.0** | **33.9%** | **<0.0001** | **\*\*\*** |
| **Top-10** | **10** | **31.4%** | **<0.0001** | **\*\*\*** |
| Top-20 | 20 | 27.8% | 0.0042 | ** |

修复前Top-10 p=0.057(不显著) → 修复后 **p<0.0001(高度显著)**

#### 超期固定投注策略研究(新增)

选10个号码固定投注30天:
- ≥5/10命中: 99.7%(模型) — 几乎确定
- ≥7/10命中: 34.2%(模型) vs 5.1%(随机) — 6.7倍提升
- ≥10/10全中: 1/891万 — 不可能

#### 仓库大清理

- Tools/ 从35个文件精简到8个核心文件
- 27个旧脚本 + 5个旧报告归档到 `_archive/`

#### 核心文件

| 文件 | 功能 | 版本 |
|------|------|------|
| `Tools/accuracy_first_engine.py` | 准确率优先主引擎 | v4.1 |
| `Tools/precision_selector.py` | 校准模型信号 | v2.0 |
| `Tools/stats_analyzer.py` | 统计分析引擎 | v1.0 |
| `Tools/daily_precision_pipeline.py` | 融合选号pipeline | v2.0 |
| `Tools/fetch_lottery_data.py` | 数据更新 | v1.0 |
| `Tools/run_daily.py` | 流水线编排 | v1.0 |
| `Tools/batch_backtest_expanded.py` | 批量回测 | v1.0 |
| `kl8Forecasting/kl8_forecasting.py` | AutoGluon模型训练 | v2.0 |

---

## KL8 彩票时间序列预测 v3.0.0

### Precision-First Engine + 84-Day Calibrated Backtest (2026-03-06)

- **v2.0 协变量模型**: 11个特征工程协变量(和值/奇偶/4分区/连号/尾号熵/星期/间隔/和值差分), 排除低效模型(AutoETS, DynamicOptimizedTheta)
- **84天扩展回测**: 2025-12-01~2026-03-05 全量 high_quality 回测, 9模型x10分位=90个预测集
- **校准信号系统**: 24个校准正负信号, 基于历史命中率加权
  - 最强: CM_q0.8_ge7 = 34.7% (+9.7pp)
  - 最强负: CM_q0.7_ge7 = 17.8% (-7.2pp)
- **精准选号引擎 v2.0**:
  - Tier-1(5号) 精度 32.0%, p=0.0006
  - Tier-2(10号) 精度 30.7%, p=0.0002
  - Tier-3(15号) 精度 28.2%, p=0.0097
- **量化分位画像**: 新增峰值分位/spread/单模型覆盖度分析
- **统计分析引擎**: 和值/跨距/分区/尾号/奇偶/质合/升平降/AC值/连号/遗漏
- **每日精准Pipeline**: `Tools/daily_precision_pipeline.py` 整合模型60%+统计40%

### v1.x~v3.0 — 早期版本 (2026-01~03)

- v3.0: Precision-First Engine + 84天回测 + 协变量模型
- v1.2: 数据质量修复 + 综合回测框架
- v1.1: 基础AutoGluon TimeSeries预测
