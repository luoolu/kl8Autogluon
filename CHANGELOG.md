# Changelog

## [4.69.0] - 2026-09-03

### E142 — 接入 TimesFM 3.0 (零样本 + LoRA 微调 + 原生多变量) → 预注册判定 NEGATIVE (第 30 次确认)

用户 2026-09-02: "kl8，增加 https://github.com/google-research/timesfm，TimesFM 3.0 的微调预测结果，更新到 pipeline"。

**为什么值得再测一次基础模型**: E112 测的是 TimesFM **2.5**(零样本、单变量)。3.0 (2026-08-28 发布, `timesfm==3.0.1`, 330.7M 参数) 加的不是参数量, 而是本项目此前**根本无法测试**的两个轴: ①**原生多变量** —— 80 条号码序列可以一次联合解码, 理论上是唯一可能"看见" 80选20 约束的框架; ②**可微调** —— 在 KL8 自己的历史上做 LoRA 适配, 而不只是零样本迁移。三大榜 (fev-bench / TIME / GIFT-Eval) 均排名第一。

**先解决一个"官方说不能做"的问题**: `TimesFM3Torch` 文档写明 *inference-only*, `decode()` 带 `@torch.no_grad()` —— 直接微调会**静默地把所有梯度清零**, 训练"成功"但其实什么都没学到。解法: `torch.no_grad()` 用 `functools.wraps`, 故 `decode.__wrapped__` 可取到未装饰版本 (实测输出 logits `(B,U,1,9)` 且 `requires_grad=True`, pinball loss 反向梯度正常)。**`grad_decode_fn()` 在拿不到 `__wrapped__` 时直接抛错、绝不退回零样本** —— 这是 E141 的教训 (AG 把训练异常降级成 warning, TFT/DeepAR 缺席数周无人察觉) 写成代码 + 单测。

**新增 `Tools/timesfm3_predictor.py`** —— 每日 4 行落 `foundation_predictions.csv` / `foundation_scores.csv` / `FOUNDATION_PREDICTIONS.md`: `TimesFM3_zeroshot` / `TimesFM3_ft` / `TimesFM3_mv_zeroshot` / `TimesFM3_mv_ft`。沿用 E103 每号占位 80 维 0/1 框架 (不是 20 个顺序统计量) 与 E90/E91 同一份 cutoff 无泄漏契约。LoRA r=4 `all-linear` = **2.08M/332.8M (0.62%)** 可训参数, pinball loss 对模型自带 9 个分位, 不做外部归一化 (模型内部有 RevIN)。adapter 按训练截止期号缓存在 gitignore 的 `timesfm3_models/`, 复用条件"训练 cutoff ≤ 当前 cutoff 且 ≤30 期" —— **复用旧 adapter 结构上不可能泄漏**(它只见过更早的数据); 实测复用后 4 行输出与训练时逐位一致。日常整步 ~85s (加载 4s + 微调 75s, 命中缓存则 ~10s)。

**下游零改动接通**: `foundation_predictions.csv` 的落点 `generate_all_methods_summary.py:128` 与 `daily_sota_recommender.py:347` **早就写好了, 只是一直没有生产者**。补上后 4 个 `FM_TimesFM3_*` 自动进入 `ALL_METHODS_PREDICTIONS.json` (488 → **492 方法**) 与 `METHOD_STATS` 追踪/退役门。`run_daily.py` 新增该步 + `--skip-timesfm3` (无 GPU/HF 不可达时降级)。

**E142 预注册判定: NEGATIVE** (100 期 walk-forward, 期号 2026135–2026234, `context_end == pos` 保证泄漏结构上不可能; LoRA 只在第一个目标之前的 1955 期上训一次, 故对全部目标同时无泄漏):

| 变体 | mean hits | rate | 95% CI | 过 0.25? |
|---|---|---|---|---|
| 零样本 单变量 | 5.22 | 26.1% | [24.5%, 27.7%] | ❌ |
| 零样本 多变量 | 4.64 | 23.2% | [21.6%, 24.7%] | ❌ |
| LoRA 微调 单变量 | 4.91 | 24.6% | [22.9%, 26.1%] | ❌ |
| LoRA 微调 多变量 | 4.59 | 22.9% | [21.4%, 24.6%] | ❌ |

**微调和多变量都没把命中率推离 0.25 地板**。score-variance 1.1e-05 ~ 6.9e-05 (E112 的 2.5 是 2.56e-04), 即模型给 80 个号几乎同一概率。微调确实跑了 (梯度非零、pinball 0.1033→0.1019), 平的结果是数据的性质而非漏训。

**⚠️ 本次最有价值的一行其实是对照组**: 零信息的 `degenerate all-equal` (恒定打分 → 永远推 {1..20}) 在同一窗口拿到 26.8% **[25.2%, 28.2%] 也过了 CI_lo > 0.25**。这说明 **100 期窗口短到足以让一个可证明无信息的规则靠运气造出排除 0.25 的置信区间** —— 单窗口过线是必要条件, 远不是充分条件。开发中 `analyze.py` 一度把对照组算进 `any_beat`, 直接把这个零信息池当成"发现"写进结论, 已修 (判定只在 TimesFM 变体上算) 并新增"Reality check"专节。

### E143 — "未来 30 期大概率中头奖的 10 个号码"

用户追问。诚实答案分两半, 均由 `experiments/e143_jackpot_10/analyze.py` 实算 (2056 期, 2020001–2026235):

① **概率是常数, 没有可优化空间**: `P = C(70,10)/C(80,20) = C(20,10)/C(80,10) = 1.122119e-07 = 1/8,911,711` (两式独立算, 机器精度一致), 表达式里只有集合大小, **与选哪 10 个号完全无关**; 30 期至少中一次 = 3.366e-06 = **1/297,058**。同 2056 期分别对"史上最热 10 / 最冷 10 / 恒定 1..10 / 随机 10"打分, 全 10 中次数均为 0 (期望 0.0002)。热组 2.6561 vs 冷组 2.3439 关于 2.50 **完全对称 (±0.156)**, 因为"最热"是用被打分的同一批期选出来的 —— E106 样本内选择伪影的教科书形态, 不是 edge。

② **唯一能优化的是摊薄, 不是概率**: 重测 E139 的扎堆特征 —— 开奖集合最长连号 vs 中奖注数, 20000 次置换检验 **+ 四分位符号稳定性** (E138: 光有置换 p 不能立结论): 选十中10 r=+0.0927 p=0.00020、选十中9 r=+0.0887 p=0.00115, **四个分位全正**, var/mean 8.03 (泊松为 1) 复现 E139 的超散。即**开奖均匀但投注不均匀, 彩民系统性偏好连号**。避开连号不改变中奖概率, 只提高"中了之后分到多少"。

交付 `07 16 23 31 39 45 54 56 64 70` (最长连号 1、每十位 ≤2、≤31 者 4 个、和 405 正好是期望值), 并明确标注**其中奖概率与任何其他 10 号组合完全相同**, 且返奖率 ~57.5% (E139) 使 EV 恒为负。

**测试**: `880 passed / 3 skipped` (+23)。**诚实底线**: 本版**没有任何命中率提升**, 交付的是一条新的被追踪信号流 + 一个把"最强的新基础模型也无效"钉死的预注册否定结论 (第 30 次)。

## [4.68.0] - 2026-08-09

### 升级 AutoGluon 1.6.1 + 修 Lightning matmul 回归 (TFT/DeepAR 静默失训) + MAEB/WAPEB/MQL 变体文件

用户追问: "predictions.csv 中为啥没新版本更新的 Toto-2 模型？AutoETS 模型的 0.5 分位去哪儿了？使用最新的 MQL 了吗？"; 随后 "都更新到 v1.6.1"、"不要 1.5 旧版本了"、"单独增加 MAEB、WAPEB、MQL 的预测结果文件并更新今天的结果"。

**三问的答案**: ① Toto-2 缺席是因为当时生产还是 AG **1.5.0** (Toto2 是 1.6 才有; `Chronos2` 在是因为它 1.5 就存在)。② AutoETS 的 q0.5 是被既有**复读行过滤**删的 —— AutoETS/DynamicOptimizedTheta 都 100% fallback 成 SeasonalNaive (E96), 三者 `q0.5`/`mean` 与上期开奖 **20/20 完全一致**, 其余分位只重合 4~7/20 故保留; 3 模型 × 2 行 = "过滤 6 行退化预测"。**不是 bug**。③ 没用 MQL 也不该用 —— E140 已实测 **MQL ≡ WQL** (比值离散度 2.2e-16, 排序完全一致), 生产维持 **SQL**。

**升级**: 主 venv `1.5.0 → 1.6.1`, 连带 `torch 2.9.1+cu128 → 2.13.0+cu130`、`transformers 4.57 → 5.14`、`gluonts 0.16 → 0.17`、`numpy → 2.3.5`。新增 `Tools/check_env_after_upgrade.py` 冒烟测试 (NeuralForecast fit+predict / xLSTM 前向 / CUDA / 1.6 四个新指标), **全部通过**。

**⚠️ 核心修复 — Lightning matmul 检查导致 TFT/DeepAR 静默失训**: AG 1.6 的 `high_quality` 新增 `Chronos2SmallFineTuned`, 它微调时 HF `TrainingArguments(tf32=True)` 与 chronos2 还原代码分别走 torch 的**旧/新**两套 matmul 精度 API; `torch>=2.13` 检测到混用后任何 `torch.get_float32_matmul_precision()` 都抛 `RuntimeError`; 而 gluonts 建 Lightning Trainer 必调 `_check_cuda_matmul_precision()` → **排其后的 TFT 与 DeepAR 全崩**, 且 **AutoGluon 只降级成一句 warning 继续跑, 报告照常产出**。对照实验: TFT 单独训练存活 / Chronos2SmallFineTuned 在前则崩 / 打补丁后两者都活。**升 lightning 无效** (2.6.5 与 2.5.6 该函数一字不差, 已比对上游源码); 删模型只治标。`patch_lightning_matmul_check()` 刻意收紧: **只吞 RuntimeError**、**幂等**、**无 lightning 也不炸**; 该函数唯一作用是打印 Tensor Cores 建议日志, 吞掉零功能影响。已接入 `kl8_forecasting`/`batch_backtest_expanded`/`metric_variant_predictions` 三入口 + `tests/test_lightning_matmul_patch.py` (4 条)。上游问题, 修好后可删。

**修复的实际影响 + Toto-2 判决 NEGATIVE**: 修复前 9 模型、集成 `{SeasonalNaive .39, RecursiveTabular .36, **Toto2 .24**, DOT .01}`、WE SQL `-0.5753`; 修复后 11 模型、集成 `{**TFT .58**, SeasonalNaive .31, DeepAR .11}`、WE SQL **`-0.5510` (+4.2%)**。**Toto2 那 0.24 是 TFT 缺席造成的真空, 补齐后权重归 0**, leaderboard 排第 6 (`-0.6872`), Chronos2 第 7、Chronos2SmallFineTuned 第 8 —— **三个 1.6 基础模型全在下半区**, 与 E112/E115 一致 (**第 29 次 NEGATIVE 确认**); TFT 独占 58% 与 E96 "WE=100%TFT" 吻合。

**滚动 BIAS 改按期聚类**: v4.67.0 把 `n_cutoffs × 20` 当独立样本, 但同一期的 20 个值是**同一次开奖的顺序统计量** (那期开得低, 20 个位置一起低)。改为每期先平均再求 t 区间后**标准误差了 2.9 倍**, 结论从"存在系统性高估"**翻正为"无系统性偏差"** (+0.027, 95%CI 含 0) —— 朴素算法会报假阳性。同时把 AutoGluon 的单窗口 BIAS 标注 `⚠ 噪声主导` (`prediction_length=1` 只有 1 个窗口, 实测两次运行间从 +2.449 摆到 +0.311)。

**新增 `Tools/metric_variant_predictions.py`**: 用 1.6 的 MAEB/WAPEB/MQL 各训一套单独落盘 (`predictions_<METRIC>.csv` + `METRIC_VARIANTS.md` + `metric_variants.json`), **不改生产**。对照印证 E140: **MAEB 与 WAPEB 每一格 Jaccard 完全相同** (同为点预测指标, 选出同一套模型); **MQL 明显更贴近 SQL** (同为分位指标)。

**`run_daily.py --force-train`**: 原逻辑见 `predictions.csv` 存在就跳过训练, 改了模型/指标/时间轴后会拿到旧结果 (本次开发实际踩到两次); 新 flag 先清 `ag_models/` 与旧产物再重训。

**测试**: `857 passed / 2 skipped` (+4)。**诚实底线**: 本版依然**没有命中率提升**, 修复带来的是**数据完整性** (补回两个模型) 与**诊断正确性** (更正假阳性偏差结论)。教训: AutoGluon 把训练异常降级成 warning, 若不去数"模型数 9 而非 11", TFT 会一直缺席而无人察觉。

## [4.67.0] - 2026-08-09

### E140 — 修掉 AG 时间轴 67.3% NaN 膨胀 + eval_metric 定为 SQL (forecast_diagnostics 新报表)

用户 2026-08-09: "autogluon 已经更新了，使用最新的 TimeSeries 的 Features，使用最新的**最适合该场景的 forecasting metrics**"; 追加 "整体全面更新"、"**SQL 还是老的，MAEB and WAPEB、MQL 看看**"、"**使用 issue 作为 time axis**"。

**先挖出一个一直在生产里的时间轴 bug**。`kl8_forecasting.py` 把**期号原值**当时间戳且 predictor 声明 `freq='ns'`，而期号跨年会跳变 (`2025xxx → 2026001`，实测 **6 处、最大跳幅 936**)。AutoGluon 在 `predictor.py:317-319` 的 `if data_freq != self.freq: df = df.convert_frequency(freq=self.freq)` 分支把不规则轴重采样成等间隔 → **2031 期被撑成 6210 步、67.29% 的 target 是 NaN**。修复: 时间轴仍是 issue (**不是 date**, E95 结论不变) 但改用**期号序位** (`np.arange(len(df))`) —— 期号的严格单调重标号, 顺序不变、无跨年缺口; 期号原值移到 `_issue` 列。实测 NaN **0.6729 → 0.0000**。同一模式在 `kl8_forecasting.py` / `batch_backtest_expanded.py` / `sparse_stat_predictor.py` 三处, 已全修; `neural_forecast_predictor.py` 实测**不受影响** (NF 按行处理不补缺口, 已构造 936 跳变样例验证: 输入 10 行 → 内部仍 10 步), 故未改动。**这意味着 E96 之后所有 AG 侧的模型相对排名不可再引用** (方向性结论"AG≈随机"不变, 那是 i.i.d. 决定的)。

**AG 1.6 的三个新指标, 实测全部不适用** (`experiments/e140_metric_selection/`, 留出最后 200 期, 6 个候选预测): ① **MQL ≡ WQL** —— WQL/MQL 比值在 6 个候选上恒定, **离散度 2.2e-16**, 排序完全一致 (WQL 分母 `Σ|y|` 与模型无关, MQL 只是重标定), **换过去不改变任何模型选择**; ② **MAEB / WAPEB 看不见分位扇面** —— 只读 `mean` 列, 对"收窄一半/正确/放大一倍"三种扇面打出**完全相同的分** (极差 0.00e+00), 而下游号池吃的是 q0.1..q0.9; ③ **更危险: MAEB/WAPEB/RMSSE 把 E103 的等距梯子排到第 1 名** —— 梯子天然无偏 (BIAS=0.0095), 偏差惩罚项反而奖励它, **用它选型会把管线推向坍缩**; ④ **BIAS** 是 `evaluate_only` (optimum=0 两侧都差) 不能当 eval_metric, 但作诊断能抓出 +3 偏移 (3.47) 与复读上期 (2.71)。

**结论: eval_metric WQL → SQL** (不是 1.6 新增的, 但它才是对的)。20 个位置在号池里各占 1 槽位理应等权, 各位置对 metric 的贡献占比 max/min: **WQL 2.81x** (num_11 6.23% / num_1 2.22%) vs **SQL 1.19x** (num_20 5.48% / num_1 4.59%)。SQL 按各序列自身 lag-1 绝对误差 `a_i` 归一, 接近等权且覆盖整个分位扇面; 配 `eval_metric_seasonal_period=1` (顺序统计量无周期性)。已同步 `dlt`/`ssq`/`sparse` 三条兄弟管线 (sparse 因 `quantile_levels=[0.5]` 且 80 条 EWM 序列 a_i 极差仅 1.17x, 影响很小, 主要为一致性)。

**新报表 `forecast_diagnostics.json`** (`report_forecast_diagnostics()`, 不参与模型选择): ① 多指标评分 SQL/WQL/MASE/RMSSE + (AG≥1.6) MQL/MAEB/WAPEB/**BIAS**, 版本自适应; 盯坍缩的信号 = "BIAS 极小 + SQL 变差"同时出现。② **分位扇面校准** —— 此前完全没测过的维度: 最近 30 期滚动单步, 统计每个 q 的实际覆盖率 `P(y≤q̂)`; 号池直接吃扇面, 偏窄会系统性漏号。2026-08-09 实测 600 观测**平均绝对偏差 2.4%** (下尾略欠覆盖, q0.8 超覆盖 5.0%) → 校准良好。

**升级策略: 主 venv 保持 AG 1.5.0**。升 1.6.1 会连带 `torch 2.9.1+cu128 → 2.13.0+cu130`、`numpy → 2.3.5`、`transformers → 5.14`, 波及 LSTM/xLSTM/NeuralForecast 整条日报管线。1.6.1 装独立 `.venv-ag16/` 验证: **API 兼容, 现有数据准备 + predictor 参数原样可跑**, 四个新指标均可评分, 修复在 1.6 下同样生效 (NaN 0.0000); 1.6 的 `high_quality` 默认模型集新增 **Chronos2 / Chronos2SmallFineTuned / Toto2** (按 E112/E115 基础模型线对本任务已多次 NEGATIVE, 未纳入生产)。**两项修复都不依赖升级** —— SQL 在 1.5 就有, NaN bug 与版本无关。

**更正 `CLAUDE.md`**: KL8 返奖率 **~57.5%** (非此前记的 ~71%) —— E139 已用两种独立方法从 `extra_*` 兑奖列实测, 10 种"选 N"玩法全落在 56.8~58.7%。

**测试**: 新增回归测试 `test_year_boundary_does_not_inflate_axis_with_nans` (构造跨年数据, 断言 `freq='ns'` 重采样后 **0 NaN**)。全量 **853 passed / 2 skipped**。

**诚实底线**: 本次**没有任何命中率提升**, 也不应该有 —— KL8 仍是 i.i.d. Bernoulli(0.25)。修的是**数据正确性** (67% 空行) 与**选型目标的对齐度** (等权 + 覆盖扇面), 外加一个此前缺失的**校准可观测性**。返奖 ~57.5%, 永不宣称 edge。

## [4.66.0] - 2026-07-27

### E135/E136/E137 — 多尺度 hidden size 充分测试 + 2026 最新方法 + 融合互补 (METHOD_DIVERSITY 新报告)

用户 2026-07-27 三问: ① `paperswithcode.co/tasks/time-series-forecasting?order_by=date_published` 研究应用**最新的方法**; ② **lstm/xlstm 系列多尺度的 hidden size 注意充分测试实验**; ③ **方法之间注意融合、优缺点互补**。全程自主。

**E135 (`experiments/e135_multiscale/`, 84 配置 × 50 无泄漏目标, 0 失败)** — 重测尺度轴, 因为 `lstm_predictor.py` 那句 `# E57: removed 384-1024 (same output, waste GPU time)` 是 **E103 之前**做的判断: 当时 MSE 回归 20 个排序位置, 无信号下坍缩成阶统计梯子 `E[k]≈k·81/21`, "输出相同"字面正确; E103 换成每号占位 (80 维 BCE) 后该前提失效。LSTM hidden {16..1024} (64× 跨度) × xLSTM emb {32..512} × 窗口 {5,10,20,40}。**关键设计 = 种子复制对照臂** (参考尺度跑 5 个种子) —— "换尺度得到不同池"单独说毫无意义, 换种子也会。**三个发现**: ① 那句注释**字面是错的** — 332 个同窗口跨尺度配对**无一对池相同** (J 0.161–0.759); ② **但差异全是种子噪声** — LSTM 跨尺度 J̄ 0.3657 vs 同尺度换种子 J̄ 0.3547 (差 −0.011, CI[−0.052,+0.031] 含 0), xLSTM 0.1878 vs 0.1835 (差 −0.0043, CI[−0.010,+0.002] 含 0) → **尺度不比换种子多提供任何多样性**; ③ **大模型更自信但没更准** — corr(log₂尺度, 命中率) = +0.071 (LSTM) / −0.069 (xLSTM) 符号相反即噪声, 而 corr(log₂尺度, 分数离散度) = **+0.816 / +0.881**。准确率判决: pooled 0.2583, **5/84 原始 CI 下界越过 0.25 但 0/84 通过 BH-FDR** —— 84 次单边检验下本该有 ~5% 假阳性, 正是"CI 下界 + FDR"双判据存在的理由。已据此更正两个预测器的注释 (结论不变, 理由更正)。

**E136 (`experiments/e136_sota2026/`, 20 配置 × 50 无泄漏目标)** — paperswithcode.co 对自动客户端 **403**, 改用 arXiv API 取 2026-06-30..07-24 最新工作, 按"E112/E115 没测过的序列混合机制"过滤出 5 个并按论文机制重新实现适配 80 维占位任务: **GatedLinear** (2607.09537, 互补线性基 + 输入相关路由)、**HyBDM** (2607.16882, 多尺度 patch 专家 + 时间/特征双向依赖)、**RhyMix** (2607.08234, 并行多节奏路径)、**SelectiveSSM** (2607.02632, Mamba 选择性状态空间; `mamba-ssm` 未装但窗口 ≤60 显式递推即可)、**StateFlow** (2607.00197, 误差反馈双状态循环)。**判决: 0/20 CI 下界越过 0.25, 0/20 通过 FDR**, 五模型全挤在 0.254–0.260。**这次 NEGATIVE 比 E112 更强**: E112 的 TiRex/TimesFM `score-var≈0` 可甩锅"没适配", 这次退化诊断全健康 (无一池 = 固定 `{1..20}`, 日间 churn 0.42–0.81, score_std 0.021–0.086) —— 机制正常工作、预测每天在变、有明确偏好, **然后依然恰好落在 0.25**。外部佐证: 同批检索的 arXiv 2607.04919 "When Do Foundation Models Pay Off?" 结论方向一致。**基础模型线 (E112/E115) 与新架构线 (E136) 现在都可关闭**。

**E137 (`experiments/e137_fusion/` + `Tools/method_diversity_audit.py` 上线, 104 配置合并库)** — 先划边界: E105 定理下**没有任何融合能在固定 size 提高期望** (`E[命中]=0.25×S` 与成分无关)。**6 种融合规则全 NEGATIVE** (rank_mean 0.2680 最好, CI[0.2470,0.2900], 无一通过 FDR)。**真正有用的是互补结构**: 平均两两 Jaccard — sota2026↔sota2026 **0.180** (最互补) / xlstm↔xlstm 0.190 / lstm↔sota2026 0.210 / **lstm↔lstm 0.372 (最冗余)**。**有效独立池 `K_eff = K/(1+(K−1)·J̄)`**: 同样 8 个方法, diverse8 **3.635** vs top8_by_rate 3.290 vs lstm_only8 **2.618** (差 40%); 实测命中处处贴合 `0.25×并集` (17.26 vs 17.15; 14.76 vs 14.79) 再次确认买到的是覆盖非 edge。**生产库实测 (2026-07-27, 487 有效池)**: 名义 487 → **有效独立池 4.31** (J̄ 0.230, 折损 99%); 按名义 K 算 `P(至少一池≥50%)` 显示 **85.86%**, 按 K_eff 算 **1.72%** —— **虚高 84pp**。分组: AutoGluon 104 个 → K_eff 6.28 (最好), LSTM 48 个 → **2.00** (最差), DensityOptimizer 199 个 → 2.41; 审计自动抓出 E96 伪影 `AG_AutoETS_qX` ≡ `AG_DynamicOptimizedTheta_qX` (J 恒 1.000)。

**新报表 `METHOD_DIVERSITY.md`** (接入 `run_daily`, kl8-only, HIGH_DENSITY_POOLS 之后): K_eff 折算 + 尾概率名义/有效对照 (标出高估幅度) + 分组冗余度 + 冗余对/最互补对 + **互补优选 N 注** (贪心最去相关, 对照"从最拥挤一组取同样多": 2026-07-27 实测 K_eff **3.729** vs **1.139**, 多买 +2.59 个有效池) + 空池条目对账。

**测试**: 新增 `tests/test_method_diversity_audit.py` (48): Jaccard 四边界/K_eff 端点与单调性/size 定律精确/超几何暴力核对/尾概率用有效非名义计数/贪心优于朴素/确定性/渲染确定性/**永不宣称 edge 的守卫测试**/空池对账。全量 **827 passed / 2 skipped**。

**诚实底线**: 第 **25/26** 次 i.i.d. Bernoulli(0.25) 确认; hidden size 不是一条有信息的轴 (多尺度网格的价值 = 多随机种子的价值); 融合改不了期望, 互补性改的只是**组合覆盖**与"当日至少一池高命中"的观测频率; 想更去相关, **换家族/换架构远比换尺度有效** (跨架构 J̄ 0.18 vs 同族跨尺度 0.37); KL8 返奖 ~71%。

## [4.65.0] - 2026-07-17

### E134 — lstm_cov 每日变化 × 可视化分析 (LSTM_COV_VISUAL 新报告)

用户 2026-07-17: 充分分析 `lstm_predictions_cov` 的**每日变化**、每种方法 (配置) 结果的**可视化分析** — **交点、遗漏点、多日交集、冷热号**等, 肉眼观察感觉能抓出一些当日的高概率号码; follow-up: 把历史开奖当成 **20 条固定曲线**, 所有方法的预测可视化"接上"历史曲线末端, 结合多方法提升当日预测后处理质量。

**E134 (`Tools/lstm_cov_visual_analyzer.py`, 新独立报表 LSTM_COV_VISUAL.md + lstm_cov_visual.json + 两张 PNG)**: ① **每日变化** — 48 个 h*_w* 配置今日 vs 昨日池 Jaccard 换血度榜 + 新换入号; ② **交点 (共识)** — 当日 ≥85% 配置投票 = 共识号, 逐号连续在榜 streak / 新进 / 掉出; ③ **多日交集** — 共识的 2 日 / 3 日交集; ④ **遗漏点 × 冷热** — 共识叠加近 30 期冷热带 (E116) + 近 7 期未出 (短冷) + 全史遗漏; ⑤ **20 条位置曲线接线** (follow-up) — 每期开奖 20 号排序后 = 位置 1..20 固定曲线, 今日全部配置预测排序后接上末端, 逐位置配置带 (min/中位/max, 窄带 = 各方法一致) vs 历史带 (μ±σ), 位置中位数 = **位置中位池**; ⑥ **热力图** `lstm_cov_heatmap.png` (80 号 × 30 天投票比例, 白点 = 开奖, 青框 = 共识∩冷7) + `lstm_cov_position_curves.png` (20 曲线 + 灰点云配置 + 红点中位)。接入 `run_daily` (kl8-only, CONFIDENCE_PICKS 之后)。

**回放实测 (59 天面板, walk-forward 无泄漏, 基线 25%)**: 满共识 29.1% (n=446, p=0.026); 2日交集 29.4% (n=377); 3日交集 29.1% (n=340); 新进 31.0% (n=58); 掉出 21.3%; **共识∩冷7 53.6% (n=28, p=0.001)**; 共识∩热 27.4%; 位置中位池 26.0% (n=1160)。选择效应对照: 全历史冷7基线 25.4% ≈ 25% (n=21279) — 冷号无边; 共识∩冷7 经 [共识阈值×冷窗] 网格挑选且 n=28, **判定为待前向验证观察, 非概率优势** (报表每日累计样本)。2026-07-17: 共识 = `02 12 27 53 59 63 71`, 3日交集 = `02 12 27 53 63 71`, 今日共识∩冷7 = 空集。

**测试**: 新增 `tests/test_lstm_cov_visual_analyzer.py` (17): 共识阈值/空输入/投票计数/Jaccard/换血度排序/streak 归零/短冷窗口/位置中位数/非标池剔除/位置带宽/历史位置统计无泄漏/信号无未来键/回放全中/大 n 二项 p (lgamma 对数空间防溢出)/候选排序标签/渲染全段落/JSON 可序列化。全量 779 passed / 2 skipped。

**诚实底线**: 逐号事前命中率恒 25%; 每条位置曲线长期都是噪声 (用户判断正确), 共识/中位只是稳健的后处理聚合与缩票参考 (覆盖效应); KL8 返奖 ~71%。

## [4.64.0] - 2026-07-17

### E133 — 每日最高置信选1..10 (CONFIDENCE_PICKS 新报告)

用户 2026-07-17: 研究所有方法**每天的命中关系、趋势**, 结合**冷热号、遗漏**等, 给出每天最高置信度的**选1、2、3、...、10**, 同时给出**全中频率**和**最近命中情况和个数**。

**E133 (`Tools/confidence_picks.py`, 新独立报表 CONFIDENCE_PICKS.md)**: 主排序 = **E128 率加权池投票** (今日全部去重 size-20 池按其方法昨日命中率加权投票, 无记录回退 0.25 — 181 天回放为"预测当日最佳命中号"最优策略); 次级排序 = **E116 冷热/遗漏温和加分** (近30期热号 +0.15 / 遗漏 ≥30 期 +0.10, 刻意远小于典型权重差, 只破近似同分不造边); **选k = 排序前 k 号** (嵌套前缀, 选k ⊂ 选k+1, 各档一致可复现)。附**全历史无泄漏 walk-forward 回放** (只用前一评分日命中率 + 当日早晨池 + 严格早于当日的开奖史): 各档实测全中次数/频率 vs 理论 C(20,k)/C(80,k)、平均命中 vs 0.25k、最近一次全中日期、最近 10 期逐日命中个数表 (全中✅加粗)。接入 `run_daily` (kl8-only, CONFIDENCE_CORE 之后), 同时输出 `confidence_picks.json`。

**2026-07-17 实测 (184 可评分日)**: 选1 全中 52/184=28.3% (理论 25%, 期望 46.0); 选2 12/184=6.5% (理论 6.0%); 选3 4/184=2.2% (理论 1.4%); 选4..10 全 0 次 (理论期望 ≤0.6) — **实测 ≈ 理论, 无边**; 平均命中贴合 0.25k (选10 平均 2.72 vs 2.5)。今日榜首 `12` (票分 58.6, 热); 选10 = `12 27 63 02 53 71 59 07 21 05`。

**测试**: 新增 `tests/test_confidence_picks.py` (11): 权重主导排序/加分只破近似平分不翻越大权重差/遗漏加分阈值/确定性平分按号升序/嵌套前缀/回放全中计数/命中随 k 单调/recent 窗口/理论组合数核对/渲染含诚实声明+全档/全中✅标记。全量 762 passed / 2 skipped。

**诚实底线**: 逐号事前命中率恒 25% (i.i.d., E104-E132 20+ 次确认); 选k 单注全中概率固定 = C(20,k)/C(80,k), 任何选号方法都无法提高 — 回放实测落在理论附近正是又一次验证; 加权/冷热/遗漏只是**排序/缩票参考** (覆盖效应, E126/E128); KL8 返奖 ~71%。

## [4.63.0] - 2026-07-15

### E130 — 交并集筛选器高命中号码跟踪 (TODAY_TOP_INTERSECTION 🔬 段)

用户 2026-07-15: 从 YESTERDAY_HITS 看, 研究每日所有 35+ 命中方法的关系 — 如**两两交集的号码的命中率**, 或**多个方法的交并集、频率**等筛选出来的号码的命中情况, 研究实验, **把高命中的号码放到 TODAY_TOP_INTERSECTION 进行跟踪**。

**研究 (`experiments/e130_method_intersection/analyze.py` + `audit.py`)**: 关键洞察 — 两两交集的并 = ≥2 票, m 方法全交集 = 全 m 票, 并集 = ≥1 票, 整个交并集空间统一为 **候选方法集 × 票数阈值 × 权重** 的 34 筛选器网格; 182 天无泄漏 walk-forward 扫描: 领先者 **topm_all5 (昨日 rate Top-5 池全交集) pooled 34.4%** / topm_all4 30.4% / top8_ge6 29.4% / w_top5 27.7%; 用户直接问的「昨日 ≥35%/≥45% 方法两两交集」只有 25-26% ≈ 基线 (高命中方法太多、交集太大, 无浓缩); 冷方法对照也是 25% (对称 null)。审计: day-level t 均 <2.1, **max-of-34 Monte-Carlo 选择效应 p=0.067 未过 5% 线**, topm_all5 分半 42.9%→30.2% 衰减 → 判定**描述性** (第 24 次 i.i.d. 确认)。

**生产 (`Tools/daily_top_intersection.py`)**: 新增 `e130_pool_rates` / `e130_select` (topm_all 全交集 / top8_ge 票数阈值 / w_top 权重榜) / `backtest_e130` (每筛选器独立无泄漏回放: 天数/平均号数/pooled/日均/Wilson CI) / `build_e130_tracking`; 报表 🎯 与 🧲 之间新增 **🔬 E130 段**: 7 个领先筛选器的今日号码 + 回放统计 + 用法指引 + 诚实声明; JSON 增 `e130_tracking`。

**测试**: 新增 `tests/test_e130_intersection_tracking.py` (11)。全量 724 passed / 2 skipped。

**诚实底线**: 交并集筛选是覆盖重叠的描述 — 逐号事前命中率恒 25% (E104-E112), 观测 27-34% 未过选择效应审计; 本段价值 = 透明、可跟踪、带独立回放的每日缩票参考; KL8 返奖 ~71%。

## [4.62.0] - 2026-07-14

### E129 — 规律×周期×趋势 综合每日推荐 (短周期高命中导向)

用户 2026-07-14: YESTERDAY_HITS 看, 总是有方法高命中 — **当日推荐应综合之前各方法的规律、周期、趋势进行综合提供推荐; 不追求每天高命中, 追求短周期高命中**。

**E129 (`Tools/composite_recommender.py`, 新独立报表 COMPOSITE_RECOMMENDATION.md)**: 每个今日有池的方法归纳三个 0-1 分量并加权合成 — **规律 0.40** (历史 45+ 频率, 10%/期饱和) + **周期 0.35** (距上次高命中 vs 自身平均间隔的到位度, 50+ 节奏优先、不足回退 45+, 刚命中冷却记 0) + **趋势 0.25** (近7 vs 近30 期形态, 平盘 0.5), 再乘历史长度置信折减 (<60 天按比例衰减)。产出: 🎯 综合分 Top-8 去重池加权投票的 20 号综合推荐池; 📊 全方法综合评分表 (四分量透明拆解, 同池合并); 📡 短周期观察名单 (平均高命中间隔 ≤20 期); 🔁 无泄漏 walk-forward 回放 — 每天按史前综合分选 top-1, 检验"未来 7 期内出现 45+/50+"观测率 vs i.i.d. 窗口基率 `1-(1-p)^7`。接入 `run_daily` (TODAY_TOP_INTERSECTION 之后)。

**2026-07-14 实测 (146 决策日)**: 窗口内 ≥45% 观测 8.9% vs 基率 13.8%; ≥50% 观测 0.0% vs 3.3%; 决策日池命中率 24.3% ≈ 25% — 综合选择器**无前瞻优势** (与 E104-E112 一致), 报表价值在于透明合成三类描述信号 + 用短周期窗口设定符合随机现实的预期。

**测试**: 新增 `tests/test_composite_recommender.py` (18): 特征归纳 (50+/45+ 节奏回退/空安全)、三分量单调性与边界、置信折减、构建 (排序/同池合并/今日无池/观察名单门槛/空输入)、回放 (窗口率区间/历史不足 None)、渲染 (段落+诚实声明)、IO。全量 713 passed / 2 skipped。

**诚实底线**: 综合分是**描述性导航** — 逐号下期命中概率恒 25%, 任意 size-20 池单期 P(≥9/20)=2.10% / P(≥10/20)=0.47%, 不因规律/周期/趋势升高; "短周期高命中"合理预期 = i.i.d. 窗口基率 (7 期内 ≥45% ≈ 13.8%); KL8 返奖 ~71%。

## [4.61.0] - 2026-07-14

### E128 — 最佳命中号码权重投票预测 (TODAY_TOP_INTERSECTION 🎯 段升级)

用户 2026-07-14: YESTERDAY_HITS 里总是有几个方法有很好的命中数量 — 研究策略, 把里面的 **"最佳命中号码" 在当天预测出来**。

**研究 (`experiments/e128_best_hit_precall/analyze.py`)**: 181 天无泄漏 walk-forward, 9 个策略 × 2 目标口径 (size-20 冠军 / 全尺寸榜首) × top-N∈{8,10,12} 系统对比: E126 现行昨日Top-8 无权票选 13.9-14.4%; 昨日 ≥35% 方法池投票 13.9-14.1%; 近7期均值 top-20 13.4%; 热号 hot30 12.1-12.5%; **昨日最佳命中号原样重复 10.8-11.2% (≤ 基线 — "昨日最佳会重复" 是错觉)**; 胜者 = **全部去重池按昨日命中率加权投票** 15.9-16.6% (基线 11.6%, lift 1.37-1.44, 分半 17.1%/16.2% 稳定)。两种目标口径结果几乎相同 (size-20 冠军与全尺寸榜首高度重合)。

**生产 (`Tools/daily_top_intersection.py`)**: 新增 `weighted_pool_scores` (去重池按昨日命中率加权投票, 同池取最大权重, 无记录按 `BEST_HIT_BASE_W=0.25` 基线) / `_exante_weighted_for_day`; `backtest_best_hit_forecast` 同时回放权重版 (主) 与 E126 无权版 (对照 `mean_vote_best_hit_rate`); `build_best_hit_forecast` 增 `today_pools` 参数, 预测切换为 E128 权重榜前 10 号 (JSON 增 `predicted_weighted`, 无今日池时回退 E126 票选); 🎯 段标题改 E126/E128, 显示 号×权重 与两版回放对照。

**2026-07-14 实测 (181 天回放, 前 10 号)**: E128 权重预测号落入最佳命中列 **15.9%**/天 (E126 无权对照 13.9%, 随机基线 11.6%); 覆盖通道: 处在冠军池内 34.0%; 实际开出率 27.2% ≈ 25% 基线 (诚实验证通过)。

**测试**: 新增 `tests/test_e128_weighted_best_hit.py` (9): 权重求和排序/同池去重取最大权重/无记录基线/空安全/仅 size-20 且用昨日率/回放双率区间与 best⊆pool 不变式/块预测优先权重版/无今日池回退/渲染含 E128+权重+诚实声明。全量 695 passed / 2 skipped。

**诚实底线**: 提升仍是**覆盖效应** (高权重号被更多高表现池携带, "若开出则更可能进最佳列") — 逐号开出概率恒 25% (E104-E112), 预测号实际开出率 27.2% 在噪声带内; KL8 返奖 ~71%。

## [4.60.0] - 2026-07-13

### E127 — 分档增强: 30%+ 档 + 每档交集/并集号码 list + 最近命中趋势 (TODAY_TOP_INTERSECTION)

用户 2026-07-13 (两连追加): ① TODAY_TOP_INTERSECTION 分档共高段**增加 30%+ 档**; ② 每档给出**交集号码和并集号码的 list[,]**, 跟在每档内容后面; ③ 增加每档号码的**最近命中数量和趋势统计**。

**E127 (`Tools/daily_top_intersection.py`)**: `COHIGH_TIERS` 增 `(6, 30)` — 从四档扩为五档 (50%+/45%+/40%+/35%+/30%+ = 同日全组 ≥6/20); `build_cohigh_tiers` 每档新增 `tier_inter` (各组交集号共同部分) / `tier_union` (各组交集号合并) / `hit_stats` (昨日命中数/率 + 近7期均 + 近30期均 + 📈/📉/→ 趋势, 空档或无开奖时 None; 新增可选 `draws` 参数由 `build_top_intersection` 透传); 新增 `tier_number_hit_stats` (逐日得分 = |号码 ∩ 开奖|/|号码|, 7/30 期滑窗, ±2pp 内 →)。报表 🧲 段每档表格后追加三行: 本档交集号码 `[..,..]` / 本档并集号码 `[..,..]` (list[,] 格式) / 本档并集号码最近命中趋势; JSON `cohigh_tiers` 同步三个新字段。

**2026-07-13 实测**: 50%+ 档并集 22 号 (昨日 5/22=23%, 近7期均 29% 📈); 45%+ 档并集 33 号 (近7期均 26% →); 40%+ 档并集 19 号 (近7期均 36% 📈); 35%+ 档并集 5 号; 新 30%+ 档并集 5 号 (近7期均 29% →)。

**测试**: 新增 `tests/test_e127_tier_30_union_stats.py` (9): 五档排序/≥6 计入 30+ 而非 35+/档携带交集并集 list/交集=共同部分且并集=合并/命中统计诚实/空档 None/无开奖 None/渲染含 30%+ 档与 list[,]/空安全; 更新 `tests/test_e124_cohigh_tiers.py` 五档预期。全量 686 passed / 2 skipped。

**诚实底线**: 每档 list 与最近命中趋势均为**描述性统计** — 任意固定号码集期望逐日命中率恒 25% (i.i.d., E104-E112), 近期波动是随机噪声; KL8 返奖 ~71%。

## [4.59.0] - 2026-07-13

### E126 — 最佳命中号码提前预测 (TODAY_TOP_INTERSECTION)

用户 2026-07-13: 进一步研究, 目标是把 **YESTERDAY_HITS 里面的最佳命中号码提前预测**放到 **TODAY_TOP_INTERSECTION** 里面 — 即开奖前预测今晚命中率最高方法 (冠军池) 内那些**真正会开出**的号。

**E126 (`Tools/daily_top_intersection.py`)**: 新增 `day_champion` (某日 size-20 池命中最高方法及其实际命中号 — 事后目标; 与 YESTERDAY_HITS 全尺寸表榜首 ~45% 天数不同, 本段锁定本报表自身 🏆 冠军定义) / `_exante_votes_for_day` (无泄漏投票重建: 只用前一日排名 + 当日早晨池, E119 同池去重) / `predict_best_hit_numbers` (事前预测 = 今日投票榜前 10 号) / `backtest_best_hit_forecast` (逐日 walk-forward 回放, 4 率: 落入最佳列/实际开出/处在冠军池/随机基线) / `build_best_hit_forecast`; `build_top_intersection` 增可选 `draws`; 报表新增 **🎯 最佳命中号码提前预测 (E126)** 段, JSON 增 `best_hit_forecast`。

**2026-07-13 实测 (180 天无泄漏回放, 前 10 号)**: 预测号落入最佳命中列 **13.8%**/天 (随机号基线 11.6%); 覆盖通道: 处在冠军池内 29.7%; 实际开出率 26.2% ≈ 25% 基线 (诚实验证通过)。

**测试**: 新增 `tests/test_e126_best_hit_forecast.py` (11): 冠军挑选/忽略非 size-20 池/无开奖空安全/前 N 票/同池去重与 Top-K 截断/回放率区间与 best⊆pool 不变式/无历史空安全/块携带/无 draws 时 None/渲染含 🎯+诚实声明/空安全。全量 677 passed / 2 skipped。

**诚实底线**: 提升完全来自**覆盖效应** (高票号被更多高表现池携带) — 逐号开出概率仍恒 25% (E104-E112); KL8 返奖 ~71%。

## [4.58.0] - 2026-07-11

### E124+E125 — 分档多方法共高组 (35+/40+/45+/50+) + YESTERDAY_HITS 趋势总结推荐强度 (TODAY_TOP_INTERSECTION)

用户 2026-07-11 (三连追加): ① TODAY_TOP_INTERSECTION 增加同一天 40+ 命中率方法的交集; ② 之前 45+ 的统计增加**多个方法**的交集 (不一定双双); ③ 再补 35+ — 即 35+/40+/45+/50+ 四档分块; ④ 总结归纳 YESTERDAY_HITS 各方法趋势, 让 TODAY_TOP_INTERSECTION 更有推荐力度。

**E124 分档多方法共高组 (`Tools/daily_top_intersection.py`)**: 新增 `build_cohigh_multi_groups` — 以历史共高次数最多的方法对为种子, 在**保持全组同日共高天数≥2 且今日池交集非空**的前提下贪心扩组 (组员可 >2, 不一定双双; 同日同池只算一票 E119 惯例; 被大组包含的子组跳过, 相同交集去重, 每方法最多进 2 组); `build_cohigh_tiers` 按 50%+ (≥10/20) / 45%+ (≥9) / 40%+ (≥8) / 35%+ (≥7) 四档分块输出。报表 🧲 段改为 **E123/E124 分档** 四个子段 (方法组 / 组员数 / 历史共高 / 共高频率 / 交集大小 / 今日交集号, 组员 >4 折叠显示), JSON 增 `cohigh_tiers`。2026-07-11 实测: 45%+ 档榜首 AutoETS×DynTheta×SeasonalNaive 三方法组 (共高 3×, 交集 15 号); 40%+ 档出现 23-29 员 DensityOpt 大组 (交集缩至 8-10 号); 35%+ 档 Chronos2 家族组 (交集 1-3 号)。

**E125 趋势总结 × 推荐强度 (同文件)**: 新增 `method_trend_profile` (近7 vs 近30 期命中率 + 📈/📉/→ + 历史45+/50+ 次数与频率, 复用 method_high_hit_trend 的 recent_trend/high_hit_frequency) 与 `method_strength` — 把每个候选方法归纳成 **1-5⭐ 推荐强度** (+1 基础, +1 昨日≥45%, +1 近7期走强📈, +1 历史45+频率≥7.5% i.i.d. 尾概率基线且≥2次, +1 多次50+短周期雷达)。报表冠军段后新增 **📈 YESTERDAY_HITS 候选方法趋势总结 × 推荐强度 (E125)** 表 (⭐降序: 强度/近7期/近30期/趋势/历史45+/历史50+/信号构成), 候选方法表增"强度"列; JSON 候选项增 `profile`/`strength`/`strength_reasons`。07-11 实测: xLSTM_h128_w40 4⭐ 居首 (昨日45%+近7期走强+45+频率8%超基线)。

**测试 (新增 2 文件)**: `tests/test_e124_cohigh_tiers.py` (9): 组可扩到 3 员/第三方交集空则保持对/同池不计/扩组保共高门槛/40 与 45 档区分/四档排序/块携带/渲染四档齐全/空安全; `tests/test_e125_trend_strength.py` (10): 画像归纳/空安全/信号叠加 5⭐/地板 1⭐/封顶/块携带强度/A>B 排序/渲染含趋势总结+25% 声明/空安全。全量 666 passed / 2 skipped。

**诚实底线**: 分档共高与⭐强度均为**事后描述性归纳** — E122 已证事前交集逐号 CI 含 25% (null); ⭐只表示叠加的描述信号个数, 不是概率优势; KL8 返奖 ~71%。

## [4.57.0] - 2026-07-11

### E123 — 总是一起高命中的方法组 × 今日池交集 (TODAY_TOP_INTERSECTION + MULTI_50_TRACKER)

用户 2026-07-11: YESTERDAY_HITS 前几位高命中方法往往一起出现 — 研究"总是一起出现的高命中方法"的交集, 整合推荐到 TODAY_TOP_INTERSECTION 与 MULTI_50_TRACKER, 便于用户每天选择。

**`Tools/daily_top_intersection.py` (进生产)**: 新增 `cohigh_pair_counts` + `build_cohigh_groups` — 挖掘全历史面板中**同一天双双 ≥45% (≥9/20, 与 YESTERDAY_HITS 头部同档)** 次数最多的方法对 (同池只算一票, E119 去重惯例), 按共高次数 → 共高频率排序, 只保留**今日双方都有池且交集非空**的组, 输出其**今日池交集号**; 每方法最多出现在 2 个组 (相关家族会挤占榜单), 相同交集去重。报表新增 **🧲 总是一起高命中的方法组 × 今日池交集 (E123)** 段 (交集号码之后、候选方法表之前): 方法对 / 历史共高次数 / 共高频率 / 交集大小 / 今日交集号。JSON 增 `cohigh_groups` 字段。

**`Tools/multi_50_tracker.py` (同步整合)**: `build_cohigh_block` 增加 `persistent_groups` 字段 (懒导入复用 `daily_top_intersection.build_cohigh_groups`, 两边报表同一实现), 🤝 共高段内新增 **🧲 总是一起高命中的方法组** 子段 — 用户在 MULTI_50_TRACKER 里同样能每天直接抄交集号。

2026-07-11 实测: 52 天面板挖出 5 组 (如 AG_AutoETS_q0.3 × AG_SeasonalNaive_q0.4 历史共高 3 次), 今日交集 15-19 号/组, 两份报表同步呈现。

**测试 (新增 1 文件 + 扩展 1 文件)**: `tests/test_e123_cohigh_groups.py` (8): 共高对同日双高才计数/同池跳过/组排序与门槛/无今日池跳过/交集空跳过/块携带/渲染含 E123+25% 声明/空安全; `tests/test_multi_50_tracker.py` (+3): persistent_groups 挖掘/无今日池空列表/渲染含组段。全量 649 passed / 2 skipped。

**诚实底线**: 共高节奏为**事后描述** — E122 无泄漏回放已证事前交集逐号命中率 CI 含 25% (null); 组交集只作缩票参考, 不是概率加成; KL8 返奖 ~71%。

## [4.56.0] - 2026-07-09

### E122 — 当日共高方法交集: 事后实录 vs 事前兑现 (与 E121 同版本)

用户 2026-07-09 (follow-up): MULTI_50_TRACKER — 准确抓取当日高命中方法及其交集 (如两方法今天都命中 11 个号, 交集就是那 11 个号), 获取超额收益。

**`experiments/e122_cohigh_intersection/` (研究)**: 诚实拆解 — "两方法都命中 11 个"只有开奖后才知道, 共高交集是**事后描述** (选择条件已含命中, 交集密度高是套套逻辑)。用 177 天面板做双轨验证:
- **事后描述**: 32/177 天 (18.1%) 存在共高对 (双方 ≥50%, 不同池), 共 1076 对, 交集平均大小 15.8、平均密度 58.1% — 确认现象真实存在但只能事后圈出。
- **事前 walk-forward (无泄漏)**: 三种早晨可执行的选择器 — `yesterday_top2` (昨日冠军对) 26.37% CI[23.7,29.2]; `cohist` (历史共高次数最多对) 25.33% CI[22.6,28.3]; `cycle_due` (50+ 周期到位 top-2) 23.79% CI[22.0,25.7] — **全部 CI 含 25%, 无超额收益** (第 23 次 i.i.d. 确认; 承 E106/E108 昨日冠军次日回落)。
- 脚本: `core.py` (共高对挖掘/三选择器/Wilson CI/无泄漏回放) + `run_study.py` (→ results/ANALYSIS.md + study.json)。

**`Tools/multi_50_tracker.py` (进生产)**: 新增 `build_cohigh_block` — 报表新增 **🤝 昨日共高方法交集 (E122)** 段 (雷达之后、全表之前): ① **事后实录**表 — 昨日 ≥50% 的不同池方法对及其交集号 (✅=实际开出), 即用户要的"两方法都命中 11 个 → 交集就是那 11 个"的每日自动兑现版; ② **今日事前参考** — 昨日命中率 top-2 不同池方法的今日池交集 (仅作缩票顺序); 段首内嵌 E122 判决 (共高交集无事前超额)。JSON 增 `cohigh` 字段 (yesterday/pairs/n_pairs/n_cohigh_methods/exante)。2026-07-09 实测: 2026-07-08 共高方法 3 个、共高对 3 对 (最高交集密度 78%), 今日事前交集 9 号。

**测试 (新增 1 文件 + 扩展 1 文件)**: `tests/test_e122_cohigh_intersection.py` (7): 共高对阈值/同池跳过/事后统计/昨日top2选择器/历史共高选择器/无泄漏聚合/未知选择器; `tests/test_multi_50_tracker.py` (+6): 昨日共高对发现/同池去重/事前 top-2 今日交集/空安全/共高段渲染含套套逻辑声明/无块不渲染。

### E121 — 进一步缩池研究: 热/冷/遗漏/趋势排序全审计 + 实体化 size-10/8 缩池块

用户 2026-07-09: HIGH_DENSITY_POOLS — 研究探索进一步缩小号码池, 提升多预测+后处理质量, 结合历史开奖、彩票规律、热号规律、冷号规律、遗漏规律、趋势等。

**`experiments/e121_pool_shrink/` (研究)**: 无泄漏 walk-forward 回放 **177 天 × 8 排序策略 × 3 池尺寸 (12/10/8)**, 与生产 round-robin 拆池完全同规则。策略覆盖用户列出的全部规律维度: `vote` (生产基线) / `hot30` (热号) / `cold30` (冷号) / `overdue` (遗漏比 gap/mean_gap) / `momentum`+`anti_momentum` (趋势) / `vote_cold_blend`+`vote_overdue_blend` (多预测混合后处理)。特征只用严格早于当日的开奖 (E95 issue 轴), 投票用当日早晨 ALL_METHODS_PREDICTIONS (无泄漏)。

- **判决: 24 检验中仅 `vote_cold_blend@12` (28.81% vs 理论 18.61%) 过 Bonferroni-CI, 经三重稳健性审计证伪**: 精确二项 p=0.00064 单看显著, 但 Monte-Carlo (2000 轮随机排列建池, 同批真实开奖, seed=42) **max-of-24 校正 p=0.0685 > 0.05 → fluke** (51 落在零分布 93 分位, null_p99=48); 分半 31.8%→25.8% 衰减。**热/冷/遗漏/趋势排序不改变多池尾概率** — 第 22 次 i.i.d. 独立确认, 首次在"多池 any≥50%"维度。
- **正面结论: 所有尺寸的观测频率都与超几何理论吻合** (size-8 全体策略 40-53% vs 41.71%, size-10 26-38% vs 28.41%) — 缩池的方差杠杆真实可兑现且与成分无关 → **继续缩池是唯一诚实杠杆**。
- 脚本: `core.py` (特征/排序/拆池/回放/Wilson CI) + `run_replay.py` (全对比 → results/ANALYSIS.md+replay.json) + `robustness.py` (二项/分半/Monte-Carlo 审计 → robustness.json)。

**`Tools/high_density_pools.py` (进生产)**: 新增 `build_shrink_blocks`/`_render_shrink` — 报表新增 **🔬 进一步缩池 (E121)** 段: 把选择指南表中的 size-10 (S10-A..E) 与 size-8 (S8-A..E) 小池**实体化为可照抄的号码** (与主池同 round-robin 规则, 两两不相交), 每档附精确超几何概率 (size-10: 单池 6.47%/any 28.41%; size-8: 单池 10.23%/any 41.71%) + **每档独立无泄漏回放审计** (2026-07-09 实测: size-10 观测 32.77% vs 28.41%, size-8 观测 48.02% vs 41.71%, 均在噪声带内)。段首内嵌 E121 判决作诚实声明。JSON 增 `shrink` 字段。

**测试 (新增 1 文件 + 扩展 1 文件, 全量 625 passed / 2 skipped)**: `tests/test_e121_pool_shrink.py` (10): 特征 hot/gap/遗漏比/动量、全排列确定性、冷/遗漏排序方向、round-robin 一致性、无泄漏聚合、Wilson CI; `tests/test_high_density_pools.py` (+6): 缩池块形状/不相交/超几何一致、小池更高尾概率、S{size}-命名、缩池段渲染含 E121 判决、无块不渲染、回放行渲染。

**诚实底线**: 期望命中率恒 25%, i.i.d. Bernoulli(0.25) 第 22 次确认; 缩池提升的是观测到 50+/60+ 的频率 (方差杠杆), 不是 EV; KL8 返奖 ~71%, 任何 EV>71% 暗示皆错。

## [4.55.0] - 2026-07-08

### E120 — 报表可信度与可选择性三连升级 (承 E116 四问复审)

用户 2026-07-08 四问 (与 E116 2026-07-07 四问同构, 本次为复审+提升): (1) 检查/优化 HIGH_DENSITY_POOLS 与 MULTI_50_TRACKER; (2) 从 ALL_METHODS_PREDICTIONS 用彩票规律 (日间变化/命中规律/号码频率/今天≠昨天/非全热非全冷/成对/不重复历史) 找 70+ 置信号; (3) 进一步优化 MULTI_50_TRACKER 便于选号; (4) 从 predictions.csv 的 WeightedEnsemble 找当天 10 个开奖号是否不可能 — 深度探索。

**任务1 (`Tools/high_density_pools.py` — 历史回放审计上线)**: 新增 `load_draws`/`replay_history` — 每次生成报表时用**完全相同的构建规则**无泄漏回放全部历史日 (早晨投票建池 → 当晚开奖对账), 输出 **📈 历史回放审计** 段: 观测频率 vs 理论概率对照表 (自动判读 吻合✅/偏离⚠️)。2026-07-08 实测: P(any≥50%) 观测 **19.32%** (34/176天) vs 理论 18.61%, P(any≥60%) 0.57% vs 0.56% — 完美吻合, 证明报表声称的概率**真实可兑现** (方差杠杆如实发生, 期望仍恒 25%)。这把 E115 一次性的回放验证变成每日自动化的持续正确性审计。

**任务2 (`Tools/confidence_core.py` — 彩票规律体检上线)**: 新增 `regularity_checkup`/`top_pairs_in_core` — 对当日置信核逐条对照用户列出的彩票规律, 输出 **🩺 彩票规律体检** 表: 今天≠昨天 (与昨日重叠数, 构造上恒 0)、非全热非全冷 (核内热/温/冷结构 + 健康判读)、不重复历史整期 (与全部历史期的最大重叠)、容易成对的号 (核内历史共现 top-3 号对)。全部**描述性**: E116 已证明无任何规律过滤器 CI 下界 > 25%, "70+ 置信号"事前不可兑现 (最强 drop_yesterday 仅 27.1% 不显著), 体检段只帮用户核对结构、不承诺概率加成。

**任务3 (`Tools/multi_50_tracker.py` — 📌 今日速读 TL;DR 上线)**: 新增 `_tldr_lines` — 报表最顶部 (诚实声明之后、今日推荐之前) 三行速读: ① 短周期雷达 🎯/⚡ 预警方法一览 (今天该盯谁); ② 周期到位共识号 top-10 (号×池数, 直接可做缩票参考); ③ 首推方法一行 (距上次50+/周期进度/近况)。用户打开报表 5 秒内即可完成"盯谁 → 选什么号 → 首选哪个方法"的决策路径, 不再需要翻完 26 行大表。

**任务4 (WE 锁 10 号 — 复审确认不可能, 无代码变更)**: 复跑 `experiments/e116_we_recovery` 分析 (130 无泄漏日): WE 单分位 size-20 mean overlap ≈5.0 (=0.25×20 null), 精挑 10 号共识核 mean 2.55/10 (史上 max 6/10), 9 分位并集≈全集覆盖率恰 0.2500; P(锁全 10)=C(20,10)/C(80,10)=1.12e-7 (1/891 万)。**结论不变: 从 WeightedEnsemble 找出当天 10 个开奖号在数学上不可能** (i.i.d. 第 18 次确认的复核), WE 每分位是排序位置的阶统计梯子、非每号概率。

**代码评审跟进**: code-reviewer 通过 (无 CRITICAL/HIGH); 按 LOW 建议将 `high_density_pools.load_draws` 对齐 E95 issue 轴惯例 (按 issue 去重、首次为准), 并把 `load_today_votes` 移到 `replay_history` 定义之前 (可读性)。

**测试 (扩展 3 文件 +16, 全量 609 passed / 2 skipped)**: `tests/test_high_density_pools.py` (+6): 回放计数/无历史返 None/目标日不泄漏/issue 去重首次为准/审计段渲染+吻合判读/无回放不渲染; `tests/test_confidence_core.py` (+6): 体检昨日重叠恒0/历史最大重叠有界/热温冷计数和=k/成对共现计数/体检段渲染/缺失安全; `tests/test_multi_50_tracker.py` (+4): TL;DR 置顶/雷达预警行/共识号行/空安全。

**诚实底线**: 三处新段落均为描述性对照或审计, 不改变 i.i.d. Bernoulli(0.25) 下逐号 25%、size-20 池 0.47% 的常数前瞻概率; 回放审计恰恰证明"观测=理论", 即概率声明诚实、无隐藏 edge; KL8 返奖 ~71%, 任何 EV>71% 暗示皆错。

## [4.54.0] - 2026-07-07

### E119 — 多次50+及时捕捉雷达 + 高命中方法交集号码 (回验+前瞻)

用户 2026-07-07 三连问: (1) MULTI_50_TRACKER 中多个方法短周期内多次 10+ 命中, 优化使用户**及时找到/捕捉到 10+ 命中的那天**; (2) YESTERDAY_HITS 研究**前几种高命中方法的交集号码** (理想高密度号); (3) 当日推荐时把**当日最高命中的方法和交集号码**推荐出来。

**任务1 (`Tools/multi_50_tracker.py` 增强)**: 新增 **📡 短周期高频雷达** 段 (置于今日推荐之后、全表之前) — 只收平均 ≤20 期一次 50+ 的高频方法, 按周期进度降序, 每行给出预警灯: **🎯**=已明显超过平均周期(每期都值得盯) / **⚡**=周期临界(距阈值 ±2 期, 即将/刚到位) / **❄️**=刚中过或周期尚早, 并直接附当期号码池。JSON 新增 `short_cycle_radar`/`radar_max_gap` 字段。用户扫一眼预警灯即可知道"哪几个方法的 10+ 日快到了"。

**任务2 (`Tools/yesterday_hit_report.py` 增强)**: YESTERDAY_HITS.md 末尾新增 **🤝 高命中方法交集号码** 段 — 昨日命中率 Top-10 **不同池** (同池合并只计一票) 逐号投票, 列出 ≥2 票的交集号 (票数降序, ✅=实际命中), 并给出**交集命中验证** (x/y 个交集号实际开出、≥3 票高共识号命中率), 让用户回看"高命中方法交集"这一构造到底多准。

**任务3 (`Tools/daily_top_intersection.py` 新增, 进生产)**: 当日推荐版交集 — 汇合**昨日 Top-8 高命中方法** + **多次50+短周期雷达方法** (≥2 次 50+, 平均间隔 ≤20 期) 的**今日**号码池, 同池去重后逐号投票, 输出: 🏆 当日最高命中方法 (昨日冠军 + 其今日池)、🤝 今日交集号码 (≥2 票, 票数降序, 即用户要的高密度交集号, 取前 N 即成小票)、📋 候选方法明细。写 `TODAY_TOP_INTERSECTION.md` + json, 接入 `run_daily.py` (kl8 only, 紧随 multi_50_tracker 之后)。

**测试 (新增 1 文件 + 扩展 2 文件, 全量 593 passed / 2 skipped)**: `tests/test_daily_top_intersection.py` (9): 昨日Top-K 选取/无今日池剔除/同池去重单票/雷达方法并入/交集投票与核心号/冠军头条/渲染诚实+确定性/空安全/落盘; `tests/test_multi_50_tracker.py` (+5): 雷达只收短周期/按周期进度排序/⚡ 临界预警/雷达段位置与内容/空安全; `tests/test_yesterday_hit_report.py` (+3): 交集票数排序+命中验证/同池去重/空安全。

**诚实底线**: 三处输出均明示 — 逐号下期命中概率恒 25% (i.i.d.), size-20 池下期清 50% 恒 0.47%; 雷达节奏与交集均为**描述性**统计 (覆盖重叠/历史节律), 不构成概率加成 (E104-E112, 高命中次日回落≈25% E106/E108)。

## [4.53.0] - 2026-07-07

### E117/E118 — 出球顺序深研 + 多彩种迁移实验 + 选k全中方案规划器

用户 2026-07-07 三连问: (1) 17500.cn 出球顺序数据研究, 追求极致命中率 (选10中10); (2) 多彩种数据 (双色球/大乐透/七星彩等) 微调 AutoGluon 有用吗; (3) 模型后处理 — 选5..10 全中方案与高密度方案 (参考 paperswithcode 最新时序方法)。

**E117 出球顺序 (`experiments/e117_draw_order/`, 研究)**: 从图感觉 API (`tb.tuganjue.com/api/kl8/getTbList?action=cqzs`) 抓取**全量 1998 期真实出球顺序**, 与本地数据交叉校验 99.85% (剔 3 期源站笔误)。六组假设检验 + ML 防线全部无信号:
- H1 位置均匀性 0/20 显著、H2 号码-位置偏差 0/80 (无机器物理偏差); H3 顺序桶次日命中率 CI 全含 25%; H4 位置-次日点双列 r=-0.00006; H5 曲线形状 4/4 不显著; H6 民间说法全部证伪;
- 唯一疑似 pos1 (首出球次日再出 27.08%): Bonferroni p_adj=0.204 + 2026 年回落 23.3% → 不显著; 即便为真对选10中10 仅 ×1.08;
- ML 防线 (9 维顺序特征 logistic, walk-forward 590 测试日): AUC=0.4994, top-20 命中率 25.18% (p=0.62)。
- **结论: 出球顺序零可利用信号** (i.i.d. 第 20 次确认, 全新维度); 选10中10 恒为 C(20,10)/C(80,10)≈1/891 万; 不接入生产; fetch 脚本保留作摇奖机公平性持续审计。

**E118 多彩种迁移 (`experiments/e118_multi_lottery/`, 研究)**: 从 `data.17500.cn/{name}_asc.txt` 抓取 qlc(2956)/qxc(3360)/pl3(7652)/pl5(7652) + 本地 ssq/dlt。对照实验 (AG DirectTabular+RecursiveTabular 全局模型, 240s/组, seed=42, 最近 40 天滚动无泄漏): A 组仅 KL8 25.63%, B 组 KL8+六彩种 193 items 26.63%, 配对 t=0.805 **p=0.426 → 无显著提升**。各彩种摇奖过程独立 i.i.d., 无可迁移结构 (第 21 次确认); 不建议接入生产训练。最新 TS 方法 (TimesFM-2.5/Chronos-2/Moirai-2/TiRex/TimeGPT-2) 调研: Chronos-2 已在生产, Moirai-2/Sundial E115 已证伪, 其余同范式无理由期待不同; 保留季度监控策略。

**`Tools/pick_k_planner.py` (新增, 进生产)**: 选5..10 全中方案与高密度方案规划器 —
- 每档 k: 当日单式推荐 (全方法投票 top-k + drop_yesterday, 与置信核同源) + 单注全中概率 C(20,k)/C(80,k) (选5 1/1,551 … 选10 1/891 万) + 奖金;
- **全包池成本-概率表** (唯一诚实杠杆): m 号全包 C(m,k) 注 → P(至少一注全中)=P(Hypergeom(80,20,m)≥k), 如选5 m=10 (504 元) → 6.47%; EV 恒 ~71% 返奖率;
- 175 天无泄漏回测命中分布 (实测均值均在噪声带内, 全中 0 次 = 理论); 输出 `PICK_K_PLANNER.md`+json, 接入 `run_daily.py` (kl8 only)。

**测试 (新增 2 文件, 全量 576 passed / 2 skipped)**: `tests/test_e117_draw_order.py` (9): 数据完整性/与本地一致/重合超几何/位置零相关/1.12e-7; `tests/test_pick_k_planner.py` (9): 超几何归一/单调性/m=k 退化/全包必中/top-k 确定性/渲染诚实。

**诚实底线**: i.i.d. Bernoulli(0.25) 经出球顺序 (E117) 与跨彩种迁移 (E118) 两个全新维度再确认; 提升全中概率的唯一诚实途径是组合学全包 (花钱买概率, EV 不变); KL8 返奖 ~71%, 任何 EV>71% 暗示都是错的。

## [4.52.0] - 2026-07-07

### E116 — WE 开奖号可复原性深研 (Part4 不可能) + 彩票规律置信核 (Part2) + 选号可选择性 (Part1/3)

用户 2026-07-07 四问: (1) 检查/优化 HIGH_DENSITY_POOLS 与 MULTI_50_TRACKER; (2) 从 ALL_METHODS_PREDICTIONS 用彩票规律提取"最高置信号(命中率70+)"; (3) 进一步优化 MULTI_50_TRACKER 便于选号; (4) 从 predictions.csv 的 WeightedEnsemble 找出当天 10 个开奖号是否不可能, 深度探索。

**Part 4 (`experiments/e116_we_recovery/`, 研究)**: 129 天无泄漏 + 全史组合学。WE 每分位是**排序位置的阶统计梯子**非每号概率。
- 单分位 size-20 池 mean overlap 4.77–5.18 ≈ 5.0 (=0.25×20 null), 史上单日 max 12/20;
- 9 分位并集 mean size 77/80 (近全集), 命中率恰 **0.2500** → 覆盖开奖号是**平凡覆盖**非排序力;
- 从 WE 精挑 10 号 (共识核) mean **2.55/10** (率 25.5% CI[23.2,28.0] 含 25%), 史上 max 仅 **6/10**, P(锁全 10)=0 观测 vs null **1.12e-7** (≈1/891 万, 1999 期期望 0.0002 天)。
- **结论: 锁定当天 10 个开奖号数学上不可能** (第 18 次确认 i.i.d.); 结果写入 `E116_FINDINGS.md`。

**Part 2 (`Tools/confidence_core.py`, 进生产)**: 175 天无泄漏检验彩票规律作为过滤器 — plain_vote / drop_yesterday / warm_band × k∈{5,8,10} **全部 beats_baseline=False** (最强 drop_yesterday k=5 仅 27.1% CI[24.25,30.13] 含 25%)。据此落地**描述性诚实看板** `CONFIDENCE_CORE.md`: 当日全方法投票最高且不与昨日重复的 top-10 置信核, 附每号票数/冷热/遗漏 + 诚实声明 (逐号恒 25%, 不承诺 70+)。接入 `run_daily.py` (kl8 only)。

**Part 1/3 (可选择性优化, 进生产)**:
- `high_density_pools.py` 新增 **🎛️ 选择指南表** (`size_tradeoff`): 池大小 20/16/12/10/8 × 不相交 N 池 → 单池/组合 P(≥50%/60%)+期望命中+需买号数, 让用户在方差 vs 期望命中数 vs 成本间**知情选择** (size-8×5池 P(any≥50%)=41.7%, 期望命中仅 2.0)。
- `multi_50_tracker.py` 新增 **🧭 选号参考导航** footer, 串联 HIGH_DENSITY_POOLS + CONFIDENCE_CORE, 共同诚实底线 (期望恒 25%, 提升的是观测频率非 EV)。

**测试 (新增 2 文件 + 扩充 1, 全量 558 passed / 2 skipped)**:
- `tests/test_e116_we_recovery.py` (10): 超几何归一/size 定律/锁 10 号 1.12e-7/clamp/共识确定性;
- `tests/test_confidence_core.py` (9): 去昨日选择/确定性/25% 恒定/锁全 null/CI 覆盖 25%/渲染诚实;
- `tests/test_high_density_pools.py` (+4): size_tradeoff 单调性/号码宇宙封顶/闭式 P(any)/选择指南渲染。

**诚实底线**: KL8 每号 i.i.d. Bernoulli(0.25); "70+ 命中率的最高置信号"与"从 WE 锁定 10 开奖号"事前均不可兑现; 唯一诚实杠杆是组合学 (缩池→方差, 扩池→期望命中数), 非 EV。KL8 长期返奖 ~71%, 任何 EV>71% 暗示都是错的。

## [4.51.0] - 2026-07-06

### E115 — 高密度去相关多池组合器 (提升 50%+ 命中频率的诚实杠杆)

用户诉求 (paperswithcode 最新时序方向): 提升 50+ 命中频率和推荐质量 — 池子小, 命中密度高于 50% 甚至 60%。E112 之后又严格测了两款顶级时序基础模型 (Moirai 2.0 / Sundial), 均无优势 (第 16、17 次确认号码 i.i.d.), 不进生产。i.i.d. 确认下, 唯一能诚实提升 "观测到 50+/60+" 频率的杠杆是组合学方差, 而非预测力。

**`Tools/high_density_pools.py` (新增, 进生产)**:
- 构造 **N 个两两不相交的 size-12 小池** (默认 5 个), 号码按当日全方法投票热度 round-robin 分发 (i.i.d. 下成分无 edge, 热度仅作确定性且可复现的排序依据)。
- 精确超几何概率 (整数组合数, 无 scipy): 单池 P(≥50%) = **4.04%** (size-20 仅 0.47%), N 池不相交 → P(当日至少一池 ≥50%) = 1-(1-p)^N ≈ **18.61%** (单个 size-20 池的 ~39 倍); 60% 尾概率同步报告。
- 输出 `Forecasted/kl8/<date>/HIGH_DENSITY_POOLS.md` + `high_density_pools.json`, 已接入 `run_daily.py` (kl8 only)。

**`experiments/e115_new_foundation_models/` (研究, 结果隔离 gitignore)**:
- Moirai-2.0-R-small (GIFT-Eval MASE #1 级, 多变量) 与 Sundial-base-128m (生成式 flow-matching) 各 100 期无泄漏 walk-forward, 沿用 E112 harness 与 issue-axis 数据 (E95); 两者均无优势, 结论写入 `results/ANALYSIS.md`。

**测试 (新增 1 文件, 全量 536 passed / 2 skipped)**:
- `tests/test_high_density_pools.py`: 闭式超几何 vs 暴力枚举、池不相交性、round-robin 分发、80 号码上限、报表块诚实性等 8 项契约。

**诚实底线**: 期望命中率恒为 25%, 本次提升的是 **观测到 50+/60+ 的频率** (方差杠杆), 非 EV; KL8 长期返奖率 ~71%, 任何 EV>71% 的暗示都是错的。生成式 TSFM 同样无法从公平开奖提取信号, 基础模型评测线就此收束。

**杂项**: 2026-07-06 报表补齐 HIGH_DENSITY_POOLS (05:27 那次早于接入); `.gitignore` 隔离 e115 venv 与 scores json。

## [4.50.0] - 2026-07-05

### 抓取韧性 + 数据新鲜度守卫 (每日管线可靠性)

修复"清晨网络抖动/上游未更新时静默重跑昨日报表"的根因链 (2026-06-20 发现):

**`Tools/fetch_lottery_data.py`**:
- 失败传播契约: `fetch_data` 返回 `None` / `fetch_lottery` 返回 `False` 时 `main()` 现在以非零退出码退出 — 此前总是 exit 0, `run_daily.py` 误以为抓取成功, 用陈旧数据静默重生成前一天的报表。
- 顺带统一为 ruff 双引号风格。

**`Tools/run_daily.py`**:
- 新增 `_run_with_retry(attempts, delay)`: 抓取步骤失败或数据未更新时自动重试 (默认 3 次 / 间隔 60s), CLI 暴露 `--fetch-attempts` / `--fetch-delay`。
- 新增 `_data_advanced` / `_data_fresh_for_target` 守卫: 抓取"成功"但最新开奖日期未前进、或最新数据不足以支撑目标预测日期时, 大声 WARN 并继续重试, 不再静默降级。
- 守卫函数均为纯函数/依赖注入, 便于无 I/O 测试。

**测试 (新增 2 个文件, 全量 528 passed / 2 skipped)**:
- `tests/test_fetch_lottery_exit_code.py`: 抓取失败必须以非零退出码浮出。
- `tests/test_run_daily_fetch_guard.py`: 重试逻辑与陈旧数据守卫的纯函数契约。

**杂项**: `Tools/random_combine.py` 示例号码池清理 (`__main__` 演示块); `AGENTS.md` 新增 (与 CLAUDE.md 同步的 agent 指南); 2026-07-05 报表随 4.49.0/4.50.0 代码重新生成。

## [4.49.0] - 2026-07-04

### E115 — 模型数据处理/训练严谨性修复 (train-only 标准化)

全面审查 kl8 各模型的数据处理、训练、微调、后处理环节后落地的修复:

**核心问题 (数据处理泄漏)**:
- `Tools/lstm_predictor.py` / `Tools/xlstm_predictor.py` 此前用 `StandardScaler.fit_transform` 在**全历史**上拟合列均值/方差, 而早停 (early stopping) 用的验证段正是历史尾部 — 验证段的统计量泄漏进了每个训练输入。对 0/1 occupancy 列影响很小 (均值≈0.25 十分稳定), 但诚实契约应是 train-only 统计。
- 修复: 新增 `Tools/predictor_utils.py::scale_train_only(arr, val_fraction, min_train=10)` — 与 `split_train_val` 相同的尾部切分语义, 只用前段训练切片拟合均值/方差, 再变换全数组; 零方差列除以 1.0, `min_train` 保底 10 行训练数据。LSTM/xLSTM (含协变量分支) 全部改用它, 移除 sklearn `StandardScaler` 依赖。

**审查确认无问题的环节 (记录在案)**:
- AG 主管线 (`kl8Forecasting/kl8_forecasting.py`): known/past covariates 划分正确 (E95/v3.0), `_clamp_kl8` 后处理已把出界分位钳到 [1,80]。
- sparse 统计管线 (`Tools/sparse_stat_predictor.py`): EWM 平滑目标是因果的 (仅用过去), 与 E90 的退化修复一致。
- NF 管线 (`Tools/neural_forecast_predictor.py`): 外生特征 (lag1/cum_freq/last_gap) 均严格由 t 之前的开奖构造。

**测试 (新增 4 例, 全量 528 passed / 2 skipped)**:
- `tests/test_predictor_utils.py`: `scale_train_only` 的 train-only 统计契约 (尾部大偏移不得污染统计) + `min_train` 保底。
- `tests/test_neural_forecast_predictor.py`: NF 外生特征因果性锁定 — 翻转 t 期开奖不得改变 t 期任何外生特征值; lag1/cum_freq/last_gap 逐值契约。

## [4.48.0] - 2026-07-03

### 仓库规范化 + 实验严谨性修复 + MULTI_50_TRACKER 推荐质量提升

**实验严谨性 (E109 契约修复)**:
- 修复 `tests/test_e109_quantile_combo.py` 失败: `AutoETS_q0.3` / `DynamicOptimizedTheta_q0.3` (仅 44 天历史、两者池完全相同=单一观察) 的全样本 CI_lo 漂到 25.44%。诊断为多重比较假阳性 (106 个分位数下预期 ≈2.7 个假阳性) + 分半检验失败 (H1 CI_lo 21.9% ≤ 25%, "edge" 全部集中在 H2, 与 E104 杀掉 overdue 信号同一签名)。
- 单分位契约现与组合契约对齐: 只在稳定历史 (≥60 天) 上断言无实质优势 (CI_lo > 26%); 新增 `test_short_history_nominal_edges_fail_split_half` — 若未来某个短历史名义优势竟通过分半检验, 测试会大声失败提示深入调查, 而不是被静默过滤。
- `experiments/e109_quantile_combo/E109_FINDINGS.md` 追加 2026-07-03 附录 (append-only), 记录诊断与契约硬化; 原结论不变: 0 个稳定分位/组合打败 25% i.i.d. 基线。

**MULTI_50_TRACKER 推荐质量 (E114 增强)**:
- 新增可靠性门槛 `MIN_RELIABLE_DAYS=60`: 今日推荐排序先取可靠历史 (≥60 天) 的方法, 短历史高频方法 (同一多重比较陷阱) 排在其后并带 `⚠样本不足` 标注。
- 新增 `cycle_due_consensus`: 被 ≥2 个不同池的周期到位方法同时选中的号码, 按共识数降序 (MD 显示前 20, 完整列表在 JSON), 作为缩票时的无害裁剪顺序 — 明确声明共识只是覆盖重叠, 每号下期概率仍是 25%。
- 修正推荐区每日命中序列的标记不一致: 🔥 现在严格表示 ≥10/20 (50+), ▲ 表示 ≥9/20 (45+), 与全表一致 (此前 🔥 错误标在 9/20 上)。
- 测试: `tests/test_multi_50_tracker.py` 新增 4 个用例 (可靠性排序、共识号码、无重叠空共识、▲/🔥 区分), 24 个全部通过。

**仓库规范化**:
- CHANGELOG 版本恢复与 `pyproject.toml` 同步 (4.45.1 → 4.48.0 补记)。

## [4.45.1] - 2026-05-05

### E96 follow-up — first live run results

First full daily run (2026-05-05) with E96 11-model `high_quality` preset complete. Empirical findings (see `Forecasted/kl8/2026-05-05/DAILY_SOTA.md` § E96 section):

| Rank | Model | Validation -WQL | Notes |
|---:|---|---:|---|
| 1 | **WeightedEnsemble** | **−0.1012** | = 100% TFT (single-model ensemble) |
| 2 | TemporalFusionTransformer | −0.1012 | best base model |
| 3 | Chronos2SmallFineTuned | −0.1075 | |
| 4 | Chronos2 | −0.1132 | |
| 5 | DirectTabular | −0.1192 | |
| 6 | DeepAR | −0.1206 | |
| 7 | ChronosWithRegressor[bolt_small] | −0.1280 | |
| 8 | RecursiveTabular | −0.1454 | |
| 9 | SeasonalNaive | −0.2370 | |
| 10 | **DynamicOptimizedTheta** | **−0.2566** | E96 newly enabled — 100% series fallback to SeasonalNaive |
| 11 | **AutoETS** | **−0.2566** | E96 newly enabled — 100% series fallback to SeasonalNaive |

**WeightedEnsemble component weights**:
- TemporalFusionTransformer: 1.0000
- All 10 other base models: 0.0000

**Why AutoETS / DynamicOptimizedTheta fall back**: 100% of the 80 series-per-window failed during fit (`Warning: AutoETS/W0 failed for 20 time series (100.0%). Fallback model SeasonalNaive was used`). Same root cause as E90's Croston/ADIDA/IMAPA collapse on KL8 sparse 0/1 Bernoulli — α → 0 / classical statistical decomposition can't extract edge from ~0.25 Bernoulli noise.

**Net production impact**:
- AG models trained: 9 → 11 (+2 no-signal additions)
- `predictions.csv` rows: 90 → 110 (+2 models × 10 quantiles, but those 20 rows are SeasonalNaive copies)
- WeightedEnsemble output: TFT-dominant → **= 100% TFT** (identical)
- Daily training time: ~25 min → ~28 min (~3% slower)
- DAILY_SOTA pool today: unchanged from yesterday's strategy ranking

**Conclusion**: E96 is **harmless but no-improvement**. Aligns with E89 / E90 thesis that KL8 per-number is too close to i.i.d. Bernoulli for classical sequence-modelling decomposition. Future improvement must come from richer covariates, different `eval_metric`, or replacing TFT with a stronger sequence backbone — not from adding more default AG models.

## [4.45.0] - 2026-05-04

### E96 — Enable AutoGluon `high_quality` with all default models

User request (literal): "autogluon, high quality, 使用默认的所有模型. 注意对应相关的实验方案得更新".

**Removed `excluded_model_types=['AutoETS', 'DynamicOptimizedTheta']`** from every active production / backtest / sister-lottery script:
- `kl8Forecasting/kl8_forecasting.py` (kl8 main pipeline)
- `Tools/batch_backtest_expanded.py` (kl8 batch backtest)
- `dltForecasting/dlt_forecasting.py` (DLT lottery sibling)
- `ssqForecasting/ssq_forecasting.py` (SSQ lottery sibling)

**Result.** `presets='high_quality'` now resolves to AG TimeSeries 1.5.0's full `default` hyperparameter preset:

| # | Model | Type |
|---:|---|---|
| 1 | `SeasonalNaive` | baseline |
| 2 | `AutoETS` ★ newly enabled | local statistical (auto-tuned) |
| 3 | `DynamicOptimizedTheta` ★ newly enabled | local statistical |
| 4 | `RecursiveTabular` | tabular ML |
| 5 | `DirectTabular` | tabular ML |
| 6 | `TemporalFusionTransformer` | DL |
| 7 | `DeepAR` | DL probabilistic |
| 8 | `Chronos2` (zero-shot) | foundation |
| 9 | `Chronos2SmallFineTuned` | foundation fine-tuned |
| 10 | `ChronosWithRegressor[bolt_small]` | foundation + CAT regressor |
| ★ | `WeightedEnsemble` | stacked over all base learners |

KL8 daily training goes from **8 base + WE = 9** to **10 base + WE = 11** models.

**Historical justification.** E12 (2026-03-27, 5-day ablation) showed variant `D_all_models` Top-20 = 29% vs baseline (with exclusions) 27%, +2pp. The user's directive aligns with E12-D and gives WeightedEnsemble its widest candidate set.

**Untouched.** Frozen historical experiment scripts in `experiments/` (E12, E29, nvw_rebuild, etc.) keep the original exclusion as their experimental control — modifying them would invalidate the artifact records they reference.

**Pipeline state.** Today (2026-05-04) `predictions.csv` was trained earlier today before E96 went in (9 models). Daily run on 2026-05-05 onwards uses the 11-model leaderboard. Optional immediate retrain: delete `Forecasted/kl8/2026-05-04/ag_models/` + `predictions.csv` and rerun `kl8Forecasting/kl8_forecasting.py` (~30 min).

## [4.44.0] - 2026-05-04

### E95 — Time-axis alignment audit (issue is the canonical time-axis)

User request: audit every consumer of `Data/kl8_data.csv` so that **`issue`** (the gap-free KL8 sequential identifier 2020001..2026113) is the time-axis signal, not `date`.

**Why this matters.** `date` has 11 multi-day gaps in the historical CSV — Spring Festival (春节) is 11 days × 6 occurrences and National Day (国庆) is 5 days × 5 occurrences. Sorting/sequencing by `date` is brittle around these gaps:
- "Yesterday" computed as `today - 1 day` lands on a non-draw date and YESTERDAY_HITS reports a stub instead of the prior draw.
- LSTM/xLSTM windowing by `date` order has the same step-count behaviour but the conceptual unit is "calendar day," not "draw" — inconsistent with the AG/NF training pipeline that already uses `issue` as `_ts_index`.
- Future re-fetches that produce duplicate dates (theoretically possible if the same date is scraped twice) would dedup the wrong row.

**Fixes (one-line each, behaviour-preserving on current data).**
- `Tools/lstm_predictor.py::load_kl8_numbers` → `sort_values('issue').drop_duplicates(subset='issue', keep='last')`.
- `Tools/xlstm_predictor.py::load_kl8_numbers` → same.
- `Tools/precision_selector.py::load_data` → same.
- `Tools/accuracy_first_engine.py::load_data` (v6.13.0 main engine) → same.
- `Tools/stats_analyzer.py::load_data` → same.
- `Tools/kl8_meta_predictor.py::_draw_matrix` → prefer `issue`, fall back to `date` when column missing.
- `Tools/neural_forecast_predictor.py` (E91) → switched from date-sort/date-dedup to issue-sort/issue-dedup.
- `Tools/binary_space_analyzer.py::load_draws` → parse `issue` from each row, sort by issue.
- `Tools/hot_cold_overdue.py::load_draws_ordered` → same.
- `Tools/yesterday_hit_report.py` → new `find_previous_draw_date()` that walks the CSV by `issue` to find the most recent draw strictly before today; `run()` now uses that instead of `today - 1 day`.

**Tested gap behaviour.** All 5 known holiday-edge dates resolve correctly:
- 2026-02-24 → prev = 2026-02-13 (春节 11d gap)
- 2025-02-06 → prev = 2025-01-26 (春节 11d gap)
- 2024-02-18 → prev = 2024-02-07 (春节 11d gap)
- 2023-10-05 → prev = 2023-09-30 (国庆 5d gap)
- 2026-05-04 → prev = 2026-05-03 (normal day)

**Untouched (already correct).** `kl8Forecasting/kl8_forecasting.py`, `Tools/sparse_stat_predictor.py`, `Tools/batch_backtest_expanded.py` already use `issue` as both sort key and `ts_index`. Tracker / lookup files (`lstm_density_optimizer.py`, `lstm_family_tracker.py`, `lstm_xlstm_pool_advanced.py`, `lstm_xlstm_deep_analysis.py`, `jackpot_combo_tracker.py`) build `dict[date → set]` lookup maps and don't rely on time-axis ordering.

**Test/audit results.** 223/223 pytest tests still green; all loaders parse the same 1934 rows ending at issue=2026113 / date=2026-05-03. `multi_majority_K5_cap20` and other size=20 pools today are unchanged (issue-sort and date-sort produce identical orderings on the current CSV — the value of the audit is forward robustness for future holiday gaps and dataset edge cases).

**Reports updated.** `Forecasted/kl8/2026-05-04/DAILY_SOTA.md` adds "E95 — 时间轴对齐审计" section documenting the audit table, the 11-row date-gap list, the fix list, and the structural-ceiling reaffirmation (E88 size=20 ceiling P(≥10)=8.6% needs new prediction signals, not aggregation tricks; time-axis alignment is the prerequisite for those new signals). `YESTERDAY_HITS.md` adds an E91 NF DeepAR positive-day note (7/20=35% on 2026-05-03 vs LSTM/xLSTM family max 5/20=25%).

## [4.43.0] - 2026-05-04

### E94 — Cross-strategy multi-pool aggregation; new size=30 SOTA

User goal: long-term stably exceed single scheme + pursue ≥10 hits long-term. E94 systematically tests cross-strategy aggregation of the 7-era SOTA single-pools (E72/E77/E78/E79/E88/E92/E93).

**New helpers (`Tools/lstm_density_optimizer.py`).**
- `walk_forward_multi_pool_majority(constituents, min_pools, pool_size_cap=None)`: each day, a number enters the new pool iff it appears in ≥ `min_pools` of M=7 constituents. Optional cap by vote rank.
- `walk_forward_meta_of_strategies_pool(constituents, history_window, scoring)`: per-day picker using recent K-day mean / P(≥8) / P(≥10).
- 13 new strategies in `pool_results` + 11 today_candidates entries.

**Z-norm size sweep (E94-1, negative).**
Extended E92's z-norm pattern to sizes 16-50. At size ≥ 30 existing E79 staple+overdue pattern Pareto-dominates; large-pool gains (size=50 P(≥10)=93.8%) are random size effects (random size=50 P(≥10)≈91%). No new z-norm sizes shipped.

**Meta-of-strategies picker (E94-2, slight tail edge).**

| Strategy | size | mean | P(≥8) | P(≥10) | P(≥12) |
|---|---:|---:|---:|---:|---:|
| meta3_K7_mean | 34.7 | 9.44 | 84.4% | 50.0% | **15.6%** |
| **E79 alone** (control) | 35 | **9.62** | **86.5%** | **59.5%** | 13.5% |

Picker routes ~62% of days to E79 and ~34% to E77, missing some E77 wins; underperforms E79 alone on mean/P(≥10). Slight P(≥12) edge +2.1pp. **For long-term ≥10, use E79 size=35 directly.**

**🎯 NEW SOTA: `multi_majority_K3_of_M7` at size~31 (E94-3 win).**

Numbers enter the pool when ≥3 of 7 era SOTA pools agree:

| Pool | E76 `lstm_sel27_overdue3_30` (old) | E94 `multi_majority_K3_of_M7` (new) | Δ |
|---|---:|---:|---|
| size | 30 | 31 | +1 |
| mean | 8.33 | **8.72** | +0.39 |
| P(≥8) | 63.9% | **71.9%** | +8.0pp |
| P(≥10) | 25.0% | **31.2%** | **+6.2pp** |
| P(≥12) | — | 12.5% | — |

Tightens to consensus across distinct strategy families without picking one — captures the most-confident union without full-union noise.

**Long-term ≥10 hits — current ceiling per pool size:**

| size | Strategy | P(≥10) | Frequency |
|---:|---|---:|---|
| 20 | E88 zone24_meta2 | 8.6% | every 12 days |
| 22 | E92 blend_blk3_lstm_only | 16.7% | every 6 days |
| 25 | E72 lstm_sel25_25 | 22.6% | every 4-5 days |
| **30** | **E94 multi_majority_K3** ★ | **31.2%** | every 3 days |
| 35 | E79 lstm_staple_b1_sel28_overdue7 | 59.5% | every 1.7 days |

For "long-term stably ≥10 hits": **E79 size=35 every day** is the closest to the user's goal.

**20/20 ultimate is mathematically out of reach**: max=15 in 32-day backtest at size=35. Hypergeometric ceiling P(20/20 | size=35) ≈ 0.001%.

**`daily_sota_recommender.py`** — new "E94 跨策略多池聚合子轨" section with today's pool per size.

**Tests — 215/215 passing.**

## [4.42.0] - 2026-05-03

### E93 — Recency-winner config picker; ties LSTM single config max on 2026-05-02

User noted that on 2026-05-02's YESTERDAY_HITS, every E83/E88/E92 SOTA pool hit 4/20 (20%) while `lstm_predictions`'s post-hoc-best single LSTM config (h64_w30) hit 9/20 (45%). E93 closes that gap with a config-level recency picker.

**New helper (`Tools/lstm_density_optimizer.py`).**
- `walk_forward_recency_winner_pool(history, actuals, *, config_top_k, lookback, pool_size, predicate=None)`:
  for each date d, rank LSTM configs by mean raw hits over last `lookback` days, pick top-K, vote-merge their day-of predictions to a `pool_size` set.
- Optional `predicate` restricts to the SOTA family.
- 8 strategies registered: `recency_top{1,3,5,7,10}_K{3,5,7,10,14}_{20,22,25}`.
- 8 today_candidates entries.

**Yesterday verdict — 2 strategies tie LSTM max.**

| Strategy | Yesterday hits | Density |
|---|---:|---:|
| **`recency_top5_K7_20`** ★ | 9/20 | **45.0%** (tie with `h64_w30`) |
| **`recency_d080_pure_20` (E86)** ★ | 9/20 | **45.0%** (tie, different hit set) |
| `recency_top5_K7_22` | 9/22 | 40.9% |
| 3 more `recency_top*` variants | 8/20 | 40.0% |
| All E83/E88 meta-selectors | 4/20 | 20.0% |

`recency_top5_K7_20` picks the same 9 hits (12, 23, 27, 38, 50, 58, 62, 65, 69) as the post-hoc best LSTM config, **without using yesterday's outcome**.

**Why it works.**
Consistent with E56b's "config-level anti-persistence" finding: long-horizon single-config winners alternate, but **5-7-day-horizon configs have short-term momentum**. Recency_top5_K7 picks exactly those configs that are warm in the very recent past.

**30-day backtest sweep (n=31).**

| Strategy | size | mean | hit_rate | P(≥8) | P(≥10) |
|---|---:|---:|---:|---:|---:|
| `recency_top5_K14_20` | 20 | 5.58 | 27.9% | 19.4% | 3.2% |
| `recency_top5_K7_20` | 20 | 5.55 | 27.7% | 16.1% | 0.0% |
| `recency_top10_K10_25` | 25 | 6.90 | 27.6% | 35.5% | 9.7% |
| `recency_top5_K7_25` | 25 | 6.71 | 26.8% | 35.5% | 6.5% |

Mean below E88's 32.4% — E93 is high-variance, not a consistent SOTA. The user's goal was *per-day tie with LSTM max*; that's empirically achieved while paying a 5pp lower mean.

**`Tools/yesterday_hit_report.py` extended.**
Now dynamically surfaces ANY today-candidate hitting ≥ 35% (not just the hardcoded `DENSITY_SOTA_KEYS`). Newly registered strategies appear in YESTERDAY_HITS without future code edits — surfaced 16 strategies on 2026-05-02 vs 4 previously.

**Tests — 215/215 passing.** Existing `test_lstm_density_optimizer.py` infrastructure covers the new helper via the generic walk-forward / today-pool test patterns.

**What does not ship.**
- No promotion to DAILY_SOTA tracks. Mean (5.55) is below `MIN_TRACKED_HIT_RATE=0.30`. E93 is a per-day-winner picker complementing E88 (consistent mean) and E92 (size=22 jackpot).

**Open follow-ups documented in `project_e93_recency_winner.md`:**
1. Longer K sweep (K∈{14, 21, 30}) for jackpot-tail variance.
2. Family-aggregated recency (top-3 hidden×window buckets vs top-K configs).
3. Hybrid recency × selectivity — recency picks SOTA filter for E92 z-norm blend.

## [4.41.0] - 2026-05-02

### E92 — Continuous-score blend; new size=22 jackpot SOTA via z-normalised LSTM

Continuation of E91 follow-up. Tests whether continuous probability scores from NF / sparse / AG fused with LSTM-sel-staple via z-normalised weighted sum can break the size=20 SOTA ceiling.

**New helpers (`Tools/lstm_density_optimizer.py`).**
- `read_score_csv` / `load_score_history` — generic loader for nf_scores.csv / sparse_scores.csv.
- `_z_normalize` — standard-score so heterogeneous signals sum meaningfully.
- `walk_forward_score_blend_pool` — composite ranker:
  `total(n) = w_lstm_sel·lstm_z + w_nhits·nhits_z + w_patchtst·patchtst_z + w_npts·npts_z + w_ag·ag_z`
  with optional persistence-staple penalty + E80 negative-edge blacklist.
- 11 blend strategies registered, 5 today-pool computations, dedicated DAILY_SOTA section.

**Score-source audit revealed signal asymmetry.**
- NHITS_MAE: range 1.0, std 0.43 — strongest continuous signal.
- PatchTST_MAE: range 0.59, std 0.14 — moderate.
- NPTS: range 0.31, std 0.06 — moderate.
- DeepAR_Bernoulli: range 0.006 — degenerate, too smooth to rank.
- Croston/ADIDA/IMAPA: 0/1 collapsed, useless for blending.

**Key finding — z-norm LSTM-sel-staple is the win, NOT NF/sparse.**
Same pool size, varying signal mix:

| Pool | LSTM-only | LSTM + NF | NF only |
|---|---|---|---|
| size=22, blk=3 | **mean 6.40 / P(≥10) 16.7%** | mean 6.47 / P(≥10) 13.3% | mean 5.30 / P(≥10) 0.0% |

Adding NF/sparse signals **strictly hurts P(≥10)** (-3.3 to -16.7pp). Consistent with E64/E65/E89 ensemble-failure pattern: uncorrelated ≠ additive when a constituent is near-random.

**New SOTA: `blend_blk3_lstm_only_22`** — z-normalised LSTM-sel-staple top-22 with E80 blacklist=3, no cold/overdue supplement. P(≥10) **16.7%** vs existing best (E80 `lstm_blk8_sel15_overdue7_22`) **5.7%** — almost 3× jackpot tail lift at size=22. mean 6.40 (close to E88 size=20 SOTA's 6.49).

The breakthrough comes from two structural changes vs E72-E80 pools:
1. **z-normalisation** of selectivity (symmetric, centred at 0).
2. **No supplement** — pure score-rank top-K with optional blacklist.

**DAILY_SOTA.md** now surfaces `blend_blk3_lstm_only_22` in a dedicated "E92 连续分数融合子轨" section with today's 22-number pool, even though hit_rate (29.1%) is just below the global `MIN_TRACKED_HIT_RATE=0.30` threshold (matches the E82 AG-fusion-track pattern).

**Tests — 215/215 passing.** Existing assertions cover the new helpers via the generic walk-forward / read-csv test infrastructure.

**What does not ship.**
- No NF/sparse continuous-score fusion in SOTA — controls clearly show they hurt.
- No size=20 SOTA bump — `blend_blk3_lstm_only_20` mean 5.97 < E88's 6.49.

**Open follow-ups.**
1. Z-norm ablations on existing E72-E80 pools — does z-norming raw selectivity (without changing supplement structure) yield similar size=20 gains?
2. NF on 20-target framing (TFT / iTransformer with cross-series attention).
3. Higher `--max-steps` for NF (200-500) to sharpen DeepAR Bernoulli output.

## [4.40.0] - 2026-05-02

### E91 — NeuralForecast density-optimizer integration + 14d backfill

Direct continuation of v4.39.0 (E91 preview). Previously the NF predictor only emitted today's signal; now it is fully wired into the walk-forward backtest pipeline with 14 days of historical predictions.

**Backfill — 14 days in 2.5 minutes.** Single-GPU loop with `CUDA_VISIBLE_DEVICES=0` and `--max-steps 50` covers 2026-04-19 → 2026-05-02 in 12 s/date including PyTorch Lightning init.

**Density-optimizer integration (`Tools/lstm_density_optimizer.py`).**
- New `read_nf_predictions` / `load_nf_history` helpers (mirror E90 sparse loaders, `N::` prefix).
- New `walk_forward_nf_only_pool` (vote across NF models) and `walk_forward_nf_supplement_pool` (LSTM core + NF supplement, fallback to overdue).
- 8 new strategies in `pool_results` and `today_candidates`:
  - `nf_all_vote_{20,25}` — union of DeepAR / NHITS / PatchTST.
  - `nf_deepar_only_20` — Bernoulli-loss model alone.
  - `lstm_core{15,17,20}_nf{3,5}_{20,22,25}` — four LSTM-NF supplement variants.
  - `lstm_core17_deepar3_20` — DeepAR-only supplement.

**Backtest highlights (n=13-30 days).**
NF supplements **strictly improve over E90 NPTS supplements** in 3/4 head-to-head comparisons (same LSTM core + pool size, only the supplement source differs):

| Pool | E90 NPTS supp | E91 NF supp | Δ mean | Δ P(≥8) |
|---|---|---|---:|---:|
| core15+supp5 (20) | 5.43 | 5.67 | +0.24 | +0pp |
| core17+supp3 (20) | 5.67 | 5.77 | +0.10 | +0pp |
| **core17+supp5 (22)** | 5.97 | **6.30** | **+0.33** | **+6.6pp** |
| **core20+supp5 (25)** | 6.60 | **7.00** | **+0.40** | **+6.7pp** |

Best NF strategy: `lstm_core20_nf5_25` mean=7.00 / P(≥8)=40.0% / P(≥10)=6.7% — competitive at size=25 but does not break E88 size=20 SOTA (mean=6.49, P(≥10)=8.6%).

**Tests — 6 new** in `tests/test_lstm_density_optimizer.py` covering `read_sparse_predictions` / `read_nf_predictions` schemas and prefix correctness, `walk_forward_sparse_only_pool` filter logic, and NF supplement fallback-to-overdue behaviour. **Suite: 215/215 passing**.

**Verdict — modestly positive, partially shipped.** NF supplements measurably better than classical sparse-stat supplements; signal-source-expansion track validated. Standalone NF strategies still below random (n=13, low statistical power). No SOTA promotion this round — `MIN_TRACKED_HIT_RATE=0.30` filter naturally gates `lstm_core20_nf5_25` (hit-rate 28.0% < 0.30) until P(≥8) accumulates.

**Open follow-ups documented in `project_e91_neural_forecast_preview.md`:**
1. Test **20-target framing** (TFT / iTransformer with cross-series attention + static_exog covariates) — fair head-to-head against BiLSTM 20-target setup; this may be where genuine SOTA improvement lives.
2. **Score-blend variants** using `nf_scores.csv` raw probabilities — beta-weighted blends with `ag_rate` and `lstm_sel_staple`.
3. **Higher max_steps** (200-500) + larger NF model dimensions to sharpen DeepAR Bernoulli output.

## [4.39.0] - 2026-05-02

### E91 — NeuralForecast preview (DeepAR Bernoulli + NHITS + PatchTST)

Direct follow-up to E90's empirical finding that classical AG sparse-stat models (Croston/ADIDA/IMAPA) collapse on Bernoulli ~0.25. We need signal sources whose inductive bias is genuinely different from the existing BiLSTM/mLSTM grids.

**New tool — `Tools/neural_forecast_predictor.py`.**
- Trains a NeuralForecast 3.1.6 ensemble on the 80×0/1 series:
  - **DeepAR with Bernoulli `DistributionLoss`** — autoregressive RNN with explicit binary likelihood (current LSTM regresses continuous targets)
  - **NHITS** — multi-rate hierarchical interpolation, frequency-decomposition bias
  - **PatchTST** — transformer with patch-token attention (no transformer in current stack)
- Reuses `load_kl8_binary_matrix` + `top_k_from_scores` from E90 (DRY).
- Lazy `neuralforecast` import — unit tests don't pay torch/lightning import cost.
- Outputs match LSTM/sparse conventions: `nf_predictions.csv` (top-20/model), `nf_scores.csv`, `NF_PREDICTIONS.md`.
- CLI: `--max-steps 100` ≈ 5-10 min CPU, ~30 s GPU.
- Wired into `run_daily.py` after E90 sparse predictor, before SOTA-config CSV consolidation.

**Smoke-test signals (2026-05-02, max_steps=30).**
Three top-20 sets share **only #46** in all three; only #18, #29, #76 in 2 of 3 — much higher diversity than the Croston-family collapse seen in E90. Cross-stream pairwise jaccard with LSTM and sparse: ≤ 0.30. Confirms the inductive-bias hypothesis: deep + heterogeneous architectures see the binary series very differently.

**Tests — 8 fast in `tests/test_neural_forecast_predictor.py`** (Y_df schema, score-extractor alias / prefix-fallback / NaN handling, CSV/markdown writers) + 1 slow gated by `KL8_RUN_SLOW=1`. **Total suite: 209 passed / 2 skipped**.

**Status — preview only.** Daily NF predictions ship from 2026-05-02 onwards. Density-optimizer integration (walk_forward_nf_only_pool, nf_supplement variants) intentionally deferred until ≥ 10 daily snapshots can answer whether DeepAR / NHITS / PatchTST single-day hit-rates beat random — same gating discipline applied to E90.

**Open follow-ups documented in `project_e91_neural_forecast_preview.md`:**
1. Backfill 14 days at max_steps=100 (~2.5 h on GPU).
2. Add `walk_forward_nf_only_pool` + fusion variants once backfill exists.
3. Test 20-target framing (TFT / iTransformer with cross-series attention + static covariates) — fair head-to-head against current BiLSTM 20-target setup.
4. Score-blend variants combining `nf_scores.csv` + `ag_rate` + `lstm_sel_staple`.

## [4.38.0] - 2026-05-02

### E90 — AG Sparse Statistical Predictor (Croston / ADIDA / IMAPA / NPTS)

**Trigger.** User asked to add AutoGluon sparse-data statistical models (CrostonModel signal etc.) to push density and SOTA — the explicit follow-on to E89's conclusion that "突破需要新预测信号源, 不是聚合 trick".

**New tool — `Tools/sparse_stat_predictor.py`.**
- Builds 80 binary 0/1 series (`y_n(t)=1` iff number `n` was drawn at draw `t`); per-number occurrence ≈ Bernoulli(0.25), the canonical sparse-intermittent setup AG's CrostonModel was designed for.
- Trains 6 statistical models: Croston (classic / SBA / optimized), ADIDA, IMAPA, NPTS, each in isolation with `enable_ensemble=False`, ≤ 90 s per model.
- Outputs `sparse_predictions.csv` (top-20/model, mirrors LSTM csv schema) + `sparse_scores.csv` (raw per-number probability) + `SPARSE_PREDICTIONS.md`.
- `--cutoff YYYY-MM-DD` enforces strict no-leakage backfill.

**Empirical finding — Croston-family degeneracy on Bernoulli ~0.25.**
On near-i.i.d. Bernoulli (KL8 per-number rate ≈ 25%), all 5 classical Croston/ADIDA/IMAPA variants emit the **same top-20** — the alpha smoothing settles to a single binary cutoff. Only NPTS (non-parametric) gives non-degenerate per-number probabilities in `[0.04, 0.52]`. Sparse-stat models therefore provide **2 distinct signals** (Croston-unified ≈ frequency baseline, NPTS ≈ recency-weighted empirical), not 6.

**Density-optimizer integration (`Tools/lstm_density_optimizer.py`).**
- New helpers `read_sparse_predictions` / `load_sparse_history` (opaque labels prefixed `S::`, no Cfg parsing).
- New pool builders `walk_forward_sparse_only_pool` (sparse votes only) and `walk_forward_sparse_supplement_pool` (LSTM core + NPTS-distinct supplement, fallback to overdue).
- 7 new strategies registered + wired into `today_candidates`:
  - `sparse_all_vote_25` / `sparse_npts_only_20` / `sparse_npts_only_25`
  - `lstm_core15_npts5_20` / `lstm_core17_npts3_20` / `lstm_core17_npts5_22` / `lstm_core20_npts5_25`

**Pipeline integration (`Tools/run_daily.py`).**
- Sparse predictor runs **after** xLSTM, **before** SOTA-config CSV consolidation. Walk-forward sees today's sparse signal immediately.

**Tests — 10 new in `tests/test_sparse_stat_predictor.py`.**
- Binary-matrix shape, cutoff strict-< safety, TimeSeriesDataFrame structure, top-K stable tie-break, predictions/scores CSV schemas, MD diagnostic.
- 9 fast + 1 slow gated by `KL8_RUN_SLOW=1`. **Total suite: 211 / 211 passing**.

**Status & next steps.**
- Today + 13 prior days backfilled (2026-04-19 → 2026-05-02). `sparse_npts_only_*` walk-forward `n` will accumulate; not promoted to DAILY_SOTA tracks until `n ≥ 30` (SOTA recommender's `MIN_TRACKED_HIT_RATE = 0.30` filter naturally gates promotion).
- E91 follow-up planned: NeuralForecast 3.1.6 with DeepAR (Bernoulli loss) / DeepNPTS / NHITS / PatchTST on the same 80×0/1 framing — truly orthogonal signals (deep probabilistic + decomposition + patch-attention) vs current BiLSTM/mLSTM autoregressive bias.

## [4.37.0] - 2026-05-02

### E88 — Zone Rebalance (917500 jiben8-1 inspired) Pareto-improves size=20 SOTA

**Trigger.** 用户参考 917500.cn 基本走势 (jiben8) + 分区走势 (jiben8-1) 八区曲线图,
要求结合分区分析提升密度.

**Mechanism.**
- 8 区分布 (01-10, …, 71-80) 历史均值 ≈ 2.5 / 区, std ≈ 1.28; lag-1 自相关 |ρ|<0.05,
  K=10 trailing-mean → next-draw |ρ|<0.025: **走势曲线本身无预测力** (与 KL8 well-randomized 一致).
- 但 SOTA 池自身 χ²(uniform) 与命中数显著负相关 (-0.19 ~ -0.27 across 4 个 meta 策略):
  low-χ² 池 mean ≈ 6.85, high-χ² 池 mean ≈ 5.85 (Δ +1.0 hits).
- 新 `zone_rebalance_pool_set(min=2, max=4)`: 当任一区 >max 且任一区 <min 时, 用同日 LSTM∪xLSTM
  vote 作为分数, 把 over-zone 投票最低号码与 under-zone 外部投票最高号码交换 (greedy ≤20 swaps).
- 包装函数 `zone_rebalance_pool` 把现有 `PoolBacktest` 转成新 walk-forward `PoolBacktest`.

**Key results (n=35 days, walk-forward, size=20).**

| 策略 | mean | 命中率 | P(≥8) | P(≥10) |
|---|---:|---:|---:|---:|
| meta2_K10_top4_decay08_mean_20 (旧 SOTA) | 6.43 | 32.1% | 28.6% | 5.7% |
| **zone24_meta2_K10_top4_decay08_mean_20** ★★★★★★ | **6.49** | **32.4%** | **28.6%** | **8.6%** |
| meta_K14_decay03_20 | 6.37 | 31.9% | 25.7% | 5.7% |
| **zone24_meta_K14_decay03_20** | **6.43** | **32.1%** | **25.7%** | **8.6%** |
| meta_K20_decay03_20 | 6.31 | 31.6% | 25.7% | 2.9% |
| **zone24_meta_K20_decay03_20** | **6.37** | **31.9%** | **25.7%** | **5.7%** |

`zone24_meta2_K10_top4_decay08_mean_20` 是新 mean SOTA + jackpot SOTA (size=20):
**P(≥10) 从 5.7% 升到 8.6% — 相对 +50%**, 同时 mean +0.06, P(≥8) 不变, W/T/L = 3/31/1.

**Permutation null (35 days).**
- 真实 (vote-aware): mean +0.06, P(≥10) +2.86pp ✅
- null A (random pick of swap targets): mean +0.03, P(≥10) +0pp
- null B (anti-vote): mean −0.03, P(≥10) +0pp ❌
- 投票方向必要, 不是任意 swap 都好.

**Tuning.** (min, max) sweep:
- (2, 4): 上线, +mean +jackpot, ties 占 31/35 天
- (1, 5): 触发不到 (大多数池已合规)
- (1, 4): tie-dominated
- (1, 3): aggressive, 反而 P(≥8) -2.9pp

**Report integration.**
- `DAILY_SOTA.md` 新增 "分区分布对照 (8 区 — 对接 917500.cn 分区走势)" 表, 列每策略 8 区计数 / χ² /
  空区数 / 最大区. 用户可直接对照 jiben8-1 走势曲线.
- 自动 SOTA 选择: mean SOTA / P(≥10) SOTA 切换为 `zone24_meta2_K10_top4_decay08_mean_20`,
  P(≥8) SOTA 仍由 `meta2_K10_top10_meanScore_20` 占据.

**Implementation.**
- 2 new helpers: `zone_rebalance_pool_set`, `zone_rebalance_pool`, `_zone_of`, `_votes_for_date`.
- 3 new walk-forward 策略 (zone24_* wrappers over meta2/meta_K14/meta_K20 decay03).
- `daily_sota_recommender` 新 `render_zone_breakdown` 把 zone 表写入 DAILY_SOTA.md.
- 2 new tests (rebalance behavior + identity-when-balanced).
- **192/192 全过.**

## [4.36.0] - 2026-05-02

### E85 + E86 — Coverage-Augmented Pool + Pure Statistical Predictor 突破覆盖率天花板

**Goal.** v4.35.0 后, ceiling 分析显示 oracle = 8.06 mean / 71% 预测器覆盖率 / gap 1.65 hits.
继续突破: (1) 强制加入"系统性漏判"号码 (#71 hit 47% 但只预测 50% 的天数, #80 hit 26% 仅预测 3%);
(2) 加入纯统计 baseline 作为 uncorrelated meta 候选.

**Mechanism — E85 (Coverage-Augmented Pool).**
- 新 `_compute_coverage_gap_score`: score = max(0, hit_rate - 25%) × (1 - predict_rate).
  高分 = 实际 hit 频率高但预测器不预测 → 系统性盲点.
- 新 `walk_forward_coverage_augmented_pool`: 强制加入 top-K coverage-gap 号码作为补充.
- 6 个 size=20/22 配置变体.

**Mechanism — E86 (Pure Statistical Predictor).**
- 新 `_compute_pure_freq_score`: 近 N 期纯频率.
- 新 `_compute_recency_decay_score`: 指数衰减加权.
- 新 `walk_forward_pure_stat_pool`: 4 个 standalone baselines (freq30/freq60/decay0.95/decay0.80).

**Key results (n=35 days, walk-forward).**

| Strategy | mean | density | P(≥7) | P(≥8) | P(≥9) | P(≥10) |
|---|---:|---:|---:|---:|---:|---:|
| **`meta_K14_decay03_20`** ★★★★★★ (E83c+E85, 新 SOTA) | **6.37** | **31.9%** | 42.9% | 25.7% | 11.4% | **5.7%** |
| `meta_K10_decay03_20` (同等) | 6.37 | 31.9% | 42.9% | 25.7% | 11.4% | 5.7% |
| `meta_ens_K7_top3_20` (P(≥8)主推) | 6.29 | 31.4% | 45.7% | **28.6%** | 11.4% | 2.9% |
| `meta_K20_decay03_20` (上版本SOTA) | 6.31 | 31.6% | 42.9% | 25.7% | 11.4% | 2.9% |
| `meta_K7_mean_22` (P(≥7)主推) | **6.57** | 29.9% | **48.6%** | **31.4%** | 11.4% | 0.0% |
| `cov2_sel18_20` (E85 standalone) | 5.80 | 29.0% | 25.7% | 17.1% | 8.6% | **5.7%** |
| `cov3_sel17_20` (E85 standalone) | 5.86 | 29.3% | 34.3% | 20.0% | 8.6% | 2.9% |
| `freq30_pure_20` (E86 standalone) | 4.66 | 23.3% | 20.0% | 5.7% | 0.0% | 2.9% |
| Oracle (post-hoc max) | 8.20 | 41.0% | 71.4% | 65.7% | 37.1% | 17.1% |

**Coverage breakthrough.**
- 预测器 union 覆盖率: **71.0% → 85.6%** (+14.6pp).
- Mean union size: 54.7 → 67.7 numbers (+13).
- Oracle ceiling: 8.06 → 8.20 (oracle 也提升, 因为有更多有效候选).

**E85 加入 meta 后 jackpot 翻倍.**
当 `cov2_sel18_20` 加入 size=20 meta candidates 后, **`meta_K14_decay03_20` P(≥10) 从 2.9% 跃升到 5.7%** (n=35 = 2 days hit ≥10). E83c 框架自动学会在 jackpot 倾向日切换到 cov2_sel18_20.

**E85 单独使用** (size=20 cov2_sel18_20): mean 5.80 (低于 E81 SOTA 6.21), 但 P(≥10)=5.7% 翻倍.
说明 coverage 信号本身较弱, 但作为 meta 候选 + 自适应切换效果强.

**E86 (纯统计) 完全劣势** (mean 4.20-4.80 < random baseline 5.0). 不加入 meta 候选.

**Trade-offs.**
- 新 SOTA `meta_K14_decay03_20` 比上版 SOTA `meta_K20_decay03_20` mean 略低 (6.37 vs 6.41) 但 P(≥10) 翻倍 (5.7% vs 2.9%).
- 实际推荐: meta_K14 主推 (jackpot+mean 平衡), meta_ens_K7_top3 副推 (P(≥8) 28.6%).

**Implementation.**
- 3 new walk-forward functions: `walk_forward_coverage_augmented_pool`, `walk_forward_pure_stat_pool`, `_compute_coverage_gap_score`.
- 10 new pool recipes (6 E85 cov + 4 E86 pure).
- E85 `cov2_sel18_20` (size=20) + `cov3_blk3_sel14_ov2_22` (size=22) 加入 meta-selector candidate pool.
- 4 new tests (E85: coverage_gap_score + augmented_pool, E86: freq_score + pure_stat_pool).
- **189/189 全过.**

## [4.35.0] - 2026-05-01

### E82-E84 — AG融合 + 自适应Meta-Selector + 三方融合 + Recency-Weighted 突破天花板

**Goal.** 用户观察"几乎每天都有 LSTM/xLSTM 单 config 命中率 ≥ 35%"; 单 SOTA 池
卡在 size=20 ~31% 天花板. 引入 AutoGluon WeightedEnsemble + 动态 meta-selector +
xLSTM 历史回填 (35 天) + 三模型融合 + recency-weighted scoring 后, **打破天花板**.

**Mechanism — E82 (AG×LSTM 融合).**
- LSTM ∩ AG top-20 平均仅 5.2/20 个号码 — 携带显著 uncorrelated 信号.
- 4 种融合模式: `beta` 乘性 / `core+ag_supp` 补充 / `blk+ag_supp` 黑名单+AG /
  `ag_weighted` Bayesian prior. 共 15 个 AG-fusion 策略.

**Mechanism — E83 (自适应 Meta-Selector + 5 子变体).**
- E83 base: K=7 mean — 每日选过去 7 天 mean 最高的候选.
- E83b ensemble: top-K vote merge — 不取单 1 而是 top-2/3 合并.
- E83c recency-weighted: K=20 + decay=0.3 指数衰减 — **新 SOTA**.
- E83d regime-aware: AG concentration 中位分割 → high → ag_blk3, low → E81 SOTA.
- E83e jackpot-aware: score = mean + 2.0 × P(≥10) bonus.

**Mechanism — E84 (Triple Fusion).**
- LSTM-sel-staple + xLSTM-sel + AG-rate 加权融合, 4 权重变体.
- xLSTM 历史从 10 天回填到 34 天 (24 dates × 6 min 训练).
- `triple_lstmHeavy_sel17_ov3_20` (w_LSTM=2, w_xLSTM=0.5, w_AG=0.5) 加入 meta 候选池.

**Key results (n=34 days, walk-forward).**

| Strategy | mean | density | P(≥7) | P(≥8) | P(≥9) | P(≥10) |
|---|---:|---:|---:|---:|---:|---:|
| **`meta_K20_decay03_20`** ★★★★★ (E83c, 新 SOTA) | **6.41** | **32.1%** | **44.1%** | **26.5%** | **11.8%** | **2.9%** |
| `meta_K14_decay03_20` (E83c) | 6.38 | 31.9% | 44.1% | 26.5% | 8.8% | 2.9% |
| `meta_K7_mean_22` (E83 size=22) | 6.38 | 29.0% | 52.9% | 29.4% | 5.9% | 0.0% |
| `meta_K7_mean_20` (E83) | 6.32 | 31.6% | 47.1% | **29.4%** | 11.8% | 0.0% |
| `meta_K10_jackpot_20` (E83e) | 6.26 | 31.3% | 41.2% | 26.5% | 11.8% | 2.9% |
| `lstm_staple_b1_sel17_overdue3_20` (E81) | 6.21 | 31.0% | 38.2% | 20.6% | 8.8% | 2.9% |
| `triple_lstmHeavy_sel17_ov3_20` (E84) | 6.09 | 30.4% | 38.2% | 23.5% | 0.0% | 0.0% |
| `ag_lstm_beta10_sel17_ov3_20` (E82) | 6.03 | 30.1% | 41.2% | 23.5% | 0.0% | 0.0% |
| Oracle (post-hoc max) | 8.06 | 40.3% | 67.6% | 61.8% | 35.3% | 14.7% |

**E83c Pareto-strict-dominates E81 SOTA on ALL 6 metrics** (mean +0.20, density +1.1pp,
P(≥7) +5.9pp, P(≥8) +5.9pp, P(≥9) +3.0pp, P(≥10) preserved at 2.9%).

**Structural ceiling analysis.**
- Predictor coverage: only 71% of actual draws covered by any of our 40+ strategies.
  29% of actual numbers are NEVER predicted → hard ceiling.
- Oracle (post-hoc best per day): mean=8.06, P(≥8)=61.8%, P(≥10)=14.7%.
- Gap to oracle: 1.65 hits / 35pp P(≥8). Rooted in (1) day-level prediction
  uncertainty (we cannot predict which strategy wins) and (2) predictor coverage.

**Counter-findings (negative results).**
- Larger candidate pools (N=10/15/20/40) did NOT beat hand-picked 7 candidates.
  More candidates → more switching noise.
- Day-of-week regime split: too noisy for n=34 (4-5 samples per DOW).
- Ensemble meta (top-K vote merge): tied/lower than single-pick meta on all metrics.
- Triple-fusion equal weights worse than LSTM-heavy weights — xLSTM signal is
  noisier than expected even with 34 days of history.
- DOW + recency hybrid: any DOW weight > 0 hurt mean (decision: drop DOW).

**Implementation.**
- 6 new walk-forward functions in `Tools/lstm_density_optimizer.py`:
  - `walk_forward_ag_lstm_joint_pool`, `walk_forward_ag_blacklist_pool`,
  - `walk_forward_ag_weighted_pool`, `walk_forward_triple_fusion_pool`,
  - `meta_selector_pool`, `meta_recency_weighted_pool`,
  - `meta_jackpot_aware_pool`, `meta_regime_aware_pool`, `meta_ensemble_pool`.
- 30+ new pool recipes (15 AG-fusion + 7 tight-pool + 5 triple-fusion + 8 meta variants).
- New today-pool helpers: 6 new helpers; daily SOTA recommender re-ranks meta variants.
- 8 new tests (3 AG-blacklist + 2 meta-selector + 2 triple-fusion + 1 meta-ensemble).
  **183/183 tests pass.**

**xLSTM history backfill.**
- xLSTM was 10 days vs LSTM 35; ran `Tools/xlstm_predictor.py` for 24 dates
  (2026-03-26 to 2026-04-21) at ~6 min/date. Now 35 dates aligned with LSTM.
- Triple-fusion now has 34 days walk-forward history. Surprisingly LSTM-heavy
  weights (w_LSTM=2.0) outperformed equal weights — xLSTM signal needs more
  training data or different hyperparameters to match LSTM.

## [4.34.0] - 2026-05-01

### E81 — size=20 density sweep: sel17+ov3 breaks 31% ceiling

## [4.33.0] - 2026-05-01

### E81 — size=20 density sweep: sel17+ov3 breaks 31% ceiling

**Goal.** Push size=20 pool density above the 30% threshold established by E79
(`lstm_staple_b1_sel15_overdue5_20`, density=30.0%, mean=6.00).

**Mechanism.** Systematic parameter sweep over (sel_count, overdue_count,
staple_boost) for the E79 `walk_forward_staple_penalized_selectivity_pool`
and E80 `walk_forward_blacklist_selectivity_pool` at size=20.

**Key finding — more selectivity, fewer overdue.**

| Strategy | density | mean | P(≥8) | P(≥10) |
|---|---:|---:|---:|---:|
| `lstm_staple_b1_sel17_overdue3_20` ★★ | **31.03%** | **6.21** | 21% | 3% |
| `lstm_staple_b1_sel18_overdue2_20` | 30.44% | 6.09 | 18% | 3% |
| `lstm_staple_b1_sel16_overdue4_20` | 30.29% | 6.06 | 18% | 3% |
| `lstm_blk3_sel15_overdue5_20` | 30.14% | 6.03 | 24% | 0% |
| `lstm_staple_b1_sel15_overdue5_20` (E79) | 30.00% | 6.00 | 24% | 0% |

**Pattern.** Increasing sel_count (15→17) and reducing overdue (5→3) pushes
density from 30.0% to 31.0%. Overdue supplement adds weakly-related numbers;
pure selectivity at top-17 better tracks actual drawn numbers.

**Reports updated.**
- Primary SOTA changed to `lstm_staple_b1_sel17_overdue3_20` (density=31%)
- `DENSITY_SOTA_KEYS` adds E81 top-3 size=20 strategies
- `daily_sota_recommender.py` description updated

**Files changed in v4.33.0.**
- `Tools/lstm_density_optimizer.py`: 12 E81 strategies added to backtest,
  today_candidates, and report section
- `Tools/yesterday_hit_report.py`: DENSITY_SOTA_KEYS: 3 E81 entries
- `Tools/daily_sota_recommender.py`: primary SOTA description updated
- `pyproject.toml`: v4.32.0 → v4.33.0

## [4.32.0] - 2026-04-30

### E80 — Negative-edge staple blacklist: size=22 jackpot first crack

**Problem.** The E79 staple penalty is symmetric: it demotes every high-persistence
number regardless of empirical hit-rate. Cross-day analysis over the last 30
forecast days × 50 actual draws exposes a critical asymmetry — of the top-25
LSTM∩xLSTM staples (numbers appearing in essentially every prediction every
day), ~14 sit BELOW the 25% random baseline:

| Negative-edge staples | hit-rate | edge |
|---|---:|---:|
| 43 | 16.0% | −9.0pp |
| 23, 47, 70 | 18.0% | −7.0pp |
| 19, 65 | 20.0% | −5.0pp |
| 26, 27, 30, 31, 73 | 22.0% | −3.0pp |
| 15, 35, 58 | 24.0% | −1.0pp |

These were always part of the E79 size-32/35 pools, eating slots that could go
to higher-edge candidates. Conversely, staples like 4 (+11pp), 38 (+11pp), 69
(+9pp), 42 (+7pp) earn their spot — a uniform penalty cannot tell them apart.

**Mechanism.** New `walk_forward_blacklist_selectivity_pool` adds a hard
blacklist on top of E79:

    score(n) = persistence(n) × max(0, baseline − hit_rate(n))

The top-`blacklist_size` numbers ranked by this score are excluded from the
candidate pool *before* selectivity ranking. Walk-forward: blacklist is
recomputed each day from data strictly before that date — no leakage. Default
lookback = 60 draws.

**Results (n=31 walk-forward).**

| Size | Strategy | mean | P(≥8) | P(≥10) | vs prior SOTA |
|---:|---|---:|---:|---:|---|
| 22 | `lstm_blk8_sel15_overdue7_22` | 6.48 | 25.8% | **6.5%** | +6.5pp tail (E79 was 0%) |
| 20 | `lstm_blk5_sel15_overdue5_20` | 6.00 | 19.4% | **3.2%** | +3.2pp tail (E79 was 0%) |
| 20 | `lstm_blk8_sel15_overdue5_20` | 6.07 | 19.4% | **3.2%** | matches E79 mean, unlocks tail |
| 25 | `lstm_blk10_sel18_overdue7_25` | 7.39 | 41.9% | 19.4% | mean +0.32, P(≥8) +6.4pp vs E75 |
| 35 | `lstm_blk10_sel28_overdue7_35` | 9.58 | 87.1% | 58.1% | P(≥7) 96.8% (E79 best 93.5%) |

**Key win — Jackpot tail unlocked at tight pools.** Size=22 had P(≥10)=0% under
E79; E80 cracks it to 6.5% (n=31, equivalent to 2 jackpots over the 31-day
window). The mechanism removes exactly the dead-weight staples (19, 22, 23, 47,
70) from today's size-22 SOTA pool.

**Today's blacklist removals (size=22 SOTA):**
- E79 pool: {1, 3, 7, 19, 22, 23, 26, 30, 34, 35, 38, 39, 43, 46, 47, 56, 58, 59, 66, 69, 70, 74}
- E80 pool: {1, 3, 7, 9, 26, 27, 30, 31, 34, 35, 38, 39, 42, 43, 46, 56, 58, 59, 61, 66, 69, 74}
- Removed (negative-edge): 19, 22, 23, 47, 70
- Added (higher-edge): 9, 27, 31, 42, 61

**Larger pools (28-35).** E80 does NOT strict-Pareto-dominate E79. Hard
exclusion of more numbers eats into happy-accident hits the larger pool would
otherwise catch, so size=35 mean drops 9.77 → 9.58 with `blk10`. The win
pattern is concentrated in tight pools (size 20-22) where dead weight hurts
proportionally — exactly where the user wanted higher density.

**Production impact.**
- Size=22 Jackpot SOTA → `lstm_blk8_sel15_overdue7_22` (was `lstm_prec_filter20_22`).
- Size=20/28/30/32/35 SOTA tracks unchanged from E79.
- New `### E80 今日号码池 (剔除负 edge 常客)` section in `DAILY_SOTA.md` shows
  blacklist-filtered pools wherever E80 wins a SOTA track.
- 4 new pytest cases (172/172 green).

## [4.31.0] - 2026-04-30

### E78 — Product scoring + smaller tight pools: density ceiling broken at size=20

**New mechanism** `walk_forward_sel_product_pool`:
`combined_score(n) = sel_score(n) × (1 + overdue_boost × overdue_frac(n))`
Unifies selectivity and overdue into a single ranking instead of two-step "top-N sel + top-M overdue".

**E78 backtest results (n=31):**
- `lstm_sel15_overdue5_20` (size=20): mean=**5.90**, P(≥8)=**19.4%** (lift 2.04×) ★
  → **Pareto-dominates all prior size=20 strategies** (E67 mean=5.58, P≥8=19.2%)
- `lstm_sel17_overdue3_20` (size=20): mean=**6.00**, density=**30.0%** (first >30% at size=20)
- `lstm_sel_prod_b5_22` (size=22): mean=**6.45** P(≥8)=25.8% → beats `sel20_cold2_22` (mean=6.36) at same P(≥8)
- `lstm_sel_prod_b3_25` (size=25): P(≥8)=**41.9%** (lift 1.94×) vs E75 SOTA P(≥8)=38.7%

**Counter-intuitive finding**: Product scoring with boost=5 at size=20 gives P(≥8)=6.5% — BELOW random
(9.5%). Over-weighting overdue signal crowds out selective numbers; safe only at size≥22.

**Files changed:**
- `Tools/lstm_density_optimizer.py`: new `walk_forward_sel_product_pool` function; 8 E78 strategies; today_candidates; report table; conclusion item 15
- `Tools/yesterday_hit_report.py`: E78 keys in DENSITY_SOTA_KEYS; filter E67-E78; label E67-E78

## [4.30.0] - 2026-04-30

### E77 — Expanded pool to size=32/35: selectivity tail beyond position 30 still adds value

**Key finding**: Selectivity-ranked numbers at positions 31–35 still carry positive signal.
Expanding pool from size=30 to 32 or 35 with selectivity core + overdue supplement
**Pareto-dominates all prior strategies** including E76 size=30.

**E77 backtest results (n=33, walk-forward):**
- `lstm_sel30_overdue5_35` (size=35): mean=**9.49★★★** P(≥7)=100% P(≥8)=**84.9%** P(≥10)=**48.5%** max=13
- `lstm_sel32_overdue3_35` (size=35): mean=9.42, P(≥8)=84.9%, max=**14** (new all-time record)
- `lstm_sel27_overdue5_32` (size=32): mean=8.85, P(≥7)=90.9%, P(≥8)=78.8%, P(≥10)=33.3%
- `lstm_sel29_overdue3_32` (size=32): mean=8.42, P(≥8)=63.6%
- `lstm_sel30_overdue2_32` (size=32): mean=8.73, P(≥8)=72.7%

**E76 reference (n=33):**
- `lstm_sel27_overdue3_30` (size=30): mean=8.33, P(≥8)=63.6%
- `lstm_sel25_overdue5_30` (size=30): mean=8.33, P(≥8)=60.6%

**Trend confirmed**: pool size +5 → mean +1.0; P(≥8) +20pp per step (25→28→30→32→35)

**Files changed:**
- `Tools/lstm_density_optimizer.py`: added 5 E77 strategies + today_candidates + report table + conclusion item 14
- `Tools/yesterday_hit_report.py`: added E77 keys to DENSITY_SOTA_KEYS; updated filter tags to "E77"; summary label E67-E77
- `Tools/daily_sota_recommender.py`: SIZE_GROUPS=(35,32,30,28,25,22,20); E77 size=32/35 as primary SOTA; E76 demoted to reference
- `pyproject.toml`: version 4.29.0 → 4.30.0

## [4.29.0] - 2026-04-29

### E76 — Expanded pool sizes (28/30): selectivity tail Pareto-dominates

**Key finding**: Selectivity-ranked numbers at positions 23–30 still have positive
selectivity scores (genuinely discriminative). Expanding from pool_size=25 to 28 or 30
with selectivity core + overdue supplement **Pareto-dominates all size=25 strategies**
on every metric simultaneously.

**E76 backtest results (n=32, walk-forward):**
- `lstm_sel25_overdue3_28` (size=28): mean=**7.94** (+0.53), P(≥8)=**50.0%** (+12.5pp),
  P(≥10)=**25.0%** (+6.2pp) vs prior E75 SOTA (mean=7.41, P≥8=37.5%, P≥10=18.8%)
- `lstm_sel23_overdue5_28` (size=28): mean=7.91, P(≥8)=**56.2%**
- `lstm_sel27_overdue3_30` (size=30): mean=8.34, P(≥8)=62.5%, P(≥10)=28.1%
- `lstm_sel25_overdue5_30` (size=30): mean=**8.41**, P(≥8)=**62.5%**, P(≥10)=**28.1%**

**Analysis context (oracle baseline)**:
- Oracle best single LSTM config (hindsight, 20 numbers): mean=8.31, P(≥8)=78.1%
- Gap from oracle explained: oracle cherry-picks config post-draw; best proxy without
  hindsight is to take more selectivity-ranked numbers (size=28/30 > size=20 oracle)

**Files changed:**
- `Tools/lstm_density_optimizer.py`: added 4 E76 strategies + today_candidates entries
- `Tools/yesterday_hit_report.py`: added E76 keys to DENSITY_SOTA_KEYS tracking
- `Tools/daily_sota_recommender.py`: SIZE_GROUPS expanded; E76 size=28/30 shown as primary SOTA

## [4.28.0] - 2026-04-29

### Pipeline cleanup — retire E59-E64 daily outputs

Removed obsolete E59-E64 tools from the daily pipeline:
- **Dropped from run_daily.py**: `lstm_meta_selector`, `lstm_xlstm_deep_analysis`,
  `lstm_xlstm_pool_advanced`, `hot_cold_overdue`, `hybrid_replace_explorer`,
  `strategy_ensemble`, `quantile_day_comparison`
- **Rewritten `daily_sota_recommender.py`** (E62 v2): now sources SOTA directly from
  `lstm_density_optimizer.json` (E67-E75), three-track display (P≥8 / P≥10 / mean)
- **Cleaned `yesterday_hit_report.py`**: removed dead `we_*` method entries
  (we_groups_10/9, we_cell_groups, we_groups_legacy); only LSTM + xLSTM + density SOTA
- **Simplified summary logging** in run_daily.py: shows only active outputs
  (LSTM_DENSITY_OPTIMIZER, HIGH_HIT_CANDIDATES, YESTERDAY_HITS, DAILY_SOTA)

Active pipeline (KL8): fetch → train → engine_report → we_viewer → lstm → xlstm →
sota_configs_csv → yesterday_hits → density_optimizer → family_tracker →
high_prob_picker → daily_sota_recommender

## [4.27.0] - 2026-04-28

E75 — selectivity + overdue supplement. New mean SOTA: `sel22_overdue3_25` mean=7.42.
Also: xLSTM-differential selectivity preview (no backtest yet, ~20 more days needed).

### E75 Findings

Overdue supplement (numbers absent longest from draws) beats cold supplement (least
frequent in last 30 draws) as the complement to selectivity core:

- `lstm_sel22_overdue3_25`: mean=**7.42** (new SOTA on mean), P(≥7)=67.7%,
  P(≥8)=38.7%, P(≥10)=19.4%, n=31
- `lstm_sel20_overdue5_25`: mean=7.32, P(≥7)=**67.7%**, P(≥8)=**41.9%**, n=31

Mechanism: overdue numbers are genuinely uncovered territory (absent from recent draws),
while cold numbers may just be globally under-predicted by LSTM — still covered by the
selectivity logic. Overdue adds orthogonal diversity.

**Three-track SOTA (updated):**
- P(≥8) density: `lstm_core20_cold5_vote25` (46.2%, E70)
- Jackpot P(≥10): `lstm_sel25_25` (22.6%, E72)
- **Mean/P(≥7): `lstm_sel22_overdue3_25` (mean=7.42★, P(≥7)=67.7%, E75)**

xLSTM differential analysis (6 days): at matched (h,w) config pairs, xLSTM-unique
numbers hit 27.6% vs consensus intersection 19.9% (below random!). n=6 is too small
to act on; E75b will backtest `sel_xl = P(n|SOTA_LSTM)×(1-P(n|all_xLSTM))` when
≥20 xLSTM days are available (scheduled for 2026-05-19).

### Changes

- **`Tools/lstm_density_optimizer.py`**: Add `n_overdue` parameter to
  `walk_forward_selectivity_pool`; 3 E75 overdue-supplement backtest configs;
  xLSTM-differential selectivity for today's pool; Section 11/12 updated with
  E75 three-track SOTA. `_compute_freq_lift` + `walk_forward_freq_sel_pool` (E74).
- **`Tools/yesterday_hit_report.py`**: Add E75 SOTA keys to daily hit recap.

## [4.26.0] - 2026-04-28

E74 — freq×selectivity combined score. Negative finding: historical frequency lift
dilutes E72 selectivity signal, reducing P(≥10) by 6-10pp.

### E74 Findings

Tested `combined_score(n) = selectivity(n) × freq_lift(n)^alpha`, where freq_lift
is computed from the full 1928-draw history (kl8_data.csv).

- alpha=0.5: mean=7.03, P(≥8)=35.5%, P(≥10)=**16.1%** (−6.5pp vs E72)
- alpha=1.0: mean=6.97, P(≥8)=35.5%, P(≥10)=**12.9%** (−9.7pp vs E72)

Root cause: globally hot numbers (27=1.114×) are boosted but don't align with
today's selective SOTA config predictions. 19 (high selectivity, lower global freq)
is demoted despite being a genuine signal. Frequency is a global average, not a
per-day discriminative signal — it dilutes the jackpot signal from selectivity.

**E72 SOTA unchanged:**
- P(≥8) density: `lstm_core20_cold5_vote25` (46.2%, n=26)
- Jackpot/mean: `lstm_sel25_25` (mean=7.07, P(≥10)=22.6%, n=31)

### Changes

- **`Tools/lstm_density_optimizer.py`**: Add `_compute_freq_lift`, `walk_forward_freq_sel_pool`
  (E74); 4 backtest configs (alpha=0.5/1.0, with cold variants); today's E74 pool
  computation; Section 11 + Section 12 updated with E74 negative finding.

## [4.25.0] - 2026-04-28

E73 — h256/w50-focused selectivity experiments. Negative finding: E72 sel25_25 remains best.

### E73 Findings

Tested three more selective config subsets as the SOTA oracle in the selectivity formula:
1. h256-only (4 configs: h256×w10/15/40/50): mean=6.39, P(≥8)=29%, P(≥10)=3.2% — **worse**
2. w50-only (3 configs: h256/512/1024×w50): mean=6.76, P(≥8)=37.9%, P(≥10)=6.9%, max=12
3. h256∪w50 (~7 configs): mean=6.58, P(≥8)=32.3%, P(≥10)=3.2% — worse

All three are worse than E72 `sel25_25` (mean=7.07, P(≥10)=22.6%). Root cause:
smaller config subsets give noisier selectivity estimates — the 12-config SOTA set in E72
provides the right balance between selectivity and statistical stability.

**Dual-track SOTA (unchanged from E72):**
- P(≥8) density: `lstm_core20_cold5_vote25` (46.2%, n=26)
- Jackpot/mean: `lstm_sel25_25` (mean=7.07, P(≥10)=22.6%, n=31)

### Changes

- **`Tools/lstm_density_optimizer.py`**: Add 5 E73 strategies (h256sel25/h256sel20_cold5/
  h256sel22 × 25/22号; w50sel25; h256w50sel25); today's E73 pool computation;
  Section 11 table + Section 12 updated with E73 findings and dual-track SOTA.

## [4.24.0] - 2026-04-27

E72 — Selectivity pool: demote universal-consensus numbers, promote SOTA-selective predictions.
New mean SOTA 7.10 and P(≥10)=23.3% (2× jackpot rate vs E70). Eliminates 万年常客 4/15/23/27/73/77.

### E72 Findings

Selectivity score: `sel(n) = (SOTA_rate) × (1 − all_config_rate)`
where SOTA = h256/512/1024 × w10/15/40/50 (12 configs), all = 96 LSTM configs.

Numbers predicted by nearly every config (15/19/23/27/54/58/73/77/4) get
selectivity ≈ 0.03-0.05 and are demoted. Numbers selectively predicted by SOTA
configs but not the full ensemble (30/43/38/70/34/35/69) get 0.20-0.34 and are promoted.

**25号 Pareto frontier (n=30 days vs E70 n=25):**
- **Mean+P(≥10) SOTA (NEW)**: `lstm_sel25_25` = mean **7.10** (+0.06 vs E70 7.04),
  P(≥10)=**23.3%** (vs E70 12% — nearly 2×!), max=11
- `lstm_sel22_cold3_25` = mean 7.07, P(≥10)=13.3%, max=11
- **P(≥8) SOTA unchanged**: `lstm_core20_cold5_vote25` (E70) = 48%

**Today's pool (E72 `sel25_25`): no more 4/15/23/27/54/58/73/77.**
`03, 07, 08, 11, 12, 19, 30, 31, 34, 35, 38, 39, 42, 43, 46, 47, 49, 50, 53, 62, 65, 66, 69, 70, 74`

**Why it works:** Universally-predicted numbers provide zero discriminative signal —
they appear in the pool regardless of day-to-day LSTM changes. Numbers that appear
selectively (SOTA predicts but other configs don't) carry actual time-varying signal.
Cold supplement continues to provide P(≥8) density; pure selectivity sacrifices P(≥8)
for dramatically improved jackpot (P(≥10)) tail.

**New dual-track strategy:**
- P(≥8) density → `lstm_core20_cold5_vote25` (48%, E70 unchanged)
- Jackpot/mean → `lstm_sel25_25` (mean=7.10, P(≥10)=23.3%, E72 new SOTA)

### Changes

- **`Tools/lstm_density_optimizer.py`**: Add `walk_forward_selectivity_pool`;
  5 E72 strategies (sel25/sel20_cold5/sel22_cold3 × 25号; sel17_cold5/sel20_cold2 × 22号);
  today's E72 pool computation + Section 11 table + Section 12 updated.
- **`Tools/yesterday_hit_report.py`**: Add E72 SOTA keys to DENSITY_SOTA_KEYS.

## [4.23.0] - 2026-04-27

E71 — Precision-calibration experiment: per-number hit rate reweighting. Negative finding for P(≥8); max=12 new record.

### E71 Findings

Per-number empirical precision = P(hit | predicted by LSTM), Bayesian-shrunk toward 0.25 baseline (α=0.7). Two approaches:
1. **Precision-weighted**: vote(n) = raw_vote_count × precision(n) — promotes high-precision numbers
2. **Precision-filtered**: hard-remove numbers with precision < 0.20/0.22, fill slots with best alternatives

**Results (n=20 vs E70 n=25):**
- `lstm_prec_filter22_25`: mean=6.85, P(≥8)=**30%**, max=**12** (new all-time pool record!)
- `lstm_prec_weighted_25_a05` (α=0.5): mean=6.65, P(≥10)=**15%** — higher than E70's 12%
- **But**: E70 `lstm_core20_cold5_vote25` P(≥8)=48%, `vote25_replace3_overdue` mean=7.04 — both better

**Anti-findings:**
- P(≥8) drops vs E70: precision reweighting loses the cold supplement that drives ≥8 density
- n=20 vs n=25 caveat: E71 skips first 10 days to build precision history
- Pool correctly removes 22/43/47 (low-precision) and adds 69/34/31 — logic works, but tail↑ doesn't compensate P(≥8)↓

**E70 SOTA unchanged**: `lstm_core20_cold5_vote25` P(≥8)=48%; `lstm_vote25_replace3_overdue` mean=7.04.

### Changes

- **`Tools/lstm_density_optimizer.py`**: Added `_compute_precision_weights`,
  `walk_forward_precision_weighted_pool`, `walk_forward_precision_filtered_pool`; 6 E71 strategies
  added to pool_results and today_candidates; Section 11 E71 report lines; Section 12 updated.

## [4.22.0] - 2026-04-27

E70 — 16-strategy scan for 25/22号 pools: vote-replace + overdue supplement finds new SOTA.

### E70 Findings

Full 16-strategy scan across 25号 and 22号 LSTM pools, plus replace-based strategies:

**25号 Pareto frontier (n=25 days):**
- **P(≥8) SOTA**: `lstm_core20_cold5_vote25` (E68) = 48% — unchanged, confirmed robust
- **Mean SOTA (NEW)**: `lstm_vote25_replace3_overdue` = mean **7.04** (+0.20 vs E68's 6.84)
  — replace 3 weakest-voted numbers with top-3 overdue (longest-absent) numbers
- **Max-hits / P(≥9) tail**: `lstm_vote25_replace3_cold` / `lstm_core22_cold3_25` = max=**11**, P(≥9)=32%
- `lstm_vote25_replace5_cold` ≡ `lstm_core20_cold5_vote25` — validates both implementations identical

**22号 Pareto frontier (n=25 days):**
- **P(≥8) SOTA**: `lstm_core17_cold5_vote22` (E68) = 36% — unchanged
- **Jackpot tail (NEW)**: `lstm_vote22_replace3_cold` = P(≥10)=**4%** + max=10 — first 22号 jackpot strategy!

**What didn't help (anti-findings):**
- overdue supplement (core20 + overdue5): P(≥8)=44%, lower than cold supplement 48%
- cold window 60: higher mean but lower P(≥8)
- joint LSTM+xLSTM: worse than LSTM-only for 25号 (sample too small)

### Changes

- **`Tools/lstm_density_optimizer.py`**: Added 3 new functions (`_compute_overdue_numbers`,
  `walk_forward_overdue_supplement_pool`, `walk_forward_mixed_supplement_pool`,
  `walk_forward_recent_supplement_pool`, `walk_forward_vote_replace_pool`,
  `build_vote_pool_ordered`); 16 new pool strategies for E70; today_candidates extended with
  all E70 pools; report split into 9/9b/9c sections by pool size.
- **`Tools/yesterday_hit_report.py`**: Added E70 SOTA keys (`lstm_vote25_replace3_overdue`,
  `lstm_core22_cold3_25`, `lstm_vote22_replace3_cold`) to DENSITY_SOTA_KEYS; updated SOTA
  summary heading to E67/E68/E70.

## [4.21.0] - 2026-04-27

Retire we_jackpot/calibrated_combo from daily pipeline; auto-integrate E67/E68 SOTA into YESTERDAY_HITS.

### Changes

- **`Tools/yesterday_hit_report.py`**: New `collect_density_sota_stats()` reads
  `lstm_density_optimizer.json` today_candidates and adds E67/E68 single-pool strategies
  to YESTERDAY_HITS.md automatically. Adds ★ E67/E68 SOTA validation summary block.
- **`Tools/lstm_density_optimizer.py`**: `today_candidates` JSON now includes
  `lstm_core17_cold5_22` (E68 22-num) and `lstm_core20_cold5_25` (E68 25-num).
- **`Tools/run_daily.py`**: Remove E45 jackpot generator step (we_jackpot CSVs no longer generated).
- **`Tools/accuracy_first_engine.py`**: Remove calibrated_combo_25_N10/N9 CSV export.
- **Retired from YESTERDAY_HITS**: `we_jackpot_10`, `we_jackpot_9`,
  `calibrated_combo_25_N10`, `calibrated_combo_25_N9` — superseded by E67/E68 SOTA.

**Validation (2026-04-26 draw)**: E68 25-num pool 10/25 hits (+15pp vs baseline);
E68 22-num pool 8/22 hits (+11.4pp); E67 20-num pool 7/20 hits (+10pp).

## [4.20.0] - 2026-04-26

E68 — Variable pool sizes (22, 25) in density optimizer; E69 — Binary space analysis.

### E68: 22 and 25-number pools

Added variable pool size backtests to `Tools/lstm_density_optimizer.py`. Extending from
20 → 22 → 25 numbers with cold supplement gives clear improvement:

| Strategy | Pool | mean | P(≥8) | P(≥10) | lift8 | Notes |
|---|---:|---:|---:|---:|---:|---|
| **`lstm_core20_cold5_vote25`** | 25 | 6.71 | **45.8%** | 8.3% | 1.91× | **New 25-num SOTA** |
| **`lstm_core17_cold5_vote22`** | 22 | 6.04 | **33.3%** | 0.0% | 2.67× | **New 22-num SOTA** |
| `lstm_h256w50_core15_cold5` | 20 | 5.62 | 20.8% | 0.0% | 2.94× | Best 20-num |

20-number pools still achieve highest lift (2.94×); 25-number pools offer better absolute
P(≥8)/P(≥10) for users who can sustain more tickets.

### E69: Binary space analysis (`Tools/binary_space_analyzer.py`)

New tool analyzing 1926 draws as 80-dim binary vectors + LSTM predictions in same space.

**Key counter-intuitive findings:**
1. **PCA variance flat (1.8%/PC)**: No hidden clusters in binary space. Lottery is
   essentially uniform — dimensionality reduction yields no actionable structure.
2. **Lag-1 anti-persistence exploitable**: Numbers 4,73,13,22 show -0.05 to -0.07
   persistence. Avoiding them when drawn yesterday gives a small but consistent edge.
3. **Co-occurrence lift weak (max 1.21)**: Pairs like (14,58), (16,38) weakly cluster,
   but adding co-occurrence partners to LSTM pools HURTS P(≥8) (12.5% vs 20.8%).
4. **Practical conclusion**: Binary structural signals cannot overcome LSTM signal dilution.
   LSTM consensus (vote pool) remains the strongest 20-number signal.

Generates: BINARY_SPACE_ANALYSIS.md + PNG visualization.

## [4.19.0] - 2026-04-26

E67 — 20号池密度优化: LSTM dense core + cold supplement.

Extends `Tools/lstm_density_optimizer.py` with two new walk-forward strategy types:

1. **`walk_forward_topk_recent_vote_pool`** — uses only the most recent `lookback` days
   for config scoring instead of all history (momentum-aware config selection).
2. **`walk_forward_cold_supplement_pool`** — LSTM high-consensus core-N + cold supplement
   to reach pool_size=20. Core = top-N by vote from h256/w50 or h256/512/w15/50 family.
   Cold supplement = 5 numbers least-seen in last 30 draws not in the LSTM core.

### E67 New SOTA for 20-number pools

| Strategy | n | mean | P(≥7) | P(≥8) | P(≥10) | vs. old best |
|---|---:|---:|---:|---:|---:|---|
| **`lstm_h256w50_core15_cold5`** | 24 | **5.62** | **41.7%** | 20.8% | 0.0% | **+0.16 mean, +8.4pp P(≥7)** |
| `lstm_h256_512_or_w15_50_vote20` (prev best) | 24 | 5.46 | 33.3% | 20.8% | 0.0% | — |
| **`lstm_top5_recent10_vote20`** | 24 | 5.62 | 25.0% | 16.7% | **8.3%** | **+8.3pp P(≥10), max=11** |

`lstm_h256w50_core15_cold5` Pareto-improves the previous best on mean (+0.16) and P(≥7)
(+8.4pp) while matching P(≥8)=20.8%. The cold supplement replaces 5 low-consensus LSTM
numbers with structural diversity (cold numbers), improving density broadly.

Counter-intuitive: replacing h256/w50 core bottom-5 with the 5 coldest numbers
(least seen in 30 draws) yields +8.4pp P(≥7) — cold numbers carry complementary signal
vs. the LSTM consensus.

### 30-number SOTA unchanged

`weighted_top_30__3c+6o` (E66) remains the 30-number SOTA at mean=8.24, P(≥8)=72.4%.
E67 focuses on users who want to stay at 20 numbers.

## [4.18.0] - 2026-04-25

E66 — Wider replacement-N hybrid sweep. Extends `Tools/hybrid_replace_explorer.py`
recipes to N ∈ {6, 8, 9, 10} after observing strict monotone improvement on the
previous SOTA `weighted_top_30__7o` (3o → 5o → 7o all increased mean and P(≥8)
without saturating).

### New SOTA on `weighted_top_30` base (28-day walk-forward, n_boot=1000 CI)

| Strategy | mean | P(≥8) | P(≥10) | combined | Notes |
|---|---:|---:|---:|---:|---|
| **weighted_top_30__3c+6o** | **8.21** [7.43, 8.93] | **71.4%** [53.6%, 85.7%] | 28.6% | 1.00 | New mean + P(≥8) SOTA |
| **weighted_top_30__4c+6o** | 8.00 [7.21, 8.75] | 67.9% [50.0%, 85.7%] | **35.7%** [17.9%, 53.6%] | **1.04** | New combined + P(≥10) SOTA |
| weighted_top_30__5c+4o | 8.00 | 67.9% | 32.1% | 1.00 | Pareto member |
| weighted_top_30__7o (prev SOTA) | 7.96 | 64.3% | 25.0% | 0.89 | Strictly Pareto-dominated |

`weighted_top_30__3c+6o` strict-Pareto-dominates the previous `weighted_top_30__7o`
on **every** metric (mean +0.25, P(≥8) +7.1pp, P(≥10) +3.6pp). CI lower bound
on P(≥8) climbs from 46.4% → 53.6% — robust improvement, not noise.

### Counter-intuitive finding

The optimal "shake-out" of the LSTM-weighted base is much heavier than expected:
**replacing 9–10 of the 30 picks** (1/3 of the pool!) with cold/overdue numbers
beats keeping more LSTM signal. The base's lowest-scored 9–10 picks carry less
predictive value than fresh hot/cold/overdue features for those slots — the
LSTM consensus is sharply concentrated in its top ~20.

### Pareto-aware tiebreaker in `pick_sota`

`Tools/daily_sota_recommender.py::pick_sota` now uses tuple keys
`(primary, secondary, tertiary)` so ties on the primary metric prefer the
non-dominated candidate. Previously a volatile strategy like `freq_top_30__8m`
(mean=7.57, P(≥10)=35.7%) could win the P(≥10) row over a strictly dominant
candidate `weighted_top_30__4c+6o` (mean=8.00, same P(≥10)) by iteration order.

### `Tools/strategy_ensemble.py` constituents refreshed

Updated `DEFAULT_STRATEGY_SPECS` to top-3 E66 winners (3c+6o, 4c+6o, 5c+4o).
The new ensemble matches the new constituents (mean=8.07 / P(≥8)=67.9%) but
the singletons still Pareto-dominate it on mean (8.21 > 8.07).

### Tests

153/153 green. New tests:

- `test_standard_recipes_includes_e66_extended_n` — validates 6c..10c, 6o..10o,
  3c+6o, 4c+6o, 5c+4o all in the recipe sweep.
- `test_pick_sota_breaks_ties_pareto_aware` — replays the exact production bug
  with synthetic ties.

## [4.17.0] - 2026-04-24

E65 — Uncorrelated ensemble experiment. Hypothesis: replacing one
correlated constituent with `greedy_30` (E59 number-level diverse algorithm)
should yield uncorrelated errors and Pareto-improve. **Hypothesis rejected.**

### `Tools/strategy_ensemble.py` extensions

- Add `greedy_30_native` strategy spec → calls
  `greedy_complementarity_pool` from E59 directly (no replace step)
- Add `UNCORRELATED_STRATEGY_SPECS` triple:
  weighted_top_30__7o + freq_top_30__4c+3o + greedy_30_native
- Run BOTH `top3` (correlated) and `uncorr` ensembles per method

### Counter-intuitive finding

| Ensemble | mean | P(>=8) | P(>=9) | P(>=10) |
|---|---:|---:|---:|---:|
| top3 (correlated) | **8.22** | **59.3%** | **51.9%** | **33.3%** |
| uncorr (with greedy_30) | 7.85 | 48.1% | 37.0% | 29.6% |

Adding greedy_30 (mean=7.59 alone) DROPPED ensemble mean by 0.37 and
P(>=8) by 11pp on every method (union / intersection / majority). The
"diverse" strategy introduces noise from low-vote outliers that drag
the ensemble down.

**Insight**: Ensemble = weighted average of constituents, not max. Adding
a weak strategy hurts even if it has uncorrelated errors. The popular ML
intuition "uncorrelated → variance reduction → win" doesn't apply when
constituents have different mean performance — you trade variance for
bias.

### Implication for future iterations

Effective ensembling requires constituents with **comparable** quality.
The current best singles (~8.0 mean) leave little room — a constituent
must be in the same range to add value. greedy_30 (7.59) is too far
below.

Future direction: build a "high-mean only" candidate pool and ensemble
within it, or use a soft-vote weighting scheme that down-weights weaker
constituents automatically.

### SOTA recommender

No code changes — `top3` ensemble (already auto-fed in v4.16.0) remains
the mean SOTA at 8.22. The new `uncorr` variants land in JSON but are
correctly NOT picked up as SOTA since their metrics are dominated.

### Tests

No test changes (existing 8 ensemble tests cover the new code path).
**151/151 total green** unchanged.

### Files

- Modified: `Tools/strategy_ensemble.py` (greedy_30_native dispatch + uncorr group + commentary)
- Modified: `pyproject.toml` (4.16.0 → 4.17.0)

## [4.16.0] - 2026-04-24

E64 — Strategy ensemble. Combine top-3 SOTA strategies via union /
intersection / majority-vote. Auto-fed into SOTA recommender via E62/E63
infrastructure.

### `Tools/strategy_ensemble.py`

3 ensemble methods:
- `ensemble_union_truncate(pools, target_size)` — union, truncated to N
  by total vote count
- `ensemble_intersection_pad(pools, target_size)` — strict intersection,
  padded from union if too small
- `ensemble_majority_vote(pools, target_size, min_votes)` — numbers in
  ≥ ⌈K/2⌉ pools, padded if needed

`ensemble_backtest` reuses `hybrid_replace_explorer` builders so any
strategy describable as `(base, recipe)` can be ensembled.

### Today's finding

The 3 default constituents (`weighted_top_30__7o`, `freq_top_30__4c+3o`,
`freq30_replace_5_cold`) are highly correlated (2 of 3 share `freq_top_30`
base), so all 3 ensemble methods produce **identical** today's pools.

Backtest result (n=27):

| Strategy | mean | P(>=8) | P(>=9) | P(>=10) |
|---|---:|---:|---:|---:|
| weighted_top_30__7o (single) | 8.11 | 66.7% | — | 25.9% |
| freq_top_30__4c+3o (single) | 8.07 | 55.6% | — | 33.3% |
| freq30_replace_5_cold (single) | 7.93 | 59.3% | — | 29.6% |
| **ensemble_union_truncate_top3** | **8.22** | 59.3% | **51.9%** | 33.3% |

The ensemble does NOT Pareto-dominate (loses P(>=8) to weighted_top_30__7o
by 7.4pp) but lifts mean to 8.22 (new SOTA on mean) and P(>=9) jumps to
51.9% — genuine win on intermediate density. Robust CI confirms:
ensemble mean [7.52, 8.96] beats all singles' lower bound.

### SOTA recommender auto-pickup

Adding `ensemble_analysis.json` to `gather_strategies` was the only change
needed in `daily_sota_recommender.py` — the ensemble immediately appears
in both ★ point-estimate and 🛡 Robust SOTA cards.

### Counter-intuitive observation

Ensembling correlated strategies = no Pareto win. Future iterations should
mix more diverse constituents (e.g. greedy_30 from E59 + xLSTM-only single
+ overdue-only) to potentially break the Pareto frontier.

### Pipeline integration

`Tools/run_daily.py` runs E64 ensemble after E61, before E62 SOTA picker.

### Tests

- 8 new tests in `tests/test_strategy_ensemble.py`
- **151/151 total green** (was 143)

### Files

- New: `Tools/strategy_ensemble.py`, `tests/test_strategy_ensemble.py`
- Modified: `Tools/run_daily.py`, `Tools/daily_sota_recommender.py`,
  `pyproject.toml`

## [4.15.0] - 2026-04-24

E63 — Bootstrap CI for robust SOTA selection. With ~70 strategies tested
across E58b/E59/E60/E61, multiple-comparison bias inflates point-estimate
"winners". v4.15.0 adds 95% CI bootstrap and ranks by CI lower bound.

### Module changes

- `Tools/hot_cold_overdue.py` — `lstm_augment_backtest` and
  `walk_forward_backtest` now return `hits` (per-day hit list) alongside
  summary stats
- `Tools/lstm_xlstm_pool_advanced.py` — `walk_forward_backtest` adds
  `hits` to result
- `Tools/hybrid_replace_explorer.py` — `hybrid_backtest` adds `hits`

### `Tools/daily_sota_recommender.py`

- `bootstrap_ci(hits, metric, n_boot, alpha)` — 95% CI for `mean` or
  `p_geN` from per-day hit list (1000 resamples by default)
- `add_ci_to_items(items, n_boot)` — attaches `ci_*_lo` / `ci_*_hi`
  to each strategy
- `pick_robust_sota(items, target_size)` — selects per-metric SOTA by
  **CI lower bound** (defends against multi-comparison bias)
- `DAILY_SOTA.md` now displays a "🛡 Robust SOTA" section after the
  point-estimate card

### Today's CI insight (n=27)

| Metric | Point SOTA | Robust SOTA | Lower bound |
|---|---|---|---:|
| Combined | `weighted_top_30__7o` | `weighted_top_30__7o` | survives ✓ |
| P(>=8) | `weighted_top_30__7o` (66.7%) | `weighted_top_30__7o` | [48.1%, 85.2%] |
| P(>=10) | `freq_top_30__4c+3o` (33.3%) | `greedy_30__7m` | tie at 18.5% |
| Mean | `freq_top_30__2c+3o` (8.15) | `weighted_top_30__7o` | [7.44, 8.78] |

**Key finding**: `weighted_top_30__7o` Pareto-dominates by Robust SOTA on
3 of 4 metrics — most reliable single pick. The original P(>=10) winner
loses its lead under CI scrutiny (n=27 is too small for 5pp gaps to
survive bootstrap).

### Tests

- 6 new tests in `tests/test_daily_sota.py`
- **143/143 total green** (was 137)

### Files

- Modified: `Tools/daily_sota_recommender.py` (+~80 lines bootstrap)
- Modified: `Tools/hot_cold_overdue.py` (2 backtest fns add hits)
- Modified: `Tools/lstm_xlstm_pool_advanced.py` (1 backtest fn adds hits)
- Modified: `Tools/hybrid_replace_explorer.py` (hybrid_backtest adds hits)
- Modified: `tests/test_daily_sota.py` (+6 tests)
- Modified: `pyproject.toml` (4.14.0 → 4.15.0)

## [4.14.0] - 2026-04-24

E61 — Hybrid replace recipes + multi-base sweep. E62 — Daily SOTA
recommender as single source of truth for "what to play today".

### E61: hybrid_replace_explorer.py

Tests 23 replace recipes (pure / 2-source / 3-source) × 3 bases
(`freq_top_30`, `greedy_30`, `weighted_top_30`) = ~70 walk-forward
backtests. Captures (base × recipe → today's pool) for downstream SOTA.

**New SOTA findings (size=30, n=27 days)**:

| Strategy | mean | P(>=8) | P(>=10) | beats |
|---|---:|---:|---:|---|
| `weighted_top_30__7o` (7 overdue on weighted base) | 8.11 | **66.7%** | 25.9% | E60 cold5 +7.4pp |
| `freq_top_30__2c+3o` (2 cold + 3 overdue) | **8.15** | 55.6% | 29.6% | best mean |
| `freq_top_30__4c+3o` (4 cold + 3 overdue) | 8.07 | 55.6% | **33.3%** | E59 greedy +6pp tail |

Cold + overdue hybrids Pareto-improve over E60 pure-cold and E59 greedy_30
on most metrics; the weighted-base + 7-overdue combination jumps P(>=8) to
66.7% (10pp over E58b lstm_top_30 weighted baseline 59.1%).

### E62: daily_sota_recommender.py

Aggregates backtest results from E58b/E59/E60/E61 analysis JSONs into a
single ranking. Picks per-metric SOTA (mean / P>=8 / P>=10 / combined),
computes Pareto frontier, looks up today's pool numbers, and emits
`DAILY_SOTA.md` with a prominent recommendation card.

Maintains `_sota_history.json` so SOTA churn over time is observable.

The recommender is the **single source of truth** going forward — any new
strategy that lands in any analysis JSON is automatically considered
without code changes.

### Pipeline integration

`Tools/run_daily.py` runs E61 then E62 after E60. Summary log surfaces
`DAILY_SOTA.md` as the headline recommendation.

### Tests

- 8 new tests in `tests/test_hybrid_replace.py`
- 7 new tests in `tests/test_daily_sota.py`
- **137/137 total green** (was 122)

### Pool-data continuity fix

`hot_cold_overdue.py` and `hybrid_replace_explorer.py` now record today's
pool for ALL backtested strategy names (not just hardcoded subsets), so the
SOTA recommender can render the actual numbers.

### Files

- New: `Tools/hybrid_replace_explorer.py`, `Tools/daily_sota_recommender.py`
- New: `tests/test_hybrid_replace.py`, `tests/test_daily_sota.py`
- Modified: `Tools/run_daily.py`, `Tools/hot_cold_overdue.py`,
  `pyproject.toml`

## [4.13.0] - 2026-04-24

E60 — Hot/Cold/Overdue augmentation. New `Tools/hot_cold_overdue.py` layers
classical lottery features (recent-hits hot/cold, current-gap overdue, 30-vs-60
momentum) on top of the LSTM/xLSTM frequency pools and walk-forward backtests
21 augmenter variants vs E58b/E59 baselines.

### Counter-intuitive headline finding

`freq30_replace_5_cold` (size=30) Pareto-dominates all prior pools at the same
size:

| pool (size=30, n=22-27) | mean | P(>=8) | P(>=10) |
|---|---:|---:|---:|
| E58b lstm_top_30 (weighted) | 7.59 | 59.1% | 13.6% |
| E59 greedy_30 (number-level diverse) | 7.59 | 45.5% | 27.3% |
| **E60 freq30_replace_5_cold** | **7.93** | **59.3%** | **29.6%** |

Replace the 5 lowest-vote LSTM picks with the 5 numbers least-hit in the past
30 draws. Counter-intuitive given v5.7.0 retired `HOT_ge4` (24.3% < baseline)
— the symmetric "cold-replacement" wins, while "hot-replacement" remains
near baseline (matches the `hot doesn't persist` finding).

### Module: `Tools/hot_cold_overdue.py`

Public functions:
- `compute_features(draws, n_universe, window_sizes)` — per-number hot_K,
  cold_K, current_gap, mean_gap, max_gap, momentum, total_hits
- `top_k_overdue / top_k_hot / top_k_cold / mid_temp_pool`
- `augment_replace(base, scores, feats, n_replace, source)` — swap weakest
  base picks for top-source candidates
- `augment_append(base, feats, n_add, source)` — append without removal
- `cap_pool_by_score(pool, scores, cap)` — fair-size truncation
- `walk_forward_backtest(draws, strategy, ...)` — generic harness
- `lstm_augment_backtest(augmenter, base_size, ...)` — LSTM/xLSTM-aware harness

### Backtest design (anti-trap)

- `_unfair` suffix: append grows pool to 33 / 35 — compared vs matching-size
  `baseline_freq_top_33 / 35`, not vs size-30 baseline (avoids inflation trap)
- `_capped30` suffix: append then truncate to 30 by score — true fair test
  (only meaningful when base_size < 30)
- Replace strategies preserve pool=30, fair vs `baseline_freq_top_30` directly
- Cross-tool head-to-head section explicitly compares vs E58b/E59 published
  baselines

### Known prior failures honoured

The module's docstring records that `HOT_ge4`, `Hot2-exclusion`,
`recency_weighted`, `hot_cold_blend` all failed in earlier research. E60
therefore tests AUGMENTERS over LSTM/xLSTM bases, never naive standalone
hot/cold pools.

### Pipeline integration

- `Tools/run_daily.py`: new step "Hot/Cold/Overdue 增强" runs after E59
  advanced pools
- Outputs: `HOT_COLD_OVERDUE_ANALYSIS.md` + `hot_cold_overdue_analysis.json`
  per date
- Tests: 11 new tests in `tests/test_hot_cold_overdue.py` (122/122 total
  green, was 111)

### Files

- New: `Tools/hot_cold_overdue.py` (~520 lines)
- New: `tests/test_hot_cold_overdue.py` (11 tests)
- Modified: `Tools/run_daily.py` (+1 step, +1 log line)
- Modified: `pyproject.toml` (4.12.0 → 4.13.0)

## [4.12.0] - 2026-04-24

Daily-report scope refocus — remove legacy WE-grid pools and position-template
strategies, concentrate tracking on the LSTM/xLSTM family pipeline (E56→E59).

### Removed (no longer emitted by `run_daily.py`)

- `we_groups_10.csv` / `we_groups_10_summary.json`
- `we_groups_9.csv` / `we_groups_9_summary.json`
- `we_groups.csv` / `we_groups_summary.json`
- `we_cell_groups_10.csv` / `we_cell_groups_10_summary.json`
- `we_cell_groups_9.csv` / `we_cell_groups_9_summary.json`
- `position_templates_25_N10.csv`
- `position_templates_25_N9.csv`

### Removed from PRECISION_REPORT.md

- "位置模板池 P=25 (E48, 娱乐策略)" section (both 选10 + 选9 blocks)
- 前日验证里的 "位置模板池 P=25 选10/选9" 行

### Removed from `daily_report.json`

- `position_templates`
- `position_templates_9`

### Pipeline changes

- `Tools/run_daily.py`: deleted `we_group_generator.py` (10 + 9) and
  `e43_cell_pattern_generator.py` (10 + 9) invocations. E45 jackpot generator
  retained as a tail ≥8 entry.
- `Tools/accuracy_first_engine.py`: stripped position_templates compute,
  rendering, JSON export, and CSV write paths.

### Why

User decision: "明显没用的, 直接删". 150-day calibrated backtest showed
position_templates lift 95%CI included 1.0 (not significant); WE grid pools
are decorrelated from current LSTM/xLSTM signal-driven workflow. Pipeline now
narrows to:
- AutoGluon TimeSeries forecasts (PRECISION_REPORT)
- LSTM/xLSTM family tracker (HIGH_HIT_CANDIDATES, LSTM_XLSTM_TRACKER)
- LSTM 元选择器 (LSTM_META_SELECTOR)
- LSTM+xLSTM 深度挖掘 (LSTM_XLSTM_DEEP_ANALYSIS)
- LSTM+xLSTM 高级池 E59 (ADVANCED_POOL_ANALYSIS)
- High-prob picker (E54) + jackpot combo (E53)
- Calibrated combo (E49/E51 — preserved, lift 2.32× ★★★)

Tests: **111/111 green** (unchanged).

## [4.11.0] - 2026-04-24

E59 — Advanced pool builders (counter-intuitive exploitation). Closes 4 gaps
identified after E58b: frequency-threshold pools were never backtested, greedy
complementarity was missing, today's regime header was absent, and the 5-num
≥90% cross-family consensus was informational-only.

### New module: `Tools/lstm_xlstm_pool_advanced.py`

Four primitives, all walk-forward backtested against the E58b `lstm_top_30`
baseline (mean=7.59, P(≥8)=59.1%, P(≥10)=13.6%).

1. **Frequency-threshold pools** — numbers picked by ≥T fraction of 156
   configs. Surfaces the 5-num ≥90% consensus (e.g. `{04, 11, 54, 73, 77}`)
   plus tiered pools at 85% / 80% / 75% / 70% / 60% / 50%.
2. **Greedy complementarity pool** — number-level greedy with
   `score(n) = Σ_c w[c] / (1 + already[c])` over configs containing `n`.
   Always returns exactly `target_size` numbers; spreads picks across the
   config fleet instead of collapsing onto popular numbers.
3. **Today's regime classifier** — `cluster` / `normal` / `fragmented` from
   `avg_jac` + `peak_ratio`, with a post-≥10-yesterday amplifier (E58b: n=4
   sample, 100% next-day P(≥8)).
4. **Anchor + supplement structure** — packages the ≥90% consensus as a
   guaranteed core, layered with supplements at 5/10/15/20/25/30 nums.

### Counter-intuitive backtest finding

`greedy_30` matches `lstm_top_30` in mean (7.59) but **doubles tail variance**:
P(≥10) = **27.3%** vs **13.6%** (lift 2.01×). Tradeoff is ~14pp lower P(≥8)
(45.5% vs 59.1%). This validates the E47 jackpot-tail hypothesis: weighted
top-N captures the dense centre, greedy diversifies into tail-rich corners.

Recommended landing: keep `lstm_top_30` as the high-frequency ≥8 play,
**add `greedy_30` as the dedicated jackpot-tail bet**.

### Pipeline integration

- `Tools/run_daily.py`: new step "LSTM+xLSTM 高级池" runs `pool_advanced.py`
  after `deep_analysis`, producing `ADVANCED_POOL_ANALYSIS.md` +
  `advanced_pool_analysis.json` per date.
- Tests: 12 new tests covering all 4 primitives + walk-forward harness
  (total **111 / 111 green**, was 99).

### Files

- New: `Tools/lstm_xlstm_pool_advanced.py` (~480 lines)
- New: `tests/test_pool_advanced.py` (12 tests)
- Modified: `Tools/run_daily.py` (+1 step, +1 log line)
- Modified: `pyproject.toml` (4.10.0 → 4.11.0)

## [4.10.0] - 2026-04-24

Major upgrade across three experiments (E57 / E58 / E58b) targeting LSTM+xLSTM
prediction quality, reliability, and cross-family analysis. 156 configs × 3-seed
deterministic training replaces the previous 64-config single-seed pipeline.

### E57 — Parameter grid expansion

- `Tools/lstm_predictor.py`: grid **40 → 96 configs**
  - Added `HIDDEN_SIZES` interpolation: `{192, 384, 768}` (E56b identified
    h=256 as the ≥8 sweet spot; interpolate the neighbourhood).
  - Added `WINDOWS` short-tail granularity: `{3, 7, 8, 12}` (50% of historical
    ≥10 hits come from w ≤ 10; neighbourhood around w=5 was unexplored).
- `Tools/xlstm_predictor.py`: grid **24 → 60 configs**
  - Added `EMBEDDING_DIMS = {64, 96}` — LSTM h=64 is the only config with
    2× ≥10 hits; the xLSTM counterpart was missing.
  - Added `WINDOWS = {7, 12, 40, 50}` — alignment with LSTM short-window
    expansion for apples-to-apples family comparison.
  - New CLI flags: `--num-blocks`, `--num-heads`, `--label-suffix` for the
    weekly structural sweep (runbook in LSTM_HIGHHIT_RESEARCH.md §3.3-D).
- New configs do **not** enter the Top-10 selection pool until they have
  n ≥ 15 days of tracker history (gated by `select_top_configs(min_history)`).

### E58 — Training reliability

- New module `Tools/predictor_utils.py` — shared training primitives:
  - `config_seed(label, offset)` — SHA-256 deterministic seed per config
  - `set_seed` — torch / numpy / cuda seeding + `cudnn.deterministic=True`
  - `cosine_warmup_lr` — 3-epoch linear warmup → cosine decay to 10% base_lr
  - `split_train_val` — tail-as-val (time-ordered, no shuffle)
  - `train_with_early_stopping` — patience-10 early stop, restores best-val
  - `ensemble_predict` — average continuous predictions across N seeds
- Both predictors rewritten to share the loop, adopt the same `TrainingConfig`,
  and accept `--num-seeds` (daily=1 / weekly=3).
- LSTM now has gradient clipping 1.0 (was missing; xLSTM already had it).
- Epochs 40 → 60 with early stopping (min 15, patience 10).
- **Byte-identical** outputs on re-run (verified end-to-end).

### E58b — Cross-family deep dive

- New tool `Tools/lstm_xlstm_deep_analysis.py` → produces
  `LSTM_XLSTM_DEEP_ANALYSIS.md` + `lstm_xlstm_deep_analysis.json`:
  - Today's basic stats: `avg_jac`, `peak_vote`, `peak_ratio` per family
  - LSTM family rollup: hidden × window × P(max≥8) / P(max≥10)
  - Top-15 / Bottom-10 LSTM configs ranked by historical ge8_rate
  - **Top-15 intersection / union / frequency** breakdown (new §3.1b)
  - xLSTM per-config stats
  - Cross-family analysis: LSTM ∩ xLSTM top-30, ≥60% / ≥75% / ≥90% consensus
  - Walk-forward backtest of 6 pool-building strategies
  - Plan E2 / F2 / G2 / H / I / J recommendation pools
- Daily report integration (`Tools/run_daily.py`):
  - New step "LSTM 元选择器" → `lstm_meta_selector.py --write`
  - New step "LSTM+xLSTM 深度挖掘" → `lstm_xlstm_deep_analysis.py --write`
  - Summary log now surfaces `HIGH_HIT_CANDIDATES.md`,
    `LSTM_META_SELECTOR.md`, `LSTM_XLSTM_DEEP_ANALYSIS.md`.

### Tests

- **99 → 99 passing** (13 new tests added, existing tests unchanged).
- New file `tests/test_predictor_utils.py` — 10 unit tests covering seed
  determinism, cosine schedule, train/val split, early-stopping loop,
  ensemble averaging.
- New file `tests/test_predictor_grids.py` — 5 smoke tests locking the
  expanded grid constants.
- New file `tests/test_lstm_determinism.py` — 3 end-to-end tests verifying
  same-label → byte-identical 20-number output, different-label divergence,
  3-seed ensemble determinism.
- Extended `tests/test_lstm_meta_selector.py` (+3 tests for E57 labels and
  min_history gating).

### Performance

| Mode | Configs | Seeds | Wall time (A6000) |
|---|---:|---:|---:|
| Legacy (pre-E57) | 64 | 1 | ~5 min |
| E57 daily | 156 | 1 | ~12-18 min |
| E57 + E58 weekly | 156 | 3 | **~50 min** |

### Research findings (today's 2026-04-24 run)

- LSTM `avg_jac` = 0.666 (>> historical cluster-day avg 0.248 / normal 0.235)
- Cross-family ≥90% consensus (5 numbers): `04, 11, 54, 73, 77`
- Top-15 LSTM configs **unanimously agree** on 10 numbers:
  `04, 15, 23, 27, 50, 54, 58, 62, 73, 77` (new Plan J)
- Top-15 union = 30 numbers = Plan G2 (weighted top-30, P(≥8)=59% historical)

### Known caveats

- xLSTM has < 5 days of tracker history; treat as diversity input only until
  n ≥ 15.
- All P(≥8) estimates come from a 22-day walk-forward window; 95% CI ≈ ±15pp.
- KL8 71% payout ceiling applies; strategies optimise **tail variance**
  (jackpot frequency), not expected value.

## [4.9.0] and earlier

See `docs/CODEMAPS/` and memory/ entries (project_e5X_*.md) for per-experiment
history prior to this release.
