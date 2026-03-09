# 量化分位密度分析文献调研

> **研究目标**: 识别哪些模型×分位组合在特定日期会有高密度命中(9/20, 11/20, 8/20)，并开发预测方法
> **更新日期**: 2026-03-09
> **状态**: Phase 1 - 文献调研阶段

## 1. 研究背景

### 1.1 问题定义
- **观察现象**: 某些模型×分位组合在特定日期能达到20中9、20中11的高密度命中，但不是每天都这样
- **核心问题**: 如何提前识别今天哪个分位会有高密度命中？
- **数据规模**: 9模型 × 10分位 = 90个预测组合，每日预测80个号码中的20个
- **当前性能**: v4.1.3引擎S级精度33.7% (100期回测)

### 1.2 研究意义
- **精度提升**: 如果能识别高密度日，可将S级精度从33.7%提升到35.7%+ (目标+2pp)
- **动态优化**: 不同分位在不同日期表现差异大，动态加权优于静态加权
- **理论价值**: 探索分位预测的时变性质，丰富时间序列预测理论

## 2. 前沿方法调研

### 2.1 条件密度估计 (Conditional Density Estimation)

**核心思想**: 估计 P(Y|X)，其中Y是命中率，X是特征向量

**经典方法**:
- **核密度估计 (KDE)**: 非参数方法，适合小样本
  - 优点: 无需假设分布形式
  - 缺点: 高维诅咒，100期数据可能不足
  - 应用: 估计 P(hit_rate | features)

- **混合密度网络 (MDN)**: 神经网络输出混合高斯分布参数
  - 优点: 可建模多峰分布
  - 缺点: 需要大量数据训练
  - 应用: 预测命中率的完整分布，而非点估计

- **条件分位回归**: 直接建模不同分位点
  - 优点: 鲁棒性强，不受极端值影响
  - 缺点: 需要为每个分位点单独建模
  - 应用: 预测命中率的10%、50%、90%分位点

**文献**:
- Rosenblatt (1969): "Conditional Probability Density and Regression Estimators"
- Bishop (1994): "Mixture Density Networks"
- Koenker & Bassett (1978): "Regression Quantiles"

### 2.2 分位回归森林 (Quantile Regression Forests)

**核心思想**: 随机森林的扩展，输出完整的条件分布

**方法**:
- 训练随机森林，每个叶节点保存训练样本的完整分布
- 预测时，新样本落入的叶节点的历史分布即为条件分布
- 可提取任意分位点，无需重新训练

**优点**:
- 非参数，无需假设分布形式
- 自动特征选择和交互
- 可处理高维特征
- 对异常值鲁棒

**应用**:
- 特征: 时序特征、分位收敛度、熵指标、统计对齐度
- 目标: 预测每个模型×分位的命中率分布
- 输出: P(hit_rate ≥ 9/20 | today's features)

**文献**:
- Meinshausen (2006): "Quantile Regression Forests"
- Athey et al. (2019): "Generalized Random Forests"

### 2.3 共形预测 (Conformal Prediction)

**核心思想**: 提供分布无关的预测区间，保证覆盖率

**方法**:
- 训练任意预测模型 (黑盒)
- 使用校准集计算非一致性分数 (nonconformity score)
- 预测时，输出满足指定覆盖率的预测集

**优点**:
- 分布无关，无需假设
- 有限样本保证 (finite-sample guarantee)
- 可与任意模型结合

**应用**:
- 为每个模型×分位的命中率预测提供置信区间
- 识别高确定性预测: 置信区间窄 = 高确信
- 校准预测概率: P(hit_rate ≥ threshold) 的置信度

**文献**:
- Vovk et al. (2005): "Algorithmic Learning in a Random World"
- Shafer & Vovk (2008): "A Tutorial on Conformal Prediction"
- Angelopoulos & Bates (2021): "A Gentle Introduction to Conformal Prediction"

### 2.4 贝叶斯分位回归 (Bayesian Quantile Regression)

**核心思想**: 使用贝叶斯框架建模分位回归，自然处理不确定性

**方法**:
- 先验: 历史命中率分布 (Beta分布或Dirichlet分布)
- 似然: P(features | high_density_day)
- 后验: P(high_density_day | today's features) ∝ P(features | high_density_day) × P(high_density_day)
- 推断: MCMC (Gibbs采样、Hamiltonian Monte Carlo)

**优点**:
- 自然融合先验知识 (历史性能)
- 输出完整的后验分布，而非点估计
- 可量化不确定性
- 小样本友好 (100期数据)

**应用**:
- 先验: 每个模型×分位的历史命中率分布
- 特征: 今日的分位收敛度、熵、统计对齐度
- 输出: P(hit_rate ≥ 9/20 | today's features)

**文献**:
- Yu & Moyeed (2001): "Bayesian Quantile Regression"
- Kozumi & Kobayashi (2011): "Gibbs Sampling Methods for Bayesian Quantile Regression"
- Reich et al. (2010): "Bayesian Spatial Quantile Regression"

### 2.5 熵与信息论 (Entropy & Information Theory)

**核心思想**: 使用熵度量预测的不确定性，低熵 = 高确信

**关键指标**:

1. **Shannon熵**: H(X) = -Σ p(x) log p(x)
   - 度量预测分布的分散程度
   - 低熵 = 预测集中 = 高确信
   - 应用: 计算每个模型×分位预测的号码分布熵

2. **KL散度**: D_KL(P||Q) = Σ p(x) log(p(x)/q(x))
   - 度量预测分布与历史分布的差异
   - 高KL散度 = 异常日 = 可能高密度或低密度
   - 应用: 比较今日预测分布与历史平均分布

3. **互信息**: I(X;Y) = H(X) - H(X|Y)
   - 度量两个变量的相关性
   - 应用: 分析不同分位间的信息共享

4. **条件熵**: H(Y|X) = H(X,Y) - H(X)
   - 度量给定X后Y的剩余不确定性
   - 应用: 给定特征后，命中率的不确定性

**应用策略**:
- 低Shannon熵的分位 → 预测集中 → 可能高密度
- 高KL散度的分位 → 异常日 → 需要特别关注
- 高互信息的分位对 → 可联合使用

**文献**:
- Shannon (1948): "A Mathematical Theory of Communication"
- Cover & Thomas (2006): "Elements of Information Theory"
- Guo et al. (2009): "Entropy Estimation in Turing's Perspective"

### 2.6 时序模式检测 (Time Series Pattern Detection)

**核心思想**: 高密度日可能遵循时间规律 (周期、趋势、变点)

**方法**:

1. **自相关分析 (ACF/PACF)**
   - 检测命中率的自相关性
   - 识别周期性模式 (如每7天、每月)
   - 应用: 分析每个模型×分位的命中率时序

2. **季节分解 (STL)**
   - 分解为趋势、季节、残差
   - 识别长期趋势和周期性
   - 应用: 提取命中率的季节性成分

3. **变点检测 (Change Point Detection)**
   - 识别性能突变的时间点
   - 方法: PELT, Bayesian changepoint, CUSUM
   - 应用: 检测模型×分位性能的regime切换

4. **隐马尔可夫模型 (HMM)**
   - 建模隐藏状态 (高密度regime vs 低密度regime)
   - 状态转移概率 + 观测概率
   - 应用: 预测今天处于哪个regime

5. **ARIMA/GARCH**
   - ARIMA: 建模命中率的均值动态
   - GARCH: 建模命中率的波动性
   - 应用: 预测明天的命中率及其不确定性

**应用策略**:
- 如果ACF显示周期性 → 使用季节模型
- 如果检测到变点 → 使用分段模型或HMM
- 如果波动性时变 → 使用GARCH

**文献**:
- Box & Jenkins (1970): "Time Series Analysis: Forecasting and Control"
- Cleveland et al. (1990): "STL: A Seasonal-Trend Decomposition"
- Killick et al. (2012): "Optimal Detection of Changepoints With a Linear Computational Cost"
- Rabiner (1989): "A Tutorial on Hidden Markov Models"

### 2.7 多分位融合 (Multi-Quantile Fusion)

**核心思想**: 不同分位在不同日期表现不同，动态加权优于静态加权

**方法**:

1. **Stacking**
   - Level 0: 各模型×分位的预测
   - Level 1: 元学习器学习最优组合权重
   - 特征: 各分位预测 + 今日特征
   - 应用: 学习哪些分位在今天权重高

2. **Blending**
   - 使用验证集学习固定权重
   - 比stacking简单，但不如stacking灵活
   - 应用: 快速原型

3. **动态加权**
   - 权重随时间变化: w_t = f(features_t, performance_{t-k:t-1})
   - 方法: 指数加权、滑动窗口、在线学习
   - 应用: 根据近期性能动态调整权重

4. **共形预测集成**
   - 为每个分位构建共形预测集
   - 取交集 (高精度) 或并集 (高召回)
   - 应用: 多分位一致性检验

**应用策略**:
- 如果100期数据充足 → 使用stacking
- 如果数据不足 → 使用简单的动态加权
- 如果需要置信度 → 使用共形预测集成

**文献**:
- Wolpert (1992): "Stacked Generalization"
- Breiman (1996): "Stacked Regressions"
- Sill et al. (2009): "Feature-Weighted Linear Stacking"

## 3. 特征工程策略

### 3.1 时序特征
- 星期几 (one-hot)
- 月份中的日期
- 距离上次高密度日的天数
- 近7日/14日/30日平均命中率
- 命中率的滚动标准差 (波动性)
- 命中率的动量 (一阶差分)
- 命中率的加速度 (二阶差分)

### 3.2 分位收敛度特征
- IQR (四分位距): Q3 - Q1
- 全距: max - min
- 变异系数: std / mean
- 分位间相关系数
- 分位预测的一致性得分

### 3.3 熵与信息特征
- Shannon熵: H(预测分布)
- KL散度: D_KL(预测分布 || 历史分布)
- 交叉熵: H(历史分布, 预测分布)
- 互信息: I(分位A; 分位B)
- 条件熵: H(命中率 | 特征)

### 3.4 统计对齐度特征
- 预测和值 vs 历史和值的Z-score
- 预测分区分布 vs 历史分区分布的卡方距离
- 预测奇偶比 vs 历史奇偶比的差异
- 预测尾号分布 vs 历史尾号分布的KL散度
- 预测遗漏号覆盖率

### 3.5 跨模型特征
- 模型间预测的Jaccard相似度
- 模型间预测的Kendall's Tau相关
- 模型共识强度 (多少模型预测同一号码)
- 模型分歧度 (预测集的并集大小 - 交集大小)

### 3.6 动量与趋势特征
- 近期命中率趋势 (线性回归斜率)
- 命中率是否处于上升/下降通道
- 相对强弱指数 (RSI)
- 布林带位置 (命中率在上轨/中轨/下轨)

## 4. 实施路线图

### Phase 1: 数据准备 (1-2天)
- [ ] 构建历史性能数据库: 90个模型×分位 × 100天
- [ ] 计算每日命中率 (hits/20)
- [ ] 标注高密度日 (hit_rate ≥ 8/20, 9/20, 11/20)
- [ ] 特征工程: 生成50+特征

### Phase 2: 探索性分析 (2-3天)
- [ ] 可视化: 模型×分位热力图 (100天 × 90组合)
- [ ] 统计分析: 哪些组合有高密度日？频率？
- [ ] 时序分析: ACF/PACF, 季节分解
- [ ] 相关性分析: 特征与高密度日的相关性

### Phase 3: 模型开发 (3-5天)
- [ ] 基线模型: 逻辑回归 P(high_density | features)
- [ ] 分位回归森林: 预测命中率分布
- [ ] 贝叶斯模型: PyMC实现
- [ ] 时序模型: HMM, ARIMA
- [ ] 集成模型: Stacking

### Phase 4: 验证与调优 (2-3天)
- [ ] 交叉验证: 时序分割 (walk-forward)
- [ ] 评估指标: AUC, Precision@K, Calibration
- [ ] 特征重要性分析
- [ ] 超参数调优

### Phase 5: 集成到v4.2引擎 (2-3天)
- [ ] 设计密度信号层 (15%权重)
- [ ] 重新平衡现有层权重
- [ ] 100期回测验证
- [ ] A/B测试: v4.1 vs v4.2

## 5. 成功标准

### 5.1 研究目标
- [ ] 识别≥3个模型×分位对有可预测的高密度日 (p<0.05)
- [ ] 高密度日分类器AUC ≥ 0.65
- [ ] 命中率预测MAE < 0.05 (即误差<1个号码)

### 5.2 工程目标
- [ ] v4.2引擎S级精度提升≥2pp (33.7%→35.7%+)
- [ ] 保持统计显著性 (p<0.001)
- [ ] 覆盖率不下降 (≥96%)

### 5.3 文档目标
- [ ] 完整的研究报告 (方法、实验、结论)
- [ ] 交互式仪表板
- [ ] 代码文档与单元测试

## 6. 风险与缓解

### 6.1 数据风险
- **风险**: 100期数据不足以训练复杂模型
- **缓解**: 使用简单模型 (逻辑回归、分位回归森林) + 贝叶斯先验

### 6.2 过拟合风险
- **风险**: 特征过多 (50+) 导致过拟合
- **缓解**: 正则化 (L1/L2)、特征选择、交叉验证

### 6.3 随机性风险
- **风险**: 高密度日可能是纯随机，无法预测
- **缓解**: 严格统计检验 (p<0.05)、排列检验、out-of-sample验证

### 6.4 集成风险
- **风险**: 集成密度信号可能降低v4.1性能
- **缓解**: A/B测试、渐进式部署、保留v4.1作为fallback

## 7. 参考文献

### 核心论文
1. Meinshausen (2006): "Quantile Regression Forests", JMLR
2. Yu & Moyeed (2001): "Bayesian Quantile Regression", Statistics & Probability Letters
3. Vovk et al. (2005): "Algorithmic Learning in a Random World", Springer
4. Killick et al. (2012): "Optimal Detection of Changepoints", JASA
5. Wolpert (1992): "Stacked Generalization", Neural Networks

### 教材
1. Cover & Thomas (2006): "Elements of Information Theory", Wiley
2. Box & Jenkins (1970): "Time Series Analysis", Holden-Day
3. Hastie et al. (2009): "The Elements of Statistical Learning", Springer

### 在线资源
1. Conformal Prediction Tutorial: https://people.eecs.berkeley.edu/~angelopoulos/blog/posts/gentle-intro/
2. PyMC Documentation: https://www.pymc.io/
3. scikit-learn Quantile Regression: https://scikit-learn.org/stable/modules/ensemble.html#quantile-regression-forests

---

**下一步**: 开始Phase 1数据准备，构建历史性能数据库
