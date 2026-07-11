# v4.57.0 — E123 总是一起高命中的方法组 × 今日池交集 (含 E121/E122 捆绑发布)

**日期**: 2026-07-11

## 摘要

用户观察: YESTERDAY_HITS 里前几位高命中方法经常**成组一起出现**。本版本把这一观察产品化 — 挖掘全历史面板中"同一天双双 ≥45% (≥9/20)"次数最多的**持久共高方法组**, 并把它们**今日池的交集号**同步整合到 `TODAY_TOP_INTERSECTION.md` 与 `MULTI_50_TRACKER.md`, 便于用户每天直接抄号选择。本次发布同时捆绑此前未发布的 E121 (进一步缩池) 与 E122 (当日共高方法交集) 两批已验证改动。

## E123 — 总是一起高命中的方法组 (本版本主体)

- `Tools/daily_top_intersection.py` 新增:
  - `cohigh_pair_counts` — 逐日统计每个方法对**同一天双双 ≥45%** 的次数 (同池只算一票, E119 去重惯例), 并记录两方法共同被计分的天数以给出共高频率。
  - `build_cohigh_groups` — 按共高次数 → 共高频率排序, 只保留今日双方都有池且交集非空的组; 相同交集去重, 每方法最多进 2 个组 (防相关家族刷屏); 输出今日池交集号。
- `TODAY_TOP_INTERSECTION.md` 新增 **🧲 总是一起高命中的方法组 × 今日池交集 (E123)** 段: 方法对 / 历史共高 / 共高频率 / 交集大小 / 今日交集号; JSON 增 `cohigh_groups`。
- `MULTI_50_TRACKER.md` 同步整合: `build_cohigh_block` 增 `persistent_groups` (复用同一实现), 🤝 共高段内新增同款子段。
- 2026-07-11 实测: 52 天面板挖出 5 组 (榜首 AG_AutoETS_q0.3 × AG_SeasonalNaive_q0.4 历史共高 3 次), 今日交集 15-19 号/组。

## 捆绑: E122 — 当日共高方法交集 (事后实录 vs 事前兑现)

- 研究判决: 共高交集是**事后描述** (选择条件已含命中, 密度高是套套逻辑); 三种事前选择器无泄漏回放 177 天全 null (yesterday_top2 26.37% / cohist 25.33% / cycle_due 23.79%, CI 均含 25%) — 第 23 次 i.i.d. 确认。
- `Tools/multi_50_tracker.py` 新增 🤝 昨日共高方法交集段: 事后实录表 + 今日事前参考 (昨日 top-2 今日池交集, 仅缩票顺序)。

## 捆绑: E121 — 进一步缩池研究

- 177 天 × 8 排序策略 × 3 尺寸无泄漏回放: 热/冷/遗漏/趋势排序**不改变**多池 any≥50% 尾概率 (第 22 次 i.i.d. 确认); 唯一过 CI 的 vote_cold_blend@12 经 Monte-Carlo max-of-24 审计 p=0.0685 → fluke。
- 所有尺寸观测与超几何理论吻合 → 缩池是唯一诚实杠杆; `Tools/high_density_pools.py` 新增 🔬 进一步缩池段 (实体化 S10-A..E / S8-A..E + 每档独立回放审计)。

## 实验覆盖

- E121 (`experiments/e121_pool_shrink/`), E122 (`experiments/e122_cohigh_intersection/`), E123 (直接产品化, 无独立实验目录)。

## 测试

- 新增 `tests/test_e123_cohigh_groups.py` (8), `tests/test_e121_pool_shrink.py` (10), `tests/test_e122_cohigh_intersection.py` (7); 扩展 `tests/test_multi_50_tracker.py` / `tests/test_high_density_pools.py` / `tests/test_confidence_core.py`。
- 全量: **649 passed / 2 skipped**。

## 诚实底线

- 共高节奏为事后描述; E122 无泄漏回放已证事前交集逐号命中率 CI 含 25% (null) — 组交集只作缩票参考, **不是概率加成**。
- 逐号前瞻概率恒 25%, size-20 池 50%+ 概率恒 0.47%; KL8 长期返奖 ~71%, 任何暗示 EV>71% 的表述皆错。
