# 🔍 E97 Hyper-Consensus Pool — 2026-11-22

> 思路: 取 today_candidates 中历史命中率 >30% 的 SOTA 池, 计算 **top-3 / top-5 交集** 作为高密度锚池, 用统计特征 (cold + overdue + cycle + tail/zone-balance) 补足到目标 size.

**期望**: 任何大小的池每号命中率都是 25%; 小池只是方差更大.

**top-30 SOTA 种子** (mean hit-rate > 30%): 0 个

> 今日无种子入选: 种子只从恰为 20 号、历史平均命中率 >30% 的策略中选, 今日 80 个候选里没有一个过线 —— 诚实回测的种子都在 25% 左右 (i.i.d. 下的预期), 所以交集锚池、并集覆盖池和补足池今天都是空的.

## 📊 诊断

```
  n_ranked: 0
  n_size20_candidates: 80
  top3_intersection_size: 0
  top5_intersection_size: 0
  top3_union_size: 0
  top5_union_size: 0
  min_hit_rate: 0.3
  history_draws: 2132
```

## ⚠️ 诚实免责

- KL8 单池 size=20 稳定 >50% **不可达** (信息论上界 + E89 实证).
- E97 hyper-consensus 提供**两种使用方式**: (a) 小锚池 (4-16 号): 每号命中率的期望仍是 25%, 池越小单期命中率波动越大; (b) 标准 size=20/25 与现有 SOTA 同级互为对照.
- 多注 (`E97_MULTITICKET.md`) 也到不了稳定的高命中: 三张互不重号的 20 号票, 至少一张 ≥50% (≥10 中) 的概率约 1.4% (均匀开奖的精确值); 每张票的期望命中不变.
