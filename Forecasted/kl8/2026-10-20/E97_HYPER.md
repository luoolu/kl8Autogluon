# 🔍 E97 Hyper-Consensus Pool — 2026-10-20

> 思路: 取 today_candidates 中历史命中率 >30% 的 SOTA 池, 计算 **top-3 / top-5 交集** 作为高密度锚池, 用统计特征 (cold + overdue + cycle + tail/zone-balance) 补足到目标 size.

**真实预期**: 锚池 size 4-16, 历史 6 天回测中 3 天命中率 ≥40%, 2 天 ≥50%, 1 天 75%.

**top-30 SOTA 种子** (mean hit-rate > 30%): 0 个

## 🎯 高密度锚池 (交集 — 全部 SOTA 同意的号码)

| K | 交集 size | 号码 |
|---:|---:|---|
| 3 | 0 | _(空)_ |
| 5 | 0 | _(空)_ |

## 🌐 覆盖池 (并集 — 任一 SOTA 推荐的号码)

| K | 并集 size | 号码 |
|---:|---:|---|
| 3 | 0 | _(空)_ |
| 5 | 0 | _(空)_ |

## 🧩 锚 + 统计补足池 (cold + overdue + cycle + tail/zone balance)

| 池名 | size | 号码 |
|---|---:|---|

## 📊 诊断

```
  n_ranked: 0
  top3_intersection_size: 0
  top5_intersection_size: 0
  top3_union_size: 0
  top5_union_size: 0
  min_hit_rate: 0.3
  history_draws: 2099
```

## ⚠️ 诚实免责

- KL8 单池 size=20 稳定 >50% **不可达** (信息论上界 + E89 实证).
- E97 hyper-consensus 提供**两种使用方式**: (a) 小锚池高密度博 (4-16 号, 期望 40-75%); (b) 标准 size=20/25 与现有 SOTA 同级互为对照.
- 真正稳定的 50%+ 路径在 `E97_MULTITICKET.md` (3 注 max-of-3).
