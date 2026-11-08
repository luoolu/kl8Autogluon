# v4.75.0 — E154 AutoGluon 1.6.3 + paperswithcode 新方法 (Timestral / PathFM / KGO) 预注册回放

**日期**: 2026-11-08 · **上一版**: v4.74.1 (E153)

## 摘要

- **AutoGluon 1.6.1 → 1.6.3** (`4b1130dc`)：7 个 `autogluon.*` 包以 `--no-deps` 升级，torch 2.14 / torchvision 0.29 等不变 (1.6.3 的依赖上限与 1.6.1 相同，照常安装会降级 torch)。同数据重训：11 个模型、108 行全部产出，107/108 个池与 1.6.1 逐号相同。`check_env_after_upgrade.py` 新增 AG 版本与 torch/torchvision 配对检查。
- **paperswithcode 时序预测列表 (2026-10/11)**：可运行的预测模型三个 —— Timestral-209M (Mistral，榜单第 1)、PathFM-125M (AutoGluon)、KGO (NeurIPS 2026)。预注册 (`3a6f010a`，先推送后运行) 6 臂 + 排名融合，150 期滚动回放。
- **结果：0/7 通过** (最小 BH q .88)。最好的 Timestral 单变量 top-10 2.507，低于零信息对照"恒推 1..10" 2.620；所有模型 Brier 技能为负 (不如直接给 0.25)。PathFM 单变量复读上期 12/20；KGO 概率和 14 (未校准)。第 37 次确认。
- **上线** (`3302c64a`)：Timestral 单变量 + 多变量作为日报追踪流 `FM_Timestral_*` (标注 NEGATIVE，`--skip-timestral` 可关)。PathFM 与 KGO 不上线。

## 头奖概率

10 号全中概率对任何 10 个号都是 1/8,911,711；唯一的提升路径是模型把每号命中率抬过 0.25 (0.26 → 1.48×)，E154 的新方法都没有做到。8 组选十保持 E152 冻结划分：2026298–2026327 共 30 期至少一张 10/10 = **1/37,133**。

## 验证

1162 passed / 3 skipped。详见 `experiments/e154_ag163_pwc/E154_RESULTS.md`。
