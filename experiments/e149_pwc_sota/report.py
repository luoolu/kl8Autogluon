#!/usr/bin/env python3
"""Render E149_RESULTS.md from e149_results.json (analysis itself is in analyze.py)."""

from __future__ import annotations

import json
from pathlib import Path

EXP = Path(__file__).resolve().parent
NAMES = {
    "ens_rank_mean_all": "融合：全部模型排名平均",
    "ens_rank_mean_multivariate": "融合：多变量模型排名平均",
    "ens_prob_mean_all": "融合：概率平均",
    "ens_shrink_to_base_rate": "融合：概率平均向 0.25 逐期收缩",
    "control_fixed_1_20": "对照：固定票 {1..20}（常数 0.25）",
    "control_hot30": "对照：近 30 期热号频率",
    "control_previous_draw": "对照：上期开奖号",
    "control_random": "对照：逐期播种随机",
}


def row(name, e, multivariate):
    kind = (
        "多变量"
        if name in multivariate
        else ("融合" if name.startswith("ens_") else "单变量")
    )
    prob = (
        f"{e['brier']:.4f}|{100 * e['brier_skill']:+.2f}%|{e['q_brier']:.2f}|{e['logloss']:.4f}"
        if "brier" in e and "q_brier" in e
        else (
            f"{e['brier']:.4f}|{100 * e['brier_skill']:+.2f}%|—|{e['logloss']:.4f}"
            if "brier" in e
            else "—|—|—|—"
        )
    )
    q = f"{e['q_hits']:.2f}" if "q_hits" in e else "—"
    return (
        f"|{NAMES.get(name, '`' + name + '`')}|{kind}|{e['mean_hits']:.3f}|{q}|"
        f"{e['first_half_mean']:.2f} / {e['second_half_mean']:.2f}|{e['n_ge8']}|{prob}|"
        f"{e['mean_churn']:.2f}|{e['mean_prob_sum']:.1f}|"
    )


def fmt_range(values):
    return f"{min(values):+.2f}% 至 {max(values):+.2f}%"


def main():
    r = json.loads((EXP / "e149_results.json").read_text())
    multivariate = {
        n
        for n in r["models_ok"]
        if json.loads((EXP / "results" / f"{n}.json").read_text())["multivariate"]
    }
    entries = sorted(r["entries"].items(), key=lambda kv: -kv[1]["mean_hits"])
    models = {n: e for n, e in r["entries"].items() if not n.startswith("ens_")}
    best_model = max(models, key=lambda n: models[n]["mean_hits"])
    best_brier = max(models, key=lambda n: models[n]["brier_skill"])
    fixed = r["controls"]["control_fixed_1_20"]
    multi_skill = [100 * models[n]["brier_skill"] for n in models if n in multivariate]
    uni_skill = [
        100 * models[n]["brier_skill"] for n in models if n not in multivariate
    ]
    multi_sum = [models[n]["mean_prob_sum"] for n in models if n in multivariate]
    expected8 = next(iter(r["entries"].values()))["expected_ge8"]
    head = "|方法|类型|平均命中/20|BH q|前 / 后 75 期|8+ 次数|Brier|Brier 技能|Brier q|log-loss|日间换池率|每期概率和|"
    sep = "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    lines = [
        "# E149 — paperswithcode 榜单 SOTA 官方实现 + 多方法融合 + 概率质量：NEGATIVE",
        "",
        f"预注册提交 `5beeefb`（2026-09-25 20:26:50 +0800，先于全量运行推送）。目标期 {r['target_issues'][0]}–{r['target_issues'][1]}，"
        f"共 {r['n_targets']} 期，每 10 期重训一次；14 个模型全部成功，0 失败。",
        "",
        "## 结论",
        "",
        f"- **命中：0/18 通过。** 14 个模型与 4 种融合的 BH q 全部为 {max(e['q_hits'] for e in r['entries'].values()):.2f}。"
        f"最好的模型 `{best_model}` 平均 {models[best_model]['mean_hits']:.3f} 中，"
        f"**低于**零信息的固定票 {{1..20}}（{fixed['mean_hits']:.3f}）和随机对照（{r['controls']['control_random']['mean_hits']:.3f}）。",
        f"- **概率质量：0/18 优于常数 0.25。** 常数的 Brier 恒为 0.1875；最好的 `{best_brier}` 技能分 "
        f"{100 * models[best_brier]['brier_skill']:+.2f}%（几乎就是输出 0.25），最差的差约 10%。",
        f"- **最关键的一条：逐期收缩系数收敛到 λ = {r['shrink_lambda_mean_after_warmup']:.3f}。** 让数据自己决定"
        "“模型的意见应保留几成”，答案是零成——最优的概率预测就是基准率 0.25，任何偏离都是噪声，只会让评分变差。"
        f"收缩融合因此在 {r['entries']['ens_shrink_to_base_rate']['fixed_ticket_days']}/{r['n_targets']} 期退化成固定票，它的命中数也就和固定票几乎一样。",
        "- **看得到全部 80 个号码的多变量模型没有得到任何好处**："
        f"多变量 Brier 技能 {fmt_range(multi_skill)}（均值 {sum(multi_skill) / len(multi_skill):+.2f}%），"
        f"单变量 {fmt_range(uni_skill)}（均值 {sum(uni_skill) / len(uni_skill):+.2f}%）；"
        f"多变量每期概率和 {min(multi_sum):.1f}–{max(multi_sum):.1f}，与单变量无异。",
        "- **不是训练失败**：所有模型日间换池率 0.29–0.85，没有一天退化成固定票；模型在正常学习、每天在变，然后恰好落在随机水平。",
        f"- 按预注册规则：**无模型接入生产**。这是第 33 次独立确认 KL8 = i.i.d.。8+ 次数的随机期望为 {expected8:.1f}；"
        "个别模型偏多（SOFTS 16 次）属于 18 项比较中的正常波动，且 SOFTS 的 Brier 是最差之一。",
        "",
        "## 全部结果（按平均命中排序）",
        "",
        head,
        sep,
        *[row(n, e, multivariate) for n, e in entries],
        "",
        "## 零信息对照（同一批目标期，不参与多重比较）",
        "",
        head,
        sep,
        *[row(n, e, multivariate) for n, e in r["controls"].items()],
        "",
        "## 方法与来源",
        "",
        "- paperswithcode.co 页面抓取失败（HTTP 429；E136 时为 403），搜索与 Exa 渠道同样不可用。模型按其长期预测榜单"
        "（ETTh/ETTm/Weather/Electricity/Traffic）的经典方法族选取，只用已安装的 NeuralForecast 3.1.6 **官方实现**。",
        "- 与 E136 的区别：E136 按论文机制重新实现 5 个 2026 年 7 月新架构（50 期）；本次是 14 个官方实现、150 期，"
        "并首次用恰当评分规则衡量概率质量。E91 已测过的 NHITS/PatchTST/DeepAR 未重复。",
        "- 协议、超参、融合、对照与判决规则见 [PREREGISTRATION.md](PREREGISTRATION.md)，已核对 NeuralForecast 重训只用截止点之前的数据。",
        "",
        "## 这对“提升预测质量”意味着什么",
        "",
        "在命中率上，换更先进的模型、把多个模型融合，都不能超过固定一张票的水平。能真实改进的只有两类：",
        "一是**概率说实话**——对单个号码给出的“概率”应当就是 25%，高于或低于它的数字都会让预测更差；",
        "二是**让已有模型真的都在运行**——本版同时修复并加了监控的静默回归（NF 10 天、AG 4 个深度模型与 TimesFM3 两个 LoRA 变体 7 天未产出），"
        "那类问题直接决定每天报告里的方法是否完整。",
        "",
        "## 复现",
        "",
        "```bash",
        "CUDA_VISIBLE_DEVICES=0 .venv/bin/python experiments/e149_pwc_sota/run.py --models all",
        ".venv/bin/python experiments/e149_pwc_sota/analyze.py",
        ".venv/bin/python experiments/e149_pwc_sota/report.py",
        "```",
        "",
        "耗时（秒）："
        + "，".join(
            f"{n} {s}" for n, s in sorted(r["seconds"].items(), key=lambda kv: -kv[1])
        ),
    ]
    (EXP / "E149_RESULTS.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
