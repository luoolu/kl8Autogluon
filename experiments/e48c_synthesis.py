#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""E48c: Synthesize E48b results into final markdown report."""
from __future__ import annotations
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "experiments" / "e48b_results"


def main() -> None:
    summary = json.loads((RES / "e48b_summary.json").read_text(encoding="utf-8"))
    ev = pd.read_csv(RES / "e48b_extended_ev.csv")
    boot = pd.read_csv(RES / "e48b_bootstrap_ci.csv")
    pos = pd.read_csv(RES / "e48b_position_freq.csv")
    strat = pd.read_csv(RES / "e48b_strategy_compare.csv")
    rolling = pd.read_csv(RES / "e48b_rolling_lift.csv")
    dow = pd.read_csv(RES / "e48b_dow_analysis.csv")
    tail = pd.read_csv(RES / "e48b_tail_ev.csv")

    out: list[str] = []
    A = out.append
    A("# E48b: 位置模板回放 — 完善版综合报告")
    A(f"\n回测窗口: {summary['n_target_days']} 天 (从 {summary['backtest_start']} 起)")
    A(f"模板可用: {summary['templates_per_strategy_N']}")
    A(f"Bootstrap: {summary['n_bootstrap']} 次")

    A("\n## 1. 扩展 EV + Bootstrap 95% CI (策略=first, E48 原始算法)\n")
    A("| N | 预算 | 票数 | EV/票 | lift | 95%CI lift | 显著? |")
    A("|---|------|------|-------|------|-----------|-------|")
    sub = ev[ev["strategy"] == "first"].sort_values(["N", "budget"])
    for _, r in sub.iterrows():
        sig = "**Y**" if (r["lift_ci_lo"] > 1) or (r["lift_ci_hi"] < 1) else "N"
        A(f"| {int(r['N'])} | {int(r['budget'])} | {int(r['tickets'])} | "
          f"¥{r['mean_ev']:.3f} | **{r['lift']:.3f}×** | "
          f"[{r['lift_ci_lo']:.2f}, {r['lift_ci_hi']:.2f}] | {sig} |")

    A("\n## 2. 多策略对比 (N=10)\n")
    A("| 策略 | 预算 | lift | 95%CI |")
    A("|------|------|------|-------|")
    for _, r in strat.iterrows():
        if pd.isna(r.get("lift")):
            continue
        A(f"| {r['strategy']} | {int(r['budget'])} | {r['lift']:.3f} | "
          f"[{r['ci_lo']:.2f}, {r['ci_hi']:.2f}] |")

    A("\n## 3. 尾部 EV 专项 (≥ N-2 hits)\n")
    A("| 策略 | N | 预算 | 尾部命中数 | 尾部 EV/票 | 95%CI |")
    A("|------|---|------|-----------|-----------|-------|")
    for _, r in tail.sort_values(["strategy", "N", "budget"]).iterrows():
        A(f"| {r['strategy']} | {int(r['N'])} | {int(r['budget'])} | "
          f"{int(r['n_tail_hits'])} | ¥{r['tail_ev_per_ticket']:.2f} | "
          f"[¥{r['tail_ev_ci_lo']:.2f}, ¥{r['tail_ev_ci_hi']:.2f}] |")

    A("\n## 4. 位置频率 Top-15 (反复出现在中奖模板)\n")
    A("| row q | col | 出现次数 | 占模板比例 |")
    A("|-------|-----|---------|----------|")
    for _, r in pos.head(15).iterrows():
        A(f"| {r['row_q']} | #{int(r['col'])} | {int(r['count'])} | "
          f"{r['frac_of_templates']*100:.1f}% |")

    A("\n## 5. 滚动 lift 稳定性 (first, N=10, B=25)\n")
    if not rolling.empty:
        for w in sorted(rolling["window_days"].unique()):
            sub = rolling[rolling["window_days"] == w]
            A(f"### Window={int(w)}天\n")
            A(f"| 时段 | end_date | EV | lift |")
            A(f"|------|---------|-----|------|")
            # show max, min, median for compactness
            mx = sub.loc[sub["lift"].idxmax()]
            mn = sub.loc[sub["lift"].idxmin()]
            med_idx = sub["lift"].sort_values().index[len(sub) // 2]
            md = sub.loc[med_idx]
            for label, row in [("最大 lift", mx), ("中位", md), ("最小 lift", mn)]:
                A(f"| {label} | {row['end_date']} | ¥{row['ev']:.3f} | {row['lift']:.2f} |")
            A(f"\n  lift 范围: [{sub['lift'].min():.2f}, {sub['lift'].max():.2f}], 中位 {sub['lift'].median():.2f}\n")

    A("\n## 6. Day-of-Week 分析 (first, N=10, B=25)\n")
    A("| dow | 票数 | mean hits | EV | lift |")
    A("|-----|------|----------|-----|------|")
    for _, r in dow.sort_values("dow").iterrows():
        A(f"| {r['dow_name']} | {int(r['n_tickets'])} | {r['mean_hits']:.2f} | "
          f"¥{r['ev']:.3f} | {r['lift']:.2f} |")

    A("\n## 7. 关键结论\n")
    # 自动判定 N=9 B=25 first 是否仍然 lift > 1.5
    n9b25 = ev[(ev["strategy"] == "first") & (ev["N"] == 9) & (ev["budget"] == 25)]
    n10b25 = ev[(ev["strategy"] == "first") & (ev["N"] == 10) & (ev["budget"] == 25)]
    if not n9b25.empty:
        r = n9b25.iloc[0]
        A(f"- **N=9 B=25 first**: lift {r['lift']:.2f}× (95%CI [{r['lift_ci_lo']:.2f}, {r['lift_ci_hi']:.2f}], "
          f"显著={'是' if (r['lift_ci_lo'] > 1 or r['lift_ci_hi'] < 1) else '否'}) — "
          f"{'★ 验证 E48 发现' if r['lift_ci_lo'] > 1.2 else '⚠ 扩展后 lift 衰减或不显著'}")
    if not n10b25.empty:
        r = n10b25.iloc[0]
        A(f"- **N=10 B=25 first**: lift {r['lift']:.2f}× (95%CI [{r['lift_ci_lo']:.2f}, {r['lift_ci_hi']:.2f}])")
    # Best strategy by N=10 B=25
    if not strat.empty:
        sub = strat[(strat["N"] == 10) & (strat["budget"] == 25)].dropna(subset=["lift"])
        if not sub.empty:
            best = sub.loc[sub["lift"].idxmax()]
            A(f"- **N=10 B=25 最优策略**: {best['strategy']} (lift {best['lift']:.2f}×)")

    out_path = RES / "e48b_FINAL.md"
    out_path.write_text("\n".join(out), encoding="utf-8")
    print(f"Wrote: {out_path}")


if __name__ == "__main__":
    main()
