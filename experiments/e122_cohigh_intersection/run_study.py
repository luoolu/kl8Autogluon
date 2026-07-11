"""E122 — 真实面板驱动: 事后共高交集描述 + 事前选择器无泄漏评估.

用法: .venv/bin/python -m experiments.e122_cohigh_intersection.run_study

数据: method_trend_picker.load_panel (全部已计分日的方法池+命中).
输出: results/ANALYSIS.md + study.json.

判定 (E104/E106/E108/E110 的 bar): 事前选择器的交集号逐号命中率
Wilson CI 下界 > 25% 才算超额; 否则 null (共高交集只是事后描述).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "Tools"))
sys.path.insert(0, str(PROJECT_ROOT))

from method_trend_picker import load_panel  # noqa: E402

from experiments.e122_cohigh_intersection import core  # noqa: E402

RESULTS_DIR = Path(__file__).resolve().parent / "results"


def main() -> None:
    dates, per_day, draws = load_panel()
    print(f"panel days: {len(dates)}")

    # -- 事后描述: 共高对多常见, 交集密度多高 (套套逻辑对照) ----------------
    retro_days = 0
    retro_days_with_pair = 0
    retro_pairs = 0
    retro_rate_sum = 0.0
    retro_sizes: list[int] = []
    for d in dates:
        scores = per_day[d]
        drawn = draws.get(d)
        if not drawn:
            continue
        retro_days += 1
        pairs = core.cohigh_pairs_scored(scores, drawn)
        if pairs:
            retro_days_with_pair += 1
            for p in pairs:
                retro_pairs += 1
                retro_rate_sum += p["inter_rate"]
                retro_sizes.append(p["inter_size"])
    retro = {
        "n_days": retro_days,
        "n_days_with_pair": retro_days_with_pair,
        "pct_days_with_pair": round(retro_days_with_pair / retro_days, 4)
        if retro_days
        else 0.0,
        "n_pairs": retro_pairs,
        "mean_inter_rate": round(retro_rate_sum / retro_pairs, 4)
        if retro_pairs
        else 0.0,
        "mean_inter_size": round(sum(retro_sizes) / len(retro_sizes), 1)
        if retro_sizes
        else 0.0,
    }
    print("retrospective:", retro)

    # -- 事前选择器 walk-forward ------------------------------------------
    exante = [
        core.exante_replay(per_day, dates, draws, selector=s) for s in core.SELECTORS
    ]
    for r in exante:
        r["beats_25"] = bool(r["ci95"][0] > 0.25)
        print(
            f"  {r['selector']:>15s}: days={r['n_days']} nums={r['n_numbers']} "
            f"rate={r['rate']:.4f} ci={r['ci95']} day50={r['n_day50']} "
            f"{'BEATS 25%' if r['beats_25'] else 'null'}"
        )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "study.json").write_text(
        json.dumps(
            {"retrospective": retro, "exante": exante}, ensure_ascii=False, indent=1
        )
    )

    lines = [
        "# E122 当日共高方法交集 — 事后描述 vs 事前兑现",
        "",
        "## 事后 (开奖后才知道): 共高对与交集密度",
        "",
        f"- 面板天数: {retro['n_days']}; 存在共高对 (双方 ≥50%) 的天数: "
        f"**{retro['n_days_with_pair']}** ({100 * retro['pct_days_with_pair']:.1f}%)",
        f"- 共高对总数 {retro['n_pairs']}, 交集平均大小 {retro['mean_inter_size']}, "
        f"交集平均密度 **{100 * retro['mean_inter_rate']:.1f}%**",
        "- ⚠️ 密度高是**套套逻辑**: 选择条件 (双方 ≥10/20 命中) 已经包含结果, "
        "交集号大多正是当天开出的号 — 事后才能圈出, 无法下注。",
        "",
        "## 事前 (早晨可执行): 无泄漏选择器 walk-forward",
        "",
        "| 选择器 | 天数 | 交集号总数 | 命中 | 逐号命中率 | 95% CI | 交集≥50%天数 | 判定 |",
        "|--------|-----:|-----------:|-----:|-----------:|--------|-------------:|:----:|",
    ]
    for r in exante:
        lines.append(
            f"| {r['selector']} | {r['n_days']} | {r['n_numbers']} | {r['n_hits']} "
            f"| **{100 * r['rate']:.2f}%** | [{100 * r['ci95'][0]:.1f}, "
            f"{100 * r['ci95'][1]:.1f}]% | {r['n_day50']} "
            f"| {'✅ 超额' if r['beats_25'] else '— null'} |"
        )
    lines += [
        "",
        "判定标准: CI 下界 > 25% (i.i.d. 基线) 才算超额收益。",
    ]
    (RESULTS_DIR / "ANALYSIS.md").write_text("\n".join(lines) + "\n")
    print(f"-> {RESULTS_DIR / 'ANALYSIS.md'}")


if __name__ == "__main__":
    main()
