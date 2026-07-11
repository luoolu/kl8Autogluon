"""E121 — 真实历史回放: 热/冷/遗漏/趋势排序 × 池大小 (12/10/8) 全对比.

用法: .venv/bin/python -m experiments.e121_pool_shrink.run_replay

数据: Data/kl8_data.csv (全部开奖) + Forecasted/kl8/<date>/ALL_METHODS_PREDICTIONS.json
(每日早晨投票, 早于当晚开奖 → 无泄漏). 输出 results/replay.json + ANALYSIS.md.

判定标准 (E41/E60/E112 的 bar): 某策略的 obs_any_50 Wilson CI 下界必须超过
i.i.d. 理论值, 且经 Bonferroni (8 策略 × 3 尺寸 = 24 检验) 校正后仍显著,
才算真信号; 否则为 null (与 i.i.d. 一致).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "Tools"))
sys.path.insert(0, str(PROJECT_ROOT))

import high_density_pools as hdp  # noqa: E402

from experiments.e121_pool_shrink import core  # noqa: E402

RESULTS_DIR = Path(__file__).resolve().parent / "results"
SIZES = (12, 10, 8)
N_POOLS = 5
N_TESTS = len(core.STRATEGIES) * len(SIZES)  # Bonferroni 分母
Z_BONF = 3.09  # 双侧 ~99.8% ≈ 0.05/24 单侧近似


def theoretical_p_any(size: int, rate: float, n_pools: int = N_POOLS) -> float:
    return hdp.p_any([hdp.p_rate_ge(size, rate)] * n_pools)


def load_votes_by_day(forecast_dir: Path) -> dict[str, dict[int, int]]:
    out: dict[str, dict[int, int]] = {}
    for d in sorted(p.name for p in forecast_dir.iterdir() if p.is_dir()):
        votes = hdp.load_today_votes(d, forecast_dir)
        if votes:
            out[d] = dict(votes)
    return out


def main() -> None:
    draws = hdp.load_draws()
    votes_by_day = load_votes_by_day(hdp.FORECAST_DIR)
    days = sorted(set(draws) & set(votes_by_day))
    print(f"draws={len(draws)}, vote days={len(votes_by_day)}, replay days={len(days)}")

    summary = core.replay(days, draws, votes_by_day, sizes=SIZES, n_pools=N_POOLS)

    rows = []
    for (strat, size), r in sorted(summary.items()):
        theo50 = theoretical_p_any(size, 0.5)
        theo60 = theoretical_p_any(size, 0.6)
        lo, hi = core.binom_ci(r["n_any_50"], r["n_days"])
        lo_b, hi_b = core.binom_ci(r["n_any_50"], r["n_days"], z=Z_BONF)
        rows.append(
            {
                "strategy": strat,
                "pool_size": size,
                "n_days": r["n_days"],
                "n_any_50": r["n_any_50"],
                "n_any_60": r["n_any_60"],
                "obs_any_50": round(r["obs_any_50"], 4),
                "obs_any_60": round(r["obs_any_60"], 4),
                "theo_any_50": round(theo50, 4),
                "theo_any_60": round(theo60, 4),
                "mean_best_rate": round(r["mean_best_rate"], 4),
                "ci95_lo": round(lo, 4),
                "ci95_hi": round(hi, 4),
                "ci_bonf_lo": round(lo_b, 4),
                "ci_bonf_hi": round(hi_b, 4),
                "signal": bool(lo_b > theo50),  # Bonferroni 后 CI 下界越过理论值
                "inside_ci95": bool(lo <= theo50 <= hi),
            }
        )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "replay.json").write_text(
        json.dumps({"n_days": len(days), "rows": rows}, ensure_ascii=False, indent=1)
    )

    # ---- Markdown 分析 ----
    lines = [
        "# E121 缩池研究 — 排序策略 × 池大小 无泄漏回放",
        "",
        f"- 回放天数: **{len(days)}** (投票日 ∩ 开奖日), 池数 = {N_POOLS} (不相交)",
        f"- 检验数: {N_TESTS} (Bonferroni z={Z_BONF})",
        "- 判定: `signal=True` 需 Bonferroni CI 下界 > i.i.d. 理论值",
        "",
        "| 策略 | size | 天数 | any≥50% 观测 | 理论 | 95% CI | mean_best | any≥60% 观测/理论 | 信号 |",
        "|------|-----:|-----:|------------:|-----:|--------|----------:|------------------:|:----:|",
    ]
    n_signals = 0
    for r in sorted(rows, key=lambda x: (x["pool_size"], -x["obs_any_50"])):
        n_signals += r["signal"]
        lines.append(
            f"| {r['strategy']} | {r['pool_size']} | {r['n_days']} "
            f"| {100 * r['obs_any_50']:.2f}% ({r['n_any_50']}) "
            f"| {100 * r['theo_any_50']:.2f}% "
            f"| [{100 * r['ci95_lo']:.1f}, {100 * r['ci95_hi']:.1f}]% "
            f"| {100 * r['mean_best_rate']:.2f}% "
            f"| {100 * r['obs_any_60']:.2f}% / {100 * r['theo_any_60']:.2f}% "
            f"| {'✅' if r['signal'] else '—'} |"
        )
    lines += [
        "",
        f"**通过 Bonferroni 判定的信号数: {n_signals} / {len(rows)}**",
        "",
        "结论写入 ANALYSIS.md 尾部由人工/agent 补充判读.",
    ]
    (RESULTS_DIR / "ANALYSIS.md").write_text("\n".join(lines) + "\n")
    print(f"signals: {n_signals}/{len(rows)} -> {RESULTS_DIR / 'ANALYSIS.md'}")
    for r in sorted(rows, key=lambda x: -x["obs_any_50"])[:8]:
        print(
            f"  {r['strategy']:>20s} size={r['pool_size']:>2d} "
            f"obs50={100 * r['obs_any_50']:6.2f}% theo={100 * r['theo_any_50']:6.2f}% "
            f"ci=[{100 * r['ci95_lo']:.1f},{100 * r['ci95_hi']:.1f}] "
            f"{'SIGNAL' if r['signal'] else ''}"
        )


if __name__ == "__main__":
    main()
