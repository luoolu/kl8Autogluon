#!/usr/bin/env python3
"""E134 — lstm_predictions_cov 每日变化 × 可视化分析 (kl8).

用户 (2026-07-17): 充分分析 lstm_predictions_cov 的每日变化、每种方法 (配置)
结果的可视化分析 — 交点、遗漏点、多日交集、冷热号等; 肉眼观察感觉能抓出一些
当日的高概率号码。

本工具把"肉眼观察"变成可复现的量化面板 (全部无泄漏回放验证):

  1. **每日变化**: 每个 h*_w* 配置今日池 vs 昨日池的 Jaccard 稳定度 —
     哪些配置在"换血"、哪些在坚持。
  2. **交点 (共识)**: 当日获 ≥85% 配置投票的号 = 共识号; 追踪逐号连续在榜
     天数 (streak)、今日新进 (昨日不在) 与掉出。
  3. **多日交集**: 共识号的 2 日 / 3 日交集 (今日∩昨日∩前日)。
  4. **遗漏点 × 冷热叠加**: 共识号叠加近30期冷热带 + 近7期未出 (短冷) +
     全史遗漏期数 — 其中 **共识∩近7期未出** 单列追踪 (仅作观察)。
  5. **热力图**: 80 号 × 最近 N 天的投票比例矩阵 PNG, 叠加实际开奖标记,
     肉眼看到的"横向亮带 + 命中点"在这里一览无余。
  6. **20 条位置曲线** (用户 follow-up): 把每期开奖 20 个号排序后视为
     20 条固定曲线 (位置 1..20 走势); 今日全部配置的预测同样排序后"接上"
     曲线末端 — 灰点 = 各配置, 红点 = 位置中位共识; 每个位置的预测共识带
     (min/中位/max) vs 历史位置带 (均值±σ) 列表量化, 位置中位池入回放。
  7. **回放验证**: 各信号 (满共识/2日/3日交集/新进/掉出/共识∩冷7/共识∩热/
     位置中位池) 的历史命中率 vs 25% 基线 + 二项检验 p 值, 全部
     walk-forward 无泄漏。

诚实数学 (E104-E133, 20+ 次独立确认 i.i.d. Bernoulli(0.25)):
- 逐号事前命中率恒 25%; 至今回放里 "共识∩近7期未出" ~50%+ 的命中率样本量
  仅 ~30, 且经过了网格挑选 (多重比较), 大概率是小样本波动 — 本工具持续
  前向追踪该信号, 只有长期稳定显著才值得升级结论;
- 全历史"近7期未出"冷号基线 = 25.4% ≈ 25%, 冷号本身没有边 (赌徒谬误);
- 任何解读都不改变 KL8 返奖率 ~57.5%; 这是**排序/缩票观察面板**, 不是概率优势。

输出: Forecasted/kl8/<date>/LSTM_COV_VISUAL.md + lstm_cov_visual.json
      + lstm_cov_heatmap.png + lstm_cov_position_curves.png
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import date
from math import exp, lgamma, log
from pathlib import Path

import pandas as pd

from confidence_core import (
    _temp_label,
    hot_cold_counts,
    load_draws,
    overdue_gaps,
)
from method_trend_picker import FORECAST_DIR

# --------------------------------------------------------------------------- #
# tunables                                                                    #
# --------------------------------------------------------------------------- #
CSV_NAME = "lstm_predictions_cov.csv"
CONSENSUS_FRAC = 0.85  # ≥85% 配置投票 → 共识号
COLD_WIN = 7  # "短冷" = 最近 7 期未开出
HEATMAP_DAYS = 30  # 热力图最近 N 天
CURVE_DAYS = 30  # 位置曲线图最近 N 期开奖
BASELINE = 0.25  # 逐号事前命中率 (i.i.d.)
N_DRAWN = 20  # 每期开出 20 个号 → 20 条位置曲线


# --------------------------------------------------------------------------- #
# loading                                                                     #
# --------------------------------------------------------------------------- #
def load_cov_pools(date_dir: Path) -> dict[str, frozenset[int]]:
    """读取单日 lstm_predictions_cov.csv → {config: pool}."""
    csv_path = date_dir / CSV_NAME
    if not csv_path.exists():
        return {}
    df = pd.read_csv(csv_path)
    label_col = "window" if "window" in df.columns else df.columns[0]
    num_cols = [c for c in df.columns if c.startswith("num_")]
    out: dict[str, frozenset[int]] = {}
    for _, row in df.iterrows():
        pool = frozenset(int(row[c]) for c in num_cols if pd.notna(row[c]))
        if pool:
            out[str(row[label_col])] = pool
    return out


def load_cov_panel(
    forecast_dir: Path = FORECAST_DIR,
) -> tuple[list[str], dict[str, dict[str, frozenset[int]]]]:
    """全部含 cov 预测的日期 (升序) 及各日 {config: pool}."""
    days: list[str] = []
    panel: dict[str, dict[str, frozenset[int]]] = {}
    for csv_path in sorted(forecast_dir.glob(f"*/{CSV_NAME}")):
        d = csv_path.parent.name
        pools = load_cov_pools(csv_path.parent)
        if pools:
            days.append(d)
            panel[d] = pools
    return days, panel


# --------------------------------------------------------------------------- #
# pure helpers                                                                #
# --------------------------------------------------------------------------- #
def vote_counts(pools: dict[str, frozenset[int]]) -> Counter:
    c: Counter = Counter()
    for pool in pools.values():
        for n in pool:
            c[n] += 1
    return c


def consensus_set(
    pools: dict[str, frozenset[int]], frac: float = CONSENSUS_FRAC
) -> set[int]:
    """当日获 ≥frac 比例配置投票的号 (交点/共识)."""
    if not pools:
        return set()
    cnt = vote_counts(pools)
    thr = frac * len(pools)
    return {n for n, v in cnt.items() if v >= thr}


def jaccard(a: frozenset[int] | set[int], b: frozenset[int] | set[int]) -> float:
    union = set(a) | set(b)
    return len(set(a) & set(b)) / len(union) if union else 0.0


def config_stability(
    today: dict[str, frozenset[int]], prev: dict[str, frozenset[int]]
) -> list[dict]:
    """每个配置今日 vs 昨日的 Jaccard (换血度), 升序 = 变化最大在前."""
    rows = [
        {
            "config": cfg,
            "jaccard": round(jaccard(today[cfg], prev[cfg]), 3),
            "changed": sorted(today[cfg] - prev[cfg]),
        }
        for cfg in sorted(set(today) & set(prev))
    ]
    rows.sort(key=lambda r: (r["jaccard"], r["config"]))
    return rows


def consensus_streaks(days: list[str], panel: dict, upto: str) -> Counter:
    """截至 ``upto`` (含) 每个号连续处于共识的天数."""
    streak: Counter = Counter()
    for d in days:
        if d > upto:
            break
        cons = consensus_set(panel[d])
        for n in list(streak):
            if n not in cons:
                del streak[n]
        for n in cons:
            streak[n] += 1
    return streak


def recent_unseen(
    draws: dict[str, frozenset[int]], target_date: str, win: int = COLD_WIN
) -> set[int]:
    """最近 ``win`` 期 (严格早于 target_date) 从未开出的号 — 短冷/遗漏点."""
    prev = sorted(d for d in draws if d < target_date)[-win:]
    seen: set[int] = set().union(*[draws[d] for d in prev]) if prev else set()
    return set(range(1, 81)) - seen


def position_rows(pools: dict[str, frozenset[int]]) -> list[list[int]]:
    """每个配置的池排序为 20 个位置值 → n_cfg × 20 (只保留标准 size-20 池)."""
    return [sorted(p) for p in pools.values() if len(p) == N_DRAWN]


def position_consensus(pools: dict[str, frozenset[int]]) -> list[int]:
    """逐位置取全部配置的中位数 → 20 个"位置共识"值 (可能含重复)."""
    rows = position_rows(pools)
    if not rows:
        return []
    out = []
    for k in range(N_DRAWN):
        vals = sorted(r[k] for r in rows)
        out.append(vals[len(vals) // 2])
    return out


def position_bands(
    pools: dict[str, frozenset[int]],
) -> list[dict]:
    """每个位置的配置共识带: min / 中位 / max / 极差 (窄带 = 各方法高度一致)."""
    rows = position_rows(pools)
    bands: list[dict] = []
    for k in range(N_DRAWN):
        vals = sorted(r[k] for r in rows)
        bands.append(
            {
                "pos": k + 1,
                "min": vals[0],
                "median": vals[len(vals) // 2],
                "max": vals[-1],
                "spread": vals[-1] - vals[0],
            }
        )
    return bands


def historical_position_stats(
    draws: dict[str, frozenset[int]], target_date: str
) -> list[dict]:
    """历史 (严格早于 target_date) 每个位置的均值±σ — 20 条曲线的"固定带"."""
    prev = sorted(d for d in draws if d < target_date)
    cols: list[list[int]] = [[] for _ in range(N_DRAWN)]
    for d in prev:
        for k, n in enumerate(sorted(draws[d])):
            cols[k].append(n)
    out: list[dict] = []
    for k, vals in enumerate(cols):
        if not vals:
            out.append({"pos": k + 1, "mean": None, "std": None})
            continue
        m = sum(vals) / len(vals)
        var = sum((v - m) ** 2 for v in vals) / len(vals)
        out.append({"pos": k + 1, "mean": round(m, 1), "std": round(var**0.5, 1)})
    return out


def binom_p_ge(n: int, k: int, p: float = BASELINE) -> float:
    """单边二项检验 P(X ≥ k | n, p) — 对数空间计算, 大 n 不溢出."""
    if n <= 0 or k <= 0:
        return 1.0
    lp, lq = log(p), log(1 - p)
    total = 0.0
    for i in range(k, n + 1):
        lg = lgamma(n + 1) - lgamma(i + 1) - lgamma(n - i + 1)
        total += exp(lg + i * lp + (n - i) * lq)
    return min(total, 1.0)


def bh_q_values(p_values: list[float]) -> list[float]:
    """Benjamini–Hochberg q 值 (与输入同序): q_(i) = min_{j≥i} p_(j)·m/j, 上限 1."""
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    q = [1.0] * m
    running = 1.0
    for rank in range(m, 0, -1):
        idx = order[rank - 1]
        running = min(running, p_values[idx] * m / rank)
        q[idx] = running
    return q


# --------------------------------------------------------------------------- #
# walk-forward signal backtest (no leakage)                                   #
# --------------------------------------------------------------------------- #
SIGNAL_ORDER = [
    "满共识(≥85%)",
    "2日交集",
    "3日交集",
    "新进共识",
    "掉出共识",
    "共识∩冷7(近7期未出)",
    "共识∩热(近30期热带)",
    "位置中位池(20曲线接线)",
]


def signal_sets(
    days: list[str],
    panel: dict,
    draws: dict[str, frozenset[int]],
    i: int,
) -> dict[str, set[int]]:
    """第 ``i`` 天的各信号号集合 — 只用当日早晨的池 + 严格更早的开奖史."""
    d = days[i]
    cons = consensus_set(panel[d])
    out: dict[str, set[int]] = {"满共识(≥85%)": cons}
    if i >= 1:
        prev_cons = consensus_set(panel[days[i - 1]])
        out["2日交集"] = cons & prev_cons
        out["新进共识"] = cons - prev_cons
        out["掉出共识"] = prev_cons - cons
        if i >= 2:
            out["3日交集"] = cons & prev_cons & consensus_set(panel[days[i - 2]])
    cold = recent_unseen(draws, d)
    out["共识∩冷7(近7期未出)"] = cons & cold
    hotcold = hot_cold_counts(draws, d)
    out["共识∩热(近30期热带)"] = {
        n for n in cons if _temp_label(hotcold.get(n, 0), hotcold) == "热"
    }
    out["位置中位池(20曲线接线)"] = set(position_consensus(panel[d]))
    return out


def backtest_signals(
    days: list[str], panel: dict, draws: dict[str, frozenset[int]]
) -> dict[str, dict]:
    """各信号历史命中率 vs 25% 基线 (walk-forward, 无泄漏)."""
    agg: dict[str, list[int]] = {k: [0, 0] for k in SIGNAL_ORDER}
    for i, d in enumerate(days):
        if d not in draws:
            continue
        for key, nums in signal_sets(days, panel, draws, i).items():
            for n in nums:
                agg[key][1] += 1
                agg[key][0] += 1 if n in draws[d] else 0
    out: dict[str, dict] = {}
    for key in SIGNAL_ORDER:
        h, t = agg[key]
        out[key] = {
            "hits": h,
            "n": t,
            "rate": round(h / t, 4) if t else None,
            "p_value": round(binom_p_ge(t, h), 4) if t else None,
        }
    return out


# --------------------------------------------------------------------------- #
# today's candidate board                                                     #
# --------------------------------------------------------------------------- #
def today_candidates(
    days: list[str],
    panel: dict,
    draws: dict[str, frozenset[int]],
    target_date: str,
) -> list[dict]:
    """今日逐号观察板: 票数 + 连续共识天数 + 冷热/遗漏 + 信号标签."""
    pools = panel[target_date]
    cnt = vote_counts(pools)
    n_cfg = len(pools)
    cons = consensus_set(pools)
    idx = days.index(target_date)
    prev_cons = consensus_set(panel[days[idx - 1]]) if idx >= 1 else set()
    cons3 = (
        cons & prev_cons & consensus_set(panel[days[idx - 2]]) if idx >= 2 else set()
    )
    streaks = consensus_streaks(days, panel, target_date)
    cold = recent_unseen(draws, target_date)
    hotcold = hot_cold_counts(draws, target_date)
    gaps = overdue_gaps(draws, target_date)
    rows: list[dict] = []
    for n, v in cnt.items():
        tags = []
        if n in cons:
            tags.append("共识")
        if n in cons and n in cold:
            tags.append("★冷7交点")
        if n in cons3:
            tags.append("3日交集")
        if n in cons and n not in prev_cons:
            tags.append("新进")
        rows.append(
            {
                "number": n,
                "votes": v,
                "vote_frac": round(v / n_cfg, 3),
                "streak": streaks.get(n, 0),
                "temp": _temp_label(hotcold.get(n, 0), hotcold),
                "recent30": hotcold.get(n, 0),
                "gap": gaps.get(n),
                "cold7": n in cold,
                "tags": tags,
            }
        )
    rows.sort(key=lambda r: (-r["votes"], -r["streak"], r["number"]))
    return rows


# --------------------------------------------------------------------------- #
# position curves — 历史开奖 20 条固定曲线 + 今日预测"接线"                    #
# --------------------------------------------------------------------------- #
def render_position_curves(
    panel: dict,
    draws: dict[str, frozenset[int]],
    target_date: str,
    out_png: Path,
    last_n: int = CURVE_DAYS,
) -> Path | None:
    """历史每期 20 个开奖号排序后的 20 条曲线, 末端接上今日全部配置的预测.

    灰点云 = 各配置逐位置预测, 红点 = 位置中位共识, 彩线 = 历史 20 条固定曲线;
    肉眼即可看出哪些位置的预测紧贴曲线延长线 (窄带), 哪些发散 (宽带)。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    hist = sorted(d for d in draws if d < target_date)[-last_n:]
    if not hist:
        return None
    x_hist = np.arange(len(hist))
    x_pred = len(hist)  # 今日 = 曲线末端右侧一格
    fig, ax = plt.subplots(figsize=(max(10, len(hist) * 0.4), 12))
    cmap = plt.get_cmap("viridis", N_DRAWN)
    curves = np.array([sorted(draws[d]) for d in hist])  # n_days × 20
    for k in range(N_DRAWN):
        ax.plot(x_hist, curves[:, k], "-o", ms=2.5, lw=1, color=cmap(k), alpha=0.85)
    rows = position_rows(panel[target_date])
    for r in rows:  # 灰点云: 各配置的 20 个位置值
        ax.plot([x_pred] * N_DRAWN, r, "o", ms=3, color="grey", alpha=0.25)
    med = position_consensus(panel[target_date])
    if med:
        ax.plot([x_pred] * N_DRAWN, med, "o", ms=6, color="red", zorder=5)
        for k in range(N_DRAWN):  # 虚线把曲线末端与红点相接
            ax.plot(
                [x_hist[-1], x_pred],
                [curves[-1, k], med[k]],
                "--",
                lw=0.8,
                color=cmap(k),
                alpha=0.6,
            )
    ax.set_xticks(
        list(x_hist) + [x_pred], [d[5:] for d in hist] + [f"{target_date[5:]}*"]
    )
    ax.tick_params(axis="x", rotation=90, labelsize=7)
    ax.set_yticks(range(0, 81, 5))
    ax.set_ylim(0, 81)
    ax.grid(True, axis="y", alpha=0.2)
    ax.set_title(
        f"20 position curves of sorted draws (last {len(hist)}) + today's "
        "lstm_cov predictions  grey = configs, red = position-median consensus"
    )
    fig.tight_layout()
    fig.savefig(out_png, dpi=120)
    plt.close(fig)
    return out_png


# --------------------------------------------------------------------------- #
# heatmap                                                                     #
# --------------------------------------------------------------------------- #
def render_heatmap(
    days: list[str],
    panel: dict,
    draws: dict[str, frozenset[int]],
    target_date: str,
    out_png: Path,
    last_n: int = HEATMAP_DAYS,
) -> Path | None:
    """80 号 × 最近 N 天投票比例热力图, 叠加实际开奖 (白点) 与共识∩冷7 (青框)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    upto = [d for d in days if d <= target_date][-last_n:]
    if not upto:
        return None
    mat = np.zeros((80, len(upto)))
    for j, d in enumerate(upto):
        pools = panel[d]
        cnt = vote_counts(pools)
        for n in range(1, 81):
            mat[n - 1, j] = cnt.get(n, 0) / len(pools)
    fig, ax = plt.subplots(figsize=(max(8, len(upto) * 0.42), 16))
    ax.imshow(mat, aspect="auto", cmap="YlOrRd", vmin=0, vmax=1)
    for j, d in enumerate(upto):
        if d in draws:  # 实际开奖 → 白点
            for n in draws[d]:
                ax.plot(j, n - 1, "o", ms=3, color="white", mec="black", mew=0.3)
        cons_cold = consensus_set(panel[d]) & recent_unseen(draws, d)
        for n in cons_cold:  # 共识∩冷7 → 青色方框
            ax.add_patch(
                plt.Rectangle(
                    (j - 0.5, n - 1.5), 1, 1, fill=False, edgecolor="cyan", lw=1.2
                )
            )
    ax.set_yticks(range(0, 80, 5), [f"{n + 1:02d}" for n in range(0, 80, 5)])
    ax.set_xticks(range(len(upto)), [d[5:] for d in upto], rotation=90, fontsize=7)
    ax.set_title(
        f"lstm_cov vote fraction (rows=1..80, cols=last {len(upto)} days)  "
        "white dot = actual draw, cyan box = consensus x cold7"
    )
    fig.tight_layout()
    fig.savefig(out_png, dpi=120)
    plt.close(fig)
    return out_png


# --------------------------------------------------------------------------- #
# build + render                                                              #
# --------------------------------------------------------------------------- #
def build(target_date: str, forecast_dir: Path = FORECAST_DIR) -> dict | None:
    days, panel = load_cov_panel(forecast_dir)
    if target_date not in panel:
        print(f"[lstm_cov_visual] no {CSV_NAME} for {target_date}; skip")
        return None
    draws = load_draws()
    idx = days.index(target_date)
    prev_d = days[idx - 1] if idx >= 1 else None
    stability = config_stability(panel[target_date], panel[prev_d]) if prev_d else []
    sig_today = signal_sets(days, panel, draws, idx)
    return {
        "date": target_date,
        "prev_date": prev_d,
        "n_configs": len(panel[target_date]),
        "n_days_panel": len(days),
        "config_stability": stability,
        "signals_today": {k: sorted(v) for k, v in sig_today.items()},
        "signal_backtest": backtest_signals(days[:idx], panel, draws),  # E152: < target
        "candidates": today_candidates(days, panel, draws, target_date),
        "position_bands": position_bands(panel[target_date]),
        "position_hist": historical_position_stats(draws, target_date),
        "position_median": position_consensus(panel[target_date]),
    }


def _fmt_nums(nums: list[int]) -> str:
    return "  ".join(f"{n:02d}" for n in nums) if nums else "—"


def render_md(
    block: dict, heatmap_name: str | None, curves_name: str | None = None
) -> str:
    d = block["date"]
    bt = block["signal_backtest"]
    sig = block["signals_today"]
    lines = [
        f"# lstm_cov 每日变化 × 可视化分析 (E134) — {d}",
        "",
        f"> 面板: {block['n_days_panel']} 天 × {block['n_configs']} 个 LSTM-cov "
        f"配置; 共识 = 当日 ≥{CONSENSUS_FRAC:.0%} 配置投票; 冷7 = 近 {COLD_WIN} "
        "期未开出。全部信号 walk-forward 回放, 无泄漏。",
        ">",
        "> ⚠️ **诚实声明**: 逐号事前命中率恒 25% (i.i.d., E104+ 20+ 次确认); "
        "全历史冷7基线 25.4% ≈ 25% — 冷号本身没有边。下表个别信号高于 25% 且 "
        "p 值小, 但样本量小且经过组合挑选 (多重比较), 应视为**待前向验证的观察**"
        "而非概率优势; KL8 返奖率 ~57.5% 不变。",
        "",
        "## 🎯 今日信号号码 (交点 / 多日交集 / 遗漏点 / 冷热叠加)",
        "",
        "| 信号 | 今日号码 | 历史命中率 | 样本 n | 二项 p | BH q | 基线 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    tested = [k for k in SIGNAL_ORDER if bt[k]["p_value"] is not None]
    q_by_key = dict(zip(tested, bh_q_values([bt[k]["p_value"] for k in tested])))
    for key in SIGNAL_ORDER:
        st = bt[key]
        nums = sig.get(key, [])
        rate = f"{st['rate']:.1%}" if st["rate"] is not None else "—"
        pv = f"{st['p_value']:.3f}" if st["p_value"] is not None else "—"
        qv = f"{q_by_key[key]:.3f}" if key in q_by_key else "—"
        lines.append(
            f"| {key} | `{_fmt_nums(nums)}` | {rate} | {st['n']} | {pv} | {qv} | 25% |"
        )
    cold7_today = sig.get("共识∩冷7(近7期未出)", [])
    lines += [
        "",
        "> 注: 逐日回放无泄漏, 但这些信号规则本身是看过同一段历史后挑出来的 "
        "(规则选择在样本内), 各行不是独立检验; 且 "
        f"{len(tested)} 行同时比较 — 「二项 p」未做多重比较校正, 「BH q」只校正"
        "表内这几行 (Benjamini–Hochberg), 未计入当初挑选时试过的其它组合。",
        "",
        f"**今日「共识∩冷7」交点**: `{_fmt_nums(cold7_today)}` — 肉眼在热力图上即 "
        "**青框落在横向亮带上的号**; 仅作观察, 不是概率优势。",
        "",
        "## 📋 今日逐号观察板 Top-20 (票数 × 连续共识天数 × 冷热/遗漏)",
        "",
        "| 号码 | 票数 | 票率 | 连续共识 | 冷热 | 近30期 | 遗漏 | 标签 |",
        "|---:|---:|---:|---:|:--:|---:|---:|---|",
    ]
    for r in block["candidates"][:20]:
        gap = r["gap"]
        lines.append(
            f"| **{r['number']:02d}** | {r['votes']} | {r['vote_frac']:.0%} "
            f"| {r['streak']}天 | {r['temp']} | {r['recent30']} "
            f"| {f'{gap}期' if gap is not None else '从未'} "
            f"| {' '.join(t.lstrip('★') for t in r['tags']) or '—'} |"
        )
    med = block.get("position_median") or []
    if med:
        lines += [
            "",
            "## 📈 20 条位置曲线接线 (历史开奖排序 = 20 条固定曲线)",
            "",
            "每期开奖 20 个号排序后即 20 条走势曲线; 今日全部配置的预测同样排序"
            '后"接上"曲线末端 — 逐位置取中位数 = **位置中位池** (红点):',
            "",
            f"**位置中位池 (去重)**: `{_fmt_nums(sorted(set(med)))}`",
            "",
            "| 位置 | 配置带 min~max | 带宽 | 中位 | 历史带 μ±σ |",
            "|---:|---:|---:|---:|---:|",
        ]
        hist = {h["pos"]: h for h in block.get("position_hist", [])}
        for b in block["position_bands"]:
            h = hist.get(b["pos"], {})
            mu, sd = h.get("mean"), h.get("std")
            lines.append(
                f"| {b['pos']} | {b['min']:02d}~{b['max']:02d} | {b['spread']} "
                f"| **{b['median']:02d}** "
                f"| {f'{mu}±{sd}' if mu is not None else '—'} |"
            )
        lines += [
            "",
            "- **带宽窄的位置 = 各配置高度一致** (预测紧贴曲线延长线), 宽带位置"
            '发散 — 这就是"结合多方法可视化缩小范围"的量化版;',
            "- 位置中位池的回放命中率见上方信号表 (「位置中位池(20曲线接线)」行), "
            "每条曲线长期仍是 25% 噪声, 中位只是稳健的后处理聚合。",
        ]
        if curves_name:
            lines += ["", f"![position curves]({curves_name})"]
    lines += [
        "",
        "## 🔀 配置每日换血度 (今日 vs 昨日 Jaccard, 变化最大在前)",
        "",
    ]
    if block["config_stability"]:
        lines += [
            "| 配置 | Jaccard | 今日新换入的号 |",
            "|---|---:|---|",
        ]
        for r in block["config_stability"][:10]:
            lines.append(
                f"| {r['config']} | {r['jaccard']:.2f} | `{_fmt_nums(r['changed'])}` |"
            )
        js = [r["jaccard"] for r in block["config_stability"]]
        lines.append("")
        lines.append(
            f"- 全部 {len(js)} 个配置的中位 Jaccard = "
            f"{sorted(js)[len(js) // 2]:.2f} — 低 Jaccard 配置在大幅换血, "
            "其新换入且立即获共识的号即「新进共识」信号。"
        )
    else:
        lines.append("- (无昨日面板, 首日无换血度)")
    if heatmap_name:
        lines += [
            "",
            "## 🖼️ 热力图 (肉眼观察版)",
            "",
            f"![lstm_cov heatmap]({heatmap_name})",
            "",
            "- 行 = 号码 01..80, 列 = 最近交易日; 颜色深 = 当日获票比例高 "
            "(横向亮带 = 连续多日共识);",
            "- **白点** = 实际开奖号; **青框** = 当日「共识∩冷7」信号 — "
            "青框次日变白点的频率即该信号的真实命中率 (见上表)。",
        ]
    lines += [
        "",
        "- 信号命中率的置信区间随样本增大而收紧; 只有长期稳定显著才值得升级结论。",
        f"*generated by lstm_cov_visual_analyzer.py (E134) — {date.today().isoformat()}*",
    ]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- #
# IO                                                                          #
# --------------------------------------------------------------------------- #
def generate(target_date: str, forecast_dir: Path = FORECAST_DIR) -> Path | None:
    block = build(target_date, forecast_dir)
    if block is None:
        return None
    days, panel = load_cov_panel(forecast_dir)
    draws = load_draws()
    out_dir = forecast_dir / target_date
    out_dir.mkdir(parents=True, exist_ok=True)
    png = out_dir / "lstm_cov_heatmap.png"
    heatmap = render_heatmap(days, panel, draws, target_date, png)
    curves_png = out_dir / "lstm_cov_position_curves.png"
    curves = render_position_curves(panel, draws, target_date, curves_png)
    md = out_dir / "LSTM_COV_VISUAL.md"
    md.write_text(
        render_md(
            block,
            png.name if heatmap else None,
            curves_png.name if curves else None,
        ),
        encoding="utf-8",
    )
    json.dump(
        block,
        open(out_dir / "lstm_cov_visual.json", "w"),
        ensure_ascii=False,
        indent=1,
    )
    print(f"[lstm_cov_visual] analysis -> {md}")
    return md


def main() -> None:
    ap = argparse.ArgumentParser(description="E134 lstm_cov 每日变化可视化分析")
    ap.add_argument("--date", default=date.today().isoformat())
    args = ap.parse_args()
    generate(args.date)


if __name__ == "__main__":
    main()
