"""E103 — Diagnostic: why every LSTM/xLSTM daily recommendation is a degenerate
order-statistic ladder (`4, 7, 11, 15, ... 73, 77`).

Read-only analysis over ``Data/kl8_data.csv`` + historical
``Forecasted/kl8/*/lstm_predictions.csv``. Writes ``E103_DIAGNOSIS.md`` next to
this file. Pure summary of the *problems* with past recommendations — it does
not modify any model or recommendation.

Run:  .venv/bin/python experiments/e103_orderstat_collapse/diagnose.py
"""

from __future__ import annotations

import csv
import glob
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
DATA = os.path.join(ROOT, "Data", "kl8_data.csv")
PRED_GLOB = os.path.join(ROOT, "Forecasted", "kl8", "20*-*-*", "lstm_predictions.csv")
OUT = os.path.join(HERE, "E103_DIAGNOSIS.md")

NUMC = [f"num_{i}" for i in range(1, 21)]
N_POOL, N_DRAW = 80, 20


def order_stat_ladder(n_pool: int = N_POOL, n_draw: int = N_DRAW) -> np.ndarray:
    """Expected k-th order statistic of ``n_draw`` uniform draws from 1..n_pool."""
    return np.array(
        [round(k * (n_pool + 1) / (n_draw + 1)) for k in range(1, n_draw + 1)],
        dtype=float,
    )


def load_draws() -> pd.DataFrame:
    df = pd.read_csv(DATA)
    df["date"] = pd.to_datetime(df["date"])
    return (
        df.sort_values("issue")
        .drop_duplicates(subset="issue", keep="last")
        .reset_index(drop=True)
    )


def to_occupancy(S: np.ndarray) -> np.ndarray:
    """(T,20) sorted draws -> (T,80) multi-hot occupancy."""
    T = len(S)
    B = np.zeros((T, N_POOL), dtype=float)
    for t in range(T):
        for v in S[t]:
            B[t, int(v) - 1] = 1.0
    return B


def section_per_position(S: np.ndarray) -> tuple[str, float]:
    ladder = order_stat_ladder()
    lines = [
        "## 1. 每个 k01–k20 排序位置 = 围绕阶统计均值的近噪声",
        "",
        "| k | 实测均值 | E[阶统计]=k·81/21 | std | lag-1 自相关 |",
        "|--:|--:|--:|--:|--:|",
    ]
    acs = []
    for k in range(N_DRAW):
        x = S[:, k]
        ac = float(np.corrcoef(x[:-1], x[1:])[0, 1])
        acs.append(abs(ac))
        lines.append(
            f"| {k + 1} | {x.mean():.1f} | {ladder[k]:.1f} | {x.std():.2f} | {ac:+.3f} |"
        )
    mean_ac = float(np.mean(acs))
    lines += [
        "",
        f"**实测均值与 E[阶统计] 几乎完全重合**；平均 |lag-1 自相关| = **{mean_ac:.3f}** "
        "(≈0)。即每条位置曲线长期就是围绕固定阶统计均值的白噪声——按位置回归 (MSE) "
        "只能学到这个均值，于是输出永远是那把等距梯子。",
        "",
    ]
    return "\n".join(lines), mean_ac


def section_cross_position(S: np.ndarray) -> tuple[str, float]:
    adj = [float(np.corrcoef(S[:, k], S[:, k + 1])[0, 1]) for k in range(N_DRAW - 1)]
    mean_adj = float(np.mean(adj))
    lines = [
        "## 2. 短期“位置间相互影响” = 排序伪影，非号码动力学",
        "",
        f"- 相邻位置相关 corr(pos_k, pos_{{k+1}}) 均值 **{mean_adj:.3f}** "
        f"(范围 {min(adj):.3f}–{max(adj):.3f})。",
        "- 这是**排序约束**的几何后果 (pos_k 大 → pos_{k+1} 必然偏大)，"
        "不是号码之间的可预测关系。把它当“信号”是错觉。",
        "",
    ]
    return "\n".join(lines), mean_adj


def section_occupancy(S: np.ndarray) -> tuple[str, float, float]:
    B = to_occupancy(S)
    T = len(B)
    marg = B.mean(0)
    p_cond = []
    for n in range(N_POOL):
        prev = B[:-1, n] == 1
        if prev.sum() > 20:
            p_cond.append(B[1:, n][prev].mean())
    cond = float(np.mean(p_cond))
    lines = [
        "## 3. 每号占位 = 纯 i.i.d. Bernoulli(0.25)（潜在规律的根）",
        "",
        f"- 边际命中率: 均值 **{marg.mean():.4f}** (=20/80=0.25), "
        f"范围 [{marg.min():.3f}, {marg.max():.3f}] (1962 期采样噪声)。",
        f"- 一阶条件 P(今日开|昨日开) = **{cond:.4f}** vs 边际 0.25 "
        f"(Δ = {cond - 0.25:+.4f}) → **昨天对今天零信息**。",
        "",
        "潜在规律就是：**唯一的结构是阶统计几何，号码层面无任何时序/条件信号**。"
        "这同时解释了梯子退化 *和* 为何任何方法都打不过随机 (E89/E90/E101/E102)。",
        "",
    ]
    return "\n".join(lines), float(marg.mean()), cond


def section_model_adds_nothing(df: pd.DataFrame) -> str:
    ladder = order_stat_ladder()
    actual = {
        d.strftime("%Y-%m-%d"): df.loc[i, NUMC].to_numpy(dtype=float)
        for i, d in enumerate(df["date"])
    }
    pred_dev, act_dev, n = [], [], 0
    jacc, prev = [], None
    hit_rates = []
    for p in sorted(glob.glob(PRED_GLOB)):
        date = os.path.basename(os.path.dirname(p))
        if date not in actual:
            continue
        try:
            rows = list(csv.DictReader(open(p)))
        except OSError:
            continue
        if not rows:
            continue
        r = rows[0]
        pred = sorted(
            int(float(v))
            for c, v in r.items()
            if c.startswith("num") and v not in ("", None)
        )
        if len(pred) != 20:
            continue
        pred = np.array(pred, dtype=float)
        act = np.sort(actual[date])
        pred_dev.append(pred - ladder)
        act_dev.append(act - ladder)
        n += 1
        # day-to-day Jaccard + hit rate
        ps = set(int(v) for v in pred)
        if prev is not None:
            jacc.append(len(ps & prev) / len(ps | prev))
        prev = ps
        hit_rates.append(len(ps & set(int(v) for v in act)) / 20.0)

    lines = ["## 4. 模型“几乎零贡献” + 推荐退化量化", ""]
    if n >= 5:
        pd_ = np.concatenate(pred_dev)
        ad_ = np.concatenate(act_dev)
        corr = float(np.corrcoef(pd_, ad_)[0, 1])
        pred_mad = float(np.mean(np.abs(np.array(pred_dev))))
        lines += [
            f"- 历史预测样本: {n} 天。",
            f"- **corr(预测位置偏离梯子, 实际位置偏离梯子) = {corr:+.3f}** "
            "→ ≈0：模型只复现梯子均值，对“实际会偏离到哪”毫无预测力。",
            f"- 预测相对梯子的平均绝对偏离 = **{pred_mad:.2f}** "
            "(梯子本身=0；真实开奖≈4–5) → 预测几乎贴着梯子。",
        ]
        if jacc:
            lines.append(
                f"- 推荐池**日间 Jaccard 均值 = {np.mean(jacc):.2f}** "
                f"(范围 {min(jacc):.2f}–{max(jacc):.2f}) → 几乎天天一样。"
            )
        if hit_rates:
            lines.append(
                f"- 梯子命中率 = **{np.mean(hit_rates):.1%}** ≈ 随机 25% "
                f"(n={len(hit_rates)})。"
            )
    else:
        lines.append(f"- (历史预测样本不足: n={n})")
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    df = load_draws()
    S = df[NUMC].to_numpy(dtype=float)
    T = len(S)

    s1, mean_ac = section_per_position(S)
    s2, mean_adj = section_cross_position(S)
    s3, marg, cond = section_occupancy(S)
    s4 = section_model_adds_nothing(df)

    header = [
        "# E103 诊断 — 历次推荐为何是退化的阶统计梯子",
        "",
        f"> 数据: {T} 期 (`Data/kl8_data.csv`)。只读分析，不改任何模型。",
        "",
        "## 摘要 (TL;DR)",
        "",
        "- **根因**: LSTM/xLSTM 对 20 个**排序号码**做 MSE 回归。无信号数据上 MSE "
        "最优解 = 每位置均值 = 阶统计梯子 `E[k]≈k·81/21`，故输出恒为等距梯子、日间几乎不变。",
        f"- 每位置 lag-1 自相关均值 **{mean_ac:.3f}**；相邻位置相关 **{mean_adj:.3f}** (排序伪影)；"
        f"每号一阶条件 **{cond:.4f}** vs 0.25 (零信息)。",
        "- **结论**: KL8 = i.i.d. Bernoulli(0.25)。修复方向是**每号占位**重构，让输出随数据变化、"
        "不再是假梯子；但这是**纠正退化与诚实度，非提升命中率**——命中率仍≈25% "
        "(唯一已证实 edge 仍是 AG_Chronos2 ~0.265)。",
        "",
    ]
    md = "\n".join(header) + "\n" + "\n".join([s1, s2, s3, s4])
    with open(OUT, "w") as f:
        f.write(md)
    print(f"wrote {OUT}")
    print(
        f"  mean|lag1 ac|={mean_ac:.3f}  adj_corr={mean_adj:.3f}  "
        f"marg={marg:.4f}  cond={cond:.4f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
