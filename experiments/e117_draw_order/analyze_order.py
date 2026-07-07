"""E117: 出球顺序(cqzs)信号分析 — 快乐8.

检验假设:
  H1 位置均匀性: 每个号码在 20 个出球位置上是否均匀分布(卡方检验, 机器物理偏差探测)。
  H2 位置-号码偏差: 特定号码是否偏爱先出/后出(平均出球位置 vs 10.5, Bonferroni 校正)。
  H3 顺序可预测性(核心): 昨日"先出球"(pos 1-5)与"后出球"(pos 16-20)的号码
     次日命中率是否偏离 25% 基线(无泄漏逐日回测 + 95% Wilson CI)。
  H4 位置对转移: 昨日出球位置 -> 次日是否出现的 logistic 关联(点双列相关)。
  H5 出球顺序曲线形状: 顺序序列的折返数/上升率等形状特征与次日重合数的相关性。

输出: experiments/e117_draw_order/e117_results/order_analysis.md
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

BASE = Path(__file__).parent
OUT_DIR = BASE / "e117_results"
OUT_DIR.mkdir(exist_ok=True)
RNG = np.random.default_rng(42)

P_BASE = 0.25  # 每号 20/80


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return (center - half, center + half)


def load() -> pd.DataFrame:
    df = (
        pd.read_csv(BASE / "draw_order.csv").sort_values("issue").reset_index(drop=True)
    )
    return df


def validate(df: pd.DataFrame, lines: list[str]) -> pd.DataFrame:
    local = pd.read_csv(BASE.parent.parent / "Data" / "kl8_data.csv")
    merged = df.merge(local[[f"num_{i}" for i in range(1, 21)] + ["issue"]], on="issue")
    pos_cols = [f"pos_{i}" for i in range(1, 21)]
    num_cols = [f"num_{i}" for i in range(1, 21)]
    order_sets = merged[pos_cols].apply(lambda r: tuple(sorted(r)), axis=1)
    local_sets = merged[num_cols].apply(lambda r: tuple(sorted(r)), axis=1)
    ok = order_sets == local_sets
    match = ok.mean()
    bad_issues = merged.loc[~ok, "issue"].tolist()
    lines.append(
        f"- 数据校验: {len(merged)} 期与本地 kl8_data.csv 交叉核对, 集合一致率 = {match:.4%}"
    )
    if bad_issues:
        lines.append(f"- 剔除 {len(bad_issues)} 期源站笔误（单号差异）: {bad_issues}")
    assert match > 0.99, "出球顺序数据与本地开奖数据大面积不一致!"
    return df[~df["issue"].isin(bad_issues)].reset_index(drop=True)


def h1_position_uniformity(df: pd.DataFrame, lines: list[str]) -> None:
    """每个位置上号码分布的卡方检验(整体)."""
    pos_cols = [f"pos_{i}" for i in range(1, 21)]
    pvals = []
    for c in pos_cols:
        obs = df[c].value_counts().reindex(range(1, 81), fill_value=0).values
        # 每位置各号码期望 = N/80 (近似; 忽略同期不重复约束的位置间弱相关)
        chi2, p = stats.chisquare(obs)
        pvals.append(p)
    lines.append("\n### H1 位置均匀性（每个出球位置的号码分布卡方检验）\n")
    lines.append(f"- 20 个位置的卡方 p 值范围: [{min(pvals):.4f}, {max(pvals):.4f}]")
    n_sig = sum(p < 0.05 / 20 for p in pvals)
    lines.append(f"- Bonferroni(α=0.05/20) 显著位置数: {n_sig} / 20")
    lines.append(
        "- 结论: "
        + (
            "存在位置偏差 ⚠️"
            if n_sig > 0
            else "所有位置的号码分布与均匀一致，无机器物理偏差证据 ✅"
        )
    )


def h2_number_position_bias(df: pd.DataFrame, lines: list[str]) -> None:
    """每个号码的平均出球位置是否偏离 10.5."""
    pos_cols = [f"pos_{i}" for i in range(1, 21)]
    long = df.melt(
        id_vars=["issue"], value_vars=pos_cols, var_name="pos", value_name="num"
    )
    long["p"] = long["pos"].str.replace("pos_", "").astype(int)
    rows = []
    for num, g in long.groupby("num"):
        t, p = stats.ttest_1samp(g["p"], 10.5)
        rows.append((num, len(g), g["p"].mean(), p))
    res = pd.DataFrame(rows, columns=["num", "n", "mean_pos", "pval"]).sort_values(
        "pval"
    )
    n_sig = (res["pval"] < 0.05 / 80).sum()
    lines.append("\n### H2 号码-位置偏差（平均出球位置 vs 10.5）\n")
    lines.append(f"- 显著偏差号码数 (Bonferroni α=0.05/80): {n_sig} / 80")
    top = res.head(5)
    lines.append("- 最偏离的 5 个号码 (未校正): ")
    for _, r in top.iterrows():
        lines.append(
            f"  - 号码 {int(r['num']):02d}: 平均位置 {r['mean_pos']:.2f} (n={int(r['n'])}, p={r['pval']:.4f})"
        )
    lines.append(
        "- 结论: "
        + ("存在号码-位置偏差 ⚠️" if n_sig > 0 else "无任何号码显著偏爱先出/后出 ✅")
    )


def h3_order_predictivity(df: pd.DataFrame, lines: list[str]) -> None:
    """昨日先出/后出号码的次日命中率(无泄漏)."""
    pos_cols = [f"pos_{i}" for i in range(1, 21)]
    arr = df[pos_cols].values  # (T, 20) 按出球顺序
    buckets = {
        "先出球 pos1-5": (0, 5),
        "pos6-10": (5, 10),
        "pos11-15": (10, 15),
        "后出球 pos16-20": (15, 20),
        "首出球 pos1": (0, 1),
        "末出球 pos20": (19, 20),
    }
    lines.append("\n### H3 昨日出球顺序桶 → 次日命中率（无泄漏, 基线 25%）\n")
    lines.append("| 桶 | n(号码次) | 次日命中率 | 95% Wilson CI | 显著? |")
    lines.append("|---|---|---|---|---|")
    for name, (a, b) in buckets.items():
        hits = total = 0
        for t in range(len(arr) - 1):
            nxt = set(arr[t + 1])
            for num in arr[t][a:b]:
                total += 1
                hits += num in nxt
        rate = hits / total
        lo, hi = wilson_ci(hits, total)
        sig = "✅ 否" if lo <= P_BASE <= hi else "⚠️ 是"
        lines.append(
            f"| {name} | {total} | {rate:.4%} | [{lo:.4%}, {hi:.4%}] | {sig} |"
        )
    lines.append("- 判定: 任何桶的 CI 若不含 25% 才视为信号。")


def h4_position_transition(df: pd.DataFrame, lines: list[str]) -> None:
    """昨日出球位置(1-20) 与次日是否出现的点双列相关."""
    pos_cols = [f"pos_{i}" for i in range(1, 21)]
    arr = df[pos_cols].values
    xs, ys = [], []
    for t in range(len(arr) - 1):
        nxt = set(arr[t + 1])
        for j, num in enumerate(arr[t]):
            xs.append(j + 1)
            ys.append(1 if num in nxt else 0)
    r, p = stats.pointbiserialr(ys, xs)
    lines.append("\n### H4 昨日出球位置 vs 次日出现（点双列相关）\n")
    lines.append(f"- r = {r:.5f}, p = {p:.4f} (n = {len(xs)})")
    lines.append(
        "- 结论: "
        + ("位置携带次日信息 ⚠️" if p < 0.05 else "出球位置对次日出现无预测力 ✅")
    )


def h5_curve_shape(df: pd.DataFrame, lines: list[str]) -> None:
    """顺序曲线形状特征与次日重合数的相关性."""
    pos_cols = [f"pos_{i}" for i in range(1, 21)]
    arr = df[pos_cols].values
    overlaps = np.array(
        [len(set(arr[t]) & set(arr[t + 1])) for t in range(len(arr) - 1)]
    )
    feats = {
        "折返数(方向变化)": np.array(
            [int(np.sum(np.diff(np.sign(np.diff(row))) != 0)) for row in arr[:-1]]
        ),
        "上升步占比": np.array([float(np.mean(np.diff(row) > 0)) for row in arr[:-1]]),
        "首末差": np.array([row[-1] - row[0] for row in arr[:-1]]),
        "顺序-数值Spearman": np.array(
            [stats.spearmanr(np.arange(20), row).statistic for row in arr[:-1]]
        ),
    }
    lines.append("\n### H5 出球顺序曲线形状 → 次日重合数（基线 E[overlap]=5）\n")
    lines.append(
        f"- 实测平均次日重合数: {overlaps.mean():.3f} (理论 5.063 = 20*20/80 超几何)"
    )
    lines.append("| 形状特征 | Pearson r | p 值 | 显著? |")
    lines.append("|---|---|---|---|")
    for name, x in feats.items():
        r, p = stats.pearsonr(x, overlaps)
        sig = "⚠️ 是" if p < 0.05 / len(feats) else "✅ 否"
        lines.append(f"| {name} | {r:+.4f} | {p:.4f} | {sig} |")


def h6_first_last_ball_next_day(df: pd.DataFrame, lines: list[str]) -> None:
    """全网流行说法: '首出球次日必出/末出球次日不出' 检验."""
    pos_cols = [f"pos_{i}" for i in range(1, 21)]
    arr = df[pos_cols].values
    lines.append("\n### H6 民间说法检验\n")
    claims = {
        "首出球号码次日再出": lambda t: arr[t][0] in set(arr[t + 1]),
        "末出球号码次日再出": lambda t: arr[t][19] in set(arr[t + 1]),
        "首出球与末出球同尾": lambda t: arr[t][0] % 10 == arr[t][19] % 10,
    }
    for name, fn in claims.items():
        k = sum(fn(t) for t in range(len(arr) - 1))
        n = len(arr) - 1
        base = P_BASE if "再出" in name else 0.1
        lo, hi = wilson_ci(k, n)
        verdict = "⚠️ 偏离" if not (lo <= base <= hi) else "✅ 符合随机"
        lines.append(
            f"- {name}: {k}/{n} = {k / n:.2%} (基线 {base:.0%}, CI [{lo:.2%},{hi:.2%}]) {verdict}"
        )


def main() -> None:
    df = load()
    lines = [
        "# E117 出球顺序信号分析（17500.cn / 图感觉 cqzs 数据）\n",
        f"- 数据: {len(df)} 期 ({df['issue'].min()} ~ {df['issue'].max()})",
    ]
    df = validate(df, lines)
    h1_position_uniformity(df, lines)
    h2_number_position_bias(df, lines)
    h3_order_predictivity(df, lines)
    h4_position_transition(df, lines)
    h5_curve_shape(df, lines)
    h6_first_last_ball_next_day(df, lines)
    out = OUT_DIR / "order_analysis.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"\nsaved -> {out}")


if __name__ == "__main__":
    main()
