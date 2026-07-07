"""E117 最终防线: 出球顺序衍生特征的 ML 综合检验.

思路: 如果出球顺序里存在任何统计检验没捕捉到的复杂信号,
一个吃进所有顺序衍生特征的判别模型应能把次日出现预测得比随机好
(AUC > 0.5, 命中率@20 > 25%)。

特征(每天每号 80 行, 全部只用 t 日及以前):
  - 昨日是否出现 / 昨日出球位置(未出=0)
  - 近 5/10/30 日出现次数
  - 近 5/10 日平均出球位置(未出忽略)
  - 当前遗漏期数
  - 上次出现时的出球位置

评估: walk-forward(前 70% 训练, 后 30% 逐日预测), 每日取概率 top-20,
  与真实 20 个号码求命中率; 同时报 AUC。
基线: 命中率 25%, AUC 0.5。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

BASE = Path(__file__).parent
OUT = BASE / "e117_results" / "ml_order_features.md"
SEED = 42


def load_arr() -> np.ndarray:
    df = (
        pd.read_csv(BASE / "draw_order.csv").sort_values("issue").reset_index(drop=True)
    )
    df = df[~df["issue"].isin([2023179, 2024295, 2025037])].reset_index(drop=True)
    return df[[f"pos_{i}" for i in range(1, 21)]].values


def build_features(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """返回 X(样本×特征), y(次日是否出现), day_idx."""
    T = len(arr)
    appear = np.zeros((T, 81), dtype=np.int8)  # appear[t, num]
    posmat = np.zeros((T, 81), dtype=np.int8)  # 出球位置 1..20, 0=未出
    for t in range(T):
        for j, num in enumerate(arr[t]):
            appear[t, num] = 1
            posmat[t, num] = j + 1

    rows, ys, days = [], [], []
    start = 30
    for t in range(start, T - 1):
        nxt = appear[t + 1]
        for num in range(1, 81):
            hist_pos = posmat[max(0, t - 9) : t + 1, num]
            hist_pos5 = posmat[max(0, t - 4) : t + 1, num]
            nz10 = hist_pos[hist_pos > 0]
            nz5 = hist_pos5[hist_pos5 > 0]
            # 遗漏
            omit = 0
            for k in range(t, -1, -1):
                if appear[k, num]:
                    break
                omit += 1
            last_pos = 0
            for k in range(t, -1, -1):
                if posmat[k, num] > 0:
                    last_pos = posmat[k, num]
                    break
            rows.append(
                [
                    appear[t, num],
                    posmat[t, num],
                    appear[t - 4 : t + 1, num].sum(),
                    appear[t - 9 : t + 1, num].sum(),
                    appear[t - 29 : t + 1, num].sum(),
                    nz5.mean() if len(nz5) else 10.5,
                    nz10.mean() if len(nz10) else 10.5,
                    omit,
                    last_pos,
                ]
            )
            ys.append(nxt[num])
            days.append(t)
    return np.asarray(rows, dtype=np.float32), np.asarray(ys), np.asarray(days)


def main() -> None:
    arr = load_arr()
    X, y, days = build_features(arr)
    uniq_days = np.unique(days)
    split = uniq_days[int(len(uniq_days) * 0.7)]
    tr, te = days < split, days >= split

    model = LogisticRegression(max_iter=1000, random_state=SEED)
    model.fit(X[tr], y[tr])
    proba = model.predict_proba(X[te])[:, 1]
    auc = roc_auc_score(y[te], proba)

    # top-20 每日命中率
    te_days = days[te]
    hits, total = 0, 0
    daily_rates = []
    for d in np.unique(te_days):
        m = te_days == d
        p = proba[m]
        truth = y[te][m]
        top20 = np.argsort(p)[::-1][:20]
        h = truth[top20].sum()
        hits += h
        total += 20
        daily_rates.append(h / 20)
    rate = hits / total
    n_days = len(daily_rates)
    se = np.std(daily_rates, ddof=1) / np.sqrt(n_days)
    tstat = (rate - 0.25) / se
    pval = 2 * (1 - stats.t.cdf(abs(tstat), df=n_days - 1))

    feat_names = [
        "昨日出现",
        "昨日位置",
        "近5日次数",
        "近10日次数",
        "近30日次数",
        "近5日均位",
        "近10日均位",
        "遗漏",
        "上次位置",
    ]
    lines = [
        "# E117 ML 综合检验（出球顺序衍生特征 → 次日预测）\n",
        f"- 样本: {tr.sum()} 训练 / {te.sum()} 测试 (walk-forward 70/30, {n_days} 个测试日)",
        f"- AUC = {auc:.4f} (随机 = 0.5)",
        f"- top-20 命中率 = {rate:.4%} (基线 25%), t = {tstat:.3f}, p = {pval:.4f}",
        "\n### 特征系数 (logistic)\n",
    ]
    for name, c in zip(feat_names, model.coef_[0]):
        lines.append(f"- {name}: {c:+.5f}")
    verdict = (
        "⚠️ 存在可利用信号"
        if (auc > 0.52 and pval < 0.05 and rate > 0.25)
        else "✅ 无可利用信号 — 出球顺序特征不含预测信息"
    )
    lines.append(f"\n### 结论: {verdict}")
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
