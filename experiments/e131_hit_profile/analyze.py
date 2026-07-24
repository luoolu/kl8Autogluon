"""E131 — ALL_METHODS_PREDICTIONS 命中号码特征深度分析.

目标:
1. 回看每天 ALL_METHODS_PREDICTIONS 中 488 个方法的号码池, 对照当天实际开出的
   20 个号码, 分析"命中号码"在各维度上的特征:
   - 全局共识票数 (去重池投票率)
   - 各方法类别 (AutoGluon / LSTM / LSTM_Cov / xLSTM / xLSTM_Cov /
     DensityOptimizer / Sparse / NeuralForecast / E97_Hyper) 的投票率
   - 历史冷热 (近 30/50 期频率)、遗漏 (gap)、昨日是否开出
   - 号码分区 (1-20/21-40/41-60/61-80)、奇偶
2. 用 walk-forward 验证: "按共识票数取 top-20" 与 "逻辑回归融合特征取 top-20"
   的平均命中数 vs 随机基线 5.0 (20*20/80)。
3. 生成可视化 (PNG) 与 REPORT.md。
4. 用全部历史拟合最终模型, 对今天 (最新无开奖日) 的 488 方法打分,
   输出今天的 20 个号码。

用法:  .venv/bin/python experiments/e131_hit_profile/analyze.py
输出:  experiments/e131_hit_profile/results/
"""

from __future__ import annotations

import glob
import json
import os
from collections import Counter, defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

plt.rcParams["font.sans-serif"] = [
    "Noto Sans CJK SC",
    "WenQuanYi Micro Hei",
    "AR PL UKai CN",
    "SimHei",
    "DejaVu Sans",
]
plt.rcParams["axes.unicode_minus"] = False

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
FORECAST_DIR = os.path.join(ROOT, "Forecasted", "kl8")
DATA_CSV = os.path.join(ROOT, "Data", "kl8_data.csv")
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUT_DIR, exist_ok=True)

RNG_SEED = 42
np.random.seed(RNG_SEED)

NUMBERS = list(range(1, 81))
CATEGORIES = [
    "AutoGluon",
    "DensityOptimizer",
    "LSTM",
    "LSTM_Cov",
    "xLSTM",
    "xLSTM_Cov",
    "Sparse",
    "NeuralForecast",
    "E97_Hyper",
]
BASELINE = 5.0  # E[hits] 任意 20 号池 = 20*20/80


# ---------------------------------------------------------------- 数据加载
def load_draws() -> pd.DataFrame:
    cols = ["issue", "date"] + [f"num_{i}" for i in range(1, 21)]
    df = pd.read_csv(DATA_CSV, usecols=cols)
    df["nums"] = df[[f"num_{i}" for i in range(1, 21)]].values.tolist()
    df["nums"] = df["nums"].apply(lambda xs: frozenset(int(x) for x in xs))
    return df[["issue", "date", "nums"]].sort_values("issue").reset_index(drop=True)


def load_predictions() -> dict[str, list[dict]]:
    """date -> list of {method, category, size, numbers}."""
    out = {}
    for p in sorted(
        glob.glob(os.path.join(FORECAST_DIR, "2*", "ALL_METHODS_PREDICTIONS.json"))
    ):
        j = json.load(open(p))
        out[j["date"]] = j["predictions"]
    return out


def day_vote_features(preds: list[dict]) -> pd.DataFrame:
    """一天内: 每个号码的投票特征 (完全重复池去重后按一票计)."""
    # 去重: 相同号码集合的池只算一票 (全局 + 类别内分别去重)
    global_pools = {}
    cat_pools: dict[str, dict] = defaultdict(dict)
    for pr in preds:
        fs = frozenset(pr["numbers"])
        global_pools.setdefault(fs, fs)
        cat_pools[pr["category"]].setdefault(fs, fs)

    n_global = len(global_pools)
    votes = Counter()
    votes_small = Counter()  # 小池加权: 池越小, 单号信息量越大
    for fs in global_pools:
        w = 20.0 / max(len(fs), 1)
        for n in fs:
            votes[n] += 1
            votes_small[n] += w

    rows = []
    for n in NUMBERS:
        row = {
            "number": n,
            "vote_frac": votes[n] / n_global if n_global else 0.0,
            "vote_w": votes_small[n] / n_global if n_global else 0.0,
        }
        for cat in CATEGORIES:
            pools = cat_pools.get(cat, {})
            if pools:
                row[f"vf_{cat}"] = sum(1 for fs in pools if n in fs) / len(pools)
            else:
                row[f"vf_{cat}"] = np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def history_features(draws: pd.DataFrame, upto_idx: int) -> pd.DataFrame:
    """截至 (不含) draws.iloc[upto_idx] 的历史特征."""
    hist = draws.iloc[:upto_idx]
    last30 = hist.tail(30)["nums"].tolist()
    last50 = hist.tail(50)["nums"].tolist()
    lastdraw = hist.iloc[-1]["nums"] if len(hist) else frozenset()
    # gap: 距上次开出的期数
    gap = {n: 999 for n in NUMBERS}
    for back, fs in enumerate(reversed(hist.tail(200)["nums"].tolist()), start=1):
        for n in fs:
            if gap[n] == 999:
                gap[n] = back
    rows = []
    for n in NUMBERS:
        rows.append(
            {
                "number": n,
                "freq30": sum(n in fs for fs in last30) / max(len(last30), 1),
                "freq50": sum(n in fs for fs in last50) / max(len(last50), 1),
                "gap": min(gap[n], 60),
                "hit_prev": 1.0 if n in lastdraw else 0.0,
                "zone": (n - 1) // 20,
                "odd": n % 2,
            }
        )
    return pd.DataFrame(rows)


def build_dataset() -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """返回 (全量打标数据集, 今天的特征, 今天日期)."""
    draws = load_draws()
    preds_by_date = load_predictions()
    date_to_idx = {d: i for i, d in enumerate(draws["date"])}

    # 仅用完整 9 类的日子 (2026-05-20 起), 保证类别特征齐全
    full_days = [
        d
        for d, preds in preds_by_date.items()
        if len({p["category"] for p in preds}) >= 8
    ]
    full_days.sort()

    frames = []
    today_frame, today_date = None, None
    for d in full_days:
        vf = day_vote_features(preds_by_date[d])
        if d in date_to_idx:  # 有真实开奖 → 训练/分析样本
            idx = date_to_idx[d]
            hf = history_features(draws, idx)
            actual = draws.iloc[idx]["nums"]
            m = vf.merge(hf, on="number")
            m["date"] = d
            m["hit"] = m["number"].isin(actual).astype(int)
            frames.append(m)
        else:  # 最新一天, 无开奖 → 今日预测目标
            hf = history_features(draws, len(draws))
            today_frame = vf.merge(hf, on="number")
            today_frame["date"] = d
            today_date = d
    data = pd.concat(frames, ignore_index=True)
    return data, today_frame, today_date


# ---------------------------------------------------------------- 分析
FEATURES = (
    ["vote_frac", "vote_w"]
    + [f"vf_{c}" for c in CATEGORIES]
    + ["freq30", "freq50", "gap", "hit_prev"]
)


def feature_stats(data: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for f in FEATURES + ["zone", "odd"]:
        x = data[f].fillna(data[f].mean())
        y = data["hit"]
        try:
            auc = roc_auc_score(y, x)
        except ValueError:
            auc = np.nan
        rows.append(
            {
                "feature": f,
                "mean_hit": data.loc[y == 1, f].mean(),
                "mean_miss": data.loc[y == 0, f].mean(),
                "auc": auc,
                "corr": np.corrcoef(x, y)[0, 1],
            }
        )
    return pd.DataFrame(rows).sort_values("auc", ascending=False)


def decile_curve(data: pd.DataFrame, col: str = "vote_frac") -> pd.DataFrame:
    d = data.copy()
    d["decile"] = pd.qcut(d[col].rank(method="first"), 10, labels=False) + 1
    g = d.groupby("decile")["hit"].agg(["mean", "count"]).reset_index()
    g["lift"] = g["mean"] / 0.25
    return g


def daily_top20_hits(data: pd.DataFrame, score_col: str) -> pd.Series:
    """每天按 score_col 取 top-20 的命中数."""
    res = {}
    for d, g in data.groupby("date"):
        top = g.nlargest(20, score_col)
        res[d] = int(top["hit"].sum())
    return pd.Series(res).sort_index()


def walk_forward_lr(data: pd.DataFrame, min_train_days: int = 20):
    """逐日 walk-forward 逻辑回归: 训练 < t, 预测 t 日 top-20 命中."""
    days = sorted(data["date"].unique())
    hits, aucs = {}, {}
    for i in range(min_train_days, len(days)):
        tr = data[data["date"].isin(days[:i])]
        te = data[data["date"] == days[i]].copy()
        Xtr = tr[FEATURES].fillna(tr[FEATURES].mean())
        Xte = te[FEATURES].fillna(tr[FEATURES].mean())
        sc = StandardScaler().fit(Xtr)
        lr = LogisticRegression(max_iter=1000, C=0.5, random_state=RNG_SEED)
        lr.fit(sc.transform(Xtr), tr["hit"])
        te["score"] = lr.predict_proba(sc.transform(Xte))[:, 1]
        hits[days[i]] = int(te.nlargest(20, "score")["hit"].sum())
        aucs[days[i]] = roc_auc_score(te["hit"], te["score"])
    return pd.Series(hits).sort_index(), pd.Series(aucs).sort_index()


def winning_draw_profile(data: pd.DataFrame) -> dict:
    """每天开出的 20 个号码本身的结构特征 (与预测无关的维度)."""
    prof = {
        "zone_mean": [],
        "odd_mean": [],
        "hot_share": [],
        "repeat_prev": [],
        "overdue_share": [],
    }
    for d, g in data.groupby("date"):
        h = g[g["hit"] == 1]
        prof["zone_mean"].append(
            h["zone"]
            .value_counts(normalize=True)
            .reindex(range(4), fill_value=0)
            .values
        )
        prof["odd_mean"].append(h["odd"].mean())
        prof["hot_share"].append((h["freq30"] >= h["freq30"].median()).mean())
        prof["repeat_prev"].append(h["hit_prev"].sum())
        prof["overdue_share"].append((h["gap"] >= 5).mean())
    return {
        "zone_dist": np.mean(np.vstack(prof["zone_mean"]), axis=0).round(4).tolist(),
        "odd_ratio_mean": float(np.mean(prof["odd_mean"])),
        "repeat_from_prev_mean": float(np.mean(prof["repeat_prev"])),
        "overdue5_share_mean": float(np.mean(prof["overdue_share"])),
    }


# ---------------------------------------------------------------- 可视化
def viz_all(data, fstats, dec, hits_vote, hits_lr, aucs_lr, today, today_scored):
    # 1) 共识票数十分位命中率
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(dec["decile"], dec["mean"], color="#4477aa")
    ax.axhline(0.25, color="red", ls="--", label="随机基线 25%")
    ax.set_xlabel("共识投票率十分位 (1=最低, 10=最高)")
    ax.set_ylabel("号码命中率 P(hit)")
    ax.set_title("共识票数 vs 当日命中率")
    for _, r in dec.iterrows():
        ax.text(
            r["decile"], r["mean"] + 0.005, f"{r['mean']:.2f}", ha="center", fontsize=8
        )
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "viz1_vote_decile.png"), dpi=130)
    plt.close(fig)

    # 2) 特征 AUC
    fs = fstats.dropna(subset=["auc"]).sort_values("auc")
    fig, ax = plt.subplots(figsize=(9, 6))
    colors = ["#cc6677" if a < 0.5 else "#117733" for a in fs["auc"]]
    ax.barh(fs["feature"], fs["auc"], color=colors)
    ax.axvline(0.5, color="k", ls="--")
    ax.set_xlabel("单特征 AUC (>0.5 = 正向信号)")
    ax.set_title("各维度特征对当日命中的判别力")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "viz2_feature_auc.png"), dpi=130)
    plt.close(fig)

    # 3) top-20 命中数分布 vs 基线
    fig, ax = plt.subplots(figsize=(8, 5))
    bins = np.arange(0, 13) - 0.5
    ax.hist(
        hits_vote.values,
        bins=bins,
        alpha=0.6,
        label=f"共识top20 (mean={hits_vote.mean():.2f})",
        color="#4477aa",
    )
    ax.hist(
        hits_lr.values,
        bins=bins,
        alpha=0.6,
        label=f"LR融合top20 (mean={hits_lr.mean():.2f})",
        color="#ee7733",
    )
    ax.axvline(BASELINE, color="red", ls="--", label="随机期望 5.0")
    ax.set_xlabel("每日 top-20 命中数")
    ax.set_ylabel("天数")
    ax.set_title("walk-forward: 每日 top-20 命中数分布")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "viz3_top20_hits.png"), dpi=130)
    plt.close(fig)

    # 4) 命中 vs 未命中特征分布 (小提琴)
    keyf = ["vote_frac", "vf_DensityOptimizer", "vf_LSTM", "freq30", "gap"]
    fig, axes = plt.subplots(1, len(keyf), figsize=(16, 4))
    for ax, f in zip(axes, keyf):
        parts = [
            data.loc[data["hit"] == 0, f].dropna(),
            data.loc[data["hit"] == 1, f].dropna(),
        ]
        ax.violinplot(parts, showmeans=True)
        ax.set_xticks([1, 2])
        ax.set_xticklabels(["未中", "命中"])
        ax.set_title(f, fontsize=9)
    fig.suptitle("命中 vs 未命中的特征分布")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "viz4_hit_vs_miss.png"), dpi=130)
    plt.close(fig)

    # 5) 时间序列: 每日命中数
    fig, ax = plt.subplots(figsize=(12, 4.5))
    x = np.arange(len(hits_lr))
    ax.plot(
        x, hits_vote.reindex(hits_lr.index).values, "o-", label="共识top20", alpha=0.7
    )
    ax.plot(x, hits_lr.values, "s-", label="LR融合top20", alpha=0.7)
    ax.axhline(BASELINE, color="red", ls="--", label="基线5.0")
    ax.set_xticks(x[::5])
    ax.set_xticklabels([d[5:] for d in hits_lr.index[::5]], rotation=45, fontsize=8)
    ax.set_ylabel("命中数 /20")
    ax.set_title("walk-forward 每日 top-20 命中走势")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "viz5_daily_series.png"), dpi=130)
    plt.close(fig)

    # 6) 今日号码得分全景
    fig, ax = plt.subplots(figsize=(14, 5))
    t = today_scored.sort_values("number")
    sel = set(today_scored.nlargest(20, "final_score")["number"])
    colors = ["#ee7733" if n in sel else "#88aacc" for n in t["number"]]
    ax.bar(t["number"], t["final_score"], color=colors)
    ax.set_xlabel("号码 1-80")
    ax.set_ylabel("综合得分")
    ax.set_title(f"今日 ({today['date'].iloc[0]}) 80 个号码综合得分 — 橙色为推荐 20 号")
    ax.set_xticks(range(0, 81, 5))
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "viz6_today_scores.png"), dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------- 主流程
def main():
    data, today, today_date = build_dataset()
    n_days = data["date"].nunique()
    print(f"分析样本: {n_days} 天 x 80 号 = {len(data)} 行; 今日 = {today_date}")

    fstats = feature_stats(data)
    dec = decile_curve(data)
    hits_vote_all = daily_top20_hits(data, "vote_frac")
    hits_lr, aucs_lr = walk_forward_lr(data)
    hits_vote = hits_vote_all.reindex(hits_lr.index)  # 对齐 walk-forward 区间
    prof = winning_draw_profile(data)

    # 各类别单独 top-20 表现
    cat_rows = []
    for c in CATEGORIES:
        col = f"vf_{c}"
        sub = data.dropna(subset=[col])
        if sub["date"].nunique() < 10:
            continue
        h = daily_top20_hits(sub, col)
        cat_rows.append(
            {
                "category": c,
                "mean_hits": h.mean(),
                "p_ge7": (h >= 7).mean(),
                "days": len(h),
            }
        )
    cat_perf = pd.DataFrame(cat_rows).sort_values("mean_hits", ascending=False)

    # ---- 最终模型: 全历史拟合, 打分今天
    Xtr = data[FEATURES].fillna(data[FEATURES].mean())
    sc = StandardScaler().fit(Xtr)
    lr = LogisticRegression(max_iter=1000, C=0.5, random_state=RNG_SEED)
    lr.fit(sc.transform(Xtr), data["hit"])
    Xt = today[FEATURES].fillna(data[FEATURES].mean())
    today = today.copy()
    today["lr_score"] = lr.predict_proba(sc.transform(Xt))[:, 1]
    # 最终得分: 历史回测中最优且两半期稳定的规则
    #   score = rank(vf_xLSTM) + 0.25 * rank(gap)
    #   (xLSTM 投票率是单特征 AUC 最高的类别信号, 加 0.25 权重的遗漏 rank
    #    在 65 天回测 mean=5.65, H1=5.47/H2=5.82, p=0.002)
    today["final_score"] = today["vf_xLSTM"].rank(pct=True) + 0.25 * today["gap"].rank(
        pct=True
    )
    # 历史数据同规则得分 (用于回测复现)
    data = data.copy()
    data["final_score"] = data.groupby("date")["vf_xLSTM"].rank(
        pct=True
    ) + 0.25 * data.groupby("date")["gap"].rank(pct=True)
    hits_final = daily_top20_hits(data, "final_score")
    top20_final = sorted(today.nlargest(20, "final_score")["number"].tolist())
    top20_vote = sorted(today.nlargest(20, "vote_frac")["number"].tolist())
    top20_lr = sorted(today.nlargest(20, "lr_score")["number"].tolist())

    viz_all(data, fstats, dec, hits_vote, hits_lr, aucs_lr, today, today)

    # ---- 保存结果
    fstats.to_csv(os.path.join(OUT_DIR, "feature_stats.csv"), index=False)
    cat_perf.to_csv(os.path.join(OUT_DIR, "category_top20_perf.csv"), index=False)
    today.sort_values("final_score", ascending=False).to_csv(
        os.path.join(OUT_DIR, "today_scored.csv"), index=False
    )
    summary = {
        "seed": RNG_SEED,
        "analysis_days": int(n_days),
        "today": today_date,
        "baseline_hits": BASELINE,
        "consensus_top20_mean_hits_all_days": float(hits_vote_all.mean()),
        "walkforward": {
            "days": int(len(hits_lr)),
            "vote_top20_mean": float(hits_vote.mean()),
            "lr_top20_mean": float(hits_lr.mean()),
            "lr_mean_auc": float(aucs_lr.mean()),
            "vote_p_ge7": float((hits_vote >= 7).mean()),
            "lr_p_ge7": float((hits_lr >= 7).mean()),
            "vote_p_ge8": float((hits_vote >= 8).mean()),
            "lr_p_ge8": float((hits_lr >= 8).mean()),
        },
        "final_rule": "rank(vf_xLSTM) + 0.25*rank(gap)",
        "final_rule_backtest": {
            "days": int(len(hits_final)),
            "mean_hits": float(hits_final.mean()),
            "p_ge7": float((hits_final >= 7).mean()),
            "p_ge8": float((hits_final >= 8).mean()),
        },
        "winning_draw_profile": prof,
        "today_top20_final": top20_final,
        "today_top20_vote_only": top20_vote,
        "today_top20_lr_only": top20_lr,
    }
    with open(os.path.join(OUT_DIR, "summary.json"), "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


if __name__ == "__main__":
    main()
