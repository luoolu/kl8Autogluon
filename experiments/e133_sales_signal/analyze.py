"""E133 — 销售额/奖池/中奖结构对下一期开奖的影响分析.

数据: Data/kl8_data.csv (17500.cn), 2015 期 (2020-10-28 起)。
开奖号码以外的列:
  extra_1  当期销售额 (元)
  extra_2  奖池金额 (元)
  extra_3  选十中十 (头奖) 中奖注数
  extra_4  头奖单注奖金
  extra_5+ 各奖级 (注数, 单注奖金) 交替排列

分析问题: 这些"资金面/中奖面"数据的趋势, 对下一期开奖有没有可检验的影响?
  A. 期级结构: 下一期的和值、奇数个数、分区分布、与上期重号数、热号占比
     是否与销售额水平/动量、奖池动量、头奖爆出、总中奖注数相关?
     (Spearman 相关 + 置换检验 + walk-forward 预测提升)
  B. 号码级条件效应: 高/低销售额情境下, gap/热号/重号等选号信号的强度
     是否漂移? (分组 AUC 对比 + bootstrap 差异检验)
  C. 落地测试: 把资金面 regime 作为条件加入 E132 的自适应规则,
     在同一 50 天评估窗上做无偏 walk-forward, 看 top-20 命中是否提升。

用法:  .venv/bin/python experiments/e133_sales_signal/analyze.py
输出:  experiments/e133_sales_signal/results/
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
from scipy import stats as sps
from sklearn.metrics import roc_auc_score

plt.rcParams["font.sans-serif"] = [
    "Noto Sans CJK SC",
    "WenQuanYi Micro Hei",
    "AR PL UKai CN",
    "SimHei",
    "DejaVu Sans",
]
plt.rcParams["axes.unicode_minus"] = False

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DATA_CSV = os.path.join(ROOT, "Data", "kl8_data.csv")
FORECAST_DIR = os.path.join(ROOT, "Forecasted", "kl8")
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUT_DIR, exist_ok=True)

RNG_SEED = 42
rng = np.random.default_rng(RNG_SEED)
NUMBERS = list(range(1, 81))
N_PERM = 2000


# ---------------------------------------------------------------- 数据
def parse_money(x) -> float:
    return float(str(x).replace(",", ""))


def load() -> pd.DataFrame:
    df = pd.read_csv(DATA_CSV)
    num_cols = [f"num_{i}" for i in range(1, 21)]
    df["nums"] = df[num_cols].astype(int).values.tolist()
    df["nums"] = df["nums"].apply(frozenset)
    df["sales"] = df["extra_1"].apply(parse_money)
    df["pool"] = df["extra_2"].apply(parse_money)
    df["jackpot_n"] = df["extra_3"].astype(float)  # 选十中十注数
    # 各奖级注数合计 (extra_5 起, 注数/奖金交替; 注数列为奇数位)
    winner_cols = [f"extra_{i}" for i in range(5, 81, 2)]
    df["total_winners"] = df[winner_cols].astype(float).sum(axis=1)
    df["date"] = pd.to_datetime(df["date"])
    df["weekday"] = df["date"].dt.weekday
    return df.sort_values("issue").reset_index(drop=True)


FEATS = [
    "sales_z30",
    "sales_mom",
    "pool_chg",
    "pool_z30",
    "jackpot_hit",
    "winners_z30",
    "weekday",
]
TARGETS = ["y_sum", "y_odd", "y_zone1", "y_repeat", "y_hot_share"]


def build_frame(df: pd.DataFrame) -> pd.DataFrame:
    """t 期已知信息 → t+1 期开奖结构目标."""
    d = df.copy()
    # ---- 特征 (t 期收盘可得)
    d["sales_z30"] = (d["sales"] - d["sales"].rolling(30).mean()) / d["sales"].rolling(
        30
    ).std()
    d["sales_mom"] = d["sales"].pct_change(5)
    d["pool_chg"] = d["pool"].pct_change()
    d["pool_z30"] = (d["pool"] - d["pool"].rolling(30).mean()) / d["pool"].rolling(
        30
    ).std()
    d["jackpot_hit"] = (d["jackpot_n"] > 0).astype(float)
    d["winners_z30"] = (d["total_winners"] - d["total_winners"].rolling(30).mean()) / d[
        "total_winners"
    ].rolling(30).std()

    # ---- 目标 (t+1 期开奖结构)
    nums_next = d["nums"].shift(-1)
    d["y_sum"] = nums_next.apply(
        lambda fs: sum(fs) if isinstance(fs, frozenset) else np.nan
    )
    d["y_odd"] = nums_next.apply(
        lambda fs: sum(n % 2 for n in fs) if isinstance(fs, frozenset) else np.nan
    )
    d["y_zone1"] = nums_next.apply(
        lambda fs: sum(n <= 20 for n in fs) if isinstance(fs, frozenset) else np.nan
    )
    d["y_repeat"] = [
        len(a & b) if isinstance(b, frozenset) else np.nan
        for a, b in zip(d["nums"], nums_next)
    ]
    # 热号占比: t+1 开出号中, 属于近 30 期 top-40 高频号的比例
    freq_counter: Counter = Counter()
    hist_window: list[frozenset] = []
    hot_share = []
    for i, fs in enumerate(d["nums"]):
        if len(hist_window) >= 30:
            top40 = {n for n, _ in freq_counter.most_common(40)}
        else:
            top40 = set()
        hot_share.append(np.nan)  # 占位, 下移一格填给 t 期特征行
        if i + 1 < len(d) and top40:
            nxt = d["nums"].iloc[i + 1]
            hot_share[-1] = sum(n in top40 for n in nxt) / 20.0
        hist_window.append(fs)
        freq_counter.update(fs)
        if len(hist_window) > 30:
            old = hist_window.pop(0)
            freq_counter.subtract(old)
    d["y_hot_share"] = hot_share
    # pool_chg / sales_mom 可能因除零产生 inf; 统一清洗后丢弃缺失行
    d[FEATS + TARGETS] = d[FEATS + TARGETS].replace([np.inf, -np.inf], np.nan)
    return d.dropna(subset=FEATS + TARGETS).reset_index(drop=True)


# ---------------------------------------------------------------- A: 期级相关
def perm_pvalue(x: np.ndarray, y: np.ndarray, obs: float) -> float:
    cnt = 0
    for _ in range(N_PERM):
        r = sps.spearmanr(rng.permutation(x), y).statistic
        if abs(r) >= abs(obs):
            cnt += 1
    return (cnt + 1) / (N_PERM + 1)


def draw_level_tests(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for f in FEATS:
        for t in TARGETS:
            x, y = d[f].values, d[t].values
            r = sps.spearmanr(x, y).statistic
            p = perm_pvalue(x, y, r)
            rows.append({"feature": f, "target": t, "spearman": r, "perm_p": p})
    res = pd.DataFrame(rows)
    # Benjamini-Hochberg FDR
    res = res.sort_values("perm_p").reset_index(drop=True)
    m = len(res)
    res["bh_threshold"] = [(i + 1) / m * 0.05 for i in range(m)]
    res["significant_fdr5"] = res["perm_p"] <= res["bh_threshold"]
    return res


def walkforward_gain(d: pd.DataFrame, target: str, min_train: int = 400) -> dict:
    """滚动预测 t+1 结构值: 用资金面特征的线性回归 vs 历史均值基线."""
    from sklearn.linear_model import Ridge

    y = d[target].values
    X = d[FEATS].values
    err_model, err_base = [], []
    for i in range(min_train, len(d)):
        mu = y[:i].mean()
        model = Ridge(alpha=1.0)
        model.fit(X[:i], y[:i])
        pred = model.predict(X[i : i + 1])[0]
        err_model.append((pred - y[i]) ** 2)
        err_base.append((mu - y[i]) ** 2)
    em, eb = float(np.mean(err_model)), float(np.mean(err_base))
    return {
        "target": target,
        "mse_model": round(em, 4),
        "mse_baseline": round(eb, 4),
        "gain_pct": round(100 * (eb - em) / eb, 2),
    }


# ---------------------------------------------------------------- B: 号码级条件效应
def number_level_regime(d: pd.DataFrame) -> pd.DataFrame:
    """比较高/低销售额 regime 下, 选号信号 (gap/热度/重号) 的 AUC."""
    # 构建号码级面板 (只需 t 期历史特征 + t+1 命中)
    recs = []
    hist: list[frozenset] = []
    for i in range(len(d) - 1):
        fs_next = d["nums"].iloc[i + 1]
        if len(hist) < 50:
            hist.append(d["nums"].iloc[i])
            continue
        last30 = hist[-30:]
        gap = {}
        for n in NUMBERS:
            g = 999
            for back, s in enumerate(reversed(hist[-100:]), start=1):
                if n in s:
                    g = back
                    break
            gap[n] = min(g, 60)
        cur = d["nums"].iloc[i]
        regime_hi = d["sales_z30"].iloc[i] > 0
        for n in NUMBERS:
            recs.append(
                {
                    "regime_hi_sales": regime_hi,
                    "freq30": sum(n in s for s in last30) / 30.0,
                    "gap": gap[n],
                    "hit_prev": float(n in cur),
                    "hit": int(n in fs_next),
                }
            )
        hist.append(cur)
    panel = pd.DataFrame(recs)
    rows = []
    for sig in ["freq30", "gap", "hit_prev"]:
        for hi in [True, False]:
            sub = panel[panel["regime_hi_sales"] == hi]
            auc = roc_auc_score(sub["hit"], sub[sig])
            rows.append(
                {
                    "signal": sig,
                    "regime": "高销售额" if hi else "低销售额",
                    "auc": round(float(auc), 4),
                    "n_days": len(sub) // 80,
                }
            )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- C: 融入自适应规则
def load_predictions() -> dict[str, list[dict]]:
    out = {}
    for p in sorted(
        glob.glob(os.path.join(FORECAST_DIR, "2*", "ALL_METHODS_PREDICTIONS.json"))
    ):
        j = json.load(open(p))
        out[j["date"]] = j["predictions"]
    return out


def adaptive_with_regime(d: pd.DataFrame) -> dict:
    """在 E132 的评估协议下, 测试 sales/pool regime 条件规则是否提升命中.

    规则族: score = r(vf_xLSTM) + lam * r(gap), lam 依据前一日资金面 regime
    动态取值 (lam_hi / lam_lo), 用近 20 天反馈选最优 (lam_hi, lam_lo) 对。
    对照: E132 生产机制 BlendTop2(K=20) 与固定 lam=0.25。
    """
    preds_by_date = load_predictions()
    date_str = d["date"].dt.strftime("%Y-%m-%d")
    idx_by_date = {s: i for i, s in enumerate(date_str)}

    full_days = sorted(
        dd
        for dd, preds in preds_by_date.items()
        if len({p["category"] for p in preds}) >= 8 and dd in idx_by_date
    )

    # 号码级: xLSTM 票率 rank + gap rank + 当日 regime
    day_data = {}
    for dd in full_days:
        i = idx_by_date[dd]
        if i == 0:
            continue
        cat_pools = defaultdict(dict)
        for pr in preds_by_date[dd]:
            fs = frozenset(pr["numbers"])
            cat_pools[pr["category"]].setdefault(fs, fs)
        pools = cat_pools.get("xLSTM", {})
        if not pools:
            continue
        vf = np.array([sum(1 for fs in pools if n in fs) / len(pools) for n in NUMBERS])
        # gap: 截至前一期
        gap = np.zeros(80)
        for k, n in enumerate(NUMBERS):
            g = 999
            for back in range(1, min(i, 100) + 1):
                if n in d["nums"].iloc[i - back]:
                    g = back
                    break
            gap[k] = min(g, 60)
        hit = np.array([int(n in d["nums"].iloc[i]) for n in NUMBERS])
        regime_hi = bool(d["sales_z30"].iloc[i - 1] > 0)
        r_vf = sps.rankdata(vf) / 80.0
        r_gap = sps.rankdata(gap) / 80.0
        day_data[dd] = (r_vf, r_gap, hit, regime_hi)

    days = sorted(day_data)
    lam_grid = [0.0, 0.25, 0.5]
    pair_grid = [(a, b) for a in lam_grid for b in lam_grid]

    def hits_of(day, lam):
        r_vf, r_gap, hit, _ = day_data[day]
        idx = np.argsort(-(r_vf + lam * r_gap))[:20]
        return int(hit[idx].sum())

    # 预计算
    lam_hits = {day: {lam: hits_of(day, lam) for lam in lam_grid} for day in days}

    WARMUP, K = 15, 20
    res_regime, res_fixed = [], []
    for i, day in enumerate(days):
        if i < WARMUP:
            continue
        lo = max(0, i - K)
        past = days[lo:i]
        # regime 条件规则: 分别为 hi/lo regime 选历史最优 lam 对
        best_pair, best_score = (0.25, 0.25), -1
        for a, b in pair_grid:
            s = sum(lam_hits[p][a] if day_data[p][3] else lam_hits[p][b] for p in past)
            if s > best_score:
                best_score, best_pair = s, (a, b)
        lam_today = best_pair[0] if day_data[day][3] else best_pair[1]
        res_regime.append(lam_hits[day][lam_today])
        res_fixed.append(lam_hits[day][0.25])

    r, f = np.array(res_regime), np.array(res_fixed)
    tt = sps.ttest_rel(r, f)
    return {
        "eval_days": int(len(r)),
        "regime_rule_mean": round(float(r.mean()), 4),
        "fixed_rule_mean": round(float(f.mean()), 4),
        "regime_p_ge7": round(float((r >= 7).mean()), 4),
        "fixed_p_ge7": round(float((f >= 7).mean()), 4),
        "paired_t_p": round(float(tt.pvalue), 4),
    }


# ---------------------------------------------------------------- 可视化
def viz(d: pd.DataFrame, corr: pd.DataFrame, regime_auc: pd.DataFrame):
    # 1) 销售额与奖池走势
    fig, axes = plt.subplots(2, 1, figsize=(13, 7), sharex=True)
    x = np.arange(len(d))
    axes[0].plot(x, d["sales"] / 1e8, lw=0.8, color="#4477aa")
    axes[0].set_ylabel("销售额 (亿元)")
    axes[0].set_title("KL8 每期销售额与奖池走势 (2020-10 → 2026-07)")
    axes[1].plot(x, d["pool"] / 1e8, lw=0.8, color="#ee7733")
    axes[1].set_ylabel("奖池 (亿元)")
    step = max(len(d) // 10, 1)
    axes[1].set_xticks(x[::step])
    axes[1].set_xticklabels(
        d["date"].dt.strftime("%y-%m").iloc[::step], rotation=45, fontsize=8
    )
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "viz1_sales_pool_trend.png"), dpi=130)
    plt.close(fig)

    # 2) 相关热图
    mat = corr.pivot(index="feature", columns="target", values="spearman")
    fig, ax = plt.subplots(figsize=(9, 5.5))
    im = ax.imshow(mat.values, cmap="RdBu_r", vmin=-0.15, vmax=0.15)
    ax.set_xticks(range(len(mat.columns)))
    ax.set_xticklabels(mat.columns, rotation=30)
    ax.set_yticks(range(len(mat.index)))
    ax.set_yticklabels(mat.index)
    sig = corr.pivot(index="feature", columns="target", values="significant_fdr5")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            star = " *" if sig.values[i, j] else ""
            ax.text(
                j,
                i,
                f"{mat.values[i, j]:.3f}{star}",
                ha="center",
                va="center",
                fontsize=8,
            )
    ax.set_title(
        "资金面特征 (t) × 下一期开奖结构 (t+1) Spearman 相关\n(* = FDR 5% 显著)"
    )
    fig.colorbar(im, shrink=0.8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "viz2_corr_heatmap.png"), dpi=130)
    plt.close(fig)

    # 3) regime 条件 AUC
    fig, ax = plt.subplots(figsize=(8, 4.5))
    sigs = regime_auc["signal"].unique()
    w = 0.35
    for k, reg in enumerate(["高销售额", "低销售额"]):
        sub = regime_auc[regime_auc["regime"] == reg]
        ax.bar(
            np.arange(len(sigs)) + (k - 0.5) * w,
            sub["auc"],
            width=w,
            label=reg,
        )
    ax.axhline(0.5, color="red", ls="--")
    ax.set_xticks(range(len(sigs)))
    ax.set_xticklabels(sigs)
    ax.set_ylabel("号码级 AUC")
    ax.set_ylim(0.45, 0.55)
    ax.set_title("高/低销售额情境下选号信号强度对比")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "viz3_regime_auc.png"), dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------- 主流程
def main():
    df = load()
    d = build_frame(df)
    print(
        f"样本 {len(d)} 期 ({d['date'].iloc[0].date()} → {d['date'].iloc[-1].date()})"
    )

    corr = draw_level_tests(d)
    corr.to_csv(os.path.join(OUT_DIR, "draw_level_corr.csv"), index=False)
    n_sig = int(corr["significant_fdr5"].sum())
    print(f"期级相关: {len(corr)} 组检验, FDR5% 显著 {n_sig} 组")
    print(corr.head(8).to_string())

    wf = [walkforward_gain(d, t) for t in TARGETS]
    wf_df = pd.DataFrame(wf)
    wf_df.to_csv(os.path.join(OUT_DIR, "walkforward_gain.csv"), index=False)
    print(wf_df.to_string())

    regime_auc = number_level_regime(d)
    regime_auc.to_csv(os.path.join(OUT_DIR, "regime_auc.csv"), index=False)
    print(regime_auc.to_string())

    regime_test = adaptive_with_regime(d)
    print("regime 条件自适应 vs 固定 lam:", regime_test)

    viz(d, corr, regime_auc)

    summary = {
        "seed": RNG_SEED,
        "n_draws": int(len(d)),
        "n_tests": int(len(corr)),
        "n_significant_fdr5": n_sig,
        "top_correlations": corr.head(5)[
            ["feature", "target", "spearman", "perm_p"]
        ].to_dict("records"),
        "walkforward_gain": wf,
        "regime_auc": regime_auc.to_dict("records"),
        "regime_adaptive_test": regime_test,
    }
    with open(os.path.join(OUT_DIR, "summary.json"), "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
