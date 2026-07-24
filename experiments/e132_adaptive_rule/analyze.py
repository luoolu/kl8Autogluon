"""E132 — 自适应动态选号规则 (对 E131 固定规则的升级).

E131 的结论是固定规则 score = rank(vf_xLSTM) + 0.25*rank(gap), 65 天回测
mean=5.65。本实验把"固定规则"升级为"动态自适应规则": 每天根据此前各
信号源(专家)的真实命中表现在线调整权重, 不再人工锁死某一个特征组合。

对比的自适应机制 (全部严格 walk-forward, 只用 t 日之前的信息决定 t 日规则):
  A. Hedge / 乘性权重在线学习 — 每个专家(特征 rank)每天按 top-20 命中数
     获得收益, 权重乘性更新, 综合得分 = Σ w_i · rank_i。
  B. EWMA-softmax 软权重 — 各专家近期命中数的指数滑动平均经 softmax 转为
     权重 (温度 tau), 对近期表现变化反应更快。
  C. 滚动窗口规则选择 (select-best) — 候选规则网格 (主特征 × gap 权重),
     每天选出近 K 天平均命中最高的规则来用 (K 也做 expanding 变体)。
  D. 滚动再训练 Ridge — 只用近 K 天样本重训线性模型打分。

基线对照:
  - 随机期望 5.0
  - E131 固定规则 (同一评估窗内重算, 公平对比)
  - 全局共识 vote_frac top-20

产出: results/ 下 summary.json、REPORT 数据、可视化、今日 20 号。
用法:  .venv/bin/python experiments/e132_adaptive_rule/analyze.py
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
from sklearn.linear_model import Ridge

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
BASELINE = 5.0
WARMUP = 15  # 前 15 天只积累专家表现, 不计入评估


# ---------------------------------------------------------------- 数据 (同 E131)
def load_draws() -> pd.DataFrame:
    cols = ["issue", "date"] + [f"num_{i}" for i in range(1, 21)]
    df = pd.read_csv(DATA_CSV, usecols=cols)
    df["nums"] = df[[f"num_{i}" for i in range(1, 21)]].values.tolist()
    df["nums"] = df["nums"].apply(lambda xs: frozenset(int(x) for x in xs))
    return df[["issue", "date", "nums"]].sort_values("issue").reset_index(drop=True)


def load_predictions() -> dict[str, list[dict]]:
    out = {}
    for p in sorted(
        glob.glob(os.path.join(FORECAST_DIR, "2*", "ALL_METHODS_PREDICTIONS.json"))
    ):
        j = json.load(open(p))
        out[j["date"]] = j["predictions"]
    return out


def day_vote_features(preds: list[dict]) -> pd.DataFrame:
    global_pools = {}
    cat_pools: dict[str, dict] = defaultdict(dict)
    for pr in preds:
        fs = frozenset(pr["numbers"])
        global_pools.setdefault(fs, fs)
        cat_pools[pr["category"]].setdefault(fs, fs)

    n_global = len(global_pools)
    votes = Counter()
    for fs in global_pools:
        for n in fs:
            votes[n] += 1

    rows = []
    for n in NUMBERS:
        row = {
            "number": n,
            "vote_frac": votes[n] / n_global if n_global else 0.0,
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
    hist = draws.iloc[:upto_idx]
    last30 = hist.tail(30)["nums"].tolist()
    lastdraw = hist.iloc[-1]["nums"] if len(hist) else frozenset()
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
                "gap": min(gap[n], 60),
                "hit_prev": 1.0 if n in lastdraw else 0.0,
            }
        )
    return pd.DataFrame(rows)


def build_dataset() -> tuple[pd.DataFrame, pd.DataFrame, str]:
    draws = load_draws()
    preds_by_date = load_predictions()
    date_to_idx = {d: i for i, d in enumerate(draws["date"])}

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
        if d in date_to_idx:
            idx = date_to_idx[d]
            hf = history_features(draws, idx)
            actual = draws.iloc[idx]["nums"]
            m = vf.merge(hf, on="number")
            m["date"] = d
            m["hit"] = m["number"].isin(actual).astype(int)
            frames.append(m)
        else:
            hf = history_features(draws, len(draws))
            today_frame = vf.merge(hf, on="number")
            today_frame["date"] = d
            today_date = d
    data = pd.concat(frames, ignore_index=True)
    return data, today_frame, today_date


# ---------------------------------------------------------------- 专家体系
# 专家 = 每天对 80 个号码给出 [0,1] 分值 (日内百分位 rank) 的信号源。
EXPERTS = [
    "vf_xLSTM",
    "vf_xLSTM_Cov",
    "vf_LSTM",
    "vf_LSTM_Cov",
    "vf_AutoGluon",
    "vf_DensityOptimizer",
    "vf_NeuralForecast",
    "vote_frac",
    "gap",
    "freq30",
    "anti_Sparse",  # E131: Sparse 是负信号, 反向使用
]


def add_expert_ranks(data: pd.DataFrame) -> pd.DataFrame:
    """为每个专家生成日内百分位 rank 列 r_<expert>."""
    d = data.copy()
    d["anti_Sparse"] = -d["vf_Sparse"].fillna(0.0)
    for e in EXPERTS:
        col = d[e]
        if col.isna().any():
            col = col.fillna(col.mean())
            d[e] = col
        d[f"r_{e}"] = d.groupby("date")[e].rank(pct=True)
    return d


def top20_hits(day_df: pd.DataFrame, score: np.ndarray) -> int:
    idx = np.argsort(-score)[:20]
    return int(day_df["hit"].values[idx].sum())


def expert_daily_hits(data: pd.DataFrame, days: list[str]) -> pd.DataFrame:
    """每个专家每天独立 top-20 的命中数矩阵 (days x experts)."""
    rows = []
    for d in days:
        g = data[data["date"] == d]
        rows.append({e: top20_hits(g, g[f"r_{e}"].values) for e in EXPERTS})
    return pd.DataFrame(rows, index=days)


# ---------------------------------------------------------------- 自适应机制
def run_hedge(data, days, eta: float):
    """A: Hedge 乘性权重. 返回 (每日命中 Series[评估区], 权重轨迹 DataFrame)."""
    w = np.ones(len(EXPERTS)) / len(EXPERTS)
    hits, traj = {}, []
    for i, d in enumerate(days):
        g = data[data["date"] == d]
        ranks = g[[f"r_{e}" for e in EXPERTS]].values  # (80, E)
        if i >= WARMUP:
            hits[d] = top20_hits(g, ranks @ w)
        traj.append(w.copy())
        # 更新: 专家收益 = 该专家独立 top-20 命中的标准化超额
        payoff = np.array(
            [top20_hits(g, g[f"r_{e}"].values) for e in EXPERTS], dtype=float
        )
        w = w * np.exp(eta * (payoff - BASELINE) / 20.0)
        w /= w.sum()
    return pd.Series(hits), pd.DataFrame(traj, index=days, columns=EXPERTS)


def run_ewma_softmax(data, days, halflife: float, tau: float):
    """B: EWMA-softmax 软权重."""
    alpha = 1 - 0.5 ** (1 / halflife)
    ewma = np.full(len(EXPERTS), BASELINE)
    hits, traj = {}, []
    for i, d in enumerate(days):
        g = data[data["date"] == d]
        ranks = g[[f"r_{e}" for e in EXPERTS]].values
        z = tau * (ewma - ewma.mean())
        w = np.exp(z - z.max())
        w /= w.sum()
        if i >= WARMUP:
            hits[d] = top20_hits(g, ranks @ w)
        traj.append(w.copy())
        payoff = np.array(
            [top20_hits(g, g[f"r_{e}"].values) for e in EXPERTS], dtype=float
        )
        ewma = (1 - alpha) * ewma + alpha * payoff
    return pd.Series(hits), pd.DataFrame(traj, index=days, columns=EXPERTS)


# C: 滚动窗口规则选择 — 候选规则 = 主特征 rank + λ·rank(gap)
RULE_GRID = [
    (primary, lam)
    for primary in ["vf_xLSTM", "vf_LSTM", "vf_LSTM_Cov", "vote_frac", "vf_xLSTM_Cov"]
    for lam in [0.0, 0.25, 0.5]
]


def rule_score(g: pd.DataFrame, primary: str, lam: float) -> np.ndarray:
    return g[f"r_{primary}"].values + lam * g["r_gap"].values


def precompute_rule_hits(data, days) -> np.ndarray:
    """预计算候选规则网格每天的 top-20 命中矩阵 (days x rules)."""
    rule_hits = np.zeros((len(days), len(RULE_GRID)))
    for i, d in enumerate(days):
        g = data[data["date"] == d]
        for j, (p, lam) in enumerate(RULE_GRID):
            rule_hits[i, j] = top20_hits(g, rule_score(g, p, lam))
    return rule_hits


def run_select_best(data, days, window: int | None, rule_hits: np.ndarray):
    """C: 每天选近 window 天 (None=expanding) 平均命中最高的规则."""
    hits, chosen = {}, {}
    for i, d in enumerate(days):
        if i < WARMUP:
            continue
        lo = 0 if window is None else max(0, i - window)
        past = rule_hits[lo:i]
        j = int(np.argmax(past.mean(axis=0)))
        hits[d] = rule_hits[i, j]
        chosen[d] = f"{RULE_GRID[j][0]}+{RULE_GRID[j][1]}*gap"
    return pd.Series(hits), pd.Series(chosen)


def run_blend_top_m(data, days, window: int | None, m: int, rule_hits: np.ndarray):
    """C+: 每天融合近 window 天表现最好的前 m 条规则 (等权平均得分)."""
    hits = {}
    for i, d in enumerate(days):
        if i < WARMUP:
            continue
        lo = 0 if window is None else max(0, i - window)
        past_mean = rule_hits[lo:i].mean(axis=0)
        top_j = np.argsort(-past_mean)[:m]
        g = data[data["date"] == d]
        score = np.mean([rule_score(g, *RULE_GRID[j]) for j in top_j], axis=0)
        hits[d] = top20_hits(g, score)
    return pd.Series(hits)


def run_rolling_ridge(data, days, window: int):
    """D: 只用近 window 天样本重训 Ridge 回归."""
    feat = [f"r_{e}" for e in EXPERTS]
    hits = {}
    for i, d in enumerate(days):
        if i < WARMUP:
            continue
        lo = max(0, i - window)
        tr = data[data["date"].isin(days[lo:i])]
        te = data[data["date"] == d]
        model = Ridge(alpha=10.0, random_state=RNG_SEED)
        model.fit(tr[feat].values, tr["hit"].values)
        hits[d] = top20_hits(te, model.predict(te[feat].values))
    return pd.Series(hits)


def fixed_rule_hits(data, days):
    """E131 固定规则在同一评估窗的命中 (公平对照)."""
    hits = {}
    for i, d in enumerate(days):
        if i < WARMUP:
            continue
        g = data[data["date"] == d]
        hits[d] = top20_hits(g, g["r_vf_xLSTM"].values + 0.25 * g["r_gap"].values)
    return pd.Series(hits)


def vote_hits(data, days):
    hits = {}
    for i, d in enumerate(days):
        if i < WARMUP:
            continue
        g = data[data["date"] == d]
        hits[d] = top20_hits(g, g["r_vote_frac"].values)
    return pd.Series(hits)


def perf(h: pd.Series) -> dict:
    half = len(h) // 2
    return {
        "days": int(len(h)),
        "mean": round(float(h.mean()), 4),
        "p_ge7": round(float((h >= 7).mean()), 4),
        "p_ge8": round(float((h >= 8).mean()), 4),
        "p_ge10": round(float((h >= 10).mean()), 4),
        "h1_mean": round(float(h.iloc[:half].mean()), 4),
        "h2_mean": round(float(h.iloc[half:].mean()), 4),
        "t_vs_5": round(float(sps.ttest_1samp(h, BASELINE).pvalue), 4),
    }


# ---------------------------------------------------------------- 可视化
def viz(results: dict[str, pd.Series], hedge_traj, ewma_traj, today_scored, today_date):
    # 1) 各机制 mean/P(≥7) 对比
    names = list(results)
    means = [results[n].mean() for n in names]
    p7 = [(results[n] >= 7).mean() for n in names]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    colors = [
        "#999999" if n.startswith(("基线", "共识", "固定")) else "#117733"
        for n in names
    ]
    axes[0].barh(names, means, color=colors)
    axes[0].axvline(BASELINE, color="red", ls="--", label="随机 5.0")
    axes[0].set_title("评估窗内平均命中数 /20")
    axes[0].legend()
    axes[1].barh(names, p7, color=colors)
    axes[1].set_title("P(命中≥7)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "viz1_method_compare.png"), dpi=130)
    plt.close(fig)

    # 2) 权重演化 (Hedge 与 EWMA)
    fig, axes = plt.subplots(2, 1, figsize=(13, 8), sharex=True)
    for traj, ax, title in [
        (hedge_traj, axes[0], "Hedge 乘性权重演化"),
        (ewma_traj, axes[1], "EWMA-softmax 权重演化"),
    ]:
        x = np.arange(len(traj))
        for e in EXPERTS:
            ax.plot(x, traj[e].values, label=e, lw=1.4)
        ax.set_title(title)
        ax.set_ylabel("权重")
    axes[1].set_xticks(x[::10])
    axes[1].set_xticklabels([d[5:] for d in ewma_traj.index[::10]], rotation=45)
    axes[0].legend(ncol=4, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "viz2_weight_evolution.png"), dpi=130)
    plt.close(fig)

    # 3) 每日命中走势: 最优自适应 vs 固定规则
    best_name = max(
        (n for n in results if n not in ("固定规则E131", "共识vote", "基线")),
        key=lambda n: results[n].mean(),
    )
    fig, ax = plt.subplots(figsize=(13, 4.5))
    fx = results["固定规则E131"]
    bs = results[best_name].reindex(fx.index)
    x = np.arange(len(fx))
    ax.plot(x, fx.values, "o-", label=f"固定规则 (mean={fx.mean():.2f})", alpha=0.6)
    ax.plot(x, bs.values, "s-", label=f"{best_name} (mean={bs.mean():.2f})", alpha=0.8)
    ax.axhline(BASELINE, color="red", ls="--", label="基线 5.0")
    ax.set_xticks(x[::5])
    ax.set_xticklabels([d[5:] for d in fx.index[::5]], rotation=45, fontsize=8)
    ax.set_ylabel("top-20 命中数")
    ax.set_title("自适应 vs 固定规则 — 每日命中走势")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "viz3_daily_series.png"), dpi=130)
    plt.close(fig)

    # 4) 今日得分全景
    fig, ax = plt.subplots(figsize=(14, 5))
    t = today_scored.sort_values("number")
    sel = set(today_scored.nlargest(20, "adaptive_score")["number"])
    colors = ["#ee7733" if n in sel else "#88aacc" for n in t["number"]]
    ax.bar(t["number"], t["adaptive_score"], color=colors)
    ax.set_xlabel("号码 1-80")
    ax.set_ylabel("自适应综合得分")
    ax.set_title(f"今日 ({today_date}) 自适应得分 — 橙色为推荐 20 号")
    ax.set_xticks(range(0, 81, 5))
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "viz4_today_scores.png"), dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------- 主流程
def main():
    data, today, today_date = build_dataset()
    data = add_expert_ranks(data)
    days = sorted(data["date"].unique())
    print(f"样本 {len(days)} 天; 评估窗 {len(days) - WARMUP} 天; 今日 = {today_date}")

    exp_hits = expert_daily_hits(data, days)
    exp_hits.to_csv(os.path.join(OUT_DIR, "expert_daily_hits.csv"))

    results: dict[str, pd.Series] = {}
    results["固定规则E131"] = fixed_rule_hits(data, days)
    results["共识vote"] = vote_hits(data, days)

    hedge_cfg = {}
    for eta in [0.5, 1.0, 2.0]:
        h, traj = run_hedge(data, days, eta)
        results[f"Hedge(eta={eta})"] = h
        hedge_cfg[eta] = traj
    ewma_cfg = {}
    for hl, tau in [(10, 1.0), (10, 2.0), (20, 1.0), (20, 2.0)]:
        h, traj = run_ewma_softmax(data, days, hl, tau)
        results[f"EWMA(hl={hl},tau={tau})"] = h
        ewma_cfg[(hl, tau)] = traj
    rule_hits_all = precompute_rule_hits(data, days)
    for win in [10, 20, None]:
        h, chosen = run_select_best(data, days, win, rule_hits_all)
        label = f"SelectBest(K={'exp' if win is None else win})"
        results[label] = h
        if win == 20:
            chosen.to_csv(os.path.join(OUT_DIR, "select_best_chosen_rules.csv"))
    for win, m in [(10, 2), (10, 3), (20, 2), (20, 3), (None, 3)]:
        label = f"BlendTop{m}(K={'exp' if win is None else win})"
        results[label] = run_blend_top_m(data, days, win, m, rule_hits_all)
    for win in [20, 40]:
        results[f"RollingRidge(K={win})"] = run_rolling_ridge(data, days, win)

    table = {name: perf(h) for name, h in results.items()}
    print(pd.DataFrame(table).T.to_string())

    # ---- 选出生产用自适应机制: 评估窗 mean 最高且 H1/H2 稳定 (都 > 基线)
    candidates = {
        n: t
        for n, t in table.items()
        if n not in ("固定规则E131", "共识vote")
        and t["h1_mean"] > BASELINE
        and t["h2_mean"] > BASELINE
    }
    best_name = max(candidates, key=lambda n: (table[n]["mean"], table[n]["p_ge7"]))
    print(f"\n>>> 生产采用: {best_name}  {table[best_name]}")

    # ---- 用选定机制对"今天"打分 (权重由全部历史在线更新到最新)
    today = today.copy()
    today["anti_Sparse"] = -today["vf_Sparse"].fillna(0.0)
    for e in EXPERTS:
        today[e] = today[e].fillna(data[e].mean())
        today[f"r_{e}"] = today[e].rank(pct=True)

    def final_weights_hedge(eta):
        w = np.ones(len(EXPERTS)) / len(EXPERTS)
        for d in days:
            g = data[data["date"] == d]
            payoff = np.array(
                [top20_hits(g, g[f"r_{e}"].values) for e in EXPERTS], dtype=float
            )
            w = w * np.exp(eta * (payoff - BASELINE) / 20.0)
            w /= w.sum()
        return w

    def final_weights_ewma(hl, tau):
        alpha = 1 - 0.5 ** (1 / hl)
        ewma = np.full(len(EXPERTS), BASELINE)
        for d in days:
            g = data[data["date"] == d]
            payoff = np.array(
                [top20_hits(g, g[f"r_{e}"].values) for e in EXPERTS], dtype=float
            )
            ewma = (1 - alpha) * ewma + alpha * payoff
        z = tau * (ewma - ewma.mean())
        w = np.exp(z - z.max())
        return w / w.sum()

    ranks_today = today[[f"r_{e}" for e in EXPERTS]].values
    if best_name.startswith("Hedge"):
        eta = float(best_name.split("=")[1].rstrip(")"))
        w_final = final_weights_hedge(eta)
        today["adaptive_score"] = ranks_today @ w_final
        weights_out = dict(zip(EXPERTS, np.round(w_final, 4).tolist()))
    elif best_name.startswith("EWMA"):
        inner = best_name[best_name.index("(") + 1 : -1]
        hl = float(inner.split(",")[0].split("=")[1])
        tau = float(inner.split(",")[1].split("=")[1])
        w_final = final_weights_ewma(hl, tau)
        today["adaptive_score"] = ranks_today @ w_final
        weights_out = dict(zip(EXPERTS, np.round(w_final, 4).tolist()))
    elif best_name.startswith("SelectBest"):
        k = best_name.split("=")[1].rstrip(")")
        win = None if k == "exp" else int(k)
        lo = 0 if win is None else max(0, len(days) - win)
        j = int(np.argmax(rule_hits_all[lo:].mean(axis=0)))
        p, lam = RULE_GRID[j]
        today["adaptive_score"] = today[f"r_{p}"].values + lam * today["r_gap"].values
        weights_out = {"rule": f"{p} + {lam}*gap"}
    elif best_name.startswith("BlendTop"):
        m = int(best_name[len("BlendTop")])
        k = best_name.split("=")[1].rstrip(")")
        win = None if k == "exp" else int(k)
        lo = 0 if win is None else max(0, len(days) - win)
        past_mean = rule_hits_all[lo:].mean(axis=0)
        top_j = np.argsort(-past_mean)[:m]
        today["adaptive_score"] = np.mean(
            [
                today[f"r_{RULE_GRID[j][0]}"].values
                + RULE_GRID[j][1] * today["r_gap"].values
                for j in top_j
            ],
            axis=0,
        )
        weights_out = {
            "rules": [f"{RULE_GRID[j][0]} + {RULE_GRID[j][1]}*gap" for j in top_j]
        }
    else:  # RollingRidge
        win = int(best_name.split("=")[1].rstrip(")"))
        feat = [f"r_{e}" for e in EXPERTS]
        tr = data[data["date"].isin(days[-win:])]
        model = Ridge(alpha=10.0, random_state=RNG_SEED)
        model.fit(tr[feat].values, tr["hit"].values)
        today["adaptive_score"] = model.predict(today[feat].values)
        weights_out = dict(zip(EXPERTS, np.round(model.coef_, 4).tolist()))

    top20 = sorted(today.nlargest(20, "adaptive_score")["number"].tolist())

    # 可视化用最优 eta / (hl,tau) 的轨迹
    best_eta = max([0.5, 1.0, 2.0], key=lambda e: results[f"Hedge(eta={e})"].mean())
    best_ec = max(
        [(10, 1.0), (10, 2.0), (20, 1.0), (20, 2.0)],
        key=lambda c: results[f"EWMA(hl={c[0]},tau={c[1]})"].mean(),
    )
    viz(results, hedge_cfg[best_eta], ewma_cfg[best_ec], today, today_date)

    today.sort_values("adaptive_score", ascending=False).to_csv(
        os.path.join(OUT_DIR, "today_scored.csv"), index=False
    )
    summary = {
        "seed": RNG_SEED,
        "days_total": len(days),
        "warmup_days": WARMUP,
        "eval_days": len(days) - WARMUP,
        "today": today_date,
        "methods": table,
        "production_method": best_name,
        "production_weights": weights_out,
        "today_top20_adaptive": top20,
    }
    with open(os.path.join(OUT_DIR, "summary.json"), "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


if __name__ == "__main__":
    main()
