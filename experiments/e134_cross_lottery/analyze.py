"""E134 — 大乐透(DLT)/双色球(SSQ) 开奖对 KL8 下一期选号的跨彩种信号检验.

任务: 更新 dlt/ssq 数据后, 把这两个彩种的开奖当作 KL8 的"协变量"深度研究,
检验对 KL8 下一期选号有没有提升。E118 已证明"多彩种混合训练"无效, 本实验
换一个角度: 不重训模型, 而是把最近一期 dlt/ssq 开奖作为外部条件信号,
从三个层面做严格检验:

  A. 号码级条件化 (全量 KL8 历史 ~2000 期):
     - 号码 n 出现在最近一期 dlt 前区 / ssq 红球 中, KL8 下一期开出 n 的
       概率是否偏离 0.25 (基线)。含同日与严格前一日两种对齐, 二项检验 +
       置换检验 + FDR 校正。
     - 派生映射信号: dlt/ssq 和值 mod 80、后区/蓝球直映射等。
  B. 结构级预测 (walk-forward): 用最近 dlt/ssq 的结构特征 (和值/奇数/跨度)
     预测 KL8 下一期结构 (和值/奇数/分区计数), Ridge vs 均值基线。
  C. 选号规则融合 (65 天生产窗): 在 E131/E132 的特征体系上加入跨彩种
     特征 (in_dlt / in_ssq / gap 加权), 检验单特征 AUC 与融合规则
     rank(vf_xLSTM)+0.25*rank(gap)+λ*cross 是否提升 top-20 命中。

产出: results/ 下 summary.json、可视化 PNG、REPORT 数据。
用法:  .venv/bin/python experiments/e134_cross_lottery/analyze.py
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
KL8_CSV = os.path.join(ROOT, "Data", "kl8_data.csv")
DLT_CSV = os.path.join(ROOT, "Data", "dlt_data.csv")
SSQ_CSV = os.path.join(ROOT, "Data", "ssq_data.csv")
FORECAST_DIR = os.path.join(ROOT, "Forecasted", "kl8")
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUT_DIR, exist_ok=True)

RNG_SEED = 42
rng = np.random.default_rng(RNG_SEED)

NUMBERS = list(range(1, 81))
BASE_P = 0.25  # KL8 每号每期出现概率 20/80
N_PERM = 2000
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


# ---------------------------------------------------------------- 数据加载
def load_kl8() -> pd.DataFrame:
    cols = ["issue", "date"] + [f"num_{i}" for i in range(1, 21)]
    df = pd.read_csv(KL8_CSV, usecols=cols)
    df["date"] = pd.to_datetime(df["date"])
    df["nums"] = df[[f"num_{i}" for i in range(1, 21)]].values.tolist()
    df["nums"] = df["nums"].apply(lambda xs: frozenset(int(x) for x in xs))
    return df[["issue", "date", "nums"]].sort_values("issue").reset_index(drop=True)


def load_dlt() -> pd.DataFrame:
    df = pd.read_csv(DLT_CSV)
    df["date"] = pd.to_datetime(df["date"])
    df["front"] = df[[f"front_{i}" for i in range(1, 6)]].values.tolist()
    df["front"] = df["front"].apply(lambda xs: frozenset(int(x) for x in xs))
    df["back"] = df[[f"back_{i}" for i in range(1, 3)]].values.tolist()
    df["back"] = df["back"].apply(lambda xs: frozenset(int(x) for x in xs))
    return df[["date", "front", "back"]].sort_values("date").reset_index(drop=True)


def load_ssq() -> pd.DataFrame:
    df = pd.read_csv(SSQ_CSV)
    df["date"] = pd.to_datetime(df["date"])
    df["red"] = df[[f"red_{i}" for i in range(1, 7)]].values.tolist()
    df["red"] = df["red"].apply(lambda xs: frozenset(int(x) for x in xs))
    df["blue"] = df["blue_1"].astype(int)
    return df[["date", "red", "blue"]].sort_values("date").reset_index(drop=True)


def latest_before(dates: pd.Series, target: pd.Timestamp, inclusive: bool) -> int:
    """返回 dates 中 <= target (inclusive) 或 < target 的最后一个索引, 无则 -1."""
    if inclusive:
        idx = dates.searchsorted(target, side="right") - 1
    else:
        idx = dates.searchsorted(target, side="left") - 1
    return int(idx)


# ---------------------------------------------------------------- A. 号码级条件化
def number_level_tests(kl8, dlt, ssq) -> tuple[pd.DataFrame, dict]:
    """对每个信号: 统计 P(KL8 开出 n | 信号(n)=1) 与置换零分布比较."""
    # 注: KL8 每晚 21:30 开奖, SSQ 21:15 (二四日), DLT 21:25 (一三六),
    # 同日 dlt/ssq 开奖在 KL8 之前, 理论上可用; 但为稳妥同时测 strict-前日 版本。
    signals = {
        "dlt_front_incl": ("dlt", "front", True),
        "dlt_front_strict": ("dlt", "front", False),
        "ssq_red_incl": ("ssq", "red", True),
        "ssq_red_strict": ("ssq", "red", False),
        "dlt_back_incl": ("dlt", "back", True),
        "ssq_blue_incl": ("ssq", "blue", True),
    }
    src = {"dlt": dlt, "ssq": ssq}

    # 预构建: 每个 kl8 期 -> 各信号命中的号码集合
    per_number = defaultdict(
        lambda: defaultdict(lambda: [0, 0])
    )  # sig -> n -> [hit, tot]
    agg = {s: [0, 0, 0, 0] for s in signals}  # hit1, tot1, hit0, tot0 (仅信号域内号码)

    domain = {
        "dlt_front_incl": range(1, 36),
        "dlt_front_strict": range(1, 36),
        "ssq_red_incl": range(1, 34),
        "ssq_red_strict": range(1, 34),
        "dlt_back_incl": range(1, 13),
        "ssq_blue_incl": range(1, 17),
    }

    # 每期信号集合缓存 (用于置换检验)
    day_sets = {s: [] for s in signals}
    day_draws = []

    for _, row in kl8.iterrows():
        t = row["date"]
        draw = row["nums"]
        day_draws.append(draw)
        for sig, (which, col, incl) in signals.items():
            df = src[which]
            i = latest_before(df["date"], t, incl)
            if i < 0:
                day_sets[sig].append(frozenset())
                continue
            v = df.iloc[i][col]
            fs = frozenset([v]) if isinstance(v, (int, np.integer)) else v
            day_sets[sig].append(fs)
            for n in domain[sig]:
                cond = n in fs
                hit = n in draw
                if cond:
                    agg[sig][0] += hit
                    agg[sig][1] += 1
                else:
                    agg[sig][2] += hit
                    agg[sig][3] += 1
                pn = per_number[sig][n]
                if cond:
                    pn[0] += hit
                    pn[1] += 1

    rows = []
    perm_p = {}
    for sig in signals:
        h1, t1, h0, t0 = agg[sig]
        p1 = h1 / t1 if t1 else np.nan
        p0 = h0 / t0 if t0 else np.nan
        # 二项检验 vs 0.25
        binom_p = sps.binomtest(h1, t1, BASE_P).pvalue if t1 else np.nan
        # 置换检验: 打乱 kl8 draw 顺序 (破坏与信号的时间对应) 重算 p1
        obs = p1
        null = np.zeros(N_PERM)
        sets_ = day_sets[sig]
        idx_all = np.arange(len(day_draws))
        for b in range(N_PERM):
            perm = rng.permutation(idx_all)
            hh, tt = 0, 0
            for j, fs in zip(perm, sets_):
                if not fs:
                    continue
                d = day_draws[j]
                inter = len(fs & d)
                hh += inter
                tt += len(fs)
            null[b] = hh / tt if tt else np.nan
        pp = float((np.abs(null - BASE_P) >= abs(obs - BASE_P)).mean())
        perm_p[sig] = pp
        rows.append(
            {
                "signal": sig,
                "P(hit|cond=1)": round(p1, 5),
                "P(hit|cond=0)": round(p0, 5),
                "n_cond": t1,
                "lift": round(p1 - BASE_P, 5),
                "binom_p": round(binom_p, 5),
                "perm_p": round(pp, 5),
            }
        )
    tbl = pd.DataFrame(rows)

    # 派生映射: 和值 mod 80 + 1 -> 该号下一期是否更容易开出
    derived = []
    for name, which, col in [
        ("dlt_front_sum_mod80", "dlt", "front"),
        ("ssq_red_sum_mod80", "ssq", "red"),
    ]:
        df = src[which]
        hits, tot = 0, 0
        for _, row in kl8.iterrows():
            i = latest_before(df["date"], row["date"], True)
            if i < 0:
                continue
            m = (sum(df.iloc[i][col]) % 80) + 1
            hits += m in row["nums"]
            tot += 1
        p = hits / tot
        derived.append(
            {
                "signal": name,
                "P(hit|cond=1)": round(p, 5),
                "P(hit|cond=0)": np.nan,
                "n_cond": tot,
                "lift": round(p - BASE_P, 5),
                "binom_p": round(sps.binomtest(hits, tot, BASE_P).pvalue, 5),
                "perm_p": np.nan,
            }
        )
    tbl = pd.concat([tbl, pd.DataFrame(derived)], ignore_index=True)

    # FDR (BH) 校正 binom_p
    m = tbl["binom_p"].notna().sum()
    order = tbl["binom_p"].rank(method="first")
    tbl["fdr_sig_5pct"] = (tbl["binom_p"] <= 0.05 * order / m) & tbl["binom_p"].notna()

    # 号码级明细 (用于热图): 每个信号每个号码的条件命中率
    detail = []
    for sig in signals:
        for n, (h, t) in per_number[sig].items():
            if t >= 30:
                detail.append({"signal": sig, "number": n, "p_hit": h / t, "n_cond": t})
    return tbl, {"detail": pd.DataFrame(detail), "day_sets": day_sets}


# ---------------------------------------------------------------- B. 结构级预测
def structure_tests(kl8, dlt, ssq) -> pd.DataFrame:
    """最近 dlt/ssq 结构特征 -> KL8 下一期结构, walk-forward Ridge vs 均值."""
    rows = []
    for _, row in kl8.iterrows():
        t = row["date"]
        draw = sorted(row["nums"])
        di = latest_before(dlt["date"], t, True)
        si = latest_before(ssq["date"], t, True)
        if di < 0 or si < 0:
            continue
        f = sorted(dlt.iloc[di]["front"])
        r = sorted(ssq.iloc[si]["red"])
        rows.append(
            {
                "date": t,
                # 特征: dlt/ssq 结构
                "dlt_sum": sum(f),
                "dlt_odd": sum(x % 2 for x in f),
                "dlt_span": f[-1] - f[0],
                "dlt_back_sum": sum(dlt.iloc[di]["back"]),
                "ssq_sum": sum(r),
                "ssq_odd": sum(x % 2 for x in r),
                "ssq_span": r[-1] - r[0],
                "ssq_blue": ssq.iloc[si]["blue"],
                # 目标: KL8 结构
                "kl8_sum": sum(draw),
                "kl8_odd": sum(x % 2 for x in draw),
                "kl8_zone1": sum(1 for x in draw if x <= 20),
                "kl8_zone4": sum(1 for x in draw if x > 60),
                "kl8_max": draw[-1],
            }
        )
    df = pd.DataFrame(rows).sort_values("date").reset_index(drop=True)
    feats = [
        "dlt_sum",
        "dlt_odd",
        "dlt_span",
        "dlt_back_sum",
        "ssq_sum",
        "ssq_odd",
        "ssq_span",
        "ssq_blue",
    ]
    targets = ["kl8_sum", "kl8_odd", "kl8_zone1", "kl8_zone4", "kl8_max"]
    out = []
    n_test = 400  # 最近 400 期 walk-forward (每 20 期重训一次, 提速)
    for tgt in targets:
        preds, base, actual = [], [], []
        for lo in range(len(df) - n_test, len(df), 20):
            tr = df.iloc[:lo]
            te = df.iloc[lo : lo + 20]
            model = Ridge(alpha=1.0)
            model.fit(tr[feats].values, tr[tgt].values)
            preds.extend(model.predict(te[feats].values))
            base.extend([tr[tgt].mean()] * len(te))
            actual.extend(te[tgt].values)
        preds, base, actual = map(np.asarray, (preds, base, actual))
        mae_m = np.abs(preds - actual).mean()
        mae_b = np.abs(base - actual).mean()
        # Spearman: 预测 vs 实际
        rho, rho_p = sps.spearmanr(preds, actual)
        out.append(
            {
                "target": tgt,
                "mae_model": round(float(mae_m), 4),
                "mae_baseline": round(float(mae_b), 4),
                "improve_pct": round(float((mae_b - mae_m) / mae_b * 100), 3),
                "spearman": round(float(rho), 4),
                "spearman_p": round(float(rho_p), 4),
            }
        )
    return pd.DataFrame(out)


# ---------------------------------------------------------------- C. 选号规则融合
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
        row = {"number": n, "vote_frac": votes[n] / n_global if n_global else 0.0}
        for cat in CATEGORIES:
            pools = cat_pools.get(cat, {})
            row[f"vf_{cat}"] = (
                sum(1 for fs in pools if n in fs) / len(pools) if pools else np.nan
            )
        rows.append(row)
    return pd.DataFrame(rows)


def cross_features_for_date(t: pd.Timestamp, dlt, ssq) -> pd.DataFrame:
    """跨彩种特征: 号码 n 是否出现在最近一期 dlt 前区 / ssq 红球 (含衰减计数)."""
    di = latest_before(dlt["date"], t, True)
    si = latest_before(ssq["date"], t, True)
    front = dlt.iloc[di]["front"] if di >= 0 else frozenset()
    red = ssq.iloc[si]["red"] if si >= 0 else frozenset()
    # 近 5 期加权出现次数 (半衰权重)
    dlt_w = Counter()
    for k in range(5):
        j = di - k
        if j < 0:
            break
        for n in dlt.iloc[j]["front"]:
            dlt_w[n] += 0.5**k
    ssq_w = Counter()
    for k in range(5):
        j = si - k
        if j < 0:
            break
        for n in ssq.iloc[j]["red"]:
            ssq_w[n] += 0.5**k
    rows = []
    for n in NUMBERS:
        rows.append(
            {
                "number": n,
                "in_dlt": 1.0 if n in front else 0.0,
                "in_ssq": 1.0 if n in red else 0.0,
                "dlt_w5": dlt_w.get(n, 0.0),
                "ssq_w5": ssq_w.get(n, 0.0),
            }
        )
    return pd.DataFrame(rows)


def history_features(draws: pd.DataFrame, upto_idx: int) -> pd.DataFrame:
    hist = draws.iloc[:upto_idx]
    gap = {n: 999 for n in NUMBERS}
    for back, fs in enumerate(reversed(hist.tail(200)["nums"].tolist()), start=1):
        for n in fs:
            if gap[n] == 999:
                gap[n] = back
    return pd.DataFrame([{"number": n, "gap": min(gap[n], 60)} for n in NUMBERS])


def rule_fusion_test(kl8, dlt, ssq) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """65 天生产窗: 跨彩种特征 AUC + 融合规则 walk-forward top-20 命中."""
    preds_by_date = load_predictions()
    date_to_idx = {d.strftime("%Y-%m-%d"): i for i, d in enumerate(kl8["date"])}
    full_days = sorted(
        d
        for d, preds in preds_by_date.items()
        if len({p["category"] for p in preds}) >= 8
    )
    frames = []
    for d in full_days:
        if d not in date_to_idx:
            continue
        idx = date_to_idx[d]
        t = kl8.iloc[idx]["date"]
        m = day_vote_features(preds_by_date[d])
        m = m.merge(cross_features_for_date(t, dlt, ssq), on="number")
        m = m.merge(history_features(kl8, idx), on="number")
        m["date"] = d
        m["hit"] = m["number"].isin(kl8.iloc[idx]["nums"]).astype(int)
        frames.append(m)
    data = pd.concat(frames, ignore_index=True)
    days = sorted(data["date"].unique())

    # --- 单特征 AUC (跨彩种 vs 参照特征)
    auc_rows = []
    for f in ["in_dlt", "in_ssq", "dlt_w5", "ssq_w5", "vf_xLSTM", "gap", "vote_frac"]:
        v = data[f].fillna(data[f].mean())
        auc = roc_auc_score(data["hit"], v)
        # 按天 bootstrap AUC 置信
        day_aucs = []
        for d in days:
            g = data[data["date"] == d]
            if g["hit"].nunique() > 1:
                day_aucs.append(roc_auc_score(g["hit"], g[f].fillna(g[f].mean())))
        day_aucs = np.array(day_aucs)
        tt = sps.ttest_1samp(day_aucs, 0.5)
        auc_rows.append(
            {
                "feature": f,
                "auc_pooled": round(float(auc), 4),
                "auc_day_mean": round(float(day_aucs.mean()), 4),
                "t_p_vs_0.5": round(float(tt.pvalue), 4),
            }
        )
    auc_tbl = pd.DataFrame(auc_rows)

    # --- 融合规则: base = rank(vf_xLSTM) + 0.25*rank(gap); + λ*cross
    d2 = data.copy()
    for f in ["vf_xLSTM", "gap", "in_dlt", "in_ssq", "dlt_w5", "ssq_w5"]:
        d2[f] = d2[f].fillna(d2[f].mean())
        d2[f"r_{f}"] = d2.groupby("date")[f].rank(pct=True)

    def top20_hits(g, score):
        idx = np.argsort(-score)[:20]
        return int(g["hit"].values[idx].sum())

    fusion = {}
    variants = {"base(E131)": ("none", 0.0)}
    for cf in ["in_dlt", "in_ssq", "dlt_w5", "ssq_w5"]:
        for lam in [0.15, 0.3, 0.5, -0.15, -0.3]:
            variants[f"base+{lam}*{cf}"] = (cf, lam)
    for name, (cf, lam) in variants.items():
        hits = []
        for d in days:
            g = d2[d2["date"] == d]
            score = g["r_vf_xLSTM"].values + 0.25 * g["r_gap"].values
            if cf != "none":
                score = score + lam * g[f"r_{cf}"].values
            hits.append(top20_hits(g, score))
        hits = np.array(hits)
        fusion[name] = {
            "mean": round(float(hits.mean()), 4),
            "p_ge7": round(float((hits >= 7).mean()), 4),
            "t_p_vs_base5": round(float(sps.ttest_1samp(hits, 5.0).pvalue), 4),
        }
    fusion_tbl = pd.DataFrame(fusion).T.reset_index(names="rule")

    # 与 base 的逐日配对检验 (最优跨彩种变体)
    base_hits = []
    for d in days:
        g = d2[d2["date"] == d]
        base_hits.append(
            top20_hits(g, g["r_vf_xLSTM"].values + 0.25 * g["r_gap"].values)
        )
    base_hits = np.array(base_hits)
    best_cross = max(
        (k for k in fusion if k != "base(E131)"), key=lambda k: fusion[k]["mean"]
    )
    cf, lam = variants[best_cross]
    cross_hits = []
    for d in days:
        g = d2[d2["date"] == d]
        s = (
            g["r_vf_xLSTM"].values
            + 0.25 * g["r_gap"].values
            + lam * g[f"r_{cf}"].values
        )
        cross_hits.append(top20_hits(g, s))
    cross_hits = np.array(cross_hits)
    paired = sps.ttest_rel(cross_hits, base_hits)
    extras = {
        "days": len(days),
        "best_cross_variant": best_cross,
        "paired_diff_mean": round(float((cross_hits - base_hits).mean()), 4),
        "paired_p": round(float(paired.pvalue), 4),
    }
    return auc_tbl, fusion_tbl, extras


# ---------------------------------------------------------------- 可视化
def viz(tbl_a, detail, tbl_b, auc_tbl, fusion_tbl):
    # 1) 号码级条件命中率 (信号=1) vs 基线
    fig, ax = plt.subplots(figsize=(10, 5))
    t = tbl_a.dropna(subset=["binom_p"])
    colors = ["#cc3311" if s else "#4477aa" for s in t["fdr_sig_5pct"]]
    ax.barh(t["signal"], t["P(hit|cond=1)"], color=colors)
    ax.axvline(BASE_P, color="red", ls="--", label="基线 0.25")
    ax.set_title("KL8 条件命中率: 号码出现在最近 DLT/SSQ 开奖中 (红=FDR5% 显著)")
    ax.set_xlim(0.2, 0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "viz1_conditional_hit.png"), dpi=130)
    plt.close(fig)

    # 2) 号码级明细散点 (dlt_front / ssq_red)
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5), sharey=True)
    for ax, sig, title in [
        (axes[0], "dlt_front_incl", "DLT 前区 (1-35)"),
        (axes[1], "ssq_red_incl", "SSQ 红球 (1-33)"),
    ]:
        g = detail[detail["signal"] == sig].sort_values("number")
        ax.bar(g["number"], g["p_hit"], color="#4477aa")
        ax.axhline(BASE_P, color="red", ls="--")
        ax.set_title(f"{title}: 该号出现在最近开奖后, KL8 下一期开出率")
        ax.set_xlabel("号码")
    axes[0].set_ylabel("P(KL8 开出 | 出现于源彩种)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "viz2_per_number.png"), dpi=130)
    plt.close(fig)

    # 3) 结构级: 模型 vs 基线 MAE
    fig, ax = plt.subplots(figsize=(9, 4.5))
    x = np.arange(len(tbl_b))
    w = 0.38
    ax.bar(x - w / 2, tbl_b["mae_baseline"], w, label="均值基线", color="#999999")
    ax.bar(
        x + w / 2, tbl_b["mae_model"], w, label="Ridge(dlt/ssq特征)", color="#117733"
    )
    ax.set_xticks(x)
    ax.set_xticklabels(tbl_b["target"])
    ax.set_ylabel("MAE (walk-forward 400 期)")
    ax.set_title("结构级预测: DLT/SSQ 特征能否预测 KL8 下一期结构")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "viz3_structure_mae.png"), dpi=130)
    plt.close(fig)

    # 4) 特征 AUC + 融合规则对比
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    colors = [
        "#ee7733" if f.startswith(("in_", "dlt", "ssq")) else "#4477aa"
        for f in auc_tbl["feature"]
    ]
    axes[0].barh(auc_tbl["feature"], auc_tbl["auc_day_mean"], color=colors)
    axes[0].axvline(0.5, color="red", ls="--")
    axes[0].set_xlim(0.45, 0.55)
    axes[0].set_title("单特征日均 AUC (橙=跨彩种, 蓝=参照)")
    ft = fusion_tbl.sort_values("mean")
    colors2 = ["#999999" if r == "base(E131)" else "#ee7733" for r in ft["rule"]]
    axes[1].barh(ft["rule"], ft["mean"], color=colors2)
    axes[1].axvline(5.0, color="red", ls="--", label="随机 5.0")
    axes[1].set_xlim(4.5, 6.0)
    axes[1].set_title("融合规则 top-20 平均命中 (65 天)")
    axes[1].legend()
    axes[1].tick_params(axis="y", labelsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "viz4_auc_fusion.png"), dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------- 主流程
def main():
    kl8, dlt, ssq = load_kl8(), load_dlt(), load_ssq()
    print(
        f"数据: kl8 {len(kl8)} 期至 {kl8['date'].max().date()}, "
        f"dlt {len(dlt)} 期至 {dlt['date'].max().date()}, "
        f"ssq {len(ssq)} 期至 {ssq['date'].max().date()}"
    )

    print("\n[A] 号码级条件化检验 ...")
    tbl_a, aux = number_level_tests(kl8, dlt, ssq)
    print(tbl_a.to_string(index=False))
    tbl_a.to_csv(os.path.join(OUT_DIR, "A_number_level.csv"), index=False)
    aux["detail"].to_csv(os.path.join(OUT_DIR, "A_per_number_detail.csv"), index=False)

    print("\n[B] 结构级 walk-forward 预测 ...")
    tbl_b = structure_tests(kl8, dlt, ssq)
    print(tbl_b.to_string(index=False))
    tbl_b.to_csv(os.path.join(OUT_DIR, "B_structure.csv"), index=False)

    print("\n[C] 选号规则融合 (65 天生产窗) ...")
    auc_tbl, fusion_tbl, extras = rule_fusion_test(kl8, dlt, ssq)
    print(auc_tbl.to_string(index=False))
    print(fusion_tbl.to_string(index=False))
    print(extras)
    auc_tbl.to_csv(os.path.join(OUT_DIR, "C_feature_auc.csv"), index=False)
    fusion_tbl.to_csv(os.path.join(OUT_DIR, "C_fusion_rules.csv"), index=False)

    viz(tbl_a, aux["detail"], tbl_b, auc_tbl, fusion_tbl)

    n_sig = int(tbl_a["fdr_sig_5pct"].sum())
    summary = {
        "seed": RNG_SEED,
        "data": {
            "kl8_rows": len(kl8),
            "kl8_latest": str(kl8["date"].max().date()),
            "dlt_rows": len(dlt),
            "dlt_latest": str(dlt["date"].max().date()),
            "ssq_rows": len(ssq),
            "ssq_latest": str(ssq["date"].max().date()),
        },
        "A_number_level": {
            "n_signals": int(tbl_a["binom_p"].notna().sum()),
            "n_fdr_significant": n_sig,
            "table": tbl_a.to_dict(orient="records"),
        },
        "B_structure": tbl_b.to_dict(orient="records"),
        "C_fusion": {
            "feature_auc": auc_tbl.to_dict(orient="records"),
            "rules": fusion_tbl.to_dict(orient="records"),
            **extras,
        },
    }
    with open(os.path.join(OUT_DIR, "summary.json"), "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("\nsummary.json 已写出")
    return summary


if __name__ == "__main__":
    main()
