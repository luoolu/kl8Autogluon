#!/usr/bin/env python3
"""E138 — 双曲线拟合与预测分析 (kl8).

用户 2026-07-28: 把每天的 20 个开奖号码当成 20 个数据点连成一条曲线; 把每个位置的
号长期连起来当成另一条曲线; 两条曲线都拟合并做预测分析, 看看提升情况。

两条曲线的定义
--------------
* **曲线 1 (期内曲线)**: 一期开奖排序后 ``y[1..20]`` 关于位置 ``x=1..20`` ——
  每期一条, 共 T 条。
* **曲线 2 (位置时序曲线)**: 固定位置 ``k``, ``y_k[t]`` 随期号 ``t`` 变化 ——
  共 20 条, 每条长 T。

E103 已经**诊断**过这两条曲线 (位置 lag-1 自相关 0.022; 梯子命中 25.8%),
但从没**真正拟合**过它们, 也没做过无泄漏的一步预测评分。本实验补上, 并加一个
E103 没问过的问题: **曲线的形状本身有没有时间结构** (Part D)。

无泄漏契约
----------
所有预测型评分只用 ``draws[:t]`` 拟合, 预测第 ``t`` 期 —— 与 E112/E135/E136 相同。
描述性统计 (拟合优度、自相关) 用全样本, 并明确标注为描述性。

时间轴 = ``issue`` (E95: ``date`` 有春节/国庆多日间断)。
"""

from __future__ import annotations

import json
from math import erf, sqrt
from pathlib import Path

import numpy as np
import pandas as pd

EXP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EXP_DIR.parent.parent
DATA_CSV = PROJECT_ROOT / "Data" / "kl8_data.csv"

N_UNIVERSE = 80
DRAW_SIZE = 20
BASELINE = DRAW_SIZE / N_UNIVERSE  # 0.25
BOOT_SEED = 20260728
N_BOOT = 2000
N_TARGETS = 200  # 无泄漏评分的目标期数
MIN_CONTEXT = 1200


# --------------------------------------------------------------------------- #
# 数据
# --------------------------------------------------------------------------- #
def load_draws() -> np.ndarray:
    """``(T, 20)`` 升序排序的开奖矩阵, 按 issue 排序去重 (E95)。"""
    df = pd.read_csv(DATA_CSV)
    df = (
        df.sort_values("issue")
        .drop_duplicates(subset="issue", keep="last")
        .reset_index(drop=True)
    )
    cols = [f"num_{i}" for i in range(1, DRAW_SIZE + 1)]
    arr = df[cols].to_numpy(dtype=float)
    return np.sort(arr, axis=1)


def order_stat_ladder() -> np.ndarray:
    """理论阶统计梯子 ``E[k] = k·(N+1)/(n+1)`` —— 20 个数从 1..80 均匀取样时,
    第 k 小的期望值。E103 证明这就是 MSE 回归在无信号数据上的收敛点。"""
    k = np.arange(1, DRAW_SIZE + 1)
    return k * (N_UNIVERSE + 1) / (DRAW_SIZE + 1)


# --------------------------------------------------------------------------- #
# 通用统计
# --------------------------------------------------------------------------- #
def bootstrap_ci(values, n_boot: int = N_BOOT, seed: int = BOOT_SEED):
    arr = np.asarray(values, dtype=np.float64)
    if arr.size < 2:
        return (float(arr[0]), float(arr[0])) if arr.size else (0.0, 0.0)
    rng = np.random.default_rng(seed)
    means = arr[rng.integers(0, arr.size, size=(n_boot, arr.size))].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def one_sided_p(rates, baseline: float = BASELINE, seed: int = BOOT_SEED) -> float:
    arr = np.asarray(rates, dtype=np.float64)
    if arr.size < 2:
        return 1.0
    rng = np.random.default_rng(seed)
    means = arr[rng.integers(0, arr.size, size=(N_BOOT, arr.size))].mean(axis=1)
    return float((means <= baseline).mean())


def bh_fdr(pvals: list[float], q: float = 0.05) -> list[bool]:
    n = len(pvals)
    if n == 0:
        return []
    order = np.argsort(pvals)
    reject = np.zeros(n, dtype=bool)
    thresh = 0
    for rank, idx in enumerate(order, start=1):
        if pvals[idx] <= q * rank / n:
            thresh = rank
    for rank, idx in enumerate(order, start=1):
        if rank <= thresh:
            reject[idx] = True
    return reject.tolist()


def autocorr(x: np.ndarray, lag: int) -> float:
    """标准 lag-k 自相关 (中心化)。"""
    x = np.asarray(x, dtype=np.float64)
    if lag >= x.size or x.size < 3:
        return 0.0
    a, b = x[:-lag], x[lag:]
    a = a - a.mean()
    b = b - b.mean()
    denom = np.sqrt((a**2).sum() * (b**2).sum())
    return float((a * b).sum() / denom) if denom > 0 else 0.0


def ci95_of_autocorr(n: int) -> float:
    """白噪声下自相关的 95% 界 ≈ 1.96/√n —— 超出才算非噪声。"""
    return 1.96 / np.sqrt(max(n, 1))


# --------------------------------------------------------------------------- #
# Part A — 曲线 1: 期内曲线的拟合
# --------------------------------------------------------------------------- #
def fit_within_draw_curves(draws: np.ndarray) -> dict:
    """每期一条曲线, 比较几个拟合族对 ``y[1..20]`` 的解释力。

    重点不是"能不能拟合好"(阶统计几何天然就很规整), 而是**扣掉梯子之后还剩什么**。
    """
    x = np.arange(1, DRAW_SIZE + 1, dtype=float)
    ladder = order_stat_ladder()
    T = draws.shape[0]

    def r2(y, yhat):
        ss_res = ((y - yhat) ** 2).sum()
        ss_tot = ((y - y.mean()) ** 2).sum()
        return 1 - ss_res / ss_tot if ss_tot > 0 else 0.0

    families = {"ladder": [], "linear": [], "poly2": [], "poly3": [], "spline_like": []}
    resid_by_pos = np.zeros((T, DRAW_SIZE))
    for t in range(T):
        y = draws[t]
        families["ladder"].append(r2(y, ladder))
        for name, deg in (("linear", 1), ("poly2", 2), ("poly3", 3)):
            families[name].append(r2(y, np.polyval(np.polyfit(x, y, deg), x)))
        # "spline_like" = 分段线性 (3 段), 每期自由度更高的上界参照
        knots = [0, 6, 13, DRAW_SIZE]
        yhat = np.empty_like(y)
        for a, b in zip(knots[:-1], knots[1:]):
            seg = slice(a, b)
            yhat[seg] = np.polyval(np.polyfit(x[seg], y[seg], 1), x[seg])
        families["spline_like"].append(r2(y, yhat))
        resid_by_pos[t] = y - ladder

    return {
        "n_draws": int(T),
        "r2_mean": {k: round(float(np.mean(v)), 4) for k, v in families.items()},
        "r2_std": {k: round(float(np.std(v)), 4) for k, v in families.items()},
        "ladder_residual_std_by_pos": [
            round(float(s), 3) for s in resid_by_pos.std(axis=0)
        ],
        "ladder_residual_mean_by_pos": [
            round(float(m), 3) for m in resid_by_pos.mean(axis=0)
        ],
        "ladder_residual_overall_std": round(float(resid_by_pos.std()), 3),
    }


# --------------------------------------------------------------------------- #
# Part B — 曲线 2: 位置时序曲线的诊断与拟合
# --------------------------------------------------------------------------- #
def diagnose_position_series(draws: np.ndarray, max_lag: int = 10) -> dict:
    """20 条位置曲线各自的自相关谱 + 与白噪声界的比较。"""
    T = draws.shape[0]
    bound = ci95_of_autocorr(T)
    per_pos = []
    for k in range(DRAW_SIZE):
        series = draws[:, k]
        acs = [autocorr(series, lag) for lag in range(1, max_lag + 1)]
        per_pos.append(
            {
                "position": k + 1,
                "mean": round(float(series.mean()), 3),
                "ladder": round(float(order_stat_ladder()[k]), 3),
                "std": round(float(series.std()), 3),
                "ac": [round(a, 4) for a in acs],
                "max_abs_ac": round(float(np.max(np.abs(acs))), 4),
                "n_ac_outside_ci": int(np.sum(np.abs(acs) > bound)),
            }
        )
    all_ac1 = [p["ac"][0] for p in per_pos]
    return {
        "n_draws": int(T),
        "white_noise_ci95": round(float(bound), 4),
        "mean_abs_lag1_ac": round(float(np.mean(np.abs(all_ac1))), 4),
        "n_positions_with_any_ac_outside_ci": int(
            sum(1 for p in per_pos if p["n_ac_outside_ci"] > 0)
        ),
        "expected_false_positives": round(DRAW_SIZE * max_lag * 0.05, 1),
        "total_ac_tests": DRAW_SIZE * max_lag,
        "total_outside_ci": int(sum(p["n_ac_outside_ci"] for p in per_pos)),
        "per_position": per_pos,
    }


def _forecast_position(hist: np.ndarray, method: str) -> float:
    """用一条位置曲线的历史 ``hist`` 预测下一个值 (纯函数, 只看过去)。"""
    if method == "ladder":
        return float("nan")  # 由调用方填理论值
    if method == "mean":
        return float(hist.mean())
    if method == "last":
        return float(hist[-1])
    if method == "ma10":
        return float(hist[-10:].mean())
    if method == "ewma":
        alpha = 0.2
        w = (1 - alpha) ** np.arange(len(hist))[::-1]
        return float((hist * w).sum() / w.sum())
    if method == "ar1":
        # 最小二乘 AR(1): y_t = c + phi*y_{t-1}
        a, b = hist[:-1], hist[1:]
        va = a.var()
        phi = float(((a - a.mean()) * (b - b.mean())).mean() / va) if va > 0 else 0.0
        c = float(b.mean() - phi * a.mean())
        return c + phi * float(hist[-1])
    if method == "lintrend":
        idx = np.arange(len(hist), dtype=float)
        slope, intercept = np.polyfit(idx, hist, 1)
        return float(slope * len(hist) + intercept)
    if method == "fourier":
        # 去均值后保留最强的 3 个频率, 外推一步
        y = hist - hist.mean()
        spec = np.fft.rfft(y)
        keep = np.zeros_like(spec)
        if spec.size > 1:
            top = np.argsort(-np.abs(spec[1:]))[:3] + 1
            keep[top] = spec[top]
        n = len(y)
        t_next = n
        val = 0.0
        for f_idx in range(1, keep.size):
            if keep[f_idx] == 0:
                continue
            amp = 2 * np.abs(keep[f_idx]) / n
            phase = np.angle(keep[f_idx])
            val += amp * np.cos(2 * np.pi * f_idx * t_next / n + phase)
        return float(hist.mean() + val)
    raise ValueError(method)


POSITION_METHODS = ("mean", "last", "ma10", "ewma", "ar1", "lintrend", "fourier")


def score_position_forecasts(draws: np.ndarray) -> dict:
    """无泄漏一步预测: 每条位置曲线 RMSE, 与"梯子常数"基线比。

    ``mean`` (历史均值) 就是梯子的经验版本 —— 任何方法只有明显优于它才算有信息。
    """
    T = draws.shape[0]
    first = max(MIN_CONTEXT, T - N_TARGETS)
    ladder = order_stat_ladder()
    errs = {m: [] for m in POSITION_METHODS}
    errs["ladder"] = []
    for t in range(first, T):
        hist = draws[:t]
        actual = draws[t]
        errs["ladder"].append(actual - ladder)
        for m in POSITION_METHODS:
            pred = np.array(
                [_forecast_position(hist[:, k], m) for k in range(DRAW_SIZE)]
            )
            errs[m].append(actual - pred)
    out = {}
    for m, e in errs.items():
        arr = np.asarray(e)
        rmse = float(np.sqrt((arr**2).mean()))
        out[m] = {
            "rmse": round(rmse, 4),
            "mae": round(float(np.abs(arr).mean()), 4),
            "rmse_by_pos": [round(float(v), 3) for v in np.sqrt((arr**2).mean(axis=0))],
        }
    base = out["mean"]["rmse"]
    for m in out:
        out[m]["vs_mean_pct"] = round(100 * (out[m]["rmse"] - base) / base, 3)
    return {"n_targets": T - first, "baseline": "mean", "methods": out}


# --------------------------------------------------------------------------- #
# Part C — 两条曲线 → 号池 → 无泄漏命中评分
# --------------------------------------------------------------------------- #
def curve_to_pool(pred_values: np.ndarray, taken: set[int] | None = None) -> set[int]:
    """把 20 个预测出来的曲线值解码成 20 个**不同**的号。

    四舍五入后会撞号 (E109 记过: 梯子取整只剩 16-19 个唯一值), 撞了就向最近的
    空位挤 —— 确定性且保证恰好 20 个号。
    """
    pool: set[int] = set(taken or ())
    for raw in pred_values:
        v = int(np.clip(round(float(raw)), 1, N_UNIVERSE))
        if v not in pool:
            pool.add(v)
            continue
        for step in range(1, N_UNIVERSE):
            for cand in (v - step, v + step):
                if 1 <= cand <= N_UNIVERSE and cand not in pool:
                    pool.add(cand)
                    break
            else:
                continue
            break
    return pool


def score_curve_pools(draws: np.ndarray, n_targets: int | None = None) -> dict:
    """无泄漏: 用 ``draws[:t]`` 拟合曲线 → 预测 20 个值 → 解码成 20 号池 → 命中。

    ``n_targets=None`` 表示用**全部**可评分期 (t ≥ MIN_CONTEXT)。
    只在一个短窗口上评分很容易读出窗口伪影 —— verify.py 已经证明梯子池在
    最近 200 期 z=+2.47 但前 200 期 z=−0.71、前半段 z=+0.09, 所以这里默认全history,
    并额外给出分段稳定性。
    """
    T = draws.shape[0]
    first = MIN_CONTEXT if n_targets is None else max(MIN_CONTEXT, T - n_targets)
    ladder = order_stat_ladder()
    methods = list(POSITION_METHODS) + ["ladder"]
    hits = {m: [] for m in methods}
    for t in range(first, T):
        hist = draws[:t]
        actual = set(int(v) for v in draws[t])
        for m in methods:
            if m == "ladder":
                pred = ladder
            else:
                pred = np.array(
                    [_forecast_position(hist[:, k], m) for k in range(DRAW_SIZE)]
                )
            pool = curve_to_pool(pred)
            hits[m].append(len(pool & actual))
    rows = []
    for m, h in hits.items():
        arr = np.asarray(h, dtype=float)
        rates = arr / DRAW_SIZE
        lo, hi = bootstrap_ci(rates)
        rows.append(
            {
                "method": m,
                "n": int(arr.size),
                "mean_hits": round(float(arr.mean()), 3),
                "mean_rate": round(float(rates.mean()), 4),
                "max_hits": int(arr.max()),
                "ci_lo": round(lo, 4),
                "ci_hi": round(hi, 4),
                "beats_raw": bool(lo > BASELINE),
                "p_one_sided": round(one_sided_p(rates), 4),
            }
        )
    for row, f in zip(rows, bh_fdr([r["p_one_sided"] for r in rows])):
        row["beats_fdr"] = bool(f)
    rows.sort(key=lambda r: -r["mean_rate"])
    return {
        "n_targets": T - first,
        "baseline": BASELINE,
        "any_beats_raw": any(r["beats_raw"] for r in rows),
        "any_beats_fdr": any(r["beats_fdr"] for r in rows),
        "rows": rows,
    }


# --------------------------------------------------------------------------- #
# Part D — 曲线形状的时间结构 (E103 没问过的问题)
# --------------------------------------------------------------------------- #
SHAPE_FEATURES = (
    "spread",
    "mean_gap",
    "max_gap",
    "min_gap",
    "gap_std",
    "centroid",
    "curvature",
    "sum",
)


def shape_features(y: np.ndarray) -> dict:
    """一条期内曲线的形状描述 —— 曲线"长什么样", 与具体号码无关。"""
    gaps = np.diff(y)
    return {
        "spread": float(y[-1] - y[0]),
        "mean_gap": float(gaps.mean()),
        "max_gap": float(gaps.max()),
        "min_gap": float(gaps.min()),
        "gap_std": float(gaps.std()),
        "centroid": float(y.mean()),
        # 二阶差分均绝对值 = 曲线弯曲程度 (梯子的曲率恒为 0)
        "curvature": float(np.abs(np.diff(y, n=2)).mean()),
        "sum": float(y.sum()),
    }


def shape_time_structure(draws: np.ndarray, max_lag: int = 5) -> dict:
    """形状特征本身有没有时间结构? 若 shape_t 能预测 shape_{t+1}, 就是真信号。

    i.i.d. 20-of-80 抽样下这些特征分布固定且无时间结构 —— 但从没人验过。
    """
    T = draws.shape[0]
    feats = {f: np.zeros(T) for f in SHAPE_FEATURES}
    for t in range(T):
        s = shape_features(draws[t])
        for f in SHAPE_FEATURES:
            feats[f][t] = s[f]
    bound = ci95_of_autocorr(T)
    out = {}
    pvals, keys = [], []
    for f in SHAPE_FEATURES:
        acs = [autocorr(feats[f], lag) for lag in range(1, max_lag + 1)]
        out[f] = {
            "mean": round(float(feats[f].mean()), 3),
            "std": round(float(feats[f].std()), 3),
            "ac": [round(a, 4) for a in acs],
            "max_abs_ac": round(float(np.max(np.abs(acs))), 4),
            "n_outside_ci": int(np.sum(np.abs(acs) > bound)),
        }
        # 双边正态近似 p 值 (白噪声下 ac ~ N(0, 1/T))
        z = abs(acs[0]) * np.sqrt(T)
        pvals.append(float(2 * (1 - 0.5 * (1 + erf(z / sqrt(2))))))
        keys.append(f)
    flags = bh_fdr(pvals)
    for k, p, fl in zip(keys, pvals, flags):
        out[k]["lag1_p"] = round(p, 4)
        out[k]["lag1_significant_fdr"] = bool(fl)
    return {
        "n_draws": int(T),
        "white_noise_ci95": round(float(bound), 4),
        "total_tests": len(SHAPE_FEATURES) * max_lag,
        "expected_false_positives": round(len(SHAPE_FEATURES) * max_lag * 0.05, 2),
        "total_outside_ci": int(sum(v["n_outside_ci"] for v in out.values())),
        "any_lag1_significant_fdr": any(
            v["lag1_significant_fdr"] for v in out.values()
        ),
        "features": out,
    }


def theoretical_shape_null(draws: np.ndarray, n_sim: int = 4000) -> dict:
    """把实测形状分布与 i.i.d. 20-of-80 抽样的模拟零分布对比。

    若实测落在零分布内, 说明曲线形状**完全由抽样几何决定**, 没有额外结构。
    """
    rng = np.random.default_rng(BOOT_SEED)
    sim = {f: np.zeros(n_sim) for f in SHAPE_FEATURES}
    for i in range(n_sim):
        y = np.sort(rng.choice(np.arange(1, N_UNIVERSE + 1), DRAW_SIZE, replace=False))
        s = shape_features(y.astype(float))
        for f in SHAPE_FEATURES:
            sim[f][i] = s[f]
    obs = {f: [] for f in SHAPE_FEATURES}
    for t in range(draws.shape[0]):
        s = shape_features(draws[t])
        for f in SHAPE_FEATURES:
            obs[f].append(s[f])
    out = {}
    for f in SHAPE_FEATURES:
        o = np.asarray(obs[f])
        lo, hi = np.percentile(sim[f], [2.5, 97.5])
        out[f] = {
            "observed_mean": round(float(o.mean()), 3),
            "null_mean": round(float(sim[f].mean()), 3),
            "null_ci95": [round(float(lo), 3), round(float(hi), 3)],
            "observed_std": round(float(o.std()), 3),
            "null_std": round(float(sim[f].std()), 3),
            # 实测均值相对零分布均值的标准化偏离 (以单期尺度计)
            "z_of_mean": round(
                float((o.mean() - sim[f].mean()) / (sim[f].std() / np.sqrt(o.size))),
                2,
            ),
        }
    return {"n_sim": n_sim, "features": out}


# --------------------------------------------------------------------------- #
def main() -> int:
    draws = load_draws()
    print(f"loaded {draws.shape[0]} draws x {draws.shape[1]} sorted numbers")

    report = {
        "n_draws": int(draws.shape[0]),
        "baseline": BASELINE,
        "partA_within_draw_curve_fit": fit_within_draw_curves(draws),
        "partB_position_series_diagnostics": diagnose_position_series(draws),
        "partB_position_forecast_rmse": score_position_forecasts(draws),
        "partC_curve_pool_hits": score_curve_pools(draws),
        "partC_curve_pool_hits_last200": score_curve_pools(draws, n_targets=200),
        "partD_shape_time_structure": shape_time_structure(draws),
        "partD_shape_vs_iid_null": theoretical_shape_null(draws),
    }
    (EXP_DIR / "e138_results.json").write_text(json.dumps(report, indent=2))

    a = report["partA_within_draw_curve_fit"]
    print("\n=== Part A — 曲线1 (期内曲线) 拟合优度 R² ===")
    for k, v in sorted(a["r2_mean"].items(), key=lambda kv: -kv[1]):
        print(f"  {k:12s} R²={v:.4f} (sd {a['r2_std'][k]:.4f})")
    print(f"  扣掉梯子后的残差 std = {a['ladder_residual_overall_std']:.3f}")

    b = report["partB_position_series_diagnostics"]
    print("\n=== Part B — 曲线2 (位置时序) 自相关 ===")
    print(f"  白噪声 95% 界 = ±{b['white_noise_ci95']:.4f}")
    print(f"  平均 |lag-1 自相关| = {b['mean_abs_lag1_ac']:.4f}")
    print(
        f"  超界检验数 {b['total_outside_ci']}/{b['total_ac_tests']} "
        f"(白噪声下期望 {b['expected_false_positives']})"
    )

    f = report["partB_position_forecast_rmse"]
    print(f"\n=== Part B — 无泄漏一步预测 RMSE ({f['n_targets']} 期) ===")
    for m, v in sorted(f["methods"].items(), key=lambda kv: kv[1]["rmse"]):
        print(f"  {m:10s} RMSE={v['rmse']:7.4f}  vs mean {v['vs_mean_pct']:+.2f}%")

    c = report["partC_curve_pool_hits"]
    print(f"\n=== Part C — 曲线→号池 命中 ({c['n_targets']} 期, 基线 0.25) ===")
    for r in c["rows"]:
        print(
            f"  {r['method']:10s} rate={r['mean_rate']:.4f} "
            f"CI[{r['ci_lo']:.4f},{r['ci_hi']:.4f}] hits={r['mean_hits']:.2f} "
            f"max={r['max_hits']} fdr={r['beats_fdr']}"
        )
    print(
        f"  any beats raw CI: {c['any_beats_raw']} | any beats FDR: {c['any_beats_fdr']}"
    )

    c2 = report["partC_curve_pool_hits_last200"]
    print("\n=== Part C' — 同样方法只看最近 200 期 (窗口敏感性对照) ===")
    for r in c2["rows"][:3]:
        print(
            f"  {r['method']:10s} rate={r['mean_rate']:.4f} "
            f"CI[{r['ci_lo']:.4f},{r['ci_hi']:.4f}] fdr={r['beats_fdr']}"
        )
    print(
        f"  → 短窗口 any_beats_fdr={c2['any_beats_fdr']} vs "
        f"全history any_beats_fdr={c['any_beats_fdr']}  (差异 = 窗口伪影, 见 verify.py)"
    )

    d = report["partD_shape_time_structure"]
    print("\n=== Part D — 曲线形状的时间结构 ===")
    print(
        f"  超界 {d['total_outside_ci']}/{d['total_tests']} "
        f"(期望 {d['expected_false_positives']}); "
        f"lag-1 有通过 FDR 的特征: {d['any_lag1_significant_fdr']}"
    )
    for name, v in d["features"].items():
        print(
            f"    {name:10s} ac1={v['ac'][0]:+.4f} max|ac|={v['max_abs_ac']:.4f} "
            f"p={v['lag1_p']:.3f} fdr={v['lag1_significant_fdr']}"
        )
    print("\n=== Part D — 形状 vs i.i.d. 零分布 ===")
    for name, v in report["partD_shape_vs_iid_null"]["features"].items():
        print(
            f"    {name:10s} obs={v['observed_mean']:8.3f} null={v['null_mean']:8.3f} "
            f"z={v['z_of_mean']:+7.2f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
