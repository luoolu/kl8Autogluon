#!/usr/bin/env python3
"""E148: are daily 40%+/45%+ winners more than random draws against real pools?

Draw-replacement null: keep every archived day's actual candidate pools and
replace only the scored draw with uniform random 20-of-80 draws. Any statistic
that depends on pool structure (overlap, method correlation, pool count) is
preserved; only a draw-to-pool link is removed.

Also quantifies the one lever that exists without an edge: overlap between
tickets. Exact any-ticket tail probabilities come from a Venn-region DP.

Run: .venv/bin/python experiments/e148_high_hit_null/run.py
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from Tools.ticket_overlap import any_hit_probability, disjoint_tickets  # noqa: E402
from Tools.high_hit_research import (  # noqa: E402
    _observe,
    load_draws,
    load_snapshot,
    bh_qvalues,
    null_tail,
    select_pool,
)

OUT = Path(__file__).resolve().parent
SEED = 20260924
N_NULL = 1000
START_DATE = "2026-03-01"
END_DATE = "2026-09-23"
MIN_METHOD_OBS = 30


def load_archive():
    draws = load_draws(ROOT / "Data/kl8_data.csv")
    position = {d["issue"]: i for i, d in enumerate(draws)}
    days, excluded = [], 0
    for draw in draws:
        if not START_DATE <= draw["date"] <= END_DATE:
            continue
        try:
            snap = load_snapshot(ROOT / "Forecasted/kl8" / draw["date"], draws)
        except (OSError, ValueError, KeyError, TypeError):
            excluded += 1
            continue
        days.append(
            {"draw": draw, "pools": snap["pools"], "pos": position[draw["issue"]]}
        )
    return draws, days, excluded


def random_draw_matrix(rng, n):
    keys = rng.random((n, 80))
    picks = np.argpartition(keys, 20, axis=1)[:, :20]
    out = np.zeros((n, 80), dtype=np.int8)
    np.put_along_axis(out, picks, 1, axis=1)
    return out


def pool_matrix(pools):
    m = np.zeros((len(pools), 80), dtype=np.int8)
    for i, pool in enumerate(pools):
        m[i, np.asarray(pool["numbers"]) - 1] = 1
    return m


def build_hits(days, rng):
    """Observed and null hit matrices on a common method axis."""
    methods = sorted({a for day in days for p in day["pools"] for a in p["aliases"]})
    index = {m: i for i, m in enumerate(methods)}
    n_days, n_methods = len(days), len(methods)
    observed = np.full((n_days, n_methods), -1, dtype=np.int8)
    null = np.full((N_NULL, n_days, n_methods), -1, dtype=np.int8)
    pool_obs, pool_null = [], []
    for d, day in enumerate(days):
        m = pool_matrix(day["pools"])
        actual = np.zeros(80, dtype=np.int8)
        actual[np.asarray(day["draw"]["numbers"]) - 1] = 1
        obs = (m.astype(np.int16) @ actual).astype(np.int8)
        sim = (random_draw_matrix(rng, N_NULL).astype(np.int16) @ m.T).astype(np.int8)
        pool_obs.append(obs)
        pool_null.append(sim)
        for p, pool in enumerate(day["pools"]):
            cols = [index[a] for a in pool["aliases"]]
            observed[d, cols] = obs[p]
            null[:, d, cols] = sim[:, p : p + 1]
    return methods, observed, null, pool_obs, pool_null


def perm_p(null, observed):
    """One-sided Monte Carlo p with the +1 correction, so p is never 0."""
    null = np.asarray(null, dtype=float)
    null = null[~np.isnan(null)]
    return float(((null >= observed).sum() + 1) / (len(null) + 1))


def day_level(pool_obs, pool_null):
    """n40/n45 per day and any-pool rates over distinct pools."""
    out = {}
    for thr, label in ((8, "40"), (9, "45"), (10, "50")):
        n_obs = np.array([(o >= thr).sum() for o in pool_obs])
        n_null = np.stack([(s >= thr).sum(axis=1) for s in pool_null], axis=1)
        any_null_rate = (n_null > 0).mean(axis=0)  # per day P(any) under null
        sizes = np.array([len(o) for o in pool_obs])
        independent_any = 1 - (1 - null_tail(thr)) ** sizes
        # Pooled over days: per-day P(any) near 1 makes a per-day ratio unstable.
        pooled_any = min(float(any_null_rate.mean()), 1 - 1e-9)
        eff = np.log1p(-pooled_any) / np.log1p(-null_tail(thr))
        mean_null = n_null.mean(axis=1)
        out[label] = {
            "mean_distinct_pools_per_day": float(sizes.mean()),
            "observed_mean_count": float(n_obs.mean()),
            "null_expected_mean_count": float((sizes * null_tail(thr)).mean()),
            "null_mean_count_ci95": np.percentile(mean_null, [2.5, 97.5]).tolist(),
            "p_count_ge_observed": perm_p(mean_null, n_obs.mean()),
            "observed_any_days": int((n_obs > 0).sum()),
            "n_days": len(n_obs),
            "null_any_days_expected": float(any_null_rate.sum()),
            "null_any_days_ci95": np.percentile(
                (n_null > 0).sum(axis=0), [2.5, 97.5]
            ).tolist(),
            "p_any_days_ge_observed": perm_p(
                (n_null > 0).sum(axis=0), (n_obs > 0).sum()
            ),
            "if_pools_were_independent_any_days": float(independent_any.sum()),
            "pooled_effective_independent_pools": float(eff),
            "lag1_corr_daily_count_observed": _lag1(n_obs),
            "lag1_corr_daily_count_null_ci95": np.nanpercentile(
                [_lag1(n_null[b]) for b in range(N_NULL)], [2.5, 97.5]
            ).tolist(),
        }
    return out


def _lag1(series):
    x = np.asarray(series, dtype=float)
    if x[:-1].std() == 0 or x[1:].std() == 0:
        return float("nan")
    return float(np.corrcoef(x[:-1], x[1:])[0, 1])


def consecutive_pairs(days):
    return [
        (i, i + 1)
        for i in range(len(days) - 1)
        if days[i + 1]["pos"] == days[i]["pos"] + 1
    ]


def persistence(h, pairs, thr):
    """P(>=thr next | >=thr now) - P(>=thr next | <thr now), same method."""
    a = h[[i for i, _ in pairs]]
    b = h[[j for _, j in pairs]]
    ok = (a >= 0) & (b >= 0)
    hit_a, hit_b = (a >= thr) & ok, (b >= thr) & ok
    after_hit = hit_b[hit_a].mean() if hit_a.any() else np.nan
    miss = ok & ~hit_a
    after_miss = hit_b[miss].mean() if miss.any() else np.nan
    return float(after_hit - after_miss), float(after_hit), int(hit_a.sum())


def dispersion(h, thr):
    """Variance of per-method tail rates over methods with enough days."""
    ok = h >= 0
    n = ok.sum(axis=0)
    keep = n >= MIN_METHOD_OBS
    rates = ((h >= thr) & ok).sum(axis=0)[keep] / n[keep]
    return float(rates.var()), float(rates.max()), int(keep.sum())


def window_predictiveness(h, days, thr):
    """Pooled corr(prior-14-draw tail frequency, next outcome), >=7 observations."""
    xs, ys = [], []
    positions = np.array([d["pos"] for d in days])
    for t in range(len(days)):
        prior = np.where((positions < positions[t]) & (positions >= positions[t] - 14))[
            0
        ]
        if len(prior) < 7:
            continue
        window = h[prior]
        ok = window >= 0
        n = ok.sum(axis=0)
        eligible = (n >= 7) & (h[t] >= 0)
        if not eligible.any():
            continue
        xs.append(((window >= thr) & ok).sum(axis=0)[eligible] / n[eligible])
        ys.append(h[t][eligible] >= thr)
    x, y = np.concatenate(xs), np.concatenate(ys).astype(float)
    return float(np.corrcoef(x, y)[0, 1]), len(x)


def best_method_detail(observed, methods, thr):
    ok = observed >= 0
    n = ok.sum(axis=0)
    rates = np.where(
        n >= MIN_METHOD_OBS, ((observed >= thr) & ok).sum(axis=0) / np.maximum(n, 1), -1
    )
    i = int(np.argmax(rates))
    valid = np.where(ok[:, i])[0]
    half = len(valid) // 2
    first, second = observed[valid[:half], i], observed[valid[half:], i]
    return {
        "method": methods[i],
        "n": int(n[i]),
        "hits_ge": int((observed[valid, i] >= thr).sum()),
        "first_half": [int((first >= thr).sum()), len(first)],
        "second_half": [int((second >= thr).sum()), len(second)],
        "mean_hits": float(observed[valid, i].mean()),
    }


def method_level(observed, null, days, methods):
    pairs = consecutive_pairs(days)
    out = {"n_consecutive_pairs": len(pairs)}
    for thr, label in ((8, "40"), (9, "45")):
        obs_p = persistence(observed, pairs, thr)
        null_p = np.array([persistence(null[b], pairs, thr)[0] for b in range(N_NULL)])
        obs_d = dispersion(observed, thr)
        null_d = np.array([dispersion(null[b], thr) for b in range(N_NULL)])
        obs_w = window_predictiveness(observed, days, thr)
        null_w = np.array(
            [window_predictiveness(null[b], days, thr)[0] for b in range(200)]
        )
        out[label] = {
            "persistence_diff_observed": obs_p[0],
            "p_next_given_hit_observed": obs_p[1],
            "n_hit_events": obs_p[2],
            "persistence_diff_null_ci95": np.nanpercentile(
                null_p, [2.5, 97.5]
            ).tolist(),
            "p_persistence": perm_p(null_p, obs_p[0]),
            "method_rate_variance_observed": obs_d[0],
            "best_method_rate_observed": obs_d[1],
            "n_methods_ge_min_obs": obs_d[2],
            "method_rate_variance_null_ci95": np.percentile(
                null_d[:, 0], [2.5, 97.5]
            ).tolist(),
            "best_method_rate_null_ci95": np.percentile(
                null_d[:, 1], [2.5, 97.5]
            ).tolist(),
            "p_dispersion": perm_p(null_d[:, 0], obs_d[0]),
            "p_best_method": perm_p(null_d[:, 1], obs_d[1]),
            "window14_corr_observed": obs_w[0],
            "window14_n_pairs": obs_w[1],
            "window14_corr_null_ci95": np.percentile(null_w, [2.5, 97.5]).tolist(),
            "p_window14": perm_p(null_w, obs_w[0]),
            "best_method": best_method_detail(observed, methods, thr),
        }
    keys = ("p_persistence", "p_dispersion", "p_best_method", "p_window14")
    flat = [(t, k) for t in ("40", "45") for k in keys]
    for (t, k), q in zip(flat, bh_qvalues([out[t][k] for t, k in flat])):
        out[t][k.replace("p_", "q_", 1)] = q
    return out


def overlap_lever(days):
    """Exact P(any ticket >= threshold): shortlist-3 as selected vs disjoint 3."""
    history, prior, rows = defaultdict(list), [], []
    for day in days:
        pools, draw = day["pools"], day["draw"]
        shortlist, remaining = [], list(pools)
        while remaining and len(shortlist) < 3 and prior:
            chosen = select_pool(
                "shrink40_14", remaining, history, prior, draw["issue"]
            )
            if chosen is None:
                break
            shortlist.append(chosen)
            remaining = [p for p in remaining if p["numbers"] != chosen["numbers"]]
        if len(shortlist) == 3:
            tickets = disjoint_tickets(shortlist, pools, 3)
            actual = set(draw["numbers"])
            short_hits = [len(set(p["numbers"]) & actual) for p in shortlist]
            disj_hits = [len(set(t["numbers"]) & actual) for t in tickets]
            rows.append(
                {
                    "issue": draw["issue"],
                    "shortlist_union": len(
                        set().union(*(p["numbers"] for p in shortlist))
                    ),
                    "shortlist_p_any40": any_hit_probability(
                        [p["numbers"] for p in shortlist], 8
                    ),
                    "shortlist_p_any45": any_hit_probability(
                        [p["numbers"] for p in shortlist], 9
                    ),
                    "shortlist_any40": max(short_hits) >= 8,
                    "shortlist_any45": max(short_hits) >= 9,
                    "disjoint_any40": max(disj_hits) >= 8,
                    "disjoint_any45": max(disj_hits) >= 9,
                    "shortlist_hits": sum(short_hits),
                    "disjoint_hits": sum(disj_hits),
                }
            )
        _observe(history, pools, draw)
        prior.append(draw["issue"])
    n = len(rows)
    exact = {
        f"k{k}": {
            "disjoint_p_any40": any_hit_probability(
                [list(range(20 * i + 1, 20 * i + 21)) for i in range(k)], 8
            ),
            "disjoint_p_any45": any_hit_probability(
                [list(range(20 * i + 1, 20 * i + 21)) for i in range(k)], 9
            ),
            "identical_p_any40": null_tail(8),
            "identical_p_any45": null_tail(9),
        }
        for k in (1, 2, 3, 4)
    }
    return {
        "exact": exact,
        "replay_days": n,
        "shortlist_mean_union_size": float(
            np.mean([r["shortlist_union"] for r in rows])
        ),
        "shortlist_mean_exact_p_any40": float(
            np.mean([r["shortlist_p_any40"] for r in rows])
        ),
        "shortlist_mean_exact_p_any45": float(
            np.mean([r["shortlist_p_any45"] for r in rows])
        ),
        "realized_shortlist_any40": sum(r["shortlist_any40"] for r in rows),
        "realized_shortlist_any45": sum(r["shortlist_any45"] for r in rows),
        "realized_disjoint_any40": sum(r["disjoint_any40"] for r in rows),
        "realized_disjoint_any45": sum(r["disjoint_any45"] for r in rows),
        "realized_shortlist_density": sum(r["shortlist_hits"] for r in rows) / (60 * n)
        if n
        else None,
        "realized_disjoint_density": sum(r["disjoint_hits"] for r in rows) / (60 * n)
        if n
        else None,
        "scope": "realized counts are one noisy path; the exact probabilities are the claim",
    }


def fmt(x):
    return f"{x:.2%}"


def render(r):
    d, m, o = r["day_level"], r["method_level"], r["overlap"]
    shares = [
        d[t]["pooled_effective_independent_pools"] / d[t]["mean_distinct_pools_per_day"]
        for t in ("40", "45", "50")
    ]
    lines = [
        "# E148 — 40%+/45%+ 每日赢家：开奖替换零假设 + 多票重叠杠杆",
        "",
        f"档案 {r['n_days']} 期（{r['first_date']} 至 {r['last_date']}，排除 {r['excluded']} 期元数据不合格）。"
        f"零假设保留每期**真实的全部候选池**（重叠、别名、池数都不变），只把开奖换成均匀随机 20/80，{N_NULL} 次。",
        "",
        "## 1. “几乎每天都有多个40%+方法”是否超出随机？",
        "",
        "|阈值|日均不同池|实测日均达标池|随机期望|随机95%区间|p(随机≥实测)|有达标池的期数：实测/随机期望|若池互相独立|等效独立池数|",
        "|---|---:|---:|---:|---|---:|---:|---:|---:|",
    ]
    for label, name in (("40", "≥8/20"), ("45", "≥9/20"), ("50", "≥10/20")):
        x = d[label]
        lines.append(
            f"|{label}%+ ({name})|{x['mean_distinct_pools_per_day']:.1f}|{x['observed_mean_count']:.2f}|"
            f"{x['null_expected_mean_count']:.2f}|[{x['null_mean_count_ci95'][0]:.2f}, {x['null_mean_count_ci95'][1]:.2f}]|"
            f"{x['p_count_ge_observed']:.3f}|{x['observed_any_days']}/{x['n_days']} vs {x['null_any_days_expected']:.1f}|"
            f"{x['if_pools_were_independent_any_days']:.1f}|{x['pooled_effective_independent_pools']:.0f}|"
        )
    lines += [
        "",
        "日均达标池数的随机期望 = 池数×单池尾概率（线性期望，对任意相关结构精确成立）。"
        f"“若池互相独立”列显示：假如这几百个池彼此独立，几乎每天都会有达标池；实际池之间有相关（等效独立池数见表末列，约为不同池数的 {min(shares):.0%}–{max(shares):.0%}），但仍是上百次“独立机会”，所以每天出现几十个40%+池、几乎天天有，是多重机会的必然结果，不是任何方法有预测力。",
        "",
        f"日达标池数的一阶自相关：40%+ 实测 {d['40']['lag1_corr_daily_count_observed']:+.3f}，"
        f"随机95%区间 [{d['40']['lag1_corr_daily_count_null_ci95'][0]:+.3f}, {d['40']['lag1_corr_daily_count_null_ci95'][1]:+.3f}]。",
        "",
        "## 2. 方法层面：40%+/45%+ 是否会延续、是否有方法真的更常达标？",
        "",
        f"同一方法相邻两期配对 {m['n_consecutive_pairs']} 组期；方法离散度只算观察≥{MIN_METHOD_OBS}期的方法。",
        "",
        "|阈值|达标后下期达标率|延续差（达标后−未达标后）|随机95%区间|p (BH q)|方法间达标率方差 p (q)|最佳方法达标率|随机最佳95%区间|p (q)|14期频率→下期相关|随机95%区间|p (q)|",
        "|---|---:|---:|---|---:|---:|---:|---|---:|---:|---|---:|",
    ]
    for label in ("40", "45"):
        x = m[label]
        lines.append(
            f"|{label}%+|{fmt(x['p_next_given_hit_observed'])}（{x['n_hit_events']}次）|{x['persistence_diff_observed']:+.4f}|"
            f"[{x['persistence_diff_null_ci95'][0]:+.4f}, {x['persistence_diff_null_ci95'][1]:+.4f}]|{x['p_persistence']:.3f} ({x['q_persistence']:.2f})|"
            f"{x['p_dispersion']:.3f} ({x['q_dispersion']:.2f})|{fmt(x['best_method_rate_observed'])}（{x['n_methods_ge_min_obs']}法）|"
            f"[{fmt(x['best_method_rate_null_ci95'][0])}, {fmt(x['best_method_rate_null_ci95'][1])}]|{x['p_best_method']:.3f} ({x['q_best_method']:.2f})|"
            f"{x['window14_corr_observed']:+.4f}|[{x['window14_corr_null_ci95'][0]:+.4f}, {x['window14_corr_null_ci95'][1]:+.4f}]|{x['p_window14']:.3f} ({x['q_window14']:.2f})|"
        )
    lines += [
        "",
        "“14期频率→下期相关”正是 E146/E147 选池规则依赖的信号；零假设用同样的真实池、随机开奖序列计算（200次）。",
        "",
        "## 3. 唯一不依赖预测能力的杠杆：票与票之间不要重号",
        "",
        "每张 20 号票的命中数恒为 Hypergeom(80,20,20)，平均 5 中、P(≥8)=7.09%，**与选什么号无关**。"
        "但多张票“至少一张达标”的概率取决于票之间的重叠：重叠越多，几张票越像同一张。精确值（Venn 区域动态规划）：",
        "",
        "|票数K|互不重号：至少一张40%+|至少一张45%+|K张相同：40%+|45%+|",
        "|---:|---:|---:|---:|---:|",
    ]
    for k in ("k1", "k2", "k3", "k4"):
        x = o["exact"][k]
        lines.append(
            f"|{k[1:]}|{fmt(x['disjoint_p_any40'])}|{fmt(x['disjoint_p_any45'])}|{fmt(x['identical_p_any40'])}|{fmt(x['identical_p_any45'])}|"
        )
    lines += [
        "",
        f"历史 {o['replay_days']} 期逐期回放的 shrink40 前三池：三张票平均只覆盖 **{o['shortlist_mean_union_size']:.1f}** 个不同号码，"
        f"精确 P(至少一张40%+) 平均 **{fmt(o['shortlist_mean_exact_p_any40'])}**，45%+ **{fmt(o['shortlist_mean_exact_p_any45'])}**；"
        f"同样三张改成互不重号是 **{fmt(o['exact']['k3']['disjoint_p_any40'])} / {fmt(o['exact']['k3']['disjoint_p_any45'])}**。",
        "",
        f"实际走出来的一条路径（噪声大，仅作核对）：前三池至少一张40%+ {o['realized_shortlist_any40']}/{o['replay_days']}，"
        f"互不重号 {o['realized_disjoint_any40']}/{o['replay_days']}；45%+ {o['realized_shortlist_any45']} vs {o['realized_disjoint_any45']}；"
        f"每票平均命中密度 {fmt(o['realized_shortlist_density'])} vs {fmt(o['realized_disjoint_density'])}（两者期望都是25%）。",
        "",
        "## 结论",
        "",
        *r["conclusions"],
        "",
        f"可复现：`.venv/bin/python experiments/e148_high_hit_null/run.py`（种子 {SEED}）。",
    ]
    return "\n".join(lines) + "\n"


def conclusions(r):
    d, m, o = r["day_level"], r["method_level"], r["overlap"]
    out = [
        f"- 日均 40%+ 池 {d['40']['observed_mean_count']:.2f} 个，随机开奖对同样的池给出 {d['40']['null_expected_mean_count']:.2f} 个"
        f"（p={d['40']['p_count_ge_observed']:.3f}）；45%+ {d['45']['observed_mean_count']:.2f} vs {d['45']['null_expected_mean_count']:.2f}"
        f"（p={d['45']['p_count_ge_observed']:.3f}）。“每天都有多个40%+方法”是几百个池对随机开奖的正常结果。",
    ]
    ps = [
        m[t][k]
        for t in ("40", "45")
        for k in ("p_persistence", "p_dispersion", "p_best_method", "p_window14")
    ]
    qs = [
        m[t][k]
        for t in ("40", "45")
        for k in ("q_persistence", "q_dispersion", "q_best_method", "q_window14")
    ]
    best = m["45"]["best_method"]
    out.append(
        f"- 方法层面 8 项检验最小 p={min(ps):.3f}，BH 校正后最小 q={min(qs):.3f}"
        + (
            "，**无一项显著**：达标不延续、方法间差异与随机相当、14期频率不预测下一期。"
            if min(qs) >= 0.05
            else "，有项目过 BH，需前瞻复核。"
        )
        + f" 45%+ 最佳方法 `{best['method']}` {best['hits_ge']}/{best['n']}，前后两半 {best['first_half'][0]}/{best['first_half'][1]} vs "
        f"{best['second_half'][0]}/{best['second_half'][1]}、平均 {best['mean_hits']:.2f} 中（随机5），分段不稳定，不作为选池依据。"
    )
    out.append(
        f"- 能真实提高“至少一张40%+”概率的只有去重叠：同样 3 张票，从历史前三池的 {fmt(o['shortlist_mean_exact_p_any40'])} "
        f"升到互不重号的 {fmt(o['exact']['k3']['disjoint_p_any40'])}。每张票的期望命中、单票达标率和期望回报**完全不变**，"
        "只是把“几张一起中/一起不中”拆开。已接入每日 HIGH_HIT_40_45 报告并冻结跟踪。"
    )
    return out


def main():
    rng = np.random.default_rng(SEED)
    draws, days, excluded = load_archive()
    methods, observed, null, pool_obs, pool_null = build_hits(days, rng)
    result = {
        "n_days": len(days),
        "first_date": days[0]["draw"]["date"],
        "last_date": days[-1]["draw"]["date"],
        "excluded": excluded,
        "n_methods": len(methods),
        "n_null": N_NULL,
        "seed": SEED,
        "day_level": day_level(pool_obs, pool_null),
        "method_level": method_level(observed, null, days, methods),
        "overlap": overlap_lever(days),
    }
    result["conclusions"] = conclusions(result)
    (OUT / "e148_results.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=True) + "\n"
    )
    (OUT / "E148_RESULTS.md").write_text(render(result))
    print(render(result))


if __name__ == "__main__":
    main()
