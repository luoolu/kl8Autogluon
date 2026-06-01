"""E101 — adaptive exploiter sweep (broad cheap OOS edge search).

Sweep many causal score_fns via walk_forward_topk(n_test=60), build a sorted
table of hit_rate + bootstrap CI for ALL configs. Report BEST and whether
CI_lo > 0.25. Apply a look-elsewhere (Bonferroni-ish) correction: best-of-K
configs looks good by chance, so test whether the best survives a stricter bar.

Default prior: numbers are ~i.i.d. Bernoulli(0.25). Default verdict: noise.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from harness import (  # noqa: E402
    RANDOM_HIT_RATE,
    bootstrap_ci,
    load_draws,
    topk_from_scores,
    walk_forward_topk,
)

K = 20
N_TEST = 60


# ── score_fn factories (all CAUSAL: only see history occ[:t]) ────────────────


def make_recency(window):
    def fn(hist, t):
        h = hist if window == "all" else hist[-window:]
        return h.sum(axis=0).astype(float)

    return fn


def make_ewma(decay):
    def fn(hist, t):
        n = hist.shape[0]
        if n == 0:
            return np.zeros(80)
        ages = np.arange(n - 1, -1, -1)  # most recent = 0
        w = np.exp(-decay * ages)
        return (hist * w[:, None]).sum(axis=0)

    return fn


def make_overdue(window, sign):
    """Gap-rank tilt: score number by draws-since-last-seen. sign=+1 favors
    overdue (long gap = high score), sign=-1 favors recently-seen."""

    def fn(hist, t):
        n = hist.shape[0]
        if n == 0:
            return np.zeros(80)
        h = hist if window == "all" else hist[-window:]
        m = h.shape[0]
        # gap = m - 1 - last_index_seen; if never seen, gap = m
        gap = np.full(80, m, dtype=float)
        for col in range(80):
            seen = np.where(h[:, col])[0]
            if seen.size:
                gap[col] = m - 1 - seen[-1]
        return sign * gap

    return fn


def make_antipersist(window, sign):
    """Avoid-last-draw tilt: base recency-freq, then add sign*indicator(in last draw).
    sign=-1 avoids numbers drawn last time, sign=+1 chases them (echo)."""

    def fn(hist, t):
        n = hist.shape[0]
        if n == 0:
            return np.zeros(80)
        base = (hist[-window:] if window != "all" else hist).sum(axis=0).astype(float)
        last = hist[-1].astype(float)
        # scale tilt to be decisive vs base spread
        return base + sign * 1000.0 * last

    return fn


def make_cond_yesterday_sum(window, hi_sign):
    """Conditional on yesterday's draw-sum (high vs low). When yesterday sum is
    high, tilt toward numbers that historically followed high-sum days.
    Simplified causal version: split history by whether the *previous* draw's
    sum was above the running median, accumulate freq of the matching regime."""

    def fn(hist, t):
        n = hist.shape[0]
        if n < 2:
            return hist.sum(axis=0).astype(float) if n else np.zeros(80)
        sums = hist.sum(axis=1) * 0  # placeholder
        # draw sums = sum of drawn numbers (1..80) per row
        # reconstruct: numbers present weighted by their value
        vals = np.arange(1, 81)
        row_sums = hist @ vals  # (n,) sum of drawn number values
        med = np.median(row_sums[:-1]) if n > 1 else row_sums[-1]
        yest_high = row_sums[-1] > med
        # for each past row r (r>=1), regime = row_sums[r-1] > med_at... use global med (approx)
        prev_high = row_sums[:-1] > med  # (n-1,) regime of day before each day 1..n-1
        target_rows = hist[1:]  # day r drawn given prev regime
        mask = (
            prev_high if (yest_high if hi_sign > 0 else not yest_high) else ~prev_high
        )
        if mask.sum() == 0:
            return hist.sum(axis=0).astype(float)
        return target_rows[mask].sum(axis=0).astype(float)

    return fn


def make_hotstreak(window):
    """Hot-streak tilt: favor numbers on a current run (appeared in many of the
    last `window` draws AND in the most recent draw)."""

    def fn(hist, t):
        if hist.shape[0] == 0:
            return np.zeros(80)
        h = hist[-window:]
        freq = h.sum(axis=0).astype(float)
        recent = hist[-1].astype(float)
        return freq + 2.0 * recent * freq  # boost recently-hot

    return fn


def build_configs():
    cfgs = {}
    for w in [5, 10, 15, 20, 40, 80, 150, 300, "all"]:
        cfgs[f"recency_{w}"] = make_recency(w)
    for dec in [0.01, 0.03, 0.05, 0.1, 0.2]:
        cfgs[f"ewma_{dec}"] = make_ewma(dec)
    for w in [30, 80, "all"]:
        cfgs[f"overdue_pos_w{w}"] = make_overdue(w, +1)
        cfgs[f"overdue_neg_w{w}"] = make_overdue(w, -1)
    for w in [30, 80]:
        cfgs[f"antipersist_avoid_w{w}"] = make_antipersist(w, -1)
        cfgs[f"antipersist_echo_w{w}"] = make_antipersist(w, +1)
    cfgs["cond_yest_sum_match"] = make_cond_yesterday_sum(None, +1)
    cfgs["cond_yest_sum_anti"] = make_cond_yesterday_sum(None, -1)
    for w in [10, 20, 40]:
        cfgs[f"hotstreak_w{w}"] = make_hotstreak(w)
    return cfgs


def main():
    d = load_draws()
    cfgs = build_configs()
    K_configs = len(cfgs)

    rows = []
    best_pick_by_name = {}
    for name, fn in cfgs.items():
        res = walk_forward_topk(d, fn, k=K, n_test=N_TEST)
        s = res.summary()
        s["name"] = name
        rows.append(s)
        # today pick: score on full history, target = next draw after last
        scores = np.asarray(fn(d.occ[: d.T], d.T), dtype=float)
        pick = topk_from_scores(scores, k=K, seed=d.T)
        best_pick_by_name[name] = sorted((pick + 1).tolist())

    rows.sort(key=lambda r: r["hit_rate"], reverse=True)
    best = rows[0]

    # Look-elsewhere: Bonferroni-ish. We ran K_configs. A per-config 95% CI has
    # alpha=0.05; family-wise alpha_fw = 0.05/K_configs. Recompute the BEST
    # config's CI at the corrected alpha and check if corrected-CI_lo > 0.25.
    best_fn = cfgs[best["name"]]
    best_res = walk_forward_topk(d, best_fn, k=K, n_test=N_TEST)
    alpha_fw = 0.05 / K_configs
    lo_corr, hi_corr = bootstrap_ci(best_res.hits / K, n_boot=4000, alpha=alpha_fw)
    best_survives_bonferroni = lo_corr > RANDOM_HIT_RATE

    # also: how many configs even have raw CI_lo > 0.25?
    n_raw_beat = sum(1 for r in rows if r["ci_lo"] > RANDOM_HIT_RATE)

    today_pool = best_pick_by_name[best["name"]]

    artifact = {
        "experiment": "e101_m_adaptive_sweep",
        "approach": "adaptive exploiter sweep",
        "n_test": N_TEST,
        "k": K,
        "K_configs": K_configs,
        "random_hit_rate": RANDOM_HIT_RATE,
        "best": best,
        "best_pick_today": today_pool,
        "look_elsewhere": {
            "K": K_configs,
            "n_configs_raw_ci_lo_gt_0.25": n_raw_beat,
            "best_raw_ci_lo": best["ci_lo"],
            "bonferroni_alpha_fw": alpha_fw,
            "best_corrected_ci_lo": round(lo_corr, 4),
            "best_corrected_ci_hi": round(hi_corr, 4),
            "best_survives_bonferroni": bool(best_survives_bonferroni),
        },
        "table": rows,
        "today_picks_all": best_pick_by_name,
    }

    out = Path(__file__).resolve().parent / "m_adaptive_sweep.json"
    out.write_text(json.dumps(artifact, indent=2))

    print(f"K_configs={K_configs}  n_test={N_TEST}")
    print(
        f"{'config':28s} {'hit_rate':>9s} {'mean':>6s} {'ci_lo':>7s} {'ci_hi':>7s} {'p>=8':>6s} {'p>=10':>6s} {'max':>4s}"
    )
    for r in rows:
        flag = " *RAND" if r["ci_lo"] > RANDOM_HIT_RATE else ""
        print(
            f"{r['name']:28s} {r['hit_rate']:9.4f} {r['mean_hits']:6.2f} "
            f"{r['ci_lo']:7.4f} {r['ci_hi']:7.4f} {r['p_ge8']:6.2f} {r['p_ge10']:6.2f} {r['max_hits']:4d}{flag}"
        )
    print()
    print(
        f"BEST = {best['name']}  hit_rate={best['hit_rate']:.4f} "
        f"CI=[{best['ci_lo']:.4f},{best['ci_hi']:.4f}]  beats_random(raw)={best['ci_lo'] > RANDOM_HIT_RATE}"
    )
    print(f"n configs with raw CI_lo>0.25: {n_raw_beat}/{K_configs}")
    print(
        f"Bonferroni alpha_fw={alpha_fw:.5f}  corrected CI_lo={lo_corr:.4f} "
        f"survives={best_survives_bonferroni}"
    )
    print(f"today_pool (best={best['name']}) = {today_pool}")
    print(f"artifact: {out}")


if __name__ == "__main__":
    main()
