"""E101 — RE-TEST E100 'LSTM/density family edge' + de-correlated multi-ticket.

Job 1: Load every available historical LSTM config prediction (top-20) from
        Forecasted/kl8/<date>/lstm_predictions.csv, score each config vs that
        day's ACTUAL draw, report mean/CI. Is ~6.4 hits robust or driven by
        1-2 lucky days? bootstrap + jackknife (drop each day).
Job 2: Multi-ticket. From available family predictions (LSTM/xLSTM/density/AG
        via ALL_METHODS_PREDICTIONS.json), build de-correlated max-of-3 (3
        configs, pairwise Jaccard < 0.9, drawn across categories). Measure
        max-of-3 mean hits + union-pool coverage; does max-of-3 reliably beat
        best-single?

Everything below is computed from REAL loaded files. No fabricated numbers.
"""

from __future__ import annotations

import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from harness import load_draws  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
FC = ROOT / "Forecasted" / "kl8"
ART = Path(__file__).resolve().parent / "m_lstm_edge_retest.json"
RANDOM_HITS = 5.0  # size-20 random baseline


def jaccard(a: set[int], b: set[int]) -> float:
    return len(a & b) / len(a | b) if (a or b) else 0.0


def main() -> None:
    rng = np.random.default_rng(2026)
    draws = load_draws()
    dser = pd.to_datetime(draws.dates)
    date_to_idx = {
        pd.Timestamp(dt).strftime("%Y-%m-%d"): i
        for i, dt in enumerate(dser)
        if not pd.isna(dt)
    }

    # discover dates that have lstm_predictions.csv AND an actual draw.
    # The contiguous E100 window is 2026-05-20..2026-05-29 (48-config grid).
    # An older 2026-04-12 snapshot uses a DIFFERENT 25-config grid; we keep it
    # only as a pooled day-level point, not in the per-config series.
    all_dates = []
    for p in sorted(FC.glob("20*-*-*")):
        dt = p.name
        if (p / "lstm_predictions.csv").exists() and dt in date_to_idx:
            all_dates.append(dt)
    dates = [d for d in all_dates if d >= "2026-05-20"]  # E100 contiguous window
    print(f"[load] all usable={all_dates}; E100 window dates={dates}")

    # ── JOB 1: LSTM config edge re-test ──────────────────────────────────
    # per-config-per-day hits; also per-day mean across configs
    config_day_hits: dict[str, dict[str, int]] = {}
    day_actual: dict[str, np.ndarray] = {}
    day_mean_across_configs: dict[str, float] = {}
    day_best_config_hits: dict[str, int] = {}

    for dt in dates:
        t = date_to_idx[dt]
        actual = set(int(x) for x in draws.numbers_at(t))
        day_actual[dt] = np.array(sorted(actual))
        df = pd.read_csv(FC / dt / "lstm_predictions.csv")
        numcols = [c for c in df.columns if c.startswith("num_")]
        day_hits = []
        for _, row in df.iterrows():
            cfg = str(row["window"])
            pool = set(int(row[c]) for c in numcols)
            h = len(pool & actual)
            config_day_hits.setdefault(cfg, {})[dt] = h
            day_hits.append(h)
        day_mean_across_configs[dt] = float(np.mean(day_hits))
        day_best_config_hits[dt] = int(np.max(day_hits))

    # flatten ALL config-day hits -> the pooled "LSTM family" hit distribution
    all_hits = np.array(
        [h for cfg in config_day_hits for h in config_day_hits[cfg].values()],
        dtype=float,
    )
    n_obs = all_hits.size

    # configs present on EVERY date (for a clean per-config series)
    common_cfgs = [c for c in config_day_hits if len(config_day_hits[c]) == len(dates)]

    def boot_mean(vals: np.ndarray, nb: int = 5000) -> tuple[float, float, float]:
        v = np.asarray(vals, float)
        b = rng.choice(v, size=(nb, v.size), replace=True).mean(axis=1)
        return (
            float(v.mean()),
            float(np.quantile(b, 0.025)),
            float(np.quantile(b, 0.975)),
        )

    fam_mean, fam_lo, fam_hi = boot_mean(all_hits)

    # per-config mean over the days, ranked (common configs only)
    cfg_means = {
        c: float(np.mean(list(config_day_hits[c].values()))) for c in common_cfgs
    }
    ranked = sorted(cfg_means.items(), key=lambda kv: -kv[1])
    best_cfg, best_cfg_mean = ranked[0]
    best_cfg_series = np.array([config_day_hits[best_cfg][dt] for dt in dates], float)
    bc_mean, bc_lo, bc_hi = boot_mean(best_cfg_series)

    # day-level mean (mean across configs per day) — this is the family signal
    day_means = np.array([day_mean_across_configs[dt] for dt in dates], float)
    dm_mean, dm_lo, dm_hi = boot_mean(day_means)

    # t-stat of day-level family mean vs random 5.0 (paired, n=days)
    se = day_means.std(ddof=1) / np.sqrt(len(day_means))
    t_stat = (day_means.mean() - RANDOM_HITS) / se if se > 0 else float("nan")

    # JACKKNIFE: drop each day, recompute family day-level mean
    jk = []
    for i in range(len(dates)):
        keep = np.delete(day_means, i)
        jk.append(float(keep.mean()))
    jk = np.array(jk)
    jk_min_dropday = dates[int(np.argmin([day_means.mean()] * 0))] if False else None
    # which day's removal drops the mean the most / raises it the most
    drop_effects = {
        dates[i]: float(day_means.mean() - jk[i]) for i in range(len(dates))
    }
    # positive effect => that day was inflating the mean
    most_inflating = max(drop_effects, key=drop_effects.get)

    # ── JOB 2: de-correlated multi-ticket from family predictions ────────
    # gather candidate pools per day from ALL_METHODS (size-20 only) tagged by category
    cat_pools_by_day: dict[str, list[tuple[str, str, frozenset]]] = {}
    for dt in dates:
        amp = FC / dt / "ALL_METHODS_PREDICTIONS.json"
        pools = []
        if amp.exists():
            data = json.load(open(amp))
            for rec in data["predictions"]:
                if rec.get("size") == 20 and len(rec.get("numbers", [])) == 20:
                    pools.append(
                        (
                            rec["category"],
                            rec["method"],
                            frozenset(int(x) for x in rec["numbers"]),
                        )
                    )
        cat_pools_by_day[dt] = pools

    # Build a FIXED de-correlated triple by category using a held-out-free rule:
    # pick representatives so the triple generalizes (not per-day cherry-pick).
    # Strategy: choose 3 categories that are mutually most de-correlated on
    # average across days, then for each day pick that category's first method.
    # Categories present:
    cats_present = sorted({c for dt in dates for (c, _, _) in cat_pools_by_day[dt]})

    # representative pool per (day, category) = first method in that category
    def rep_pool(dt: str, cat: str) -> frozenset | None:
        for c, _m, pool in cat_pools_by_day[dt]:
            if c == cat:
                return pool
        return None

    # mean pairwise Jaccard between two categories across days
    def cat_pair_jac(c1: str, c2: str) -> float:
        js = []
        for dt in dates:
            p1, p2 = rep_pool(dt, c1), rep_pool(dt, c2)
            if p1 and p2:
                js.append(jaccard(set(p1), set(p2)))
        return float(np.mean(js)) if js else 1.0

    # choose triple of categories minimizing max pairwise Jaccard (all < 0.9)
    best_triple = None
    best_maxjac = 1.1
    for tri in combinations(cats_present, 3):
        mj = max(cat_pair_jac(a, b) for a, b in combinations(tri, 2))
        if mj < best_maxjac:
            best_maxjac = mj
            best_triple = tri

    # evaluate max-of-3 and union coverage for the chosen category triple
    maxof3, union_cov, single_best_each_day, per_cat_hits = (
        [],
        [],
        [],
        {c: [] for c in best_triple},
    )
    triple_jac_per_day = []
    for dt in dates:
        actual = set(int(x) for x in day_actual[dt])
        pools = []
        for c in best_triple:
            p = rep_pool(dt, c)
            pools.append(set(p) if p else set())
            per_cat_hits[c].append(len(set(p) & actual) if p else 0)
        hits = [len(p & actual) for p in pools]
        maxof3.append(max(hits))
        union = set().union(*pools)
        union_cov.append(len(union & actual))
        single_best_each_day.append(max(hits))
        # record realized pairwise jaccard
        js = [jaccard(pools[i], pools[j]) for i, j in combinations(range(3), 2)]
        triple_jac_per_day.append(float(np.mean(js)))

    maxof3 = np.array(maxof3, float)
    union_cov = np.array(union_cov, float)
    # best single category across days (fixed choice, fair comparison)
    cat_day_means = {c: float(np.mean(per_cat_hits[c])) for c in best_triple}
    best_single_cat = max(cat_day_means, key=cat_day_means.get)
    best_single_series = np.array(per_cat_hits[best_single_cat], float)

    m3_mean, m3_lo, m3_hi = boot_mean(maxof3)
    bs_mean, bs_lo, bs_hi = boot_mean(best_single_series)
    uc_mean, uc_lo, uc_hi = boot_mean(union_cov)
    # paired uplift max-of-3 - best-single, per day
    uplift = maxof3 - best_single_series
    up_se = (
        uplift.std(ddof=1) / np.sqrt(len(uplift)) if len(uplift) > 1 else float("nan")
    )
    up_t = uplift.mean() / up_se if up_se and up_se > 0 else float("nan")

    out = {
        "n_dates": len(dates),
        "dates": dates,
        "job1_lstm_edge": {
            "n_config_day_obs": int(n_obs),
            "n_configs": len(config_day_hits),
            "family_pooled_mean_hits": round(fam_mean, 3),
            "family_pooled_ci": [round(fam_lo, 3), round(fam_hi, 3)],
            "day_level_mean_hits": round(dm_mean, 3),
            "day_level_ci": [round(dm_lo, 3), round(dm_hi, 3)],
            "day_level_t_vs_random5.0": round(float(t_stat), 3),
            "best_config": best_cfg,
            "best_config_mean_hits": round(bc_mean, 3),
            "best_config_ci": [round(bc_lo, 3), round(bc_hi, 3)],
            "per_day_mean_across_configs": {
                dt: round(day_mean_across_configs[dt], 2) for dt in dates
            },
            "per_day_best_config_hits": day_best_config_hits,
            "jackknife_day_level_means": {
                dates[i]: round(jk[i], 3) for i in range(len(dates))
            },
            "jackknife_drop_effect_on_mean": {
                k: round(v, 3) for k, v in drop_effects.items()
            },
            "most_inflating_day": most_inflating,
            "top10_configs_by_mean": [(c, round(m, 3)) for c, m in ranked[:10]],
        },
        "job2_multiticket": {
            "categories_present": cats_present,
            "chosen_category_triple": list(best_triple),
            "triple_max_pairwise_jaccard_mean_over_days": round(best_maxjac, 4),
            "realized_pairwise_jaccard_per_day_mean": round(
                float(np.mean(triple_jac_per_day)), 4
            ),
            "max_of_3_mean_hits": round(m3_mean, 3),
            "max_of_3_ci": [round(m3_lo, 3), round(m3_hi, 3)],
            "best_single_category": best_single_cat,
            "best_single_mean_hits": round(bs_mean, 3),
            "best_single_ci": [round(bs_lo, 3), round(bs_hi, 3)],
            "union_pool_coverage_mean": round(uc_mean, 3),
            "union_pool_coverage_ci": [round(uc_lo, 3), round(uc_hi, 3)],
            "uplift_max3_minus_bestsingle_mean": round(float(uplift.mean()), 3),
            "uplift_t_stat": round(float(up_t), 3) if up_t == up_t else None,
            "max_of_3_per_day": {dates[i]: int(maxof3[i]) for i in range(len(dates))},
            "best_single_per_day": {
                dates[i]: int(best_single_series[i]) for i in range(len(dates))
            },
            "per_category_day_means": {
                c: round(v, 3) for c, v in cat_day_means.items()
            },
        },
    }
    ART.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    print(f"\n[artifact] {ART}")


if __name__ == "__main__":
    main()
