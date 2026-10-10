"""E151 parts A/B: yesterday's table and the 45%+ method research.

B1 draw-replacement null (E148): every archived pool is kept, only the draw is
replaced, so pool overlap and method correlation survive in the null.
B2 causal selection grid: at each archive day a rule sees only earlier days
within a trailing window of draw ordinals; its K distinct pools are scored on
that day against (a) the same pools under random draws and (b) the exact
expectation of K random distinct pools from the same day.
B3 hindsight reference: knowing the day's best pool in advance and drawing a
pick-10 uniformly inside it hits 10/10 with probability C(h,10)/C(20,10).
B4 45+ consensus pick-k: vote the pools of the methods with the most 45%+ days
in the trailing 30 draws; count full hits of the top-k against the exact rate.

Windows use draw ordinals (position in the full draw list), never raw issue
numbers, so year boundaries cannot stretch a window.
"""

from __future__ import annotations

import sys
from math import comb
from pathlib import Path

import numpy as np
from scipy.stats import hypergeom

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.e151_jackpot_45plus.common import (  # noqa: E402
    BASE_RATE,
    conditional_pick10_jackpot,
    mean_hits_pvalue,
    p_full_hit,
)

GE40, GE45, GE50 = 8, 9, 10
TAIL = {thr: float(hypergeom.sf(thr - 1, 80, 20, 20)) for thr in (GE40, GE45, GE50)}
WINDOWS = (14, 30, 60)
KS = (1, 3, 10)
SCORINGS = ("count45", "count40", "shrink_mean")
PRIMARY = {"scoring": "count45", "window": 30, "k": 3, "metric": "mean_hits"}
PRIOR_STRENGTH = 14  # Beta-prior strength of the shrunk mean (E146's shrink40 used 14)
CONSENSUS_WINDOW = 30
CONSENSUS_TOP = 10
FOLLOW_UP_DRAWS = 7


def perm_p(null_values, observed: float, upper: bool = True) -> float:
    """Monte Carlo p with the +1 correction so it is never 0."""
    null_values = np.asarray(null_values, dtype=float)
    null_values = null_values[~np.isnan(null_values)]
    if upper:
        return float(((null_values >= observed).sum() + 1) / (len(null_values) + 1))
    return float(((null_values <= observed).sum() + 1) / (len(null_values) + 1))


def _stat(observed, null_values, n_events=None, n_label="n_events") -> dict:
    null_values = np.asarray(null_values, dtype=float)
    missing = observed is None or np.isnan(observed)
    out = {
        "observed": None if missing else float(observed),
        "null_mean": float(np.nanmean(null_values)) if null_values.size else None,
        "null_sd": float(np.nanstd(null_values)) if null_values.size else None,
        "p_upper": None if missing else perm_p(null_values, observed, True),
        "p_lower": None if missing else perm_p(null_values, observed, False),
    }
    if n_events is not None:
        out[n_label] = int(n_events)
    return out


# --------------------------------------------------------------------------
# A. yesterday's whole-table summary with its null percentile
# --------------------------------------------------------------------------
def day_summary(day: dict, obs: np.ndarray, sim: np.ndarray) -> dict:
    n_pools = len(day["pools"])
    out = {
        "date": day["date"],
        "issue": int(day["issue"]),
        "n_distinct_pools": n_pools,
        "thresholds": {},
        "pools_ge45": [],
    }
    for thr in (GE40, GE45, GE50):
        count = int((obs >= thr).sum())
        null_counts = (sim >= thr).sum(axis=1)
        out["thresholds"][str(thr)] = {
            "observed_pools": count,
            "linear_expectation": n_pools * TAIL[thr],
            "null_mean": float(null_counts.mean()),
            "null_percentile": float((null_counts <= count).mean()),
            "p_upper": perm_p(null_counts, count, True),
        }
    drawn = set(day["numbers"])
    for p_idx in np.flatnonzero(obs >= GE45):
        pool = day["pools"][p_idx]
        out["pools_ge45"].append(
            {
                "method": pool["method"],
                "aliases": pool["aliases"],
                "category": pool.get("category"),
                "hits": int(obs[p_idx]),
                "hit_numbers": sorted(set(pool["numbers"]) & drawn),
            }
        )
    return out


# --------------------------------------------------------------------------
# B1. method-level statistics under the draw-replacement null
# --------------------------------------------------------------------------
def _consecutive_pairs(ordinals):
    return [
        (i, i + 1)
        for i in range(len(ordinals) - 1)
        if ordinals[i + 1] == ordinals[i] + 1
    ]


def _follow_up_rows(ordinals, i, span):
    return [j for j in range(i + 1, len(ordinals)) if ordinals[j] <= ordinals[i] + span]


def method_statistics(sim, ordinals, min_obs: int = 30) -> dict:
    observed, null = sim.observed, sim.null
    mask = observed >= 0
    n_null = null.shape[0]
    daily45_obs = np.array([(o >= GE45).sum() for o in sim.pool_obs], dtype=float)
    daily45_null = np.stack([(s >= GE45).sum(axis=1) for s in sim.pool_null], axis=1)
    out = {
        "n_days": int(len(ordinals)),
        "n_methods": int(observed.shape[1]),
        "n_null": int(n_null),
        "daily_pools_ge45": _stat(daily45_obs.mean(), daily45_null.mean(axis=1)),
    }
    count_obs = ((observed >= GE45) & mask).sum(axis=0)
    count_null = ((null >= GE45) & mask[None]).sum(axis=1)  # (n_null, methods)
    out["max_method_45_count"] = _stat(count_obs.max(), count_null.max(axis=1))
    enough = mask.sum(axis=0) >= min_obs
    if enough.any():
        disp_obs = count_obs[enough].var() / max(count_obs[enough].mean(), 1e-9)
        disp_null = count_null[:, enough].var(axis=1) / np.maximum(
            count_null[:, enough].mean(axis=1), 1e-9
        )
        out["dispersion_45_counts"] = _stat(
            disp_obs, disp_null, int(enough.sum()), n_label="n_methods"
        )
        out["dispersion_45_counts"]["min_obs"] = int(min_obs)
    pairs = _consecutive_pairs(ordinals)
    next_obs, next_null_sum, next_null_cnt = [], np.zeros(n_null), np.zeros(n_null)
    for i, j in pairs:
        event = (observed[i] >= GE45) & mask[j]
        next_obs.extend(observed[j, event].astype(float).tolist())
        ev_null = (null[:, i, :] >= GE45) & mask[j][None]
        next_null_sum += np.where(ev_null, null[:, j, :], 0).sum(axis=1)
        next_null_cnt += ev_null.sum(axis=1)
    next_null = np.where(
        next_null_cnt > 0, next_null_sum / np.maximum(next_null_cnt, 1), np.nan
    )
    out["next_draw_after_45"] = _stat(
        float(np.mean(next_obs)) if next_obs else np.nan, next_null, len(next_obs)
    )
    out["next_draw_after_45"]["expected"] = 5.0
    out["next_draw_after_45"]["n_consecutive_day_pairs"] = len(pairs)
    rep_obs_num = rep_obs_den = 0
    rep_null_num, rep_null_den = np.zeros(n_null), np.zeros(n_null)
    for i in range(len(ordinals)):
        rows = _follow_up_rows(ordinals, i, FOLLOW_UP_DRAWS)
        if not rows:
            continue
        event = observed[i] >= GE45
        later = observed[rows] >= GE45
        rep_obs_num += int((event & later.any(axis=0)).sum())
        rep_obs_den += int(event.sum())
        ev_null = null[:, i, :] >= GE45
        later_null = (null[:, rows, :] >= GE45).any(axis=1)
        rep_null_num += (ev_null & later_null).sum(axis=1)
        rep_null_den += ev_null.sum(axis=1)
    rep_null = np.where(
        rep_null_den > 0, rep_null_num / np.maximum(rep_null_den, 1), np.nan
    )
    out["repeat_45_within_7_draws"] = _stat(
        rep_obs_num / rep_obs_den if rep_obs_den else np.nan, rep_null, rep_obs_den
    )
    return out


# --------------------------------------------------------------------------
# B2. causal selection
# --------------------------------------------------------------------------
def rank_methods(day_index, ordinals, observed, methods, window, scoring):
    """All eligible methods ranked using only earlier days within `window` draws."""
    target = ordinals[day_index]
    rows = [i for i in range(day_index) if target - window <= ordinals[i] < target]
    if not rows:
        return []
    hist = np.asarray(observed)[rows]
    mask = hist >= 0
    n_obs = mask.sum(axis=0)
    min_obs = max(1, len(rows) // 2)  # at least half of the window's archive days
    if scoring == "count45":
        score = ((hist >= GE45) & mask).sum(axis=0).astype(float)
    elif scoring == "count40":
        score = ((hist >= GE40) & mask).sum(axis=0).astype(float)
    elif scoring == "shrink_mean":
        total = np.where(mask, hist, 0).sum(axis=0)
        score = (total + PRIOR_STRENGTH * 5.0) / (n_obs + PRIOR_STRENGTH)
    else:
        raise ValueError(f"unknown scoring {scoring}")
    eligible = [m for m in range(len(methods)) if n_obs[m] >= min_obs]
    eligible.sort(key=lambda m: (-score[m], methods[m]))
    return eligible


def select_methods(day_index, ordinals, observed, methods, window, k, scoring):
    """Indices of the k best methods (aliases of one pool count separately)."""
    return rank_methods(day_index, ordinals, observed, methods, window, scoring)[:k]


def _day_pool_index(day):
    return {
        alias: p for p, pool in enumerate(day["pools"]) for alias in pool["aliases"]
    }


def select_pools(day_index, ordinals, sim, days, window, k, scoring, pool_index=None):
    """Top-k *distinct* pools present on the day, by the causal method ranking."""
    index = pool_index if pool_index is not None else _day_pool_index(days[day_index])
    ranked = rank_methods(
        day_index, ordinals, sim.observed, sim.methods, window, scoring
    )
    pools = []
    for m in ranked:
        p = index.get(sim.methods[m])
        if p is not None and p not in pools:
            pools.append(p)
            if len(pools) == k:
                break
    return pools


def _same_day_random(obs: np.ndarray, k: int) -> dict:
    """Exact expectations for k random distinct pools of the same day, actual draw."""
    n = len(obs)
    out = {"mean_hits": float(obs.mean())}
    for metric, thr in (("any45", GE45), ("any40", GE40)):
        hit = int((obs >= thr).sum())
        out[metric] = 1.0 - comb(n - hit, k) / comb(n, k) if n >= k else float("nan")
    return out


def selection_grid(sim, days) -> dict:
    ordinals = [d["pos"] for d in days]
    pool_index = [_day_pool_index(d) for d in days]
    results = []
    for scoring in SCORINGS:
        for window in WINDOWS:
            for k in KS:
                daily = []
                for d in range(1, len(days)):
                    pools = select_pools(
                        d, ordinals, sim, days, window, k, scoring, pool_index[d]
                    )
                    if not pools:
                        continue
                    obs = sim.pool_obs[d][pools].astype(float)
                    null = sim.pool_null[d][:, pools].astype(float)
                    rand = _same_day_random(sim.pool_obs[d].astype(float), len(pools))
                    daily.append(
                        {
                            "n_pools": len(pools),
                            "mean_hits": obs.mean(),
                            "any45": float((obs >= GE45).any()),
                            "any40": float((obs >= GE40).any()),
                            "null_mean_hits": null.mean(axis=1),
                            "null_any45": (null >= GE45).any(axis=1).astype(float),
                            "null_any40": (null >= GE40).any(axis=1).astype(float),
                            "rand": rand,
                        }
                    )
                if not daily:
                    continue
                half = len(daily) // 2
                row = {
                    "scoring": scoring,
                    "window": window,
                    "k": k,
                    "n_days": len(daily),
                    "mean_pools": float(np.mean([x["n_pools"] for x in daily])),
                    "days_short_of_k": int(sum(x["n_pools"] < k for x in daily)),
                }
                for metric in ("mean_hits", "any45", "any40"):
                    obs_series = np.array([x[metric] for x in daily])
                    null_series = np.stack([x["null_" + metric] for x in daily], axis=1)
                    row[metric] = _stat(obs_series.mean(), null_series.mean(axis=1))
                    row[metric]["first_half"] = float(obs_series[:half].mean())
                    row[metric]["second_half"] = float(obs_series[half:].mean())
                    row[metric]["null_first_half"] = float(null_series[:, :half].mean())
                    row[metric]["null_second_half"] = float(
                        null_series[:, half:].mean()
                    )
                    row[metric]["same_day_random_k"] = float(
                        np.nanmean([x["rand"][metric] for x in daily])
                    )
                row["is_primary"] = (
                    scoring == PRIMARY["scoring"]
                    and window == PRIMARY["window"]
                    and k == PRIMARY["k"]
                )
                results.append(row)
    return {"primary": PRIMARY, "rules": results}


# --------------------------------------------------------------------------
# B3. hindsight reference: uniform pick-10 inside the day's best pool
# --------------------------------------------------------------------------
def hindsight_bound_from_best(best_hits) -> float:
    best_hits = np.asarray(best_hits, dtype=int)
    return float(
        np.mean([float(conditional_pick10_jackpot(int(h))) for h in best_hits])
    )


def hindsight(sim) -> dict:
    best_obs = np.array([o.max() for o in sim.pool_obs], dtype=int)
    best_null = np.stack(
        [s.max(axis=1) for s in sim.pool_null], axis=1
    )  # (n_null, days)
    bound_null = np.array([hindsight_bound_from_best(row) for row in best_null])
    rate_obs = float((best_obs >= GE50).mean())
    rate_null = (best_null >= GE50).mean(axis=1)
    bound = hindsight_bound_from_best(best_obs)
    return {
        "best_pool_hits_distribution": {
            str(h): int((best_obs == h).sum()) for h in sorted(set(best_obs.tolist()))
        },
        "best_pool_mean": _stat(best_obs.mean(), best_null.mean(axis=1)),
        "days_with_a_50pct_pool": _stat(rate_obs, rate_null),
        "pick10_jackpot_bound_per_draw": _stat(bound, bound_null),
        "pick10_jackpot_bound_one_in": round(1 / bound) if bound > 0 else None,
        "unconditional_one_in": round(1 / float(p_full_hit(10))),
        "scope": (
            "exact rate for one oracle (know the best pool, pick 10 uniformly inside it); "
            "an oracle that also knew which numbers inside the pool hit would do better"
        ),
    }


# --------------------------------------------------------------------------
# B4. 45+ consensus pick-k
# --------------------------------------------------------------------------
def consensus_picks(pools, ks) -> dict:
    votes = np.zeros(80, dtype=float)
    for pool in pools:
        for n in set(int(x) for x in pool["numbers"]):
            votes[n - 1] += 1
    order = sorted(range(1, 81), key=lambda n: (-votes[n - 1], n))
    return {int(k): sorted(order[:k]) for k in ks}


def _pick_summary(hits, k, label) -> dict:
    hits = np.asarray(hits, dtype=int)
    half = len(hits) // 2
    return {
        "label": label,
        "k": k,
        "n_days": int(len(hits)),
        "mean_hits": float(hits.mean()) if len(hits) else None,
        "expected_mean": BASE_RATE * k,
        "exact_p_mean": mean_hits_pvalue(int(hits.sum()), len(hits), k)
        if len(hits)
        else None,
        "max_hits": int(hits.max()) if len(hits) else None,
        "full_hits": int((hits == k).sum()),
        "expected_full_hits": float(len(hits) * float(p_full_hit(k))),
        "first_half_mean": float(hits[:half].mean()) if half else None,
        "second_half_mean": float(hits[half:].mean()) if len(hits) - half else None,
        "hits_ge": {str(t): int((hits >= t).sum()) for t in range(5, k + 1)},
    }


def consensus_series(sim, days, ks=(10, 9, 8, 7), seed: int = 20261010) -> dict:
    ordinals = [d["pos"] for d in days]
    pool_index = [_day_pool_index(d) for d in days]
    rng = np.random.default_rng(seed)
    hits = {k: [] for k in ks}
    fixed = {k: [] for k in ks}
    random = {k: [] for k in ks}
    used_days, last_picks, last_methods = [], None, None
    for d in range(1, len(days)):
        chosen = select_methods(
            d,
            ordinals,
            sim.observed,
            sim.methods,
            CONSENSUS_WINDOW,
            CONSENSUS_TOP,
            "count45",
        )
        pools_idx = sorted(
            {
                pool_index[d][sim.methods[m]]
                for m in chosen
                if sim.methods[m] in pool_index[d]
            }
        )
        if not pools_idx:
            continue
        picks = consensus_picks([days[d]["pools"][p] for p in pools_idx], ks)
        drawn = set(days[d]["numbers"])
        for k in ks:
            hits[k].append(len(drawn & set(picks[k])))
            fixed[k].append(len(drawn & set(range(1, k + 1))))
            random[k].append(len(drawn & set(rng.choice(80, k, replace=False) + 1)))
        used_days.append(int(days[d]["issue"]))
        last_picks, last_methods = picks, [sim.methods[m] for m in chosen]
    return {
        "window": CONSENSUS_WINDOW,
        "top_methods": CONSENSUS_TOP,
        "n_days": len(used_days),
        "consensus": {str(k): _pick_summary(hits[k], k, "45+ consensus") for k in ks},
        "fixed_1_to_k": {str(k): _pick_summary(fixed[k], k, "fixed") for k in ks},
        "random_k": {str(k): _pick_summary(random[k], k, "random") for k in ks},
        "last_day_methods": last_methods,
        "last_day_picks": {str(k): v for k, v in (last_picks or {}).items()},
    }


def consensus_vote_today(sim, days, today_pools) -> dict:
    """Vote vector (80,) of today's pools of the currently top 45+ methods."""
    ordinals = [d["pos"] for d in days] + [days[-1]["pos"] + 1]
    observed = np.vstack(
        [sim.observed, np.full((1, sim.observed.shape[1]), -1, np.int8)]
    )
    chosen = select_methods(
        len(days),
        ordinals,
        observed,
        sim.methods,
        CONSENSUS_WINDOW,
        CONSENSUS_TOP,
        "count45",
    )
    names = [sim.methods[m] for m in chosen]
    by_alias = {alias: pool for pool in today_pools for alias in pool["aliases"]}
    pools = {id(by_alias[n]): by_alias[n] for n in names if n in by_alias}
    votes = np.zeros(80)
    for pool in pools.values():
        for n in set(int(x) for x in pool["numbers"]):
            votes[n - 1] += 1
    return {"methods": names, "n_distinct_pools_today": len(pools), "votes": votes}


def exact_tail_note() -> dict:
    return {
        "p40_single_pool": TAIL[GE40],
        "p45_single_pool": TAIL[GE45],
        "p50_single_pool": TAIL[GE50],
        "note": "fixed 20-number pool, uniform 20-of-80 draw; identical for every pool",
    }
