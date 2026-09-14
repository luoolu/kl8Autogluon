#!/usr/bin/env python3
"""E145: four disjoint pick-10 tickets for the next 30 draws.

Exploratory. No claim of predictive advantage is made or implied. The only
quantity optimized that provably changes an outcome probability is ticket
disjointness; every score-based choice below is a preference ordering, not an
edge. Run from the project root with .venv/bin/python.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SEED = 20260914
AS_OF = "2026-09-14"
REPLAY_SNAPSHOT = "2026-08-15"
WINDOW_START = "2026-08-10"  # first snapshot after the E141 issue-ordinal fix
HORIZON = 30
N_TICKETS = 4
K = 10
CATEGORIES = (
    "LSTM",
    "xLSTM",
    "LSTM_Cov",
    "xLSTM_Cov",
    "NeuralForecast",
    "Sparse",
    "AutoGluon",
)
STREAMS = (*CATEGORIES, "Frequency_30_90_365")
NUM_COLS = [f"num_{i}" for i in range(1, 21)]
# 选十 nominal prize ladder, read back from Data/kl8_data.csv extra_3..extra_16.
PICK10_PRIZES = {10: 5_000_000, 9: 8_000, 8: 800, 7: 80, 6: 5, 5: 3, 0: 2}
TICKET_PRICE = 2
# Measured by dilution.py: what the market's average winning ticket collected,
# after repairing the one misaligned payout row. The nominal ladder is an upper
# bound; a single ticket's true expectation sits between the two.
MARKET_RETURN_RATE = 0.560577


# --------------------------------------------------------------------------
# exact combinatorics
# --------------------------------------------------------------------------
def p_single_jackpot() -> Fraction:
    """P(a fixed 10-set is contained in the 20 drawn). Two identities cross-check."""
    a = Fraction(math.comb(20, 10), math.comb(80, 10))
    b = Fraction(math.comb(70, 10), math.comb(80, 20))
    assert a == b, (a, b)
    return a


def p_union_jackpot(tickets: list[list[int]]) -> Fraction:
    """Exact inclusion-exclusion over any ticket configuration (overlaps included)."""
    total = Fraction(0)
    for n in range(1, len(tickets) + 1):
        for subset in itertools.combinations(tickets, n):
            size = len(set().union(*map(set, subset)))
            if size <= 20:
                total += (-1) ** (n + 1) * Fraction(
                    math.comb(80 - size, 20 - size), math.comb(80, 20)
                )
    return total


def max_hits_tail(sizes: list[int], threshold: int) -> Fraction:
    """Exact P(max hits over the given disjoint groups >= threshold), integer DP."""
    rest = 80 - sum(sizes)
    coeff = [1]
    for size in sizes:
        nxt = [0] * (len(coeff) + size)
        for total, count in enumerate(coeff):
            if not count:
                continue
            for hits in range(min(size, threshold - 1) + 1):
                nxt[total + hits] += count * math.comb(size, hits)
        coeff = nxt
    below = sum(
        c * math.comb(rest, 20 - t) for t, c in enumerate(coeff) if 0 <= 20 - t <= rest
    )
    return Fraction(math.comb(80, 20) - below, math.comb(80, 20))


def exact_hits_pmf(size: int) -> dict[int, Fraction]:
    return {
        k: Fraction(
            math.comb(20, k) * math.comb(80 - 20, size - k), math.comb(80, size)
        )
        for k in range(size + 1)
    }


def pick10_ev() -> dict:
    pmf = exact_hits_pmf(10)
    ev = sum(pmf[k] * PICK10_PRIZES.get(k, 0) for k in range(11))
    return {
        "expected_payout_yuan_per_2_yuan_ticket": float(ev),
        "nominal_return_rate_upper_bound": float(ev / TICKET_PRICE),
        "note": (
            "The advertised ladder is an upper bound: the top tier is diluted "
            "below 5,000,000 in 20 of 821 winning draws. dilution.py measures the "
            "realised range (market per winning ticket 0.5606)."
        ),
        "prize_ladder_yuan": PICK10_PRIZES,
        "hit_pmf": {str(k): float(v) for k, v in pmf.items()},
    }


# --------------------------------------------------------------------------
# snapshot handling (same integrity gate as E144)
# --------------------------------------------------------------------------
def bh_qvalues(pvalues):
    arr = np.asarray(pvalues, dtype=float)
    order = np.argsort(arr)
    ranked = arr[order] * len(arr) / np.arange(1, len(arr) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    q = np.empty(len(arr))
    q[order] = np.minimum(ranked, 1.0)
    return q.tolist()


def load_snapshot(day: str, data: pd.DataFrame):
    folder = ROOT / "Forecasted" / "kl8" / day
    if not folder.is_dir():
        raise FileNotFoundError(f"missing snapshot folder for {day}: {folder}")
    report = json.loads((folder / "daily_report.json").read_text())
    snapshot = json.loads((folder / "ALL_METHODS_PREDICTIONS.json").read_text())
    assert report["date"] == snapshot["date"] == day
    assert report["generated_at"][:10] == day
    draw_time = pd.Timestamp(day) + pd.Timedelta(hours=21, minutes=30)
    assert pd.Timestamp(report["generated_at"]) < draw_time
    assert report["data_date"] < day
    cutoff = data.loc[data.date == report["data_date"], "issue"]
    assert len(cutoff) == 1
    assert int(cutoff.iloc[0]) == int(data.loc[data.date < day, "issue"].max())
    ag = pd.read_csv(folder / "predictions.csv")
    assert (ag.timestamp.str[:10] == day).all()
    assert (pd.to_datetime(ag.timestamp) < draw_time).all()
    return snapshot, int(cutoff.iloc[0]), report


def stream_scores(snapshot: dict, history: pd.DataFrame, cutoff_issue: int):
    """Eight percentile-rank preference vectors over the 80 numbers."""
    history = history.loc[history.issue <= cutoff_issue].sort_values("issue")
    assert not history.empty
    scores, metadata = [], {}
    for category in CATEGORIES:
        rows = [r for r in snapshot["predictions"] if r["category"] == category]
        pools = {
            tuple(sorted(set(map(int, row["numbers"]))))
            for row in rows
            if row["numbers"]
        }
        if not pools:
            raise ValueError(f"missing family {category}")
        vote = np.zeros(80)
        for pool in sorted(pools):
            assert all(1 <= n <= 80 for n in pool)
            vote[np.array(pool) - 1] += 1 / len(pool)  # size-normalised
        vote /= len(pools)
        scores.append(rankdata(vote, method="average") / 80)
        metadata[category] = {"rows": len(rows), "unique_pools": len(pools)}
    ranks = []
    for window in (30, 90, 365):
        values = history[NUM_COLS].tail(window).to_numpy(dtype=int)
        counts = np.bincount(values.ravel(), minlength=81)[1:]
        ranks.append(rankdata(counts, method="average") / 80)
    scores.append(np.mean(ranks, axis=0))
    metadata[STREAMS[-1]] = {
        "windows": [30, 90, 365],
        "cutoff_issue": int(history.issue.max()),
    }
    return np.array(scores), metadata


# --------------------------------------------------------------------------
# grouping: pair the eight streams into four camps by measured agreement
# --------------------------------------------------------------------------
def best_pairing(corr: np.ndarray):
    """Brute-force the 105 perfect matchings of 8 streams; maximise within-pair rho."""
    best, best_value = None, -np.inf
    items = list(range(8))

    def recurse(remaining, acc, total):
        nonlocal best, best_value
        if not remaining:
            if total > best_value:
                best, best_value = list(acc), total
            return
        first, rest = remaining[0], remaining[1:]
        for i, other in enumerate(rest):
            recurse(
                rest[:i] + rest[i + 1 :],
                acc + [(first, other)],
                total + corr[first, other],
            )

    recurse(items, [], 0.0)
    return best, best_value


# --------------------------------------------------------------------------
# crowding (E139/E143): only the consecutive-run feature survived stability
# --------------------------------------------------------------------------
def max_run(ticket) -> int:
    s = sorted(ticket)
    best = run = 1
    for a, b in zip(s, s[1:]):
        run = run + 1 if b == a + 1 else 1
        best = max(best, run)
    return best


def crowding_penalty(tickets) -> float:
    """Lower is less crowd-correlated. Consecutive structure only."""
    return float(sum(max_run(t) ** 2 for t in tickets))


def ticket_shape(ticket) -> dict:
    s = sorted(ticket)
    return {
        "max_consecutive_run": max_run(s),
        "n_consecutive_pairs": sum(b == a + 1 for a, b in zip(s, s[1:])),
        "n_le_31": sum(n <= 31 for n in s),
        "sum": int(sum(s)),
        "decade_counts": [sum((n - 1) // 10 == d for n in s) for d in range(8)],
        "n_odd": sum(n % 2 for n in s),
    }


def build_tickets(scores: np.ndarray, pairing, seed: int):
    """Hungarian assignment of 4x10 disjoint slots, then crowding repair."""
    group_scores = np.array([scores[list(pair)].mean(axis=0) for pair in pairing])
    slot_scores = np.repeat(group_scores, K, axis=0)
    rng = np.random.default_rng(seed)
    row_order, col_order = rng.permutation(40), rng.permutation(80)
    rows, cols = linear_sum_assignment(-slot_scores[row_order][:, col_order])
    tickets = [[] for _ in range(N_TICKETS)]
    for row, col in zip(row_order[rows], col_order[cols]):
        tickets[int(row // K)].append(int(col + 1))
    tickets = [sorted(t) for t in tickets]
    base_value = sum(group_scores[g][n - 1] for g, t in enumerate(tickets) for n in t)
    crowd_before = crowding_penalty(tickets)

    def value(ts):
        return sum(group_scores[g][n - 1] for g, t in enumerate(ts) for n in t)

    # Local search: swaps between tickets, and swaps with unused numbers.
    # Accept only if crowding falls and the preference value loses < 2%.
    tolerance = 0.02 * base_value
    current = [list(t) for t in tickets]
    improved = True
    n_moves = 0
    while improved:
        improved = False
        used = {n for t in current for n in t}
        unused = [n for n in range(1, 81) if n not in used]
        moves = []
        for g in range(N_TICKETS):
            for i in range(K):
                for h in range(N_TICKETS):
                    if h == g:
                        continue
                    for j in range(K):
                        moves.append(("swap", g, i, h, j))
                for out in unused:
                    moves.append(("replace", g, i, out, None))
        for move in moves:
            trial = [list(t) for t in current]
            if move[0] == "swap":
                _, g, i, h, j = move
                trial[g][i], trial[h][j] = trial[h][j], trial[g][i]
            else:
                _, g, i, out, _ = move
                trial[g][i] = out
            if len({n for t in trial for n in t}) != N_TICKETS * K:
                continue
            if (
                crowding_penalty(trial) < crowding_penalty(current)
                and value(trial) >= base_value - tolerance
            ):
                current = trial
                improved = True
                n_moves += 1
                break
    tickets = [sorted(t) for t in current]
    assert len({n for t in tickets for n in t}) == N_TICKETS * K
    return tickets, {
        "preference_value_before": float(base_value),
        "preference_value_after": float(value(tickets)),
        "preference_value_tolerance": float(tolerance),
        "crowding_penalty_before": crowd_before,
        "crowding_penalty_after": crowding_penalty(tickets),
        "crowding_repair_moves": n_moves,
    }


# --------------------------------------------------------------------------
# replay machinery
# --------------------------------------------------------------------------
def hits_matrix(tickets, draws):
    occupied = np.zeros((len(draws), 81), dtype=np.int8)
    occupied[np.arange(len(draws))[:, None], draws] = 1
    return occupied[:, np.asarray(tickets)].sum(axis=2)


def summarise(hits):
    return {
        "draws": int(len(hits)),
        "mean_best_ticket_hits": float(hits.max(axis=1).mean()),
        "mean_ticket_hits": float(hits.mean()),
        "max_ticket_hits": int(hits.max()),
        "draws_any_ge": {
            str(k): int((hits >= k).any(axis=1).sum()) for k in range(5, 11)
        },
    }


def permutation_reference(tickets, draws, n_perm=20000, seed=SEED + 1):
    rng = np.random.default_rng(seed)
    arr = np.asarray(tickets) - 1
    best = np.empty(n_perm)
    top = np.empty(n_perm, dtype=int)
    for i in range(n_perm):
        permuted = (rng.permutation(80)[arr] + 1).tolist()
        h = hits_matrix(permuted, draws)
        best[i] = h.max(axis=1).mean()
        top[i] = h.max()
    return best, top


def exact_max_hits_distribution(sizes):
    """Exact pmf/mean of max-hits over disjoint groups under uniform drawing."""
    cdf = {}
    for m in range(0, min(max(sizes), 20) + 1):
        cdf[m] = 1 - float(max_hits_tail(sizes, m + 1))
    pmf, prev = {}, 0.0
    for m in sorted(cdf):
        pmf[m] = cdf[m] - prev
        prev = cdf[m]
    mean = sum(m * p for m, p in pmf.items())
    return {"pmf": {str(m): p for m, p in pmf.items()}, "mean": mean}


def main():
    data = pd.read_csv(ROOT / "Data/kl8_data.csv").sort_values("issue")
    data = data.loc[data.date < AS_OF].reset_index(drop=True)
    assert not data.issue.duplicated().any()
    draws_all = data[NUM_COLS].to_numpy(dtype=int)
    assert ((draws_all >= 1) & (draws_all <= 80)).all()
    assert all(len(set(row)) == 20 for row in draws_all)

    # ---------------- 1. prospective audit of previously frozen tickets -----
    prior = {
        "E143_single_ticket": {
            "frozen_after_issue": 2026235,
            "tickets": [[7, 16, 23, 31, 39, 45, 54, 56, 64, 70]],
        },
        "E144_eight_tickets": {
            "frozen_after_issue": 2026242,
            "tickets": [
                [2, 13, 27, 30, 34, 56, 64, 69, 71, 73],
                [1, 6, 7, 40, 41, 43, 49, 57, 79, 80],
                [5, 8, 12, 15, 16, 63, 70, 74, 77, 78],
                [9, 11, 25, 26, 36, 46, 50, 54, 59, 65],
                [20, 32, 37, 39, 42, 55, 62, 66, 68, 72],
                [4, 14, 21, 22, 28, 35, 44, 52, 53, 75],
                [18, 23, 29, 31, 38, 45, 48, 58, 60, 67],
                [3, 10, 17, 19, 24, 33, 47, 51, 61, 76],
            ],
        },
    }
    audit = {}
    for name, spec in prior.items():
        future = data.loc[data.issue > spec["frozen_after_issue"]]
        h = hits_matrix(spec["tickets"], future[NUM_COLS].to_numpy(dtype=int))
        n_t = len(spec["tickets"])
        exact = exact_max_hits_distribution([K] * n_t)
        covered = len({n for t in spec["tickets"] for n in t})
        tiles_everything = covered == 80
        # Hypergeometric sd of total hits over the covered set. Cells within one
        # draw are negatively correlated, so a per-cell SE would be wrong.
        sd = math.sqrt(20 * (covered / 80) * (1 - covered / 80) * (80 - 20) / 79)
        audit[name] = {
            "n_out_of_sample_draws": int(len(h)),
            "issues": [int(future.issue.min()), int(future.issue.max())],
            "per_draw_best_ticket_hits": h.max(axis=1).tolist(),
            "mean_ticket_hits": float(h.mean()),
            "null_mean_ticket_hits": 2.5,
            "covered_numbers": covered,
            "mean_ticket_hits_is_structurally_fixed": tiles_everything,
            "z_of_mean_covered_hits": (
                None
                if tiles_everything
                else float(
                    (h.sum(axis=1).mean() - 20 * covered / 80)
                    / (sd / math.sqrt(len(h)))
                )
            ),
            "structural_note": (
                "Tickets tile all 80 numbers, so total hits per draw is "
                "identically 20 and the mean per ticket is identically 2.5. That "
                "is an algebraic identity, not evidence about the null."
                if tiles_everything
                else "Covered set is a strict subset of 80; the mean is informative."
            ),
            "mean_best_ticket_hits": float(h.max(axis=1).mean()),
            "null_exact_mean_best_ticket_hits": exact["mean"],
            "max_ticket_hits": int(h.max()),
            "n_jackpots": int((h == K).sum()),
        }

    # ---------------- 2. today's eight preference streams -------------------
    snapshot, cutoff, report = load_snapshot(AS_OF, data)
    scores, metadata = stream_scores(snapshot, data, cutoff)

    # ---------------- 3. measured stream agreement -> four camps ------------
    window_days = sorted(d for d in data.date if d >= WINDOW_START)  # scored draws only
    corr_by_day = {}
    for day in window_days + [AS_OF]:
        snap, cut, _ = load_snapshot(day, data)
        s, _ = stream_scores(snap, data, cut)
        corr_by_day[day] = np.corrcoef(s)
    corr = np.mean(list(corr_by_day.values()), axis=0)
    pairing, pairing_value = best_pairing(corr)
    group_names = [f"{STREAMS[a]}+{STREAMS[b]}" for a, b in pairing]

    # ---------------- 4. build the four disjoint tickets --------------------
    tickets, build_meta = build_tickets(scores, pairing, SEED)

    # ---------------- 5. exact probabilities --------------------------------
    p1 = p_single_jackpot()
    p_union = p_union_jackpot(tickets)
    identical = p_union_jackpot([tickets[0]] * N_TICKETS)
    # One-parameter overlap sweep (all pairwise overlaps equal). Optimality of
    # disjointness is provable anyway: P(A_i) is overlap-invariant and every
    # intersection term is non-increasing in the union size.
    layouts = {}
    for overlap in range(0, K + 1):
        base = list(range(1, K + 1))
        made = [base]
        nxt = K + 1
        for _ in range(N_TICKETS - 1):
            fresh = list(range(nxt, nxt + K - overlap))
            nxt += K - overlap
            made.append(sorted(base[:overlap] + fresh))
        layouts[overlap] = float(p_union_jackpot(made))
    prob = {
        "single_ticket_one_draw": float(p1),
        "single_ticket_one_draw_fraction": f"1/{round(1 / float(p1)):,}",
        "four_disjoint_one_draw": float(p_union),
        "four_disjoint_one_draw_fraction": f"1/{round(1 / float(p_union)):,}",
        "four_disjoint_30_draws": -math.expm1(HORIZON * math.log1p(-float(p_union))),
        "four_disjoint_30_draws_fraction": (
            f"1/{round(1 / -math.expm1(HORIZON * math.log1p(-float(p_union)))):,}"
        ),
        "four_identical_30_draws": -math.expm1(HORIZON * math.log1p(-float(identical))),
        "disjointness_gain_vs_four_identical_tickets": float(p_union / identical),
        "disjointness_gain_vs_one_shared_number": float(
            p_union
            / p_union_jackpot(
                [
                    sorted([1] + list(range(2 + 9 * i, 11 + 9 * i)))
                    for i in range(N_TICKETS)
                ]
            )
        ),
        "disjointness_caveat": (
            "The 4.000x figure is against buying the same ticket four times. "
            "Against any sane layout the gain is ~1e-6 relative: overlaps of 0-3 "
            "shared numbers are indistinguishable. Disjointness matters for the "
            "k=5..7 tail, not for the jackpot."
        ),
        "union_probability_by_pairwise_overlap": layouts,
        "single_ticket_exact_hits": {
            str(k): float(v) for k, v in exact_hits_pmf(K).items()
        },
        "four_disjoint_any_ticket_ge_one_draw": {
            str(k): float(max_hits_tail([K] * N_TICKETS, k)) for k in range(5, 11)
        },
        "four_disjoint_any_ticket_ge_30_draws": {
            str(k): -math.expm1(
                HORIZON * math.log1p(-float(max_hits_tail([K] * N_TICKETS, k)))
            )
            for k in range(5, 11)
        },
        "exact_max_hits_null": exact_max_hits_distribution([K] * N_TICKETS),
        "pick10_expected_value": pick10_ev(),
    }
    spend = N_TICKETS * HORIZON * TICKET_PRICE
    prob["cost_and_ev_30_draws"] = {
        "tickets_bought": N_TICKETS * HORIZON,
        "cost_yuan": spend,
        "expected_return_yuan_upper_bound": spend
        * prob["pick10_expected_value"]["nominal_return_rate_upper_bound"],
        "expected_return_yuan_market_realised": spend * MARKET_RETURN_RATE,
        "expected_loss_yuan_at_least": spend * (1 - MARKET_RETURN_RATE),
        "note": (
            "Bounds, not a point estimate: the advertised ladder gives the upper "
            "bound and dilution.py's winner-weighted figure the lower. Either way "
            "the expectation is a loss of roughly 44% of the stake."
        ),
    }

    # ---------------- 6. frozen 30-draw replay with controls ----------------
    hist_snapshot, hist_cutoff, _ = load_snapshot(REPLAY_SNAPSHOT, data)
    hist_scores, _ = stream_scores(hist_snapshot, data, hist_cutoff)
    # Grouping for the replay must not see post-cutoff snapshots.
    hist_days = [d for d in corr_by_day if d <= REPLAY_SNAPSHOT]
    assert hist_days, "no pre-cutoff snapshots for the replay grouping"
    hist_corr = np.mean([corr_by_day[d] for d in hist_days], axis=0)
    hist_pairing, _ = best_pairing(hist_corr)
    frozen, _ = build_tickets(hist_scores, hist_pairing, SEED)
    future = data.loc[data.issue > hist_cutoff].head(HORIZON)
    assert len(future) == HORIZON
    fdraws = future[NUM_COLS].to_numpy(dtype=int)
    rng = np.random.default_rng(SEED + 7)
    perm = rng.permutation(80) + 1
    counts30 = np.bincount(
        data.loc[data.issue <= hist_cutoff, NUM_COLS].tail(30).to_numpy(int).ravel(),
        minlength=81,
    )[1:]
    order = np.lexsort((np.arange(80), -counts30)) + 1
    controls = {
        "degenerate_blocks_1_40": [
            list(range(1 + 10 * i, 11 + 10 * i)) for i in range(4)
        ],
        "random_disjoint": [
            sorted(perm[10 * i : 10 * i + 10].tolist()) for i in range(4)
        ],
        "hot40_by_recent_30": [sorted(order[i::4][:10].tolist()) for i in range(4)],
        "cold40_by_recent_30": [
            sorted(order[::-1][i::4][:10].tolist()) for i in range(4)
        ],
    }
    exact_null_best = exact_max_hits_distribution([K] * N_TICKETS)["mean"]
    best_null, top_null = permutation_reference(frozen, fdraws)
    obs = summarise(hits_matrix(frozen, fdraws))
    replay = {
        "cutoff_issue": int(hist_cutoff),
        "target_issues": [int(future.issue.min()), int(future.issue.max())],
        "snapshot_used": REPLAY_SNAPSHOT,
        "grouping_days_used": sorted(hist_days),
        "grouping_pairing": [[STREAMS[a], STREAMS[b]] for a, b in hist_pairing],
        "frozen_tickets": frozen,
        "observed": obs,
        "controls": {
            name: {
                **summarise(hits_matrix(t, fdraws)),
                "percentile_in_permutation_null": float(
                    (
                        permutation_reference(t, fdraws, n_perm=4000, seed=SEED + 11)[0]
                        <= hits_matrix(t, fdraws).max(axis=1).mean()
                    ).mean()
                ),
                "exact_null_mean_best_ticket_hits": exact_null_best,
            }
            for name, t in controls.items()
        },
        "controls_note": (
            "The exact max-hits null depends only on group sizes, so it applies "
            "verbatim to every control. Read the percentiles together: all five "
            "layouts sit inside one permutation band and are indistinguishable "
            "over 30 draws."
        ),
        "label_permutation_null": {
            "n_permutations": len(best_null),
            "mean": float(best_null.mean()),
            "pct_2_5_97_5": np.quantile(best_null, [0.025, 0.975]).tolist(),
            "descriptive_upper_tail_fraction": float(
                (1 + (best_null >= obs["mean_best_ticket_hits"]).sum())
                / (len(best_null) + 1)
            ),
            "max_ticket_hits_97_5pct": float(np.quantile(top_null, 0.975)),
        },
        "exact_null_mean_best_ticket_hits": prob["exact_max_hits_null"]["mean"],
        "warning": (
            "Overlaps the E144 replay window by 25 of 30 draws; the rule was "
            "written after seeing this era. The cutoff is the earliest "
            "post-E141-fix snapshot that still leaves a full 30-draw horizon, so "
            "it was chosen knowing where the data ends. Not a preregistered "
            "holdout, not validation."
        ),
    }

    # ---------------- 7. family top-10 performance in the window ------------
    recent, dates = [], []
    tie = np.random.default_rng(SEED).permutation(80)
    control_rng = np.random.default_rng(SEED + 5)
    for day in window_days:
        snap, cut, _ = load_snapshot(day, data)
        s, _ = stream_scores(snap, data, cut)
        top10 = [
            sorted((tie[np.argsort(-row[tie], kind="stable")[:K]] + 1).tolist())
            for row in s
        ]
        # Zero-information controls, per the E142 lesson: a rule that provably
        # knows nothing must be scored alongside, or a 35-draw CI that happens to
        # exclude the null gets misread as signal.
        top10.append(list(range(1, K + 1)))
        top10.append(sorted((control_rng.permutation(80)[:K] + 1).tolist()))
        actual = data.loc[data.date == day, NUM_COLS].to_numpy(dtype=int)
        assert len(actual) == 1, f"expected exactly one draw on {day}"
        recent.append(hits_matrix(top10, actual)[0])
        dates.append(day)
    recent = np.asarray(recent)
    labelled = (*STREAMS, "CONTROL_degenerate_1_to_10", "CONTROL_random")
    bidx = np.random.default_rng(SEED + 2).integers(
        0, len(recent), (10000, len(recent))
    )
    boot = recent[bidx].mean(axis=1)
    families = {}
    sd_one = math.sqrt(20 * (K / 80) * (1 - K / 80) * (80 - 20) / 79)
    pvalues = [
        0.5
        * math.erfc(
            (recent[:, i].mean() - 2.5)
            / (sd_one / math.sqrt(len(recent)))
            / math.sqrt(2)
        )
        for i in range(recent.shape[1])
    ]
    qvalues = bh_qvalues(pvalues)
    for i, name in enumerate(labelled):
        h = recent[:, i]
        ci = np.quantile(boot[:, i], [0.025, 0.975]).tolist()
        families[name] = {
            "is_zero_information_control": name.startswith("CONTROL_"),
            "descriptive_one_sided_p": float(pvalues[i]),
            "bh_fdr_q": float(qvalues[i]),
            "bh_fdr_pass_005": bool(qvalues[i] <= 0.05),
            "n_draws": int(len(h)),
            "mean_hits_of_10": float(h.mean()),
            "descriptive_95pct_ci": ci,
            "ci_covers_null_2_5": bool(ci[0] <= 2.5 <= ci[1]),
            "mean_first_half": float(h[: len(h) // 2].mean()),
            "mean_second_half": float(h[len(h) // 2 :].mean()),
            "max": int(h.max()),
            "n_ge8": int((h >= 8).sum()),
            "n_ge10": int((h >= 10).sum()),
        }
    n_pass = sum(v["bh_fdr_pass_005"] for v in families.values())

    output = {
        "experiment": "E145",
        "as_of": AS_OF,
        "seed": SEED,
        "scope": (
            "Four fixed disjoint pick-10 tickets for the next 30 draws. Exploratory "
            "preference ordering plus one provable combinatorial optimisation "
            "(disjointness). No predictive edge is claimed."
        ),
        "latest_draw": {
            "issue": int(cutoff),
            "date": report["data_date"],
            "n_history": int(len(data)),
        },
        "target_issues": [int(cutoff) + 1, int(cutoff) + HORIZON],
        "prospective_audit_of_previous_deliveries": audit,
        "stream_agreement": {
            "streams": list(STREAMS),
            "mean_pearson_matrix": corr.round(4).tolist(),
            "n_days_averaged": len(corr_by_day),
            "chosen_pairing": [[STREAMS[a], STREAMS[b]] for a, b in pairing],
            "pairing_within_sum": float(pairing_value),
            "n_perfect_matchings_searched": 105,
        },
        "tickets": [
            {
                "group": i + 1,
                "camp": group_names[i],
                "numbers": t,
                "shape": ticket_shape(t),
            }
            for i, t in enumerate(tickets)
        ],
        "build_metadata": build_meta,
        "source_metadata": metadata,
        "coverage": {
            "unique_numbers": len({n for t in tickets for n in t}),
            "max_pair_intersection": max(
                len(set(a) & set(b)) for a, b in itertools.combinations(tickets, 2)
            ),
        },
        "probabilities": prob,
        "recent_family_top10": {
            "window": [dates[0], dates[-1]],
            "families": families,
            "n_bh_fdr_pass_005": n_pass,
            "warning": (
                "CIs are descriptive: 35 shared draws, not independent "
                "observations, and eight families were inspected together. The "
                "BH-FDR column is the gate; the two CONTROL_ rows know nothing by "
                "construction and exist to show what noise looks like here."
            ),
        },
        "frozen_30_draw_replay": replay,
    }
    files = [ROOT / "Data/kl8_data.csv", Path(__file__)]
    for day in sorted(set(dates + [AS_OF, REPLAY_SNAPSHOT])):
        files.extend(
            (ROOT / "Forecasted/kl8" / day / f)
            for f in (
                "daily_report.json",
                "ALL_METHODS_PREDICTIONS.json",
                "predictions.csv",
            )
        )
    output["input_sha256"] = {
        str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in files
    }
    (HERE / "e145_results.json").write_text(
        json.dumps(output, indent=2, ensure_ascii=False) + "\n"
    )
    pd.DataFrame(
        [
            {
                "group": i + 1,
                "camp": group_names[i],
                "numbers": " ".join(f"{n:02d}" for n in t),
                **ticket_shape(t),
            }
            for i, t in enumerate(tickets)
        ]
    ).to_csv(HERE / "tickets.csv", index=False)
    print(
        json.dumps(
            {
                k: output[k]
                for k in (
                    "latest_draw",
                    "target_issues",
                    "prospective_audit_of_previous_deliveries",
                    "stream_agreement",
                    "tickets",
                    "build_metadata",
                    "coverage",
                    "probabilities",
                    "recent_family_top10",
                    "frozen_30_draw_replay",
                )
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
