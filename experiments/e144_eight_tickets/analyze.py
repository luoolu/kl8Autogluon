#!/usr/bin/env python3
"""E144: exploratory eight-ticket partition; no claim of predictive advantage.

Run from the project root with .venv/bin/python. No model fitting or production
promotion. Historical replay uses an existing snapshot, with the eight tickets
held fixed for the next 30 draws. Scores represent preferences, not probabilities.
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
SEED = 20260910
AS_OF = "2026-09-10"
REPLAY_START = "2026-08-10"
HORIZON = 30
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


def exact_jackpot_probability(tickets: list[list[int]]) -> float:
    """Exact inclusion-exclusion, including duplicates and all overlaps."""
    total = Fraction(0)
    for n in range(1, len(tickets) + 1):
        for subset in itertools.combinations(tickets, n):
            size = len(set().union(*map(set, subset)))
            if size <= 20:
                total += (-1) ** (n + 1) * Fraction(
                    math.comb(20, size), math.comb(80, size)
                )
    return float(total)


def partition_tail_probability(threshold: int) -> float:
    """P(max hits >= threshold) for an 8x10 partition, exact integer DP.

    Count 20-subsets with fewer than threshold hits in each of eight groups.
    Avoid cancellation by subtracting integers before converting to float.
    """
    coeff = [1] + [0] * 20
    for _ in range(8):
        nxt = [0] * 21
        for total, count in enumerate(coeff):
            for hits in range(min(10, threshold - 1, 20 - total) + 1):
                nxt[total + hits] += count * math.comb(10, hits)
        coeff = nxt
    denominator = math.comb(80, 20)
    return float(Fraction(denominator - coeff[20], denominator))


def _preference_scores(snapshot: dict, history: pd.DataFrame, cutoff_issue: int):
    history = history.loc[history.issue <= cutoff_issue].sort_values("issue")
    if history.empty:
        raise ValueError("No history available at cutoff")
    scores, metadata = [], {}
    for category in CATEGORIES:
        rows = [r for r in snapshot["predictions"] if r["category"] == category]
        pools = {
            tuple(sorted(set(map(int, row["numbers"]))))
            for row in rows
            if row["numbers"]
        }
        if not pools:
            raise ValueError(f"Missing family {category}; do not borrow future data")
        vote = np.zeros(80)
        for pool in sorted(pools):
            if not all(1 <= n <= 80 for n in pool):
                raise ValueError("Invalid number")
            vote[np.array(pool) - 1] += 1 / len(pool)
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


def build_tickets(snapshot: dict, history: pd.DataFrame, cutoff_issue: int):
    scores, metadata = _preference_scores(snapshot, history, cutoff_issue)
    # Equal ten-number quotas: no retrospective winner gets extra weight.
    slot_scores = np.repeat(scores, 10, axis=0)
    rng = np.random.default_rng(SEED)
    row_order, col_order = rng.permutation(80), rng.permutation(80)
    rows, cols = linear_sum_assignment(-slot_scores[row_order][:, col_order])
    tickets = [[] for _ in STREAMS]
    for row, col in zip(row_order[rows], col_order[cols]):
        tickets[int(row // 10)].append(int(col + 1))
    tickets = [sorted(t) for t in tickets]
    assert sorted(itertools.chain.from_iterable(tickets)) == list(range(1, 81))
    return tickets, metadata


def _snapshot(day: str, data: pd.DataFrame):
    folder = ROOT / "Forecasted" / "kl8" / day
    report = json.loads((folder / "daily_report.json").read_text())
    snapshot = json.loads((folder / "ALL_METHODS_PREDICTIONS.json").read_text())
    assert report["date"] == snapshot["date"] == day
    assert report["generated_at"][:10] == day
    draw_time = pd.Timestamp(day) + pd.Timedelta(hours=21, minutes=30)
    assert pd.Timestamp(report["generated_at"]) < draw_time
    assert report["data_date"] < day
    cutoff = data.loc[data.date == report["data_date"], "issue"]
    assert len(cutoff) == 1
    prior = data.loc[data.date < day, "issue"]
    assert int(cutoff.iloc[0]) == int(prior.max())
    ag = pd.read_csv(folder / "predictions.csv")
    assert (ag.timestamp.str[:10] == day).all()
    assert (pd.to_datetime(ag.timestamp) < draw_time).all()
    return snapshot, int(cutoff.iloc[0]), report


def _hits(tickets, draws):
    occupied = np.zeros((len(draws), 81), dtype=np.int8)
    occupied[np.arange(len(draws))[:, None], draws] = 1
    return occupied[:, np.asarray(tickets)].sum(axis=2)


def _summary(hits):
    return {
        "draws": len(hits),
        "mean_best_ticket_hits": float(hits.max(axis=1).mean()),
        "max_ticket_hits": int(hits.max()),
        "ticket_draws_ge": {str(k): int((hits >= k).sum()) for k in range(5, 11)},
        "draws_any_ge": {
            str(k): int((hits >= k).any(axis=1).sum()) for k in range(5, 11)
        },
    }


def _replay(tickets, draws, n_permutations=20000):
    observed = _summary(_hits(tickets, draws))
    rng = np.random.default_rng(SEED + 1)
    null_best = np.empty(n_permutations)
    null_max = np.empty(n_permutations, dtype=int)
    null_ge = {k: np.empty(n_permutations, dtype=int) for k in (6, 7, 8)}
    ticket_array = np.asarray(tickets) - 1
    for i in range(n_permutations):
        # One common permutation for all eight tickets and all 30 draws.
        permuted = (rng.permutation(80)[ticket_array] + 1).tolist()
        h = _hits(permuted, draws)
        null_best[i] = h.max(axis=1).mean()
        null_max[i] = h.max()
        for k in null_ge:
            null_ge[k][i] = (h >= k).sum()
    return {
        "observed": observed,
        "null_permutations": n_permutations,
        "null_mean_best_ticket_hits": float(null_best.mean()),
        "null_mean_best_95pct_reference": np.quantile(
            null_best, [0.025, 0.975]
        ).tolist(),
        "descriptive_upper_tail_fraction_mean_best": float(
            (1 + (null_best >= observed["mean_best_ticket_hits"]).sum())
            / (n_permutations + 1)
        ),
        "null_mean_ticket_draws_ge": {
            str(k): float(v.mean()) for k, v in null_ge.items()
        },
        "null_95pct_max_ticket_hits": np.quantile(null_max, [0.025, 0.975]).tolist(),
        "warning": "Exploratory retrospective case; not a preregistered holdout. "
        "The randomization reference does not validate a jackpot edge.",
    }


def main():
    data = pd.read_csv(ROOT / "Data/kl8_data.csv").sort_values("issue")
    data = data.loc[data.date < AS_OF].reset_index(drop=True)
    assert not data.issue.duplicated().any()
    draws = data[NUM_COLS].to_numpy(dtype=int)
    assert ((draws >= 1) & (draws <= 80)).all()
    assert all(len(set(row)) == 20 for row in draws)
    snapshot, cutoff, report = _snapshot(AS_OF, data)
    tickets, metadata = build_tickets(snapshot, data, cutoff)
    historical, historical_cutoff, _ = _snapshot(REPLAY_START, data)
    past_tickets, _ = build_tickets(historical, data, historical_cutoff)
    future = data.loc[data.issue > historical_cutoff].head(HORIZON)
    assert len(future) == HORIZON
    replay = _replay(past_tickets, future[NUM_COLS].to_numpy(dtype=int))
    replay.update(
        start_issue=int(future.issue.min()),
        end_issue=int(future.issue.max()),
        cutoff_issue=historical_cutoff,
        frozen_tickets=past_tickets,
        n_nonoverlapping_30_draw_blocks=1,
    )
    # Current-era family consensus top-10 summaries, without disjoint constraint.
    # These are daily changing tickets; do not conflate with the fixed replay.
    recent, recent_dates = [], []
    for day in data.loc[data.date >= REPLAY_START, "date"]:
        snap, cut, _ = _snapshot(day, data)
        scores, _ = _preference_scores(snap, data, cut)
        rng = np.random.default_rng(SEED)
        tie_order = rng.permutation(80)
        top10 = [
            sorted(
                (tie_order[np.argsort(-s[tie_order], kind="stable")[:10]] + 1).tolist()
            )
            for s in scores
        ]
        actual = data.loc[data.date == day, NUM_COLS].to_numpy(dtype=int)
        recent.append(_hits(top10, actual)[0])
        recent_dates.append(day)
    recent = np.asarray(recent)
    rng = np.random.default_rng(SEED + 2)
    boot = recent[rng.integers(0, len(recent), (10000, len(recent)))].mean(axis=1)
    family_recent = {}
    for i, name in enumerate(STREAMS):
        h = recent[:, i]
        family_recent[name] = {
            "n_draws": len(h),
            "mean_hits_of_10": float(h.mean()),
            "descriptive_95pct_ci": np.quantile(boot[:, i], [0.025, 0.975]).tolist(),
            "mean_first15": float(h[:15].mean()),
            "mean_remaining": float(h[15:].mean()),
            "maximum": int(h.max()),
            "n_ge7": int((h >= 7).sum()),
            "n_ge8": int((h >= 8).sum()),
            "n_ge10": int((h >= 10).sum()),
        }
    q = exact_jackpot_probability(tickets)
    output = {
        "experiment": "E144",
        "as_of": AS_OF,
        "latest_draw": {
            "issue": cutoff,
            "date": report["data_date"],
            "n_history": len(data),
        },
        "target_issues": [cutoff + 1, cutoff + HORIZON],
        "scope": "Eight fixed pick-10 tickets for the next 30 draws; exploratory preferences only.",
        "seed": SEED,
        "tickets": [
            {"group": i + 1, "source": source, "numbers": nums}
            for i, (source, nums) in enumerate(zip(STREAMS, tickets))
        ],
        "source_metadata": metadata,
        "coverage": {
            "unique_numbers": 80,
            "max_pair_intersection": 0,
            "each_number_used": 1,
            "total_hits_each_draw": 20,
        },
        "probabilities_under_uniform_independent_draws": {
            "single_ticket_jackpot_one_draw": math.comb(20, 10) / math.comb(80, 10),
            "eight_tickets_jackpot_one_draw": q,
            "eight_tickets_jackpot_30_draws": -math.expm1(HORIZON * math.log1p(-q)),
            "single_ticket_exact_hits": {
                str(k): math.comb(20, k) * math.comb(60, 10 - k) / math.comb(80, 10)
                for k in range(11)
            },
            "partition_any_ge_one_draw": {
                str(k): partition_tail_probability(k) for k in range(5, 11)
            },
            "partition_any_ge_30_draws": {
                str(k): -math.expm1(
                    HORIZON * math.log1p(-partition_tail_probability(k))
                )
                for k in range(5, 11)
            },
        },
        "cost_yuan_if_2_yuan_each_ticket": 8 * HORIZON * 2,
        "recent_daily_changing_top10": {
            "dates": [recent_dates[0], recent_dates[-1]],
            "families": family_recent,
            "warning": "Descriptive, unadjusted CIs; 31 shared draws, not 248 independent observations.",
        },
        "fixed_30_draw_replay": replay,
    }
    files = [ROOT / "Data/kl8_data.csv", Path(__file__)]
    for day in sorted(set(recent_dates + [AS_OF, REPLAY_START])):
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
    (HERE / "e144_results.json").write_text(
        json.dumps(output, indent=2, ensure_ascii=False) + "\n"
    )
    pd.DataFrame(
        [
            {"group": i + 1, "source": s, "numbers": " ".join(f"{n:02d}" for n in t)}
            for i, (s, t) in enumerate(zip(STREAMS, tickets))
        ]
    ).to_csv(HERE / "tickets.csv", index=False)
    print(
        json.dumps(
            {
                k: output[k]
                for k in (
                    "latest_draw",
                    "tickets",
                    "probabilities_under_uniform_independent_draws",
                    "fixed_30_draw_replay",
                    "recent_daily_changing_top10",
                )
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
