"""E151 eight disjoint pick-10 tickets.

Preference streams -> percentile ranks -> eight camps (agglomerative on
measured stream agreement) -> Hungarian assignment of 80 slots to the 80
numbers -> consecutive-run repair -> nested pick-9/8/7 by each camp's score.

No step here changes any outcome probability except disjointness (E145 §3).
Scores decide *which* numbers a camp prefers; they do not make those numbers
more likely to be drawn.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.e151_jackpot_45plus.common import (  # noqa: E402
    HORIZON,
    K,
    N_TICKETS,
    NESTED_KS,
    PICK_K_FULL_PRIZE,
    TICKET_PRICE,
    UNIVERSE,
    max_run,
    nested_picks,
    p_at_least_once,
    p_full_hit,
    p_union_full_hit,
    ticket_shape,
)

CATEGORIES = (
    "LSTM",
    "xLSTM",
    "LSTM_Cov",
    "xLSTM_Cov",
    "NeuralForecast",
    "Sparse",
    "AutoGluon",
)
FAMILY_STREAMS = (*CATEGORIES, "Frequency_30_90_365")
NUM_COLS = [f"num_{i}" for i in range(1, 21)]
VALUE_TOLERANCE = 0.02
MAX_RUN_TARGET = 2


# --------------------------------------------------------------------------
# today's snapshot and the eight E145 preference streams
# --------------------------------------------------------------------------
def load_today_snapshot(day: str, data: pd.DataFrame, root: Path = ROOT):
    folder = root / "Forecasted" / "kl8" / day
    if not folder.is_dir():
        raise FileNotFoundError(f"missing snapshot folder for {day}: {folder}")
    report = json.loads((folder / "daily_report.json").read_text())
    snapshot = json.loads((folder / "ALL_METHODS_PREDICTIONS.json").read_text())
    if not report["date"] == snapshot["date"] == day:
        raise ValueError("snapshot/report date mismatch")
    draw_time = pd.Timestamp(day) + pd.Timedelta(hours=21, minutes=30)
    if not (
        report["generated_at"][:10] == day
        and pd.Timestamp(report["generated_at"]) < draw_time
    ):
        raise ValueError("report was not generated same-day before the draw")
    if not report["data_date"] < day:
        raise ValueError("data_date must precede the snapshot day")
    cutoff = data.loc[data.date == report["data_date"], "issue"]
    if len(cutoff) != 1 or int(cutoff.iloc[0]) != int(
        data.loc[data.date < day, "issue"].max()
    ):
        raise ValueError("data_date is not the latest draw before the snapshot day")
    ag = pd.read_csv(folder / "predictions.csv")
    if not (
        (ag.timestamp.str[:10] == day).all()
        and (pd.to_datetime(ag.timestamp) < draw_time).all()
    ):
        raise ValueError("AutoGluon rows are not same-day pre-draw")
    return snapshot, int(cutoff.iloc[0]), report


def family_stream_scores(snapshot: dict, history: pd.DataFrame, cutoff_issue: int):
    """Eight percentile-rank preference vectors over the 80 numbers (E145 port)."""
    history = history.loc[history.issue <= cutoff_issue].sort_values("issue")
    if history.empty:
        raise ValueError("empty history")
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
        vote = np.zeros(UNIVERSE)
        for pool in sorted(pools):
            if any(not 1 <= n <= UNIVERSE for n in pool):
                raise ValueError(f"{category}: number outside 1..80")
            vote[np.array(pool) - 1] += 1 / len(pool)
        vote /= len(pools)
        scores.append(rankdata(vote, method="average") / UNIVERSE)
        metadata[category] = {"rows": len(rows), "unique_pools": len(pools)}
    ranks = []
    for window in (30, 90, 365):
        values = history[NUM_COLS].tail(window).to_numpy(dtype=int)
        counts = np.bincount(values.ravel(), minlength=UNIVERSE + 1)[1:]
        ranks.append(rankdata(counts, method="average") / UNIVERSE)
    scores.append(np.mean(ranks, axis=0))
    metadata[FAMILY_STREAMS[-1]] = {
        "windows": [30, 90, 365],
        "cutoff_issue": int(history.issue.max()),
    }
    return np.array(scores), metadata


def rank_stream(values) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if values.shape != (UNIVERSE,):
        raise ValueError("a stream must score exactly 80 numbers")
    return rankdata(values, method="average") / UNIVERSE


# --------------------------------------------------------------------------
# camps: agglomerative merging on measured agreement until n_groups remain
# --------------------------------------------------------------------------
def cluster_streams(corr: np.ndarray, n_groups: int = N_TICKETS) -> list[list[int]]:
    corr = np.asarray(corr, dtype=float)
    groups = [[i] for i in range(corr.shape[0])]
    if n_groups > len(groups):
        raise ValueError("more groups than streams")
    while len(groups) > n_groups:
        best, best_key = None, None
        for a in range(len(groups)):
            for b in range(a + 1, len(groups)):
                link = float(
                    np.mean([corr[i, j] for i in groups[a] for j in groups[b]])
                )
                key = (link, -a, -b)
                if best_key is None or key > best_key:
                    best, best_key = (a, b), key
        a, b = best
        groups = (
            groups[:a]
            + [sorted(groups[a] + groups[b])]
            + groups[a + 1 : b]
            + groups[b + 1 :]
        )
    return groups


# --------------------------------------------------------------------------
# partition: Hungarian over 80 slots, then crowding repair
# --------------------------------------------------------------------------
def _penalty(tickets) -> int:
    return int(sum(max_run(t) ** 2 for t in tickets))


def _value(tickets, group_scores) -> float:
    return float(sum(group_scores[g][n - 1] for g, t in enumerate(tickets) for n in t))


def _swap(tickets, g, i, h, j):
    trial = [list(t) for t in tickets]
    trial[g][i], trial[h][j] = trial[h][j], trial[g][i]
    return trial


def _greedy_repair(tickets, group_scores, floor):
    """E145 rule: accept a swap only if crowding falls and value stays above floor."""
    current = [list(t) for t in tickets]
    moves = 0
    improved = True
    while improved:
        improved = False
        for g in range(N_TICKETS):
            for i in range(K):
                for h in range(N_TICKETS):
                    if h == g:
                        continue
                    for j in range(K):
                        trial = _swap(current, g, i, h, j)
                        if _penalty(trial) < _penalty(current) and (
                            _value(trial, group_scores) >= floor
                        ):
                            current, improved, moves = trial, True, moves + 1
                            break
                    if improved:
                        break
                if improved:
                    break
            if improved:
                continue
    return current, moves


def _targeted_repair(tickets, group_scores, floor, max_rounds=200):
    """Break any remaining run >= 3 with the cheapest admissible swap."""
    current = [list(t) for t in tickets]
    moves = 0
    for _ in range(max_rounds):
        worst = max(range(N_TICKETS), key=lambda g: (max_run(current[g]), -g))
        if max_run(current[worst]) <= MAX_RUN_TARGET:
            break
        best, best_key = None, None
        for i in range(K):
            for h in range(N_TICKETS):
                if h == worst:
                    continue
                for j in range(K):
                    trial = _swap(current, worst, i, h, j)
                    value = _value(trial, group_scores)
                    if value < floor:
                        continue
                    key = (_penalty(trial), -value)
                    if (best_key is None or key < best_key) and (
                        _penalty(trial) < _penalty(current)
                    ):
                        best, best_key = trial, key
        if best is None:
            break
        current, moves = best, moves + 1
    return current, moves


def build_partition(scores: np.ndarray, seed: int):
    """Eight disjoint pick-10 tickets tiling 01-80, preferring each camp's numbers."""
    group_scores = np.asarray(scores, dtype=float)
    if group_scores.shape != (N_TICKETS, UNIVERSE):
        raise ValueError(f"expected scores of shape ({N_TICKETS}, {UNIVERSE})")
    slot_scores = np.repeat(group_scores, K, axis=0)
    rng = np.random.default_rng(seed)
    row_order, col_order = rng.permutation(N_TICKETS * K), rng.permutation(UNIVERSE)
    rows, cols = linear_sum_assignment(-slot_scores[row_order][:, col_order])
    tickets = [[] for _ in range(N_TICKETS)]
    for row, col in zip(row_order[rows], col_order[cols]):
        tickets[int(row // K)].append(int(col + 1))
    tickets = [sorted(t) for t in tickets]
    base_value = _value(tickets, group_scores)
    floor = base_value - VALUE_TOLERANCE * base_value
    crowd_before = _penalty(tickets)
    repaired, greedy_moves = _greedy_repair(tickets, group_scores, floor)
    repaired, targeted_moves = _targeted_repair(repaired, group_scores, floor)
    repaired = [sorted(t) for t in repaired]
    if sorted(n for t in repaired for n in t) != list(range(1, UNIVERSE + 1)):
        raise AssertionError("tickets no longer tile 01-80")
    return repaired, {
        "preference_value_before": float(base_value),
        "preference_value_after": _value(repaired, group_scores),
        "preference_value_tolerance": float(VALUE_TOLERANCE * base_value),
        "crowding_penalty_before": crowd_before,
        "crowding_penalty_after": _penalty(repaired),
        "crowding_repair_moves": greedy_moves + targeted_moves,
        "max_runs_after": [max_run(t) for t in repaired],
    }


# --------------------------------------------------------------------------
# nested pick-9/8/7 and exact odds of the whole delivery
# --------------------------------------------------------------------------
def nested_for_tickets(tickets, group_scores, ks=NESTED_KS) -> list[dict]:
    return [nested_picks(t, group_scores[g], ks) for g, t in enumerate(tickets)]


def exact_odds(nested: list[dict], horizon: int = HORIZON) -> dict:
    out = {}
    for k in NESTED_KS:
        sets = [n[k] for n in nested]
        per_draw_union = p_union_full_hit(sets, k)
        out[str(k)] = {
            "single_ticket_per_draw": float(p_full_hit(k)),
            "single_ticket_one_in": round(1 / float(p_full_hit(k))),
            "n_tickets": len(sets),
            "any_ticket_per_draw": per_draw_union,
            "any_ticket_in_horizon": p_at_least_once(per_draw_union, horizon),
            "any_ticket_in_horizon_one_in": round(
                1 / p_at_least_once(per_draw_union, horizon)
            ),
            "full_hit_prize": PICK_K_FULL_PRIZE[k],
            "cost_in_horizon": len(sets) * TICKET_PRICE * horizon,
        }
    return out


def describe(tickets) -> list[dict]:
    return [ticket_shape(t) for t in tickets]
