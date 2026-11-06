#!/usr/bin/env python3
"""Find LSTM/xLSTM hidden-window hit carriers and fixed-size density pools.

This report is deliberately narrower than ``lstm_xlstm_deep_analysis.py``:

1. Which hidden sizes / windows / exact configs have been able to find
   >=8 hits in a 20-number LSTM/xLSTM prediction.
2. Which strategies keep the pool at 20 numbers while improving hit density,
   instead of widening to 25/30 numbers.

The implementation only uses existing prediction CSVs and actual draws. It does
not train models.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from typing import Callable, NamedTuple


ROOT = Path(__file__).resolve().parent.parent
FORECAST_ROOT = ROOT / "Forecasted" / "kl8"
DRAWS_PATH = ROOT / "Data" / "kl8_data.csv"

CONFIG_RE = re.compile(r"h(\d+)_w(\d+)")
NUMBER_UNIVERSE = 80


class Cfg(NamedTuple):
    family: str
    label: str
    hidden: int
    window: int


class FamilyRollup(NamedTuple):
    family_value: int
    n_days: int
    mean_max: float
    ge8_days: int
    ge8_rate: float
    ge10_days: int
    max_hit: int
    daily_max_hits: list[int]


class PoolDay(NamedTuple):
    date: str
    picked_labels: list[str]
    pool: set[int]
    hits: int


class PoolBacktest(NamedTuple):
    name: str
    n: int
    mean: float
    max_hit: int
    p_ge7: float
    p_ge8: float
    p_ge9: float
    p_ge10: float
    avg_pool_size: float
    days: list[PoolDay]


def parse_cfg(label: str) -> Cfg:
    """Parse labels like ``h256_w50`` or prefixed labels like ``L::h256_w50``."""
    raw = str(label).strip()
    family = ""
    if "::" in raw:
        family, raw = raw.split("::", 1)
        family = family.strip()
    raw = raw.strip()
    match = CONFIG_RE.fullmatch(raw)
    if not match:
        raise ValueError(f"Invalid LSTM config label: {label!r}")
    return Cfg(
        family=family,
        label=raw,
        hidden=int(match.group(1)),
        window=int(match.group(2)),
    )


def fmt_nums(nums) -> str:
    if not nums:
        return "(none)"
    return ", ".join(f"{int(n):02d}" for n in sorted(nums))


def load_actuals() -> dict[str, set[int]]:
    out: dict[str, set[int]] = {}
    with DRAWS_PATH.open(newline="") as fh:
        for row in csv.DictReader(fh):
            nums: set[int] = set()
            for i in range(1, 21):
                try:
                    nums.add(int(row[f"num_{i}"]))
                except (KeyError, TypeError, ValueError):
                    continue
            if row.get("date") and len(nums) == 20:
                out[row["date"]] = nums
    return out


def read_predictions(path: Path, *, prefix: str = "") -> dict[str, set[int]]:
    if not path.exists():
        return {}
    out: dict[str, set[int]] = {}
    with path.open(newline="") as fh:
        for row in csv.DictReader(fh):
            label = (row.get("window") or "").strip()
            try:
                cfg = parse_cfg(label)
            except ValueError:
                continue
            nums: set[int] = set()
            for i in range(1, 21):
                try:
                    n = int(row[f"num_{i}"])
                except (KeyError, TypeError, ValueError):
                    continue
                if 1 <= n <= NUMBER_UNIVERSE:
                    nums.add(n)
            if nums:
                out[f"{prefix}::{cfg.label}" if prefix else cfg.label] = nums
    return out


def load_prediction_history(
    *,
    filename: str,
    actuals: dict[str, set[int]],
    prefix: str = "",
) -> dict[str, dict[str, set[int]]]:
    history: dict[str, dict[str, set[int]]] = {}
    for date_dir in sorted(FORECAST_ROOT.iterdir()):
        if not date_dir.is_dir() or not date_dir.name.startswith("202"):
            continue
        if date_dir.name not in actuals:
            continue
        preds = read_predictions(date_dir / filename, prefix=prefix)
        if preds:
            history[date_dir.name] = preds
    return history


# ---------------------------------------------------------------------------
# E90: sparse statistical predictor signal loaders
# ---------------------------------------------------------------------------
def read_sparse_predictions(path: Path, *, prefix: str = "S") -> dict[str, set[int]]:
    """Load ``sparse_predictions.csv`` (E90) — labels are model names, not Cfg.

    Returns a dict ``{prefixed_label: set_of_top_numbers}`` keyed by sparse model
    name (e.g. ``S::Croston_classic``, ``S::NPTS``). The `S::` prefix prevents
    accidental collision with LSTM/xLSTM labels and disambiguates in joint
    histories. Returns an empty dict if the file is missing — sparse data is
    optional, walk-forward strategies must tolerate dates without it.
    """
    if not path.exists():
        return {}
    out: dict[str, set[int]] = {}
    with path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            label = (row.get("window") or "").strip()
            if not label:
                continue
            nums: set[int] = set()
            for i in range(1, 21):
                try:
                    n = int(row[f"num_{i}"])
                except (KeyError, TypeError, ValueError):
                    continue
                if 1 <= n <= NUMBER_UNIVERSE:
                    nums.add(n)
            if nums:
                out[f"{prefix}::{label}" if prefix else label] = nums
    return out


def load_sparse_history(
    actuals: dict[str, set[int]],
    *,
    prefix: str = "S",
) -> dict[str, dict[str, set[int]]]:
    """Walk historical date dirs for ``sparse_predictions.csv`` files (E90).

    Mirrors :func:`load_prediction_history` but drops Cfg parsing — sparse
    models use opaque labels like ``Croston_classic``/``NPTS``.
    """
    history: dict[str, dict[str, set[int]]] = {}
    for date_dir in sorted(FORECAST_ROOT.iterdir()):
        if not date_dir.is_dir() or not date_dir.name.startswith("202"):
            continue
        if date_dir.name not in actuals:
            continue
        preds = read_sparse_predictions(
            date_dir / "sparse_predictions.csv", prefix=prefix
        )
        if preds:
            history[date_dir.name] = preds
    return history


# ---------------------------------------------------------------------------
# E91: NeuralForecast (DeepAR Bernoulli / NHITS / PatchTST) loaders
# ---------------------------------------------------------------------------
def read_nf_predictions(path: Path, *, prefix: str = "N") -> dict[str, set[int]]:
    """Load ``nf_predictions.csv`` (E91) — labels are NF model aliases.

    Identical schema to ``read_sparse_predictions``: rows = model alias,
    cols = num_1..num_20. Returns ``{prefixed_label: set_of_top_numbers}``;
    the ``N::`` prefix prevents collision with sparse / LSTM labels.
    Empty dict on missing file — NF is optional and missing dates fall
    back to overdue in supplement strategies.
    """
    if not path.exists():
        return {}
    out: dict[str, set[int]] = {}
    with path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            label = (row.get("window") or "").strip()
            if not label:
                continue
            nums: set[int] = set()
            for i in range(1, 21):
                try:
                    n = int(row[f"num_{i}"])
                except (KeyError, TypeError, ValueError):
                    continue
                if 1 <= n <= NUMBER_UNIVERSE:
                    nums.add(n)
            if nums:
                out[f"{prefix}::{label}" if prefix else label] = nums
    return out


def load_nf_history(
    actuals: dict[str, set[int]],
    *,
    prefix: str = "N",
) -> dict[str, dict[str, set[int]]]:
    """Walk historical date dirs for ``nf_predictions.csv`` files (E91)."""
    history: dict[str, dict[str, set[int]]] = {}
    for date_dir in sorted(FORECAST_ROOT.iterdir()):
        if not date_dir.is_dir() or not date_dir.name.startswith("202"):
            continue
        if date_dir.name not in actuals:
            continue
        preds = read_nf_predictions(date_dir / "nf_predictions.csv", prefix=prefix)
        if preds:
            history[date_dir.name] = preds
    return history


# ---------------------------------------------------------------------------
# E92: continuous score loaders (nf_scores.csv / sparse_scores.csv)
# ---------------------------------------------------------------------------
def read_score_csv(path: Path) -> dict[str, dict[int, float]]:
    """Read a score CSV (nf_scores.csv or sparse_scores.csv).

    Schema: rows = model alias, columns = ``model`` + ``num_001 .. num_080``.
    Returns ``{model_alias: {number: float}}``. Empty dict if missing.
    """
    if not path.exists():
        return {}
    out: dict[str, dict[int, float]] = {}
    with path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            model = (row.get("model") or "").strip()
            if not model:
                continue
            scores: dict[int, float] = {}
            for n in range(1, NUMBER_UNIVERSE + 1):
                col = f"num_{n:03d}"
                v = row.get(col)
                if v is None or v == "":
                    continue
                try:
                    scores[n] = float(v)
                except ValueError:
                    continue
            if scores:
                out[model] = scores
    return out


def load_score_history(
    actuals: dict[str, set[int]],
    *,
    filename: str,
) -> dict[str, dict[str, dict[int, float]]]:
    """Walk historical date dirs for one of {nf_scores.csv, sparse_scores.csv}.

    Returns ``{date: {model_alias: {number: score}}}``.
    """
    history: dict[str, dict[str, dict[int, float]]] = {}
    for date_dir in sorted(FORECAST_ROOT.iterdir()):
        if not date_dir.is_dir() or not date_dir.name.startswith("202"):
            continue
        if date_dir.name not in actuals:
            continue
        scores = read_score_csv(date_dir / filename)
        if scores:
            history[date_dir.name] = scores
    return history


def _z_normalize(scores: dict[int, float]) -> dict[int, float]:
    """Standard-score a per-number signal so heterogeneous sources can be summed.

    Numbers with no entry stay at 0.0 (post-z-norm). Constant or empty scores
    return all zeros — they contribute no ranking signal.
    """
    if not scores:
        return {n: 0.0 for n in range(1, NUMBER_UNIVERSE + 1)}
    vals = list(scores.values())
    mean_v = sum(vals) / len(vals)
    var = sum((v - mean_v) ** 2 for v in vals) / len(vals)
    std = var**0.5
    if std < 1e-9:
        return {n: 0.0 for n in range(1, NUMBER_UNIVERSE + 1)}
    return {
        n: (scores.get(n, mean_v) - mean_v) / std for n in range(1, NUMBER_UNIVERSE + 1)
    }


# ---------------------------------------------------------------------------
# E93: recency-winner config picker
# ---------------------------------------------------------------------------
# Motivation: 2026-05-02 review showed the SOTA meta-selectors all hit only 4/20
# (20%) while several individual LSTM configs hit 9/20 (45%). The meta-selectors
# pick a *pool* by recent ge8 rate; they do NOT directly pick *configs* by
# recent raw-hit rate.
#
# `walk_forward_recency_winner_pool` operates one level lower: per date,
# rank LSTM configs by their *raw* hit count over the last `lookback` days,
# pick the top `config_top_k`, and union/vote-merge their predictions into a
# `pool_size` set. Tests whether single-day winning configs persist enough
# to be worth picking by short-horizon recency.
def walk_forward_recency_winner_pool(
    history: dict[str, dict[str, set[int]]],
    actuals: dict[str, set[int]],
    *,
    config_top_k: int,
    lookback: int,
    pool_size: int = 20,
    predicate: Callable[[Cfg], bool] | None = None,
    min_history_days: int = 5,
    name: str,
) -> PoolBacktest:
    """Pick top-K LSTM configs by mean hits over last `lookback` days, vote→ pool.

    Walk-forward strict: for date d, look only at dates strictly < d.
    Optional `predicate` restricts the candidate config space (e.g. SOTA
    family h256/512/1024 × w10/15/40/50). Without a predicate every config
    in `history` is eligible.

    The vote merge sums each picked config's top-20 picks; the top
    `pool_size` by vote count form the final pool. Falls back to
    `build_vote_pool(today, all)` when no past data exists yet.
    """
    days: list[PoolDay] = []
    dates = sorted(history)
    for idx, date in enumerate(dates):
        if idx < min_history_days or date not in actuals:
            continue
        prior_dates = [d for d in dates if d < date][-lookback:]
        # Per-config running mean of recent hits.
        sum_hits: dict[str, int] = {}
        n_seen: dict[str, int] = {}
        for d in prior_dates:
            actual_d = actuals.get(d)
            if not actual_d:
                continue
            for label, nums in history.get(d, {}).items():
                if predicate is not None:
                    try:
                        cfg = parse_cfg(label)
                    except ValueError:
                        continue
                    if not predicate(cfg):
                        continue
                sum_hits[label] = sum_hits.get(label, 0) + len(nums & actual_d)
                n_seen[label] = n_seen.get(label, 0) + 1
        # Rank candidates that ALSO appear in today's predictions.
        today_preds = history.get(date, {})
        if not today_preds:
            continue
        scored: list[tuple[float, int, str]] = []
        for label, hit_sum in sum_hits.items():
            if label not in today_preds:
                continue
            n = n_seen.get(label, 0)
            if n == 0:
                continue
            mean_hit = hit_sum / n
            scored.append((mean_hit, n, label))
        scored.sort(key=lambda row: (-row[0], -row[1], row[2]))
        picked_labels = [row[2] for row in scored[:config_top_k]]
        if not picked_labels:
            # Cold start: pick any predicate-matching label
            picked_labels = sorted(today_preds)[:config_top_k]
        pool = build_vote_pool(today_preds, picked_labels, pool_size=pool_size)
        days.append(
            PoolDay(
                date=date,
                picked_labels=picked_labels,
                pool=pool,
                hits=len(pool & actuals[date]),
            )
        )
    return summarize_days(name, days)


# ---------------------------------------------------------------------------
# E94: cross-strategy multi-pool aggregation (majority / union / threshold-K)
# ---------------------------------------------------------------------------
# Motivation: 2026-05-02 review showed every individual SOTA pool hit at most
# 9/20 yesterday. Their UNION across 7 distinct strategies (E72/E77/E78/E79/
# E88/E92/E93) had 16/50 hits — but at random size=50 that yields P(>=10)
# ~91% naturally so it's not a real lift. The MAJORITY rule (numbers in
# >= K of M pools) gives a stronger signal-to-noise pool size 25-30.
#
# `walk_forward_multi_pool_majority` aggregates several `PoolBacktest`
# day-records by majority vote at threshold `min_pools`. Returns its own
# `PoolBacktest`. Walk-forward strict.
def walk_forward_multi_pool_majority(
    pool_results: list,  # list[PoolBacktest], typed loosely to avoid forward ref
    actuals: dict[str, set[int]],
    *,
    min_pools: int,
    pool_size_cap: int | None = None,
    name: str,
) -> PoolBacktest:
    """Aggregate ``len(pool_results)`` strategies via majority vote.

    For each common date d, collect each constituent's day pool. A number
    enters the new pool iff it appears in ``>= min_pools`` constituents.
    Optional ``pool_size_cap`` truncates by vote rank if too many qualify.
    """
    days: list[PoolDay] = []
    # Build {date: [pool_set]} across constituents.
    by_date: dict[str, list[set[int]]] = {}
    pool_labels: list[str] = []
    for res in pool_results:
        pool_labels.append(res.name)
        for day in res.days:
            by_date.setdefault(day.date, []).append(set(day.pool))
    n_constituents = len(pool_results)
    for date in sorted(by_date):
        pools = by_date[date]
        if len(pools) < n_constituents:
            # only count days where every constituent has a record
            continue
        if date not in actuals:
            continue
        votes: Counter = Counter()
        for p in pools:
            votes.update(p)
        qualifying = [n for n, c in votes.items() if c >= min_pools]
        if pool_size_cap is not None and len(qualifying) > pool_size_cap:
            qualifying = sorted(qualifying, key=lambda n: (-votes[n], n))[
                :pool_size_cap
            ]
        elif pool_size_cap is None:
            qualifying.sort()
        new_pool = set(qualifying)
        days.append(
            PoolDay(
                date=date,
                picked_labels=pool_labels,
                pool=new_pool,
                hits=len(new_pool & actuals[date]),
            )
        )
    return summarize_days(name, days)


def walk_forward_meta_of_strategies_pool(
    pool_results: list,
    actuals: dict[str, set[int]],
    *,
    history_window: int = 7,
    scoring: str = "mean",  # 'mean' | 'p_ge8' | 'p_ge10'
    fallback_idx: int = 0,
    name: str,
) -> PoolBacktest:
    """E94: meta-of-strategies — for each date, pick the constituent that has
    the highest recent ``scoring`` over its last ``history_window`` days,
    and emit its day-of pool as the meta pool.

    Picks at the constituent-strategy level (not config level like E93,
    not pool level like E83). Walk-forward strict.
    """
    if not pool_results:
        return summarize_days(name, [])
    # Build {strategy_idx: {date: PoolDay}}
    by_strategy: list[dict[str, PoolDay]] = []
    for res in pool_results:
        by_strategy.append({day.date: day for day in res.days})
    # Common dates ordered.
    common_dates = (
        sorted(set.intersection(*[set(s.keys()) for s in by_strategy]))
        if by_strategy
        else []
    )
    days: list[PoolDay] = []
    for idx, date in enumerate(common_dates):
        if date not in actuals:
            continue
        # Score each constituent over its last `history_window` days strictly < date.
        prior_dates = common_dates[max(0, idx - history_window) : idx]
        if not prior_dates:
            picked_idx = fallback_idx
        else:
            scores: list[tuple[float, int]] = []
            for s_idx, s_days in enumerate(by_strategy):
                hits_seq = [s_days[d].hits for d in prior_dates if d in s_days]
                if not hits_seq:
                    continue
                if scoring == "mean":
                    score = sum(hits_seq) / len(hits_seq)
                elif scoring == "p_ge8":
                    score = sum(1 for h in hits_seq if h >= 8) / len(hits_seq)
                elif scoring == "p_ge10":
                    score = sum(1 for h in hits_seq if h >= 10) / len(hits_seq)
                else:
                    raise ValueError(f"Unknown scoring: {scoring}")
                scores.append((score, s_idx))
            if not scores:
                picked_idx = fallback_idx
            else:
                scores.sort(key=lambda row: (-row[0], row[1]))
                picked_idx = scores[0][1]
        chosen_day = by_strategy[picked_idx].get(date)
        if not chosen_day:
            continue
        days.append(
            PoolDay(
                date=date,
                picked_labels=[pool_results[picked_idx].name],
                pool=set(chosen_day.pool),
                hits=len(set(chosen_day.pool) & actuals[date]),
            )
        )
    return summarize_days(name, days)


def walk_forward_score_blend_pool(
    lstm_history: dict[str, dict[str, set[int]]],
    nf_score_history: dict[str, dict[str, dict[int, float]]],
    sparse_score_history: dict[str, dict[str, dict[int, float]]],
    ag_history: dict[str, dict[int, float]],
    actuals: dict[str, set[int]],
    *,
    predicate: Callable[[Cfg], bool],
    pool_size: int,
    w_lstm_sel: float,
    w_nhits: float,
    w_patchtst: float,
    w_npts: float,
    w_ag: float,
    persistence_penalty: float = 1.0,
    blacklist_size: int = 0,
    edge_lookback: int = 60,
    baseline_rate: float = 0.25,
    min_history_days: int = 5,
    name: str,
) -> PoolBacktest:
    """E92: continuous-score blend across LSTM-sel-staple + NHITS + PatchTST + NPTS + AG.

    Each source contributes a z-normalised per-number score; the weighted
    sum ranks all 80 numbers and the top-K builds the pool.

    Scores come from existing artifacts:
      * LSTM sel-staple: built on the fly from `lstm_history` + persistence
        like other E80+ pools (selectivity × staple penalty).
      * NHITS / PatchTST: rows of `nf_scores.csv`.
      * NPTS: row of `sparse_scores.csv`.
      * AG rate: per-number rate from `predictions.csv` (ag_history).

    Continuous-score blending is structurally different from vote-supplement
    fusion (E91 `walk_forward_nf_supplement_pool`) because every signal
    contributes to the ranking of every number simultaneously, not just to
    a tail-pad slot.

    Walk-forward: every score is computed from data strictly prior to the
    test date (LSTM persistence/edge use earlier draws; NF/NPTS/AG read the
    artifact saved on that exact date, which itself was generated with
    `--cutoff` to enforce no-leakage).
    """
    days: list[PoolDay] = []
    for idx, date in enumerate(sorted(lstm_history)):
        if idx < min_history_days or date not in actuals:
            continue
        preds = lstm_history[date]
        labels = sorted(label for label in preds if _label_predicate(label, predicate))
        if not labels:
            continue
        # ---- LSTM selectivity-staple ----
        n_l_sota = len(labels)
        n_l_all = len(preds)
        sota_v: Counter = Counter()
        all_v: Counter = Counter()
        for lab in labels:
            sota_v.update(preds[lab])
        for lab in preds:
            all_v.update(preds[lab])
        persistence = _compute_prediction_persistence(
            lstm_history,
            before_date=date,
            baseline_rate=baseline_rate,
        )
        lstm_sel_raw = {
            n: (
                (sota_v[n] / n_l_sota)
                * (1.0 - all_v[n] / n_l_all)
                * _staple_penalty_factor(
                    persistence[n],
                    penalty=persistence_penalty,
                    baseline_rate=baseline_rate,
                )
            )
            for n in range(1, NUMBER_UNIVERSE + 1)
        }
        # Optional E80 negative-edge blacklist
        if blacklist_size > 0:
            neg_edge = _compute_negative_edge_score(
                lstm_history,
                actuals,
                before_date=date,
                lookback_draws=edge_lookback,
                baseline_rate=baseline_rate,
            )
            blacklist = set(
                sorted(neg_edge, key=lambda n: (-neg_edge[n], n))[:blacklist_size]
            )
        else:
            blacklist = set()

        lstm_z = _z_normalize(lstm_sel_raw)

        # ---- NF NHITS / PatchTST ----
        # E152: NHITS is no longer trained (structural echo); only 17 historic
        # days have a row. An absent row z-normalises to zeros, so w_nhits adds
        # nothing, which is what these blends have effectively done all along.
        nf_today = nf_score_history.get(date, {})
        nhits_z = _z_normalize(
            next((s for k, s in nf_today.items() if "NHITS" in k), {})
        )
        patchtst_z = _z_normalize(
            next((s for k, s in nf_today.items() if "PatchTST" in k), {})
        )
        # ---- Sparse NPTS ----
        sparse_today = sparse_score_history.get(date, {})
        npts_z = _z_normalize(
            next((s for k, s in sparse_today.items() if "NPTS" in k), {})
        )
        # ---- AG rate ----
        ag_today = ag_history.get(date, {})
        ag_z = _z_normalize(ag_today)

        total = {
            n: (
                w_lstm_sel * lstm_z[n]
                + w_nhits * nhits_z[n]
                + w_patchtst * patchtst_z[n]
                + w_npts * npts_z[n]
                + w_ag * ag_z[n]
            )
            for n in range(1, NUMBER_UNIVERSE + 1)
            if n not in blacklist
        }
        ordered = sorted(total, key=lambda n: (-total[n], n))
        pool = set(ordered[:pool_size])
        days.append(
            PoolDay(
                date=date,
                picked_labels=labels,
                pool=pool,
                hits=len(pool & actuals[date]),
            )
        )
    return summarize_days(name, days)


def _load_ag_rate(date_dir: Path) -> dict[int, float]:
    """Load predictions.csv for one date, return per-number AG consensus rate.

    Rate = fraction of 90 rows (9 models × 10 quantiles) containing number n.
    Returns empty dict if file missing or unreadable.
    """
    ag_path = date_dir / "predictions.csv"
    if not ag_path.exists():
        return {}
    rows: list[set[int]] = []
    with ag_path.open(encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            nums: set[int] = set()
            for i in range(1, 21):
                v = row.get(f"number_{i}", "").strip()
                if v.isdigit():
                    nums.add(int(v))
            if nums:
                rows.append(nums)
    if not rows:
        return {}
    n_rows = len(rows)
    votes: Counter[int] = Counter()
    for nums in rows:
        votes.update(nums)
    return {n: votes[n] / n_rows for n in range(1, NUMBER_UNIVERSE + 1)}


def load_ag_history(actuals: dict[str, set[int]]) -> dict[str, dict[int, float]]:
    """Load AG predictions.csv for all historical dates with known actuals."""
    history: dict[str, dict[int, float]] = {}
    for date_dir in sorted(FORECAST_ROOT.iterdir()):
        if not date_dir.is_dir() or not date_dir.name.startswith("202"):
            continue
        if date_dir.name not in actuals:
            continue
        ag_rate = _load_ag_rate(date_dir)
        if ag_rate:
            history[date_dir.name] = ag_rate
    return history


def merge_histories(
    *histories: dict[str, dict[str, set[int]]],
) -> dict[str, dict[str, set[int]]]:
    merged: dict[str, dict[str, set[int]]] = {}
    for history in histories:
        for date, preds in history.items():
            merged.setdefault(date, {}).update(preds)
    return {date: preds for date, preds in sorted(merged.items()) if preds}


def build_day_summary(
    actuals: dict[str, set[int]],
    lstm_history: dict[str, dict[str, set[int]]],
    xlstm_history: dict[str, dict[str, set[int]]],
) -> dict[str, dict]:
    dates = sorted(set(lstm_history) | set(xlstm_history))
    summary: dict[str, dict] = {}
    for date in dates:
        actual = actuals.get(date)
        if not actual:
            continue
        lstm = [
            {"config": label, "hits": len(nums & actual)}
            for label, nums in sorted(lstm_history.get(date, {}).items())
        ]
        xlstm = [
            {"config": label, "hits": len(nums & actual)}
            for label, nums in sorted(xlstm_history.get(date, {}).items())
        ]
        summary[date] = {
            "date": date,
            "lstm": lstm,
            "xlstm": xlstm,
            "has_xlstm": bool(xlstm),
            "lstm_max": max((int(row["hits"]) for row in lstm), default=0),
            "xlstm_max": max((int(row["hits"]) for row in xlstm), default=0)
            if xlstm
            else None,
        }
    return summary


def family_rollup(
    day_summary: dict,
    *,
    key: str,
    dimension: str,
    before_date: str | None = None,
) -> list[FamilyRollup]:
    if dimension not in {"hidden", "window"}:
        raise ValueError("dimension must be 'hidden' or 'window'")
    per_family: dict[int, list[int]] = defaultdict(list)
    for date in sorted(day_summary):
        if before_date is not None and date >= before_date:
            continue
        by_family: dict[int, list[int]] = defaultdict(list)
        for item in day_summary[date].get(key, []):
            try:
                cfg = parse_cfg(str(item["config"]))
                hit = int(item["hits"])
            except (KeyError, TypeError, ValueError):
                continue
            fam = cfg.hidden if dimension == "hidden" else cfg.window
            by_family[fam].append(hit)
        for fam, hits in by_family.items():
            per_family[fam].append(max(hits))

    rows: list[FamilyRollup] = []
    for fam, hits in sorted(per_family.items()):
        if not hits:
            continue
        n = len(hits)
        ge8 = sum(1 for h in hits if h >= 8)
        ge10 = sum(1 for h in hits if h >= 10)
        rows.append(
            FamilyRollup(
                family_value=fam,
                n_days=n,
                mean_max=round(mean(hits), 3),
                ge8_days=ge8,
                ge8_rate=round(ge8 / n, 4),
                ge10_days=ge10,
                max_hit=max(hits),
                daily_max_hits=list(hits),
            )
        )
    return rows


def config_stats(
    day_summary: dict,
    *,
    key: str,
    before_date: str | None = None,
) -> dict[str, dict]:
    per_config: dict[str, list[int]] = defaultdict(list)
    for date in sorted(day_summary):
        if before_date is not None and date >= before_date:
            continue
        for item in day_summary[date].get(key, []):
            try:
                label = parse_cfg(str(item["config"])).label
                per_config[label].append(int(item["hits"]))
            except (KeyError, TypeError, ValueError):
                continue
    out: dict[str, dict] = {}
    for label, hits in per_config.items():
        n = len(hits)
        out[label] = {
            "n": n,
            "mean": round(mean(hits), 3),
            "max": max(hits),
            "ge7": sum(1 for h in hits if h >= 7),
            "ge8": sum(1 for h in hits if h >= 8),
            "ge8_rate": round(sum(1 for h in hits if h >= 8) / n, 4),
            "ge9": sum(1 for h in hits if h >= 9),
            "ge10": sum(1 for h in hits if h >= 10),
        }
    return out


def _prior_label_scores(
    history: dict[str, dict[str, set[int]]],
    actuals: dict[str, set[int]],
    *,
    before_date: str,
    available_labels: set[str],
    min_label_history: int,
) -> list[tuple[float, float, int, str]]:
    hits_by_label: dict[str, list[int]] = defaultdict(list)
    for date in sorted(history):
        if date >= before_date:
            continue
        actual = actuals.get(date)
        if not actual:
            continue
        for label, nums in history[date].items():
            hits_by_label[label].append(len(nums & actual))

    scored: list[tuple[float, float, int, str]] = []
    for label, hits in hits_by_label.items():
        if label not in available_labels or len(hits) < min_label_history:
            continue
        ge8_rate = sum(1 for h in hits if h >= 8) / len(hits)
        scored.append((ge8_rate, mean(hits), len(hits), label))
    scored.sort(key=lambda row: (-row[0], -row[1], -row[2], row[3]))
    return scored


def build_vote_pool(
    preds: dict[str, set[int]],
    labels: list[str],
    *,
    pool_size: int = 20,
    fallback_preds: dict[str, set[int]] | None = None,
) -> set[int]:
    """Build an exact-size vote pool from selected labels, padding from all preds."""
    fallback_preds = fallback_preds or preds
    selected_votes: Counter = Counter()
    all_votes: Counter = Counter()
    for label, nums in fallback_preds.items():
        all_votes.update(nums)
        if label in labels:
            selected_votes.update(nums)

    ordered = sorted(
        set(selected_votes) | set(all_votes),
        key=lambda n: (-selected_votes[n], -all_votes[n], n),
    )
    return set(ordered[:pool_size])


def build_vote_pool_ordered(
    preds: dict[str, set[int]],
    labels: list[str],
    *,
    pool_size: int = 20,
) -> tuple[list[int], list[int]]:
    """Return (top_nums, ranked_all) — top_nums is the pool, ranked_all is full vote order."""
    selected_votes: Counter = Counter()
    all_votes: Counter = Counter()
    for label, nums in preds.items():
        all_votes.update(nums)
        if label in labels:
            selected_votes.update(nums)
    ordered = sorted(
        set(selected_votes) | set(all_votes),
        key=lambda n: (-selected_votes[n], -all_votes[n], n),
    )
    return ordered[:pool_size], ordered


ZONE_BOUNDS: tuple[tuple[int, int], ...] = (
    (1, 10),
    (11, 20),
    (21, 30),
    (31, 40),
    (41, 50),
    (51, 60),
    (61, 70),
    (71, 80),
)


def _zone_of(num: int) -> int:
    for idx, (lo, hi) in enumerate(ZONE_BOUNDS):
        if lo <= num <= hi:
            return idx
    return -1


def zone_rebalance_pool_set(
    pool: set[int],
    votes: Counter,
    *,
    min_target: int = 2,
    max_target: int = 4,
) -> set[int]:
    """E88: keep size constant, but bring per-zone count into ``[min_target, max_target]``.

    Greedy: while any zone exceeds ``max_target`` AND any zone is below ``min_target``,
    swap the lowest-vote member of an over-zone for the highest-vote external candidate
    in an under-zone. Permutation null tests show vote direction matters; anti-vote
    rebalance is negative. Empirically nudges mean +0.03..+0.09 and roughly doubles
    P(>=10) at near-zero P(>=8) cost across meta SOTA tracks.
    """
    new_pool = set(pool)
    candidates = set(votes) | new_pool
    for _ in range(20):
        zc = Counter(_zone_of(n) for n in new_pool)
        over = [i for i in range(8) if zc[i] > max_target]
        under = [i for i in range(8) if zc[i] < min_target]
        if not over or not under:
            break
        thin_zone = over[0]
        fill_zone = under[0]
        thin_candidates = sorted(
            (n for n in new_pool if _zone_of(n) == thin_zone),
            key=lambda n: (votes.get(n, 0), n),
        )
        fill_candidates = sorted(
            (
                n
                for n in candidates
                if _zone_of(n) == fill_zone
                and n not in new_pool
                and votes.get(n, 0) > 0
            ),
            key=lambda n: (-votes.get(n, 0), n),
        )
        if not thin_candidates or not fill_candidates:
            break
        new_pool.discard(thin_candidates[0])
        new_pool.add(fill_candidates[0])
    return new_pool


def _votes_for_date(
    date: str,
    *histories: dict[str, dict[str, set[int]]],
) -> Counter:
    counts: Counter = Counter()
    for hist in histories:
        day_preds = hist.get(date) or {}
        for nums in day_preds.values():
            counts.update(nums)
    return counts


def zone_rebalance_pool(
    base: PoolBacktest,
    histories: list[dict[str, dict[str, set[int]]]],
    actuals: dict[str, set[int]],
    *,
    name: str,
    min_target: int = 2,
    max_target: int = 4,
) -> PoolBacktest:
    """Wrap a base pool backtest with zone rebalance per day.

    Re-uses the daily prediction vote tally (LSTM + xLSTM by default) as the
    score that decides which member of an over-zone to drop and which external
    number to insert. Strict walk-forward — only same-day predictions are used.
    """
    new_days: list[PoolDay] = []
    for day in base.days:
        votes = _votes_for_date(day.date, *histories)
        rebalanced = zone_rebalance_pool_set(
            day.pool,
            votes,
            min_target=min_target,
            max_target=max_target,
        )
        actual = actuals.get(day.date, set())
        new_days.append(
            PoolDay(
                date=day.date,
                picked_labels=list(day.picked_labels)
                + [f"zone_rebal[{min_target},{max_target}]"],
                pool=rebalanced,
                hits=len(rebalanced & actual),
            )
        )
    return summarize_days(name, new_days)


def summarize_days(name: str, days: list[PoolDay]) -> PoolBacktest:
    if not days:
        return PoolBacktest(name, 0, 0.0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, [])
    hits = [d.hits for d in days]
    sizes = [len(d.pool) for d in days]
    n = len(hits)
    return PoolBacktest(
        name=name,
        n=n,
        mean=round(mean(hits), 3),
        max_hit=max(hits),
        p_ge7=round(sum(1 for h in hits if h >= 7) / n, 4),
        p_ge8=round(sum(1 for h in hits if h >= 8) / n, 4),
        p_ge9=round(sum(1 for h in hits if h >= 9) / n, 4),
        p_ge10=round(sum(1 for h in hits if h >= 10) / n, 4),
        avg_pool_size=round(mean(sizes), 2),
        days=days,
    )


def walk_forward_topk_vote_pool(
    history: dict[str, dict[str, set[int]]],
    actuals: dict[str, set[int]],
    *,
    top_k: int,
    pool_size: int = 20,
    min_history_days: int = 5,
    min_label_history: int | None = None,
    name: str | None = None,
) -> PoolBacktest:
    """Walk-forward: select top-K configs by past ge8 rate, then vote into 20 nums."""
    min_label_history = (
        min_label_history if min_label_history is not None else min_history_days
    )
    days: list[PoolDay] = []
    dates = sorted(history)
    for idx, date in enumerate(dates):
        if idx < min_history_days or date not in actuals:
            continue
        preds = history[date]
        scored = _prior_label_scores(
            history,
            actuals,
            before_date=date,
            available_labels=set(preds),
            min_label_history=min_label_history,
        )
        labels = [row[3] for row in scored[:top_k]]
        if not labels:
            continue
        pool = build_vote_pool(preds, labels, pool_size=pool_size)
        days.append(
            PoolDay(
                date=date,
                picked_labels=labels,
                pool=pool,
                hits=len(pool & actuals[date]),
            )
        )
    return summarize_days(name or f"top{top_k}_vote{pool_size}", days)


def walk_forward_filter_vote_pool(
    history: dict[str, dict[str, set[int]]],
    actuals: dict[str, set[int]],
    *,
    predicate: Callable[[Cfg], bool],
    pool_size: int = 20,
    min_history_days: int = 5,
    name: str,
) -> PoolBacktest:
    """Walk-forward fixed family filter: use today's matching labels and vote to N."""
    days: list[PoolDay] = []
    for idx, date in enumerate(sorted(history)):
        if idx < min_history_days or date not in actuals:
            continue
        preds = history[date]
        labels: list[str] = []
        for label in preds:
            try:
                if predicate(parse_cfg(label)):
                    labels.append(label)
            except ValueError:
                continue
        if not labels:
            continue
        pool = build_vote_pool(preds, sorted(labels), pool_size=pool_size)
        days.append(
            PoolDay(
                date=date,
                picked_labels=sorted(labels),
                pool=pool,
                hits=len(pool & actuals[date]),
            )
        )
    return summarize_days(name, days)


def _compute_precision_weights(
    history: dict[str, dict[str, set[int]]],
    actuals: dict[str, set[int]],
    *,
    before_date: str,
    min_days: int = 5,
    shrink_alpha: float = 0.7,
) -> dict[int, float]:
    """Per-number precision weight: empirical hit rate when predicted by any LSTM config.

    Shrunk toward 0.25 (random baseline) to reduce noise from small samples.
    shrink_alpha=1.0 → pure empirical; shrink_alpha=0.0 → always 0.25.
    """
    num_predicted: Counter = Counter()
    num_hit: Counter = Counter()
    for date in sorted(history):
        if date >= before_date:
            continue
        actual = actuals.get(date)
        if not actual:
            continue
        predicted_today: set[int] = set()
        for nums in history[date].values():
            predicted_today |= nums
        for n in predicted_today:
            num_predicted[n] += 1
            if n in actual:
                num_hit[n] += 1
    weights: dict[int, float] = {}
    for n in range(1, NUMBER_UNIVERSE + 1):
        pd = num_predicted[n]
        if pd < min_days:
            weights[n] = 0.25
        else:
            observed = num_hit[n] / pd
            weights[n] = shrink_alpha * observed + (1.0 - shrink_alpha) * 0.25
    return weights


def _compute_cold_numbers(
    actuals: dict[str, set[int]],
    *,
    before_date: str,
    window: int = 30,
) -> list[int]:
    """Numbers 1-80 sorted ascending by frequency in last `window` draws before date."""
    dated = sorted(d for d in actuals if d < before_date)[-window:]
    counts: Counter = Counter()
    for d in dated:
        counts.update(actuals[d])
    return sorted(range(1, NUMBER_UNIVERSE + 1), key=lambda n: (counts.get(n, 0), n))


def _compute_overdue_numbers(
    actuals: dict[str, set[int]],
    *,
    before_date: str,
) -> list[int]:
    """Numbers 1-80 sorted by index of last appearance (most overdue first, unseen = most overdue)."""
    dated = sorted(d for d in actuals if d < before_date)
    last_seen: dict[int, int] = {}
    for i, d in enumerate(dated):
        for n in actuals[d]:
            last_seen[n] = i
    return sorted(
        range(1, NUMBER_UNIVERSE + 1), key=lambda n: (last_seen.get(n, -1), n)
    )


def _compute_prediction_persistence(
    history: dict[str, dict[str, set[int]]],
    *,
    before_date: str,
    baseline_rate: float = 0.25,
) -> dict[int, float]:
    """Per-number prior prediction rate across config rows before ``before_date``.

    This measures cross-day staple behavior: a number predicted by many configs on
    many prior days has high persistence even before looking at today's votes.
    """
    counts: Counter[int] = Counter()
    total_config_rows = 0
    for date in sorted(history):
        if date >= before_date:
            continue
        preds = history[date]
        total_config_rows += len(preds)
        for nums in preds.values():
            counts.update(nums)
    if total_config_rows == 0:
        return {n: baseline_rate for n in range(1, NUMBER_UNIVERSE + 1)}
    return {n: counts[n] / total_config_rows for n in range(1, NUMBER_UNIVERSE + 1)}


def _staple_penalty_factor(
    persistence_rate: float,
    *,
    penalty: float,
    baseline_rate: float = 0.25,
) -> float:
    """Return a neutral-or-downward factor for cross-day prediction staples."""
    if penalty <= 0:
        return 1.0
    persisted = max(persistence_rate, baseline_rate)
    denominator = max(1.0 - baseline_rate, 1e-9)
    return ((1.0 - persisted) / denominator) ** penalty


def _label_predicate(label: str, predicate: Callable[[Cfg], bool]) -> bool:
    try:
        return predicate(parse_cfg(label))
    except ValueError:
        return False


def _compute_freq_lift(
    actuals: dict[str, set[int]],
    *,
    before_date: str,
) -> dict[int, float]:
    """Global historical frequency lift for each number 1-80.

    lift(n) = observed_count / expected_count, where expected = n_draws * 20/80.
    Uses ALL draws before `before_date` (including pre-LSTM history).
    Random baseline = 1.0.
    """
    dated = sorted(d for d in actuals if d < before_date)
    n_draws = len(dated)
    if n_draws == 0:
        return {n: 1.0 for n in range(1, NUMBER_UNIVERSE + 1)}
    counts: Counter[int] = Counter()
    for d in dated:
        counts.update(actuals[d])
    expected = n_draws * 20 / NUMBER_UNIVERSE
    return {n: counts.get(n, 0) / expected for n in range(1, NUMBER_UNIVERSE + 1)}


def walk_forward_topk_recent_vote_pool(
    history: dict[str, dict[str, set[int]]],
    actuals: dict[str, set[int]],
    *,
    top_k: int,
    lookback: int,
    pool_size: int = 20,
    min_history_days: int = 5,
    name: str | None = None,
) -> PoolBacktest:
    """Walk-forward top-K vote pool using only the most recent `lookback` days for config scoring."""
    days: list[PoolDay] = []
    dates = sorted(history)
    for idx, date in enumerate(dates):
        if idx < min_history_days or date not in actuals:
            continue
        preds = history[date]
        prior_dates = [d for d in dates if d < date][-lookback:]
        hits_by_label: dict[str, list[int]] = defaultdict(list)
        for d in prior_dates:
            actual = actuals.get(d)
            if not actual:
                continue
            for label, nums in history.get(d, {}).items():
                hits_by_label[label].append(len(nums & actual))
        scored: list[tuple[float, float, int, str]] = []
        for label, hits in hits_by_label.items():
            if label not in preds or not hits:
                continue
            ge8_rate = sum(1 for h in hits if h >= 8) / len(hits)
            scored.append((ge8_rate, mean(hits), len(hits), label))
        scored.sort(key=lambda row: (-row[0], -row[1], -row[2], row[3]))
        labels = [row[3] for row in scored[:top_k]]
        if not labels:
            continue
        pool = build_vote_pool(preds, labels, pool_size=pool_size)
        days.append(
            PoolDay(
                date=date,
                picked_labels=labels,
                pool=pool,
                hits=len(pool & actuals[date]),
            )
        )
    return summarize_days(name or f"top{top_k}_recent{lookback}_vote{pool_size}", days)


def walk_forward_cold_supplement_pool(
    history: dict[str, dict[str, set[int]]],
    actuals: dict[str, set[int]],
    *,
    predicate: Callable[[Cfg], bool],
    core_size: int = 15,
    cold_window: int = 30,
    pool_size: int = 20,
    min_history_days: int = 5,
    name: str,
) -> PoolBacktest:
    """LSTM dense core (top core_size from matching configs) + cold supplement (coldest-first) to reach pool_size."""
    days: list[PoolDay] = []
    for idx, date in enumerate(sorted(history)):
        if idx < min_history_days or date not in actuals:
            continue
        preds = history[date]
        labels = sorted(label for label in preds if _label_predicate(label, predicate))
        if not labels:
            continue
        core = build_vote_pool(preds, labels, pool_size=core_size)
        cold_n = pool_size - len(
            core
        )  # recomputed after core build to handle underfill
        cold_sorted = _compute_cold_numbers(
            actuals, before_date=date, window=cold_window
        )
        supplement: list[int] = []
        for n in cold_sorted:
            if len(supplement) >= cold_n:
                break
            if n not in core:
                supplement.append(n)
        pool = core | set(supplement)
        days.append(
            PoolDay(
                date=date,
                picked_labels=labels,
                pool=pool,
                hits=len(pool & actuals[date]),
            )
        )
    return summarize_days(name, days)


def walk_forward_overdue_supplement_pool(
    history: dict[str, dict[str, set[int]]],
    actuals: dict[str, set[int]],
    *,
    predicate: Callable[[Cfg], bool],
    core_size: int = 15,
    pool_size: int = 20,
    min_history_days: int = 5,
    name: str,
) -> PoolBacktest:
    """LSTM core (matching configs) + most-overdue supplement (numbers absent longest)."""
    days: list[PoolDay] = []
    for idx, date in enumerate(sorted(history)):
        if idx < min_history_days or date not in actuals:
            continue
        preds = history[date]
        labels = sorted(label for label in preds if _label_predicate(label, predicate))
        if not labels:
            continue
        core = build_vote_pool(preds, labels, pool_size=core_size)
        overdue_sorted = _compute_overdue_numbers(actuals, before_date=date)
        supplement: list[int] = []
        for n in overdue_sorted:
            if len(supplement) >= pool_size - len(core):
                break
            if n not in core:
                supplement.append(n)
        pool = core | set(supplement)
        days.append(
            PoolDay(
                date=date,
                picked_labels=labels,
                pool=pool,
                hits=len(pool & actuals[date]),
            )
        )
    return summarize_days(name, days)


# ---------------------------------------------------------------------------
# E90: sparse statistical predictor pool builders
# ---------------------------------------------------------------------------
def walk_forward_sparse_only_pool(
    sparse_history: dict[str, dict[str, set[int]]],
    actuals: dict[str, set[int]],
    *,
    pool_size: int = 25,
    label_filter: tuple[str, ...] | None = None,
    min_history_days: int = 1,
    name: str,
) -> PoolBacktest:
    """Vote pool from sparse models only (E90 — Croston/ADIDA/IMAPA/NPTS family).

    No prior-history scoring (sparse stat models do not have a rich enough
    grid for top-K selection). Every model gets one vote per number it picks.
    Optional ``label_filter`` keeps only labels containing one of the given
    tokens (case-sensitive substring match) — e.g. ``("NPTS",)`` for the
    non-Croston signal alone.

    Walk-forward only counts dates with sparse predictions available, so backtest
    n grows from the day backfill begins. ``min_history_days=1`` admits today
    once accumulated.
    """
    days: list[PoolDay] = []
    for date in sorted(sparse_history):
        if date not in actuals:
            continue
        all_preds = sparse_history[date]
        if label_filter:
            preds = {
                label: nums
                for label, nums in all_preds.items()
                if any(tok in label for tok in label_filter)
            }
        else:
            preds = all_preds
        if not preds:
            continue
        labels = sorted(preds)
        pool = build_vote_pool(preds, labels, pool_size=pool_size)
        days.append(
            PoolDay(
                date=date,
                picked_labels=labels,
                pool=pool,
                hits=len(pool & actuals[date]),
            )
        )
        _ = min_history_days  # accepted for API parity; sparse signal is opaque
    return summarize_days(name, days)


def walk_forward_sparse_supplement_pool(
    history: dict[str, dict[str, set[int]]],
    sparse_history: dict[str, dict[str, set[int]]],
    actuals: dict[str, set[int]],
    *,
    predicate: Callable[[Cfg], bool],
    core_size: int,
    pool_size: int,
    label_filter: tuple[str, ...] | None = ("NPTS",),
    min_history_days: int = 5,
    name: str,
) -> PoolBacktest:
    """LSTM core + ``pool_size - core_size`` numbers picked from sparse models.

    Default ``label_filter=("NPTS",)`` — empirically the 5 Croston/ADIDA/IMAPA
    variants collapse to the same top-20 (Bernoulli-rate degeneracy) on KL8,
    leaving NPTS as the only sparse signal that disagrees with their consensus.
    Falls back to overdue supplement when a date lacks sparse predictions, so
    the function works on every date in the LSTM history.
    """
    days: list[PoolDay] = []
    for idx, date in enumerate(sorted(history)):
        if idx < min_history_days or date not in actuals:
            continue
        preds = history[date]
        labels = sorted(label for label in preds if _label_predicate(label, predicate))
        if not labels:
            continue
        core = build_vote_pool(preds, labels, pool_size=core_size)
        sparse_preds = sparse_history.get(date, {})
        if label_filter:
            sparse_preds = {
                label: nums
                for label, nums in sparse_preds.items()
                if any(tok in label for tok in label_filter)
            }
        sparse_votes: Counter = Counter()
        for nums in sparse_preds.values():
            sparse_votes.update(nums)
        # Numbers in sparse signal that LSTM core missed, ranked by sparse votes.
        sparse_supp_sorted = sorted(
            (n for n in sparse_votes if n not in core),
            key=lambda n: (-sparse_votes[n], n),
        )
        supplement: list[int] = list(sparse_supp_sorted[: pool_size - len(core)])
        # If sparse missing or under-fills, top up with overdue (deterministic fallback).
        if len(supplement) < pool_size - len(core):
            overdue_sorted = _compute_overdue_numbers(actuals, before_date=date)
            for n in overdue_sorted:
                if len(supplement) >= pool_size - len(core):
                    break
                if n not in core and n not in supplement:
                    supplement.append(n)
        pool = core | set(supplement)
        days.append(
            PoolDay(
                date=date,
                picked_labels=labels,
                pool=pool,
                hits=len(pool & actuals[date]),
            )
        )
    return summarize_days(name, days)


# ---------------------------------------------------------------------------
# E91: NeuralForecast pool builders
# ---------------------------------------------------------------------------
def walk_forward_nf_only_pool(
    nf_history: dict[str, dict[str, set[int]]],
    actuals: dict[str, set[int]],
    *,
    pool_size: int = 25,
    label_filter: tuple[str, ...] | None = None,
    min_history_days: int = 1,
    name: str,
) -> PoolBacktest:
    """Vote pool from NeuralForecast deep models only (E91 — DeepAR / NHITS / PatchTST).

    Unlike sparse-stat models the three NF architectures emit distinctly
    different top-20s (Bernoulli-likelihood AR vs hierarchical interp vs
    patch-attention) so the union vote is informative even with `n=3`
    voters. ``label_filter`` keeps only labels containing one of the
    given tokens (substring match, case-sensitive) — e.g.
    ``("DeepAR",)`` for DeepAR-only votes.
    """
    days: list[PoolDay] = []
    for date in sorted(nf_history):
        if date not in actuals:
            continue
        all_preds = nf_history[date]
        if label_filter:
            preds = {
                label: nums
                for label, nums in all_preds.items()
                if any(tok in label for tok in label_filter)
            }
        else:
            preds = all_preds
        if not preds:
            continue
        labels = sorted(preds)
        pool = build_vote_pool(preds, labels, pool_size=pool_size)
        days.append(
            PoolDay(
                date=date,
                picked_labels=labels,
                pool=pool,
                hits=len(pool & actuals[date]),
            )
        )
        _ = min_history_days  # accepted for API parity
    return summarize_days(name, days)


def walk_forward_nf_supplement_pool(
    history: dict[str, dict[str, set[int]]],
    nf_history: dict[str, dict[str, set[int]]],
    actuals: dict[str, set[int]],
    *,
    predicate: Callable[[Cfg], bool],
    core_size: int,
    pool_size: int,
    label_filter: tuple[str, ...] | None = None,
    min_history_days: int = 5,
    name: str,
) -> PoolBacktest:
    """LSTM core + numbers picked from NeuralForecast votes that LSTM missed.

    ``label_filter=None`` (default) takes union vote across all NF aliases;
    pass ``("DeepAR",)`` to use the Bernoulli-loss model alone. Falls back
    to overdue when NF missing for that date.
    """
    days: list[PoolDay] = []
    for idx, date in enumerate(sorted(history)):
        if idx < min_history_days or date not in actuals:
            continue
        preds = history[date]
        labels = sorted(label for label in preds if _label_predicate(label, predicate))
        if not labels:
            continue
        core = build_vote_pool(preds, labels, pool_size=core_size)
        nf_preds = nf_history.get(date, {})
        if label_filter:
            nf_preds = {
                label: nums
                for label, nums in nf_preds.items()
                if any(tok in label for tok in label_filter)
            }
        nf_votes: Counter = Counter()
        for nums in nf_preds.values():
            nf_votes.update(nums)
        nf_supp_sorted = sorted(
            (n for n in nf_votes if n not in core),
            key=lambda n: (-nf_votes[n], n),
        )
        supplement: list[int] = list(nf_supp_sorted[: pool_size - len(core)])
        if len(supplement) < pool_size - len(core):
            overdue_sorted = _compute_overdue_numbers(actuals, before_date=date)
            for n in overdue_sorted:
                if len(supplement) >= pool_size - len(core):
                    break
                if n not in core and n not in supplement:
                    supplement.append(n)
        pool = core | set(supplement)
        days.append(
            PoolDay(
                date=date,
                picked_labels=labels,
                pool=pool,
                hits=len(pool & actuals[date]),
            )
        )
    return summarize_days(name, days)


def walk_forward_mixed_supplement_pool(
    history: dict[str, dict[str, set[int]]],
    actuals: dict[str, set[int]],
    *,
    predicate: Callable[[Cfg], bool],
    core_size: int = 20,
    n_cold: int = 3,
    n_overdue: int = 2,
    cold_window: int = 30,
    pool_size: int = 25,
    min_history_days: int = 5,
    name: str,
) -> PoolBacktest:
    """LSTM core + mixed cold + overdue supplement. Total supplement = n_cold + n_overdue."""
    days: list[PoolDay] = []
    for idx, date in enumerate(sorted(history)):
        if idx < min_history_days or date not in actuals:
            continue
        preds = history[date]
        labels = sorted(label for label in preds if _label_predicate(label, predicate))
        if not labels:
            continue
        core = build_vote_pool(preds, labels, pool_size=core_size)
        cold_sorted = _compute_cold_numbers(
            actuals, before_date=date, window=cold_window
        )
        overdue_sorted = _compute_overdue_numbers(actuals, before_date=date)
        supplement: set[int] = set()
        for n in cold_sorted:
            if len(supplement) >= n_cold:
                break
            if n not in core:
                supplement.add(n)
        for n in overdue_sorted:
            if len(supplement) >= n_cold + n_overdue:
                break
            if n not in core and n not in supplement:
                supplement.add(n)
        # Pad remaining slots with cold if supplement underfilled
        for n in cold_sorted:
            if len(supplement) >= pool_size - len(core):
                break
            if n not in core and n not in supplement:
                supplement.add(n)
        pool = core | supplement
        days.append(
            PoolDay(
                date=date,
                picked_labels=labels,
                pool=pool,
                hits=len(pool & actuals[date]),
            )
        )
    return summarize_days(name, days)


def walk_forward_recent_supplement_pool(
    history: dict[str, dict[str, set[int]]],
    actuals: dict[str, set[int]],
    *,
    predicate: Callable[[Cfg], bool],
    lookback: int = 10,
    core_size: int = 20,
    cold_window: int = 30,
    pool_size: int = 25,
    min_history_days: int = 5,
    name: str,
) -> PoolBacktest:
    """Score configs by recent `lookback` days' ge8 rate, vote core, then cold supplement."""
    days: list[PoolDay] = []
    dates = sorted(history)
    for idx, date in enumerate(dates):
        if idx < min_history_days or date not in actuals:
            continue
        preds = history[date]
        prior_dates = [d for d in dates if d < date][-lookback:]
        hits_by_label: dict[str, list[int]] = defaultdict(list)
        for d in prior_dates:
            actual = actuals.get(d)
            if not actual:
                continue
            for label, nums in history.get(d, {}).items():
                if _label_predicate(label, predicate):
                    hits_by_label[label].append(len(nums & actual))
        scored: list[tuple[float, float, int, str]] = []
        for label, hits in hits_by_label.items():
            if label not in preds or not hits:
                continue
            ge8_rate = sum(1 for h in hits if h >= 8) / len(hits)
            scored.append((ge8_rate, mean(hits), len(hits), label))
        scored.sort(key=lambda row: (-row[0], -row[1], -row[2], row[3]))
        labels = (
            [row[3] for row in scored]
            if scored
            else sorted(label for label in preds if _label_predicate(label, predicate))
        )
        if not labels:
            continue
        core = build_vote_pool(preds, labels, pool_size=core_size)
        cold_sorted = _compute_cold_numbers(
            actuals, before_date=date, window=cold_window
        )
        supplement: list[int] = []
        for n in cold_sorted:
            if len(supplement) >= pool_size - len(core):
                break
            if n not in core:
                supplement.append(n)
        pool = core | set(supplement)
        days.append(
            PoolDay(
                date=date,
                picked_labels=labels,
                pool=pool,
                hits=len(pool & actuals[date]),
            )
        )
    return summarize_days(name, days)


def walk_forward_vote_replace_pool(
    history: dict[str, dict[str, set[int]]],
    actuals: dict[str, set[int]],
    *,
    predicate: Callable[[Cfg], bool],
    pool_size: int = 25,
    n_replace: int = 3,
    replace_source: str = "cold",
    cold_window: int = 30,
    min_history_days: int = 5,
    name: str,
) -> PoolBacktest:
    """Vote pool of pool_size, then replace n_replace weakest-voted numbers with cold/overdue."""
    days: list[PoolDay] = []
    for idx, date in enumerate(sorted(history)):
        if idx < min_history_days or date not in actuals:
            continue
        preds = history[date]
        labels = sorted(label for label in preds if _label_predicate(label, predicate))
        if not labels:
            continue
        top_nums, ranked_all = build_vote_pool_ordered(
            preds, labels, pool_size=pool_size
        )
        # The weakest pool members are the last n_replace in top_nums ordering
        # Preserve top (pool_size - n_replace) by vote, replace bottom n_replace
        keep = set(top_nums[: pool_size - n_replace])
        replaceable = set(top_nums[pool_size - n_replace :])
        if replace_source == "cold":
            candidates = _compute_cold_numbers(
                actuals, before_date=date, window=cold_window
            )
        else:
            candidates = _compute_overdue_numbers(actuals, before_date=date)
        replacements: list[int] = []
        for n in candidates:
            if len(replacements) >= n_replace:
                break
            if n not in keep and n not in replaceable:
                replacements.append(n)
        pool = keep | set(replacements)
        if len(pool) < pool_size:
            # fallback: re-add from replaceable if short
            for n in replaceable:
                if len(pool) >= pool_size:
                    break
                pool.add(n)
        days.append(
            PoolDay(
                date=date,
                picked_labels=labels,
                pool=pool,
                hits=len(pool & actuals[date]),
            )
        )
    return summarize_days(name, days)


def walk_forward_precision_weighted_pool(
    history: dict[str, dict[str, set[int]]],
    actuals: dict[str, set[int]],
    *,
    predicate: Callable[[Cfg], bool],
    pool_size: int = 25,
    min_history_days: int = 10,
    shrink_alpha: float = 0.7,
    name: str,
) -> PoolBacktest:
    """Select pool by precision-reweighted LSTM votes: vote(n) = raw_count × precision(n).

    Numbers the LSTM consistently over-predicts but which rarely hit get down-weighted;
    numbers with genuine predictive signal get up-weighted.
    """
    days: list[PoolDay] = []
    for idx, date in enumerate(sorted(history)):
        if idx < min_history_days or date not in actuals:
            continue
        preds = history[date]
        labels = sorted(label for label in preds if _label_predicate(label, predicate))
        if not labels:
            continue
        prec = _compute_precision_weights(
            history, actuals, before_date=date, shrink_alpha=shrink_alpha
        )
        weighted: Counter = Counter()
        for label in labels:
            for n in preds[label]:
                weighted[n] += prec[n]
        ordered = sorted(weighted, key=lambda n: (-weighted[n], n))
        pool = set(ordered[:pool_size])
        days.append(
            PoolDay(
                date=date,
                picked_labels=labels,
                pool=pool,
                hits=len(pool & actuals[date]),
            )
        )
    return summarize_days(name, days)


def walk_forward_precision_filtered_pool(
    history: dict[str, dict[str, set[int]]],
    actuals: dict[str, set[int]],
    *,
    predicate: Callable[[Cfg], bool],
    pool_size: int = 25,
    min_prec: float = 0.20,
    min_history_days: int = 10,
    name: str,
) -> PoolBacktest:
    """Hard-filter: remove numbers with precision < min_prec, fill slots with best alternatives.

    Threshold is applied on shrunken precision (alpha=0.7) to avoid over-filtering early on.
    """
    days: list[PoolDay] = []
    for idx, date in enumerate(sorted(history)):
        if idx < min_history_days or date not in actuals:
            continue
        preds = history[date]
        labels = sorted(label for label in preds if _label_predicate(label, predicate))
        if not labels:
            continue
        prec = _compute_precision_weights(
            history, actuals, before_date=date, shrink_alpha=0.7
        )
        # Build extended ranked list then filter
        top, ranked_all = build_vote_pool_ordered(
            preds, labels, pool_size=pool_size + 20
        )
        pool: list[int] = []
        for n in top + [x for x in ranked_all if x not in top]:
            if len(pool) >= pool_size:
                break
            if n not in pool and prec[n] >= min_prec:
                pool.append(n)
        # Pad with any remaining if still short (no good-precision numbers left)
        for n in ranked_all:
            if len(pool) >= pool_size:
                break
            if n not in pool:
                pool.append(n)
        days.append(
            PoolDay(
                date=date,
                picked_labels=labels,
                pool=set(pool[:pool_size]),
                hits=len(set(pool[:pool_size]) & actuals[date]),
            )
        )
    return summarize_days(name, days)


def walk_forward_selectivity_pool(
    history: dict[str, dict[str, set[int]]],
    actuals: dict[str, set[int]],
    *,
    predicate: Callable[[Cfg], bool],
    pool_size: int = 25,
    n_cold: int = 5,
    n_overdue: int = 0,
    name: str,
) -> PoolBacktest:
    """Build pool using selectivity score: sota_rate × (1 − all_config_rate).

    Numbers predicted by nearly every LSTM config (universal noise: 15/19/23/27/77/4)
    get near-zero selectivity and are demoted. Numbers predicted selectively by SOTA
    configs (h256/512/1024 × w10/15/40/50) but *not* by the full ensemble are promoted.

    Core     = top-(pool_size − n_cold − n_overdue) numbers by selectivity score.
    Cold     = n_cold least-frequent numbers (last 30 draws, not already in core).
    Overdue  = n_overdue most-absent numbers (not already in core/cold).
    """
    days: list[PoolDay] = []
    for date in sorted(history):
        if date not in actuals:
            continue
        preds = history[date]
        sota_labels = sorted(l for l in preds if _label_predicate(l, predicate))
        all_labels = sorted(preds)
        if not sota_labels or not all_labels:
            continue
        n_sota = len(sota_labels)
        n_all = len(all_labels)
        sota_votes: Counter[int] = Counter()
        all_votes: Counter[int] = Counter()
        for l in sota_labels:
            sota_votes.update(preds[l])
        for l in all_labels:
            all_votes.update(preds[l])
        selectivity = {
            n: (sota_votes[n] / n_sota) * (1.0 - all_votes[n] / n_all)
            for n in range(1, NUMBER_UNIVERSE + 1)
        }
        core_size = pool_size - n_cold - n_overdue
        core = sorted(selectivity, key=lambda n: (-selectivity[n], n))[:core_size]
        core_set = set(core)
        supplement: set[int] = set()
        if n_cold > 0:
            cold_all = _compute_cold_numbers(actuals, before_date=date)
            for n in cold_all:
                if len(supplement) >= n_cold:
                    break
                if n not in core_set:
                    supplement.add(n)
        if n_overdue > 0:
            overdue_all = _compute_overdue_numbers(actuals, before_date=date)
            for n in overdue_all:
                if (
                    len([x for x in supplement if x not in core_set])
                    >= n_cold + n_overdue
                ):
                    break
                if n not in core_set and n not in supplement:
                    supplement.add(n)
        pool = core_set | supplement
        days.append(
            PoolDay(
                date=date,
                picked_labels=sota_labels,
                pool=pool,
                hits=len(pool & actuals[date]),
            )
        )
    return summarize_days(name, days)


def walk_forward_sel_product_pool(
    history: dict[str, dict[str, set[int]]],
    actuals: dict[str, set[int]],
    *,
    predicate: Callable[[Cfg], bool],
    pool_size: int = 22,
    overdue_boost: float = 3.0,
    name: str,
) -> PoolBacktest:
    """E78: Rank by sel_score × (1 + overdue_boost × overdue_frac).

    Unifies selectivity and overdue into a single ranking instead of a two-step
    'top-N sel + top-M overdue' approach. Numbers predicted selectively AND overdue
    rank highest. overdue_frac = (80 - overdue_rank) / 80 ∈ [0, 1].
    overdue_boost=0 → pure selectivity (identical to walk_forward_selectivity_pool with n_overdue=0).
    """
    days: list[PoolDay] = []
    for date in sorted(history):
        if date not in actuals:
            continue
        preds = history[date]
        sota_labels = sorted(l for l in preds if _label_predicate(l, predicate))
        all_labels = sorted(preds)
        if not sota_labels or not all_labels:
            continue
        n_sota = len(sota_labels)
        n_all = len(all_labels)
        sota_votes: Counter[int] = Counter()
        all_votes: Counter[int] = Counter()
        for l in sota_labels:
            sota_votes.update(preds[l])
        for l in all_labels:
            all_votes.update(preds[l])
        selectivity = {
            n: (sota_votes[n] / n_sota) * (1.0 - all_votes[n] / n_all)
            for n in range(1, NUMBER_UNIVERSE + 1)
        }
        overdue_ordered = _compute_overdue_numbers(actuals, before_date=date)
        overdue_rank = {n: i for i, n in enumerate(overdue_ordered)}
        combined = {
            n: selectivity[n]
            * (
                1.0
                + overdue_boost * (NUMBER_UNIVERSE - overdue_rank[n]) / NUMBER_UNIVERSE
            )
            for n in range(1, NUMBER_UNIVERSE + 1)
        }
        pool = set(
            sorted(range(1, NUMBER_UNIVERSE + 1), key=lambda n: (-combined[n], n))[
                :pool_size
            ]
        )
        days.append(
            PoolDay(
                date=date,
                picked_labels=sota_labels,
                pool=pool,
                hits=len(pool & actuals[date]),
            )
        )
    return summarize_days(name, days)


def walk_forward_staple_penalized_selectivity_pool(
    history: dict[str, dict[str, set[int]]],
    actuals: dict[str, set[int]],
    *,
    predicate: Callable[[Cfg], bool],
    pool_size: int = 25,
    n_cold: int = 0,
    n_overdue: int = 0,
    persistence_penalty: float = 0.25,
    baseline_rate: float = 0.25,
    name: str,
) -> PoolBacktest:
    """E79: selectivity with cross-day staple penalty.

    E72 demotes numbers predicted by nearly every config *today*. E79 adds a
    second, time-axis guardrail: if a number is predicted far more than the 25%
    random baseline across prior config-days, it receives a neutral-or-downward
    multiplier. Rates below baseline are not boosted, matching prior negative
    findings for raw frequency/recency signals.
    """
    days: list[PoolDay] = []
    for date in sorted(history):
        if date not in actuals:
            continue
        preds = history[date]
        sota_labels = sorted(l for l in preds if _label_predicate(l, predicate))
        all_labels = sorted(preds)
        if not sota_labels or not all_labels:
            continue
        n_sota = len(sota_labels)
        n_all = len(all_labels)
        sota_votes: Counter[int] = Counter()
        all_votes: Counter[int] = Counter()
        for label in sota_labels:
            sota_votes.update(preds[label])
        for label in all_labels:
            all_votes.update(preds[label])
        persistence = _compute_prediction_persistence(
            history,
            before_date=date,
            baseline_rate=baseline_rate,
        )
        scores = {
            n: (
                (sota_votes[n] / n_sota)
                * (1.0 - all_votes[n] / n_all)
                * _staple_penalty_factor(
                    persistence[n],
                    penalty=persistence_penalty,
                    baseline_rate=baseline_rate,
                )
            )
            for n in range(1, NUMBER_UNIVERSE + 1)
        }
        core_size = pool_size - n_cold - n_overdue
        core = sorted(scores, key=lambda n: (-scores[n], n))[:core_size]
        core_set = set(core)
        supplement: set[int] = set()
        if n_cold > 0:
            for n in _compute_cold_numbers(actuals, before_date=date):
                if len(supplement) >= n_cold:
                    break
                if n not in core_set:
                    supplement.add(n)
        if n_overdue > 0:
            for n in _compute_overdue_numbers(actuals, before_date=date):
                if len(supplement) >= n_cold + n_overdue:
                    break
                if n not in core_set and n not in supplement:
                    supplement.add(n)
        pool = core_set | supplement
        days.append(
            PoolDay(
                date=date,
                picked_labels=sota_labels,
                pool=pool,
                hits=len(pool & actuals[date]),
            )
        )
    return summarize_days(name, days)


def _compute_negative_edge_score(
    history: dict[str, dict[str, set[int]]],
    actuals: dict[str, set[int]],
    *,
    before_date: str,
    lookback_draws: int = 60,
    baseline_rate: float = 0.25,
) -> dict[int, float]:
    """E80: rank staples whose empirical hit-rate is BELOW random baseline.

    score(n) = persistence_rate(n) × max(0, baseline_rate − hit_rate(n))

    Persistence is measured across *all* prior config-rows (cross-day staleness
    signal from E79). Hit-rate uses the most recent ``lookback_draws`` actual
    draws strictly before ``before_date``. A high score means the predictor
    families keep emitting this number even though it underperforms random —
    exactly the dead-weight pattern (e.g. 23 −7pp, 47 −7pp, 43 −9pp, 73 −3pp)
    diluting the E79 staple-penalised pool.
    """
    persistence = _compute_prediction_persistence(
        history, before_date=before_date, baseline_rate=baseline_rate
    )
    dated = sorted(d for d in actuals if d < before_date)[-lookback_draws:]
    if not dated:
        return {n: 0.0 for n in range(1, NUMBER_UNIVERSE + 1)}
    counts: Counter[int] = Counter()
    for d in dated:
        counts.update(actuals[d])
    n_d = len(dated)
    hit_rate = {n: counts[n] / n_d for n in range(1, NUMBER_UNIVERSE + 1)}
    return {
        n: persistence[n] * max(0.0, baseline_rate - hit_rate[n])
        for n in range(1, NUMBER_UNIVERSE + 1)
    }


def walk_forward_blacklist_selectivity_pool(
    history: dict[str, dict[str, set[int]]],
    actuals: dict[str, set[int]],
    *,
    predicate: Callable[[Cfg], bool],
    pool_size: int = 30,
    n_overdue: int = 7,
    n_cold: int = 0,
    blacklist_size: int = 10,
    persistence_penalty: float = 0.75,
    edge_lookback: int = 60,
    baseline_rate: float = 0.25,
    name: str,
) -> PoolBacktest:
    """E80: hard blacklist top-K negative-edge staples on top of E79 selectivity+penalty.

    The E79 staple penalty is symmetric: it demotes any high-persistence number
    regardless of whether the realised hit-rate beats baseline. Empirically over
    the last 50 draws, ~14 of the top-25 cross-day staples sit BELOW the 25%
    baseline (e.g. 23, 27, 47, 43, 70, 73). E80 hard-excludes the worst
    ``blacklist_size`` numbers ranked by ``persistence × max(0, baseline − hit_rate)``
    *before* selectivity ranking, freeing pool slots for higher-edge candidates
    while keeping positive-edge staples (4, 38, 42, 69 …) intact.

    Walk-forward: blacklist is recomputed each day from data strictly before
    that date, so there is no look-ahead leakage.
    """
    days: list[PoolDay] = []
    for date in sorted(history):
        if date not in actuals:
            continue
        preds = history[date]
        sota_labels = sorted(l for l in preds if _label_predicate(l, predicate))
        all_labels = sorted(preds)
        if not sota_labels or not all_labels:
            continue
        n_sota = len(sota_labels)
        n_all = len(all_labels)
        sota_votes: Counter[int] = Counter()
        all_votes: Counter[int] = Counter()
        for label in sota_labels:
            sota_votes.update(preds[label])
        for label in all_labels:
            all_votes.update(preds[label])
        persistence = _compute_prediction_persistence(
            history, before_date=date, baseline_rate=baseline_rate
        )
        neg_edge = _compute_negative_edge_score(
            history,
            actuals,
            before_date=date,
            lookback_draws=edge_lookback,
            baseline_rate=baseline_rate,
        )
        blacklist = set(
            sorted(neg_edge, key=lambda n: (-neg_edge[n], n))[:blacklist_size]
        )
        scores = {
            n: (
                (sota_votes[n] / n_sota)
                * (1.0 - all_votes[n] / n_all)
                * _staple_penalty_factor(
                    persistence[n],
                    penalty=persistence_penalty,
                    baseline_rate=baseline_rate,
                )
            )
            for n in range(1, NUMBER_UNIVERSE + 1)
            if n not in blacklist
        }
        core_size = pool_size - n_cold - n_overdue
        core = sorted(scores, key=lambda n: (-scores[n], n))[:core_size]
        core_set = set(core)
        supplement: set[int] = set()
        if n_cold > 0:
            for n in _compute_cold_numbers(actuals, before_date=date):
                if len(supplement) >= n_cold:
                    break
                if n not in core_set and n not in blacklist:
                    supplement.add(n)
        if n_overdue > 0:
            for n in _compute_overdue_numbers(actuals, before_date=date):
                if len(supplement) >= n_cold + n_overdue:
                    break
                if n in core_set or n in supplement or n in blacklist:
                    continue
                supplement.add(n)
        pool = core_set | supplement
        days.append(
            PoolDay(
                date=date,
                picked_labels=sota_labels,
                pool=pool,
                hits=len(pool & actuals[date]),
            )
        )
    return summarize_days(name, days)


def walk_forward_triple_fusion_pool(
    lstm_history: dict[str, dict[str, set[int]]],
    xlstm_history: dict[str, dict[str, set[int]]],
    ag_history: dict[str, dict[int, float]],
    actuals: dict[str, set[int]],
    *,
    lstm_predicate: Callable[[Cfg], bool],
    xlstm_predicate: Callable[[Cfg], bool] | None = None,
    pool_size: int = 20,
    n_overdue: int = 0,
    blacklist_size: int = 0,
    persistence_penalty: float = 0.75,
    w_lstm: float = 1.0,
    w_xlstm: float = 1.0,
    w_ag: float = 1.0,
    edge_lookback: int = 60,
    baseline_rate: float = 0.25,
    name: str,
) -> PoolBacktest:
    """E84: triple-source fusion (LSTM + xLSTM + AG WeightedEnsemble).

    For each date with all three sources:
        score(n) = w_lstm  × lstm_sel_staple(n)
                 + w_xlstm × xlstm_sel_staple(n)
                 + w_ag    × ag_rate(n)

    LSTM-only fallback when xLSTM/AG missing for that date.

    Optional E80 blacklist excludes negative-edge staples (computed from LSTM
    history alone, since LSTM has the longest reliable record).

    Walk-forward: all signals computed strictly from data prior to test date.
    """
    if xlstm_predicate is None:
        xlstm_predicate = lstm_predicate
    days: list[PoolDay] = []
    for date in sorted(lstm_history):
        if date not in actuals:
            continue
        l_preds = lstm_history[date]
        l_sota = sorted(lab for lab in l_preds if _label_predicate(lab, lstm_predicate))
        if not l_sota:
            continue
        n_l_sota = len(l_sota)
        n_l_all = len(l_preds)
        l_sota_v: Counter = Counter()
        l_all_v: Counter = Counter()
        for lab in l_sota:
            l_sota_v.update(l_preds[lab])
        for lab in l_preds:
            l_all_v.update(l_preds[lab])
        persistence = _compute_prediction_persistence(
            lstm_history,
            before_date=date,
            baseline_rate=baseline_rate,
        )
        if blacklist_size > 0:
            neg_edge = _compute_negative_edge_score(
                lstm_history,
                actuals,
                before_date=date,
                lookback_draws=edge_lookback,
                baseline_rate=baseline_rate,
            )
            blacklist = set(
                sorted(neg_edge, key=lambda n: (-neg_edge[n], n))[:blacklist_size]
            )
        else:
            blacklist = set()

        # LSTM staple-aware selectivity
        lstm_score = {
            n: (
                (l_sota_v[n] / n_l_sota)
                * (1.0 - l_all_v[n] / n_l_all)
                * _staple_penalty_factor(
                    persistence[n],
                    penalty=persistence_penalty,
                    baseline_rate=baseline_rate,
                )
            )
            for n in range(1, NUMBER_UNIVERSE + 1)
        }

        # xLSTM staple-aware selectivity (if available for this date)
        x_preds = xlstm_history.get(date, {})
        if x_preds:
            x_sota = sorted(
                lab for lab in x_preds if _label_predicate(lab, xlstm_predicate)
            )
            if x_sota:
                n_x_sota = len(x_sota)
                n_x_all = len(x_preds)
                x_sota_v: Counter = Counter()
                x_all_v: Counter = Counter()
                for lab in x_sota:
                    x_sota_v.update(x_preds[lab])
                for lab in x_preds:
                    x_all_v.update(x_preds[lab])
                xlstm_score = {
                    n: ((x_sota_v[n] / n_x_sota) * (1.0 - x_all_v[n] / n_x_all))
                    for n in range(1, NUMBER_UNIVERSE + 1)
                }
            else:
                xlstm_score = {n: 0.0 for n in range(1, NUMBER_UNIVERSE + 1)}
        else:
            xlstm_score = {n: 0.0 for n in range(1, NUMBER_UNIVERSE + 1)}

        # AG rate (already normalized 0-1)
        ag_rate = ag_history.get(date, {})

        # Combined score
        scores = {}
        for n in range(1, NUMBER_UNIVERSE + 1):
            if n in blacklist:
                continue
            scores[n] = (
                w_lstm * lstm_score[n]
                + w_xlstm * xlstm_score[n]
                + w_ag * ag_rate.get(n, 0.0)
            )

        core_size = pool_size - n_overdue
        core = set(sorted(scores, key=lambda n: (-scores[n], n))[:core_size])

        ov_supp: set[int] = set()
        if n_overdue > 0:
            for n in _compute_overdue_numbers(actuals, before_date=date):
                if len(ov_supp) >= n_overdue:
                    break
                if n in core or n in blacklist:
                    continue
                ov_supp.add(n)

        pool = core | ov_supp
        days.append(
            PoolDay(
                date=date,
                picked_labels=l_sota,
                pool=pool,
                hits=len(pool & actuals[date]),
            )
        )
    return summarize_days(name, days)


def _compute_coverage_gap_score(
    history: dict[str, dict[str, set[int]]],
    actuals: dict[str, set[int]],
    *,
    before_date: str,
    lookback_draws: int = 60,
    baseline_rate: float = 0.25,
) -> dict[int, float]:
    """E85: rank numbers that are HIT often but PREDICTED rarely.

    score(n) = max(0, hit_rate(n) - baseline) × (1 - predict_rate(n))

    A high score = number actually appears often enough yet our predictors
    consistently miss it. These numbers are systematic blind spots. Force-
    including the top-K each day expands union coverage from ~71% upward.

    Walk-forward: both rates computed strictly from data prior to ``before_date``.
    """
    # Hit rate from recent actuals
    dated = sorted(d for d in actuals if d < before_date)[-lookback_draws:]
    if not dated:
        return {n: 0.0 for n in range(1, NUMBER_UNIVERSE + 1)}
    hit_counts: Counter[int] = Counter()
    for d in dated:
        hit_counts.update(actuals[d])
    hit_rate = {n: hit_counts[n] / len(dated) for n in range(1, NUMBER_UNIVERSE + 1)}

    # Prediction rate: in how many prior days does ANY config predict n
    n_days = 0
    pred_counts: Counter[int] = Counter()
    for d in sorted(history):
        if d >= before_date:
            continue
        n_days += 1
        union: set[int] = set()
        for nums in history[d].values():
            union |= nums
        for n in union:
            pred_counts[n] += 1
    if n_days == 0:
        return {n: 0.0 for n in range(1, NUMBER_UNIVERSE + 1)}
    predict_rate = {n: pred_counts[n] / n_days for n in range(1, NUMBER_UNIVERSE + 1)}

    return {
        n: max(0.0, hit_rate[n] - baseline_rate) * (1.0 - predict_rate[n])
        for n in range(1, NUMBER_UNIVERSE + 1)
    }


def _compute_pure_freq_score(
    actuals: dict[str, set[int]],
    *,
    before_date: str,
    lookback_draws: int = 30,
) -> dict[int, float]:
    """E86: pure frequency score over recent N draws.
    Higher = number drawn more often recently (hot).
    """
    dated = sorted(d for d in actuals if d < before_date)[-lookback_draws:]
    if not dated:
        return {n: 0.0 for n in range(1, NUMBER_UNIVERSE + 1)}
    counts: Counter[int] = Counter()
    for d in dated:
        counts.update(actuals[d])
    return {n: counts[n] / len(dated) for n in range(1, NUMBER_UNIVERSE + 1)}


def _compute_recency_decay_score(
    actuals: dict[str, set[int]],
    *,
    before_date: str,
    lookback_draws: int = 60,
    decay: float = 0.95,
) -> dict[int, float]:
    """E86: exponentially-weighted recency score.

    More recent draws contribute more. score(n) = sum(decay^age × hit(n))
    """
    dated = sorted(d for d in actuals if d < before_date)[-lookback_draws:]
    if not dated:
        return {n: 0.0 for n in range(1, NUMBER_UNIVERSE + 1)}
    scores: dict[int, float] = {n: 0.0 for n in range(1, NUMBER_UNIVERSE + 1)}
    for j, d in enumerate(dated):
        age = len(dated) - 1 - j
        weight = decay**age
        for n in actuals[d]:
            scores[n] += weight
    return scores


def walk_forward_pure_stat_pool(
    history: dict[str, dict[str, set[int]]],
    actuals: dict[str, set[int]],
    *,
    pool_size: int = 20,
    method: str = "freq",
    lookback_draws: int = 30,
    decay: float = 0.95,
    name: str,
) -> PoolBacktest:
    """E86: pure statistical predictor — top-N by frequency / recency-decay.

    Standalone predictor without LSTM/AG signals. Provides an uncorrelated
    baseline for comparison and serves as a meta-selector candidate that may
    win on weeks when neural predictors degrade.
    """
    days: list[PoolDay] = []
    for date in sorted(history):
        if date not in actuals:
            continue
        if method == "freq":
            scores = _compute_pure_freq_score(
                actuals, before_date=date, lookback_draws=lookback_draws
            )
        elif method == "recency_decay":
            scores = _compute_recency_decay_score(
                actuals, before_date=date, lookback_draws=lookback_draws, decay=decay
            )
        else:
            raise ValueError(f"Unknown method: {method}")
        ordered = sorted(range(1, NUMBER_UNIVERSE + 1), key=lambda n: (-scores[n], n))
        pool = set(ordered[:pool_size])
        days.append(
            PoolDay(
                date=date,
                picked_labels=[method],
                pool=pool,
                hits=len(pool & actuals[date]),
            )
        )
    return summarize_days(name, days)


def walk_forward_coverage_augmented_pool(
    lstm_history: dict[str, dict[str, set[int]]],
    actuals: dict[str, set[int]],
    *,
    predicate: Callable[[Cfg], bool],
    pool_size: int = 20,
    n_coverage: int = 3,
    n_overdue: int = 0,
    blacklist_size: int = 0,
    persistence_penalty: float = 0.75,
    edge_lookback: int = 60,
    coverage_lookback: int = 60,
    baseline_rate: float = 0.25,
    name: str,
) -> PoolBacktest:
    """E85: coverage-augmented pool — force-include top-K under-predicted numbers.

    Pipeline:
      1. Compute LSTM selectivity-staple-blacklist core (size=pool_size - n_coverage - n_overdue)
      2. Add top n_coverage numbers by coverage-gap score (high hit_rate × low predict_rate)
      3. Optionally pad with overdue numbers

    The coverage supplement directly attacks the 71% union-coverage ceiling by
    forcibly including numbers our predictors would otherwise systematically
    miss (e.g., empirically #71 = 47% hit but predicted in <50% of days, #80 =
    26% hit but predicted in <3% of days).
    """
    days: list[PoolDay] = []
    for date in sorted(lstm_history):
        if date not in actuals:
            continue
        preds = lstm_history[date]
        sota_labels = sorted(l for l in preds if _label_predicate(l, predicate))
        all_labels = sorted(preds)
        if not sota_labels or not all_labels:
            continue
        n_sota = len(sota_labels)
        n_all = len(all_labels)
        sota_votes: Counter[int] = Counter()
        all_votes: Counter[int] = Counter()
        for label in sota_labels:
            sota_votes.update(preds[label])
        for label in all_labels:
            all_votes.update(preds[label])
        persistence = _compute_prediction_persistence(
            lstm_history,
            before_date=date,
            baseline_rate=baseline_rate,
        )
        if blacklist_size > 0:
            neg_edge = _compute_negative_edge_score(
                lstm_history,
                actuals,
                before_date=date,
                lookback_draws=edge_lookback,
                baseline_rate=baseline_rate,
            )
            blacklist = set(
                sorted(neg_edge, key=lambda n: (-neg_edge[n], n))[:blacklist_size]
            )
        else:
            blacklist = set()

        scores = {
            n: (
                (sota_votes[n] / n_sota)
                * (1.0 - all_votes[n] / n_all)
                * _staple_penalty_factor(
                    persistence[n],
                    penalty=persistence_penalty,
                    baseline_rate=baseline_rate,
                )
            )
            for n in range(1, NUMBER_UNIVERSE + 1)
            if n not in blacklist
        }
        core_size = pool_size - n_coverage - n_overdue
        core = set(sorted(scores, key=lambda n: (-scores[n], n))[:core_size])

        # Coverage supplement
        cov_supp: set[int] = set()
        if n_coverage > 0:
            cov_score = _compute_coverage_gap_score(
                lstm_history,
                actuals,
                before_date=date,
                lookback_draws=coverage_lookback,
                baseline_rate=baseline_rate,
            )
            cov_ordered = sorted(
                range(1, NUMBER_UNIVERSE + 1), key=lambda n: (-cov_score[n], n)
            )
            for n in cov_ordered:
                if len(cov_supp) >= n_coverage:
                    break
                if n in core or n in blacklist:
                    continue
                if cov_score[n] <= 0:
                    break  # only include numbers with positive edge
                cov_supp.add(n)

        # Overdue supplement
        ov_supp: set[int] = set()
        if n_overdue > 0:
            for n in _compute_overdue_numbers(actuals, before_date=date):
                if len(ov_supp) >= n_overdue:
                    break
                if n in core or n in blacklist or n in cov_supp:
                    continue
                ov_supp.add(n)

        pool = core | cov_supp | ov_supp
        # Pad if pool ended up shorter than target (rare edge case)
        if len(pool) < pool_size:
            for n in sorted(scores, key=lambda n: (-scores[n], n)):
                if len(pool) >= pool_size:
                    break
                if n not in pool:
                    pool.add(n)
        days.append(
            PoolDay(
                date=date,
                picked_labels=sota_labels,
                pool=pool,
                hits=len(pool & actuals[date]),
            )
        )
    return summarize_days(name, days)


def walk_forward_ag_blacklist_pool(
    lstm_history: dict[str, dict[str, set[int]]],
    ag_history: dict[str, dict[int, float]],
    actuals: dict[str, set[int]],
    *,
    predicate: Callable[[Cfg], bool],
    pool_size: int = 20,
    n_ag_supp: int = 5,
    n_overdue: int = 0,
    blacklist_size: int = 3,
    persistence_penalty: float = 0.75,
    edge_lookback: int = 60,
    baseline_rate: float = 0.25,
    ag_min_rate: float = 0.0,
    name: str,
) -> PoolBacktest:
    """E82c: E80 blacklist + AG-ranked supplement (replaces overdue with AG).

    Pipeline:
      1. Compute E80 negative-edge score (persistence × max(0, baseline - hit_rate))
         and hard-blacklist top ``blacklist_size`` numbers.
      2. Build LSTM selectivity-staple core of size
         ``pool_size - n_ag_supp - n_overdue`` from non-blacklisted numbers.
      3. Pad with top ``n_ag_supp`` numbers by AG consensus rate
         (filtered by ``ag_min_rate`` so we never add a number AG doesn't endorse).
      4. Optionally pad ``n_overdue`` from overdue list (last priority).

    Walk-forward: blacklist + AG rate are recomputed strictly from data prior to
    each test date — no look-ahead leakage. Dates without predictions.csv fall
    back to overdue-only supplementation.
    """
    days: list[PoolDay] = []
    for date in sorted(lstm_history):
        if date not in actuals:
            continue
        preds = lstm_history[date]
        sota_labels = sorted(l for l in preds if _label_predicate(l, predicate))
        all_labels = sorted(preds)
        if not sota_labels or not all_labels:
            continue
        n_sota = len(sota_labels)
        n_all = len(all_labels)
        sota_votes: Counter[int] = Counter()
        all_votes: Counter[int] = Counter()
        for label in sota_labels:
            sota_votes.update(preds[label])
        for label in all_labels:
            all_votes.update(preds[label])
        persistence = _compute_prediction_persistence(
            lstm_history,
            before_date=date,
            baseline_rate=baseline_rate,
        )
        neg_edge = _compute_negative_edge_score(
            lstm_history,
            actuals,
            before_date=date,
            lookback_draws=edge_lookback,
            baseline_rate=baseline_rate,
        )
        blacklist = set(
            sorted(neg_edge, key=lambda n: (-neg_edge[n], n))[:blacklist_size]
        )
        scores = {
            n: (
                (sota_votes[n] / n_sota)
                * (1.0 - all_votes[n] / n_all)
                * _staple_penalty_factor(
                    persistence[n],
                    penalty=persistence_penalty,
                    baseline_rate=baseline_rate,
                )
            )
            for n in range(1, NUMBER_UNIVERSE + 1)
            if n not in blacklist
        }
        core_size = pool_size - n_ag_supp - n_overdue
        core = set(sorted(scores, key=lambda n: (-scores[n], n))[:core_size])

        ag_rate = ag_history.get(date, {})
        ag_supp: set[int] = set()
        if n_ag_supp > 0 and ag_rate:
            ag_ordered = sorted(
                range(1, NUMBER_UNIVERSE + 1), key=lambda n: (-ag_rate.get(n, 0.0), n)
            )
            for n in ag_ordered:
                if len(ag_supp) >= n_ag_supp:
                    break
                if n in core or n in blacklist:
                    continue
                if ag_rate.get(n, 0.0) < ag_min_rate:
                    break
                ag_supp.add(n)
        # Pad shortage from non-blacklisted residual scores (fallback when AG missing or filtered out)
        if len(ag_supp) < n_ag_supp:
            residual = sorted(scores, key=lambda n: (-scores[n], n))
            for n in residual:
                if len(ag_supp) >= n_ag_supp:
                    break
                if n not in core and n not in ag_supp:
                    ag_supp.add(n)

        ov_supp: set[int] = set()
        if n_overdue > 0:
            for n in _compute_overdue_numbers(actuals, before_date=date):
                if len(ov_supp) >= n_overdue:
                    break
                if n in core or n in ag_supp or n in blacklist:
                    continue
                ov_supp.add(n)

        pool = core | ag_supp | ov_supp
        days.append(
            PoolDay(
                date=date,
                picked_labels=sota_labels,
                pool=pool,
                hits=len(pool & actuals[date]),
            )
        )
    return summarize_days(name, days)


def walk_forward_ag_weighted_pool(
    lstm_history: dict[str, dict[str, set[int]]],
    ag_history: dict[str, dict[int, float]],
    actuals: dict[str, set[int]],
    *,
    predicate: Callable[[Cfg], bool],
    pool_size: int = 20,
    n_overdue: int = 0,
    blacklist_size: int = 0,
    persistence_penalty: float = 0.75,
    ag_prior_alpha: float = 0.5,
    ag_prior_beta: float = 1.5,
    edge_lookback: int = 60,
    baseline_rate: float = 0.25,
    name: str,
) -> PoolBacktest:
    """E82e: AG rate as Bayesian prior weight on LSTM selectivity-staple score.

    Each number's score becomes:
        final(n) = lstm_sel_staple(n)
                 × (alpha + beta × ag_rate(n) / max_ag_rate)

    With (alpha, beta) = (0.5, 1.5) the worst AG-rated number gets 0.5×, the
    best gets 2.0× — a 4× spread that lets AG break LSTM ties without ignoring
    LSTM-confident picks.

    Optional E80 blacklist (``blacklist_size > 0``) excludes negative-edge
    staples *before* AG re-weighting.

    Walk-forward: AG rate computed strictly from prior data, no leakage.
    """
    days: list[PoolDay] = []
    for date in sorted(lstm_history):
        if date not in actuals:
            continue
        preds = lstm_history[date]
        sota_labels = sorted(l for l in preds if _label_predicate(l, predicate))
        all_labels = sorted(preds)
        if not sota_labels or not all_labels:
            continue
        n_sota = len(sota_labels)
        n_all = len(all_labels)
        sota_votes: Counter[int] = Counter()
        all_votes: Counter[int] = Counter()
        for label in sota_labels:
            sota_votes.update(preds[label])
        for label in all_labels:
            all_votes.update(preds[label])
        persistence = _compute_prediction_persistence(
            lstm_history,
            before_date=date,
            baseline_rate=baseline_rate,
        )
        if blacklist_size > 0:
            neg_edge = _compute_negative_edge_score(
                lstm_history,
                actuals,
                before_date=date,
                lookback_draws=edge_lookback,
                baseline_rate=baseline_rate,
            )
            blacklist = set(
                sorted(neg_edge, key=lambda n: (-neg_edge[n], n))[:blacklist_size]
            )
        else:
            blacklist = set()

        ag_rate = ag_history.get(date, {})
        max_ag = max(ag_rate.values()) if ag_rate else 0.0
        ag_norm = (
            {n: ag_rate.get(n, 0.0) / max_ag for n in range(1, NUMBER_UNIVERSE + 1)}
            if max_ag > 0
            else {n: 0.0 for n in range(1, NUMBER_UNIVERSE + 1)}
        )

        scores = {}
        for n in range(1, NUMBER_UNIVERSE + 1):
            if n in blacklist:
                continue
            lstm_sel_staple = (
                (sota_votes[n] / n_sota)
                * (1.0 - all_votes[n] / n_all)
                * _staple_penalty_factor(
                    persistence[n],
                    penalty=persistence_penalty,
                    baseline_rate=baseline_rate,
                )
            )
            ag_factor = ag_prior_alpha + ag_prior_beta * ag_norm[n]
            scores[n] = lstm_sel_staple * ag_factor

        core_size = pool_size - n_overdue
        core = set(sorted(scores, key=lambda n: (-scores[n], n))[:core_size])

        ov_supp: set[int] = set()
        if n_overdue > 0:
            for n in _compute_overdue_numbers(actuals, before_date=date):
                if len(ov_supp) >= n_overdue:
                    break
                if n in core or n in blacklist:
                    continue
                ov_supp.add(n)

        pool = core | ov_supp
        days.append(
            PoolDay(
                date=date,
                picked_labels=sota_labels,
                pool=pool,
                hits=len(pool & actuals[date]),
            )
        )
    return summarize_days(name, days)


def walk_forward_ag_lstm_joint_pool(
    lstm_history: dict[str, dict[str, set[int]]],
    ag_history: dict[str, dict[int, float]],
    actuals: dict[str, set[int]],
    *,
    predicate: Callable[[Cfg], bool],
    pool_size: int = 20,
    n_ag_supp: int = 0,
    ag_beta: float = 0.0,
    n_overdue: int = 0,
    persistence_penalty: float = 1.0,
    baseline_rate: float = 0.25,
    name: str,
) -> PoolBacktest:
    """E82: AG-LSTM joint selectivity — incorporate AutoGluon predictions as signal.

    Mode A (ag_beta > 0, n_ag_supp = 0): multiplicative AG boost on LSTM score.
        score(n) = lstm_sel_staple(n) × (1 + ag_beta × max(0, ag_rate(n) - baseline) / baseline)
        AG numbers above random baseline get a proportional LSTM-score boost.

    Mode B (n_ag_supp > 0): LSTM selectivity-staple core + AG-ranked supplement.
        core = top (pool_size - n_ag_supp - n_overdue) by LSTM selectivity-staple
        ag_supp = top n_ag_supp by AG rate NOT already in core
        ov_supp = top n_overdue by overdue count NOT in core or ag_supp

    Dates without predictions.csv fall back to pure LSTM selectivity-staple pool.
    """
    days: list[PoolDay] = []
    for date in sorted(lstm_history):
        if date not in actuals:
            continue
        preds = lstm_history[date]
        sota_labels = sorted(l for l in preds if _label_predicate(l, predicate))
        all_labels = sorted(preds)
        if not sota_labels or not all_labels:
            continue
        n_sota = len(sota_labels)
        n_all = len(all_labels)
        sota_votes: Counter[int] = Counter()
        all_votes: Counter[int] = Counter()
        for label in sota_labels:
            sota_votes.update(preds[label])
        for label in all_labels:
            all_votes.update(preds[label])
        persistence = _compute_prediction_persistence(
            lstm_history,
            before_date=date,
            baseline_rate=baseline_rate,
        )
        lstm_scores = {
            n: (
                (sota_votes[n] / n_sota)
                * (1.0 - all_votes[n] / n_all)
                * _staple_penalty_factor(
                    persistence[n],
                    penalty=persistence_penalty,
                    baseline_rate=baseline_rate,
                )
            )
            for n in range(1, NUMBER_UNIVERSE + 1)
        }
        ag_rate = ag_history.get(date, {})

        if n_ag_supp > 0:
            core_size = pool_size - n_ag_supp - n_overdue
            core = set(
                sorted(lstm_scores, key=lambda n: (-lstm_scores[n], n))[:core_size]
            )
            ag_supp: set[int] = set()
            if ag_rate:
                ag_ordered = sorted(
                    range(1, NUMBER_UNIVERSE + 1),
                    key=lambda n: (-ag_rate.get(n, 0.0), n),
                )
                for n in ag_ordered:
                    if len(ag_supp) >= n_ag_supp:
                        break
                    if n not in core:
                        ag_supp.add(n)
            else:
                # fallback when AG not available: extend core
                extra = sorted(lstm_scores, key=lambda n: (-lstm_scores[n], n))[
                    core_size : core_size + n_ag_supp
                ]
                ag_supp = set(extra)
        else:
            # Mode A: multiplicative AG boost
            if ag_rate and ag_beta > 0.0:
                scores = {
                    n: lstm_scores[n]
                    * (
                        1.0
                        + ag_beta
                        * max(0.0, ag_rate.get(n, baseline_rate) - baseline_rate)
                        / baseline_rate
                    )
                    for n in range(1, NUMBER_UNIVERSE + 1)
                }
            else:
                scores = lstm_scores
            core_size = pool_size - n_overdue
            core = set(sorted(scores, key=lambda n: (-scores[n], n))[:core_size])
            ag_supp = set()

        ov_supp: set[int] = set()
        if n_overdue > 0:
            for n in _compute_overdue_numbers(actuals, before_date=date):
                if len(ov_supp) >= n_overdue:
                    break
                if n not in core and n not in ag_supp:
                    ov_supp.add(n)

        pool = core | ag_supp | ov_supp
        days.append(
            PoolDay(
                date=date,
                picked_labels=sota_labels,
                pool=pool,
                hits=len(pool & actuals[date]),
            )
        )
    return summarize_days(name, days)


def walk_forward_freq_sel_pool(
    history: dict[str, dict[str, set[int]]],
    actuals: dict[str, set[int]],
    *,
    predicate: Callable[[Cfg], bool],
    pool_size: int = 25,
    n_cold: int = 0,
    alpha: float = 0.5,
    name: str,
) -> PoolBacktest:
    """E74: combined_score = selectivity(n) × freq_lift(n)^alpha.

    Selectivity (E72) demotes universal-consensus noise; freq_lift from the full
    draw history promotes numbers that have historically appeared more often.
    alpha=0 → pure selectivity; alpha=1 → full proportional frequency boost.
    Uses all historical draws before each prediction date (no lookahead).
    """
    days: list[PoolDay] = []
    for date in sorted(history):
        if date not in actuals:
            continue
        preds = history[date]
        sota_labels = sorted(l for l in preds if _label_predicate(l, predicate))
        all_labels = sorted(preds)
        if not sota_labels or not all_labels:
            continue
        n_sota = len(sota_labels)
        n_all = len(all_labels)
        sota_votes: Counter[int] = Counter()
        all_votes: Counter[int] = Counter()
        for l in sota_labels:
            sota_votes.update(preds[l])
        for l in all_labels:
            all_votes.update(preds[l])
        selectivity = {
            n: (sota_votes[n] / n_sota) * (1.0 - all_votes[n] / n_all)
            for n in range(1, NUMBER_UNIVERSE + 1)
        }
        freq = _compute_freq_lift(actuals, before_date=date)
        combined = {
            n: selectivity[n] * (freq[n] ** alpha)
            for n in range(1, NUMBER_UNIVERSE + 1)
        }
        core_size = pool_size - n_cold
        core = sorted(combined, key=lambda n: (-combined[n], n))[:core_size]
        cold_all = _compute_cold_numbers(actuals, before_date=date)
        cold = [n for n in cold_all if n not in set(core)][:n_cold]
        pool = set(core) | set(cold)
        days.append(
            PoolDay(
                date=date,
                picked_labels=sota_labels,
                pool=pool,
                hits=len(pool & actuals[date]),
            )
        )
    return summarize_days(name, days)


def meta_jackpot_aware_pool(
    candidates: list[PoolBacktest],
    *,
    history_window: int = 10,
    jackpot_bonus: float = 2.0,
    fallback_name: str | None = None,
    name: str,
) -> PoolBacktest:
    """E83e: meta-selector with jackpot bonus in scoring.

    Score(strategy) = mean(hits) + jackpot_bonus × fraction(hits ≥ 10)

    Empirically (K=10, jackpot_bonus=2.0) achieves mean=6.32 / P(≥8)=29.4%
    while preserving P(≥10)=2.9% — Pareto-dominates meta_K7_mean which
    drops jackpot to 0%.
    """
    candidate_names = [c.name for c in candidates]
    date_to_records: dict[str, dict[str, dict]] = {}
    for c in candidates:
        for day in c.days:
            date_to_records.setdefault(day.date, {})[c.name] = {
                "hits": day.hits,
                "pool": day.pool,
                "labels": day.picked_labels,
            }
    full_dates = sorted(
        d
        for d in date_to_records
        if all(n in date_to_records[d] for n in candidate_names)
    )
    if not full_dates:
        return summarize_days(name, [])

    fallback = fallback_name or candidate_names[0]
    days_out: list[PoolDay] = []
    for i, d in enumerate(full_dates):
        if i < history_window:
            picked = fallback
        else:
            recent = full_dates[i - history_window : i]
            scores: dict[str, float] = {}
            for c_name in candidate_names:
                hits = [date_to_records[prev][c_name]["hits"] for prev in recent]
                if hits:
                    scores[c_name] = mean(hits) + jackpot_bonus * sum(
                        1 for h in hits if h >= 10
                    ) / len(hits)
                else:
                    scores[c_name] = 0.0
            picked = max(
                candidate_names, key=lambda n: (scores[n], -candidate_names.index(n))
            )
        rec = date_to_records[d][picked]
        days_out.append(
            PoolDay(
                date=d,
                picked_labels=[picked] + list(rec["labels"]),
                pool=set(rec["pool"]),
                hits=int(rec["hits"]),
            )
        )
    return summarize_days(name, days_out)


def meta_recency_weighted_pool(
    candidates: list[PoolBacktest],
    *,
    history_window: int = 20,
    decay: float = 0.3,
    fallback_name: str | None = None,
    name: str,
) -> PoolBacktest:
    """E83c: meta-selector with exponential recency decay.

    Score(strategy) = sum(hits[i] * decay^(window-1-i)) / sum(weights)

    decay=1.0 → equal weight (same as meta_selector_pool)
    decay<1.0 → recent days weigh more

    Empirically (K=20, decay=0.3) achieves mean=6.41, beating meta_K7_mean
    (6.32) while preserving P(≥10)=2.9%. Larger window catches long-term trends,
    decay focuses on recent. The combination Pareto-dominates at 7 candidates.
    """
    candidate_names = [c.name for c in candidates]
    date_to_records: dict[str, dict[str, dict]] = {}
    for c in candidates:
        for day in c.days:
            date_to_records.setdefault(day.date, {})[c.name] = {
                "hits": day.hits,
                "pool": day.pool,
                "labels": day.picked_labels,
            }
    full_dates = sorted(
        d
        for d in date_to_records
        if all(n in date_to_records[d] for n in candidate_names)
    )
    if not full_dates:
        return summarize_days(name, [])

    fallback = fallback_name or candidate_names[0]
    days_out: list[PoolDay] = []
    for i, d in enumerate(full_dates):
        if i < history_window:
            picked = fallback
        else:
            recent = full_dates[i - history_window : i]
            scores: dict[str, float] = {}
            for c_name in candidate_names:
                wsum = 0.0
                wnorm = 0.0
                for j, prev in enumerate(recent):
                    weight = decay ** (history_window - 1 - j)
                    h = date_to_records[prev][c_name]["hits"]
                    wsum += weight * h
                    wnorm += weight
                scores[c_name] = wsum / wnorm if wnorm else 0.0
            picked = max(
                candidate_names, key=lambda n: (scores[n], -candidate_names.index(n))
            )
        rec = date_to_records[d][picked]
        days_out.append(
            PoolDay(
                date=d,
                picked_labels=[picked] + list(rec["labels"]),
                pool=set(rec["pool"]),
                hits=int(rec["hits"]),
            )
        )
    return summarize_days(name, days_out)


def _compute_ag_concentration(date_dir: Path) -> float | None:
    """Compute AG vote concentration: top-20 vote share / total votes.

    High concentration → AG is confident, fewer "ties" between numbers.
    Low concentration → AG is uncertain.

    Returns None if predictions.csv missing.
    """
    fp = date_dir / "predictions.csv"
    if not fp.exists():
        return None
    votes: Counter[int] = Counter()
    with fp.open() as fh:
        for row in csv.DictReader(fh):
            if row.get("model") != "WeightedEnsemble":
                continue
            for i in range(1, 21):
                v = row.get(f"number_{i}", "").strip()
                if v.isdigit():
                    votes[int(v)] += 1
    if not votes:
        return None
    top_votes = sum(c for _, c in votes.most_common(20))
    total_votes = sum(votes.values())
    return top_votes / total_votes if total_votes else None


def meta_regime_aware_pool(
    candidates: list[PoolBacktest],
    actuals: dict[str, set[int]],
    *,
    high_regime_strategy: str,
    low_regime_strategy: str,
    fallback_strategy: str,
    threshold: float = 0.403,
    name: str,
) -> PoolBacktest:
    """E83d: regime-aware meta — split strategies by AG-concentration regime.

    For each date, compute AG vote concentration (top-20 vote share / total).
    If above ``threshold``, pick ``high_regime_strategy``; else pick
    ``low_regime_strategy``. Falls back to ``fallback_strategy`` when AG
    predictions.csv is missing.

    Empirically (n=34) high-AG-concentration days favor `ag_blk3_core17_ag3_20`
    (+0.41 hits vs SOTA), low-AG-concentration days favor LSTM-only SOTA
    (+0.29 vs ag_blk variant). Threshold 0.403 = median split.
    """
    candidate_names = {c.name: c for c in candidates}
    date_to_records: dict[str, dict[str, dict]] = {}
    for c in candidates:
        for day in c.days:
            date_to_records.setdefault(day.date, {})[c.name] = {
                "hits": day.hits,
                "pool": day.pool,
                "labels": day.picked_labels,
            }
    full_dates = sorted(date_to_records)

    days_out: list[PoolDay] = []
    for d in full_dates:
        date_dir = FORECAST_ROOT / d
        conc = _compute_ag_concentration(date_dir)
        if conc is None:
            picked = fallback_strategy
        elif conc >= threshold:
            picked = high_regime_strategy
        else:
            picked = low_regime_strategy
        if picked not in date_to_records[d]:
            picked = fallback_strategy
        if picked not in date_to_records[d]:
            continue
        rec = date_to_records[d][picked]
        days_out.append(
            PoolDay(
                date=d,
                picked_labels=[picked] + list(rec["labels"]),
                pool=set(rec["pool"]),
                hits=int(rec["hits"]),
            )
        )
    return summarize_days(name, days_out)


def meta_ensemble_pool(
    candidates: list[PoolBacktest],
    actuals: dict[str, set[int]],
    *,
    history_window: int = 7,
    top_k: int = 3,
    pool_size: int = 20,
    fallback_name: str | None = None,
    name: str,
) -> PoolBacktest:
    """E83b: ensemble meta-selector — instead of picking one strategy each day,
    take the TOP-K recent-winners and merge their pools (vote-aggregated to
    pool_size). This preserves more of each candidate's signal at the cost of
    some focus.

    Key trade-off vs. single-pick meta_selector_pool:
      - Diversifies the pool → better jackpot (P(≥10)) preservation
      - Less concentrated on the single hottest candidate → may slightly lower
        peak P(≥8)
    """
    candidate_names = [c.name for c in candidates]
    date_to_records: dict[str, dict[str, dict]] = {}
    for c in candidates:
        for day in c.days:
            date_to_records.setdefault(day.date, {})[c.name] = {
                "hits": day.hits,
                "pool": day.pool,
                "labels": day.picked_labels,
            }
    full_dates = sorted(
        d
        for d in date_to_records
        if all(n in date_to_records[d] for n in candidate_names)
    )
    if not full_dates:
        return summarize_days(name, [])

    fallback = fallback_name or candidate_names[0]
    days_out: list[PoolDay] = []
    for i, d in enumerate(full_dates):
        if i < history_window:
            chosen = [fallback]
        else:
            recent = full_dates[i - history_window : i]
            scores: dict[str, float] = {}
            for n in candidate_names:
                hits = [date_to_records[prev][n]["hits"] for prev in recent]
                scores[n] = mean(hits) if hits else 0.0
            chosen = sorted(candidate_names, key=lambda nm: (-scores[nm], nm))[:top_k]

        # Vote-aggregate pools from chosen candidates
        votes: Counter = Counter()
        for nm in chosen:
            rec = date_to_records[d].get(nm)
            if rec is not None:
                votes.update(rec["pool"])
        ordered = sorted(votes, key=lambda nbr: (-votes[nbr], nbr))
        pool = set(ordered[:pool_size])
        if len(pool) < pool_size:
            for nbr in range(1, NUMBER_UNIVERSE + 1):
                if len(pool) >= pool_size:
                    break
                if nbr not in pool:
                    pool.add(nbr)

        actual = actuals.get(d, set())
        days_out.append(
            PoolDay(
                date=d,
                picked_labels=list(chosen),
                pool=pool,
                hits=len(pool & actual),
            )
        )
    return summarize_days(name, days_out)


def _score_meta_hits(
    hits: list[int],
    *,
    scoring: str = "mean",
    decay: float | None = None,
) -> float:
    if not hits:
        return 0.0
    if decay is None:
        mean_score = mean(hits)
    else:
        wsum = 0.0
        wnorm = 0.0
        for j, hit in enumerate(hits):
            weight = decay ** (len(hits) - 1 - j)
            wsum += weight * hit
            wnorm += weight
        mean_score = wsum / wnorm if wnorm else 0.0
    if scoring == "mean":
        return float(mean_score)
    p_ge8 = sum(1 for h in hits if h >= 8) / len(hits)
    if scoring == "p_ge8":
        return float(p_ge8)
    if scoring == "combo":
        p_ge10 = sum(1 for h in hits if h >= 10) / len(hits)
        return float(mean_score + 2.0 * p_ge8 + 3.0 * p_ge10)
    raise ValueError(f"Unknown meta scoring: {scoring}")


def meta_weighted_ensemble_pool(
    candidates: list[PoolBacktest],
    actuals: dict[str, set[int]],
    *,
    history_window: int = 10,
    top_k: int = 4,
    pool_size: int = 20,
    scoring: str = "mean",
    decay: float | None = None,
    weight_mode: str = "equal",
    fallback_name: str | None = None,
    name: str,
) -> PoolBacktest:
    """E87: second-order meta ensemble over already trackable size-20 SOTA pools.

    It ranks candidate strategies by strictly prior walk-forward hits, then
    merges the current day's top-K pools. ``weight_mode`` controls how much each
    selected strategy contributes to the number vote.
    """
    candidate_names = [c.name for c in candidates]
    date_to_records: dict[str, dict[str, dict]] = {}
    for c in candidates:
        for day in c.days:
            date_to_records.setdefault(day.date, {})[c.name] = {
                "hits": day.hits,
                "pool": day.pool,
                "labels": day.picked_labels,
            }
    full_dates = sorted(
        d
        for d in date_to_records
        if all(n in date_to_records[d] for n in candidate_names)
    )
    if not full_dates:
        return summarize_days(name, [])

    fallback = fallback_name or candidate_names[0]
    days_out: list[PoolDay] = []
    for i, d in enumerate(full_dates):
        if i < history_window:
            chosen_with_scores = [(fallback, 1.0)]
        else:
            recent = full_dates[i - history_window : i]
            scores = {
                n: _score_meta_hits(
                    [date_to_records[prev][n]["hits"] for prev in recent],
                    scoring=scoring,
                    decay=decay,
                )
                for n in candidate_names
            }
            ranked = sorted(candidate_names, key=lambda nm: (-scores[nm], nm))[:top_k]
            chosen_with_scores = [(nm, scores[nm]) for nm in ranked]

        votes: Counter[int] = Counter()
        for rank, (nm, score) in enumerate(chosen_with_scores, start=1):
            if weight_mode == "equal":
                weight = 1.0
            elif weight_mode == "score":
                weight = max(float(score), 0.0001)
            elif weight_mode == "rank":
                weight = float(len(chosen_with_scores) - rank + 1)
            else:
                raise ValueError(f"Unknown meta weight mode: {weight_mode}")
            rec = date_to_records[d].get(nm)
            if rec is not None:
                for nbr in rec["pool"]:
                    votes[nbr] += weight
        ordered = sorted(votes, key=lambda nbr: (-votes[nbr], nbr))
        pool = set(ordered[:pool_size])
        if len(pool) < pool_size:
            for nbr in range(1, NUMBER_UNIVERSE + 1):
                if len(pool) >= pool_size:
                    break
                if nbr not in pool:
                    pool.add(nbr)

        actual = actuals.get(d, set())
        days_out.append(
            PoolDay(
                date=d,
                picked_labels=[nm for nm, _ in chosen_with_scores],
                pool=pool,
                hits=len(pool & actual),
            )
        )
    return summarize_days(name, days_out)


def meta_selector_pool(
    candidates: list[PoolBacktest],
    *,
    history_window: int = 7,
    scoring: str = "mean",
    fallback_name: str | None = None,
    name: str,
) -> PoolBacktest:
    """E83: adaptive meta-selector — for each day D, pick the candidate strategy
    that performed best in the previous ``history_window`` days, then use its
    pool on D. Strict walk-forward: scoring uses past hits only.

    On dates with insufficient history (i < window), falls back to the
    ``fallback_name`` candidate (default: first candidate by name order).

    Scoring options:
      - ``mean``: highest average hits in window
      - ``p_ge8``: highest fraction of ≥8 hits in window
      - ``recent_then_overall``: mean tie-break by p_ge8

    Empirically (n=34, size=20 candidates) this lifts mean 6.21→6.32 and
    P(≥8) 20.6%→29.4% over the best individual strategy.
    """
    # Build per-date hit + pool tables
    date_to_records: dict[str, dict[str, dict]] = {}
    for c in candidates:
        for day in c.days:
            date_to_records.setdefault(day.date, {})[c.name] = {
                "hits": day.hits,
                "pool": day.pool,
                "labels": day.picked_labels,
            }
    dates = sorted(date_to_records)
    if not dates:
        return summarize_days(name, [])
    # Only keep dates where ALL candidates have records (so meta picks fairly)
    candidate_names = [c.name for c in candidates]
    full_dates = [
        d for d in dates if all(n in date_to_records[d] for n in candidate_names)
    ]
    if not full_dates:
        return summarize_days(name, [])

    fallback = fallback_name or candidate_names[0]
    days_out: list[PoolDay] = []
    for i, d in enumerate(full_dates):
        if i < history_window:
            picked = fallback
        else:
            recent = full_dates[i - history_window : i]
            scores: dict[str, list[int]] = {n: [] for n in candidate_names}
            for prev in recent:
                for n in candidate_names:
                    rec = date_to_records[prev].get(n)
                    if rec is not None:
                        scores[n].append(int(rec["hits"]))
            if scoring == "mean":
                ranked = sorted(
                    candidate_names,
                    key=lambda nm: (-mean(scores[nm]) if scores[nm] else 0.0, nm),
                )
            elif scoring == "p_ge8":
                ranked = sorted(
                    candidate_names,
                    key=lambda nm: (
                        -(
                            sum(1 for h in scores[nm] if h >= 8)
                            / max(len(scores[nm]), 1)
                        ),
                        -(mean(scores[nm]) if scores[nm] else 0.0),
                        nm,
                    ),
                )
            elif scoring == "recent_then_overall":
                ranked = sorted(
                    candidate_names,
                    key=lambda nm: (
                        -(mean(scores[nm]) if scores[nm] else 0.0),
                        -(
                            sum(1 for h in scores[nm] if h >= 8)
                            / max(len(scores[nm]), 1)
                        ),
                        nm,
                    ),
                )
            else:
                raise ValueError(f"Unknown scoring: {scoring}")
            picked = ranked[0]
        rec = date_to_records[d][picked]
        days_out.append(
            PoolDay(
                date=d,
                picked_labels=[picked] + list(rec["labels"]),
                pool=set(rec["pool"]),
                hits=int(rec["hits"]),
            )
        )
    return summarize_days(name, days_out)


def all_vote_pool_backtest(
    history: dict[str, dict[str, set[int]]],
    actuals: dict[str, set[int]],
    *,
    pool_size: int,
    min_history_days: int,
    name: str,
) -> PoolBacktest:
    days: list[PoolDay] = []
    for idx, date in enumerate(sorted(history)):
        if idx < min_history_days or date not in actuals:
            continue
        preds = history[date]
        labels = sorted(preds)
        pool = build_vote_pool(preds, labels, pool_size=pool_size)
        days.append(
            PoolDay(
                date=date,
                picked_labels=labels,
                pool=pool,
                hits=len(pool & actuals[date]),
            )
        )
    return summarize_days(name, days)


def todays_topk_pool(
    history: dict[str, dict[str, set[int]]],
    today_preds: dict[str, set[int]],
    actuals: dict[str, set[int]],
    *,
    date: str,
    top_k: int,
    pool_size: int = 20,
    min_label_history: int = 5,
) -> tuple[list[str], set[int]]:
    scored = _prior_label_scores(
        history,
        actuals,
        before_date=date,
        available_labels=set(today_preds),
        min_label_history=min_label_history,
    )
    labels = [row[3] for row in scored[:top_k]]
    return labels, build_vote_pool(today_preds, labels, pool_size=pool_size)


def fixed_filter_pool(
    preds: dict[str, set[int]],
    *,
    predicate: Callable[[Cfg], bool],
    pool_size: int = 20,
) -> tuple[list[str], set[int]]:
    labels = sorted(label for label in preds if predicate(parse_cfg(label)))
    return labels, build_vote_pool(preds, labels, pool_size=pool_size)


def daily_ge8_winners(day_summary: dict, *, key: str, limit: int = 20) -> list[dict]:
    rows: list[dict] = []
    for date in sorted(day_summary)[-limit:]:
        items = day_summary[date].get(key, [])
        winners = [
            (str(item.get("config")), int(item.get("hits", 0)))
            for item in items
            if int(item.get("hits", 0)) >= 8
        ]
        winners.sort(key=lambda row: (-row[1], row[0]))
        rows.append(
            {
                "date": date,
                "max": winners[0][1] if winners else 0,
                "count_ge8": len(winners),
                "top": winners[:5],
            }
        )
    return rows


def _render_rollup_table(title: str, rows: list[FamilyRollup]) -> list[str]:
    out = [
        title,
        "",
        "| value | n_days | mean day-max | ge8 days | P(day max>=8) | ge10 days | max |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    ranked = sorted(
        rows,
        key=lambda row: (-row.ge8_rate, -row.mean_max, -row.max_hit, row.family_value),
    )
    for row in ranked:
        out.append(
            f"| {row.family_value} | {row.n_days} | {row.mean_max:.2f} | {row.ge8_days} | "
            f"{row.ge8_rate:.1%} | {row.ge10_days} | {row.max_hit} |"
        )
    out.append("")
    return out


def _render_config_table(
    title: str, stats: dict[str, dict], *, min_n: int, limit: int
) -> list[str]:
    out = [
        title,
        "",
        "| # | config | n | mean | ge8 | P(>=8) | ge9 | ge10 | max |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    ranked = sorted(
        ((label, s) for label, s in stats.items() if int(s["n"]) >= min_n),
        key=lambda item: (
            -item[1]["ge8_rate"],
            -item[1]["mean"],
            -item[1]["max"],
            item[0],
        ),
    )
    for idx, (label, s) in enumerate(ranked[:limit], 1):
        out.append(
            f"| {idx} | `{label}` | {s['n']} | {s['mean']:.2f} | {s['ge8']} | "
            f"{s['ge8_rate']:.1%} | {s['ge9']} | {s['ge10']} | {s['max']} |"
        )
    out.append("")
    return out


def _render_pool_table(title: str, results: list[PoolBacktest]) -> list[str]:
    out = [
        title,
        "",
        "| strategy | n | avg pool | mean hits | max | P(>=7) | P(>=8) | P(>=9) | P(>=10) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    ranked = sorted(results, key=lambda r: (-r.p_ge8, -r.mean, -r.p_ge10, r.name))
    for r in ranked:
        if not r.n:
            continue
        out.append(
            f"| `{r.name}` | {r.n} | {r.avg_pool_size:.1f} | {r.mean:.2f} | {r.max_hit} | "
            f"{r.p_ge7:.1%} | **{r.p_ge8:.1%}** | {r.p_ge9:.1%} | {r.p_ge10:.1%} |"
        )
    out.append("")
    return out


def build_analysis(date: str) -> tuple[str, dict]:
    # E152: only draws before the target date; a re-run after the draw leaked it.
    actuals = {d: a for d, a in load_actuals().items() if d < date}
    lstm_history = load_prediction_history(
        filename="lstm_predictions.csv", actuals=actuals
    )
    xlstm_history = load_prediction_history(
        filename="xlstm_predictions.csv", actuals=actuals
    )
    ag_history = load_ag_history(actuals)
    sparse_history = load_sparse_history(actuals)  # E90: sparse statistical signals
    nf_history = load_nf_history(actuals)  # E91: NeuralForecast deep models
    nf_score_history = load_score_history(actuals, filename="nf_scores.csv")  # E92
    sparse_score_history = load_score_history(
        actuals, filename="sparse_scores.csv"
    )  # E92
    day_summary = build_day_summary(actuals, lstm_history, xlstm_history)

    date_dir = FORECAST_ROOT / date
    today_lstm = read_predictions(date_dir / "lstm_predictions.csv")
    today_xlstm = read_predictions(date_dir / "xlstm_predictions.csv")
    today_combined = {}
    today_combined.update(
        read_predictions(date_dir / "lstm_predictions.csv", prefix="L")
    )
    today_combined.update(
        read_predictions(date_dir / "xlstm_predictions.csv", prefix="X")
    )

    lstm_stats = config_stats(day_summary, key="lstm", before_date=date)
    xlstm_stats = config_stats(day_summary, key="xlstm", before_date=date)
    hidden_rows = family_rollup(
        day_summary, key="lstm", dimension="hidden", before_date=date
    )
    window_rows = family_rollup(
        day_summary, key="lstm", dimension="window", before_date=date
    )
    x_hidden_rows = family_rollup(
        day_summary, key="xlstm", dimension="hidden", before_date=date
    )
    x_window_rows = family_rollup(
        day_summary, key="xlstm", dimension="window", before_date=date
    )

    combined_history = merge_histories(
        load_prediction_history(
            filename="lstm_predictions.csv", actuals=actuals, prefix="L"
        ),
        load_prediction_history(
            filename="xlstm_predictions.csv", actuals=actuals, prefix="X"
        ),
    )
    joint_history = {
        d: preds
        for d, preds in combined_history.items()
        if any(label.startswith("X::") for label in preds)
    }

    pool_results = [
        all_vote_pool_backtest(
            lstm_history,
            actuals,
            pool_size=20,
            min_history_days=5,
            name="lstm_all_vote20",
        ),
        walk_forward_topk_vote_pool(
            lstm_history,
            actuals,
            top_k=1,
            pool_size=20,
            min_history_days=5,
            name="lstm_top1_config20",
        ),
        walk_forward_topk_vote_pool(
            lstm_history,
            actuals,
            top_k=3,
            pool_size=20,
            min_history_days=5,
            name="lstm_top3_vote20",
        ),
        walk_forward_topk_vote_pool(
            lstm_history,
            actuals,
            top_k=5,
            pool_size=20,
            min_history_days=5,
            name="lstm_top5_vote20",
        ),
        walk_forward_topk_vote_pool(
            lstm_history,
            actuals,
            top_k=10,
            pool_size=20,
            min_history_days=5,
            name="lstm_top10_vote20",
        ),
        walk_forward_filter_vote_pool(
            lstm_history,
            actuals,
            predicate=lambda cfg: cfg.hidden == 256 or cfg.window == 50,
            pool_size=20,
            min_history_days=5,
            name="lstm_h256_or_w50_vote20",
        ),
        walk_forward_filter_vote_pool(
            lstm_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512} or cfg.window in {15, 50},
            pool_size=20,
            min_history_days=5,
            name="lstm_h256_512_or_w15_50_vote20",
        ),
        # E67: recent-momentum — use last 10 days only for config scoring
        walk_forward_topk_recent_vote_pool(
            lstm_history,
            actuals,
            top_k=3,
            lookback=10,
            pool_size=20,
            min_history_days=5,
            name="lstm_top3_recent10_vote20",
        ),
        walk_forward_topk_recent_vote_pool(
            lstm_history,
            actuals,
            top_k=5,
            lookback=10,
            pool_size=20,
            min_history_days=5,
            name="lstm_top5_recent10_vote20",
        ),
        # E67: LSTM dense core-15 + 5 cold supplement (stay at 20 numbers)
        walk_forward_cold_supplement_pool(
            lstm_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512} or cfg.window in {15, 50},
            core_size=15,
            cold_window=30,
            pool_size=20,
            min_history_days=5,
            name="lstm_core15_cold5_vote20",
        ),
        walk_forward_cold_supplement_pool(
            lstm_history,
            actuals,
            predicate=lambda cfg: cfg.hidden == 256 or cfg.window == 50,
            core_size=15,
            cold_window=30,
            pool_size=20,
            min_history_days=5,
            name="lstm_h256w50_core15_cold5",
        ),
        # E68: variable pool sizes — 22 and 25 numbers
        walk_forward_filter_vote_pool(
            lstm_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512} or cfg.window in {15, 50},
            pool_size=22,
            min_history_days=5,
            name="lstm_h256_512_w15_50_vote22",
        ),
        walk_forward_cold_supplement_pool(
            lstm_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512} or cfg.window in {15, 50},
            core_size=17,
            cold_window=30,
            pool_size=22,
            min_history_days=5,
            name="lstm_core17_cold5_vote22",
        ),
        walk_forward_filter_vote_pool(
            lstm_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512} or cfg.window in {15, 50},
            pool_size=25,
            min_history_days=5,
            name="lstm_h256_512_w15_50_vote25",
        ),
        walk_forward_cold_supplement_pool(
            lstm_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512} or cfg.window in {15, 50},
            core_size=20,
            cold_window=30,
            pool_size=25,
            min_history_days=5,
            name="lstm_core20_cold5_vote25",
        ),
        # E70: 25号 overdue supplement (numbers absent longest)
        walk_forward_overdue_supplement_pool(
            lstm_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512} or cfg.window in {15, 50},
            core_size=20,
            pool_size=25,
            min_history_days=5,
            name="lstm_core20_overdue5_25",
        ),
        # E70: 25号 mixed cold(3) + overdue(2)
        walk_forward_mixed_supplement_pool(
            lstm_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512} or cfg.window in {15, 50},
            core_size=20,
            n_cold=3,
            n_overdue=2,
            cold_window=30,
            pool_size=25,
            min_history_days=5,
            name="lstm_core20_cold3_overdue2_25",
        ),
        # E70: 25号 recent-10 scoring + cold supplement
        walk_forward_recent_supplement_pool(
            lstm_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512} or cfg.window in {15, 50},
            lookback=10,
            core_size=20,
            cold_window=30,
            pool_size=25,
            min_history_days=5,
            name="lstm_recent10_core20_cold5_25",
        ),
        # E70: 25号 joint LSTM+xLSTM core + cold (combined_history includes X:: labels on xLSTM days)
        walk_forward_cold_supplement_pool(
            combined_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512} or cfg.window in {15, 50},
            core_size=20,
            cold_window=30,
            pool_size=25,
            min_history_days=5,
            name="joint_core20_cold5_25",
        ),
        # E70: 25号 h=256 all windows vote
        walk_forward_filter_vote_pool(
            lstm_history,
            actuals,
            predicate=lambda cfg: cfg.hidden == 256,
            pool_size=25,
            min_history_days=5,
            name="lstm_h256_all_vote25",
        ),
        # E70: 25号 h=256/512/1024 (include 13-hit tail hidden)
        walk_forward_filter_vote_pool(
            lstm_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024},
            pool_size=25,
            min_history_days=5,
            name="lstm_h256_512_1024_vote25",
        ),
        # E70: 25号 core22 + cold3 (larger core, smaller cold)
        walk_forward_cold_supplement_pool(
            lstm_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512} or cfg.window in {15, 50},
            core_size=22,
            cold_window=30,
            pool_size=25,
            min_history_days=5,
            name="lstm_core22_cold3_25",
        ),
        # E70: 25号 cold window=60 (longer overdue lookback)
        walk_forward_cold_supplement_pool(
            lstm_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512} or cfg.window in {15, 50},
            core_size=20,
            cold_window=60,
            pool_size=25,
            min_history_days=5,
            name="lstm_core20_cold5_cw60_25",
        ),
        # E70: 22号 overdue supplement
        walk_forward_overdue_supplement_pool(
            lstm_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512} or cfg.window in {15, 50},
            core_size=17,
            pool_size=22,
            min_history_days=5,
            name="lstm_core17_overdue5_22",
        ),
        # E70: 22号 recent-10 scoring + cold supplement
        walk_forward_recent_supplement_pool(
            lstm_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512} or cfg.window in {15, 50},
            lookback=10,
            core_size=17,
            cold_window=30,
            pool_size=22,
            min_history_days=5,
            name="lstm_recent10_core17_cold5_22",
        ),
        # E70: 22号 joint LSTM+xLSTM core + cold
        walk_forward_cold_supplement_pool(
            combined_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512} or cfg.window in {15, 50},
            core_size=17,
            cold_window=30,
            pool_size=22,
            min_history_days=5,
            name="joint_core17_cold5_22",
        ),
        # E70: vote-replace strategies (replace weakest vote members with cold/overdue)
        walk_forward_vote_replace_pool(
            lstm_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512} or cfg.window in {15, 50},
            pool_size=25,
            n_replace=3,
            replace_source="cold",
            cold_window=30,
            min_history_days=5,
            name="lstm_vote25_replace3_cold",
        ),
        walk_forward_vote_replace_pool(
            lstm_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512} or cfg.window in {15, 50},
            pool_size=25,
            n_replace=5,
            replace_source="cold",
            cold_window=30,
            min_history_days=5,
            name="lstm_vote25_replace5_cold",
        ),
        walk_forward_vote_replace_pool(
            lstm_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512} or cfg.window in {15, 50},
            pool_size=25,
            n_replace=3,
            replace_source="overdue",
            cold_window=30,
            min_history_days=5,
            name="lstm_vote25_replace3_overdue",
        ),
        walk_forward_vote_replace_pool(
            lstm_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512} or cfg.window in {15, 50},
            pool_size=22,
            n_replace=3,
            replace_source="cold",
            cold_window=30,
            min_history_days=5,
            name="lstm_vote22_replace3_cold",
        ),
        # E71: precision-weighted pool (reweight votes by historical hit rate)
        walk_forward_precision_weighted_pool(
            lstm_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512} or cfg.window in {15, 50},
            pool_size=25,
            min_history_days=10,
            shrink_alpha=0.7,
            name="lstm_prec_weighted_25",
        ),
        walk_forward_precision_weighted_pool(
            lstm_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512} or cfg.window in {15, 50},
            pool_size=25,
            min_history_days=10,
            shrink_alpha=0.5,
            name="lstm_prec_weighted_25_a05",
        ),
        # E71: precision-filtered pool (hard remove low-precision numbers)
        walk_forward_precision_filtered_pool(
            lstm_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512} or cfg.window in {15, 50},
            pool_size=25,
            min_prec=0.20,
            min_history_days=10,
            name="lstm_prec_filter20_25",
        ),
        walk_forward_precision_filtered_pool(
            lstm_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512} or cfg.window in {15, 50},
            pool_size=25,
            min_prec=0.22,
            min_history_days=10,
            name="lstm_prec_filter22_25",
        ),
        # E71: precision-weighted 22号
        walk_forward_precision_weighted_pool(
            lstm_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512} or cfg.window in {15, 50},
            pool_size=22,
            min_history_days=10,
            shrink_alpha=0.7,
            name="lstm_prec_weighted_22",
        ),
        walk_forward_precision_filtered_pool(
            lstm_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512} or cfg.window in {15, 50},
            pool_size=22,
            min_prec=0.20,
            min_history_days=10,
            name="lstm_prec_filter20_22",
        ),
        # E72: selectivity pool — demote universal-consensus numbers, promote SOTA-selective ones
        walk_forward_selectivity_pool(
            lstm_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            pool_size=25,
            n_cold=5,
            name="lstm_sel20_cold5_25",
        ),
        walk_forward_selectivity_pool(
            lstm_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            pool_size=25,
            n_cold=3,
            name="lstm_sel22_cold3_25",
        ),
        walk_forward_selectivity_pool(
            lstm_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            pool_size=25,
            n_cold=0,
            name="lstm_sel25_25",
        ),
        # E72: 22号 selectivity
        walk_forward_selectivity_pool(
            lstm_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            pool_size=22,
            n_cold=5,
            name="lstm_sel17_cold5_22",
        ),
        walk_forward_selectivity_pool(
            lstm_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            pool_size=22,
            n_cold=2,
            name="lstm_sel20_cold2_22",
        ),
        # E73: h256-focused selectivity (4 configs only — best architecture as SOTA oracle)
        walk_forward_selectivity_pool(
            lstm_history,
            actuals,
            predicate=lambda cfg: cfg.hidden == 256 and cfg.window in {10, 15, 40, 50},
            pool_size=25,
            n_cold=0,
            name="lstm_h256sel25_25",
        ),
        walk_forward_selectivity_pool(
            lstm_history,
            actuals,
            predicate=lambda cfg: cfg.hidden == 256 and cfg.window in {10, 15, 40, 50},
            pool_size=25,
            n_cold=5,
            name="lstm_h256sel20_cold5_25",
        ),
        walk_forward_selectivity_pool(
            lstm_history,
            actuals,
            predicate=lambda cfg: cfg.hidden == 256 and cfg.window in {10, 15, 40, 50},
            pool_size=22,
            n_cold=0,
            name="lstm_h256sel22_22",
        ),
        # E73: w50-focused selectivity (3 configs: h256/512/1024 × w50 only)
        walk_forward_selectivity_pool(
            lstm_history,
            actuals,
            predicate=lambda cfg: cfg.window == 50 and cfg.hidden in {256, 512, 1024},
            pool_size=25,
            n_cold=0,
            name="lstm_w50sel25_25",
        ),
        # E73: h256+w50 selectivity hybrid — use both h256 and w50 configs
        walk_forward_selectivity_pool(
            lstm_history,
            actuals,
            predicate=lambda cfg: cfg.hidden == 256 or cfg.window == 50,
            pool_size=25,
            n_cold=0,
            name="lstm_h256w50sel25_25",
        ),
        # E75: selectivity with overdue supplement (未测试的变体)
        walk_forward_selectivity_pool(
            lstm_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            pool_size=25,
            n_cold=0,
            n_overdue=3,
            name="lstm_sel22_overdue3_25",
        ),
        walk_forward_selectivity_pool(
            lstm_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            pool_size=25,
            n_cold=0,
            n_overdue=5,
            name="lstm_sel20_overdue5_25",
        ),
        walk_forward_selectivity_pool(
            lstm_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            pool_size=25,
            n_cold=2,
            n_overdue=3,
            name="lstm_sel20_cold2_overdue3_25",
        ),
        # E76: larger pool sizes — selectivity core + overdue supplement at size=28/30
        # Key finding: 3 extra numbers from selectivity tail add real value,
        # Pareto-dominating all size=25 strategies on mean AND P(≥8) AND P(≥10).
        walk_forward_selectivity_pool(
            lstm_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            pool_size=28,
            n_cold=0,
            n_overdue=3,
            name="lstm_sel25_overdue3_28",
        ),
        walk_forward_selectivity_pool(
            lstm_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            pool_size=28,
            n_cold=0,
            n_overdue=5,
            name="lstm_sel23_overdue5_28",
        ),
        walk_forward_selectivity_pool(
            lstm_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            pool_size=30,
            n_cold=0,
            n_overdue=3,
            name="lstm_sel27_overdue3_30",
        ),
        walk_forward_selectivity_pool(
            lstm_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            pool_size=30,
            n_cold=0,
            n_overdue=5,
            name="lstm_sel25_overdue5_30",
        ),
        # E77: push pool to size=32/35 — testing if selectivity tail beyond position 30 continues to add value.
        # Hypothesis: positions 28-35 in the selectivity ranking still carry positive selectivity score,
        # so including them Pareto-dominates size=30 just as size=30 Pareto-dominates size=25.
        walk_forward_selectivity_pool(
            lstm_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            pool_size=32,
            n_cold=0,
            n_overdue=3,
            name="lstm_sel29_overdue3_32",
        ),
        walk_forward_selectivity_pool(
            lstm_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            pool_size=32,
            n_cold=0,
            n_overdue=5,
            name="lstm_sel27_overdue5_32",
        ),
        walk_forward_selectivity_pool(
            lstm_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            pool_size=32,
            n_cold=0,
            n_overdue=2,
            name="lstm_sel30_overdue2_32",
        ),
        walk_forward_selectivity_pool(
            lstm_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            pool_size=35,
            n_cold=0,
            n_overdue=5,
            name="lstm_sel30_overdue5_35",
        ),
        walk_forward_selectivity_pool(
            lstm_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            pool_size=35,
            n_cold=0,
            n_overdue=3,
            name="lstm_sel32_overdue3_35",
        ),
        # E78: product scoring — sel × (1 + boost × overdue_frac) unifies both signals.
        # Hypothesis: numbers that are BOTH selective AND overdue rank highest; denser than
        # the two-step 'top-N sel + top-M overdue' approach used in E75-E77.
        walk_forward_sel_product_pool(
            lstm_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            pool_size=20,
            overdue_boost=3.0,
            name="lstm_sel_prod_b3_20",
        ),
        walk_forward_sel_product_pool(
            lstm_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            pool_size=20,
            overdue_boost=5.0,
            name="lstm_sel_prod_b5_20",
        ),
        walk_forward_sel_product_pool(
            lstm_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            pool_size=22,
            overdue_boost=3.0,
            name="lstm_sel_prod_b3_22",
        ),
        walk_forward_sel_product_pool(
            lstm_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            pool_size=22,
            overdue_boost=5.0,
            name="lstm_sel_prod_b5_22",
        ),
        walk_forward_sel_product_pool(
            lstm_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            pool_size=25,
            overdue_boost=3.0,
            name="lstm_sel_prod_b3_25",
        ),
        # E78: smaller tight sel+overdue pools (traditional two-step, smaller N)
        walk_forward_selectivity_pool(
            lstm_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            pool_size=20,
            n_cold=0,
            n_overdue=5,
            name="lstm_sel15_overdue5_20",
        ),
        walk_forward_selectivity_pool(
            lstm_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            pool_size=20,
            n_cold=0,
            n_overdue=3,
            name="lstm_sel17_overdue3_20",
        ),
        walk_forward_selectivity_pool(
            lstm_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            pool_size=22,
            n_cold=0,
            n_overdue=5,
            name="lstm_sel17_overdue5_22",
        ),
        # E79: cross-day staple penalty — E72 selectivity demotes today's universal
        # consensus; E79 also demotes numbers that are over-predicted across prior days.
        walk_forward_staple_penalized_selectivity_pool(
            lstm_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            pool_size=20,
            n_overdue=5,
            persistence_penalty=1.0,
            name="lstm_staple_b1_sel15_overdue5_20",
        ),
        walk_forward_staple_penalized_selectivity_pool(
            lstm_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            pool_size=22,
            n_overdue=7,
            persistence_penalty=0.75,
            name="lstm_staple_b075_sel15_overdue7_22",
        ),
        walk_forward_staple_penalized_selectivity_pool(
            lstm_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            pool_size=28,
            n_overdue=7,
            persistence_penalty=0.75,
            name="lstm_staple_b075_sel21_overdue7_28",
        ),
        walk_forward_staple_penalized_selectivity_pool(
            lstm_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            pool_size=30,
            n_overdue=7,
            persistence_penalty=2.0,
            name="lstm_staple_b2_sel23_overdue7_30",
        ),
        walk_forward_staple_penalized_selectivity_pool(
            lstm_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            pool_size=32,
            n_overdue=7,
            persistence_penalty=0.75,
            name="lstm_staple_b075_sel25_overdue7_32",
        ),
        walk_forward_staple_penalized_selectivity_pool(
            lstm_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            pool_size=35,
            n_overdue=7,
            persistence_penalty=0.25,
            name="lstm_staple_b025_sel28_overdue7_35",
        ),
        walk_forward_staple_penalized_selectivity_pool(
            lstm_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            pool_size=35,
            n_overdue=7,
            persistence_penalty=1.0,
            name="lstm_staple_b1_sel28_overdue7_35",
        ),
        # E80: hard blacklist top-K negative-edge staples (persistence × max(0, baseline - hit_rate)).
        # ~14 of the top-25 cross-day staples sit BELOW baseline; E79's symmetric penalty cannot
        # distinguish those from positive-edge staples. E80 hard-excludes them before ranking.
        walk_forward_blacklist_selectivity_pool(
            lstm_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            pool_size=28,
            n_overdue=7,
            blacklist_size=6,
            persistence_penalty=0.5,
            name="lstm_blk6_sel21_overdue7_28",
        ),
        walk_forward_blacklist_selectivity_pool(
            lstm_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            pool_size=28,
            n_overdue=7,
            blacklist_size=10,
            persistence_penalty=0.5,
            name="lstm_blk10_sel21_overdue7_28",
        ),
        walk_forward_blacklist_selectivity_pool(
            lstm_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            pool_size=30,
            n_overdue=7,
            blacklist_size=8,
            persistence_penalty=0.75,
            name="lstm_blk8_sel23_overdue7_30",
        ),
        walk_forward_blacklist_selectivity_pool(
            lstm_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            pool_size=30,
            n_overdue=7,
            blacklist_size=12,
            persistence_penalty=0.75,
            name="lstm_blk12_sel23_overdue7_30",
        ),
        walk_forward_blacklist_selectivity_pool(
            lstm_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            pool_size=32,
            n_overdue=7,
            blacklist_size=10,
            persistence_penalty=0.5,
            name="lstm_blk10_sel25_overdue7_32",
        ),
        walk_forward_blacklist_selectivity_pool(
            lstm_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            pool_size=32,
            n_overdue=7,
            blacklist_size=14,
            persistence_penalty=0.75,
            name="lstm_blk14_sel25_overdue7_32",
        ),
        walk_forward_blacklist_selectivity_pool(
            lstm_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            pool_size=35,
            n_overdue=7,
            blacklist_size=10,
            persistence_penalty=0.25,
            name="lstm_blk10_sel28_overdue7_35",
        ),
        walk_forward_blacklist_selectivity_pool(
            lstm_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            pool_size=35,
            n_overdue=7,
            blacklist_size=14,
            persistence_penalty=0.5,
            name="lstm_blk14_sel28_overdue7_35",
        ),
        # E80 tight pools: blacklist matters more proportionally when pool is tight.
        walk_forward_blacklist_selectivity_pool(
            lstm_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            pool_size=20,
            n_overdue=5,
            blacklist_size=5,
            persistence_penalty=1.0,
            name="lstm_blk5_sel15_overdue5_20",
        ),
        walk_forward_blacklist_selectivity_pool(
            lstm_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            pool_size=20,
            n_overdue=5,
            blacklist_size=8,
            persistence_penalty=1.0,
            name="lstm_blk8_sel15_overdue5_20",
        ),
        walk_forward_blacklist_selectivity_pool(
            lstm_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            pool_size=22,
            n_overdue=7,
            blacklist_size=5,
            persistence_penalty=0.75,
            name="lstm_blk5_sel15_overdue7_22",
        ),
        walk_forward_blacklist_selectivity_pool(
            lstm_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            pool_size=22,
            n_overdue=7,
            blacklist_size=8,
            persistence_penalty=0.75,
            name="lstm_blk8_sel15_overdue7_22",
        ),
        walk_forward_blacklist_selectivity_pool(
            lstm_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            pool_size=25,
            n_overdue=7,
            blacklist_size=6,
            persistence_penalty=0.5,
            name="lstm_blk6_sel18_overdue7_25",
        ),
        walk_forward_blacklist_selectivity_pool(
            lstm_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            pool_size=25,
            n_overdue=7,
            blacklist_size=10,
            persistence_penalty=0.5,
            name="lstm_blk10_sel18_overdue7_25",
        ),
        # E80 short-lookback variants — recent edge signal vs structural baseline
        walk_forward_blacklist_selectivity_pool(
            lstm_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            pool_size=22,
            n_overdue=7,
            blacklist_size=5,
            persistence_penalty=0.75,
            edge_lookback=30,
            name="lstm_blk5_lb30_sel15_overdue7_22",
        ),
        walk_forward_blacklist_selectivity_pool(
            lstm_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            pool_size=25,
            n_overdue=7,
            blacklist_size=6,
            persistence_penalty=0.5,
            edge_lookback=30,
            name="lstm_blk6_lb30_sel18_overdue7_25",
        ),
        # E81: size=20 density sweep — push above 30% threshold.
        # Vary staple_boost and sel/overdue split to find higher-density combinations.
        walk_forward_staple_penalized_selectivity_pool(
            lstm_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            pool_size=20,
            n_overdue=5,
            persistence_penalty=1.5,
            name="lstm_staple_b15_sel15_overdue5_20",
        ),
        walk_forward_staple_penalized_selectivity_pool(
            lstm_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            pool_size=20,
            n_overdue=5,
            persistence_penalty=2.0,
            name="lstm_staple_b2_sel15_overdue5_20",
        ),
        walk_forward_staple_penalized_selectivity_pool(
            lstm_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            pool_size=20,
            n_overdue=5,
            persistence_penalty=3.0,
            name="lstm_staple_b3_sel15_overdue5_20",
        ),
        walk_forward_staple_penalized_selectivity_pool(
            lstm_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            pool_size=20,
            n_overdue=4,
            persistence_penalty=1.0,
            name="lstm_staple_b1_sel16_overdue4_20",
        ),
        walk_forward_staple_penalized_selectivity_pool(
            lstm_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            pool_size=20,
            n_overdue=3,
            persistence_penalty=1.0,
            name="lstm_staple_b1_sel17_overdue3_20",
        ),
        walk_forward_staple_penalized_selectivity_pool(
            lstm_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            pool_size=20,
            n_overdue=6,
            persistence_penalty=1.0,
            name="lstm_staple_b1_sel14_overdue6_20",
        ),
        walk_forward_staple_penalized_selectivity_pool(
            lstm_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            pool_size=20,
            n_overdue=4,
            persistence_penalty=1.5,
            name="lstm_staple_b15_sel16_overdue4_20",
        ),
        walk_forward_staple_penalized_selectivity_pool(
            lstm_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            pool_size=20,
            n_overdue=3,
            persistence_penalty=1.5,
            name="lstm_staple_b15_sel17_overdue3_20",
        ),
        walk_forward_staple_penalized_selectivity_pool(
            lstm_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            pool_size=20,
            n_overdue=2,
            persistence_penalty=1.0,
            name="lstm_staple_b1_sel18_overdue2_20",
        ),
        walk_forward_staple_penalized_selectivity_pool(
            lstm_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            pool_size=20,
            n_overdue=0,
            persistence_penalty=1.0,
            name="lstm_staple_b1_sel20_20",
        ),
        # E81: E80 blacklist variants at size=20 with gentler blacklist
        walk_forward_blacklist_selectivity_pool(
            lstm_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            pool_size=20,
            n_overdue=5,
            blacklist_size=3,
            persistence_penalty=0.75,
            name="lstm_blk3_sel15_overdue5_20",
        ),
        walk_forward_blacklist_selectivity_pool(
            lstm_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            pool_size=20,
            n_overdue=5,
            blacklist_size=4,
            persistence_penalty=0.75,
            name="lstm_blk4_sel15_overdue5_20",
        ),
        # E82: AG-LSTM joint selectivity — incorporate AutoGluon predictions.csv signal
        # Mode A: multiplicative AG boost on E81 SOTA base (sel17+ov3, b=1.0)
        walk_forward_ag_lstm_joint_pool(
            lstm_history,
            ag_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            pool_size=20,
            n_overdue=3,
            ag_beta=0.5,
            persistence_penalty=1.0,
            name="ag_lstm_beta05_sel17_ov3_20",
        ),
        walk_forward_ag_lstm_joint_pool(
            lstm_history,
            ag_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            pool_size=20,
            n_overdue=3,
            ag_beta=1.0,
            persistence_penalty=1.0,
            name="ag_lstm_beta10_sel17_ov3_20",
        ),
        walk_forward_ag_lstm_joint_pool(
            lstm_history,
            ag_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            pool_size=20,
            n_overdue=3,
            ag_beta=2.0,
            persistence_penalty=1.0,
            name="ag_lstm_beta20_sel17_ov3_20",
        ),
        # E82: Mode B — LSTM core + AG-ranked supplement (stay at pool_size=20)
        walk_forward_ag_lstm_joint_pool(
            lstm_history,
            ag_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            pool_size=20,
            n_ag_supp=4,
            n_overdue=0,
            persistence_penalty=1.0,
            name="ag_lstm_core16_ag4_20",
        ),
        walk_forward_ag_lstm_joint_pool(
            lstm_history,
            ag_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            pool_size=20,
            n_ag_supp=5,
            n_overdue=0,
            persistence_penalty=1.0,
            name="ag_lstm_core15_ag5_20",
        ),
        walk_forward_ag_lstm_joint_pool(
            lstm_history,
            ag_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            pool_size=20,
            n_ag_supp=3,
            n_overdue=3,
            persistence_penalty=1.0,
            name="ag_lstm_core14_ag3_ov3_20",
        ),
        walk_forward_ag_lstm_joint_pool(
            lstm_history,
            ag_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            pool_size=20,
            n_ag_supp=2,
            n_overdue=2,
            persistence_penalty=1.0,
            name="ag_lstm_core16_ag2_ov2_20",
        ),
        # E82c: E80 blacklist + AG supplement (replaces overdue with AG diversity)
        walk_forward_ag_blacklist_pool(
            lstm_history,
            ag_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            pool_size=20,
            n_ag_supp=5,
            n_overdue=0,
            blacklist_size=3,
            persistence_penalty=0.75,
            name="ag_blk3_core15_ag5_20",
        ),
        walk_forward_ag_blacklist_pool(
            lstm_history,
            ag_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            pool_size=20,
            n_ag_supp=3,
            n_overdue=2,
            blacklist_size=3,
            persistence_penalty=0.75,
            name="ag_blk3_core15_ag3_ov2_20",
        ),
        walk_forward_ag_blacklist_pool(
            lstm_history,
            ag_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            pool_size=20,
            n_ag_supp=3,
            n_overdue=0,
            blacklist_size=3,
            persistence_penalty=0.75,
            name="ag_blk3_core17_ag3_20",
        ),
        walk_forward_ag_blacklist_pool(
            lstm_history,
            ag_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            pool_size=20,
            n_ag_supp=4,
            n_overdue=2,
            blacklist_size=4,
            persistence_penalty=0.75,
            name="ag_blk4_core14_ag4_ov2_20",
        ),
        walk_forward_ag_blacklist_pool(
            lstm_history,
            ag_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            pool_size=20,
            n_ag_supp=3,
            n_overdue=2,
            blacklist_size=5,
            persistence_penalty=0.75,
            name="ag_blk5_core15_ag3_ov2_20",
        ),
        walk_forward_ag_blacklist_pool(
            lstm_history,
            ag_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            pool_size=20,
            n_ag_supp=5,
            n_overdue=0,
            blacklist_size=5,
            persistence_penalty=0.75,
            name="ag_blk5_core15_ag5_20",
        ),
        # E82c size=22 — extend to mid pool to test density at higher sizes
        walk_forward_ag_blacklist_pool(
            lstm_history,
            ag_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            pool_size=22,
            n_ag_supp=5,
            n_overdue=2,
            blacklist_size=3,
            persistence_penalty=0.75,
            name="ag_blk3_core15_ag5_ov2_22",
        ),
        walk_forward_ag_blacklist_pool(
            lstm_history,
            ag_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            pool_size=22,
            n_ag_supp=4,
            n_overdue=3,
            blacklist_size=5,
            persistence_penalty=0.75,
            name="ag_blk5_core15_ag4_ov3_22",
        ),
        # E85: Coverage-augmented pools — force-include under-predicted high-hit-rate numbers
        walk_forward_coverage_augmented_pool(
            lstm_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            pool_size=20,
            n_coverage=2,
            n_overdue=2,
            blacklist_size=3,
            persistence_penalty=0.75,
            name="cov2_blk3_sel13_ov2_20",
        ),
        walk_forward_coverage_augmented_pool(
            lstm_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            pool_size=20,
            n_coverage=3,
            n_overdue=2,
            blacklist_size=3,
            persistence_penalty=0.75,
            name="cov3_blk3_sel12_ov2_20",
        ),
        walk_forward_coverage_augmented_pool(
            lstm_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            pool_size=20,
            n_coverage=2,
            n_overdue=0,
            blacklist_size=0,
            persistence_penalty=1.0,
            name="cov2_sel18_20",
        ),
        walk_forward_coverage_augmented_pool(
            lstm_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            pool_size=20,
            n_coverage=3,
            n_overdue=0,
            blacklist_size=0,
            persistence_penalty=1.0,
            name="cov3_sel17_20",
        ),
        walk_forward_coverage_augmented_pool(
            lstm_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            pool_size=22,
            n_coverage=3,
            n_overdue=2,
            blacklist_size=3,
            persistence_penalty=0.75,
            name="cov3_blk3_sel14_ov2_22",
        ),
        walk_forward_coverage_augmented_pool(
            lstm_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            pool_size=22,
            n_coverage=5,
            n_overdue=2,
            blacklist_size=3,
            persistence_penalty=0.75,
            name="cov5_blk3_sel12_ov2_22",
        ),
        # E86: Pure statistical predictors — frequency / recency-decay baselines
        walk_forward_pure_stat_pool(
            lstm_history,
            actuals,
            pool_size=20,
            method="freq",
            lookback_draws=30,
            name="freq30_pure_20",
        ),
        walk_forward_pure_stat_pool(
            lstm_history,
            actuals,
            pool_size=20,
            method="freq",
            lookback_draws=60,
            name="freq60_pure_20",
        ),
        walk_forward_pure_stat_pool(
            lstm_history,
            actuals,
            pool_size=20,
            method="recency_decay",
            lookback_draws=60,
            decay=0.95,
            name="recency_d095_pure_20",
        ),
        walk_forward_pure_stat_pool(
            lstm_history,
            actuals,
            pool_size=20,
            method="recency_decay",
            lookback_draws=60,
            decay=0.80,
            name="recency_d080_pure_20",
        ),
        # E84: Triple fusion (LSTM + xLSTM + AG WeightedEnsemble)
        # Equal weight all three families
        walk_forward_triple_fusion_pool(
            lstm_history,
            xlstm_history,
            ag_history,
            actuals,
            lstm_predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            xlstm_predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            pool_size=20,
            n_overdue=3,
            blacklist_size=0,
            persistence_penalty=1.0,
            w_lstm=1.0,
            w_xlstm=1.0,
            w_ag=1.0,
            name="triple_eq_sel17_ov3_20",
        ),
        # LSTM-heavy: xLSTM and AG as 0.5x boosters
        walk_forward_triple_fusion_pool(
            lstm_history,
            xlstm_history,
            ag_history,
            actuals,
            lstm_predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            xlstm_predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            pool_size=20,
            n_overdue=3,
            blacklist_size=0,
            persistence_penalty=1.0,
            w_lstm=2.0,
            w_xlstm=0.5,
            w_ag=0.5,
            name="triple_lstmHeavy_sel17_ov3_20",
        ),
        # AG-heavy: AG dominates
        walk_forward_triple_fusion_pool(
            lstm_history,
            xlstm_history,
            ag_history,
            actuals,
            lstm_predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            xlstm_predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            pool_size=20,
            n_overdue=3,
            blacklist_size=0,
            persistence_penalty=1.0,
            w_lstm=1.0,
            w_xlstm=0.5,
            w_ag=2.0,
            name="triple_agHeavy_sel17_ov3_20",
        ),
        # Triple fusion + E80 blacklist
        walk_forward_triple_fusion_pool(
            lstm_history,
            xlstm_history,
            ag_history,
            actuals,
            lstm_predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            xlstm_predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            pool_size=20,
            n_overdue=5,
            blacklist_size=3,
            persistence_penalty=0.75,
            w_lstm=1.0,
            w_xlstm=1.0,
            w_ag=1.0,
            name="triple_blk3_sel15_ov5_20",
        ),
        # Size=22 triple fusion
        walk_forward_triple_fusion_pool(
            lstm_history,
            xlstm_history,
            ag_history,
            actuals,
            lstm_predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            xlstm_predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            pool_size=22,
            n_overdue=5,
            blacklist_size=3,
            persistence_penalty=0.75,
            w_lstm=1.0,
            w_xlstm=1.0,
            w_ag=1.0,
            name="triple_blk3_sel17_ov5_22",
        ),
        # E82e: AG-rate as Bayesian prior weight on LSTM selectivity-staple
        walk_forward_ag_weighted_pool(
            lstm_history,
            ag_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            pool_size=20,
            n_overdue=3,
            blacklist_size=0,
            persistence_penalty=1.0,
            ag_prior_alpha=0.5,
            ag_prior_beta=1.5,
            name="ag_weighted_a05b15_sel17_ov3_20",
        ),
        walk_forward_ag_weighted_pool(
            lstm_history,
            ag_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            pool_size=20,
            n_overdue=3,
            blacklist_size=0,
            persistence_penalty=1.0,
            ag_prior_alpha=0.3,
            ag_prior_beta=2.0,
            name="ag_weighted_a03b20_sel17_ov3_20",
        ),
        walk_forward_ag_weighted_pool(
            lstm_history,
            ag_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            pool_size=20,
            n_overdue=5,
            blacklist_size=3,
            persistence_penalty=0.75,
            ag_prior_alpha=0.5,
            ag_prior_beta=1.5,
            name="ag_w_blk3_a05b15_sel15_ov5_20",
        ),
        walk_forward_ag_weighted_pool(
            lstm_history,
            ag_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            pool_size=22,
            n_overdue=5,
            blacklist_size=3,
            persistence_penalty=0.75,
            ag_prior_alpha=0.5,
            ag_prior_beta=1.5,
            name="ag_w_blk3_a05b15_sel17_ov5_22",
        ),
        # E82f: tight pools (size=16, 18) — push density at sub-20 sizes
        walk_forward_blacklist_selectivity_pool(
            lstm_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            pool_size=18,
            n_overdue=3,
            blacklist_size=3,
            persistence_penalty=0.75,
            name="lstm_blk3_sel15_overdue3_18",
        ),
        walk_forward_blacklist_selectivity_pool(
            lstm_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            pool_size=18,
            n_overdue=2,
            blacklist_size=3,
            persistence_penalty=0.75,
            name="lstm_blk3_sel16_overdue2_18",
        ),
        walk_forward_staple_penalized_selectivity_pool(
            lstm_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            pool_size=18,
            n_overdue=2,
            persistence_penalty=1.0,
            name="lstm_staple_b1_sel16_overdue2_18",
        ),
        walk_forward_staple_penalized_selectivity_pool(
            lstm_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            pool_size=16,
            n_overdue=2,
            persistence_penalty=1.0,
            name="lstm_staple_b1_sel14_overdue2_16",
        ),
        walk_forward_blacklist_selectivity_pool(
            lstm_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            pool_size=16,
            n_overdue=2,
            blacklist_size=3,
            persistence_penalty=0.75,
            name="lstm_blk3_sel14_overdue2_16",
        ),
        walk_forward_ag_blacklist_pool(
            lstm_history,
            ag_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            pool_size=18,
            n_ag_supp=3,
            n_overdue=0,
            blacklist_size=3,
            persistence_penalty=0.75,
            name="ag_blk3_core15_ag3_18",
        ),
        walk_forward_ag_blacklist_pool(
            lstm_history,
            ag_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            pool_size=16,
            n_ag_supp=2,
            n_overdue=0,
            blacklist_size=3,
            persistence_penalty=0.75,
            name="ag_blk3_core14_ag2_16",
        ),
        # E74: freq_lift × selectivity combined score (historical draw frequency boost)
        walk_forward_freq_sel_pool(
            lstm_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            pool_size=25,
            n_cold=0,
            alpha=0.5,
            name="lstm_freq_sel25_a05",
        ),
        walk_forward_freq_sel_pool(
            lstm_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            pool_size=25,
            n_cold=0,
            alpha=1.0,
            name="lstm_freq_sel25_a10",
        ),
        walk_forward_freq_sel_pool(
            lstm_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            pool_size=25,
            n_cold=3,
            alpha=0.5,
            name="lstm_freq_sel22_cold3_a05",
        ),
        walk_forward_freq_sel_pool(
            lstm_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            pool_size=25,
            n_cold=5,
            alpha=0.5,
            name="lstm_freq_sel20_cold5_a05",
        ),
        # E90: sparse statistical signals (Croston / ADIDA / IMAPA / NPTS)
        # ----------------------------------------------------------------
        # Backtest n grows with sparse predictions backfill — strategies stay
        # registered so SOTA tracking accumulates as days roll forward. Each
        # strategy is a probe of "do AG sparse models add complementary signal
        # to BiLSTM/mLSTM?" answer eventually emerges from walk-forward stats.
        walk_forward_sparse_only_pool(
            sparse_history,
            actuals,
            pool_size=25,
            label_filter=None,
            name="sparse_all_vote_25",
        ),
        walk_forward_sparse_only_pool(
            sparse_history,
            actuals,
            pool_size=20,
            label_filter=("NPTS",),
            name="sparse_npts_only_20",
        ),
        walk_forward_sparse_only_pool(
            sparse_history,
            actuals,
            pool_size=25,
            label_filter=("NPTS",),
            name="sparse_npts_only_25",
        ),
        walk_forward_sparse_supplement_pool(
            lstm_history,
            sparse_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            core_size=17,
            pool_size=20,
            label_filter=("NPTS",),
            name="lstm_core17_npts3_20",
        ),
        walk_forward_sparse_supplement_pool(
            lstm_history,
            sparse_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            core_size=15,
            pool_size=20,
            label_filter=("NPTS",),
            name="lstm_core15_npts5_20",
        ),
        walk_forward_sparse_supplement_pool(
            lstm_history,
            sparse_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            core_size=20,
            pool_size=25,
            label_filter=("NPTS",),
            name="lstm_core20_npts5_25",
        ),
        walk_forward_sparse_supplement_pool(
            lstm_history,
            sparse_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            core_size=17,
            pool_size=22,
            label_filter=("NPTS",),
            name="lstm_core17_npts5_22",
        ),
        # E91: NeuralForecast (DeepAR Bernoulli + NHITS + PatchTST) signals
        # ----------------------------------------------------------------
        # Three NF deep models with distinct inductive biases (BernoulliAR /
        # frequency decomposition / patch-token attention) emit highly diverse
        # top-20s; in contrast to E90 sparse-stat the union vote is
        # informative even with only 3 voters per date.
        walk_forward_nf_only_pool(
            nf_history,
            actuals,
            pool_size=20,
            label_filter=None,
            name="nf_all_vote_20",
        ),
        walk_forward_nf_only_pool(
            nf_history,
            actuals,
            pool_size=25,
            label_filter=None,
            name="nf_all_vote_25",
        ),
        walk_forward_nf_only_pool(
            nf_history,
            actuals,
            pool_size=20,
            label_filter=("DeepAR",),
            name="nf_deepar_only_20",
        ),
        walk_forward_nf_supplement_pool(
            lstm_history,
            nf_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            core_size=17,
            pool_size=20,
            label_filter=None,
            name="lstm_core17_nf3_20",
        ),
        walk_forward_nf_supplement_pool(
            lstm_history,
            nf_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            core_size=15,
            pool_size=20,
            label_filter=None,
            name="lstm_core15_nf5_20",
        ),
        walk_forward_nf_supplement_pool(
            lstm_history,
            nf_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            core_size=20,
            pool_size=25,
            label_filter=None,
            name="lstm_core20_nf5_25",
        ),
        walk_forward_nf_supplement_pool(
            lstm_history,
            nf_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            core_size=17,
            pool_size=22,
            label_filter=None,
            name="lstm_core17_nf5_22",
        ),
        walk_forward_nf_supplement_pool(
            lstm_history,
            nf_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            core_size=17,
            pool_size=20,
            label_filter=("DeepAR",),
            name="lstm_core17_deepar3_20",
        ),
        # E92: Continuous-score blend across LSTM + NHITS + PatchTST + NPTS + AG
        # ----------------------------------------------------------------
        # Each source's per-number score is z-normalised then weighted-summed;
        # top-K builds the pool. Tests whether continuous fusion can beat
        # vote-supplement (E91) on the size=20 frontier.
        walk_forward_score_blend_pool(
            lstm_history,
            nf_score_history,
            sparse_score_history,
            ag_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            pool_size=20,
            w_lstm_sel=1.0,
            w_nhits=0.3,
            w_patchtst=0.2,
            w_npts=0.1,
            w_ag=0.0,
            persistence_penalty=1.0,
            name="blend_lstm10_nhits3_patch2_npts1_20",
        ),
        walk_forward_score_blend_pool(
            lstm_history,
            nf_score_history,
            sparse_score_history,
            ag_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            pool_size=20,
            w_lstm_sel=1.0,
            w_nhits=0.5,
            w_patchtst=0.0,
            w_npts=0.0,
            w_ag=0.0,
            persistence_penalty=1.0,
            name="blend_lstm10_nhits5_20",
        ),
        walk_forward_score_blend_pool(
            lstm_history,
            nf_score_history,
            sparse_score_history,
            ag_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            pool_size=20,
            w_lstm_sel=1.0,
            w_nhits=0.5,
            w_patchtst=0.3,
            w_npts=0.2,
            w_ag=0.5,
            persistence_penalty=1.0,
            name="blend_balanced_20",
        ),
        walk_forward_score_blend_pool(
            lstm_history,
            nf_score_history,
            sparse_score_history,
            ag_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            pool_size=20,
            w_lstm_sel=1.0,
            w_nhits=0.5,
            w_patchtst=0.3,
            w_npts=0.0,
            w_ag=0.0,
            persistence_penalty=0.75,
            blacklist_size=3,
            edge_lookback=60,
            name="blend_blk3_lstm_nf_20",
        ),
        walk_forward_score_blend_pool(
            lstm_history,
            nf_score_history,
            sparse_score_history,
            ag_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            pool_size=22,
            w_lstm_sel=1.0,
            w_nhits=0.5,
            w_patchtst=0.3,
            w_npts=0.0,
            w_ag=0.0,
            persistence_penalty=0.75,
            blacklist_size=3,
            edge_lookback=60,
            name="blend_blk3_lstm_nf_22",
        ),
        walk_forward_score_blend_pool(
            lstm_history,
            nf_score_history,
            sparse_score_history,
            ag_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            pool_size=25,
            w_lstm_sel=1.0,
            w_nhits=0.5,
            w_patchtst=0.3,
            w_npts=0.2,
            w_ag=0.0,
            persistence_penalty=1.0,
            name="blend_lstm_nf_npts_25",
        ),
        # E92 controls — isolate which signal is doing the work.
        walk_forward_score_blend_pool(
            lstm_history,
            nf_score_history,
            sparse_score_history,
            ag_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            pool_size=22,
            w_lstm_sel=1.0,
            w_nhits=0.0,
            w_patchtst=0.0,
            w_npts=0.0,
            w_ag=0.0,
            persistence_penalty=0.75,
            blacklist_size=3,
            name="blend_blk3_lstm_only_22",
        ),
        walk_forward_score_blend_pool(
            lstm_history,
            nf_score_history,
            sparse_score_history,
            ag_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            pool_size=22,
            w_lstm_sel=0.0,
            w_nhits=1.0,
            w_patchtst=0.5,
            w_npts=0.3,
            w_ag=0.0,
            persistence_penalty=1.0,
            name="blend_nf_only_22",
        ),
        # E92 size=20 controls — pure z-normalised LSTM-sel ranking with blacklist
        walk_forward_score_blend_pool(
            lstm_history,
            nf_score_history,
            sparse_score_history,
            ag_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            pool_size=20,
            w_lstm_sel=1.0,
            w_nhits=0.0,
            w_patchtst=0.0,
            w_npts=0.0,
            w_ag=0.0,
            persistence_penalty=0.75,
            blacklist_size=3,
            name="blend_blk3_lstm_only_20",
        ),
        walk_forward_score_blend_pool(
            lstm_history,
            nf_score_history,
            sparse_score_history,
            ag_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            pool_size=20,
            w_lstm_sel=1.0,
            w_nhits=0.0,
            w_patchtst=0.0,
            w_npts=0.0,
            w_ag=0.0,
            persistence_penalty=1.0,
            blacklist_size=0,
            name="blend_lstm_only_20",
        ),
        walk_forward_score_blend_pool(
            lstm_history,
            nf_score_history,
            sparse_score_history,
            ag_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            pool_size=22,
            w_lstm_sel=1.0,
            w_nhits=0.0,
            w_patchtst=0.0,
            w_npts=0.0,
            w_ag=0.0,
            persistence_penalty=1.0,
            blacklist_size=0,
            name="blend_lstm_only_22",
        ),
        walk_forward_score_blend_pool(
            lstm_history,
            nf_score_history,
            sparse_score_history,
            ag_history,
            actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            pool_size=20,
            w_lstm_sel=1.0,
            w_nhits=0.0,
            w_patchtst=0.0,
            w_npts=0.0,
            w_ag=0.5,
            persistence_penalty=0.75,
            blacklist_size=3,
            name="blend_blk3_lstm_ag_20",
        ),
        # E93: recency-winner config picker — directly picks LSTM configs by
        # recent raw-hit rank rather than aggregating into a pool first.
        # Tests whether short-horizon config persistence beats meta-of-pools.
        walk_forward_recency_winner_pool(
            lstm_history,
            actuals,
            config_top_k=3,
            lookback=5,
            pool_size=20,
            name="recency_top3_K5_20",
        ),
        walk_forward_recency_winner_pool(
            lstm_history,
            actuals,
            config_top_k=5,
            lookback=7,
            pool_size=20,
            name="recency_top5_K7_20",
        ),
        walk_forward_recency_winner_pool(
            lstm_history,
            actuals,
            config_top_k=7,
            lookback=7,
            pool_size=20,
            name="recency_top7_K7_20",
        ),
        walk_forward_recency_winner_pool(
            lstm_history,
            actuals,
            config_top_k=10,
            lookback=10,
            pool_size=20,
            name="recency_top10_K10_20",
        ),
        walk_forward_recency_winner_pool(
            lstm_history,
            actuals,
            config_top_k=1,
            lookback=3,
            pool_size=20,
            name="recency_top1_K3_20",
        ),
        # E93 — restrict to SOTA hidden/window family
        walk_forward_recency_winner_pool(
            lstm_history,
            actuals,
            config_top_k=3,
            lookback=5,
            pool_size=20,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024}
            and cfg.window in {10, 15, 40, 50},
            name="recency_sota_top3_K5_20",
        ),
        walk_forward_recency_winner_pool(
            lstm_history,
            actuals,
            config_top_k=5,
            lookback=7,
            pool_size=22,
            name="recency_top5_K7_22",
        ),
        walk_forward_recency_winner_pool(
            lstm_history,
            actuals,
            config_top_k=7,
            lookback=7,
            pool_size=25,
            name="recency_top7_K7_25",
        ),
    ]
    # E83: meta-selector — adaptive pick from top size=20 candidates by recent perf.
    # The pool is one-of: (current pool list) — which exists in pool_results above.
    _meta_size20_names = {
        "lstm_staple_b1_sel17_overdue3_20",
        "ag_lstm_beta10_sel17_ov3_20",
        "ag_blk3_core17_ag3_20",
        "ag_lstm_core14_ag3_ov3_20",
        "lstm_blk3_sel15_overdue5_20",
        "ag_w_blk3_a05b15_sel15_ov5_20",
        "triple_lstmHeavy_sel17_ov3_20",  # E84 — LSTM-heavy triple fusion
        "cov2_sel18_20",  # E85 — coverage augmentation (jackpot booster)
    }
    _meta_size22_names = {
        "lstm_staple_b075_sel15_overdue7_22",
        "ag_blk3_core15_ag5_ov2_22",
        "ag_w_blk3_a05b15_sel17_ov5_22",
        "ag_blk5_core15_ag4_ov3_22",
        "triple_blk3_sel17_ov5_22",  # E84
        "cov3_blk3_sel14_ov2_22",  # E85 size=22
    }
    _meta_size20_candidates = [r for r in pool_results if r.name in _meta_size20_names]
    _meta_size22_candidates = [r for r in pool_results if r.name in _meta_size22_names]
    if len(_meta_size20_candidates) >= 2:
        pool_results.append(
            meta_selector_pool(
                _meta_size20_candidates,
                history_window=7,
                scoring="mean",
                fallback_name="lstm_staple_b1_sel17_overdue3_20",
                name="meta_K7_mean_20",
            )
        )
        pool_results.append(
            meta_selector_pool(
                _meta_size20_candidates,
                history_window=7,
                scoring="p_ge8",
                fallback_name="lstm_staple_b1_sel17_overdue3_20",
                name="meta_K7_pge8_20",
            )
        )
        pool_results.append(
            meta_selector_pool(
                _meta_size20_candidates,
                history_window=5,
                scoring="mean",
                fallback_name="lstm_staple_b1_sel17_overdue3_20",
                name="meta_K5_mean_20",
            )
        )
        # K=10 preserves P(≥10) jackpot tail at slight mean cost
        pool_results.append(
            meta_selector_pool(
                _meta_size20_candidates,
                history_window=10,
                scoring="mean",
                fallback_name="lstm_staple_b1_sel17_overdue3_20",
                name="meta_K10_mean_20",
            )
        )
        # E83b: ensemble meta — top-3 recent winners merged via voting
        pool_results.append(
            meta_ensemble_pool(
                _meta_size20_candidates,
                actuals,
                history_window=7,
                top_k=3,
                pool_size=20,
                fallback_name="lstm_staple_b1_sel17_overdue3_20",
                name="meta_ens_K7_top3_20",
            )
        )
        pool_results.append(
            meta_ensemble_pool(
                _meta_size20_candidates,
                actuals,
                history_window=7,
                top_k=2,
                pool_size=20,
                fallback_name="lstm_staple_b1_sel17_overdue3_20",
                name="meta_ens_K7_top2_20",
            )
        )
        # E83c: recency-weighted meta (K=20, decay=0.3) — Pareto-dominant on mean
        pool_results.append(
            meta_recency_weighted_pool(
                _meta_size20_candidates,
                history_window=20,
                decay=0.3,
                fallback_name="lstm_staple_b1_sel17_overdue3_20",
                name="meta_K20_decay03_20",
            )
        )
        pool_results.append(
            meta_recency_weighted_pool(
                _meta_size20_candidates,
                history_window=14,
                decay=0.3,
                fallback_name="lstm_staple_b1_sel17_overdue3_20",
                name="meta_K14_decay03_20",
            )
        )
        pool_results.append(
            meta_recency_weighted_pool(
                _meta_size20_candidates,
                history_window=10,
                decay=0.3,
                fallback_name="lstm_staple_b1_sel17_overdue3_20",
                name="meta_K10_decay03_20",
            )
        )
        # E83d: regime-aware meta — splits by AG concentration
        pool_results.append(
            meta_regime_aware_pool(
                _meta_size20_candidates,
                actuals,
                high_regime_strategy="ag_blk3_core17_ag3_20",
                low_regime_strategy="lstm_staple_b1_sel17_overdue3_20",
                fallback_strategy="lstm_staple_b1_sel17_overdue3_20",
                threshold=0.403,
                name="meta_regime_ag_20",
            )
        )
        # E83e: jackpot-aware meta — preserves P(≥10) tail
        pool_results.append(
            meta_jackpot_aware_pool(
                _meta_size20_candidates,
                history_window=10,
                jackpot_bonus=2.0,
                fallback_name="lstm_staple_b1_sel17_overdue3_20",
                name="meta_K10_jackpot_20",
            )
        )
        pool_results.append(
            meta_jackpot_aware_pool(
                _meta_size20_candidates,
                history_window=14,
                jackpot_bonus=2.0,
                fallback_name="lstm_staple_b1_sel17_overdue3_20",
                name="meta_K14_jackpot_20",
            )
        )
        _meta2_size20_names = {
            "lstm_staple_b1_sel16_overdue4_20",
            "lstm_staple_b1_sel17_overdue3_20",
            "lstm_staple_b1_sel18_overdue2_20",
            "triple_lstmHeavy_sel17_ov3_20",
            "meta_K7_mean_20",
            "meta_K7_pge8_20",
            "meta_K5_mean_20",
            "meta_K10_mean_20",
            "meta_ens_K7_top3_20",
            "meta_ens_K7_top2_20",
            "meta_K20_decay03_20",
            "meta_K14_decay03_20",
            "meta_K10_decay03_20",
            "meta_regime_ag_20",
            "meta_K10_jackpot_20",
            "meta_K14_jackpot_20",
        }
        _meta2_size20_candidates = [
            r for r in pool_results if r.name in _meta2_size20_names
        ]
        if len(_meta2_size20_candidates) >= 2:
            # E87: second-order weighted meta over all >30% density size-20 SOTA tracks.
            pool_results.append(
                meta_weighted_ensemble_pool(
                    _meta2_size20_candidates,
                    actuals,
                    history_window=10,
                    top_k=4,
                    pool_size=20,
                    scoring="mean",
                    decay=0.8,
                    weight_mode="equal",
                    fallback_name="lstm_staple_b1_sel17_overdue3_20",
                    name="meta2_K10_top4_decay08_mean_20",
                )
            )
            pool_results.append(
                meta_weighted_ensemble_pool(
                    _meta2_size20_candidates,
                    actuals,
                    history_window=10,
                    top_k=10,
                    pool_size=20,
                    scoring="mean",
                    decay=None,
                    weight_mode="score",
                    fallback_name="lstm_staple_b1_sel17_overdue3_20",
                    name="meta2_K10_top10_meanScore_20",
                )
            )
    if len(_meta_size22_candidates) >= 2:
        pool_results.append(
            meta_selector_pool(
                _meta_size22_candidates,
                history_window=7,
                scoring="mean",
                fallback_name="lstm_staple_b075_sel15_overdue7_22",
                name="meta_K7_mean_22",
            )
        )

    # E88: zone-rebalance wrappers — keep pool size, but enforce per-zone in [2,4].
    # Walk-forward; relies only on same-day LSTM/xLSTM votes for swap scoring.
    _zone_wrap_targets = (
        "meta2_K10_top4_decay08_mean_20",
        "meta_K14_decay03_20",
        "meta_K20_decay03_20",
    )
    _by_name = {r.name: r for r in pool_results}
    for _src in _zone_wrap_targets:
        base = _by_name.get(_src)
        if base is None or base.n == 0:
            continue
        pool_results.append(
            zone_rebalance_pool(
                base,
                [lstm_history, xlstm_history],
                actuals,
                min_target=2,
                max_target=4,
                name=f"zone24_{_src}",
            )
        )
    joint_results = [
        all_vote_pool_backtest(
            joint_history,
            actuals,
            pool_size=20,
            min_history_days=0,
            name="joint_lstm_xlstm_all_vote20",
        ),
        all_vote_pool_backtest(
            joint_history,
            actuals,
            pool_size=25,
            min_history_days=0,
            name="joint_lstm_xlstm_all_vote25_reference",
        ),
    ]

    # E94: cross-strategy multi-pool aggregation (majority / meta-of-strategies).
    # Pull the strongest single-pool SOTA candidates across multiple eras
    # (E72 / E77 / E78 / E79 / E88 / E92 / E93) and combine them.
    _multi_pool_names = [
        "zone24_meta2_K10_top4_decay08_mean_20",  # E88 size=20 mean SOTA
        "blend_blk3_lstm_only_22",  # E92 size=22 jackpot SOTA
        "recency_top5_K7_20",  # E93 daily-winner picker
        "lstm_sel25_25",  # E72 size=25 jackpot
        "lstm_sel_prod_b3_25",  # E78 prod-score size=25
        "lstm_staple_b1_sel28_overdue7_35",  # E79 size=35 jackpot
        "lstm_sel30_overdue5_35",  # E77 size=35 mean
    ]
    _multi_pool_constituents = [r for r in pool_results if r.name in _multi_pool_names]
    if len(_multi_pool_constituents) >= 3:
        # Majority threshold sweep: K out of M=7 pools must contain a number.
        # K=4/7 gives ~25 numbers (medium-confidence jackpot candidate).
        # K=5/7 gives ~17 numbers (high-confidence smaller pool).
        # K=3/7 gives ~32 numbers (broader jackpot bet).
        for thresh, label_suffix in [(3, "K3"), (4, "K4"), (5, "K5"), (6, "K6")]:
            pool_results.append(
                walk_forward_multi_pool_majority(
                    _multi_pool_constituents,
                    actuals,
                    min_pools=thresh,
                    pool_size_cap=None,
                    name=f"multi_majority_{label_suffix}_of_M7",
                )
            )
        # Capped variants — ensure exactly N numbers (truncate by vote).
        for thresh, cap, suffix in [
            (3, 30, "K3_cap30"),
            (4, 25, "K4_cap25"),
            (5, 22, "K5_cap22"),
            (5, 20, "K5_cap20"),
        ]:
            pool_results.append(
                walk_forward_multi_pool_majority(
                    _multi_pool_constituents,
                    actuals,
                    min_pools=thresh,
                    pool_size_cap=cap,
                    name=f"multi_majority_{suffix}",
                )
            )
        # Meta-of-strategies — dynamically pick the recently-best constituent.
        for hw, sc, suffix in [
            (7, "mean", "K7_mean"),
            (10, "mean", "K10_mean"),
            (5, "mean", "K5_mean"),
            (10, "p_ge10", "K10_pge10"),
            (14, "p_ge8", "K14_pge8"),
        ]:
            pool_results.append(
                walk_forward_meta_of_strategies_pool(
                    _multi_pool_constituents,
                    actuals,
                    history_window=hw,
                    scoring=sc,
                    fallback_idx=0,
                    name=f"meta3_{suffix}",
                )
            )

    today_labels_top3, today_pool_top3 = todays_topk_pool(
        lstm_history,
        today_lstm,
        actuals,
        date=date,
        top_k=3,
        pool_size=20,
        min_label_history=5,
    )
    today_labels_top5, today_pool_top5 = todays_topk_pool(
        lstm_history,
        today_lstm,
        actuals,
        date=date,
        top_k=5,
        pool_size=20,
        min_label_history=5,
    )
    today_sweet_labels, today_sweet_pool = fixed_filter_pool(
        today_lstm,
        predicate=lambda cfg: cfg.hidden == 256 or cfg.window == 50,
        pool_size=20,
    )
    today_combo_labels, today_combo_pool = fixed_filter_pool(
        today_lstm,
        predicate=lambda cfg: cfg.hidden in {256, 512} or cfg.window in {15, 50},
        pool_size=20,
    )
    today_joint_pool = (
        build_vote_pool(today_combined, sorted(today_combined), pool_size=20)
        if today_combined
        else set()
    )

    # E67/E68/E70: today's supplement pools at 20, 22, 25 numbers
    today_cold_numbers = _compute_cold_numbers(actuals, before_date=date, window=30)
    today_cold_numbers_cw60 = _compute_cold_numbers(
        actuals, before_date=date, window=60
    )
    today_overdue_numbers = _compute_overdue_numbers(actuals, before_date=date)
    today_combo_core = build_vote_pool(today_lstm, today_combo_labels, pool_size=15)
    today_cold5 = [n for n in today_cold_numbers if n not in today_combo_core][:5]
    today_core15_cold5_pool = today_combo_core | set(today_cold5)
    today_sweet_core = build_vote_pool(today_lstm, today_sweet_labels, pool_size=15)
    today_sweet_cold5 = [n for n in today_cold_numbers if n not in today_sweet_core][:5]
    today_h256w50_core15_cold5_pool = today_sweet_core | set(today_sweet_cold5)
    # E68: 22 numbers
    today_vote22_pool = build_vote_pool(today_lstm, today_combo_labels, pool_size=22)
    today_core17 = build_vote_pool(today_lstm, today_combo_labels, pool_size=17)
    today_core17_cold5 = [n for n in today_cold_numbers if n not in today_core17][:5]
    today_core17_cold5_pool = today_core17 | set(today_core17_cold5)
    # E68: 25 numbers
    today_vote25_pool = build_vote_pool(today_lstm, today_combo_labels, pool_size=25)
    today_core20 = build_vote_pool(today_lstm, today_combo_labels, pool_size=20)
    today_core20_cold5 = [n for n in today_cold_numbers if n not in today_core20][:5]
    today_core20_cold5_pool = today_core20 | set(today_core20_cold5)
    # E70: overdue supplement for 25号
    today_core20_overdue5 = [n for n in today_overdue_numbers if n not in today_core20][
        :5
    ]
    today_core20_overdue5_25_pool = today_core20 | set(today_core20_overdue5)

    # E90: today's sparse statistical pools (NPTS-only, then LSTM-core + NPTS supplement).
    # Sparse predictions live in `<date_dir>/sparse_predictions.csv` produced by
    # ``Tools/sparse_stat_predictor.py``. Croston/ADIDA/IMAPA all collapse to the
    # same top-20 on KL8 binary data, so by default we only consume NPTS — the
    # one sparse model with non-degenerate per-number scores. The supplement
    # falls back to overdue numbers when sparse output is missing.
    today_sparse_preds = read_sparse_predictions(
        date_dir / "sparse_predictions.csv",
        prefix="S",
    )
    today_npts_preds = {
        label: nums for label, nums in today_sparse_preds.items() if "NPTS" in label
    }
    today_sparse_all_pool = (
        build_vote_pool(
            today_sparse_preds,
            sorted(today_sparse_preds),
            pool_size=25,
        )
        if today_sparse_preds
        else set()
    )
    today_npts_only_20_pool = (
        build_vote_pool(
            today_npts_preds,
            sorted(today_npts_preds),
            pool_size=20,
        )
        if today_npts_preds
        else set()
    )
    today_npts_only_25_pool = (
        build_vote_pool(
            today_npts_preds,
            sorted(today_npts_preds),
            pool_size=25,
        )
        if today_npts_preds
        else set()
    )

    def _today_npts_supplement_pool(core: set[int], total_size: int) -> set[int]:
        """LSTM core + NPTS-distinct numbers (fallback to overdue)."""
        npts_votes: Counter = Counter()
        for nums in today_npts_preds.values():
            npts_votes.update(nums)
        sparse_supp_sorted = sorted(
            (n for n in npts_votes if n not in core),
            key=lambda n: (-npts_votes[n], n),
        )
        supp = list(sparse_supp_sorted[: total_size - len(core)])
        if len(supp) < total_size - len(core):
            for n in today_overdue_numbers:
                if len(supp) >= total_size - len(core):
                    break
                if n not in core and n not in supp:
                    supp.append(n)
        return core | set(supp)

    today_core17_npts3_20_pool = _today_npts_supplement_pool(today_core17, 20)
    today_core15_npts5_20_pool = _today_npts_supplement_pool(
        build_vote_pool(today_lstm, today_combo_labels, pool_size=15),
        20,
    )
    today_core20_npts5_25_pool = _today_npts_supplement_pool(today_core20, 25)
    today_core17_npts5_22_pool = _today_npts_supplement_pool(today_core17, 22)

    # E91: today's NeuralForecast pools (DeepAR + NHITS + PatchTST)
    today_nf_preds = read_nf_predictions(date_dir / "nf_predictions.csv", prefix="N")
    today_deepar_preds = {
        label: nums for label, nums in today_nf_preds.items() if "DeepAR" in label
    }
    today_nf_all_vote_20_pool = (
        build_vote_pool(
            today_nf_preds,
            sorted(today_nf_preds),
            pool_size=20,
        )
        if today_nf_preds
        else set()
    )
    today_nf_all_vote_25_pool = (
        build_vote_pool(
            today_nf_preds,
            sorted(today_nf_preds),
            pool_size=25,
        )
        if today_nf_preds
        else set()
    )
    today_deepar_only_20_pool = (
        build_vote_pool(
            today_deepar_preds,
            sorted(today_deepar_preds),
            pool_size=20,
        )
        if today_deepar_preds
        else set()
    )

    def _today_nf_supplement_pool(
        core: set[int],
        total_size: int,
        nf_subset: dict[str, set[int]] | None = None,
    ) -> set[int]:
        """LSTM core + NF-distinct numbers (fallback to overdue)."""
        source_preds = nf_subset if nf_subset is not None else today_nf_preds
        nf_votes: Counter = Counter()
        for nums in source_preds.values():
            nf_votes.update(nums)
        nf_supp_sorted = sorted(
            (n for n in nf_votes if n not in core),
            key=lambda n: (-nf_votes[n], n),
        )
        supp = list(nf_supp_sorted[: total_size - len(core)])
        if len(supp) < total_size - len(core):
            for n in today_overdue_numbers:
                if len(supp) >= total_size - len(core):
                    break
                if n not in core and n not in supp:
                    supp.append(n)
        return core | set(supp)

    today_core17_nf3_20_pool = _today_nf_supplement_pool(today_core17, 20)
    today_core15_nf5_20_pool = _today_nf_supplement_pool(
        build_vote_pool(today_lstm, today_combo_labels, pool_size=15),
        20,
    )
    today_core20_nf5_25_pool = _today_nf_supplement_pool(today_core20, 25)
    today_core17_nf5_22_pool = _today_nf_supplement_pool(today_core17, 22)
    today_core17_deepar3_20_pool = _today_nf_supplement_pool(
        today_core17,
        20,
        nf_subset=today_deepar_preds,
    )
    # E70: mixed cold3+overdue2 for 25号
    _today_cold3_set: set[int] = set()
    for n in today_cold_numbers:
        if len(_today_cold3_set) >= 3:
            break
        if n not in today_core20:
            _today_cold3_set.add(n)
    _today_overdue2_set: set[int] = set()
    for n in today_overdue_numbers:
        if len(_today_overdue2_set) >= 2:
            break
        if n not in today_core20 and n not in _today_cold3_set:
            _today_overdue2_set.add(n)
    today_core20_cold3_overdue2_25_pool = (
        today_core20 | _today_cold3_set | _today_overdue2_set
    )
    # E70: recent-10 scoring for 25号 (rank by last-10 ge8)
    _recent10_hits: dict[str, list[int]] = defaultdict(list)
    for d in sorted(lstm_history):
        if d >= date:
            continue
        actual_d = actuals.get(d)
        if not actual_d:
            continue
        for label, nums in lstm_history[d].items():
            if _label_predicate(
                label, lambda cfg: cfg.hidden in {256, 512} or cfg.window in {15, 50}
            ):
                _recent10_hits[label].append(len(nums & actual_d))
    # keep only last 10 per label
    _recent10_hits_trimmed: dict[str, list[int]] = {
        k: v[-10:] for k, v in _recent10_hits.items()
    }
    _recent_scored = sorted(
        (
            (sum(1 for h in hits if h >= 8) / len(hits), sum(hits) / len(hits), label)
            for label, hits in _recent10_hits_trimmed.items()
            if label in today_lstm and hits
        ),
        reverse=True,
    )
    today_recent_labels = (
        [label for _, _, label in _recent_scored]
        if _recent_scored
        else today_combo_labels
    )
    today_recent_core20 = build_vote_pool(today_lstm, today_recent_labels, pool_size=20)
    today_recent_cold5 = [
        n for n in today_cold_numbers if n not in today_recent_core20
    ][:5]
    today_recent10_core20_cold5_25_pool = today_recent_core20 | set(today_recent_cold5)
    # E70: joint LSTM+xLSTM core + cold for 25号
    _joint_combo_labels = sorted(
        label
        for label in today_combined
        if _label_predicate(
            label, lambda cfg: cfg.hidden in {256, 512} or cfg.window in {15, 50}
        )
    )
    today_joint_core20 = (
        build_vote_pool(today_combined, _joint_combo_labels, pool_size=20)
        if _joint_combo_labels
        else today_core20
    )
    today_joint_cold5_25 = [
        n for n in today_cold_numbers if n not in today_joint_core20
    ][:5]
    today_joint_core20_cold5_25_pool = today_joint_core20 | set(today_joint_cold5_25)
    # E70: h=256 all windows vote to 25
    _h256_labels = sorted(
        label
        for label in today_lstm
        if _label_predicate(label, lambda cfg: cfg.hidden == 256)
    )
    today_h256_all_vote25_pool = (
        build_vote_pool(today_lstm, _h256_labels, pool_size=25)
        if _h256_labels
        else set()
    )
    # E70: h=256/512/1024 vote to 25
    _h256_512_1024_labels = sorted(
        label
        for label in today_lstm
        if _label_predicate(label, lambda cfg: cfg.hidden in {256, 512, 1024})
    )
    today_h256_512_1024_vote25_pool = (
        build_vote_pool(today_lstm, _h256_512_1024_labels, pool_size=25)
        if _h256_512_1024_labels
        else set()
    )
    # E70: core22 + cold3 for 25号
    today_core22 = build_vote_pool(today_lstm, today_combo_labels, pool_size=22)
    today_cold3_for_core22 = [n for n in today_cold_numbers if n not in today_core22][
        :3
    ]
    today_core22_cold3_25_pool = today_core22 | set(today_cold3_for_core22)
    # E70: cold window=60 for 25号
    today_core20_cw60_cold5 = [
        n for n in today_cold_numbers_cw60 if n not in today_core20
    ][:5]
    today_core20_cold5_cw60_25_pool = today_core20 | set(today_core20_cw60_cold5)
    # E70: 22号 overdue supplement
    today_core17_overdue5 = [n for n in today_overdue_numbers if n not in today_core17][
        :5
    ]
    today_core17_overdue5_22_pool = today_core17 | set(today_core17_overdue5)
    # E70: 22号 recent-10 scoring + cold supplement
    today_recent_core17 = build_vote_pool(today_lstm, today_recent_labels, pool_size=17)
    today_recent_cold5_22 = [
        n for n in today_cold_numbers if n not in today_recent_core17
    ][:5]
    today_recent10_core17_cold5_22_pool = today_recent_core17 | set(
        today_recent_cold5_22
    )
    # E70: 22号 joint LSTM+xLSTM core + cold
    today_joint_core17 = (
        build_vote_pool(today_combined, _joint_combo_labels, pool_size=17)
        if _joint_combo_labels
        else today_core17
    )
    today_joint_cold5_22 = [
        n for n in today_cold_numbers if n not in today_joint_core17
    ][:5]
    today_joint_core17_cold5_22_pool = today_joint_core17 | set(today_joint_cold5_22)
    # E70: vote-replace strategies (today)
    _today_vote25_ordered, _ = build_vote_pool_ordered(
        today_lstm, today_combo_labels, pool_size=25
    )
    _today_vote22_ordered, _ = build_vote_pool_ordered(
        today_lstm, today_combo_labels, pool_size=22
    )

    def _today_replace_pool(
        ordered: list[int], n_replace: int, source: str, pool_size: int
    ) -> set[int]:
        keep = set(ordered[: pool_size - n_replace])
        replaceable = set(ordered[pool_size - n_replace :])
        candidates = today_cold_numbers if source == "cold" else today_overdue_numbers
        replacements: list[int] = []
        for n in candidates:
            if len(replacements) >= n_replace:
                break
            if n not in keep and n not in replaceable:
                replacements.append(n)
        pool = keep | set(replacements)
        for n in replaceable:
            if len(pool) >= pool_size:
                break
            pool.add(n)
        return pool

    today_vote25_replace3_cold_pool = _today_replace_pool(
        _today_vote25_ordered, 3, "cold", 25
    )
    today_vote25_replace5_cold_pool = _today_replace_pool(
        _today_vote25_ordered, 5, "cold", 25
    )
    today_vote25_replace3_overdue_pool = _today_replace_pool(
        _today_vote25_ordered, 3, "overdue", 25
    )
    today_vote22_replace3_cold_pool = _today_replace_pool(
        _today_vote22_ordered, 3, "cold", 22
    )
    # E71: precision-weighted today's pool
    _today_prec = _compute_precision_weights(
        lstm_history, actuals, before_date=date, shrink_alpha=0.7
    )
    _today_prec_a05 = _compute_precision_weights(
        lstm_history, actuals, before_date=date, shrink_alpha=0.5
    )

    def _today_prec_pool(
        labels: list[str],
        preds: dict[str, set[int]],
        pool_size: int,
        prec_w: dict[int, float],
    ) -> set[int]:
        wt: Counter = Counter()
        for label in labels:
            for n in preds.get(label, set()):
                wt[n] += prec_w[n]
        ordered = sorted(wt, key=lambda n: (-wt[n], n))
        return set(ordered[:pool_size])

    today_prec_weighted_25_pool = _today_prec_pool(
        today_combo_labels, today_lstm, 25, _today_prec
    )
    today_prec_weighted_25_a05_pool = _today_prec_pool(
        today_combo_labels, today_lstm, 25, _today_prec_a05
    )
    today_prec_weighted_22_pool = _today_prec_pool(
        today_combo_labels, today_lstm, 22, _today_prec
    )

    def _today_prec_filter_pool(
        labels: list[str],
        preds: dict[str, set[int]],
        pool_size: int,
        min_p: float,
        prec_w: dict[int, float],
    ) -> set[int]:
        _top, _ranked = build_vote_pool_ordered(preds, labels, pool_size=pool_size + 20)
        pool: list[int] = []
        for n in _top + [x for x in _ranked if x not in _top]:
            if len(pool) >= pool_size:
                break
            if n not in pool and prec_w[n] >= min_p:
                pool.append(n)
        for n in _ranked:
            if len(pool) >= pool_size:
                break
            if n not in pool:
                pool.append(n)
        return set(pool[:pool_size])

    today_prec_filter20_25_pool = _today_prec_filter_pool(
        today_combo_labels, today_lstm, 25, 0.20, _today_prec
    )
    today_prec_filter22_25_pool = _today_prec_filter_pool(
        today_combo_labels, today_lstm, 25, 0.22, _today_prec
    )
    today_prec_filter20_22_pool = _today_prec_filter_pool(
        today_combo_labels, today_lstm, 22, 0.20, _today_prec
    )

    # E72: selectivity pool — today's computation
    _sota_pred = lambda cfg: cfg.hidden in {256, 512, 1024} and cfg.window in {
        10,
        15,
        40,
        50,
    }
    _sota_labels_e72 = sorted(l for l in today_lstm if _label_predicate(l, _sota_pred))
    _n_sota = len(_sota_labels_e72)
    _n_all = len(today_lstm)
    _sota_v: Counter[int] = Counter()
    _all_v: Counter[int] = Counter()
    for _l in _sota_labels_e72:
        _sota_v.update(today_lstm[_l])
    for _l in today_lstm:
        _all_v.update(today_lstm[_l])
    _sel_score = {
        n: (_sota_v[n] / _n_sota) * (1.0 - _all_v[n] / _n_all)
        if _n_sota and _n_all
        else 0.0
        for n in range(1, NUMBER_UNIVERSE + 1)
    }
    _sel_ordered = sorted(
        range(1, NUMBER_UNIVERSE + 1), key=lambda n: (-_sel_score[n], n)
    )
    _cold_today = _compute_cold_numbers(actuals, before_date=date)

    def _today_sel_pool(core_size: int, n_cold: int) -> set[int]:
        core = _sel_ordered[:core_size]
        cold = [n for n in _cold_today if n not in set(core)][:n_cold]
        return set(core) | set(cold)

    today_sel20_cold5_25_pool = _today_sel_pool(20, 5)
    today_sel22_cold3_25_pool = _today_sel_pool(22, 3)
    today_sel25_25_pool = _today_sel_pool(25, 0)
    today_sel17_cold5_22_pool = _today_sel_pool(17, 5)
    today_sel20_cold2_22_pool = _today_sel_pool(20, 2)

    # E92: today's score-blend pools (LSTM-sel-staple ± NF / sparse / AG)
    today_nf_scores = read_score_csv(date_dir / "nf_scores.csv")
    today_sparse_scores = read_score_csv(date_dir / "sparse_scores.csv")
    _today_ag_rate_for_blend = _load_ag_rate(date_dir)
    _today_persistence_for_blend = _compute_prediction_persistence(
        lstm_history,
        before_date=date,
    )
    _today_neg_edge_for_blend = _compute_negative_edge_score(
        lstm_history,
        actuals,
        before_date=date,
        lookback_draws=60,
    )

    def _today_blend_pool(
        pool_size: int,
        w_lstm_sel: float,
        w_nhits: float,
        w_patchtst: float,
        w_npts: float,
        w_ag: float,
        persistence_penalty: float = 1.0,
        blacklist_size: int = 0,
    ) -> set[int]:
        """Today's z-normalised score-blend pool — mirrors walk_forward_score_blend_pool."""
        n_l_sota = _n_sota or 1
        n_l_all = _n_all or 1
        if blacklist_size > 0:
            blacklist = set(
                sorted(
                    _today_neg_edge_for_blend,
                    key=lambda n: (-_today_neg_edge_for_blend[n], n),
                )[:blacklist_size]
            )
        else:
            blacklist = set()
        lstm_raw = {
            n: (
                (_sota_v[n] / n_l_sota)
                * (1.0 - _all_v[n] / n_l_all)
                * _staple_penalty_factor(
                    _today_persistence_for_blend[n],
                    penalty=persistence_penalty,
                )
            )
            for n in range(1, NUMBER_UNIVERSE + 1)
        }
        lstm_z = _z_normalize(lstm_raw)
        nhits_z = _z_normalize(
            next((s for k, s in today_nf_scores.items() if "NHITS" in k), {})
        )
        patchtst_z = _z_normalize(
            next((s for k, s in today_nf_scores.items() if "PatchTST" in k), {})
        )
        npts_z = _z_normalize(
            next((s for k, s in today_sparse_scores.items() if "NPTS" in k), {})
        )
        ag_z = _z_normalize(_today_ag_rate_for_blend)
        total = {
            n: (
                w_lstm_sel * lstm_z[n]
                + w_nhits * nhits_z[n]
                + w_patchtst * patchtst_z[n]
                + w_npts * npts_z[n]
                + w_ag * ag_z[n]
            )
            for n in range(1, NUMBER_UNIVERSE + 1)
            if n not in blacklist
        }
        ordered = sorted(total, key=lambda n: (-total[n], n))
        return set(ordered[:pool_size])

    today_blend_blk3_lstm_only_22_pool = _today_blend_pool(
        22,
        1.0,
        0.0,
        0.0,
        0.0,
        0.0,
        persistence_penalty=0.75,
        blacklist_size=3,
    )
    today_blend_blk3_lstm_only_20_pool = _today_blend_pool(
        20,
        1.0,
        0.0,
        0.0,
        0.0,
        0.0,
        persistence_penalty=0.75,
        blacklist_size=3,
    )
    today_blend_blk3_lstm_nf_22_pool = _today_blend_pool(
        22,
        1.0,
        0.5,
        0.3,
        0.0,
        0.0,
        persistence_penalty=0.75,
        blacklist_size=3,
    )
    today_blend_lstm_nf_npts_25_pool = _today_blend_pool(
        25,
        1.0,
        0.5,
        0.3,
        0.2,
        0.0,
        persistence_penalty=1.0,
        blacklist_size=0,
    )
    today_blend_lstm_only_22_pool = _today_blend_pool(
        22,
        1.0,
        0.0,
        0.0,
        0.0,
        0.0,
        persistence_penalty=1.0,
        blacklist_size=0,
    )

    # E93: today's recency-winner pools — pick top-K LSTM configs by mean
    # hits over last `lookback` days, vote-merge their predictions to size N.
    def _today_recency_winner_pool(
        config_top_k: int,
        lookback: int,
        pool_size: int,
        sota_only: bool = False,
    ) -> tuple[list[str], set[int]]:
        dates_sorted = sorted(lstm_history)
        prior_dates = [d for d in dates_sorted if d < date][-lookback:]
        sum_hits: dict[str, int] = {}
        n_seen: dict[str, int] = {}
        sota_filter = (
            (
                lambda lab: any(  # noqa: E731
                    _label_predicate(
                        lab,
                        lambda cfg: cfg.hidden in {256, 512, 1024}
                        and cfg.window in {10, 15, 40, 50},
                    )
                    for _ in [1]
                )
            )
            if sota_only
            else None
        )
        for d in prior_dates:
            actual_d = actuals.get(d)
            if not actual_d:
                continue
            for label, nums in lstm_history.get(d, {}).items():
                if sota_only:
                    try:
                        cfg = parse_cfg(label)
                    except ValueError:
                        continue
                    if not (
                        cfg.hidden in {256, 512, 1024}
                        and cfg.window in {10, 15, 40, 50}
                    ):
                        continue
                sum_hits[label] = sum_hits.get(label, 0) + len(nums & actual_d)
                n_seen[label] = n_seen.get(label, 0) + 1
        scored: list[tuple[float, int, str]] = []
        for label, hit_sum in sum_hits.items():
            if label not in today_lstm:
                continue
            n = n_seen.get(label, 0)
            if n == 0:
                continue
            scored.append((hit_sum / n, n, label))
        scored.sort(key=lambda row: (-row[0], -row[1], row[2]))
        picked = [row[2] for row in scored[:config_top_k]]
        if not picked:
            picked = sorted(today_lstm)[:config_top_k]
        pool = build_vote_pool(today_lstm, picked, pool_size=pool_size)
        return picked, pool

    today_recency_top5_K7_20_labels, today_recency_top5_K7_20_pool = (
        _today_recency_winner_pool(5, 7, 20)
    )
    today_recency_top5_K14_20_labels, today_recency_top5_K14_20_pool = (
        _today_recency_winner_pool(5, 14, 20)
    )
    today_recency_top7_K7_20_labels, today_recency_top7_K7_20_pool = (
        _today_recency_winner_pool(7, 7, 20)
    )
    today_recency_top5_K7_22_labels, today_recency_top5_K7_22_pool = (
        _today_recency_winner_pool(5, 7, 22)
    )
    today_recency_top7_K7_25_labels, today_recency_top7_K7_25_pool = (
        _today_recency_winner_pool(7, 7, 25)
    )
    today_recency_top10_K10_25_labels, today_recency_top10_K10_25_pool = (
        _today_recency_winner_pool(10, 10, 25)
    )
    today_recency_top1_K3_20_labels, today_recency_top1_K3_20_pool = (
        _today_recency_winner_pool(1, 3, 20)
    )
    today_recency_top3_K10_20_labels, today_recency_top3_K10_20_pool = (
        _today_recency_winner_pool(3, 10, 20)
    )

    # E75: overdue supplement to selectivity core
    _today_overdue_numbers_for_sel = _compute_overdue_numbers(actuals, before_date=date)

    def _today_sel_overdue_pool(core_size: int, n_ov: int, n_c: int = 0) -> set[int]:
        core = set(_sel_ordered[:core_size])
        supp: set[int] = set()
        if n_c > 0:
            for n in _cold_today:
                if len(supp) >= n_c:
                    break
                if n not in core:
                    supp.add(n)
        for n in _today_overdue_numbers_for_sel:
            if len(supp) >= n_c + n_ov:
                break
            if n not in core and n not in supp:
                supp.add(n)
        return core | supp

    today_sel22_overdue3_25_pool = _today_sel_overdue_pool(22, 3, 0)
    today_sel20_overdue5_25_pool = _today_sel_overdue_pool(20, 5, 0)
    today_sel20_cold2_overdue3_25_pool = _today_sel_overdue_pool(20, 3, 2)

    # E76: expanded pool sizes (28/30) — selectivity tail adds real value
    today_sel25_overdue3_28_pool = _today_sel_overdue_pool(25, 3, 0)
    today_sel23_overdue5_28_pool = _today_sel_overdue_pool(23, 5, 0)
    today_sel27_overdue3_30_pool = _today_sel_overdue_pool(27, 3, 0)
    today_sel25_overdue5_30_pool = _today_sel_overdue_pool(25, 5, 0)

    # E77: push pool to size=32/35 — testing selectivity tail beyond position 30
    today_sel29_overdue3_32_pool = _today_sel_overdue_pool(29, 3, 0)
    today_sel27_overdue5_32_pool = _today_sel_overdue_pool(27, 5, 0)
    today_sel30_overdue2_32_pool = _today_sel_overdue_pool(30, 2, 0)
    today_sel30_overdue5_35_pool = _today_sel_overdue_pool(30, 5, 0)
    today_sel32_overdue3_35_pool = _today_sel_overdue_pool(32, 3, 0)

    # E79: cross-day staple penalty on top of E72 selectivity.
    _today_prediction_persistence = _compute_prediction_persistence(
        lstm_history, before_date=date
    )

    def _today_staple_sel_overdue_pool(
        core_size: int, n_ov: int, penalty: float
    ) -> set[int]:
        staple_score = {
            n: _sel_score[n]
            * _staple_penalty_factor(
                _today_prediction_persistence[n],
                penalty=penalty,
            )
            for n in range(1, NUMBER_UNIVERSE + 1)
        }
        staple_ordered = sorted(
            range(1, NUMBER_UNIVERSE + 1), key=lambda n: (-staple_score[n], n)
        )
        core = set(staple_ordered[:core_size])
        supp: set[int] = set()
        for n in _today_overdue_numbers_for_sel:
            if len(supp) >= n_ov:
                break
            if n not in core:
                supp.add(n)
        return core | supp

    today_staple_b1_sel15_overdue5_20_pool = _today_staple_sel_overdue_pool(15, 5, 1.0)
    today_staple_b075_sel15_overdue7_22_pool = _today_staple_sel_overdue_pool(
        15, 7, 0.75
    )
    today_staple_b075_sel21_overdue7_28_pool = _today_staple_sel_overdue_pool(
        21, 7, 0.75
    )
    today_staple_b2_sel23_overdue7_30_pool = _today_staple_sel_overdue_pool(23, 7, 2.0)
    today_staple_b075_sel25_overdue7_32_pool = _today_staple_sel_overdue_pool(
        25, 7, 0.75
    )
    today_staple_b025_sel28_overdue7_35_pool = _today_staple_sel_overdue_pool(
        28, 7, 0.25
    )
    today_staple_b1_sel28_overdue7_35_pool = _today_staple_sel_overdue_pool(28, 7, 1.0)

    # E80: hard blacklist top-K negative-edge staples (persistence × max(0, baseline - hit_rate)).
    def _today_blacklist_pool(
        core_size: int,
        n_ov: int,
        blacklist_size: int,
        penalty: float,
        edge_lookback: int = 60,
    ) -> set[int]:
        neg_edge = _compute_negative_edge_score(
            lstm_history,
            actuals,
            before_date=date,
            lookback_draws=edge_lookback,
        )
        blacklist = set(
            sorted(neg_edge, key=lambda n: (-neg_edge[n], n))[:blacklist_size]
        )
        scores = {
            n: _sel_score[n]
            * _staple_penalty_factor(
                _today_prediction_persistence[n],
                penalty=penalty,
            )
            for n in range(1, NUMBER_UNIVERSE + 1)
            if n not in blacklist
        }
        ordered = sorted(scores, key=lambda n: (-scores[n], n))
        core = set(ordered[:core_size])
        supp: set[int] = set()
        for n in _today_overdue_numbers_for_sel:
            if len(supp) >= n_ov:
                break
            if n in core or n in blacklist:
                continue
            supp.add(n)
        return core | supp

    today_blk5_sel15_overdue5_20_pool = _today_blacklist_pool(15, 5, 5, 1.0)
    today_blk8_sel15_overdue5_20_pool = _today_blacklist_pool(15, 5, 8, 1.0)
    today_blk5_sel15_overdue7_22_pool = _today_blacklist_pool(15, 7, 5, 0.75)
    today_blk8_sel15_overdue7_22_pool = _today_blacklist_pool(15, 7, 8, 0.75)
    today_blk5_lb30_sel15_overdue7_22_pool = _today_blacklist_pool(
        15, 7, 5, 0.75, edge_lookback=30
    )
    today_blk6_sel18_overdue7_25_pool = _today_blacklist_pool(18, 7, 6, 0.5)
    today_blk10_sel18_overdue7_25_pool = _today_blacklist_pool(18, 7, 10, 0.5)
    today_blk6_lb30_sel18_overdue7_25_pool = _today_blacklist_pool(
        18, 7, 6, 0.5, edge_lookback=30
    )
    today_blk6_sel21_overdue7_28_pool = _today_blacklist_pool(21, 7, 6, 0.5)
    today_blk10_sel21_overdue7_28_pool = _today_blacklist_pool(21, 7, 10, 0.5)
    today_blk8_sel23_overdue7_30_pool = _today_blacklist_pool(23, 7, 8, 0.75)
    today_blk12_sel23_overdue7_30_pool = _today_blacklist_pool(23, 7, 12, 0.75)
    today_blk10_sel25_overdue7_32_pool = _today_blacklist_pool(25, 7, 10, 0.5)
    today_blk14_sel25_overdue7_32_pool = _today_blacklist_pool(25, 7, 14, 0.75)
    today_blk10_sel28_overdue7_35_pool = _today_blacklist_pool(28, 7, 10, 0.25)
    today_blk14_sel28_overdue7_35_pool = _today_blacklist_pool(28, 7, 14, 0.5)
    # E81: size=20 density sweep
    today_staple_b15_sel15_overdue5_20_pool = _today_staple_sel_overdue_pool(15, 5, 1.5)
    today_staple_b2_sel15_overdue5_20_pool = _today_staple_sel_overdue_pool(15, 5, 2.0)
    today_staple_b3_sel15_overdue5_20_pool = _today_staple_sel_overdue_pool(15, 5, 3.0)
    today_staple_b1_sel16_overdue4_20_pool = _today_staple_sel_overdue_pool(16, 4, 1.0)
    today_staple_b1_sel17_overdue3_20_pool = _today_staple_sel_overdue_pool(17, 3, 1.0)
    today_staple_b1_sel14_overdue6_20_pool = _today_staple_sel_overdue_pool(14, 6, 1.0)
    today_staple_b15_sel16_overdue4_20_pool = _today_staple_sel_overdue_pool(16, 4, 1.5)
    today_staple_b15_sel17_overdue3_20_pool = _today_staple_sel_overdue_pool(17, 3, 1.5)
    today_staple_b1_sel18_overdue2_20_pool = _today_staple_sel_overdue_pool(18, 2, 1.0)
    today_staple_b1_sel20_20_pool = _today_staple_sel_overdue_pool(20, 0, 1.0)
    today_blk3_sel15_overdue5_20_pool = _today_blacklist_pool(15, 5, 3, 0.75)
    today_blk4_sel15_overdue5_20_pool = _today_blacklist_pool(15, 5, 4, 0.75)

    # E82: AG-LSTM joint selectivity — load today's AG consensus rate
    today_ag_rate = _load_ag_rate(date_dir)

    def _today_ag_joint_pool(
        core_size: int,
        n_ag_supp: int,
        n_ov: int,
        ag_beta: float,
        penalty: float,
    ) -> set[int]:
        staple_scores = {
            n: _sel_score[n]
            * _staple_penalty_factor(_today_prediction_persistence[n], penalty=penalty)
            for n in range(1, NUMBER_UNIVERSE + 1)
        }
        if n_ag_supp > 0:
            # Mode B: LSTM core + AG supplement
            core = set(
                sorted(staple_scores, key=lambda n: (-staple_scores[n], n))[:core_size]
            )
            ag_supp: set[int] = set()
            if today_ag_rate:
                ag_ordered = sorted(
                    range(1, NUMBER_UNIVERSE + 1),
                    key=lambda n: (-today_ag_rate.get(n, 0.0), n),
                )
                for n in ag_ordered:
                    if len(ag_supp) >= n_ag_supp:
                        break
                    if n not in core:
                        ag_supp.add(n)
            else:
                extra = sorted(staple_scores, key=lambda n: (-staple_scores[n], n))[
                    core_size : core_size + n_ag_supp
                ]
                ag_supp = set(extra)
        else:
            # Mode A: multiplicative AG boost
            if today_ag_rate and ag_beta > 0.0:
                baseline = 0.25
                scores = {
                    n: staple_scores[n]
                    * (
                        1.0
                        + ag_beta
                        * max(0.0, today_ag_rate.get(n, baseline) - baseline)
                        / baseline
                    )
                    for n in range(1, NUMBER_UNIVERSE + 1)
                }
            else:
                scores = staple_scores
            core = set(sorted(scores, key=lambda n: (-scores[n], n))[:core_size])
            ag_supp = set()
        ov_supp: set[int] = set()
        for n in _today_overdue_numbers_for_sel:
            if len(ov_supp) >= n_ov:
                break
            if n not in core and n not in ag_supp:
                ov_supp.add(n)
        return core | ag_supp | ov_supp

    # Mode A: beta-boost variants on E81 base (sel17+ov3)
    today_ag_lstm_beta05_sel17_ov3_20_pool = _today_ag_joint_pool(17, 0, 3, 0.5, 1.0)
    today_ag_lstm_beta10_sel17_ov3_20_pool = _today_ag_joint_pool(17, 0, 3, 1.0, 1.0)
    today_ag_lstm_beta20_sel17_ov3_20_pool = _today_ag_joint_pool(17, 0, 3, 2.0, 1.0)
    # Mode B: LSTM core + AG supplement
    today_ag_lstm_core16_ag4_20_pool = _today_ag_joint_pool(16, 4, 0, 0.0, 1.0)
    today_ag_lstm_core15_ag5_20_pool = _today_ag_joint_pool(15, 5, 0, 0.0, 1.0)
    today_ag_lstm_core14_ag3_ov3_20_pool = _today_ag_joint_pool(14, 3, 3, 0.0, 1.0)
    today_ag_lstm_core16_ag2_ov2_20_pool = _today_ag_joint_pool(16, 2, 2, 0.0, 1.0)

    # E82c: E80 blacklist + AG supplement today pools
    def _today_ag_blacklist_pool(
        core_size: int,
        n_ag_supp: int,
        n_ov: int,
        blacklist_size: int,
        penalty: float,
        edge_lookback: int = 60,
        pool_size: int | None = None,
    ) -> set[int]:
        target_size = (
            pool_size if pool_size is not None else (core_size + n_ag_supp + n_ov)
        )
        neg_edge = _compute_negative_edge_score(
            lstm_history,
            actuals,
            before_date=date,
            lookback_draws=edge_lookback,
        )
        blacklist = set(
            sorted(neg_edge, key=lambda n: (-neg_edge[n], n))[:blacklist_size]
        )
        scores = {
            n: _sel_score[n]
            * _staple_penalty_factor(
                _today_prediction_persistence[n],
                penalty=penalty,
            )
            for n in range(1, NUMBER_UNIVERSE + 1)
            if n not in blacklist
        }
        ordered = sorted(scores, key=lambda n: (-scores[n], n))
        core = set(ordered[:core_size])
        ag_supp: set[int] = set()
        if today_ag_rate and n_ag_supp > 0:
            ag_ordered = sorted(
                range(1, NUMBER_UNIVERSE + 1),
                key=lambda n: (-today_ag_rate.get(n, 0.0), n),
            )
            for n in ag_ordered:
                if len(ag_supp) >= n_ag_supp:
                    break
                if n in core or n in blacklist:
                    continue
                ag_supp.add(n)
        # Pad shortage from non-blacklisted residuals if AG missing or too few
        if len(ag_supp) < n_ag_supp:
            for n in ordered:
                if len(ag_supp) >= n_ag_supp:
                    break
                if n in core or n in ag_supp:
                    continue
                ag_supp.add(n)
        ov_supp: set[int] = set()
        for n in _today_overdue_numbers_for_sel:
            if len(ov_supp) >= n_ov:
                break
            if n in core or n in ag_supp or n in blacklist:
                continue
            ov_supp.add(n)
        pool = core | ag_supp | ov_supp
        # Final safety pad to exact target_size if any source under-supplied
        if len(pool) < target_size:
            for n in ordered:
                if len(pool) >= target_size:
                    break
                if n not in pool:
                    pool.add(n)
        return pool

    today_ag_blk3_core15_ag5_20_pool = _today_ag_blacklist_pool(15, 5, 0, 3, 0.75)
    today_ag_blk3_core15_ag3_ov2_20_pool = _today_ag_blacklist_pool(15, 3, 2, 3, 0.75)
    today_ag_blk3_core17_ag3_20_pool = _today_ag_blacklist_pool(17, 3, 0, 3, 0.75)
    today_ag_blk4_core14_ag4_ov2_20_pool = _today_ag_blacklist_pool(14, 4, 2, 4, 0.75)
    today_ag_blk5_core15_ag3_ov2_20_pool = _today_ag_blacklist_pool(15, 3, 2, 5, 0.75)
    today_ag_blk5_core15_ag5_20_pool = _today_ag_blacklist_pool(15, 5, 0, 5, 0.75)
    today_ag_blk3_core15_ag5_ov2_22_pool = _today_ag_blacklist_pool(15, 5, 2, 3, 0.75)
    today_ag_blk5_core15_ag4_ov3_22_pool = _today_ag_blacklist_pool(15, 4, 3, 5, 0.75)

    # E82e: AG-rate as Bayesian prior weight on LSTM selectivity-staple
    def _today_ag_weighted_pool(
        core_size: int,
        n_ov: int,
        blacklist_size: int,
        penalty: float,
        ag_prior_alpha: float,
        ag_prior_beta: float,
        edge_lookback: int = 60,
    ) -> set[int]:
        if blacklist_size > 0:
            neg_edge = _compute_negative_edge_score(
                lstm_history,
                actuals,
                before_date=date,
                lookback_draws=edge_lookback,
            )
            blacklist = set(
                sorted(neg_edge, key=lambda n: (-neg_edge[n], n))[:blacklist_size]
            )
        else:
            blacklist = set()
        max_ag = max(today_ag_rate.values()) if today_ag_rate else 0.0
        ag_norm = (
            {
                n: today_ag_rate.get(n, 0.0) / max_ag
                for n in range(1, NUMBER_UNIVERSE + 1)
            }
            if max_ag > 0
            else {n: 0.0 for n in range(1, NUMBER_UNIVERSE + 1)}
        )
        scores = {}
        for n in range(1, NUMBER_UNIVERSE + 1):
            if n in blacklist:
                continue
            staple = _sel_score[n] * _staple_penalty_factor(
                _today_prediction_persistence[n],
                penalty=penalty,
            )
            scores[n] = staple * (ag_prior_alpha + ag_prior_beta * ag_norm[n])
        ordered = sorted(scores, key=lambda n: (-scores[n], n))
        core = set(ordered[:core_size])
        ov_supp: set[int] = set()
        for n in _today_overdue_numbers_for_sel:
            if len(ov_supp) >= n_ov:
                break
            if n not in core and n not in blacklist:
                ov_supp.add(n)
        return core | ov_supp

    today_ag_weighted_a05b15_sel17_ov3_20_pool = _today_ag_weighted_pool(
        17, 3, 0, 1.0, 0.5, 1.5
    )
    today_ag_weighted_a03b20_sel17_ov3_20_pool = _today_ag_weighted_pool(
        17, 3, 0, 1.0, 0.3, 2.0
    )
    today_ag_w_blk3_a05b15_sel15_ov5_20_pool = _today_ag_weighted_pool(
        15, 5, 3, 0.75, 0.5, 1.5
    )
    today_ag_w_blk3_a05b15_sel17_ov5_22_pool = _today_ag_weighted_pool(
        17, 5, 3, 0.75, 0.5, 1.5
    )

    # E82f: tight pools (size=16, 18)
    today_lstm_blk3_sel15_overdue3_18_pool = _today_blacklist_pool(15, 3, 3, 0.75)
    today_lstm_blk3_sel16_overdue2_18_pool = _today_blacklist_pool(16, 2, 3, 0.75)
    today_lstm_staple_b1_sel16_overdue2_18_pool = _today_staple_sel_overdue_pool(
        16, 2, 1.0
    )
    today_lstm_staple_b1_sel14_overdue2_16_pool = _today_staple_sel_overdue_pool(
        14, 2, 1.0
    )
    today_lstm_blk3_sel14_overdue2_16_pool = _today_blacklist_pool(14, 2, 3, 0.75)
    today_ag_blk3_core15_ag3_18_pool = _today_ag_blacklist_pool(15, 3, 0, 3, 0.75)
    today_ag_blk3_core14_ag2_16_pool = _today_ag_blacklist_pool(14, 2, 0, 3, 0.75)

    # E85: Coverage-augmented today pools — force-include under-predicted high-hit-rate numbers
    _today_cov_score = _compute_coverage_gap_score(
        lstm_history,
        actuals,
        before_date=date,
        lookback_draws=60,
    )
    _today_cov_ordered = sorted(
        range(1, NUMBER_UNIVERSE + 1), key=lambda n: (-_today_cov_score[n], n)
    )

    def _today_coverage_pool(
        pool_size: int,
        n_coverage: int,
        n_ov: int,
        blacklist_size: int,
        penalty: float,
    ) -> set[int]:
        if blacklist_size > 0:
            neg_edge = _compute_negative_edge_score(
                lstm_history,
                actuals,
                before_date=date,
                lookback_draws=60,
            )
            blacklist = set(
                sorted(neg_edge, key=lambda n: (-neg_edge[n], n))[:blacklist_size]
            )
        else:
            blacklist = set()
        scores = {
            n: _sel_score[n]
            * _staple_penalty_factor(
                _today_prediction_persistence[n],
                penalty=penalty,
            )
            for n in range(1, NUMBER_UNIVERSE + 1)
            if n not in blacklist
        }
        ordered = sorted(scores, key=lambda n: (-scores[n], n))
        core_size = pool_size - n_coverage - n_ov
        core = set(ordered[:core_size])
        cov_supp: set[int] = set()
        for n in _today_cov_ordered:
            if len(cov_supp) >= n_coverage:
                break
            if n in core or n in blacklist:
                continue
            if _today_cov_score[n] <= 0:
                break
            cov_supp.add(n)
        ov_supp: set[int] = set()
        for n in _today_overdue_numbers_for_sel:
            if len(ov_supp) >= n_ov:
                break
            if n in core or n in blacklist or n in cov_supp:
                continue
            ov_supp.add(n)
        pool = core | cov_supp | ov_supp
        if len(pool) < pool_size:
            for n in ordered:
                if len(pool) >= pool_size:
                    break
                if n not in pool:
                    pool.add(n)
        return pool

    today_cov2_blk3_sel13_ov2_20_pool = _today_coverage_pool(20, 2, 2, 3, 0.75)
    today_cov3_blk3_sel12_ov2_20_pool = _today_coverage_pool(20, 3, 2, 3, 0.75)
    today_cov2_sel18_20_pool = _today_coverage_pool(20, 2, 0, 0, 1.0)
    today_cov3_sel17_20_pool = _today_coverage_pool(20, 3, 0, 0, 1.0)
    today_cov3_blk3_sel14_ov2_22_pool = _today_coverage_pool(22, 3, 2, 3, 0.75)
    today_cov5_blk3_sel12_ov2_22_pool = _today_coverage_pool(22, 5, 2, 3, 0.75)

    # E86: Pure statistical predictor today pools
    def _today_pure_stat_pool(
        method: str, pool_size: int, lookback: int, decay: float = 0.95
    ) -> set[int]:
        if method == "freq":
            scores = _compute_pure_freq_score(
                actuals, before_date=date, lookback_draws=lookback
            )
        else:
            scores = _compute_recency_decay_score(
                actuals, before_date=date, lookback_draws=lookback, decay=decay
            )
        ordered = sorted(range(1, NUMBER_UNIVERSE + 1), key=lambda n: (-scores[n], n))
        return set(ordered[:pool_size])

    today_freq30_pure_20_pool = _today_pure_stat_pool("freq", 20, 30)
    today_freq60_pure_20_pool = _today_pure_stat_pool("freq", 20, 60)
    today_recency_d095_pure_20_pool = _today_pure_stat_pool(
        "recency_decay", 20, 60, 0.95
    )
    today_recency_d080_pure_20_pool = _today_pure_stat_pool(
        "recency_decay", 20, 60, 0.80
    )

    # E84: Triple fusion today pool — LSTM + xLSTM + AG
    today_xlstm = read_predictions(date_dir / "xlstm_predictions.csv")

    def _today_triple_fusion_pool(
        pool_size: int,
        n_ov: int,
        blacklist_size: int,
        penalty: float,
        w_lstm: float,
        w_xlstm: float,
        w_ag: float,
        edge_lookback: int = 60,
    ) -> set[int]:
        if blacklist_size > 0:
            neg_edge = _compute_negative_edge_score(
                lstm_history,
                actuals,
                before_date=date,
                lookback_draws=edge_lookback,
            )
            blacklist = set(
                sorted(neg_edge, key=lambda n: (-neg_edge[n], n))[:blacklist_size]
            )
        else:
            blacklist = set()

        # LSTM staple-aware sel
        lstm_score = {
            n: _sel_score[n]
            * _staple_penalty_factor(
                _today_prediction_persistence[n],
                penalty=penalty,
            )
            for n in range(1, NUMBER_UNIVERSE + 1)
        }

        # xLSTM staple-aware sel
        x_sota = sorted(
            lab
            for lab in today_xlstm
            if _label_predicate(
                lab,
                lambda cfg: cfg.hidden in {256, 512, 1024}
                and cfg.window in {10, 15, 40, 50},
            )
        )
        if x_sota:
            n_x_sota = len(x_sota)
            n_x_all = len(today_xlstm)
            x_sota_v: Counter = Counter()
            x_all_v: Counter = Counter()
            for lab in x_sota:
                x_sota_v.update(today_xlstm[lab])
            for lab in today_xlstm:
                x_all_v.update(today_xlstm[lab])
            xlstm_score = {
                n: (x_sota_v[n] / n_x_sota) * (1.0 - x_all_v[n] / n_x_all)
                for n in range(1, NUMBER_UNIVERSE + 1)
            }
        else:
            xlstm_score = {n: 0.0 for n in range(1, NUMBER_UNIVERSE + 1)}

        scores = {}
        for n in range(1, NUMBER_UNIVERSE + 1):
            if n in blacklist:
                continue
            scores[n] = (
                w_lstm * lstm_score[n]
                + w_xlstm * xlstm_score[n]
                + w_ag * (today_ag_rate.get(n, 0.0) if today_ag_rate else 0.0)
            )
        ordered = sorted(scores, key=lambda n: (-scores[n], n))
        core = set(ordered[: pool_size - n_ov])
        ov_supp: set[int] = set()
        for n in _today_overdue_numbers_for_sel:
            if len(ov_supp) >= n_ov:
                break
            if n not in core and n not in blacklist:
                ov_supp.add(n)
        return core | ov_supp

    today_triple_eq_sel17_ov3_20_pool = _today_triple_fusion_pool(
        20, 3, 0, 1.0, 1.0, 1.0, 1.0
    )
    today_triple_lstmHeavy_sel17_ov3_20_pool = _today_triple_fusion_pool(
        20, 3, 0, 1.0, 2.0, 0.5, 0.5
    )
    today_triple_agHeavy_sel17_ov3_20_pool = _today_triple_fusion_pool(
        20, 3, 0, 1.0, 1.0, 0.5, 2.0
    )
    today_triple_blk3_sel15_ov5_20_pool = _today_triple_fusion_pool(
        20, 5, 3, 0.75, 1.0, 1.0, 1.0
    )
    today_triple_blk3_sel17_ov5_22_pool = _today_triple_fusion_pool(
        22, 5, 3, 0.75, 1.0, 1.0, 1.0
    )

    # E83: meta-selector today pool — pick from candidates whichever performed
    # best on the last 7 actual draws strictly before today.
    def _today_meta_pool(
        candidates: dict[str, set[int]],
        *,
        history_window: int = 7,
        scoring: str = "mean",
        fallback: str | None = None,
    ) -> tuple[str, set[int]]:
        """Pick the candidate name whose past-`window` daily hits maximize the
        chosen scoring, then return (picked_name, pool). Strict walk-forward."""
        names = list(candidates.keys())
        if not names:
            return ("(empty)", set())
        # Build past-day hits per candidate by re-running each candidate's logic
        # is too expensive. Instead, look up walk-forward results from pool_results.
        scores: dict[str, list[int]] = {n: [] for n in names}
        # Use the candidate's pool_backtests records up to (but not including) `date`.
        for c_name in names:
            for r in pool_results:
                if r.name != c_name:
                    continue
                # Strictly prior window
                prior = sorted(r.days, key=lambda d: d.date)
                prior = [d for d in prior if d.date < date][-history_window:]
                scores[c_name] = [d.hits for d in prior]
                break
        if scoring == "mean":
            ranked = sorted(
                names, key=lambda n: (-mean(scores[n]) if scores[n] else 0.0, n)
            )
        elif scoring == "p_ge8":
            ranked = sorted(
                names,
                key=lambda n: (
                    -(sum(1 for h in scores[n] if h >= 8) / max(len(scores[n]), 1)),
                    -(mean(scores[n]) if scores[n] else 0.0),
                    n,
                ),
            )
        else:
            raise ValueError(scoring)
        picked = ranked[0]
        # If history_window not satisfied for picked, use fallback
        if len(scores[picked]) < history_window and fallback in candidates:
            picked = fallback
        return (picked, set(candidates[picked]))

    _meta20_today_candidates = {
        "lstm_staple_b1_sel17_overdue3_20": today_staple_b1_sel17_overdue3_20_pool,
        "ag_lstm_beta10_sel17_ov3_20": today_ag_lstm_beta10_sel17_ov3_20_pool,
        "ag_blk3_core17_ag3_20": today_ag_blk3_core17_ag3_20_pool,
        "ag_lstm_core14_ag3_ov3_20": today_ag_lstm_core14_ag3_ov3_20_pool,
        "lstm_blk3_sel15_overdue5_20": today_blk3_sel15_overdue5_20_pool,
        "ag_w_blk3_a05b15_sel15_ov5_20": today_ag_w_blk3_a05b15_sel15_ov5_20_pool,
        "triple_lstmHeavy_sel17_ov3_20": today_triple_lstmHeavy_sel17_ov3_20_pool,
        "cov2_sel18_20": today_cov2_sel18_20_pool,
    }
    _meta22_today_candidates = {
        "lstm_staple_b075_sel15_overdue7_22": today_staple_b075_sel15_overdue7_22_pool,
        "ag_blk3_core15_ag5_ov2_22": today_ag_blk3_core15_ag5_ov2_22_pool,
        "ag_w_blk3_a05b15_sel17_ov5_22": today_ag_w_blk3_a05b15_sel17_ov5_22_pool,
        "ag_blk5_core15_ag4_ov3_22": today_ag_blk5_core15_ag4_ov3_22_pool,
        "triple_blk3_sel17_ov5_22": today_triple_blk3_sel17_ov5_22_pool,
        "cov3_blk3_sel14_ov2_22": today_cov3_blk3_sel14_ov2_22_pool,
    }
    today_meta_K7_mean_20_picked, today_meta_K7_mean_20_pool = _today_meta_pool(
        _meta20_today_candidates,
        history_window=7,
        scoring="mean",
        fallback="lstm_staple_b1_sel17_overdue3_20",
    )
    today_meta_K7_pge8_20_picked, today_meta_K7_pge8_20_pool = _today_meta_pool(
        _meta20_today_candidates,
        history_window=7,
        scoring="p_ge8",
        fallback="lstm_staple_b1_sel17_overdue3_20",
    )
    today_meta_K5_mean_20_picked, today_meta_K5_mean_20_pool = _today_meta_pool(
        _meta20_today_candidates,
        history_window=5,
        scoring="mean",
        fallback="lstm_staple_b1_sel17_overdue3_20",
    )
    today_meta_K10_mean_20_picked, today_meta_K10_mean_20_pool = _today_meta_pool(
        _meta20_today_candidates,
        history_window=10,
        scoring="mean",
        fallback="lstm_staple_b1_sel17_overdue3_20",
    )
    today_meta_K7_mean_22_picked, today_meta_K7_mean_22_pool = _today_meta_pool(
        _meta22_today_candidates,
        history_window=7,
        scoring="mean",
        fallback="lstm_staple_b075_sel15_overdue7_22",
    )

    # E83b: ensemble meta today — combine top-K recent winners via voting
    def _today_meta_ensemble_pool(
        candidates: dict[str, set[int]],
        *,
        history_window: int = 7,
        top_k: int = 3,
        pool_size: int = 20,
        fallback: str | None = None,
    ) -> tuple[list[str], set[int]]:
        names = list(candidates.keys())
        if not names:
            return ([], set())
        scores: dict[str, list[int]] = {n: [] for n in names}
        for c_name in names:
            for r in pool_results:
                if r.name != c_name:
                    continue
                prior = sorted(r.days, key=lambda d: d.date)
                prior = [d for d in prior if d.date < date][-history_window:]
                scores[c_name] = [d.hits for d in prior]
                break
        ranked = sorted(
            names, key=lambda n: (-mean(scores[n]) if scores[n] else 0.0, n)
        )
        # If history_window not satisfied, fallback to top-1 of fallback
        if (
            all(len(scores[n]) < history_window for n in names)
            and fallback in candidates
        ):
            return ([fallback], set(candidates[fallback]))
        chosen = ranked[:top_k]
        votes: Counter = Counter()
        for nm in chosen:
            votes.update(candidates[nm])
        ordered = sorted(votes, key=lambda nbr: (-votes[nbr], nbr))
        pool = set(ordered[:pool_size])
        if len(pool) < pool_size:
            for nbr in range(1, NUMBER_UNIVERSE + 1):
                if len(pool) >= pool_size:
                    break
                if nbr not in pool:
                    pool.add(nbr)
        return (chosen, pool)

    today_meta_ens_K7_top3_20_picked, today_meta_ens_K7_top3_20_pool = (
        _today_meta_ensemble_pool(
            _meta20_today_candidates,
            history_window=7,
            top_k=3,
            pool_size=20,
            fallback="lstm_staple_b1_sel17_overdue3_20",
        )
    )
    today_meta_ens_K7_top2_20_picked, today_meta_ens_K7_top2_20_pool = (
        _today_meta_ensemble_pool(
            _meta20_today_candidates,
            history_window=7,
            top_k=2,
            pool_size=20,
            fallback="lstm_staple_b1_sel17_overdue3_20",
        )
    )

    # E83c: recency-weighted today meta
    def _today_meta_recency_weighted(
        candidates: dict[str, set[int]],
        history_window: int,
        decay: float,
        fallback: str,
    ) -> tuple[str, set[int]]:
        names = list(candidates.keys())
        if not names:
            return ("(empty)", set())
        scores: dict[str, float] = {}
        for c_name in names:
            for r in pool_results:
                if r.name != c_name:
                    continue
                prior = sorted(r.days, key=lambda d: d.date)
                prior = [d for d in prior if d.date < date][-history_window:]
                wsum = 0.0
                wnorm = 0.0
                for j, day in enumerate(prior):
                    weight = decay ** (history_window - 1 - j)
                    wsum += weight * day.hits
                    wnorm += weight
                scores[c_name] = wsum / wnorm if wnorm else 0.0
                break
        if all(s == 0.0 for s in scores.values()) and fallback in candidates:
            return (fallback, set(candidates[fallback]))
        ranked = sorted(names, key=lambda n: -scores.get(n, 0.0))
        # If insufficient history, use fallback
        if any(scores.get(n, 0.0) == 0.0 for n in names) and fallback in candidates:
            picked = fallback
        else:
            picked = ranked[0]
        return (picked, set(candidates[picked]))

    today_meta_K20_decay03_20_picked, today_meta_K20_decay03_20_pool = (
        _today_meta_recency_weighted(
            _meta20_today_candidates,
            20,
            0.3,
            "lstm_staple_b1_sel17_overdue3_20",
        )
    )
    today_meta_K14_decay03_20_picked, today_meta_K14_decay03_20_pool = (
        _today_meta_recency_weighted(
            _meta20_today_candidates,
            14,
            0.3,
            "lstm_staple_b1_sel17_overdue3_20",
        )
    )
    today_meta_K10_decay03_20_picked, today_meta_K10_decay03_20_pool = (
        _today_meta_recency_weighted(
            _meta20_today_candidates,
            10,
            0.3,
            "lstm_staple_b1_sel17_overdue3_20",
        )
    )

    # E83d: regime-aware today meta — split by AG concentration
    today_ag_concentration = _compute_ag_concentration(date_dir)
    if today_ag_concentration is None:
        today_meta_regime_ag_20_picked = "lstm_staple_b1_sel17_overdue3_20"
    elif today_ag_concentration >= 0.403:
        today_meta_regime_ag_20_picked = "ag_blk3_core17_ag3_20"
    else:
        today_meta_regime_ag_20_picked = "lstm_staple_b1_sel17_overdue3_20"
    today_meta_regime_ag_20_pool = set(
        _meta20_today_candidates.get(
            today_meta_regime_ag_20_picked,
            _meta20_today_candidates["lstm_staple_b1_sel17_overdue3_20"],
        )
    )

    # E83e: jackpot-aware today meta
    def _today_meta_jackpot(
        candidates: dict[str, set[int]],
        history_window: int,
        jackpot_bonus: float,
        fallback: str,
    ) -> tuple[str, set[int]]:
        names = list(candidates.keys())
        if not names:
            return ("(empty)", set())
        scores: dict[str, float] = {}
        for c_name in names:
            for r in pool_results:
                if r.name != c_name:
                    continue
                prior = sorted(r.days, key=lambda d: d.date)
                prior = [d for d in prior if d.date < date][-history_window:]
                hits = [d.hits for d in prior]
                if hits:
                    scores[c_name] = mean(hits) + jackpot_bonus * sum(
                        1 for h in hits if h >= 10
                    ) / len(hits)
                else:
                    scores[c_name] = 0.0
                break
        if all(scores.get(n, 0.0) == 0.0 for n in names) and fallback in candidates:
            return (fallback, set(candidates[fallback]))
        # Insufficient history → fallback
        any_full = any(
            len([d for d in (r.days if r.name == n else []) if d.date < date])
            >= history_window
            for n in names
            for r in pool_results
        )
        ranked = sorted(names, key=lambda n: -scores.get(n, 0.0))
        picked = ranked[0]
        return (picked, set(candidates[picked]))

    today_meta_K10_jackpot_20_picked, today_meta_K10_jackpot_20_pool = (
        _today_meta_jackpot(
            _meta20_today_candidates,
            10,
            2.0,
            "lstm_staple_b1_sel17_overdue3_20",
        )
    )
    today_meta_K14_jackpot_20_picked, today_meta_K14_jackpot_20_pool = (
        _today_meta_jackpot(
            _meta20_today_candidates,
            14,
            2.0,
            "lstm_staple_b1_sel17_overdue3_20",
        )
    )

    # E87: second-order weighted meta today pools
    _meta2_today_candidates = {
        "lstm_staple_b1_sel16_overdue4_20": today_staple_b1_sel16_overdue4_20_pool,
        "lstm_staple_b1_sel17_overdue3_20": today_staple_b1_sel17_overdue3_20_pool,
        "lstm_staple_b1_sel18_overdue2_20": today_staple_b1_sel18_overdue2_20_pool,
        "triple_lstmHeavy_sel17_ov3_20": today_triple_lstmHeavy_sel17_ov3_20_pool,
        "meta_K7_mean_20": today_meta_K7_mean_20_pool,
        "meta_K7_pge8_20": today_meta_K7_pge8_20_pool,
        "meta_K5_mean_20": today_meta_K5_mean_20_pool,
        "meta_K10_mean_20": today_meta_K10_mean_20_pool,
        "meta_ens_K7_top3_20": today_meta_ens_K7_top3_20_pool,
        "meta_ens_K7_top2_20": today_meta_ens_K7_top2_20_pool,
        "meta_K20_decay03_20": today_meta_K20_decay03_20_pool,
        "meta_K14_decay03_20": today_meta_K14_decay03_20_pool,
        "meta_K10_decay03_20": today_meta_K10_decay03_20_pool,
        "meta_regime_ag_20": today_meta_regime_ag_20_pool,
        "meta_K10_jackpot_20": today_meta_K10_jackpot_20_pool,
        "meta_K14_jackpot_20": today_meta_K14_jackpot_20_pool,
    }

    def _today_meta_weighted_ensemble_pool(
        candidates: dict[str, set[int]],
        *,
        history_window: int,
        top_k: int,
        pool_size: int,
        scoring: str,
        decay: float | None,
        weight_mode: str,
        fallback: str,
    ) -> tuple[list[str], set[int]]:
        names = list(candidates.keys())
        if not names:
            return ([], set())
        scores: dict[str, float | None] = {}
        for c_name in names:
            scores[c_name] = None
            for r in pool_results:
                if r.name != c_name:
                    continue
                prior = sorted(r.days, key=lambda d: d.date)
                prior = [d for d in prior if d.date < date][-history_window:]
                if len(prior) == history_window:
                    scores[c_name] = _score_meta_hits(
                        [d.hits for d in prior],
                        scoring=scoring,
                        decay=decay,
                    )
                break
        if any(scores[n] is None for n in names):
            chosen = [fallback] if fallback in candidates else [names[0]]
        else:
            chosen = sorted(names, key=lambda n: (-float(scores[n]), n))[:top_k]
        votes: Counter[int] = Counter()
        for rank, nm in enumerate(chosen, start=1):
            score = float(scores.get(nm) or 1.0)
            if weight_mode == "equal":
                weight = 1.0
            elif weight_mode == "score":
                weight = max(score, 0.0001)
            elif weight_mode == "rank":
                weight = float(len(chosen) - rank + 1)
            else:
                raise ValueError(f"Unknown meta weight mode: {weight_mode}")
            for nbr in candidates[nm]:
                votes[nbr] += weight
        ordered = sorted(votes, key=lambda nbr: (-votes[nbr], nbr))
        pool = set(ordered[:pool_size])
        if len(pool) < pool_size:
            for nbr in range(1, NUMBER_UNIVERSE + 1):
                if len(pool) >= pool_size:
                    break
                if nbr not in pool:
                    pool.add(nbr)
        return (chosen, pool)

    (
        today_meta2_K10_top4_decay08_mean_20_picked,
        today_meta2_K10_top4_decay08_mean_20_pool,
    ) = _today_meta_weighted_ensemble_pool(
        _meta2_today_candidates,
        history_window=10,
        top_k=4,
        pool_size=20,
        scoring="mean",
        decay=0.8,
        weight_mode="equal",
        fallback="lstm_staple_b1_sel17_overdue3_20",
    )
    (
        today_meta2_K10_top10_meanScore_20_picked,
        today_meta2_K10_top10_meanScore_20_pool,
    ) = _today_meta_weighted_ensemble_pool(
        _meta2_today_candidates,
        history_window=10,
        top_k=10,
        pool_size=20,
        scoring="mean",
        decay=None,
        weight_mode="score",
        fallback="lstm_staple_b1_sel17_overdue3_20",
    )

    # E88: zone-rebalance today pools — wrap selected meta SOTA pools.
    _today_zone_votes: Counter[int] = Counter()
    for _src in (today_lstm or {}).values():
        _today_zone_votes.update(_src)
    for _src in (today_xlstm or {}).values():
        _today_zone_votes.update(_src)
    today_zone24_meta2_K10_top4_pool = (
        zone_rebalance_pool_set(
            today_meta2_K10_top4_decay08_mean_20_pool,
            _today_zone_votes,
            min_target=2,
            max_target=4,
        )
        if today_meta2_K10_top4_decay08_mean_20_pool
        else set()
    )
    today_zone24_meta_K14_decay03_pool = (
        zone_rebalance_pool_set(
            today_meta_K14_decay03_20_pool,
            _today_zone_votes,
            min_target=2,
            max_target=4,
        )
        if today_meta_K14_decay03_20_pool
        else set()
    )
    today_zone24_meta_K20_decay03_pool = (
        zone_rebalance_pool_set(
            today_meta_K20_decay03_20_pool,
            _today_zone_votes,
            min_target=2,
            max_target=4,
        )
        if today_meta_K20_decay03_20_pool
        else set()
    )

    # E78: product scoring — sel × (1 + boost × overdue_frac) pools
    _today_overdue_ordered = _compute_overdue_numbers(actuals, before_date=date)
    _today_overdue_rank = {n: i for i, n in enumerate(_today_overdue_ordered)}

    def _today_sel_prod_pool(pool_size: int, overdue_boost: float) -> set[int]:
        combined = {
            n: _sel_score[n]
            * (
                1.0
                + overdue_boost
                * (NUMBER_UNIVERSE - _today_overdue_rank[n])
                / NUMBER_UNIVERSE
            )
            for n in range(1, NUMBER_UNIVERSE + 1)
        }
        return set(
            sorted(range(1, NUMBER_UNIVERSE + 1), key=lambda n: (-combined[n], n))[
                :pool_size
            ]
        )

    today_sel_prod_b3_20_pool = _today_sel_prod_pool(20, 3.0)
    today_sel_prod_b5_20_pool = _today_sel_prod_pool(20, 5.0)
    today_sel_prod_b3_22_pool = _today_sel_prod_pool(22, 3.0)
    today_sel_prod_b5_22_pool = _today_sel_prod_pool(22, 5.0)
    today_sel_prod_b3_25_pool = _today_sel_prod_pool(25, 3.0)
    today_sel15_overdue5_20_pool = _today_sel_overdue_pool(15, 5, 0)
    today_sel17_overdue3_20_pool = _today_sel_overdue_pool(17, 3, 0)
    today_sel17_overdue5_22_pool = _today_sel_overdue_pool(17, 5, 0)

    # E94: today's multi-pool aggregation — depends on all constituent today-pools
    # being already computed above. Constituents:
    #   E88 (size=20) → today_zone24_meta2_K10_top4_pool
    #   E92 (size=22) → today_blend_blk3_lstm_only_22_pool
    #   E93 (size=20) → today_recency_top5_K7_20_pool
    #   E72 (size=25) → today_sel25_25_pool
    #   E78 (size=25) → today_sel_prod_b3_25_pool
    #   E79 (size=35) → today_staple_b1_sel28_overdue7_35_pool
    #   E77 (size=35) → today_sel30_overdue5_35_pool
    _today_multi_constituents: list[set[int]] = [
        today_zone24_meta2_K10_top4_pool,
        today_blend_blk3_lstm_only_22_pool,
        today_recency_top5_K7_20_pool,
        today_sel25_25_pool,
        today_sel_prod_b3_25_pool,
        today_staple_b1_sel28_overdue7_35_pool,
        today_sel30_overdue5_35_pool,
    ]
    _today_multi_strategy_names = [
        "zone24_meta2_K10_top4_decay08_mean_20",
        "blend_blk3_lstm_only_22",
        "recency_top5_K7_20",
        "lstm_sel25_25",
        "lstm_sel_prod_b3_25",
        "lstm_staple_b1_sel28_overdue7_35",
        "lstm_sel30_overdue5_35",
    ]

    def _today_multi_majority_pool(min_pools: int, cap: int | None = None) -> set[int]:
        votes: Counter = Counter()
        for p in _today_multi_constituents:
            votes.update(p)
        qualifying = [n for n, c in votes.items() if c >= min_pools]
        if cap is not None and len(qualifying) > cap:
            qualifying = sorted(qualifying, key=lambda n: (-votes[n], n))[:cap]
        return set(qualifying)

    today_multi_majority_K3_of_M7_pool = _today_multi_majority_pool(3)
    today_multi_majority_K4_of_M7_pool = _today_multi_majority_pool(4)
    today_multi_majority_K5_of_M7_pool = _today_multi_majority_pool(5)
    today_multi_majority_K3_cap30_pool = _today_multi_majority_pool(3, 30)
    today_multi_majority_K4_cap25_pool = _today_multi_majority_pool(4, 25)
    today_multi_majority_K5_cap22_pool = _today_multi_majority_pool(5, 22)
    today_multi_majority_K5_cap20_pool = _today_multi_majority_pool(5, 20)

    def _today_meta3_pool(history_window: int, scoring: str) -> tuple[str, set[int]]:
        results_by_name = {r.name: r for r in pool_results}
        scores: list[tuple[float, int]] = []
        for s_idx, name in enumerate(_today_multi_strategy_names):
            r = results_by_name.get(name)
            if not r:
                continue
            past_hits = [d.hits for d in r.days if d.date < date][-history_window:]
            if not past_hits:
                continue
            if scoring == "p_ge10":
                score = sum(1 for h in past_hits if h >= 10) / len(past_hits)
            elif scoring == "p_ge8":
                score = sum(1 for h in past_hits if h >= 8) / len(past_hits)
            else:  # mean
                score = sum(past_hits) / len(past_hits)
            scores.append((score, s_idx))
        if not scores:
            return _today_multi_strategy_names[0], _today_multi_constituents[0]
        scores.sort(key=lambda row: (-row[0], row[1]))
        picked_idx = scores[0][1]
        return _today_multi_strategy_names[picked_idx], _today_multi_constituents[
            picked_idx
        ]

    today_meta3_K7_mean_picked, today_meta3_K7_mean_pool = _today_meta3_pool(7, "mean")
    today_meta3_K10_mean_picked, today_meta3_K10_mean_pool = _today_meta3_pool(
        10, "mean"
    )
    today_meta3_K10_pge10_picked, today_meta3_K10_pge10_pool = _today_meta3_pool(
        10, "p_ge10"
    )
    today_meta3_K14_pge8_picked, today_meta3_K14_pge8_pool = _today_meta3_pool(
        14, "p_ge8"
    )

    # E73: h256-focused selectivity
    _h256_pred = lambda cfg: cfg.hidden == 256 and cfg.window in {10, 15, 40, 50}
    _h256_sota_labels = sorted(l for l in today_lstm if _label_predicate(l, _h256_pred))
    _n_h256 = len(_h256_sota_labels)
    _h256_v: Counter[int] = Counter()
    for _l in _h256_sota_labels:
        _h256_v.update(today_lstm[_l])
    _h256_sel_score = {
        n: (_h256_v[n] / _n_h256) * (1.0 - _all_v[n] / _n_all)
        if _n_h256 and _n_all
        else 0.0
        for n in range(1, NUMBER_UNIVERSE + 1)
    }
    _h256_sel_ordered = sorted(
        range(1, NUMBER_UNIVERSE + 1), key=lambda n: (-_h256_sel_score[n], n)
    )

    def _today_h256sel_pool(core_size: int, n_cold: int) -> set[int]:
        core = _h256_sel_ordered[:core_size]
        cold = [n for n in _cold_today if n not in set(core)][:n_cold]
        return set(core) | set(cold)

    today_h256sel25_25_pool = _today_h256sel_pool(25, 0)
    today_h256sel20_cold5_25_pool = _today_h256sel_pool(20, 5)
    today_h256sel22_22_pool = _today_h256sel_pool(22, 0)

    # E73: w50-focused selectivity
    _w50_pred = lambda cfg: cfg.window == 50 and cfg.hidden in {256, 512, 1024}
    _w50_sota_labels = sorted(l for l in today_lstm if _label_predicate(l, _w50_pred))
    _n_w50 = len(_w50_sota_labels)
    _w50_v: Counter[int] = Counter()
    for _l in _w50_sota_labels:
        _w50_v.update(today_lstm[_l])
    _w50_sel_score = {
        n: (_w50_v[n] / _n_w50) * (1.0 - _all_v[n] / _n_all)
        if _n_w50 and _n_all
        else 0.0
        for n in range(1, NUMBER_UNIVERSE + 1)
    }
    _w50_sel_ordered = sorted(
        range(1, NUMBER_UNIVERSE + 1), key=lambda n: (-_w50_sel_score[n], n)
    )
    today_w50sel25_25_pool = set(_w50_sel_ordered[:25])

    # E73: h256+w50 combined selectivity
    _h256w50_pred = lambda cfg: cfg.hidden == 256 or cfg.window == 50
    _h256w50_labels = sorted(
        l for l in today_lstm if _label_predicate(l, _h256w50_pred)
    )
    _n_h256w50 = len(_h256w50_labels)
    _h256w50_v: Counter[int] = Counter()
    for _l in _h256w50_labels:
        _h256w50_v.update(today_lstm[_l])
    _h256w50_sel_score = {
        n: (_h256w50_v[n] / _n_h256w50) * (1.0 - _all_v[n] / _n_all)
        if _n_h256w50 and _n_all
        else 0.0
        for n in range(1, NUMBER_UNIVERSE + 1)
    }
    _h256w50_sel_ordered = sorted(
        range(1, NUMBER_UNIVERSE + 1), key=lambda n: (-_h256w50_sel_score[n], n)
    )
    today_h256w50sel25_25_pool = set(_h256w50_sel_ordered[:25])

    # E75 preview: xLSTM as selectivity denominator (no backtest — only 6 days overlap)
    # sel_xl(n) = P(n|SOTA_LSTM) × (1 - P(n|all_xLSTM))
    _today_xlstm_all_v: Counter[int] = Counter()
    _n_xlstm_all = len(today_xlstm)
    for _l, _nums in today_xlstm.items():
        _today_xlstm_all_v.update(_nums)
    if _n_sota > 0 and _n_xlstm_all > 0:
        _sel_xl_score = {
            n: (_sota_v[n] / _n_sota) * (1.0 - _today_xlstm_all_v[n] / _n_xlstm_all)
            for n in range(1, NUMBER_UNIVERSE + 1)
        }
    else:
        _sel_xl_score = _sel_score  # fallback to E72 if no xLSTM today
    _sel_xl_ordered = sorted(
        range(1, NUMBER_UNIVERSE + 1), key=lambda n: (-_sel_xl_score[n], n)
    )
    today_sel_xl25_pool = set(_sel_xl_ordered[:25])
    # xLSTM-differential + cold supplement (22 core + up to 3 cold)
    _xl_core22 = set(_sel_xl_ordered[:22])
    _xl_cold3 = [n for n in _cold_today if n not in _xl_core22][:3]
    today_sel_xl22_cold3_pool = _xl_core22 | set(_xl_cold3)

    # E74: freq_lift × selectivity combined score
    _today_freq = _compute_freq_lift(actuals, before_date=date)
    _today_freq_sel_a05 = {
        n: _sel_score[n] * (_today_freq[n] ** 0.5)
        for n in range(1, NUMBER_UNIVERSE + 1)
    }
    _today_freq_sel_a10 = {
        n: _sel_score[n] * _today_freq[n] for n in range(1, NUMBER_UNIVERSE + 1)
    }
    _freq_sel_a05_ordered = sorted(
        range(1, NUMBER_UNIVERSE + 1), key=lambda n: (-_today_freq_sel_a05[n], n)
    )
    _freq_sel_a10_ordered = sorted(
        range(1, NUMBER_UNIVERSE + 1), key=lambda n: (-_today_freq_sel_a10[n], n)
    )

    def _today_freq_sel_pool(
        ordered: list[int], core_size: int, n_cold: int
    ) -> set[int]:
        core = ordered[:core_size]
        cold = [n for n in _cold_today if n not in set(core)][:n_cold]
        return set(core) | set(cold)

    today_freq_sel25_a05_pool = _today_freq_sel_pool(_freq_sel_a05_ordered, 25, 0)
    today_freq_sel25_a10_pool = _today_freq_sel_pool(_freq_sel_a10_ordered, 25, 0)
    today_freq_sel22_cold3_a05_pool = _today_freq_sel_pool(_freq_sel_a05_ordered, 22, 3)
    today_freq_sel20_cold5_a05_pool = _today_freq_sel_pool(_freq_sel_a05_ordered, 20, 5)

    lines: list[str] = []
    lines.append(f"# LSTM/xLSTM 20号池密度优化 — {date}")
    lines.append("")
    lines.append(
        "> 目标: 找 hidden/window 的 >=8 命中载体, 并优先保留 20 号池, 避免默认扩到 30 号。"
    )
    lines.append("")
    lines.append("## 1. 数据范围")
    lines.append("")
    lines.append(
        f"- LSTM 历史日: {len(lstm_history)} 天 ({min(lstm_history) if lstm_history else '-'} ~ {max(lstm_history) if lstm_history else '-'})"
    )
    lines.append(
        f"- xLSTM 历史日: {len(xlstm_history)} 天 ({min(xlstm_history) if xlstm_history else '-'} ~ {max(xlstm_history) if xlstm_history else '-'})"
    )
    lines.append(
        "- xLSTM 样本仍很小, 下面只把它作为近期补充信号; 主结论以 LSTM 29 天为准。"
    )
    lines.append("")

    lines.extend(
        _render_rollup_table(
            "## 2. LSTM hidden size 家族: 每日 max>=8 能力", hidden_rows
        )
    )
    lines.extend(
        _render_rollup_table("## 3. LSTM window 家族: 每日 max>=8 能力", window_rows)
    )
    lines.extend(
        _render_config_table(
            "## 4. LSTM 精确 hidden/window config 排名 (n>=10)",
            lstm_stats,
            min_n=10,
            limit=20,
        )
    )

    if xlstm_history:
        lines.extend(
            _render_rollup_table("## 5. xLSTM hidden size 家族 (样本小)", x_hidden_rows)
        )
        lines.extend(
            _render_rollup_table("## 6. xLSTM window 家族 (样本小)", x_window_rows)
        )
        lines.extend(
            _render_config_table(
                "## 7. xLSTM config 排名 (n>=3, 样本小)", xlstm_stats, min_n=3, limit=20
            )
        )

    lines.append("## 8. 最近每日 >=8 config 载体")
    lines.append("")
    lines.append(
        "| date | LSTM max | LSTM >=8 configs | Top LSTM configs | xLSTM max | Top xLSTM configs |"
    )
    lines.append("|---|---:|---:|---|---:|---|")
    lstm_daily = {
        row["date"]: row for row in daily_ge8_winners(day_summary, key="lstm", limit=20)
    }
    xlstm_daily = {
        row["date"]: row
        for row in daily_ge8_winners(day_summary, key="xlstm", limit=20)
    }
    for date_key in sorted(lstm_daily):
        lrow = lstm_daily[date_key]
        xrow = xlstm_daily.get(date_key, {"max": 0, "top": []})
        ltop = "; ".join(f"`{lab}`={hit}" for lab, hit in lrow["top"]) or "-"
        xtop = "; ".join(f"`{lab}`={hit}" for lab, hit in xrow["top"]) or "-"
        lines.append(
            f"| {date_key} | {lrow['max']} | {lrow['count_ge8']} | {ltop} | {xrow['max']} | {xtop} |"
        )
    lines.append("")

    pool_results_20 = [r for r in pool_results if r.avg_pool_size <= 21]
    pool_results_22 = [r for r in pool_results if 21 < r.avg_pool_size <= 23]
    pool_results_25 = [r for r in pool_results if r.avg_pool_size > 23]
    lines.extend(
        _render_pool_table(
            "## 9. 固定 20 号池策略回测 (LSTM, walk-forward)", pool_results_20
        )
    )
    lines.extend(
        _render_pool_table("## 9b. 22 号池策略回测 (E68/E70)", pool_results_22)
    )
    lines.extend(
        _render_pool_table("## 9c. 25 号池策略回测 (E68/E70)", pool_results_25)
    )
    if joint_results:
        lines.extend(
            _render_pool_table(
                "## 10. LSTM+xLSTM 联合 20/25 号池回测 (仅 xLSTM 可用日, 参考)",
                joint_results,
            )
        )

    lines.append("## 11. 今日号码池候选 (E67/E68/E70)")
    lines.append("")
    lines.append("| candidate | 池大 | pool |")
    lines.append("|---|---:|---|")
    lines.append(f"| `top3_vote20` | 20 | `{fmt_nums(today_pool_top3)}` |")
    lines.append(f"| `top5_vote20` | 20 | `{fmt_nums(today_pool_top5)}` |")
    lines.append(f"| `h256_or_w50_vote20` | 20 | `{fmt_nums(today_sweet_pool)}` |")
    lines.append(
        f"| `h256_512_or_w15_50_vote20` | 20 | `{fmt_nums(today_combo_pool)}` |"
    )
    lines.append(
        f"| `lstm_core15_cold5` (E67) | 20 | `{fmt_nums(today_core15_cold5_pool)}` |"
    )
    lines.append(
        f"| `lstm_h256w50_core15_cold5` (E67) | 20 | `{fmt_nums(today_h256w50_core15_cold5_pool)}` |"
    )
    lines.append(f"| `lstm_vote22` (E68) | 22 | `{fmt_nums(today_vote22_pool)}` |")
    lines.append(
        f"| `lstm_core17_cold5_22` (E68 SOTA 22号) | 22 | `{fmt_nums(today_core17_cold5_pool)}` |"
    )
    lines.append(
        f"| `lstm_core17_overdue5_22` (E70) | 22 | `{fmt_nums(today_core17_overdue5_22_pool)}` |"
    )
    lines.append(
        f"| `lstm_recent10_core17_cold5_22` (E70) | 22 | `{fmt_nums(today_recent10_core17_cold5_22_pool)}` |"
    )
    lines.append(
        f"| `joint_core17_cold5_22` (E70) | 22 | `{fmt_nums(today_joint_core17_cold5_22_pool)}` |"
    )
    lines.append(f"| `lstm_vote25` (E68) | 25 | `{fmt_nums(today_vote25_pool)}` |")
    lines.append(
        f"| `lstm_core20_cold5_25` (E68 SOTA 25号) | 25 | `{fmt_nums(today_core20_cold5_pool)}` |"
    )
    lines.append(
        f"| `lstm_core20_overdue5_25` (E70) | 25 | `{fmt_nums(today_core20_overdue5_25_pool)}` |"
    )
    lines.append(
        f"| `lstm_core20_cold3_overdue2_25` (E70) | 25 | `{fmt_nums(today_core20_cold3_overdue2_25_pool)}` |"
    )
    lines.append(
        f"| `lstm_recent10_core20_cold5_25` (E70) | 25 | `{fmt_nums(today_recent10_core20_cold5_25_pool)}` |"
    )
    lines.append(
        f"| `joint_core20_cold5_25` (E70) | 25 | `{fmt_nums(today_joint_core20_cold5_25_pool)}` |"
    )
    lines.append(
        f"| `lstm_h256_all_vote25` (E70) | 25 | `{fmt_nums(today_h256_all_vote25_pool)}` |"
    )
    lines.append(
        f"| `lstm_h256_512_1024_vote25` (E70) | 25 | `{fmt_nums(today_h256_512_1024_vote25_pool)}` |"
    )
    lines.append(
        f"| `lstm_core22_cold3_25` (E70) | 25 | `{fmt_nums(today_core22_cold3_25_pool)}` |"
    )
    lines.append(
        f"| `lstm_core20_cold5_cw60_25` (E70) | 25 | `{fmt_nums(today_core20_cold5_cw60_25_pool)}` |"
    )
    lines.append(
        f"| `lstm_vote25_replace3_cold` (E70★ max=11) | 25 | `{fmt_nums(today_vote25_replace3_cold_pool)}` |"
    )
    lines.append(
        f"| `lstm_vote25_replace5_cold` (E70 ≡ E68) | 25 | `{fmt_nums(today_vote25_replace5_cold_pool)}` |"
    )
    lines.append(
        f"| `lstm_vote25_replace3_overdue` (E70★ mean=7.04) | 25 | `{fmt_nums(today_vote25_replace3_overdue_pool)}` |"
    )
    lines.append(
        f"| `lstm_vote22_replace3_cold` (E70 P≥10=4%) | 22 | `{fmt_nums(today_vote22_replace3_cold_pool)}` |"
    )
    lines.append(
        f"| `lstm_prec_weighted_25` (E71 precision-weighted) | 25 | `{fmt_nums(today_prec_weighted_25_pool)}` |"
    )
    lines.append(
        f"| `lstm_prec_weighted_25_a05` (E71 alpha=0.5) | 25 | `{fmt_nums(today_prec_weighted_25_a05_pool)}` |"
    )
    lines.append(
        f"| `lstm_prec_weighted_22` (E71 22号 precision) | 22 | `{fmt_nums(today_prec_weighted_22_pool)}` |"
    )
    lines.append(
        f"| `lstm_prec_filter20_25` (E71 filter prec>=0.20) | 25 | `{fmt_nums(today_prec_filter20_25_pool)}` |"
    )
    lines.append(
        f"| `lstm_prec_filter22_25` (E71 filter prec>=0.22) | 25 | `{fmt_nums(today_prec_filter22_25_pool)}` |"
    )
    lines.append(
        f"| `lstm_prec_filter20_22` (E71 22号 filter) | 22 | `{fmt_nums(today_prec_filter20_22_pool)}` |"
    )
    lines.append(
        f"| `lstm_sel20_cold5_25` (E72★ selectivity) | 25 | `{fmt_nums(today_sel20_cold5_25_pool)}` |"
    )
    lines.append(
        f"| `lstm_sel22_cold3_25` (E72 selectivity) | 25 | `{fmt_nums(today_sel22_cold3_25_pool)}` |"
    )
    lines.append(
        f"| `lstm_sel25_25` (E72 pure selectivity) | 25 | `{fmt_nums(today_sel25_25_pool)}` |"
    )
    lines.append(
        f"| `lstm_sel17_cold5_22` (E72★ 22号 selectivity) | 22 | `{fmt_nums(today_sel17_cold5_22_pool)}` |"
    )
    lines.append(
        f"| `lstm_sel20_cold2_22` (E72 22号 selectivity) | 22 | `{fmt_nums(today_sel20_cold2_22_pool)}` |"
    )
    lines.append(
        f"| `lstm_h256sel25_25` (E73★ h256-focused) | 25 | `{fmt_nums(today_h256sel25_25_pool)}` |"
    )
    lines.append(
        f"| `lstm_h256sel20_cold5_25` (E73 h256+cold) | 25 | `{fmt_nums(today_h256sel20_cold5_25_pool)}` |"
    )
    lines.append(
        f"| `lstm_h256sel22_22` (E73 h256 22号) | 22 | `{fmt_nums(today_h256sel22_22_pool)}` |"
    )
    lines.append(
        f"| `lstm_w50sel25_25` (E73 w50-focused) | 25 | `{fmt_nums(today_w50sel25_25_pool)}` |"
    )
    lines.append(
        f"| `lstm_h256w50sel25_25` (E73 h256∪w50) | 25 | `{fmt_nums(today_h256w50sel25_25_pool)}` |"
    )
    lines.append(
        f"| `lstm_freq_sel25_a05` (E74 sel×freq^0.5) | 25 | `{fmt_nums(today_freq_sel25_a05_pool)}` |"
    )
    lines.append(
        f"| `lstm_freq_sel25_a10` (E74 sel×freq^1.0) | 25 | `{fmt_nums(today_freq_sel25_a10_pool)}` |"
    )
    lines.append(
        f"| `lstm_freq_sel22_cold3_a05` (E74 22核+3冷) | 25 | `{fmt_nums(today_freq_sel22_cold3_a05_pool)}` |"
    )
    lines.append(
        f"| `lstm_freq_sel20_cold5_a05` (E74 20核+5冷) | 25 | `{fmt_nums(today_freq_sel20_cold5_a05_pool)}` |"
    )
    lines.append(
        f"| `lstm_sel22_overdue3_25` (E75 sel+3过期) | 25 | `{fmt_nums(today_sel22_overdue3_25_pool)}` |"
    )
    lines.append(
        f"| `lstm_sel20_overdue5_25` (E75 sel+5过期) | 25 | `{fmt_nums(today_sel20_overdue5_25_pool)}` |"
    )
    lines.append(
        f"| `lstm_sel20_cold2_overdue3_25` (E75 sel混合) | 25 | `{fmt_nums(today_sel20_cold2_overdue3_25_pool)}` |"
    )
    if _n_xlstm_all > 0:
        lines.append(
            f"| `lstm_sel_xl25` (E75★ xLSTM差异selectivity, 无回测) | 25 | `{fmt_nums(today_sel_xl25_pool)}` |"
        )
        lines.append(
            f"| `lstm_sel_xl22_cold3` (E75 xLSTM差异+3冷) | 25 | `{fmt_nums(today_sel_xl22_cold3_pool)}` |"
        )
    # E76: size=28/30
    lines.append(
        f"| `lstm_sel25_overdue3_28` (E76★ mean=7.88 P≥8=48.5%) | 28 | `{fmt_nums(today_sel25_overdue3_28_pool)}` |"
    )
    lines.append(
        f"| `lstm_sel23_overdue5_28` (E76 P≥8=54.5%) | 28 | `{fmt_nums(today_sel23_overdue5_28_pool)}` |"
    )
    lines.append(
        f"| `lstm_sel27_overdue3_30` (E76★★ mean=8.33 P≥8=63.6%) | 30 | `{fmt_nums(today_sel27_overdue3_30_pool)}` |"
    )
    lines.append(
        f"| `lstm_sel25_overdue5_30` (E76★★ mean=8.33 P≥8=60.6%) | 30 | `{fmt_nums(today_sel25_overdue5_30_pool)}` |"
    )
    # E77: size=32/35
    lines.append(
        f"| `lstm_sel29_overdue3_32` (E77 size=32) | 32 | `{fmt_nums(today_sel29_overdue3_32_pool)}` |"
    )
    lines.append(
        f"| `lstm_sel27_overdue5_32` (E77★ mean=8.85 P≥8=78.8%) | 32 | `{fmt_nums(today_sel27_overdue5_32_pool)}` |"
    )
    lines.append(
        f"| `lstm_sel30_overdue2_32` (E77 size=32) | 32 | `{fmt_nums(today_sel30_overdue2_32_pool)}` |"
    )
    lines.append(
        f"| `lstm_sel30_overdue5_35` (E77; size=35 随机 mean 8.75, E152 实测 8.75) | 35 | `{fmt_nums(today_sel30_overdue5_35_pool)}` |"
    )
    lines.append(
        f"| `lstm_sel32_overdue3_35` (E77; size=35 随机 mean 8.75) | 35 | `{fmt_nums(today_sel32_overdue3_35_pool)}` |"
    )
    # E79: cross-day staple penalty
    lines.append(
        f"| `lstm_staple_b1_sel15_overdue5_20` (E79 staple penalty size=20) | 20 | `{fmt_nums(today_staple_b1_sel15_overdue5_20_pool)}` |"
    )
    lines.append(
        f"| `lstm_staple_b075_sel15_overdue7_22` (E79 staple penalty size=22) | 22 | `{fmt_nums(today_staple_b075_sel15_overdue7_22_pool)}` |"
    )
    lines.append(
        f"| `lstm_staple_b075_sel21_overdue7_28` (E79 staple penalty size=28) | 28 | `{fmt_nums(today_staple_b075_sel21_overdue7_28_pool)}` |"
    )
    lines.append(
        f"| `lstm_staple_b2_sel23_overdue7_30` (E79 staple penalty size=30) | 30 | `{fmt_nums(today_staple_b2_sel23_overdue7_30_pool)}` |"
    )
    lines.append(
        f"| `lstm_staple_b075_sel25_overdue7_32` (E79 staple penalty size=32) | 32 | `{fmt_nums(today_staple_b075_sel25_overdue7_32_pool)}` |"
    )
    lines.append(
        f"| `lstm_staple_b025_sel28_overdue7_35` (E79★★★ density size=35) | 35 | `{fmt_nums(today_staple_b025_sel28_overdue7_35_pool)}` |"
    )
    lines.append(
        f"| `lstm_staple_b1_sel28_overdue7_35` (E79 jackpot size=35) | 35 | `{fmt_nums(today_staple_b1_sel28_overdue7_35_pool)}` |"
    )
    # E81: size=20 density sweep
    lines.append(
        f"| `lstm_staple_b15_sel15_overdue5_20` (E81 b=1.5 sel15+ov5) | 20 | `{fmt_nums(today_staple_b15_sel15_overdue5_20_pool)}` |"
    )
    lines.append(
        f"| `lstm_staple_b2_sel15_overdue5_20` (E81 b=2.0 sel15+ov5) | 20 | `{fmt_nums(today_staple_b2_sel15_overdue5_20_pool)}` |"
    )
    lines.append(
        f"| `lstm_staple_b1_sel16_overdue4_20` (E81 b=1.0 sel16+ov4) | 20 | `{fmt_nums(today_staple_b1_sel16_overdue4_20_pool)}` |"
    )
    lines.append(
        f"| `lstm_staple_b1_sel17_overdue3_20` (E81 b=1.0 sel17+ov3) | 20 | `{fmt_nums(today_staple_b1_sel17_overdue3_20_pool)}` |"
    )
    lines.append(
        f"| `lstm_staple_b1_sel14_overdue6_20` (E81 b=1.0 sel14+ov6) | 20 | `{fmt_nums(today_staple_b1_sel14_overdue6_20_pool)}` |"
    )
    lines.append(
        f"| `lstm_staple_b15_sel16_overdue4_20` (E81 b=1.5 sel16+ov4) | 20 | `{fmt_nums(today_staple_b15_sel16_overdue4_20_pool)}` |"
    )
    lines.append(
        f"| `lstm_staple_b15_sel17_overdue3_20` (E81 b=1.5 sel17+ov3) | 20 | `{fmt_nums(today_staple_b15_sel17_overdue3_20_pool)}` |"
    )
    lines.append(
        f"| `lstm_staple_b1_sel18_overdue2_20` (E81 b=1.0 sel18+ov2) | 20 | `{fmt_nums(today_staple_b1_sel18_overdue2_20_pool)}` |"
    )
    lines.append(
        f"| `lstm_staple_b1_sel20_20` (E81 pure selectivity no overdue) | 20 | `{fmt_nums(today_staple_b1_sel20_20_pool)}` |"
    )
    lines.append(
        f"| `lstm_blk3_sel15_overdue5_20` (E81 blk=3 sel15+ov5) | 20 | `{fmt_nums(today_blk3_sel15_overdue5_20_pool)}` |"
    )
    lines.append(
        f"| `lstm_blk4_sel15_overdue5_20` (E81 blk=4 sel15+ov5) | 20 | `{fmt_nums(today_blk4_sel15_overdue5_20_pool)}` |"
    )
    # E78: product scoring + smaller tight pools
    lines.append(
        f"| `lstm_sel_prod_b3_20` (E78 product boost=3 size=20) | 20 | `{fmt_nums(today_sel_prod_b3_20_pool)}` |"
    )
    lines.append(
        f"| `lstm_sel_prod_b5_20` (E78 product boost=5 size=20) | 20 | `{fmt_nums(today_sel_prod_b5_20_pool)}` |"
    )
    lines.append(
        f"| `lstm_sel_prod_b3_22` (E78 product boost=3 size=22) | 22 | `{fmt_nums(today_sel_prod_b3_22_pool)}` |"
    )
    lines.append(
        f"| `lstm_sel_prod_b5_22` (E78 product boost=5 size=22) | 22 | `{fmt_nums(today_sel_prod_b5_22_pool)}` |"
    )
    lines.append(
        f"| `lstm_sel_prod_b3_25` (E78 product boost=3 size=25) | 25 | `{fmt_nums(today_sel_prod_b3_25_pool)}` |"
    )
    lines.append(
        f"| `lstm_sel15_overdue5_20` (E78 tight sel15+ov5=20) | 20 | `{fmt_nums(today_sel15_overdue5_20_pool)}` |"
    )
    lines.append(
        f"| `lstm_sel17_overdue3_20` (E78 sel17+ov3=20) | 20 | `{fmt_nums(today_sel17_overdue3_20_pool)}` |"
    )
    lines.append(
        f"| `lstm_sel17_overdue5_22` (E78 sel17+ov5=22) | 22 | `{fmt_nums(today_sel17_overdue5_22_pool)}` |"
    )
    if today_joint_pool:
        lines.append(
            f"| `joint_lstm_xlstm_all_vote20` | 20 | `{fmt_nums(today_joint_pool)}` |"
        )
    lines.append("")

    lines.append("## 12. 落地结论")
    lines.append("")
    lines.append(
        "1. hidden size 维度优先看 `256 / 512 / 1024`, 其中 `256` 和 `512` 的 >=8 日级覆盖更稳; `1024` 有 13-hit 尾部, 但更偏偶发。"
    )
    lines.append(
        "2. window 维度优先看 `50 / 15 / 10 / 40`, 其中 `w50` 和 `w15` 是当前最值得保留的 20号池载体。"
    )
    lines.append(
        "3. 不建议为追 >=8 默认扩到 30 号; 本报告主推 exact-20 的 `h256_or_w50_vote20` / `top3_vote20` / `top5_vote20`。30 号池只作为命中概率上限参考。"
    )
    lines.append(
        "4. **E67**: `lstm_core15_cold5` = h256/512/w15/50 家族前15高共识号 + 5个近30期最冷号。"
    )
    lines.append(
        "5. **E68**: 22号 `lstm_core17_cold5_vote22` P(≥8)=33.3% (2.67×); 25号 `lstm_core20_cold5_vote25` P(≥8)=45.8% (1.91×)."
    )
    lines.append(
        "6. **E70 新增 (12策略扫描)**: overdue supplement / mixed cold+overdue / recent-10 scoring / joint LSTM+xLSTM / h256-all / h256/512/1024 / core22+cold3 / cold-window60 — 见 9b/9c 回测表选新 SOTA。"
    )
    lines.append(
        "7. **E71 精度校准 (反直觉发现)**: per-number 经验命中率重加权正确移除 22/43/47, 引入 69/34/31。但 P(≥8) 不升反降 (30% vs E70 48%): cold supplement 是 ≥8 密度关键而非精度重权。`prec_filter22_25` 创 max=12 (新纪录)。**E70 SOTA 不变**。"
    )
    lines.append(
        "8. **E72 selectivity pool**: 每个号码 sel = (SOTA预测率) × (1 - 全体预测率); 压制万年常客 (sel<0.05), 提升选择性信号 (sel>0.25)。`sel25_25`: mean=7.07, P(≥10)=22.6% (对比 E70 22.6%→12%, jackpot 频率 2×)。"
    )
    lines.append(
        "9. **E73 负发现**: h256-only selectivity (4 configs) 比 E72 (12 configs) 更差 — 样本过小导致选择性估计不稳定; w50-focused P(≥10)仅 6.9%, max=12 待验证。**E72 sel25_25 仍是 mean/P(≥10) 最优**。"
    )
    lines.append(
        "10. **三轨 SOTA (size=25)**: P(≥8)密度 → `lstm_core20_cold5_vote25` (46.2%, E70); 极端jackpot/P(≥10) → `lstm_sel25_25` (P(≥10)=22.6%, E72); **mean最优 → `lstm_sel22_overdue3_25` (mean=7.42★新SOTA, E75)**."
    )
    lines.append(
        "11. **E74 负发现 — freq×sel 互斥**: `combined_score = sel × freq_lift^alpha` 回测: alpha=0.5 → P(≥10)=16.1% (-6.5pp vs E72); alpha=1.0 → P(≥10)=12.9% (-9.7pp). **E74 不上线**。"
    )
    lines.append(
        "12. **E75 selectivity+overdue 新SOTA**: `sel22_overdue3_25` mean=7.42★ (新最高均值). 机制: overdue号真正处于空白区, cold号可能被全体LSTM共识过滤. xLSTM差异sel待≥20天回测."
    )
    lines.append(
        "13. **E76 扩大池 size=28/30**: `sel25_overdue3_28` Pareto-dominate 所有 size=25 策略; `sel27_overdue3_30` mean=8.33 P(≥8)=63.6%; `sel25_overdue5_30` mean=8.33 P(≥8)=60.6%. 机制: selectivity排名23-30位仍有正得分, overdue补充提供正交多样性。"
    )
    lines.append(
        "14. **E77 继续扩大至 size=32/35 — 新SOTA**: E152 复核: `sel30_overdue5_35` 实测 mean 8.75 P(≥8) 75.5%, 与随机 size-35 的 8.75 / 74.1% 一致; 当年的 9.49 / 84.9% 是窗口选择. 规律: size每增加5, mean+1.25 (E105 定理, 与选号无关). **五轨 SOTA**: size=32 → `sel27_overdue5_32`; size=35 → `sel30_overdue5_35`."
    )
    lines.append(
        "15. **E78 产品评分 + 更小池**: 新策略 `walk_forward_sel_product_pool` 和更小池. 关键结果: `sel15_overdue5_20` mean=5.90 P(≥8)=19.4% (2.04×) **Pareto-dominate 所有 size=20 先前策略** (E67 h256w50: mean=5.58, P≥8=19.2%); `sel17_overdue3_20` 首破 30% 密度 (mean=6.00). size=22: `sel_prod_b5_22` mean=6.45 > sel20_cold2_22 (6.36) 于同 P≥8=25.8%. **反直觉: product scoring 在 size=20 下 P≥8 跌至 6.5% (低于随机 9.5%!) — overdue 权重过大压制精确 sel 信号; size=22/25 product 有边际收益**."
    )
    lines.append(
        "16. **选 SOTA 规则**: 同池大小内 Pareto-dominate (mean + P≥8 + P≥10 全面不劣) 且 lift > 随机基线 (size=N → random_mean=N/4)."
    )
    lines.append(
        "17. **E79 跨日常客惩罚**: 在 E72 当日 selectivity 外, 对历史预测率高于 25% 随机基线的万年常客加中性/向下惩罚, 不奖励低频号. 结果: size=35 `staple_b025_sel28_overdue7` mean=9.77 P(≥8)=87.1% P(≥10)=64.5%; `staple_b1_sel28_overdue7` P(≥10)=67.7% max=15. 这是对 04-30 观察到的 4/7/11/15/19/23/27/31/50/54/58/73/77 跨日高频现象的直接修正; xLSTM 同样显示常客问题, 但历史仅 6 天, 暂只作为观察不进回测权重."
    )
    lines.append("")

    payload = {
        "date": date,
        "history_days": {
            "lstm": len(lstm_history),
            "xlstm": len(xlstm_history),
        },
        "lstm_config_stats": lstm_stats,
        "xlstm_config_stats": xlstm_stats,
        "lstm_hidden_rollup": [row._asdict() for row in hidden_rows],
        "lstm_window_rollup": [row._asdict() for row in window_rows],
        "pool_backtests": [
            {
                **{k: v for k, v in result._asdict().items() if k != "days"},
                "days": [
                    {
                        "date": day.date,
                        "picked_labels": day.picked_labels,
                        "pool": sorted(day.pool),
                        "hits": day.hits,
                    }
                    for day in result.days
                ],
            }
            for result in pool_results + joint_results
        ],
        "today_candidates": {
            "top3_vote20": {
                "labels": today_labels_top3,
                "pool": sorted(today_pool_top3),
            },
            "top5_vote20": {
                "labels": today_labels_top5,
                "pool": sorted(today_pool_top5),
            },
            "h256_or_w50_vote20": {
                "labels": today_sweet_labels,
                "pool": sorted(today_sweet_pool),
            },
            "h256_512_or_w15_50_vote20": {
                "labels": today_combo_labels,
                "pool": sorted(today_combo_pool),
            },
            "lstm_core15_cold5_vote20": {
                "labels": today_combo_labels,
                "pool": sorted(today_core15_cold5_pool),
            },
            "lstm_h256w50_core15_cold5": {
                "labels": today_sweet_labels,
                "pool": sorted(today_h256w50_core15_cold5_pool),
            },
            "joint_lstm_xlstm_all_vote20": {
                "labels": sorted(today_combined),
                "pool": sorted(today_joint_pool),
            },
            # E68
            "lstm_core17_cold5_22": {
                "labels": today_combo_labels,
                "pool": sorted(today_core17_cold5_pool),
            },
            "lstm_core20_cold5_25": {
                "labels": today_combo_labels,
                "pool": sorted(today_core20_cold5_pool),
            },
            # E70: 25号 new strategies
            "lstm_core20_overdue5_25": {
                "labels": today_combo_labels,
                "pool": sorted(today_core20_overdue5_25_pool),
            },
            "lstm_core20_cold3_overdue2_25": {
                "labels": today_combo_labels,
                "pool": sorted(today_core20_cold3_overdue2_25_pool),
            },
            "lstm_recent10_core20_cold5_25": {
                "labels": today_recent_labels[:20],
                "pool": sorted(today_recent10_core20_cold5_25_pool),
            },
            "joint_core20_cold5_25": {
                "labels": _joint_combo_labels,
                "pool": sorted(today_joint_core20_cold5_25_pool),
            },
            "lstm_h256_all_vote25": {
                "labels": _h256_labels,
                "pool": sorted(today_h256_all_vote25_pool),
            },
            "lstm_h256_512_1024_vote25": {
                "labels": _h256_512_1024_labels,
                "pool": sorted(today_h256_512_1024_vote25_pool),
            },
            "lstm_core22_cold3_25": {
                "labels": today_combo_labels,
                "pool": sorted(today_core22_cold3_25_pool),
            },
            "lstm_core20_cold5_cw60_25": {
                "labels": today_combo_labels,
                "pool": sorted(today_core20_cold5_cw60_25_pool),
            },
            # E70: 22号 new strategies
            "lstm_core17_overdue5_22": {
                "labels": today_combo_labels,
                "pool": sorted(today_core17_overdue5_22_pool),
            },
            "lstm_recent10_core17_cold5_22": {
                "labels": today_recent_labels[:20],
                "pool": sorted(today_recent10_core17_cold5_22_pool),
            },
            "joint_core17_cold5_22": {
                "labels": _joint_combo_labels,
                "pool": sorted(today_joint_core17_cold5_22_pool),
            },
            # E70: vote-replace strategies
            "lstm_vote25_replace3_cold": {
                "labels": today_combo_labels,
                "pool": sorted(today_vote25_replace3_cold_pool),
            },
            "lstm_vote25_replace5_cold": {
                "labels": today_combo_labels,
                "pool": sorted(today_vote25_replace5_cold_pool),
            },
            "lstm_vote25_replace3_overdue": {
                "labels": today_combo_labels,
                "pool": sorted(today_vote25_replace3_overdue_pool),
            },
            "lstm_vote22_replace3_cold": {
                "labels": today_combo_labels,
                "pool": sorted(today_vote22_replace3_cold_pool),
            },
            # E71: precision-weighted/filtered pools
            "lstm_prec_weighted_25": {
                "labels": today_combo_labels,
                "pool": sorted(today_prec_weighted_25_pool),
            },
            "lstm_prec_weighted_25_a05": {
                "labels": today_combo_labels,
                "pool": sorted(today_prec_weighted_25_a05_pool),
            },
            "lstm_prec_weighted_22": {
                "labels": today_combo_labels,
                "pool": sorted(today_prec_weighted_22_pool),
            },
            "lstm_prec_filter20_25": {
                "labels": today_combo_labels,
                "pool": sorted(today_prec_filter20_25_pool),
            },
            "lstm_prec_filter22_25": {
                "labels": today_combo_labels,
                "pool": sorted(today_prec_filter22_25_pool),
            },
            "lstm_prec_filter20_22": {
                "labels": today_combo_labels,
                "pool": sorted(today_prec_filter20_22_pool),
            },
            # E72: selectivity pools
            "lstm_sel20_cold5_25": {
                "labels": _sota_labels_e72,
                "pool": sorted(today_sel20_cold5_25_pool),
            },
            "lstm_sel22_cold3_25": {
                "labels": _sota_labels_e72,
                "pool": sorted(today_sel22_cold3_25_pool),
            },
            "lstm_sel25_25": {
                "labels": _sota_labels_e72,
                "pool": sorted(today_sel25_25_pool),
            },
            "lstm_sel17_cold5_22": {
                "labels": _sota_labels_e72,
                "pool": sorted(today_sel17_cold5_22_pool),
            },
            "lstm_sel20_cold2_22": {
                "labels": _sota_labels_e72,
                "pool": sorted(today_sel20_cold2_22_pool),
            },
            # E73: h256/w50-focused selectivity
            "lstm_h256sel25_25": {
                "labels": _h256_sota_labels,
                "pool": sorted(today_h256sel25_25_pool),
            },
            "lstm_h256sel20_cold5_25": {
                "labels": _h256_sota_labels,
                "pool": sorted(today_h256sel20_cold5_25_pool),
            },
            "lstm_h256sel22_22": {
                "labels": _h256_sota_labels,
                "pool": sorted(today_h256sel22_22_pool),
            },
            "lstm_w50sel25_25": {
                "labels": _w50_sota_labels,
                "pool": sorted(today_w50sel25_25_pool),
            },
            "lstm_h256w50sel25_25": {
                "labels": _h256w50_labels,
                "pool": sorted(today_h256w50sel25_25_pool),
            },
            # E74: freq × selectivity combined
            "lstm_freq_sel25_a05": {
                "labels": _sota_labels_e72,
                "pool": sorted(today_freq_sel25_a05_pool),
            },
            "lstm_freq_sel25_a10": {
                "labels": _sota_labels_e72,
                "pool": sorted(today_freq_sel25_a10_pool),
            },
            "lstm_freq_sel22_cold3_a05": {
                "labels": _sota_labels_e72,
                "pool": sorted(today_freq_sel22_cold3_a05_pool),
            },
            "lstm_freq_sel20_cold5_a05": {
                "labels": _sota_labels_e72,
                "pool": sorted(today_freq_sel20_cold5_a05_pool),
            },
            # E75: overdue supplement to selectivity
            "lstm_sel22_overdue3_25": {
                "labels": _sota_labels_e72,
                "pool": sorted(today_sel22_overdue3_25_pool),
            },
            "lstm_sel20_overdue5_25": {
                "labels": _sota_labels_e72,
                "pool": sorted(today_sel20_overdue5_25_pool),
            },
            "lstm_sel20_cold2_overdue3_25": {
                "labels": _sota_labels_e72,
                "pool": sorted(today_sel20_cold2_overdue3_25_pool),
            },
            # E75 preview: xLSTM-differential selectivity (today only, no backtest)
            "lstm_sel_xl25": {
                "labels": _sota_labels_e72,
                "pool": sorted(today_sel_xl25_pool),
            },
            "lstm_sel_xl22_cold3": {
                "labels": _sota_labels_e72,
                "pool": sorted(today_sel_xl22_cold3_pool),
            },
            # E76: expanded pool sizes (28/30) — selectivity tail Pareto-dominates size=25
            "lstm_sel25_overdue3_28": {
                "labels": _sota_labels_e72,
                "pool": sorted(today_sel25_overdue3_28_pool),
            },
            "lstm_sel23_overdue5_28": {
                "labels": _sota_labels_e72,
                "pool": sorted(today_sel23_overdue5_28_pool),
            },
            "lstm_sel27_overdue3_30": {
                "labels": _sota_labels_e72,
                "pool": sorted(today_sel27_overdue3_30_pool),
            },
            "lstm_sel25_overdue5_30": {
                "labels": _sota_labels_e72,
                "pool": sorted(today_sel25_overdue5_30_pool),
            },
            # E77: expanded pool sizes (32/35) — testing selectivity tail beyond position 30
            "lstm_sel29_overdue3_32": {
                "labels": _sota_labels_e72,
                "pool": sorted(today_sel29_overdue3_32_pool),
            },
            "lstm_sel27_overdue5_32": {
                "labels": _sota_labels_e72,
                "pool": sorted(today_sel27_overdue5_32_pool),
            },
            "lstm_sel30_overdue2_32": {
                "labels": _sota_labels_e72,
                "pool": sorted(today_sel30_overdue2_32_pool),
            },
            "lstm_sel30_overdue5_35": {
                "labels": _sota_labels_e72,
                "pool": sorted(today_sel30_overdue5_35_pool),
            },
            "lstm_sel32_overdue3_35": {
                "labels": _sota_labels_e72,
                "pool": sorted(today_sel32_overdue3_35_pool),
            },
            # E79: cross-day staple penalty
            "lstm_staple_b1_sel15_overdue5_20": {
                "labels": _sota_labels_e72,
                "pool": sorted(today_staple_b1_sel15_overdue5_20_pool),
            },
            "lstm_staple_b075_sel15_overdue7_22": {
                "labels": _sota_labels_e72,
                "pool": sorted(today_staple_b075_sel15_overdue7_22_pool),
            },
            "lstm_staple_b075_sel21_overdue7_28": {
                "labels": _sota_labels_e72,
                "pool": sorted(today_staple_b075_sel21_overdue7_28_pool),
            },
            "lstm_staple_b2_sel23_overdue7_30": {
                "labels": _sota_labels_e72,
                "pool": sorted(today_staple_b2_sel23_overdue7_30_pool),
            },
            "lstm_staple_b075_sel25_overdue7_32": {
                "labels": _sota_labels_e72,
                "pool": sorted(today_staple_b075_sel25_overdue7_32_pool),
            },
            "lstm_staple_b025_sel28_overdue7_35": {
                "labels": _sota_labels_e72,
                "pool": sorted(today_staple_b025_sel28_overdue7_35_pool),
            },
            "lstm_staple_b1_sel28_overdue7_35": {
                "labels": _sota_labels_e72,
                "pool": sorted(today_staple_b1_sel28_overdue7_35_pool),
            },
            # E80: hard blacklist top-K negative-edge staples
            "lstm_blk5_sel15_overdue5_20": {
                "labels": _sota_labels_e72,
                "pool": sorted(today_blk5_sel15_overdue5_20_pool),
            },
            "lstm_blk8_sel15_overdue5_20": {
                "labels": _sota_labels_e72,
                "pool": sorted(today_blk8_sel15_overdue5_20_pool),
            },
            "lstm_blk5_sel15_overdue7_22": {
                "labels": _sota_labels_e72,
                "pool": sorted(today_blk5_sel15_overdue7_22_pool),
            },
            "lstm_blk8_sel15_overdue7_22": {
                "labels": _sota_labels_e72,
                "pool": sorted(today_blk8_sel15_overdue7_22_pool),
            },
            "lstm_blk5_lb30_sel15_overdue7_22": {
                "labels": _sota_labels_e72,
                "pool": sorted(today_blk5_lb30_sel15_overdue7_22_pool),
            },
            "lstm_blk6_sel18_overdue7_25": {
                "labels": _sota_labels_e72,
                "pool": sorted(today_blk6_sel18_overdue7_25_pool),
            },
            "lstm_blk10_sel18_overdue7_25": {
                "labels": _sota_labels_e72,
                "pool": sorted(today_blk10_sel18_overdue7_25_pool),
            },
            "lstm_blk6_lb30_sel18_overdue7_25": {
                "labels": _sota_labels_e72,
                "pool": sorted(today_blk6_lb30_sel18_overdue7_25_pool),
            },
            "lstm_blk6_sel21_overdue7_28": {
                "labels": _sota_labels_e72,
                "pool": sorted(today_blk6_sel21_overdue7_28_pool),
            },
            "lstm_blk10_sel21_overdue7_28": {
                "labels": _sota_labels_e72,
                "pool": sorted(today_blk10_sel21_overdue7_28_pool),
            },
            "lstm_blk8_sel23_overdue7_30": {
                "labels": _sota_labels_e72,
                "pool": sorted(today_blk8_sel23_overdue7_30_pool),
            },
            "lstm_blk12_sel23_overdue7_30": {
                "labels": _sota_labels_e72,
                "pool": sorted(today_blk12_sel23_overdue7_30_pool),
            },
            "lstm_blk10_sel25_overdue7_32": {
                "labels": _sota_labels_e72,
                "pool": sorted(today_blk10_sel25_overdue7_32_pool),
            },
            "lstm_blk14_sel25_overdue7_32": {
                "labels": _sota_labels_e72,
                "pool": sorted(today_blk14_sel25_overdue7_32_pool),
            },
            "lstm_blk10_sel28_overdue7_35": {
                "labels": _sota_labels_e72,
                "pool": sorted(today_blk10_sel28_overdue7_35_pool),
            },
            "lstm_blk14_sel28_overdue7_35": {
                "labels": _sota_labels_e72,
                "pool": sorted(today_blk14_sel28_overdue7_35_pool),
            },
            # E78: product scoring (sel × overdue unified) + smaller tight pools
            "lstm_sel_prod_b3_20": {
                "labels": _sota_labels_e72,
                "pool": sorted(today_sel_prod_b3_20_pool),
            },
            "lstm_sel_prod_b5_20": {
                "labels": _sota_labels_e72,
                "pool": sorted(today_sel_prod_b5_20_pool),
            },
            "lstm_sel_prod_b3_22": {
                "labels": _sota_labels_e72,
                "pool": sorted(today_sel_prod_b3_22_pool),
            },
            "lstm_sel_prod_b5_22": {
                "labels": _sota_labels_e72,
                "pool": sorted(today_sel_prod_b5_22_pool),
            },
            "lstm_sel_prod_b3_25": {
                "labels": _sota_labels_e72,
                "pool": sorted(today_sel_prod_b3_25_pool),
            },
            "lstm_sel15_overdue5_20": {
                "labels": _sota_labels_e72,
                "pool": sorted(today_sel15_overdue5_20_pool),
            },
            "lstm_sel17_overdue3_20": {
                "labels": _sota_labels_e72,
                "pool": sorted(today_sel17_overdue3_20_pool),
            },
            # E81: size=20 density sweep
            "lstm_staple_b15_sel15_overdue5_20": {
                "labels": _sota_labels_e72,
                "pool": sorted(today_staple_b15_sel15_overdue5_20_pool),
            },
            "lstm_staple_b2_sel15_overdue5_20": {
                "labels": _sota_labels_e72,
                "pool": sorted(today_staple_b2_sel15_overdue5_20_pool),
            },
            "lstm_staple_b3_sel15_overdue5_20": {
                "labels": _sota_labels_e72,
                "pool": sorted(today_staple_b3_sel15_overdue5_20_pool),
            },
            "lstm_staple_b1_sel16_overdue4_20": {
                "labels": _sota_labels_e72,
                "pool": sorted(today_staple_b1_sel16_overdue4_20_pool),
            },
            "lstm_staple_b1_sel17_overdue3_20": {
                "labels": _sota_labels_e72,
                "pool": sorted(today_staple_b1_sel17_overdue3_20_pool),
            },
            "lstm_staple_b1_sel14_overdue6_20": {
                "labels": _sota_labels_e72,
                "pool": sorted(today_staple_b1_sel14_overdue6_20_pool),
            },
            "lstm_staple_b15_sel16_overdue4_20": {
                "labels": _sota_labels_e72,
                "pool": sorted(today_staple_b15_sel16_overdue4_20_pool),
            },
            "lstm_staple_b15_sel17_overdue3_20": {
                "labels": _sota_labels_e72,
                "pool": sorted(today_staple_b15_sel17_overdue3_20_pool),
            },
            "lstm_staple_b1_sel18_overdue2_20": {
                "labels": _sota_labels_e72,
                "pool": sorted(today_staple_b1_sel18_overdue2_20_pool),
            },
            "lstm_staple_b1_sel20_20": {
                "labels": _sota_labels_e72,
                "pool": sorted(today_staple_b1_sel20_20_pool),
            },
            "lstm_blk3_sel15_overdue5_20": {
                "labels": _sota_labels_e72,
                "pool": sorted(today_blk3_sel15_overdue5_20_pool),
            },
            "lstm_blk4_sel15_overdue5_20": {
                "labels": _sota_labels_e72,
                "pool": sorted(today_blk4_sel15_overdue5_20_pool),
            },
            "lstm_sel17_overdue5_22": {
                "labels": _sota_labels_e72,
                "pool": sorted(today_sel17_overdue5_22_pool),
            },
            # E82: AG-LSTM joint pools (multiplicative AG boost / AG-supplement)
            "ag_lstm_beta05_sel17_ov3_20": {
                "labels": _sota_labels_e72,
                "pool": sorted(today_ag_lstm_beta05_sel17_ov3_20_pool),
            },
            "ag_lstm_beta10_sel17_ov3_20": {
                "labels": _sota_labels_e72,
                "pool": sorted(today_ag_lstm_beta10_sel17_ov3_20_pool),
            },
            "ag_lstm_beta20_sel17_ov3_20": {
                "labels": _sota_labels_e72,
                "pool": sorted(today_ag_lstm_beta20_sel17_ov3_20_pool),
            },
            "ag_lstm_core16_ag4_20": {
                "labels": _sota_labels_e72,
                "pool": sorted(today_ag_lstm_core16_ag4_20_pool),
            },
            "ag_lstm_core15_ag5_20": {
                "labels": _sota_labels_e72,
                "pool": sorted(today_ag_lstm_core15_ag5_20_pool),
            },
            "ag_lstm_core14_ag3_ov3_20": {
                "labels": _sota_labels_e72,
                "pool": sorted(today_ag_lstm_core14_ag3_ov3_20_pool),
            },
            "ag_lstm_core16_ag2_ov2_20": {
                "labels": _sota_labels_e72,
                "pool": sorted(today_ag_lstm_core16_ag2_ov2_20_pool),
            },
            # E82c: E80 blacklist + AG supplement
            "ag_blk3_core15_ag5_20": {
                "labels": _sota_labels_e72,
                "pool": sorted(today_ag_blk3_core15_ag5_20_pool),
            },
            "ag_blk3_core15_ag3_ov2_20": {
                "labels": _sota_labels_e72,
                "pool": sorted(today_ag_blk3_core15_ag3_ov2_20_pool),
            },
            "ag_blk3_core17_ag3_20": {
                "labels": _sota_labels_e72,
                "pool": sorted(today_ag_blk3_core17_ag3_20_pool),
            },
            "ag_blk4_core14_ag4_ov2_20": {
                "labels": _sota_labels_e72,
                "pool": sorted(today_ag_blk4_core14_ag4_ov2_20_pool),
            },
            "ag_blk5_core15_ag3_ov2_20": {
                "labels": _sota_labels_e72,
                "pool": sorted(today_ag_blk5_core15_ag3_ov2_20_pool),
            },
            "ag_blk5_core15_ag5_20": {
                "labels": _sota_labels_e72,
                "pool": sorted(today_ag_blk5_core15_ag5_20_pool),
            },
            "ag_blk3_core15_ag5_ov2_22": {
                "labels": _sota_labels_e72,
                "pool": sorted(today_ag_blk3_core15_ag5_ov2_22_pool),
            },
            "ag_blk5_core15_ag4_ov3_22": {
                "labels": _sota_labels_e72,
                "pool": sorted(today_ag_blk5_core15_ag4_ov3_22_pool),
            },
            # E82e: AG Bayesian prior weighting
            "ag_weighted_a05b15_sel17_ov3_20": {
                "labels": _sota_labels_e72,
                "pool": sorted(today_ag_weighted_a05b15_sel17_ov3_20_pool),
            },
            "ag_weighted_a03b20_sel17_ov3_20": {
                "labels": _sota_labels_e72,
                "pool": sorted(today_ag_weighted_a03b20_sel17_ov3_20_pool),
            },
            "ag_w_blk3_a05b15_sel15_ov5_20": {
                "labels": _sota_labels_e72,
                "pool": sorted(today_ag_w_blk3_a05b15_sel15_ov5_20_pool),
            },
            "ag_w_blk3_a05b15_sel17_ov5_22": {
                "labels": _sota_labels_e72,
                "pool": sorted(today_ag_w_blk3_a05b15_sel17_ov5_22_pool),
            },
            # E82f: tight pools (size 16, 18)
            "lstm_blk3_sel15_overdue3_18": {
                "labels": _sota_labels_e72,
                "pool": sorted(today_lstm_blk3_sel15_overdue3_18_pool),
            },
            "lstm_blk3_sel16_overdue2_18": {
                "labels": _sota_labels_e72,
                "pool": sorted(today_lstm_blk3_sel16_overdue2_18_pool),
            },
            "lstm_staple_b1_sel16_overdue2_18": {
                "labels": _sota_labels_e72,
                "pool": sorted(today_lstm_staple_b1_sel16_overdue2_18_pool),
            },
            "lstm_staple_b1_sel14_overdue2_16": {
                "labels": _sota_labels_e72,
                "pool": sorted(today_lstm_staple_b1_sel14_overdue2_16_pool),
            },
            "lstm_blk3_sel14_overdue2_16": {
                "labels": _sota_labels_e72,
                "pool": sorted(today_lstm_blk3_sel14_overdue2_16_pool),
            },
            "ag_blk3_core15_ag3_18": {
                "labels": _sota_labels_e72,
                "pool": sorted(today_ag_blk3_core15_ag3_18_pool),
            },
            "ag_blk3_core14_ag2_16": {
                "labels": _sota_labels_e72,
                "pool": sorted(today_ag_blk3_core14_ag2_16_pool),
            },
            # E85: Coverage-augmented pools — break 71% union coverage ceiling
            "cov2_blk3_sel13_ov2_20": {
                "labels": _sota_labels_e72,
                "pool": sorted(today_cov2_blk3_sel13_ov2_20_pool),
            },
            "cov3_blk3_sel12_ov2_20": {
                "labels": _sota_labels_e72,
                "pool": sorted(today_cov3_blk3_sel12_ov2_20_pool),
            },
            "cov2_sel18_20": {
                "labels": _sota_labels_e72,
                "pool": sorted(today_cov2_sel18_20_pool),
            },
            "cov3_sel17_20": {
                "labels": _sota_labels_e72,
                "pool": sorted(today_cov3_sel17_20_pool),
            },
            "cov3_blk3_sel14_ov2_22": {
                "labels": _sota_labels_e72,
                "pool": sorted(today_cov3_blk3_sel14_ov2_22_pool),
            },
            "cov5_blk3_sel12_ov2_22": {
                "labels": _sota_labels_e72,
                "pool": sorted(today_cov5_blk3_sel12_ov2_22_pool),
            },
            # E86: pure statistical baselines (uncorrelated signal source)
            "freq30_pure_20": {
                "labels": ["freq30"],
                "pool": sorted(today_freq30_pure_20_pool),
            },
            "freq60_pure_20": {
                "labels": ["freq60"],
                "pool": sorted(today_freq60_pure_20_pool),
            },
            "recency_d095_pure_20": {
                "labels": ["recency_d095"],
                "pool": sorted(today_recency_d095_pure_20_pool),
            },
            "recency_d080_pure_20": {
                "labels": ["recency_d080"],
                "pool": sorted(today_recency_d080_pure_20_pool),
            },
            # E84: Triple fusion (LSTM + xLSTM + AG WeightedEnsemble)
            "triple_eq_sel17_ov3_20": {
                "labels": _sota_labels_e72,
                "pool": sorted(today_triple_eq_sel17_ov3_20_pool),
            },
            "triple_lstmHeavy_sel17_ov3_20": {
                "labels": _sota_labels_e72,
                "pool": sorted(today_triple_lstmHeavy_sel17_ov3_20_pool),
            },
            "triple_agHeavy_sel17_ov3_20": {
                "labels": _sota_labels_e72,
                "pool": sorted(today_triple_agHeavy_sel17_ov3_20_pool),
            },
            "triple_blk3_sel15_ov5_20": {
                "labels": _sota_labels_e72,
                "pool": sorted(today_triple_blk3_sel15_ov5_20_pool),
            },
            "triple_blk3_sel17_ov5_22": {
                "labels": _sota_labels_e72,
                "pool": sorted(today_triple_blk3_sel17_ov5_22_pool),
            },
            # E83: meta-selector adaptive pools (picks best of past 7 days)
            "meta_K7_mean_20": {
                "labels": [today_meta_K7_mean_20_picked],
                "pool": sorted(today_meta_K7_mean_20_pool),
            },
            "meta_K7_pge8_20": {
                "labels": [today_meta_K7_pge8_20_picked],
                "pool": sorted(today_meta_K7_pge8_20_pool),
            },
            "meta_K5_mean_20": {
                "labels": [today_meta_K5_mean_20_picked],
                "pool": sorted(today_meta_K5_mean_20_pool),
            },
            "meta_K10_mean_20": {
                "labels": [today_meta_K10_mean_20_picked],
                "pool": sorted(today_meta_K10_mean_20_pool),
            },
            "meta_K7_mean_22": {
                "labels": [today_meta_K7_mean_22_picked],
                "pool": sorted(today_meta_K7_mean_22_pool),
            },
            # E83b: ensemble meta — top-K recent winners merged
            "meta_ens_K7_top3_20": {
                "labels": today_meta_ens_K7_top3_20_picked,
                "pool": sorted(today_meta_ens_K7_top3_20_pool),
            },
            "meta_ens_K7_top2_20": {
                "labels": today_meta_ens_K7_top2_20_picked,
                "pool": sorted(today_meta_ens_K7_top2_20_pool),
            },
            # E83c: recency-weighted meta
            "meta_K20_decay03_20": {
                "labels": [today_meta_K20_decay03_20_picked],
                "pool": sorted(today_meta_K20_decay03_20_pool),
            },
            "meta_K14_decay03_20": {
                "labels": [today_meta_K14_decay03_20_picked],
                "pool": sorted(today_meta_K14_decay03_20_pool),
            },
            "meta_K10_decay03_20": {
                "labels": [today_meta_K10_decay03_20_picked],
                "pool": sorted(today_meta_K10_decay03_20_pool),
            },
            # E83d: regime-aware meta — splits by AG concentration
            "meta_regime_ag_20": {
                "labels": [today_meta_regime_ag_20_picked],
                "pool": sorted(today_meta_regime_ag_20_pool),
            },
            # E83e: jackpot-aware meta
            "meta_K10_jackpot_20": {
                "labels": [today_meta_K10_jackpot_20_picked],
                "pool": sorted(today_meta_K10_jackpot_20_pool),
            },
            "meta_K14_jackpot_20": {
                "labels": [today_meta_K14_jackpot_20_picked],
                "pool": sorted(today_meta_K14_jackpot_20_pool),
            },
            # E87: second-order weighted meta over trackable size-20 SOTA pools
            "meta2_K10_top4_decay08_mean_20": {
                "labels": today_meta2_K10_top4_decay08_mean_20_picked,
                "pool": sorted(today_meta2_K10_top4_decay08_mean_20_pool),
            },
            "meta2_K10_top10_meanScore_20": {
                "labels": today_meta2_K10_top10_meanScore_20_picked,
                "pool": sorted(today_meta2_K10_top10_meanScore_20_pool),
            },
            # E88: zone-rebalance wrappers (target 2..4 per zone, vote-aware swaps)
            "zone24_meta2_K10_top4_decay08_mean_20": {
                "labels": ["zone_rebal[2,4]"]
                + list(today_meta2_K10_top4_decay08_mean_20_picked or []),
                "pool": sorted(today_zone24_meta2_K10_top4_pool),
            },
            "zone24_meta_K14_decay03_20": {
                "labels": ["zone_rebal[2,4]", today_meta_K14_decay03_20_picked],
                "pool": sorted(today_zone24_meta_K14_decay03_pool),
            },
            "zone24_meta_K20_decay03_20": {
                "labels": ["zone_rebal[2,4]", today_meta_K20_decay03_20_picked],
                "pool": sorted(today_zone24_meta_K20_decay03_pool),
            },
            # E90: sparse statistical predictor pools (Croston/ADIDA/IMAPA/NPTS)
            "sparse_all_vote_25": {
                "labels": sorted(today_sparse_preds),
                "pool": sorted(today_sparse_all_pool),
            },
            "sparse_npts_only_20": {
                "labels": sorted(today_npts_preds),
                "pool": sorted(today_npts_only_20_pool),
            },
            "sparse_npts_only_25": {
                "labels": sorted(today_npts_preds),
                "pool": sorted(today_npts_only_25_pool),
            },
            "lstm_core17_npts3_20": {
                "labels": today_combo_labels,
                "pool": sorted(today_core17_npts3_20_pool),
            },
            "lstm_core15_npts5_20": {
                "labels": today_combo_labels,
                "pool": sorted(today_core15_npts5_20_pool),
            },
            "lstm_core20_npts5_25": {
                "labels": today_combo_labels,
                "pool": sorted(today_core20_npts5_25_pool),
            },
            "lstm_core17_npts5_22": {
                "labels": today_combo_labels,
                "pool": sorted(today_core17_npts5_22_pool),
            },
            # E91: NeuralForecast deep models (DeepAR Bernoulli + NHITS + PatchTST)
            "nf_all_vote_20": {
                "labels": sorted(today_nf_preds),
                "pool": sorted(today_nf_all_vote_20_pool),
            },
            "nf_all_vote_25": {
                "labels": sorted(today_nf_preds),
                "pool": sorted(today_nf_all_vote_25_pool),
            },
            "nf_deepar_only_20": {
                "labels": sorted(today_deepar_preds),
                "pool": sorted(today_deepar_only_20_pool),
            },
            "lstm_core17_nf3_20": {
                "labels": today_combo_labels,
                "pool": sorted(today_core17_nf3_20_pool),
            },
            "lstm_core15_nf5_20": {
                "labels": today_combo_labels,
                "pool": sorted(today_core15_nf5_20_pool),
            },
            "lstm_core20_nf5_25": {
                "labels": today_combo_labels,
                "pool": sorted(today_core20_nf5_25_pool),
            },
            "lstm_core17_nf5_22": {
                "labels": today_combo_labels,
                "pool": sorted(today_core17_nf5_22_pool),
            },
            "lstm_core17_deepar3_20": {
                "labels": today_combo_labels,
                "pool": sorted(today_core17_deepar3_20_pool),
            },
            # E92: continuous-score blend (LSTM-sel-staple ± NF / sparse / AG, z-normalised)
            "blend_blk3_lstm_only_20": {
                "labels": _sota_labels_e72,
                "pool": sorted(today_blend_blk3_lstm_only_20_pool),
            },
            "blend_blk3_lstm_only_22": {
                "labels": _sota_labels_e72,
                "pool": sorted(today_blend_blk3_lstm_only_22_pool),
            },
            "blend_lstm_only_22": {
                "labels": _sota_labels_e72,
                "pool": sorted(today_blend_lstm_only_22_pool),
            },
            "blend_blk3_lstm_nf_22": {
                "labels": _sota_labels_e72,
                "pool": sorted(today_blend_blk3_lstm_nf_22_pool),
            },
            "blend_lstm_nf_npts_25": {
                "labels": _sota_labels_e72,
                "pool": sorted(today_blend_lstm_nf_npts_25_pool),
            },
            # E93: recency-winner config picker (top-K configs by recent raw hits, vote-merge)
            "recency_top5_K7_20": {
                "labels": today_recency_top5_K7_20_labels,
                "pool": sorted(today_recency_top5_K7_20_pool),
            },
            "recency_top5_K14_20": {
                "labels": today_recency_top5_K14_20_labels,
                "pool": sorted(today_recency_top5_K14_20_pool),
            },
            "recency_top7_K7_20": {
                "labels": today_recency_top7_K7_20_labels,
                "pool": sorted(today_recency_top7_K7_20_pool),
            },
            "recency_top5_K7_22": {
                "labels": today_recency_top5_K7_22_labels,
                "pool": sorted(today_recency_top5_K7_22_pool),
            },
            "recency_top7_K7_25": {
                "labels": today_recency_top7_K7_25_labels,
                "pool": sorted(today_recency_top7_K7_25_pool),
            },
            "recency_top10_K10_25": {
                "labels": today_recency_top10_K10_25_labels,
                "pool": sorted(today_recency_top10_K10_25_pool),
            },
            "recency_top1_K3_20": {
                "labels": today_recency_top1_K3_20_labels,
                "pool": sorted(today_recency_top1_K3_20_pool),
            },
            "recency_top3_K10_20": {
                "labels": today_recency_top3_K10_20_labels,
                "pool": sorted(today_recency_top3_K10_20_pool),
            },
            # E94: cross-strategy multi-pool aggregation (majority vote / meta-of-strategies)
            "multi_majority_K3_of_M7": {
                "labels": _today_multi_strategy_names,
                "pool": sorted(today_multi_majority_K3_of_M7_pool),
            },
            "multi_majority_K4_of_M7": {
                "labels": _today_multi_strategy_names,
                "pool": sorted(today_multi_majority_K4_of_M7_pool),
            },
            "multi_majority_K5_of_M7": {
                "labels": _today_multi_strategy_names,
                "pool": sorted(today_multi_majority_K5_of_M7_pool),
            },
            "multi_majority_K3_cap30": {
                "labels": _today_multi_strategy_names,
                "pool": sorted(today_multi_majority_K3_cap30_pool),
            },
            "multi_majority_K4_cap25": {
                "labels": _today_multi_strategy_names,
                "pool": sorted(today_multi_majority_K4_cap25_pool),
            },
            "multi_majority_K5_cap22": {
                "labels": _today_multi_strategy_names,
                "pool": sorted(today_multi_majority_K5_cap22_pool),
            },
            "multi_majority_K5_cap20": {
                "labels": _today_multi_strategy_names,
                "pool": sorted(today_multi_majority_K5_cap20_pool),
            },
            "meta3_K7_mean": {
                "labels": [today_meta3_K7_mean_picked],
                "pool": sorted(today_meta3_K7_mean_pool),
            },
            "meta3_K10_mean": {
                "labels": [today_meta3_K10_mean_picked],
                "pool": sorted(today_meta3_K10_mean_pool),
            },
            "meta3_K10_pge10": {
                "labels": [today_meta3_K10_pge10_picked],
                "pool": sorted(today_meta3_K10_pge10_pool),
            },
            "meta3_K14_pge8": {
                "labels": [today_meta3_K14_pge8_picked],
                "pool": sorted(today_meta3_K14_pge8_pool),
            },
        },
    }

    return "\n".join(lines) + "\n", payload


def run(date: str, *, write: bool = False) -> tuple[str, dict]:
    report, payload = build_analysis(date)
    if write:
        out_dir = FORECAST_ROOT / date
        out_dir.mkdir(parents=True, exist_ok=True)
        md_path = out_dir / "LSTM_DENSITY_OPTIMIZER.md"
        json_path = out_dir / "lstm_density_optimizer.json"
        md_path.write_text(report, encoding="utf-8")
        json_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print(f"Wrote: {md_path}")
        print(f"Wrote: {json_path}")
    return report, payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", required=True, help="Forecast date, e.g. 2026-04-26")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    report, _payload = run(args.date, write=args.write)
    if not args.write:
        print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
