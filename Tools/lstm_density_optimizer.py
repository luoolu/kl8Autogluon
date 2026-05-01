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


def merge_histories(*histories: dict[str, dict[str, set[int]]]) -> dict[str, dict[str, set[int]]]:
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
            "xlstm_max": max((int(row["hits"]) for row in xlstm), default=0) if xlstm else None,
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
    min_label_history = min_label_history if min_label_history is not None else min_history_days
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
        days.append(PoolDay(date=date, picked_labels=labels, pool=pool, hits=len(pool & actuals[date])))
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
        days.append(PoolDay(date=date, picked_labels=sorted(labels), pool=pool, hits=len(pool & actuals[date])))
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
    return sorted(range(1, NUMBER_UNIVERSE + 1), key=lambda n: (last_seen.get(n, -1), n))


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
        days.append(PoolDay(date=date, picked_labels=labels, pool=pool, hits=len(pool & actuals[date])))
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
        cold_n = pool_size - len(core)  # recomputed after core build to handle underfill
        cold_sorted = _compute_cold_numbers(actuals, before_date=date, window=cold_window)
        supplement: list[int] = []
        for n in cold_sorted:
            if len(supplement) >= cold_n:
                break
            if n not in core:
                supplement.append(n)
        pool = core | set(supplement)
        days.append(PoolDay(date=date, picked_labels=labels, pool=pool, hits=len(pool & actuals[date])))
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
        days.append(PoolDay(date=date, picked_labels=labels, pool=pool, hits=len(pool & actuals[date])))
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
        cold_sorted = _compute_cold_numbers(actuals, before_date=date, window=cold_window)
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
        days.append(PoolDay(date=date, picked_labels=labels, pool=pool, hits=len(pool & actuals[date])))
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
        cold_sorted = _compute_cold_numbers(actuals, before_date=date, window=cold_window)
        supplement: list[int] = []
        for n in cold_sorted:
            if len(supplement) >= pool_size - len(core):
                break
            if n not in core:
                supplement.append(n)
        pool = core | set(supplement)
        days.append(PoolDay(date=date, picked_labels=labels, pool=pool, hits=len(pool & actuals[date])))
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
        top_nums, ranked_all = build_vote_pool_ordered(preds, labels, pool_size=pool_size)
        # The weakest pool members are the last n_replace in top_nums ordering
        # Preserve top (pool_size - n_replace) by vote, replace bottom n_replace
        keep = set(top_nums[: pool_size - n_replace])
        replaceable = set(top_nums[pool_size - n_replace :])
        if replace_source == "cold":
            candidates = _compute_cold_numbers(actuals, before_date=date, window=cold_window)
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
        days.append(PoolDay(date=date, picked_labels=labels, pool=pool, hits=len(pool & actuals[date])))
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
        prec = _compute_precision_weights(history, actuals, before_date=date, shrink_alpha=shrink_alpha)
        weighted: Counter = Counter()
        for label in labels:
            for n in preds[label]:
                weighted[n] += prec[n]
        ordered = sorted(weighted, key=lambda n: (-weighted[n], n))
        pool = set(ordered[:pool_size])
        days.append(PoolDay(date=date, picked_labels=labels, pool=pool, hits=len(pool & actuals[date])))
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
        prec = _compute_precision_weights(history, actuals, before_date=date, shrink_alpha=0.7)
        # Build extended ranked list then filter
        top, ranked_all = build_vote_pool_ordered(preds, labels, pool_size=pool_size + 20)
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
        days.append(PoolDay(date=date, picked_labels=labels, pool=set(pool[:pool_size]), hits=len(set(pool[:pool_size]) & actuals[date])))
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
        all_labels  = sorted(preds)
        if not sota_labels or not all_labels:
            continue
        n_sota = len(sota_labels)
        n_all  = len(all_labels)
        sota_votes: Counter[int] = Counter()
        all_votes:  Counter[int] = Counter()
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
                if len([x for x in supplement if x not in core_set]) >= n_cold + n_overdue:
                    break
                if n not in core_set and n not in supplement:
                    supplement.add(n)
        pool = core_set | supplement
        days.append(PoolDay(date=date, picked_labels=sota_labels, pool=pool, hits=len(pool & actuals[date])))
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
        all_labels  = sorted(preds)
        if not sota_labels or not all_labels:
            continue
        n_sota = len(sota_labels)
        n_all  = len(all_labels)
        sota_votes: Counter[int] = Counter()
        all_votes:  Counter[int] = Counter()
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
            n: selectivity[n] * (1.0 + overdue_boost * (NUMBER_UNIVERSE - overdue_rank[n]) / NUMBER_UNIVERSE)
            for n in range(1, NUMBER_UNIVERSE + 1)
        }
        pool = set(sorted(range(1, NUMBER_UNIVERSE + 1), key=lambda n: (-combined[n], n))[:pool_size])
        days.append(PoolDay(date=date, picked_labels=sota_labels, pool=pool, hits=len(pool & actuals[date])))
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
        days.append(PoolDay(date=date, picked_labels=sota_labels, pool=pool, hits=len(pool & actuals[date])))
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
            history, actuals,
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
        days.append(PoolDay(date=date, picked_labels=sota_labels, pool=pool, hits=len(pool & actuals[date])))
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
        all_labels  = sorted(preds)
        if not sota_labels or not all_labels:
            continue
        n_sota = len(sota_labels)
        n_all  = len(all_labels)
        sota_votes: Counter[int] = Counter()
        all_votes:  Counter[int] = Counter()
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
        days.append(PoolDay(date=date, picked_labels=sota_labels, pool=pool, hits=len(pool & actuals[date])))
    return summarize_days(name, days)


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
        days.append(PoolDay(date=date, picked_labels=labels, pool=pool, hits=len(pool & actuals[date])))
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
    out = [title, "", "| value | n_days | mean day-max | ge8 days | P(day max>=8) | ge10 days | max |", "|---:|---:|---:|---:|---:|---:|---:|"]
    ranked = sorted(rows, key=lambda row: (-row.ge8_rate, -row.mean_max, -row.max_hit, row.family_value))
    for row in ranked:
        out.append(
            f"| {row.family_value} | {row.n_days} | {row.mean_max:.2f} | {row.ge8_days} | "
            f"{row.ge8_rate:.1%} | {row.ge10_days} | {row.max_hit} |"
        )
    out.append("")
    return out


def _render_config_table(title: str, stats: dict[str, dict], *, min_n: int, limit: int) -> list[str]:
    out = [title, "", "| # | config | n | mean | ge8 | P(>=8) | ge9 | ge10 | max |", "|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
    ranked = sorted(
        ((label, s) for label, s in stats.items() if int(s["n"]) >= min_n),
        key=lambda item: (-item[1]["ge8_rate"], -item[1]["mean"], -item[1]["max"], item[0]),
    )
    for idx, (label, s) in enumerate(ranked[:limit], 1):
        out.append(
            f"| {idx} | `{label}` | {s['n']} | {s['mean']:.2f} | {s['ge8']} | "
            f"{s['ge8_rate']:.1%} | {s['ge9']} | {s['ge10']} | {s['max']} |"
        )
    out.append("")
    return out


def _render_pool_table(title: str, results: list[PoolBacktest]) -> list[str]:
    out = [title, "", "| strategy | n | avg pool | mean hits | max | P(>=7) | P(>=8) | P(>=9) | P(>=10) |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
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
    actuals = load_actuals()
    lstm_history = load_prediction_history(filename="lstm_predictions.csv", actuals=actuals)
    xlstm_history = load_prediction_history(filename="xlstm_predictions.csv", actuals=actuals)
    day_summary = build_day_summary(actuals, lstm_history, xlstm_history)

    date_dir = FORECAST_ROOT / date
    today_lstm = read_predictions(date_dir / "lstm_predictions.csv")
    today_xlstm = read_predictions(date_dir / "xlstm_predictions.csv")
    today_combined = {}
    today_combined.update(read_predictions(date_dir / "lstm_predictions.csv", prefix="L"))
    today_combined.update(read_predictions(date_dir / "xlstm_predictions.csv", prefix="X"))

    lstm_stats = config_stats(day_summary, key="lstm", before_date=date)
    xlstm_stats = config_stats(day_summary, key="xlstm", before_date=date)
    hidden_rows = family_rollup(day_summary, key="lstm", dimension="hidden", before_date=date)
    window_rows = family_rollup(day_summary, key="lstm", dimension="window", before_date=date)
    x_hidden_rows = family_rollup(day_summary, key="xlstm", dimension="hidden", before_date=date)
    x_window_rows = family_rollup(day_summary, key="xlstm", dimension="window", before_date=date)

    combined_history = merge_histories(
        load_prediction_history(filename="lstm_predictions.csv", actuals=actuals, prefix="L"),
        load_prediction_history(filename="xlstm_predictions.csv", actuals=actuals, prefix="X"),
    )
    joint_history = {
        d: preds for d, preds in combined_history.items()
        if any(label.startswith("X::") for label in preds)
    }

    pool_results = [
        all_vote_pool_backtest(lstm_history, actuals, pool_size=20, min_history_days=5, name="lstm_all_vote20"),
        walk_forward_topk_vote_pool(lstm_history, actuals, top_k=1, pool_size=20, min_history_days=5, name="lstm_top1_config20"),
        walk_forward_topk_vote_pool(lstm_history, actuals, top_k=3, pool_size=20, min_history_days=5, name="lstm_top3_vote20"),
        walk_forward_topk_vote_pool(lstm_history, actuals, top_k=5, pool_size=20, min_history_days=5, name="lstm_top5_vote20"),
        walk_forward_topk_vote_pool(lstm_history, actuals, top_k=10, pool_size=20, min_history_days=5, name="lstm_top10_vote20"),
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
            lstm_history, actuals, top_k=3, lookback=10, pool_size=20, min_history_days=5,
            name="lstm_top3_recent10_vote20",
        ),
        walk_forward_topk_recent_vote_pool(
            lstm_history, actuals, top_k=5, lookback=10, pool_size=20, min_history_days=5,
            name="lstm_top5_recent10_vote20",
        ),
        # E67: LSTM dense core-15 + 5 cold supplement (stay at 20 numbers)
        walk_forward_cold_supplement_pool(
            lstm_history, actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512} or cfg.window in {15, 50},
            core_size=15, cold_window=30, pool_size=20, min_history_days=5,
            name="lstm_core15_cold5_vote20",
        ),
        walk_forward_cold_supplement_pool(
            lstm_history, actuals,
            predicate=lambda cfg: cfg.hidden == 256 or cfg.window == 50,
            core_size=15, cold_window=30, pool_size=20, min_history_days=5,
            name="lstm_h256w50_core15_cold5",
        ),
        # E68: variable pool sizes — 22 and 25 numbers
        walk_forward_filter_vote_pool(
            lstm_history, actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512} or cfg.window in {15, 50},
            pool_size=22, min_history_days=5,
            name="lstm_h256_512_w15_50_vote22",
        ),
        walk_forward_cold_supplement_pool(
            lstm_history, actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512} or cfg.window in {15, 50},
            core_size=17, cold_window=30, pool_size=22, min_history_days=5,
            name="lstm_core17_cold5_vote22",
        ),
        walk_forward_filter_vote_pool(
            lstm_history, actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512} or cfg.window in {15, 50},
            pool_size=25, min_history_days=5,
            name="lstm_h256_512_w15_50_vote25",
        ),
        walk_forward_cold_supplement_pool(
            lstm_history, actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512} or cfg.window in {15, 50},
            core_size=20, cold_window=30, pool_size=25, min_history_days=5,
            name="lstm_core20_cold5_vote25",
        ),
        # E70: 25号 overdue supplement (numbers absent longest)
        walk_forward_overdue_supplement_pool(
            lstm_history, actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512} or cfg.window in {15, 50},
            core_size=20, pool_size=25, min_history_days=5,
            name="lstm_core20_overdue5_25",
        ),
        # E70: 25号 mixed cold(3) + overdue(2)
        walk_forward_mixed_supplement_pool(
            lstm_history, actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512} or cfg.window in {15, 50},
            core_size=20, n_cold=3, n_overdue=2, cold_window=30, pool_size=25, min_history_days=5,
            name="lstm_core20_cold3_overdue2_25",
        ),
        # E70: 25号 recent-10 scoring + cold supplement
        walk_forward_recent_supplement_pool(
            lstm_history, actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512} or cfg.window in {15, 50},
            lookback=10, core_size=20, cold_window=30, pool_size=25, min_history_days=5,
            name="lstm_recent10_core20_cold5_25",
        ),
        # E70: 25号 joint LSTM+xLSTM core + cold (combined_history includes X:: labels on xLSTM days)
        walk_forward_cold_supplement_pool(
            combined_history, actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512} or cfg.window in {15, 50},
            core_size=20, cold_window=30, pool_size=25, min_history_days=5,
            name="joint_core20_cold5_25",
        ),
        # E70: 25号 h=256 all windows vote
        walk_forward_filter_vote_pool(
            lstm_history, actuals,
            predicate=lambda cfg: cfg.hidden == 256,
            pool_size=25, min_history_days=5,
            name="lstm_h256_all_vote25",
        ),
        # E70: 25号 h=256/512/1024 (include 13-hit tail hidden)
        walk_forward_filter_vote_pool(
            lstm_history, actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024},
            pool_size=25, min_history_days=5,
            name="lstm_h256_512_1024_vote25",
        ),
        # E70: 25号 core22 + cold3 (larger core, smaller cold)
        walk_forward_cold_supplement_pool(
            lstm_history, actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512} or cfg.window in {15, 50},
            core_size=22, cold_window=30, pool_size=25, min_history_days=5,
            name="lstm_core22_cold3_25",
        ),
        # E70: 25号 cold window=60 (longer overdue lookback)
        walk_forward_cold_supplement_pool(
            lstm_history, actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512} or cfg.window in {15, 50},
            core_size=20, cold_window=60, pool_size=25, min_history_days=5,
            name="lstm_core20_cold5_cw60_25",
        ),
        # E70: 22号 overdue supplement
        walk_forward_overdue_supplement_pool(
            lstm_history, actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512} or cfg.window in {15, 50},
            core_size=17, pool_size=22, min_history_days=5,
            name="lstm_core17_overdue5_22",
        ),
        # E70: 22号 recent-10 scoring + cold supplement
        walk_forward_recent_supplement_pool(
            lstm_history, actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512} or cfg.window in {15, 50},
            lookback=10, core_size=17, cold_window=30, pool_size=22, min_history_days=5,
            name="lstm_recent10_core17_cold5_22",
        ),
        # E70: 22号 joint LSTM+xLSTM core + cold
        walk_forward_cold_supplement_pool(
            combined_history, actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512} or cfg.window in {15, 50},
            core_size=17, cold_window=30, pool_size=22, min_history_days=5,
            name="joint_core17_cold5_22",
        ),
        # E70: vote-replace strategies (replace weakest vote members with cold/overdue)
        walk_forward_vote_replace_pool(
            lstm_history, actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512} or cfg.window in {15, 50},
            pool_size=25, n_replace=3, replace_source="cold", cold_window=30, min_history_days=5,
            name="lstm_vote25_replace3_cold",
        ),
        walk_forward_vote_replace_pool(
            lstm_history, actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512} or cfg.window in {15, 50},
            pool_size=25, n_replace=5, replace_source="cold", cold_window=30, min_history_days=5,
            name="lstm_vote25_replace5_cold",
        ),
        walk_forward_vote_replace_pool(
            lstm_history, actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512} or cfg.window in {15, 50},
            pool_size=25, n_replace=3, replace_source="overdue", cold_window=30, min_history_days=5,
            name="lstm_vote25_replace3_overdue",
        ),
        walk_forward_vote_replace_pool(
            lstm_history, actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512} or cfg.window in {15, 50},
            pool_size=22, n_replace=3, replace_source="cold", cold_window=30, min_history_days=5,
            name="lstm_vote22_replace3_cold",
        ),
        # E71: precision-weighted pool (reweight votes by historical hit rate)
        walk_forward_precision_weighted_pool(
            lstm_history, actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512} or cfg.window in {15, 50},
            pool_size=25, min_history_days=10, shrink_alpha=0.7,
            name="lstm_prec_weighted_25",
        ),
        walk_forward_precision_weighted_pool(
            lstm_history, actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512} or cfg.window in {15, 50},
            pool_size=25, min_history_days=10, shrink_alpha=0.5,
            name="lstm_prec_weighted_25_a05",
        ),
        # E71: precision-filtered pool (hard remove low-precision numbers)
        walk_forward_precision_filtered_pool(
            lstm_history, actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512} or cfg.window in {15, 50},
            pool_size=25, min_prec=0.20, min_history_days=10,
            name="lstm_prec_filter20_25",
        ),
        walk_forward_precision_filtered_pool(
            lstm_history, actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512} or cfg.window in {15, 50},
            pool_size=25, min_prec=0.22, min_history_days=10,
            name="lstm_prec_filter22_25",
        ),
        # E71: precision-weighted 22号
        walk_forward_precision_weighted_pool(
            lstm_history, actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512} or cfg.window in {15, 50},
            pool_size=22, min_history_days=10, shrink_alpha=0.7,
            name="lstm_prec_weighted_22",
        ),
        walk_forward_precision_filtered_pool(
            lstm_history, actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512} or cfg.window in {15, 50},
            pool_size=22, min_prec=0.20, min_history_days=10,
            name="lstm_prec_filter20_22",
        ),
        # E72: selectivity pool — demote universal-consensus numbers, promote SOTA-selective ones
        walk_forward_selectivity_pool(
            lstm_history, actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024} and cfg.window in {10, 15, 40, 50},
            pool_size=25, n_cold=5,
            name="lstm_sel20_cold5_25",
        ),
        walk_forward_selectivity_pool(
            lstm_history, actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024} and cfg.window in {10, 15, 40, 50},
            pool_size=25, n_cold=3,
            name="lstm_sel22_cold3_25",
        ),
        walk_forward_selectivity_pool(
            lstm_history, actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024} and cfg.window in {10, 15, 40, 50},
            pool_size=25, n_cold=0,
            name="lstm_sel25_25",
        ),
        # E72: 22号 selectivity
        walk_forward_selectivity_pool(
            lstm_history, actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024} and cfg.window in {10, 15, 40, 50},
            pool_size=22, n_cold=5,
            name="lstm_sel17_cold5_22",
        ),
        walk_forward_selectivity_pool(
            lstm_history, actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024} and cfg.window in {10, 15, 40, 50},
            pool_size=22, n_cold=2,
            name="lstm_sel20_cold2_22",
        ),
        # E73: h256-focused selectivity (4 configs only — best architecture as SOTA oracle)
        walk_forward_selectivity_pool(
            lstm_history, actuals,
            predicate=lambda cfg: cfg.hidden == 256 and cfg.window in {10, 15, 40, 50},
            pool_size=25, n_cold=0,
            name="lstm_h256sel25_25",
        ),
        walk_forward_selectivity_pool(
            lstm_history, actuals,
            predicate=lambda cfg: cfg.hidden == 256 and cfg.window in {10, 15, 40, 50},
            pool_size=25, n_cold=5,
            name="lstm_h256sel20_cold5_25",
        ),
        walk_forward_selectivity_pool(
            lstm_history, actuals,
            predicate=lambda cfg: cfg.hidden == 256 and cfg.window in {10, 15, 40, 50},
            pool_size=22, n_cold=0,
            name="lstm_h256sel22_22",
        ),
        # E73: w50-focused selectivity (3 configs: h256/512/1024 × w50 only)
        walk_forward_selectivity_pool(
            lstm_history, actuals,
            predicate=lambda cfg: cfg.window == 50 and cfg.hidden in {256, 512, 1024},
            pool_size=25, n_cold=0,
            name="lstm_w50sel25_25",
        ),
        # E73: h256+w50 selectivity hybrid — use both h256 and w50 configs
        walk_forward_selectivity_pool(
            lstm_history, actuals,
            predicate=lambda cfg: cfg.hidden == 256 or cfg.window == 50,
            pool_size=25, n_cold=0,
            name="lstm_h256w50sel25_25",
        ),
        # E75: selectivity with overdue supplement (未测试的变体)
        walk_forward_selectivity_pool(
            lstm_history, actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024} and cfg.window in {10, 15, 40, 50},
            pool_size=25, n_cold=0, n_overdue=3,
            name="lstm_sel22_overdue3_25",
        ),
        walk_forward_selectivity_pool(
            lstm_history, actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024} and cfg.window in {10, 15, 40, 50},
            pool_size=25, n_cold=0, n_overdue=5,
            name="lstm_sel20_overdue5_25",
        ),
        walk_forward_selectivity_pool(
            lstm_history, actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024} and cfg.window in {10, 15, 40, 50},
            pool_size=25, n_cold=2, n_overdue=3,
            name="lstm_sel20_cold2_overdue3_25",
        ),
        # E76: larger pool sizes — selectivity core + overdue supplement at size=28/30
        # Key finding: 3 extra numbers from selectivity tail add real value,
        # Pareto-dominating all size=25 strategies on mean AND P(≥8) AND P(≥10).
        walk_forward_selectivity_pool(
            lstm_history, actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024} and cfg.window in {10, 15, 40, 50},
            pool_size=28, n_cold=0, n_overdue=3,
            name="lstm_sel25_overdue3_28",
        ),
        walk_forward_selectivity_pool(
            lstm_history, actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024} and cfg.window in {10, 15, 40, 50},
            pool_size=28, n_cold=0, n_overdue=5,
            name="lstm_sel23_overdue5_28",
        ),
        walk_forward_selectivity_pool(
            lstm_history, actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024} and cfg.window in {10, 15, 40, 50},
            pool_size=30, n_cold=0, n_overdue=3,
            name="lstm_sel27_overdue3_30",
        ),
        walk_forward_selectivity_pool(
            lstm_history, actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024} and cfg.window in {10, 15, 40, 50},
            pool_size=30, n_cold=0, n_overdue=5,
            name="lstm_sel25_overdue5_30",
        ),
        # E77: push pool to size=32/35 — testing if selectivity tail beyond position 30 continues to add value.
        # Hypothesis: positions 28-35 in the selectivity ranking still carry positive selectivity score,
        # so including them Pareto-dominates size=30 just as size=30 Pareto-dominates size=25.
        walk_forward_selectivity_pool(
            lstm_history, actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024} and cfg.window in {10, 15, 40, 50},
            pool_size=32, n_cold=0, n_overdue=3,
            name="lstm_sel29_overdue3_32",
        ),
        walk_forward_selectivity_pool(
            lstm_history, actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024} and cfg.window in {10, 15, 40, 50},
            pool_size=32, n_cold=0, n_overdue=5,
            name="lstm_sel27_overdue5_32",
        ),
        walk_forward_selectivity_pool(
            lstm_history, actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024} and cfg.window in {10, 15, 40, 50},
            pool_size=32, n_cold=0, n_overdue=2,
            name="lstm_sel30_overdue2_32",
        ),
        walk_forward_selectivity_pool(
            lstm_history, actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024} and cfg.window in {10, 15, 40, 50},
            pool_size=35, n_cold=0, n_overdue=5,
            name="lstm_sel30_overdue5_35",
        ),
        walk_forward_selectivity_pool(
            lstm_history, actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024} and cfg.window in {10, 15, 40, 50},
            pool_size=35, n_cold=0, n_overdue=3,
            name="lstm_sel32_overdue3_35",
        ),
        # E78: product scoring — sel × (1 + boost × overdue_frac) unifies both signals.
        # Hypothesis: numbers that are BOTH selective AND overdue rank highest; denser than
        # the two-step 'top-N sel + top-M overdue' approach used in E75-E77.
        walk_forward_sel_product_pool(
            lstm_history, actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024} and cfg.window in {10, 15, 40, 50},
            pool_size=20, overdue_boost=3.0,
            name="lstm_sel_prod_b3_20",
        ),
        walk_forward_sel_product_pool(
            lstm_history, actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024} and cfg.window in {10, 15, 40, 50},
            pool_size=20, overdue_boost=5.0,
            name="lstm_sel_prod_b5_20",
        ),
        walk_forward_sel_product_pool(
            lstm_history, actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024} and cfg.window in {10, 15, 40, 50},
            pool_size=22, overdue_boost=3.0,
            name="lstm_sel_prod_b3_22",
        ),
        walk_forward_sel_product_pool(
            lstm_history, actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024} and cfg.window in {10, 15, 40, 50},
            pool_size=22, overdue_boost=5.0,
            name="lstm_sel_prod_b5_22",
        ),
        walk_forward_sel_product_pool(
            lstm_history, actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024} and cfg.window in {10, 15, 40, 50},
            pool_size=25, overdue_boost=3.0,
            name="lstm_sel_prod_b3_25",
        ),
        # E78: smaller tight sel+overdue pools (traditional two-step, smaller N)
        walk_forward_selectivity_pool(
            lstm_history, actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024} and cfg.window in {10, 15, 40, 50},
            pool_size=20, n_cold=0, n_overdue=5,
            name="lstm_sel15_overdue5_20",
        ),
        walk_forward_selectivity_pool(
            lstm_history, actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024} and cfg.window in {10, 15, 40, 50},
            pool_size=20, n_cold=0, n_overdue=3,
            name="lstm_sel17_overdue3_20",
        ),
        walk_forward_selectivity_pool(
            lstm_history, actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024} and cfg.window in {10, 15, 40, 50},
            pool_size=22, n_cold=0, n_overdue=5,
            name="lstm_sel17_overdue5_22",
        ),
        # E79: cross-day staple penalty — E72 selectivity demotes today's universal
        # consensus; E79 also demotes numbers that are over-predicted across prior days.
        walk_forward_staple_penalized_selectivity_pool(
            lstm_history, actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024} and cfg.window in {10, 15, 40, 50},
            pool_size=20, n_overdue=5, persistence_penalty=1.0,
            name="lstm_staple_b1_sel15_overdue5_20",
        ),
        walk_forward_staple_penalized_selectivity_pool(
            lstm_history, actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024} and cfg.window in {10, 15, 40, 50},
            pool_size=22, n_overdue=7, persistence_penalty=0.75,
            name="lstm_staple_b075_sel15_overdue7_22",
        ),
        walk_forward_staple_penalized_selectivity_pool(
            lstm_history, actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024} and cfg.window in {10, 15, 40, 50},
            pool_size=28, n_overdue=7, persistence_penalty=0.75,
            name="lstm_staple_b075_sel21_overdue7_28",
        ),
        walk_forward_staple_penalized_selectivity_pool(
            lstm_history, actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024} and cfg.window in {10, 15, 40, 50},
            pool_size=30, n_overdue=7, persistence_penalty=2.0,
            name="lstm_staple_b2_sel23_overdue7_30",
        ),
        walk_forward_staple_penalized_selectivity_pool(
            lstm_history, actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024} and cfg.window in {10, 15, 40, 50},
            pool_size=32, n_overdue=7, persistence_penalty=0.75,
            name="lstm_staple_b075_sel25_overdue7_32",
        ),
        walk_forward_staple_penalized_selectivity_pool(
            lstm_history, actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024} and cfg.window in {10, 15, 40, 50},
            pool_size=35, n_overdue=7, persistence_penalty=0.25,
            name="lstm_staple_b025_sel28_overdue7_35",
        ),
        walk_forward_staple_penalized_selectivity_pool(
            lstm_history, actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024} and cfg.window in {10, 15, 40, 50},
            pool_size=35, n_overdue=7, persistence_penalty=1.0,
            name="lstm_staple_b1_sel28_overdue7_35",
        ),
        # E80: hard blacklist top-K negative-edge staples (persistence × max(0, baseline - hit_rate)).
        # ~14 of the top-25 cross-day staples sit BELOW baseline; E79's symmetric penalty cannot
        # distinguish those from positive-edge staples. E80 hard-excludes them before ranking.
        walk_forward_blacklist_selectivity_pool(
            lstm_history, actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024} and cfg.window in {10, 15, 40, 50},
            pool_size=28, n_overdue=7, blacklist_size=6, persistence_penalty=0.5,
            name="lstm_blk6_sel21_overdue7_28",
        ),
        walk_forward_blacklist_selectivity_pool(
            lstm_history, actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024} and cfg.window in {10, 15, 40, 50},
            pool_size=28, n_overdue=7, blacklist_size=10, persistence_penalty=0.5,
            name="lstm_blk10_sel21_overdue7_28",
        ),
        walk_forward_blacklist_selectivity_pool(
            lstm_history, actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024} and cfg.window in {10, 15, 40, 50},
            pool_size=30, n_overdue=7, blacklist_size=8, persistence_penalty=0.75,
            name="lstm_blk8_sel23_overdue7_30",
        ),
        walk_forward_blacklist_selectivity_pool(
            lstm_history, actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024} and cfg.window in {10, 15, 40, 50},
            pool_size=30, n_overdue=7, blacklist_size=12, persistence_penalty=0.75,
            name="lstm_blk12_sel23_overdue7_30",
        ),
        walk_forward_blacklist_selectivity_pool(
            lstm_history, actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024} and cfg.window in {10, 15, 40, 50},
            pool_size=32, n_overdue=7, blacklist_size=10, persistence_penalty=0.5,
            name="lstm_blk10_sel25_overdue7_32",
        ),
        walk_forward_blacklist_selectivity_pool(
            lstm_history, actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024} and cfg.window in {10, 15, 40, 50},
            pool_size=32, n_overdue=7, blacklist_size=14, persistence_penalty=0.75,
            name="lstm_blk14_sel25_overdue7_32",
        ),
        walk_forward_blacklist_selectivity_pool(
            lstm_history, actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024} and cfg.window in {10, 15, 40, 50},
            pool_size=35, n_overdue=7, blacklist_size=10, persistence_penalty=0.25,
            name="lstm_blk10_sel28_overdue7_35",
        ),
        walk_forward_blacklist_selectivity_pool(
            lstm_history, actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024} and cfg.window in {10, 15, 40, 50},
            pool_size=35, n_overdue=7, blacklist_size=14, persistence_penalty=0.5,
            name="lstm_blk14_sel28_overdue7_35",
        ),
        # E80 tight pools: blacklist matters more proportionally when pool is tight.
        walk_forward_blacklist_selectivity_pool(
            lstm_history, actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024} and cfg.window in {10, 15, 40, 50},
            pool_size=20, n_overdue=5, blacklist_size=5, persistence_penalty=1.0,
            name="lstm_blk5_sel15_overdue5_20",
        ),
        walk_forward_blacklist_selectivity_pool(
            lstm_history, actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024} and cfg.window in {10, 15, 40, 50},
            pool_size=20, n_overdue=5, blacklist_size=8, persistence_penalty=1.0,
            name="lstm_blk8_sel15_overdue5_20",
        ),
        walk_forward_blacklist_selectivity_pool(
            lstm_history, actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024} and cfg.window in {10, 15, 40, 50},
            pool_size=22, n_overdue=7, blacklist_size=5, persistence_penalty=0.75,
            name="lstm_blk5_sel15_overdue7_22",
        ),
        walk_forward_blacklist_selectivity_pool(
            lstm_history, actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024} and cfg.window in {10, 15, 40, 50},
            pool_size=22, n_overdue=7, blacklist_size=8, persistence_penalty=0.75,
            name="lstm_blk8_sel15_overdue7_22",
        ),
        walk_forward_blacklist_selectivity_pool(
            lstm_history, actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024} and cfg.window in {10, 15, 40, 50},
            pool_size=25, n_overdue=7, blacklist_size=6, persistence_penalty=0.5,
            name="lstm_blk6_sel18_overdue7_25",
        ),
        walk_forward_blacklist_selectivity_pool(
            lstm_history, actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024} and cfg.window in {10, 15, 40, 50},
            pool_size=25, n_overdue=7, blacklist_size=10, persistence_penalty=0.5,
            name="lstm_blk10_sel18_overdue7_25",
        ),
        # E80 short-lookback variants — recent edge signal vs structural baseline
        walk_forward_blacklist_selectivity_pool(
            lstm_history, actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024} and cfg.window in {10, 15, 40, 50},
            pool_size=22, n_overdue=7, blacklist_size=5, persistence_penalty=0.75,
            edge_lookback=30,
            name="lstm_blk5_lb30_sel15_overdue7_22",
        ),
        walk_forward_blacklist_selectivity_pool(
            lstm_history, actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024} and cfg.window in {10, 15, 40, 50},
            pool_size=25, n_overdue=7, blacklist_size=6, persistence_penalty=0.5,
            edge_lookback=30,
            name="lstm_blk6_lb30_sel18_overdue7_25",
        ),
        # E81: size=20 density sweep — push above 30% threshold.
        # Vary staple_boost and sel/overdue split to find higher-density combinations.
        walk_forward_staple_penalized_selectivity_pool(
            lstm_history, actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024} and cfg.window in {10, 15, 40, 50},
            pool_size=20, n_overdue=5, persistence_penalty=1.5,
            name="lstm_staple_b15_sel15_overdue5_20",
        ),
        walk_forward_staple_penalized_selectivity_pool(
            lstm_history, actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024} and cfg.window in {10, 15, 40, 50},
            pool_size=20, n_overdue=5, persistence_penalty=2.0,
            name="lstm_staple_b2_sel15_overdue5_20",
        ),
        walk_forward_staple_penalized_selectivity_pool(
            lstm_history, actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024} and cfg.window in {10, 15, 40, 50},
            pool_size=20, n_overdue=5, persistence_penalty=3.0,
            name="lstm_staple_b3_sel15_overdue5_20",
        ),
        walk_forward_staple_penalized_selectivity_pool(
            lstm_history, actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024} and cfg.window in {10, 15, 40, 50},
            pool_size=20, n_overdue=4, persistence_penalty=1.0,
            name="lstm_staple_b1_sel16_overdue4_20",
        ),
        walk_forward_staple_penalized_selectivity_pool(
            lstm_history, actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024} and cfg.window in {10, 15, 40, 50},
            pool_size=20, n_overdue=3, persistence_penalty=1.0,
            name="lstm_staple_b1_sel17_overdue3_20",
        ),
        walk_forward_staple_penalized_selectivity_pool(
            lstm_history, actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024} and cfg.window in {10, 15, 40, 50},
            pool_size=20, n_overdue=6, persistence_penalty=1.0,
            name="lstm_staple_b1_sel14_overdue6_20",
        ),
        walk_forward_staple_penalized_selectivity_pool(
            lstm_history, actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024} and cfg.window in {10, 15, 40, 50},
            pool_size=20, n_overdue=4, persistence_penalty=1.5,
            name="lstm_staple_b15_sel16_overdue4_20",
        ),
        walk_forward_staple_penalized_selectivity_pool(
            lstm_history, actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024} and cfg.window in {10, 15, 40, 50},
            pool_size=20, n_overdue=3, persistence_penalty=1.5,
            name="lstm_staple_b15_sel17_overdue3_20",
        ),
        walk_forward_staple_penalized_selectivity_pool(
            lstm_history, actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024} and cfg.window in {10, 15, 40, 50},
            pool_size=20, n_overdue=2, persistence_penalty=1.0,
            name="lstm_staple_b1_sel18_overdue2_20",
        ),
        walk_forward_staple_penalized_selectivity_pool(
            lstm_history, actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024} and cfg.window in {10, 15, 40, 50},
            pool_size=20, n_overdue=0, persistence_penalty=1.0,
            name="lstm_staple_b1_sel20_20",
        ),
        # E81: E80 blacklist variants at size=20 with gentler blacklist
        walk_forward_blacklist_selectivity_pool(
            lstm_history, actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024} and cfg.window in {10, 15, 40, 50},
            pool_size=20, n_overdue=5, blacklist_size=3, persistence_penalty=0.75,
            name="lstm_blk3_sel15_overdue5_20",
        ),
        walk_forward_blacklist_selectivity_pool(
            lstm_history, actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024} and cfg.window in {10, 15, 40, 50},
            pool_size=20, n_overdue=5, blacklist_size=4, persistence_penalty=0.75,
            name="lstm_blk4_sel15_overdue5_20",
        ),
        # E74: freq_lift × selectivity combined score (historical draw frequency boost)
        walk_forward_freq_sel_pool(
            lstm_history, actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024} and cfg.window in {10, 15, 40, 50},
            pool_size=25, n_cold=0, alpha=0.5,
            name="lstm_freq_sel25_a05",
        ),
        walk_forward_freq_sel_pool(
            lstm_history, actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024} and cfg.window in {10, 15, 40, 50},
            pool_size=25, n_cold=0, alpha=1.0,
            name="lstm_freq_sel25_a10",
        ),
        walk_forward_freq_sel_pool(
            lstm_history, actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024} and cfg.window in {10, 15, 40, 50},
            pool_size=25, n_cold=3, alpha=0.5,
            name="lstm_freq_sel22_cold3_a05",
        ),
        walk_forward_freq_sel_pool(
            lstm_history, actuals,
            predicate=lambda cfg: cfg.hidden in {256, 512, 1024} and cfg.window in {10, 15, 40, 50},
            pool_size=25, n_cold=5, alpha=0.5,
            name="lstm_freq_sel20_cold5_a05",
        ),
    ]
    joint_results = [
        all_vote_pool_backtest(joint_history, actuals, pool_size=20, min_history_days=0, name="joint_lstm_xlstm_all_vote20"),
        all_vote_pool_backtest(joint_history, actuals, pool_size=25, min_history_days=0, name="joint_lstm_xlstm_all_vote25_reference"),
    ]

    today_labels_top3, today_pool_top3 = todays_topk_pool(
        lstm_history, today_lstm, actuals, date=date, top_k=3, pool_size=20, min_label_history=5
    )
    today_labels_top5, today_pool_top5 = todays_topk_pool(
        lstm_history, today_lstm, actuals, date=date, top_k=5, pool_size=20, min_label_history=5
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
    today_joint_pool = build_vote_pool(today_combined, sorted(today_combined), pool_size=20) if today_combined else set()

    # E67/E68/E70: today's supplement pools at 20, 22, 25 numbers
    today_cold_numbers = _compute_cold_numbers(actuals, before_date=date, window=30)
    today_cold_numbers_cw60 = _compute_cold_numbers(actuals, before_date=date, window=60)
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
    today_core20_overdue5 = [n for n in today_overdue_numbers if n not in today_core20][:5]
    today_core20_overdue5_25_pool = today_core20 | set(today_core20_overdue5)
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
    today_core20_cold3_overdue2_25_pool = today_core20 | _today_cold3_set | _today_overdue2_set
    # E70: recent-10 scoring for 25号 (rank by last-10 ge8)
    _recent10_hits: dict[str, list[int]] = defaultdict(list)
    for d in sorted(lstm_history):
        if d >= date:
            continue
        actual_d = actuals.get(d)
        if not actual_d:
            continue
        for label, nums in lstm_history[d].items():
            if _label_predicate(label, lambda cfg: cfg.hidden in {256, 512} or cfg.window in {15, 50}):
                _recent10_hits[label].append(len(nums & actual_d))
    # keep only last 10 per label
    _recent10_hits_trimmed: dict[str, list[int]] = {k: v[-10:] for k, v in _recent10_hits.items()}
    _recent_scored = sorted(
        (
            (sum(1 for h in hits if h >= 8) / len(hits), sum(hits) / len(hits), label)
            for label, hits in _recent10_hits_trimmed.items()
            if label in today_lstm and hits
        ),
        reverse=True,
    )
    today_recent_labels = [label for _, _, label in _recent_scored] if _recent_scored else today_combo_labels
    today_recent_core20 = build_vote_pool(today_lstm, today_recent_labels, pool_size=20)
    today_recent_cold5 = [n for n in today_cold_numbers if n not in today_recent_core20][:5]
    today_recent10_core20_cold5_25_pool = today_recent_core20 | set(today_recent_cold5)
    # E70: joint LSTM+xLSTM core + cold for 25号
    _joint_combo_labels = sorted(
        label for label in today_combined
        if _label_predicate(label, lambda cfg: cfg.hidden in {256, 512} or cfg.window in {15, 50})
    )
    today_joint_core20 = build_vote_pool(today_combined, _joint_combo_labels, pool_size=20) if _joint_combo_labels else today_core20
    today_joint_cold5_25 = [n for n in today_cold_numbers if n not in today_joint_core20][:5]
    today_joint_core20_cold5_25_pool = today_joint_core20 | set(today_joint_cold5_25)
    # E70: h=256 all windows vote to 25
    _h256_labels = sorted(label for label in today_lstm if _label_predicate(label, lambda cfg: cfg.hidden == 256))
    today_h256_all_vote25_pool = build_vote_pool(today_lstm, _h256_labels, pool_size=25) if _h256_labels else set()
    # E70: h=256/512/1024 vote to 25
    _h256_512_1024_labels = sorted(
        label for label in today_lstm if _label_predicate(label, lambda cfg: cfg.hidden in {256, 512, 1024})
    )
    today_h256_512_1024_vote25_pool = build_vote_pool(today_lstm, _h256_512_1024_labels, pool_size=25) if _h256_512_1024_labels else set()
    # E70: core22 + cold3 for 25号
    today_core22 = build_vote_pool(today_lstm, today_combo_labels, pool_size=22)
    today_cold3_for_core22 = [n for n in today_cold_numbers if n not in today_core22][:3]
    today_core22_cold3_25_pool = today_core22 | set(today_cold3_for_core22)
    # E70: cold window=60 for 25号
    today_core20_cw60_cold5 = [n for n in today_cold_numbers_cw60 if n not in today_core20][:5]
    today_core20_cold5_cw60_25_pool = today_core20 | set(today_core20_cw60_cold5)
    # E70: 22号 overdue supplement
    today_core17_overdue5 = [n for n in today_overdue_numbers if n not in today_core17][:5]
    today_core17_overdue5_22_pool = today_core17 | set(today_core17_overdue5)
    # E70: 22号 recent-10 scoring + cold supplement
    today_recent_core17 = build_vote_pool(today_lstm, today_recent_labels, pool_size=17)
    today_recent_cold5_22 = [n for n in today_cold_numbers if n not in today_recent_core17][:5]
    today_recent10_core17_cold5_22_pool = today_recent_core17 | set(today_recent_cold5_22)
    # E70: 22号 joint LSTM+xLSTM core + cold
    today_joint_core17 = build_vote_pool(today_combined, _joint_combo_labels, pool_size=17) if _joint_combo_labels else today_core17
    today_joint_cold5_22 = [n for n in today_cold_numbers if n not in today_joint_core17][:5]
    today_joint_core17_cold5_22_pool = today_joint_core17 | set(today_joint_cold5_22)
    # E70: vote-replace strategies (today)
    _today_vote25_ordered, _ = build_vote_pool_ordered(today_lstm, today_combo_labels, pool_size=25)
    _today_vote22_ordered, _ = build_vote_pool_ordered(today_lstm, today_combo_labels, pool_size=22)

    def _today_replace_pool(ordered: list[int], n_replace: int, source: str, pool_size: int) -> set[int]:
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

    today_vote25_replace3_cold_pool = _today_replace_pool(_today_vote25_ordered, 3, "cold", 25)
    today_vote25_replace5_cold_pool = _today_replace_pool(_today_vote25_ordered, 5, "cold", 25)
    today_vote25_replace3_overdue_pool = _today_replace_pool(_today_vote25_ordered, 3, "overdue", 25)
    today_vote22_replace3_cold_pool = _today_replace_pool(_today_vote22_ordered, 3, "cold", 22)
    # E71: precision-weighted today's pool
    _today_prec = _compute_precision_weights(lstm_history, actuals, before_date=date, shrink_alpha=0.7)
    _today_prec_a05 = _compute_precision_weights(lstm_history, actuals, before_date=date, shrink_alpha=0.5)
    def _today_prec_pool(labels: list[str], preds: dict[str, set[int]], pool_size: int, prec_w: dict[int, float]) -> set[int]:
        wt: Counter = Counter()
        for label in labels:
            for n in preds.get(label, set()):
                wt[n] += prec_w[n]
        ordered = sorted(wt, key=lambda n: (-wt[n], n))
        return set(ordered[:pool_size])
    today_prec_weighted_25_pool = _today_prec_pool(today_combo_labels, today_lstm, 25, _today_prec)
    today_prec_weighted_25_a05_pool = _today_prec_pool(today_combo_labels, today_lstm, 25, _today_prec_a05)
    today_prec_weighted_22_pool = _today_prec_pool(today_combo_labels, today_lstm, 22, _today_prec)

    def _today_prec_filter_pool(labels: list[str], preds: dict[str, set[int]], pool_size: int, min_p: float, prec_w: dict[int, float]) -> set[int]:
        _top, _ranked = build_vote_pool_ordered(preds, labels, pool_size=pool_size + 20)
        pool: list[int] = []
        for n in _top + [x for x in _ranked if x not in _top]:
            if len(pool) >= pool_size: break
            if n not in pool and prec_w[n] >= min_p: pool.append(n)
        for n in _ranked:
            if len(pool) >= pool_size: break
            if n not in pool: pool.append(n)
        return set(pool[:pool_size])
    today_prec_filter20_25_pool = _today_prec_filter_pool(today_combo_labels, today_lstm, 25, 0.20, _today_prec)
    today_prec_filter22_25_pool = _today_prec_filter_pool(today_combo_labels, today_lstm, 25, 0.22, _today_prec)
    today_prec_filter20_22_pool = _today_prec_filter_pool(today_combo_labels, today_lstm, 22, 0.20, _today_prec)

    # E72: selectivity pool — today's computation
    _sota_pred = lambda cfg: cfg.hidden in {256, 512, 1024} and cfg.window in {10, 15, 40, 50}
    _sota_labels_e72 = sorted(l for l in today_lstm if _label_predicate(l, _sota_pred))
    _n_sota = len(_sota_labels_e72)
    _n_all  = len(today_lstm)
    _sota_v: Counter[int] = Counter()
    _all_v:  Counter[int] = Counter()
    for _l in _sota_labels_e72:
        _sota_v.update(today_lstm[_l])
    for _l in today_lstm:
        _all_v.update(today_lstm[_l])
    _sel_score = {
        n: (_sota_v[n] / _n_sota) * (1.0 - _all_v[n] / _n_all) if _n_sota and _n_all else 0.0
        for n in range(1, NUMBER_UNIVERSE + 1)
    }
    _sel_ordered = sorted(range(1, NUMBER_UNIVERSE + 1), key=lambda n: (-_sel_score[n], n))
    _cold_today = _compute_cold_numbers(actuals, before_date=date)

    def _today_sel_pool(core_size: int, n_cold: int) -> set[int]:
        core = _sel_ordered[:core_size]
        cold = [n for n in _cold_today if n not in set(core)][:n_cold]
        return set(core) | set(cold)

    today_sel20_cold5_25_pool = _today_sel_pool(20, 5)
    today_sel22_cold3_25_pool = _today_sel_pool(22, 3)
    today_sel25_25_pool       = _today_sel_pool(25, 0)
    today_sel17_cold5_22_pool = _today_sel_pool(17, 5)
    today_sel20_cold2_22_pool = _today_sel_pool(20, 2)

    # E75: overdue supplement to selectivity core
    _today_overdue_numbers_for_sel = _compute_overdue_numbers(actuals, before_date=date)

    def _today_sel_overdue_pool(core_size: int, n_ov: int, n_c: int = 0) -> set[int]:
        core = set(_sel_ordered[:core_size])
        supp: set[int] = set()
        if n_c > 0:
            for n in _cold_today:
                if len(supp) >= n_c: break
                if n not in core: supp.add(n)
        for n in _today_overdue_numbers_for_sel:
            if len(supp) >= n_c + n_ov: break
            if n not in core and n not in supp: supp.add(n)
        return core | supp

    today_sel22_overdue3_25_pool      = _today_sel_overdue_pool(22, 3, 0)
    today_sel20_overdue5_25_pool      = _today_sel_overdue_pool(20, 5, 0)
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
    _today_prediction_persistence = _compute_prediction_persistence(lstm_history, before_date=date)

    def _today_staple_sel_overdue_pool(core_size: int, n_ov: int, penalty: float) -> set[int]:
        staple_score = {
            n: _sel_score[n] * _staple_penalty_factor(
                _today_prediction_persistence[n],
                penalty=penalty,
            )
            for n in range(1, NUMBER_UNIVERSE + 1)
        }
        staple_ordered = sorted(range(1, NUMBER_UNIVERSE + 1), key=lambda n: (-staple_score[n], n))
        core = set(staple_ordered[:core_size])
        supp: set[int] = set()
        for n in _today_overdue_numbers_for_sel:
            if len(supp) >= n_ov:
                break
            if n not in core:
                supp.add(n)
        return core | supp

    today_staple_b1_sel15_overdue5_20_pool = _today_staple_sel_overdue_pool(15, 5, 1.0)
    today_staple_b075_sel15_overdue7_22_pool = _today_staple_sel_overdue_pool(15, 7, 0.75)
    today_staple_b075_sel21_overdue7_28_pool = _today_staple_sel_overdue_pool(21, 7, 0.75)
    today_staple_b2_sel23_overdue7_30_pool = _today_staple_sel_overdue_pool(23, 7, 2.0)
    today_staple_b075_sel25_overdue7_32_pool = _today_staple_sel_overdue_pool(25, 7, 0.75)
    today_staple_b025_sel28_overdue7_35_pool = _today_staple_sel_overdue_pool(28, 7, 0.25)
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
            lstm_history, actuals,
            before_date=date,
            lookback_draws=edge_lookback,
        )
        blacklist = set(sorted(neg_edge, key=lambda n: (-neg_edge[n], n))[:blacklist_size])
        scores = {
            n: _sel_score[n] * _staple_penalty_factor(
                _today_prediction_persistence[n], penalty=penalty,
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
    today_blk5_lb30_sel15_overdue7_22_pool = _today_blacklist_pool(15, 7, 5, 0.75, edge_lookback=30)
    today_blk6_sel18_overdue7_25_pool = _today_blacklist_pool(18, 7, 6, 0.5)
    today_blk10_sel18_overdue7_25_pool = _today_blacklist_pool(18, 7, 10, 0.5)
    today_blk6_lb30_sel18_overdue7_25_pool = _today_blacklist_pool(18, 7, 6, 0.5, edge_lookback=30)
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

    # E78: product scoring — sel × (1 + boost × overdue_frac) pools
    _today_overdue_ordered = _compute_overdue_numbers(actuals, before_date=date)
    _today_overdue_rank = {n: i for i, n in enumerate(_today_overdue_ordered)}

    def _today_sel_prod_pool(pool_size: int, overdue_boost: float) -> set[int]:
        combined = {
            n: _sel_score[n] * (1.0 + overdue_boost * (NUMBER_UNIVERSE - _today_overdue_rank[n]) / NUMBER_UNIVERSE)
            for n in range(1, NUMBER_UNIVERSE + 1)
        }
        return set(sorted(range(1, NUMBER_UNIVERSE + 1), key=lambda n: (-combined[n], n))[:pool_size])

    today_sel_prod_b3_20_pool = _today_sel_prod_pool(20, 3.0)
    today_sel_prod_b5_20_pool = _today_sel_prod_pool(20, 5.0)
    today_sel_prod_b3_22_pool = _today_sel_prod_pool(22, 3.0)
    today_sel_prod_b5_22_pool = _today_sel_prod_pool(22, 5.0)
    today_sel_prod_b3_25_pool = _today_sel_prod_pool(25, 3.0)
    today_sel15_overdue5_20_pool = _today_sel_overdue_pool(15, 5, 0)
    today_sel17_overdue3_20_pool = _today_sel_overdue_pool(17, 3, 0)
    today_sel17_overdue5_22_pool = _today_sel_overdue_pool(17, 5, 0)

    # E73: h256-focused selectivity
    _h256_pred = lambda cfg: cfg.hidden == 256 and cfg.window in {10, 15, 40, 50}
    _h256_sota_labels = sorted(l for l in today_lstm if _label_predicate(l, _h256_pred))
    _n_h256 = len(_h256_sota_labels)
    _h256_v: Counter[int] = Counter()
    for _l in _h256_sota_labels:
        _h256_v.update(today_lstm[_l])
    _h256_sel_score = {
        n: (_h256_v[n] / _n_h256) * (1.0 - _all_v[n] / _n_all) if _n_h256 and _n_all else 0.0
        for n in range(1, NUMBER_UNIVERSE + 1)
    }
    _h256_sel_ordered = sorted(range(1, NUMBER_UNIVERSE + 1), key=lambda n: (-_h256_sel_score[n], n))

    def _today_h256sel_pool(core_size: int, n_cold: int) -> set[int]:
        core = _h256_sel_ordered[:core_size]
        cold = [n for n in _cold_today if n not in set(core)][:n_cold]
        return set(core) | set(cold)

    today_h256sel25_25_pool       = _today_h256sel_pool(25, 0)
    today_h256sel20_cold5_25_pool = _today_h256sel_pool(20, 5)
    today_h256sel22_22_pool       = _today_h256sel_pool(22, 0)

    # E73: w50-focused selectivity
    _w50_pred = lambda cfg: cfg.window == 50 and cfg.hidden in {256, 512, 1024}
    _w50_sota_labels = sorted(l for l in today_lstm if _label_predicate(l, _w50_pred))
    _n_w50 = len(_w50_sota_labels)
    _w50_v: Counter[int] = Counter()
    for _l in _w50_sota_labels:
        _w50_v.update(today_lstm[_l])
    _w50_sel_score = {
        n: (_w50_v[n] / _n_w50) * (1.0 - _all_v[n] / _n_all) if _n_w50 and _n_all else 0.0
        for n in range(1, NUMBER_UNIVERSE + 1)
    }
    _w50_sel_ordered = sorted(range(1, NUMBER_UNIVERSE + 1), key=lambda n: (-_w50_sel_score[n], n))
    today_w50sel25_25_pool = set(_w50_sel_ordered[:25])

    # E73: h256+w50 combined selectivity
    _h256w50_pred = lambda cfg: cfg.hidden == 256 or cfg.window == 50
    _h256w50_labels = sorted(l for l in today_lstm if _label_predicate(l, _h256w50_pred))
    _n_h256w50 = len(_h256w50_labels)
    _h256w50_v: Counter[int] = Counter()
    for _l in _h256w50_labels:
        _h256w50_v.update(today_lstm[_l])
    _h256w50_sel_score = {
        n: (_h256w50_v[n] / _n_h256w50) * (1.0 - _all_v[n] / _n_all) if _n_h256w50 and _n_all else 0.0
        for n in range(1, NUMBER_UNIVERSE + 1)
    }
    _h256w50_sel_ordered = sorted(range(1, NUMBER_UNIVERSE + 1), key=lambda n: (-_h256w50_sel_score[n], n))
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
    _sel_xl_ordered = sorted(range(1, NUMBER_UNIVERSE + 1), key=lambda n: (-_sel_xl_score[n], n))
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
        n: _sel_score[n] * _today_freq[n]
        for n in range(1, NUMBER_UNIVERSE + 1)
    }
    _freq_sel_a05_ordered = sorted(range(1, NUMBER_UNIVERSE + 1), key=lambda n: (-_today_freq_sel_a05[n], n))
    _freq_sel_a10_ordered = sorted(range(1, NUMBER_UNIVERSE + 1), key=lambda n: (-_today_freq_sel_a10[n], n))

    def _today_freq_sel_pool(ordered: list[int], core_size: int, n_cold: int) -> set[int]:
        core = ordered[:core_size]
        cold = [n for n in _cold_today if n not in set(core)][:n_cold]
        return set(core) | set(cold)

    today_freq_sel25_a05_pool     = _today_freq_sel_pool(_freq_sel_a05_ordered, 25, 0)
    today_freq_sel25_a10_pool     = _today_freq_sel_pool(_freq_sel_a10_ordered, 25, 0)
    today_freq_sel22_cold3_a05_pool = _today_freq_sel_pool(_freq_sel_a05_ordered, 22, 3)
    today_freq_sel20_cold5_a05_pool = _today_freq_sel_pool(_freq_sel_a05_ordered, 20, 5)

    lines: list[str] = []
    lines.append(f"# LSTM/xLSTM 20号池密度优化 — {date}")
    lines.append("")
    lines.append("> 目标: 找 hidden/window 的 >=8 命中载体, 并优先保留 20 号池, 避免默认扩到 30 号。")
    lines.append("")
    lines.append("## 1. 数据范围")
    lines.append("")
    lines.append(f"- LSTM 历史日: {len(lstm_history)} 天 ({min(lstm_history) if lstm_history else '-'} ~ {max(lstm_history) if lstm_history else '-'})")
    lines.append(f"- xLSTM 历史日: {len(xlstm_history)} 天 ({min(xlstm_history) if xlstm_history else '-'} ~ {max(xlstm_history) if xlstm_history else '-'})")
    lines.append("- xLSTM 样本仍很小, 下面只把它作为近期补充信号; 主结论以 LSTM 29 天为准。")
    lines.append("")

    lines.extend(_render_rollup_table("## 2. LSTM hidden size 家族: 每日 max>=8 能力", hidden_rows))
    lines.extend(_render_rollup_table("## 3. LSTM window 家族: 每日 max>=8 能力", window_rows))
    lines.extend(_render_config_table("## 4. LSTM 精确 hidden/window config 排名 (n>=10)", lstm_stats, min_n=10, limit=20))

    if xlstm_history:
        lines.extend(_render_rollup_table("## 5. xLSTM hidden size 家族 (样本小)", x_hidden_rows))
        lines.extend(_render_rollup_table("## 6. xLSTM window 家族 (样本小)", x_window_rows))
        lines.extend(_render_config_table("## 7. xLSTM config 排名 (n>=3, 样本小)", xlstm_stats, min_n=3, limit=20))

    lines.append("## 8. 最近每日 >=8 config 载体")
    lines.append("")
    lines.append("| date | LSTM max | LSTM >=8 configs | Top LSTM configs | xLSTM max | Top xLSTM configs |")
    lines.append("|---|---:|---:|---|---:|---|")
    lstm_daily = {row["date"]: row for row in daily_ge8_winners(day_summary, key="lstm", limit=20)}
    xlstm_daily = {row["date"]: row for row in daily_ge8_winners(day_summary, key="xlstm", limit=20)}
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
    lines.extend(_render_pool_table("## 9. 固定 20 号池策略回测 (LSTM, walk-forward)", pool_results_20))
    lines.extend(_render_pool_table("## 9b. 22 号池策略回测 (E68/E70)", pool_results_22))
    lines.extend(_render_pool_table("## 9c. 25 号池策略回测 (E68/E70)", pool_results_25))
    if joint_results:
        lines.extend(_render_pool_table("## 10. LSTM+xLSTM 联合 20/25 号池回测 (仅 xLSTM 可用日, 参考)", joint_results))

    lines.append("## 11. 今日号码池候选 (E67/E68/E70)")
    lines.append("")
    lines.append("| candidate | 池大 | pool |")
    lines.append("|---|---:|---|")
    lines.append(f"| `top3_vote20` | 20 | `{fmt_nums(today_pool_top3)}` |")
    lines.append(f"| `top5_vote20` | 20 | `{fmt_nums(today_pool_top5)}` |")
    lines.append(f"| `h256_or_w50_vote20` | 20 | `{fmt_nums(today_sweet_pool)}` |")
    lines.append(f"| `h256_512_or_w15_50_vote20` | 20 | `{fmt_nums(today_combo_pool)}` |")
    lines.append(f"| `lstm_core15_cold5` (E67) | 20 | `{fmt_nums(today_core15_cold5_pool)}` |")
    lines.append(f"| `lstm_h256w50_core15_cold5` (E67) | 20 | `{fmt_nums(today_h256w50_core15_cold5_pool)}` |")
    lines.append(f"| `lstm_vote22` (E68) | 22 | `{fmt_nums(today_vote22_pool)}` |")
    lines.append(f"| `lstm_core17_cold5_22` (E68 SOTA 22号) | 22 | `{fmt_nums(today_core17_cold5_pool)}` |")
    lines.append(f"| `lstm_core17_overdue5_22` (E70) | 22 | `{fmt_nums(today_core17_overdue5_22_pool)}` |")
    lines.append(f"| `lstm_recent10_core17_cold5_22` (E70) | 22 | `{fmt_nums(today_recent10_core17_cold5_22_pool)}` |")
    lines.append(f"| `joint_core17_cold5_22` (E70) | 22 | `{fmt_nums(today_joint_core17_cold5_22_pool)}` |")
    lines.append(f"| `lstm_vote25` (E68) | 25 | `{fmt_nums(today_vote25_pool)}` |")
    lines.append(f"| `lstm_core20_cold5_25` (E68 SOTA 25号) | 25 | `{fmt_nums(today_core20_cold5_pool)}` |")
    lines.append(f"| `lstm_core20_overdue5_25` (E70) | 25 | `{fmt_nums(today_core20_overdue5_25_pool)}` |")
    lines.append(f"| `lstm_core20_cold3_overdue2_25` (E70) | 25 | `{fmt_nums(today_core20_cold3_overdue2_25_pool)}` |")
    lines.append(f"| `lstm_recent10_core20_cold5_25` (E70) | 25 | `{fmt_nums(today_recent10_core20_cold5_25_pool)}` |")
    lines.append(f"| `joint_core20_cold5_25` (E70) | 25 | `{fmt_nums(today_joint_core20_cold5_25_pool)}` |")
    lines.append(f"| `lstm_h256_all_vote25` (E70) | 25 | `{fmt_nums(today_h256_all_vote25_pool)}` |")
    lines.append(f"| `lstm_h256_512_1024_vote25` (E70) | 25 | `{fmt_nums(today_h256_512_1024_vote25_pool)}` |")
    lines.append(f"| `lstm_core22_cold3_25` (E70) | 25 | `{fmt_nums(today_core22_cold3_25_pool)}` |")
    lines.append(f"| `lstm_core20_cold5_cw60_25` (E70) | 25 | `{fmt_nums(today_core20_cold5_cw60_25_pool)}` |")
    lines.append(f"| `lstm_vote25_replace3_cold` (E70★ max=11) | 25 | `{fmt_nums(today_vote25_replace3_cold_pool)}` |")
    lines.append(f"| `lstm_vote25_replace5_cold` (E70 ≡ E68) | 25 | `{fmt_nums(today_vote25_replace5_cold_pool)}` |")
    lines.append(f"| `lstm_vote25_replace3_overdue` (E70★ mean=7.04) | 25 | `{fmt_nums(today_vote25_replace3_overdue_pool)}` |")
    lines.append(f"| `lstm_vote22_replace3_cold` (E70 P≥10=4%) | 22 | `{fmt_nums(today_vote22_replace3_cold_pool)}` |")
    lines.append(f"| `lstm_prec_weighted_25` (E71 precision-weighted) | 25 | `{fmt_nums(today_prec_weighted_25_pool)}` |")
    lines.append(f"| `lstm_prec_weighted_25_a05` (E71 alpha=0.5) | 25 | `{fmt_nums(today_prec_weighted_25_a05_pool)}` |")
    lines.append(f"| `lstm_prec_weighted_22` (E71 22号 precision) | 22 | `{fmt_nums(today_prec_weighted_22_pool)}` |")
    lines.append(f"| `lstm_prec_filter20_25` (E71 filter prec>=0.20) | 25 | `{fmt_nums(today_prec_filter20_25_pool)}` |")
    lines.append(f"| `lstm_prec_filter22_25` (E71 filter prec>=0.22) | 25 | `{fmt_nums(today_prec_filter22_25_pool)}` |")
    lines.append(f"| `lstm_prec_filter20_22` (E71 22号 filter) | 22 | `{fmt_nums(today_prec_filter20_22_pool)}` |")
    lines.append(f"| `lstm_sel20_cold5_25` (E72★ selectivity) | 25 | `{fmt_nums(today_sel20_cold5_25_pool)}` |")
    lines.append(f"| `lstm_sel22_cold3_25` (E72 selectivity) | 25 | `{fmt_nums(today_sel22_cold3_25_pool)}` |")
    lines.append(f"| `lstm_sel25_25` (E72 pure selectivity) | 25 | `{fmt_nums(today_sel25_25_pool)}` |")
    lines.append(f"| `lstm_sel17_cold5_22` (E72★ 22号 selectivity) | 22 | `{fmt_nums(today_sel17_cold5_22_pool)}` |")
    lines.append(f"| `lstm_sel20_cold2_22` (E72 22号 selectivity) | 22 | `{fmt_nums(today_sel20_cold2_22_pool)}` |")
    lines.append(f"| `lstm_h256sel25_25` (E73★ h256-focused) | 25 | `{fmt_nums(today_h256sel25_25_pool)}` |")
    lines.append(f"| `lstm_h256sel20_cold5_25` (E73 h256+cold) | 25 | `{fmt_nums(today_h256sel20_cold5_25_pool)}` |")
    lines.append(f"| `lstm_h256sel22_22` (E73 h256 22号) | 22 | `{fmt_nums(today_h256sel22_22_pool)}` |")
    lines.append(f"| `lstm_w50sel25_25` (E73 w50-focused) | 25 | `{fmt_nums(today_w50sel25_25_pool)}` |")
    lines.append(f"| `lstm_h256w50sel25_25` (E73 h256∪w50) | 25 | `{fmt_nums(today_h256w50sel25_25_pool)}` |")
    lines.append(f"| `lstm_freq_sel25_a05` (E74 sel×freq^0.5) | 25 | `{fmt_nums(today_freq_sel25_a05_pool)}` |")
    lines.append(f"| `lstm_freq_sel25_a10` (E74 sel×freq^1.0) | 25 | `{fmt_nums(today_freq_sel25_a10_pool)}` |")
    lines.append(f"| `lstm_freq_sel22_cold3_a05` (E74 22核+3冷) | 25 | `{fmt_nums(today_freq_sel22_cold3_a05_pool)}` |")
    lines.append(f"| `lstm_freq_sel20_cold5_a05` (E74 20核+5冷) | 25 | `{fmt_nums(today_freq_sel20_cold5_a05_pool)}` |")
    lines.append(f"| `lstm_sel22_overdue3_25` (E75 sel+3过期) | 25 | `{fmt_nums(today_sel22_overdue3_25_pool)}` |")
    lines.append(f"| `lstm_sel20_overdue5_25` (E75 sel+5过期) | 25 | `{fmt_nums(today_sel20_overdue5_25_pool)}` |")
    lines.append(f"| `lstm_sel20_cold2_overdue3_25` (E75 sel混合) | 25 | `{fmt_nums(today_sel20_cold2_overdue3_25_pool)}` |")
    if _n_xlstm_all > 0:
        lines.append(f"| `lstm_sel_xl25` (E75★ xLSTM差异selectivity, 无回测) | 25 | `{fmt_nums(today_sel_xl25_pool)}` |")
        lines.append(f"| `lstm_sel_xl22_cold3` (E75 xLSTM差异+3冷) | 25 | `{fmt_nums(today_sel_xl22_cold3_pool)}` |")
    # E76: size=28/30
    lines.append(f"| `lstm_sel25_overdue3_28` (E76★ mean=7.88 P≥8=48.5%) | 28 | `{fmt_nums(today_sel25_overdue3_28_pool)}` |")
    lines.append(f"| `lstm_sel23_overdue5_28` (E76 P≥8=54.5%) | 28 | `{fmt_nums(today_sel23_overdue5_28_pool)}` |")
    lines.append(f"| `lstm_sel27_overdue3_30` (E76★★ mean=8.33 P≥8=63.6%) | 30 | `{fmt_nums(today_sel27_overdue3_30_pool)}` |")
    lines.append(f"| `lstm_sel25_overdue5_30` (E76★★ mean=8.33 P≥8=60.6%) | 30 | `{fmt_nums(today_sel25_overdue5_30_pool)}` |")
    # E77: size=32/35
    lines.append(f"| `lstm_sel29_overdue3_32` (E77 size=32) | 32 | `{fmt_nums(today_sel29_overdue3_32_pool)}` |")
    lines.append(f"| `lstm_sel27_overdue5_32` (E77★ mean=8.85 P≥8=78.8%) | 32 | `{fmt_nums(today_sel27_overdue5_32_pool)}` |")
    lines.append(f"| `lstm_sel30_overdue2_32` (E77 size=32) | 32 | `{fmt_nums(today_sel30_overdue2_32_pool)}` |")
    lines.append(f"| `lstm_sel30_overdue5_35` (E77★★★ mean=9.49 P≥8=84.9% P≥10=48.5%) | 35 | `{fmt_nums(today_sel30_overdue5_35_pool)}` |")
    lines.append(f"| `lstm_sel32_overdue3_35` (E77★★ mean=9.42 P≥8=84.9% max=14) | 35 | `{fmt_nums(today_sel32_overdue3_35_pool)}` |")
    # E79: cross-day staple penalty
    lines.append(f"| `lstm_staple_b1_sel15_overdue5_20` (E79 staple penalty size=20) | 20 | `{fmt_nums(today_staple_b1_sel15_overdue5_20_pool)}` |")
    lines.append(f"| `lstm_staple_b075_sel15_overdue7_22` (E79 staple penalty size=22) | 22 | `{fmt_nums(today_staple_b075_sel15_overdue7_22_pool)}` |")
    lines.append(f"| `lstm_staple_b075_sel21_overdue7_28` (E79 staple penalty size=28) | 28 | `{fmt_nums(today_staple_b075_sel21_overdue7_28_pool)}` |")
    lines.append(f"| `lstm_staple_b2_sel23_overdue7_30` (E79 staple penalty size=30) | 30 | `{fmt_nums(today_staple_b2_sel23_overdue7_30_pool)}` |")
    lines.append(f"| `lstm_staple_b075_sel25_overdue7_32` (E79 staple penalty size=32) | 32 | `{fmt_nums(today_staple_b075_sel25_overdue7_32_pool)}` |")
    lines.append(f"| `lstm_staple_b025_sel28_overdue7_35` (E79★★★ density size=35) | 35 | `{fmt_nums(today_staple_b025_sel28_overdue7_35_pool)}` |")
    lines.append(f"| `lstm_staple_b1_sel28_overdue7_35` (E79 jackpot size=35) | 35 | `{fmt_nums(today_staple_b1_sel28_overdue7_35_pool)}` |")
    # E81: size=20 density sweep
    lines.append(f"| `lstm_staple_b15_sel15_overdue5_20` (E81 b=1.5 sel15+ov5) | 20 | `{fmt_nums(today_staple_b15_sel15_overdue5_20_pool)}` |")
    lines.append(f"| `lstm_staple_b2_sel15_overdue5_20` (E81 b=2.0 sel15+ov5) | 20 | `{fmt_nums(today_staple_b2_sel15_overdue5_20_pool)}` |")
    lines.append(f"| `lstm_staple_b1_sel16_overdue4_20` (E81 b=1.0 sel16+ov4) | 20 | `{fmt_nums(today_staple_b1_sel16_overdue4_20_pool)}` |")
    lines.append(f"| `lstm_staple_b1_sel17_overdue3_20` (E81 b=1.0 sel17+ov3) | 20 | `{fmt_nums(today_staple_b1_sel17_overdue3_20_pool)}` |")
    lines.append(f"| `lstm_staple_b1_sel14_overdue6_20` (E81 b=1.0 sel14+ov6) | 20 | `{fmt_nums(today_staple_b1_sel14_overdue6_20_pool)}` |")
    lines.append(f"| `lstm_staple_b15_sel16_overdue4_20` (E81 b=1.5 sel16+ov4) | 20 | `{fmt_nums(today_staple_b15_sel16_overdue4_20_pool)}` |")
    lines.append(f"| `lstm_staple_b15_sel17_overdue3_20` (E81 b=1.5 sel17+ov3) | 20 | `{fmt_nums(today_staple_b15_sel17_overdue3_20_pool)}` |")
    lines.append(f"| `lstm_staple_b1_sel18_overdue2_20` (E81 b=1.0 sel18+ov2) | 20 | `{fmt_nums(today_staple_b1_sel18_overdue2_20_pool)}` |")
    lines.append(f"| `lstm_staple_b1_sel20_20` (E81 pure selectivity no overdue) | 20 | `{fmt_nums(today_staple_b1_sel20_20_pool)}` |")
    lines.append(f"| `lstm_blk3_sel15_overdue5_20` (E81 blk=3 sel15+ov5) | 20 | `{fmt_nums(today_blk3_sel15_overdue5_20_pool)}` |")
    lines.append(f"| `lstm_blk4_sel15_overdue5_20` (E81 blk=4 sel15+ov5) | 20 | `{fmt_nums(today_blk4_sel15_overdue5_20_pool)}` |")
    # E78: product scoring + smaller tight pools
    lines.append(f"| `lstm_sel_prod_b3_20` (E78 product boost=3 size=20) | 20 | `{fmt_nums(today_sel_prod_b3_20_pool)}` |")
    lines.append(f"| `lstm_sel_prod_b5_20` (E78 product boost=5 size=20) | 20 | `{fmt_nums(today_sel_prod_b5_20_pool)}` |")
    lines.append(f"| `lstm_sel_prod_b3_22` (E78 product boost=3 size=22) | 22 | `{fmt_nums(today_sel_prod_b3_22_pool)}` |")
    lines.append(f"| `lstm_sel_prod_b5_22` (E78 product boost=5 size=22) | 22 | `{fmt_nums(today_sel_prod_b5_22_pool)}` |")
    lines.append(f"| `lstm_sel_prod_b3_25` (E78 product boost=3 size=25) | 25 | `{fmt_nums(today_sel_prod_b3_25_pool)}` |")
    lines.append(f"| `lstm_sel15_overdue5_20` (E78 tight sel15+ov5=20) | 20 | `{fmt_nums(today_sel15_overdue5_20_pool)}` |")
    lines.append(f"| `lstm_sel17_overdue3_20` (E78 sel17+ov3=20) | 20 | `{fmt_nums(today_sel17_overdue3_20_pool)}` |")
    lines.append(f"| `lstm_sel17_overdue5_22` (E78 sel17+ov5=22) | 22 | `{fmt_nums(today_sel17_overdue5_22_pool)}` |")
    if today_joint_pool:
        lines.append(f"| `joint_lstm_xlstm_all_vote20` | 20 | `{fmt_nums(today_joint_pool)}` |")
    lines.append("")

    lines.append("## 12. 落地结论")
    lines.append("")
    lines.append("1. hidden size 维度优先看 `256 / 512 / 1024`, 其中 `256` 和 `512` 的 >=8 日级覆盖更稳; `1024` 有 13-hit 尾部, 但更偏偶发。")
    lines.append("2. window 维度优先看 `50 / 15 / 10 / 40`, 其中 `w50` 和 `w15` 是当前最值得保留的 20号池载体。")
    lines.append("3. 不建议为追 >=8 默认扩到 30 号; 本报告主推 exact-20 的 `h256_or_w50_vote20` / `top3_vote20` / `top5_vote20`。30 号池只作为命中概率上限参考。")
    lines.append("4. **E67**: `lstm_core15_cold5` = h256/512/w15/50 家族前15高共识号 + 5个近30期最冷号。")
    lines.append("5. **E68**: 22号 `lstm_core17_cold5_vote22` P(≥8)=33.3% (2.67×); 25号 `lstm_core20_cold5_vote25` P(≥8)=45.8% (1.91×).")
    lines.append("6. **E70 新增 (12策略扫描)**: overdue supplement / mixed cold+overdue / recent-10 scoring / joint LSTM+xLSTM / h256-all / h256/512/1024 / core22+cold3 / cold-window60 — 见 9b/9c 回测表选新 SOTA。")
    lines.append("7. **E71 精度校准 (反直觉发现)**: per-number 经验命中率重加权正确移除 22/43/47, 引入 69/34/31。但 P(≥8) 不升反降 (30% vs E70 48%): cold supplement 是 ≥8 密度关键而非精度重权。`prec_filter22_25` 创 max=12 (新纪录)。**E70 SOTA 不变**。")
    lines.append("8. **E72 selectivity pool**: 每个号码 sel = (SOTA预测率) × (1 - 全体预测率); 压制万年常客 (sel<0.05), 提升选择性信号 (sel>0.25)。`sel25_25`: mean=7.07, P(≥10)=22.6% (对比 E70 22.6%→12%, jackpot 频率 2×)。")
    lines.append("9. **E73 负发现**: h256-only selectivity (4 configs) 比 E72 (12 configs) 更差 — 样本过小导致选择性估计不稳定; w50-focused P(≥10)仅 6.9%, max=12 待验证。**E72 sel25_25 仍是 mean/P(≥10) 最优**。")
    lines.append("10. **三轨 SOTA (size=25)**: P(≥8)密度 → `lstm_core20_cold5_vote25` (46.2%, E70); 极端jackpot/P(≥10) → `lstm_sel25_25` (P(≥10)=22.6%, E72); **mean最优 → `lstm_sel22_overdue3_25` (mean=7.42★新SOTA, E75)**.")
    lines.append("11. **E74 负发现 — freq×sel 互斥**: `combined_score = sel × freq_lift^alpha` 回测: alpha=0.5 → P(≥10)=16.1% (-6.5pp vs E72); alpha=1.0 → P(≥10)=12.9% (-9.7pp). **E74 不上线**。")
    lines.append("12. **E75 selectivity+overdue 新SOTA**: `sel22_overdue3_25` mean=7.42★ (新最高均值). 机制: overdue号真正处于空白区, cold号可能被全体LSTM共识过滤. xLSTM差异sel待≥20天回测.")
    lines.append("13. **E76 扩大池 size=28/30**: `sel25_overdue3_28` Pareto-dominate 所有 size=25 策略; `sel27_overdue3_30` mean=8.33 P(≥8)=63.6%; `sel25_overdue5_30` mean=8.33 P(≥8)=60.6%. 机制: selectivity排名23-30位仍有正得分, overdue补充提供正交多样性。")
    lines.append("14. **E77 继续扩大至 size=32/35 — 新SOTA**: `sel30_overdue5_35` mean=9.49★★★ P(≥7)=100% P(≥8)=84.9% P(≥10)=48.5% max=13; `sel32_overdue3_35` mean=9.42 max=14 (新纪录); `sel27_overdue5_32` mean=8.85 P(≥8)=78.8%. 规律: size每增加5, mean+1.0; selectivity排名31-35号仍有正信号. **五轨 SOTA**: size=32 → `sel27_overdue5_32`; size=35 → `sel30_overdue5_35`.")
    lines.append("15. **E78 产品评分 + 更小池**: 新策略 `walk_forward_sel_product_pool` 和更小池. 关键结果: `sel15_overdue5_20` mean=5.90 P(≥8)=19.4% (2.04×) **Pareto-dominate 所有 size=20 先前策略** (E67 h256w50: mean=5.58, P≥8=19.2%); `sel17_overdue3_20` 首破 30% 密度 (mean=6.00). size=22: `sel_prod_b5_22` mean=6.45 > sel20_cold2_22 (6.36) 于同 P≥8=25.8%. **反直觉: product scoring 在 size=20 下 P≥8 跌至 6.5% (低于随机 9.5%!) — overdue 权重过大压制精确 sel 信号; size=22/25 product 有边际收益**.")
    lines.append("16. **选 SOTA 规则**: 同池大小内 Pareto-dominate (mean + P≥8 + P≥10 全面不劣) 且 lift > 随机基线 (size=N → random_mean=N/4).")
    lines.append("17. **E79 跨日常客惩罚**: 在 E72 当日 selectivity 外, 对历史预测率高于 25% 随机基线的万年常客加中性/向下惩罚, 不奖励低频号. 结果: size=35 `staple_b025_sel28_overdue7` mean=9.77 P(≥8)=87.1% P(≥10)=64.5%; `staple_b1_sel28_overdue7` P(≥10)=67.7% max=15. 这是对 04-30 观察到的 4/7/11/15/19/23/27/31/50/54/58/73/77 跨日高频现象的直接修正; xLSTM 同样显示常客问题, 但历史仅 6 天, 暂只作为观察不进回测权重.")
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
            "top3_vote20": {"labels": today_labels_top3, "pool": sorted(today_pool_top3)},
            "top5_vote20": {"labels": today_labels_top5, "pool": sorted(today_pool_top5)},
            "h256_or_w50_vote20": {"labels": today_sweet_labels, "pool": sorted(today_sweet_pool)},
            "h256_512_or_w15_50_vote20": {"labels": today_combo_labels, "pool": sorted(today_combo_pool)},
            "lstm_core15_cold5_vote20": {"labels": today_combo_labels, "pool": sorted(today_core15_cold5_pool)},
            "lstm_h256w50_core15_cold5": {"labels": today_sweet_labels, "pool": sorted(today_h256w50_core15_cold5_pool)},
            "joint_lstm_xlstm_all_vote20": {"labels": sorted(today_combined), "pool": sorted(today_joint_pool)},
            # E68
            "lstm_core17_cold5_22": {"labels": today_combo_labels, "pool": sorted(today_core17_cold5_pool)},
            "lstm_core20_cold5_25": {"labels": today_combo_labels, "pool": sorted(today_core20_cold5_pool)},
            # E70: 25号 new strategies
            "lstm_core20_overdue5_25": {"labels": today_combo_labels, "pool": sorted(today_core20_overdue5_25_pool)},
            "lstm_core20_cold3_overdue2_25": {"labels": today_combo_labels, "pool": sorted(today_core20_cold3_overdue2_25_pool)},
            "lstm_recent10_core20_cold5_25": {"labels": today_recent_labels[:20], "pool": sorted(today_recent10_core20_cold5_25_pool)},
            "joint_core20_cold5_25": {"labels": _joint_combo_labels, "pool": sorted(today_joint_core20_cold5_25_pool)},
            "lstm_h256_all_vote25": {"labels": _h256_labels, "pool": sorted(today_h256_all_vote25_pool)},
            "lstm_h256_512_1024_vote25": {"labels": _h256_512_1024_labels, "pool": sorted(today_h256_512_1024_vote25_pool)},
            "lstm_core22_cold3_25": {"labels": today_combo_labels, "pool": sorted(today_core22_cold3_25_pool)},
            "lstm_core20_cold5_cw60_25": {"labels": today_combo_labels, "pool": sorted(today_core20_cold5_cw60_25_pool)},
            # E70: 22号 new strategies
            "lstm_core17_overdue5_22": {"labels": today_combo_labels, "pool": sorted(today_core17_overdue5_22_pool)},
            "lstm_recent10_core17_cold5_22": {"labels": today_recent_labels[:20], "pool": sorted(today_recent10_core17_cold5_22_pool)},
            "joint_core17_cold5_22": {"labels": _joint_combo_labels, "pool": sorted(today_joint_core17_cold5_22_pool)},
            # E70: vote-replace strategies
            "lstm_vote25_replace3_cold": {"labels": today_combo_labels, "pool": sorted(today_vote25_replace3_cold_pool)},
            "lstm_vote25_replace5_cold": {"labels": today_combo_labels, "pool": sorted(today_vote25_replace5_cold_pool)},
            "lstm_vote25_replace3_overdue": {"labels": today_combo_labels, "pool": sorted(today_vote25_replace3_overdue_pool)},
            "lstm_vote22_replace3_cold": {"labels": today_combo_labels, "pool": sorted(today_vote22_replace3_cold_pool)},
            # E71: precision-weighted/filtered pools
            "lstm_prec_weighted_25": {"labels": today_combo_labels, "pool": sorted(today_prec_weighted_25_pool)},
            "lstm_prec_weighted_25_a05": {"labels": today_combo_labels, "pool": sorted(today_prec_weighted_25_a05_pool)},
            "lstm_prec_weighted_22": {"labels": today_combo_labels, "pool": sorted(today_prec_weighted_22_pool)},
            "lstm_prec_filter20_25": {"labels": today_combo_labels, "pool": sorted(today_prec_filter20_25_pool)},
            "lstm_prec_filter22_25": {"labels": today_combo_labels, "pool": sorted(today_prec_filter22_25_pool)},
            "lstm_prec_filter20_22": {"labels": today_combo_labels, "pool": sorted(today_prec_filter20_22_pool)},
            # E72: selectivity pools
            "lstm_sel20_cold5_25": {"labels": _sota_labels_e72, "pool": sorted(today_sel20_cold5_25_pool)},
            "lstm_sel22_cold3_25": {"labels": _sota_labels_e72, "pool": sorted(today_sel22_cold3_25_pool)},
            "lstm_sel25_25":       {"labels": _sota_labels_e72, "pool": sorted(today_sel25_25_pool)},
            "lstm_sel17_cold5_22": {"labels": _sota_labels_e72, "pool": sorted(today_sel17_cold5_22_pool)},
            "lstm_sel20_cold2_22": {"labels": _sota_labels_e72, "pool": sorted(today_sel20_cold2_22_pool)},
            # E73: h256/w50-focused selectivity
            "lstm_h256sel25_25":       {"labels": _h256_sota_labels, "pool": sorted(today_h256sel25_25_pool)},
            "lstm_h256sel20_cold5_25": {"labels": _h256_sota_labels, "pool": sorted(today_h256sel20_cold5_25_pool)},
            "lstm_h256sel22_22":       {"labels": _h256_sota_labels, "pool": sorted(today_h256sel22_22_pool)},
            "lstm_w50sel25_25":        {"labels": _w50_sota_labels,  "pool": sorted(today_w50sel25_25_pool)},
            "lstm_h256w50sel25_25":    {"labels": _h256w50_labels,   "pool": sorted(today_h256w50sel25_25_pool)},
            # E74: freq × selectivity combined
            "lstm_freq_sel25_a05":      {"labels": _sota_labels_e72, "pool": sorted(today_freq_sel25_a05_pool)},
            "lstm_freq_sel25_a10":      {"labels": _sota_labels_e72, "pool": sorted(today_freq_sel25_a10_pool)},
            "lstm_freq_sel22_cold3_a05": {"labels": _sota_labels_e72, "pool": sorted(today_freq_sel22_cold3_a05_pool)},
            "lstm_freq_sel20_cold5_a05": {"labels": _sota_labels_e72, "pool": sorted(today_freq_sel20_cold5_a05_pool)},
            # E75: overdue supplement to selectivity
            "lstm_sel22_overdue3_25":      {"labels": _sota_labels_e72, "pool": sorted(today_sel22_overdue3_25_pool)},
            "lstm_sel20_overdue5_25":      {"labels": _sota_labels_e72, "pool": sorted(today_sel20_overdue5_25_pool)},
            "lstm_sel20_cold2_overdue3_25": {"labels": _sota_labels_e72, "pool": sorted(today_sel20_cold2_overdue3_25_pool)},
            # E75 preview: xLSTM-differential selectivity (today only, no backtest)
            "lstm_sel_xl25":       {"labels": _sota_labels_e72, "pool": sorted(today_sel_xl25_pool)},
            "lstm_sel_xl22_cold3": {"labels": _sota_labels_e72, "pool": sorted(today_sel_xl22_cold3_pool)},
            # E76: expanded pool sizes (28/30) — selectivity tail Pareto-dominates size=25
            "lstm_sel25_overdue3_28": {"labels": _sota_labels_e72, "pool": sorted(today_sel25_overdue3_28_pool)},
            "lstm_sel23_overdue5_28": {"labels": _sota_labels_e72, "pool": sorted(today_sel23_overdue5_28_pool)},
            "lstm_sel27_overdue3_30": {"labels": _sota_labels_e72, "pool": sorted(today_sel27_overdue3_30_pool)},
            "lstm_sel25_overdue5_30": {"labels": _sota_labels_e72, "pool": sorted(today_sel25_overdue5_30_pool)},
            # E77: expanded pool sizes (32/35) — testing selectivity tail beyond position 30
            "lstm_sel29_overdue3_32": {"labels": _sota_labels_e72, "pool": sorted(today_sel29_overdue3_32_pool)},
            "lstm_sel27_overdue5_32": {"labels": _sota_labels_e72, "pool": sorted(today_sel27_overdue5_32_pool)},
            "lstm_sel30_overdue2_32": {"labels": _sota_labels_e72, "pool": sorted(today_sel30_overdue2_32_pool)},
            "lstm_sel30_overdue5_35": {"labels": _sota_labels_e72, "pool": sorted(today_sel30_overdue5_35_pool)},
            "lstm_sel32_overdue3_35": {"labels": _sota_labels_e72, "pool": sorted(today_sel32_overdue3_35_pool)},
            # E79: cross-day staple penalty
            "lstm_staple_b1_sel15_overdue5_20": {"labels": _sota_labels_e72, "pool": sorted(today_staple_b1_sel15_overdue5_20_pool)},
            "lstm_staple_b075_sel15_overdue7_22": {"labels": _sota_labels_e72, "pool": sorted(today_staple_b075_sel15_overdue7_22_pool)},
            "lstm_staple_b075_sel21_overdue7_28": {"labels": _sota_labels_e72, "pool": sorted(today_staple_b075_sel21_overdue7_28_pool)},
            "lstm_staple_b2_sel23_overdue7_30": {"labels": _sota_labels_e72, "pool": sorted(today_staple_b2_sel23_overdue7_30_pool)},
            "lstm_staple_b075_sel25_overdue7_32": {"labels": _sota_labels_e72, "pool": sorted(today_staple_b075_sel25_overdue7_32_pool)},
            "lstm_staple_b025_sel28_overdue7_35": {"labels": _sota_labels_e72, "pool": sorted(today_staple_b025_sel28_overdue7_35_pool)},
            "lstm_staple_b1_sel28_overdue7_35": {"labels": _sota_labels_e72, "pool": sorted(today_staple_b1_sel28_overdue7_35_pool)},
            # E80: hard blacklist top-K negative-edge staples
            "lstm_blk5_sel15_overdue5_20":  {"labels": _sota_labels_e72, "pool": sorted(today_blk5_sel15_overdue5_20_pool)},
            "lstm_blk8_sel15_overdue5_20":  {"labels": _sota_labels_e72, "pool": sorted(today_blk8_sel15_overdue5_20_pool)},
            "lstm_blk5_sel15_overdue7_22":  {"labels": _sota_labels_e72, "pool": sorted(today_blk5_sel15_overdue7_22_pool)},
            "lstm_blk8_sel15_overdue7_22":  {"labels": _sota_labels_e72, "pool": sorted(today_blk8_sel15_overdue7_22_pool)},
            "lstm_blk5_lb30_sel15_overdue7_22": {"labels": _sota_labels_e72, "pool": sorted(today_blk5_lb30_sel15_overdue7_22_pool)},
            "lstm_blk6_sel18_overdue7_25":  {"labels": _sota_labels_e72, "pool": sorted(today_blk6_sel18_overdue7_25_pool)},
            "lstm_blk10_sel18_overdue7_25": {"labels": _sota_labels_e72, "pool": sorted(today_blk10_sel18_overdue7_25_pool)},
            "lstm_blk6_lb30_sel18_overdue7_25": {"labels": _sota_labels_e72, "pool": sorted(today_blk6_lb30_sel18_overdue7_25_pool)},
            "lstm_blk6_sel21_overdue7_28":  {"labels": _sota_labels_e72, "pool": sorted(today_blk6_sel21_overdue7_28_pool)},
            "lstm_blk10_sel21_overdue7_28": {"labels": _sota_labels_e72, "pool": sorted(today_blk10_sel21_overdue7_28_pool)},
            "lstm_blk8_sel23_overdue7_30":  {"labels": _sota_labels_e72, "pool": sorted(today_blk8_sel23_overdue7_30_pool)},
            "lstm_blk12_sel23_overdue7_30": {"labels": _sota_labels_e72, "pool": sorted(today_blk12_sel23_overdue7_30_pool)},
            "lstm_blk10_sel25_overdue7_32": {"labels": _sota_labels_e72, "pool": sorted(today_blk10_sel25_overdue7_32_pool)},
            "lstm_blk14_sel25_overdue7_32": {"labels": _sota_labels_e72, "pool": sorted(today_blk14_sel25_overdue7_32_pool)},
            "lstm_blk10_sel28_overdue7_35": {"labels": _sota_labels_e72, "pool": sorted(today_blk10_sel28_overdue7_35_pool)},
            "lstm_blk14_sel28_overdue7_35": {"labels": _sota_labels_e72, "pool": sorted(today_blk14_sel28_overdue7_35_pool)},
            # E78: product scoring (sel × overdue unified) + smaller tight pools
            "lstm_sel_prod_b3_20": {"labels": _sota_labels_e72, "pool": sorted(today_sel_prod_b3_20_pool)},
            "lstm_sel_prod_b5_20": {"labels": _sota_labels_e72, "pool": sorted(today_sel_prod_b5_20_pool)},
            "lstm_sel_prod_b3_22": {"labels": _sota_labels_e72, "pool": sorted(today_sel_prod_b3_22_pool)},
            "lstm_sel_prod_b5_22": {"labels": _sota_labels_e72, "pool": sorted(today_sel_prod_b5_22_pool)},
            "lstm_sel_prod_b3_25": {"labels": _sota_labels_e72, "pool": sorted(today_sel_prod_b3_25_pool)},
            "lstm_sel15_overdue5_20": {"labels": _sota_labels_e72, "pool": sorted(today_sel15_overdue5_20_pool)},
            "lstm_sel17_overdue3_20": {"labels": _sota_labels_e72, "pool": sorted(today_sel17_overdue3_20_pool)},
            # E81: size=20 density sweep
            "lstm_staple_b15_sel15_overdue5_20": {"labels": _sota_labels_e72, "pool": sorted(today_staple_b15_sel15_overdue5_20_pool)},
            "lstm_staple_b2_sel15_overdue5_20":  {"labels": _sota_labels_e72, "pool": sorted(today_staple_b2_sel15_overdue5_20_pool)},
            "lstm_staple_b3_sel15_overdue5_20":  {"labels": _sota_labels_e72, "pool": sorted(today_staple_b3_sel15_overdue5_20_pool)},
            "lstm_staple_b1_sel16_overdue4_20":  {"labels": _sota_labels_e72, "pool": sorted(today_staple_b1_sel16_overdue4_20_pool)},
            "lstm_staple_b1_sel17_overdue3_20":  {"labels": _sota_labels_e72, "pool": sorted(today_staple_b1_sel17_overdue3_20_pool)},
            "lstm_staple_b1_sel14_overdue6_20":  {"labels": _sota_labels_e72, "pool": sorted(today_staple_b1_sel14_overdue6_20_pool)},
            "lstm_staple_b15_sel16_overdue4_20": {"labels": _sota_labels_e72, "pool": sorted(today_staple_b15_sel16_overdue4_20_pool)},
            "lstm_staple_b15_sel17_overdue3_20": {"labels": _sota_labels_e72, "pool": sorted(today_staple_b15_sel17_overdue3_20_pool)},
            "lstm_staple_b1_sel18_overdue2_20":  {"labels": _sota_labels_e72, "pool": sorted(today_staple_b1_sel18_overdue2_20_pool)},
            "lstm_staple_b1_sel20_20":           {"labels": _sota_labels_e72, "pool": sorted(today_staple_b1_sel20_20_pool)},
            "lstm_blk3_sel15_overdue5_20":       {"labels": _sota_labels_e72, "pool": sorted(today_blk3_sel15_overdue5_20_pool)},
            "lstm_blk4_sel15_overdue5_20":       {"labels": _sota_labels_e72, "pool": sorted(today_blk4_sel15_overdue5_20_pool)},
            "lstm_sel17_overdue5_22": {"labels": _sota_labels_e72, "pool": sorted(today_sel17_overdue5_22_pool)},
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
        json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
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
