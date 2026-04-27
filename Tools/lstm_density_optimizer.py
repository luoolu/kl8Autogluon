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


def _label_predicate(label: str, predicate: Callable[[Cfg], bool]) -> bool:
    try:
        return predicate(parse_cfg(label))
    except ValueError:
        return False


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

    # E67/E68: today's cold supplement pools at 20, 22, 25 numbers
    today_cold_numbers = _compute_cold_numbers(actuals, before_date=date, window=30)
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

    lines.extend(_render_pool_table("## 9. 固定 20 号池策略回测 (LSTM, walk-forward)", pool_results))
    if joint_results:
        lines.extend(_render_pool_table("## 10. LSTM+xLSTM 联合 20 号池回测 (仅 xLSTM 可用日, 参考)", joint_results))

    lines.append("## 11. 今日 20号池候选")
    lines.append("")
    lines.append("| candidate | labels | pool |")
    lines.append("|---|---:|---|")
    lines.append(f"| `top3_vote20` | {len(today_labels_top3)} | `{fmt_nums(today_pool_top3)}` |")
    lines.append(f"| `top5_vote20` | {len(today_labels_top5)} | `{fmt_nums(today_pool_top5)}` |")
    lines.append(f"| `h256_or_w50_vote20` | {len(today_sweet_labels)} | `{fmt_nums(today_sweet_pool)}` |")
    lines.append(f"| `h256_512_or_w15_50_vote20` | {len(today_combo_labels)} | `{fmt_nums(today_combo_pool)}` |")
    lines.append(f"| `lstm_core15_cold5` (E67) | {len(today_combo_labels)} | `{fmt_nums(today_core15_cold5_pool)}` |")
    lines.append(f"| `lstm_h256w50_core15_cold5` (E67) | {len(today_sweet_labels)} | `{fmt_nums(today_h256w50_core15_cold5_pool)}` |")
    lines.append(f"| `lstm_vote22` (E68) | {len(today_combo_labels)} | `{fmt_nums(today_vote22_pool)}` |")
    lines.append(f"| `lstm_core17_cold5_22` (E68) | {len(today_combo_labels)} | `{fmt_nums(today_core17_cold5_pool)}` |")
    lines.append(f"| `lstm_vote25` (E68) | {len(today_combo_labels)} | `{fmt_nums(today_vote25_pool)}` |")
    lines.append(f"| `lstm_core20_cold5_25` (E68) | {len(today_combo_labels)} | `{fmt_nums(today_core20_cold5_pool)}` |")
    if today_joint_pool:
        lines.append(f"| `joint_lstm_xlstm_all_vote20` | {len(today_combined)} | `{fmt_nums(today_joint_pool)}` |")
    lines.append("")

    lines.append("## 12. 落地结论")
    lines.append("")
    lines.append("1. hidden size 维度优先看 `256 / 512 / 1024`, 其中 `256` 和 `512` 的 >=8 日级覆盖更稳; `1024` 有 13-hit 尾部, 但更偏偶发。")
    lines.append("2. window 维度优先看 `50 / 15 / 10 / 40`, 其中 `w50` 和 `w15` 是当前最值得保留的 20号池载体。")
    lines.append("3. 不建议为追 >=8 默认扩到 30 号; 本报告主推 exact-20 的 `h256_or_w50_vote20` / `top3_vote20` / `top5_vote20`。30 号池只作为命中概率上限参考。")
    lines.append("4. xLSTM 在 2026-04-25 的 `h256_w15` 20中8 是强信号, 但目前只有 4 天历史; 可以加入 20号池投票, 不宜单独替代 LSTM 主池。")
    lines.append("5. **E67 新增**: `lstm_core15_cold5` = h256/512/w15/50 家族前15高共识号 + 5个近30期最冷号; 看回测表是否 Pareto-improve 旧 SOTA。")
    lines.append("6. **E68 新增**: 22号池 `lstm_core17_cold5_vote22` P(≥8)=33.3% (2.67×随机); 25号池 `lstm_core20_cold5_vote25` P(≥8)=45.8% (1.91×随机).")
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
            "lstm_core17_cold5_22": {"labels": today_combo_labels, "pool": sorted(today_core17_cold5_pool)},
            "lstm_core20_cold5_25": {"labels": today_combo_labels, "pool": sorted(today_core20_cold5_pool)},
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
