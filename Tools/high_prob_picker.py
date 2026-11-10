#!/usr/bin/env python3
"""
High-Probability Number Picker (v1.0) — Variable-size output for KL8
=====================================================================

Combines AutoGluon predictions.csv (90 rows = 9 models × 10 quantiles) with
lstm_predictions.csv (40 rows = 5 hidden × 8 windows) via weighted cross-predictor
consensus voting, then applies an empirical Monte Carlo null distribution to
pick only numbers whose consensus score exceeds what random picking would
produce at the chosen significance level.

Key properties:
- Output size is **variable** (depends on today's signal strength).
- Predictor weights come from rolling historical hit-rate (60-day lookback by default).
- Monte Carlo null preserves per-predictor sample size asymmetry.
- Three output tiers: strict (α=0.01), moderate (α=0.05), Bonferroni (α=0.01/80).

Design rationale: see `/home/luolu/.claude/plans/indexed-finding-babbage.md`.

Usage:
    python Tools/high_prob_picker.py --date 2026-04-22
    python Tools/high_prob_picker.py --date 2026-04-22 --alpha-strict 0.005 --lookback 30
"""

from __future__ import annotations

import argparse
import csv
import functools
import hashlib
import json
import logging
import sys
from dataclasses import dataclass, field
from datetime import date as Date
from datetime import datetime, timedelta
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

logger = logging.getLogger("high_prob_picker")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FORECAST_ROOT = PROJECT_ROOT / "Forecasted" / "kl8"
KL8_DATA = PROJECT_ROOT / "Data" / "kl8_data.csv"
TRACKER_PATH = FORECAST_ROOT / "_high_prob_tracker.json"

NUMBER_UNIVERSE = 80
DRAW_SIZE = 20
RANDOM_BASELINE = DRAW_SIZE / NUMBER_UNIVERSE  # 0.25


# ---------- Data loading ----------


def _clip_and_dedupe(raw: Iterable[int]) -> list[int]:
    """Clip each value to [1, 80] and keep unique numbers preserving order."""
    seen: set[int] = set()
    cleaned: list[int] = []
    for v in raw:
        try:
            c = max(1, min(NUMBER_UNIVERSE, int(v)))
        except (TypeError, ValueError):
            continue
        if c not in seen:
            seen.add(c)
            cleaned.append(c)
    return cleaned


@dataclass(frozen=True)
class Predictor:
    name: str
    numbers: tuple[int, ...]  # unique, clipped to [1, 80]


def load_ag_predictors(predictions_csv: Path) -> list[Predictor]:
    if not predictions_csv.exists():
        return []
    out: list[Predictor] = []
    with open(predictions_csv, newline="") as fh:
        for row in csv.DictReader(fh):
            name = f"ag::{row['model']}::{row['quantile']}"
            raw = [row.get(f"number_{i}") for i in range(1, DRAW_SIZE + 1)]
            nums = tuple(_clip_and_dedupe(raw))
            out.append(Predictor(name=name, numbers=nums))
    return out


def load_lstm_predictors(lstm_csv: Path) -> list[Predictor]:
    if not lstm_csv.exists():
        return []
    out: list[Predictor] = []
    with open(lstm_csv, newline="") as fh:
        for row in csv.DictReader(fh):
            name = f"lstm::{row['window']}"
            raw = [row.get(f"num_{i}") for i in range(1, DRAW_SIZE + 1)]
            nums = tuple(_clip_and_dedupe(raw))
            out.append(Predictor(name=name, numbers=nums))
    return out


def load_xlstm_predictors(xlstm_csv: Path) -> list[Predictor]:
    """Load xLSTM predictions (E55). Same schema as lstm_predictions.csv."""
    if not xlstm_csv.exists():
        return []
    out: list[Predictor] = []
    with open(xlstm_csv, newline="") as fh:
        for row in csv.DictReader(fh):
            name = f"xlstm::{row['window']}"
            raw = [row.get(f"num_{i}") for i in range(1, DRAW_SIZE + 1)]
            nums = tuple(_clip_and_dedupe(raw))
            out.append(Predictor(name=name, numbers=nums))
    return out


def load_all_predictors(date_folder: Path) -> list[Predictor]:
    ag = load_ag_predictors(date_folder / "predictions.csv")
    lstm = load_lstm_predictors(date_folder / "lstm_predictions.csv")
    xlstm = load_xlstm_predictors(date_folder / "xlstm_predictions.csv")
    return ag + lstm + xlstm


@functools.lru_cache(maxsize=1)
def _load_historical_draws() -> dict[str, frozenset[int]]:
    """Map ISO date string -> frozenset of 20 winning numbers. Cached per process."""
    df = pd.read_csv(KL8_DATA, dtype={"date": str})
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    winners: dict[str, frozenset[int]] = {}
    cols = [f"num_{i}" for i in range(1, DRAW_SIZE + 1)]
    for d, *vals in zip(df["date"].tolist(), *[df[c].tolist() for c in cols]):
        winners[d] = frozenset(int(v) for v in vals)
    return winners


def _seed_for_date(date_str: str, base_seed: int) -> int:
    """Derive a deterministic but date-specific seed so walk-forward draws independent nulls."""
    h = hashlib.sha256(f"{date_str}:{base_seed}".encode()).digest()
    return int.from_bytes(h[:4], "big")


# ---------- Historical calibration weights ----------


@dataclass
class CalibrationResult:
    weights: np.ndarray  # shape (n_predictors,)
    predictor_names: list[str]
    lookback_days: int
    coverage: dict[str, int]  # predictor_name -> #days with observation


def _list_historical_dates(end_date: Date, lookback: int) -> list[Date]:
    return [end_date - timedelta(days=i) for i in range(1, lookback + 1)]


MIN_COVERAGE_FOR_CALIBRATION = (
    10  # need this many past observations before moving off 1.0
)


def build_predictor_weights(
    end_date: Date,
    predictor_names: list[str],
    lookback: int = 60,
    weight_cap: float = 2.0,
    min_coverage: int = MIN_COVERAGE_FOR_CALIBRATION,
) -> CalibrationResult:
    """For each predictor, compute rolling hit-rate / 0.25 over past `lookback` days.

    - Predictors with fewer than `min_coverage` historical observations keep weight 1.0.
    - Otherwise `w = hit_rate / 0.25`, capped at `weight_cap` (default 2.0).
    """
    winners = _load_historical_draws()
    hit_sum: dict[str, float] = {name: 0.0 for name in predictor_names}
    hit_count: dict[str, int] = {name: 0 for name in predictor_names}

    for d in _list_historical_dates(end_date, lookback):
        iso = d.strftime("%Y-%m-%d")
        actual = winners.get(iso)
        if actual is None:
            continue
        folder = FORECAST_ROOT / iso
        if not folder.exists():
            continue
        day_preds = load_all_predictors(folder)
        for p in day_preds:
            if p.name not in hit_sum:
                continue
            if not p.numbers:
                continue
            hits = sum(1 for n in p.numbers if n in actual)
            hit_rate = hits / len(p.numbers)
            hit_sum[p.name] += hit_rate
            hit_count[p.name] += 1

    weights = np.ones(len(predictor_names))
    coverage: dict[str, int] = {}
    for idx, name in enumerate(predictor_names):
        c = hit_count[name]
        coverage[name] = c
        if c < min_coverage:
            weights[idx] = 1.0
            continue
        mean_rate = hit_sum[name] / c
        w = mean_rate / RANDOM_BASELINE
        weights[idx] = float(min(w, weight_cap))
    return CalibrationResult(
        weights=weights,
        predictor_names=predictor_names,
        lookback_days=lookback,
        coverage=coverage,
    )


# ---------- Voting + null distribution ----------


def compute_weighted_scores(
    predictors: list[Predictor],
    weights: np.ndarray,
) -> np.ndarray:
    score = np.zeros(NUMBER_UNIVERSE + 1)
    for w, p in zip(weights, predictors):
        for n in p.numbers:
            score[n] += w
    return score


def monte_carlo_null(
    predictor_sizes: list[int],
    weights: np.ndarray,
    n_iter: int = 10_000,
    seed: int = 42,
) -> np.ndarray:
    """Return (n_iter, 81) null-score array (index 0 unused).

    Vectorized: for each predictor, sample n_iter rows of its size at once by
    partial-sorting argsorted random matrices (yields uniform-without-replacement).
    """
    rng = np.random.default_rng(seed)
    null_scores = np.zeros((n_iter, NUMBER_UNIVERSE + 1))
    # All predictors sharing the same size can share the same sampling procedure,
    # but we vectorize per-predictor for simplicity and to support mixed sizes.
    for p_idx, size in enumerate(predictor_sizes):
        if size == 0:
            continue
        # Sample `size` unique ints in [1, 80] for each of n_iter iterations.
        # Use argsort on random keys — Fisher-Yates equivalent in numpy.
        rand = rng.random((n_iter, NUMBER_UNIVERSE))
        # argpartition is O(n) per row instead of O(n log n) for full argsort
        idx = np.argpartition(rand, size - 1, axis=1)[:, :size]  # (n_iter, size)
        # Convert 0-based idx (0..79) to 1-based number (1..80)
        numbers = idx + 1
        w = weights[p_idx]
        # Scatter-add w to (row, numbers[row]) for each row
        rows = np.repeat(np.arange(n_iter), size)
        cols = numbers.ravel()
        np.add.at(null_scores, (rows, cols), w)
    return null_scores


def empirical_pvalues(observed: np.ndarray, null_scores: np.ndarray) -> np.ndarray:
    n_iter = null_scores.shape[0]
    p = np.zeros(NUMBER_UNIVERSE + 1)
    for n in range(1, NUMBER_UNIVERSE + 1):
        p[n] = (null_scores[:, n] >= observed[n]).sum() / n_iter
    p[0] = 1.0
    return p


# ---------- Orchestration ----------


@dataclass
class PickResult:
    date: str
    num_predictors: int
    ag_predictors: int
    lstm_predictors: int
    xlstm_predictors: int
    alpha_strict: float
    alpha_moderate: float
    alpha_bonferroni: float
    n_iter: int
    lookback: int
    used_calibration: bool
    strict: list[int]
    strict_bonferroni: list[int]
    moderate: list[int]
    top20_fallback: list[int]
    confidence_tag: str
    score_table: list[dict] = field(default_factory=list)
    calibration_summary: dict = field(default_factory=dict)


MIN_PREDICTOR_SIZE = (
    3  # filter degenerate rows (e.g., SeasonalNaive q0.1 all-clip-to-1)
)


def pick_high_prob_numbers(
    date_str: str,
    *,
    alpha_strict: float = 0.01,
    alpha_moderate: float = 0.05,
    lookback: int = 60,
    n_iter: int = 10_000,
    seed: int = 42,
    use_calibration: bool = True,
    weight_cap: float = 2.0,
    min_predictor_size: int = MIN_PREDICTOR_SIZE,
) -> PickResult:
    date_folder = FORECAST_ROOT / date_str
    ag_preds_all = load_ag_predictors(date_folder / "predictions.csv")
    lstm_preds_all = load_lstm_predictors(date_folder / "lstm_predictions.csv")
    xlstm_preds_all = load_xlstm_predictors(date_folder / "xlstm_predictions.csv")
    # Filter degenerate predictors whose cleaned pool is too small to carry signal
    ag_preds = [p for p in ag_preds_all if len(p.numbers) >= min_predictor_size]
    lstm_preds = [p for p in lstm_preds_all if len(p.numbers) >= min_predictor_size]
    xlstm_preds = [p for p in xlstm_preds_all if len(p.numbers) >= min_predictor_size]
    dropped = (
        (len(ag_preds_all) - len(ag_preds))
        + (len(lstm_preds_all) - len(lstm_preds))
        + (len(xlstm_preds_all) - len(xlstm_preds))
    )
    all_preds = ag_preds + lstm_preds + xlstm_preds
    if not all_preds:
        raise FileNotFoundError(
            f"No predictors available for {date_str} (missing predictions.csv / lstm_predictions.csv / xlstm_predictions.csv)"
        )

    predictor_names = [p.name for p in all_preds]
    if use_calibration:
        target_date = datetime.strptime(date_str, "%Y-%m-%d").date()
        calib = build_predictor_weights(
            target_date, predictor_names, lookback=lookback, weight_cap=weight_cap
        )
        weights = calib.weights
        calibration_summary = {
            "lookback_days": calib.lookback_days,
            "weight_cap": weight_cap,
            "mean_weight": float(np.mean(weights)),
            "min_weight": float(np.min(weights)),
            "max_weight": float(np.max(weights)),
            "uncalibrated_predictors": sum(
                1
                for n in predictor_names
                if calib.coverage[n] < MIN_COVERAGE_FOR_CALIBRATION
            ),
            "dropped_degenerate_predictors": dropped,
        }
    else:
        weights = np.ones(len(all_preds))
        calibration_summary = {
            "disabled": True,
            "dropped_degenerate_predictors": dropped,
        }

    predictor_sizes = [len(p.numbers) for p in all_preds]
    observed = compute_weighted_scores(all_preds, weights)
    # Derive a deterministic, date-specific seed so walk-forward pulls independent null draws.
    effective_seed = _seed_for_date(date_str, seed)
    null_scores = monte_carlo_null(
        predictor_sizes, weights, n_iter=n_iter, seed=effective_seed
    )
    pvals = empirical_pvalues(observed, null_scores)

    number_scores = [
        (n, float(observed[n]), float(pvals[n])) for n in range(1, NUMBER_UNIVERSE + 1)
    ]
    number_scores.sort(key=lambda x: (-x[1], x[2]))

    alpha_bonf = alpha_strict / NUMBER_UNIVERSE
    strict = [n for (n, _s, p) in number_scores if p < alpha_strict]
    strict_bonf = [n for (n, _s, p) in number_scores if p < alpha_bonf]
    moderate = [n for (n, _s, p) in number_scores if p < alpha_moderate]
    top20 = [n for (n, _s, _p) in number_scores[:20]]

    # Confidence tag — does NOT mutate `strict`; callers that want the Bonferroni
    # pool should read `strict_bonferroni` directly.
    n_strict = len(strict)
    if n_strict == 0:
        conf_tag = "low_confidence_day"
    elif n_strict >= 15:
        conf_tag = "hyper_confident_prefer_bonferroni"
    elif n_strict <= 5:
        conf_tag = "high_confidence_day"
    else:
        conf_tag = "normal_confidence"

    return PickResult(
        date=date_str,
        num_predictors=len(all_preds),
        ag_predictors=len(ag_preds),
        lstm_predictors=len(lstm_preds),
        xlstm_predictors=len(xlstm_preds),
        alpha_strict=alpha_strict,
        alpha_moderate=alpha_moderate,
        alpha_bonferroni=alpha_bonf,
        n_iter=n_iter,
        lookback=lookback,
        used_calibration=use_calibration,
        strict=sorted(strict),
        strict_bonferroni=sorted(strict_bonf),
        moderate=sorted(moderate),
        top20_fallback=sorted(top20),
        confidence_tag=conf_tag,
        score_table=[
            {"number": n, "score": round(s, 3), "p_value": round(p, 5)}
            for (n, s, p) in number_scores
        ],
        calibration_summary=calibration_summary,
    )


# ---------- Rendering ----------


def render_markdown(result: PickResult) -> str:
    header = [
        f"# KL8 高概率号码（变长）— {result.date}",
        "",
        f"**预测器**: {result.num_predictors} ({result.ag_predictors} AutoGluon + {result.lstm_predictors} LSTM + {result.xlstm_predictors} xLSTM)",
        f"**Monte Carlo 迭代**: {result.n_iter}",
        f"**校准**: {'历史 %d 天加权' % result.lookback if result.used_calibration else '均匀权重'}",
        f"**票数集中度标签** (内部标识, 不是置信度): `{result.confidence_tag}`",
        "",
        "## 结果池",
        "",
        "> 名义 p 来自把各预测器当作相互独立随机选号的 Monte Carlo 零假设; 实际预测器高度相关, "
        "所以它只衡量票数集中度, 不是显著性, 也不改变每号 25% 的命中概率。",
        "",
        f"### 🔒 高票集中号 (名义 p < {result.alpha_bonferroni:.5f}, 非显著性): {len(result.strict_bonferroni)} 个号码",
        "",
        f"`{', '.join(f'{n:02d}' for n in result.strict_bonferroni)}`"
        if result.strict_bonferroni
        else "_(空 — 今日无号码达到该名义阈值)_",
        "",
        f"### 🎯 高票集中池 (名义 p < {result.alpha_strict}, 非显著性): {len(result.strict)} 个号码",
        "",
        f"`{', '.join(f'{n:02d}' for n in result.strict)}`"
        if result.strict
        else "_(空 — 今日票数不集中)_",
        "",
        f"### 📊 中票集中池 (名义 p < {result.alpha_moderate}, 非显著性): {len(result.moderate)} 个号码",
        "",
        f"`{', '.join(f'{n:02d}' for n in result.moderate)}`"
        if result.moderate
        else "_(空)_",
        "",
        "### 📌 Top-20 兜底（按共识 score 排序）",
        "",
        f"`{', '.join(f'{n:02d}' for n in result.top20_fallback)}`",
        "",
    ]

    if result.used_calibration:
        cs = result.calibration_summary
        header.extend(
            [
                "## 校准权重概览",
                "",
                f"- 滚动窗口: 最近 {result.lookback} 天",
                f"- 权重 cap: {cs.get('weight_cap')}",
                f"- 平均权重: {cs.get('mean_weight'):.3f}",
                f"- 权重范围: [{cs.get('min_weight'):.3f}, {cs.get('max_weight'):.3f}]",
                f"- 未校准 predictor 数: {cs.get('uncalibrated_predictors')} (无历史数据)",
                "",
            ]
        )

    # Score table
    header.extend(
        [
            "## 号码评分表 (Top 25)",
            "",
            "| 排名 | 号码 | Score | 名义 p | 票数集中度 |",
            "|---|---|---|---|---|",
        ]
    )
    for rank, row in enumerate(result.score_table[:25], 1):
        p = row["p_value"]
        if p < result.alpha_bonferroni:
            sig = f"★★★ 名义 p<{result.alpha_bonferroni:.5f}"
        elif p < result.alpha_strict:
            sig = f"★★ 名义 p<{result.alpha_strict}"
        elif p < result.alpha_moderate:
            sig = f"★ 名义 p<{result.alpha_moderate}"
        else:
            sig = "—"
        header.append(
            f"| {rank} | {row['number']:02d} | {row['score']:.2f} | {p:.5f} | {sig} |"
        )
    return "\n".join(header)


# ---------- Persistence / tracker ----------


def append_tracker(result: PickResult) -> None:
    """Append today's pick to _high_prob_tracker.json for next-day hit tracking."""
    entry = {
        "date": result.date,
        "strict": result.strict,
        "strict_bonferroni": result.strict_bonferroni,
        "moderate": result.moderate,
        "top20_fallback": result.top20_fallback,
        "confidence_tag": result.confidence_tag,
        "num_predictors": result.num_predictors,
        "used_calibration": result.used_calibration,
        "actual_numbers": None,  # populated next day by signal_health_monitor
        "strict_hits": None,
        "moderate_hits": None,
        "top20_hits": None,
    }

    tracker: dict = {"entries": []}
    if TRACKER_PATH.exists():
        try:
            tracker = json.loads(TRACKER_PATH.read_text())
        except json.JSONDecodeError:
            tracker = {"entries": []}

    existing = {e["date"]: i for i, e in enumerate(tracker["entries"])}
    if result.date in existing:
        tracker["entries"][existing[result.date]] = entry
    else:
        tracker["entries"].append(entry)
    tracker["entries"].sort(key=lambda e: e["date"])

    TRACKER_PATH.parent.mkdir(parents=True, exist_ok=True)
    TRACKER_PATH.write_text(json.dumps(tracker, indent=2, ensure_ascii=False))


# ---------- CLI ----------


def _to_dict(result: PickResult) -> dict:
    return {
        "date": result.date,
        "num_predictors": result.num_predictors,
        "ag_predictors": result.ag_predictors,
        "lstm_predictors": result.lstm_predictors,
        "xlstm_predictors": result.xlstm_predictors,
        "alpha_strict": result.alpha_strict,
        "alpha_moderate": result.alpha_moderate,
        "alpha_bonferroni": result.alpha_bonferroni,
        "n_iter": result.n_iter,
        "lookback": result.lookback,
        "used_calibration": result.used_calibration,
        "strict": result.strict,
        "strict_bonferroni": result.strict_bonferroni,
        "moderate": result.moderate,
        "top20_fallback": result.top20_fallback,
        "confidence_tag": result.confidence_tag,
        "score_table": result.score_table,
        "calibration_summary": result.calibration_summary,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="KL8 variable-size high-probability picker."
    )
    ap.add_argument("--date", required=True, help="Target date (YYYY-MM-DD).")
    ap.add_argument("--alpha-strict", type=float, default=0.01)
    ap.add_argument("--alpha-moderate", type=float, default=0.05)
    ap.add_argument(
        "--lookback", type=int, default=60, help="Calibration lookback in days."
    )
    ap.add_argument("--n-iter", type=int, default=10_000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--no-calibration", action="store_true", help="Use uniform weights."
    )
    ap.add_argument("--weight-cap", type=float, default=2.0)
    ap.add_argument(
        "--write-outputs",
        action="store_true",
        help="Write high_prob_report.md + high_prob_report.json into the date folder.",
    )
    ap.add_argument(
        "--update-tracker",
        action="store_true",
        help="Append result to _high_prob_tracker.json.",
    )
    ap.add_argument("--json-out", type=str, default=None)
    ap.add_argument("--md-out", type=str, default=None)
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)

    if not args.quiet:
        logging.basicConfig(level=logging.INFO, format="%(message)s")

    result = pick_high_prob_numbers(
        args.date,
        alpha_strict=args.alpha_strict,
        alpha_moderate=args.alpha_moderate,
        lookback=args.lookback,
        n_iter=args.n_iter,
        seed=args.seed,
        use_calibration=not args.no_calibration,
        weight_cap=args.weight_cap,
    )

    md = render_markdown(result)
    if not args.quiet:
        print(md)
        print()
        print(
            f"[summary] strict={len(result.strict)} "
            f"moderate={len(result.moderate)} "
            f"bonferroni={len(result.strict_bonferroni)} "
            f"tag={result.confidence_tag}"
        )

    if args.write_outputs:
        date_folder = FORECAST_ROOT / args.date
        date_folder.mkdir(parents=True, exist_ok=True)
        (date_folder / "high_prob_report.md").write_text(md)
        (date_folder / "high_prob_report.json").write_text(
            json.dumps(_to_dict(result), indent=2, ensure_ascii=False)
        )

    if args.json_out:
        Path(args.json_out).write_text(
            json.dumps(_to_dict(result), indent=2, ensure_ascii=False)
        )
    if args.md_out:
        Path(args.md_out).write_text(md)

    if args.update_tracker:
        append_tracker(result)

    return 0


if __name__ == "__main__":
    sys.exit(main())
