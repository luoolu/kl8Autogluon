#!/usr/bin/env python3
"""
E54 — Walk-forward validation for Tools/high_prob_picker.py (variable-size picker).

Strategy: for each historical date D in the window, run the picker with a
rolling lookback, then compare pool contents against the actual kl8 draw on D.

Metrics (tail-focused, per feedback_lstm_tail_focus.md):
  - precision@strict = hits / |strict|
  - precision@moderate
  - precision@top20
  - P(precision ≥ 0.40 | strict non-empty) — high-precision-day frequency
  - P(pool_size == 0) — days where picker abstains
  - pool_size distribution (p10/p50/p90)
  - bootstrap CI on mean precision@strict vs random same-size baseline

Usage:
    python experiments/e54_high_prob_picker.py --start 2026-03-25 --end 2026-04-21
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import asdict, dataclass, field
from datetime import date as Date
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from Tools.high_prob_picker import (  # noqa: E402
    FORECAST_ROOT,
    NUMBER_UNIVERSE,
    _load_historical_draws,
    pick_high_prob_numbers,
)

logger = logging.getLogger("e54")

OUTPUT_DIR = Path(__file__).resolve().parent / "e54_results"


@dataclass
class DayMetric:
    date: str
    strict_size: int
    moderate_size: int
    bonferroni_size: int
    top20_size: int
    strict_hits: int
    moderate_hits: int
    bonferroni_hits: int
    top20_hits: int
    strict_precision: float | None
    moderate_precision: float | None
    bonferroni_precision: float | None
    top20_precision: float
    actual_count: int
    confidence_tag: str


@dataclass
class SummaryStats:
    total_days: int
    days_strict_nonempty: int
    mean_strict_size: float
    median_strict_size: float
    p90_strict_size: float
    mean_strict_precision: float
    strict_precision_ci95: tuple[float, float]
    strict_high_precision_days: int  # precision >= 0.40 and size >= 3
    strict_all_hit_days: int
    moderate_mean_precision: float
    top20_mean_precision: float
    random_baseline: float = 0.25
    metrics_vs_random_lift: float | None = None
    per_day: list[DayMetric] = field(default_factory=list)


def _safe_precision(hits: int, size: int) -> float | None:
    if size == 0:
        return None
    return hits / size


def _bootstrap_ci(values: list[float], n_boot: int = 2000, alpha: float = 0.05, seed: int = 42) -> tuple[float, float]:
    if not values:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    arr = np.array(values)
    boots = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, len(arr), size=len(arr))
        boots[i] = arr[idx].mean()
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return (float(lo), float(hi))


def run_walk_forward(
    start: Date,
    end: Date,
    lookback: int,
    alpha_strict: float,
    alpha_moderate: float,
    n_iter: int,
) -> SummaryStats:
    winners = _load_historical_draws()
    day_metrics: list[DayMetric] = []
    cursor = start
    while cursor <= end:
        iso = cursor.strftime("%Y-%m-%d")
        actual = winners.get(iso)
        date_folder = FORECAST_ROOT / iso
        # Need both prediction CSVs to exist
        has_ag = (date_folder / "predictions.csv").exists()
        has_lstm = (date_folder / "lstm_predictions.csv").exists()
        if actual is None or not has_ag or not has_lstm:
            cursor += timedelta(days=1)
            continue

        try:
            result = pick_high_prob_numbers(
                iso,
                alpha_strict=alpha_strict,
                alpha_moderate=alpha_moderate,
                lookback=lookback,
                n_iter=n_iter,
                seed=42,
                use_calibration=True,
            )
        except FileNotFoundError:
            cursor += timedelta(days=1)
            continue

        strict_hits = sum(1 for n in result.strict if n in actual)
        moderate_hits = sum(1 for n in result.moderate if n in actual)
        bonf_hits = sum(1 for n in result.strict_bonferroni if n in actual)
        top20_hits = sum(1 for n in result.top20_fallback if n in actual)

        day_metrics.append(
            DayMetric(
                date=iso,
                strict_size=len(result.strict),
                moderate_size=len(result.moderate),
                bonferroni_size=len(result.strict_bonferroni),
                top20_size=len(result.top20_fallback),
                strict_hits=strict_hits,
                moderate_hits=moderate_hits,
                bonferroni_hits=bonf_hits,
                top20_hits=top20_hits,
                strict_precision=_safe_precision(strict_hits, len(result.strict)),
                moderate_precision=_safe_precision(moderate_hits, len(result.moderate)),
                bonferroni_precision=_safe_precision(bonf_hits, len(result.strict_bonferroni)),
                top20_precision=top20_hits / len(result.top20_fallback),
                actual_count=len(actual),
                confidence_tag=result.confidence_tag,
            )
        )
        logger.info(
            "%s strict=%d/%d (p=%.2f) mod=%d/%d top20=%d/20 tag=%s",
            iso,
            strict_hits,
            len(result.strict),
            _safe_precision(strict_hits, len(result.strict)) or 0,
            moderate_hits,
            len(result.moderate),
            top20_hits,
            result.confidence_tag,
        )
        cursor += timedelta(days=1)

    total_days = len(day_metrics)
    strict_nonempty = [m for m in day_metrics if m.strict_size > 0]
    strict_precisions = [m.strict_precision for m in strict_nonempty if m.strict_precision is not None]
    moderate_precisions = [m.moderate_precision for m in day_metrics if m.moderate_precision is not None]
    top20_precisions = [m.top20_precision for m in day_metrics]
    strict_sizes = [m.strict_size for m in day_metrics]

    ci = _bootstrap_ci(strict_precisions) if strict_precisions else (float("nan"), float("nan"))

    # High-precision days: size>=3 (so precision stat is meaningful) and precision>=0.40
    high_precision_days = sum(
        1
        for m in strict_nonempty
        if m.strict_size >= 3 and m.strict_precision is not None and m.strict_precision >= 0.40
    )
    all_hit_days = sum(
        1 for m in strict_nonempty if m.strict_precision == 1.0 and m.strict_size >= 3
    )

    mean_strict_prec = float(np.mean(strict_precisions)) if strict_precisions else float("nan")
    lift = (mean_strict_prec / 0.25) if strict_precisions else None

    summary = SummaryStats(
        total_days=total_days,
        days_strict_nonempty=len(strict_nonempty),
        mean_strict_size=float(np.mean(strict_sizes)) if strict_sizes else 0.0,
        median_strict_size=float(np.median(strict_sizes)) if strict_sizes else 0.0,
        p90_strict_size=float(np.quantile(strict_sizes, 0.9)) if strict_sizes else 0.0,
        mean_strict_precision=mean_strict_prec,
        strict_precision_ci95=ci,
        strict_high_precision_days=high_precision_days,
        strict_all_hit_days=all_hit_days,
        moderate_mean_precision=float(np.mean(moderate_precisions)) if moderate_precisions else float("nan"),
        top20_mean_precision=float(np.mean(top20_precisions)) if top20_precisions else float("nan"),
        metrics_vs_random_lift=lift,
        per_day=day_metrics,
    )
    return summary


def _format_summary(s: SummaryStats) -> str:
    lines = [
        f"Total days: {s.total_days}",
        f"Days strict non-empty: {s.days_strict_nonempty}",
        "",
        "Strict pool size distribution:",
        f"  mean={s.mean_strict_size:.2f}  median={s.median_strict_size:.0f}  p90={s.p90_strict_size:.0f}",
        "",
        f"Precision metrics (mean ± 95% CI):",
        f"  strict:    {s.mean_strict_precision:.4f}  CI95=[{s.strict_precision_ci95[0]:.4f}, {s.strict_precision_ci95[1]:.4f}]  lift={s.metrics_vs_random_lift:.2f}x vs random",
        f"  moderate:  {s.moderate_mean_precision:.4f}",
        f"  top20:     {s.top20_mean_precision:.4f} (vs random 0.25)",
        "",
        f"Tail events:",
        f"  high-precision days (size>=3, precision>=40%): {s.strict_high_precision_days}/{s.days_strict_nonempty}",
        f"  all-hit days (size>=3, precision=100%):        {s.strict_all_hit_days}/{s.days_strict_nonempty}",
    ]
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2026-03-25")
    ap.add_argument("--end", default="2026-04-21")
    ap.add_argument("--lookback", type=int, default=28)
    ap.add_argument("--alpha-strict", type=float, default=0.01)
    ap.add_argument("--alpha-moderate", type=float, default=0.05)
    ap.add_argument("--n-iter", type=int, default=5000)
    ap.add_argument("--out-prefix", default="walk_forward")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(message)s")

    start = datetime.strptime(args.start, "%Y-%m-%d").date()
    end = datetime.strptime(args.end, "%Y-%m-%d").date()
    summary = run_walk_forward(
        start=start,
        end=end,
        lookback=args.lookback,
        alpha_strict=args.alpha_strict,
        alpha_moderate=args.alpha_moderate,
        n_iter=args.n_iter,
    )

    print("=" * 60)
    print(_format_summary(summary))
    print("=" * 60)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = OUTPUT_DIR / f"{args.out_prefix}.csv"
    json_path = OUTPUT_DIR / f"{args.out_prefix}.json"

    rows = [asdict(m) for m in summary.per_day]
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    summary_dict = asdict(summary)
    # tuple not json-serializable
    summary_dict["strict_precision_ci95"] = list(summary.strict_precision_ci95)
    with open(json_path, "w") as fh:
        json.dump(summary_dict, fh, indent=2, ensure_ascii=False, default=str)

    print(f"\nResults written:")
    print(f"  {csv_path}")
    print(f"  {json_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
