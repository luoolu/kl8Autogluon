#!/usr/bin/env python3
"""
E55 — xLSTM vs current BiLSTM tail-focused walk-forward comparison.

For each historical date with a known actual draw AND existing
``lstm_predictions.csv`` (for LSTM baseline), train xLSTM for the same target,
then compare tail metrics (max_hits, ge8, ge10, ge12 across configs) between
the two families.

Output:
    experiments/e55_results/xlstm_vs_lstm.csv  (per-date, per-config hits)
    experiments/e55_results/summary.json       (aggregate tail stats)

Usage:
    python experiments/e55_xlstm_vs_lstm.py --start 2026-04-08 --end 2026-04-21 \
        --emb-dims 128 256 512 --windows 10 20 30
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import asdict, dataclass
from datetime import date as Date
from datetime import datetime, timedelta
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from Tools.xlstm_predictor import load_kl8_numbers, train_and_predict  # noqa: E402

logger = logging.getLogger("e55")
OUTPUT_DIR = Path(__file__).resolve().parent / "e55_results"
FORECAST_ROOT = PROJECT_ROOT / "Forecasted" / "kl8"
KL8_DATA = PROJECT_ROOT / "Data" / "kl8_data.csv"


@dataclass
class DayRow:
    date: str
    family: str
    config: str
    hit_count: int


def _load_winners() -> dict[str, set[int]]:
    df = pd.read_csv(KL8_DATA)
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    winners: dict[str, set[int]] = {}
    for _, row in df.iterrows():
        nums = {int(row[f"num_{i}"]) for i in range(1, 21)}
        winners[row["date"]] = nums
    return winners


def _load_lstm_predictions(folder: Path) -> dict[str, list[int]]:
    path = folder / "lstm_predictions.csv"
    if not path.exists():
        return {}
    df = pd.read_csv(path)
    out: dict[str, list[int]] = {}
    for _, row in df.iterrows():
        key = str(row["window"])
        nums = [int(row[f"num_{i}"]) for i in range(1, 21)]
        out[key] = nums
    return out


def _produce_xlstm_predictions(target_date: str, emb_dims: list[int], windows: list[int]) -> dict[str, list[int]]:
    nums, _dates = load_kl8_numbers(cutoff_date=target_date)
    out: dict[str, list[int]] = {}
    for h in emb_dims:
        for w in windows:
            key = f"h{h}_w{w}"
            try:
                pred = train_and_predict(nums, w, embedding_dim=h)
                if pred is not None:
                    out[key] = pred
                logger.info("  [xlstm %s] OK", key)
            except Exception as e:  # noqa: BLE001
                logger.warning("  [xlstm %s] FAIL: %s", key, e)
    return out


def _hit_count(pred: list[int], actual: set[int]) -> int:
    return sum(1 for n in pred if n in actual)


def _family_stats(rows: list[DayRow]) -> dict:
    if not rows:
        return {}
    hits = [r.hit_count for r in rows]
    per_date: dict[str, list[int]] = {}
    for r in rows:
        per_date.setdefault(r.date, []).append(r.hit_count)
    max_hits_per_day = [max(v) for v in per_date.values()]
    return {
        "configs": len({r.config for r in rows}),
        "days": len(per_date),
        "mean_hit": float(np.mean(hits)),
        "mean_max_hit": float(np.mean(max_hits_per_day)),
        "ge8_days": sum(1 for m in max_hits_per_day if m >= 8),
        "ge10_days": sum(1 for m in max_hits_per_day if m >= 10),
        "ge12_days": sum(1 for m in max_hits_per_day if m >= 12),
        "max_hits_distribution": {
            int(k): int(v) for k, v in zip(*np.unique(max_hits_per_day, return_counts=True))
        },
    }


def run(
    start: Date,
    end: Date,
    emb_dims: list[int],
    windows: list[int],
) -> dict:
    winners = _load_winners()
    rows: list[DayRow] = []

    cursor = start
    while cursor <= end:
        iso = cursor.strftime("%Y-%m-%d")
        actual = winners.get(iso)
        folder = FORECAST_ROOT / iso
        lstm_preds = _load_lstm_predictions(folder)
        if actual is None or not lstm_preds:
            cursor += timedelta(days=1)
            continue

        logger.info("=== %s ===", iso)
        for cfg, pred in lstm_preds.items():
            rows.append(DayRow(date=iso, family="lstm", config=cfg, hit_count=_hit_count(pred, actual)))

        xlstm_preds = _produce_xlstm_predictions(iso, emb_dims, windows)
        for cfg, pred in xlstm_preds.items():
            rows.append(DayRow(date=iso, family="xlstm", config=cfg, hit_count=_hit_count(pred, actual)))
        cursor += timedelta(days=1)

    lstm_rows = [r for r in rows if r.family == "lstm"]
    xlstm_rows = [r for r in rows if r.family == "xlstm"]
    summary = {
        "range": [start.isoformat(), end.isoformat()],
        "lstm": _family_stats(lstm_rows),
        "xlstm": _family_stats(xlstm_rows),
    }
    return summary, rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2026-04-15")
    ap.add_argument("--end", default="2026-04-21")
    ap.add_argument("--emb-dims", type=int, nargs="+", default=[128, 256, 512])
    ap.add_argument("--windows", type=int, nargs="+", default=[10, 20, 30])
    ap.add_argument("--out-prefix", default="xlstm_vs_lstm")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    start = datetime.strptime(args.start, "%Y-%m-%d").date()
    end = datetime.strptime(args.end, "%Y-%m-%d").date()
    summary, rows = run(start=start, end=end, emb_dims=args.emb_dims, windows=args.windows)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = OUTPUT_DIR / f"{args.out_prefix}.csv"
    json_path = OUTPUT_DIR / f"{args.out_prefix}.json"
    pd.DataFrame([asdict(r) for r in rows]).to_csv(csv_path, index=False)
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False, default=str)

    print("\n=== Summary ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\n → {csv_path}")
    print(f" → {json_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
