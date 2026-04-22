"""E52 step 1: Backtest existing lstm_predictions.csv files vs actual draws.

Goal: confirm whether h1024_w5 is genuinely the best (h,w) config across the 22
days of in-repo predictions (2026-03-25 .. 2026-04-18), or just looks lucky in
the most recent week.

Output:
  experiments/e52_results/existing_backtest.csv
    one row per (date, h, w) with hits/20 and a "won_today" flag (= max hits)
  experiments/e52_results/existing_summary.csv
    one row per (h, w) with mean_hits, hit_ge10, hit_ge11, hit_ge12, n_days
  Console: ranked table + Wilson 95% CI on mean_hits/20 baseline of 25%.
"""
from __future__ import annotations

import math
import csv
from pathlib import Path
from collections import defaultdict
from typing import Iterable

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = PROJECT_ROOT / "Data" / "kl8_data.csv"
PRED_BASE = PROJECT_ROOT / "Forecasted" / "kl8"
OUT_DIR = PROJECT_ROOT / "experiments" / "e52_results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

NUM_COLS = [f"num_{i}" for i in range(1, 21)]


def load_actuals() -> dict[str, set[int]]:
    df = pd.read_csv(DATA_FILE, usecols=["date", *NUM_COLS])
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    out: dict[str, set[int]] = {}
    for _, r in df.iterrows():
        out[r["date"]] = {int(r[c]) for c in NUM_COLS}
    return out


def parse_lstm_csv(path: Path) -> Iterable[tuple[str, int, int, set[int]]]:
    """Yield (key, hidden, window, set of 20 ints) per row."""
    with path.open() as f:
        reader = csv.DictReader(f)
        for row in reader:
            key = row.get("window", "").strip()
            if not key.startswith("h"):
                continue
            try:
                h_part, w_part = key.split("_")
                hidden = int(h_part[1:])
                window = int(w_part[1:])
            except (ValueError, IndexError):
                continue
            try:
                nums = {int(row[c]) for c in NUM_COLS if row.get(c)}
            except ValueError:
                continue
            if len(nums) == 20:
                yield key, hidden, window, nums


def collect() -> pd.DataFrame:
    actuals = load_actuals()
    rows = []
    for d in sorted(p.name for p in PRED_BASE.iterdir()
                    if p.is_dir() and p.name.startswith("2")):
        f = PRED_BASE / d / "lstm_predictions.csv"
        if not f.exists():
            continue
        if d not in actuals:
            continue
        truth = actuals[d]
        per_day: list[tuple[str, int, int, int]] = []
        for key, h, w, picks in parse_lstm_csv(f):
            hits = len(picks & truth)
            per_day.append((key, h, w, hits))
        if not per_day:
            continue
        max_hits = max(x[3] for x in per_day)
        for key, h, w, hits in per_day:
            rows.append({
                "date": d, "key": key, "hidden": h, "window": w,
                "hits": hits, "won_today": int(hits == max_hits),
            })
    return pd.DataFrame(rows)


def wilson_ci(p: float, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = (z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / denom
    return (centre - half, centre + half)


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (h, w), g in df.groupby(["hidden", "window"]):
        n = len(g)
        mean_hits = g["hits"].mean()
        # Per-draw, mean_hits/20 is hit rate; baseline 0.25.
        hit_rate = mean_hits / 20.0
        lo, hi = wilson_ci(hit_rate, n * 20)
        rows.append({
            "hidden": h, "window": w,
            "n_days": n,
            "mean_hits": round(mean_hits, 3),
            "hit_rate": round(hit_rate, 4),
            "ci_lo": round(lo, 4), "ci_hi": round(hi, 4),
            "ge9": int((g["hits"] >= 9).sum()),
            "ge10": int((g["hits"] >= 10).sum()),
            "ge11": int((g["hits"] >= 11).sum()),
            "ge12": int((g["hits"] >= 12).sum()),
            "won_days": int(g["won_today"].sum()),
            "max_hits": int(g["hits"].max()),
        })
    out = pd.DataFrame(rows).sort_values(
        ["mean_hits", "ge11", "won_days"], ascending=False).reset_index(drop=True)
    return out


def main() -> int:
    df = collect()
    if df.empty:
        print("No data")
        return 1
    df.to_csv(OUT_DIR / "existing_backtest.csv", index=False)
    summary = summarise(df)
    summary.to_csv(OUT_DIR / "existing_summary.csv", index=False)

    n_days = df["date"].nunique()
    print(f"\n=== E52 step 1: backtest of existing lstm_predictions.csv ===")
    print(f"Days covered: {n_days}  ({df['date'].min()} .. {df['date'].max()})")
    print(f"Random baseline mean_hits = 5.00 (25%)\n")

    print(f"Top 15 (h, w) by mean_hits:")
    print(summary.head(15).to_string(index=False))

    print(f"\nh1024_w5 detail:")
    h_target = summary.query("hidden == 1024 and window == 5")
    if not h_target.empty:
        print(h_target.to_string(index=False))
    else:
        print("  (not present)")

    # Per-day performance of h1024_w5 vs row max
    g = df.query("hidden == 1024 and window == 5").sort_values("date")
    if not g.empty:
        print(f"\nh1024_w5 per-day hits:")
        for _, r in g.iterrows():
            mark = "★" if r["won_today"] else " "
            print(f"  {r['date']} hits={r['hits']:2d} {mark}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
