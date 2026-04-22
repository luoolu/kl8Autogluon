"""E52 stage C: multi-seed validation of top-5 LSTM candidates.

Stage B found:
  - h1024_w5_lr=5e-5 → 2 ge10 days in 60 (vs baseline 1)
  - h1024_w10_dropout=0.1 → 1 ge11 day in 60 (unique)
  - Ensemble-4 → 5 ge10 days in 60 (seed=42 single-run)

Question: is any of this robust across seeds, or seed=42 lucky?

Run 5 configs × 60 days × seeds {43, 44, 45} → 900 new trains (~2-3h).
Combined with seed=42 from Stage A/B, we get 4 seeds per config.

Output: experiments/e52_results/sweep_stage_c.csv + summary.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from experiments.e52_lstm_sweep import (
    Config, OUT_DIR, load_history, summarise, walk_forward,
)


def stage_c_configs() -> list[Config]:
    return [
        Config(hidden=1024, window=5),                      # production baseline
        Config(hidden=1024, window=5, lr=5e-5),             # Stage B ge10=2 candidate
        Config(hidden=1024, window=10),                     # Stage A co-leader
        Config(hidden=1024, window=10, dropout=0.1),        # Stage B ge11=1 candidate
        Config(hidden=2048, window=3),                      # Stage A third leader
    ]


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--days", type=int, default=60)
    p.add_argument("--seeds", type=int, nargs="+", default=[43, 44, 45])
    args = p.parse_args()

    nums, dates = load_history()
    target_indices = list(range(len(dates) - args.days, len(dates)))
    cfgs = stage_c_configs()

    print(f"Stage C configs: {len(cfgs)}")
    print(f"Seeds: {args.seeds} ({len(args.seeds)} per config)")
    print(f"Target window: {dates[target_indices[0]]} .. {dates[target_indices[-1]]}")
    print(f"Total trains: {len(cfgs) * args.days * len(args.seeds)}")

    df = walk_forward(nums, dates, target_indices, cfgs, args.seeds)
    raw = OUT_DIR / "sweep_stage_c.csv"
    df.to_csv(raw, index=False)
    print(f"\nSaved raw: {raw}")

    summary = summarise(df)
    sp = OUT_DIR / "sweep_stage_c_summary.csv"
    summary.to_csv(sp, index=False)
    print(f"Saved summary: {sp}\n")
    cols = ["key", "hidden", "window", "n_layers", "dropout", "lr", "epochs",
            "n_days", "ge9", "ge10", "ge11", "ge12", "max_hits", "mean_hits"]
    print(summary[cols].to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
