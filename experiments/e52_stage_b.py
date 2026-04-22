"""E52 stage B: refinement around Stage A tail leaders.

Stage A finding: only 3 of 16 (h, w) configs ever hit ≥10 (each on a single
different day). h1024_w5 and h1024_w10 tied for tail-leader.

Stage B objectives (focused, ~1-2h budget):
  1. Multi-seed for top-2 anchors to estimate seed variance and test if
     averaging seeds produces more ≥10 days.
  2. One-knob refinements around (1024, 5): n_layers ∈ {1, 3}, dropout
     ∈ {0.1, 0.3}, lr ∈ {5e-5, 2e-4}, epochs ∈ {60, 80}.
  3. Window expansion around h=1024: w ∈ {4, 6, 8, 12, 15}.

Output: experiments/e52_results/sweep_stage_b.csv + summary.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from experiments.e52_lstm_sweep import (
    Config, OUT_DIR, load_history, summarise, walk_forward,
)


def stage_b_configs() -> list[Config]:
    cfgs: list[Config] = []

    # Group 1: multi-seed of the top-2 tail leaders (handled via --seeds in main)
    # We still emit the configs; the seed loop multiplies them.
    cfgs.append(Config(hidden=1024, window=5))
    cfgs.append(Config(hidden=1024, window=10))
    cfgs.append(Config(hidden=2048, window=3))

    # Group 2: one-knob refinements around (1024, 5)
    cfgs.append(Config(hidden=1024, window=5, n_layers=1))
    cfgs.append(Config(hidden=1024, window=5, n_layers=3))
    cfgs.append(Config(hidden=1024, window=5, dropout=0.1))
    cfgs.append(Config(hidden=1024, window=5, dropout=0.3))
    cfgs.append(Config(hidden=1024, window=5, lr=5e-5))
    cfgs.append(Config(hidden=1024, window=5, lr=2e-4))
    cfgs.append(Config(hidden=1024, window=5, epochs=60))
    cfgs.append(Config(hidden=1024, window=5, epochs=80))

    # Group 3: same one-knob refinements around (1024, 10)
    cfgs.append(Config(hidden=1024, window=10, n_layers=1))
    cfgs.append(Config(hidden=1024, window=10, n_layers=3))
    cfgs.append(Config(hidden=1024, window=10, dropout=0.1))
    cfgs.append(Config(hidden=1024, window=10, dropout=0.3))
    cfgs.append(Config(hidden=1024, window=10, lr=5e-5))
    cfgs.append(Config(hidden=1024, window=10, lr=2e-4))
    cfgs.append(Config(hidden=1024, window=10, epochs=60))
    cfgs.append(Config(hidden=1024, window=10, epochs=80))

    # Group 4: window expansion around h=1024
    for w in (4, 6, 8, 12, 15):
        cfgs.append(Config(hidden=1024, window=w))

    # De-duplicate (Config is frozen + dataclass, hashable)
    return list(dict.fromkeys(cfgs))


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--days", type=int, default=60)
    p.add_argument("--seeds", type=int, default=1,
                   help="Random seeds per config (start with 1; multi-seed validation is a separate step).")
    args = p.parse_args()

    nums, dates = load_history()
    target_indices = list(range(len(dates) - args.days, len(dates)))
    cfgs = stage_b_configs()
    seeds = list(range(42, 42 + args.seeds))
    print(f"Stage B configs: {len(cfgs)}  Seeds per config: {args.seeds}")
    print(f"Target window: {dates[target_indices[0]]} .. {dates[target_indices[-1]]}")
    print(f"Total trains: {len(cfgs) * args.days * args.seeds}")

    df = walk_forward(nums, dates, target_indices, cfgs, seeds)
    raw = OUT_DIR / "sweep_stage_b.csv"
    df.to_csv(raw, index=False)
    print(f"\nSaved raw: {raw}")

    summary = summarise(df)
    sp = OUT_DIR / "sweep_stage_b_summary.csv"
    summary.to_csv(sp, index=False)
    print(f"Saved summary: {sp}\n")
    cols = ["key", "hidden", "window", "n_layers", "dropout", "lr", "epochs",
            "n_days", "ge9", "ge10", "ge11", "ge12", "max_hits", "mean_hits",
            "wilson_lo", "wilson_hi"]
    print(summary[cols].head(25).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
