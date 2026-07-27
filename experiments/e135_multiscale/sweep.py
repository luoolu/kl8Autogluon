#!/usr/bin/env python3
"""E135 — multi-scale hidden-size sweep for the LSTM / xLSTM families.

User (2026-07-27): "lstm, xlstm 系列多尺度的 hidden size 注意充分测试实验".

Why this needs re-testing
-------------------------
``Tools/lstm_predictor.py`` carries the comment *"E57: removed 384-1024 (same
output, waste GPU time)"*.  That verdict was reached **before E103**, when both
families regressed the 20 *sorted positions* with MSE and therefore collapsed to
the order-statistic ladder ``E[k]≈k·81/21`` — a fixed set that genuinely was
identical across hidden sizes.  Since E103 the head is a per-number occupancy
(80-dim sigmoid + BCE), so the "same output" premise no longer holds and the
scale axis is unexplored.

Design contract (leakage structurally impossible)
-------------------------------------------------
Reuses the E112 harness: for a target at position ``pos`` the model may only see
``draws[:pos]``.  We literally slice ``nums[:pos]`` before training, so the
target row cannot enter either the training set or the inference window.

The seed-replicate control (the part that makes this honest)
------------------------------------------------------------
"Different hidden size produces a different pool" is worthless on its own —
re-seeding the *same* hidden size also produces a different pool.  So a control
arm trains ``N_CONTROL_SEEDS`` replicates at a fixed reference scale.  Scale only
counts as a real diversity axis if between-scale divergence exceeds
between-seed divergence at the same scale.

Output: one ``.npz`` per (family, scale, window, seed) holding the 80-dim
probability vector for every target position — enough for the accuracy verdict
(E135) and the fusion/complementarity study (E137) without retraining.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

EXP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EXP_DIR.parent.parent
RESULTS = EXP_DIR / "results"

# --- Scale grids -----------------------------------------------------------
# Deliberately spans a 64x range so a monotone scale effect (if any) is visible.
LSTM_HIDDEN = [16, 32, 64, 96, 128, 192, 256, 384, 512, 768, 1024]
# xLSTM embedding_dim must stay divisible by num_heads(4) and qkv_proj_blocksize(4).
XLSTM_EMB = [32, 64, 96, 128, 192, 256, 384, 512]
# Representative short / medium / long memory regimes.
WINDOWS = [5, 10, 20, 40]

# Seed-replicate control: reference scale trained under several seeds so that
# between-scale divergence can be compared against pure re-seeding noise.
CONTROL_LSTM_HIDDEN = 256
CONTROL_XLSTM_EMB = 128
CONTROL_WINDOW = 10
N_CONTROL_SEEDS = 5

N_TARGETS = 50
MIN_CONTEXT = 1200


def build_jobs() -> list[dict]:
    """Enumerate every (family, scale, window, seed) arm of the sweep."""
    jobs: list[dict] = []
    for h in LSTM_HIDDEN:
        for w in WINDOWS:
            jobs.append({"family": "lstm", "scale": h, "window": w, "seed_off": 0})
    for e in XLSTM_EMB:
        for w in WINDOWS:
            jobs.append({"family": "xlstm", "scale": e, "window": w, "seed_off": 0})
    # Control arm: extra seeds at the reference scale (seed_off 0 already above).
    for s in range(1, N_CONTROL_SEEDS):
        jobs.append(
            {
                "family": "lstm",
                "scale": CONTROL_LSTM_HIDDEN,
                "window": CONTROL_WINDOW,
                "seed_off": s,
            }
        )
        jobs.append(
            {
                "family": "xlstm",
                "scale": CONTROL_XLSTM_EMB,
                "window": CONTROL_WINDOW,
                "seed_off": s,
            }
        )
    return jobs


def job_tag(job: dict) -> str:
    return f"{job['family']}_s{job['scale']}_w{job['window']}_seed{job['seed_off']}"


def run_job(job: dict, nums: np.ndarray, positions: list[int]) -> dict:
    """Train one config once per target position and collect its 80-dim outputs."""
    # Imported lazily so CUDA_VISIBLE_DEVICES (set by the launcher) is honoured.
    sys.path.insert(0, str(PROJECT_ROOT / "Tools"))
    from predictor_utils import config_seed

    family, scale, window = job["family"], job["scale"], job["window"]
    label = f"{family}_h{scale}_w{window}"
    seed = config_seed(label, seed_offset=job["seed_off"])

    if family == "lstm":
        import lstm_predictor as mod

        def predict(hist):
            return mod._continuous_prediction(
                hist, window, scale, seed, mod.DEFAULT_TRAINING
            )
    else:
        import xlstm_predictor as mod

        def predict(hist):
            return mod._continuous_prediction(
                hist,
                window,
                scale,
                mod.NUM_BLOCKS,
                mod.NUM_HEADS,
                seed,
                mod.DEFAULT_TRAINING,
            )

    probs = np.zeros((len(positions), 80), dtype=np.float32)
    t0 = time.time()
    for i, pos in enumerate(positions):
        # THE leak-free line: strictly-past history only.
        probs[i] = predict(nums[:pos])
    return {"probs": probs, "seconds": time.time() - t0, "seed": seed}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    args = ap.parse_args()

    sys.path.insert(0, str(PROJECT_ROOT / "Tools"))
    from lstm_predictor import load_kl8_numbers

    nums, dates = load_kl8_numbers()
    total = len(nums)
    first = max(MIN_CONTEXT, total - N_TARGETS)
    positions = list(range(first, total))

    RESULTS.mkdir(parents=True, exist_ok=True)
    if args.shard == 0:
        (RESULTS / "plan.json").write_text(
            json.dumps(
                {
                    "n_draws": total,
                    "positions": positions,
                    "target_dates": [str(dates[p]) for p in positions],
                    "actuals": [sorted(int(v) for v in nums[p]) for p in positions],
                    "lstm_hidden": LSTM_HIDDEN,
                    "xlstm_emb": XLSTM_EMB,
                    "windows": WINDOWS,
                    "control": {
                        "lstm_scale": CONTROL_LSTM_HIDDEN,
                        "xlstm_scale": CONTROL_XLSTM_EMB,
                        "window": CONTROL_WINDOW,
                        "n_seeds": N_CONTROL_SEEDS,
                    },
                },
                indent=2,
            )
        )

    jobs = build_jobs()
    mine = [j for i, j in enumerate(jobs) if i % args.n_shards == args.shard]
    print(
        f"[shard {args.shard}/{args.n_shards}] {len(mine)}/{len(jobs)} jobs, "
        f"{len(positions)} targets, GPU={os.environ.get('CUDA_VISIBLE_DEVICES', 'all')}",
        flush=True,
    )

    for n, job in enumerate(mine, 1):
        out = RESULTS / f"{job_tag(job)}.npz"
        if out.exists():
            print(f"  [{n}/{len(mine)}] skip {job_tag(job)} (done)", flush=True)
            continue
        try:
            res = run_job(job, nums, positions)
        except Exception as exc:  # a scale may OOM or hit a config constraint
            print(f"  [{n}/{len(mine)}] FAIL {job_tag(job)}: {exc}", flush=True)
            (RESULTS / f"{job_tag(job)}.failed").write_text(str(exc))
            continue
        np.savez_compressed(
            out,
            probs=res["probs"],
            positions=np.array(positions),
            family=job["family"],
            scale=job["scale"],
            window=job["window"],
            seed_off=job["seed_off"],
            seed=res["seed"],
        )
        print(
            f"  [{n}/{len(mine)}] {job_tag(job)} done in {res['seconds']:.0f}s",
            flush=True,
        )
    print(f"[shard {args.shard}] complete", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
