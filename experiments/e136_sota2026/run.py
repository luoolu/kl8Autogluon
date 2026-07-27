#!/usr/bin/env python3
"""E136 — leak-free walk-forward evaluation of the 2026 SOTA architectures.

Same contract as E112/E135: for a target at position ``pos`` the model may only
see ``draws[:pos]``, enforced by literally slicing the history before training.
Each (model, window) config is trained from scratch at every target.

Outputs one ``.npz`` per config holding the 80-dim probability vector for every
target — graded by ``analyze.py`` and reused as a diversity bank by E137.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

EXP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EXP_DIR.parent.parent
RESULTS = EXP_DIR / "results"

sys.path.insert(0, str(PROJECT_ROOT / "Tools"))
sys.path.insert(0, str(EXP_DIR))

WINDOWS = [5, 10, 20, 40]
D_MODEL = 128
N_TARGETS = 50
MIN_CONTEXT = 1200
# Matches the LSTM/xLSTM families so the comparison is apples-to-apples (E58).
EPOCHS = 60
BATCH_SIZE = 64
BASE_LR = 3e-4
WEIGHT_DECAY = 1e-3


def predict_one(
    nums: np.ndarray, model_name: str, window: int, seed: int, device: torch.device
) -> np.ndarray:
    """Train ``model_name`` on ``nums`` (already sliced to strictly-past) and
    return the 80-dim probability vector for the next draw."""
    import models as M
    from predictor_utils import (
        TrainingConfig,
        nums_to_occupancy,
        scale_train_only,
        set_seed,
        train_with_early_stopping,
    )

    set_seed(seed)
    cfg = TrainingConfig(
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        base_lr=BASE_LR,
        weight_decay=WEIGHT_DECAY,
        grad_clip=1.0,
        val_fraction=0.15,
        patience=7,
        min_epochs=10,
        warmup_epochs=3,
    )

    occ = nums_to_occupancy(nums, n_pool=80)
    scaled = scale_train_only(occ, cfg.val_fraction)  # train-slice stats only (E115)

    X_list, y_list = [], []
    for i in range(len(scaled) - window):
        X_list.append(scaled[i : i + window])
        y_list.append(occ[i + window])
    X = torch.FloatTensor(np.array(X_list)).to(device)
    y = torch.FloatTensor(np.array(y_list)).to(device)

    model = M.build(
        model_name, n_in=scaled.shape[1], window=window, d_model=D_MODEL
    ).to(device)
    train_with_early_stopping(
        model,
        X,
        y,
        cfg=cfg,
        loss_fn=torch.nn.BCEWithLogitsLoss(),
        optimizer_factory=lambda p: torch.optim.AdamW(
            p, lr=cfg.base_lr, weight_decay=cfg.weight_decay
        ),
        device=device,
    )
    model.eval()
    with torch.no_grad():
        last = torch.FloatTensor(scaled[-window:]).unsqueeze(0).to(device)
        logits = model(last).cpu().numpy()[0]
    return 1.0 / (1.0 + np.exp(-logits))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    args = ap.parse_args()

    import models as M
    from lstm_predictor import load_kl8_numbers
    from predictor_utils import config_seed

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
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
                    "models": sorted(M.MODEL_REGISTRY),
                    "arxiv_ids": M.ARXIV_IDS,
                    "windows": WINDOWS,
                    "d_model": D_MODEL,
                },
                indent=2,
            )
        )

    jobs = [(m, w) for m in sorted(M.MODEL_REGISTRY) for w in WINDOWS]
    mine = [j for i, j in enumerate(jobs) if i % args.n_shards == args.shard]
    print(
        f"[shard {args.shard}] {len(mine)}/{len(jobs)} configs x {len(positions)} targets "
        f"GPU={os.environ.get('CUDA_VISIBLE_DEVICES', 'all')}",
        flush=True,
    )

    for n, (name, window) in enumerate(mine, 1):
        tag = f"{name}_w{window}"
        out = RESULTS / f"{tag}.npz"
        if out.exists():
            print(f"  [{n}/{len(mine)}] skip {tag}", flush=True)
            continue
        seed = config_seed(tag)
        probs = np.zeros((len(positions), 80), dtype=np.float32)
        t0 = time.time()
        try:
            for i, pos in enumerate(positions):
                probs[i] = predict_one(nums[:pos], name, window, seed, device)
        except Exception as exc:
            print(f"  [{n}/{len(mine)}] FAIL {tag}: {exc}", flush=True)
            (RESULTS / f"{tag}.failed").write_text(str(exc))
            continue
        np.savez_compressed(
            out,
            probs=probs,
            positions=np.array(positions),
            model=name,
            window=window,
            seed=seed,
        )
        print(f"  [{n}/{len(mine)}] {tag} done in {time.time() - t0:.0f}s", flush=True)
    print(f"[shard {args.shard}] complete", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
