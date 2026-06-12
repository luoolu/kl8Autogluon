#!/usr/bin/env python3
"""E112 TiRex adapter — zero-shot xLSTM foundation model on KL8 per-number series.

Runs in the isolated ``.venv_tirex`` venv.  Strict no-leakage: for each target at
position ``t`` the model sees only ``draws[:t]`` (the last CONTEXT_LEN draws of it).
Each of the 80 numbers is a 0/1 occupancy series; TiRex forecasts one step and the
per-series mean forecast is the score (higher → more likely drawn next).  Writes
``results/tirex_scores.json`` consumed by analyze.py (production venv).
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data_io  # noqa: E402
import harness  # noqa: E402

from tirex import load_model  # noqa: E402

N_TARGETS = 100
MIN_CONTEXT = 400
CONTEXT_LEN = 1024  # recent history fed to the FM
MODEL_ID = "NX-AI/TiRex"
OUT = Path(__file__).resolve().parent / "results" / "tirex_scores.json"


def main():
    issues, draws = data_io.load_draws()
    plan = harness.walk_forward_plan(draws, N_TARGETS, MIN_CONTEXT)
    print(f"draws={len(draws)} targets={len(plan)} ctx_len={CONTEXT_LEN}", flush=True)

    model = load_model(MODEL_ID)
    scores_by_pos = {}
    t0 = time.time()
    for i, tgt in enumerate(plan):
        ctx = draws[: tgt.context_end]  # NO LEAKAGE: strictly before target row
        mat = harness.build_onehot_matrix(ctx[-CONTEXT_LEN:])  # (L, 80)
        series = torch.tensor(mat.T, dtype=torch.float32)  # (80, L) batch of 80
        with torch.no_grad():
            _q, mean = model.forecast(context=series, prediction_length=1)
        scores = np.asarray(mean.detach().cpu(), dtype=float).reshape(-1)
        assert scores.shape[0] == 80, scores.shape
        scores_by_pos[str(tgt.pos)] = scores.tolist()
        if (i + 1) % 20 == 0:
            print(f"  {i + 1}/{len(plan)}  ({time.time() - t0:.0f}s)", flush=True)

    OUT.parent.mkdir(exist_ok=True)
    json.dump(
        {
            "model": "TiRex",
            "model_id": MODEL_ID,
            "context_len": CONTEXT_LEN,
            "n_targets": len(plan),
            "scores_by_pos": scores_by_pos,
        },
        open(OUT, "w"),
    )
    print(f"wrote {OUT} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
