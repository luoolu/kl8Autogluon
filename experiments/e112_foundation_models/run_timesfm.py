#!/usr/bin/env python3
"""E112 TimesFM 2.5 adapter — zero-shot decoder-only foundation model on KL8.

Isolated ``.venv_timesfm`` venv.  Same no-leakage contract & per-number 0/1
framing as run_tirex.py: 80 series, one-step point forecast → score → top-20.
Writes ``results/timesfm_scores.json``.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data_io  # noqa: E402
import harness  # noqa: E402

import timesfm  # noqa: E402

N_TARGETS = 100
MIN_CONTEXT = 400
CONTEXT_LEN = 1024
REPO_ID = "google/timesfm-2.5-200m-pytorch"
OUT = Path(__file__).resolve().parent / "results" / "timesfm_scores.json"


def main():
    issues, draws = data_io.load_draws()
    plan = harness.walk_forward_plan(draws, N_TARGETS, MIN_CONTEXT)
    print(f"draws={len(draws)} targets={len(plan)} ctx_len={CONTEXT_LEN}", flush=True)

    model = timesfm.TimesFM_2p5_200M_torch.from_pretrained(REPO_ID)
    model.compile(
        timesfm.ForecastConfig(
            max_context=CONTEXT_LEN,
            max_horizon=1,
            normalize_inputs=True,
            use_continuous_quantile_head=True,
            per_core_batch_size=80,
        )
    )

    scores_by_pos = {}
    t0 = time.time()
    for i, tgt in enumerate(plan):
        ctx = draws[: tgt.context_end]  # NO LEAKAGE
        mat = harness.build_onehot_matrix(ctx[-CONTEXT_LEN:])  # (L, 80)
        inputs = [mat[:, n].astype(np.float32) for n in range(80)]  # 80 × (L,)
        point, _q = model.forecast(horizon=1, inputs=inputs)
        scores = np.asarray(point, dtype=float).reshape(80, -1)[:, 0]
        scores_by_pos[str(tgt.pos)] = scores.tolist()
        if (i + 1) % 20 == 0:
            print(f"  {i + 1}/{len(plan)}  ({time.time() - t0:.0f}s)", flush=True)

    OUT.parent.mkdir(exist_ok=True)
    json.dump(
        {
            "model": "TimesFM-2.5-200M",
            "model_id": REPO_ID,
            "context_len": CONTEXT_LEN,
            "n_targets": len(plan),
            "scores_by_pos": scores_by_pos,
        },
        open(OUT, "w"),
    )
    print(f"wrote {OUT} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
