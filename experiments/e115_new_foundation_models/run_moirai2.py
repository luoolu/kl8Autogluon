#!/usr/bin/env python3
"""E115 Moirai 2.0 adapter — MULTIVARIATE zero-shot forecast on KL8.

User (2026-07-06): keep researching the newest paperswithcode-era TS methods.
Moirai 2.0 (Salesforce, 2025-08) is the current GIFT-Eval #1-by-MASE class
model: decoder-only, quantile loss, multi-token prediction.  E112 tested the
older Moirai-MoE; this adapter runs the SAME no-leakage contract on the newer
model so results are directly comparable (issue-axis data, cf. E95).

Runs inside the existing isolated ``.venv_moirai`` (uni2ts 2.0.0 already ships
the ``moirai2`` module — no new venv needed).  Writes
``results/moirai2_scores.json`` with per-target 80-dim score vectors
(mean over the 9 quantile forecasts of the next step for each number-series).
"""

import json
import sys
import time
from pathlib import Path

import torch

E112_DIR = Path(__file__).resolve().parents[1] / "e112_foundation_models"
sys.path.insert(0, str(E112_DIR))
import data_io  # noqa: E402
import harness  # noqa: E402

from uni2ts.model.moirai2 import Moirai2Forecast, Moirai2Module  # noqa: E402

N_TARGETS = 100
MIN_CONTEXT = 400
CONTEXT_LEN = 512
REPO_ID = "Salesforce/moirai-2.0-R-small"
OUT = Path(__file__).resolve().parent / "results" / "moirai2_scores.json"


def main():
    n_targets = int(sys.argv[1]) if len(sys.argv) > 1 else N_TARGETS
    issues, draws = data_io.load_draws()
    plan = harness.walk_forward_plan(draws, n_targets, MIN_CONTEXT)
    print(f"draws={len(draws)} targets={len(plan)} ctx_len={CONTEXT_LEN}", flush=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    module = Moirai2Module.from_pretrained(REPO_ID)
    model = Moirai2Forecast(
        module=module,
        prediction_length=1,
        context_length=CONTEXT_LEN,
        target_dim=80,
        feat_dynamic_real_dim=0,
        past_feat_dynamic_real_dim=0,
    ).to(device)
    model.eval()

    scores_by_pos = {}
    t0 = time.time()
    for i, tgt in enumerate(plan):
        ctx = draws[: tgt.context_end]  # NO LEAKAGE (context_end == pos)
        mat = harness.build_onehot_matrix(ctx[-CONTEXT_LEN:])  # (L, 80)
        L = mat.shape[0]
        past_target = torch.tensor(mat, dtype=torch.float32, device=device).unsqueeze(0)
        past_observed = torch.ones(1, L, 80, dtype=torch.bool, device=device)
        past_is_pad = torch.zeros(1, L, dtype=torch.bool, device=device)
        with torch.no_grad():
            out = model(
                past_target=past_target,
                past_observed_target=past_observed,
                past_is_pad=past_is_pad,
            )
        arr = out.detach().cpu().numpy()
        # arr: quantile predictions; reduce to a per-number score by averaging
        # every axis except the trailing target_dim=80 one.
        arr = (
            arr.reshape(-1, arr.shape[-1])
            if arr.shape[-1] == 80
            else arr.reshape(arr.shape[0], -1)
        )
        scores = arr.mean(axis=0)
        if scores.shape[0] != 80:
            raise SystemExit(f"unexpected output shape {out.shape}")
        if i == 0:
            print(
                f"  out shape {tuple(out.shape)} -> scores {scores.shape}", flush=True
            )
        scores_by_pos[str(tgt.pos)] = scores.astype(float).tolist()
        if (i + 1) % 20 == 0:
            print(f"  {i + 1}/{len(plan)}  ({time.time() - t0:.0f}s)", flush=True)

    OUT.parent.mkdir(exist_ok=True)
    json.dump(
        {
            "model": "Moirai-2.0-R-small (multivariate)",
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
