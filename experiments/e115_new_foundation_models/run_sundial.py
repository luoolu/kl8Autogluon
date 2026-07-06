#!/usr/bin/env python3
"""E115 Sundial adapter — generative zero-shot forecast on KL8.

Sundial (THUML, 2025) is a flow-matching *generative* time-series foundation
model (thuml/sundial-base-128m on HuggingFace) — it produces raw samples of
the next value rather than quantiles, which is exactly the right shape for a
0/1 Bernoulli target: the sample mean IS the model's event probability.

Same no-leakage contract as E112 (issue-axis draws, walk-forward, context
strictly before target).  Univariate model → the 80 number-series are pushed
through as one batch per target.  Writes ``results/sundial_scores.json``.
"""

import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

E112_DIR = Path(__file__).resolve().parents[1] / "e112_foundation_models"
sys.path.insert(0, str(E112_DIR))
import data_io  # noqa: E402
import harness  # noqa: E402

N_TARGETS = 100
MIN_CONTEXT = 400
CONTEXT_LEN = 512
NUM_SAMPLES = 20
REPO_ID = "thuml/sundial-base-128m"
OUT = Path(__file__).resolve().parent / "results" / "sundial_scores.json"


def main():
    n_targets = int(sys.argv[1]) if len(sys.argv) > 1 else N_TARGETS
    issues, draws = data_io.load_draws()
    plan = harness.walk_forward_plan(draws, n_targets, MIN_CONTEXT)
    print(f"draws={len(draws)} targets={len(plan)} ctx_len={CONTEXT_LEN}", flush=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(REPO_ID, trust_remote_code=True)
    model = model.to(device)
    model.eval()

    scores_by_pos = {}
    t0 = time.time()
    for i, tgt in enumerate(plan):
        ctx = draws[: tgt.context_end]  # NO LEAKAGE (context_end == pos)
        mat = harness.build_onehot_matrix(ctx[-CONTEXT_LEN:])  # (L, 80)
        batch = torch.tensor(mat.T, dtype=torch.float32, device=device)  # (80, L)
        with torch.no_grad():
            out = model.generate(
                batch, max_new_tokens=1, num_samples=NUM_SAMPLES
            )  # (80, num_samples, 1)
        arr = out.detach().cpu().numpy().reshape(80, -1)
        scores = arr.mean(axis=1)  # sample mean = event probability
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
            "model": f"Sundial-base-128m (univariate x80, {NUM_SAMPLES} samples)",
            "model_id": REPO_ID,
            "context_len": CONTEXT_LEN,
            "num_samples": NUM_SAMPLES,
            "n_targets": len(plan),
            "scores_by_pos": scores_by_pos,
        },
        open(OUT, "w"),
    )
    print(f"wrote {OUT} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
