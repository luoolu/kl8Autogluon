#!/usr/bin/env python3
"""E112 Moirai-MoE adapter — MULTIVARIATE zero-shot forecast on KL8.

Isolated ``.venv_moirai`` venv.  Unlike TiRex/TimesFM (per-number univariate),
this feeds all 80 number-series JOINTLY as one 80-dim target so Moirai's
any-variate attention can, in principle, exploit cross-number structure (the
"exactly 20 of 80" sampling constraint) — the one mechanism E100-E111 did not
directly test with a foundation model.  Same no-leakage contract: context is
draws[:t] only.  Per-number score = mean over forecast samples.  Writes
``results/moirai_scores.json``.
"""

import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data_io  # noqa: E402
import harness  # noqa: E402

from uni2ts.model.moirai_moe import MoiraiMoEForecast, MoiraiMoEModule  # noqa: E402

N_TARGETS = 100
MIN_CONTEXT = 400
CONTEXT_LEN = 512
NUM_SAMPLES = 100
REPO_ID = "Salesforce/moirai-moe-1.0-R-small"
OUT = Path(__file__).resolve().parent / "results" / "moirai_scores.json"


def main():
    issues, draws = data_io.load_draws()
    plan = harness.walk_forward_plan(draws, N_TARGETS, MIN_CONTEXT)
    print(f"draws={len(draws)} targets={len(plan)} ctx_len={CONTEXT_LEN}", flush=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    module = MoiraiMoEModule.from_pretrained(REPO_ID)
    model = MoiraiMoEForecast(
        module=module,
        prediction_length=1,
        context_length=CONTEXT_LEN,
        target_dim=80,
        feat_dynamic_real_dim=0,
        past_feat_dynamic_real_dim=0,
        patch_size=16,
        num_samples=NUM_SAMPLES,
    ).to(device)
    model.eval()

    scores_by_pos = {}
    t0 = time.time()
    for i, tgt in enumerate(plan):
        ctx = draws[: tgt.context_end]  # NO LEAKAGE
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
            )  # (1, sample, 1, 80)
        samp = out.detach().cpu().numpy()
        scores = samp.reshape(samp.shape[1], -1).mean(
            axis=0
        )  # mean over samples -> (80,)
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
            "model": "Moirai-MoE-small (multivariate)",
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
