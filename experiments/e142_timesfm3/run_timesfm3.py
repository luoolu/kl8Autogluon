#!/usr/bin/env python3
"""E142 — TimesFM 3.0 on KL8, no-leakage walk-forward (zero-shot + LoRA fine-tuned).

E112 tested TimesFM **2.5** (zero-shot, univariate) and found it below the 0.25
i.i.d. floor.  TimesFM 3.0 adds two axes that were untestable then:

  * **native multivariate** decoding — all 80 number-series jointly, so the model
    can in principle see the "exactly 20 of 80" constraint;
  * **fine-tuning** — LoRA adaptation on KL8's own history.

Four variants are evaluated on the same targets so each new axis has a control:
``zeroshot_uni`` / ``ft_uni`` / ``zeroshot_mv`` / ``ft_mv``.

Leakage contract
----------------
:func:`harness.walk_forward_plan` guarantees ``context_end == pos``, so a target's
own draw can never enter its context.  The LoRA adapter is trained **once** on
``draws[:plan[0].context_end]`` — strictly before the *first* target — so it is
leakage-free for all N targets simultaneously (a per-target refit would be
equivalent but N× the cost).

Runs in the production ``.venv`` (timesfm 3.0.1 is installed there), unlike
E112's isolated per-model venvs.  Writes ``results/<variant>_scores.json``.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path


HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "experiments" / "e112_foundation_models"))

import data_io  # noqa: E402
import harness  # noqa: E402

# The experiment deliberately exercises the *production* code path, so a green
# E142 verdict is a statement about what actually ships.
from Tools.timesfm3_predictor import (  # noqa: E402
    build_context_matrix,
    finetune_lora,
    forecast_scores,
    grad_decode_fn,
    load_forecaster,
)

N_TARGETS = 100
MIN_CONTEXT = 400
CONTEXT_LEN = 1024
FT_SAMPLES = 2048
FT_EPOCHS = 2
RESULTS = HERE / "results"

VARIANTS = ("zeroshot_uni", "zeroshot_mv", "ft_uni", "ft_mv")


def _score_pass(module, decode, mat, plan, device, *, multivariate: bool) -> dict:
    """Walk the plan, scoring every target from its exclusive context."""
    out: dict[str, list[float]] = {}
    t0 = time.time()
    for i, tgt in enumerate(plan):
        ctx = build_context_matrix(mat[: tgt.context_end], CONTEXT_LEN)  # NO LEAKAGE
        scores = forecast_scores(
            module, decode, ctx, multivariate=multivariate, device=device
        )
        out[str(tgt.pos)] = [scores[n] for n in range(1, 81)]
        if (i + 1) % 20 == 0:
            print(f"    {i + 1}/{len(plan)}  ({time.time() - t0:.0f}s)", flush=True)
    return out


def _dump(name: str, scores_by_pos: dict, plan, extra: dict) -> None:
    RESULTS.mkdir(exist_ok=True)
    payload = {
        "model": f"TimesFM-3.0-{name}",
        "model_id": "google/timesfm-3.0-pytorch",
        "context_len": CONTEXT_LEN,
        "n_targets": len(plan),
        "scores_by_pos": scores_by_pos,
        **extra,
    }
    path = RESULTS / f"{name}_scores.json"
    json.dump(payload, open(path, "w"))
    print(f"  wrote {path}", flush=True)


def main() -> int:
    issues, draws = data_io.load_draws()
    plan = harness.walk_forward_plan(draws, N_TARGETS, MIN_CONTEXT)
    if not plan:
        print("no targets — not enough history")
        return 1
    mat = harness.build_onehot_matrix(draws)  # (T, 80) — sliced per target
    ft_cutoff = plan[0].context_end
    print(
        f"draws={len(draws)} targets={len(plan)} "
        f"issues {issues[plan[0].pos]}–{issues[plan[-1].pos]} ctx={CONTEXT_LEN}",
        flush=True,
    )
    print(
        f"LoRA train region: draws[:{ft_cutoff}] "
        f"(≤ issue {issues[ft_cutoff - 1]}, strictly before every target)",
        flush=True,
    )

    forecaster = load_forecaster()
    module = forecaster.model
    decode = grad_decode_fn(type(module))
    device = str(next(module.parameters()).device)
    print(f"loaded on {device}", flush=True)

    # Zero-shot first — get_peft_model mutates the module in place.
    print("\n[1/4] zero-shot univariate", flush=True)
    _dump(
        "zeroshot_uni",
        _score_pass(module, decode, mat, plan, device, multivariate=False),
        plan,
        {},
    )
    print("\n[2/4] zero-shot multivariate (80 variates jointly)", flush=True)
    _dump(
        "zeroshot_mv",
        _score_pass(module, decode, mat, plan, device, multivariate=True),
        plan,
        {},
    )

    print(
        f"\n[3/4] LoRA fine-tune on {ft_cutoff} draws "
        f"({FT_SAMPLES} windows × {FT_EPOCHS} epochs)",
        flush=True,
    )
    lora_model = finetune_lora(
        module,
        decode,
        mat[:ft_cutoff],
        context_len=CONTEXT_LEN,
        n_samples=FT_SAMPLES,
        epochs=FT_EPOCHS,
        device=device,
    )
    base = lora_model.base_model.model
    ft_meta = {
        "ft_train_draws": int(ft_cutoff),
        "ft_train_last_issue": int(issues[ft_cutoff - 1]),
    }

    print("\n[3/4] fine-tuned univariate", flush=True)
    _dump(
        "ft_uni",
        _score_pass(base, decode, mat, plan, device, multivariate=False),
        plan,
        ft_meta,
    )
    print("\n[4/4] fine-tuned multivariate", flush=True)
    _dump(
        "ft_mv",
        _score_pass(base, decode, mat, plan, device, multivariate=True),
        plan,
        ft_meta,
    )

    print("\nall variants written — run analyze.py for the pre-registered verdict")
    return 0


if __name__ == "__main__":
    sys.exit(main())
