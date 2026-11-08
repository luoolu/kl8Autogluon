"""E154: rolling replay of the new paperswithcode arms on the last N KL8 draws.

For each target draw t only rows < t are visible. Writes raw per-draw scores to
results/scores.npz (no hit computation here; see analyze.py).
"""

from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import fm_models as fm  # noqa: E402

N_DRAWS = 150
CUTOFF = "2026-11-08"  # data through 2026297
KGO_REFIT_EVERY = 30
OUT = HERE / "results" / "scores.npz"


def load():
    spec = importlib.util.spec_from_file_location(
        "tf3", ROOT / "Tools" / "timesfm3_predictor.py"
    )
    tf = importlib.util.module_from_spec(spec)
    sys.modules["tf3"] = tf
    spec.loader.exec_module(tf)
    binary, _d, issues = tf.load_kl8_binary_matrix_with_issues(cutoff_date=CUTOFF)
    return binary.astype(np.float32), issues


def main() -> int:
    binary, issues = load()
    T = len(binary)
    targets = list(range(T - N_DRAWS, T))
    arms = [
        "timestral_uni",
        "timestral_mv",
        "pathfm_uni",
        "pathfm_mv_mean",
        "pathfm_mv_joint",
        "kgo_mv",
    ]
    scores = {a: np.zeros((N_DRAWS, 80), np.float32) for a in arms}
    tsl, pfm, kgo = fm.Timestral("cuda"), fm.PathFM("cuda"), fm.KGO("cuda")
    t0 = time.time()
    for i, t in enumerate(targets):
        hist = binary[:t]  # strictly before the target draw
        seed = 20261108 + t
        scores["timestral_uni"][i] = tsl.uni(hist)
        scores["timestral_mv"][i] = tsl.mv(hist)
        scores["pathfm_uni"][i] = pfm.uni(hist, seed)
        scores["pathfm_mv_mean"][i], scores["pathfm_mv_joint"][i] = pfm.mv(hist, seed)
        if i % KGO_REFIT_EVERY == 0:
            kgo.fit(hist, seed)
        scores["kgo_mv"][i] = kgo.predict(hist, seed)
        print(
            f"{i + 1}/{N_DRAWS} issue {issues[t]} {time.time() - t0:.0f}s", flush=True
        )
    np.savez_compressed(
        OUT,
        targets=np.array(targets),
        issues=np.array([issues[t] for t in targets]),
        truth=binary[targets],
        prev=binary[[t - 1 for t in targets]],
        **scores,
    )
    (HERE / "results" / "run_meta.json").write_text(
        json.dumps(
            {
                "n_draws": N_DRAWS,
                "first_issue": int(issues[targets[0]]),
                "last_issue": int(issues[targets[-1]]),
                "context": fm.CONTEXT,
                "pathfm_samples": fm.PATHFM_SAMPLES,
                "kgo_cfg": fm.KGO_CFG,
                "kgo_steps": fm.KGO_STEPS,
                "kgo_refit_every": KGO_REFIT_EVERY,
                "seconds": round(time.time() - t0),
            },
            indent=1,
        )
        + "\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
