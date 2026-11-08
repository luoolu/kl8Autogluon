"""E153: TimesFM3 zero-shot (uni / mv, quantile-mean score) — does top-20 echo
or avoid the previous draw? Random overlap = 5.0/20. 150 draws, context strictly
before each target draw. Also records top-20 hits (null 5.0)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / "results" / "timesfm3_echo.json"
N_DRAWS = 150
CUTOFF = "2026-11-08"


def main() -> int:
    spec = importlib.util.spec_from_file_location(
        "tf3", ROOT / "Tools" / "timesfm3_predictor.py"
    )
    tf = importlib.util.module_from_spec(spec)
    sys.modules["tf3"] = tf
    spec.loader.exec_module(tf)
    binary, _d, issues = tf.load_kl8_binary_matrix_with_issues(cutoff_date=CUTOFF)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    module = tf.load_forecaster(device=dev).model
    module.eval()
    decode = tf.grad_decode_fn(type(module))
    rows: dict[str, list] = {"uni": [], "mv": []}
    for t in range(len(binary) - N_DRAWS, len(binary)):
        ctx = torch.from_numpy(tf.build_context_matrix(binary[:t], 1024)).to(dev)
        truth, prev = binary[t].astype(bool), binary[t - 1].astype(bool)
        with torch.no_grad():
            uni = torch.cat(
                [
                    decode(module, target=ctx[i : i + 32].unsqueeze(1), horizon=1)
                    for i in range(0, 80, 32)
                ],
                dim=0,
            )
            mv = decode(module, target=ctx.unsqueeze(0), horizon=1)
        for name, logits in (("uni", uni), ("mv", mv)):
            s = np.asarray(tf.quantile_mean_scores(logits), dtype=float).reshape(-1)[
                :80
            ]
            top = np.argsort(-s, kind="stable")[:20]
            rows[name].append(
                [
                    int(truth[top].sum()),
                    int(prev[top].sum()),
                    float(s.sum()),
                    float(s[prev].mean() - s[~prev].mean()),
                ]
            )
    res = {"n_draws": N_DRAWS, "last_issue": int(issues[-1])}
    for k, v in rows.items():
        a = np.asarray(v, dtype=float)
        se = lambda x: x.std(ddof=1) / np.sqrt(len(x))  # noqa: E731
        res[k] = {
            "hits_top20": round(a[:, 0].mean(), 3),
            "hits_z": round((a[:, 0].mean() - 5) / se(a[:, 0]), 2),
            "prev_overlap_top20": round(a[:, 1].mean(), 3),
            "overlap_z": round((a[:, 1].mean() - 5) / se(a[:, 1]), 2),
            "overlap_le1_share": round(float((a[:, 1] <= 1).mean()), 3),
            "score_sum": round(a[:, 2].mean(), 3),
            "score_gap_prev_minus_rest": round(a[:, 3].mean(), 4),
        }
    OUT.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
