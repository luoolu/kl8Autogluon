"""E152: re-test TimesFM 3.0 zero-shot with the corrected score.

E142 ranked numbers by the median head (about 0 on this data). This replays the
last 150 draws with context strictly before each draw, scoring both ways, and
compares top-20 and top-10 hits with the exact null (5.0 and 2.5).
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
OUT = HERE / "results" / "timesfm3_recheck.json"
N_DRAWS = 150
CUTOFF = "2026-11-06"


def main() -> int:
    spec = importlib.util.spec_from_file_location(
        "timesfm3_predictor", ROOT / "Tools" / "timesfm3_predictor.py"
    )
    tf = importlib.util.module_from_spec(spec)
    sys.modules["timesfm3_predictor"] = tf
    spec.loader.exec_module(tf)
    binary, _dates, issues = tf.load_kl8_binary_matrix_with_issues(cutoff_date=CUTOFF)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    module = tf.load_forecaster(device=dev).model
    module.eval()
    decode = tf.grad_decode_fn(type(module))
    ctx_len = 1024
    rows = {"uni_qmean": [], "uni_median": [], "mv_qmean": [], "mv_median": []}
    for t in range(len(binary) - N_DRAWS, len(binary)):
        ctx = torch.from_numpy(
            np.ascontiguousarray(tf.build_context_matrix(binary[:t], ctx_len))
        ).to(dev)
        truth = binary[t].astype(bool)
        with torch.no_grad():
            parts = [
                decode(module, target=ctx[i : i + 32].unsqueeze(1), horizon=1)
                for i in range(0, 80, 32)
            ]
            uni = torch.cat(parts, dim=0)[..., 0, :].float().reshape(80, -1)
            mv = decode(module, target=ctx.unsqueeze(0), horizon=1)[..., 0, :]
            mv = mv.float().reshape(80, -1)
        for name, q in (("uni", uni), ("mv", mv)):
            s = q.clamp(0, 1).sort(dim=-1).values
            for kind, score in (
                ("qmean", s.mean(-1)),
                ("median", q[:, q.shape[1] // 2]),
            ):
                order = np.argsort(-score.cpu().numpy(), kind="stable")
                rows[f"{name}_{kind}"].append(
                    [int(truth[order[:20]].sum()), int(truth[order[:10]].sum())]
                )
    res = {"n_draws": N_DRAWS, "last_issue": int(issues[-1])}
    for k, v in rows.items():
        a = np.asarray(v, dtype=float)
        res[k] = {
            "top20_mean": round(float(a[:, 0].mean()), 4),
            "top20_z": round(
                float((a[:, 0].mean() - 5.0) / (a[:, 0].std(ddof=1) / np.sqrt(len(a)))),
                3,
            ),
            "top10_mean": round(float(a[:, 1].mean()), 4),
            "top10_z": round(
                float((a[:, 1].mean() - 2.5) / (a[:, 1].std(ddof=1) / np.sqrt(len(a)))),
                3,
            ),
        }
    OUT.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
