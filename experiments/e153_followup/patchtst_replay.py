"""E153: replay the fixed NF PatchTST_Bernoulli (exact probability, 1000 steps)
on the last N draws, context strictly before each draw. Null: top-20 hits 5.0,
previous-draw overlap 5.0, score sum ~20."""

import importlib.util
import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
N = int(sys.argv[1]) if len(sys.argv) > 1 else 100
spec = importlib.util.spec_from_file_location(
    "nfp", ROOT / "Tools/neural_forecast_predictor.py"
)
nfp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(nfp)
binary, _d, _issues = nfp.load_kl8_binary_matrix_with_issues(cutoff_date="2026-11-08")
rows = []
for t in range(len(binary) - N, len(binary)):
    scores = nfp.fit_predict_neural_forecast(
        binary[:t], time_index=list(range(t)), max_steps=100
    )
    s = np.array([scores["PatchTST_Bernoulli"][n] for n in range(1, 81)])
    top = np.argsort(-s, kind="stable")[:20]
    rows.append(
        [int(binary[t][top].sum()), int(binary[t - 1][top].sum()), float(s.sum())]
    )
    print(t, rows[-1], flush=True)
a = np.array(rows, float)
se = lambda x: x.std(ddof=1) / np.sqrt(len(x))  # noqa: E731
res = {
    "n_draws": N,
    "hits_top20": round(a[:, 0].mean(), 3),
    "hits_z": round((a[:, 0].mean() - 5) / se(a[:, 0]), 2),
    "prev_overlap": round(a[:, 1].mean(), 3),
    "overlap_z": round((a[:, 1].mean() - 5) / se(a[:, 1]), 2),
    "score_sum_mean": round(a[:, 2].mean(), 3),
    "score_sum_min": round(a[:, 2].min(), 3),
    "score_sum_max": round(a[:, 2].max(), 3),
}
print(json.dumps(res, indent=1))
(ROOT / "experiments/e153_followup/results/patchtst_replay.json").write_text(
    json.dumps(res, indent=1)
)
