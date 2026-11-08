"""E153: is Sparse NPTS ranking signal or the fixed RNG? AutoGluon's NPTS calls
np.random.seed(123) before every series, so all 80 series reuse the same sample
indices. Re-run with other seeds and compare rankings."""

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, "Tools")
import sparse_stat_predictor as sp  # noqa: E402

_real_seed = np.random.seed
SEED = {"v": 123}


def _patched(_s=None):
    _real_seed(SEED["v"])


binary, _dates, issues = sp.load_kl8_binary_matrix_with_issues(
    data_path=Path("Data/kl8_data.csv"), cutoff_date="2026-11-08"
)
sp.SPARSE_MODELS = tuple(
    (a, b, {**c, "n_jobs": 1, "num_samples": int(sys.argv[1])})
    for a, b, c in sp.SPARSE_MODELS
    if b == "NPTS"
)  # in-process so the seed patch applies
out = {}
np.random.seed = _patched
try:
    for seed in (123, 1, 2, 3):
        import time

        t0 = time.time()
        SEED["v"] = seed
        with tempfile.TemporaryDirectory() as d:
            out[seed] = sp.fit_predict_sparse(binary, issues, work_dir=Path(d))
            print(seed, round(time.time() - t0, 1), flush=True)
finally:
    np.random.seed = _real_seed
res = {}
for m in out[123]:
    v = {s: np.array([out[s][m][n] for n in range(1, 81)]) for s in out}
    top = {s: set(np.argsort(-v[s])[:20]) for s in v}
    res[m] = {
        "spearman_vs_seed123": [
            round(spearmanr(v[123], v[s])[0], 3) for s in (1, 2, 3)
        ],
        "top20_overlap_vs_seed123": [len(top[123] & top[s]) for s in (1, 2, 3)],
        "score_sd": round(float(v[123].std()), 5),
    }
print(json.dumps(res, indent=1))
Path(
    "experiments/e153_followup/results/npts_seed_probe_ns" + sys.argv[1] + ".json"
).write_text(json.dumps(res, indent=1))
