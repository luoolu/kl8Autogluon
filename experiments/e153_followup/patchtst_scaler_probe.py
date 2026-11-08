"""E153: is PatchTST's anti-echo (2.14/20 overlap with the previous draw vs 5.0;
real consecutive draws overlap 4.99) caused by per-window standard scaling?
Fit PatchTST alone with scaler 'standard' vs 'identity' at 6 cutoffs; report the
probability gap between last-draw numbers and the rest (correct: ~0)."""

import importlib.util
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    "nfp", ROOT / "Tools/neural_forecast_predictor.py"
)
nfp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(nfp)
from neuralforecast import NeuralForecast  # noqa: E402
from neuralforecast.models import PatchTST  # noqa: E402

binary, _d, _i = nfp.load_kl8_binary_matrix_with_issues(cutoff_date="2026-11-08")
res = {}
for scaler in ("standard", "identity"):
    gaps, overlaps, hits, sums = [], [], [], []
    for t in range(len(binary) - 6, len(binary)):
        Y = nfp._build_long_dataframe(binary[:t], time_index=list(range(t)))
        m = PatchTST(
            h=1,
            input_size=20,
            max_steps=nfp.PATCHTST_MIN_STEPS,
            scaler_type=scaler,
            random_seed=20260502,
            devices=1,
            patch_len=4,
            stride=2,
            hidden_size=32,
            n_heads=2,
            encoder_layers=2,
            loss=nfp._bernoulli_loss(),
            alias="P",
        )
        nf = NeuralForecast(models=[m], freq=1)
        nf.fit(df=Y, verbose=False)
        s = np.array(
            list(nfp._extract_scores(nf.predict().reset_index(), "P").values())
        )
        prev = binary[t - 1].astype(bool)
        top = np.argsort(-s)[:20]
        gaps.append(float(s[prev].mean() - s[~prev].mean()))
        overlaps.append(int(prev[top].sum()))
        hits.append(int(binary[t][top].sum()))
        sums.append(float(s.sum()))
    res[scaler] = {
        "prob_gap_prev_minus_rest": round(float(np.mean(gaps)), 4),
        "prev_overlap": overlaps,
        "hits": hits,
        "score_sum": round(float(np.mean(sums)), 2),
    }
    print(scaler, res[scaler], flush=True)
(ROOT / "experiments/e153_followup/results/patchtst_scaler_probe.json").write_text(
    json.dumps(res, indent=1)
)
