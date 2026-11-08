"""E153 smoke: rerun fixed NF + Sparse predictors for 2026-11-08 into a temp dir
and report calibration (score sum) and the top-20 against production."""

import importlib.util
import json
import sys
import tempfile
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Tools"))
out = {}
with tempfile.TemporaryDirectory() as d:
    for name in ("neural_forecast_predictor", "sparse_stat_predictor"):
        spec = importlib.util.spec_from_file_location(
            name, ROOT / "Tools" / f"{name}.py"
        )
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        m.PRED_BASE = Path(d)
        m.run_predictions(target_date="2026-11-08")
        stem = "nf" if name.startswith("neural") else "sparse"
        new = pd.read_csv(Path(d) / "2026-11-08" / f"{stem}_scores.csv").set_index(
            "model"
        )
        old = pd.read_csv(
            ROOT / "Forecasted/kl8/2026-11-08" / f"{stem}_scores.csv"
        ).set_index("model")
        for model, row in new.iterrows():
            top = set(row.sort_values(ascending=False).index[:20])
            o = old.loc[model] if model in old.index else None
            out[f"{stem}:{model}"] = {
                "score_sum": round(float(row.sum()), 3),
                "top20_overlap_with_production": None
                if o is None
                else len(top & set(o.sort_values(ascending=False).index[:20])),
            }
print(json.dumps(out, indent=1))
(ROOT / "experiments/e153_followup/results/smoke_fixed.json").write_text(
    json.dumps(out, indent=1)
)
