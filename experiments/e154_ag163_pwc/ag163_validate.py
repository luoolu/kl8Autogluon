"""E154: train the production AutoGluon pipeline under 1.6.3 into a scratch dir
(same data, target 2026-11-08) and compare its model set with today's 1.6.1 run."""

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
out = Path(sys.argv[1])
spec = importlib.util.spec_from_file_location(
    "kf", ROOT / "kl8Forecasting/kl8_forecasting.py"
)
kf = importlib.util.module_from_spec(spec)
sys.path.insert(0, str(ROOT / "kl8Forecasting"))
spec.loader.exec_module(kf)
kf.run_forecasting(
    data_path=str(ROOT / "Data/kl8_data.csv"),
    output_base_dir=str(out),
    preset="high_quality",
    prediction_length=1,
)
