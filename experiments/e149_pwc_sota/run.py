#!/usr/bin/env python3
"""E149: official NeuralForecast implementations of leaderboard SOTA models.

Each model is scored walk-forward on the most recent draws: NeuralForecast
``cross_validation`` with ``h=1``, ``step_size=1`` and a refit every ``--refit``
windows, so every forecast uses only draws before its target. Hyperparameters
are fixed a priori (see PREREGISTRATION.md); nothing is tuned on the targets.

Run: CUDA_VISIBLE_DEVICES=0 .venv/bin/python experiments/e149_pwc_sota/run.py --models all
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from Tools.high_hit_research import load_draws  # noqa: E402

OUT = Path(__file__).resolve().parent / "results"
DATA = ROOT / "Data/kl8_data.csv"
SEED = 20260925
INPUT_SIZE = 20
COMMON = {
    "h": 1,
    "input_size": INPUT_SIZE,
    "random_seed": SEED,
    "scaler_type": "identity",
    "devices": 1,
    "enable_progress_bar": False,
    "enable_model_summary": False,
    "enable_checkpointing": False,
    "logger": False,
}
# Official NF implementations of leaderboard families not yet tested here
# (E91 covered NHITS/PatchTST/DeepAR; E136 re-implemented five 2026 papers).
MULTIVARIATE = {
    "iTransformer": {},
    "SOFTS": {},
    "TSMixer": {},
    "TimeMixer": {},
    "TimeXer": {"patch_len": 4},
    "StemGNN": {},
    "RMoK": {},
    "XLinear": {},
}
UNIVARIATE = {
    "DLinear": {"moving_avg_window": 5},
    "NLinear": {},
    "TiDE": {},
    "TimesNet": {},
    "KAN": {},
    "BiTCN": {},
}
MODELS = {**MULTIVARIATE, **UNIVARIATE}


def binary_matrix(draws):
    y = np.zeros((len(draws), 80), dtype=np.int8)
    for t, draw in enumerate(draws):
        y[t, np.asarray(draw["numbers"]) - 1] = 1
    return y


def long_frame(y):
    """unique_id n01..n80, ds = issue ordinal (never the raw issue number)."""
    t, n = y.shape
    return pd.DataFrame(
        {
            "unique_id": np.repeat([f"n{i:02d}" for i in range(1, n + 1)], t),
            "ds": np.tile(np.arange(t), n),
            "y": y.T.reshape(-1).astype(float),
        }
    )


def build(name, max_steps):
    import neuralforecast.models as nf_models
    from neuralforecast.losses.pytorch import MSE

    kwargs = {**COMMON, **MODELS[name], "max_steps": max_steps, "loss": MSE()}
    if name in MULTIVARIATE:
        kwargs["n_series"] = 80
    return getattr(nf_models, name)(**kwargs, alias=name)


def run_model(name, df, n_windows, refit, max_steps):
    from neuralforecast import NeuralForecast

    nf = NeuralForecast(models=[build(name, max_steps)], freq=1)
    start = time.time()
    cv = nf.cross_validation(
        df=df, n_windows=n_windows, step_size=1, h=1, refit=refit, val_size=0
    )
    elapsed = time.time() - start
    wide = cv.pivot(index="ds", columns="unique_id", values=name).sort_index()
    return wide, elapsed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", default="all")
    parser.add_argument("--windows", type=int, default=150)
    parser.add_argument("--refit", type=int, default=10)
    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    warnings.filterwarnings("ignore")
    names = list(MODELS) if args.models == "all" else args.models.split(",")
    draws = load_draws(DATA)
    y = binary_matrix(draws)
    df = long_frame(y)
    args.out.mkdir(parents=True, exist_ok=True)
    data_sha = hashlib.sha256(DATA.read_bytes()).hexdigest()
    for name in names:
        try:
            wide, elapsed = run_model(
                name, df, args.windows, args.refit or False, args.max_steps
            )
        except Exception as exc:  # record, keep the other models running
            (args.out / f"{name}.error.txt").write_text(
                f"{type(exc).__name__}: {exc}\n"
            )
            print(f"{name}: FAILED {type(exc).__name__}: {exc}", flush=True)
            continue
        ordinals = wide.index.to_numpy()
        expected = np.arange(len(draws) - args.windows, len(draws))
        if not np.array_equal(ordinals, expected):
            raise ValueError(f"{name}: unexpected target ordinals")
        preds = wide[[f"n{i:02d}" for i in range(1, 81)]].to_numpy(dtype=float)
        np.savez_compressed(
            args.out / f"{name}.npz",
            preds=preds,
            target_ordinals=ordinals,
            target_issues=np.array([draws[t]["issue"] for t in ordinals]),
            y=y[ordinals],
        )
        meta = {
            "model": name,
            "multivariate": name in MULTIVARIATE,
            "kwargs": {**MODELS[name], "max_steps": args.max_steps},
            "windows": args.windows,
            "refit_every": args.refit,
            "seconds": round(elapsed, 1),
            "data_sha256": data_sha,
            "last_issue": draws[-1]["issue"],
        }
        (args.out / f"{name}.json").write_text(json.dumps(meta, indent=2) + "\n")
        print(f"{name}: ok {elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    main()
