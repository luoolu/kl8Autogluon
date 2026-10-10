"""E151 part C runner: leaderboard foundation models on KL8, walk-forward, no leakage.

Each of the 80 numbers is a 0/1 occupancy series. For a target at position
``pos`` (oldest-first) a model sees ``draws[:pos]`` only (``context_end == pos``),
truncated to its own context limit. One extra "live" forecast uses every draw
and is the preference stream for the delivered tickets (never a probability
claim). Scores are the model's mean forecast, or the mean of its nine quantiles
when it has no mean head. Run from the project root with .venv/bin/python;
set ``HF_HUB_OFFLINE=1`` and unset ``ALL_PROXY`` (socks:// breaks httpx).
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.e151_jackpot_45plus.archive import load_all_draws  # noqa: E402
from experiments.e151_jackpot_45plus.common import SEED  # noqa: E402

RESULTS = HERE / "results"
N_TARGETS = 150
CONTEXT_LIMIT = {
    "chronos2_uni": 2048,
    "chronos2_multi": 2048,
    "chronos2_cross": 2048,
    "chronos2_lora_multi": 2048,
    "tirex2_multi": 2048,
    "tirex2_uni": 2048,
    "tirex1_uni": 2048,
    "tinycast_uni": 2047,
    "nanoforecast_uni": 256,
}
MODEL_IDS = {
    "chronos2": "amazon/chronos-2",
    "tirex2": "NX-AI/TiRex-2",
    "tirex1": "NX-AI/TiRex",
    "tinycast": "raws-labs/tinycast",
    "nanoforecast": "eulogik/nanoforecast-500k",
}
LORA = {
    "refit_every": 30,
    "steps": 300,
    "learning_rate": 1e-5,
    "windows": 64,
    "window_len": 512,
    "stride": 8,
    "batch_size": 8,
}
QUANTILES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
SCORE_DEFINITION = {
    "chronos2": "mean of 9 quantiles (no mean head; library 'mean' is the median)",
    "tirex2": "mean of 9 quantiles (quantile-only model)",
    "tirex1": "mean of 9 quantiles (library 'mean' is the median)",
    "tinycast": "mean of 9 quantiles (quantile-only model)",
    "nanoforecast": "point head trained on 0.5*MSE + 0.5*MAE (5 quantiles only; not a pure mean)",
}
MIN_SCORE_SUM = (
    5.0  # a 0.25-rate 0/1 panel scored by a mean has sum ~20; a median collapses to ~0
)


@dataclass(frozen=True)
class Target:
    pos: int
    context_end: int


def walk_forward_plan(n_draws: int, n_targets: int = N_TARGETS) -> list[Target]:
    first = n_draws - n_targets
    if first <= 0:
        raise ValueError("not enough draws for the requested targets")
    return [Target(pos, pos) for pos in range(first, n_draws)]


def onehot_matrix(draws) -> np.ndarray:
    mat = np.zeros((len(draws), 80), dtype=np.int8)
    for i, d in enumerate(draws):
        mat[i, np.asarray(d["numbers"], dtype=int) - 1] = 1
    return mat


def _torch():
    import torch

    torch.manual_seed(SEED)
    return torch


# --------------------------------------------------------------------------
# adapters: scores(ctx) with ctx of shape (L, 80), returns (80,)
# --------------------------------------------------------------------------
class Chronos2:
    def __init__(self, mode: str):
        torch = _torch()
        from chronos import Chronos2Pipeline

        self.torch = torch
        self.mode = mode
        self.base = Chronos2Pipeline.from_pretrained(
            MODEL_IDS["chronos2"], device_map="cuda"
        )
        self.pipe = self.base
        self.refits = 0

    def _tensor(self, ctx):
        limit = CONTEXT_LIMIT[f"chronos2_{self.mode}"]
        return self.torch.tensor(
            np.ascontiguousarray(ctx[-limit:].T), dtype=self.torch.float32
        )

    def maybe_refit(self, ctx, step: int):
        if self.mode != "lora_multi" or step % LORA["refit_every"]:
            return
        x = self._tensor(ctx)  # (80, L)
        length = x.shape[1]
        ends = [length - j * LORA["stride"] for j in range(LORA["windows"])]
        ends = [e for e in ends if e >= LORA["window_len"]]
        windows = self.torch.stack([x[:, e - LORA["window_len"] : e] for e in ends])
        with tempfile.TemporaryDirectory() as out_dir:
            self.pipe = self.base.fit(
                windows,
                prediction_length=1,
                finetune_mode="lora",
                num_steps=LORA["steps"],
                learning_rate=LORA["learning_rate"],
                batch_size=LORA["batch_size"],
                output_dir=out_dir,
                remove_printer_callback=True,
                disable_data_parallel=True,
            )
        self.refits += 1

    def scores(self, ctx) -> np.ndarray:
        """Mean of the nine quantiles: Chronos-2 has no mean head (its "mean" output is the median)."""
        x = self._tensor(ctx)
        nq = len(QUANTILES)
        if self.mode in ("multi", "lora_multi"):
            q, _ = self.pipe.predict_quantiles(
                x[None], prediction_length=1, quantile_levels=QUANTILES
            )
            arr = q[0].detach().float().cpu().numpy().reshape(80, -1, nq)
            return arr[:, 0, :].mean(axis=1)
        kwargs = (
            {"cross_learning": True, "batch_size": 80} if self.mode == "cross" else {}
        )
        q, _ = self.pipe.predict_quantiles(
            x[:, None, :], prediction_length=1, quantile_levels=QUANTILES, **kwargs
        )
        return np.array(
            [
                float(t.detach().float().cpu().numpy().reshape(-1, nq)[0].mean())
                for t in q
            ]
        )


class TiRex2:
    def __init__(self, mode: str):
        torch = _torch()
        from tirex2 import TimeseriesType, load_model

        self.torch = torch
        self.mode = mode
        self.TimeseriesType = TimeseriesType
        self.model = load_model(MODEL_IDS["tirex2"], device="cuda")

    def scores(self, ctx) -> np.ndarray:
        limit = CONTEXT_LIMIT[f"tirex2_{self.mode}"]
        x = self.torch.tensor(
            np.ascontiguousarray(ctx[-limit:].T), dtype=self.torch.float32
        )
        if self.mode == "multi":
            ts = [
                self.TimeseriesType(
                    target=x, past_covariates=None, future_covariates=None
                )
            ]
        else:
            ts = [
                self.TimeseriesType(
                    target=x[i : i + 1], past_covariates=None, future_covariates=None
                )
                for i in range(80)
            ]
        out = self.model.forecast(
            ts, prediction_length=1, output_type="numpy", batch_size=128
        )
        arr = np.concatenate(
            [np.asarray(f).reshape(-1, len(QUANTILES), 1) for f in out], axis=0
        )
        return arr[:, :, 0].mean(axis=1)


class TiRex1:
    def __init__(self):
        torch = _torch()
        from tirex import load_model

        self.torch = torch
        self.model = load_model(MODEL_IDS["tirex1"])

    def scores(self, ctx) -> np.ndarray:
        """Mean of the nine quantiles: TiRex's "mean" output is the median."""
        limit = CONTEXT_LIMIT["tirex1_uni"]
        x = self.torch.tensor(
            np.ascontiguousarray(ctx[-limit:].T), dtype=self.torch.float32
        )
        q, _ = self.model.forecast(context=x, prediction_length=1)
        arr = (
            q.detach().float().cpu().numpy() if hasattr(q, "detach") else np.asarray(q)
        )
        return np.asarray(arr, dtype=float).reshape(80, -1).mean(axis=1)


class TinyCast:
    def __init__(self):
        _torch()
        import pandas as pd
        from huggingface_hub import hf_hub_download
        from tinycast import TinyCastPredictor

        hf_hub_download(MODEL_IDS["tinycast"], "config.json")
        weights = hf_hub_download(MODEL_IDS["tinycast"], "model.safetensors")
        self.pd = pd
        self.predictor = TinyCastPredictor(
            prediction_length=1, checkpoint_path=weights, device="cuda", freq="D"
        )

    def scores(self, ctx) -> np.ndarray:
        limit = CONTEXT_LIMIT["tinycast_uni"]
        window = ctx[-limit:].astype(np.float32)
        start = self.pd.Period("2000-01-01", freq="D")
        inputs = [
            {"start": start, "target": window[:, i], "item_id": str(i)}
            for i in range(80)
        ]
        out = []
        for forecast in self.predictor.predict(inputs):
            arr = getattr(forecast, "forecast_array", None)
            if arr is None:
                arr = np.asarray(forecast.mean).reshape(1, -1)
            out.append(float(np.asarray(arr, dtype=float).mean(axis=0)[0]))
        if len(out) != 80:
            raise ValueError(f"TinyCast returned {len(out)} forecasts")
        return np.array(out)


class NanoForecast:
    def __init__(self):
        torch = _torch()
        from nanoforecast import NanoForecast as Model

        self.model = Model.from_pretrained(MODEL_IDS["nanoforecast"]).eval()
        try:
            self.model = self.model.to("cuda")
        except Exception:  # noqa: BLE001 - CPU fallback is fine for a 500K model
            pass
        self.torch = torch

    def scores(self, ctx) -> np.ndarray:
        limit = CONTEXT_LIMIT["nanoforecast_uni"]
        window = ctx[-limit:].astype(np.float32)
        out = []
        with self.torch.no_grad():
            for i in range(80):
                res = self.model.predict(
                    window[:, i], horizon=1, freq=1, return_components=False
                )
                out.append(
                    float(np.asarray(res["forecast"], dtype=float).reshape(-1)[0])
                )
        return np.array(out)


def build_adapter(name: str):
    if name.startswith("chronos2_"):
        return Chronos2(name.split("_", 1)[1])
    if name.startswith("tirex2_"):
        return TiRex2(name.split("_", 1)[1])
    if name == "tirex1_uni":
        return TiRex1()
    if name == "tinycast_uni":
        return TinyCast()
    if name == "nanoforecast_uni":
        return NanoForecast()
    raise ValueError(f"unknown model {name}")


def run_model(name: str, mat: np.ndarray, n_targets: int, write: bool) -> dict:
    plan = walk_forward_plan(len(mat), n_targets)
    adapter = build_adapter(name)
    t0 = time.time()
    scores_by_pos = {}
    sums = []
    for i, target in enumerate(plan):
        ctx = mat[: target.context_end]
        assert len(ctx) == target.pos  # the target row is never in the context
        if hasattr(adapter, "maybe_refit"):
            adapter.maybe_refit(ctx, i)
        s = np.asarray(adapter.scores(ctx), dtype=float)
        if s.shape != (80,) or not np.isfinite(s).all():
            raise ValueError(f"{name}: bad scores at pos {target.pos}: {s.shape}")
        scores_by_pos[str(target.pos)] = s.tolist()
        sums.append(float(s.sum()))
        if (i + 1) % 25 == 0 or i + 1 == len(plan):
            print(f"  {name} {i + 1}/{len(plan)} ({time.time() - t0:.0f}s)", flush=True)
    live = np.asarray(adapter.scores(mat), dtype=float)
    score_sum = float(np.mean(sums))
    if score_sum < MIN_SCORE_SUM:
        print(
            f"  WARNING {name}: mean score sum per draw {score_sum:.2f} < {MIN_SCORE_SUM}; "
            "a median-like score, not the preregistered mean",
            flush=True,
        )
    result = {
        "score_definition": SCORE_DEFINITION[name.split("_", 1)[0]],
        "mean_score_sum_per_draw": score_sum,
        "model": name,
        "model_id": MODEL_IDS[name.split("_", 1)[0]],
        "context_limit": CONTEXT_LIMIT[name],
        "n_targets": len(plan),
        "first_pos": plan[0].pos,
        "last_pos": plan[-1].pos,
        "n_draws_total": int(len(mat)),
        "lora": LORA if name == "chronos2_lora_multi" else None,
        "refits": getattr(adapter, "refits", None),
        "elapsed_sec": round(time.time() - t0, 1),
        "scores_by_pos": scores_by_pos,
        "live_scores": live.tolist(),
    }
    if write:
        RESULTS.mkdir(exist_ok=True)
        (RESULTS / f"fm_{name}.json").write_text(json.dumps(result))
        print(f"wrote {RESULTS / f'fm_{name}.json'}", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", default=",".join(CONTEXT_LIMIT))
    parser.add_argument("--targets", type=int, default=N_TARGETS)
    parser.add_argument("--smoke", action="store_true", help="3 targets, no files")
    args = parser.parse_args()
    draws = load_all_draws()
    mat = onehot_matrix(draws)
    print(f"draws={len(mat)} last_issue={draws[-1]['issue']}", flush=True)
    n_targets = 3 if args.smoke else args.targets
    for name in args.models.split(","):
        name = name.strip()
        if not name:
            continue
        try:
            res = run_model(name, mat, n_targets, write=not args.smoke)
            live = np.asarray(res["live_scores"])
            print(
                f"[OK] {name}: live mean={live.mean():.4f} sd={live.std():.4f} "
                f"top5={np.argsort(-live)[:5] + 1} elapsed={res['elapsed_sec']}s",
                flush=True,
            )
        except Exception as exc:  # noqa: BLE001 - keep the other models running
            print(f"[FAIL] {name}: {type(exc).__name__}: {str(exc)[:400]}", flush=True)


if __name__ == "__main__":
    main()
