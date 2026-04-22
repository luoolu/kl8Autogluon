"""E52 step 2: Walk-forward LSTM hyperparameter sweep — independent of production.

This script DOES NOT touch ``Tools/lstm_predictor.py``. It re-implements the same
BiLSTM architecture so we can sweep (hidden, window, n_layers, dropout, lr, epochs)
without disturbing the daily-runner artifacts.

Stage A (coarse): hidden ∈ {512, 1024, 1536, 2048}, window ∈ {3, 5, 7, 10},
                  n_layers=2, dropout=0.2, lr=1e-4, epochs=40.
Stage B (refinement): pass top-k from A through small variations.

Walk-forward: for each target date d in the last ``--days`` draws, train on all
draws strictly < d and predict the 20 numbers; score against actual draw on d.

Output:
  experiments/e52_results/sweep_<stage>.csv      raw per-(date,config) hits
  experiments/e52_results/sweep_<stage>_summary.csv  aggregated lift table
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = PROJECT_ROOT / "Data" / "kl8_data.csv"
OUT_DIR = PROJECT_ROOT / "experiments" / "e52_results"
OUT_DIR.mkdir(parents=True, exist_ok=True)
NUM_COLS = [f"num_{i}" for i in range(1, 21)]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@dataclass(frozen=True)
class Config:
    hidden: int
    window: int
    n_layers: int = 2
    dropout: float = 0.2
    lr: float = 1e-4
    epochs: int = 40

    @property
    def key(self) -> str:
        return (f"h{self.hidden}_w{self.window}_l{self.n_layers}"
                f"_d{int(self.dropout*100)}_lr{int(self.lr*1e5)}_e{self.epochs}")


class BiLSTMPredictor(nn.Module):
    def __init__(self, cfg: Config, n_features: int = 20) -> None:
        super().__init__()
        # PyTorch only applies dropout when n_layers >= 2.
        eff_dropout = cfg.dropout if cfg.n_layers >= 2 else 0.0
        self.lstm = nn.LSTM(
            n_features, cfg.hidden, cfg.n_layers,
            batch_first=True, bidirectional=True, dropout=eff_dropout,
        )
        self.fc = nn.Sequential(
            nn.Linear(cfg.hidden * 2, 64),
            nn.ReLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(64, n_features),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])


def load_history() -> tuple[np.ndarray, list[str]]:
    df = pd.read_csv(DATA_FILE, usecols=["date", *NUM_COLS])
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    nums = df[NUM_COLS].values.astype(float)
    dates = df["date"].dt.strftime("%Y-%m-%d").tolist()
    return nums, dates


def predict_one(nums_train: np.ndarray, cfg: Config, seed: int = 42) -> list[int]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    scaler = StandardScaler()
    scaled = scaler.fit_transform(nums_train)

    X, y = [], []
    for i in range(len(scaled) - cfg.window):
        X.append(scaled[i : i + cfg.window])
        y.append(scaled[i + cfg.window])
    X_t = torch.from_numpy(np.asarray(X, dtype=np.float32)).to(DEVICE)
    y_t = torch.from_numpy(np.asarray(y, dtype=np.float32)).to(DEVICE)
    if len(X_t) < 20:
        return []

    model = BiLSTMPredictor(cfg).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    crit = nn.MSELoss()
    model.train()
    bs = min(64, len(X_t))
    for _ in range(cfg.epochs):
        idx = torch.randperm(len(X_t), device=DEVICE)
        for s in range(0, len(X_t), bs):
            sel = idx[s : s + bs]
            opt.zero_grad()
            loss = crit(model(X_t[sel]), y_t[sel])
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        last = torch.from_numpy(
            scaled[-cfg.window:].astype(np.float32)
        ).unsqueeze(0).to(DEVICE)
        pred_scaled = model(last).cpu().numpy()
    pred = scaler.inverse_transform(pred_scaled)[0]
    pred_ints = np.clip(np.round(pred), 1, 80).astype(int).tolist()
    unique = sorted(set(pred_ints))
    if len(unique) < 20:
        remaining = sorted(set(range(1, 81)) - set(unique))
        for pf in np.sort(pred):
            if len(unique) >= 20:
                break
            if not remaining:
                break
            closest = min(remaining, key=lambda x: abs(x - pf))
            unique.append(closest)
            remaining.remove(closest)
    unique = sorted(set(unique))[:20]
    # Free GPU memory before next config
    del model, X_t, y_t
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return unique


def walk_forward(
    nums: np.ndarray,
    dates: list[str],
    target_indices: list[int],
    cfgs: list[Config],
    seeds: list[int],
) -> pd.DataFrame:
    rows: list[dict] = []
    total = len(target_indices) * len(cfgs) * len(seeds)
    done = 0
    t_start = time.time()
    for ti in target_indices:
        train_nums = nums[:ti]
        truth = set(int(v) for v in nums[ti])
        target_date = dates[ti]
        for cfg in cfgs:
            for seed in seeds:
                done += 1
                t0 = time.time()
                try:
                    pred = predict_one(train_nums, cfg, seed=seed)
                except torch.cuda.OutOfMemoryError:
                    print(f"  OOM @ {cfg.key} seed={seed}", flush=True)
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    continue
                hits = len(set(pred) & truth) if pred else -1
                rows.append({
                    "target_date": target_date,
                    "n_train": len(train_nums),
                    "key": cfg.key,
                    "hidden": cfg.hidden,
                    "window": cfg.window,
                    "n_layers": cfg.n_layers,
                    "dropout": cfg.dropout,
                    "lr": cfg.lr,
                    "epochs": cfg.epochs,
                    "seed": seed,
                    "hits": hits,
                })
                dt = time.time() - t0
                eta = (time.time() - t_start) / done * (total - done)
                print(
                    f"  [{done}/{total}] {target_date} {cfg.key} seed={seed} "
                    f"hits={hits} ({dt:.1f}s, ETA {eta/60:.1f}min)",
                    flush=True,
                )
    return pd.DataFrame(rows)


def wilson_ci(p: float, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (centre - half, centre + half)


def bootstrap_ci(
    values: np.ndarray, n_iter: int = 2000, alpha: float = 0.05, seed: int = 7
) -> tuple[float, float]:
    if len(values) == 0:
        return (0.0, 0.0)
    rng = np.random.default_rng(seed)
    means = np.empty(n_iter, dtype=np.float64)
    n = len(values)
    for i in range(n_iter):
        means[i] = values[rng.integers(0, n, size=n)].mean()
    return (
        float(np.quantile(means, alpha / 2)),
        float(np.quantile(means, 1 - alpha / 2)),
    )


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for key, g in df.groupby("key"):
        # Average across seeds first to get one observation per (key, date)
        per_day = g.groupby("target_date")["hits"].mean()
        n = len(per_day)
        mean_hits = float(per_day.mean())
        hit_rate = mean_hits / 20.0
        wlo, whi = wilson_ci(hit_rate, n * 20)
        blo, bhi = bootstrap_ci(per_day.values)
        first = g.iloc[0]
        rows.append({
            "key": key,
            "hidden": int(first["hidden"]),
            "window": int(first["window"]),
            "n_layers": int(first["n_layers"]),
            "dropout": float(first["dropout"]),
            "lr": float(first["lr"]),
            "epochs": int(first["epochs"]),
            "n_days": n,
            "mean_hits": round(mean_hits, 3),
            "hit_rate": round(hit_rate, 4),
            "wilson_lo": round(wlo, 4),
            "wilson_hi": round(whi, 4),
            "boot_mean_lo": round(blo, 3),
            "boot_mean_hi": round(bhi, 3),
            "ge9": int((per_day >= 9).sum()),
            "ge10": int((per_day >= 10).sum()),
            "ge11": int((per_day >= 11).sum()),
            "ge12": int((per_day >= 12).sum()),
            "max_hits": float(per_day.max()),
        })
    # Rank by tail metrics (jackpot frequency), not by mean — KL8 mean is
    # essentially random (25% baseline) and CIs always overlap; the only
    # buyable optimization is tail variance.
    return pd.DataFrame(rows).sort_values(
        ["ge11", "ge10", "ge12", "max_hits", "ge9"], ascending=False
    ).reset_index(drop=True)


def stage_a_configs() -> list[Config]:
    cfgs: list[Config] = []
    for h in (512, 1024, 1536, 2048):
        for w in (3, 5, 7, 10):
            cfgs.append(Config(hidden=h, window=w))
    return cfgs


def stage_b_configs(seed_keys: list[tuple[int, int]]) -> list[Config]:
    """Build refinement configs around top (hidden, window) pairs."""
    cfgs: list[Config] = []
    for h, w in seed_keys:
        for layers in (1, 2, 3):
            for drop in (0.1, 0.2, 0.3):
                for lr in (5e-5, 1e-4, 2e-4):
                    cfgs.append(Config(hidden=h, window=w,
                                       n_layers=layers, dropout=drop,
                                       lr=lr, epochs=50))
    return cfgs


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=["a", "b", "smoke"], default="a")
    p.add_argument("--days", type=int, default=60,
                   help="Walk-forward over the last N draws as targets.")
    p.add_argument("--seeds", type=int, default=1,
                   help="Random seeds per config (averages reduce noise).")
    p.add_argument("--top", type=int, default=4,
                   help="Stage B: how many (hidden, window) pairs to refine.")
    p.add_argument("--stage-a-csv",
                   default=str(OUT_DIR / "sweep_stage_a.csv"))
    args = p.parse_args()

    nums, dates = load_history()
    target_indices = list(range(len(dates) - args.days, len(dates)))
    print(f"Device: {DEVICE}")
    print(f"Total draws: {len(dates)}")
    print(f"Target window: {dates[target_indices[0]]} .. {dates[target_indices[-1]]} "
          f"({args.days} days)")

    if args.stage == "smoke":
        cfgs = [Config(hidden=512, window=5, epochs=10),
                Config(hidden=1024, window=5, epochs=10)]
        target_indices = target_indices[-3:]
    elif args.stage == "a":
        cfgs = stage_a_configs()
    else:
        prior = pd.read_csv(args.stage_a_csv)
        summary = summarise(prior)
        seeds = [(int(r.hidden), int(r.window))
                 for r in summary.head(args.top).itertuples()]
        cfgs = stage_b_configs(seeds)

    print(f"Configs: {len(cfgs)}  Seeds per config: {args.seeds}")
    seeds = list(range(42, 42 + args.seeds))
    df = walk_forward(nums, dates, target_indices, cfgs, seeds)
    raw_path = OUT_DIR / f"sweep_stage_{args.stage}.csv"
    df.to_csv(raw_path, index=False)
    print(f"\nSaved raw: {raw_path}")

    summary = summarise(df)
    sum_path = OUT_DIR / f"sweep_stage_{args.stage}_summary.csv"
    summary.to_csv(sum_path, index=False)
    print(f"Saved summary: {sum_path}\n")
    print(summary.head(20).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
