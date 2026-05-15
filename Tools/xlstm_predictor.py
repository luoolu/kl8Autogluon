#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
KL8 xLSTM Multi-Config Predictor (PyTorch + xlstm)
===================================================

Uses xLSTM (2405.04517) for KL8 next-draw prediction. The xLSTM block stack
(mLSTM-only variant for parallelism) replaces the bidirectional LSTM of
``lstm_predictor.py``; otherwise the I/O contract matches so downstream tools
(yesterday_hit_report, high_prob_picker) can consume both equivalently.

Grid: 4 embedding dims × 4 windows = 16 configs (keeps daily run time bounded).

Architecture per config (h, w):
    x (B, w, 20) --Linear--> (B, w, h) --xLSTM(mLSTM, 2 blocks)--> (B, w, h)
                                                    |
                                           take last timestep
                                                    |
                                               MLP head
                                                    v
                                               (B, 20)

Usage:
    python Tools/xlstm_predictor.py --date 2026-04-22
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import warnings
from collections import Counter
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from dacite import from_dict
from omegaconf import OmegaConf
from sklearn.preprocessing import StandardScaler

from xlstm import xLSTMBlockStack, xLSTMBlockStackConfig

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from Tools.predictor_utils import (
    TrainingConfig,
    config_seed,
    ensemble_predict,
    set_seed,
    train_with_early_stopping,
)

DATA_FILE = PROJECT_ROOT / "Data" / "kl8_data.csv"
PRED_BASE = PROJECT_ROOT / "Forecasted" / "kl8"

# Grid for the xLSTM sweep — kept modest so daily run time stays reasonable.
# Embedding dims chosen to roughly mirror LSTM hidden sizes.
# E55 walk-forward: same-grid mean_hit favours xLSTM on 3/4 matched configs;
# w={5,15} added since LSTM's 13-hit tail (04-17 h1024_w5) came from that regime.
# E57 expansion (2026-04-24): emb {64, 96} mirror LSTM h=64 (only config with 2× ≥10);
# windows {7, 12, 40, 50} align with LSTM short-window expansion (tail carrier).
EMBEDDING_DIMS = [64, 96, 128, 256]  # E57: removed 512/1024 (same output, waste GPU)
WINDOWS = [5, 7, 10, 12, 15, 20, 30, 40, 50, 60]
NUM_BLOCKS = 2
NUM_HEADS = 4
DROPOUT = 0.25  # E57: increased from 0.1 to combat overfit
EPOCHS = 40

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# E58 training discipline — matches lstm_predictor defaults so the two families
# can be compared apples-to-apples. xLSTM keeps its higher AdamW lr (3e-4) since
# earlier experiments showed faster convergence there.
# E57 anti-overfit: weight_decay=1e-3, val_fraction=0.15, patience=7
DEFAULT_TRAINING = TrainingConfig(
    epochs=60,
    batch_size=64,
    base_lr=3e-4,
    weight_decay=1e-3,
    grad_clip=1.0,
    val_fraction=0.15,
    patience=7,
    min_epochs=10,
    warmup_epochs=3,
)


def _build_xlstm_config(embedding_dim: int, context_length: int, num_blocks: int, num_heads: int) -> xLSTMBlockStackConfig:
    cfg_dict = {
        "context_length": context_length,
        "num_blocks": num_blocks,
        "embedding_dim": embedding_dim,
        "slstm_at": [],
        "dropout": DROPOUT,
        "mlstm_block": {
            "mlstm": {
                "conv1d_kernel_size": 4,
                "qkv_proj_blocksize": 4,
                "num_heads": num_heads,
            }
        },
    }
    return from_dict(data_class=xLSTMBlockStackConfig, data=OmegaConf.to_container(OmegaConf.create(cfg_dict)))


class xLSTMForNums(nn.Module):
    def __init__(self, n_features: int = 20, embedding_dim: int = 128, num_blocks: int = 2, num_heads: int = 4, context_length: int = 60):
        super().__init__()
        self.in_proj = nn.Linear(n_features, embedding_dim)
        self.xlstm = xLSTMBlockStack(
            _build_xlstm_config(embedding_dim, context_length, num_blocks, num_heads)
        )
        self.norm = nn.LayerNorm(embedding_dim)
        self.head = nn.Sequential(
            nn.Linear(embedding_dim, 64),
            nn.GELU(),
            nn.Dropout(DROPOUT),
            nn.Linear(64, n_features),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(x)
        h = self.xlstm(h)
        h = self.norm(h[:, -1, :])
        return self.head(h)


def load_kl8_numbers(cutoff_date: str | None = None):
    """Time-axis = ``issue`` (KL8 canonical sequential identifier). ``date`` has
    multi-day gaps at 春节/国庆; ``issue`` is gap-free."""
    df = pd.read_csv(DATA_FILE)
    df["date"] = pd.to_datetime(df["date"])
    df = (
        df.sort_values("issue")
          .drop_duplicates(subset="issue", keep="last")
          .reset_index(drop=True)
    )
    if cutoff_date is not None:
        cutoff = pd.to_datetime(cutoff_date)
        df = df[df["date"] < cutoff].reset_index(drop=True)
    target_cols = [f"num_{i}" for i in range(1, 21)]
    nums = df[target_cols].values.astype(float)
    dates = df["date"].dt.strftime("%Y-%m-%d").values
    return nums, dates


def _continuous_prediction(
    nums: np.ndarray,
    window_size: int,
    embedding_dim: int,
    num_blocks: int,
    num_heads: int,
    seed: int,
    training: TrainingConfig,
) -> np.ndarray:
    """Train a fresh xLSTM with the given seed, return continuous prediction vector."""
    set_seed(seed)

    scaler = StandardScaler()
    scaled = scaler.fit_transform(nums)

    X_list, y_list = [], []
    for i in range(len(scaled) - window_size):
        X_list.append(scaled[i : i + window_size])
        y_list.append(scaled[i + window_size])
    X = torch.FloatTensor(np.array(X_list)).to(DEVICE)
    y = torch.FloatTensor(np.array(y_list)).to(DEVICE)

    model = xLSTMForNums(
        n_features=20,
        embedding_dim=embedding_dim,
        num_blocks=num_blocks,
        num_heads=num_heads,
        context_length=window_size,
    ).to(DEVICE)

    train_with_early_stopping(
        model,
        X,
        y,
        cfg=training,
        optimizer_factory=lambda params: torch.optim.AdamW(
            params, lr=training.base_lr, weight_decay=training.weight_decay
        ),
        device=DEVICE,
    )

    model.eval()
    with torch.no_grad():
        last_window = torch.FloatTensor(scaled[-window_size:]).unsqueeze(0).to(DEVICE)
        pred_scaled = model(last_window).cpu().numpy()

    return scaler.inverse_transform(pred_scaled)[0]


def train_and_predict(
    nums: np.ndarray,
    window_size: int,
    embedding_dim: int,
    num_blocks: int = NUM_BLOCKS,
    num_heads: int = NUM_HEADS,
    num_seeds: int = 1,
    label: str = "",
    training: TrainingConfig = DEFAULT_TRAINING,
) -> list[int] | None:
    """Train xLSTM and return 20 predicted numbers.

    ``num_seeds > 1`` averages continuous predictions across deterministic seeds
    (seed = ``config_seed(label, offset)``) before clamp-and-round. This halves
    run-to-run variance at 3 seeds in practice.
    """
    if len(nums) - window_size < 20:
        return None

    effective_label = label or f"h{embedding_dim}_w{window_size}"

    def predict_single(offset: int) -> np.ndarray:
        seed = config_seed(effective_label, seed_offset=offset)
        return _continuous_prediction(
            nums, window_size, embedding_dim, num_blocks, num_heads, seed, training
        )

    pred = ensemble_predict(predict_single, num_seeds=num_seeds)

    pred_ints = np.clip(np.round(pred), 1, 80).astype(int)
    unique_pred = sorted(set(pred_ints))

    if len(unique_pred) < 20:
        remaining = sorted(set(range(1, 81)) - set(unique_pred))
        pred_sorted = np.sort(pred)
        for pf in pred_sorted:
            if len(unique_pred) >= 20:
                break
            if remaining:
                closest = min(remaining, key=lambda x: abs(x - pf))
                unique_pred.append(closest)
                remaining.remove(closest)
        unique_pred = sorted(set(unique_pred))

    return unique_pred[:20]


def _sort_key(wkey: str) -> tuple[int, int]:
    try:
        hpart, wpart = wkey.split("_")
        return (int(hpart[1:]), int(wpart[1:]))
    except (ValueError, IndexError):
        return (9999, 9999)


def run_predictions(
    target_date: str | None = None,
    cutoff_date: str | None = None,
    embedding_dims=EMBEDDING_DIMS,
    windows=WINDOWS,
    num_blocks: int = NUM_BLOCKS,
    num_heads: int = NUM_HEADS,
    label_suffix: str = "",
    num_seeds: int = 1,
):
    print("=" * 60)
    print("  KL8 xLSTM Multi-Config Predictor")
    print("=" * 60)

    if cutoff_date is None and target_date is not None:
        cutoff_date = target_date
    nums, dates = load_kl8_numbers(cutoff_date=cutoff_date)
    if cutoff_date:
        print(f"  Cutoff (< {cutoff_date}): {len(nums)} draws used")
    print(f"  Data: {len(nums)} draws ({dates[0]} ~ {dates[-1]})")
    print(f"  Device: {DEVICE}")

    if target_date is None:
        pred_dirs = sorted(
            d.name
            for d in PRED_BASE.iterdir()
            if d.is_dir() and d.name.startswith("2") and (d / "predictions.csv").exists()
        )
        target_date = pred_dirs[-1] if pred_dirs else dates[-1]

    print(f"  Target: {target_date}")
    print(f"  Embedding dims: {embedding_dims}")
    print(f"  Windows: {windows}")
    print(f"  num_blocks={num_blocks}  num_heads={num_heads}  seeds={num_seeds}")

    results: dict[str, list[int]] = {}
    total = len(embedding_dims) * len(windows)
    done = 0
    timings: dict[str, float] = {}
    for h in embedding_dims:
        for w in windows:
            done += 1
            key = f"h{h}_w{w}{label_suffix}"
            t0 = time.time()
            print(f"\n  [{done}/{total}] {key}...", end=" ", flush=True)
            try:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                pred = train_and_predict(
                    nums,
                    w,
                    embedding_dim=h,
                    num_blocks=num_blocks,
                    num_heads=num_heads,
                    num_seeds=num_seeds,
                    label=key,
                )
                elapsed = time.time() - t0
                timings[key] = elapsed
                if pred:
                    results[key] = pred
                    print(f"OK ({elapsed:.1f}s)")
                else:
                    print(f"SKIP ({elapsed:.1f}s)")
            except (RuntimeError, torch.cuda.OutOfMemoryError) as e:
                elapsed = time.time() - t0
                timings[key] = elapsed
                print(f"OOM/ERROR ({elapsed:.1f}s): {e}")
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                continue

    if not results:
        print("\n  No predictions!")
        return None

    out_dir = PRED_BASE / target_date
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for wkey in sorted(results.keys(), key=_sort_key):
        pred = results[wkey]
        row = {"window": wkey}
        for i, num in enumerate(pred, 1):
            row[f"num_{i}"] = num
        rows.append(row)
    df = pd.DataFrame(rows)
    out_path = out_dir / "xlstm_predictions.csv"
    df.to_csv(out_path, index=False)
    print(f"\n  → {out_path}")

    # Consensus across configs
    counts = Counter()
    for pred in results.values():
        counts.update(pred)
    ranked = counts.most_common()

    md_lines = [
        f"# xLSTM 多配置预测 — {target_date}",
        "",
        f"- 配置: {len(results)}/{total} 成功 ({len(embedding_dims)} embed × {len(windows)} window)",
        f"- 设备: {DEVICE}",
        f"- 总耗时: {sum(timings.values()):.1f}s",
        "",
        "## 共识号码（跨配置投票）Top-25",
        "",
        "| 排名 | 号码 | 出现次数 | 频率 |",
        "|---|---|---|---|",
    ]
    for rank, (num, cnt) in enumerate(ranked[:25], 1):
        md_lines.append(f"| {rank} | {num:02d} | {cnt} | {cnt/len(results):.1%} |")
    md_lines += [
        "",
        "## 每个配置的预测",
        "",
        "| 配置 | 训练时间(s) | 预测号码 |",
        "|---|---|---|",
    ]
    for wkey in sorted(results.keys(), key=_sort_key):
        pred_str = ", ".join(f"{n:02d}" for n in results[wkey])
        md_lines.append(f"| {wkey} | {timings.get(wkey, 0):.1f} | {pred_str} |")

    md_path = out_dir / "XLSTM_PREDICTIONS.md"
    md_path.write_text("\n".join(md_lines))
    print(f"  → {md_path}")

    return results


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", type=str, default=None, help="Target date YYYY-MM-DD")
    ap.add_argument("--cutoff", type=str, default=None, help="Cutoff date (default: same as --date)")
    ap.add_argument("--emb-dims", type=int, nargs="+", default=EMBEDDING_DIMS)
    ap.add_argument("--windows", type=int, nargs="+", default=WINDOWS)
    ap.add_argument(
        "--num-blocks",
        type=int,
        default=NUM_BLOCKS,
        help="xLSTM stack depth; weekly sweep {1,2,3,4}",
    )
    ap.add_argument(
        "--num-heads",
        type=int,
        default=NUM_HEADS,
        help="mLSTM attention heads; weekly sweep {2,4,8}",
    )
    ap.add_argument(
        "--label-suffix",
        type=str,
        default="",
        help="Optional suffix appended to config label (e.g. '_b3h8') to distinguish sweeps",
    )
    ap.add_argument(
        "--num-seeds",
        type=int,
        default=1,
        help="Train N deterministic seeds per config and average predictions. "
             "1=fast daily; 3=higher-quality weekly run.",
    )
    args = ap.parse_args()
    run_predictions(
        target_date=args.date,
        cutoff_date=args.cutoff,
        embedding_dims=args.emb_dims,
        windows=args.windows,
        num_blocks=args.num_blocks,
        num_heads=args.num_heads,
        label_suffix=args.label_suffix,
        num_seeds=args.num_seeds,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
