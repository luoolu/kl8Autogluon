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
DATA_FILE = PROJECT_ROOT / "Data" / "kl8_data.csv"
PRED_BASE = PROJECT_ROOT / "Forecasted" / "kl8"

# Grid for the xLSTM sweep — kept modest so daily run time stays reasonable.
# Embedding dims chosen to roughly mirror LSTM hidden sizes.
# E55 walk-forward: same-grid mean_hit favours xLSTM on 3/4 matched configs;
# w={5,15} added since LSTM's 13-hit tail (04-17 h1024_w5) came from that regime.
EMBEDDING_DIMS = [128, 256, 512, 1024]
WINDOWS = [5, 10, 15, 20, 30, 60]
NUM_BLOCKS = 2
NUM_HEADS = 4
DROPOUT = 0.1
EPOCHS = 40

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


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
    df = pd.read_csv(DATA_FILE)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    if cutoff_date is not None:
        cutoff = pd.to_datetime(cutoff_date)
        df = df[df["date"] < cutoff].reset_index(drop=True)
    target_cols = [f"num_{i}" for i in range(1, 21)]
    nums = df[target_cols].values.astype(float)
    dates = df["date"].dt.strftime("%Y-%m-%d").values
    return nums, dates


def train_and_predict(
    nums: np.ndarray,
    window_size: int,
    embedding_dim: int,
    num_blocks: int = NUM_BLOCKS,
    num_heads: int = NUM_HEADS,
    epochs: int = EPOCHS,
) -> list[int] | None:
    scaler = StandardScaler()
    scaled = scaler.fit_transform(nums)

    X, y = [], []
    for i in range(len(scaled) - window_size):
        X.append(scaled[i : i + window_size])
        y.append(scaled[i + window_size])
    if len(X) < 20:
        return None
    X = torch.FloatTensor(np.array(X)).to(DEVICE)
    y = torch.FloatTensor(np.array(y)).to(DEVICE)

    # xLSTM requires context_length specified at build; use actual window.
    model = xLSTMForNums(
        n_features=20,
        embedding_dim=embedding_dim,
        num_blocks=num_blocks,
        num_heads=num_heads,
        context_length=window_size,
    ).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    criterion = nn.MSELoss()

    model.train()
    batch_size = min(64, len(X))
    for epoch in range(epochs):
        indices = torch.randperm(len(X))
        for start in range(0, len(X), batch_size):
            idx = indices[start : start + batch_size]
            optimizer.zero_grad()
            pred = model(X[idx])
            loss = criterion(pred, y[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

    model.eval()
    with torch.no_grad():
        last_window = torch.FloatTensor(scaled[-window_size:]).unsqueeze(0).to(DEVICE)
        pred_scaled = model(last_window).cpu().numpy()

    pred = scaler.inverse_transform(pred_scaled)[0]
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


def run_predictions(target_date: str | None = None, cutoff_date: str | None = None, embedding_dims=EMBEDDING_DIMS, windows=WINDOWS):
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

    results: dict[str, list[int]] = {}
    total = len(embedding_dims) * len(windows)
    done = 0
    timings: dict[str, float] = {}
    for h in embedding_dims:
        for w in windows:
            done += 1
            key = f"h{h}_w{w}"
            t0 = time.time()
            print(f"\n  [{done}/{total}] {key}...", end=" ", flush=True)
            try:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                pred = train_and_predict(nums, w, embedding_dim=h)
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
    args = ap.parse_args()
    run_predictions(
        target_date=args.date,
        cutoff_date=args.cutoff,
        embedding_dims=args.emb_dims,
        windows=args.windows,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
