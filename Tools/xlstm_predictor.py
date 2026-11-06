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

from xlstm import xLSTMBlockStack, xLSTMBlockStackConfig

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from Tools.predictor_utils import (
    TrainingConfig,
    config_seed,
    is_oom_error,
    ensemble_predict,
    nums_to_occupancy,
    occupancy_to_nums,
    scale_train_only,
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
# E135 (2026-07-27) swept emb 32..512 leak-free: corr(log2 emb, hit rate) = -0.07
# (nothing) while corr(log2 emb, score dispersion) = +0.88. Cross-scale Jaccard
# 0.188 vs same-scale/different-seed 0.184 (delta CI [-0.010, +0.002]) — scaling
# adds no diversity beyond a re-seed, so the grid stays small.
# Note E135 also found xLSTM decorrelates far better than LSTM (within-family
# Jaccard 0.19 vs 0.37), but the cause is seed sensitivity (training
# instability), not architectural insight — useful for pool coverage (E137),
# not evidence of skill.
EMBEDDING_DIMS = [64, 96, 128, 256]  # E57/E135: 512/1024 add no accuracy, no diversity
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


def _build_xlstm_config(
    embedding_dim: int, context_length: int, num_blocks: int, num_heads: int
) -> xLSTMBlockStackConfig:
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
    return from_dict(
        data_class=xLSTMBlockStackConfig,
        data=OmegaConf.to_container(OmegaConf.create(cfg_dict)),
    )


class xLSTMForNums(nn.Module):
    def __init__(
        self,
        n_features: int = 80,
        embedding_dim: int = 128,
        num_blocks: int = 2,
        num_heads: int = 4,
        context_length: int = 60,
        n_in: int | None = None,
    ):
        super().__init__()
        n_in = n_in if n_in is not None else n_features
        self.in_proj = nn.Linear(n_in, embedding_dim)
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
    covariates: np.ndarray | None = None,
) -> np.ndarray:
    """Train a fresh xLSTM on per-number occupancy; return the 80-dim prob vector.

    E103: predicts which of the 80 numbers occur next (multi-hot occupancy, BCE),
    not the 20 sorted positions (which collapsed to the order-statistic ladder).
    ``covariates`` (optional, shape ``(n_draws, n_cov)``) is concatenated to each
    window step. Returns a length-80 probability vector (sigmoid of logits).
    """
    set_seed(seed)

    occ = nums_to_occupancy(nums, n_pool=80)  # (T, 80) raw 0/1 (BCE targets)

    # E115: standardize with TRAIN-slice statistics only — a full-history fit
    # leaks the validation tail's column means/stds into every training input.
    scaled_occ = scale_train_only(occ, training.val_fraction)

    if covariates is not None:
        if covariates.shape[0] != nums.shape[0]:
            raise ValueError(
                f"covariates shape {covariates.shape} does not match nums {nums.shape}"
            )
        scaled_cov = scale_train_only(covariates, training.val_fraction)
        scaled_in = np.concatenate([scaled_occ, scaled_cov], axis=1)
    else:
        scaled_in = scaled_occ

    n_in = scaled_in.shape[1]

    X_list, y_list = [], []
    for i in range(len(scaled_in) - window_size):
        X_list.append(scaled_in[i : i + window_size])
        # Target = next draw's 80-dim multi-hot occupancy (raw 0/1 for BCE).
        y_list.append(occ[i + window_size])
    X = torch.FloatTensor(np.array(X_list)).to(DEVICE)
    y = torch.FloatTensor(np.array(y_list)).to(DEVICE)

    model = xLSTMForNums(
        n_features=80,
        embedding_dim=embedding_dim,
        num_blocks=num_blocks,
        num_heads=num_heads,
        context_length=window_size,
        n_in=n_in,
    ).to(DEVICE)

    train_with_early_stopping(
        model,
        X,
        y,
        cfg=training,
        loss_fn=torch.nn.BCEWithLogitsLoss(),
        optimizer_factory=lambda params: torch.optim.AdamW(
            params, lr=training.base_lr, weight_decay=training.weight_decay
        ),
        device=DEVICE,
    )

    model.eval()
    with torch.no_grad():
        last_window = (
            torch.FloatTensor(scaled_in[-window_size:]).unsqueeze(0).to(DEVICE)
        )
        logits = model(last_window).cpu().numpy()[0]

    return 1.0 / (1.0 + np.exp(-logits))  # 80-dim per-number probability


def train_and_predict(
    nums: np.ndarray,
    window_size: int,
    embedding_dim: int,
    num_blocks: int = NUM_BLOCKS,
    num_heads: int = NUM_HEADS,
    num_seeds: int = 1,
    label: str = "",
    training: TrainingConfig = DEFAULT_TRAINING,
    covariates: np.ndarray | None = None,
) -> list[int] | None:
    """Train xLSTM on occupancy and return the 20 predicted numbers (sorted).

    E103: predicts per-number occupancy; the 20 numbers are the top-20 by
    averaged predicted probability across ``num_seeds`` deterministic replicas.
    The output contract (20 sorted ints) is unchanged for downstream consumers.

    ``covariates`` (optional) is the (n_draws, n_cov) per-draw feature matrix
    from :mod:`Tools.feature_synthesis`. When supplied the model input grows
    from 80 → 80+n_cov features.
    """
    if len(nums) - window_size < 20:
        return None

    effective_label = label or f"h{embedding_dim}_w{window_size}"

    def predict_single(offset: int) -> np.ndarray:
        seed = config_seed(effective_label, seed_offset=offset)
        return _continuous_prediction(
            nums,
            window_size,
            embedding_dim,
            num_blocks,
            num_heads,
            seed,
            training,
            covariates=covariates,
        )

    probs = ensemble_predict(predict_single, num_seeds=num_seeds)  # 80-dim avg prob
    return occupancy_to_nums(probs, k=20)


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
    with_covariates: bool = False,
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

    # Phase 2: optional per-draw covariates.
    covariates: np.ndarray | None = None
    if with_covariates:
        from Tools.feature_synthesis import build_covariates as _bc

        covariates = _bc(nums, list(dates))
        print(
            f"  Covariates: shape={covariates.shape} "
            f"(dow_sin, dow_cos, tail_imb, zone_imb, repeat_prev)"
        )

    if target_date is None:
        pred_dirs = sorted(
            d.name
            for d in PRED_BASE.iterdir()
            if d.is_dir()
            and d.name.startswith("2")
            and (d / "predictions.csv").exists()
        )
        target_date = pred_dirs[-1] if pred_dirs else dates[-1]

    print(f"  Target: {target_date}")
    print(f"  Embedding dims: {embedding_dims}")
    print(f"  Windows: {windows}")
    print(f"  num_blocks={num_blocks}  num_heads={num_heads}  seeds={num_seeds}")
    if label_suffix:
        print(f"  Label suffix: {label_suffix}")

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
                    # E152: seed from the base key so a _cov twin differs from
                    # its plain twin only by the covariates.
                    label=f"h{h}_w{w}",
                    covariates=covariates,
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
                tag = "OOM" if is_oom_error(e) else "[ERROR]"
                print(f"{tag} ({elapsed:.1f}s): {type(e).__name__}: {e}")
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
    csv_name = (
        f"xlstm_predictions_{label_suffix.lstrip('_')}.csv"
        if label_suffix
        else "xlstm_predictions.csv"
    )
    out_path = out_dir / csv_name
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
        md_lines.append(f"| {rank} | {num:02d} | {cnt} | {cnt / len(results):.1%} |")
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

    md_name = (
        f"XLSTM_PREDICTIONS_{label_suffix.lstrip('_')}.md"
        if label_suffix
        else "XLSTM_PREDICTIONS.md"
    )
    md_path = out_dir / md_name
    md_path.write_text("\n".join(md_lines))
    print(f"  → {md_path}")

    return results


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", type=str, default=None, help="Target date YYYY-MM-DD")
    ap.add_argument(
        "--cutoff", type=str, default=None, help="Cutoff date (default: same as --date)"
    )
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
        help="Optional suffix appended to config label and output filenames "
        "(e.g. '_b3h8' or '_cov' for the covariate run).",
    )
    ap.add_argument(
        "--num-seeds",
        type=int,
        default=1,
        help="Train N deterministic seeds per config and average predictions. "
        "1=fast daily; 3=higher-quality weekly run.",
    )
    ap.add_argument(
        "--with-covariates",
        action="store_true",
        help="Phase 2: concatenate per-draw covariates "
        "(dow_sin/cos, tail_imb, zone_imb, repeat_prev) to the model input.",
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
        with_covariates=args.with_covariates,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
