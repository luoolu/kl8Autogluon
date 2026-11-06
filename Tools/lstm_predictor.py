#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
KL8 LSTM Multi-Window Predictor (PyTorch)
==========================================

Adapted from Israeli Lottery LSTM approach (Bidirectional LSTM + StandardScaler).
Uses PyTorch (available via NeuralForecast dependency).

Usage:
  python Tools/lstm_predictor.py                    # Latest date
  python Tools/lstm_predictor.py --date 2026-04-11
"""

import sys
import argparse
import warnings
from pathlib import Path
from collections import Counter

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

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

# E57 parameter expansion (2026-04-24):
# - Short-window tail granularity {3, 7, 8, 12}: 50% of historical ≥10 hits come from w≤10;
#   neighbours around w=5 unexplored.
# - Hidden-size interpolation {192, 384, 768}: E56b identifies h=256 as ≥8 sweet spot;
#   test geometric-mean neighbours.
# Legacy grid = 5 hidden × 8 windows = 40 configs.
# Expanded grid = 8 hidden × 12 windows = 96 configs.
# New configs must accumulate n≥15 days before entering Top-10 selection pool.
# E103: predictors now output per-number occupancy (80-dim, BCE) instead of the
# 20 sorted positions, so configs differ by which recency/co-occurrence each
# window captures — not the old order-statistic ladder (which was identical
# across configs). Diversity comes from window + seed variation.
WINDOWS = [3, 5, 7, 8, 10, 12, 15, 20, 30, 40, 50, 60]
# E135 (2026-07-27) re-tested the scale axis under the post-E103 occupancy head,
# because E57's original reason ("same output") was only true for the old
# order-statistic ladder. Findings over 84 leak-free configs (hidden 16..1024):
#   * outputs are NOT identical any more — 0/332 same-window pairs matched, so
#     E57's stated premise is obsolete;
#   * but a seed-replicate control shows the differences are pure training
#     noise: cross-scale Jaccard 0.366 vs same-scale/different-seed 0.355
#     (delta CI [-0.052, +0.031], contains 0) — scaling buys no more diversity
#     than simply re-seeding;
#   * corr(log2 hidden, hit rate) = +0.07 (xLSTM: -0.07) i.e. nothing, while
#     corr(log2 hidden, score dispersion) = +0.82 — bigger models are more
#     confident without being more correct.
# So the grid stays small: E57's conclusion holds, its reason does not.
HIDDEN_SIZES = [
    256,
    192,
    128,
    64,
]  # E57/E135: 384-1024 add no accuracy and no diversity beyond a re-seed
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# E58 default training discipline (lr 1e-4 kept for BiLSTM convergence stability).
# E57 anti-overfit fix: weight_decay=1e-3, val_fraction=0.15, patience=7
DEFAULT_TRAINING = TrainingConfig(
    epochs=60,
    batch_size=64,
    base_lr=1e-4,
    weight_decay=1e-3,
    grad_clip=1.0,
    val_fraction=0.15,
    patience=7,
    min_epochs=10,
    warmup_epochs=3,
)


class BiLSTMPredictor(nn.Module):
    def __init__(
        self,
        n_features=80,
        hidden=128,
        n_layers=2,
        dropout=0.2,
        n_in: int | None = None,
    ):
        super().__init__()
        # E57 anti-overfit: scale dropout with model size
        effective_dropout = min(0.5, dropout + 0.1 * (hidden / 256))
        n_in = n_in if n_in is not None else n_features
        self.lstm = nn.LSTM(
            n_in,
            hidden,
            n_layers,
            batch_first=True,
            bidirectional=True,
            dropout=effective_dropout,
        )
        self.fc = nn.Sequential(
            nn.Linear(hidden * 2, 64),
            nn.ReLU(),
            nn.Dropout(effective_dropout),
            nn.Linear(64, n_features),
        )

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])


def load_kl8_numbers(cutoff_date=None):
    """Load draws; if cutoff_date given (YYYY-MM-DD), keep only draws strictly before it
    (safe historical backfill — no future leakage).

    Time-axis = ``issue`` (canonical KL8 sequential identifier). Sorting by
    ``issue`` is gap-free and immune to multi-day calendar gaps (春节/国庆),
    whereas sorting by ``date`` would skip 11/5-day holiday gaps."""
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
    hidden: int,
    seed: int,
    training: TrainingConfig,
    covariates: np.ndarray | None = None,
) -> np.ndarray:
    """Train a BiLSTM on per-number occupancy; return the 80-dim probability vector.

    E103: the model predicts *which of the 80 numbers* occur in the next draw
    (multi-hot occupancy, BCE loss), NOT the 20 sorted positions. Regressing the
    sorted positions with MSE collapsed to the order-statistic ladder
    ``E[k]≈k·81/21`` — a fixed evenly-spaced set with zero per-number signal.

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
        # Target = next draw's 80-dim multi-hot occupancy (raw 0/1 for BCE)
        y_list.append(occ[i + window_size])
    X = torch.FloatTensor(np.array(X_list)).to(DEVICE)
    y = torch.FloatTensor(np.array(y_list)).to(DEVICE)

    model = BiLSTMPredictor(n_features=80, hidden=hidden, n_in=n_in).to(DEVICE)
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
    nums,
    window_size,
    hidden=128,
    num_seeds: int = 1,
    label: str = "",
    training: TrainingConfig = DEFAULT_TRAINING,
    covariates: np.ndarray | None = None,
):
    """Train BiLSTM(s) on occupancy and return the 20 predicted numbers (sorted).

    E103: predicts per-number occupancy; the 20 numbers are the top-20 by
    averaged predicted probability across ``num_seeds`` deterministic replicas.
    The output contract (20 sorted ints) is unchanged for downstream consumers.

    ``covariates`` (optional) is the (n_draws, n_cov) per-draw feature matrix
    from :mod:`Tools.feature_synthesis`. When supplied the model input grows from
    80 → 80+n_cov features.
    """
    n_samples = len(nums) - window_size
    if n_samples < 20:
        return None

    effective_label = label or f"h{hidden}_w{window_size}"

    def predict_single(offset: int) -> np.ndarray:
        seed = config_seed(effective_label, seed_offset=offset)
        return _continuous_prediction(
            nums, window_size, hidden, seed, training, covariates=covariates
        )

    probs = ensemble_predict(predict_single, num_seeds=num_seeds)  # 80-dim avg prob
    return occupancy_to_nums(probs, k=20)


def run_predictions(
    target_date=None,
    cutoff_date=None,
    num_seeds: int = 1,
    with_covariates: bool = False,
    label_suffix: str = "",
):
    print("=" * 60)
    print("  KL8 LSTM Multi-Window Predictor (PyTorch)")
    print("=" * 60)

    # If cutoff_date omitted but target_date given, auto-use target_date as cutoff
    # (train strictly before the target prediction date — prevents leakage on backfill).
    if cutoff_date is None and target_date is not None:
        cutoff_date = target_date
    nums, dates = load_kl8_numbers(cutoff_date=cutoff_date)
    if cutoff_date:
        print(f"  Cutoff (< {cutoff_date}): {len(nums)} draws used")
    print(f"  Data: {len(nums)} draws ({dates[0]} ~ {dates[-1]})")
    print(f"  Device: {DEVICE}")

    # Phase 2: build covariate matrix from feature_synthesis when requested.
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
    print(f"  Windows: {WINDOWS}")
    print(f"  Hidden sizes: {HIDDEN_SIZES}")
    print(f"  Seeds per config: {num_seeds}  (E58 deterministic)")
    if label_suffix:
        print(f"  Label suffix: {label_suffix}")

    # Determine max hidden size that fits in GPU
    n_in_check = 80 + (covariates.shape[1] if covariates is not None else 0)
    viable_hiddens = []
    for h in HIDDEN_SIZES:
        try:
            torch.cuda.empty_cache() if torch.cuda.is_available() else None
            test_model = BiLSTMPredictor(n_features=80, hidden=h, n_in=n_in_check).to(
                DEVICE
            )
            test_x = torch.randn(2, 10, n_in_check).to(DEVICE)
            _ = test_model(test_x)
            del test_model, test_x
            torch.cuda.empty_cache() if torch.cuda.is_available() else None
            viable_hiddens.append(h)
            print(f"  ✓ hidden={h} OK")
        except (RuntimeError, torch.cuda.OutOfMemoryError):
            print(f"  ✗ hidden={h} OOM, skip")
            torch.cuda.empty_cache() if torch.cuda.is_available() else None

    if not viable_hiddens:
        viable_hiddens = [64]

    results = {}
    # Full grid: every hidden size × every window
    total = len(viable_hiddens) * len(WINDOWS)
    done = 0
    for h in viable_hiddens:
        for w in WINDOWS:
            done += 1
            key = f"h{h}_w{w}"
            label_with_suffix = key if not label_suffix else f"{key}_{label_suffix}"
            print(f"\n  [{done}/{total}] {label_with_suffix}...", end=" ", flush=True)
            try:
                torch.cuda.empty_cache() if torch.cuda.is_available() else None
                pred = train_and_predict(
                    nums,
                    w,
                    hidden=h,
                    num_seeds=num_seeds,
                    # E152: seed from the base key so a _cov twin differs from
                    # its plain twin only by the covariates.
                    label=key,
                    covariates=covariates,
                )
                if pred:
                    results[key] = pred
                    print("OK")
                else:
                    print("SKIP")
            except (RuntimeError, torch.cuda.OutOfMemoryError) as exc:
                torch.cuda.empty_cache() if torch.cuda.is_available() else None
                if not is_oom_error(exc):
                    # E152: a real bug used to be reported as OOM with no message.
                    print(f"[ERROR] {label_with_suffix}: {type(exc).__name__}: {exc}")
                    continue
                print(f"OOM, skip h={h}")
                break  # Skip remaining windows for this hidden size

    if not results:
        print("\n  No predictions!")
        return None

    # Save CSV (wide format)
    out_dir = PRED_BASE / target_date
    out_dir.mkdir(parents=True, exist_ok=True)

    def _sort_key(wkey: str) -> tuple[int, int]:
        # Parse "hX_wY" → (X hidden first, Y window second)
        try:
            hpart, wpart = wkey.split("_")
            return (int(hpart[1:]), int(wpart[1:]))
        except (ValueError, IndexError):
            return (9999, 9999)

    rows = []
    for wkey in sorted(results.keys(), key=_sort_key):
        nums_list = results[wkey]
        row = {"window": wkey}
        for i, n in enumerate(nums_list):
            row[f"num_{i + 1}"] = n
        rows.append(row)
    df_out = pd.DataFrame(rows)
    csv_name = (
        f"lstm_predictions_{label_suffix}.csv"
        if label_suffix
        else "lstm_predictions.csv"
    )
    csv_path = out_dir / csv_name
    df_out.to_csv(csv_path, index=False)
    print(f"\n  Saved: {csv_path}")

    # Consensus
    all_preds = Counter()
    for nums_list in results.values():
        for n in nums_list:
            all_preds[n] += 1

    # Save markdown
    md_name = (
        f"LSTM_PREDICTIONS_{label_suffix}.md" if label_suffix else "LSTM_PREDICTIONS.md"
    )
    md_path = out_dir / md_name
    with open(md_path, "w") as f:
        f.write(f"# KL8 LSTM Multi-Window Predictions — {target_date}\n\n")
        f.write("Model: Bidirectional LSTM (PyTorch)\n")
        f.write(
            f"Hidden sizes: {viable_hiddens} | Windows: {WINDOWS} | Data: {len(nums)} draws\n\n"
        )

        # Wide table
        f.write("| Window |")
        for i in range(1, 21):
            f.write(f" #{i} |")
        f.write("\n|--------|")
        for _ in range(20):
            f.write("-----|")
        f.write("\n")
        for wkey, nums_list in results.items():
            f.write(f"| **{wkey}** |")
            for n in nums_list[:20]:
                f.write(f" {n:2d} |")
            f.write("\n")

        # Consensus
        f.write("\n## 多窗口共识\n\n")
        for thresh in [5, 4, 3, 2]:
            consensus = sorted(n for n, c in all_preds.items() if c >= thresh)
            if consensus:
                f.write(
                    f"- **≥{thresh}窗口共识 ({len(consensus)}个)**: "
                    f"{', '.join(f'{n:02d}' for n in consensus)}\n"
                )

        # Frequency table
        f.write("\n## 号码频率\n\n")
        f.write("| 号码 | 出现窗口数 |\n|------|----------|\n")
        for n, c in all_preds.most_common(30):
            bar = "█" * c
            f.write(f"| {n:02d} | {c}/{len(results)} {bar} |\n")

        # ---------- Top-3 historical + day-level consensus diagnostic ----------
        n_cfg = len(results)

        # Pairwise overlap across configs (symmetric, 20-number sets)
        pred_sets = [set(v) for v in results.values()]
        overlaps: list[int] = []
        for i in range(len(pred_sets)):
            for j in range(i + 1, len(pred_sets)):
                overlaps.append(len(pred_sets[i] & pred_sets[j]))
        pairwise_mean = sum(overlaps) / len(overlaps) if overlaps else 0.0

        full_cons = sum(1 for _, c in all_preds.items() if c == n_cfg)
        hi_cons_thresh = max(1, int(n_cfg * 0.75))
        hi_cons = sum(1 for _, c in all_preds.items() if c >= hi_cons_thresh)

        # 24天回测经验阈值 (bootstrap, grand mean ge8 rate = 9.78%):
        # 聚集日 pairwise_mean >= 8.5 → 期望 5+ configs >= 8
        # 标准日 pairwise_mean 7-8.5 → 期望 1-3 configs >= 8
        # 低共识日 pairwise_mean < 7 → 期望 0-2 configs >= 8
        if pairwise_mean >= 8.5:
            tier = "🟢 聚集日 — 历史类似日 ≥8 命中期望 5+ configs"
        elif pairwise_mean >= 7.0:
            tier = "🟡 标准日 — 历史类似日 ≥8 命中期望 1-3 configs"
        else:
            tier = "🔴 低共识日 — 历史类似日 ≥8 命中期望 0-2 configs (运气主导)"

        f.write("\n## 今日押注推荐 (基于 24 天实证 bootstrap)\n\n")
        f.write("### 日级共识诊断\n\n")
        f.write(f"- 40 配置**完全共识**号码: **{full_cons}** 个 (历史中位数 0)\n")
        f.write(f"- ≥{hi_cons_thresh}/{n_cfg} **高共识**号码: **{hi_cons}** 个\n")
        f.write(f"- 配置**两两重叠均值**: **{pairwise_mean:.1f}/20** (聚集日 ≥8.5)\n")
        f.write(f"- **今日分级**: {tier}\n\n")

        # Top-3 historical (p<0.05 significant), with empirical rates
        top3 = [
            ("h512_w50", "27.3%", "4.5%", "p=0.014 **"),
            ("h512_w15", "25.0%", "12.5%", "p=0.027 **"),
            ("h256_w10", "20.8%", "0.0%", "p=0.088 *"),
        ]
        f.write("### Top-3 历史显著配置 (24 天实证)\n\n")
        f.write("| 配置 | ≥8 率 | ≥9 率 | 显著性 | 今日预测 |\n")
        f.write("|------|------|------|--------|----------|\n")
        for cfg, r8, r9, sig in top3:
            preds_today = results.get(cfg)
            if preds_today:
                nums_str = ", ".join(f"{n:02d}" for n in preds_today)
            else:
                nums_str = "(未生成)"
            f.write(f"| **{cfg}** | {r8} | {r9} | {sig} | {nums_str} |\n")

        f.write(
            "\n### Top-3 组合策略 (12/24 天 = 50.0% 至少一个 ≥8, 历史 mean_max=7.38)\n\n"
        )
        top3_keys = [k for k, *_ in top3 if k in results]
        if top3_keys:
            combined = set()
            for k in top3_keys:
                combined |= set(results[k])
            f.write(
                f"**3 config 并集** ({len(combined)} 个号码): {', '.join(f'{n:02d}' for n in sorted(combined))}\n\n"
            )

        # Top-5 for tail coverage
        top5_keys = ["h512_w50", "h512_w15", "h256_w10", "h256_w20", "h64_w40"]
        top5_present = [k for k in top5_keys if k in results]
        if top5_present:
            combined5 = set()
            for k in top5_present:
                combined5 |= set(results[k])
            f.write(
                "### Top-5 组合策略 (14/24 天 = 58.3% 至少一个 ≥8, +h256_w20+h64_w40 扩 ≥9 覆盖)\n\n"
            )
            f.write(
                f"**5 config 并集** ({len(combined5)} 个号码): "
                f"{', '.join(f'{n:02d}' for n in sorted(combined5))}\n\n"
            )

        f.write("### 铁律\n\n")
        f.write("1. **昨天最佳 ≠ 今天最佳** (21 对连续日, 0% 重复, 反预测)\n")
        f.write(
            "2. **≥8 命中是日级别现象** (mean_hits vs ge8_count r=+0.86), 不是配置优劣\n"
        )
        f.write("3. **低共识日放弃单押**, 押 top-3/top-5 组合扩覆盖\n")

        f.write("\n> LSTM仅作参考信号, 不保证预测精度。\n")

    print(f"  Saved: {md_path}")

    # Print consensus
    print("\n  === 多窗口共识 ===")
    for thresh in [5, 4, 3]:
        consensus = sorted(n for n, c in all_preds.items() if c >= thresh)
        if consensus:
            print(f"  ≥{thresh}窗口: {consensus}")

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", type=str, default=None)
    parser.add_argument(
        "--cutoff",
        type=str,
        default=None,
        help="Only use draws strictly before this YYYY-MM-DD (backfill safety). "
        "Defaults to --date if omitted.",
    )
    parser.add_argument(
        "--num-seeds",
        type=int,
        default=1,
        help="Train N deterministic seeds per config and average predictions. "
        "1=fast daily (default); 3=higher-quality weekly run.",
    )
    parser.add_argument(
        "--with-covariates",
        action="store_true",
        help="Phase 2: concatenate per-draw covariates "
        "(dow_sin/cos, tail_imb, zone_imb, repeat_prev) to the model input.",
    )
    parser.add_argument(
        "--label-suffix",
        type=str,
        default="",
        help="Suffix appended to config labels and output filenames so the "
        "covariate run does not overwrite baseline outputs (e.g. 'cov').",
    )
    args = parser.parse_args()
    run_predictions(
        args.date,
        cutoff_date=args.cutoff,
        num_seeds=args.num_seeds,
        with_covariates=args.with_covariates,
        label_suffix=args.label_suffix,
    )
