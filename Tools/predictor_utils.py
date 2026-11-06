"""Shared training utilities for LSTM/xLSTM KL8 predictors (E58 reliability suite).

Before E58, the two predictors drifted on training rigor:
- LSTM: Adam 1e-4, no grad clip, no schedule, no early stop, non-deterministic.
- xLSTM: AdamW 3e-4, grad clip 1.0, no schedule, no early stop, non-deterministic.

E58 consolidates shared primitives here so both predictors get the same
discipline: determinism, gradient clipping, cosine LR schedule, validation-based
early stopping. Ensemble-across-seeds sits on top for variance reduction.
"""

from __future__ import annotations

import hashlib
import os
import random
from dataclasses import dataclass
from typing import Callable, Iterable

import numpy as np
import torch


@dataclass(frozen=True)
class TrainingConfig:
    """All knobs that control training rigor. Defaults favour reliability.
    E57 anti-overfit: weight_decay 1e-4→1e-3, val_fraction 0.1→0.15, patience 10→7."""

    epochs: int = 60
    batch_size: int = 64
    base_lr: float = 3e-4
    weight_decay: float = 1e-3
    grad_clip: float = 1.0
    val_fraction: float = 0.15
    patience: int = 7
    min_epochs: int = 10
    warmup_epochs: int = 3


def config_seed(label: str, base_seed: int = 20260424, seed_offset: int = 0) -> int:
    """Deterministic per-config seed so re-runs are byte-identical.

    Hashing (label, seed_offset) together means a multi-seed ensemble gets
    distinct but deterministic seeds per member.
    """
    digest = hashlib.sha256(f"{label}::{seed_offset}".encode()).hexdigest()
    # Use first 8 hex chars as a 32-bit int, XOR with base_seed for locality.
    return (int(digest[:8], 16) ^ base_seed) & 0xFFFFFFFF


def is_oom_error(exc: BaseException) -> bool:
    """True only for real out-of-memory errors, not any RuntimeError."""
    return (
        isinstance(exc, torch.cuda.OutOfMemoryError)
        or "out of memory" in str(exc).lower()
    )


def set_seed(seed: int) -> None:
    """Seed every RNG source we care about and force deterministic CUDA kernels."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        # Deterministic conv / matmul — small perf cost, large reliability win.
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def cosine_warmup_lr(
    step: int, total: int, warmup: int, base_lr: float, min_lr_frac: float = 0.1
) -> float:
    """Linear warmup for `warmup` steps, then cosine decay to `min_lr_frac * base_lr`.

    Used by ``train_with_early_stopping`` — passed to a LambdaLR scheduler.
    Returning a multiplier (not an absolute LR) since that's what LambdaLR wants.
    """
    if step < warmup:
        return float(step + 1) / max(warmup, 1)
    progress = (step - warmup) / max(total - warmup, 1)
    import math

    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return max(min_lr_frac, cosine)


def make_scheduler(
    optimizer: torch.optim.Optimizer, cfg: TrainingConfig
) -> torch.optim.lr_scheduler.LambdaLR:
    """Cosine schedule with `cfg.warmup_epochs` linear warmup."""
    return torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda epoch: cosine_warmup_lr(
            step=epoch,
            total=cfg.epochs,
            warmup=cfg.warmup_epochs,
            base_lr=cfg.base_lr,
        ),
    )


def split_train_val(
    X: torch.Tensor, y: torch.Tensor, val_fraction: float
) -> tuple[torch.Tensor, ...]:
    """Take the LAST `val_fraction` rows as validation (time-ordered; no shuffle).

    Using tail-as-val matches the forecasting contract: val samples are the
    closest-to-target rows, so early-stopping tracks the metric we actually
    care about (near-term generalisation).
    """
    n = len(X)
    n_val = max(1, int(round(n * val_fraction)))
    n_val = min(n_val, n - 10)  # keep at least 10 training rows
    if n_val < 1:
        return X, y, X[:0], y[:0]
    X_tr, X_val = X[:-n_val], X[-n_val:]
    y_tr, y_val = y[:-n_val], y[-n_val:]
    return X_tr, y_tr, X_val, y_val


def scale_train_only(
    arr: np.ndarray, val_fraction: float, min_train: int = 10
) -> np.ndarray:
    """Column-standardize ``arr`` using statistics from the leading train slice only.

    E115 rigor fix: the pre-E115 predictors ran ``StandardScaler.fit_transform``
    over the FULL history, so the validation tail (used by early stopping)
    leaked its column means/stds into the training inputs. The effect on 0/1
    occupancy columns is tiny, but the honest contract is train-only statistics.

    The tail exclusion mirrors :func:`split_train_val` semantics: the last
    ``val_fraction`` rows are excluded from the fit (keeping at least
    ``min_train`` rows), and the WHOLE array is transformed with those
    train-only statistics. Zero-variance columns divide by 1.0.

    Note: :func:`split_train_val` sizes its validation tail on the number of
    WINDOWS (``T - window_size``), while this fit excludes
    ``round(T * val_fraction)`` raw rows — always >= the window count, so every
    validation TARGET row is guaranteed to be outside the scaling fit
    (conservative in the safe direction).
    """
    arr = np.asarray(arr, dtype=float)
    n = arr.shape[0]
    n_val = max(1, int(round(n * val_fraction)))
    n_val = min(n_val, max(0, n - min_train))
    train = arr[: n - n_val] if n_val > 0 else arr
    mean = train.mean(axis=0)
    std = train.std(axis=0)
    std = np.where(std < 1e-12, 1.0, std)
    return (arr - mean) / std


def train_with_early_stopping(
    model: torch.nn.Module,
    X: torch.Tensor,
    y: torch.Tensor,
    *,
    cfg: TrainingConfig,
    loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    optimizer_factory: Callable[[Iterable[torch.nn.Parameter]], torch.optim.Optimizer]
    | None = None,
    device: torch.device | None = None,
    verbose: bool = False,
) -> dict:
    """Generic training loop shared by LSTM and xLSTM.

    Returns a dict with ``epochs_run``, ``best_val_loss``, ``best_epoch`` so
    callers can surface training diagnostics.
    """
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    optimizer_factory = optimizer_factory or (
        lambda params: torch.optim.AdamW(
            params, lr=cfg.base_lr, weight_decay=cfg.weight_decay
        )
    )

    X_tr, y_tr, X_val, y_val = split_train_val(X, y, cfg.val_fraction)
    optimizer = optimizer_factory(model.parameters())
    scheduler = make_scheduler(optimizer, cfg)

    best_state: dict[str, torch.Tensor] | None = None
    best_val = float("inf")
    best_epoch = -1
    bad_epochs = 0
    batch_size = min(cfg.batch_size, max(1, len(X_tr)))

    for epoch in range(cfg.epochs):
        model.train()
        indices = torch.randperm(len(X_tr), device=X_tr.device)
        for start in range(0, len(X_tr), batch_size):
            idx = indices[start : start + batch_size]
            optimizer.zero_grad()
            pred = model(X_tr[idx])
            loss = loss_fn(pred, y_tr[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()
        scheduler.step()

        # Validation loss
        if len(X_val) == 0:
            val_loss = float("nan")
        else:
            model.eval()
            with torch.no_grad():
                val_loss = float(loss_fn(model(X_val), y_val).item())

        if verbose and (epoch < 3 or epoch % 10 == 0):
            lr_now = optimizer.param_groups[0]["lr"]
            print(f"    epoch={epoch} val_loss={val_loss:.4f} lr={lr_now:.2e}")

        if val_loss < best_val - 1e-6:
            best_val = val_loss
            best_epoch = epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1

        if epoch + 1 >= cfg.min_epochs and bad_epochs >= cfg.patience:
            if verbose:
                print(
                    f"    early stop at epoch={epoch} (best={best_epoch}, val={best_val:.4f})"
                )
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    return {
        "epochs_run": epoch + 1,
        "best_val_loss": best_val,
        "best_epoch": best_epoch,
    }


def ensemble_predict(
    predict_single: Callable[[int], np.ndarray],
    num_seeds: int,
) -> np.ndarray:
    """Average continuous predictions across ``num_seeds`` seeds.

    ``predict_single(seed_offset)`` must return a shape-(n_features,) ndarray of
    continuous predictions (before rounding). The ensemble averages them, which
    reduces per-run variance without changing downstream clamp-and-round logic.
    """
    if num_seeds < 1:
        raise ValueError("num_seeds must be >= 1")
    acc: np.ndarray | None = None
    for offset in range(num_seeds):
        pred = predict_single(offset)
        acc = pred.copy() if acc is None else acc + pred
    assert acc is not None
    return acc / num_seeds


# ── E103: per-number occupancy framing + order-statistic degeneracy guard ─────
#
# The pre-E103 predictors regressed the 20 *sorted* numbers with MSE, whose
# optimum on signal-free data is the per-position mean = the order-statistic
# ladder E[k]≈k·81/21. The fix is to predict per-number occupancy (80-dim
# multi-hot) so outputs are data-driven and vary. These helpers are the shared
# encode/decode + a guard that catches the ladder collapse re-appearing.


def order_stat_ladder(n_pool: int = 80, n_draw: int = 20) -> np.ndarray:
    """Expected k-th order statistic of ``n_draw`` uniform draws from 1..n_pool."""
    return np.array(
        [round(k * (n_pool + 1) / (n_draw + 1)) for k in range(1, n_draw + 1)],
        dtype=float,
    )


def nums_to_occupancy(nums, n_pool: int = 80) -> np.ndarray:
    """Sorted draw numbers -> multi-hot occupancy (0/1).

    Accepts a single draw (1D ``(k,)``) -> ``(n_pool,)`` or a stack
    (2D ``(T,k)``) -> ``(T, n_pool)``.
    """
    is_1d = np.ndim(nums) == 1
    arr = np.atleast_2d(np.asarray(nums))
    occ = np.zeros((arr.shape[0], n_pool), dtype=float)
    for t in range(arr.shape[0]):
        for v in arr[t]:
            iv = int(v)
            if 1 <= iv <= n_pool:
                occ[t, iv - 1] = 1.0
    return occ[0] if is_1d else occ


def occupancy_to_nums(scores, k: int = 20) -> list[int]:
    """Top-``k`` numbers (1-based) by score, returned **sorted ascending**.

    Selection is stable on ``(-score, index)`` so equal scores prefer the
    smaller number; ``scores`` is a per-number vector (probabilities or logits).
    """
    scores = np.asarray(scores, dtype=float)
    order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
    return sorted(i + 1 for i in order[:k])


def ladder_mad(nums, n_pool: int = 80) -> float:
    """Mean absolute deviation of a sorted pool from the order-statistic ladder."""
    s = np.sort(np.asarray(list(nums), dtype=float))
    lad = order_stat_ladder(n_pool, len(s))
    return float(np.mean(np.abs(s - lad)))


def is_order_stat_ladder(nums, max_mad: float = 1.0, n_pool: int = 80) -> bool:
    """True if a pool is (near) the degenerate evenly-spaced order-statistic ladder.

    The collapsed LSTM/xLSTM output sits within ~0.5 of the ladder (MAD≈0.0–0.45);
    a genuinely data-driven pool deviates far more (real draws ≈4, occupancy
    top-20 ≥2). Threshold 1.0 cleanly separates the two. Used to guard against
    the E103 order-statistic collapse re-appearing.
    """
    return ladder_mad(nums, n_pool=n_pool) < max_mad
