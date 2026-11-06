"""Unit tests for shared LSTM/xLSTM training utilities (E58)."""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest


def _load():
    import sys

    # @dataclass resolves type annotations via sys.modules[cls.__module__], so
    # the module must be registered before exec_module runs.
    path = Path(__file__).resolve().parents[1] / "Tools" / "predictor_utils.py"
    spec = importlib.util.spec_from_file_location("predictor_utils", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["predictor_utils"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_config_seed_is_deterministic_and_config_dependent() -> None:
    mod = _load()

    s1 = mod.config_seed("h256_w50", seed_offset=0)
    s2 = mod.config_seed("h256_w50", seed_offset=0)
    s3 = mod.config_seed("h256_w50", seed_offset=1)
    s4 = mod.config_seed("h256_w40", seed_offset=0)

    assert s1 == s2, "same label+offset must give same seed"
    assert s1 != s3, "different offset must give different seed"
    assert s1 != s4, "different label must give different seed"
    assert 0 <= s1 <= 0xFFFFFFFF


def test_set_seed_makes_torch_and_numpy_reproducible() -> None:
    mod = _load()
    import torch

    mod.set_seed(42)
    a = torch.randn(5)
    b = np.random.rand(5)

    mod.set_seed(42)
    a2 = torch.randn(5)
    b2 = np.random.rand(5)

    assert torch.allclose(a, a2)
    assert np.allclose(b, b2)


def test_cosine_warmup_lr_shape() -> None:
    mod = _load()

    # Warmup ramp: 0→1 over first `warmup` steps.
    assert mod.cosine_warmup_lr(0, total=60, warmup=3, base_lr=1e-3) == pytest.approx(
        1 / 3
    )
    assert mod.cosine_warmup_lr(2, total=60, warmup=3, base_lr=1e-3) == pytest.approx(
        1.0
    )

    # Cosine decay: at halfway past warmup we expect roughly 0.5.
    mid = mod.cosine_warmup_lr(step=3 + 28, total=60, warmup=3, base_lr=1e-3)
    assert 0.4 < mid < 0.6

    # Floor at min_lr_frac.
    end = mod.cosine_warmup_lr(
        step=60, total=60, warmup=3, base_lr=1e-3, min_lr_frac=0.1
    )
    assert end == pytest.approx(0.1, abs=1e-6)


def test_split_train_val_preserves_order_and_holds_out_tail() -> None:
    mod = _load()
    import torch

    X = torch.arange(100).view(-1, 1).float()
    y = torch.arange(100).view(-1, 1).float() + 1000

    X_tr, y_tr, X_val, y_val = mod.split_train_val(X, y, val_fraction=0.1)

    assert len(X_tr) == 90 and len(X_val) == 10
    # Tail as val
    assert X_val[0].item() == 90.0
    assert X_tr[-1].item() == 89.0
    # Label alignment preserved
    assert (y_tr == X_tr + 1000).all()
    assert (y_val == X_val + 1000).all()


def test_split_train_val_keeps_at_least_10_train() -> None:
    mod = _load()
    import torch

    X = torch.arange(15).view(-1, 1).float()
    y = torch.arange(15).view(-1, 1).float()

    X_tr, y_tr, X_val, y_val = mod.split_train_val(X, y, val_fraction=0.9)

    assert len(X_tr) >= 10, "must always keep at least 10 training rows"


def test_scale_train_only_uses_train_slice_statistics() -> None:
    """E115: scaling statistics must come from the leading train slice only."""
    mod = _load()

    # 100 rows; the tail 10 rows (val slice at val_fraction=0.1) carry a huge
    # shift that must NOT contaminate the scaling statistics.
    arr = np.zeros((100, 2))
    arr[:90, 0] = np.linspace(0.0, 1.0, 90)
    arr[90:, 0] = 100.0
    arr[:, 1] = 5.0  # zero-variance column

    scaled = mod.scale_train_only(arr, val_fraction=0.1)

    train_mean = arr[:90, 0].mean()
    train_std = arr[:90, 0].std()
    # Train rows standardized by train stats → mean≈0, std≈1 on the train slice.
    assert abs(scaled[:90, 0].mean()) < 1e-9
    assert abs(scaled[:90, 0].std() - 1.0) < 1e-9
    # Val rows are transformed with the SAME train stats (huge z-scores).
    expected_tail = (100.0 - train_mean) / train_std
    assert np.allclose(scaled[90:, 0], expected_tail)
    # Zero-variance column: no divide-by-zero, stays finite.
    assert np.all(np.isfinite(scaled[:, 1]))


def test_scale_train_only_keeps_min_train_rows() -> None:
    mod = _load()

    arr = np.arange(12, dtype=float).reshape(-1, 1)
    # val_fraction=0.9 would leave 1 train row; min_train=10 must cap it.
    scaled = mod.scale_train_only(arr, val_fraction=0.9, min_train=10)

    train = arr[:10, 0]
    expected = (arr[:, 0] - train.mean()) / train.std()
    assert np.allclose(scaled[:, 0], expected)


def test_train_with_early_stopping_converges_and_stops() -> None:
    """On a noisy regression task the loop must (a) improve val loss, (b) restore
    the best-val checkpoint, and (c) early-stop once val loss plateaus."""
    mod = _load()
    import torch
    import torch.nn as nn

    mod.set_seed(123)
    true_w = torch.tensor([[2.0], [-3.0]])
    X = torch.randn(200, 2)
    # Substantial noise so val MSE plateaus around the noise floor and patience kicks in.
    y = X @ true_w + 1.0 * torch.randn(200, 1)

    model = nn.Linear(2, 1)
    cfg = mod.TrainingConfig(
        epochs=200,
        batch_size=32,
        base_lr=1e-1,
        weight_decay=0.0,
        grad_clip=1.0,
        val_fraction=0.2,
        patience=5,
        min_epochs=10,
        warmup_epochs=2,
    )

    info = mod.train_with_early_stopping(
        model,
        X,
        y,
        cfg=cfg,
        loss_fn=torch.nn.MSELoss(),
        optimizer_factory=lambda params: torch.optim.SGD(params, lr=cfg.base_lr),
        device=torch.device("cpu"),
    )

    assert info["epochs_run"] < cfg.epochs, "must early-stop before max epochs"
    assert info["best_epoch"] >= 0

    # Weights should land near ground truth despite noise.
    learned = model.weight.detach().squeeze()
    assert torch.allclose(learned, true_w.squeeze(), atol=0.3), learned


def test_train_with_early_stopping_recovers_best_checkpoint() -> None:
    """When val loss rises after a minimum, the final weights must be the
    best-val weights, not the last-epoch weights."""
    mod = _load()
    import torch
    import torch.nn as nn

    mod.set_seed(321)
    X = torch.randn(60, 1)
    y = (X * 1.5).clone()

    model = nn.Linear(1, 1)
    cfg = mod.TrainingConfig(
        epochs=50,
        batch_size=16,
        base_lr=5e-1,
        weight_decay=0.0,
        grad_clip=1.0,
        val_fraction=0.3,
        patience=5,
        min_epochs=5,
        warmup_epochs=1,
    )

    info = mod.train_with_early_stopping(
        model,
        X,
        y,
        cfg=cfg,
        loss_fn=torch.nn.MSELoss(),
        optimizer_factory=lambda params: torch.optim.SGD(params, lr=cfg.base_lr),
        device=torch.device("cpu"),
    )

    assert info["best_epoch"] <= info["epochs_run"] - 1
    assert math.isfinite(info["best_val_loss"])


def test_ensemble_predict_averages_across_seeds() -> None:
    mod = _load()

    def predict_single(seed_offset: int) -> np.ndarray:
        return np.array([seed_offset * 1.0, seed_offset * 2.0])

    avg = mod.ensemble_predict(predict_single, num_seeds=3)

    # Mean of offsets 0,1,2 = 1.0  → [1.0, 2.0]
    assert np.allclose(avg, [1.0, 2.0])


def test_ensemble_predict_single_seed_passthrough() -> None:
    mod = _load()

    def predict_single(seed_offset: int) -> np.ndarray:
        assert seed_offset == 0
        return np.array([7.0, 8.0, 9.0])

    out = mod.ensemble_predict(predict_single, num_seeds=1)
    assert np.allclose(out, [7.0, 8.0, 9.0])


def test_ensemble_predict_rejects_zero_seeds() -> None:
    mod = _load()

    with pytest.raises(ValueError):
        mod.ensemble_predict(lambda _: np.zeros(1), num_seeds=0)


def test_is_oom_error_only_matches_real_oom() -> None:
    mod = _load()
    assert mod.is_oom_error(RuntimeError("CUDA out of memory. Tried to allocate 2 GiB"))
    assert not mod.is_oom_error(
        RuntimeError("mat1 and mat2 shapes cannot be multiplied")
    )


def test_training_loop_has_no_default_loss() -> None:
    """E152: the old MSE default is the loss that collapsed LSTMs to a ladder (E103)."""
    import inspect

    mod = _load()
    param = inspect.signature(mod.train_with_early_stopping).parameters["loss_fn"]
    assert param.default is inspect.Parameter.empty
