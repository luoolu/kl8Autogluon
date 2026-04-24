"""End-to-end determinism smoke test for the LSTM predictor (E58).

This test is marked ``slow`` since it actually trains a tiny BiLSTM. Run it
manually via ``pytest -m slow tests/test_lstm_determinism.py``.

Purpose: confirm that the LSTM predictor produces byte-identical outputs when
the same config is invoked twice. Without determinism, backtests are noisy
and seeded experiments become irreproducible.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _load_lstm():
    # Ensure Tools/ is on path so `from Tools.predictor_utils import ...` works.
    sys.path.insert(0, str(PROJECT_ROOT))

    # Load predictor_utils under its expected name first (dataclass needs sys.modules).
    utils_path = PROJECT_ROOT / "Tools" / "predictor_utils.py"
    spec_u = importlib.util.spec_from_file_location("Tools.predictor_utils", utils_path)
    mod_u = importlib.util.module_from_spec(spec_u)
    sys.modules["Tools.predictor_utils"] = mod_u
    # Also register a stub "Tools" package if missing.
    if "Tools" not in sys.modules:
        tools_pkg = importlib.util.module_from_spec(
            importlib.util.spec_from_loader("Tools", loader=None)
        )
        tools_pkg.__path__ = [str(PROJECT_ROOT / "Tools")]
        sys.modules["Tools"] = tools_pkg
    spec_u.loader.exec_module(mod_u)

    lstm_path = PROJECT_ROOT / "Tools" / "lstm_predictor.py"
    spec_l = importlib.util.spec_from_file_location("lstm_predictor", lstm_path)
    mod_l = importlib.util.module_from_spec(spec_l)
    sys.modules["lstm_predictor"] = mod_l
    spec_l.loader.exec_module(mod_l)
    return mod_l


def _synthetic_draws(n_draws: int = 150, seed: int = 2026) -> np.ndarray:
    """Synthesize KL8-shaped draws: each row = 20 distinct ints in [1,80]."""
    rng = np.random.default_rng(seed)
    out = np.zeros((n_draws, 20), dtype=float)
    for i in range(n_draws):
        out[i] = np.sort(rng.choice(80, size=20, replace=False) + 1)
    return out


def test_lstm_same_config_same_numbers() -> None:
    mod = _load_lstm()

    nums = _synthetic_draws()
    # Small model so the test is fast.
    small_cfg = mod.TrainingConfig(
        epochs=15, batch_size=16, base_lr=1e-3, weight_decay=0.0,
        grad_clip=1.0, val_fraction=0.1, patience=5, min_epochs=5, warmup_epochs=1,
    )

    p1 = mod.train_and_predict(nums, window_size=5, hidden=32, num_seeds=1,
                                label="h32_w5", training=small_cfg)
    p2 = mod.train_and_predict(nums, window_size=5, hidden=32, num_seeds=1,
                                label="h32_w5", training=small_cfg)

    assert p1 is not None and p2 is not None
    assert len(p1) == 20 and len(p2) == 20
    assert p1 == p2, f"expected byte-identical outputs, got p1={p1} p2={p2}"


def test_lstm_different_labels_diverge() -> None:
    mod = _load_lstm()

    nums = _synthetic_draws()
    small_cfg = mod.TrainingConfig(
        epochs=15, batch_size=16, base_lr=1e-3, weight_decay=0.0,
        grad_clip=1.0, val_fraction=0.1, patience=5, min_epochs=5, warmup_epochs=1,
    )

    p_a = mod.train_and_predict(nums, window_size=5, hidden=32, num_seeds=1,
                                 label="alpha", training=small_cfg)
    p_b = mod.train_and_predict(nums, window_size=5, hidden=32, num_seeds=1,
                                 label="beta", training=small_cfg)

    # Different labels → different seeds → almost never identical 20-sets.
    assert set(p_a) != set(p_b)


def test_lstm_multi_seed_ensemble_is_deterministic() -> None:
    mod = _load_lstm()

    nums = _synthetic_draws()
    small_cfg = mod.TrainingConfig(
        epochs=10, batch_size=16, base_lr=1e-3, weight_decay=0.0,
        grad_clip=1.0, val_fraction=0.1, patience=3, min_epochs=3, warmup_epochs=1,
    )

    p1 = mod.train_and_predict(nums, window_size=5, hidden=32, num_seeds=3,
                                label="h32_w5", training=small_cfg)
    p2 = mod.train_and_predict(nums, window_size=5, hidden=32, num_seeds=3,
                                label="h32_w5", training=small_cfg)

    assert p1 == p2, f"3-seed ensemble must be deterministic, got p1={p1} p2={p2}"
