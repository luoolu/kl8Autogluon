"""Smoke tests for E57 grid expansion in LSTM/xLSTM predictors.

These tests do not train models (too slow for unit tests). They verify the
constants match the E57 plan so accidental regressions show up immediately.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path


def _load(module_name: str):
    path = Path(__file__).resolve().parents[1] / "Tools" / f"{module_name}.py"
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    # xlstm_predictor imports torch/xlstm; skip execution by patching sys.modules stubs if absent.
    # Simpler: read the source and inspect constants textually for xlstm.
    return spec, module, path


def _read_constant(path: Path, name: str):
    """Extract a module-level assignment `<name> = <list>` from source without executing."""
    import ast

    tree = ast.parse(path.read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == name:
                    return ast.literal_eval(node.value)
    raise KeyError(f"{name} not found in {path}")


def test_lstm_grid_has_e57_short_windows() -> None:
    """LSTM WINDOWS must include E57 short-window additions {3, 7, 8, 12}."""
    _, _, path = _load("lstm_predictor")
    windows = _read_constant(path, "WINDOWS")

    for w in (3, 7, 8, 12):
        assert w in windows, f"missing E57 short window {w}"
    for w in (5, 10, 15, 20, 30, 40, 50, 60):
        assert w in windows, f"regression: dropped legacy window {w}"


def test_lstm_grid_has_e57_hidden_interpolation() -> None:
    """LSTM HIDDEN_SIZES must include E57 interpolated sizes {192, 384, 768}."""
    _, _, path = _load("lstm_predictor")
    hidden = _read_constant(path, "HIDDEN_SIZES")

    for h in (192, 384, 768):
        assert h in hidden, f"missing E57 hidden size {h}"
    for h in (64, 128, 256, 512, 1024):
        assert h in hidden, f"regression: dropped legacy hidden size {h}"


def test_lstm_grid_tries_larger_hidden_first() -> None:
    """HIDDEN_SIZES is iterated in order with OOM fallback; largest first."""
    _, _, path = _load("lstm_predictor")
    hidden = _read_constant(path, "HIDDEN_SIZES")

    assert hidden == sorted(hidden, reverse=True), "hidden sizes must be descending"


def test_xlstm_grid_has_e57_emb_and_windows() -> None:
    """xLSTM grid expansion: emb {64, 96} and windows {7, 12, 40, 50}."""
    _, _, path = _load("xlstm_predictor")
    emb = _read_constant(path, "EMBEDDING_DIMS")
    windows = _read_constant(path, "WINDOWS")

    for e in (64, 96):
        assert e in emb, f"missing E57 emb dim {e}"
    for e in (128, 256, 512, 1024):
        assert e in emb, f"regression: dropped legacy emb dim {e}"
    for w in (7, 12, 40, 50):
        assert w in windows, f"missing E57 window {w}"


def test_grid_total_config_counts() -> None:
    """Expected post-E57 grid sizes (keeps future audits honest)."""
    _, _, lstm_path = _load("lstm_predictor")
    _, _, xlstm_path = _load("xlstm_predictor")

    lstm_hidden = _read_constant(lstm_path, "HIDDEN_SIZES")
    lstm_windows = _read_constant(lstm_path, "WINDOWS")
    xlstm_emb = _read_constant(xlstm_path, "EMBEDDING_DIMS")
    xlstm_windows = _read_constant(xlstm_path, "WINDOWS")

    assert len(lstm_hidden) * len(lstm_windows) == 96, "LSTM grid should be 8×12=96"
    assert len(xlstm_emb) * len(xlstm_windows) == 60, "xLSTM grid should be 6×10=60"
