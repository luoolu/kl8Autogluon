"""E152: a _cov config must share its seed label with its plain twin.

The seed used to hash the suffixed label, so plain-vs-cov differences mixed the
covariates with a seed change (same seed differs 13/20, different seed 12/20).
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@pytest.mark.parametrize(
    ("module_name", "kwargs"),
    [
        ("Tools.lstm_predictor", {}),
        ("Tools.xlstm_predictor", {"embedding_dims": [64], "windows": [5]}),
    ],
)
def test_seed_label_ignores_the_suffix(module_name, kwargs, monkeypatch, tmp_path):
    module = importlib.import_module(module_name)
    if module_name == "Tools.lstm_predictor":
        monkeypatch.setattr(module, "HIDDEN_SIZES", [64])
        monkeypatch.setattr(module, "WINDOWS", [5])
    monkeypatch.setattr(module, "PRED_BASE", tmp_path)
    seen = []

    def fake_train(*_args, label="", **_kw):
        seen.append(label)
        return list(range(1, 21))

    monkeypatch.setattr(module, "train_and_predict", fake_train)
    module.run_predictions(target_date="2026-11-06", label_suffix="cov", **kwargs)
    module.run_predictions(target_date="2026-11-06", **kwargs)
    assert len(seen) == 2
    assert seen[0] == seen[1]
