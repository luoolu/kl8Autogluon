"""Tests for Tools/timestral_predictor.py (E154 tracking stream).

Timestral-209M (Mistral, 2026-10) was the only E154 arm that passed the quality
checks (scores sum to ~20, no echo of the previous draw). It failed the
pre-registered skill test (top-10 2.507 vs 2.5, BH q .88), so it ships as a
tracking stream only. The model itself is never loaded here.
"""

from __future__ import annotations

import csv
import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def tp():
    spec = importlib.util.spec_from_file_location(
        "timestral_predictor", ROOT / "Tools" / "timestral_predictor.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_score_is_quantile_mean_not_median(tp):
    # Bernoulli(0.25)-like fan: median 0, mean of quantiles 0.25.
    q = torch.tensor([[0.0] * 15 + [1.0] * 5, [0.0] * 20])
    s = tp.quantile_mean_scores(q)
    assert s.tolist() == pytest.approx([0.25, 0.0])


def test_scores_are_clipped_and_sorted(tp):
    q = torch.tensor([[1.5, -0.5, 0.5, 0.5]])  # unsorted, out of [0, 1]
    assert tp.quantile_mean_scores(q).tolist() == pytest.approx([0.5])


def test_context_uses_only_rows_before_target(tp):
    hist = np.zeros((3000, 80), dtype=np.float32)
    hist[-1, :20] = 1
    uni = tp.build_context(hist, multivariate=False)
    mv = tp.build_context(hist, multivariate=True)
    assert uni.shape == (80, 1, tp.CONTEXT_LEN)
    assert mv.shape == (1, 80, tp.CONTEXT_LEN)
    assert uni[:20, 0, -1].sum() == 20  # last row of history is the last column


def test_calibration_gate_drops_non_probabilities(tp, capsys):
    ok = {n: 0.25 for n in range(1, 81)}
    bad = {n: 0.1 for n in range(1, 81)}  # sums to 8
    kept = tp.drop_uncalibrated({"Timestral_uni": ok, "Timestral_mv": bad})
    assert set(kept) == {"Timestral_uni"}
    assert "Timestral_mv" in capsys.readouterr().out


def test_writers_match_downstream_schema(tp, tmp_path):
    scores = {"Timestral_uni": {n: n / 100 for n in range(1, 81)}}
    pred = tp.write_predictions_csv(tmp_path, scores)
    rows = list(csv.DictReader(pred.open()))
    assert list(rows[0]) == ["model"] + [f"num_{i}" for i in range(1, 21)]
    assert sorted(int(rows[0][f"num_{i}"]) for i in range(1, 21)) == list(range(61, 81))
    sc = tp.write_scores_csv(tmp_path, scores)
    header = next(csv.reader(sc.open()))
    assert header == ["model"] + [f"num_{n:03d}" for n in range(1, 81)]


def test_all_methods_summary_reads_the_stream(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location(
        "gams", ROOT / "Tools" / "generate_all_methods_summary.py"
    )
    gams = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gams)
    (tmp_path / "timestral_predictions.csv").write_text(
        "model," + ",".join(f"num_{i}" for i in range(1, 21)) + "\n"
        "Timestral_uni," + ",".join(str(i) for i in range(1, 21)) + "\n"
    )
    rows = gams.load_timestral_predictions(str(tmp_path))
    assert rows == [
        {
            "method": "FM_Timestral_uni",
            "category": "FoundationTS",
            "size": 20,
            "numbers": list(range(1, 21)),
        }
    ]
