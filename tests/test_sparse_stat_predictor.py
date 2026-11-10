"""Unit tests for ``Tools/sparse_stat_predictor`` (E90).

These tests do **not** train AutoGluon models (too slow for CI) — they cover:
  * binary matrix construction from a synthetic kl8 csv
  * cutoff-date leakage safety
  * TimeSeriesDataFrame conversion (item ids, ordering)
  * top-K extraction with stable tie-break
  * CSV writer schemas (matches lstm_predictions.csv convention + new sparse_scores.csv)

The actual AG fit/predict path is exercised via an end-to-end smoke run gated
by the ``KL8_RUN_SLOW`` env var.
"""

from __future__ import annotations

import csv
import importlib.util
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]
PRED_PATH = REPO_ROOT / "Tools" / "sparse_stat_predictor.py"


@pytest.fixture(scope="module")
def sparse_module(tmp_path_factory):
    """Load sparse_stat_predictor with DATA_FILE pointed to a synthetic csv."""
    spec = importlib.util.spec_from_file_location("sparse_stat_predictor", PRED_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_synthetic_kl8(path: Path, *, n_draws: int, seed: int = 0) -> None:
    """Create a kl8_data.csv with ``n_draws`` random valid draws."""
    rng = np.random.default_rng(seed)
    rows = []
    for d in range(n_draws):
        chosen = sorted(rng.choice(np.arange(1, 81), size=20, replace=False).tolist())
        date = f"2025-{((d // 28) % 12) + 1:02d}-{(d % 28) + 1:02d}"
        row = {"issue": 2025001 + d, "date": date}
        for i, n in enumerate(chosen, start=1):
            row[f"num_{i}"] = n
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(path, index=False)


def test_binary_matrix_shape_and_rate(tmp_path, sparse_module):
    csv_path = tmp_path / "synthetic_kl8.csv"
    _write_synthetic_kl8(csv_path, n_draws=300, seed=42)

    binary, dates = sparse_module.load_kl8_binary_matrix(data_path=csv_path)

    assert binary.shape == (300, 80)
    # Every draw selects exactly 20 numbers, so row-wise sum is always 20.
    assert (binary.sum(axis=1) == 20).all()
    # Per-number average over 300 random draws should be near 25%.
    rates = binary.mean(axis=0)
    assert (rates > 0.10).all() and (rates < 0.40).all()
    assert len(dates) == 300


def test_cutoff_strictly_excludes_target_date(tmp_path, sparse_module):
    csv_path = tmp_path / "synthetic_kl8.csv"
    _write_synthetic_kl8(csv_path, n_draws=120, seed=7)

    full_binary, full_dates = sparse_module.load_kl8_binary_matrix(data_path=csv_path)
    cutoff = full_dates[60]
    cut_binary, cut_dates = sparse_module.load_kl8_binary_matrix(
        data_path=csv_path, cutoff_date=cutoff
    )

    # Strict < cutoff: 60 entries (dates[0..59]) must remain.
    assert len(cut_dates) == 60
    assert all(d < cutoff for d in cut_dates)
    # Cut data must equal the prefix of full data.
    np.testing.assert_array_equal(cut_binary, full_binary[:60])


def test_build_timeseries_dataframe_structure(tmp_path, sparse_module):
    csv_path = tmp_path / "synthetic_kl8.csv"
    _write_synthetic_kl8(csv_path, n_draws=80, seed=123)
    binary, _ = sparse_module.load_kl8_binary_matrix(data_path=csv_path)

    ts_df, items = sparse_module.build_timeseries_dataframe(binary)

    assert len(items) == 80
    assert items[0] == "num_001"
    assert items[-1] == "num_080"
    # 80 series × 80 timesteps = 6400 rows.
    assert len(ts_df) == 80 * 80
    assert "target" in ts_df.columns
    # Targets are 0/1 floats.
    targets = ts_df["target"].to_numpy()
    assert ((targets == 0.0) | (targets == 1.0)).all()


def test_sparse_timeseries_dataframe_uses_issue_numbers(tmp_path, sparse_module):
    csv_path = tmp_path / "synthetic_kl8.csv"
    _write_synthetic_kl8(csv_path, n_draws=80, seed=123)
    binary, _, issues = sparse_module.load_kl8_binary_matrix_with_issues(
        data_path=csv_path
    )

    ts_df, _ = sparse_module.build_timeseries_dataframe(binary, time_index=issues)
    timestamps = ts_df.index.get_level_values("timestamp")

    assert timestamps.min().value == issues[0]
    assert timestamps.max().value == issues[-1]


def test_top_k_from_scores_orders_and_breaks_ties(sparse_module):
    scores = {1: 0.9, 5: 0.8, 7: 0.8, 3: 0.5, 12: 0.5, 80: 0.5}
    top3 = sparse_module.top_k_from_scores(scores, k=3)
    # Highest score wins; among tied scores the *lower* number wins (stable, deterministic).
    assert top3 == [1, 5, 7]
    top5 = sparse_module.top_k_from_scores(scores, k=5)
    assert top5 == [1, 5, 7, 3, 12]


def test_top_k_handles_empty_scores(sparse_module):
    assert sparse_module.top_k_from_scores({}, k=10) == []


def test_write_sparse_predictions_csv_matches_lstm_schema(tmp_path, sparse_module):
    scores_by_model = {
        "Theta_s10": {n: float(81 - n) for n in range(1, 81)},  # top = 1,2,3,...
        "NPTS_s20": {n: float(n) for n in range(1, 81)},  # top = 80,79,...
    }
    out_path = sparse_module.write_sparse_predictions_csv(tmp_path, scores_by_model)

    assert out_path.exists()
    with out_path.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert {r["window"] for r in rows} == {"Theta_s10", "NPTS_s20"}
    # Header must match LSTM convention exactly: window, num_1..num_20.
    expected_cols = ["window"] + [f"num_{i}" for i in range(1, 21)]
    assert list(rows[0].keys()) == expected_cols

    # Theta_s10 row: top-20 should be 1..20 sorted ascending.
    theta_row = next(r for r in rows if r["window"] == "Theta_s10")
    nums = [int(theta_row[f"num_{i}"]) for i in range(1, 21)]
    assert nums == list(range(1, 21))
    npts_row = next(r for r in rows if r["window"] == "NPTS_s20")
    npts_nums = [int(npts_row[f"num_{i}"]) for i in range(1, 21)]
    assert npts_nums == list(range(61, 81))


def test_write_sparse_scores_csv_has_80_number_cols(tmp_path, sparse_module):
    scores_by_model = {"Test_model": {n: 0.123 + n * 0.001 for n in range(1, 81)}}
    out_path = sparse_module.write_sparse_scores_csv(tmp_path, scores_by_model)

    assert out_path.exists()
    df = pd.read_csv(out_path)
    assert "model" in df.columns
    expected_cols = [f"num_{n:03d}" for n in range(1, 81)]
    for col in expected_cols:
        assert col in df.columns, f"missing {col}"
    # Values must round-trip with reasonable precision (we save with 6 decimals).
    for n in range(1, 81):
        recovered = float(df.iloc[0][f"num_{n:03d}"])
        assert abs(recovered - (0.123 + n * 0.001)) < 1e-5


def test_sparse_models_registry_has_no_duplicate_model(sparse_module):
    """E153: ETS_s20 emitted exactly the Theta_s20 pool every day (both reduce to
    the EWM-20 ranking, Spearman >= .996), so it was a duplicate vote. Five labels."""
    labels = [label for label, *_ in sparse_module.SPARSE_MODELS]
    assert len(labels) == len(set(labels)) == 5
    assert "ETS_s20" not in labels
    assert {"NPTS_s20", "NPTS_s40"}.issubset(labels)
    assert sum(1 for label in labels if label.startswith("Theta_")) == 3


def test_npts_uses_enough_samples_that_the_seed_does_not_pick_the_pool(sparse_module):
    """E153: AutoGluon reseeds NPTS with 123 for every series and averages 100
    samples. Other seeds kept only 6-12 of the top 20 (random: 5); at 5000
    samples the top 20 kept 15-18 and Spearman rose from .31-.65 to >= .97."""
    for label, key, hp in sparse_module.SPARSE_MODELS:
        if key == "NPTS":
            assert hp.get("num_samples", 100) >= 5000, label


def test_write_sparse_markdown_includes_consensus_section(tmp_path, sparse_module):
    scores_by_model = {
        "Theta_s10": {n: float(n in {2, 6, 12, 13}) for n in range(1, 81)},
        "NPTS_s20": {n: float(n in {2, 5, 24, 27}) for n in range(1, 81)},
    }
    md_path = sparse_module.write_sparse_markdown(
        tmp_path, "2026-05-02", scores_by_model, n_draws_used=1500
    )
    assert md_path.exists()
    text = md_path.read_text(encoding="utf-8")
    assert "Cross-model consensus" in text
    assert "Top-20 by model" in text
    # Number 2 is in both models' top-K so should show up under ≥2 consensus.
    assert "02" in text


@pytest.mark.skipif(
    os.environ.get("KL8_RUN_SLOW") != "1",
    reason="end-to-end AG fit is slow; gated by KL8_RUN_SLOW=1",
)
def test_end_to_end_fit_predict_produces_real_outputs(
    tmp_path, monkeypatch, sparse_module
):
    """Slow integration: fit a single Theta on 200 synthetic draws with EWM target."""
    csv_path = tmp_path / "synthetic_kl8.csv"
    _write_synthetic_kl8(csv_path, n_draws=200, seed=11)

    monkeypatch.setattr(sparse_module, "DATA_FILE", csv_path)
    monkeypatch.setattr(
        sparse_module,
        "SPARSE_MODELS",
        (("Theta_s20", "Theta", {"seasonal_period": 1}),),
    )
    monkeypatch.setattr(sparse_module, "_MODEL_SPAN", {"Theta_s20": 20})
    monkeypatch.setattr(sparse_module, "PRED_BASE", tmp_path)

    out = sparse_module.run_predictions(
        target_date="2025-12-31",
        cutoff_date="2025-12-31",
        time_limit_per_model=30,
    )
    assert out is not None
    assert "Theta_s20" in out
    assert (tmp_path / "2025-12-31" / "sparse_predictions.csv").exists()


def test_compute_ewm_targets_produces_continuous_values(sparse_module):
    """EWM smoothing should produce values in (0, 1) that are NOT just 0/1."""
    binary = np.zeros((100, 80), dtype=np.int32)
    rng = np.random.default_rng(42)
    for t in range(100):
        chosen = rng.choice(80, size=20, replace=False)
        binary[t, chosen] = 1

    ewm = sparse_module.compute_ewm_targets(binary, span=20)
    assert ewm.shape == (100, 80)
    # After enough steps, values should be continuous (not just 0/1)
    last_row = ewm[-1]
    unique_vals = np.unique(np.round(last_row, 4))
    # With span=20 and 100 steps, we should have many distinct values
    assert len(unique_vals) > 5
    # All values should be in [0, 1]
    assert last_row.min() >= 0.0
    assert last_row.max() <= 1.0
    # Mean should be near 0.25 (20/80 draw rate)
    assert 0.15 < last_row.mean() < 0.35


def test_sparse_markdown_does_not_claim_independence_from_lstm(tmp_path, sparse_module):
    """NPTS pools share far more numbers with the LSTM pools than the 5 that two
    independent 20-number pools share, and the model clock is the issue ordinal."""
    scores_by_model = {
        "Theta_s10": {n: float(n in {2, 6, 12, 13}) for n in range(1, 81)},
        "NPTS_s20": {n: float(n in {2, 5, 24, 27}) for n in range(1, 81)},
    }
    md_path = sparse_module.write_sparse_markdown(
        tmp_path, "2026-05-02", scores_by_model, n_draws_used=1500
    )
    text = md_path.read_text(encoding="utf-8")
    assert "uncorrelated by construction" not in text
    assert "none of these rows is an independent vote" in text
    assert "issue ordinal (期号序位" in text
    assert "original KL8 issue number" not in text
