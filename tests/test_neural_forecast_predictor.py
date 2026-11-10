"""Unit tests for ``Tools/neural_forecast_predictor`` (E91 preview track).

Like ``test_sparse_stat_predictor.py`` we avoid running the heavy NF fit
in regular CI and gate the slow integration test by ``KL8_RUN_SLOW=1``.
The fast tests cover only:
  * Y_df schema produced by ``_build_long_dataframe``
  * top-K helpers (re-exported from sparse_stat_predictor)
  * CSV / markdown writer schemas
  * Output extractor handles missing-column fallback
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
PRED_PATH = REPO_ROOT / "Tools" / "neural_forecast_predictor.py"


@pytest.fixture(scope="module")
def nf_module():
    spec = importlib.util.spec_from_file_location(
        "neural_forecast_predictor", PRED_PATH
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_long_dataframe_schema_is_unique_id_ds_y(nf_module):
    binary = np.zeros((30, 80), dtype=np.int32)
    rng = np.random.default_rng(0)
    for t in range(30):
        chosen = rng.choice(80, size=20, replace=False)
        binary[t, chosen] = 1
    df = nf_module._build_long_dataframe(binary)
    assert list(df.columns) == ["unique_id", "ds", "y"]
    # 80 series × 30 rows = 2400 rows.
    assert len(df) == 80 * 30
    # IDs are zero-padded num_001..num_080.
    ids = sorted(df["unique_id"].unique().tolist())
    assert ids == [f"num_{n:03d}" for n in range(1, 81)]
    assert df["y"].isin([0.0, 1.0]).all()


def test_long_dataframe_uses_issue_numbers_as_time(nf_module):
    binary = np.zeros((3, 80), dtype=np.int32)
    issues = [2026111, 2026112, 2026113]
    df = nf_module._build_long_dataframe(binary, time_index=issues)
    assert df["ds"].dtype.kind in {"i", "u"}
    assert df[df["unique_id"] == "num_001"]["ds"].tolist() == issues


def test_exog_features_are_causal_no_current_draw_leakage(nf_module):
    """E115 rigor lock: every exogenous column at time t must be computable
    from draws strictly BEFORE t (lag1/cum_freq) or from the gap since the
    previous appearance (last_gap). Flipping the outcome at time t must not
    change any exog value at time t."""
    rng = np.random.default_rng(7)
    T = 60
    binary = np.zeros((T, 80), dtype=np.int32)
    for t in range(T):
        binary[t, rng.choice(80, size=20, replace=False)] = 1

    df_a, exog_cols = nf_module._build_long_dataframe_with_exog(binary)

    # Flip the LAST row completely — features at the last timestamp must not move.
    flipped = binary.copy()
    flipped[-1] = 1 - flipped[-1]
    df_b, _ = nf_module._build_long_dataframe_with_exog(flipped)

    last_ds = df_a["ds"].max()
    a_last = df_a[df_a["ds"] == last_ds].set_index("unique_id")[exog_cols]
    b_last = df_b[df_b["ds"] == last_ds].set_index("unique_id")[exog_cols]
    pd.testing.assert_frame_equal(a_last, b_last)


def test_exog_lag1_and_cum_freq_track_prior_draws_only(nf_module):
    binary = np.zeros((5, 80), dtype=np.int32)
    binary[1, 0] = 1  # number 1 drawn at t=1 only
    df, _ = nf_module._build_long_dataframe_with_exog(binary)
    s = df[df["unique_id"] == "num_001"].sort_values("ds")
    assert s["lag1"].tolist() == [0.0, 0.0, 1.0, 0.0, 0.0]
    # cum_freq_7 at t counts appearances strictly before t
    assert s["cum_freq_7"].tolist() == [0.0, 0.0, 1.0, 1.0, 1.0]
    # last_gap: 30 (never seen) until first appearance registers
    assert s["last_gap"].tolist()[:2] == [30.0, 30.0]
    assert s["last_gap"].tolist()[2:] == [1.0, 2.0, 3.0]


def test_filter_persistence_echo_models_drops_last_draw_copy(nf_module):
    last_draw = set(range(1, 21))
    scores = {
        "NHITS_MAE": {n: float(n <= 20) for n in range(1, 81)},
        "PatchTST_MAE": {n: float(n >= 61) for n in range(1, 81)},
    }
    filtered, echoes = nf_module.filter_persistence_echo_models(scores, last_draw)
    assert echoes == ["NHITS_MAE"]
    assert "NHITS_MAE" not in filtered
    assert "PatchTST_MAE" in filtered


def test_extract_scores_uses_alias_column_directly(nf_module):
    """``_extract_scores`` should pick the alias column when present."""
    preds = pd.DataFrame(
        {
            "unique_id": [f"num_{n:03d}" for n in range(1, 11)],
            "DeepAR_Bernoulli": [0.1 * (n + 1) for n in range(10)],
            "NHITS_MAE": [0.05 * n for n in range(10)],
        }
    )
    scores = nf_module._extract_scores(preds, "DeepAR_Bernoulli")
    assert scores[1] == pytest.approx(0.1)
    assert scores[10] == pytest.approx(1.0)
    assert len(scores) == 10


def test_extract_scores_falls_back_to_prefix_match(nf_module):
    """If exact alias missing, take the first column starting with the alias name."""
    preds = pd.DataFrame(
        {
            "unique_id": ["num_005", "num_006"],
            "DeepAR_Bernoulli-mean": [0.42, 0.58],
        }
    )
    scores = nf_module._extract_scores(preds, "DeepAR_Bernoulli")
    assert scores == {5: pytest.approx(0.42), 6: pytest.approx(0.58)}


def test_extract_scores_returns_empty_for_missing(nf_module):
    preds = pd.DataFrame({"unique_id": ["num_001"], "OtherModel": [0.5]})
    assert nf_module._extract_scores(preds, "DeepAR_Bernoulli") == {}


def test_extract_scores_handles_nan(nf_module):
    preds = pd.DataFrame(
        {
            "unique_id": ["num_001", "num_002"],
            "DeepAR_Bernoulli": [float("nan"), 0.7],
        }
    )
    scores = nf_module._extract_scores(preds, "DeepAR_Bernoulli")
    assert scores[1] == 0.0
    assert scores[2] == pytest.approx(0.7)


def test_write_nf_predictions_csv_matches_sparse_schema(tmp_path, nf_module):
    scores = {
        "DeepAR_Bernoulli": {n: float(81 - n) for n in range(1, 81)},
        "NHITS_MAE": {n: float(n) for n in range(1, 81)},
    }
    out = nf_module.write_nf_predictions_csv(tmp_path, scores)
    assert out.exists()
    with out.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert {r["window"] for r in rows} == {"DeepAR_Bernoulli", "NHITS_MAE"}
    expected = ["window"] + [f"num_{i}" for i in range(1, 21)]
    assert list(rows[0].keys()) == expected


def test_write_nf_scores_csv_has_80_number_cols(tmp_path, nf_module):
    scores = {"DeepAR_Bernoulli": {n: 0.05 + n * 0.001 for n in range(1, 81)}}
    out = nf_module.write_nf_scores_csv(tmp_path, scores)
    assert out.exists()
    df = pd.read_csv(out)
    assert "model" in df.columns
    for n in range(1, 81):
        assert f"num_{n:03d}" in df.columns
    for n in range(1, 81):
        recovered = float(df.iloc[0][f"num_{n:03d}"])
        assert abs(recovered - (0.05 + n * 0.001)) < 1e-5


def test_markdown_includes_consensus_and_current_status(tmp_path, nf_module):
    scores = {
        "DeepAR_Bernoulli": {n: float(n in {2, 6, 12, 13}) for n in range(1, 81)},
        "NHITS_MAE": {n: float(n in {2, 6, 24, 27}) for n in range(1, 81)},
    }
    md = nf_module.write_nf_markdown(tmp_path, "2026-05-02", scores, n_draws_used=1500)
    text = md.read_text(encoding="utf-8")
    assert "Cross-model consensus" in text
    assert "DeepAR_Bernoulli" in text
    # The record is in: the page states its outcome instead of promising a
    # decision "after >=30 days of history".
    assert "Tracked for the record" in text
    assert "no information beyond chance" in text
    assert "Preview signal" not in text
    assert "≥30 days" not in text


def test_markdown_labels_the_time_index_as_the_issue_ordinal(tmp_path, nf_module):
    """The model clock is the issue ordinal, never the raw issue number (E140)."""
    scores = {"DeepAR_Bernoulli": {n: float(n in {1, 2, 3}) for n in range(1, 81)}}
    md = nf_module.write_nf_markdown(tmp_path, "2026-05-03", scores, n_draws_used=1500)
    text = md.read_text(encoding="utf-8")
    assert "issue ordinal (期号序位" in text
    assert "original KL8 issue number" not in text


def test_markdown_deduplicates_consensus_thresholds_for_two_models(tmp_path, nf_module):
    scores = {
        "DeepAR_Bernoulli": {n: float(n in {1, 2, 3}) for n in range(1, 81)},
        "PatchTST_MAE": {n: float(n in {2, 3, 4}) for n in range(1, 81)},
    }
    md = nf_module.write_nf_markdown(tmp_path, "2026-05-04", scores, n_draws_used=1500)
    text = md.read_text(encoding="utf-8")
    assert text.count("≥1/2 models") == 1


@pytest.mark.skipif(
    os.environ.get("KL8_RUN_SLOW") != "1",
    reason="NF model fit is slow; gated by KL8_RUN_SLOW=1",
)
def test_end_to_end_smoke(tmp_path, monkeypatch, nf_module):
    """Slow integration: verify a tiny NF run end-to-end produces expected outputs."""
    rng = np.random.default_rng(0)
    binary = np.zeros((150, 80), dtype=np.int32)
    for t in range(150):
        chosen = rng.choice(80, size=20, replace=False)
        binary[t, chosen] = 1
    monkeypatch.setattr(nf_module, "PRED_BASE", tmp_path)
    # Mock the issue-aware loader to avoid touching the real csv.
    monkeypatch.setattr(
        nf_module,
        "load_kl8_binary_matrix_with_issues",
        lambda *a, **kw: (
            binary,
            [f"2025-01-{(d % 28) + 1:02d}" for d in range(150)],
            list(range(2025001, 2025151)),
        ),
    )
    out = nf_module.run_predictions(target_date="2025-12-31", max_steps=5)
    assert out is not None
    assert (tmp_path / "2025-12-31" / "nf_predictions.csv").exists()


def test_models_train_on_a_single_device(nf_module):
    # With two visible GPUs Lightning defaulted to 2-process DDP, and NCCL
    # failed every run from 2026-09-16 (ncclSystemError, no NF output).
    models = nf_module._build_neural_forecast_models(max_steps=1)
    assert len(models) == 2
    assert all(model.trainer_kwargs.get("devices") == 1 for model in models)


def test_every_model_predicts_a_probability_not_a_median(nf_module):
    """E152: MAE-trained NHITS/PatchTST predict the median of a 0/1 series (~0).

    PatchTST scores averaged 0.115 and shared 11.3/20 numbers with the previous
    draw. Every model must use the Bernoulli likelihood, whose alias column is
    the predicted probability. NHITS is gone: its forward pass adds the last
    observed value, so on 0/1 data it echoes the last draw under any loss.
    """
    models = nf_module._build_neural_forecast_models(max_steps=1)
    for model in models:
        assert type(model.loss).__name__ == "DistributionLoss", model.alias
        assert model.loss.distribution == "Bernoulli", model.alias
        assert model.alias.endswith("_Bernoulli"), model.alias
    assert {m.alias for m in models} == {"DeepAR_Bernoulli", "PatchTST_Bernoulli"}


def test_patchtst_returns_exact_probability_and_trains_to_calibration(nf_module):
    """E153: PatchTST at max_steps=100 still sat near its sigmoid init (mean
    probability 0.41, should be 0.25), and its alias column is the mean of 1000
    Bernoulli samples: Spearman with the model's own probability was 0.39-0.89,
    so the top 20 was largely Monte Carlo noise. Expose the exact probability
    (``return_params``) and train PatchTST long enough to reach 0.25."""
    models = nf_module._build_neural_forecast_models(max_steps=1)
    for model in models:
        assert model.loss.return_params is True, model.alias
    patch = next(m for m in models if m.alias == "PatchTST_Bernoulli")
    assert patch.max_steps >= nf_module.PATCHTST_MIN_STEPS >= 1000


def test_extract_scores_prefers_exact_probability_column(nf_module):
    preds = pd.DataFrame(
        {
            "unique_id": ["num_001", "num_002"],
            "PatchTST_Bernoulli": [0.300, 0.200],  # sampled mean (noisy)
            "PatchTST_Bernoulli-logits": [
                0.21,
                0.29,
            ],  # NF names the prob column "-logits"
        }
    )
    assert nf_module._extract_scores(preds, "PatchTST_Bernoulli") == {1: 0.21, 2: 0.29}


def test_uncalibrated_models_are_dropped_loudly(nf_module, capsys):
    ok = {n: 0.25 for n in range(1, 81)}
    bad = {n: 0.41 for n in range(1, 81)}  # sums to 32.8, expected ~20
    kept, dropped = nf_module.filter_uncalibrated_models({"A": ok, "B": bad})
    assert set(kept) == {"A"} and dropped == ["B"]
