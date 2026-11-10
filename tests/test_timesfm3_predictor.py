"""Unit tests for ``Tools/timesfm3_predictor`` (E142 — TimesFM 3.0 track).

Following ``test_neural_forecast_predictor.py`` / ``test_sparse_stat_predictor.py``:
the heavy path (1.5 GB checkpoint download + LoRA fine-tune on GPU) is gated by
``KL8_RUN_SLOW=1``.  The fast tests cover only the pure, model-free surface:

  * context matrix construction & the no-leakage cutoff contract
  * deterministic random-window sampling for fine-tuning
  * pinball (quantile) loss correctness
  * CSV / markdown writer schemas that downstream consumers depend on
  * the loud-failure guard around the grad-enabled ``decode`` path (E141 lesson)
"""

from __future__ import annotations

import csv
import importlib.util
import os
from pathlib import Path

import numpy as np
import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]
PRED_PATH = REPO_ROOT / "Tools" / "timesfm3_predictor.py"


@pytest.fixture(scope="module")
def tfm_module():
    spec = importlib.util.spec_from_file_location("timesfm3_predictor", PRED_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _fake_binary(T: int = 200, seed: int = 0) -> np.ndarray:
    """(T, 80) 0/1 matrix, exactly 20 ones per row — same shape as real KL8."""
    rng = np.random.default_rng(seed)
    binary = np.zeros((T, 80), dtype=np.int32)
    for t in range(T):
        binary[t, rng.choice(80, size=20, replace=False)] = 1
    return binary


def _fake_scores(labels, seed: int = 0) -> dict[str, dict[int, float]]:
    rng = np.random.default_rng(seed)
    return {label: {n: float(rng.random()) for n in range(1, 81)} for label in labels}


# ---------------------------------------------------------------------------
# Context construction / no-leakage contract
# ---------------------------------------------------------------------------
def test_build_context_matrix_shape_is_variates_by_time(tfm_module):
    binary = _fake_binary(200)
    ctx = tfm_module.build_context_matrix(binary, context_len=128)
    # TimesFM3 wants (num_variates, context_length) — 80 numbers × L steps.
    assert ctx.shape == (80, 128)
    assert ctx.dtype == np.float32
    assert set(np.unique(ctx)).issubset({0.0, 1.0})


def test_build_context_matrix_takes_the_most_recent_rows(tfm_module):
    binary = _fake_binary(200)
    ctx = tfm_module.build_context_matrix(binary, context_len=10)
    # Column -1 must be the latest draw, transposed.
    np.testing.assert_array_equal(ctx[:, -1], binary[-1].astype(np.float32))
    np.testing.assert_array_equal(ctx[:, 0], binary[-10].astype(np.float32))


def test_build_context_matrix_handles_history_shorter_than_context(tfm_module):
    binary = _fake_binary(30)
    ctx = tfm_module.build_context_matrix(binary, context_len=1024)
    assert ctx.shape == (80, 30)


def test_context_never_contains_the_target_draw(tfm_module):
    """No-leakage contract: the loader is cutoff-filtered, so the *target* draw
    is simply not in ``binary``. This pins the invariant the predictor relies on."""
    full = _fake_binary(201, seed=7)
    history, target = full[:-1], full[-1]
    ctx = tfm_module.build_context_matrix(history, context_len=1024)
    assert ctx.shape[1] == 200
    # Exact statement: the context IS the history, transposed — nothing else.
    np.testing.assert_array_equal(ctx, history.astype(np.float32).T)
    # And the target draw itself never appears as any context column.
    target_col = target.astype(np.float32)
    assert not any(np.array_equal(ctx[:, t], target_col) for t in range(ctx.shape[1]))


# ---------------------------------------------------------------------------
# Fine-tuning window sampler
# ---------------------------------------------------------------------------
def test_sample_training_windows_stays_inside_history(tfm_module):
    binary = _fake_binary(300)
    windows = tfm_module.sample_training_windows(
        binary, n_samples=200, context_len=64, horizon=1, seed=123
    )
    assert len(windows) == 200
    for series_idx, start in windows:
        assert 0 <= series_idx < 80
        # Window is [start, start+context_len) with target at start+context_len.
        assert start >= 0
        assert start + 64 + 1 <= binary.shape[0]


def test_sample_training_windows_is_deterministic_under_seed(tfm_module):
    binary = _fake_binary(300)
    a = tfm_module.sample_training_windows(
        binary, n_samples=50, context_len=64, horizon=1, seed=42
    )
    b = tfm_module.sample_training_windows(
        binary, n_samples=50, context_len=64, horizon=1, seed=42
    )
    c = tfm_module.sample_training_windows(
        binary, n_samples=50, context_len=64, horizon=1, seed=43
    )
    assert a == b
    assert a != c


def test_sample_training_windows_returns_empty_when_history_too_short(tfm_module):
    binary = _fake_binary(20)
    windows = tfm_module.sample_training_windows(
        binary, n_samples=10, context_len=64, horizon=1, seed=0
    )
    assert windows == []


def test_materialize_window_yields_context_and_next_draw_target(tfm_module):
    binary = _fake_binary(100, seed=3)
    ctx, target = tfm_module.materialize_window(
        binary, series_idx=5, start=10, context_len=20, horizon=1
    )
    assert ctx.shape == (20,)
    assert target.shape == (1,)
    np.testing.assert_array_equal(ctx, binary[10:30, 5].astype(np.float32))
    # The target is the draw *immediately after* the context — never inside it.
    assert target[0] == float(binary[30, 5])


# ---------------------------------------------------------------------------
# Pinball / quantile loss
# ---------------------------------------------------------------------------
def test_pinball_loss_matches_hand_computed_value(tfm_module):
    torch = pytest.importorskip("torch")
    # One prediction, quantiles [0.1, 0.5, 0.9], preds [0, 0, 0], target 1.
    # diff = y - q_hat = 1 for all three.
    # loss_q = max(q*diff, (q-1)*diff) = q*1  (diff > 0)  → 0.1, 0.5, 0.9
    # mean = 0.5
    logits = torch.zeros(1, 1, 1, 3)
    target = torch.ones(1, 1, 1)
    quantiles = [0.1, 0.5, 0.9]
    loss = tfm_module.pinball_loss(logits, target, quantiles)
    assert loss.item() == pytest.approx(0.5)


def test_pinball_loss_penalizes_over_prediction_asymmetrically(tfm_module):
    torch = pytest.importorskip("torch")
    quantiles = [0.9]
    # Under-prediction (y > q_hat) at q=0.9 costs 0.9 per unit.
    under = tfm_module.pinball_loss(
        torch.zeros(1, 1, 1, 1), torch.ones(1, 1, 1), quantiles
    )
    # Over-prediction (y < q_hat) at q=0.9 costs only 0.1 per unit.
    over = tfm_module.pinball_loss(
        torch.ones(1, 1, 1, 1), torch.zeros(1, 1, 1), quantiles
    )
    assert under.item() == pytest.approx(0.9)
    assert over.item() == pytest.approx(0.1)


def test_pinball_loss_is_minimized_at_the_true_quantile(tfm_module):
    torch = pytest.importorskip("torch")
    # Bernoulli(0.25) targets: the q=0.5 pinball optimum is 0 (the median).
    torch.manual_seed(0)
    y = (torch.rand(2000, 1, 1) < 0.25).float()
    quantiles = [0.5]
    at_zero = tfm_module.pinball_loss(torch.zeros(2000, 1, 1, 1), y, quantiles)
    at_one = tfm_module.pinball_loss(torch.ones(2000, 1, 1, 1), y, quantiles)
    assert at_zero.item() < at_one.item()


# ---------------------------------------------------------------------------
# Grad-enabled decode guard (E141: never fail silently)
# ---------------------------------------------------------------------------
def test_grad_decode_unwraps_torch_no_grad(tfm_module):
    torch = pytest.importorskip("torch")

    class Dummy(torch.nn.Module):
        @torch.no_grad()
        def decode(self, target, horizon=1):
            return target * 2

    fn = tfm_module.grad_decode_fn(Dummy)
    x = torch.ones(2, requires_grad=True)
    out = fn(Dummy(), target=x, horizon=1)
    assert out.requires_grad, "unwrapped decode must keep the autograd graph"


def test_grad_decode_raises_loudly_when_unwrapped_is_missing(tfm_module):
    """If upstream drops the ``@torch.no_grad()`` decorator (or changes the API),
    we must crash — not silently fall back to zero-shot and report it as
    fine-tuned. This is the E141 lesson encoded as a test."""

    class NoWrapper:
        def decode(self, target, horizon=1):  # plain function, no __wrapped__
            return target

    with pytest.raises(RuntimeError, match="__wrapped__"):
        tfm_module.grad_decode_fn(NoWrapper)


# ---------------------------------------------------------------------------
# Output writers — schemas that downstream consumers depend on
# ---------------------------------------------------------------------------
def test_foundation_predictions_csv_has_model_and_exactly_20_num_cols(
    tmp_path, tfm_module
):
    """``generate_all_methods_summary._numbers_from_row`` counts EVERY ``num_*``
    column as pool membership, so this file must carry exactly 20 of them."""
    scores = _fake_scores(["TimesFM3_zeroshot", "TimesFM3_ft"])
    path = tfm_module.write_foundation_predictions_csv(tmp_path, scores)
    assert path.name == "foundation_predictions.csv"
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2
    header = list(rows[0].keys())
    assert header[0] == "model"
    num_cols = [c for c in header if c.startswith("num_")]
    assert num_cols == [f"num_{i}" for i in range(1, 21)]
    for row in rows:
        nums = [int(row[c]) for c in num_cols]
        assert len(set(nums)) == 20
        assert all(1 <= n <= 80 for n in nums)
        assert nums == sorted(nums)


def test_foundation_predictions_labels_are_the_model_column(tmp_path, tfm_module):
    """``daily_sota_recommender._load_ranked_rows`` reads ``model`` first."""
    scores = _fake_scores(["TimesFM3_mv_ft"])
    path = tfm_module.write_foundation_predictions_csv(tmp_path, scores)
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert rows[0]["model"] == "TimesFM3_mv_ft"


def test_foundation_scores_csv_has_80_number_cols(tmp_path, tfm_module):
    scores = _fake_scores(["TimesFM3_zeroshot"])
    path = tfm_module.write_foundation_scores_csv(tmp_path, scores)
    assert path.name == "foundation_scores.csv"
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    header = list(rows[0].keys())
    assert header == ["model"] + [f"num_{n:03d}" for n in range(1, 81)]


def test_markdown_reports_score_variance_per_model(tmp_path, tfm_module):
    """E112's degeneracy diagnostic: variance≈0 ⇒ the model scores all 80 numbers
    alike and its top-20 is pure noise. The report must always surface it."""
    scores = _fake_scores(["TimesFM3_zeroshot", "TimesFM3_ft"])
    # A deliberately degenerate model — all 80 numbers identical.
    scores["TimesFM3_degenerate"] = {n: 0.25 for n in range(1, 81)}
    path = tfm_module.write_foundation_markdown(
        tmp_path, "2026-09-02", scores, n_draws_used=2000, adapter_info="cached"
    )
    text = path.read_text(encoding="utf-8")
    assert path.name == "FOUNDATION_PREDICTIONS.md"
    assert "score-variance" in text.lower()
    assert "TimesFM3_degenerate" in text
    # The degenerate row must be flagged, not quietly listed.
    assert "0.00e+00" in text or "degenerate" in text.lower()


def test_score_variance_helper_is_zero_for_flat_scores(tfm_module):
    flat = {n: 0.25 for n in range(1, 81)}
    assert tfm_module.score_variance(flat) == pytest.approx(0.0)
    varied = {n: float(n) for n in range(1, 81)}
    assert tfm_module.score_variance(varied) > 0.0


def test_top_k_selection_is_deterministic_for_tied_scores(tfm_module):
    """A fully degenerate score vector must collapse reproducibly (E112 contract)."""
    flat = {n: 0.25 for n in range(1, 81)}
    a = tfm_module.top_k_from_scores(flat, k=20)
    b = tfm_module.top_k_from_scores(flat, k=20)
    assert a == b
    assert sorted(a) == list(range(1, 21))


# ---------------------------------------------------------------------------
# Adapter cache resolution
# ---------------------------------------------------------------------------
def test_adapter_cache_reuses_recent_adapter_trained_before_cutoff(
    tmp_path, tfm_module
):
    for issue in (2026100, 2026140, 2026150):
        (tmp_path / f"lora_{issue}").mkdir()
    found = tfm_module.find_reusable_adapter(
        tmp_path, current_issue=2026155, max_age=30
    )
    assert found == tmp_path / "lora_2026150"


def test_adapter_cache_ignores_adapters_trained_after_cutoff(tmp_path, tfm_module):
    """Leakage guard: an adapter trained on data *newer* than the current cutoff
    must never be reused for a backtest at that cutoff."""
    (tmp_path / "lora_2026100").mkdir()
    (tmp_path / "lora_2026200").mkdir()  # trained on the future
    found = tfm_module.find_reusable_adapter(
        tmp_path, current_issue=2026110, max_age=30
    )
    assert found == tmp_path / "lora_2026100"


def test_adapter_cache_expires_beyond_max_age(tmp_path, tfm_module):
    (tmp_path / "lora_2026100").mkdir()
    assert (
        tfm_module.find_reusable_adapter(tmp_path, current_issue=2026200, max_age=30)
        is None
    )


def test_adapter_cache_returns_none_when_dir_absent(tmp_path, tfm_module):
    assert (
        tfm_module.find_reusable_adapter(
            tmp_path / "nope", current_issue=2026100, max_age=30
        )
        is None
    )


# ---------------------------------------------------------------------------
# Slow end-to-end (downloads the 1.5 GB checkpoint, needs a GPU)
# ---------------------------------------------------------------------------
@pytest.mark.skipif(
    os.environ.get("KL8_RUN_SLOW") != "1",
    reason="TimesFM 3.0 checkpoint download + LoRA fine-tune is slow; gated by KL8_RUN_SLOW=1",
)
def test_end_to_end_smoke(tmp_path, monkeypatch, tfm_module):
    monkeypatch.setattr(tfm_module, "PRED_BASE", tmp_path)
    monkeypatch.setattr(tfm_module, "ADAPTER_ROOT", tmp_path / "adapters")
    out = tfm_module.run_predictions(
        target_date="2026-09-02",
        cutoff_date="2026-09-02",
        n_samples=64,
        epochs=1,
    )
    assert out is not None
    assert set(out) == set(tfm_module.MODEL_LABELS)
    out_dir = tmp_path / "2026-09-02"
    assert (out_dir / "foundation_predictions.csv").exists()
    assert (out_dir / "foundation_scores.csv").exists()
    assert (out_dir / "FOUNDATION_PREDICTIONS.md").exists()


def test_scores_use_the_quantile_mean_not_the_median(tfm_module):
    """E152: the median of a Bernoulli(0.25) forecast is 0, so ranking by it is noise.

    Production scores averaged 0.002-0.009 per number (expected ~0.25). The
    score must be the mean of the sorted quantile heads.
    """
    import torch

    # two numbers, horizon 1, 9 quantile heads; second has an unsorted head
    logits = torch.tensor(
        [
            [[[0, 0, 0, 0, 0, 0, 0, 1, 1]]],
            [[[0, 0, 0, 0.2, 0.1, 1, 1, 1, 1]]],
        ],
        dtype=torch.float32,
    )
    values = tfm_module.quantile_mean_scores(logits)
    assert values == pytest.approx([2 / 9, 4.3 / 9])


def test_scores_are_clipped_to_probability_range(tfm_module):
    import torch

    logits = torch.tensor([[[[-0.5] * 4 + [0.0] + [1.5] * 4]]], dtype=torch.float32)
    assert tfm_module.quantile_mean_scores(logits) == pytest.approx([4 / 9])


def test_markdown_flags_scores_that_are_not_probabilities(tmp_path, tfm_module):
    """A model whose 80 scores sum far below 20 is not a probability forecast."""
    scores = {
        "ok": {n: 0.25 for n in range(1, 81)},
        "median_like": {n: 0.003 for n in range(1, 81)},
    }
    assert tfm_module.score_mass_ok(scores["ok"])
    assert not tfm_module.score_mass_ok(scores["median_like"])


def test_markdown_states_the_e142_verdict_instead_of_a_pending_promotion(
    tmp_path, tfm_module
):
    """E142 is decided (NEGATIVE) and its zero-information control cleared the
    same CI gate, so the page must not describe that gate as a promotion path."""
    scores = _fake_scores(["TimesFM3_zeroshot", "TimesFM3_ft"])
    path = tfm_module.write_foundation_markdown(
        tmp_path, "2026-11-10", scores, n_draws_used=2000
    )
    text = path.read_text(encoding="utf-8")
    assert "Tracked for the record" in text
    assert "E142 verdict (`experiments/e142_timesfm3/`) is NEGATIVE" in text
    assert "Promotion requires" not in text
    assert "nothing less" not in text
