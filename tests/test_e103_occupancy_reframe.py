"""E103 — tests for the per-number occupancy reframe (TDD, written first).

Validates the building blocks that replace the order-statistic regression:
- occupancy encode/decode helpers (sorted nums <-> 80-dim multi-hot),
- top-20 decode from a score vector (tie-break number-ascending),
- the order-statistic-ladder degeneracy guard,
- a BCE training smoke proving the occupancy framing LEARNS per-number signal
  (the thing the sorted-regression framing structurally cannot).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "Tools"))

from predictor_utils import (  # noqa: E402
    is_order_stat_ladder,
    ladder_mad,
    nums_to_occupancy,
    occupancy_to_nums,
    order_stat_ladder,
)


# ── occupancy encode / decode ────────────────────────────────────────────────


def test_nums_to_occupancy_roundtrip():
    nums = np.array([[1, 5, 80], [2, 3, 4]], dtype=float)
    occ = nums_to_occupancy(nums, n_pool=80)
    assert occ.shape == (2, 80)
    assert occ[0, 0] == 1 and occ[0, 4] == 1 and occ[0, 79] == 1
    assert occ[0].sum() == 3 and occ[1].sum() == 3
    # decode each row back to the original numbers
    assert occupancy_to_nums(occ[0], k=3) == [1, 5, 80]
    assert occupancy_to_nums(occ[1], k=3) == [2, 3, 4]


def test_occupancy_to_nums_topk_picks_highest_scores():
    scores = np.zeros(80)
    for n in (12, 34, 56, 7, 70):
        scores[n - 1] = 0.9
    scores[40] = 0.95  # number 41, highest
    out = occupancy_to_nums(scores, k=3)
    # select {41 (0.95), then ties 7 & 12 by number-asc}, returned sorted asc
    assert out == [7, 12, 41]
    assert set(occupancy_to_nums(scores, k=6)) == {7, 12, 34, 41, 56, 70}


def test_occupancy_to_nums_tiebreak_is_number_ascending():
    scores = np.zeros(80)  # all equal -> pure tie
    assert occupancy_to_nums(scores, k=5) == [1, 2, 3, 4, 5]


def test_occupancy_to_nums_returns_sorted_unique_20():
    rng = np.random.default_rng(0)
    scores = rng.random(80)
    out = occupancy_to_nums(scores, k=20)
    assert len(out) == 20 and len(set(out)) == 20
    assert out == sorted(out)
    assert all(1 <= n <= 80 for n in out)


# ── order-statistic ladder degeneracy guard ──────────────────────────────────


def test_order_stat_ladder_shape_and_endpoints():
    lad = order_stat_ladder(n_pool=80, n_draw=20)
    assert len(lad) == 20
    assert lad[0] == pytest.approx(4, abs=1)
    assert lad[-1] == pytest.approx(77, abs=1)
    assert list(lad) == sorted(lad)  # monotonic


def test_is_order_stat_ladder_flags_the_ladder():
    lad = [int(x) for x in order_stat_ladder()]
    assert is_order_stat_ladder(lad) is True
    assert ladder_mad(lad) < 1.0
    # the real collapsed LSTM output (2026-06-01 h64_w3) must also be flagged
    collapsed = [
        4,
        8,
        11,
        15,
        19,
        23,
        27,
        30,
        35,
        38,
        43,
        47,
        51,
        54,
        58,
        61,
        65,
        69,
        73,
        77,
    ]
    assert is_order_stat_ladder(collapsed) is True


def test_is_order_stat_ladder_accepts_varied_pools():
    # a clustered pool (low numbers) is far from the evenly-spaced ladder
    clustered = list(range(1, 21))
    assert is_order_stat_ladder(clustered) is False
    assert ladder_mad(clustered) > 5.0
    # a realistic scattered draw should not be flagged
    scattered = [
        2,
        3,
        9,
        14,
        16,
        22,
        28,
        29,
        41,
        44,
        45,
        52,
        57,
        60,
        63,
        67,
        71,
        74,
        78,
        80,
    ]
    assert is_order_stat_ladder(scattered) is False


# ── BCE training smoke: occupancy framing LEARNS per-number signal ───────────


def test_bce_occupancy_learns_injected_signal_and_is_not_ladder():
    """Numbers 1..10 are ALWAYS drawn; a model trained with BCE on occupancy
    must rank them top and produce a non-ladder pool. The order-statistic
    regression framing structurally cannot do this."""
    torch = pytest.importorskip("torch")
    from lstm_predictor import BiLSTMPredictor  # noqa: E402
    from predictor_utils import TrainingConfig, set_seed, train_with_early_stopping

    set_seed(123)
    rng = np.random.default_rng(123)
    T, hot = 240, set(range(1, 11))  # 1..10 always; 10 more random from 11..80
    draws = []
    for _ in range(T):
        rest = rng.choice(range(11, 81), size=10, replace=False)
        draws.append(sorted(hot | set(int(x) for x in rest)))
    S = np.array(draws, dtype=float)
    occ = nums_to_occupancy(S, n_pool=80)  # (T,80) 0/1

    W = 8
    X = np.stack([occ[i : i + W] for i in range(T - W)])
    y = occ[W:]
    Xt = torch.FloatTensor(X)
    yt = torch.FloatTensor(y)

    model = BiLSTMPredictor(n_features=80, hidden=32, n_in=80)
    cfg = TrainingConfig(epochs=40, patience=12, min_epochs=15, warmup_epochs=3)
    train_with_early_stopping(
        model, Xt, yt, cfg=cfg, loss_fn=torch.nn.BCEWithLogitsLoss()
    )
    model.eval()
    with torch.no_grad():
        logits = model(torch.FloatTensor(occ[-W:]).unsqueeze(0)).numpy()[0]
    probs = 1.0 / (1.0 + np.exp(-logits))
    pool = occupancy_to_nums(probs, k=20)

    hot_idx = [n - 1 for n in hot]
    cold_idx = [n - 1 for n in range(11, 81)]
    # core proof: occupancy framing LEARNS the per-number signal — always-drawn
    # numbers score far higher than the rest (order-stat regression cannot).
    assert probs[hot_idx].mean() > probs[cold_idx].mean() + 0.2
    # most hot numbers surface in the top-20 (chance would be ~2.5/10)
    assert len(hot & set(pool)) >= 8, f"only {len(hot & set(pool))}/10 hot in {pool}"
    # and the output is NOT the degenerate evenly-spaced ladder
    assert is_order_stat_ladder(pool) is False
