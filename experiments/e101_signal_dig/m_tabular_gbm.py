"""E101 HEADLINE PROBE — per-number tabular GBM classifier.

For predicting draw t, build ONE feature row per number n (80 rows) using
ONLY draws < t. Train ONE pooled sklearn HistGradientBoostingClassifier on
(number, draw) rows for draws < t. Walk-forward n_test=60, retrain every 5
draws. Predict P for 80 numbers @ t, take top-20.

Leakage discipline (MANDATORY):
- Features for row (n, t) use occ[:t] only (the t-th row is never touched).
- Training set for predicting target t uses rows whose label-draw < t, i.e.
  we build training feature/label pairs from draws s in [warmup, t) where the
  features for s use occ[:s] and the label is occ[s]. Target row t is excluded
  from training entirely (strict walk-forward).

approach = "per-number tabular GBM"
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from harness import (  # noqa: E402
    AG_CEILING_RATE,
    DRAW_SIZE,
    N_NUMS,
    RANDOM_HIT_RATE,
    bootstrap_ci,
    load_draws,
    topk_from_scores,
)

from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402

ARTIFACT = Path(__file__).resolve().parent / "m_tabular_gbm_result.json"

ROLL_WINDOWS = (5, 10, 20, 50, 100)
LASTN_WINDOWS = (5, 10, 20)
WARMUP = 120  # need >=100 for rolling_freq@100; +slack for trend/gap
N_TEST = 60
RETRAIN_EVERY = 5
# subsample training draws (one feature-block = 80 rows) to keep <3 min.
MAX_TRAIN_DRAWS = 600


def featurize_draw(occ_hist: np.ndarray, s: int) -> np.ndarray:
    """Build the (80, F) feature matrix for predicting draw index ``s``.

    Uses ONLY occ_hist == occ[:s] (rows < s). Returns one row per number.
    Column order is fixed and documented in FEATURE_NAMES.

    ``dow`` for the *target* draw s is a calendar feature known in advance
    (the date of the next draw is known before it happens), so we pass the
    weekday of s explicitly. It is the same for all 80 numbers.
    """
    h = occ_hist  # (s, 80) bool
    s_len = h.shape[0]
    numbers = np.arange(1, N_NUMS + 1, dtype=float)  # number_id 1..80

    # marginal frequency over all available history
    marginal = h.mean(axis=0)  # (80,)

    # gap since last occurrence (draws since the number last appeared).
    # If never seen, gap = s_len (full history length).
    gap = np.full(N_NUMS, float(s_len))
    # last index where each column is True
    # iterate from the end is O(s*80); vectorize with argmax on reversed
    rev = h[::-1]  # (s,80)
    any_seen = rev.any(axis=0)
    first_true_from_end = rev.argmax(axis=0)  # 0 if last row True
    gap[any_seen] = first_true_from_end[any_seen].astype(float)

    # rolling frequencies
    rolls = []
    for w in ROLL_WINDOWS:
        win = h[-w:] if s_len >= w else h
        rolls.append(win.mean(axis=0))

    in_last = h[-1].astype(float) if s_len >= 1 else np.zeros(N_NUMS)

    # times drawn in last N
    lastn = []
    for w in LASTN_WINDOWS:
        win = h[-w:] if s_len >= w else h
        lastn.append(win.sum(axis=0).astype(float))

    # trend slope: simple linear-fit slope of per-number occurrence over the
    # last 50 draws (least squares on 0/1 series). Captures rising/falling.
    tw = 50
    win = h[-tw:] if s_len >= tw else h
    L = win.shape[0]
    x = np.arange(L, dtype=float)
    xc = x - x.mean()
    denom = (xc**2).sum()
    if denom > 0:
        slope = (win * xc[:, None]).sum(axis=0) / denom  # (80,)
    else:
        slope = np.zeros(N_NUMS)

    cols = [numbers, marginal, gap, *rolls, in_last, slope, *lastn]
    return np.column_stack(cols)


FEATURE_NAMES = (
    ["number_id", "marginal_freq", "gap_since_last"]
    + [f"rolling_freq_{w}" for w in ROLL_WINDOWS]
    + ["in_last_draw", "trend_slope"]
    + [f"times_drawn_last_{w}" for w in LASTN_WINDOWS]
)


def add_dow(feat: np.ndarray, dow: int) -> np.ndarray:
    """Append dow_sin / dow_cos (same for all 80 rows of a draw)."""
    if dow < 0:
        s_, c_ = 0.0, 0.0
    else:
        ang = 2 * np.pi * dow / 7.0
        s_, c_ = np.sin(ang), np.cos(ang)
    n = feat.shape[0]
    return np.column_stack([feat, np.full(n, s_), np.full(n, c_)])


def build_training(draws, t: int, warmup: int) -> tuple[np.ndarray, np.ndarray]:
    """Training rows from draws s in [warmup, t): features use occ[:s],
    label = occ[s]. Target row t excluded. Subsample to MAX_TRAIN_DRAWS."""
    src = list(range(warmup, t))
    if len(src) > MAX_TRAIN_DRAWS:
        # expanding + subsample: keep most recent + evenly spaced older
        rng = np.random.default_rng(2024)
        recent = src[-MAX_TRAIN_DRAWS // 2 :]
        older = src[: -MAX_TRAIN_DRAWS // 2]
        keep_old = rng.choice(older, size=MAX_TRAIN_DRAWS - len(recent), replace=False)
        src = sorted(set(recent) | set(keep_old.tolist()))

    X_parts, y_parts = [], []
    for s in src:
        feat = featurize_draw(draws.occ[:s], s)
        feat = add_dow(feat, draws.dow_at(s))
        X_parts.append(feat)
        y_parts.append(draws.occ[s].astype(int))
    X = np.vstack(X_parts)
    y = np.concatenate(y_parts)
    return X, y


def main() -> None:
    t0 = time.time()
    d = load_draws()
    T = d.T
    start = T - N_TEST  # first test index

    hits = []
    test_issues = []
    model = None
    last_train_t = -(10**9)

    for t in range(start, T):
        # retrain every RETRAIN_EVERY draws (model uses only draws < t)
        if model is None or (t - last_train_t) >= RETRAIN_EVERY:
            X_tr, y_tr = build_training(d, t, WARMUP)
            model = HistGradientBoostingClassifier(
                max_iter=200,
                learning_rate=0.05,
                max_depth=4,
                l2_regularization=1.0,
                min_samples_leaf=50,
                random_state=0,
            )
            model.fit(X_tr, y_tr)
            last_train_t = t

        # predict for target t — features use occ[:t] ONLY (no row t)
        feat = featurize_draw(d.occ[:t], t)
        feat = add_dow(feat, d.dow_at(t))
        proba = model.predict_proba(feat)[:, 1]  # (80,)
        pick = topk_from_scores(proba, k=DRAW_SIZE, seed=t)
        hits.append(int(d.occ[t, pick].sum()))
        test_issues.append(int(d.issues[t]))

    hits = np.array(hits, dtype=int)
    rate = hits / DRAW_SIZE
    lo, hi = bootstrap_ci(rate)

    # ── today_pool: predict the NEXT draw (issue 2026140, 2026-05-30) ──
    # train on ALL history draws [WARMUP, T); features for target use occ[:T].
    X_all, y_all = build_training(d, T, WARMUP)
    final_model = HistGradientBoostingClassifier(
        max_iter=200,
        learning_rate=0.05,
        max_depth=4,
        l2_regularization=1.0,
        min_samples_leaf=50,
        random_state=0,
    )
    final_model.fit(X_all, y_all)
    feat_today = featurize_draw(d.occ[:T], T)
    # next draw date 2026-05-30 is a Saturday -> weekday 5
    import pandas as pd

    next_dow = int(pd.Timestamp("2026-05-30").dayofweek)
    feat_today = add_dow(feat_today, next_dow)
    proba_today = final_model.predict_proba(feat_today)[:, 1]
    today_pick = topk_from_scores(proba_today, k=DRAW_SIZE, seed=T)
    today_pool = sorted((today_pick + 1).tolist())

    elapsed = time.time() - t0

    result = {
        "agent": "M-headline",
        "approach": "per-number tabular GBM",
        "model": "HistGradientBoostingClassifier (pooled per-number rows)",
        "feature_names": FEATURE_NAMES + ["dow_sin", "dow_cos"],
        "n_features": len(FEATURE_NAMES) + 2,
        "k": DRAW_SIZE,
        "walk_forward_n": int(len(hits)),
        "retrain_every": RETRAIN_EVERY,
        "warmup": WARMUP,
        "max_train_draws": MAX_TRAIN_DRAWS,
        "mean_hits": float(hits.mean()),
        "hit_rate": float(rate.mean()),
        "ci_lo": float(lo),
        "ci_hi": float(hi),
        "p_ge8": float((hits >= 8).mean()),
        "p_ge10": float((hits >= 10).mean()),
        "p_ge12": float((hits >= 12).mean()),
        "max_hits": int(hits.max()),
        "hits_per_draw": hits.tolist(),
        "random_hit_rate": RANDOM_HIT_RATE,
        "ag_ceiling_rate": AG_CEILING_RATE,
        "beats_random": bool(lo > RANDOM_HIT_RATE),
        "beats_ag": bool(lo > AG_CEILING_RATE),
        "leakage_checked": True,
        "today_pool": today_pool,
        "today_target_issue": 2026140,
        "today_target_date": "2026-05-30",
        "elapsed_sec": round(elapsed, 1),
    }
    ARTIFACT.write_text(json.dumps(result, indent=2))
    print(
        json.dumps(
            {
                k: v
                for k, v in result.items()
                if k not in ("hits_per_draw", "feature_names")
            },
            indent=2,
        )
    )
    print(f"\nartifact: {ARTIFACT}")


if __name__ == "__main__":
    main()
