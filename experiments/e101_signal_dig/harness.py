"""E101 shared signal-dig harness — correct, causal, leakage-free primitives.

Every E101 agent imports from here so the backtest / null / CI logic is
identical across experiments. The cardinal rules this harness enforces:

1. **Causality** — a score for draw ``t`` may only use draws ``< t``.
   ``walk_forward_topk`` calls ``score_fn(occ[:t], t)`` so the function
   *cannot* see the target row.
2. **Honest baseline** — random top-20 hit-rate is exactly 20/80 = 0.25
   (mean 5.0 hits / draw). The 136-day AG ceiling is ~0.265 (5.3 hits).
   Beating *random* is necessary; beating *AG* (>0.265, n large) is the bar.
3. **Multiple testing** — use :func:`bh_fdr` whenever scanning many numbers
   / pairs / lags, and :func:`permutation_pvalue` against an explicit null.

Data: ``Data/kl8_data.csv`` — issue,date,num_1..num_20,extra_1..extra_80.
We use ``issue`` as the time axis (11+ market-closed date gaps; see E95).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_PATH = PROJECT_ROOT / "Data" / "kl8_data.csv"

N_NUMS = 80
DRAW_SIZE = 20
RANDOM_HIT_RATE = DRAW_SIZE / N_NUMS  # 0.25
RANDOM_HITS = DRAW_SIZE * RANDOM_HIT_RATE  # 5.0 hits for a size-20 pool
AG_CEILING_RATE = 0.265  # best AG_Chronos2 over 136 days (E100)

NUM_COLS = [f"num_{i}" for i in range(1, DRAW_SIZE + 1)]


@dataclass(frozen=True)
class Draws:
    """Causally-ordered draw history."""

    occ: np.ndarray  # (T, 80) bool — occ[t, n-1] True if number n drawn at t
    issues: np.ndarray  # (T,) int
    dates: np.ndarray  # (T,) datetime64[ns] (NaT-safe)

    @property
    def T(self) -> int:  # noqa: N802 - matrix dim
        return self.occ.shape[0]

    def numbers_at(self, t: int) -> np.ndarray:
        """1-based numbers drawn at index ``t`` (length 20)."""
        return np.where(self.occ[t])[0] + 1

    def dow_at(self, t: int) -> int:
        """Weekday 0=Mon..6=Sun, or -1 if date missing."""
        d = self.dates[t]
        return -1 if np.isnat(d) else int(pd.Timestamp(d).dayofweek)


def load_draws(path: Path | str = DATA_PATH) -> Draws:
    """Load the full draw history as a causal occupancy matrix.

    Sorted by ``issue`` ascending, de-duplicated on ``issue`` (keep last).
    """
    df = pd.read_csv(path, usecols=["issue", "date", *NUM_COLS])
    df = (
        df.sort_values("issue")
        .drop_duplicates("issue", keep="last")
        .reset_index(drop=True)
    )

    nums = df[NUM_COLS].to_numpy(dtype=int)  # (T, 20)
    if nums.min() < 1 or nums.max() > N_NUMS:
        raise ValueError(f"number out of [1,80]: min={nums.min()} max={nums.max()}")

    T = len(df)
    occ = np.zeros((T, N_NUMS), dtype=bool)
    rows = np.repeat(np.arange(T), DRAW_SIZE)
    occ[rows, nums.reshape(-1) - 1] = True
    if not (occ.sum(axis=1) == DRAW_SIZE).all():
        bad = int((occ.sum(axis=1) != DRAW_SIZE).sum())
        raise ValueError(f"{bad} draws do not have exactly 20 unique numbers")

    issues = df["issue"].to_numpy(dtype=int)
    dates = pd.to_datetime(df["date"], errors="coerce").to_numpy()
    return Draws(occ=occ, issues=issues, dates=dates)


# ── backtest ────────────────────────────────────────────────────────────────

ScoreFn = Callable[[np.ndarray, int], np.ndarray]
"""``score_fn(history_occ, t) -> (80,) float``. history_occ is occ[:t] (rows < t)."""


@dataclass(frozen=True)
class BacktestResult:
    n: int
    k: int
    hits: np.ndarray  # (n,) int hits per test draw
    mean_hits: float
    hit_rate: float
    p_ge8: float
    p_ge10: float
    p_ge12: float
    max_hits: int
    ci_lo: float  # bootstrap 95% CI on hit_rate
    ci_hi: float

    def summary(self) -> dict:
        return {
            "n": self.n,
            "k": self.k,
            "mean_hits": round(self.mean_hits, 3),
            "hit_rate": round(self.hit_rate, 4),
            "p_ge8": round(self.p_ge8, 3),
            "p_ge10": round(self.p_ge10, 3),
            "p_ge12": round(self.p_ge12, 3),
            "max_hits": self.max_hits,
            "ci_lo": round(self.ci_lo, 4),
            "ci_hi": round(self.ci_hi, 4),
            "beats_random": self.ci_lo > RANDOM_HIT_RATE,
            "beats_ag": self.ci_lo > AG_CEILING_RATE,
        }


def topk_from_scores(
    scores: np.ndarray, k: int = DRAW_SIZE, seed: int = 0
) -> np.ndarray:
    """Indices (0-based) of the top-``k`` scores. Ties broken deterministically."""
    rng = np.random.default_rng(seed)
    jitter = rng.uniform(0, 1e-9, size=scores.shape)
    return np.argsort(-(scores + jitter))[:k]


def walk_forward_topk(
    draws: Draws,
    score_fn: ScoreFn,
    k: int = DRAW_SIZE,
    start: int | None = None,
    n_test: int | None = None,
) -> BacktestResult:
    """Walk-forward backtest of a causal ``score_fn``.

    For each test index ``t`` in ``[start, T)`` we call ``score_fn(occ[:t], t)``
    (so the target row is invisible), take its top-``k`` numbers, and count how
    many were actually drawn at ``t``. ``n_test`` (if given) limits to the last
    ``n_test`` draws.
    """
    T = draws.T
    if start is None:
        start = T - (n_test or 40)
    start = max(1, start)
    idxs = range(start, T)

    hits = []
    for t in idxs:
        scores = np.asarray(score_fn(draws.occ[:t], t), dtype=float)
        if scores.shape != (N_NUMS,):
            raise ValueError(f"score_fn must return ({N_NUMS},), got {scores.shape}")
        pick = topk_from_scores(scores, k=k, seed=t)
        hits.append(int(draws.occ[t, pick].sum()))
    hits_arr = np.array(hits, dtype=int)
    lo, hi = bootstrap_ci(hits_arr / k)
    return BacktestResult(
        n=len(hits_arr),
        k=k,
        hits=hits_arr,
        mean_hits=float(hits_arr.mean()),
        hit_rate=float(hits_arr.mean() / k),
        p_ge8=float((hits_arr >= 8).mean()),
        p_ge10=float((hits_arr >= 10).mean()),
        p_ge12=float((hits_arr >= 12).mean()),
        max_hits=int(hits_arr.max()),
        ci_lo=lo,
        ci_hi=hi,
    )


def hits_for_pool(draws: Draws, pool_1based: np.ndarray, t: int) -> int:
    """How many numbers in ``pool_1based`` were drawn at index ``t``."""
    idx = np.asarray(pool_1based, dtype=int) - 1
    return int(draws.occ[t, idx].sum())


# ── statistics ──────────────────────────────────────────────────────────────


def bootstrap_ci(
    values: np.ndarray, n_boot: int = 2000, alpha: float = 0.05, seed: int = 12345
) -> tuple[float, float]:
    """Percentile bootstrap CI on the mean of ``values``."""
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    boot = rng.choice(values, size=(n_boot, values.size), replace=True).mean(axis=1)
    return (
        float(np.quantile(boot, alpha / 2)),
        float(np.quantile(boot, 1 - alpha / 2)),
    )


def bh_fdr(pvals: np.ndarray, q: float = 0.05) -> np.ndarray:
    """Benjamini-Hochberg: boolean mask of rejections at FDR ``q``."""
    pvals = np.asarray(pvals, dtype=float)
    m = pvals.size
    order = np.argsort(pvals)
    thresh = q * (np.arange(1, m + 1) / m)
    passed = pvals[order] <= thresh
    out = np.zeros(m, dtype=bool)
    if passed.any():
        kmax = np.where(passed)[0].max()
        out[order[: kmax + 1]] = True
    return out


def permutation_pvalue(
    observed: float,
    null_sampler: Callable[[np.random.Generator], float],
    n_perm: int = 1000,
    seed: int = 7,
    tail: str = "greater",
) -> float:
    """Monte-Carlo permutation p-value with the +1 / +1 correction."""
    rng = np.random.default_rng(seed)
    null = np.array([null_sampler(rng) for _ in range(n_perm)], dtype=float)
    if tail == "greater":
        c = int((null >= observed).sum())
    elif tail == "less":
        c = int((null <= observed).sum())
    else:  # two-sided on |centered|
        center = null.mean()
        c = int((np.abs(null - center) >= abs(observed - center)).sum())
    return (c + 1) / (n_perm + 1)


# ── null models (for permutation tests) ─────────────────────────────────────


def time_shuffle(occ: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Permute draw order — destroys temporal structure, keeps each draw intact.

    Use for autocorrelation / overdue / echo tests.
    """
    return occ[rng.permutation(occ.shape[0])]


def column_shuffle(occ: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Independently permute each number's time series — destroys cross-number
    co-occurrence and joint temporal structure, keeps each number's marginal
    frequency and its own autocorrelation-free history.

    Use for pairwise co-occurrence tests.
    """
    out = np.empty_like(occ)
    for n in range(occ.shape[1]):
        out[:, n] = occ[rng.permutation(occ.shape[0]), n]
    return out


if __name__ == "__main__":
    d = load_draws()
    print(f"loaded {d.T} draws  issues {d.issues[0]}..{d.issues[-1]}")
    print(f"date range {d.dates[0]} .. {d.dates[-1]}")
    print(f"per-number freq: mean={d.occ.mean():.4f} (expect {RANDOM_HIT_RATE})")
    col_freq = d.occ.mean(axis=0)
    print(f"freq spread: min={col_freq.min():.4f} max={col_freq.max():.4f}")
    # sanity: most-frequent number's freq vs binomial sd
    sd = np.sqrt(RANDOM_HIT_RATE * (1 - RANDOM_HIT_RATE) / d.T)
    z = (col_freq.max() - RANDOM_HIT_RATE) / sd
    print(
        f"max-freq number z-score vs uniform: {z:.2f} (|z|>~3.5 after 80-test corr is notable)"
    )

    # smoke: a trivial 'last-30-day frequency' walk-forward
    def freq30(hist: np.ndarray, t: int) -> np.ndarray:
        return hist[-30:].sum(axis=0).astype(float)

    res = walk_forward_topk(d, freq30, n_test=40)
    print("freq30 walk-forward:", res.summary())
