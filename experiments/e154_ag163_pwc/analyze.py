"""E154 pre-registered analysis (see PREREGISTRATION.md). Reads results/scores.npz."""

from __future__ import annotations

import json
from math import comb
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ARMS = [
    "timestral_uni",
    "timestral_mv",
    "pathfm_uni",
    "pathfm_mv_mean",
    "pathfm_mv_joint",
    "kgo_mv",
]
ALPHA = 0.05


def hyper_pmf(k: int) -> np.ndarray:
    """Hits of a fixed k-number pick against 20 drawn of 80."""
    return np.array([comb(20, h) * comb(60, k - h) / comb(80, k) for h in range(k + 1)])


def exact_upper_p(total: int, n: int, k: int) -> float:
    """P(sum of n independent hypergeometric hits >= total) under H0."""
    dist = np.array([1.0])
    pmf = hyper_pmf(k)
    for _ in range(n):
        dist = np.convolve(dist, pmf)
    return float(dist[total:].sum())


def topk(scores: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    jitter = rng.uniform(0, 1e-9, size=scores.shape)  # random tie-break, fixed seed
    return np.argsort(-(scores + jitter), axis=1)[:, :k]


def hits(sel: np.ndarray, truth: np.ndarray) -> np.ndarray:
    return np.take_along_axis(truth, sel, axis=1).sum(axis=1)


def rank_mean(mats: list[np.ndarray]) -> np.ndarray:
    ranks = [np.argsort(np.argsort(m, axis=1), axis=1) for m in mats]
    return np.mean(ranks, axis=0)


def bh(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    q = np.empty(m)
    prev = 1.0
    for rank, idx in reversed(list(enumerate(order, start=1))):
        prev = min(prev, pvals[idx] * m / rank)
        q[idx] = prev
    return q.tolist()


def evaluate(
    name: str, s: np.ndarray, truth: np.ndarray, prev: np.ndarray, seed: int
) -> dict:
    rng = np.random.default_rng(seed)
    n = len(s)
    t10, t20 = topk(s, 10, rng), topk(s, 20, rng)
    h10, h20 = hits(t10, truth), hits(t20, truth)
    half = n // 2
    brier = float(((np.clip(s, 0, 1) - truth) ** 2).mean())
    return {
        "arm": name,
        "top10_mean": round(float(h10.mean()), 4),
        "top10_p_exact": exact_upper_p(int(h10.sum()), n, 10),
        "top10_halves": [
            round(float(h10[:half].mean()), 3),
            round(float(h10[half:].mean()), 3),
        ],
        "top10_max": int(h10.max()),
        "top10_ge5_share": round(float((h10 >= 5).mean()), 4),
        "top20_mean": round(float(h20.mean()), 4),
        "top20_p_exact": exact_upper_p(int(h20.sum()), n, 20),
        "prev_overlap_top20": round(float(hits(t20, prev).mean()), 3),
        "score_sum_mean": round(float(s.sum(axis=1).mean()), 3),
        "brier": round(brier, 6),
        "brier_skill_vs_0.25": round(1 - brier / 0.1875, 6),
        "jackpot_10of10": int((h10 == 10).sum()),
    }


def main() -> int:
    z = np.load(HERE / "results" / "scores.npz")
    truth, prev = z["truth"], z["prev"]
    mats = {a: z[a] for a in ARMS}
    mats["fusion_rankmean"] = rank_mean([mats[a] for a in ARMS])
    rows = [
        evaluate(a, m, truth, prev, seed=i) for i, (a, m) in enumerate(mats.items())
    ]
    q10 = bh([r["top10_p_exact"] for r in rows])
    for r, q in zip(rows, q10):
        r["top10_q_bh"] = q
        r["passes"] = bool(
            q < ALPHA and r["top20_mean"] >= 5.0 and min(r["top10_halves"]) > 2.5
        )
    n = len(truth)
    controls = {
        "const_1to10_top10_mean": round(float(truth[:, :10].sum(axis=1).mean()), 4),
        "const_1to20_top20_mean": round(float(truth[:, :20].sum(axis=1).mean()), 4),
        "null_top10": 2.5,
        "null_top20": 5.0,
    }
    out = {
        "n_draws": int(n),
        "first_issue": int(z["issues"][0]),
        "last_issue": int(z["issues"][-1]),
        "arms": rows,
        "controls": controls,
        "any_pass": any(r["passes"] for r in rows),
    }
    (HERE / "results" / "analysis.json").write_text(json.dumps(out, indent=1) + "\n")
    for r in rows:
        print(
            f"{r['arm']:18s} top10 {r['top10_mean']:.3f} p {r['top10_p_exact']:.3f} q {r['top10_q_bh']:.3f} "
            f"halves {r['top10_halves']} | top20 {r['top20_mean']:.3f} p {r['top20_p_exact']:.3f} | "
            f"echo {r['prev_overlap_top20']:.2f} | sum {r['score_sum_mean']:.2f} | BSS {r['brier_skill_vs_0.25']:+.5f} | pass {r['passes']}"
        )
    print(controls, "any_pass", out["any_pass"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
