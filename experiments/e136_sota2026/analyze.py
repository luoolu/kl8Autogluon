#!/usr/bin/env python3
"""E136 analysis — do the 2026 architectures beat the Bernoulli(0.25) floor?

Pre-registered verdict, identical to E112/E115/E135: a model only "beats"
random if its bootstrap 95% CI *lower bound* clears 0.25 **and** survives
Benjamini-Hochberg FDR across every config tested.  Point estimates above 0.25
are not evidence — with 50 targets the per-config CI half-width is ~2.3pp, so
several configs landing above 0.25 by chance is the expected outcome, not a
signal.

Also reports the degeneracy diagnostics that E112 found decisive: if a model
emits near-constant scores across the 80 numbers, its top-20 is noise (or
collapses to the fixed set {1..20}) regardless of what its mean rate looks like.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

EXP_DIR = Path(__file__).resolve().parent
RESULTS = EXP_DIR / "results"
N_NUMBERS = 80
POOL_K = 20
BASELINE = 0.25
BOOT_SEED = 20260727
N_BOOT = 2000


def top_k(scores: np.ndarray, k: int = POOL_K) -> set[int]:
    order = np.lexsort((np.arange(N_NUMBERS), -np.asarray(scores, dtype=np.float64)))
    return set((order[:k] + 1).tolist())


def bootstrap_ci(values, n_boot: int = N_BOOT, seed: int = BOOT_SEED):
    arr = np.asarray(values, dtype=np.float64)
    if arr.size < 2:
        return (float(arr[0]), float(arr[0])) if arr.size else (0.0, 0.0)
    rng = np.random.default_rng(seed)
    means = arr[rng.integers(0, arr.size, size=(n_boot, arr.size))].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def one_sided_p(rates, baseline: float = BASELINE, seed: int = BOOT_SEED) -> float:
    arr = np.asarray(rates, dtype=np.float64)
    if arr.size < 2:
        return 1.0
    rng = np.random.default_rng(seed)
    means = arr[rng.integers(0, arr.size, size=(N_BOOT, arr.size))].mean(axis=1)
    return float((means <= baseline).mean())


def bh_fdr(pvals: list[float], q: float = 0.05) -> list[bool]:
    n = len(pvals)
    if n == 0:
        return []
    order = np.argsort(pvals)
    reject = np.zeros(n, dtype=bool)
    thresh = 0
    for rank, idx in enumerate(order, start=1):
        if pvals[idx] <= q * rank / n:
            thresh = rank
    for rank, idx in enumerate(order, start=1):
        if rank <= thresh:
            reject[idx] = True
    return reject.tolist()


def degeneracy(probs: np.ndarray, pools: list[set]) -> dict:
    """E112's decisive diagnostics: a flat score vector means the top-20 carries
    no information, and a pool equal to {1..20} means the tie-break took over."""
    fixed = set(range(1, POOL_K + 1))
    n_fixed = sum(1 for p in pools if p == fixed)
    # Day-to-day churn: a model that emits the same pool every day is a staple,
    # not a forecaster (E103 order-statistic-ladder failure mode).
    churn = (
        float(
            np.mean(
                [
                    1 - len(pools[i] & pools[i - 1]) / POOL_K
                    for i in range(1, len(pools))
                ]
            )
        )
        if len(pools) > 1
        else 0.0
    )
    return {
        "score_std": round(float(probs.std(axis=1).mean()), 5),
        "score_range": round(float((probs.max(axis=1) - probs.min(axis=1)).mean()), 5),
        "n_pools_equal_1_to_20": n_fixed,
        "mean_daily_churn": round(churn, 4),
    }


def main() -> int:
    plan = json.loads((RESULTS / "plan.json").read_text())
    actuals = [set(a) for a in plan["actuals"]]
    arxiv = plan.get("arxiv_ids", {})

    rows = []
    for path in sorted(RESULTS.glob("*.npz")):
        z = np.load(path, allow_pickle=True)
        probs = z["probs"]
        pools = [top_k(p) for p in probs]
        hits = np.array([len(p & a) for p, a in zip(pools, actuals)], dtype=float)
        rates = hits / POOL_K
        lo, hi = bootstrap_ci(rates)
        rows.append(
            {
                "tag": path.stem,
                "model": str(z["model"]),
                "arxiv": arxiv.get(str(z["model"]), "-"),
                "window": int(z["window"]),
                "n": int(rates.size),
                "mean_rate": round(float(rates.mean()), 4),
                "mean_hits": round(float(hits.mean()), 3),
                "max_hits": int(hits.max()),
                "ci_lo": round(lo, 4),
                "ci_hi": round(hi, 4),
                "beats_raw": bool(lo > BASELINE),
                "p_one_sided": round(one_sided_p(rates), 4),
                **degeneracy(probs, pools),
            }
        )
    for row, f in zip(rows, bh_fdr([r["p_one_sided"] for r in rows])):
        row["beats_fdr"] = bool(f)
    rows.sort(key=lambda r: -r["mean_rate"])

    by_model: dict[str, dict] = {}
    for r in rows:
        m = by_model.setdefault(
            r["model"], {"arxiv": r["arxiv"], "rates": [], "windows": []}
        )
        m["rates"].append(r["mean_rate"])
        m["windows"].append(r["window"])
    model_summary = {
        m: {
            "arxiv": v["arxiv"],
            "n_configs": len(v["rates"]),
            "mean_rate": round(float(np.mean(v["rates"])), 4),
            "best_rate": round(float(np.max(v["rates"])), 4),
        }
        for m, v in sorted(by_model.items())
    }

    report = {
        "n_configs": len(rows),
        "n_targets": len(actuals),
        "baseline": BASELINE,
        "pooled_mean_rate": round(float(np.mean([r["mean_rate"] for r in rows])), 4),
        "any_beats_raw_ci": any(r["beats_raw"] for r in rows),
        "any_beats_fdr": any(r["beats_fdr"] for r in rows),
        "model_summary": model_summary,
        "per_config": rows,
    }
    (EXP_DIR / "e136_results.json").write_text(json.dumps(report, indent=2))

    print(f"{len(rows)} configs x {len(actuals)} leak-free targets")
    print(f"pooled mean rate = {report['pooled_mean_rate']:.4f} (baseline 0.25)")
    print(f"any beats 0.25 by raw CI : {report['any_beats_raw_ci']}")
    print(f"any survives BH-FDR      : {report['any_beats_fdr']}\n")
    print(
        f"{'config':22s} {'arXiv':11s} {'rate':>7s} {'CI':>17s} {'max':>4s} {'std':>7s} {'churn':>6s}"
    )
    for r in rows:
        print(
            f"{r['tag']:22s} {r['arxiv']:11s} {r['mean_rate']:7.4f} "
            f"[{r['ci_lo']:.4f},{r['ci_hi']:.4f}] {r['max_hits']:4d} "
            f"{r['score_std']:7.4f} {r['mean_daily_churn']:6.3f}"
        )
    print("\nper-model:")
    for m, v in model_summary.items():
        print(
            f"  {m:14s} arXiv {v['arxiv']}  mean={v['mean_rate']:.4f} "
            f"best={v['best_rate']:.4f} ({v['n_configs']} configs)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
