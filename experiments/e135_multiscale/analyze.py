#!/usr/bin/env python3
"""E135 analysis — does hidden-size scale carry accuracy, or only diversity?

Two pre-registered questions, answered separately because they have very
different priors after 23 consecutive i.i.d. confirmations (E100-E134):

Q1 (accuracy, expected null)
    Does any scale beat the Bernoulli(0.25) floor?  Verdict requires the
    bootstrap 95% CI *lower bound* to clear 0.25 **and** to survive
    Benjamini-Hochberg FDR across every config tested.  A bare point estimate
    above 0.25 is not evidence — that discipline is what kept E100-E134 honest.

Q2 (diversity, the question that actually matters)
    Do different scales produce *decorrelated* pools?  This is the only lever
    E105/E115 left open: expected hits are pinned at 0.25*S for any leak-free
    size-S pool, so the only honest way to raise observed high-density frequency
    is to spread several weakly-correlated pools.

    The trap: re-seeding the *same* scale also changes the pool.  So scale only
    counts as a real diversity axis if between-scale divergence exceeds the
    between-seed control at the same window.  That comparison is the core of
    this file; without it "different hidden size => different pool" is vacuous.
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


# ---------------------------------------------------------------- primitives
def top_k(scores: np.ndarray, k: int = POOL_K) -> set[int]:
    """1-based numbers with the k highest scores; ties break to the lower index."""
    order = np.lexsort((np.arange(N_NUMBERS), -np.asarray(scores, dtype=np.float64)))
    return set((order[:k] + 1).tolist())


def bootstrap_ci(values, n_boot: int = N_BOOT, seed: int = BOOT_SEED):
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return 0.0, 0.0
    if arr.size == 1:
        return float(arr[0]), float(arr[0])
    rng = np.random.default_rng(seed)
    means = arr[rng.integers(0, arr.size, size=(n_boot, arr.size))].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def bh_fdr(pvals: list[float], q: float = 0.05) -> list[bool]:
    """Benjamini-Hochberg step-up; returns per-test rejection flags."""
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


def one_sided_p(
    rates: np.ndarray, baseline: float = BASELINE, seed: int = BOOT_SEED
) -> float:
    """Bootstrap p-value for H0: mean rate <= baseline (fraction of resamples
    that fall at or below the baseline)."""
    arr = np.asarray(rates, dtype=np.float64)
    if arr.size < 2:
        return 1.0
    rng = np.random.default_rng(seed)
    means = arr[rng.integers(0, arr.size, size=(N_BOOT, arr.size))].mean(axis=1)
    return float((means <= baseline).mean())


def jaccard(a: set, b: set) -> float:
    u = len(a | b)
    return len(a & b) / u if u else 0.0


# ---------------------------------------------------------------- loading
def load_runs() -> dict:
    """Load every completed config: tag -> {meta, probs, pools}."""
    runs = {}
    for path in sorted(RESULTS.glob("*.npz")):
        z = np.load(path, allow_pickle=True)
        probs = z["probs"]
        runs[path.stem] = {
            "family": str(z["family"]),
            "scale": int(z["scale"]),
            "window": int(z["window"]),
            "seed_off": int(z["seed_off"]),
            "probs": probs,
            "pools": [top_k(p) for p in probs],
        }
    return runs


def score_runs(runs: dict, actuals: list[set]) -> list[dict]:
    """Per-config accuracy verdict with FDR control across all configs."""
    rows = []
    for tag, r in runs.items():
        hits = np.array([len(p & a) for p, a in zip(r["pools"], actuals)], dtype=float)
        rates = hits / POOL_K
        lo, hi = bootstrap_ci(rates)
        rows.append(
            {
                "tag": tag,
                "family": r["family"],
                "scale": r["scale"],
                "window": r["window"],
                "seed_off": r["seed_off"],
                "n": int(rates.size),
                "mean_rate": round(float(rates.mean()), 4),
                "mean_hits": round(float(hits.mean()), 3),
                "max_hits": int(hits.max()),
                "ci_lo": round(lo, 4),
                "ci_hi": round(hi, 4),
                "beats_raw": bool(lo > BASELINE),
                "p_one_sided": round(one_sided_p(rates), 4),
                "score_std": round(float(r["probs"].std(axis=1).mean()), 5),
            }
        )
    flags = bh_fdr([r["p_one_sided"] for r in rows])
    for row, f in zip(rows, flags):
        row["beats_fdr"] = bool(f)
    return sorted(rows, key=lambda r: -r["mean_rate"])


# ---------------------------------------------------------------- Q2 diversity
def pairwise_jaccard(runs: dict, tags_a: list[str], tags_b: list[str] | None = None):
    """Mean per-target Jaccard for each unordered pair drawn from the tag lists."""
    same = tags_b is None
    tags_b = tags_b if tags_b is not None else tags_a
    out = []
    for i, ta in enumerate(tags_a):
        start = i + 1 if same else 0
        for tb in tags_b[start:]:
            if ta == tb:
                continue
            pa, pb = runs[ta]["pools"], runs[tb]["pools"]
            vals = [jaccard(x, y) for x, y in zip(pa, pb)]
            out.append({"a": ta, "b": tb, "jaccard": float(np.mean(vals))})
    return out


def diversity_verdict(runs: dict, plan: dict) -> dict:
    """The decisive test: between-scale divergence vs the between-seed control.

    Both arms are measured at the SAME window and, for the control, the SAME
    scale — so the only thing that differs between arms is whether the models
    differ in scale or merely in random seed.
    """
    ctrl = plan["control"]
    w = ctrl["window"]
    report = {}
    for family, ctrl_scale in (
        ("lstm", ctrl["lstm_scale"]),
        ("xlstm", ctrl["xlstm_scale"]),
    ):
        # Control arm: same scale, same window, different seeds.
        seed_tags = [
            t
            for t, r in runs.items()
            if r["family"] == family and r["scale"] == ctrl_scale and r["window"] == w
        ]
        # Scale arm: different scales, same window, seed 0 only.
        scale_tags = [
            t
            for t, r in runs.items()
            if r["family"] == family and r["window"] == w and r["seed_off"] == 0
        ]
        seed_pairs = pairwise_jaccard(runs, sorted(seed_tags))
        scale_pairs = pairwise_jaccard(runs, sorted(scale_tags))
        if not seed_pairs or not scale_pairs:
            report[family] = {"status": "insufficient runs"}
            continue
        sj = np.array([p["jaccard"] for p in seed_pairs])
        cj = np.array([p["jaccard"] for p in scale_pairs])
        # Lower Jaccard == more diverse. Scale wins only if it is MORE diverse
        # (lower Jaccard) than pure re-seeding.
        delta = float(sj.mean() - cj.mean())
        rng = np.random.default_rng(BOOT_SEED)
        boots = [
            sj[rng.integers(0, sj.size, sj.size)].mean()
            - cj[rng.integers(0, cj.size, cj.size)].mean()
            for _ in range(N_BOOT)
        ]
        lo, hi = float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
        report[family] = {
            "window": w,
            "control_scale": ctrl_scale,
            "n_seed_pairs": len(seed_pairs),
            "n_scale_pairs": len(scale_pairs),
            "seed_jaccard_mean": round(float(sj.mean()), 4),
            "scale_jaccard_mean": round(float(cj.mean()), 4),
            "delta_seed_minus_scale": round(delta, 4),
            "delta_ci": [round(lo, 4), round(hi, 4)],
            "scale_adds_diversity": bool(lo > 0.0),
        }
    return report


def identical_output_check(runs: dict, plan: dict) -> dict:
    """Directly test the stale in-code claim that hidden sizes 384-1024 produce
    "the same output" as smaller ones (true pre-E103 under the order-statistic
    ladder, untested since the switch to per-number BCE occupancy)."""
    out = {}
    for family in ("lstm", "xlstm"):
        for w in plan["windows"]:
            tags = sorted(
                t
                for t, r in runs.items()
                if r["family"] == family and r["window"] == w and r["seed_off"] == 0
            )
            if len(tags) < 2:
                continue
            pairs = pairwise_jaccard(runs, tags)
            identical = sum(1 for p in pairs if p["jaccard"] >= 0.999)
            out[f"{family}_w{w}"] = {
                "n_pairs": len(pairs),
                "n_identical_pools": identical,
                "min_jaccard": round(min(p["jaccard"] for p in pairs), 4),
                "mean_jaccard": round(float(np.mean([p["jaccard"] for p in pairs])), 4),
                "max_jaccard": round(max(p["jaccard"] for p in pairs), 4),
            }
    return out


def scale_trend(rows: list[dict]) -> dict:
    """Correlate scale (log2) with accuracy and with score dispersion."""
    out = {}
    for family in ("lstm", "xlstm"):
        sub = [r for r in rows if r["family"] == family and r["seed_off"] == 0]
        if len(sub) < 3:
            continue
        x = np.log2([r["scale"] for r in sub])
        acc = np.array([r["mean_rate"] for r in sub])
        std = np.array([r["score_std"] for r in sub])
        out[family] = {
            "n_configs": len(sub),
            "corr_log2scale_vs_rate": round(float(np.corrcoef(x, acc)[0, 1]), 4),
            "corr_log2scale_vs_score_std": round(float(np.corrcoef(x, std)[0, 1]), 4),
            "rate_range": [round(float(acc.min()), 4), round(float(acc.max()), 4)],
            "score_std_range": [round(float(std.min()), 5), round(float(std.max()), 5)],
        }
    return out


def main() -> int:
    plan = json.loads((RESULTS / "plan.json").read_text())
    actuals = [set(a) for a in plan["actuals"]]
    runs = load_runs()
    print(f"loaded {len(runs)} configs x {len(actuals)} leak-free targets")

    rows = score_runs(runs, actuals)
    pooled = float(np.mean([r["mean_rate"] for r in rows]))
    report = {
        "n_configs": len(runs),
        "n_targets": len(actuals),
        "pooled_mean_rate": round(pooled, 4),
        "baseline": BASELINE,
        "any_beats_raw_ci": any(r["beats_raw"] for r in rows),
        "any_beats_fdr": any(r["beats_fdr"] for r in rows),
        "per_config": rows,
        "scale_trend": scale_trend(rows),
        "diversity_verdict": diversity_verdict(runs, plan),
        "identical_output_check": identical_output_check(runs, plan),
    }
    (EXP_DIR / "e135_results.json").write_text(json.dumps(report, indent=2))

    print(f"\npooled mean rate = {pooled:.4f} (baseline {BASELINE})")
    print(f"any config beats 0.25 by raw CI : {report['any_beats_raw_ci']}")
    print(f"any config survives BH-FDR      : {report['any_beats_fdr']}")
    print("\ntop 8 by mean rate:")
    for r in rows[:8]:
        print(
            f"  {r['tag']:26s} rate={r['mean_rate']:.4f} "
            f"CI[{r['ci_lo']:.4f},{r['ci_hi']:.4f}] max={r['max_hits']:2d} "
            f"std={r['score_std']:.4f}"
        )
    print("\nscale trend:", json.dumps(report["scale_trend"], indent=2))
    print("\ndiversity verdict:", json.dumps(report["diversity_verdict"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
