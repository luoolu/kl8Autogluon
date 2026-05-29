#!/usr/bin/env python3
"""E100 — deep method audit + ensemble backtest over ALL available days.

Reliability-first: every method is scored against the 0.25 random baseline with
a paired t-test on (hits - 0.25*size) and a 1000x bootstrap 95% CI on hit-rate,
not a single 9-day point estimate. Ensemble constructions are backtested
walk-forward (no in-sample method selection).

Outputs experiments/e100_method_audit/audit_report.json + prints a summary.
"""

from __future__ import annotations
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "Data" / "kl8_data.csv"
FC = ROOT / "Forecasted" / "kl8"
BASELINE = 0.25
RNG = np.random.default_rng(20260529)


def load_draws() -> dict[str, set[int]]:
    df = pd.read_csv(DATA)
    df = df.sort_values("issue").drop_duplicates("issue")  # E95 issue-axis
    cols = [f"num_{i}" for i in range(1, 21)]
    return {r["date"]: {int(r[c]) for c in cols} for _, r in df.iterrows()}


def load_days() -> list[str]:
    days = []
    for d in sorted(os.listdir(FC)):
        if (FC / d / "ALL_METHODS_PREDICTIONS.json").exists() and d[0] == "2":
            days.append(d)
    return days


def main():
    draws = load_draws()
    days = [d for d in load_days() if d in draws]
    print(f"Evaluable days: {len(days)}  ({days[0]} -> {days[-1]})")

    # method -> list of (day, hits, size); also per-day pools for ensemble
    hist: dict[str, list[tuple[str, int, int]]] = defaultdict(list)
    day_pools: dict[str, list[dict]] = {}
    for day in days:
        actual = draws[day]
        data = json.loads((FC / day / "ALL_METHODS_PREDICTIONS.json").read_text())
        preds = data["predictions"]
        day_pools[day] = preds
        for p in preds:
            nums = set(p["numbers"])
            hist[p["method"]].append((day, len(nums & actual), p["size"]))

    # ---- per-method reliability ----
    rows = []
    for m, h in hist.items():
        n = len(h)
        sizes = np.array([s for _, _, s in h], float)
        hits = np.array([x for _, x, _ in h], float)
        if n == 0 or sizes.sum() == 0:
            continue
        rates = np.where(sizes > 0, hits / sizes, 0.0)
        mean_rate = rates.mean()
        # paired excess over random, per day
        excess = hits - BASELINE * sizes
        # t-stat on excess (H0: mean excess = 0)
        if n >= 2 and excess.std(ddof=1) > 0:
            t = excess.mean() / (excess.std(ddof=1) / np.sqrt(n))
        else:
            t = 0.0
        # bootstrap CI on mean_rate
        if n >= 2:
            bs = np.array(
                [RNG.choice(rates, n, replace=True).mean() for _ in range(1000)]
            )
            ci_lo, ci_hi = np.percentile(bs, [2.5, 97.5])
        else:
            ci_lo = ci_hi = mean_rate
        rows.append(
            {
                "method": m,
                "cat": m.split("_")[0]
                if not m.startswith("DensityOpt")
                else "DensityOpt",
                "n": n,
                "avg_size": round(sizes.mean(), 1),
                "rate": round(mean_rate, 4),
                "ci_lo": round(ci_lo, 4),
                "ci_hi": round(ci_hi, 4),
                "t": round(t, 2),
                "max": int(hits.max()),
                "mean_hits": round(hits.mean(), 2),
            }
        )
    rows.sort(key=lambda r: -r["rate"])

    # classification
    reliable_pos = [r for r in rows if r["ci_lo"] > BASELINE and r["n"] >= 8]
    dead = [r for r in rows if r["ci_hi"] < BASELINE and r["n"] >= 8]
    zero = [r for r in rows if r["rate"] == 0.0]
    print(f"\nMethods scored: {len(rows)}")
    print(f"  reliable-positive (CI_lo>0.25, n>=8): {len(reliable_pos)}")
    print(f"  reliable-DEAD     (CI_hi<0.25, n>=8): {len(dead)}")
    print(f"  zero-rate (broken): {len(zero)}  -> {[r['method'] for r in zero][:5]}")

    print("\n=== TOP 15 by hit-rate (with n & CI) ===")
    for r in rows[:15]:
        print(
            f"  {r['method'][:42]:42s} n={r['n']:3d} rate={r['rate']:.3f} "
            f"CI[{r['ci_lo']:.3f},{r['ci_hi']:.3f}] t={r['t']:+.1f} max={r['max']}"
        )

    print("\n=== reliable-positive with LONG history (n>=30), top 20 ===")
    longp = [r for r in reliable_pos if r["n"] >= 30][:20]
    for r in longp:
        print(
            f"  {r['method'][:42]:42s} n={r['n']:3d} rate={r['rate']:.3f} "
            f"CI[{r['ci_lo']:.3f},{r['ci_hi']:.3f}] t={r['t']:+.1f}"
        )

    print("\n=== DEAD (reliably below random, n>=8) ===")
    for r in dead:
        print(
            f"  {r['method'][:42]:42s} n={r['n']:3d} rate={r['rate']:.3f} CI_hi={r['ci_hi']:.3f}"
        )

    # ---- ensemble backtest (walk-forward) ----
    # candidate builders take (day, prior_rate_map) -> pool of 20
    def crowd_vote(preds, weight_map=None, size=20, restrict=None):
        cnt = defaultdict(float)
        for p in preds:
            if p["size"] == 0:
                continue
            if restrict is not None and p["method"] not in restrict:
                continue
            w = (
                1.0
                if weight_map is None
                else max(0.0, weight_map.get(p["method"], 0.0))
            )
            for nnum in p["numbers"]:
                try:
                    cnt[int(nnum)] += w
                except (ValueError, TypeError):
                    continue
        ranked = sorted(cnt, key=lambda k: (-cnt[k], k))
        return ranked[:size]

    # prior rate per method up to (not incl) day
    def prior_rates(upto_idx):
        pr = {}
        prn = {}
        for i in range(upto_idx):
            d = days[i]
            actual = draws[d]
            for p in day_pools[d]:
                if p["size"] == 0:
                    continue
                r = len(set(p["numbers"]) & actual) / p["size"]
                pr[p["method"]] = pr.get(p["method"], 0.0) + r
                prn[p["method"]] = prn.get(p["method"], 0) + 1
        return {m: pr[m] / prn[m] for m in pr}, prn

    configs = {
        "crowd_all_size20": [],
        "crowd_size20_only": [],  # only methods with size==20 that day
        "wvote_eff_priorCIlo": [],  # weight = max(0, prior_rate-0.25), restrict to prior reliable
        "wvote_eff_squared": [],  # weight = (prior_rate-0.25)^2 sign-kept
        "best_single_prior": [],  # pick the single method with best prior rate
    }
    MINH = 20  # need >=20 prior days to weight reliably
    for i, day in enumerate(days):
        if i < MINH:
            continue
        actual = draws[day]
        preds = day_pools[day]
        pr, prn = prior_rates(i)
        # eligible = methods seen on >=8 prior days AND present today
        today_methods = {p["method"] for p in preds if p["size"] > 0}
        eff = {
            m for m in today_methods if prn.get(m, 0) >= 8 and pr.get(m, 0) > BASELINE
        }

        # crowd all
        configs["crowd_all_size20"].append(len(set(crowd_vote(preds)) & actual))
        # size20 only
        s20 = [p for p in preds if p["size"] == 20]
        configs["crowd_size20_only"].append(len(set(crowd_vote(s20)) & actual))
        # weighted eff (excess weight)
        wmap = {m: max(0.0, pr.get(m, 0) - BASELINE) for m in eff}
        pool = (
            crowd_vote(preds, weight_map=wmap, restrict=eff) if eff else crowd_vote(s20)
        )
        configs["wvote_eff_priorCIlo"].append(len(set(pool) & actual))
        # squared weight
        wmap2 = {m: (pr.get(m, 0) - BASELINE) ** 2 for m in eff}
        pool2 = (
            crowd_vote(preds, weight_map=wmap2, restrict=eff)
            if eff
            else crowd_vote(s20)
        )
        configs["wvote_eff_squared"].append(len(set(pool2) & actual))
        # best single by prior
        if eff:
            best_m = max(eff, key=lambda m: pr.get(m, 0))
            bp = next(
                (set(p["numbers"]) for p in preds if p["method"] == best_m), set()
            )
            configs["best_single_prior"].append(len(bp & actual))
        else:
            configs["best_single_prior"].append(len(set(crowd_vote(s20)) & actual))

    print(f"\n=== ENSEMBLE BACKTEST (walk-forward, eval days = {len(days) - MINH}) ===")
    print(
        f"{'config':28s} {'mean':>6s} {'P>=8':>6s} {'P>=10':>6s} {'max':>4s} {'min':>4s}"
    )
    summary = {}
    for name, arr in configs.items():
        a = np.array(arr, float)
        if len(a) == 0:
            continue
        summary[name] = {
            "mean": round(a.mean(), 3),
            "p_ge8": round((a >= 8).mean(), 3),
            "p_ge10": round((a >= 10).mean(), 3),
            "max": int(a.max()),
            "min": int(a.min()),
        }
        print(
            f"{name:28s} {a.mean():6.2f} {(a >= 8).mean():6.2f} {(a >= 10).mean():6.2f} "
            f"{int(a.max()):4d} {int(a.min()):4d}"
        )

    # also: best individual long-history method mean (for reference)
    if longp:
        bm = longp[0]
        print(
            f"\nReference: best long-history single method = {bm['method']} "
            f"mean_hits={bm['mean_hits']} rate={bm['rate']}"
        )

    out = {
        "days": len(days),
        "range": [days[0], days[-1]],
        "n_methods": len(rows),
        "reliable_positive": [r["method"] for r in reliable_pos],
        "reliable_positive_long": [r["method"] for r in longp],
        "dead": [r["method"] for r in dead],
        "zero_rate": [r["method"] for r in zero],
        "top15": rows[:15],
        "ensemble_backtest": summary,
        "all_method_stats": rows,
    }
    (Path(__file__).parent / "audit_report.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2)
    )
    print(f"\n-> wrote {Path(__file__).parent / 'audit_report.json'}")


if __name__ == "__main__":
    main()
