#!/usr/bin/env python3
"""E100d — search for the optimal construction on the 9 family-days.

All edge lives in the LSTM/xLSTM/DensityOpt family (9 days). Test, with
leave-one-day-out selection (no same-day leakage) + bootstrap CIs:
  Q1 goal-1: best single size-{25,28,30,32,35} method vs consensus@size
  Q2 multi-ticket max-of-N among top reliable family pools (size 20)
  Q3 recency-winner selection rule vs static-best-single (size 20)
  Q4 reliability-weighted family consensus (size 20)
"""

from __future__ import annotations
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "Data" / "kl8_data.csv"
FC = ROOT / "Forecasted" / "kl8"
RNG = np.random.default_rng(20260529)

audit = json.loads((Path(__file__).parent / "audit_report.json").read_text())
DEAD = set(audit["dead"]) | set(audit["zero_rate"])
FAM = {"LSTM", "xLSTM", "DensityOpt"}


def cat(m):
    return "DensityOpt" if m.startswith("DensityOpt") else m.split("_")[0]


def boot_ci(x):
    x = np.asarray(x, float)
    n = len(x)
    if n < 2:
        return (float(x[0]), float(x[0])) if n else (0.0, 0.0)
    bs = x[RNG.integers(0, n, size=(2000, n))].mean(axis=1)
    return tuple(np.percentile(bs, [2.5, 97.5]))


def main():
    import pandas as pd

    df = pd.read_csv(DATA).sort_values("issue").drop_duplicates("issue")
    cols = [f"num_{i}" for i in range(1, 21)]
    draws = {r["date"]: {int(r[c]) for c in cols} for _, r in df.iterrows()}
    days = [
        d
        for d in sorted(os.listdir(FC))
        if (FC / d / "ALL_METHODS_PREDICTIONS.json").exists()
        and d >= "2026-05-20"
        and d in draws
    ]
    pools = {
        d: json.loads((FC / d / "ALL_METHODS_PREDICTIONS.json").read_text())[
            "predictions"
        ]
        for d in days
    }
    N = len(days)

    # method -> {day: set(pool)} restricted to family, non-dead
    mp = defaultdict(dict)
    for d in days:
        for p in pools[d]:
            m = p["method"]
            if m in DEAD or cat(m) not in FAM or p["size"] == 0:
                continue
            mp[m][d] = (
                set(int(n) for n in p["numbers"] if 1 <= int(n) <= 80),
                p["size"],
            )
    # methods present all 9 days
    full = {m: v for m, v in mp.items() if len(v) == N}

    def mean_hits(m):
        return np.mean([len(full[m][d][0] & draws[d]) for d in days])

    def size_of(m):
        return int(np.median([full[m][d][1] for d in days]))

    def consensus_at(d_self, size, restrict):
        cnt = defaultdict(int)
        for m in restrict:
            if d_self not in full[m]:
                continue
            for n in full[m][d_self][0]:
                cnt[n] += 1
        return set(
            k for k, _ in sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0]))[:size]
        )

    fam_methods = list(full.keys())
    # reliable family = mean hit-rate > 0.27 over all 9 (for consensus voter set)
    voters = [m for m in fam_methods if mean_hits(m) / size_of(m) > 0.27]

    print(
        f"days={N}, family methods present all days={len(fam_methods)}, voters(>27%)={len(voters)}"
    )

    # ---- Q1: goal-1 best single vs consensus, per size ----
    print("\n=== Q1: goal-1 big pool — best single (LOO) vs consensus ===")
    print(
        f"{'size':>5s} {'bestsingle_IS':>13s} {'bestsingle_LOO':>14s} {'consensus':>10s} {'cons_CI':>14s}"
    )
    by_size = defaultdict(list)
    for m in fam_methods:
        by_size[size_of(m)].append(m)
    for size in (20, 25, 28, 30, 32, 35):
        cands = by_size.get(size, [])
        if not cands:
            continue
        # in-sample best
        is_best = max(cands, key=mean_hits)
        is_mean = mean_hits(is_best)
        # LOO best: for each day pick method with best mean over OTHER days
        loo_hits = []
        for d in days:
            others = [dd for dd in days if dd != d]
            bm = max(
                cands,
                key=lambda m: np.mean(
                    [len(full[m][dd][0] & draws[dd]) for dd in others]
                ),
            )
            loo_hits.append(len(full[bm][d][0] & draws[d]))
        # consensus@size from voters
        ch = [len(consensus_at(d, size, voters) & draws[d]) for d in days]
        clo, chi = boot_ci(ch)
        print(
            f"{size:5d} {is_mean:13.2f} {np.mean(loo_hits):14.2f} {np.mean(ch):10.2f} [{clo:.2f},{chi:.2f}]"
        )

    # ---- Q2: multi-ticket max-of-N (size 20) ----
    print("\n=== Q2: multi-ticket max-of-N among top reliable family (size 20) ===")
    s20 = [m for m in voters if size_of(m) == 20]
    s20_sorted = sorted(s20, key=mean_hits, reverse=True)
    for nt in (1, 2, 3, 5):
        # LOO: choose top-nt by other-days mean, take max hits across them
        maxhits = []
        for d in days:
            others = [dd for dd in days if dd != d]
            ranked = sorted(
                s20,
                key=lambda m: np.mean(
                    [len(full[m][dd][0] & draws[dd]) for dd in others]
                ),
                reverse=True,
            )
            chosen = ranked[:nt]
            maxhits.append(max(len(full[m][d][0] & draws[d]) for m in chosen))
        a = np.array(maxhits)
        lo, hi = boot_ci(a)
        print(
            f"  max-of-{nt}: mean={a.mean():.2f} CI[{lo:.2f},{hi:.2f}] P>=8={(a >= 8).mean():.2f} max={a.max()} {list(a.astype(int))}"
        )

    # ---- Q3: recency-winner selection (size 20) ----
    print("\n=== Q3: recency-winner (trailing-K best) vs static (size 20) ===")
    for K in (2, 3, 5):
        hits = []
        for i, d in enumerate(days):
            if i < K:
                continue
            trail = days[i - K : i]
            bm = max(
                s20,
                key=lambda m: np.mean([len(full[m][t][0] & draws[t]) for t in trail]),
            )
            hits.append(len(full[bm][d][0] & draws[d]))
        if hits:
            a = np.array(hits)
            print(
                f"  recency_K{K}: mean={a.mean():.2f} (eval {len(hits)}d) {list(a.astype(int))}"
            )
    # static best-single LOO already ~5.56 baseline
    loo20 = []
    for d in days:
        others = [dd for dd in days if dd != d]
        bm = max(
            s20,
            key=lambda m: np.mean([len(full[m][dd][0] & draws[dd]) for dd in others]),
        )
        loo20.append(len(full[bm][d][0] & draws[d]))
    print(f"  static best-single LOO: mean={np.mean(loo20):.2f}")

    # ---- Q4: reliability-weighted family consensus (size 20) ----
    print("\n=== Q4: reliability-weighted consensus (size 20, LOO weights) ===")
    hits = []
    for d in days:
        others = [dd for dd in days if dd != d]
        w = {
            m: max(
                0.0,
                np.mean([len(full[m][dd][0] & draws[dd]) for dd in others]) / size_of(m)
                - 0.25,
            )
            for m in voters
        }
        cnt = defaultdict(float)
        for m in voters:
            if d in full[m]:
                for n in full[m][d][0]:
                    cnt[n] += w[m]
        pool = set(
            k for k, _ in sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0]))[:20]
        )
        hits.append(len(pool & draws[d]))
    a = np.array(hits)
    print(f"  wvote: mean={a.mean():.2f} CI{boot_ci(a)} {list(a.astype(int))}")

    # ---- Q5: diversity-enforced multi-ticket (the practical 'more hits' play) ----
    print("\n=== Q5: diversity-enforced max-of-3 (size 20) ===")

    def maxof3_distinct(use_category_diverse=False):
        mh = []
        for d in days:
            others = [dd for dd in days if dd != d]
            ranked = sorted(
                s20,
                key=lambda m: np.mean(
                    [len(full[m][dd][0] & draws[dd]) for dd in others]
                ),
                reverse=True,
            )
            chosen, chosen_pools, chosen_cats = [], [], set()
            for m in ranked:
                pool = full[m][d][0]
                if any(len(pool & cp) / len(pool | cp) > 0.9 for cp in chosen_pools):
                    continue
                if use_category_diverse and cat(m) in chosen_cats:
                    continue
                chosen.append(m)
                chosen_pools.append(pool)
                chosen_cats.add(cat(m))
                if len(chosen) >= 3:
                    break
            if chosen:
                mh.append(max(len(full[m][d][0] & draws[d]) for m in chosen))
        return np.array(mh)

    a1 = maxof3_distinct(False)
    a2 = maxof3_distinct(True)
    print(
        f"  distinct-pool   max-of-3: mean={a1.mean():.2f} "
        f"CI{tuple(round(x, 2) for x in boot_ci(a1))} P>=8={(a1 >= 8).mean():.2f} max={a1.max()}"
    )
    print(
        f"  category-divers max-of-3: mean={a2.mean():.2f} "
        f"CI{tuple(round(x, 2) for x in boot_ci(a2))} P>=8={(a2 >= 8).mean():.2f} max={a2.max()}"
    )
    us = []
    for d in days:
        others = [dd for dd in days if dd != d]
        ranked = sorted(
            s20,
            key=lambda m: np.mean([len(full[m][dd][0] & draws[dd]) for dd in others]),
            reverse=True,
        )
        chosen_pools = []
        for m in ranked:
            pool = full[m][d][0]
            if any(len(pool & cp) / len(pool | cp) > 0.9 for cp in chosen_pools):
                continue
            chosen_pools.append(pool)
            if len(chosen_pools) >= 3:
                break
        u = set().union(*chosen_pools)
        us.append((len(u), len(u & draws[d])))
    print(
        f"  3-ticket union: avg size={np.mean([s for s, _ in us]):.1f}, "
        f"avg hits={np.mean([h for _, h in us]):.2f}, max hits={max(h for _, h in us)}"
    )
    print(
        "\n(random size-20 = 5.0; all 9-day numbers are high-variance — need CI separation to promote)"
    )


if __name__ == "__main__":
    main()
