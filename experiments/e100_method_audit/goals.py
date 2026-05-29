#!/usr/bin/env python3
"""E100c — backtest the two user goals.

Goal 1: big pool (25/30/35), maximize hit COUNT. Report mean / P(>=k) / max.
Goal 2: small pool all-hit (选k中k for k=7..10). For an all-hit play we need a
        ranking of numbers by confidence; test three rankings:
          - consensus  : vote count across reliable LSTM/xLSTM/DensityOpt pools
          - hot        : freq in last 30 draws
          - overdue    : draws since last seen
        Metric = P(all k drawn) and mean hits, vs random hypergeometric baseline.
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

audit = json.loads((Path(__file__).parent / "audit_report.json").read_text())
DEAD = set(audit["dead"]) | set(audit["zero_rate"])
FAM = {"LSTM", "xLSTM", "DensityOpt"}


def cat(m):
    return "DensityOpt" if m.startswith("DensityOpt") else m.split("_")[0]


def random_allhit(k):
    """P(all k picked are among the 20 drawn of 80)."""
    p = 1.0
    for i in range(k):
        p *= (20 - i) / (80 - i)
    return p


def main():
    df = (
        pd.read_csv(DATA)
        .sort_values("issue")
        .drop_duplicates("issue")
        .reset_index(drop=True)
    )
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

    def reliable_family(d_self):
        rate = defaultdict(list)
        for d in days:
            if d == d_self:
                continue
            a = draws[d]
            for p in pools[d]:
                if p["size"] == 0 or p["method"] in DEAD or cat(p["method"]) not in FAM:
                    continue
                rate[p["method"]].append(len(set(p["numbers"]) & a) / p["size"])
        return {m for m, rs in rate.items() if np.mean(rs) > 0.27 and len(rs) >= 5}

    def consensus_rank(preds, restrict):
        cnt = defaultdict(int)
        for p in preds:
            if restrict is not None and p["method"] not in restrict:
                continue
            for n in p["numbers"]:
                v = int(n)
                if 1 <= v <= 80:
                    cnt[v] += 1
        return [k for k, _ in sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0]))]

    def feats(date_str, lookback=30):
        sub = df[df["date"] < date_str]
        recent = sub.tail(lookback)
        freq = defaultdict(int)
        for _, r in recent.iterrows():
            for c in cols:
                freq[int(r[c])] += 1
        last = {}
        for idx, (_, r) in enumerate(sub.iterrows()):
            for c in cols:
                last[int(r[c])] = idx
        n = len(sub)
        hot = sorted(range(1, 81), key=lambda k: -freq.get(k, 0))
        overdue = sorted(range(1, 81), key=lambda k: -(n - last.get(k, -1)))
        return hot, overdue

    # ---- Goal 1: big pool ----
    print("=== GOAL 1: big pool, maximize hit count (family consensus) ===")
    print(
        f"{'size':>5s} {'mean':>6s} {'rand':>6s} {'P>=half':>8s} {'max':>4s}  per-day"
    )
    for size in (25, 30, 35):
        hits = []
        for d in days:
            fam = reliable_family(d)
            rank = consensus_rank(pools[d], fam)
            pool = rank[:size]
            hits.append(len(set(pool) & draws[d]))
        a = np.array(hits)
        half = size // 2
        print(
            f"{size:5d} {a.mean():6.2f} {size * 0.25:6.2f} {(a >= half).mean():8.2f} {a.max():4d}  {list(a)}"
        )

    # ---- Goal 2: small all-hit ----
    print("\n=== GOAL 2: small pool 选k中k (all-hit probability) ===")
    print(
        f"{'rank':>10s} {'k':>3s} {'allhit':>7s} {'rand':>9s} {'lift':>5s} {'meanhits':>8s}"
    )
    for ranking in ("consensus", "hot", "overdue"):
        for k in (7, 8, 9, 10):
            allhit = 0
            mh = []
            for d in days:
                if ranking == "consensus":
                    rank = consensus_rank(pools[d], reliable_family(d))
                else:
                    hot, overdue = feats(d)
                    rank = hot if ranking == "hot" else overdue
                pick = rank[:k]
                h = len(set(pick) & draws[d])
                mh.append(h)
                if h == k:
                    allhit += 1
            rate = allhit / len(days)
            rnd = random_allhit(k)
            lift = rate / rnd if rnd > 0 else float("inf")
            print(
                f"{ranking:>10s} {k:3d} {rate:7.2f} {rnd:9.5f} {lift:5.1f} {np.mean(mh):8.2f}"
            )

    print(
        f"\n(days={len(days)}; all-hit over so few days is high-variance — directional only)"
    )
    print(
        "random 选k中k 期望等待: "
        + ", ".join(f"k{k}={1 / random_allhit(k):.0f}draws" for k in (7, 8, 9, 10))
    )


if __name__ == "__main__":
    main()
