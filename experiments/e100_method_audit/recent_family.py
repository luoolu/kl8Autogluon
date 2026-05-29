#!/usr/bin/env python3
"""E100b — focused construction test on the 9 full-method days (2026-05-20..28).

Question: given the edge lives in the LSTM/xLSTM/DensityOpt family, what size-20
construction maximizes hits? Compare:
  - best single reliable method (oracle-ish upper ref)
  - family consensus (vote among reliable family, unweighted)
  - family consensus + overdue/cold tilt (hot/cold/overdue from kl8_data)
  - current daily combo proxy (union/intersection of top-2)
  - all-488 crowd vote (shown to regress to random)
Leave-one-day-out for any rate-based weighting (no same-day leakage).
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
BASE = 0.25

audit = json.loads((Path(__file__).parent / "audit_report.json").read_text())
DEAD = set(audit["dead"]) | set(audit["zero_rate"])


def load_df():
    df = (
        pd.read_csv(DATA)
        .sort_values("issue")
        .drop_duplicates("issue")
        .reset_index(drop=True)
    )
    return df


def draws_map(df):
    cols = [f"num_{i}" for i in range(1, 21)]
    return {r["date"]: {int(r[c]) for c in cols} for _, r in df.iterrows()}


def features_before(df, date_str, lookback=30):
    """hot/cold/overdue using only draws strictly before date_str (issue-axis)."""
    sub = df[df["date"] < date_str]
    if sub.empty:
        return {}, {}, {}
    cols = [f"num_{i}" for i in range(1, 21)]
    recent = sub.tail(lookback)
    freq = defaultdict(int)
    for _, r in recent.iterrows():
        for c in cols:
            freq[int(r[c])] += 1
    # overdue = draws since last seen
    last_seen = {}
    for idx, (_, r) in enumerate(sub.iterrows()):
        for c in cols:
            last_seen[int(r[c])] = idx
    n = len(sub)
    overdue = {k: n - last_seen.get(k, -1) for k in range(1, 81)}
    hot = {k: freq.get(k, 0) for k in range(1, 81)}
    return hot, overdue, {}


def main():
    df = load_df()
    draws = draws_map(df)
    days = [
        d
        for d in sorted(os.listdir(FC))
        if (FC / d / "ALL_METHODS_PREDICTIONS.json").exists()
        and d >= "2026-05-20"
        and d in draws
    ]
    print(f"Full-method days: {days}")

    pools = {}
    for d in days:
        data = json.loads((FC / d / "ALL_METHODS_PREDICTIONS.json").read_text())
        pools[d] = data["predictions"]

    FAM = {"LSTM", "xLSTM", "DensityOpt"}

    def cat(m):
        return "DensityOpt" if m.startswith("DensityOpt") else m.split("_")[0]

    def reliable_family(d_self):
        """methods in family, not dead, rate>0.27 over OTHER days (LOO)."""
        rate = defaultdict(list)
        for d in days:
            if d == d_self:
                continue
            actual = draws[d]
            for p in pools[d]:
                if p["size"] == 0 or p["method"] in DEAD or cat(p["method"]) not in FAM:
                    continue
                rate[p["method"]].append(len(set(p["numbers"]) & actual) / p["size"])
        return {m for m, rs in rate.items() if np.mean(rs) > 0.27 and len(rs) >= 5}

    def vote(preds, restrict=None, size=20, tilt=None, tilt_w=0.0):
        cnt = defaultdict(float)
        for p in preds:
            if p["size"] == 0:
                continue
            if restrict is not None and p["method"] not in restrict:
                continue
            for n in p["numbers"]:
                cnt[int(n)] += 1.0
        if tilt:
            for k in list(cnt.keys()):
                cnt[k] += tilt_w * tilt.get(k, 0.0)
        return [k for k, _ in sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0]))][
            :size
        ]

    configs = defaultdict(list)
    for d in days:
        actual = draws[d]
        preds = pools[d]
        fam = reliable_family(d)
        size20_all = [p for p in preds if p["size"] == 20 and p["method"] not in DEAD]

        # all-488 crowd (size20)
        configs["crowd_all488_s20"].append(len(set(vote(size20_all)) & actual))
        # family consensus
        configs["family_consensus"].append(len(set(vote(preds, restrict=fam)) & actual))

        # overdue / cold tilt features
        hot, overdue, _ = features_before(df, d)
        # normalize tilts to ~[0,1]
        if overdue:
            omax = max(overdue.values()) or 1
            overdue_n = {k: v / omax for k, v in overdue.items()}
            hmax = max(hot.values()) or 1
            hot_n = {k: v / hmax for k, v in hot.items()}
            cold_n = {k: 1 - v for k, v in hot_n.items()}
        else:
            overdue_n = hot_n = cold_n = {}

        configs["family_+overdue0.5"].append(
            len(set(vote(preds, restrict=fam, tilt=overdue_n, tilt_w=0.5)) & actual)
        )
        configs["family_+cold0.5"].append(
            len(set(vote(preds, restrict=fam, tilt=cold_n, tilt_w=0.5)) & actual)
        )
        configs["family_+hot0.5"].append(
            len(set(vote(preds, restrict=fam, tilt=hot_n, tilt_w=0.5)) & actual)
        )

        # best single reliable family by LOO rate
        if fam:
            loo_rate = {}
            for m in fam:
                rs = []
                for dd in days:
                    if dd == d:
                        continue
                    a2 = draws[dd]
                    for p in pools[dd]:
                        if p["method"] == m and p["size"] > 0:
                            rs.append(len(set(p["numbers"]) & a2) / p["size"])
                if rs:
                    loo_rate[m] = np.mean(rs)
            best_m = max(loo_rate, key=loo_rate.get)
            bp = next(
                (set(p["numbers"]) for p in preds if p["method"] == best_m), set()
            )
            configs["best_single_family"].append(len(bp & actual))

        # top-3 family union (jackpot/sweep, larger pool ref)
        configs["family_consensus_30"].append(
            len(set(vote(preds, restrict=fam, size=30)) & actual)
        )

    print(
        f"\n{'config':26s} {'mean':>6s} {'P>=8':>6s} {'P>=10':>6s} {'max':>4s} {'days'}"
    )
    res = {}
    for name, arr in configs.items():
        a = np.array(arr, float)
        res[name] = {
            "mean": round(a.mean(), 2),
            "p_ge8": round((a >= 8).mean(), 2),
            "p_ge10": round((a >= 10).mean(), 2),
            "max": int(a.max()),
        }
        print(
            f"{name:26s} {a.mean():6.2f} {(a >= 8).mean():6.2f} {(a >= 10).mean():6.2f} {int(a.max()):4d}  {list(a.astype(int))}"
        )

    (Path(__file__).parent / "recent_family.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=2)
    )


if __name__ == "__main__":
    main()
