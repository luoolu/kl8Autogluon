"""E153: 每个方法近 N 份快照的池动态 — 复读上期 / 天天同池 / 与他人相同。"""

import collections
import csv
import glob
import json
import statistics as st
import sys

N = int(sys.argv[1]) if len(sys.argv) > 1 else 30
draws = {}
for r in csv.DictReader(open("Data/kl8_data.csv")):
    draws[r["date"]] = frozenset(int(r[f"num_{i}"]) for i in range(1, 21))
dates = sorted(draws)
snaps = sorted(glob.glob("Forecasted/kl8/2026-*/ALL_METHODS_PREDICTIONS.json"))[-N:]
pools = collections.defaultdict(dict)
cat = {}
for f in snaps:
    day = f.split("/")[2]
    for p in json.load(open(f))["predictions"]:
        if p["numbers"]:
            pools[p["method"]][day] = frozenset(p["numbers"])
            cat[p["method"]] = p["category"]


def prev(day):
    return draws[[x for x in dates if x < day][-1]]


rows = []
for m, dd in pools.items():
    days = sorted(dd)
    if len(days) < 5:
        continue
    echo = st.mean(len(dd[x] & prev(x)) / len(dd[x]) for x in days)
    stab = st.mean(
        len(dd[a] & dd[b]) / len(dd[a] | dd[b]) for a, b in zip(days, days[1:])
    )
    rows.append(
        (m, cat[m], len(dd[days[-1]]), len(days), round(echo, 3), round(stab, 3))
    )
json.dump(
    rows, open("experiments/e153_followup/results/pool_dynamics.json", "w"), indent=1
)
print("N methods", len(rows))
print("== 最稳定 (相邻日 Jaccard; 随机 size-20 ≈ 0.14)")
for r in sorted(rows, key=lambda r: -r[5])[:25]:
    print(r)
print("== 复读上期最多 (随机 0.25)")
for r in sorted(rows, key=lambda r: -r[4])[:12]:
    print(r)
print("== 复读最少")
for r in sorted(rows, key=lambda r: r[4])[:6]:
    print(r)
