#!/usr/bin/env python3
"""诊断 v2.3 池 A/B/C 在过去 N 天的实际命中分布。

输出:
  - 每天 A/B/C/A∪B 命中数
  - 命中分布直方图 (≥10, ≥11, ≥12, ≥13)
  - 每号过去 N 天: 推荐频率 r vs 中奖频率 h (核心 overfitting 诊断)
  - 死号识别: r ≥ 0.8 且 r-h ≥ 0.5
"""
import json
import csv
from pathlib import Path
from collections import Counter, defaultdict

ROOT = Path("/home/luolu/PycharmProjects/kl8Autogluon")
FC_ROOT = ROOT / "Forecasted" / "kl8"
DATA_CSV = ROOT / "Data" / "kl8_data.csv"


def load_actuals():
    actual = {}
    with open(DATA_CSV) as f:
        reader = csv.reader(f)
        next(reader, None)
        for row in reader:
            if len(row) < 22:
                continue
            d = row[1].strip()
            try:
                nums = [int(row[i]) for i in range(2, 22)]
                if len(nums) == 20:
                    actual[d] = set(nums)
            except ValueError:
                continue
    return actual


def main(lookback=30):
    actual = load_actuals()
    
    # Find dates with elite_headline.json
    dates = []
    for sub in sorted(FC_ROOT.iterdir()):
        if not sub.is_dir():
            continue
        d = sub.name
        if not (sub / "elite_headline.json").exists():
            continue
        if d not in actual:
            continue  # need actual draw to score
        dates.append(d)
    
    dates = dates[-lookback:]
    print(f"\n=== Diagnostic: Pool A/B/C hit distribution over last {len(dates)} days ===\n")
    
    rows = []
    for d in dates:
        with open(FC_ROOT / d / "elite_headline.json") as f:
            ej = json.load(f)
        v23 = ej.get("v23") or {}
        if not v23:
            continue
        pa = set(v23.get("pool_a_main") or [])
        pb = set(v23.get("pool_b_hedge") or [])
        pc = set(v23.get("pool_c_consensus") or [])
        po = set(v23.get("pool_a_original") or [])  # before anti-overfit
        act = actual[d]
        if not act:
            continue
        ha = len(pa & act)
        hb = len(pb & act)
        hc = len(pc & act)
        hu = len(pa | pb & act) if (pa or pb) else 0  # operator precedence; recompute
        hu = len((pa | pb) & act)
        ho = len(po & act) if po else None
        rows.append({
            "date": d,
            "A": ha, "B": hb, "C": hc, "AuB": hu, "A_orig": ho,
            "A_size": len(pa), "B_size": len(pb), "C_size": len(pc),
            "U_size": len(pa | pb),
        })
    
    # Header
    print(f"{'date':<12} {'A':>3}/{'A#':>3}  {'B':>3}/{'B#':>3}  {'C':>3}/{'C#':>3}  {'A∪B':>3}/{'U#':>3}  {'A_orig':>6}")
    for r in rows:
        ao = f"{r['A_orig']}" if r['A_orig'] is not None else " - "
        print(f"{r['date']:<12} {r['A']:>3}/{r['A_size']:>3}  {r['B']:>3}/{r['B_size']:>3}  {r['C']:>3}/{r['C_size']:>3}  {r['AuB']:>3}/{r['U_size']:>3}  {ao:>6}")
    
    # Stats
    if rows:
        n = len(rows)
        for col in ("A", "B", "C", "AuB", "A_orig"):
            vals = [r[col] for r in rows if r[col] is not None]
            if not vals:
                continue
            mean = sum(vals) / len(vals)
            ge10 = sum(1 for v in vals if v >= 10)
            ge11 = sum(1 for v in vals if v >= 11)
            ge12 = sum(1 for v in vals if v >= 12)
            ge13 = sum(1 for v in vals if v >= 13)
            print(f"\n  {col}: mean={mean:.2f}, ≥10={ge10}/{len(vals)} ({100*ge10/len(vals):.0f}%),  "
                  f"≥11={ge11}/{len(vals)} ({100*ge11/len(vals):.0f}%),  "
                  f"≥12={ge12}/{len(vals)} ({100*ge12/len(vals):.0f}%),  "
                  f"≥13={ge13}/{len(vals)} ({100*ge13/len(vals):.0f}%)")
    
    # Per-number recommendation freq vs hit freq (over the same window)
    print(f"\n\n=== Per-number r (rec freq) vs h (hit freq) over {len(rows)} days ===")
    pool_a_freq = Counter()
    pool_b_freq = Counter()
    pool_u_freq = Counter()
    hit_freq = Counter()
    for d_row in rows:
        d = d_row["date"]
        with open(FC_ROOT / d / "elite_headline.json") as f:
            ej = json.load(f)
        v23 = ej.get("v23") or {}
        for n in v23.get("pool_a_main") or []:
            pool_a_freq[n] += 1
        for n in v23.get("pool_b_hedge") or []:
            pool_b_freq[n] += 1
        union = set(v23.get("pool_a_main") or []) | set(v23.get("pool_b_hedge") or [])
        for n in union:
            pool_u_freq[n] += 1
        for n in actual[d]:
            hit_freq[n] += 1
    
    n = len(rows)
    print(f"\n{'#':>3} {'A_r':>5} {'B_r':>5} {'U_r':>5} {'hit_r':>6} {'over(U-h)':>10} flag")
    
    # Rank by overfit (U-h)
    all_nums = sorted(range(1, 81), key=lambda x: -(pool_u_freq[x]/n - hit_freq[x]/n))
    for num in all_nums[:25]:
        ar = pool_a_freq[num] / n
        br = pool_b_freq[num] / n
        ur = pool_u_freq[num] / n
        hr = hit_freq[num] / n
        over = ur - hr
        flag = ""
        if ur >= 0.8 and over >= 0.5:
            flag = "🔴DEAD"
        elif ur >= 0.8 and over >= 0.3:
            flag = "🟡OVER"
        elif ur >= 0.5 and hr >= 0.4 and (hr - ur) >= 0:
            flag = "🟢GOOD"
        print(f"{num:>3} {ar:>5.2f} {br:>5.2f} {ur:>5.2f} {hr:>6.2f} {over:>+10.2f}  {flag}")
    
    # Cold revival candidates: low r, high h
    print(f"\n\n=== Cold-revival candidates (low r, high h) ===")
    print(f"{'#':>3} {'U_r':>5} {'hit_r':>6} {'h-r':>6} note")
    cold_rev = sorted(range(1, 81), key=lambda x: -(hit_freq[x]/n - pool_u_freq[x]/n))
    for num in cold_rev[:15]:
        ur = pool_u_freq[num] / n
        hr = hit_freq[num] / n
        diff = hr - ur
        if diff > 0:
            note = "📈 hot but ignored" if ur < 0.3 else "OK"
            print(f"{num:>3} {ur:>5.2f} {hr:>6.2f} {diff:>+6.2f} {note}")


if __name__ == "__main__":
    import sys
    lb = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    main(lb)
