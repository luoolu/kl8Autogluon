#!/usr/bin/env python3
"""V2.4 part 4: 真正的多源 ensemble — LSTM + statistical recency (forced diversity)
  
  Idea: forcibly include K_a numbers from LSTM consensus + K_b numbers from pure recency
  with K_a + K_b = 20. Search for optimal split.
  
  Hypothesis: LSTM picks have correlation ~0.7 with each other (same source).
  Recency is uncorrelated. Forced diversity may reduce variance and increase ≥X count.
"""
import json
import csv
import sys
from pathlib import Path
from collections import Counter
from typing import List

ROOT = Path("/home/luolu/PycharmProjects/kl8Autogluon")
FC_ROOT = ROOT / "Forecasted" / "kl8"
DATA_CSV = ROOT / "Data" / "kl8_data.csv"


def load_actuals():
    actual = {}
    with open(DATA_CSV) as f:
        for row in csv.reader(f):
            if len(row) > 21:
                d = row[1].strip()
                try:
                    nums = [int(row[i]) for i in range(2, 22)]
                    if len(nums) == 20:
                        actual[d] = set(nums)
                except ValueError:
                    pass
    return actual


def load_pool(date, key):
    p = FC_ROOT / date / "lstm_density_optimizer.json"
    if not p.exists():
        return []
    with open(p) as f:
        d = json.load(f)
    e = d.get("today_candidates", {}).get(key)
    if isinstance(e, dict):
        return [int(n) for n in (e.get("pool") or [])]
    if isinstance(e, list):
        return [int(n) for n in e]
    return []


def lstm_consensus_top(date, k=20):
    """Multi-pool consensus."""
    keys = ["top3_vote20", "top5_vote20", "h256_or_w50_vote20", "h256_512_or_w15_50_vote20",
            "lstm_core15_cold5_vote20", "joint_lstm_xlstm_all_vote20",
            "lstm_h256w50_core15_cold5"]
    cnt = Counter()
    for key in keys:
        for n in load_pool(date, key):
            cnt[n] += 1
    return [n for n, _ in cnt.most_common(k)]


def recency_top(date, actuals, window=14, k=20):
    hist = sorted([d for d in actuals if d < date])[-window:]
    cnt = Counter()
    for d in hist:
        for n in actuals[d]:
            cnt[n] += 1
    return [n for n, _ in cnt.most_common(k)]


def forced_blend(date, actuals, k_lstm: int, k_rec: int,
                  rec_window: int = 14, total: int = 20) -> List[int]:
    """Take top K_lstm from LSTM + top K_rec from recency (deduplicated, padded)."""
    lstm_top = lstm_consensus_top(date, k=k_lstm * 2)  # extra to handle dups
    rec_top = recency_top(date, actuals, window=rec_window, k=k_rec * 2)
    
    pool = []
    for n in lstm_top[:k_lstm]:
        if n not in pool:
            pool.append(n)
    
    for n in rec_top:
        if len(pool) >= k_lstm + k_rec:
            break
        if n not in pool:
            pool.append(n)
    
    # Pad if needed (LSTM dedup left holes)
    for n in lstm_top + rec_top:
        if len(pool) >= total:
            break
        if n not in pool:
            pool.append(n)
    
    return pool[:total]


def evaluate(fn, name, dates, actuals):
    hits = []
    for d in dates:
        pool = fn(d)
        if not pool or len(pool) < 5:
            continue
        h = len(set(pool) & actuals[d])
        hits.append((d, h, len(pool)))
    if not hits:
        return None
    h_arr = [h for _, h, _ in hits]
    return {
        "name": name, "n": len(hits), "mean": sum(h_arr) / len(h_arr),
        "ge8": sum(1 for h in h_arr if h >= 8),
        "ge9": sum(1 for h in h_arr if h >= 9),
        "ge10": sum(1 for h in h_arr if h >= 10),
        "ge11": sum(1 for h in h_arr if h >= 11),
        "ge12": sum(1 for h in h_arr if h >= 12),
        "max": max(h_arr),
        "size": hits[0][2] if hits else 0,
        "hits": h_arr,
    }


def main():
    actuals = load_actuals()
    
    eval_dates = []
    for sub in sorted(FC_ROOT.iterdir()):
        if not sub.is_dir():
            continue
        d = sub.name
        if (sub / "lstm_density_optimizer.json").exists() and d in actuals:
            eval_dates.append(d)
    eval_dates = eval_dates[7:]
    print(f"Eval: {len(eval_dates)} days, {eval_dates[0]} ~ {eval_dates[-1]}")
    
    strategies = []
    # Pure baselines
    strategies.append(("LSTM only", lambda d: lstm_consensus_top(d, k=20)))
    strategies.append(("Recency w14", lambda d: recency_top(d, actuals, window=14, k=20)))
    strategies.append(("Recency w21", lambda d: recency_top(d, actuals, window=21, k=20)))
    strategies.append(("Recency w7", lambda d: recency_top(d, actuals, window=7, k=20)))
    
    # Forced blends (20 total)
    for k_l, k_r in [(20, 0), (18, 2), (16, 4), (15, 5), (14, 6), (12, 8), (10, 10), (8, 12), (6, 14), (4, 16), (0, 20)]:
        for w in [7, 14, 21]:
            strategies.append((f"L{k_l}+R{k_r}_w{w}",
                               lambda d, kl=k_l, kr=k_r, ww=w: forced_blend(
                                   d, actuals, kl, kr, ww, 20)))
    
    print(f"\n{'Strategy':<25} {'sz':>3} {'n':>3} {'mean':>5} {'≥8':>3} {'≥9':>3} {'≥10':>3} {'≥11':>3} {'≥12':>3} {'max':>3}")
    print("-" * 90)
    
    results = []
    for name, fn in strategies:
        r = evaluate(fn, name, eval_dates, actuals)
        if r is None:
            continue
        results.append(r)
        print(f"{name:<25} {r['size']:>3} {r['n']:>3} {r['mean']:>5.2f} "
              f"{r['ge8']:>3} {r['ge9']:>3} {r['ge10']:>3} {r['ge11']:>3} {r['ge12']:>3} {r['max']:>3}")
    
    print(f"\n{'='*60}")
    print("Top 10 by mean:")
    print(f"{'='*60}")
    for r in sorted(results, key=lambda x: -x["mean"])[:10]:
        print(f"  {r['name']:<25} mean={r['mean']:.2f}  ≥10={r['ge10']}/{r['n']}  ≥12={r['ge12']}  max={r['max']}")
    
    print(f"\nTop 10 by ≥10:")
    for r in sorted(results, key=lambda x: (-x["ge10"], -x["mean"]))[:10]:
        print(f"  {r['name']:<25} ≥10={r['ge10']}/{r['n']}  mean={r['mean']:.2f}  ≥12={r['ge12']}")
    
    print(f"\nTop 10 by ≥9:")
    for r in sorted(results, key=lambda x: (-r["ge9"] if r is x else 0, -x["ge9"], -x["mean"]))[:10]:
        print(f"  {r['name']:<25} ≥9={r['ge9']}/{r['n']}  mean={r['mean']:.2f}  ≥10={r['ge10']}")


if __name__ == "__main__":
    main()
