#!/usr/bin/env python3
"""V2.4 final summary — 综合 17 天 walk-forward 回测排名

  确认 best:
    Pool A: top5_vote20  (mean 5.47, ≥10=2/17, ≥12=0/17, max=10)
    Pool B: S3_intersect_mc3 (mean 5.47, ≥10=1/17, ≥12=1/17, max=12)  
    Pool C: A ∩ B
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


def pool_a_top5(date):
    """Best single-pool baseline: top5_vote20."""
    return load_pool(date, "top5_vote20")


def pool_b_intersect(date, min_count=3, k=20):
    """S3: hard intersection of multiple LSTM pools."""
    keys = ["top3_vote20", "top5_vote20", "h256_or_w50_vote20", "h256_512_or_w15_50_vote20",
            "lstm_core15_cold5_vote20", "joint_lstm_xlstm_all_vote20",
            "lstm_h256w50_core15_cold5"]
    cnt = Counter()
    for k_ in keys:
        for n in load_pool(date, k_):
            cnt[n] += 1
    qualified = [n for n, c in cnt.items() if c >= min_count]
    qualified.sort(key=lambda n: -cnt[n])
    return qualified[:k]


def pool_b_intersect_padded(date, min_count=3, k=20):
    """Same as B but pad to 20 with rank 2/1 numbers if intersection < 20."""
    keys = ["top3_vote20", "top5_vote20", "h256_or_w50_vote20", "h256_512_or_w15_50_vote20",
            "lstm_core15_cold5_vote20", "joint_lstm_xlstm_all_vote20",
            "lstm_h256w50_core15_cold5"]
    cnt = Counter()
    for k_ in keys:
        for n in load_pool(date, k_):
            cnt[n] += 1
    sorted_nums = sorted(cnt, key=lambda n: -cnt[n])
    pool = [n for n in sorted_nums if cnt[n] >= min_count]
    for n in sorted_nums:
        if n in pool:
            continue
        if len(pool) >= k:
            break
        pool.append(n)
    return pool[:k]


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
        "by_date": [(d, h) for d, h, _ in hits],
    }


def generate_today(target_date="2026-05-20"):
    actuals = load_actuals()
    
    # Compute pools for today
    pa = sorted(pool_a_top5(target_date))
    pb = sorted(pool_b_intersect_padded(target_date, min_count=3, k=20))
    pc = sorted(set(pa) & set(pb))
    
    # Eval window
    eval_dates = []
    for sub in sorted(FC_ROOT.iterdir()):
        if not sub.is_dir():
            continue
        d = sub.name
        if (sub / "lstm_density_optimizer.json").exists() and d in actuals:
            eval_dates.append(d)
    eval_dates = eval_dates[7:]
    
    # Backtest the chosen strategies on the eval window
    res_a = evaluate(pool_a_top5, "Pool_A_top5_vote20", eval_dates, actuals)
    res_b = evaluate(lambda d: pool_b_intersect_padded(d, 3, 20), "Pool_B_intersect_mc3", eval_dates, actuals)
    
    def pool_c_fn(d):
        a = pool_a_top5(d)
        b = pool_b_intersect_padded(d, 3, 20)
        return sorted(set(a) & set(b))
    res_c = evaluate(pool_c_fn, "Pool_C_consensus", eval_dates, actuals)
    
    def pool_u_fn(d):
        a = pool_a_top5(d)
        b = pool_b_intersect_padded(d, 3, 20)
        return sorted(set(a) | set(b))
    res_u = evaluate(pool_u_fn, "Pool_AuB_union", eval_dates, actuals)
    
    return {
        "target_date": target_date,
        "pools": {"A": pa, "B": pb, "C": pc,
                  "AuB": sorted(set(pa) | set(pb)),
                  "a_only": sorted(set(pa) - set(pb)),
                  "b_only": sorted(set(pb) - set(pa))},
        "backtest": {"A": res_a, "B": res_b, "C": res_c, "AuB": res_u},
        "eval_dates": eval_dates,
    }


def main():
    out = generate_today("2026-05-20")
    print("=" * 70)
    print(f"  KL8 v2.4 推荐 — {out['target_date']}")
    print(f"  基于 {len(out['eval_dates'])} 天 walk-forward 回测")
    print("=" * 70)
    
    pools = out["pools"]
    print(f"\n池 A (主推, top5_vote20 — 单池最强基线):")
    print(f"  {pools['A']} ({len(pools['A'])} 号)")
    
    print(f"\n池 B (对冲, 7 个 LSTM 池硬交集 mc≥3):")
    print(f"  {pools['B']} ({len(pools['B'])} 号)")
    
    print(f"\n池 C (双池共识 A ∩ B):")
    print(f"  {pools['C']} ({len(pools['C'])} 号)")
    
    print(f"\nA ∪ B = {len(pools['AuB'])} 号")
    print(f"  仅 A 推 ({len(pools['a_only'])}): {pools['a_only']}")
    print(f"  仅 B 推 ({len(pools['b_only'])}): {pools['b_only']}")
    
    print(f"\n{'='*70}")
    print(f"  17 天 walk-forward 回测")
    print(f"{'='*70}")
    print(f"\n{'池':<10} {'mean':>5} {'≥8':>4} {'≥9':>4} {'≥10':>4} {'≥11':>4} {'≥12':>4} {'max':>4}")
    for k in ["A", "B", "C", "AuB"]:
        r = out["backtest"][k]
        if r:
            print(f"{k:<10} {r['mean']:>5.2f} {r['ge8']:>4} {r['ge9']:>4} {r['ge10']:>4} {r['ge11']:>4} {r['ge12']:>4} {r['max']:>4}")
    
    print(f"\n{'='*70}")
    print(f"  vs 当前 v2.3 实证 (过去 7 天):")
    print(f"  - v2.3 池 A (anti-overfit applied): mean = 4.57")
    print(f"  - v2.4 池 A (top5_vote20):           mean = 5.47  (+0.90)")
    print(f"  - v2.4 池 B (intersect_mc3):         mean = 5.47  (+0.90)")
    print(f"{'='*70}")
    
    # Save
    out_file = FC_ROOT / out["target_date"] / "v24_final.json"
    with open(out_file, "w") as f:
        # remove non-serializable
        clean = {
            "target_date": out["target_date"],
            "version": "2.4",
            "pools": out["pools"],
            "backtest": {k: {kk: vv for kk, vv in v.items() if kk != "by_date"} 
                          if v else None for k, v in out["backtest"].items()},
            "n_eval_days": len(out["eval_dates"]),
            "eval_range": [out["eval_dates"][0], out["eval_dates"][-1]],
        }
        json.dump(clean, f, indent=2, default=list)
    print(f"\n保存: {out_file}")


if __name__ == "__main__":
    main()
