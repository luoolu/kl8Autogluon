"""E57.E — Anti-overfit 参数 grid search

基于 e57 v2 的逐日数据加载逻辑, 对 '3 跨家族 + anti-overfit' 方案
做参数搜索, 找到 (mean 最大化) 且 (min hits >= floor) 的最佳组合.

参数空间:
  min_share        ∈ {0.40, 0.50, 0.60, 0.67}     consensus 阈值
  fresh_window     ∈ {5, 10, 15}                  freshness 历史窗口
  fresh_max        ∈ {3, 4, 5, 6, 99}             过热上限 (99=禁用)
  spread_threshold ∈ {0.10, 0.20, 0.30, 0.99}     degrade 触发 (0.99=禁用)
  k_per_family     ∈ {1, 2}                       每家族 top-k

筛选准则: max mean s.t. min >= 3
回测窗: 4/26 ~ 5/13 (18 天)
"""

from __future__ import annotations

import argparse
import json
import sys
from itertools import product
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))

from e57_multipool_vote_backtest import (
    load_optimizer, load_truth, daily_pools,
    vote_pick, filter_consensus, filter_freshness, hits,
)


def run_one(dates, truth_by_date, size, *,
            min_share, fresh_window, fresh_max, spread_threshold, k_per_family):
    truth_dates_sorted = sorted(truth_by_date.keys())
    per_day = []
    n_degraded = 0
    n_consensus_used = 0
    n_freshness_swap = 0
    for d in dates:
        opt = load_optimizer(d)
        if opt is None:
            per_day.append(0)
            continue
        pools = daily_pools(opt, size=size)
        truth = truth_by_date.get(d, [])

        chosen = []
        for fam in ("sel_prod", "vote", "recency"):
            fp = [p for p in pools if p["family"] == fam]
            chosen.extend(fp[:k_per_family])
        if not chosen:
            per_day.append(0)
            continue
        nums_list = [p["pool"] for p in chosen]
        primary, dbg = vote_pick(nums_list, size)
        spread = dbg["spread_jaccard_all"]
        consensus = filter_consensus(nums_list, min_share=min_share, size=size)
        if consensus != primary:
            n_consensus_used += 1
        union_repl = sorted({n for nums in nums_list for n in nums})
        prior_truth = [truth_by_date[x] for x in truth_dates_sorted if x < d][-fresh_window:]
        fresh = filter_freshness(consensus, prior_truth, fresh_window, fresh_max, replacement_pool=union_repl)
        if fresh != consensus:
            n_freshness_swap += 1
        sel_prod = [p for p in pools if p["family"] == "sel_prod"]
        fb = sel_prod[0]["pool"] if sel_prod else fresh
        if spread < spread_threshold:
            final = sorted(fb)
            n_degraded += 1
        else:
            final = sorted(fresh)
        h = hits(final, truth) if truth else 0
        per_day.append(h)
    return {
        "mean": round(mean(per_day), 3) if per_day else 0,
        "min": min(per_day) if per_day else 0,
        "max": max(per_day) if per_day else 0,
        "n_degraded": n_degraded,
        "n_consensus_used": n_consensus_used,
        "n_freshness_swap": n_freshness_swap,
        "per_day": per_day,
    }


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-end", default="2026-05-13")
    ap.add_argument("--n-days", type=int, default=18)
    ap.add_argument("--size", type=int, default=20)
    ap.add_argument("--truth-csv", default="Data/kl8_data.csv")
    ap.add_argument("--floor", type=int, default=3, help="min hits 下限")
    ap.add_argument("--top", type=int, default=10, help="打印前 N 个最佳组合")
    ap.add_argument("--out", default="experiments/e57_results/e57_grid.json")
    return ap.parse_args()


def main():
    args = parse_args()
    truth = load_truth(ROOT / args.truth_csv)
    truth_dates = sorted(truth.keys())
    end_idx = truth_dates.index(args.target_end) if args.target_end in truth_dates else len(truth_dates) - 1
    start_idx = max(0, end_idx - args.n_days + 1)
    dates = truth_dates[start_idx:end_idx + 1]

    grid = {
        "min_share":        [0.50, 0.67],
        "fresh_window":     [10, 15],
        "fresh_max":        [3, 4, 99],
        "spread_threshold": [0.10, 0.20, 0.99],
        "k_per_family":     [1, 2],
    }
    keys = list(grid.keys())
    combos = list(product(*[grid[k] for k in keys]))
    print(f"总组合: {len(combos)}  日期: {dates[0]} ~ {dates[-1]} ({len(dates)} 天)")

    results = []
    for i, combo in enumerate(combos):
        params = dict(zip(keys, combo))
        r = run_one(dates, truth, size=args.size, **params)
        r["params"] = params
        results.append(r)
        if (i + 1) % 50 == 0:
            print(f"  进度 {i+1}/{len(combos)}", flush=True)

    # 排序: 先按 min>=floor 过滤 -> 按 mean desc
    qualified = [r for r in results if r["min"] >= args.floor]
    qualified.sort(key=lambda r: (-r["mean"], -r["min"]))
    unqualified = [r for r in results if r["min"] < args.floor]
    unqualified.sort(key=lambda r: -r["mean"])

    print(f"\n=== Top {args.top} 满足 min>={args.floor} ===")
    if not qualified:
        print(f"(无组合满足 min>={args.floor})")
    for r in qualified[:args.top]:
        p = r["params"]
        print(f"  mean={r['mean']:.2f}  min={r['min']}  max={r['max']}  "
              f"deg={r['n_degraded']:>2}  cons={r['n_consensus_used']:>2}  fresh={r['n_freshness_swap']:>2}  | "
              f"share={p['min_share']:.2f} fw={p['fresh_window']:>2} fm={p['fresh_max']:>2} "
              f"sp={p['spread_threshold']:.2f} k={p['k_per_family']}")

    print(f"\n=== Top {args.top} 全局 (即使 min<{args.floor}) ===")
    for r in (qualified + unqualified)[:args.top]:
        p = r["params"]
        print(f"  mean={r['mean']:.2f}  min={r['min']}  max={r['max']}  "
              f"deg={r['n_degraded']:>2}  | "
              f"share={p['min_share']:.2f} fw={p['fresh_window']:>2} fm={p['fresh_max']:>2} "
              f"sp={p['spread_threshold']:.2f} k={p['k_per_family']}")

    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({
        "dates": dates,
        "qualified_top": qualified[:args.top],
        "all_results": results,
    }, ensure_ascii=False, indent=2, default=str))
    print(f"\n保存: {out_path}")


if __name__ == "__main__":
    main()
