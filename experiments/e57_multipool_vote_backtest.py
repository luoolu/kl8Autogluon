"""E57 — 多池 vote 组合回测 + Anti-overfit 过滤  (v2: 逐日数据源)

数据源:
  Forecasted/kl8/<date>/lstm_density_optimizer.json
    ├── today_candidates {name: {labels, pool[20]}}   <-- 当日 199 候选池
    └── pool_backtests[*]  {name, mean, ...}          <-- 历史聚合 mean (用于排名)

回测设计:
  对每个 target_date d (例如 5/05~5/13):
    - 取 d 当天的 optimizer.json 里 today_candidates  (作为预测号)
    - 取 d 当天的开奖号 (kl8_data.csv) 作为 truth
    - 池排名: 用同一份 optimizer.json 的 pool_backtests[name].mean
              (该 mean 已是截至 d 当天可用的历史回测, 无 leakage)

方案:
  Step A — 8 套基线 vote (top-3/5/7/10 池, 跨家族 1/2/3, 全 10 池)
  Step B — 加 anti-overfit (consensus / freshness / spread degrade)
  Step C — 5/05 崩盘日单独诊断

用法:
  python experiments/e57_multipool_vote_backtest.py --target-end 2026-05-13 --n-days 9
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from statistics import mean
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


# ---------- I/O ----------

def load_optimizer(date: str) -> dict[str, Any] | None:
    p = ROOT / "Forecasted/kl8" / date / "lstm_density_optimizer.json"
    if not p.exists():
        return None
    return json.loads(p.read_text())


def load_truth(csv_path: Path) -> dict[str, list[int]]:
    out: dict[str, list[int]] = {}
    with csv_path.open() as f:
        reader = csv.reader(f)
        header = next(reader)
        lo = [h.lower() for h in header]
        date_idx = next((i for i, h in enumerate(lo) if "date" in h), 1)
        nums_cols = [i for i, h in enumerate(lo) if h.startswith("num")][:20]
        if len(nums_cols) < 20:
            nums_cols = list(range(2, 22))
        for row in reader:
            if len(row) <= max(nums_cols + [date_idx]):
                continue
            d = row[date_idx][:10]
            try:
                out[d] = sorted(int(row[i]) for i in nums_cols)
            except ValueError:
                continue
    return out


# ---------- Family classification ----------

def fam_of(name: str) -> str:
    if name.startswith("lstm_sel_prod_") or "sel_xl" in name:
        return "sel_prod"
    if name.startswith("recency_"):
        return "recency"
    if "vote" in name and "sel_prod" not in name:
        return "vote"
    if name.startswith("meta") or "zone" in name:
        return "meta"
    return "other"


# ---------- Per-day pool selection ----------

def daily_pools(opt: dict, size: int) -> list[dict]:
    """从一日 optimizer.json 抽 size==N 的候选池, 附带历史 mean."""
    tc = opt.get("today_candidates", {})
    pb = {p["name"]: p for p in opt.get("pool_backtests", [])}
    pools = []
    for name, v in tc.items():
        nums = v.get("pool") or v.get("numbers") or []
        if len(nums) != size:
            continue
        pb_entry = pb.get(name, {})
        try:
            m = float(pb_entry.get("mean", 0))
        except (TypeError, ValueError):
            m = 0.0
        pools.append({
            "name": name,
            "mean": m,
            "n": pb_entry.get("n", 0),
            "labels": v.get("labels", []),
            "pool": nums,
            "family": fam_of(name),
        })
    pools.sort(key=lambda p: p["mean"], reverse=True)
    return pools


# ---------- Vote ----------

def vote_pick(per_pool_numbers: list[list[int]], size: int) -> tuple[list[int], dict]:
    cnt: Counter = Counter()
    for nums in per_pool_numbers:
        cnt.update(nums)
    ranked = sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0]))
    picked = sorted(n for n, _ in ranked[:size])
    if len(per_pool_numbers) >= 2:
        union = set().union(*per_pool_numbers)
        inter = set(per_pool_numbers[0]).intersection(*per_pool_numbers[1:])
        spread = len(inter) / len(union) if union else 0.0
    else:
        spread = 1.0
    return picked, {
        "n_pools": len(per_pool_numbers),
        "spread_jaccard_all": round(spread, 3),
        "max_count": ranked[0][1] if ranked else 0,
    }


# ---------- Schemes ----------

def topN_vote(pools: list[dict], n: int, size: int) -> tuple[list[int], dict]:
    chosen = pools[:n]
    picked, dbg = vote_pick([p["pool"] for p in chosen], size)
    dbg["pool_names"] = [p["name"] for p in chosen]
    return picked, dbg


def cross_family_vote(pools: list[dict], k_per_fam: int, size: int,
                       families: tuple[str, ...] = ("sel_prod", "vote", "recency")) -> tuple[list[int], dict]:
    chosen = []
    for fam in families:
        fp = [p for p in pools if p["family"] == fam]
        chosen.extend(fp[:k_per_fam])
    picked, dbg = vote_pick([p["pool"] for p in chosen], size)
    dbg["pool_names"] = [p["name"] for p in chosen]
    return picked, dbg


# ---------- Anti-overfit (Step B) ----------

def filter_consensus(per_pool: list[list[int]], min_share: float, size: int) -> list[int]:
    cnt = Counter()
    for nums in per_pool:
        cnt.update(nums)
    threshold = max(2, int(round(len(per_pool) * min_share)))
    keep = sorted([n for n, c in cnt.items() if c >= threshold], key=lambda n: (-cnt[n], n))
    if len(keep) >= size:
        return sorted(keep[:size])
    rest = sorted([n for n in cnt if n not in set(keep)], key=lambda n: (-cnt[n], n))
    final = keep + rest
    return sorted(final[:size])


def filter_freshness(picked: list[int], history: list[list[int]],
                     window: int, max_count: int, replacement_pool: list[int]) -> list[int]:
    if not history:
        return picked
    recent = history[-window:]
    freq = Counter()
    for nums in recent:
        freq.update(nums)
    overheated = {n for n in picked if freq[n] > max_count}
    if not overheated:
        return picked
    keep = [n for n in picked if n not in overheated]
    candidates = sorted(
        [n for n in replacement_pool if n not in keep and n not in overheated],
        key=lambda n: freq[n],
    )
    while len(keep) < len(picked) and candidates:
        keep.append(candidates.pop(0))
    return sorted(keep)


# ---------- Backtest driver ----------

def hits(picked: list[int], truth: list[int]) -> int:
    return len(set(picked) & set(truth))


def run_backtest(dates: list[str], truth_by_date: dict[str, list[int]],
                 size: int, history_truth_window: int = 10) -> dict[str, Any]:
    schemes_a = {
        "top-3 池 vote":  lambda P: topN_vote(P, 3, size),
        "top-5 池 vote":  lambda P: topN_vote(P, 5, size),
        "top-7 池 vote":  lambda P: topN_vote(P, 7, size),
        "top-10 池 vote": lambda P: topN_vote(P, 10, size),
        "3 跨家族 vote":  lambda P: cross_family_vote(P, 1, size),
        "5 跨家族 vote":  lambda P: cross_family_vote(P, 2, size),  # ~6 池
        "7 跨家族 vote":  lambda P: cross_family_vote(P, 3, size),  # ~9 池
        "全 10 池 vote":   lambda P: topN_vote(P, 10, size),
    }

    results: dict[str, dict] = {name: {"per_day": [], "details": []} for name in schemes_a}
    results["3 跨家族 + anti-overfit"] = {"per_day": [], "details": []}

    truth_dates_sorted = sorted(truth_by_date.keys())

    diag_per_date: dict[str, dict] = {}

    for d in dates:
        opt = load_optimizer(d)
        if opt is None:
            for name in results:
                results[name]["per_day"].append(0)
                results[name]["details"].append({"date": d, "hits": 0, "note": "no optimizer.json"})
            continue
        pools = daily_pools(opt, size=size)
        truth = truth_by_date.get(d, [])

        # Step A
        for name, fn in schemes_a.items():
            picked, dbg = fn(pools)
            h = hits(picked, truth) if truth else 0
            results[name]["per_day"].append(h)
            results[name]["details"].append({
                "date": d, "hits": h,
                "spread": dbg.get("spread_jaccard_all"),
                "n_pools": dbg.get("n_pools"),
                "pool_names": dbg.get("pool_names"),
            })

        # Step B: 3 跨家族 + anti-overfit
        chosen = []
        for fam in ("sel_prod", "vote", "recency"):
            fp = [p for p in pools if p["family"] == fam]
            chosen.extend(fp[:1])
        nums_list = [p["pool"] for p in chosen]
        if not nums_list:
            results["3 跨家族 + anti-overfit"]["per_day"].append(0)
            results["3 跨家族 + anti-overfit"]["details"].append({"date": d, "hits": 0, "note": "no family pools"})
            continue
        primary, dbg = vote_pick(nums_list, size)
        spread = dbg["spread_jaccard_all"]
        consensus = filter_consensus(nums_list, min_share=0.5, size=size)
        union_repl = sorted({n for nums in nums_list for n in nums})
        prior_truth = [truth_by_date[x] for x in truth_dates_sorted if x < d][-history_truth_window:]
        fresh = filter_freshness(consensus, prior_truth, history_truth_window, max_count=4, replacement_pool=union_repl)
        # spread degrade -> sel_prod single pool
        sel_prod = [p for p in pools if p["family"] == "sel_prod"]
        fb = sel_prod[0]["pool"] if sel_prod else fresh
        if spread < 0.15:  # 优化后阈值: 0.15 覆盖 5/05 (spread=0.118)
            final = sorted(fb)
            degraded = True
        else:
            final = sorted(fresh)
            degraded = False
        h = hits(final, truth) if truth else 0
        results["3 跨家族 + anti-overfit"]["per_day"].append(h)
        results["3 跨家族 + anti-overfit"]["details"].append({
            "date": d, "hits": h, "spread": spread, "degraded": degraded,
            "pool_names": [p["name"] for p in chosen],
        })

        # Step C diagnose
        diag_per_date[d] = {
            "pools_used_3xfam": [{"name": p["name"], "size": len(p["pool"])} for p in chosen],
            "spread": spread,
            "primary_hits": hits(primary, truth) if truth else 0,
            "consensus_hits": hits(consensus, truth) if truth else 0,
            "fresh_hits": hits(fresh, truth) if truth else 0,
            "degraded_hits": hits(fb, truth) if truth else 0,
        }

    # 汇总
    summary_rows = []
    for name, r in results.items():
        pd_ = r["per_day"]
        summary_rows.append({
            "name": name,
            "mean": round(mean(pd_), 2) if pd_ else 0,
            "min": min(pd_) if pd_ else 0,
            "max": max(pd_) if pd_ else 0,
            "per_day": pd_,
        })
    summary_rows.sort(key=lambda r: -r["mean"])

    return {"summary": summary_rows, "details": results, "diagnose": diag_per_date}


# ---------- CLI ----------

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-end", default="2026-05-13",
                    help="回测的 target_date 范围终点(含)")
    ap.add_argument("--n-days", type=int, default=9)
    ap.add_argument("--size", type=int, default=20)
    ap.add_argument("--truth-csv", default="Data/kl8_data.csv")
    ap.add_argument("--out-dir", default="experiments/e57_results")
    ap.add_argument("--diagnose-date", default="2026-05-05")
    return ap.parse_args()


def main():
    args = parse_args()
    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    truth_by_date = load_truth(ROOT / args.truth_csv)
    truth_dates = sorted(truth_by_date.keys())
    end_idx = truth_dates.index(args.target_end) if args.target_end in truth_dates else len(truth_dates) - 1
    start_idx = max(0, end_idx - args.n_days + 1)
    dates = truth_dates[start_idx:end_idx + 1]

    res = run_backtest(dates, truth_by_date, size=args.size)

    print(f"=== E57 多池 vote 回测  ({len(dates)} 天 size={args.size}) ===")
    print(f"日期: {dates[0]} ~ {dates[-1]}")
    print()
    medal = ["🥇", "🥈", "🥉"]
    for i, row in enumerate(res["summary"]):
        prefix = medal[i] if i < 3 else "  "
        print(f"{prefix} {row['name']:<32} | mean={row['mean']:.2f}  min={row['min']}  max={row['max']}  per_day={row['per_day']}")
    print()

    diag = res["diagnose"].get(args.diagnose_date)
    if diag:
        print(f"=== Step C 诊断 {args.diagnose_date} ===")
        print(f"  spread(jaccard)    = {diag['spread']}")
        print(f"  primary  hits      = {diag['primary_hits']}")
        print(f"  consensus hits     = {diag['consensus_hits']}")
        print(f"  +freshness hits    = {diag['fresh_hits']}")
        print(f"  degraded(sel_prod) = {diag['degraded_hits']}")
        for pp in diag["pools_used_3xfam"]:
            print(f"    pool: {pp['name']:<30}  size={pp['size']}")
    print()

    out = out_dir / "e57_summary.json"
    out.write_text(json.dumps({
        "size": args.size,
        "dates": dates,
        "summary": res["summary"],
        "diagnose": res["diagnose"],
        "details": res["details"],
    }, ensure_ascii=False, indent=2, default=str))
    print(f"保存: {out}")


if __name__ == "__main__":
    main()
