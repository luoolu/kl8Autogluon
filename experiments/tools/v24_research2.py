#!/usr/bin/env python3
"""V2.4 研究 part 2: 更多策略实验
  
  Hypothesis: maybe small pool with tight density beats large pool.
  Strategies:
    S1: Pure recent hit frequency (no LSTM at all) — just take top-K by hit count over last N days
    S2: Recency + momentum (gap-weighted, recent hits weight more)
    S3: Multi-pool HARD intersection (only numbers in ≥k pools out of N)
    S4: AG high quantile only (AG mean+q0.5+q0.8 union)
    S5: small pool variations: 10, 12, 15, 18, 20, 22, 25
    S6: pool of last-N-day winners (numbers actually drawn in last 5 days = "hot" rotation)
    S7: 'overdue' play (numbers absent for N days)
    S8: Multi-source vote with negative weight on dead numbers
"""
import json
import csv
import sys
from pathlib import Path
from collections import Counter, defaultdict
from typing import List, Dict, Set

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


def load_pool(date: str, key: str) -> List[int]:
    p = FC_ROOT / date / "lstm_density_optimizer.json"
    if not p.exists():
        return []
    try:
        with open(p) as f:
            d = json.load(f)
        tc = d.get("today_candidates", {})
        e = tc.get(key)
        if isinstance(e, dict):
            return [int(n) for n in (e.get("pool") or [])]
        if isinstance(e, list):
            return [int(n) for n in e]
    except (OSError, json.JSONDecodeError):
        pass
    return []


def get_history_dates(target_date: str) -> List[str]:
    dates = []
    for sub in sorted(FC_ROOT.iterdir()):
        if not sub.is_dir():
            continue
        d = sub.name
        if d >= target_date:
            continue
        if (sub / "lstm_density_optimizer.json").exists():
            dates.append(d)
    return sorted(dates)


def get_data_dates_before(target: str, actuals) -> List[str]:
    """All dates with actual draws before target (uses Data/kl8_data.csv directly, more history)."""
    return [d for d in sorted(actuals.keys()) if d < target]


# Strategy S1: top-K by hit count over last N days
def s1_recent_hit_topk(target: str, actuals, window: int, k: int = 20) -> List[int]:
    hist = get_data_dates_before(target, actuals)[-window:]
    if not hist:
        return []
    cnt = Counter()
    for d in hist:
        for n in actuals[d]:
            cnt[n] += 1
    return [n for n, _ in cnt.most_common(k)]


# Strategy S2: weighted recency (more weight to recent days)
def s2_weighted_recency(target: str, actuals, window: int, k: int = 20, decay: float = 0.9) -> List[int]:
    hist = get_data_dates_before(target, actuals)[-window:]
    if not hist:
        return []
    score = Counter()
    n_days = len(hist)
    for i, d in enumerate(hist):
        weight = decay ** (n_days - 1 - i)  # most recent gets weight 1, oldest gets decay^(n-1)
        for n in actuals[d]:
            score[n] += weight
    return [n for n, _ in score.most_common(k)]


# Strategy S3: multi-pool hard intersection
def s3_hard_intersect(target: str, actuals, pool_keys: List[str], min_count: int = 4, k: int = 20) -> List[int]:
    cnt = Counter()
    for key in pool_keys:
        for n in load_pool(target, key):
            cnt[n] += 1
    # Numbers appearing in >= min_count pools
    qualified = [n for n, c in cnt.items() if c >= min_count]
    qualified.sort(key=lambda n: -cnt[n])
    return qualified[:k]


# Strategy S4: AG only
def s4_ag_high_quantile(target: str, k: int = 20) -> List[int]:
    p = FC_ROOT / target / "predictions.csv"
    if not p.exists():
        return []
    score = Counter()
    try:
        with open(p) as f:
            reader = csv.DictReader(f)
            for row in reader:
                try:
                    item = int(row.get("item_id", 0))
                except (ValueError, TypeError):
                    continue
                if not (1 <= item <= 80):
                    continue
                # use mean + q0.7 + q0.8 as score
                try:
                    s = float(row.get("mean", 0)) + float(row.get("0.7", 0)) + float(row.get("0.8", 0))
                except (ValueError, TypeError):
                    continue
                score[item] += s
    except OSError:
        return []
    return [n for n, _ in score.most_common(k)]


# Strategy S5: combine s1 + LSTM (anti-overfit signal: only LSTM picks that ALSO have high recent hits)
def s5_lstm_x_hits(target: str, actuals, window: int, k: int = 20) -> List[int]:
    """LSTM weighted by recent hit count."""
    hist = get_data_dates_before(target, actuals)[-window:]
    hits = Counter()
    for d in hist:
        for n in actuals[d]:
            hits[n] += 1
    
    # LSTM pool aggregates
    lstm_score = Counter()
    for key in ["top5_vote20", "lstm_core15_cold5_vote20", "h256_512_or_w15_50_vote20",
                "joint_lstm_xlstm_all_vote20", "lstm_h256w50_core15_cold5"]:
        for n in load_pool(target, key):
            lstm_score[n] += 1
    
    # Combined: LSTM presence × recent hits
    combined = {}
    for n in range(1, 81):
        ls = lstm_score[n]  # 0..5
        hs = hits[n] / max(window, 1)  # 0..1
        if ls > 0:
            combined[n] = ls * (1 + hs * 2)  # boost LSTM picks by hit history
        else:
            combined[n] = hs * 0.5  # also include very hot non-LSTM picks
    
    return sorted(combined, key=lambda n: -combined[n])[:k]


# Strategy S6: just take last N days' winners (rotating hot)
def s6_recent_winners(target: str, actuals, window: int = 3, k: int = 20) -> List[int]:
    hist = get_data_dates_before(target, actuals)[-window:]
    cnt = Counter()
    for d in hist:
        for n in actuals[d]:
            cnt[n] += 1
    return [n for n, _ in cnt.most_common(k)]


# Strategy S7: overdue (long absence)
def s7_overdue(target: str, actuals, k: int = 20) -> List[int]:
    """Numbers absent longest get top score."""
    hist = get_data_dates_before(target, actuals)
    if not hist:
        return []
    # Last appearance index for each number
    last_seen = {}
    for i, d in enumerate(hist):
        for n in actuals[d]:
            last_seen[n] = i
    
    # Gap = (current date index - last_seen[n])
    cur = len(hist)
    gaps = {n: cur - last_seen.get(n, -1) for n in range(1, 81)}
    return sorted(gaps, key=lambda n: -gaps[n])[:k]


# Strategy S8: ensemble of S1 + S2 + S5 + s4 (with weights tuned)
def s8_ensemble_topk(target: str, actuals, window: int = 14, k: int = 20) -> List[int]:
    pools = {
        "S1": s1_recent_hit_topk(target, actuals, window=window, k=30),
        "S2": s2_weighted_recency(target, actuals, window=window, k=30),
        "S4": s4_ag_high_quantile(target, k=30),
        "S5": s5_lstm_x_hits(target, actuals, window=window, k=30),
    }
    score = Counter()
    weights = {"S1": 1.0, "S2": 1.5, "S4": 0.8, "S5": 1.2}
    for name, pool in pools.items():
        w = weights[name]
        for rank, n in enumerate(pool):
            # Higher rank gets more weight
            score[n] += w * max(0, 30 - rank) / 30
    return [n for n, _ in score.most_common(k)]


def evaluate(fn, name, dates, actuals, k_target=20):
    hits = []
    for d in dates:
        pool = fn(d)
        if not pool or len(pool) < 5:
            continue
        h = len(set(pool) & actuals[d])
        hits.append(h)
    if not hits:
        return None
    n = len(hits)
    return {
        "name": name, "n": n, "mean": sum(hits)/n,
        "ge8": sum(1 for h in hits if h >= 8),
        "ge9": sum(1 for h in hits if h >= 9),
        "ge10": sum(1 for h in hits if h >= 10),
        "ge11": sum(1 for h in hits if h >= 11),
        "ge12": sum(1 for h in hits if h >= 12),
        "max": max(hits), "hits": hits,
    }


def main():
    actuals = load_actuals()
    
    # Use 30 days for evaluation, more history available via Data CSV
    all_dates_with_density = []
    for sub in sorted(FC_ROOT.iterdir()):
        if not sub.is_dir():
            continue
        d = sub.name
        if (sub / "lstm_density_optimizer.json").exists() and d in actuals:
            all_dates_with_density.append(d)
    eval_dates = all_dates_with_density[7:]  # warmup
    print(f"Eval: {len(eval_dates)} days, {eval_dates[0]} ~ {eval_dates[-1]}")
    
    strategies = []
    
    # S1: pure recent hit
    for w in [3, 5, 7, 10, 14, 21, 30]:
        strategies.append((f"S1_recent_w{w}", lambda d, ww=w: s1_recent_hit_topk(d, actuals, window=ww)))
    
    # S2: weighted
    for w, dec in [(7, 0.9), (14, 0.9), (14, 0.85), (21, 0.85), (30, 0.9)]:
        strategies.append((f"S2_wgt_w{w}_d{dec}",
                           lambda d, ww=w, dd=dec: s2_weighted_recency(d, actuals, window=ww, decay=dd)))
    
    # S3: hard intersect of multiple LSTM pools
    base_keys = ["top3_vote20", "top5_vote20", "h256_or_w50_vote20", "h256_512_or_w15_50_vote20",
                 "lstm_core15_cold5_vote20", "joint_lstm_xlstm_all_vote20",
                 "lstm_h256w50_core15_cold5"]
    for mc in [3, 4, 5]:
        strategies.append((f"S3_intersect_mc{mc}",
                           lambda d, m=mc: s3_hard_intersect(d, actuals, base_keys, min_count=m)))
    
    # S4: AG only
    strategies.append(("S4_ag_q0.7+0.8+mean", lambda d: s4_ag_high_quantile(d)))
    
    # S5: LSTM × hits
    for w in [7, 14, 21]:
        strategies.append((f"S5_lstm_x_hits_w{w}",
                           lambda d, ww=w: s5_lstm_x_hits(d, actuals, window=ww)))
    
    # S6: recent winners (last 3-5 days)
    for w in [2, 3, 5]:
        strategies.append((f"S6_winners_w{w}",
                           lambda d, ww=w: s6_recent_winners(d, actuals, window=ww)))
    
    # S7: overdue
    strategies.append(("S7_overdue", lambda d: s7_overdue(d, actuals)))
    
    # S8: ensemble
    for w in [10, 14, 21]:
        strategies.append((f"S8_ensemble_w{w}",
                           lambda d, ww=w: s8_ensemble_topk(d, actuals, window=ww)))
    
    # Pool size sensitivity for top strategies
    for sz in [10, 12, 15, 18, 22, 25]:
        strategies.append((f"S1_w14_size{sz}",
                           lambda d, s=sz: s1_recent_hit_topk(d, actuals, window=14, k=s)))
    
    print(f"\n{'Strategy':<35} {'n':>3} {'mean':>5} {'rate':>5} {'≥8':>3} {'≥9':>3} {'≥10':>3} {'≥11':>3} {'≥12':>3} {'max':>3}  hits")
    print("-" * 130)
    
    results = []
    for name, fn in strategies:
        r = evaluate(fn, name, eval_dates, actuals)
        if r is None:
            continue
        # rate = mean / pool_size; but pool_size differs! re-compute by getting one sample
        sample = fn(eval_dates[-1])
        psize = len(sample)
        rate = r["mean"] / max(psize, 1)
        results.append((r, psize, rate))
        h_str = ",".join(str(h) for h in r["hits"])
        print(f"{name:<35} {r['n']:>3} {r['mean']:>5.2f} {rate*100:>4.1f}% {r['ge8']:>3} {r['ge9']:>3} "
              f"{r['ge10']:>3} {r['ge11']:>3} {r['ge12']:>3} {r['max']:>3}  {h_str}")
    
    print(f"\n{'='*60}")
    print("Top 10 by mean (size=20 strategies):")
    print(f"{'='*60}")
    for r, psize, rate in sorted([x for x in results if 18 <= x[1] <= 22], key=lambda x: -x[0]["mean"])[:10]:
        print(f"  {r['name']:<35} mean={r['mean']:.2f}  ≥10={r['ge10']}/{r['n']}  ≥12={r['ge12']}  max={r['max']}")
    
    print(f"\nTop 5 by per-number hit rate:")
    for r, psize, rate in sorted(results, key=lambda x: -x[2])[:8]:
        print(f"  {r['name']:<35} size={psize}  rate={rate*100:.1f}%  mean={r['mean']:.2f}")


if __name__ == "__main__":
    main()
