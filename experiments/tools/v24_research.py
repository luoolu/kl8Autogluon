#!/usr/bin/env python3
"""V2.4 设计研究：walk-forward 回测多种策略，找最优 20 号池配置。

策略 (P-prefix = pool, F-prefix = filter):
  P0  : v2.3 原 A 池 (lstm_core15_npts5_20)
  P1  : v2.2 原 B 池 (h256_512_or_w15_50_vote20)
  P2  : top3_vote20
  P3  : top5_vote20
  P4  : joint_lstm_xlstm_all_vote20
  P5  : lstm_h256w50_core15_cold5
  
  F-A0: P0 无过滤 (baseline)
  F-A3: P0 + v2.3 anti-overfit (max_swap=5, th=0.8, lookback=7)
  F-A5: P0 + 激进 anti-overfit (max_swap=8, th=0.7, lookback=10)
  F-A7: P0 + super-aggressive (max_swap=10, th=0.5, lookback=14)
  
  F-B*: 同上但应用于 P1 (B 池)
  
  E1 : ensemble = top-20 by hit-history score over multiple pools (动态权重)
  E2 : ensemble + anti-overfit + cold-revival
  E3 : 多池 union top-20 (按历史命中率加权投票)
"""
import json
import csv
import sys
from pathlib import Path
from collections import Counter, defaultdict
from typing import List, Dict, Set, Tuple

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
    """All dates with density_optimizer.json strictly before target_date."""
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


def anti_overfit_filter(pool: List[int], target_date: str, ref_key: str,
                         max_swap: int, threshold: float, lookback: int,
                         actuals: Dict[str, Set[int]],
                         lstm_rank_key: str = "top5_vote20") -> List[int]:
    """Replace 'dead' numbers (high rec freq, low hit freq).

    'Dead' = rec_freq >= threshold AND (rec_freq - hit_freq) is largest.
    Replacement = today's pool from `lstm_rank_key` minus current pool minus dead-fellow.
    """
    hist = [d for d in get_history_dates(target_date) if d in actuals]
    hist = hist[-lookback:]
    if len(hist) < 3:
        return list(pool)
    
    pool_freq = Counter()
    hit_freq = Counter()
    for d in hist:
        ref_pool = load_pool(d, ref_key)
        for n in ref_pool:
            pool_freq[n] += 1
        for n in actuals[d]:
            hit_freq[n] += 1
    
    n_days = len(hist)
    candidates = []
    pool_set = set(pool)
    for n in pool:
        r = pool_freq[n] / n_days
        h = hit_freq[n] / n_days
        if r >= threshold:
            candidates.append((n, r - h, r, h))
    candidates.sort(key=lambda x: -x[1])
    to_remove = [c[0] for c in candidates[:max_swap]]
    
    # Replacement: from today's lstm rank, exclude current pool & dead numbers in history
    # 'dead-history' set: any number with r >= threshold and (r-h) high
    dead_history = set()
    for n in range(1, 81):
        if pool_freq[n] / n_days >= threshold and (pool_freq[n] - hit_freq[n]) / n_days >= 0.5:
            dead_history.add(n)
    
    rank = load_pool(target_date, lstm_rank_key)
    additions = []
    for n in rank:
        if n in pool_set:
            continue
        if n in dead_history:
            continue
        if n in to_remove:
            continue
        additions.append(n)
        if len(additions) >= len(to_remove):
            break
    
    new_pool = [n for n in pool if n not in to_remove] + additions
    return sorted(set(new_pool))[:20]


def build_dynamic_pool(target_date: str, actuals: Dict[str, Set[int]],
                       window: int = 14, top_k: int = 20,
                       pool_keys: List[str] = None) -> List[int]:
    """E1: ensemble dynamic weights.
    
    For each candidate strategy, score = mean hit rate over last `window` days on actual draws.
    Weight each number by (sum over strategies: weight_strat * (1 if num in strat's today pool)).
    Pick top-K by weighted score.
    """
    if pool_keys is None:
        pool_keys = [
            "top3_vote20", "top5_vote20", "h256_or_w50_vote20", "h256_512_or_w15_50_vote20",
            "lstm_core15_cold5_vote20", "joint_lstm_xlstm_all_vote20",
            "lstm_h256w50_core15_cold5",
        ]
    
    hist = [d for d in get_history_dates(target_date) if d in actuals][-window:]
    if not hist:
        return []
    
    # Score each pool key by historical hit rate
    weights = {}
    for k in pool_keys:
        hits = []
        for d in hist:
            p = load_pool(d, k)
            if p and d in actuals:
                hits.append(len(set(p) & actuals[d]) / max(len(p), 1))
        if hits:
            weights[k] = sum(hits) / len(hits)
        else:
            weights[k] = 0
    
    # Aggregate today's pools
    score = Counter()
    for k, w in weights.items():
        today_p = load_pool(target_date, k)
        for n in today_p:
            score[n] += w
    
    if not score:
        return []
    return [n for n, _ in score.most_common(top_k)]


def build_adaptive_pool(target_date: str, actuals: Dict[str, Set[int]],
                         window: int = 14, top_k: int = 20,
                         pool_keys: List[str] = None,
                         apply_anti_overfit: bool = True,
                         apply_cold_revival: bool = True,
                         max_swap: int = 8) -> List[int]:
    """E2: Build pool with dynamic weights + anti-overfit + cold revival.
    
    Step 1: Get base pool from dynamic ensemble (top 25-30 by weighted score).
    Step 2: Filter dead numbers (r >= 0.8, h <= 0.3 over window).
    Step 3: Inject cold-revival (h - r > 0.15 over window, currently absent).
    """
    if pool_keys is None:
        pool_keys = [
            "top3_vote20", "top5_vote20", "h256_or_w50_vote20", "h256_512_or_w15_50_vote20",
            "lstm_core15_cold5_vote20", "joint_lstm_xlstm_all_vote20",
            "lstm_h256w50_core15_cold5",
        ]
    
    hist = [d for d in get_history_dates(target_date) if d in actuals][-window:]
    if len(hist) < 3:
        return build_dynamic_pool(target_date, actuals, window, top_k, pool_keys)
    
    # Score each strategy by hit rate
    strat_weights = {}
    for k in pool_keys:
        hits = []
        for d in hist:
            p = load_pool(d, k)
            if p:
                hits.append(len(set(p) & actuals[d]) / max(len(p), 1))
        if hits:
            strat_weights[k] = sum(hits) / len(hits)
    
    # Aggregate today's score
    score = Counter()
    for k, w in strat_weights.items():
        today_p = load_pool(target_date, k)
        for n in today_p:
            score[n] += w
    
    # Per-number historical stats: how often was it in any pool, how often did it hit
    union_freq = Counter()
    hit_freq = Counter()
    for d in hist:
        union = set()
        for k in pool_keys:
            for n in load_pool(d, k):
                union.add(n)
        for n in union:
            union_freq[n] += 1
        for n in actuals[d]:
            hit_freq[n] += 1
    
    n_days = len(hist)
    
    # Step 1: Base pool from top 30 by today's score
    base = [n for n, _ in score.most_common(30)]
    
    # Step 2: Anti-overfit — flag (r >= 0.8) AND (h <= 0.3 OR (r-h) >= 0.5)
    dead = set()
    if apply_anti_overfit:
        for n in base:
            r = union_freq[n] / n_days
            h = hit_freq[n] / n_days
            if r >= 0.8 and (h <= 0.3 or r - h >= 0.5):
                dead.add(n)
    
    filtered = [n for n in base if n not in dead]
    
    # Step 3: Cold revival — h significantly > r, h >= 0.4
    if apply_cold_revival:
        revivals = []
        for n in range(1, 81):
            if n in set(filtered):
                continue
            r = union_freq[n] / n_days
            h = hit_freq[n] / n_days
            if h >= 0.4 and h - r >= 0.15:
                revivals.append((n, h - r, h))
        revivals.sort(key=lambda x: -x[1])
        for n, _, _ in revivals[:max_swap]:
            filtered.append(n)
    
    # Trim to top_k by score (preserving revivals)
    revivals_set = set([n for n, _, _ in revivals[:max_swap]]) if apply_cold_revival else set()
    
    def sort_key(n):
        in_revival = 1 if n in revivals_set else 0
        return (-in_revival, -score.get(n, 0))
    
    filtered = sorted(filtered, key=sort_key)
    return filtered[:top_k]


def evaluate(strategy_pool_func, name: str, dates: List[str],
              actuals: Dict[str, Set[int]]) -> dict:
    hits = []
    for d in dates:
        pool = strategy_pool_func(d)
        if not pool or len(pool) < 5:
            continue
        h = len(set(pool) & actuals[d])
        hits.append(h)
    
    if not hits:
        return None
    n = len(hits)
    return {
        "name": name,
        "n_days": n,
        "mean": sum(hits) / n,
        "max": max(hits),
        "min": min(hits),
        "ge8": sum(1 for h in hits if h >= 8),
        "ge9": sum(1 for h in hits if h >= 9),
        "ge10": sum(1 for h in hits if h >= 10),
        "ge11": sum(1 for h in hits if h >= 11),
        "ge12": sum(1 for h in hits if h >= 12),
        "hits": hits,
    }


def main():
    actuals = load_actuals()
    
    # All evaluation dates: those with density_optimizer.json AND actual draw
    all_dates = []
    for sub in sorted(FC_ROOT.iterdir()):
        if not sub.is_dir():
            continue
        d = sub.name
        if (sub / "lstm_density_optimizer.json").exists() and d in actuals:
            all_dates.append(d)
    
    # Need history for filters; use dates after some warmup
    eval_dates = all_dates[7:]  # need 7-day warmup
    print(f"All density_optimizer dates: {len(all_dates)}, eval (after 7d warmup): {len(eval_dates)}")
    print(f"Eval range: {eval_dates[0]} ~ {eval_dates[-1]}")
    
    strategies = []
    
    # Single pools (no filter)
    for key in ["top3_vote20", "top5_vote20", "h256_or_w50_vote20", "h256_512_or_w15_50_vote20",
                "lstm_core15_cold5_vote20", "joint_lstm_xlstm_all_vote20",
                "lstm_h256w50_core15_cold5"]:
        strategies.append((f"P_{key}", lambda d, k=key: load_pool(d, k)))
    
    # Anti-overfit variants on top 2 strategies
    strategies.append(("F_A_top5_swap5_th0.8_lb7",
                       lambda d: anti_overfit_filter(load_pool(d, "top5_vote20"), d, "top5_vote20",
                                                      5, 0.8, 7, actuals)))
    strategies.append(("F_A_top5_swap8_th0.7_lb10",
                       lambda d: anti_overfit_filter(load_pool(d, "top5_vote20"), d, "top5_vote20",
                                                      8, 0.7, 10, actuals)))
    strategies.append(("F_A_top5_swap10_th0.6_lb14",
                       lambda d: anti_overfit_filter(load_pool(d, "top5_vote20"), d, "top5_vote20",
                                                      10, 0.6, 14, actuals)))
    
    strategies.append(("F_B_h256_swap5_th0.8_lb7",
                       lambda d: anti_overfit_filter(load_pool(d, "h256_512_or_w15_50_vote20"),
                                                      d, "h256_512_or_w15_50_vote20",
                                                      5, 0.8, 7, actuals)))
    strategies.append(("F_B_h256_swap8_th0.7_lb10",
                       lambda d: anti_overfit_filter(load_pool(d, "h256_512_or_w15_50_vote20"),
                                                      d, "h256_512_or_w15_50_vote20",
                                                      8, 0.7, 10, actuals)))
    strategies.append(("F_B_h256_swap10_th0.6_lb14",
                       lambda d: anti_overfit_filter(load_pool(d, "h256_512_or_w15_50_vote20"),
                                                      d, "h256_512_or_w15_50_vote20",
                                                      10, 0.6, 14, actuals)))
    
    # Dynamic ensemble
    for w in [7, 10, 14, 21]:
        strategies.append((f"E1_dynamic_w{w}",
                           lambda d, ww=w: build_dynamic_pool(d, actuals, window=ww, top_k=20)))
    
    # Adaptive ensemble (with anti-overfit + cold revival)
    for w in [10, 14, 21]:
        for ms in [5, 8]:
            strategies.append((f"E2_adapt_w{w}_swap{ms}",
                               lambda d, ww=w, m=ms: build_adaptive_pool(
                                   d, actuals, window=ww, top_k=20, max_swap=m,
                                   apply_anti_overfit=True, apply_cold_revival=True)))
    
    # E3: ablation (no anti-overfit)
    for w in [14]:
        strategies.append((f"E3_dynaonly_w{w}",
                           lambda d, ww=w: build_adaptive_pool(
                               d, actuals, window=ww, top_k=20, max_swap=8,
                               apply_anti_overfit=False, apply_cold_revival=False)))
        strategies.append((f"E4_revivalonly_w{w}",
                           lambda d, ww=w: build_adaptive_pool(
                               d, actuals, window=ww, top_k=20, max_swap=8,
                               apply_anti_overfit=False, apply_cold_revival=True)))
    
    print(f"\n{'Strategy':<40} {'n':>4} {'mean':>5} {'≥8':>4} {'≥9':>4} {'≥10':>4} {'≥11':>4} {'≥12':>4}  hits")
    print("-" * 110)
    
    results = []
    for name, fn in strategies:
        r = evaluate(fn, name, eval_dates, actuals)
        if r is None:
            continue
        results.append(r)
        h_str = ",".join(str(h) for h in r["hits"])
        print(f"{name:<40} {r['n_days']:>4} {r['mean']:>5.2f} {r['ge8']:>4} {r['ge9']:>4} "
              f"{r['ge10']:>4} {r['ge11']:>4} {r['ge12']:>4}  {h_str}")
    
    # Sort by mean
    print(f"\n{'='*60}")
    print("Top 8 by mean:")
    print(f"{'='*60}")
    for r in sorted(results, key=lambda x: -x["mean"])[:8]:
        print(f"  {r['name']:<40} mean={r['mean']:.2f}  ≥10={r['ge10']}/{r['n_days']}  ≥12={r['ge12']}")
    
    print(f"\nTop 5 by ≥10 count:")
    for r in sorted(results, key=lambda x: (-x["ge10"], -x["mean"]))[:5]:
        print(f"  {r['name']:<40} ≥10={r['ge10']}/{r['n_days']}  mean={r['mean']:.2f}")


if __name__ == "__main__":
    main()
