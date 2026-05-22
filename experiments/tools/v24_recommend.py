#!/usr/bin/env python3
"""V2.4 final — 综合最优策略集成: 生成今日推荐
  
  Backtest 17 days winner: X12_recency_x_lstm_w21
    Formula: 0.4 * (last 21d hit freq) + 0.4 * (LSTM rank-weighted score) + 0.2 * (AG mean+q0.6+q0.7+q0.8)
    Mean: 5.65, ≥10: 1/17, ≥12: 1/17, max: 12
  
  Pool A (主推): X12_recency_x_lstm_w21
  Pool B (对冲): X7_sum_rank_anti_dead_lb10 (mean 5.41, ≥10: 2/17 — best ≥10 frequency)
  Pool C (双池共识): A ∩ B
"""
import json
import csv
import sys
from pathlib import Path
from collections import Counter
from typing import List, Dict

sys.path.insert(0, str(Path(__file__).resolve().parent))

from v24_research3 import (
    load_actuals, load_pool, load_ag_score, load_lstm_score,
    load_xlstm_top, x1_ag_only, x3_lstm_only, x5_sum_rank,
    x7_sum_rank_anti_dead, x12_recency_x_lstm,
)

ROOT = Path("/home/luolu/PycharmProjects/kl8Autogluon")
FC_ROOT = ROOT / "Forecasted" / "kl8"


def generate_v24_recommendation(target_date: str) -> dict:
    actuals = load_actuals()
    
    # Pool A: X12 with window=21
    pool_a = sorted(x12_recency_x_lstm(target_date, actuals, window=21, k=20))
    
    # Pool B: X7 sum_rank anti-dead lb=10
    pool_b = sorted(x7_sum_rank_anti_dead(target_date, actuals, lookback=10, k=20))
    
    # Pool C: A ∩ B
    pool_c = sorted(set(pool_a) & set(pool_b))
    
    # Diagnostics: source breakdown for each number in A
    hist = sorted([d for d in actuals if d < target_date])[-21:]
    hit_freq = Counter()
    for d in hist:
        for n in actuals[d]:
            hit_freq[n] += 1
    n_days = len(hist)
    
    lstm_score = load_lstm_score(target_date)
    ag_score = load_ag_score(target_date)
    
    ls_max = max(lstm_score.values()) if lstm_score else 1
    ag_max = max(ag_score.values()) if ag_score else 1
    
    diag = []
    for n in pool_a:
        rec = hit_freq[n] / n_days
        ls = lstm_score.get(n, 0) / ls_max
        ag = ag_score.get(n, 0) / ag_max
        score = 0.4 * rec + 0.4 * ls + 0.2 * ag
        diag.append({
            "n": n, "rec": rec, "lstm": ls, "ag": ag, "score": score,
            "in_b": n in pool_b,
            "in_c": n in pool_c,
        })
    diag.sort(key=lambda x: -x["score"])
    
    return {
        "date": target_date,
        "version": "2.4",
        "pool_a": pool_a,  # X12 recency × lstm × ag
        "pool_b": pool_b,  # X7 sum_rank anti-dead
        "pool_c": pool_c,  # A ∩ B
        "pool_a_size": len(pool_a),
        "pool_b_size": len(pool_b),
        "pool_c_size": len(pool_c),
        "union_size": len(set(pool_a) | set(pool_b)),
        "a_only": sorted(set(pool_a) - set(pool_b)),
        "b_only": sorted(set(pool_b) - set(pool_a)),
        "diag_a": diag,
    }


def main():
    target_date = "2026-05-20"
    result = generate_v24_recommendation(target_date)
    
    print(f"\n=== KL8 v2.4 推荐 — {target_date} ===\n")
    print(f"池 A (主推, X12 recency_x_lstm_w21, mean=5.65/20):")
    print(f"  {result['pool_a']}")
    print(f"\n池 B (对冲, X7 sum_rank anti-dead lb=10, mean=5.41/20, ≥10 最频繁=2/17):")
    print(f"  {result['pool_b']}")
    print(f"\n池 C (双池共识 A∩B, {result['pool_c_size']} 号):")
    print(f"  {result['pool_c']}")
    print(f"\n仅 A 推 ({len(result['a_only'])}):  {result['a_only']}")
    print(f"仅 B 推 ({len(result['b_only'])}):  {result['b_only']}")
    print(f"A∪B = {result['union_size']} 号")
    
    print(f"\n池 A 各号信号分解 (rec=过去21天命中率, lstm=LSTM归一分, ag=AG归一分):")
    print(f"  {'#':>3} {'rec':>6} {'lstm':>6} {'ag':>6} {'score':>6} {'B':>3} {'C':>3}")
    for d in result["diag_a"]:
        b = "✓" if d["in_b"] else " "
        c = "✓" if d["in_c"] else " "
        print(f"  {d['n']:>3} {d['rec']:>6.2f} {d['lstm']:>6.2f} {d['ag']:>6.2f} {d['score']:>6.3f} {b:>3} {c:>3}")
    
    # Save
    out = FC_ROOT / target_date / "v24_recommendation.json"
    with open(out, "w") as f:
        json.dump(result, f, indent=2, default=lambda x: x.__dict__ if hasattr(x, '__dict__') else str(x))
    print(f"\n已保存: {out}")
    
    return result


if __name__ == "__main__":
    main()
