#!/usr/bin/env python3
"""V2.4 研究 part 3: 跨源融合 (AG + LSTM + xLSTM + recency)
  
  Hypothesis: Independent signal sources may have lower correlation, so consensus
  picks could exceed single-source top hit rate.
  
  Strategies:
    X1: Pure AG (sum of mean+q0.6+q0.7+q0.8) top-20
    X2: Pure xLSTM
    X3: Pure LSTM (max scoring across 5 lstm pool variants)
    X4: AG ∩ LSTM (any LSTM pool)
    X5: Weighted multi-source: each source contributes ranks → sum-rank top 20
    X6: Triple consensus: AG-top30 ∩ LSTM-top30 ∩ xLSTM-top30
    X7: Sum-rank with anti-overfit (only filter VERY DEAD: r=1.0, h=0)
    X8: AG-mean only
    X9: AG q0.8 only
    X10: AG_q0.8 ∩ LSTM-vote (top10 each) → high precision
"""
import json
import csv
from pathlib import Path
from collections import Counter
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


def load_ag_score(date: str, quantiles: List[str] = None) -> Dict[int, float]:
    """Load AG predictions and compute combined score.
    
    Format: each row = (model, preset, timestamp, quantile, number_1..number_20).
    Score = sum over rows in `quantiles`: rank-based weight (number_1=20 ... number_20=1).
    """
    if quantiles is None:
        quantiles = ["mean", "0.6", "0.7", "0.8"]
    p = FC_ROOT / date / "predictions.csv"
    if not p.exists():
        return {}
    score = Counter()
    try:
        with open(p) as f:
            reader = csv.DictReader(f)
            for row in reader:
                q = row.get("quantile", "")
                if q not in quantiles:
                    continue
                for i in range(1, 21):
                    col = f"number_{i}"
                    try:
                        n = int(row.get(col, 0))
                    except (ValueError, TypeError):
                        continue
                    if 1 <= n <= 80:
                        score[n] += (21 - i)  # rank-based: top gets 20, last gets 1
    except OSError:
        pass
    return dict(score)


def load_lstm_score(date: str) -> Dict[int, float]:
    """Aggregate score from all major LSTM pools."""
    keys = ["top3_vote20", "top5_vote20", "h256_or_w50_vote20", "h256_512_or_w15_50_vote20",
            "lstm_core15_cold5_vote20", "joint_lstm_xlstm_all_vote20",
            "lstm_h256w50_core15_cold5", "lstm_core17_cold5_22"]
    cnt = Counter()
    for k in keys:
        for rank, n in enumerate(load_pool(date, k)):
            cnt[n] += max(1, 25 - rank)  # rank-based weight
    return dict(cnt)


def load_xlstm_top(date: str, k: int = 20) -> List[int]:
    """xLSTM predictions: each row = config × top20 numbers (num_1..num_20)."""
    p = FC_ROOT / date / "xlstm_predictions.csv"
    if not p.exists():
        return []
    score = Counter()
    try:
        with open(p) as f:
            reader = csv.DictReader(f)
            for row in reader:
                for i in range(1, 21):
                    col = f"num_{i}"
                    try:
                        n = int(row.get(col, 0))
                    except (ValueError, TypeError):
                        continue
                    if 1 <= n <= 80:
                        score[n] += (21 - i)  # rank-based weight
    except OSError:
        return []
    return [n for n, _ in score.most_common(k)]


# Strategies
def x1_ag_only(date, k=20) -> List[int]:
    s = load_ag_score(date)
    return sorted(s, key=lambda n: -s[n])[:k]


def x2_xlstm_only(date, k=20) -> List[int]:
    return load_xlstm_top(date, k=k)


def x3_lstm_only(date, k=20) -> List[int]:
    s = load_lstm_score(date)
    return sorted(s, key=lambda n: -s[n])[:k]


def x4_ag_x_lstm_intersect(date, ag_k=30, lstm_k=30, k=20) -> List[int]:
    """AG top30 ∩ LSTM top30, ranked by combined score."""
    ag_top = x1_ag_only(date, k=ag_k)
    lstm_top = x3_lstm_only(date, k=lstm_k)
    inter = list(set(ag_top) & set(lstm_top))
    s = load_ag_score(date)
    ls = load_lstm_score(date)
    
    def comb_score(n):
        # normalize each
        ag_max = max(s.values()) if s else 1
        ls_max = max(ls.values()) if ls else 1
        return s.get(n, 0) / ag_max + ls.get(n, 0) / ls_max
    
    return sorted(inter, key=lambda n: -comb_score(n))[:k]


def x5_sum_rank(date, k=20) -> List[int]:
    """Sum of ranks across AG, LSTM, xLSTM. Lower rank = better."""
    ag_top = x1_ag_only(date, k=80)
    lstm_top = x3_lstm_only(date, k=80)
    xlstm_top = x2_xlstm_only(date, k=80)
    
    rank = {}
    for src in [ag_top, lstm_top, xlstm_top]:
        for r, n in enumerate(src):
            rank[n] = rank.get(n, 0) + r
    # numbers absent from any source get max rank penalty
    for n in range(1, 81):
        present = sum(1 for src in [ag_top, lstm_top, xlstm_top] if n in src)
        rank[n] = rank.get(n, 0) + (3 - present) * 80
    return sorted(rank, key=lambda n: rank[n])[:k]


def x6_triple_consensus(date, top_each=30, k=20) -> List[int]:
    """AG-top30 ∩ LSTM-top30 ∩ xLSTM-top30."""
    ag_top = set(x1_ag_only(date, k=top_each))
    lstm_top = set(x3_lstm_only(date, k=top_each))
    xlstm_top = set(x2_xlstm_only(date, k=top_each))
    inter = ag_top & lstm_top & xlstm_top
    if len(inter) < k:
        # pad with double consensus (any 2 of 3)
        double = (ag_top & lstm_top) | (ag_top & xlstm_top) | (lstm_top & xlstm_top)
        pool = list(inter) + sorted(double - inter)
    else:
        pool = list(inter)
    s = load_ag_score(date)
    pool.sort(key=lambda n: -s.get(n, 0))
    return pool[:k]


def x7_sum_rank_anti_dead(date, actuals, lookback=10, k=20) -> List[int]:
    """Sum-rank but flag VERY DEAD numbers."""
    base = x5_sum_rank(date, k=30)
    # Find very dead numbers: r=1.0 in past `lookback` LSTM pools, h=0 in actuals
    hist = sorted([d for d in actuals if d < date])[-lookback:]
    if len(hist) < 5:
        return base[:k]
    pool_freq = Counter()
    hit_freq = Counter()
    for d in hist:
        union = set()
        for key in ["top5_vote20", "h256_512_or_w15_50_vote20", "joint_lstm_xlstm_all_vote20",
                    "lstm_core15_cold5_vote20"]:
            for n in load_pool(d, key):
                union.add(n)
        for n in union:
            pool_freq[n] += 1
        for n in actuals[d]:
            hit_freq[n] += 1
    
    n_days = len(hist)
    very_dead = set()
    for n in range(1, 81):
        if pool_freq[n] / n_days >= 0.9 and hit_freq[n] / n_days <= 0.1:
            very_dead.add(n)
    
    filtered = [n for n in base if n not in very_dead]
    # Replace dead with next non-dead from sum-rank list
    for n in x5_sum_rank(date, k=80):
        if len(filtered) >= k:
            break
        if n not in filtered and n not in very_dead:
            filtered.append(n)
    return filtered[:k]


def x8_ag_mean_only(date, k=20) -> List[int]:
    s = load_ag_score(date, quantiles=["mean"])
    return sorted(s, key=lambda n: -s[n])[:k]


def x9_ag_q08_only(date, k=20) -> List[int]:
    s = load_ag_score(date, quantiles=["0.8"])
    return sorted(s, key=lambda n: -s[n])[:k]


def x10_high_precision(date, k=20) -> List[int]:
    """AG top-K' ∩ LSTM top-K'  (small intersection, high precision)."""
    return x4_ag_x_lstm_intersect(date, ag_k=20, lstm_k=20, k=k)


def x11_top10_each_union(date, k=20) -> List[int]:
    """top-10 from each source, union, then prioritize multi-source presence."""
    ag10 = x1_ag_only(date, k=10)
    lstm10 = x3_lstm_only(date, k=10)
    xlstm10 = x2_xlstm_only(date, k=10)
    presence = Counter()
    for src in [ag10, lstm10, xlstm10]:
        for n in src:
            presence[n] += 1
    # In >=2: high priority
    union = list(set(ag10) | set(lstm10) | set(xlstm10))
    union.sort(key=lambda n: (-presence[n],))
    if len(union) < k:
        # pad with sum-rank
        for n in x5_sum_rank(date, k=40):
            if n not in union:
                union.append(n)
            if len(union) >= k:
                break
    return union[:k]


def x12_recency_x_lstm(date, actuals, window=10, k=20) -> List[int]:
    """Recent hit count + LSTM presence."""
    hist = sorted([d for d in actuals if d < date])[-window:]
    hit_freq = Counter()
    for d in hist:
        for n in actuals[d]:
            hit_freq[n] += 1
    
    lstm_score = load_lstm_score(date)
    ag_score = load_ag_score(date)
    
    score = {}
    ls_max = max(lstm_score.values()) if lstm_score else 1
    ag_max = max(ag_score.values()) if ag_score else 1
    for n in range(1, 81):
        rec = hit_freq[n] / max(window, 1)
        ls = lstm_score.get(n, 0) / ls_max
        ag = ag_score.get(n, 0) / ag_max
        # combined: emphasize cross-source agreement
        score[n] = 0.4 * rec + 0.4 * ls + 0.2 * ag
    return sorted(score, key=lambda n: -score[n])[:k]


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
    n = len(hits)
    h_arr = [h for _, h, _ in hits]
    return {
        "name": name, "n": n, "mean": sum(h_arr) / n,
        "ge8": sum(1 for h in h_arr if h >= 8),
        "ge9": sum(1 for h in h_arr if h >= 9),
        "ge10": sum(1 for h in h_arr if h >= 10),
        "ge11": sum(1 for h in h_arr if h >= 11),
        "ge12": sum(1 for h in h_arr if h >= 12),
        "max": max(h_arr), "hits": h_arr,
        "size": hits[0][2],
    }


def main():
    actuals = load_actuals()
    
    eval_dates = []
    for sub in sorted(FC_ROOT.iterdir()):
        if not sub.is_dir():
            continue
        d = sub.name
        if (sub / "lstm_density_optimizer.json").exists() and (sub / "predictions.csv").exists() and d in actuals:
            eval_dates.append(d)
    eval_dates = eval_dates[7:]
    print(f"Eval: {len(eval_dates)} days, {eval_dates[0]} ~ {eval_dates[-1]}")
    
    strategies = [
        ("X1_ag_score", x1_ag_only),
        ("X2_xlstm_only", x2_xlstm_only),
        ("X3_lstm_score", x3_lstm_only),
        ("X4_ag_x_lstm_inter30", lambda d: x4_ag_x_lstm_intersect(d, 30, 30, 20)),
        ("X5_sum_rank", x5_sum_rank),
        ("X6_triple_consensus30", lambda d: x6_triple_consensus(d, 30, 20)),
        ("X6_triple_consensus40", lambda d: x6_triple_consensus(d, 40, 20)),
        ("X6_triple_consensus25", lambda d: x6_triple_consensus(d, 25, 20)),
        ("X7_sum_rank_anti_dead_lb10", lambda d: x7_sum_rank_anti_dead(d, actuals, 10, 20)),
        ("X7_sum_rank_anti_dead_lb14", lambda d: x7_sum_rank_anti_dead(d, actuals, 14, 20)),
        ("X8_ag_mean_only", x8_ag_mean_only),
        ("X9_ag_q08_only", x9_ag_q08_only),
        ("X10_ag_x_lstm_inter20", x10_high_precision),
        ("X11_top10_union", x11_top10_each_union),
        ("X12_recency_x_lstm_w10", lambda d: x12_recency_x_lstm(d, actuals, 10, 20)),
        ("X12_recency_x_lstm_w14", lambda d: x12_recency_x_lstm(d, actuals, 14, 20)),
        ("X12_recency_x_lstm_w21", lambda d: x12_recency_x_lstm(d, actuals, 21, 20)),
    ]
    
    print(f"\n{'Strategy':<35} {'sz':>3} {'n':>3} {'mean':>5} {'rate':>5} {'≥8':>3} {'≥9':>3} {'≥10':>3} {'≥11':>3} {'≥12':>3} {'max':>3}  hits")
    print("-" * 130)
    
    results = []
    for name, fn in strategies:
        r = evaluate(fn, name, eval_dates, actuals)
        if r is None:
            continue
        rate = r["mean"] / max(r["size"], 1)
        results.append((r, rate))
        h_str = ",".join(str(h) for h in r["hits"])
        print(f"{name:<35} {r['size']:>3} {r['n']:>3} {r['mean']:>5.2f} {rate*100:>4.1f}% "
              f"{r['ge8']:>3} {r['ge9']:>3} {r['ge10']:>3} {r['ge11']:>3} {r['ge12']:>3} {r['max']:>3}  {h_str}")
    
    print(f"\nTop 10 by mean (size 18-22):")
    for r, rate in sorted([x for x in results if 18 <= x[0]["size"] <= 22], key=lambda x: -x[0]["mean"])[:10]:
        print(f"  {r['name']:<35} mean={r['mean']:.2f}  ≥10={r['ge10']}/{r['n']}  ≥12={r['ge12']}  max={r['max']}")
    
    print(f"\nTop 10 by ≥10 count (size 18-22):")
    for r, rate in sorted([x for x in results if 18 <= x[0]["size"] <= 22],
                            key=lambda x: (-x[0]["ge10"], -x[0]["mean"]))[:10]:
        print(f"  {r['name']:<35} ≥10={r['ge10']}/{r['n']}  mean={r['mean']:.2f}")


if __name__ == "__main__":
    main()
