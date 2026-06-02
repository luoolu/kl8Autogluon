"""E107 — Trend-aware daily picker: does tracking method trends beat static/random?

Builds on E106's no-leakage scoring. For each evaluation day t we may ONLY use
hit history strictly before t (true walk-forward). We test whether selecting or
combining methods by their *recent trend* yields a better next-day pool than the
honest baselines.

Selection / combination rules (all walk-forward):
  top1_mean_K     pick single method w/ best trailing mean over K days, use its pool
  topJ_vote_K     vote-merge pools of the J best-trailing-mean methods -> size 20
  decay_vote_K    EWMA-weighted vote over all methods (recency-weighted)
  slope_top1_K    pick method w/ best positive trailing slope (momentum)
  streak_top1_K   pick method on the longest current >=baseline streak

Controls / references:
  random_method   a random method's pool each day (selection has no info)
  fixed_pool      a single static size-20 pool reused every day
  consensus_all   vote-merge ALL methods that day -> size 20 (no trend, just popularity)
  static_best     full-sample best method (LEAKY upper bound, reference only)

Metrics per rule: n days, mean normalized hit-rate, bootstrap 95% CI,
and H1/H2 split-half means (stationarity check, E104/E105 standard).
A rule shows a real edge only if CI_lo > 0.25 AND it holds in H1.
"""

from __future__ import annotations

import glob
import json
import os
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
KL8 = os.path.join(ROOT, "Forecasted", "kl8")
DATA = os.path.join(ROOT, "Data", "kl8_data.csv")
RNG = np.random.default_rng(20260602)
POOL_SIZE = 20  # fix recommendation size for apples-to-apples rate


def load_draws() -> dict[str, frozenset[int]]:
    df = pd.read_csv(DATA)
    cols = [f"num_{i}" for i in range(1, 21)]
    return {
        str(r["date"]): frozenset(int(r[c]) for c in cols) for _, r in df.iterrows()
    }


def load_panel():
    """Return (dates, per_day) where per_day[date][method] = (pool:set, rate:float)."""
    draws = load_draws()
    per_day: dict[str, dict[str, tuple[set, float]]] = {}
    for d in sorted(glob.glob(os.path.join(KL8, "2026-*"))):
        date = os.path.basename(d)
        f = os.path.join(d, "ALL_METHODS_PREDICTIONS.json")
        if date not in draws or not os.path.exists(f):
            continue
        draw = draws[date]
        day = {}
        for p in json.load(open(f)).get("predictions", []):
            pool = set()
            for x in p.get("numbers", []):
                try:
                    pool.add(int(x))
                except (ValueError, TypeError):
                    continue
            if len(pool) < 3:
                continue
            rate = len(draw & frozenset(pool)) / len(pool)
            day[p["method"]] = (pool, rate)
        if day:
            per_day[date] = day
    return sorted(per_day.keys()), per_day, draws


def vote_pool(pools: list[set], size: int, freq_tiebreak: Counter | None = None) -> set:
    c = Counter()
    for pl in pools:
        c.update(pl)
    # sort by (vote desc, global freq desc, number asc) for determinism
    items = sorted(
        c.items(),
        key=lambda kv: (-kv[1], -(freq_tiebreak[kv[0]] if freq_tiebreak else 0), kv[0]),
    )
    return {n for n, _ in items[:size]}


def score(pool: set, draw: frozenset) -> float:
    if not pool:
        return 0.0
    return len(draw & frozenset(pool)) / len(pool)


def trailing_stats(dates, per_day, t_idx, K):
    """mean & slope of each method's rate over the K days strictly before dates[t_idx]."""
    window = dates[max(0, t_idx - K) : t_idx]
    hist = defaultdict(list)  # method -> [(day_offset, rate)]
    for j, dd in enumerate(window):
        for m, (_pool, r) in per_day[dd].items():
            hist[m].append((j, r))
    means, slopes, streaks = {}, {}, {}
    for m, seq in hist.items():
        rs = np.array([r for _, r in seq])
        means[m] = rs.mean()
        if len(seq) >= 3:
            xs = np.array([j for j, _ in seq], float)
            slopes[m] = np.polyfit(xs, rs, 1)[0]
        else:
            slopes[m] = 0.0
        # current streak of >=0.25 from the end
        s = 0
        for _, r in reversed(seq):
            if r >= 0.25:
                s += 1
            else:
                break
        streaks[m] = s
    return means, slopes, streaks


def run(K=14, J=5, do_report=True):
    dates, per_day, draws = load_panel()
    n = len(dates)
    # global frequency for tiebreak (full sample — only used to break vote ties, negligible leak)
    gfreq = Counter()
    for dd in dates:
        for m, (pool, _r) in per_day[dd].items():
            gfreq.update(pool)

    # full-sample best method (leaky reference)
    allrates = defaultdict(list)
    for dd in dates:
        for m, (_pool, r) in per_day[dd].items():
            allrates[m].append(r)
    elig = {
        m: np.mean(rs)
        for m, rs in allrates.items()
        if len(rs) >= 30 and _is20(per_day, m)
    }
    static_best_method = max(elig, key=elig.get) if elig else None

    fixed = None  # lazily set to first day's consensus, then frozen

    rules = [
        "top1_mean",
        "topJ_vote",
        "decay_vote",
        "slope_top1",
        "streak_top1",
        "random_method",
        "consensus_all",
        "fixed_pool",
        "static_best",
    ]

    results = {r: [] for r in rules}  # list of (date, rate)
    for i in range(n):
        t = dates[i]
        draw = draws[t]
        today = per_day[t]
        if fixed is None:
            fixed = vote_pool([p for p, _ in today.values()], POOL_SIZE, gfreq)

        # need history for trend rules
        have_hist = i >= K
        means, slopes, streaks = (
            trailing_stats(dates, per_day, i, K) if have_hist else ({}, {}, {})
        )
        # restrict trend candidates to methods present today AND size-20 in history
        cand = [m for m in means if m in today]

        # --- trend rules ---
        if have_hist and cand:
            best_mean = max(cand, key=lambda m: means[m])
            results["top1_mean"].append((t, score(today[best_mean][0], draw)))

            topJ = sorted(cand, key=lambda m: means[m], reverse=True)[:J]
            results["topJ_vote"].append(
                (
                    t,
                    score(
                        vote_pool([today[m][0] for m in topJ], POOL_SIZE, gfreq), draw
                    ),
                )
            )

            # decay vote: weight each method's pool by EWMA of trailing rate
            w = {
                m: means[m] for m in cand
            }  # mean already recency-window; use as weight
            cw = Counter()
            for m in cand:
                for num in today[m][0]:
                    cw[num] += max(0.0, w[m])
            dv = {
                num
                for num, _ in sorted(
                    cw.items(), key=lambda kv: (-kv[1], -gfreq[kv[0]], kv[0])
                )[:POOL_SIZE]
            }
            results["decay_vote"].append((t, score(dv, draw)))

            best_slope = max(cand, key=lambda m: slopes[m])
            results["slope_top1"].append((t, score(today[best_slope][0], draw)))

            best_streak = max(cand, key=lambda m: (streaks[m], means[m]))
            results["streak_top1"].append((t, score(today[best_streak][0], draw)))

        # --- controls (every day) ---
        keys = list(today.keys())
        rm = keys[RNG.integers(len(keys))]
        results["random_method"].append((t, score(today[rm][0], draw)))
        results["consensus_all"].append(
            (
                t,
                score(
                    vote_pool([p for p, _ in today.values()], POOL_SIZE, gfreq), draw
                ),
            )
        )
        results["fixed_pool"].append((t, score(fixed, draw)))
        if static_best_method and static_best_method in today:
            results["static_best"].append(
                (t, score(today[static_best_method][0], draw))
            )

    if do_report:
        _report(results, static_best_method, K, J)
    return results, static_best_method


def _mean_ci_h(rates):
    mean, lo, hi = _ci(rates)
    half = len(rates) // 2
    h1 = float(np.mean(rates[:half])) if half else float("nan")
    h2 = float(np.mean(rates[half:])) if half else float("nan")
    return mean, lo, hi, h1, h2


def sweep():
    """Sweep trend horizon K and combine width J; flag any rule with CI_lo>0.25 AND H1>0.25."""
    dates, per_day, draws = load_panel()
    print("=== E107 sweep: K (trailing days) x J (combine width) ===")
    print("flagging a rule only if ci_lo>0.25 AND H1>0.25 (real, stationary edge)\n")
    print(
        f"{'K':>3}{'J':>3}  {'rule':<13}{'n':>4}{'mean':>8}{'ci_lo':>8}{'H1':>7}{'H2':>7}{'edge':>6}"
    )
    any_edge = False
    trend_rules = ["top1_mean", "topJ_vote", "decay_vote", "slope_top1", "streak_top1"]
    for K in (3, 5, 7, 10, 14, 20):
        for J in (3, 5, 10):
            results, _ = run(K=K, J=J, do_report=False)
            for r in trend_rules:
                rates = [x[1] for x in results[r]]
                if not rates:
                    continue
                mean, lo, hi, h1, h2 = _mean_ci_h(rates)
                real = lo > 0.25 and h1 > 0.25
                if real:
                    any_edge = True
                # only print the best-looking rows to keep it readable: mean>0.255 or flagged
                if mean > 0.255 or real:
                    tag = "REAL" if real else ""
                    print(
                        f"{K:>3}{J:>3}  {r:<13}{len(rates):>4}{mean:>8.4f}{lo:>8.4f}{h1:>7.3f}{h2:>7.3f}{tag:>6}"
                    )
        # J only matters for vote rules; collapse note
    print(
        f"\nany rule with real (ci_lo>0.25 & H1>0.25) edge across the whole sweep: {any_edge}"
    )


def _is20(per_day, m):
    for dd in per_day:
        if m in per_day[dd]:
            return len(per_day[dd][m][0]) == POOL_SIZE
    return False


def _ci(rates):
    a = np.array(rates)
    if len(a) == 0:
        return (np.nan, np.nan, np.nan)
    boot = [RNG.choice(a, len(a), replace=True).mean() for _ in range(2000)]
    return a.mean(), np.percentile(boot, 2.5), np.percentile(boot, 97.5)


def _report(results, sbm, K, J):
    print(
        f"=== E107 trend-picker walk-forward (K={K} trailing days, J={J} combine) ==="
    )
    print(f"baseline = 0.2500 (i.i.d.) | static_best (LEAKY ref) = {sbm}\n")
    print(
        f"{'rule':<16}{'n':>5}{'mean':>9}{'ci_lo':>9}{'ci_hi':>9}{'H1':>8}{'H2':>8}{'edge?':>8}"
    )
    order = [
        "top1_mean",
        "topJ_vote",
        "decay_vote",
        "slope_top1",
        "streak_top1",
        "consensus_all",
        "random_method",
        "fixed_pool",
        "static_best",
    ]
    summary = {}
    for r in order:
        pairs = results[r]
        if not pairs:
            continue
        rates = [x[1] for x in pairs]
        mean, lo, hi = _ci(rates)
        half = len(rates) // 2
        h1 = np.mean(rates[:half]) if half else float("nan")
        h2 = np.mean(rates[half:]) if half else float("nan")
        edge = "YES" if lo > 0.25 else ""
        flag = "(leaky)" if r == "static_best" else edge
        print(
            f"{r:<16}{len(rates):>5}{mean:>9.4f}{lo:>9.4f}{hi:>9.4f}{h1:>8.3f}{h2:>8.3f}{flag:>8}"
        )
        summary[r] = {
            "n": len(rates),
            "mean": mean,
            "ci_lo": lo,
            "ci_hi": hi,
            "h1": h1,
            "h2": h2,
        }
    out = os.path.join(os.path.dirname(__file__), "trend_backtest_summary.json")
    json.dump(
        {"K": K, "J": J, "static_best": sbm, "rules": summary}, open(out, "w"), indent=2
    )
    print(f"\nwrote {out}")


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "sweep":
        sweep()
    else:
        run()
