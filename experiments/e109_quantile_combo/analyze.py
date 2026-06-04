"""E109 report — single-quantile, two-quantile combo, cross-model combo hit
trends in AutoGluon predictions.csv, plus today's honest recommendation.

Run:  .venv/bin/python -m experiments.e109_quantile_combo.analyze
"""

from __future__ import annotations

import itertools
from math import comb

from experiments.e109_quantile_combo import harness as H

BASE = H.BASELINE


def hg_mean_pge(pool_size: int, N: int = 80, K: int = 20):
    probs = [
        comb(pool_size, k) * comb(N - pool_size, K - k) / comb(N, K)
        for k in range(0, min(pool_size, K) + 1)
    ]
    mean = sum(k * p for k, p in enumerate(probs))

    def pge(x):
        return sum(p for k, p in enumerate(probs) if k >= x)

    # central ~90% range
    cum = 0.0
    lo = hi = None
    for k, p in enumerate(probs):
        cum += p
        if lo is None and cum >= 0.05:
            lo = k
        if hi is None and cum >= 0.95:
            hi = k
            break
    return mean, pge, (lo, hi)


def section(title: str):
    print("\n" + "=" * 92)
    print(title)
    print("=" * 92)


def main():
    ds = H.build_dataset()
    section(
        f"E109 — {len(ds.dates)} aligned days ({ds.dates[0]} → {ds.dates[-1]}); today={ds.today_date}"
    )

    # 1. single quantiles
    section("1. SINGLE QUANTILE — pooled per-number hit rate (real-edge test)")
    ss = H.single_quantile_stats(ds)
    full = [s for s in ss if s.n_days >= 60]
    full.sort(key=lambda s: s.norm_rate, reverse=True)
    print(f"{'method':<42}{'days':>5}{'mHits':>7}{'norm%':>8}{'CIlo%':>7}{'CIhi%':>7}")
    for s in full[:8]:
        print(
            f"{s.key:<42}{s.n_days:>5}{s.mean_hits:>7.2f}{s.norm_rate * 100:>8.2f}{s.ci_lo * 100:>7.2f}{s.ci_hi * 100:>7.2f}"
        )
    beat = [s for s in ss if s.ci_lo > BASE]
    print(
        f"=> single quantiles with CI_lo > 25%: {len(beat)} / {len(ss)}  (real per-number edge)"
    )

    # 2-3. combos
    section("2-3. TWO-QUANTILE COMBOS (within + cross model)")
    allc = H.within_model_combos(ds) + H.cross_model_combos(ds)
    stable = [c for c in allc if c.n_days >= 60]
    by_norm = sorted(stable, key=lambda c: c.norm_rate, reverse=True)
    by_hits = sorted(stable, key=lambda c: c.mean_hits, reverse=True)
    print("Top 5 by NORMALIZED rate (real-edge):")
    for c in by_norm[:5]:
        print(
            f"  {c.label:<60} mHit={c.mean_hits:5.2f} sz={c.mean_size:4.1f} norm={c.norm_rate * 100:5.2f}% CIlo={c.ci_lo * 100:5.2f}%"
        )
    print("Top 5 by MEAN UNION HITS (size-driven):")
    for c in by_hits[:5]:
        print(
            f"  {c.label:<60} mHit={c.mean_hits:5.2f} sz={c.mean_size:4.1f} norm={c.norm_rate * 100:5.2f}%"
        )
    beatc = [c for c in stable if c.ci_lo > BASE]
    print(
        f"=> combos (>=60d) with CI_lo > 25%: {len(beatc)} / {len(stable)}  (real per-number edge)"
    )

    # 4. walk-forward
    section("4. WALK-FORWARD — does selecting the best combo predict the future?")
    GOOD = {
        "WeightedEnsemble",
        "TemporalFusionTransformer",
        "Chronos2",
        "Chronos2SmallFineTuned",
        "ChronosWithRegressor[bolt_small]",
        "DirectTabular",
        "DeepAR",
        "RecursiveTabular",
    }
    keys = [k for k in sorted(ds.pools[ds.dates[-1]]) if k[0] in GOOD]
    pairs = list(itertools.combinations(keys, 2))
    for K in (10, 20, 30):
        th = ts = 0
        for di in range(K, len(ds.dates)):
            past = ds.dates[di - K : di]
            D = ds.dates[di]
            best = None
            best_rate = -1.0
            for a, b in pairs:
                h = s = 0
                ok = True
                for pdt in past:
                    pa = ds.pools[pdt].get(a)
                    pb = ds.pools[pdt].get(b)
                    if pa is None or pb is None:
                        ok = False
                        break
                    u = pa | pb
                    h += len(u & ds.draws[pdt])
                    s += len(u)
                if not ok or s == 0:
                    continue
                if h / s > best_rate:
                    best_rate = h / s
                    best = (a, b)
            if best is None:
                continue
            pa = ds.pools[D].get(best[0])
            pb = ds.pools[D].get(best[1])
            if pa is None or pb is None:
                continue
            u = pa | pb
            th += len(u & ds.draws[D])
            ts += len(u)
        lo, hi = H.wilson_ci(th, ts)
        flag = "BELOW random" if hi < BASE or th / ts < BASE else "≈ random"
        print(
            f"  K={K:>2}: selected-pair next-day norm = {th / ts * 100:5.2f}%  CI=({lo * 100:.2f},{hi * 100:.2f})  [{flag}]"
        )

    # cold/hot/overdue per-number edge
    section("5. COLD / HOT / OVERDUE — per-number edge (no leakage, window=30)")
    agg = {"hot": [0, 0], "cold": [0, 0], "overdue": [0, 0], "neither": [0, 0]}
    for idx in range(30, len(ds.dates)):
        past = ds.dates[idx - 30 : idx]
        freq = {n: 0 for n in range(1, 81)}
        for d in past:
            for n in ds.draws[d]:
                freq[n] += 1
        gap = {n: 31 for n in range(1, 81)}
        for off, d in enumerate(reversed(past)):
            for n in ds.draws[d]:
                if gap[n] == 31:
                    gap[n] = off
        hot = set(sorted(range(1, 81), key=lambda n: (-freq[n], n))[:20])
        cold = set(sorted(range(1, 81), key=lambda n: (freq[n], n))[:20])
        overdue = set(sorted(range(1, 81), key=lambda n: (-gap[n], n))[:20])
        draw = ds.draws[ds.dates[idx]]
        for n in range(1, 81):
            d1 = 1 if n in draw else 0
            if n in hot:
                agg["hot"][0] += d1
                agg["hot"][1] += 1
            if n in cold:
                agg["cold"][0] += d1
                agg["cold"][1] += 1
            if n in overdue:
                agg["overdue"][0] += d1
                agg["overdue"][1] += 1
            if n not in hot and n not in cold and n not in overdue:
                agg["neither"][0] += d1
                agg["neither"][1] += 1
    for s, (h, n) in agg.items():
        lo, hi = H.wilson_ci(h, n)
        print(f"  {s:<9} rate={h / n * 100:5.2f}%  CI=({lo * 100:.2f},{hi * 100:.2f})")

    # 6. today's recommendation
    section(f"6. TODAY'S RECOMMENDATION — {ds.today_date} (issue 2026144)")
    tp = ds.today_pools
    rec_pairs = [
        (("Chronos2", "0.3"), ("TemporalFusionTransformer", "0.4")),
        (("DirectTabular", "0.3"), ("TemporalFusionTransformer", "0.4")),
    ]
    for a, b in rec_pairs:
        u = sorted(tp[a] | tp[b])
        mean, pge, (lo, hi) = hg_mean_pge(len(u))
        print(f"\n{a[0]}_q{a[1]} + {b[0]}_q{b[1]}  →  union={len(u)} numbers")
        print(
            f"  E[hits]={mean:.2f}  ~90% range {lo}-{hi}  P(>=10)={pge(10) * 100:.0f}%  P(>=12)={pge(12) * 100:.0f}%"
        )
        print(f"  {u}")


if __name__ == "__main__":
    main()
