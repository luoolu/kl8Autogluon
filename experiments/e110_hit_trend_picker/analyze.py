"""E110 verification — does *trend* over ALL_METHODS_PREDICTIONS predict, and can
combination deliver "10+ hits at 40%+"?  Full 141-day panel, strict walk-forward.

Reuses the production loaders/probabilities in ``Tools/method_trend_picker`` so
the experiment and the daily report can never drift apart.

Run: .venv/bin/python -m experiments.e110_hit_trend_picker.analyze
"""

from __future__ import annotations

import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "Tools"))

import method_trend_picker as T  # noqa: E402

RNG = np.random.default_rng(20260603)


def _trailing_mean(per_day, window_dates):
    acc = defaultdict(list)
    for dd in window_dates:
        for m, (_p, h, s) in per_day[dd].items():
            if s == T.POOL_SIZE:
                acc[m].append(h / s)
    return {m: float(np.mean(v)) for m, v in acc.items()}


def main() -> None:
    dates, per_day, draws = T.load_panel()
    print(f"# E110 — full panel: {len(dates)} scorable days {dates[0]}..{dates[-1]}\n")

    # ---- 1. pooled i.i.d. sanity ----
    cells = [h / s for dd in dates for (_p, h, s) in per_day[dd].values() if s > 0]
    print(
        f"[1] pooled hit-rate over {len(cells)} cells = {np.mean(cells):.4f} (iid 0.2500)"
    )

    # ---- 2. forward predictiveness of 'hot' selection (walk-forward) ----
    print("\n[2] does trailing-hot predict tomorrow? (top1 hot vs random method)")
    for K in (5, 7, 10, 14, 20):
        hot, rnd = [], []
        for i in range(K, len(dates)):
            t = dates[i]
            today = per_day[t]
            tm = _trailing_mean(per_day, dates[i - K : i])
            cand = [m for m in tm if m in today and today[m][2] == T.POOL_SIZE]
            if not cand:
                continue
            bm = max(cand, key=lambda m: tm[m])
            hot.append(today[bm][1] / today[bm][2])
            rnd.append(today[cand[RNG.integers(len(cand))]][1] / T.POOL_SIZE)
        h = np.array(hot)
        half = len(h) // 2
        print(
            f"    K={K:2d}  hot={h.mean():.4f}  H1={h[:half].mean():.3f} "
            f"H2={h[half:].mean():.3f}  random={np.mean(rnd):.4f}  n={len(h)}"
            f"  {'EDGE' if h.mean() > 0.27 else ''}"
        )

    # ---- 3. the 10+ / 40% conflict, size-matched (exact hypergeometric) ----
    print("\n[3] honest size-matched probabilities (any fixed pool):")
    for n in (20, 25, 30, 35, 40):
        x40 = int(np.ceil(0.40 * n))
        print(
            f"    size {n}: E[hits]={T.expected_hits(n):.2f}  "
            f"P(>=40%={x40})={T.hyper_tail(x40, n):.4f}  P(>=10)={T.hyper_tail(10, n):.4f}"
        )

    # ---- 4. hot-union vs random-union: combination value is size, not skill ----
    print(
        "\n[4] hot de-corr union vs random de-corr union (J=3, cap union via jaccard):"
    )
    K, J, mj = 10, 3, 0.55
    hot_h, hot_d, rnd_h, rnd_d = [], [], [], []
    for i in range(K, len(dates)):
        t = dates[i]
        today = per_day[t]
        draw = draws[t]
        tm = _trailing_mean(per_day, dates[i - K : i])
        size20 = [m for m in today if today[m][2] == T.POOL_SIZE]
        hot_order = sorted(
            [m for m in tm if m in today and today[m][2] == T.POOL_SIZE],
            key=lambda m: -tm[m],
        )

        def build(order):
            ch = []
            for m in order:
                p = today[m][0]
                if any(T.jaccard(p, q) > mj for q in ch):
                    continue
                ch.append(p)
                if len(ch) >= J:
                    break
            return set().union(*ch) if len(ch) == J else None

        hu = build(hot_order)
        ro = list(size20)
        RNG.shuffle(ro)
        ru = build(ro)
        if hu:
            hot_h.append(len(draw & frozenset(hu)))
            hot_d.append(len(draw & frozenset(hu)) / len(hu))
        if ru:
            rnd_h.append(len(draw & frozenset(ru)))
            rnd_d.append(len(draw & frozenset(ru)) / len(ru))
    print(
        f"    HOT   : mean_hits={np.mean(hot_h):.2f}  density={np.mean(hot_d):.4f}\n"
        f"    RANDOM: mean_hits={np.mean(rnd_h):.2f}  density={np.mean(rnd_d):.4f}\n"
        f"    -> densities ≈ equal => hot adds nothing; combination value = size effect (E105)."
    )

    # ---- 5. the selection artifact ----
    print("\n[5] selection artifact (why '40%+ methods' always seem to exist):")
    dmax, n40 = [], []
    for dd in dates:
        rates = [h / s for (_p, h, s) in per_day[dd].values() if s == T.POOL_SIZE]
        dmax.append(max(rates))
        n40.append(sum(1 for r in rates if r >= 0.40))
    dmax = np.array(dmax)
    print(
        f"    daily MAX over ~485 methods: mean={dmax.mean():.3f}, >=40% on "
        f"{100 * np.mean(dmax >= 0.40):.1f}% of days; avg {np.mean(n40):.1f} methods >=40%/day."
    )
    print(
        "    => SOME method is always 40%+ in hindsight; which one is unknowable in advance."
    )


if __name__ == "__main__":
    main()
