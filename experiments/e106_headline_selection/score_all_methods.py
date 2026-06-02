"""E106 — What does '命中率 50%+' in YESTERDAY_HITS.md actually mean?

No-leakage longitudinal scoring of every method in every daily snapshot.

Alignment (verified): predictions in dir D are written the MORNING of draw D
(file mtime ~05:07, draw is in the evening), so scoring dir D's pools against
draw D is a clean walk-forward — the pool is fixed before the draw exists.

Outputs four things that, together, explain the 50% headline:
  1. per-method longitudinal mean normalized hit-rate (the only number you can bet on)
  2. fraction of days each method individually reaches >=50% of its pool
  3. the per-DAY max over all ~488 methods  (the 'headline' the report prints)
  4. a same-size i.i.d. null: max over N random size-20 pools per day
"""

from __future__ import annotations

import glob
import json
import os
from collections import defaultdict

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
KL8 = os.path.join(ROOT, "Forecasted", "kl8")
DATA = os.path.join(ROOT, "Data", "kl8_data.csv")
RNG = np.random.default_rng(20260602)


def load_draws() -> dict[str, frozenset[int]]:
    df = pd.read_csv(DATA)
    num_cols = [f"num_{i}" for i in range(1, 21)]
    out = {}
    for _, r in df.iterrows():
        out[str(r["date"])] = frozenset(int(r[c]) for c in num_cols)
    return out


def main() -> None:
    draws = load_draws()
    dirs = sorted(glob.glob(os.path.join(KL8, "2026-*")))

    # per-method accumulators
    rates: dict[str, list[float]] = defaultdict(list)  # normalized hit-rate per day
    hits: dict[str, list[int]] = defaultdict(list)
    sizes: dict[str, int] = {}
    cats: dict[str, str] = {}

    daily_max_rate: list[tuple[str, float, str]] = []  # (date, max_norm_rate, method)
    daily_null_max20: list[float] = []  # i.i.d. max over N size-20 pools
    # persistence: (today_top_method_rate, that_same_method_next_day_rate)
    per_day_method_rate: dict[str, dict[str, float]] = {}

    n_days_scored = 0
    for d in dirs:
        date = os.path.basename(d)
        draw = draws.get(date)
        f = os.path.join(d, "ALL_METHODS_PREDICTIONS.json")
        if draw is None or not os.path.exists(f):
            continue
        obj = json.load(open(f))
        preds = obj.get("predictions", [])
        if not preds:
            continue
        n_days_scored += 1
        day_rates = {}
        best = (-1.0, "")
        n_methods_today = 0
        for p in preds:
            m = p["method"]
            raw = p.get("numbers", [])
            pool = set()
            for x in raw:
                try:
                    pool.add(int(x))
                except (ValueError, TypeError):
                    continue  # skip metadata rows (e.g. E97_ranked_seeds stores names)
            size = len(pool)
            if size < 3:
                continue  # not a real number pool
            h = len(draw & frozenset(pool))
            r = h / size
            rates[m].append(r)
            hits[m].append(h)
            sizes[m] = size
            cats[m] = p.get("category", "?")
            day_rates[m] = r
            n_methods_today += 1
            if r > best[0]:
                best = (r, m)
        per_day_method_rate[date] = day_rates
        daily_max_rate.append((date, best[0], best[1]))

        # i.i.d. null: same #methods, each an independent random size-20 pool
        if n_methods_today > 0:
            sims = []
            for _ in range(n_methods_today):
                pool = RNG.choice(80, size=20, replace=False) + 1
                sims.append(len(draw & frozenset(int(x) for x in pool)) / 20)
            daily_null_max20.append(max(sims))

    # ---- 1+2. per-method longitudinal table -----------------------------------
    rows = []
    for m, rs in rates.items():
        arr = np.array(rs)
        rows.append(
            {
                "method": m,
                "cat": cats[m],
                "size": sizes[m],
                "n_days": len(arr),
                "mean_rate": arr.mean(),
                "max_rate": arr.max(),
                "frac_ge50": float((arr >= 0.50).mean()),
                "frac_ge40": float((arr >= 0.40).mean()),
            }
        )
    tbl = pd.DataFrame(rows)
    # only methods with a real history
    tbl = tbl[tbl.n_days >= 20].copy()
    tbl.sort_values("mean_rate", ascending=False, inplace=True)

    print(f"=== days scored: {n_days_scored} | methods w/ >=20 days: {len(tbl)} ===\n")
    print("--- TOP 12 methods by LONGITUDINAL mean normalized hit-rate ---")
    print("(this is the only rate you can commit to in advance)")
    cols = ["method", "cat", "size", "n_days", "mean_rate", "max_rate", "frac_ge50"]
    with pd.option_context("display.width", 200, "display.max_colwidth", 44):
        print(
            tbl[cols]
            .head(12)
            .to_string(
                index=False,
                formatters={
                    "mean_rate": "{:.3f}".format,
                    "max_rate": "{:.3f}".format,
                    "frac_ge50": "{:.3f}".format,
                },
            )
        )

    print("\n--- aggregate over ALL methods/days ---")
    allr = np.concatenate([np.array(v) for v in rates.values()])
    print(
        f"pooled mean normalized hit-rate : {allr.mean():.4f}  (i.i.d. expectation = 0.2500)"
    )
    print(f"pooled fraction of method-days >=50% : {(allr >= 0.50).mean():.4f}")
    print(f"best single method mean_rate    : {tbl.mean_rate.max():.4f}")
    print(
        f"methods whose mean_rate > 0.30  : {(tbl.mean_rate > 0.30).sum()} / {len(tbl)}"
    )
    print(
        f"methods whose mean_rate > 0.35  : {(tbl.mean_rate > 0.35).sum()} / {len(tbl)}"
    )

    # ---- 3. the headline: per-day max over all methods ------------------------
    dm = np.array([x[1] for x in daily_max_rate])
    print(
        "\n--- per-DAY max normalized hit-rate over ALL ~488 methods (the headline) ---"
    )
    print(f"days                : {len(dm)}")
    print(f"mean of daily max   : {dm.mean():.3f}")
    print(f"median of daily max : {np.median(dm):.3f}")
    print(
        f"days the headline >=50% : {(dm >= 0.50).mean():.3f}   >=45% : {(dm >= 0.45).mean():.3f}"
    )
    # is it always a different method?
    winners = [x[2] for x in daily_max_rate]
    from collections import Counter

    wc = Counter(winners)
    print(
        f"distinct daily-winner methods : {len(wc)} over {len(winners)} days "
        f"(top winner won {wc.most_common(1)[0][1]}x)"
    )

    # ---- 4. i.i.d. null max-over-N -------------------------------------------
    nm = np.array(daily_null_max20)
    print(
        "\n--- i.i.d. NULL: max over N random size-20 pools per day (N = #methods) ---"
    )
    print(
        f"mean of daily max (null) : {nm.mean():.3f}   days >=45% (null) : {(nm >= 0.45).mean():.3f}"
    )
    print(
        "  => if the real daily-max distribution ~ the null, the 50% headline is pure selection."
    )

    # ---- 5. persistence: can you bet on yesterday's winners? ------------------
    dates = sorted(per_day_method_rate.keys())
    pairs = []  # (rank-by-today, next-day rate) for top-K today
    K = 10
    for i in range(len(dates) - 1):
        d0, d1 = dates[i], dates[i + 1]
        today = per_day_method_rate[d0]
        nxt = per_day_method_rate[d1]
        top = sorted(today.items(), key=lambda kv: kv[1], reverse=True)[:K]
        for m, _r in top:
            if m in nxt:
                pairs.append(nxt[m])
    pairs = np.array(pairs)
    print(
        f"\n--- PERSISTENCE: take each day's TOP-{K} methods, score them the NEXT day ---"
    )
    print(f"next-day mean normalized hit-rate of today's winners : {pairs.mean():.4f}")
    print(
        "   (i.i.d. expectation = 0.2500; if ~0.25, topping the table carries no signal)"
    )

    # save machine-readable
    out = os.path.join(os.path.dirname(__file__), "score_summary.json")
    json.dump(
        {
            "days_scored": int(n_days_scored),
            "pooled_mean_rate": float(allr.mean()),
            "best_method_mean_rate": float(tbl.mean_rate.max()),
            "daily_max_mean": float(dm.mean()),
            "daily_max_ge50_frac": float((dm >= 0.50).mean()),
            "null_daily_max_mean": float(nm.mean()),
            "null_daily_max_ge45_frac": float((nm >= 0.45).mean()),
            "distinct_daily_winners": len(wc),
            "n_winner_days": len(winners),
            "winner_next_day_mean_rate": float(pairs.mean()),
            "top12": tbl[cols].head(12).to_dict("records"),
        },
        open(out, "w"),
        indent=2,
    )
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
