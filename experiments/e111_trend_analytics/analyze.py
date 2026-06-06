#!/usr/bin/env python3
"""E111 — reproduce the three dynamic-tracking findings on the full panel.

These are the data-backed answers the daily report gives the user, all
*descriptive* (KL8 is i.i.d. Bernoulli(0.25), E104-E110, 11× confirmed):

  1. PERSISTENCE / CYCLE — a method's hot-run length ≈ the i.i.d. baseline
     1/(1-p); lag-1 autocorrelation ≈ 0; the day after a ≥40% day reverts to
     ≈0.25.  There is no exploitable "high-hit cycle".
  2. COMPLEMENTARITY — today's lowest-Jaccard pairs cover the most distinct
     ground (union → more raw hit COUNT via the size law), but the union
     density stays ≈0.25 (no rate gain).
  3. CO-HITS — same-day double-highs (both ≥10/20) are rare and cluster on a
     few "alignable" draws; the observed per-cell rate ≈ the i.i.d. single-cell
     rate, i.e. a day-effect, not a per-pair skill.

Run: .venv/bin/python experiments/e111_trend_analytics/analyze.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "Tools"))

import method_trend_analytics as A  # noqa: E402
import method_trend_picker as T  # noqa: E402


def main() -> None:
    dates, per_day, _draws = T.load_panel()
    print(f"panel: {len(dates)} scorable days  {dates[0]} -> {dates[-1]}\n")

    # 1. persistence / cycle ------------------------------------------------
    prof = A.persistence_profile(per_day, dates, hot_threshold=0.30, min_history=60)
    p = prof["pooled"]
    print("[1] PERSISTENCE / CYCLE  (hot = rate >= 30%/day)")
    print(f"    hot-day prob p            = {p['hot_day_prob']:.4f}")
    print(f"    observed mean run length  = {p['run_mean']:.3f} days")
    print(f"    i.i.d. baseline 1/(1-p)   = {p['iid_run_mean']:.3f} days")
    print(f"    P(run==1) / P(run>=5)     = {p['p_run1']:.0%} / {p['p_run_ge5']:.0%}")
    print(
        f"    lag-1 autocorrelation     = {p['lag1_autocorr']:+.4f}  (white noise ~0)"
    )
    print(
        f"    day-after >=40% mean rate = {p['day_after_high_rate']:.4f} "
        f"(n={p['day_after_high_n']})  -> reverts to ~0.25\n"
    )

    # 2. complementarity (latest date's pre-draw pools) ---------------------
    target = dates[-1]
    today = T.load_today_pools(target)
    hist = [d for d in dates if d < target]
    trends = T.compute_trends(per_day, hist, methods=list(today))
    ranked = [t.method for t in T.rank_hot(trends, k=10)]
    comp = A.complementary_pairs(today, ranked)
    print(f"[2] COMPLEMENTARITY  (today = {target}, {len(today)} size-20 pools)")
    for r in comp["complementary"][:3]:
        print(
            f"    J={r['jaccard']:.2f} union={r['union_size']} "
            f"E[hits]={r['expected_union_hits']:.2f}  {r['method_a'][:24]} + {r['method_b'][:24]}"
        )
    print(f"    redundant (J>=0.85) pairs flagged: {len(comp['redundant'])}\n")

    # 3. co-hits ------------------------------------------------------------
    co = A.cohit_pairs(per_day, dates, methods=set(today), threshold=10)
    cp = co["pooled"]
    print("[3] CO-HITS  (both methods >= 10/20 on the same day)")
    print(f"    days with >=1 such method = {cp['days_any_ge']}/{cp['n_days']}")
    print(
        f"    mean winners / max on a day = {cp['mean_winners_on_hit_days']} / {cp['max_winners_one_day']}"
    )
    print(f"    observed per-cell rate    = {cp['per_cell_rate']:.5f}")
    print(f"    i.i.d. single-cell rate   = {cp['single_cell_rate']:.5f}")
    print("    -> observed ~= i.i.d.: co-hits are a day-effect, not a pair skill\n")


if __name__ == "__main__":
    main()
