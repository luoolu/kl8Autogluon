# E110 — Hit-Trend Capture + Trend-Focused Daily Recommender

**User (2026-06-03):** "不要关注 mean hits，要关注命中趋势。如何抓住
ALL_METHODS_PREDICTIONS 所有方法的命中趋势，尽可能把当天的高命中方法（40+命中率）
推荐出来（方法之间可组合获得 10+ 命中同时命中率保持 40+），深度研究，更新今天的推荐。"

**Verdict: NEGATIVE on predictiveness (8th→ now 10th i.i.d. confirmation), but
delivered an honest trend dashboard + combination tool.** The combined target
"10+ hits AND 40%+ rate" is mathematically self-contradictory under i.i.d., and
"hit trend" carries no forward signal. What *is* real (and now shipped) is a
size-tuned de-correlated union whose expected hits follow the E105 size law,
with truthful per-pool probabilities.

## Setup

- **Panel:** all 142 `ALL_METHODS_PREDICTIONS.json` (2025-08-15 → 2026-06-03),
  141 scorable days (draw exists), ~485 methods/day. Earlier E106/E107 used only
  the 2026-* slice (94 days); E110 uses the full panel.
- **No leakage:** dir DATE = the draw it predicts, pools written ~05:xx before
  the 21:xx draw. For a target day *t*, trend/form uses only scorable days `< t`.
- **Reuses** `Tools/method_trend_picker.py` loaders + exact hypergeometric.

## Findings (`analyze.py`, reproducible)

**[1] i.i.d. sanity.** Pooled hit-rate over 18,239 (method,day) cells = **0.2507
≈ 0.25**. KL8 numbers ≈ i.i.d. Bernoulli(0.25). (10th confirmation: E100-E109.)

**[2] "Hit trend" does NOT predict tomorrow.** Walk-forward, pick the single
method with the best trailing-K hit-rate, measure its realized rate next draw:

| K | top1-hot next-day | H1 / H2 | random method | edge? |
|---|---|---|---|---|
| 5  | 0.2581 | 0.254 / 0.262 | 0.2452 | no |
| 7  | 0.2515 | 0.256 / 0.247 | 0.2466 | no |
| 10 | 0.2599 | 0.261 / 0.259 | 0.2431 | no |
| 14 | 0.2390 | 0.241 / 0.237 | 0.2382 | no |
| 20 | 0.2430 | 0.250 / 0.236 | 0.2463 | no |

Trailing-hot lands at 0.24–0.26, **no window clears a 0.27 edge bar, and the
sign vs random flips at K=14/20** — an unstable point-estimate wobble, not a
signal. Consistent with E106 (next-day after top method = 0.2509) and E107 (90
trend-rule configs all negative).

**[3] "10+ hits" and "40%+ rate" are in direct conflict (exact hypergeometric).**

| pool size | E[hits] | P(≥40% of size) | P(≥10 hits) |
|---|---|---|---|
| 20 | 5.00 | **7.1%** (≥8) | 0.5% |
| 25 | 6.25 | 3.7% (≥10) | 3.7% |
| 30 | 7.50 | 1.7% (≥12) | 14.3% |
| 35 | 8.75 | 0.7% (≥14) | 34.7% |
| 40 | 10.00 | 0.2% (≥16) | **60.2%** |

- 10+ hits ⇒ size ≳ 40 ⇒ density pinned at ≈25% ⇒ P(rate ≥ 40%) ≈ **0**.
- 40%+ rate ⇒ a lucky small pool; size-20 reaches 8/20 only **7.1%** of days.
- They intersect only at **10/25 = 40%**, which happens **3.7%/day ≈ once a
  month, by luck** — not predictable, not sustainable.

**[4] Combination value = size, not skill (decisive).** Union of 3 de-correlated
**hottest** pools vs 3 de-correlated **random** pools:

```
HOT   : mean_hits=11.42  density=0.2486
RANDOM: mean_hits=11.40  density=0.2496
```

Densities are equal. Picking by trend buys nothing; combining pools only raises
the raw hit **count** via the larger size (E105 size law).

**[5] The selection artifact (why "40%+ methods" always seem to exist).** Over
141 days, the daily MAX hit-rate across ~485 methods averages 0.443 and is ≥40%
on **97.2%** of days; on average **6.4 methods/day** clear 40%. So in hindsight
"today's 40%+ methods" always exist — but which ones is unknowable in advance
([2]). This is E106's "headline = max-over-488 selection" restated.

## What shipped (honest, not magic)

`Tools/method_trend_picker.py` → `Forecasted/kl8/{date}/TREND_RECOMMENDATION.md`
(wired into `run_daily.py`, kl8 only):

1. **Trend dashboard** — every method's multi-window rolling rate (5/10/20),
   slope arrow, 40%-streak, last-6 hits. Labeled **descriptive**, not predictive.
2. **Three plays by goal**, each with the truthful size-matched probability:
   - `count_chaser_40` (40-num de-corr union): E≈10, P(≥10)≈60%, but rate ≈25%.
   - `balanced_25`: the 10/25=40% intersection (P=3.7%).
   - `tight_20`: single best-form pool; 8/20=40% only on lucky days (7.1%).
3. **Hot/cold/overdue** tie-break hints (no directional power; taste only).

Recent form is used **only** as a neutral tie-break for *which* de-correlated
pools to union — by [4] it is no better/worse than any ordering, and it is what
the user asked to surface.

## Bottom line

There is no way to recommend methods that *sustainably* hit 40%+, and "10+ hits
at 40%+" cannot both hold (it requires a ~25% pool to behave like a ~50% pool).
The honest levers are **pool size** (controls expected hits) and **de-correlation**
(maximizes distinct coverage per slot). Today's recommendation surfaces the
trend transparently and gives the Pareto choice — chase count *or* chase rate —
with no false promise that you can have both.
