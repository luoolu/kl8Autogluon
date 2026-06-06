# E111 — Dynamic-Tracking Analytics (persistence / complementarity / co-hits)

**User (2026-06-05):** make `TREND_RECOMMENDATION.md` friendlier and more
comprehensive — e.g. "method X & Y always hit 10/20", "X & Y are the most
complementary pair with the smallest pool & highest rate", "X stays hot for N
days (cycle/frequency) then immediately falls back" — the most complete dynamic
tracking + recommendation.

**Verdict: shipped three *descriptive* analytics; all three confirm i.i.d.
Bernoulli(0.25) yet again (12th time, E104-E110).** None is a forward edge. The
report now answers each plain-language question with measured numbers + an
i.i.d. yardstick, then states plainly that there is nothing to chase.

## Data / no-leakage
- Full panel: 143 scorable days (2025-08-15 → 2026-06-04), ~348-391 size-20
  methods/day, 18k+ (method,day) cells. Same loader as E110
  (`method_trend_picker.load_panel`, issue-axis dedup E95).
- Historical analytics (persistence, co-hit) use only `history = days < target`.
  Complementarity uses the target day's *pre-draw* pools (written 05:xx, before
  the 21:xx draw). New leaf module `Tools/method_trend_analytics.py` imports the
  honest primitives from the picker (picker imports it lazily → no cycle).

## Findings (`experiments/e111_trend_analytics/analyze.py` reproduces)

### 1. Persistence / cycle — "how many days does a method stay hot?"
- Hot = rate ≥ 30%/day (≥6/20), p = 0.3744.
- **Observed mean hot-run length = 1.61 days; i.i.d. baseline 1/(1-p) = 1.60.**
  62% of hot runs are a single day; only 2% reach ≥5 days. Max ever = 7.
- **lag-1 autocorrelation = −0.005** (white noise).
- **Day after a ≥40% day: mean rate 0.256 (n=616) ≈ 0.25** — high hits do NOT
  persist; the next draw reverts immediately. (Milder threshold than E108's
  ≥45+ pooled 0.2377; same conclusion: mean-reversion, no momentum.)
- ⇒ There is **no exploitable high-hit cycle/frequency**. "Hot for a few days
  then falls back" is exactly what coin-flips produce. Confirms E107/E110
  (trend ≠ prediction).

### 2. Complementarity — "which two methods are most complementary?"
- Lowest-Jaccard pairs of today's pools cover the most distinct numbers
  (e.g. J=0.00 → union 40, E[hits]=0.25×40=10.0). This is a genuine,
  forward-computable **coverage** property and the only honest use of pairing.
- **But the union density stays ≈0.25** — complementarity buys raw hit COUNT
  via size (E105 size law), NOT a higher hit RATE. "Small pool + high rate" is
  the *opposite* tension: a smaller pool raises P(lucky-day rate), never the
  mean. Redundant pairs (Jaccard≥0.85, e.g. AutoETS≡DynamicOptimizedTheta, the
  E96 fallback artifact) are flagged: do not double-bet identical picks.

### 3. Co-hits — "which two methods always hit 10/20 together?"
- 23/143 days had ≥1 method hit ≥10/20 (=50%+); on those days mean 1.43 / max 4
  methods co-hit. Single-method ≥10/20 i.i.d. prob = 0.47%/day.
- **Observed per-cell ≥10 rate (today's methods) = 0.00385 ≈ i.i.d. 0.00470**
  (actually slightly below). Double-highs exist only because they **cluster on
  the same few "alignable" draws** (shared staple numbers) — a *day*-effect,
  not a *pair*-skill. Independence baseline for a same-day double = p² ≈ 0.002%.
- ⇒ "Always hit 10/20 together" is a retrospective curiosity; the next day it
  does not recur. Cannot be chased.

## Shipped (TDD, additive, byte-deterministic)
- `Tools/method_trend_analytics.py` (NEW): `persistence_profile` /
  `complementary_pairs` / `cohit_pairs` (pure) + `render_*` md helpers.
- `Tools/method_trend_picker.py` (EDIT): `_build_tldr` + compute the 3 blocks in
  `build_recommendation` (no-leakage `history`) + render a friendly **📌 今日速读**
  TL;DR and the 3 new sections. `run_daily.py` already invokes the picker →
  regenerated daily, no run_daily change.
- `tests/test_e111_trend_analytics.py`: 14 tests (i.i.d. run-length baseline,
  planted-streak detection, Jaccard ranking, size-law union, co-hit counting +
  baseline, determinism, no-leakage, render smoke). **412 passed / 2 skipped
  (pre-existing), ruff clean.** Zero production-output regression (additive).

**Bottom line:** the user now gets the most comprehensive dynamic tracking they
asked for — named pairs, named cycles, named co-hits — and every panel confirms
the honest truth: pool **size** (expected count) + **de-correlation** (coverage)
are the only real levers; nothing predicts a higher **rate**. Never overclaims.
