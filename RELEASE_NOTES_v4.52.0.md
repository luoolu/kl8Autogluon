# Release Notes — v4.52.0 (E116 WE-recoverability deep-dive + lottery-regularity confidence core + pool selectability)

**Release date**: 2026-07-07

## Summary

The user posed four questions on 2026-07-07: (1) inspect/optimize `HIGH_DENSITY_POOLS` and `MULTI_50_TRACKER`; (2) extract the "highest-confidence numbers (70%+ hit rate)" from each day's `ALL_METHODS_PREDICTIONS` using lottery regularities; (3) further optimize `MULTI_50_TRACKER` for pick-selection; (4) is it *impossible* to recover the day's 10 drawn numbers from the `WeightedEnsemble` in `predictions.csv` — deep exploration.

1. **Part 4 — recovering the day's 10 winners from WE is mathematically impossible (research).** 129 no-leakage days + full-history combinatorics confirm each WE `(model, quantile)` row is an **order-statistic ladder of sorted positions**, not a per-number probability. Cherry-picking the WE consensus top-10 hits only **2.55/10** on average (rate 25.5%, CI [23.2%, 28.0%] — covers 25%), max ever 6/10; locking a fixed 10 has null `P = 1.12e-7` (~1 in 8.91M). The 18th independent i.i.d. confirmation.
2. **Part 2 — lottery-regularity confidence core (production).** 175 no-leakage days test each regularity as a filter (`plain_vote` / `drop_yesterday` / `warm_band` × k∈{5,8,10}); **none beats the 25% baseline** (strongest `drop_yesterday` k=5 = 27.1%, CI [24.25, 30.13] covers 25%). Ships `Tools/confidence_core.py` → an **honest descriptive board** `CONFIDENCE_CORE.md` (top-10 vote-consensus core, minus yesterday's draw, with votes/hot-cold/gap + honest disclaimer). Wired into `run_daily.py` (kl8 only).
3. **Parts 1/3 — selectability upgrades (production).** `high_density_pools.py` gains a **🎛️ selection-guide table** (pool size 20/16/12/10/8 × N disjoint pools → single/combined P(≥50%/60%) + expected hits + tickets to buy) so users trade variance vs expected hits vs cost knowingly. `multi_50_tracker.py` gains a **🧭 pick-selection navigation** footer linking `HIGH_DENSITY_POOLS` + `CONFIDENCE_CORE`.

> **Honest scope**: KL8 per-number draws remain statistically indistinguishable from i.i.d. Bernoulli(0.25). Both "highest-confidence 70%+ numbers" and "locking the 10 winners from WE" are un-realizable ex ante. The only honest lever is combinatorics (smaller pools → variance, larger pools → expected hit count), never EV. KL8 long-run return ≈ 71%; any implied EV > 71% is wrong.

## 1. Part 4 — WE 10-winner recoverability (E116, research)

`experiments/e116_we_recovery/` (129 no-leakage days: `dir DATE 05:xx` predicts the same-evening draw; + full 1999-draw history):

- **Single size-20 quantile pool**: mean overlap 4.77–5.18 ≈ `0.25×20 = 5.0` (= random null); historical single-day max 12/20; `P(≥10/20) = 0.47%` constant.
- **9-quantile union**: after clamping to [1,80] the union averages ~77/80 (near-total set), hit rate exactly **0.2500** — covering the winners is *trivial coverage* (buying nearly all 80 numbers), no ranking power.
- **WE consensus top-10 pick**: mean **2.55/10** (rate 25.5%, CI [23.2%, 28.0%]); max ever 6/10, never 8/9/10; `P(all 10)` observed 0 vs null **1.12e-7** (over 1999 draws expected 0.0002 days).
- Conclusion in `E116_FINDINGS.md`: a **structural ceiling**, not an engineering gap.

## 2. Part 2 — lottery-regularity confidence core (E116, production)

`Tools/confidence_core.py`:

- Walk-forward (175 days) evaluation of regularities as no-leakage filters over the all-method vote consensus — `plain_vote`, `drop_yesterday`, `warm_band` for k∈{5,8,10}. **Every filter has `beats_baseline = False`** (no CI lower bound > 25%); k=5 historical single-day max is only 3–4 (lucky days, not a sustainable rate).
- Ships a descriptive `CONFIDENCE_CORE.md`: the day's highest-vote top-10 that does **not** repeat yesterday's draw, annotated with per-number votes / hot-cold / gap, plus an explicit honest statement (each number stays 25%; no 70%+ promise). A **pool-narrowing ordering aid**, not a prediction.
- Wired into `run_daily.py` (kl8 only).

## 3. Parts 1/3 — pool selectability (E116, production)

`Tools/high_density_pools.py` — new **🎛️ selection-guide table** (`size_tradeoff`):

| Pool size | Expected hits | Single-pool P(≥50%) | N pools | P(any ≥50%) | Tickets |
|---:|---:|---:|---:|---:|---:|
| 20 | 5.0 | 0.47% | 4 | 1.88% | 80 |
| 12 | 3.0 | 4.04% | 5 | 18.61% | 60 |
| **8** | 2.0 | 10.23% | 5 | **41.71%** | 40 |

Smaller pool → higher single-day hit-rate variance; larger pool → steadier expected hit count. `multi_50_tracker.py` adds a **🧭 pick-selection navigation** footer tying the two boards together under the same honest bottom line.

## Validation

- **Full suite: 558 passed, 2 skipped** (`.venv/bin/pytest tests/ -q`).
- **New/expanded tests**: `tests/test_e116_we_recovery.py` (10 — hypergeometric normalization, size law, lock-10 = 1.12e-7, clamp, consensus determinism); `tests/test_confidence_core.py` (9 — drop-yesterday selection, determinism, constant 25%, lock-all null, CI covers 25%, honest rendering); `tests/test_high_density_pools.py` (+4 — size_tradeoff monotonicity, 80-number cap, closed-form P(any), selection-guide rendering).
- **ruff clean** on all new/changed files.
- **Reproducibility**: `python -m experiments.e116_we_recovery.analyze` and `python -m experiments.e116_we_recovery.analyze_regularity` regenerate the FINDINGS numbers.
- **Smoke**: `confidence_core.py --date 2026-07-07` and `high_density_pools.py --date 2026-07-07` both write successfully.
