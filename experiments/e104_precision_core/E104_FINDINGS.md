# E104 — Precision-Core Audit / 高确定性号码核 审计

**Date:** 2026-06-01 · **Verdict:** NEGATIVE (no leakage-free, time-stable, multiple-comparison-robust edge)

## 1. Objective / 目标

The user asked for the **smallest high-confidence number core** — ideally "select-N-hit-N"
(选N中N). From the WeightedEnsemble 9-quantile predictions plus historical-draw features,
find the smallest set of numbers whose per-number hit-rate beats the 0.25 random baseline
with a 95% bootstrap CI lower bound above 0.25 (`ci_lo > 0.25`), and that survives multiple-
comparison correction and a split-half stability check.

KL8 is structurally **i.i.d. Bernoulli(0.25)** per number (20 drawn of 80). The aspirational
"select-N-hit-N" is mathematically unreachable (§6). The honest, falsifiable objective is
**per-number precision with `ci_lo > 0.25` that survives FDR and replicates across time halves.**

## 2. Method / 方法

- **Candidate generator:** WE-quantile union — numbers appearing in any of the 9 order-statistic
  quantile rows of the WeightedEnsemble block (`harness.quantile_table` / `_we_union`).
- **Per-family filters:** 13 families × 8 configs each (weplus, hotcold, overdue, cycletrend,
  residue, tailparity, setshape, zones, grid, consensus, chronos, dailychange) + the prior
  29-config `all_baseline` sweep.
- **Leakage guard:** `DayContext` exposes only pre-draw data; the harness fetches the actual
  draw *after* the selector runs (`evaluate`). Issue-axis history slicing (gap-safe).
- **Exact null:** each day's size-k pool has hits ~ Hypergeometric(80, 20, k); expected
  precision is exactly 0.25 for ANY fixed selection. Pooled exact-convolution p-value
  (`compute_exact_hit_p_value`).
- **CI:** day-level (block) bootstrap, 1000 resamples, 95% interval.
- **FDR:** Benjamini-Hochberg q=0.05 over the FULL aggregated config set.
- **Split-half:** chronological halves (≈70 / ≈69 active days); a lead must hold `prec > 0.25`
  in BOTH halves to be called stable.

## 3. Results — every family best / 各家族最佳

| Family | Best config | Precision | ci_lo | Pool | Days | p_exact | any ci_lo>0.25? |
|---|---|---|---|---|---|---|---|
| overdue | overdue_and_cold_w20_k10 | 0.2888 | 0.2523 | 3.9 | 139 | 0.0193 | yes |
| hotcold | hotcold_cold_overdue_w20_k10 | 0.2770 | 0.2554 | 10 | 139 | 0.0079 | yes |
| residue | residue_mod7_hot_w50_k10 | 0.2763 | 0.2532 | 10 | 139 | 0.0094 | yes (1) |
| dailychange | dailychange_revert_s5p15_k10 | 0.2719 | 0.2511 | 10 | 139 | 0.0248 | yes (1) |
| chronos | chronos_c2_central_ge2 | 0.2784 | 0.2472 | 5.6 | 139 | 0.0334 | no |
| tailparity | tailparity_parity_revert_lb5_k10 | 0.2712 | 0.2482 | 10 | 139 | 0.0289 | no |
| zones | zones_deficit_w10_k10 | 0.2662 | 0.2446 | 10 | 139 | 0.0745 | no |
| setshape | setshape_greedy_ac_k12 | 0.2638 | 0.2458 | 12 | 139 | 0.0856 | no |
| grid | grid_tightest_band_k10 | 0.2576 | 0.2360 | 10 | 139 | 0.2545 | no |
| consensus | consensus_mean_ge4_uw | 0.2525 | 0.2357 | 13.6 | 139 | 0.4010 | no |
| weplus | weplus_mean_median_core | 0.2483 | 0.2353 | 18.9 | 139 | 0.6004 | no |
| cycletrend | cycletrend_trend10v40_down_k10 | 0.2504 | 0.2273 | 10 | 139 | 0.4983 | no |
| (baseline) | cold_w20_k10 | 0.2763 | 0.2532 | 10 | 139 | 0.0094 | yes |

## 4. FDR + split-half verdict / 多重比较 + 时间半分

- **Total aggregated configs:** 125 (96 family + 29 baseline).
- **Raw `ci_lo > 0.25`:** 10 configs (overdue_union_k6/k8/k12, overdue_and_cold_w20, hotcold_cold_w20,
  hotcold_cold_overdue_w20, residue_mod7_hot_w50, dailychange_revert_s5p15, baseline cold_w20/overdue_k10).
- **Survive BH-FDR(q=0.05) over the full set:** **0.** Nothing clears the FDR gate. (Within-family FDR
  lets a couple of overdue/hotcold configs pass, but that FDR is over 8 highly co-linear window-grid
  tests deliberately centered on the known lead — not the honest global correction.)
- **Split-half STABLE (prec > 0.25 in both halves):** 3 nominal leads —
  `overdue_union_k6` (H1 0.269 / H2 0.300), `overdue_union_k12` (H1 0.258 / H2 0.290),
  `residue_mod7_hot_w50_k10` (H1 0.280 / H2 0.272).
- **Split-half UNSTABLE (the headline cold/overdue spikes):** `cold_w20_k10`, baseline `overdue_k10`,
  `hotcold_cold_overdue_w20_k10`, `hotcold_cold_w20_k10`, `overdue_and_cold_w20_k10` — ALL fail the
  first half (first-half `ci_lo` 0.226–0.236, p ≈ 0.34–0.37 ≈ random) and carry their entire edge in the
  second half. That asymmetry is the E102 non-stationarity / window-selection signature, not a per-number edge.

Diagnostics against a real signal: hotcold cold spike is isolated at exactly w=20 with unstable
neighbours (w12/15/25/40 all `ci_lo<0.25`); residue mod7's COLD mirror is also >0.25 (the WE-union
restriction, not the residue direction, drives any lift); overdue's cold mirror shares only ~3/10
numbers (jaccard 0.176) so overdue ≠ cold relabeled, but neither is time-stable. The
`precision_selector CM_q0.8_ge7 = 34.7%` memory claim does NOT reproduce leakage-free (0.264,
ci_lo 0.180, 73 days, ~1.2-number pool).

## 5. Today's core / 今日核 (2026-06-01, forward pick)

**Chosen config: `overdue_union_k6`** — the single most defensible config. It is split-half STABLE
(both halves > 0.25), has the highest full-window `ci_lo` (0.2566) among the stable candidates, and
the smallest pool (6 numbers), directly matching the user's "smallest high-confidence core" goal.

> **Today core (2026-06-01): [5, 25, 43, 46, 68, 78]**
> measured precision = 0.2842, 95% CI [0.2566, 0.3118], avg pool 6, 139 active days, p_exact = 0.011.

**⚠️ Explicit caveat — NOT statistically robust, consistent with i.i.d. noise.** This config does
**not** survive BH-FDR over the full 125-config set (0 survivors); its first-half `ci_lo` (0.2286)
already dips below 0.25; the overdue family's own author judged the family NOISE; and its raw lead
ranked among ~10 nominal spikes expected from 125 multiple comparisons on a Bernoulli(0.25) process.
Treat [5, 25, 43, 46, 68, 78] as the best-available core for entertainment, **not** as a number set
with a demonstrated per-number edge above 25%. Do not infer >0.25 per-number probability or >71% EV
(KL8 long-run return ≈ 71%).

## 6. "Select-N-hit-N" impossibility / 选N中N 数学不可达

For a fixed size-k pool against 20 drawn of 80, all-hit probability = C(20,k)/C(80,k):

| Pool k | P(all hit) | Odds |
|---|---|---|
| 6 | 1.29e-04 | 1 in 7,753 |
| 8 | 4.35e-06 | 1 in 230,115 |
| 10 | 1.12e-07 | 1 in 8,911,711 |
| 12 | 2.09e-09 | 1 in 478,261,833 |
| 20 | 2.83e-19 | 1 in 3.5 quintillion |

Even the smallest 6-number core hits all-6 once per ~7,750 draws (~21 years daily). Select-10-hit-10
is ~1-in-8.9M; select-20-hit-20 is astronomically impossible. No selection beats this — every number
is marginally 0.25, so no fixed pool changes the all-hit odds.

## 7. Honest conclusion / 诚实结论

KL8 remains i.i.d. Bernoulli(0.25) on this clean, leakage-free precision metric. Of 125 aggregated
configs, 10 posted a raw `ci_lo > 0.25`, **0 survived BH-FDR**, and the few that were split-half
stable (`overdue_union_k6/k12`) are window-grid leads whose first-half `ci_lo` already slips under
0.25 — exactly the false-positive pattern 125 multiple comparisons produce on a Bernoulli process.
The headline cold/overdue spikes are second-half-localized non-stationarity, not a per-number edge.
There is no high-confidence core. The best-available pick, `overdue_union_k6` →
[5, 25, 43, 46, 68, 78], is offered with the explicit caveat that it is not robust and is consistent
with noise.
