# E109 — AutoGluon `predictions.csv` quantile-combo deep dive

**Date:** 2026-06-03
**Trigger:** user — "深度研究 predictions.csv 中各个模型的单分位命中趋势 / 两分位组合命中趋势 / 跨模型两分位组合命中趋势；给出今天推荐的两个分位（可跨模型）+ 预期命中数量 + 冷热遗漏筛选提示。" Follow-up to 2026-06-02 observation that `AG_DirectTabular_q0.3` + `AG_DirectTabular_q0.8` union hit 13/20.

**Scope:** 95 aligned days (2026-01-01 → 2026-06-02), 11 models × 10 quantiles = up to 106 pools/day. No-leakage: dir `DATE/predictions.csv` (timestamp `DATE 05:xx`) predicts the draw drawn `DATE` evening.

---

## What the quantiles actually are
Each `(model, quantile)` row is the q-th quantile of the **20 sorted draw positions** (an order-statistic ladder), not a per-number probability. So:
- low q (0.1–0.3) → pool skews to small numbers; high q (0.8–0.9) → skews high; mean/0.5 → central even ladder.
- combining two quantiles = **union of two 20-number ladders** → bigger, denser coverage of 1–80.
- ladder rounding produces duplicate integers, so some pools have 16–19 *unique* numbers, not 20.

## The user's 13-hit observation, decomposed
`DirectTabular_q0.3` (20) ∪ `q0.8` (19 unique) on 2026-06-02 = **32-number union**, 13 hits.
- Over 95 days this exact pair: mean union size **35.3**, **mean hits 8.77**, normalized rate **24.84 %** — *below* random.
- `0.25 × 35.3 = 8.83` ⇒ the 8.77 mean is **pure coverage**; the 13 was a +5 lucky day (~2σ), not a repeatable property.

## Finding 1 — no single quantile has a per-number edge
Pooled per-number hit rate, Wilson 95 % CI. Best full-history quantiles:

| method | days | mean hits | norm % | CI_lo % |
|---|---|---|---|---|
| TemporalFusionTransformer_q0.4 | 95 | 5.32 | 26.59 | 24.65 |
| DirectTabular_q0.3 | 95 | 5.27 | 26.37 | 24.44 |
| Chronos2_q0.4 | 95 | 5.25 | 26.26 | 24.33 |

**0 / 106** quantiles have CI_lo > 25 %. The worst (`SeasonalNaive_q0.1`, `DirectTabular_q0.9`) sit at ~21 % — high quantiles cluster on large numbers and *underperform*.

## Finding 2 — no two-quantile combo has a per-number edge
4060 combos (within + cross model, ≥60 days):
- **Top by normalized rate:** `DeepAR_q0.5 + TFT_q0.4` 26.48 % (CI_lo 25.00 — exactly at the line), `Chronos2_q0.3 + TFT_q0.4` 26.44 %, `DirectTabular_q0.3 + TFT_q0.4` 26.41 %. **All CI_lo ≤ 25 %.**
- **Top by mean hits:** `Chronos2_q0.7 + q0.8` mean **10.24** — but size 39.9, norm 25.66 % = just a big pool.
- **0 / 4060** combos have CI_lo > 25 %. `mean_hits ≈ 0.25 × union_size` everywhere (E105 size law).

## Finding 3 — selecting the best combo does NOT predict the future
Walk-forward: pick the pair with the best normalized rate over the past K days, evaluate next day.

| K | selected-pair next-day norm | verdict |
|---|---|---|
| 10 | 24.33 % | below random |
| 20 | 24.74 % | below random |
| 30 | 23.64 % | below random |

Yesterday's single-day best pair → today = 25.30 % (≈ random). Selection regresses to/below the mean — same anti-persistence as E106/E107.

## Finding 4 — cold/hot/overdue per-number edge (no leakage, window 30)
| status | rate | CI |
|---|---|---|
| hot | 24.92 % | (22.65, 27.35) |
| cold | 25.23 % | (22.95, 27.66) |
| **overdue** | **27.46 %** | **(25.10, 29.95)** |
| neither | 23.94 % | (22.13, 25.85) |

Hot/cold are dead-on random. Overdue shows a marginal +2.5 pp with CI_lo *barely* > 25 % — **but this is the same overdue signal E104 already killed via split-half** (edge concentrated in H2 = non-stationary artifact). Treat as a weak tie-breaker, not an edge.

---

## Conclusion
KL8 per-number occupancy is **i.i.d. Bernoulli(0.25)** — confirmed yet again, now specifically inside the AutoGluon quantile structure (prior confirmations were LSTM-focused). The two-quantile combo is a legitimate, convenient way to build a wider pool, but its only lever is **union size**: `E[hits] = 0.25 × union_size`. No quantile, pair, or selection rule beats that.

## Today's recommendation (2026-06-03, issue 2026144)
Honest expectation = 0.25 × size; the choice of which quantiles barely matters (all ≈ random), so pick for **coverage + a harmless historical tilt toward TFT_q0.4 / DirectTabular_q0.3**.

- **Primary — `Chronos2_q0.3` + `TFT_q0.4`** → 36 numbers, **E[hits] = 9.0**, ~90 % range 6–12, P(≥10) ≈ 40 %.
- **Wider net — `DirectTabular_q0.3` + `TFT_q0.4`** → 40 numbers, **E[hits] = 10.0**, ~90 % range 7–13, P(≥10) ≈ 60 %.

Filter hints (coverage tool, **not** an edge): if trimming to a tighter ticket, keeping overdue numbers is a defensible tie-breaker; every number removed costs 0.25 expected hits.

## Artifacts
- `experiments/e109_quantile_combo/harness.py` — pure loaders + stats (Wilson CI, single/combo stats, profiles)
- `experiments/e109_quantile_combo/analyze.py` — reproducible report (`.venv/bin/python -m experiments.e109_quantile_combo.analyze`)
- `tests/test_e109_quantile_combo.py` — 10 contract tests (no-leakage alignment, size law, no-edge guards)
- Zero production changes.

---

## Addendum (2026-07-03) — short-history false positive & contract hardening

**Trigger:** `test_no_single_quantile_beats_baseline_significantly` began failing:
`AutoETS_q0.3` and `DynamicOptimizedTheta_q0.3` (both added ~2026-05-20, only 44
aligned days) showed full-sample CI_lo = 25.44% > 25%.

**Diagnosis (rigor check, no edit to the findings above):**
- The two "methods" produce **identical pools on all 44 days** — they are one
  observation, not two independent confirmations.
- Split-half (E104 check): H1 rate 25.81% (CI_lo 21.90%, **not** > 25%), H2 rate
  30.82% — the "edge" concentrates entirely in the second half ⇒ classic
  non-stationary / lucky-window artifact, same signature E104 used to kill the
  overdue signal.
- Multiple comparisons: 106 tracked quantiles ⇒ ≈2.7 expected false positives at
  the one-sided 2.5% level. Two correlated flags are *below* expectation.

**Action:** the single-quantile contract now mirrors the combo contract —
evaluated on **stable histories (≥60 days)** with a **material-edge bar
(CI_lo > 26%)**, and a new `test_short_history_nominal_edges_fail_split_half`
asserts that any short-history nominal edge fails split-half (if one ever
*survives*, the test fails loudly ⇒ investigate as a potential real signal
instead of silently filtering it).

**Conclusion unchanged:** 0 stable quantiles/combos beat the 25% i.i.d. baseline.
