# KL8 TimesFM 3.0 Predictions — 2026-11-08

Model: `google/timesfm-3.0-pytorch` (330.7M params) — zero-shot + LoRA fine-tuned, univariate + native multivariate

Training rows used: 2118 draws

Framing: 80 per-number 0/1 occupancy series (E103), issue axis (E95)

LoRA adapter: reused `lora_2026296` (trained ≤ current cutoff)



## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **TimesFM3_zeroshot** | 02 | 03 | 06 | 07 | 08 | 09 | 11 | 17 | 27 | 33 | 35 | 39 | 41 | 43 | 44 | 45 | 50 | 52 | 62 | 73 |
| **TimesFM3_ft** | 02 | 03 | 06 | 07 | 08 | 10 | 17 | 23 | 27 | 39 | 43 | 44 | 45 | 48 | 50 | 54 | 62 | 69 | 73 | 75 |
| **TimesFM3_mv_zeroshot** | 07 | 09 | 10 | 12 | 21 | 27 | 35 | 37 | 38 | 39 | 41 | 44 | 47 | 57 | 61 | 62 | 73 | 74 | 77 | 80 |
| **TimesFM3_mv_ft** | 09 | 10 | 12 | 21 | 25 | 27 | 35 | 37 | 38 | 39 | 41 | 44 | 47 | 57 | 61 | 62 | 73 | 74 | 77 | 80 |


## Score dispersion (degeneracy check)

Near-zero **score-variance** means the model assigns essentially the same probability to all 80 numbers, so its top-20 is decided by tie-break order rather than signal (E112). Read every row below before trusting a pool.

| Model | score-variance | verdict |
|-------|----------------|---------|
| `TimesFM3_zeroshot` | 1.61e-04 | non-degenerate |
| `TimesFM3_ft` | 6.06e-05 | non-degenerate |
| `TimesFM3_mv_zeroshot` | 4.80e-04 | non-degenerate |
| `TimesFM3_mv_ft` | 2.99e-04 | non-degenerate |


## Cross-model consensus

- **≥4/4 models**: (5 numbers) 27, 39, 44, 62, 73
- **≥3/4 models**: (10 numbers) 07, 09, 10, 27, 35, 39, 41, 44, 62, 73
- **≥2/4 models**: (28 numbers) 02, 03, 06, 07, 08, 09, 10, 12, 17, 21, 27, 35, 37, 38, 39, 41, 43, 44, 45, 47, 50, 57, 61, 62, 73, 74, 77, 80


> **Tracked signal stream — not wired into SOTA pool selection.** E112/E115/E135-E136/E141 have confirmed 29 times that KL8 per-number draws are indistinguishable from i.i.d. Bernoulli(0.25); a bigger or newer foundation model cannot extract signal that is not in a fair draw. Promotion requires the pre-registered E142 verdict (`experiments/e142_timesfm3/`) to clear a bootstrap 95% CI lower bound above 0.25 — nothing less.
